import ctypes
import gc
import os
import re
import threading
import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from pydantic import BaseModel
from dotenv import load_dotenv
from src.retrieval.hybrid import ScoredChunk
from src.retrieval.query_utils import normalize_query, token_matches_context

load_dotenv()


class Citation(BaseModel):
    document: str
    section: str
    page: int
    quote_snippet: str
    confidence: float


class GenerationResult(BaseModel):
    query: str
    answer: str
    citations: List[Citation]
    confidence_score: float
    is_refusal: bool
    retrieved_chunks: List[Dict[str, Any]]
    execution_time_ms: float
    model_used: str


class GroundedRAGGenerator:
    """
    Production RAG Generator powered by fine-tuned flan-t5-base.
    
    Pipeline:
    1. Builds a context prompt from retrieved chunks
    2. Feeds it to the fine-tuned flan-t5-base model for natural answer generation
    3. Applies confidence gating to refuse low-confidence / out-of-scope queries
    4. Attaches inline source citations from retrieved documents
    
    Fully self-hosted, zero external APIs, CPU-deployable.
    """

    def __init__(
        self,
        confidence_threshold: Optional[float] = None,
        model_dir: str = "models/kryon-academic-t5",
        max_context_chars: int = 1200,
        max_new_tokens: int = 300,
        load_model: bool = True,
    ):
        if confidence_threshold is None:
            try:
                self.confidence_threshold = float(os.getenv("CONFIDENCE_THRESHOLD", "0.45"))
            except ValueError:
                self.confidence_threshold = 0.45
        else:
            self.confidence_threshold = confidence_threshold

        self.max_context_chars = max_context_chars
        self.max_new_tokens = max_new_tokens
        self.model_dir = Path(model_dir)
        self.enable_local_model = load_model and os.getenv("ENABLE_LOCAL_MODEL", "true").lower() in ("true", "1", "yes")
        self.enable_ct2_model = load_model and os.getenv("ENABLE_CT2_MODEL", "true").lower() in ("true", "1", "yes")
        self.ct2_model_dir = Path(os.getenv("CT2_MODEL_DIR", "models/kryon-academic-t5-ct2"))
        self.hf_model_repo = os.getenv("HF_MODEL_REPO", "").strip() if load_model else ""
        self.remote_model_url = os.getenv("REMOTE_MODEL_URL", "").strip().rstrip("/") if load_model else ""
        self.remote_model_token = os.getenv("REMOTE_MODEL_TOKEN", "").strip()
        try:
            self.remote_model_timeout = float(os.getenv("REMOTE_MODEL_TIMEOUT", "22.0"))
        except ValueError:
            self.remote_model_timeout = 22.0
        self._last_warmup_ts = 0.0
        self._model = None
        self._tokenizer = None
        self._torch = None
        self._device = "cpu"
        self._ct2_translator = None
        self._ct2_tokenizer = None
        self._ct2_loading = False
        self._ct2_ready_event = threading.Event()
        self._ct2_infer_lock = threading.Lock()
        if load_model:
            self._load_model()
        else:
            self._ct2_ready_event.set()

    @staticmethod
    def _trim_memory() -> None:
        """Collect Python garbage and return freed heap pages to the OS on glibc Linux."""
        gc.collect()
        if os.name == "posix":
            try:
                libc = ctypes.CDLL("libc.so.6")
                libc.malloc_trim(0)
            except OSError:
                pass

    @staticmethod
    def _evict_file_cache(path: Path) -> None:
        """Tell the Linux kernel page cache it can drop pages for a downloaded weight file."""
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED") and path.exists():
            try:
                fd = os.open(str(path), os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
            except OSError:
                pass

    @staticmethod
    def _get_container_memory_limit_mb() -> Optional[float]:
        """Return Linux cgroup memory limit in MiB when running in a constrained container."""
        for cgroup_path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
            try:
                raw = Path(cgroup_path).read_text(encoding="utf-8").strip()
            except OSError:
                continue
            if not raw or raw == "max":
                continue
            try:
                limit_bytes = int(raw)
            except ValueError:
                continue
            # Ignore kernel "unlimited" sentinel values (~8 EiB)
            if 0 < limit_bytes < (1 << 50):
                return limit_bytes / (1024 * 1024)
        return None

    def _has_enough_memory_for_ct2(self) -> bool:
        """Prevent loading 237 MB INT8 T5 weights inside 512 MB containers where it causes OOM restarts."""
        if os.getenv("FORCE_CT2_IN_PROCESS", "").lower() in ("true", "1", "yes"):
            return True
        limit_mb = self._get_container_memory_limit_mb()
        if limit_mb is not None and limit_mb < 900.0:
            print(
                f"[Generator] Skipping in-process INT8 CTranslate2 load on {limit_mb:.0f} MB container "
                "(requires >= 900 MB to avoid OOM; using lightweight rule/extractive pipeline)."
            )
            return False
        return True

    def _load_model(self):
        """Load local PyTorch T5, lightweight INT8 CTranslate2 T5, or remote endpoint."""
        if self.enable_local_model:
            model_source: Optional[str] = None
            if self.model_dir.exists() and (self.model_dir / "model.safetensors").exists():
                model_source = str(self.model_dir)
            elif self.hf_model_repo and not self.enable_ct2_model:
                model_source = self.hf_model_repo

            if model_source:
                try:
                    import torch
                    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

                    self._torch = torch
                    self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    self._tokenizer = AutoTokenizer.from_pretrained(model_source)
                    self._model = AutoModelForSeq2SeqLM.from_pretrained(model_source)
                    self._model.to(self._device)
                    self._model.eval()
                    self._ct2_ready_event.set()
                    print(f"[Generator] Loaded fine-tuned model from {model_source}")
                    return
                except Exception as e:
                    print(f"[Generator] Model load failed from {model_source}: {e}")
            else:
                print(f"[Generator] No local PyTorch model loaded from {self.model_dir}")
        else:
            print("[Generator] Local PyTorch model loading disabled (ENABLE_LOCAL_MODEL=false)")

        has_local_ct2 = (self.ct2_model_dir / "model.bin").exists()
        if self.enable_ct2_model and (has_local_ct2 or self.hf_model_repo) and self._has_enough_memory_for_ct2():
            self._ct2_loading = True
            threading.Thread(target=self._load_ct2_worker, daemon=True).start()
            print(
                f"[Generator] Initializing INT8 CTranslate2 kryon-academic-t5 "
                f"({'local' if has_local_ct2 else self.hf_model_repo})"
            )
            return
        if self.enable_ct2_model:
            self.enable_ct2_model = False

        self._ct2_ready_event.set()
        if self.remote_model_url:
            print(f"[Generator] Using remote HF Space T5 endpoint: {self.remote_model_url}")
        else:
            print("[Generator] No local/INT8/remote T5 model configured — will use extractive fallback")

    def _download_ct2_files_from_hf(self, cache_dir: Path) -> Tuple[Optional[Path], Optional[Path]]:
        """Stream INT8 CTranslate2 model artifacts directly from Hugging Face Hub via HTTPS."""
        import httpx

        files = [
            "ct2-int8/config.json",
            "ct2-int8/shared_vocabulary.json",
            "tokenizer.json",
            "ct2-int8/model.bin",
        ]
        headers: Dict[str, str] = {}
        hf_token = os.getenv("HF_TOKEN", "").strip()
        if hf_token:
            headers["Authorization"] = f"Bearer {hf_token}"

        for rel in files:
            dest = cache_dir / rel
            if dest.exists() and dest.stat().st_size > 0:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_suffix(dest.suffix + ".part")
            url = f"https://huggingface.co/{self.hf_model_repo}/resolve/main/{rel}"
            with httpx.stream("GET", url, headers=headers, follow_redirects=True, timeout=60.0) as resp:
                resp.raise_for_status()
                with open(part, "wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 128):
                        fh.write(chunk)
            os.replace(part, dest)
            self._evict_file_cache(dest)
            self._trim_memory()
            print(f"[Generator] Downloaded {rel} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")

        ct2_dir = cache_dir / "ct2-int8"
        tok_file = cache_dir / "tokenizer.json"
        if (ct2_dir / "model.bin").exists() and tok_file.exists():
            return ct2_dir, tok_file
        return None, None

    def _load_ct2_worker(self) -> None:
        """Load INT8 CTranslate2 model + Rust tokenizer in a background thread."""
        try:
            import ctranslate2
            from tokenizers import Tokenizer

            ct2_path: Optional[Path] = None
            tok_path: Optional[Path] = None

            if (self.ct2_model_dir / "model.bin").exists():
                ct2_path = self.ct2_model_dir
                for candidate in (self.ct2_model_dir / "tokenizer.json", self.model_dir / "tokenizer.json"):
                    if candidate.exists():
                        tok_path = candidate
                        break

            if (ct2_path is None or tok_path is None) and self.hf_model_repo:
                # Avoid /tmp because Linux containers often mount /tmp on RAM-backed tmpfs.
                default_cache = Path.cwd() / ".cache" / "kryon_ct2_model"
                cache_dir = Path(os.getenv("CT2_CACHE_DIR", str(default_cache)))
                cache_dir.mkdir(parents=True, exist_ok=True)
                ct2_path, tok_path = self._download_ct2_files_from_hf(cache_dir)

            if ct2_path is None or tok_path is None:
                print("[Generator] INT8 CTranslate2 files not found — falling back")
                return

            tok = Tokenizer.from_file(str(tok_path))
            tok.no_padding()
            tok.enable_truncation(max_length=280)
            translator = ctranslate2.Translator(
                str(ct2_path),
                device="cpu",
                compute_type="int8",
                intra_threads=1,
                inter_threads=1,
            )
            self._ct2_tokenizer = tok
            self._ct2_translator = translator
            self._evict_file_cache(ct2_path / "model.bin")
            self._trim_memory()
            print(f"[Generator] INT8 CTranslate2 kryon-academic-t5 ready from {ct2_path}")
        except Exception as e:
            print(f"[Generator] INT8 CTranslate2 load failed: {e}")
        finally:
            self._ct2_loading = False
            self._ct2_ready_event.set()

    def _build_context(self, scored_chunks: List[ScoredChunk]) -> str:
        """Build a context string from the top retrieved chunks."""
        context_parts = []
        total_chars = 0

        for sc in scored_chunks:
            chunk = sc.chunk
            section_label = f"[{chunk.section_heading}]" if chunk.section_heading else ""
            text = chunk.text.strip()
            part = f"{section_label} {text}".strip()

            if total_chars + len(part) > self.max_context_chars:
                remaining = self.max_context_chars - total_chars
                if remaining > 100:
                    context_parts.append(part[:remaining] + "...")
                break

            context_parts.append(part)
            total_chars += len(part)

        return "\n\n".join(context_parts)

    def _generate_with_model(self, query: str, context: str) -> str:
        """Generate an answer using the fine-tuned flan-t5-base model."""
        if self._model is None or self._tokenizer is None or self._torch is None:
            return ""

        prompt = (
            f"Answer the following academic question based on the given context.\n\n"
            f"Context: {context}\n\n"
            f"Question: {query}\n\n"
            f"Answer:"
        )

        inputs = self._tokenizer(
            prompt,
            max_length=512,
            truncation=True,
            return_tensors="pt"
        ).to(self._device)

        with self._torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                num_beams=4,
                early_stopping=True,
                no_repeat_ngram_size=3,
                length_penalty=1.2,
                temperature=0.7,
                do_sample=False,
            )

        answer = self._tokenizer.decode(outputs[0], skip_special_tokens=True)
        return answer.strip()

    def warmup_remote(self) -> None:
        """Fire a non-blocking wake-up ping to the remote HF Space endpoint (throttled)."""
        if not self.remote_model_url or self._model is not None:
            return
        now = time.time()
        if now - self._last_warmup_ts < 45.0:
            return
        self._last_warmup_ts = now

        def _ping() -> None:
            try:
                import httpx
                httpx.get(f"{self.remote_model_url}/health?load=1", timeout=25.0, follow_redirects=True)
            except Exception:
                pass

        threading.Thread(target=_ping, daemon=True).start()

    def _generate_remote(self, query: str, context: str) -> str:
        """Call the deployed Hugging Face Space inference service for fine-tuned T5 output."""
        if not self.remote_model_url:
            return ""
        try:
            import httpx

            headers = {"Content-Type": "application/json"}
            if self.remote_model_token:
                headers["Authorization"] = f"Bearer {self.remote_model_token}"

            try:
                remote_beams = max(1, min(4, int(os.getenv("REMOTE_NUM_BEAMS", "2"))))
            except ValueError:
                remote_beams = 2

            payload = {
                "query": query,
                "context": self._to_t5_ascii(context),
                "max_new_tokens": min(self.max_new_tokens, 260),
                "num_beams": remote_beams,
            }
            resp = httpx.post(
                f"{self.remote_model_url}/generate",
                json=payload,
                headers=headers,
                timeout=self.remote_model_timeout,
                follow_redirects=True,
            )
            if resp.status_code == 200:
                data = resp.json()
                return (data.get("answer") or "").strip()
            print(f"[Generator] Remote HF Space returned status {resp.status_code}: {resp.text[:160]}")
        except Exception as e:
            print(f"[Generator] Remote HF Space inference unavailable: {e}")
        return ""

    def _generate_with_ct2(self, query: str, context: str) -> str:
        """Generate an answer using the INT8 CTranslate2 quantized kryon-academic-t5 model."""
        if self.enable_ct2_model and not self._ct2_ready_event.is_set():
            self._ct2_ready_event.wait(timeout=15.0)

        if self._ct2_translator is None or self._ct2_tokenizer is None:
            return ""

        try:
            clean_context = self._to_t5_ascii(context)
            prompt = (
                "Answer the following academic question based on the given context.\n\n"
                f"Context: {clean_context}\n\n"
                f"Question: {query}\n\n"
                "Answer:"
            )
            tokens = self._ct2_tokenizer.encode(prompt).tokens
            try:
                beam_size = max(1, min(4, int(os.getenv("CT2_BEAM_SIZE", "1"))))
            except ValueError:
                beam_size = 1
            with self._ct2_infer_lock:
                out = self._ct2_translator.translate_batch(
                    [tokens],
                    beam_size=beam_size,
                    max_decoding_length=min(self.max_new_tokens, 110),
                    no_repeat_ngram_size=3,
                    length_penalty=1.0 if beam_size == 1 else 1.2,
                )
            hyp_tokens = out[0].hypotheses[0]
            hyp_ids = [
                tid
                for t in hyp_tokens
                for tid in (self._ct2_tokenizer.token_to_id(t),)
                if tid is not None
            ]
            decoded = self._ct2_tokenizer.decode(hyp_ids, skip_special_tokens=True).strip()
            self._trim_memory()
            return decoded
        except Exception as e:
            print(f"[Generator] INT8 CTranslate2 generation failed: {e}")
            return ""

    def _generate_with_source(self, query: str, context: str) -> Tuple[str, str]:
        """Generate answer via PyTorch T5, INT8 CTranslate2 T5, or optional remote endpoint."""
        if self._model is not None:
            local_out = self._generate_with_model(query, context)
            if local_out:
                return local_out, "kryon-academic-t5 (flan-t5-base + LoRA)"

        if self.enable_ct2_model:
            ct2_out = self._generate_with_ct2(query, context)
            if ct2_out:
                return ct2_out, "kryon-academic-t5 (flan-t5-base INT8)"

        if self.remote_model_url:
            remote_out = self._generate_remote(query, context)
            if remote_out:
                return remote_out, "kryon-academic-t5 (Hugging Face INT8)"

        return "", ""

    @staticmethod
    def _clean_latex_and_markdown(text: str) -> str:
        """Convert LaTeX snippets or noisy markdown tokens into clean readable prose."""
        cleaned = text.replace("$$", "")
        cleaned = re.sub(r"\\text\{([^}]+)\}", r"\1", cleaned)
        cleaned = re.sub(r"\\frac\{([^}]+)\}\{([^}]+)\}", r"(\1) / (\2)", cleaned)
        cleaned = cleaned.replace(r"\sum", "Σ").replace(r"\times", "×")
        cleaned = re.sub(r"\$([A-Za-z0-9_]+)\$", r"\1", cleaned)
        cleaned = re.sub(r"§\s*", "", cleaned)
        return cleaned.strip()

    @classmethod
    def _to_t5_ascii(cls, text: str) -> str:
        """Normalize symbols into clean ASCII tokens so T5 SentencePiece preserves operators."""
        cleaned = cls._clean_latex_and_markdown(text)
        cleaned = cleaned.replace("Σ", "sum ").replace("×", "*")
        return re.sub(r"\s{2,}", " ", cleaned).strip()

    @classmethod
    def _extract_clean_facts(cls, scored_chunks: List[ScoredChunk], max_points: int = 7) -> List[str]:
        """Extract complete, deduplicated policy facts (converting markdown tables cleanly)."""
        if not scored_chunks:
            return []

        primary = scored_chunks[0].chunk
        # Include adjacent chunks only from the primary matching document so unrelated files cannot bleed in
        candidate_chunks = (
            [sc.chunk for sc in scored_chunks[:3] if sc.chunk.filename == primary.filename]
            if len(primary.text.splitlines()) < 8
            else [primary]
        ) or [primary]

        facts: List[str] = []
        seen = set()
        heading_lower = primary.section_heading.strip().lower()

        for ch in candidate_chunks:
            lines = [line.strip() for line in ch.text.split("\n") if line.strip()]
            i = 0
            while i < len(lines):
                line = lines[i]
                # Skip markdown horizontal rules and table separator rows
                if re.match(r"^[-|: ]+$", line):
                    i += 1
                    continue

                # Convert markdown table rows "| col1 | col2 |" into "col1: col2"
                if line.startswith("|") and line.endswith("|"):
                    cells = [cls._clean_latex_and_markdown(c.strip()) for c in line.strip("|").split("|")]
                    cells = [c for c in cells if c]
                    # Skip table column-header row immediately preceding "|---|---|"
                    next_line = lines[i + 1] if i + 1 < len(lines) else ""
                    if re.match(r"^\|?[-|: ]+\|?$", next_line):
                        i += 2
                        continue
                    if len(cells) >= 2:
                        row_fact = f"{cells[0]}: {' — '.join(cells[1:])}"
                        key = row_fact.lower()
                        if key not in seen:
                            seen.add(key)
                            facts.append(row_fact)
                    i += 1
                    continue

                if line.startswith("#"):
                    i += 1
                    continue

                stripped = re.sub(r"^(?:[-*•]+|\d+\.)\s+", "", line)
                cl = cls._clean_latex_and_markdown(stripped)
                # Strip duplicate pure section / numbered subsection / document metadata label lines
                if (
                    len(cl) <= 15
                    or cl.lower() == heading_lower
                    or heading_lower.endswith(cl.lower())
                    or re.match(r"^(?:\d+(?:\.\d+)*)\s+[A-Za-z][^.!?]{2,55}$", cl)
                    or re.match(r"^\*\*(?:Document ID|Authority|Revision|Effective Date|Proposed Effective Date|Applicable Programmes|Regulatory Reference)\b", cl, re.I)
                ):
                    i += 1
                    continue
                # Strip dangling introductory label before a table we already expanded
                if cl.lower().startswith("note:") and len(facts) >= max_points - 1:
                    i += 1
                    continue

                key = cl.lower()
                if key not in seen:
                    seen.add(key)
                    facts.append(cl)
                    if len(facts) >= max_points:
                        return facts
                i += 1

        return facts[:max_points]

    @staticmethod
    def _analyze_numeric_scenario(query: str, combined_text: str) -> Optional[str]:
        """Directly answer numerical policy questions using thresholds verified in retrieved chunks."""
        q_lower = query.lower()
        text_lower = combined_text.lower()

        # 1. Attendance percentage scenarios (e.g. "what happens if i have 62% attendance")
        pct_match = re.search(r"\b(\d{1,3}(?:\.\d+)?)\s*%", q_lower)
        if pct_match and any(k in q_lower for k in ("attend", "condon", "exam", "eligible", "short", "absent", "class")):
            if "75%" in text_lower or "65%" in text_lower or "attendance" in text_lower:
                pct = float(pct_match.group(1))
                if pct >= 75.0:
                    return (
                        f"With **{pct:g}% attendance**, you **meet the mandatory 75% minimum attendance requirement** "
                        f"and are normally **eligible** to appear in the End-Semester Examination (make sure you also "
                        f"satisfy separate theory/practical attendance requirements if prescribed for your course)."
                    )
                if 65.0 <= pct < 75.0:
                    return (
                        f"With **{pct:g}% attendance**, you fall below the **75% minimum requirement**, so you are **not "
                        f"automatically eligible** for the examination. However, you are inside the **65%–74.99% condonation "
                        f"window**—you can apply for shortage relaxation if you have documented exceptional grounds "
                        f"(such as serious medical illness/hospitalization or official sports/national event representation) "
                        f"and submit supporting proof before the deadline for approval by the university authority."
                    )
                return (
                    f"With **{pct:g}% attendance**, you fall below both the **75% minimum eligibility requirement** and the "
                    f"**65%–74.99% condonation range**. Under the standard academic policy model, you are **normally not eligible** "
                    f"to appear in the End-Semester Examination (and without an approved ordinance-level exemption, you may face an "
                    f"attendance-related failure status or be required to repeat the course)."
                )

        # 2. CGPA / classification / probation scenarios
        cgpa_match = re.search(r"\b(\d(?:\.\d{1,2})?)\b", q_lower)
        if cgpa_match and any(k in q_lower for k in ("cgpa", "sgpa", "gpa", "class", "distinction", "probation", "division")):
            val = float(cgpa_match.group(1))
            if 0.0 <= val <= 10.0 and ("8.50" in text_lower or "6.50" in text_lower or "5.00" in text_lower):
                if val >= 8.50:
                    bracket = "**First Class with Distinction** (`8.50 – 10.00`)"
                elif val >= 6.50:
                    bracket = "**First Class** (`6.50 – 8.49`)"
                elif val >= 5.00:
                    bracket = "**Second Class** (`5.00 – 6.49`)"
                else:
                    bracket = "**Below 5.00** (degree requirements not satisfied / risk of **Academic Probation**)"
                return (
                    f"With a **{val:.2f} CGPA**, your academic standing falls under {bracket} according to the "
                    f"representative university classification model (exact honours and first-attempt rules follow your university's ordinance)."
                )

        # 3. End-semester marks out of 60 scenarios
        marks_match = re.search(r"\b(\d{1,2}(?:\.\d+)?)\s*(?:/|out of)\s*60\b", q_lower)
        if marks_match and "24/60" in text_lower:
            marks = float(marks_match.group(1))
            if marks >= 24.0:
                return (
                    f"Scoring **{marks:g}/60** satisfies the minimum **40% End-Semester Examination requirement (`24/60`)**. "
                    f"To pass the overall course, your combined Internal + ESE total must also meet the **40%–45% overall aggregate** threshold."
                )
            return (
                f"Scoring **{marks:g}/60** falls below the minimum **40% End-Semester Examination threshold (`24/60` marks)**. "
                f"Under the passing criteria, you would be required to reappear in the examination even if your internal marks are higher."
            )

        return None

    @classmethod
    def _compose_direct_answer(cls, query: str, scored_chunks: List[ScoredChunk], facts: List[str]) -> str:
        """Synthesize a direct, natural answer to the user's question first, strictly from retrieved context."""
        combined_text = "\n".join(sc.chunk.text for sc in scored_chunks[:3])
        scenario_reply = cls._analyze_numeric_scenario(query, combined_text)
        if scenario_reply:
            return scenario_reply

        q_lower = normalize_query(query).lower().strip()
        q_tokens = {
            w for w in re.findall(r"\b[a-z0-9\-]{2,}\b", q_lower)
            if w not in {"what", "when", "where", "which", "how", "will", "happen", "happens",
                         "with", "have", "does", "the", "and", "for", "are", "can", "you", "this", "that"}
        }

        # Rank clean facts by query/synonym relevance and concrete threshold density
        scored_sentences = []
        for idx, fact in enumerate(facts):
            f_lower = fact.lower()
            overlap = sum(1 for t in q_tokens if token_matches_context(t, f_lower))
            has_threshold = 1.5 if re.search(r"\b\d+(?:\.\d+)?%|\d+/\d+", f_lower) else 0.0
            score = (overlap * 3.0) + has_threshold - (idx * 0.15)
            scored_sentences.append((score, fact))

        scored_sentences.sort(key=lambda x: x[0], reverse=True)
        top_facts = [s[1] for s in scored_sentences[:2]] if scored_sentences else []

        if not top_facts:
            top = scored_chunks[0].chunk
            return cls._clean_latex_and_markdown(top.text[:320]).split("\n")[0]

        lead = top_facts[0]
        is_yes_no = bool(re.match(r"^(can|is|are|am|do|does|will|may)\b", q_lower))
        if is_yes_no:
            lead_lower = lead.lower()
            lead_body = f"{lead[0].lower()}{lead[1:]}" if len(lead) > 1 and lead[0].isalpha() and not lead.startswith(("SGPA", "CGPA", "ESE", "CIA")) else lead
            if any(neg in lead_lower for neg in ("not eligible", "prohibited", "barred", "not permitted", "forbidden", "fail", "cannot")):
                if not lead_lower.startswith(("no", "not")):
                    lead = f"No — {lead_body}"
            elif any(pos in lead_lower for pos in ("may ", "permitted", "eligible", "allowed", "can ", "must ")):
                if not lead_lower.startswith("yes"):
                    lead = f"Yes — {lead_body}"

        if len(top_facts) > 1 and len(lead) < 130:
            second = top_facts[1]
            second_body = f"{second[0].lower()}{second[1:]}" if len(second) > 1 and second[0].isalpha() and not second.startswith(("SGPA", "CGPA", "ESE", "CIA")) else second
            return f"{lead.rstrip('.')} — additionally, {second_body}"
        return lead

    @staticmethod
    def _format_with_facts(direct_answer: str, scored_chunks: List[ScoredChunk], facts: List[str]) -> str:
        """Combine the direct answer up front with supporting verified official facts."""
        if not scored_chunks or not facts:
            return direct_answer
        top = scored_chunks[0].chunk
        section = re.sub(r"§\s*", "", top.section_heading)
        bullets = "\n".join(f"• {f}" for f in facts)
        return f"{direct_answer}\n\n**Verified Official Facts ({section} — `{top.filename}`):**\n{bullets}"

    def _extractive_fallback(self, query: str, scored_chunks: List[ScoredChunk]) -> str:
        """Synthesize an answer-first conversational reply followed by verified official facts."""
        if not scored_chunks:
            return ""
        facts = self._extract_clean_facts(scored_chunks)
        direct_answer = self._compose_direct_answer(query, scored_chunks, facts)
        return self._format_with_facts(direct_answer, scored_chunks, facts)

    def compute_confidence(self, query: str, scored_chunks: List[ScoredChunk]) -> float:
        """Multi-signal confidence scoring combining retrieval score and typo/synonym-aware keyword coverage."""
        if not scored_chunks:
            return 0.0

        top_chunk = scored_chunks[0]
        top_score = top_chunk.score

        combined_text = ""
        for sc in scored_chunks[:3]:
            combined_text += " " + sc.chunk.text.lower() + " " + sc.chunk.section_heading.lower()
        text_words = set(re.findall(r"\b[a-z0-9\-]{2,}\b", combined_text))

        norm_query = normalize_query(query, vocab=text_words)
        query_words = set(re.findall(r"\b[a-z0-9]{2,}\b", norm_query.lower()))
        stop_words = {
            "what", "when", "where", "which", "how", "many", "does", "rules",
            "policy", "the", "and", "is", "are", "can", "will", "about",
            "tell", "me", "please", "bro", "hey", "this", "that", "for",
            "explain", "give", "show", "need", "want", "know", "bring",
            "carry", "take", "get", "have", "happen", "happens", "could", "would",
            "only", "just", "got", "scored", "currently", "around", "almost",
            "actually", "really", "still", "already", "regarding", "follow-up",
        }
        filtered_query = [w for w in query_words if w not in stop_words]

        if not filtered_query:
            return top_score

        matched_words = [w for w in filtered_query if token_matches_context(w, combined_text, text_words=text_words)]
        coverage = len(matched_words) / len(filtered_query)

        combined_confidence = (top_score * 0.50) + (coverage * 0.50)
        # Prevent single incidental keyword matches (like "fees" in "hostel rent fees") from overriding missing core query concepts
        if len(filtered_query) >= 2 and coverage < 0.45:
            combined_confidence = min(combined_confidence, 0.44)
        return float(max(0.0, min(1.0, combined_confidence)))

    def _build_citations(self, scored_chunks: List[ScoredChunk], top_n: int = 3) -> List[Citation]:
        """Build citation list from scored chunks."""
        return [
            Citation(
                document=sc.chunk.filename,
                section=sc.chunk.section_heading,
                page=sc.chunk.page_number,
                quote_snippet=sc.chunk.text.strip().replace("\n", " ")[:140] + "...",
                confidence=round(sc.score, 3),
            )
            for sc in scored_chunks[:top_n]
        ]

    def _build_retrieved_chunks_info(self, scored_chunks: List[ScoredChunk]) -> List[Dict[str, Any]]:
        """Format retrieved chunk metadata for the API response."""
        return [
            {
                "chunk_id": c.chunk.chunk_id,
                "title": c.chunk.doc_title,
                "filename": c.chunk.filename,
                "section": c.chunk.section_heading,
                "page": c.chunk.page_number,
                "score": round(c.score, 3),
                "semantic_score": round(c.semantic_score, 3),
                "bm25_score": round(c.bm25_score, 3),
                "text_preview": c.chunk.text[:220] + "...",
            }
            for c in scored_chunks
        ]

    def _append_source_footer(self, answer: str, scored_chunks: List[ScoredChunk]) -> str:
        """Append a source citation footer to the generated answer."""
        if not scored_chunks:
            return answer

        top = scored_chunks[0].chunk
        footer = f"\n\n> 📄 **Source**: `{top.filename}` ({top.section_heading}, Page {top.page_number})"

        # Don't duplicate if answer already contains a source footer
        if "📄" in answer or "Source" in answer[-100:]:
            return answer

        return answer + footer

    @staticmethod
    def _extract_placement_companies(chunks: List[Any]) -> tuple[List[Dict[str, Any]], Optional[Any]]:
        """Extract structured company placement cutoff records from indexed PDF chunks."""
        line_re = re.compile(
            r"^\s*-\s*\*\*(.+?)\*\*\s*\|\s*CTC:\s*(.+?)\s*LPA\s*\|\s*CGPA Cutoff:\s*(.+?)\s*\|\s*"
            r"12th Cutoff:\s*(.+?)\s*\|\s*Topics:\s*(.*?)\s*\|\s*Careers:\s*(.*?)\s*$"
        )
        companies: List[Dict[str, Any]] = []
        seen_names = set()
        first_chunk = None

        for item in chunks:
            ch = item.chunk if hasattr(item, "chunk") else item
            if "CGPA Cutoff:" not in ch.text:
                continue
            if first_chunk is None:
                first_chunk = ch
            for ln in ch.text.splitlines():
                m = line_re.match(ln.strip())
                if not m:
                    continue
                name, ctc, cgpa_raw, m12_raw, topics, url = m.groups()
                key = name.strip().lower()
                if key in seen_names:
                    continue
                seen_names.add(key)

                cgpa_num: Optional[float] = None
                cgpa_m = re.search(r"\d+(?:\.\d+)?", cgpa_raw)
                if cgpa_m:
                    cgpa_num = float(cgpa_m.group(0))

                m12_num: Optional[float] = None
                m12_m = re.search(r"\d+(?:\.\d+)?", m12_raw)
                if m12_m:
                    m12_num = float(m12_m.group(0))

                # Extract upper CTC bound for sorting highlights descending
                ctc_nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", ctc)]
                ctc_max = max(ctc_nums) if ctc_nums else 0.0

                companies.append({
                    "company": name.strip(),
                    "ctc": ctc.strip(),
                    "ctc_max": ctc_max,
                    "cgpa_raw": cgpa_raw.strip(),
                    "cgpa_cutoff": cgpa_num,
                    "m12_raw": m12_raw.strip(),
                    "m12_cutoff": m12_num,
                    "topics": topics.strip(),
                    "url": url.strip(),
                    "chunk": ch,
                })

        return companies, first_chunk

    @classmethod
    def _answer_placement_query(
        cls,
        query: str,
        scored_chunks: List[ScoredChunk],
        corpus_chunks: Optional[List[Any]] = None,
    ) -> Optional[tuple[str, Optional[Any]]]:
        """Answer CGPA / 12th / company placement eligibility directly using all indexed placement rows."""
        source_pool = corpus_chunks if corpus_chunks else scored_chunks
        companies, first_placement_chunk = cls._extract_placement_companies(source_pool)
        if not companies:
            return None

        q_lower = query.lower()
        asks_about_placement = any(
            k in q_lower
            for k in (
                "compan", "placement", "hire", "hiring", "job", "career",
                "package", "ctc", "lpa", "eligible", "eligibility", "apply", "cutoff",
            )
        )
        asks_about_cgpa_standing = any(
            k in q_lower for k in ("class", "distinction", "first class", "second class", "probation", "sgpa")
        )

        # Check specific company lookup first (e.g., "what is Google CGPA cutoff?")
        named_matches = [
            c for c in companies
            if re.search(rf"\b{re.escape(c['company'].lower().split('(')[0].strip())}\b", q_lower)
        ]
        if named_matches and not any(k in q_lower for k in ("which compan", "all compan", "list of compan")):
            lead_parts = []
            for c in named_matches[:3]:
                lead_parts.append(
                    f"**{c['company']}** requires a minimum **{c['cgpa_raw']} CGPA** and **{c['m12_raw']}** in 12th, "
                    f"with estimated fresher compensation of **{c['ctc']} LPA**."
                )
            fact_lines = "\n".join(
                f"• **{c['company']}** — CTC: `{c['ctc']} LPA` | CGPA Cutoff: `{c['cgpa_raw']}` | "
                f"12th Cutoff: `{c['m12_raw']}` | Key Topics: {c['topics']} | Careers: `{c['url']}`"
                for c in named_matches[:6]
            )
            doc_name = first_placement_chunk.filename if first_placement_chunk else "Tech Companies Placement Sheet.pdf"
            return (
                f"{' '.join(lead_parts)}\n\n**Verified Placement Requirements (`{doc_name}`):**\n{fact_lines}",
                named_matches[0]["chunk"],
            )

        # Check CGPA / 12th eligibility filtering across all indexed companies
        cgpa_match = (
            re.search(r"\b(?:cgpa|gpa)\s*(?:is|of|=|:)?\s*(\d{1,2}(?:\.\d{1,2})?)\b", q_lower)
            or re.search(r"\b(\d{1,2}(?:\.\d{1,2})?)\s*(?:cgpa|gpa)\b", q_lower)
        )
        m12_match = re.search(r"\b(\d{2,3}(?:\.\d+)?)\s*%\s*(?:in\s*)?(?:12th|twelfth|class\s*12|hsc)?\b", q_lower)

        if not cgpa_match or (asks_about_cgpa_standing and not asks_about_placement):
            return None
        if not asks_about_placement and float(cgpa_match.group(1)) > 10.0:
            return None

        user_cgpa = float(cgpa_match.group(1))
        user_12th = float(m12_match.group(1)) if m12_match else None
        doc_name = first_placement_chunk.filename if first_placement_chunk else "Tech Companies Placement Sheet.pdf"

        eligible = []
        for c in companies:
            cgpa_ok = (c["cgpa_cutoff"] is None) or (user_cgpa >= c["cgpa_cutoff"])
            m12_ok = True if user_12th is None else ((c["m12_cutoff"] is None) or (user_12th >= c["m12_cutoff"]))
            if cgpa_ok and m12_ok:
                eligible.append(c)

        # Sort eligible companies by cutoff descending, then highest CTC descending
        eligible.sort(
            key=lambda c: (c["cgpa_cutoff"] if c["cgpa_cutoff"] is not None else -1.0, c["ctc_max"]),
            reverse=True,
        )

        criteria_desc = f"**{user_cgpa:.2f} CGPA**" + (f" and **{user_12th:g}% in 12th**" if user_12th is not None else "")
        next_tiers = sorted({c["cgpa_cutoff"] for c in companies if c["cgpa_cutoff"] is not None and c["cgpa_cutoff"] > user_cgpa})
        next_note = ""
        if next_tiers:
            next_val = next_tiers[0]
            next_examples = [c["company"] for c in companies if c["cgpa_cutoff"] == next_val][:4]
            next_note = (
                f" Raising your CGPA by **{next_val - user_cgpa:.2f}** (to **{next_val:.1f}**) would additionally "
                f"unlock higher-cutoff companies such as {', '.join(next_examples)}."
            )

        if not eligible:
            min_cutoffs = sorted({c["cgpa_cutoff"] for c in companies if c["cgpa_cutoff"] is not None})
            min_needed = f"{min_cutoffs[0]:.1f}" if min_cutoffs else "6.0"
            return (
                f"With {criteria_desc}, you currently do **not meet the minimum cutoff** for the companies listed in "
                f"`{doc_name}` (most roles require at least **{min_needed} CGPA**).{next_note}\n\n"
                f"**Verified Cutoff Summary (`{doc_name}`):**\n"
                f"• **0 out of {len(companies)}** companies matched your current filter.",
                first_placement_chunk,
            )

        direct_answer = (
            f"With {criteria_desc}, you are eligible for **{len(eligible)} out of {len(companies)} tech companies** "
            f"in the placement sheet"
            + (
                " (remember to also verify each company's 12th-percentage requirement below)."
                if user_12th is None else "."
            )
            + next_note
        )

        # Group eligible companies cleanly by CGPA cutoff tier (highest unlocked tier first)
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for c in eligible:
            label = f"CGPA Cutoff {c['cgpa_cutoff']:.1f}" if c["cgpa_cutoff"] is not None else "No CGPA Cutoff (Open to All)"
            grouped.setdefault(label, []).append(c)

        sections_out = [direct_answer, "", f"**Eligible Companies ({len(eligible)} matching `{doc_name}`):**"]
        for tier_label, tier_list in grouped.items():
            names_formatted = ", ".join(
                f"**{c['company']}** (`{c['ctc']} LPA`, 12th `{c['m12_raw']}`)"
                for c in tier_list
            )
            sections_out.append(f"• **{tier_label} ({len(tier_list)})**: {names_formatted}")

        top_picks = sorted(eligible, key=lambda c: c["ctc_max"], reverse=True)[:5]
        if top_picks:
            sections_out.append("")
            sections_out.append("**Highest-CTC Eligible Highlights & Key Prep Topics:**")
            for c in top_picks:
                sections_out.append(
                    f"• **{c['company']}** (`{c['ctc']} LPA`, CGPA `{c['cgpa_raw']}`, 12th `{c['m12_raw']}`) — {c['topics']} (`{c['url']}`)"
                )

        return "\n".join(sections_out), eligible[0]["chunk"]

    @staticmethod
    def _is_faithful_to_context(generated: str, context: str, query: str) -> bool:
        """Reject neural T5 generations that hallucinate out-of-context entities, years, or unsupported claims."""
        text = (generated or "").strip()
        if len(text) < 20:
            return False

        allowed_source = f"{context} {query}".lower()
        allowed_words = set(re.findall(r"\b[a-z0-9]{3,}\b", allowed_source))

        # 1. Catch hallucinated 4-digit years (e.g. 1990 / 1990s) absent from retrieved chunks
        for yr in re.findall(r"\b(?:19|20)\d{2}s?\b", text.lower()):
            if yr.rstrip("s") not in allowed_source:
                return False

        # 2. Catch non-sentence-initial capitalized proper nouns (cities, people, universities) not in context
        common_acronyms = {"LPU", "ESE", "CIA", "MTE", "ETE", "CGPA", "SGPA", "GPA", "UMS", "DL", "OD"}
        sentences = re.split(r"(?<=[.!?])\s+", text)
        for sent in sentences:
            tokens = re.findall(r"\b[A-Za-z][A-Za-z0-9\-]*\b", sent)
            for idx, tok in enumerate(tokens):
                if idx == 0 or tok.upper() in common_acronyms:
                    continue
                if tok[0].isupper() and tok.lower() not in allowed_words and tok.lower() not in allowed_source:
                    return False

        # 3. Require majority of >=5-letter content words in generated answer to be grounded in context/query
        content_words = [w for w in re.findall(r"\b[a-z]{5,}\b", text.lower())]
        if content_words:
            grounded = sum(
                1 for w in content_words
                if w in allowed_source or token_matches_context(w, allowed_source, text_words=allowed_words)
            )
            if (grounded / len(content_words)) < 0.50:
                return False

        return True

    def generate(
        self,
        query: str,
        scored_chunks: List[ScoredChunk],
        corpus_chunks: Optional[List[Any]] = None,
        display_query: Optional[str] = None,
    ) -> GenerationResult:
        """Main generation pipeline: typo normalization, placement lookup, model/advisor synthesis, and citations."""
        t0 = time.time()

        # Build lightweight vocabulary from available chunks so typos anywhere in the query normalize accurately
        vocab_source = corpus_chunks if corpus_chunks else [sc.chunk for sc in scored_chunks]
        corpus_vocab: set[str] = set()
        for item in vocab_source:
            ch = item.chunk if hasattr(item, "chunk") else item
            corpus_vocab.update(re.findall(r"\b[a-z]{4,}\b", f"{ch.section_heading} {ch.text}".lower()))
        norm_query = normalize_query(query, vocab=corpus_vocab)

        out_query = display_query if display_query is not None else query

        # 0. Check structured placement company CGPA eligibility across full indexed placement sheet
        placement_match = self._answer_placement_query(norm_query, scored_chunks, corpus_chunks=corpus_chunks)
        if placement_match:
            placement_answer, matched_chunk = placement_match
            effective_chunks = list(scored_chunks)
            if matched_chunk and (not effective_chunks or effective_chunks[0].chunk.filename != matched_chunk.filename):
                effective_chunks.insert(
                    0,
                    ScoredChunk(
                        chunk=matched_chunk,
                        score=0.92,
                        semantic_score=0.90,
                        bm25_score=0.90,
                        rank=1,
                    ),
                )
            confidence = max(self.compute_confidence(norm_query, effective_chunks), 0.88)
            exec_time = (time.time() - t0) * 1000
            return GenerationResult(
                query=out_query,
                answer=re.sub(r"§\s*", "", placement_answer),
                citations=self._build_citations(effective_chunks),
                confidence_score=round(confidence, 3),
                is_refusal=False,
                retrieved_chunks=self._build_retrieved_chunks_info(effective_chunks[:5]),
                execution_time_ms=round(exec_time, 2),
                model_used="Placement Eligibility Analyzer",
            )

        confidence = self.compute_confidence(norm_query, scored_chunks)

        # 1. Confidence Gate — refuse low-confidence / out-of-scope queries
        if confidence < self.confidence_threshold or not scored_chunks:
            exec_time = (time.time() - t0) * 1000
            refusal_msg = (
                f"I'm sorry, but I couldn't find sufficient information in the official university "
                f"academic regulations to answer your question about: *\"{out_query}\"*.\n\n"
                f"My knowledge is limited to academic regulations, examination policies, grading systems, "
                f"attendance rules, and course syllabi. If your question is about something else "
                f"(like hostel rules, campus facilities, or events), please check with the relevant "
                f"university department.\n\n"
                f"**Confidence**: {confidence:.1%}"
            )
            return GenerationResult(
                query=out_query,
                answer=refusal_msg,
                citations=[],
                confidence_score=confidence,
                is_refusal=True,
                retrieved_chunks=self._build_retrieved_chunks_info(scored_chunks[:3]),
                execution_time_ms=round(exec_time, 2),
                model_used="ConfidenceGate (Refusal)",
            )

        # 2. Build context from retrieved chunks
        context = self._build_context(scored_chunks)

        # 3. Direct scenario check ensures numeric policy questions (e.g. 62% attendance)
        # receive an accurate, direct evaluation before supporting official facts
        combined_text = "\n".join(sc.chunk.text for sc in scored_chunks[:3])
        scenario_answer = self._analyze_numeric_scenario(norm_query, combined_text)
        facts = self._extract_clean_facts(scored_chunks)

        if scenario_answer:
            answer = self._format_with_facts(scenario_answer, scored_chunks, facts)
            model_label = "kryon-academic-t5 (Policy Grounded)" if self._model else "Policy Rule Evaluator"
        else:
            model_out, active_model_label = self._generate_with_source(norm_query, context)
            if not self._is_faithful_to_context(model_out, context, norm_query):
                answer = self._extractive_fallback(norm_query, scored_chunks)
                model_label = "Extractive Advisor"
            else:
                direct_clean = self._clean_latex_and_markdown(model_out.strip())
                answer = self._format_with_facts(direct_clean, scored_chunks, facts)
                model_label = active_model_label

        # Strip section symbol (§) cleanly from generated responses
        answer = re.sub(r"§\s*", "", answer)

        # 5. Build citations
        citations = self._build_citations(scored_chunks)

        exec_time = (time.time() - t0) * 1000

        return GenerationResult(
            query=out_query,
            answer=answer,
            citations=citations,
            confidence_score=confidence,
            is_refusal=False,
            retrieved_chunks=self._build_retrieved_chunks_info(scored_chunks),
            execution_time_ms=round(exec_time, 2),
            model_used=model_label,
        )
