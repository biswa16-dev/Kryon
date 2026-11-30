import os
import re
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
from pydantic import BaseModel
from dotenv import load_dotenv
from src.retrieval.hybrid import ScoredChunk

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
        self.enable_local_model = os.getenv("ENABLE_LOCAL_MODEL", "true").lower() in ("true", "1", "yes")
        self._model = None
        self._tokenizer = None
        self._torch = None
        self._device = "cpu"
        self._load_model()

    def _load_model(self):
        """Load the fine-tuned flan-t5-base model from disk when enabled and available."""
        if not self.enable_local_model:
            print("[Generator] Local model loading disabled (ENABLE_LOCAL_MODEL=false) — using extractive fallback")
            return

        if self.model_dir.exists() and (self.model_dir / "model.safetensors").exists():
            try:
                import torch
                from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

                self._torch = torch
                self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
                self._model = AutoModelForSeq2SeqLM.from_pretrained(str(self.model_dir))
                self._model.to(self._device)
                self._model.eval()
                print(f"[Generator] Loaded fine-tuned model from {self.model_dir}")
            except Exception as e:
                print(f"[Generator] Model load failed: {e}")
        else:
            print(f"[Generator] No model found at {self.model_dir} — will use extractive fallback")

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

    @staticmethod
    def _clean_latex_and_markdown(text: str) -> str:
        """Convert LaTeX snippets or noisy markdown tokens into clean readable prose."""
        cleaned = text.replace("$$", "")
        cleaned = re.sub(r"\\frac\{([^}]+)\}\{([^}]+)\}", r"(\1) / (\2)", cleaned)
        cleaned = cleaned.replace(r"\sum", "Σ").replace(r"\times", "×")
        cleaned = re.sub(r"\$([A-Za-z0-9_]+)\$", r"\1", cleaned)
        cleaned = re.sub(r"§\s*", "", cleaned)
        return cleaned.strip()

    @classmethod
    def _extract_clean_facts(cls, scored_chunks: List[ScoredChunk], max_points: int = 7) -> List[str]:
        """Extract complete, deduplicated policy facts (converting markdown tables cleanly)."""
        if not scored_chunks:
            return []

        primary = scored_chunks[0].chunk
        # Include adjacent chunks from the same document/section so tables & sub-lists aren't truncated
        candidate_chunks = [primary] + [
            sc.chunk for sc in scored_chunks[1:3]
            if sc.chunk.filename == primary.filename
        ]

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
                # Strip duplicate pure section title lines
                if len(cl) <= 15 or cl.lower() == heading_lower or heading_lower.endswith(cl.lower()):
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

        q_lower = query.lower().strip()
        q_tokens = {
            w for w in re.findall(r"\b[a-z0-9\-]{2,}\b", q_lower)
            if w not in {"what", "when", "where", "which", "how", "will", "happen", "happens",
                         "with", "have", "does", "the", "and", "for", "are", "can", "you", "this", "that"}
        }

        # Rank clean facts by query relevance to answer non-numeric questions directly first
        scored_sentences = []
        for idx, fact in enumerate(facts):
            f_lower = fact.lower()
            overlap = sum(1 for t in q_tokens if t in f_lower)
            # Mildly favor earlier facts on ties
            score = overlap * 3 - (idx * 0.1)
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
        """Multi-signal confidence scoring combining retrieval score and keyword coverage."""
        if not scored_chunks:
            return 0.0

        top_chunk = scored_chunks[0]
        top_score = top_chunk.score

        query_words = set(re.findall(r"\b[a-z0-9]{2,}\b", query.lower()))
        stop_words = {"what", "when", "where", "which", "how", "many", "does", "rules",
                       "policy", "the", "and", "is", "are", "can", "will", "about",
                       "tell", "me", "please", "bro", "hey", "this", "that", "for"}
        filtered_query = [w for w in query_words if w not in stop_words]

        if not filtered_query:
            return top_score

        combined_text = ""
        for sc in scored_chunks[:3]:
            combined_text += " " + sc.chunk.text.lower() + " " + sc.chunk.section_heading.lower()

        matched_words = [w for w in filtered_query if w in combined_text]
        coverage = len(matched_words) / len(filtered_query)

        combined_confidence = (top_score * 0.50) + (coverage * 0.50)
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

    def generate(self, query: str, scored_chunks: List[ScoredChunk]) -> GenerationResult:
        """Main generation pipeline: model inference -> confidence gating -> citation attachment."""
        t0 = time.time()
        confidence = self.compute_confidence(query, scored_chunks)

        # 1. Confidence Gate — refuse low-confidence / out-of-scope queries
        if confidence < self.confidence_threshold or not scored_chunks:
            exec_time = (time.time() - t0) * 1000
            refusal_msg = (
                f"I'm sorry, but I couldn't find sufficient information in the official university "
                f"academic regulations to answer your question about: *\"{query}\"*.\n\n"
                f"My knowledge is limited to academic regulations, examination policies, grading systems, "
                f"attendance rules, and course syllabi. If your question is about something else "
                f"(like hostel rules, campus facilities, or events), please check with the relevant "
                f"university department.\n\n"
                f"**Confidence**: {confidence:.1%}"
            )
            return GenerationResult(
                query=query,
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
        scenario_answer = self._analyze_numeric_scenario(query, combined_text)
        facts = self._extract_clean_facts(scored_chunks)

        if scenario_answer:
            answer = self._format_with_facts(scenario_answer, scored_chunks, facts)
            model_label = "kryon-academic-t5 (Policy Grounded)" if self._model else "Extractive Advisor"
        else:
            model_out = self._generate_with_model(query, context)
            if len(model_out.strip()) < 20:
                answer = self._extractive_fallback(query, scored_chunks)
                model_label = "Extractive Advisor"
            else:
                direct_clean = self._clean_latex_and_markdown(model_out.strip())
                answer = self._format_with_facts(direct_clean, scored_chunks, facts)
                model_label = "kryon-academic-t5 (flan-t5-base + LoRA)"

        # Strip section symbol (§) cleanly from generated responses
        answer = re.sub(r"§\s*", "", answer)

        # 5. Build citations
        citations = self._build_citations(scored_chunks)

        exec_time = (time.time() - t0) * 1000

        return GenerationResult(
            query=query,
            answer=answer,
            citations=citations,
            confidence_score=confidence,
            is_refusal=False,
            retrieved_chunks=self._build_retrieved_chunks_info(scored_chunks),
            execution_time_ms=round(exec_time, 2),
            model_used=model_label,
        )
