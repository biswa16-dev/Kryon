"""Stateless INT8 CTranslate2 inference API for kryon-academic-t5 on Vercel Fluid Compute (2 GB RAM)."""

import os
import threading
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import ctranslate2
import httpx
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from tokenizers import Tokenizer

HF_MODEL_REPO = os.getenv("HF_MODEL_REPO", "biswa-16/kryon-academic-t5").strip()
REMOTE_API_KEY = (os.getenv("REMOTE_MODEL_TOKEN") or os.getenv("SPACE_API_KEY") or "").strip()
CT2_CACHE_DIR = Path(os.getenv("CT2_CACHE_DIR", "/tmp/kryon_ct2_model"))

app = FastAPI(title="Kryon Academic T5 Inference (Vercel)", version="1.0.0")

_load_lock = threading.Lock()
_infer_lock = threading.Lock()
_tokenizer: Optional[Tokenizer] = None
_translator: Optional[ctranslate2.Translator] = None
_load_error: Optional[str] = None


class GenerateRequest(BaseModel):
    query: str
    context: str
    max_new_tokens: int = Field(default=160, ge=24, le=300)
    num_beams: int = Field(default=2, ge=1, le=4)


def _download_ct2_files(cache_dir: Path) -> Tuple[Path, Path]:
    """Stream INT8 CTranslate2 artifacts from Hugging Face Hub into /tmp."""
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
        url = f"https://huggingface.co/{HF_MODEL_REPO}/resolve/main/{rel}"
        with httpx.stream("GET", url, headers=headers, follow_redirects=True, timeout=60.0) as resp:
            resp.raise_for_status()
            with open(part, "wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                    fh.write(chunk)
        os.replace(part, dest)

    return cache_dir / "ct2-int8", cache_dir / "tokenizer.json"


def _ensure_model_loaded() -> None:
    """Thread-safe lazy loader so weights initialize once per warm Fluid instance."""
    global _tokenizer, _translator, _load_error
    if _translator is not None and _tokenizer is not None:
        return

    with _load_lock:
        if _translator is not None and _tokenizer is not None:
            return
        try:
            ct2_dir, tok_path = _download_ct2_files(CT2_CACHE_DIR)
            tok = Tokenizer.from_file(str(tok_path))
            tok.no_padding()
            tok.enable_truncation(max_length=340)
            translator = ctranslate2.Translator(
                str(ct2_dir),
                device="cpu",
                compute_type="int8",
                intra_threads=1,
                inter_threads=1,
            )
            _tokenizer = tok
            _translator = translator
            _load_error = None
        except Exception as exc:
            _load_error = str(exc)
            raise


def _verify_auth(authorization: Optional[str]) -> None:
    if not REMOTE_API_KEY:
        return
    if (authorization or "").strip() != f"Bearer {REMOTE_API_KEY}":
        raise HTTPException(status_code=401, detail="Unauthorized inference request.")


@app.get("/")
@app.get("/health")
def health(load: int = 0):
    """Return status; pass ?load=1 to pre-download and warm model weights into RAM."""
    if load:
        try:
            _ensure_model_loaded()
        except Exception as exc:
            return {
                "status": "error",
                "model_repo": HF_MODEL_REPO,
                "loaded": False,
                "error": str(exc),
            }

    loaded = _translator is not None and _tokenizer is not None
    return {
        "status": "healthy" if loaded else ("error" if _load_error else "cold"),
        "model_repo": HF_MODEL_REPO,
        "loaded": loaded,
        "error": _load_error,
    }


@app.post("/generate")
def generate(req: GenerateRequest, authorization: Optional[str] = Header(default=None)):
    """Run grounded answer generation using INT8 CTranslate2 kryon-academic-t5."""
    _verify_auth(authorization)

    query = req.query.strip()
    context = req.context.strip()
    if not query or not context:
        raise HTTPException(status_code=400, detail="Both query and context are required.")

    try:
        _ensure_model_loaded()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Model initialization failed: {exc}")

    t0 = time.time()
    prompt = (
        "Answer the following academic question based on the given context.\n\n"
        f"Context: {context}\n\n"
        f"Question: {query}\n\n"
        "Answer:"
    )

    tokens = _tokenizer.encode(prompt).tokens
    with _infer_lock:
        out = _translator.translate_batch(
            [tokens],
            beam_size=req.num_beams,
            max_decoding_length=req.max_new_tokens,
            no_repeat_ngram_size=3,
            length_penalty=1.0 if req.num_beams == 1 else 1.2,
        )

    hyp_tokens = out[0].hypotheses[0]
    hyp_ids = [
        tid
        for t in hyp_tokens
        for tid in (_tokenizer.token_to_id(t),)
        if tid is not None
    ]
    answer = _tokenizer.decode(hyp_ids, skip_special_tokens=True).strip()
    return {
        "answer": answer,
        "model": f"kryon-academic-t5 ({HF_MODEL_REPO})",
        "latency_ms": round((time.time() - t0) * 1000, 2),
    }
