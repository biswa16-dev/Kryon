"""Dedicated Hugging Face Space inference API for kryon-academic-t5."""

import os
import threading
import time
from typing import Optional

os.environ.setdefault("HF_HOME", "/tmp/huggingface")

import torch
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

HF_MODEL_REPO = os.getenv("HF_MODEL_REPO", "biswa-16/kryon-academic-t5").strip()
SPACE_API_KEY = os.getenv("SPACE_API_KEY", "").strip()

app = FastAPI(title="Kryon Academic T5 Inference API", version="1.0.0")

_lock = threading.Lock()
_ready_event = threading.Event()
_tokenizer = None
_model = None
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_load_error: Optional[str] = None


class GenerateRequest(BaseModel):
    query: str
    context: str
    max_new_tokens: int = Field(default=220, ge=32, le=400)
    num_beams: int = Field(default=4, ge=1, le=6)


def _load_model_worker() -> None:
    """Download and load the fine-tuned seq2seq model from Hugging Face Hub."""
    global _tokenizer, _model, _load_error
    if not HF_MODEL_REPO:
        _load_error = "HF_MODEL_REPO environment variable is not set."
        _ready_event.set()
        return

    try:
        print(f"[HF Space] Loading model from {HF_MODEL_REPO} onto {_device}...")
        token = os.getenv("HF_TOKEN") or None
        tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_REPO, token=token)
        model = AutoModelForSeq2SeqLM.from_pretrained(HF_MODEL_REPO, token=token)
        model.to(_device)
        model.eval()
        with _lock:
            _tokenizer = tokenizer
            _model = model
            _load_error = None
        print(f"[HF Space] Model {HF_MODEL_REPO} ready.")
    except Exception as exc:
        _load_error = str(exc)
        print(f"[HF Space] Model load failed: {exc}")
    finally:
        _ready_event.set()


@app.on_event("startup")
def startup_event() -> None:
    """Begin loading weights asynchronously so the Space health port binds immediately."""
    thread = threading.Thread(target=_load_model_worker, daemon=True)
    thread.start()


def _verify_auth(authorization: Optional[str]) -> None:
    """Enforce optional bearer key when SPACE_API_KEY is configured."""
    if not SPACE_API_KEY:
        return
    expected = f"Bearer {SPACE_API_KEY}"
    if (authorization or "").strip() != expected:
        raise HTTPException(status_code=401, detail="Unauthorized inference request.")


@app.get("/")
@app.get("/health")
def health():
    """Health endpoint for Space readiness probes and backend warm-up pings."""
    loaded = _model is not None and _tokenizer is not None
    return {
        "status": "healthy" if loaded else ("error" if _load_error else "loading"),
        "model_repo": HF_MODEL_REPO,
        "loaded": loaded,
        "device": str(_device),
        "error": _load_error,
    }


@app.post("/generate")
def generate(req: GenerateRequest, authorization: Optional[str] = Header(default=None)):
    """Run grounded academic answer synthesis with kryon-academic-t5."""
    _verify_auth(authorization)

    if not _ready_event.is_set():
        _ready_event.wait(timeout=30.0)

    if _model is None or _tokenizer is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model not ready: {_load_error or 'still loading'}",
        )

    query = req.query.strip()
    context = req.context.strip()
    if not query or not context:
        raise HTTPException(status_code=400, detail="Both query and context are required.")

    t0 = time.time()
    prompt = (
        "Answer the following academic question based on the given context.\n\n"
        f"Context: {context}\n\n"
        f"Question: {query}\n\n"
        "Answer:"
    )

    inputs = _tokenizer(
        prompt,
        max_length=512,
        truncation=True,
        return_tensors="pt",
    ).to(_device)

    with torch.no_grad():
        outputs = _model.generate(
            **inputs,
            max_new_tokens=req.max_new_tokens,
            num_beams=req.num_beams,
            early_stopping=True,
            no_repeat_ngram_size=3,
            length_penalty=1.2,
            do_sample=False,
        )

    answer = _tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    latency_ms = round((time.time() - t0) * 1000, 2)
    return {
        "answer": answer,
        "model": f"kryon-academic-t5 ({HF_MODEL_REPO})",
        "latency_ms": latency_ms,
    }
