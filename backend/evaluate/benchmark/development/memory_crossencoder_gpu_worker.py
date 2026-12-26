"""Persistent stdin/stdout cross-encoder worker for the development runner."""
from __future__ import annotations

import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.utils import logging as transformers_logging

transformers_logging.set_verbosity_error()

MINILM_ID = "cross-encoder/ms-marco-MiniLM-L6-v2"
MINILM_REVISION = "739bce82df32cacea8ff0edf73ab49ae315e5a5f"
BGE_ID = "BAAI/bge-reranker-v2-m3"
BGE_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"


def load_model(model_id: str, revision: str, device: str, half: bool):
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    kwargs = {"torch_dtype": torch.float16} if half and device.startswith("cuda") else {}
    model = AutoModelForSequenceClassification.from_pretrained(model_id, revision=revision, **kwargs)
    model.to(device).eval()
    return tokenizer, model


def score(tokenizer, model, question: str, documents: list[str], device: str) -> tuple[list[float], int, float]:
    total_tokens = 0
    scores: list[float] = []
    started = time.perf_counter()
    batch_size = 8 if device.startswith("cuda") else 4
    for start in range(0, len(documents), batch_size):
        docs = documents[start:start + batch_size]
        encoded = tokenizer(
            [question] * len(docs),
            docs,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        total_tokens += int(encoded["attention_mask"].sum().item())
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            logits = model(**encoded).logits.reshape(-1).float().cpu().tolist()
        scores.extend(float(value) for value in logits)
    return scores, total_tokens, round(time.perf_counter() - started, 6)


def main() -> None:
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        minilm_tokenizer, minilm_model = load_model(MINILM_ID, MINILM_REVISION, device, half=False)
        bge_tokenizer, bge_model = load_model(BGE_ID, BGE_REVISION, device, half=True)
        smoke_question = "Which activity does the user enjoy?"
        smoke_docs = ["User: I enjoy running every morning.", "User: The meeting moved to Tuesday."]
        for tokenizer, model in ((minilm_tokenizer, minilm_model), (bge_tokenizer, bge_model)):
            values, _, _ = score(tokenizer, model, smoke_question, smoke_docs, device)
            if len(values) != 2 or any(not torch.isfinite(torch.tensor(value)) for value in values):
                raise RuntimeError("Synthetic cross-encoder smoke check failed")
    except Exception as exc:
        print(json.dumps({"ready": False, "error": f"{type(exc).__name__}: {exc}"}), flush=True)
        return

    print(json.dumps({
        "ready": True,
        "device": device,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
        "minilm": {"id": MINILM_ID, "revision": MINILM_REVISION, "dtype": "float32"},
        "bge": {"id": BGE_ID, "revision": BGE_REVISION, "dtype": "float16" if device.startswith("cuda") else "float32"},
        "pair_max_length": 512,
        "synthetic_smoke_pairs_per_model": 2,
    }), flush=True)
    if "--smoke-only" in sys.argv:
        return

    for line in sys.stdin:
        if not line.strip():
            continue
        request = {}
        try:
            request = json.loads(line)
            if request.get("command") == "shutdown":
                break
            model_key = request.get("model")
            if model_key == "minilm":
                tokenizer, model = minilm_tokenizer, minilm_model
            elif model_key == "bge":
                tokenizer, model = bge_tokenizer, bge_model
            else:
                raise ValueError("Unknown model key")
            documents = request.get("documents")
            if not isinstance(documents, list) or any(not isinstance(value, str) for value in documents):
                raise ValueError("Documents must be a list of strings")
            values, token_count, elapsed = score(tokenizer, model, str(request.get("question") or ""), documents, device)
            print(json.dumps({
                "request_id": request.get("request_id"),
                "ok": True,
                "scores": values,
                "token_count": token_count,
                "latency_s": elapsed,
            }), flush=True)
        except Exception as exc:
            print(json.dumps({
                "request_id": request.get("request_id") if isinstance(request, dict) else None,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }), flush=True)


if __name__ == "__main__":
    main()
