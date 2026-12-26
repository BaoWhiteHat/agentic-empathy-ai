"""Pinned local E5/Qwen/Phi worker for matched B2 development comparisons."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers.utils import logging as transformers_logging

transformers_logging.set_verbosity_error()

MODELS = {
    "e5": {"id": "intfloat/e5-small-v2", "revision": "ffb93f3bd4047442299a41ebb6fa998a38507c52", "license": "MIT"},
    "qwen": {"id": "Qwen/Qwen3-4B-Instruct-2507", "revision": "cdbee75f17c01a7cc42f958dc650907174af0554", "license": "Apache-2.0"},
    "phi": {"id": "microsoft/Phi-4-mini-instruct", "revision": "cfbefacb99257ffa30c83adab238a50856ac3083", "license": "MIT"},
}


class Worker:
    def __init__(self, mode: str):
        self.mode = mode
        self.identity = MODELS[mode]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        started = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.identity["id"], revision=self.identity["revision"], trust_remote_code=False
        )
        if mode == "e5":
            self.model = AutoModel.from_pretrained(
                self.identity["id"], revision=self.identity["revision"],
                dtype=torch.float16 if self.device == "cuda" else torch.float32,
                trust_remote_code=False,
            ).to(self.device).eval()
        else:
            quant = None
            if self.device == "cuda":
                quant = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
                )
            self.model = AutoModelForCausalLM.from_pretrained(
                self.identity["id"], revision=self.identity["revision"],
                device_map="auto", quantization_config=quant,
                dtype=torch.float16 if self.device == "cuda" else torch.float32,
                trust_remote_code=False,
            ).eval()
        self.load_seconds = round(time.perf_counter() - started, 3)

    def embed_texts(self, texts: list[str], prefix: str) -> tuple[np.ndarray, int]:
        vectors, token_count = [], 0
        for start in range(0, len(texts), 32):
            batch = self.tokenizer(
                [prefix + value for value in texts[start:start + 32]],
                padding=True, truncation=True, max_length=512, return_tensors="pt",
            )
            token_count += int(batch["attention_mask"].sum().item())
            batch = {key: value.to(self.device) for key, value in batch.items()}
            with torch.inference_mode():
                hidden = self.model(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
                pooled = F.normalize(pooled.float(), p=2, dim=1)
            vectors.extend(pooled.cpu().numpy().astype(np.float32))
        return np.asarray(vectors, dtype=np.float32), token_count

    def embed_history(self, question: str, documents: list[str]) -> dict:
        if self.mode != "e5":
            raise ValueError("embed_history requires e5 mode")
        started = time.perf_counter()
        qvec, qtokens = self.embed_texts([question], "query: ")
        owner_indices, chunks, counts = [], [], []
        for owner, document in enumerate(documents):
            ids = self.tokenizer(document, add_special_tokens=False)["input_ids"]
            window, overlap = 480, 96
            pieces = []
            if len(ids) <= window:
                pieces = [document]
            else:
                offset = 0
                while offset < len(ids):
                    end = min(offset + window, len(ids))
                    pieces.append(self.tokenizer.decode(ids[offset:end], skip_special_tokens=True))
                    if end == len(ids):
                        break
                    offset = end - overlap
            chunks.extend(pieces)
            owner_indices.extend([owner] * len(pieces))
            counts.append(len(pieces))
        vectors, ptokens = self.embed_texts(chunks, "passage: ")
        by_turn: list[list[list[float]]] = [[] for _ in documents]
        for owner, vector in zip(owner_indices, vectors):
            by_turn[owner].append(vector.tolist())
        if self.device == "cuda":
            torch.cuda.synchronize()
        return {
            "query_vector": qvec[0].tolist(), "turn_vectors": by_turn, "chunks_per_turn": counts,
            "input_tokens": qtokens + ptokens, "latency_s": round(time.perf_counter() - started, 6),
            "model": self.identity["id"], "revision": self.identity["revision"],
        }

    def encode_queries(self, queries: list[str]) -> dict:
        if self.mode != "e5":
            raise ValueError("encode_queries requires e5 mode")
        started = time.perf_counter()
        vectors, tokens = self.embed_texts(queries, "query: ")
        if self.device == "cuda":
            torch.cuda.synchronize()
        return {
            "vectors": vectors.tolist(), "input_tokens": tokens,
            "latency_s": round(time.perf_counter() - started, 6),
            "model": self.identity["id"], "revision": self.identity["revision"],
        }

    def truncate_texts(self, texts: list[str], max_tokens: int) -> dict:
        if self.mode not in {"qwen", "phi"}:
            raise ValueError("truncate_texts requires qwen or phi mode")
        truncated, counts = [], []
        for text in texts:
            ids = self.tokenizer(str(text), add_special_tokens=False)["input_ids"]
            counts.append(min(len(ids), max_tokens))
            truncated.append(
                str(text) if len(ids) <= max_tokens else self.tokenizer.decode(ids[:max_tokens], skip_special_tokens=True)
            )
        return {"texts": truncated, "token_counts": counts, "max_tokens_each": max_tokens}

    def generate(self, messages: list[dict], max_new_tokens: int) -> dict:
        if self.mode not in {"qwen", "phi"}:
            raise ValueError("generate requires qwen or phi mode")
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
        ).to(self.model.device)
        input_tokens = int(inputs["input_ids"].shape[-1])
        if input_tokens > 8192:
            raise ValueError(f"Prompt exceeds 8,192-token local limit: {input_tokens}")
        started = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                use_cache=True, pad_token_id=self.tokenizer.eos_token_id,
            )
        if self.device == "cuda":
            torch.cuda.synchronize()
        completion = output[0, input_tokens:]
        return {
            "text": self.tokenizer.decode(completion, skip_special_tokens=True).strip(),
            "input_tokens": input_tokens, "output_tokens": int(completion.shape[-1]),
            "latency_s": round(time.perf_counter() - started, 6),
            "model": self.identity["id"], "revision": self.identity["revision"],
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    try:
        worker = Worker(args.model)
    except Exception as exc:
        print(json.dumps({"ready": False, "error": f"{type(exc).__name__}: {exc}"}), flush=True)
        return
    print(json.dumps({
        "ready": True, "mode": args.model, **worker.identity, "device": worker.device,
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if worker.device == "cuda" else None,
        "quantization": "NF4 4-bit double-quant" if args.model in {"qwen", "phi"} and worker.device == "cuda" else "none",
        "load_seconds": worker.load_seconds,
    }), flush=True)
    for line in sys.stdin:
        if not line.strip():
            continue
        request = {}
        try:
            request = json.loads(line)
            if request.get("command") == "shutdown":
                break
            operation = request.get("operation")
            if operation == "embed_history":
                result = worker.embed_history(str(request.get("question") or ""), request.get("documents") or [])
            elif operation == "encode_queries":
                result = worker.encode_queries(request.get("queries") or [])
            elif operation == "truncate_texts":
                result = worker.truncate_texts(request.get("texts") or [], int(request.get("max_tokens") or 256))
            elif operation == "generate":
                result = worker.generate(request.get("messages") or [], int(request.get("max_new_tokens") or 128))
            else:
                raise ValueError("Unknown local-model operation")
            print(json.dumps({"request_id": request.get("request_id"), "ok": True, **result}), flush=True)
        except Exception as exc:
            print(json.dumps({
                "request_id": request.get("request_id") if isinstance(request, dict) else None,
                "ok": False, "error": f"{type(exc).__name__}: {exc}",
            }), flush=True)


if __name__ == "__main__":
    main()
