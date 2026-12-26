"""Loopback-only model adapter for the separately versioned research runtime."""
from __future__ import annotations

import time
from types import SimpleNamespace
from urllib.parse import urlparse

from openai import OpenAI

MODEL = "soulmate-qwen3-4b-q4km"
BASE_URL = "http://127.0.0.1:8931/v1"


class LocalModelClient:
    """OpenAI-compatible local inference with per-call usage accounting."""
    def __init__(self, base_url=BASE_URL, model=MODEL):
        if urlparse(base_url).hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("Research model endpoint must be loopback")
        self.model = model
        self.client = OpenAI(base_url=base_url, api_key="local-research", timeout=180, max_retries=0)
        self.calls = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        started = time.perf_counter()
        response = self.client.chat.completions.create(**kwargs)
        usage = response.usage
        self.calls.append({"model": response.model, "input_tokens": getattr(usage, "prompt_tokens", 0),
                           "output_tokens": getattr(usage, "completion_tokens", 0),
                           "latency_s": time.perf_counter() - started,
                           "finish_reason": response.choices[0].finish_reason})
        return response

    def complete(self, messages, max_tokens=220, **kwargs):
        return self.create(model=self.model, messages=messages, temperature=0, seed=42,
                           max_tokens=max_tokens, **kwargs).choices[0].message.content or ""

    def close(self):
        self.client.close()


class LocalDialogue:
    def __init__(self, client):
        self.client = client
        self.limit = 220

    def bind(self, *, max_tokens):
        bound = LocalDialogue(self.client)
        bound.limit = max_tokens
        return bound

    def invoke(self, prompt):
        text = self.client.complete([{"role": "user", "content": prompt}], max_tokens=self.limit)
        call = self.client.calls[-1]
        return SimpleNamespace(content=text, usage_metadata={"input_tokens": call["input_tokens"],
                               "output_tokens": call["output_tokens"],
                               "total_tokens": call["input_tokens"] + call["output_tokens"]},
                               response_metadata={"model_name": call["model"]})
