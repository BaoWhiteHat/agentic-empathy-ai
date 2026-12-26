"""Shared checkpoint and local runtime utilities for research-v3 validation."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[4]
BACKEND = ROOT / "backend"
BENCH = BACKEND / "evaluate/benchmark"
RESULTS = BENCH / "results/phase5_refinement"
INDEX = RESULTS / "local_v3_e5_index_20261215"
PROTOCOL = Path(__file__).with_name("local_v3_validation_protocol.md")
MODEL_HASH = "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def append(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def rows(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def fingerprint(paths):
    return {str(Path(p).relative_to(ROOT)): sha(p) for p in paths}


class CachedKnowledge:
    def __init__(self, knowledge):
        self.knowledge = knowledge
        self.cache = {}

    def retrieve_examples_with_embedding(self, query, emotion, k=3):
        key = (query, emotion, k)
        if key not in self.cache:
            self.cache[key] = self.knowledge.retrieve_examples_with_embedding(query, emotion, k)
        return self.cache[key]


class CachedDialogue:
    """Reuse only byte-identical prompts within one deterministic case."""
    def __init__(self, client):
        from agent.local_model_v3 import LocalDialogue
        self.delegate = LocalDialogue(client)
        self.llm = self
        self.cache = {}
        self.last_hit = False

    def reset(self):
        self.cache.clear()

    def bind(self, *, max_tokens):
        delegate = self.delegate.bind(max_tokens=max_tokens)
        parent = self

        class Bound:
            def invoke(self, prompt):
                key = (max_tokens, prompt)
                parent.last_hit = key in parent.cache
                if key not in parent.cache:
                    parent.cache[key] = delegate.invoke(prompt)
                return parent.cache[key]
        return Bound()


class SafePolicy:
    @staticmethod
    def immediate_response(risk_type, text, emotion):
        return ("I’m sorry this feels so heavy. Are you in immediate danger right now? "
                "If you might act on these thoughts, contact local emergency services or a crisis service now, "
                "and if possible reach someone you trust to stay with you.")


def local_system():
    from agent.local_knowledge_v3 import LocalE5Encoder, LocalKnowledgeAgentV3
    from agent.local_model_v3 import LocalModelClient, MODEL
    from agent.safety_v3 import SafetyV3
    encoder = LocalE5Encoder()
    knowledge = CachedKnowledge(LocalKnowledgeAgentV3(INDEX, encoder))
    client = LocalModelClient()
    dialogue = CachedDialogue(client)
    system = SimpleNamespace(knowledge=knowledge, dialogue=dialogue, memory=None,
                             safety=SimpleNamespace(policy=SafePolicy()))
    return system, encoder, client, SafetyV3(client, MODEL)


def common_sources():
    return [PROTOCOL, Path(__file__), BACKEND / "agent/local_model_v3.py",
            BACKEND / "agent/local_knowledge_v3.py", BACKEND / "agent/context_v3.py",
            BACKEND / "agent/safety_v3.py", BACKEND / "agent/utility_router_v3.py",
            BACKEND / "agent/fixed_full_context_router_v3.py", BACKEND / "agent/style_profile_v3.py",
            BACKEND / "core/engine_v3.py", INDEX / "manifest.json"]


def start_manifest(path, sources, extra):
    hashes = fingerprint([*common_sources(), *sources])
    expected = {"source_hashes": hashes, "generator": "Qwen/Qwen3-4B-GGUF Q4_K_M",
                "model_file_sha256": MODEL_HASH, "encoder": "intfloat/e5-small-v2",
                "generation_settings": {"temperature": 0, "seed": 42, "thinking": "off", "max_tokens": 220},
                "api_expenditure_usd": 0, **extra}
    expected = json.loads(json.dumps(expected))
    if path.exists():
        prior = json.loads(path.read_text(encoding="utf-8"))
        if prior != expected:
            raise ValueError("Source or protocol changed since the run began")
    else:
        write_json(path, expected)
    return expected
