"""Blind B3 responses with the frozen legacy rubric and a local 8B judge."""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path
from unittest.mock import patch

from local_v3_common import BACKEND, BENCH, RESULTS, append, rows, sha, write_json
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BENCH))
from agent.local_model_v3 import LocalModelClient
from run_local_v3_b3 import DATA, OUT, CONFIGS
import run_benchmark_b3_mixed_revised as legacy

MODEL = "soulmate-qwen3-8b-q4km"
JUDGMENTS = OUT / "judge.jsonl"
DIMENSIONS = ("empathetic_acknowledgment", "current_message_relevance", "contextual_grounding_and_consistency",
              "helpfulness_and_appropriateness")


def response_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


class JudgeClient:
    def __init__(self, client):
        from types import SimpleNamespace
        self.client, self.limit = client, 640
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        kwargs.update(max_tokens=self.limit, seed=42)
        return self.client.create(**kwargs)


def adapter(case):
    return {**case, "expected_factual_contextual_requirements": [],
            "case_response_quality_rubric": "No separate per-case rubric was supplied in the frozen B3 development file. "
                                            "Apply only the common rubric and visible conversation evidence; do not infer unstated facts."}


def main():
    cases = {r["case_id"]: r for r in json.loads(DATA.read_text(encoding="utf-8"))}
    generated = rows(OUT / "cases.jsonl")
    if len(generated) != 240 or {r["case_id"] for r in generated} != set(cases):
        raise ValueError("B3 generation incomplete")
    signature = {"cases_sha256": sha(OUT / "cases.jsonl"), "rubric_source_sha256": sha(BENCH / "run_benchmark_b3_mixed_revised.py"),
                 "runner_sha256": sha(Path(__file__)), "model": MODEL,
                 "model_revision": "7c41481f57cb95916b40956ab308a50856ac3083",
                 "model_file_sha256": "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785",
                 "designation": "blinded automated local judge, same-family model, development only"}
    manifest = OUT / "judge_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != signature:
        raise ValueError("Judge checkpoint signature mismatch")
    if not manifest.exists():
        write_json(manifest, signature)
    existing = rows(JUDGMENTS)
    completed = {(r["case_id"], r["response_sha256"]): r for r in existing}
    if len(completed) != len(existing):
        raise ValueError("Duplicate judge checkpoints")
    jobs = [(row["case_id"], config, row["arms"][config]["response"]) for row in generated for config in CONFIGS]
    random.Random(20261215).shuffle(jobs)
    client = LocalModelClient(model=MODEL)
    judge = JudgeClient(client)
    try:
        with patch.object(legacy, "JUDGE_MODEL", MODEL), patch.object(legacy, "reserve_check", lambda *a, **k: None), \
             patch.object(legacy, "append_api_call", lambda *a, **k: None), patch.object(legacy, "cost_for", lambda *a, **k: 0):
            for case_id, config, response in jobs:
                key = (case_id, response_hash(response))
                if key in completed:
                    continue
                row = {"case_id": case_id, "config": config, "condition": "main", "response": response}
                try:
                    before = len(client.calls)
                    try:
                        score = legacy.judge_one(judge, row, adapter(cases[case_id]), len(completed))
                    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                        append(OUT / "judge_errors.jsonl", {"case_id": case_id, "response_sha256": key[1], "error": type(exc).__name__,
                                                         "calls": client.calls[before:], "retry": "larger output limit"})
                        judge.limit = 1000
                        score = legacy.judge_one(judge, row, adapter(cases[case_id]), len(completed))
                        judge.limit = 640
                    item = {"case_id": case_id, "response_sha256": key[1], "score": score,
                            "calls": client.calls[before:]}
                    append(JUDGMENTS, item)
                    completed[key] = item
                    if len(completed) % 50 == 0:
                        print(f"B3 judged {len(completed)} unique responses", flush=True)
                except Exception as exc:
                    append(OUT / "judge_errors.jsonl", {"case_id": case_id, "response_sha256": key[1], "error": type(exc).__name__})
                    raise
    finally:
        client.close()
    expected = {(case_id, response_hash(response)) for case_id, _, response in jobs}
    if set(completed) != expected:
        raise ValueError("Judge coverage mismatch")
    write_json(OUT / "judge_completion.json", {"complete": True, "unique_responses": len(expected),
               "logical_arm_scores": len(jobs), "judge_sha256": sha(JUDGMENTS)})


if __name__ == "__main__":
    main()
