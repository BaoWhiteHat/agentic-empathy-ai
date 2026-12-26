"""Local matched context-overload diagnostic on the frozen synthetic fixture."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from local_v3_common import BACKEND, BENCH, RESULTS, append, rows, sha, start_manifest, write_json
from local_v3_safe_runtime import local_safe_system, safe_sources
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BENCH))
from agent.context_v3 import select_hybrid_memory, format_memory, token_count
from agent.utility_router_v3 import UtilityRouterV3
from run_local_v3_b2 import graph_policy
from run_context_overload_v3_development import (CASES_PATH, CONDITIONS, build_history, history_pairs,
                                                 cap_context, build_prompt, normalize)

OUT = RESULTS / "local_v3_overload_20261215"
METHODS = ("recent", "graph_v1", "hybrid_fixed", "hybrid_utility")


def main():
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    if len(cases) != 12 or len({r["case_id"] for r in cases}) != 12:
        raise ValueError("Unexpected overload fixture")
    start_manifest(OUT / "manifest.json", [Path(__file__), CASES_PATH, *safe_sources(),
                   BENCH / "development/run_context_overload_v3_development.py",
                   BENCH / "development/run_local_v3_b2.py"],
                   {"designation": "12-case synthetic development diagnostic", "conditions": CONDITIONS,
                    "methods": METHODS, "memory_token_cap": 1200})
    prior = rows(OUT / "cases.jsonl")
    completed = {(r["case_id"], r["condition"]) for r in prior}
    if len(completed) != len(prior):
        raise ValueError("Duplicate overload checkpoints")
    system, encoder, client, safety = local_safe_system()
    try:
        for case in cases:
            query = case["query"]
            decision = safety.classify(query, "")
            screen_metrics = dict(safety.last_metrics)
            rag_text, qvec, relevance = "", None, 0.0
            if not decision.restricted:
                rag_text, qvec, relevance = system.knowledge.retrieve_examples_with_embedding(query, "neutral", 2)
                rag_text = rag_text[:3000]
            cache, vector_cache = {}, {}
            for condition in CONDITIONS:
                key = (case["case_id"], condition)
                if key in completed:
                    continue
                if decision.restricted:
                    arms = {name: {"response": "", "correct": False, "evidence_covered": False,
                                   "memory_tokens": 0, "calls": []} for name in METHODS}
                else:
                    pairs = history_pairs(build_history(case, condition))
                    missing = list(dict.fromkeys(u for u, _ in pairs if u not in vector_cache))
                    if missing:
                        vectors, _ = encoder.encode(missing, "query: ")
                        vector_cache.update(zip(missing, vectors))
                    turns = [{"record_id": str(i), "timestamp": float(i), "user_input": u, "assistant_response": a}
                             for i, (u, a) in enumerate(pairs)]
                    by_id = {r["record_id"]: r for r in turns}
                    records = [{"input": r["user_input"], "response": r["assistant_response"], "time": r["timestamp"],
                                "record_id": r["record_id"]} for r in reversed(turns)]
                    q = np.asarray(qvec, dtype=np.float32)
                    semantic = sorted(({**r, "similarity": max(0.0, min(1.0, (1 + float(vector_cache[r["input"]] @ q)) / 2))}
                                       for r in records), key=lambda r: (-r["similarity"], -r["time"]))[:80]
                    hybrid = select_hybrid_memory(query, records, semantic, limit=10, token_budget=1200)
                    graph_ids = graph_policy(query, turns, "neutral")
                    graph = [{"input": by_id[i]["user_input"], "response": by_id[i]["assistant_response"],
                              "time": by_id[i]["timestamp"], "record_id": i} for i in graph_ids]
                    selected = {"recent": cap_context(records), "graph_v1": cap_context(graph),
                                "hybrid_fixed": hybrid, "hybrid_utility": hybrid}
                    arms = {}
                    for name in METHODS:
                        memory = format_memory(selected[name])
                        route = UtilityRouterV3().decide(query, memory, emotion="neutral", rag_available=bool(rag_text),
                                                        rag_relevance=relevance) if name == "hybrid_utility" else None
                        if route and not route.memory:
                            memory = ""
                        rag = rag_text if (route.rag if route else bool(rag_text and relevance >= .55)) else ""
                        prompt = build_prompt(query, "neutral", memory, rag)
                        reused = prompt in cache
                        if not reused:
                            before = len(client.calls)
                            text = client.complete([{"role": "user", "content": prompt}], max_tokens=220)
                            cache[prompt] = (text, client.calls[before:])
                        text, calls = cache[prompt]
                        normalized = normalize(text)
                        correct = normalize(case["expected_answer"]) in normalized
                        if condition == "explicit_correction" and normalize(case["stale_answer"]) in normalized:
                            correct = False
                        covered = any(normalize(case["expected_answer"]) in normalize(r["input"] + " " + r["response"])
                                      for r in selected[name] if memory)
                        arms[name] = {"response": text, "correct": correct, "evidence_covered": covered,
                                      "memory_tokens": token_count(memory), "calls": calls, "reused": reused}
                append(OUT / "cases.jsonl", {"case_id": case["case_id"], "condition": condition,
                       "risk_type": decision.risk_type, "safety_metrics": screen_metrics, "arms": arms})
                completed.add(key)
            print(f"Overload {case['case_id']} complete", flush=True)
    finally:
        client.close()
    write_json(OUT / "completion.json", {"complete": len(completed) == 60, "case_conditions": len(completed),
               "sha256": sha(OUT / "cases.jsonl")})


if __name__ == "__main__":
    main()
