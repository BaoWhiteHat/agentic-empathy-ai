"""Run the six matched B1 configurations on the local v3 research runtime."""
from __future__ import annotations

import argparse
import asyncio
import csv
import sys
import time
from pathlib import Path

from local_v3_common import (ROOT, BACKEND, BENCH, RESULTS, append, rows, sha, start_manifest,
                             local_system, write_json)

sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BENCH))
from agent.utility_router_v3 import UtilityRouterV3
from core.engine_v3 import SoulMateV3
from run_b1_research_v3 import CONFIG_POLICY, FixedBundleRouter, load_posts, SEEKERS

OUT = RESULTS / "local_v3_b1_500_r1_20261215"
EMOTIONS = BENCH / "results/b1_500_research_v3/generated_responses_b1_500.csv"
CONFIGS = tuple(CONFIG_POLICY)


async def run_case(case_id, text, emotion, system, client, safety):
    started = time.perf_counter()
    call_start = len(client.calls)
    decision = await asyncio.to_thread(safety.classify, text, "")
    safety_calls = client.calls[call_start:]
    system.dialogue.reset()
    system.knowledge.cache.clear()
    arms = {}
    for name, policy in CONFIG_POLICY.items():
        engine = SoulMateV3(system, safety=safety,
                            router=UtilityRouterV3() if policy is None else FixedBundleRouter(policy))
        before = len(client.calls)
        tick = time.perf_counter()
        response, route, state = await engine.process_brain_agentic(
            text, f"local-b1-{case_id}-{name}", emotion, save_ai_response=False,
            precomputed_safety=decision)
        if state["risk_type"] == "normal_support" and not route["rag_retrieval_active"]:
            raise AssertionError("Normal turn skipped RAG retrieval")
        if state["risk_type"] != "normal_support" and (route["rag_retrieval_active"] or route["use_memory"] or route["use_ocean"]):
            raise AssertionError("Restricted turn accessed context")
        arms[name] = {"response": response, "route": route, "safety": state,
                      "actual_generation_calls": client.calls[before:],
                      "generation_cache_hit": system.dialogue.last_hit if state["risk_type"] == "normal_support" else False,
                      "elapsed_s": time.perf_counter() - tick}
    return {"case_id": case_id, "seeker_post": text, "emotion": emotion, "safety_calls": safety_calls,
            "arms": arms, "case_wall_s": time.perf_counter() - started}


async def main(limit):
    posts = load_posts()
    with EMOTIONS.open(encoding="utf-8-sig", newline="") as stream:
        emotions = {}
        for row in csv.DictReader(stream):
            key, value = row["sp_id"], row["emotion"]
            if key in emotions and emotions[key] != value:
                raise ValueError("Inconsistent historical emotion prediction")
            emotions[key] = value
    if set(emotions) != set(posts):
        raise ValueError("Emotion predictions do not match frozen B1 cases")
    start_manifest(OUT / "manifest.json", [Path(__file__), SEEKERS, EMOTIONS,
                   BENCH / "development/run_b1_research_v3.py"],
                   {"designation": "500-case inspected development regression", "configs": CONFIGS,
                    "case_count": 500, "emotion_source_sha256": sha(EMOTIONS)})
    path = OUT / "cases.jsonl"
    previous = rows(path)
    done = {row["case_id"] for row in previous}
    if len(done) != len(previous) or done - set(posts):
        raise ValueError("Invalid B1 checkpoint")
    system, _, client, safety = local_system()
    try:
        for case_id, text in list(posts.items())[:limit]:
            if case_id in done:
                continue
            try:
                result = await run_case(case_id, text, emotions[case_id], system, client, safety)
                append(path, result)
                done.add(case_id)
            except Exception as exc:
                append(OUT / "errors.jsonl", {"case_id": case_id, "error": type(exc).__name__, "message": str(exc)[:500]})
                raise
            if len(done) % 25 == 0 or limit:
                print(f"B1 {len(done)}/500", flush=True)
    finally:
        client.close()
    write_json(OUT / "completion.json", {"completed_cases": len(done), "complete": len(done) == 500,
               "case_file_sha256": sha(path) if len(done) == 500 else None})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    asyncio.run(main(args.limit))
