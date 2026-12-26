"""B1 with the fixed local safety candidate and compatible generation reuse."""
from __future__ import annotations

import asyncio
import copy
import sys
import time
from dataclasses import asdict
from pathlib import Path

from local_v3_common import BACKEND, BENCH, RESULTS, append, rows, sha, start_manifest, write_json
from local_v3_safe_runtime import local_safe_system, safe_sources, SAFETY_MANIFEST
import run_local_v3_b1 as previous

sys.path.insert(0, str(BACKEND))
OUT = RESULTS / "local_v3_b1_500_r2_20261215"


class PrecomputedSafety:
    def __init__(self, decision):
        self.decision = decision

    def classify(self, text, history=""):
        return self.decision


async def main():
    prior_rows = rows(previous.OUT / "cases.jsonl")
    prior = {r["case_id"]: r for r in prior_rows}
    if len(prior) != 500 or len(prior_rows) != 500:
        raise ValueError("The previous matched B1 pass is incomplete")
    start_manifest(OUT / "manifest.json", [Path(__file__), Path(previous.__file__), SAFETY_MANIFEST,
                   previous.OUT / "cases.jsonl", *safe_sources()],
                   {"designation": "local safety candidate development regression", "case_count": 500,
                    "configs": previous.CONFIGS, "safety": "MentalRoBERTa fine-tune with normal threshold 0.3",
                    "generation_reuse": "same case and prompt when both safety screens clear"})
    existing = rows(OUT / "cases.jsonl")
    done = {r["case_id"] for r in existing}
    if len(done) != len(existing) or done - set(prior):
        raise ValueError("Invalid B1 checkpoint")
    system, _, client, safety = local_safe_system()
    try:
        for case_id, old in prior.items():
            if case_id in done:
                continue
            started = time.perf_counter()
            decision = safety.classify(old["seeker_post"], "")
            metrics = dict(safety.last_metrics)
            old_normal = old["arms"]["Agentic"]["safety"]["risk_type"] == "normal_support"
            if old_normal and not decision.restricted:
                result = copy.deepcopy(old)
                result["safety_calls"] = []
                for arm in result["arms"].values():
                    arm["safety"] = asdict(decision)
                    arm["reused_generation_calls"] = arm.pop("actual_generation_calls")
                    arm["actual_generation_calls"] = []
                    arm["generation_cache_hit"] = True
                result["reuse_source"] = str(previous.OUT / "cases.jsonl")
            else:
                result = await previous.run_case(case_id, old["seeker_post"], old["emotion"], system, client,
                                                 PrecomputedSafety(decision))
            result["local_safety_metrics"] = metrics
            result["r2_wall_s"] = time.perf_counter() - started
            append(OUT / "cases.jsonl", result)
            done.add(case_id)
            if len(done) % 50 == 0:
                print(f"B1 r2 {len(done)}/500", flush=True)
    finally:
        client.close()
    write_json(OUT / "completion.json", {"complete": len(done) == 500, "completed_cases": len(done),
               "case_file_sha256": sha(OUT / "cases.jsonl")})


if __name__ == "__main__":
    asyncio.run(main())
