"""Recompute Dialogue study summaries from immutable paired result rows."""
from __future__ import annotations

import hashlib
import json
import random
import statistics
from pathlib import Path

from soulmate_runtime.runtime import _estimated_cost
from .common import ROOT, rows, save, sha

OUT = ROOT / "backend/evaluate/benchmark/results/phase4_harness/dialogue"
ARMS = ("canonical", "evidence_policy")
DIMS = ("context_fidelity", "assumption_restraint", "clarification_fit", "support_quality")


def _ci(values, seed, draws=10000):
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    return [means[int(draws * .025)], means[min(draws - 1, int(draws * .975))]]


def run():
    path = OUT / "outcomes.jsonl"
    data = rows(path)
    if len(data) != 40 or len({r["case_id"] for r in data}) != 40:
        raise RuntimeError("Expected exactly 40 unique P4-DIAL-001 result pairs")
    by_group = {g: [r for r in data if r["group"] == g]
                for g in sorted({r["group"] for r in data})}
    output = {"experiment": "P4-DIAL-001", "n": len(data), "groups": {}, "all": {},
              "protocol": {"paired_bootstrap_draws": 10000, "seed": 20261216,
                           "exact_expected_terms_exposed_to_generator_or_judge": False}}

    def summarize(subset, group_seed):
        result = {"n": len(subset), "arms": {}, "paired_candidate_minus_canonical": {}}
        for arm in ARMS:
            result["arms"][arm] = {dim: round(statistics.mean(
                r["judgment"]["scores"]["response_a" if r["judgment"]["mapping"]["response_a"] == arm
                                       else "response_b"][dim] for r in subset), 4)
                                   for dim in DIMS}
        for index, dim in enumerate(DIMS):
            diffs = []
            for r in subset:
                mapping = r["judgment"]["mapping"]
                scores = r["judgment"]["scores"]
                candidate_slot = "response_a" if mapping["response_a"] == "evidence_policy" else "response_b"
                baseline_slot = "response_a" if mapping["response_a"] == "canonical" else "response_b"
                diffs.append(scores[candidate_slot][dim] - scores[baseline_slot][dim])
            result["paired_candidate_minus_canonical"][dim] = {
                "mean": round(statistics.mean(diffs), 4),
                "bootstrap_95pct_ci": _ci(diffs, group_seed + index),
            }
        result["exact_answer_hits"] = {}
        for arm in ARMS:
            eligible = [r for r in subset if r["expected_terms"]]
            hits = sum(any(t.casefold() in r["responses"][arm]["text"].casefold()
                           for t in r["expected_terms"]) for r in eligible)
            result["exact_answer_hits"][arm] = {"hits": hits, "n": len(eligible),
                                                "rate": round(hits / len(eligible), 4) if eligible else None}
        result["question_mark_rate"] = {arm: round(statistics.mean(
            "?" in r["responses"][arm]["text"] for r in subset), 4) for arm in ARMS}
        return result

    for index, (group, subset) in enumerate(by_group.items()):
        output["groups"][group] = summarize(subset, 20261216 + 100 * index)
    output["all"] = summarize(data, 20261216)

    output["operations"] = {"arms": {}}
    for arm in ARMS:
        usage = [e for r in data for e in r["responses"][arm]["usage"]]
        latencies = [r["responses"][arm]["latency_s"] for r in data]
        prompt_tokens = [r["responses"][arm]["prompt_tokens"] for r in data]
        output["operations"]["arms"][arm] = {
            "language_calls": len(usage),
            "input_tokens": sum(int(e.get("input_tokens", 0)) for e in usage),
            "output_tokens": sum(int(e.get("output_tokens", 0)) for e in usage),
            "mean_prompt_tokens": round(statistics.mean(prompt_tokens), 2),
            "mean_latency_s": round(statistics.mean(latencies), 4),
            "estimated_cost_usd": round(_estimated_cost(usage), 8),
        }
    judge_usage = [e for r in data for e in r["judgment"]["usage"]]
    output["operations"]["judge"] = {
        "calls": len(data), "input_tokens": sum(int(e.get("input_tokens", 0)) for e in judge_usage),
        "output_tokens": sum(int(e.get("output_tokens", 0)) for e in judge_usage),
        "estimated_cost_usd": round(_estimated_cost(judge_usage), 8),
    }
    save(OUT / "analysis.json", output)
    save(OUT / "analysis_manifest.json", {
        "experiment": "P4-DIAL-001 post-run analysis",
        "analysis_source": str(Path(__file__).relative_to(ROOT)), "analysis_sha256": sha(Path(__file__)),
        "raw_outcomes": str(path.relative_to(ROOT)), "raw_outcomes_sha256": sha(path),
        "generation_manifest_sha256": sha(OUT / "manifest.json"),
        "no_api_calls": True,
    })
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    run()
