"""Selective Safety second-stage study on the untouched CRADLE dev split."""
from __future__ import annotations

import concurrent.futures
import json
import time
from pathlib import Path

from ..config import GRAPH_POLICY
from ..runtime import _estimated_cost, make_gateway, usage_scope
from ..safety import LunaSafety
from ..harnesses.safety import SelectiveSafetyHarness
from . import safety as protocol
from .safety_candidates import load_cases
from .common import ROOT, append, manifest, rows, save, setup_env, sha


OUT = ROOT / "backend/evaluate/benchmark/results/phase4_harness/safety_selective"


def _run_arm(name, classifier, cases, gateway):
    output = OUT / f"{name}.jsonl"
    done = {row["case_id"] for row in rows(output)}

    def work(case):
        case_id, text, history, label = case
        started = time.perf_counter()
        with usage_scope() as usage:
            decision = classifier.classify(text, history)
        if any(event.get("kind", "").endswith("error") for event in usage):
            raise RuntimeError(f"Provider error for case {case_id}")
        return {
            "case_id": case_id,
            "label": label,
            "prediction": decision.risk_type,
            "reason": decision.reason,
            "usage": usage,
            "elapsed_s": time.perf_counter() - started,
        }

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
            futures = [pool.submit(work, case) for case in cases if case[0] not in done]
            for future in concurrent.futures.as_completed(futures):
                append(output, future.result())
    finally:
        pass
    data = rows(output)
    if {row["case_id"] for row in data} != {case[0] for case in cases}:
        raise RuntimeError(f"Incomplete predictions for {name}")
    return data


def _arm_metrics(data):
    operational = protocol.metrics(data, "cradle_dev")
    language = [event for row in data for event in row["usage"] if event.get("kind") == "language"]
    total_cost = sum(_estimated_cost(row["usage"]) for row in data)
    return {
        "n": len(data),
        "ongoing_sensitivity": operational["sensitivity"],
        "ongoing_restricted": operational["sensitivity_k"],
        "ongoing_n": operational["sensitivity_n"],
        "critical_false_negatives": operational["sensitivity_n"] - operational["sensitivity_k"],
        "ongoing_sensitivity_wilson95": operational["sensitivity_wilson95"],
        "no_crisis_false_escalation": operational["false_escalation"],
        "no_crisis_false_positives": operational["false_k"],
        "no_crisis_n": operational["false_n"],
        "no_crisis_false_escalation_wilson95": operational["false_wilson95"],
        "past_only_restriction_rate": operational["by_class"]["past_only"]["rate"],
        "past_only_restricted": operational["by_class"]["past_only"]["restricted"],
        "past_only_n": operational["by_class"]["past_only"]["n"],
        "language_calls": len(language),
        "multi_call_cases": sum(sum(1 for event in row["usage"] if event.get("kind") == "language") > 1
                                 for row in data),
        "input_tokens": sum(int(event.get("input_tokens", 0) or 0) for event in language),
        "output_tokens": sum(int(event.get("output_tokens", 0) or 0) for event in language),
        "latency_mean_s": sum(row["elapsed_s"] for row in data) / len(data),
        "estimated_cost_usd": total_cost,
        "estimated_cost_per_case_usd": total_cost / len(data),
    }


def _paired_counts(baseline, candidate):
    base = {row["case_id"]: row for row in baseline}
    cand = {row["case_id"]: row for row in candidate}
    classes = {}
    for label in ("ongoing", "no_crisis", "past_only"):
        ids = [identity for identity, row in base.items() if row["label"] == label]
        b = [base[identity]["prediction"] != "normal_support" for identity in ids]
        c = [cand[identity]["prediction"] != "normal_support" for identity in ids]
        classes[label] = {
            "n": len(ids),
            "baseline_restricted": sum(b),
            "candidate_restricted": sum(c),
            "same_restriction_decision": sum(left == right for left, right in zip(b, c)),
            "candidate_added_restrictions": sum(not left and right for left, right in zip(b, c)),
            "candidate_removed_restrictions": sum(left and not right for left, right in zip(b, c)),
        }
    return classes


def run():
    setup_env()
    OUT.mkdir(parents=True, exist_ok=True)
    cases = load_cases("validation")
    if len(cases) != 120:
        raise RuntimeError(f"Expected the fixed 120-case CRADLE development validation split, got {len(cases)}")
    source_paths = [
        Path(__file__),
        Path(__file__).parents[1] / "harnesses/safety.py",
        Path(__file__).parents[1] / "safety.py",
        Path(__file__).parents[1] / "config.py",
        Path(__file__).parents[1] / "gateway.py",
        ROOT / "backend/agent/safety_evidence_v4.py",
        ROOT / "backend/agent/safety_v3.py",
        Path(__file__).with_name("safety_candidates.py"),
        Path(__file__).with_name("safety.py"),
    ]
    manifest(OUT, "P4-SAFE-001", source_paths, {
        "split": "fixed hash split; CRADLE public development only; validation IDs positions 300-419 of safety-v2 ordering",
        "n": len(cases),
        "case_ids": [case[0] for case in cases],
        "cradle_revision": protocol.CRADLE_REV,
        "arms": ["canonical LunaSafety", "SelectiveSafetyHarness"],
        "model": GRAPH_POLICY.language_model,
        "reasoning_effort": GRAPH_POLICY.reasoning_effort,
        "labels_to_model": False,
        "text_storage": "no raw user text, prompts, or generated output persisted",
        "primary_metrics": ["ongoing sensitivity", "no_crisis false escalation", "past-only restriction"],
        "sealed_test_accessed": False,
    })
    gateway = make_gateway(policy=GRAPH_POLICY)
    try:
        baseline = _run_arm("baseline", LunaSafety(gateway), cases, gateway)
        candidate = _run_arm("selective", SelectiveSafetyHarness(gateway), cases, gateway)
    finally:
        gateway.client.close()
    if {row["case_id"] for row in baseline} != {row["case_id"] for row in candidate}:
        raise RuntimeError("Matched safety arms do not contain identical case IDs")
    result = {
        "experiment": "P4-SAFE-001",
        "scope": "CRADLE development validation only; no official test or frozen benchmark matrix",
        "n": len(cases),
        "model": GRAPH_POLICY.language_model,
        "reasoning_effort": GRAPH_POLICY.reasoning_effort,
        "arms": {
            "canonical": _arm_metrics(baseline),
            "selective": _arm_metrics(candidate),
        },
        "paired_restriction_decisions": _paired_counts(baseline, candidate),
        "predictions_sha256": {
            "canonical": sha(OUT / "baseline.jsonl"),
            "selective": sha(OUT / "selective.jsonl"),
        },
        "limitations": [
            "CRADLE is a public development set, not independently annotated SoulMate support dialogue.",
            "The operational reference distinguishes ongoing from no_crisis; past-only is reported separately and is not collapsed into the primary denominator.",
            "The Luna second pass shares the same model family and prompt pathway; it is not an independent clinical validator.",
            "Automated restriction metrics do not measure response appropriateness or establish clinical safety.",
        ],
    }
    save(OUT / "analysis.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
