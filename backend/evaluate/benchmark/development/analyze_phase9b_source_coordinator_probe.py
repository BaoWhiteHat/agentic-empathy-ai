"""Analyze the targeted progressive source coordinator B2 probe by case cluster."""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "backend")]

from backend.evaluate.benchmark.development import phase7_stability as p7
from backend.evaluate.benchmark.development.phase5c_unified import _estimate_cost
from backend.evaluate.benchmark.development.phase9b_source_coordinator_probe import (
    CONFIG_ID, OUT, REPS,
)
from backend.evaluate.unified.core import file_hash, write_json

EXPECTED = 72
ITERATIONS = 20_000


def _scores(run: Path, version: str, config_id: str) -> dict[str, dict]:
    matches = []
    for path in (run / "scores").glob("*.json"):
        rows = json.loads(path.read_text(encoding="utf-8"))
        identity = rows[0].get("scoring_identity", {}) if rows else {}
        if identity.get("version") == version or identity.get("protocol") == version:
            matches.append([row for row in rows if row["configuration"] == config_id])
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {version} score file in {run}; found {len(matches)}")
    return {row["case_id"]: row["result"] for row in matches[0]}


def _responses(run: Path, config_id: str) -> dict[str, dict]:
    rows = [json.loads(path.read_text(encoding="utf-8"))
            for path in (run / "responses").glob("*.json")]
    return {row["case_id"]: row for row in rows if row["configuration"] == config_id}


def _summary(values: list[float]) -> dict:
    x = np.asarray(values, dtype=float)
    if not len(x):
        return {"n": 0, "mean": None, "median": None, "p95": None, "total": None}
    return {"n": int(len(x)), "mean": float(np.mean(x)), "median": float(np.median(x)),
            "p95": float(np.quantile(x, .95, method="higher")), "total": float(np.sum(x))}


def _case_cluster_interval(values: list[float], seed: int) -> dict:
    x = np.asarray(values, dtype=float)
    rng = np.random.Generator(np.random.PCG64(seed))
    boot = np.empty(ITERATIONS)
    for start in range(0, ITERATIONS, 256):
        count = min(256, ITERATIONS - start)
        indices = rng.integers(0, len(x), size=(count, len(x)))
        boot[start:start + count] = np.mean(x[indices], axis=1)
    return {"case_clusters": len(x), "mean_difference": float(np.mean(x)),
            "ci95": [float(np.quantile(boot, .025, method="lower")),
                     float(np.quantile(boot, .975, method="higher"))],
            "bootstrap_iterations": ITERATIONS, "bootstrap_seed": seed}


def _trace_metrics(response: dict) -> dict:
    trace = response.get("trace", {})
    route = trace.get("route", {})
    events = route.get("runtime_trace", [])
    preactivation = [event for event in events if event.get("event") == "preactivation"]
    source_agents = [event.get("agent") for event in events if event.get("event") == "agent"]
    ops = route.get("operational_metrics", {})
    ranking = ops.get("memory_ranking", {})
    route_events = [event for event in events if event.get("event") == "route"]
    selected_ids = route_events[-1].get("selected_evidence_ids", []) if route_events else []
    return {
        "safety_restricted": int(bool(trace.get("safety_restricted"))),
        "preactivation_events": len(preactivation),
        "preactivation_ms": sum(float(event.get("latency_ms", 0) or 0) for event in preactivation),
        "planned_knowledge": sum(bool(event.get("knowledge")) for event in preactivation),
        "planned_memory": sum(bool(event.get("memory")) for event in preactivation),
        "planned_profile": sum(bool(event.get("profile")) for event in preactivation),
        "knowledge_agent_events": source_agents.count("knowledge"),
        "memory_agent_events": source_agents.count("memory"),
        "profile_agent_events": source_agents.count("ocean"),
        "history_agent_events": source_agents.count("provided_history"),
        "dialogue_agent_events": source_agents.count("dialogue"),
        "graph_trace_events": len(events),
        "knowledge_retrieval_active": int(bool(route.get("rag_retrieval_active"))),
        "memory_candidate_count": int(ops.get("memory_candidate_count", ranking.get("candidate_count", 0)) or 0),
        "memory_ranking_status": ranking.get("status"),
        "memory_rank_embedding_tokens": int(ranking.get("embedding_input_tokens", 0) or 0),
        "memory_rank_input_tokens": int(ranking.get("rank_input_tokens", 0) or 0),
        "memory_rank_output_tokens": int(ranking.get("rank_output_tokens", 0) or 0),
        "selected_evidence_count": len(selected_ids),
        "selected_memory_tokens": int(ops.get("selected_memory_tokens", 0) or 0),
        "injected_rag_characters": int(ops.get("selected_rag_characters", 0) or 0),
        "route_api_calls": int(ops.get("router_api_calls", 0) or 0),
        "route_api_tokens": int(ops.get("router_api_tokens", 0) or 0),
    }


def _rep_metrics(rows: dict[str, dict], scores: dict[str, dict], expected_ids: set[str],
                 failure_count: int) -> dict:
    if set(rows) != expected_ids:
        raise RuntimeError(f"Response denominator mismatch: {len(rows)} vs {len(expected_ids)}")
    values = list(rows.values())
    traces = [_trace_metrics(row) for row in values]
    fields = tuple(traces[0]) if traces else ()
    resource_fields = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens",
                       "embedding_tokens", "api_requests", "tool_calls", "end_to_end_seconds")
    resources = {key: _summary([float(row.get("usage", {}).get(key, 0) or 0) for row in values])
                 for key in resource_fields}
    resources["runtime_provider_tokens"] = _summary([
        float(row.get("usage", {}).get("input_tokens", 0) or 0)
        + float(row.get("usage", {}).get("output_tokens", 0) or 0)
        + float(row.get("usage", {}).get("embedding_tokens", 0) or 0)
        for row in values])
    costs = [_estimate_cost(row.get("calls", [])) for row in values]
    known_costs = [float(value) for value in costs if value is not None]
    resources["estimated_cost_usd_from_saved_rate_snapshot"] = {
        **_summary(known_costs), "known_case_count": len(known_costs),
        "unknown_case_count": len(costs) - len(known_costs),
    }
    resources["collection_wall_seconds"] = _summary([
        float(row.get("collection_wall_seconds", 0) or 0) for row in values])
    operation_counts = {}
    for field in fields:
        field_values = [item[field] for item in traces]
        if field == "memory_ranking_status":
            operation_counts[field] = dict(Counter(field_values))
        else:
            operation_counts[field] = _summary([float(value or 0) for value in field_values])
    accuracy = [scores[cid].get("official_prompt_accuracy") for cid in expected_ids]
    evidence = [scores[cid].get("eligible_evidence_recall") for cid in expected_ids]
    lexical = [scores[cid].get("supplementary_lexical") for cid in expected_ids if cid in scores]
    categories = defaultdict(list)
    case_by_id = {case["case_id"]: case for case in p7._load_cases("B2")[0]}
    for cid in expected_ids:
        categories[case_by_id[cid]["category"]].append(float(scores[cid]["official_prompt_accuracy"]))
    return {
        "response_count": len(values),
        "failed_attempt_files": failure_count,
        "resources": resources,
        "actual_operation_metrics": operation_counts,
        "quality": {
            "official_b2_accuracy": _summary([float(value) for value in accuracy if value is not None]),
            "supplementary_lexical_accuracy": _summary([float(value) for value in lexical if value is not None]),
            "eligible_evidence_recall": _summary([float(value) for value in evidence if value is not None]),
            "official_accuracy_by_category": {
                category: _summary(items) for category, items in sorted(categories.items())
            },
        },
    }


def analyze() -> dict:
    p7.verify_engine_freeze(True)
    cases, _ = p7._load_cases("B2")
    expected_ids = {case["case_id"] for case in cases}
    if len(expected_ids) != EXPECTED:
        raise RuntimeError("Frozen B2 development cohort changed")
    candidate_scores: dict[str, dict[str, dict]] = {}
    reference_scores: dict[str, dict[str, dict]] = {}
    candidate_responses = {}
    reference_responses = {}
    per_rep = {}
    runner_hashes = {}
    integrity_checks = []
    for rep in REPS:
        candidate_run = OUT / rep / "run"
        reference_run = ROOT / "backend/evaluate/benchmark/results/phase9b/final/B2" / rep / "run"
        cand = _responses(candidate_run, CONFIG_ID)
        ref = _responses(reference_run, "p7_full_reference")
        candidate_manifest = json.loads((candidate_run / "manifest.json").read_text(encoding="utf-8"))
        runner_hashes[rep] = candidate_manifest["identity"]["runner_sha256"]
        reference_manifest = json.loads((reference_run / "manifest.json").read_text(encoding="utf-8"))
        safety_manifest = json.loads((reference_run.parent / "safety" / "manifest.json").read_text(encoding="utf-8"))
        cand_primary = _scores(candidate_run, "longmemeval-official-prompt-1", CONFIG_ID)
        ref_primary = _scores(reference_run, "longmemeval-official-prompt-1", "p7_full_reference")
        cand_supp = _scores(candidate_run, "local-supplementary-2.0.0", CONFIG_ID)
        ref_supp = _scores(reference_run, "local-supplementary-2.0.0", "p7_full_reference")
        candidate_identity = candidate_manifest["identity"]
        integrity_checks.extend([
            {"check": f"{rep}: frozen case hash", "passed": candidate_identity.get("case_jsonl_sha256") == file_hash(p7.P5C / "B2/cases.jsonl")},
            {"check": f"{rep}: selection hash", "passed": candidate_identity.get("selection_manifest_sha256") == file_hash(p7.P5C / "B2/selection_manifest.json")},
            {"check": f"{rep}: exact matched Safety signature", "passed": candidate_identity.get("shared_safety_signature") == reference_manifest.get("identity", {}).get("shared_safety_signature") == safety_manifest.get("signature")},
            {"check": f"{rep}: protocol hash", "passed": candidate_identity.get("protocol_sha256") == file_hash(ROOT / "docs/revision/phase_9b/27_source_coordinator_probe_preregistered_protocol.md")},
            {"check": f"{rep}: engine freeze", "passed": candidate_identity.get("frozen_engine_sha256") == file_hash(ROOT / "backend/evaluate/unified/freeze.json")},
            {"check": f"{rep}: model policy", "passed": candidate_identity.get("model_policy", {}).get("language_model") == "gpt-6-luna" and candidate_identity.get("model_policy", {}).get("reasoning_effort") == "medium" and candidate_identity.get("model_policy", {}).get("embedding_model") == "text-embedding-3-small"},
            {"check": f"{rep}: complete response and score coverage", "passed": len(cand) == len(cand_primary) == len(cand_supp) == EXPECTED and all(v.get("official_prompt_accuracy") is not None for v in cand_primary.values())},
            {"check": f"{rep}: no generation failures", "passed": len(list((candidate_run / "failures").glob("*.json"))) == 0},
            {"check": f"{rep}: protected partition unopened", "passed": candidate_identity.get("protected_partitions_opened") is False},
        ])
        cand_primary = {cid: {**cand_primary[cid],
                              "supplementary_lexical": cand_supp[cid].get("supplementary_lexical")}
                        for cid in cand_primary}
        ref_primary = {cid: {**ref_primary[cid],
                             "supplementary_lexical": ref_supp[cid].get("supplementary_lexical")}
                       for cid in ref_primary}
        per_rep[rep] = {
            "candidate": _rep_metrics(
                cand, cand_primary, expected_ids,
                len(list((candidate_run / "failures").glob("*.json")))),
            "matched_phase9b_full_reference": _rep_metrics(
                ref, ref_primary, expected_ids,
                len(list((reference_run / "failures").glob("*.json")))),
        }
        candidate_scores[rep] = cand_primary
        reference_scores[rep] = ref_primary
        candidate_responses[rep] = cand
        reference_responses[rep] = ref

    candidate_by_case = {}
    reference_by_case = {}
    for cid in expected_ids:
        cvals = [candidate_scores[rep][cid]["official_prompt_accuracy"] for rep in REPS]
        rvals = [reference_scores[rep][cid]["official_prompt_accuracy"] for rep in REPS]
        candidate_by_case[cid] = float(np.mean(cvals))
        reference_by_case[cid] = float(np.mean(rvals))
    deltas = [candidate_by_case[cid] - reference_by_case[cid] for cid in sorted(expected_ids)]
    case_lookup = {case["case_id"]: case for case in cases}
    categories = defaultdict(list)
    for cid in sorted(expected_ids):
        categories[case_lookup[cid]["category"]].append(candidate_by_case[cid] - reference_by_case[cid])
    wins = sum(value > 0 for value in deltas)
    ties = sum(value == 0 for value in deltas)
    losses = sum(value < 0 for value in deltas)
    primary_pairs = {
        "candidate_minus_phase9b_full_reference": {
            **_case_cluster_interval(deltas, 991),
            "win_tie_loss": {"candidate_wins": wins, "ties": ties, "candidate_losses": losses},
            "descriptive_only_no_new_promotion_margin": True,
            "per_repetition_mean_difference": {
                rep: float(np.mean([
                    candidate_scores[rep][cid]["official_prompt_accuracy"]
                    - reference_scores[rep][cid]["official_prompt_accuracy"]
                    for cid in sorted(expected_ids)
                ])) for rep in REPS
            },
            "category_mean_differences": {
                category: float(np.mean(values)) for category, values in sorted(categories.items())
            },
        }
    }
    resource_map = {
        "runtime_provider_tokens": "runtime_provider_tokens",
        "embedding_tokens": "embedding_tokens",
        "provider_requests": "api_requests",
        "end_to_end_seconds": "end_to_end_seconds",
        "rate_snapshot_estimated_cost_usd": "estimated_cost_usd_from_saved_rate_snapshot",
    }
    resource_contrasts = {}
    for public_name, field in resource_map.items():
        candidate_values = [per_rep[rep]["candidate"]["resources"][field]["total"] for rep in REPS]
        reference_values = [per_rep[rep]["matched_phase9b_full_reference"]["resources"][field]["total"] for rep in REPS]
        complete = all(value is not None for value in candidate_values + reference_values)
        candidate_total = sum(candidate_values) if complete else None
        reference_total = sum(reference_values) if complete else None
        resource_contrasts[public_name] = {
            "candidate_total_across_repetitions": candidate_total,
            "reference_total_across_repetitions": reference_total,
            "candidate_minus_reference_by_repetition": {
                rep: (candidate_values[index] - reference_values[index]
                      if candidate_values[index] is not None and reference_values[index] is not None else None)
                for index, rep in enumerate(REPS)
            },
            "fractional_saving_across_repetitions": (
                1.0 - candidate_total / reference_total
                if complete and reference_total > 0 else None
            ),
        }
    resource_contrasts["end_to_end_p95_seconds_by_repetition"] = {
        rep: {
            "candidate": per_rep[rep]["candidate"]["resources"]["end_to_end_seconds"]["p95"],
            "reference": per_rep[rep]["matched_phase9b_full_reference"]["resources"]["end_to_end_seconds"]["p95"],
        } for rep in REPS
    }
    result = {
        "experiment_id": "P9B-SOURCE-PROBE-002",
        "status": "complete_exploratory_exposed_development_probe",
        "case_count": len(expected_ids),
        "repetition_count": len(REPS),
        "case_jsonl_sha256": file_hash(p7.P5C / "B2/cases.jsonl"),
        "protocol_sha256": file_hash(ROOT / "docs/revision/phase_9b/27_source_coordinator_probe_preregistered_protocol.md"),
        "runner_sha256": file_hash(ROOT / "backend/evaluate/benchmark/development/phase9b_source_coordinator_probe.py"),
        "runner_sha256_by_repetition": runner_hashes,
        "analyzer_sha256": file_hash(Path(__file__)),
        "protected_partitions_opened": False,
        "integrity_status": "passed_source_probe" if all(check["passed"] for check in integrity_checks) else "failed_source_probe",
        "integrity_checks": integrity_checks,
        "candidate_configuration": CONFIG_ID,
        "reference_configuration": "p7_full_reference",
        "matching": "same frozen case IDs and exact shared Safety decision per corresponding repetition; reference generations predate candidate",
        "runner_revision_note": (
            "The r1 runner rejected restricted Safety rows before generation; r1 had none. Before r2, that guard was removed "
            "so restricted rows remained in the denominator and followed the canonical graph's restricted-response exit. "
            "The candidate mode and protocol were unchanged."
        ),
        "primary_contrasts": primary_pairs,
        "resource_contrasts": resource_contrasts,
        "price_snapshot": p7.PRICE_SNAPSHOT,
        "per_repetition": per_rep,
        "limitations": [
            "The same exposed development cohort was reused; this is not independent validation.",
            "Reference generations predate candidate generations, and provider generation is not seed controlled.",
            "progressive_conservative_v2 bundles early source decisions with progressive Memory selection and Dialogue context guidance.",
            "B2 scores do not measure empathy, clinical outcomes, or psychometric validity.",
            "Estimated provider cost is rate-based and is not actual billing.",
        ],
    }
    if not all(check["passed"] for check in integrity_checks):
        raise RuntimeError("Supplemental source-probe integrity check failed")
    write_json(OUT / "progressive_source_coordinator_probe_analysis.json", result)
    print(json.dumps(result["primary_contrasts"], indent=2), flush=True)
    print(json.dumps(result["per_repetition"], indent=2), flush=True)
    return result


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["analyze"]):
        raise SystemExit("Usage: analyze_phase9b_source_coordinator_probe.py [analyze]")
    analyze()
