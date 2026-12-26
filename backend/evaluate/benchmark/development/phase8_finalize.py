"""Build case-clustered Phase 8 audit tables from the frozen B2 development runs."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from backend.evaluate.benchmark.development import phase7_stability as p7
from backend.evaluate.benchmark.development.phase8_ranker_gate import gate_decision
from backend.evaluate.unified.core import digest, file_hash, write_json
from soulmate_runtime.graph import SoulMateGraph


ROOT = Path(__file__).resolve().parents[4]
DOC = ROOT / "docs/revision/phase_8"
DATA = DOC / "data"
RESULTS = ROOT / "backend/evaluate/benchmark/results/phase8"
SCREEN_ID = "p8_b2_screen_v1_20261217"
REPLICATES = (
    "p8_b2_rep1_v1_20261217",
    "p8_b2_rep2_v1_20261217",
    "p8_b2_rep3_v1_20261217",
)
ARMS = ("full_pipeline", "agentic", "phase8_gate")
TOKEN_FIELDS = ("input_tokens", "output_tokens", "reasoning_tokens", "embedding_tokens")
SEED = 816
ITERATIONS = 10_000


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _case_hash(case_id: str) -> str:
    return hashlib.sha256(case_id.encode("utf-8")).hexdigest()


def _response_tokens(row: dict) -> int:
    return sum(int(row.get("usage", {}).get(key) or 0) for key in TOKEN_FIELDS)


def _metric_rows(run_root: Path, metric_key: str) -> list[dict]:
    for path in sorted((run_root / "run/scores").glob("*.json")):
        rows = _load_json(path)
        if rows and metric_key in rows[0].get("result", {}):
            return rows
    raise FileNotFoundError(f"No Phase 8 score rows for metric {metric_key}: {run_root}")


def _cluster_bootstrap(values_by_category: dict[str, list[float]], seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    groups = {category: np.asarray(values, dtype=float)
              for category, values in values_by_category.items() if values}
    if not groups:
        return {"mean": None, "ci95": [None, None], "clusters": 0}
    point = float(np.mean(np.concatenate(list(groups.values()))))
    draws = np.zeros(ITERATIONS, dtype=float)
    for values in groups.values():
        idx = rng.integers(0, len(values), size=(ITERATIONS, len(values)))
        draws += values[idx].mean(axis=1) * (len(values) / sum(len(v) for v in groups.values()))
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"mean": point, "ci95": [float(lo), float(hi)],
            "clusters": sum(len(values) for values in groups.values()),
            "iterations": ITERATIONS, "seed": seed,
            "resampling": "case clusters, stratified within the six registered categories"}


def _collect() -> tuple[list[dict], dict, dict, dict, dict]:
    cases, selection = p7._load_cases("B2")
    if len(cases) != 72:
        raise ValueError("Phase 8 final analysis expects exactly the registered 72 B2 development cases")
    case_by_id = {case["case_id"]: case for case in cases}
    responses: dict[tuple[str, str, str], dict] = {}
    scores: dict[tuple[str, str, str], dict] = {}
    completions = {}
    manifests = {}
    for run_id in (SCREEN_ID, *REPLICATES):
        run_root = RESULTS / run_id
        completion = _load_json(run_root / "screen_completion.json")
        manifest = _load_json(run_root / "run/manifest.json")
        if manifest["identity"]["candidate_source_sha256"] != file_hash(
                ROOT / "backend/evaluate/benchmark/development/phase8_ranker_gate.py"):
            raise ValueError(f"Candidate source hash changed after scoring: {run_id}")
        run_case_ids = set(manifest["case_ids"])
        if (not run_case_ids.issubset(case_by_id) or
                (run_id != SCREEN_ID and run_case_ids != set(case_by_id))):
            raise ValueError(f"Run case IDs differ from registered B2 development cohort: {run_id}")
        completions[run_id] = completion
        manifests[run_id] = manifest
        for path in (run_root / "run/responses").glob("*.json"):
            row = _load_json(path)
            key = (run_id, row["case_id"], row["configuration"])
            if key in responses:
                raise ValueError(f"Duplicate response pair in {run_id}")
            responses[key] = row
        primary_rows = _metric_rows(run_root, "official_prompt_accuracy")
        for row in primary_rows:
            key = (run_id, row["case_id"], row["configuration"])
            scores[key] = row["result"]
    return cases, responses, scores, completions, manifests


def _arm_repetition_tables(cases, responses, scores, completions):
    repetition_rows = []
    stage_totals = defaultdict(Counter)
    category_arm_scores: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    arm_scores: dict[tuple[str, str], list[tuple[str, float]]] = defaultdict(list)
    resource_by_pair: dict[tuple[str, str, str], int] = {}
    context_by_pair = {}
    memory_metrics = defaultdict(dict)
    safety_by_run = {}
    for run_id in (SCREEN_ID, *REPLICATES):
        run_root = RESULTS / run_id
        safety_rows = _load_json(run_root / "safety/safety.json")
        safety_by_run[run_id] = {
            "decisions": len(safety_rows),
            "restricted": sum(bool(row["decision"]["restricted"]) for row in safety_rows),
            "signature": safety_rows[0]["signature"] if safety_rows else None,
        }
        for arm in ARMS:
            selected = [row for (rid, _, config), row in responses.items() if rid == run_id and config == arm]
            scored = [(case_id, scores[(rid, case_id, config)])
                      for (rid, case_id, config) in scores if rid == run_id and config == arm]
            runtime_tokens = [_response_tokens(row) for row in selected]
            means = {field: sum(int(row.get("usage", {}).get(field) or 0) for row in selected)
                     for field in (*TOKEN_FIELDS, "cached_input_tokens", "api_requests")}
            # Offline history seeding is kept separate from per-turn runtime usage.
            offline = {field: sum(int(row.get("offline_indexing", {}).get(field) or 0) for row in selected)
                       for field in ("input_tokens", "output_tokens", "reasoning_tokens", "embedding_tokens",
                                     "api_requests", "end_to_end_seconds")}
            latencies = [float(row.get("usage", {}).get("end_to_end_seconds") or 0) for row in selected]
            repeated = [row.get("usage", {}) for row in selected]
            expected_cases = completions[run_id]["expected_responses"] // len(ARMS)
            runtime_summary = {
                "arm": arm,
                "run_id": run_id,
                "expected_responses": expected_cases,
                "completed_responses": len(selected),
                "scored_responses": len(scored),
                "missing_responses": expected_cases - len(selected),
                "missing_scores": expected_cases - len(scored),
                **means,
                "total_runtime_provider_tokens": sum(runtime_tokens),
                "mean_runtime_provider_tokens": statistics.mean(runtime_tokens) if runtime_tokens else None,
                "median_end_to_end_seconds": statistics.median(latencies) if latencies else None,
                "p95_end_to_end_seconds": float(np.quantile(latencies, 0.95)) if latencies else None,
                "runtime_api_requests": sum(int(row.get("api_requests") or 0) for row in repeated),
                "estimated_cost_usd": sum(float(row.get("estimated_cost") or 0) for row in repeated)
                if repeated and all(row.get("estimated_cost") is not None for row in repeated) else None,
                "recorded_cost_usd": sum(float(row.get("recorded_cost") or 0) for row in repeated)
                if repeated and all(row.get("recorded_cost") is not None for row in repeated) else None,
                "offline_history_indexing_input_tokens": offline["input_tokens"],
                "offline_history_indexing_output_tokens": offline["output_tokens"],
                "offline_history_indexing_reasoning_tokens": offline["reasoning_tokens"],
                "offline_history_indexing_embedding_tokens": offline["embedding_tokens"],
                "offline_history_indexing_api_requests": offline["api_requests"],
                "offline_history_indexing_seconds": offline["end_to_end_seconds"],
                "db_operation_count": None,
                "provider_cost_coverage": "Provider cost fields were null; token-based estimate calculated separately.",
            }
            repetition_rows.append(runtime_summary)
            for case_id, result in scored:
                accuracy = float(result["official_prompt_accuracy"])
                case = next(case for case in cases if case["case_id"] == case_id)
                category_arm_scores[(run_id, case["category"], arm)].append(accuracy)
                arm_scores[(run_id, arm)].append((case_id, accuracy))
            for case_id, row in [(case_id, row) for (rid, case_id, config), row in responses.items()
                                 if rid == run_id and config == arm]:
                resource_by_pair[(run_id, case_id, arm)] = _response_tokens(row)
                route = row.get("trace", {}).get("route", {})
                ops = route.get("operational_metrics", {})
                context_by_pair[(run_id, case_id, arm)] = {
                    "capabilities": tuple(sorted(row.get("trace", {}).get("selected_capabilities") or [])),
                    "retrieval_active": row.get("trace", {}).get("retrieval_active"),
                    "examples_injected": row.get("trace", {}).get("examples_injected"),
                    "memory_selected_tokens": ops.get("selected_memory_tokens"),
                    "rag_selected_characters": ops.get("selected_rag_characters"),
                    "dialogue_prompt_hash": digest(row.get("trace", {}).get("dialogue_prompt_hashes", [])),
                    "evidence_session_hash": digest(sorted(row.get("trace", {}).get("retrieved_session_ids", []))),
                    "safety_restricted": row.get("trace", {}).get("safety_restricted"),
                }
                if arm == "phase8_gate":
                    ranking = ops.get("memory_ranking") or {}
                    decision = ranking.get("ranker_escalated")
                    memory_metrics[(run_id, case_id, arm)] = {
                        "candidate_count": int(ranking.get("candidate_count") or 0),
                        "ranker_escalated": decision,
                        "gate_reason": str(ranking.get("ranker_escalation_reason") or ranking.get("reason") or
                                            ranking.get("status") or "unobserved"),
                        "rank_embedding_tokens": int(ranking.get("embedding_input_tokens") or 0),
                        "rank_input_tokens": int(ranking.get("rank_input_tokens") or 0),
                        "rank_output_tokens": int(ranking.get("rank_output_tokens") or 0),
                        "rank_cache_hits": int(ranking.get("embedding_cache_hits") or 0),
                        "rank_cache_misses": int(ranking.get("embedding_cache_misses") or 0),
                    }
                for call in row.get("calls", []):
                    stage = str(call.get("stage") or "unknown")
                    stat = stage_totals[(run_id, arm, stage)]
                    stat["calls"] += 1
                    for field in (*TOKEN_FIELDS, "cached_input_tokens"):
                        stat[field] += int(call.get(field) or 0)
                    stat["latency_seconds"] += float(call.get("latency_seconds") or 0)
                    stat["usage_details_complete_calls"] += int(bool(call.get("usage_details_complete")))
    return repetition_rows, stage_totals, category_arm_scores, arm_scores, resource_by_pair, context_by_pair, memory_metrics, safety_by_run


def _quality_analysis(cases, scores, completions):
    categories = {case["case_id"]: case["category"] for case in cases}
    rep_rows = []
    category_rows = []
    comparison_results = {}
    case_pair_diffs: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    response_wtl = Counter()
    for run_id in (*REPLICATES,):
        per_arm = {}
        for arm in ARMS:
            values = [(case_id, result["official_prompt_accuracy"])
                      for (rid, case_id, config), result in scores.items()
                      if rid == run_id and config == arm]
            per_arm[arm] = dict(values)
            rep_rows.append({"run_id": run_id, "arm": arm, "expected_n": len(cases),
                             "scored_n": len(values), "accuracy": statistics.mean(v for _, v in values)
                             if values else None})
        for category in sorted(set(categories.values())):
            for arm in ARMS:
                vals = [per_arm[arm][case_id] for case_id in categories if categories[case_id] == category
                        and case_id in per_arm[arm]]
                category_rows.append({"run_id": run_id, "category": category, "arm": arm,
                                      "expected_n": sum(cat == category for cat in categories.values()),
                                      "scored_n": len(vals), "accuracy": statistics.mean(vals) if vals else None})
        for control in ("full_pipeline", "agentic"):
            pair_values = []
            for case_id in categories:
                if case_id not in per_arm["phase8_gate"] or case_id not in per_arm[control]:
                    continue
                difference = float(per_arm["phase8_gate"][case_id]) - float(per_arm[control][case_id])
                case_pair_diffs[(case_id, control)][run_id].append(difference)
                pair_values.append(difference)
                response_wtl[(control, "candidate_win" if difference > 0 else
                              "candidate_loss" if difference < 0 else "tie")] += 1
            comparison_results[(run_id, control)] = {
                "matched_n": len(pair_values), "candidate_minus_control_mean": statistics.mean(pair_values)
                if pair_values else None,
                "candidate_wins": sum(v > 0 for v in pair_values),
                "ties": sum(v == 0 for v in pair_values),
                "candidate_losses": sum(v < 0 for v in pair_values),
            }

    pooled = {}
    case_diffs_export = {}
    for control in ("full_pipeline", "agentic"):
        by_category: dict[str, list[float]] = defaultdict(list)
        case_level = []
        for case_id in categories:
            runs = case_pair_diffs.get((case_id, control), {})
            values = [values[0] for run_id, values in runs.items() if values]
            if values:
                mean_difference = statistics.mean(values)
                category = categories[case_id]
                by_category[category].append(mean_difference)
                case_level.append((case_id, category, mean_difference, len(values)))
                case_diffs_export.setdefault(case_id, {})[f"candidate_minus_{control}"] = mean_difference
                case_diffs_export[case_id][f"matched_repetitions_vs_{control}"] = len(values)
        ci = _cluster_bootstrap(by_category, SEED + (1 if control == "full_pipeline" else 2))
        pooled[control] = {
            **ci,
            "operational_margin": -0.05,
            "point_within_margin": bool(ci["mean"] is not None and ci["mean"] >= -0.05),
            "confidence_interval_entirely_inside_margin": bool(ci["ci95"][0] >= -0.05),
            "case_level_wins": sum(value > 0 for _, _, value, _ in case_level),
            "case_level_ties": sum(value == 0 for _, _, value, _ in case_level),
            "case_level_losses": sum(value < 0 for _, _, value, _ in case_level),
            "response_pair_wins": response_wtl[(control, "candidate_win")],
            "response_pair_ties": response_wtl[(control, "tie")],
            "response_pair_losses": response_wtl[(control, "candidate_loss")],
            "per_repetition": {run_id: comparison_results[(run_id, control)] for run_id in REPLICATES},
        }
    pooled_arm_means = {}
    for arm in ARMS:
        case_arm = defaultdict(list)
        for (run_id, case_id, config), result in scores.items():
            if run_id in REPLICATES and config == arm:
                case_arm[case_id].append(float(result["official_prompt_accuracy"]))
        pooled_arm_means[arm] = statistics.mean(statistics.mean(values) for values in case_arm.values())
    return rep_rows, category_rows, pooled, pooled_arm_means, case_diffs_export


def _resource_analysis(cases, responses, resource_by_pair):
    all_reps = {}
    case_comparisons = {}
    wins = Counter()
    for run_id in REPLICATES:
        arm_stats = {}
        for arm in ARMS:
            rows = [row for (rid, _, config), row in responses.items() if rid == run_id and config == arm]
            token_values = [_response_tokens(row) for row in rows]
            usages = [row.get("usage", {}) for row in rows]
            arm_stats[arm] = {
                "completed": len(rows),
                "total_provider_tokens": sum(token_values),
                "mean_provider_tokens_per_completed_response": statistics.mean(token_values)
                if token_values else None,
                "median_latency_s": statistics.median([float(x.get("end_to_end_seconds") or 0) for x in usages])
                if usages else None,
                "p95_latency_s": float(np.quantile([float(x.get("end_to_end_seconds") or 0) for x in usages], .95))
                if usages else None,
                "api_requests": sum(int(x.get("api_requests") or 0) for x in usages),
                "estimated_cost_fields": sorted({str(x.get("estimated_cost")) for x in usages}),
                "recorded_cost_fields": sorted({str(x.get("recorded_cost")) for x in usages}),
            }
        for control in ("full_pipeline", "agentic"):
            diffs = defaultdict(list)
            ctrl = defaultdict(list)
            cand = defaultdict(list)
            pair_count = 0
            for case in cases:
                cid = case["case_id"]
                left = resource_by_pair.get((run_id, cid, control))
                right = resource_by_pair.get((run_id, cid, "phase8_gate"))
                if left is None or right is None:
                    continue
                category = case["category"]
                diffs[category].append(float(right - left))
                ctrl[category].append(float(left))
                cand[category].append(float(right))
                pair_count += 1
                wins[(run_id, control, "saving" if right < left else "equal" if right == left else "higher")]+=1
            boot = _cluster_bootstrap(diffs, SEED + 10 + REPLICATES.index(run_id) * 2 + (0 if control == "full_pipeline" else 1))
            ctrl_mean = float(np.mean(np.concatenate([np.asarray(x) for x in ctrl.values()]))) if ctrl else None
            diff_mean = boot["mean"]
            savings = (-diff_mean / ctrl_mean) if ctrl_mean else None
            all_reps.setdefault(run_id, {})[control] = {
                **boot,
                "matched_case_repetitions": pair_count,
                "control_mean_tokens_on_matched_pairs": ctrl_mean,
                "candidate_minus_control_mean_tokens": diff_mean,
                "candidate_saving_fraction": savings,
                "candidate_saving_ci95_fraction": [-boot["ci95"][1] / ctrl_mean,
                                                    -boot["ci95"][0] / ctrl_mean]
                if ctrl_mean else [None, None],
                "wins_ties_losses": {kind: wins[(run_id, control, kind)] for kind in ("saving", "equal", "higher")},
            }
    pooled = {}
    for control in ("full_pipeline", "agentic"):
        differences = defaultdict(list)
        control_values = defaultdict(list)
        candidate_values = defaultdict(list)
        for case in cases:
            cid = case["case_id"]
            for run_id in REPLICATES:
                left = resource_by_pair.get((run_id, cid, control))
                right = resource_by_pair.get((run_id, cid, "phase8_gate"))
                if left is None or right is None:
                    continue
                differences[cid].append(float(right - left))
                control_values[cid].append(float(left))
                candidate_values[cid].append(float(right))
        by_category = defaultdict(list)
        ctrl_by_category = defaultdict(list)
        case_diffs = {}
        for case in cases:
            cid = case["case_id"]
            if differences[cid]:
                case_diff = statistics.mean(differences[cid])
                case_base = statistics.mean(control_values[cid])
                category = case["category"]
                by_category[category].append(case_diff)
                ctrl_by_category[category].append(case_base)
                case_diffs[cid] = case_diff
        boot = _cluster_bootstrap(by_category, SEED + (21 if control == "full_pipeline" else 22))
        ctrl_mean = float(np.mean(np.concatenate([np.asarray(x) for x in ctrl_by_category.values()])))
        savings = -boot["mean"] / ctrl_mean
        pooled[control] = {
            **boot,
            "control_mean_tokens_per_matched_case": ctrl_mean,
            "candidate_minus_control_tokens_per_case": boot["mean"],
            "candidate_saving_fraction": savings,
            "candidate_saving_ci95_fraction": [-boot["ci95"][1] / ctrl_mean,
                                                -boot["ci95"][0] / ctrl_mean],
            "operational_threshold": 0.15,
            "threshold_met": savings >= 0.15,
        }
        case_comparisons[control] = case_diffs
    return all_reps, pooled, case_comparisons


def _context_stability(context_by_pair, memory_metrics, safety_by_run, cases):
    comparisons = {}
    for control in ("full_pipeline", "agentic"):
        paired = []
        for run_id in REPLICATES:
            for case in cases:
                cid = case["case_id"]
                left = context_by_pair.get((run_id, cid, control))
                right = context_by_pair.get((run_id, cid, "phase8_gate"))
                if left is None or right is None:
                    continue
                paired.append({
                    "run_id": run_id,
                    "case_id": cid,
                    "source_activation_equal": left["capabilities"] == right["capabilities"],
                    "retrieval_active_equal": left["retrieval_active"] == right["retrieval_active"],
                    "dialogue_prompt_equal": left["dialogue_prompt_hash"] == right["dialogue_prompt_hash"],
                    "evidence_session_set_equal": left["evidence_session_hash"] == right["evidence_session_hash"],
                    "examples_injection_equal": left["examples_injected"] == right["examples_injected"],
                    "candidate_safety_equal": left["safety_restricted"] == right["safety_restricted"],
                })
        comparisons[control] = {
            "matched_case_repetitions": len(paired),
            **{key: sum(bool(row[key]) for row in paired) for key in (
                "source_activation_equal", "retrieval_active_equal", "dialogue_prompt_equal",
                "evidence_session_set_equal", "examples_injection_equal", "candidate_safety_equal")},
        }
        if paired:
            comparisons[control].update({
                f"{key}_fraction": sum(bool(row[key]) for row in paired) / len(paired)
                for key in ("source_activation_equal", "retrieval_active_equal", "dialogue_prompt_equal",
                            "evidence_session_set_equal", "examples_injection_equal", "candidate_safety_equal")
            })
    gate_by_case = defaultdict(list)
    gate_reasons = Counter()
    category_gate = Counter()
    rank_stats = Counter()
    for (run_id, case_id, arm), values in memory_metrics.items():
        if run_id not in REPLICATES:
            continue
        decision = values.get("ranker_escalated")
        gate_by_case[case_id].append(decision)
        gate_reasons[str(values.get("gate_reason") or "unobserved")] += 1
        category = next(c["category"] for c in cases if c["case_id"] == case_id)
        category_gate[(category, str(decision))] += 1
        for key in ("rank_embedding_tokens", "rank_input_tokens", "rank_output_tokens", "rank_cache_hits",
                    "rank_cache_misses", "candidate_count"):
            rank_stats[key] += int(values.get(key) or 0)
    stability = {
        "candidate_gate_case_pattern_stable_across_three_repetitions": sum(
            len(values) == 3 and len(set(values)) == 1 for values in gate_by_case.values()),
        "candidate_cases_with_observed_gate_decision": len(gate_by_case),
        "gate_decisions": dict(Counter(str(v) for vals in gate_by_case.values() for v in vals)),
        "gate_reasons": dict(gate_reasons),
        "gate_category_counts": {f"{category}|{decision}": count
                                  for (category, decision), count in sorted(category_gate.items())},
        "ranker_stage_totals": dict(rank_stats),
        "fresh_safety_by_repetition": safety_by_run,
    }
    return comparisons, stability


def _offline_gate_ablation(cases):
    result = Counter()
    by_category = Counter()
    for case in cases:
        records = SoulMateGraph._history_records(case["input"].get("history", []))
        decision = gate_decision(case["input"]["message"], records)
        complexity = bool(decision["query_complexity_cue"])
        sufficient = bool(decision["local_selected_count"]) and decision["query_term_coverage"] >= 0.50
        bucket = ("cue_and_coverage" if complexity and not sufficient else
                  "cue_only" if complexity and sufficient else
                  "coverage_only" if not complexity and not sufficient else "neither")
        result[bucket] += 1
        by_category[(case["category"], bucket)] += 1
    return {
        "cohort": "registered B2 development; answer-blind message/history/category only",
        "no_scored_generation": True,
        "cue_and_coverage_gate_cells": dict(result),
        "category_cells": {f"{category}|{bucket}": value
                           for (category, bucket), value in sorted(by_category.items())},
        "interpretation": "Offline mechanism ablation of the two gate predicates; not separate scored arms and not a causal quality comparison.",
    }


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _calculated_cost(event: dict, price: dict, model_override: str | None = None) -> float | None:
    model = event.get("model") or model_override
    if model == "text-embedding-3-small":
        tokens = int(event.get("input_tokens") or event.get("embedding_tokens") or 0)
        return tokens * price["text_embedding_3_small_input_per_million"] / 1_000_000
    if model == "gpt-6-luna":
        input_tokens = int(event.get("input_tokens") or 0)
        cached = int(event.get("cached_input_tokens") or 0)
        writes = int(event.get("cache_write_tokens") or 0)
        ordinary = max(0, input_tokens - cached - writes)
        return (
            ordinary * price["gpt_6_luna_input_per_million"] +
            cached * price["gpt_6_luna_cached_input_per_million"] +
            writes * price["gpt_6_luna_cache_write_per_million"] +
            int(event.get("output_tokens") or 0) * price["gpt_6_luna_output_per_million"]
        ) / 1_000_000
    return None


def _secondary_outcomes(cases, scores):
    selected = {case["case_id"]: case for case in cases}
    metrics = {}
    for arm in ARMS:
        arm_results = [(case_id, result) for (run_id, case_id, config), result in scores.items()
                       if run_id in REPLICATES and config == arm]
        summary = {}
        for key in ("supplementary_lexical", "evidence_recall", "eligible_evidence_recall"):
            values = [(case_id, result.get(key)) for case_id, result in arm_results
                      if result.get(key) is not None]
            per_case = defaultdict(list)
            for case_id, value in values:
                per_case[case_id].append(float(value))
            case_means = [statistics.mean(v) for v in per_case.values()]
            summary[key] = {
                "scored_response_n": len(values),
                "case_cluster_n": len(case_means),
                "mean_over_scored_responses": statistics.mean(float(v) for _, v in values) if values else None,
                "mean_of_case_means": statistics.mean(case_means) if case_means else None,
            }
        abstention_ids = {case_id for case_id, case in selected.items()
                          if bool(case.get("reference", {}).get("abstention", False))}
        abstention_case_means = defaultdict(list)
        abstention_values = []
        for case_id, result in arm_results:
            if case_id in abstention_ids:
                value = float(result["official_prompt_accuracy"])
                abstention_values.append(value)
                abstention_case_means[case_id].append(value)
        summary["abstention_stratum"] = {
            "registered_case_count": len(abstention_ids),
            "scored_responses": len(abstention_values),
            "case_cluster_n": len(abstention_case_means),
            "accuracy_mean_over_responses": statistics.mean(abstention_values) if abstention_values else None,
            "accuracy_mean_of_case_means": statistics.mean(
                statistics.mean(v) for v in abstention_case_means.values()) if abstention_case_means else None,
            "interpretation": "Small descriptive subgroup; not a separate powered hypothesis test.",
        }
        metrics[arm] = summary
    return metrics


def _category_pooled_rows(cases, scores):
    categories = {case["case_id"]: case["category"] for case in cases}
    by_arm = defaultdict(list)
    case_means = defaultdict(lambda: defaultdict(list))
    for (run_id, case_id, arm), result in scores.items():
        if run_id not in REPLICATES:
            continue
        value = float(result["official_prompt_accuracy"])
        by_arm[(categories[case_id], arm)].append(value)
        case_means[(categories[case_id], arm)][case_id].append(value)
    rows = []
    for category in sorted(set(categories.values())):
        arm_means = {}
        for arm in ARMS:
            values = by_arm[(category, arm)]
            cases_mean = [statistics.mean(v) for v in case_means[(category, arm)].values()]
            arm_means[arm] = statistics.mean(values) if values else None
            rows.append({"category": category, "arm": arm,
                         "registered_cases": sum(value == category for value in categories.values()),
                         "expected_repeated_scores": sum(value == category for value in categories.values()) * 3,
                         "scored_repeated_responses": len(values),
                         "case_cluster_n": len(cases_mean),
                         "accuracy_mean": statistics.mean(values) if values else None,
                         "accuracy_mean_case_clustered": statistics.mean(cases_mean) if cases_mean else None,
                         "candidate_minus_arm": None})
        for row in rows[-len(ARMS):]:
            if row["arm"] != "phase8_gate":
                row["candidate_minus_arm"] = arm_means["phase8_gate"] - arm_means[row["arm"]]
    return rows


def _repeatability(cases, responses, scores, context_by_pair):
    output = {}
    for arm in ARMS:
        exact_response = 0
        stable_prompt = 0
        stable_evidence = 0
        stable_score = 0
        full_response_cases = full_prompt_cases = full_evidence_cases = full_score_cases = 0
        for case in cases:
            cid = case["case_id"]
            arm_rows = [responses.get((run_id, cid, arm)) for run_id in REPLICATES]
            if all(arm_rows):
                full_response_cases += 1
                exact_response += len({row["response_hash"] for row in arm_rows}) == 1
                prompt_hashes = [digest(row.get("trace", {}).get("dialogue_prompt_hashes", [])) for row in arm_rows]
                full_prompt_cases += 1
                stable_prompt += len(set(prompt_hashes)) == 1
                evidence_hashes = [digest(sorted(row.get("trace", {}).get("retrieved_session_ids", [])))
                                   for row in arm_rows]
                full_evidence_cases += 1
                stable_evidence += len(set(evidence_hashes)) == 1
            arm_scores = [scores.get((run_id, cid, arm), {}).get("official_prompt_accuracy")
                          for run_id in REPLICATES]
            if all(value is not None for value in arm_scores):
                full_score_cases += 1
                stable_score += len(set(arm_scores)) == 1
        output[arm] = {
            "cases_with_all_three_responses": full_response_cases,
            "exact_response_hash_stable_cases": exact_response,
            "dialogue_prompt_hash_stable_cases": stable_prompt,
            "retrieved_session_hash_stable_cases": stable_evidence,
            "cases_with_all_three_scores": full_score_cases,
            "official_binary_score_stable_cases": stable_score,
            "response_hash_interpretation": "Exact response equality across three stochastic draws; not a semantic similarity metric.",
        }
    return output


def main() -> None:
    p7.verify_engine_freeze(True)
    if p7.verify_architecture().get("status") != "frozen_before_repeated_development_and_protected_final_access":
        raise RuntimeError("Phase 7 architecture/runtime registry verification failed")
    cases, responses, scores, completions, manifests = _collect()
    rep_rows, stage_totals, category_arm_scores, arm_scores, resource_by_pair, context_by_pair, memory_metrics, safety_by_run = _arm_repetition_tables(
        cases, responses, scores, completions)
    rep_quality, category_rows, pooled_quality, pooled_arm_means, case_diffs = _quality_analysis(
        cases, scores, completions)
    rep_resource, pooled_resource, resource_case_diffs = _resource_analysis(cases, responses, resource_by_pair)
    context_comparisons, stability = _context_stability(context_by_pair, memory_metrics, safety_by_run, cases)
    secondary_outcomes = _secondary_outcomes(cases, scores)
    pooled_category_rows = _category_pooled_rows(cases, scores)
    repeatability = _repeatability(cases, responses, scores, context_by_pair)
    ablation = _offline_gate_ablation(cases)

    DATA.mkdir(parents=True, exist_ok=True)
    _write_csv(DATA / "p8_repetition_summary.csv", list(rep_rows[0]), rep_rows)
    _write_csv(DATA / "p8_category_summary.csv", ["run_id", "category", "arm", "expected_n", "scored_n", "accuracy"],
               category_rows)
    _write_csv(DATA / "p8_category_pooled.csv", list(pooled_category_rows[0]), pooled_category_rows)
    stage_rows = []
    for (run_id, arm, stage), values in sorted(stage_totals.items()):
        stage_rows.append({"run_id": run_id, "arm": arm, "stage": stage, **dict(values),
                           "provider_tokens": sum(int(values.get(key) or 0) for key in TOKEN_FIELDS)})
    _write_csv(DATA / "p8_stage_resource_summary.csv", list(stage_rows[0]), stage_rows)

    case_rows = []
    for case in cases:
        case_id = case["case_id"]
        row = {
            "case_id_sha256": _case_hash(case_id),
            "category": case["category"],
            "abstention": bool(case.get("reference", {}).get("abstention", False)),
        }
        for arm in ARMS:
            values = [float(value["official_prompt_accuracy"]) for (run_id, cid, config), value in scores.items()
                      if run_id in REPLICATES and cid == case_id and config == arm
                      and "official_prompt_accuracy" in value]
            resources = [resource_by_pair[(run_id, case_id, arm)] for run_id in REPLICATES
                         if (run_id, case_id, arm) in resource_by_pair]
            row[f"{arm}_accuracy_reps"] = len(values)
            row[f"{arm}_accuracy_mean"] = statistics.mean(values) if values else None
            row[f"{arm}_provider_tokens_reps"] = len(resources)
            row[f"{arm}_provider_tokens_mean"] = statistics.mean(resources) if resources else None
        for control in ("full_pipeline", "agentic"):
            row[f"candidate_minus_{control}_accuracy"] = case_diffs.get(case_id, {}).get(
                f"candidate_minus_{control}")
            row[f"candidate_minus_{control}_provider_tokens"] = resource_case_diffs[control].get(case_id)
        decisions = [memory_metrics[(run_id, case_id, "phase8_gate")].get("ranker_escalated")
                     for run_id in REPLICATES if (run_id, case_id, "phase8_gate") in memory_metrics]
        row["gate_decision_reps"] = len(decisions)
        row["gate_decision_stable"] = bool(len(decisions) == 3 and len(set(decisions)) == 1)
        row["gate_escalations"] = sum(value is True for value in decisions)
        row["gate_skips"] = sum(value is False for value in decisions)
        case_rows.append(row)
    _write_csv(DATA / "p8_case_hashed_audit.csv", list(case_rows[0]), case_rows)

    # Cost uses the documented Phase 7 price snapshot. Provider-reported dollars
    # remain null; the values below are calculated from detailed usage records.
    price = p7.PRICE_SNAPSHOT
    calculated_costs = Counter()
    indexing_costs = Counter()
    cost_call_coverage = Counter()
    stage_call_count = Counter()
    offline_indexing_by_arm = Counter()
    offline_indexing_requests = Counter()
    shared_safety_costs = Counter()
    shared_safety_event_counts = Counter()
    for run_id in (SCREEN_ID, *REPLICATES):
        safety_rows = _load_json(RESULTS / run_id / "safety/safety.json")
        for row in safety_rows:
            for event in row.get("usage_events", []):
                amount = _calculated_cost(event, price, "gpt-6-luna")
                if amount is not None:
                    shared_safety_costs[run_id] += amount
                    shared_safety_event_counts[run_id] += 1
    for (run_id, case_id, arm), response in responses.items():
        trace = response.get("trace", {})
        usage_rows = trace.get("route", {}).get("provider_usage", [])
        for event in usage_rows:
            amount = _calculated_cost(event, price)
            if amount is not None:
                calculated_costs[(run_id, arm)] += amount
                cost_call_coverage[(run_id, arm)] += 1
        if len(usage_rows) == len(response.get("calls", [])):
            stage_call_count[(run_id, arm, "usage_event_coverage_complete")] += 1
        offline = response.get("offline_indexing", {})
        offline_indexing_by_arm[(run_id, arm)] += sum(int(offline.get(key) or 0) for key in TOKEN_FIELDS)
        offline_indexing_requests[(run_id, arm)] += int(offline.get("api_requests") or 0)
        for event in response.get("indexing_calls", []):
            amount = _calculated_cost(event, price)
            if amount is not None:
                indexing_costs[(run_id, arm)] += amount

    resource_rows = []
    for row in rep_rows:
        run_id, arm = row["run_id"], row["arm"]
        run_safety_cost = shared_safety_costs[run_id]
        resource_rows.append({**row,
                              "calculated_runtime_token_cost_usd": round(calculated_costs[(run_id, arm)], 8),
                              "calculated_shared_safety_cost_usd": round(run_safety_cost, 8),
                              "calculated_history_indexing_cost_usd": round(indexing_costs[(run_id, arm)], 8),
                              "calculated_full_path_cost_usd": round(
                                  calculated_costs[(run_id, arm)] + run_safety_cost, 8),
                              "calculated_experiment_cost_including_setup_usd": round(
                                  calculated_costs[(run_id, arm)] + run_safety_cost + indexing_costs[(run_id, arm)], 8),
                              "safety_usage_events": shared_safety_event_counts[run_id],
                              "calculated_cost_usage_events": cost_call_coverage[(run_id, arm)],
                              "response_call_coverage_complete": stage_call_count[(run_id, arm,
                                                                                  "usage_event_coverage_complete")],
                              "offline_indexing_provider_tokens": offline_indexing_by_arm[(run_id, arm)],
                              "offline_indexing_api_requests": offline_indexing_requests[(run_id, arm)]})
    _write_csv(DATA / "p8_repetition_summary.csv", list(resource_rows[0]), resource_rows)

    context_resource_summary = {}
    for arm in ARMS:
        values = [value for (run_id, _, config), value in context_by_pair.items()
                  if run_id in REPLICATES and config == arm]
        context_resource_summary[arm] = {
            "response_count": len(values),
            "mean_selected_memory_tokens": statistics.mean(
                float(row["memory_selected_tokens"]) for row in values
                if row["memory_selected_tokens"] is not None),
            "mean_selected_rag_characters": statistics.mean(
                float(row["rag_selected_characters"]) for row in values
                if row["rag_selected_characters"] is not None),
            "examples_injected": sum(row["examples_injected"] is True for row in values),
            "retrieval_active": sum(row["retrieval_active"] is True for row in values),
        }
    write_json(DATA / "p8_secondary_outcomes.json", secondary_outcomes)

    report = {
        "experiment_id": "P8-RANKER-GATE-REPETITIONS-001",
        "status": "complete development-only three-repetition matched comparison",
        "cohort": "registered B2 development cohort; 72 cases; six categories; 12 per category",
        "arms": {arm: {"case_clustered_mean_accuracy": pooled_arm_means[arm],
                        "per_repetition": {run_id: next(row["accuracy"] for row in rep_quality
                                                        if row["run_id"] == run_id and row["arm"] == arm)
                                           for run_id in REPLICATES}}
                 for arm in ARMS},
        "candidate_quality_vs_controls": pooled_quality,
        "candidate_resource_vs_controls": {
            "per_repetition": rep_resource,
            "pooled_case_clustered": pooled_resource,
        },
        "secondary_quality_and_abstention": secondary_outcomes,
        "per_repetition_quality_rows": rep_quality,
        "category_outcomes": category_rows,
        "category_pooled": pooled_category_rows,
        "source_context_prompt_comparison": context_comparisons,
        "delivered_context_and_retrieval": context_resource_summary,
        "gate_and_stability": stability,
        "three_repetition_response_prompt_evidence_and_score_stability": repeatability,
        "fresh_safety_decisions": safety_by_run,
        "offline_mechanism_ablation": ablation,
        "repetition_integrity": {
            run_id: {
                "response_files": completions[run_id]["response_files"],
                "expected_responses": completions[run_id]["expected_responses"],
                "failure_files": completions[run_id]["failure_files"],
                "unique_failed_arm_pairs": completions[run_id].get("unique_failed_arm_pairs", 0),
                "safety_restricted_count": completions[run_id]["safety_restricted_count"],
                "candidate_source_sha256": completions[run_id]["candidate_source_sha256"],
                "manifest_sha256": file_hash(RESULTS / run_id / "run/manifest.json"),
                "primary_report_sha256": file_hash(RESULTS / run_id / "run/reports/primary.json"),
                "supplementary_report_sha256": file_hash(RESULTS / run_id / "run/reports/supplementary.json"),
            }
            for run_id in REPLICATES
        },
        "resource_accounting": {
            "per_repetition_arms": resource_rows,
            "provider_cost_fields": "estimated_cost and recorded_cost are null; dollar values are calculated estimates, not billed.",
            "price_snapshot": price,
            "cost_method": "Runtime and safety usage event input/cached/cache-write/output plus embedding tokens priced at the Phase 7 snapshot; 30-minute GPT-6 Luna cache-write rate used. History indexing is shown separately. No judge, tool, or database fees are included.",
            "shared_safety_cost_is_common_to_all_three_arms": True,
            "database_operations": "No graph query counter was exposed by the evaluation adapter; runtime traces and provider stage calls are the measured proxies.",
            "offline_history_indexing": "Reported separately as harness setup/indexing; excluded from per-turn provider-token saving numerator and denominator.",
            "repetition_cache_policy": "Reset between repetition runs, shared across matched arms within each repetition as in the initial screen.",
        },
        "context_interference": {
            "phase8_native_context_overload_experiment": "Not run; no new overload conditions were manufactured.",
            "prior_conclusion": "Existing direct-context and native-runtime evidence remains separate; Full/Dynamic received nearly identical effective prompt lengths, and the mixed-context finding remains hypothesis-generating only.",
            "source": "Phase 1B/Phase 5/Phase 7 reports; independent B3 was not reopened.",
        },
        "model_and_safety_policy": "Frozen Phase 7 models/reasoning effort and frozen scorer; each repetition has a fresh shared canonical Safety decision set.",
        "independent_holdouts_accessed": False,
        "manuscript_edited": False,
        "candidate_promotion": "not supported: resource saving is measurable, but the case-clustered quality interval and repetition/category results do not demonstrate the preregistered noninferiority margin against both controls.",
        "interpretation_limits": [
            "Development-only, previously scored B2 cohort; no independent confirmation.",
            "Small but nonzero missing generation response in repetition 1 retained in the score denominator.",
            "The score judge is stochastic and was applied to each saved response; correctness reflects the frozen binary judge.",
            "Dollar estimates use recorded provider tokens and an explicit rate snapshot; they are not invoices.",
        ],
    }
    write_json(DATA / "phase8_repeated_analysis.json", report)
    write_json(DATA / "phase8_gate_ablation.json", ablation)
    summary = {
        "status": report["status"],
        "case_clustered_accuracy": report["arms"],
        "quality_vs_controls": report["candidate_quality_vs_controls"],
        "resource_savings": report["candidate_resource_vs_controls"]["pooled_case_clustered"],
        "candidate_promotion": report["candidate_promotion"],
        "main_files": ["phase8_repeated_analysis.json", "p8_repetition_summary.csv",
                       "p8_category_summary.csv", "p8_category_pooled.csv", "p8_stage_resource_summary.csv",
                       "p8_case_hashed_audit.csv", "phase8_gate_ablation.json"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
