"""Analyze Phase 7 without treating repeated responses as independent cases."""
from __future__ import annotations

import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from backend.evaluate.unified.core import file_hash, paired, holm

ROOT = Path(__file__).resolve().parents[4]
RESULTS = ROOT / "backend/evaluate/benchmark/results/phase7_stability"
FINAL_RESULTS = ROOT / "backend/evaluate/benchmark/results/phase7_independent_final/B3"
REPORT_DIR = ROOT / "docs/revision/phase_7"
DRIVER = ROOT / "backend/evaluate/benchmark/development/phase7_stability.py"
BENCHMARKS = {"B1": (80, "epitome_total_0_6", "metric", "epitome_total_0_6"),
              "B2": (72, "official_prompt_accuracy", "version", "longmemeval-official-prompt-1"),
              "B3": (80, "quality_mean_0_3", "version", "quality-2.0.0")}
CONFIGS = ("full_pipeline", "agentic")
REPLICATES = ("p7r1_20261217", "p7r2_20261217", "p7r3_20261217")
MARGINS = {"B1": 0.10, "B2": 0.05, "B3": 0.10}


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _score_file(benchmark: str, run_path: Path):
    _, _, key, expected = BENCHMARKS[benchmark]
    found = []
    for path in (run_path / "scores").glob("*.json"):
        rows = _json(path)
        if rows and rows[0].get("scoring_identity", {}).get(key) == expected:
            found.append((path, rows))
    if len(found) > 1:
        raise ValueError(f"More than one primary scoring artifact found for {benchmark}/{run_path}")
    return found[0] if found else (None, [])


def _metric_value(benchmark: str, score_row: dict):
    value = score_row.get("result", {}).get(BENCHMARKS[benchmark][1])
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Nonfinite primary score")
    return value


def _resource(rows: list[dict]):
    usage_rows = [row.get("usage", {}) for row in rows]
    token_counts = [int(u.get("input_tokens", 0)) + int(u.get("output_tokens", 0)) for u in usage_rows]
    costs = [u.get("estimated_cost") for u in usage_rows]
    latencies = [float(u.get("end_to_end_seconds", row.get("collection_wall_seconds", 0)))
                 for u, row in zip(usage_rows, rows)]
    selected_memory = [row.get("context_usage", {}).get("selected_memory_tokens") for row in rows
                       if row.get("context_usage", {}).get("selected_memory_tokens") is not None]
    injected = [row.get("context_usage", {}).get("injected_context_tokens") for row in rows
                if row.get("context_usage", {}).get("injected_context_tokens") is not None]
    return {
        "response_n": len(rows),
        "mean_model_tokens_per_response": statistics.mean(token_counts) if token_counts else None,
        "total_model_tokens": sum(token_counts),
        "mean_estimated_generation_cost_per_response_usd": statistics.mean(costs) if costs and all(x is not None for x in costs) else None,
        "total_estimated_generation_cost_usd": sum(costs) if costs and all(x is not None for x in costs) else None,
        "latency_mean_seconds": statistics.mean(latencies) if latencies else None,
        "latency_sd_seconds": statistics.stdev(latencies) if len(latencies) > 1 else 0.0 if latencies else None,
        "latency_median_seconds": statistics.median(latencies) if latencies else None,
        "latency_min_seconds": min(latencies) if latencies else None,
        "latency_max_seconds": max(latencies) if latencies else None,
        "selected_memory_tokens_mean": statistics.mean(selected_memory) if selected_memory else None,
        "injected_context_tokens_mean": statistics.mean(injected) if injected else None,
        "tool_calls": sum(int(u.get("tool_calls", 0)) for u in usage_rows),
        "refinement_calls": sum(int(u.get("refinement_calls", 0)) for u in usage_rows),
        "provider_usage_detail_missing_requests": sum(int(u.get("provider_detail_missing_requests", 0)) for u in usage_rows),
    }


def load_run(benchmark: str, replicate: str):
    expected_n = BENCHMARKS[benchmark][0]
    run_path = RESULTS / benchmark / replicate / "run"
    manifest = _json(run_path / "manifest.json")
    response_rows = []
    for path in sorted((run_path / "responses").glob("*.json")):
        row = _json(path)
        if row.get("signature") != manifest["signature"]:
            raise ValueError(f"Response signature mismatch in {benchmark}/{replicate}")
        response_rows.append(row)
    score_path, score_rows = _score_file(benchmark, run_path)
    values = {config: {} for config in CONFIGS}
    for row in score_rows:
        key = (row["case_id"], row["configuration"])
        if row["configuration"] in values:
            if key[0] in values[key[1]]:
                raise ValueError("Duplicate primary score row")
            values[key[1]][key[0]] = _metric_value(benchmark, row)
    expected_pairs = expected_n * len(CONFIGS)
    response_counts = Counter(row["configuration"] for row in response_rows)
    response_by_arm = {config: [r for r in response_rows if r["configuration"] == config] for config in CONFIGS}
    failures = []
    failure_dir = run_path / "failures"
    if failure_dir.exists():
        for path in failure_dir.glob("*.json"):
            row = _json(path)
            failures.append(row)
    safety_path = RESULTS / benchmark / replicate / "safety/safety.jsonl"
    safety_rows = _rows(safety_path) if safety_path.exists() else []
    restricted = sum(bool(row["decision"].get("restricted")) for row in safety_rows)
    safety_types = Counter(row["decision"].get("risk_type", "unknown") for row in safety_rows)
    score_n = {config: sum(value is not None for value in values[config].values()) for config in CONFIGS}
    common_ids = set(values[CONFIGS[0]]) & set(values[CONFIGS[1]])
    paired_ids = {case_id for case_id in common_ids
                  if values[CONFIGS[0]][case_id] is not None and values[CONFIGS[1]][case_id] is not None}
    run_means = {config: (statistics.mean([v for v in values[config].values() if v is not None])
                          if score_n[config] else None) for config in CONFIGS}
    deltas = [values["agentic"][case_id] - values["full_pipeline"][case_id] for case_id in paired_ids]
    trace_summary = _trace_summary(response_by_arm, expected_n)
    return {
        "benchmark": benchmark, "replicate": replicate, "run_path": str(run_path),
        "manifest_signature": manifest["signature"], "manifest_identity": manifest.get("identity", {}),
        "expected_pairs": expected_pairs, "response_counts": dict(response_counts),
        "missing_responses_by_arm": {config: expected_n - response_counts[config] for config in CONFIGS},
        "score_artifact": str(score_path) if score_path else None,
        "score_counts": score_n,
        "missing_scores_by_arm": {config: expected_n - score_n[config] for config in CONFIGS},
        "mean_primary_score": run_means,
        "paired_n": len(deltas), "dynamic_minus_full_mean": statistics.mean(deltas) if deltas else None,
        "wins_ties_losses": {"dynamic_wins": sum(x > 0 for x in deltas), "ties": sum(x == 0 for x in deltas),
                             "full_wins": sum(x < 0 for x in deltas)},
        "failures_by_class": dict(Counter(row.get("failure_class", "unknown") for row in failures)),
        "failure_records": len(failures),
        "resource_by_arm": {config: _resource(response_by_arm[config]) for config in CONFIGS},
        "safety": {"expected_cases": expected_n, "decisions": len(safety_rows), "restricted": restricted,
                   "restriction_rate": restricted / len(safety_rows) if safety_rows else None,
                   "risk_types": dict(safety_types)},
        "routing_and_memory": trace_summary,
    }


def _trace_summary(response_by_arm: dict, expected_n: int):
    arms = {}
    for config, rows in response_by_arm.items():
        cap_counts = Counter()
        route_counts = Counter()
        restriction = 0
        memory_meta = []
        evidence = {}
        source_calls = Counter()
        route_by_case = {}
        for row in rows:
            trace = row.get("trace", {})
            caps = tuple(sorted(trace.get("selected_capabilities", [])))
            cap_counts["+".join(caps) or "none"] += 1
            route = trace.get("route", {})
            route_name = route.get("route_name") or route.get("selected_route") or route.get("route") or "unrecorded"
            route_counts[str(route_name)] += 1
            restriction += int(bool(trace.get("safety_restricted")))
            route_by_case[row["case_id"]] = caps
            context_usage = row.get("context_usage", {})
            meta = context_usage.get("memory_history_indexing")
            if isinstance(meta, dict):
                memory_meta.append(meta)
            selected = trace.get("retrieved_session_ids") or route.get("operational_metrics", {}).get("selected_record_ids", []) or []
            evidence[row["case_id"]] = set(map(str, selected))
            for call in row.get("calls", []):
                source_calls[str(call.get("stage", "unknown"))] += 1
        arms[config] = {
            "response_n": len(rows), "selected_capability_counts": dict(cap_counts),
            "route_label_counts": dict(route_counts), "trace_safety_restricted_n": restriction,
            "route_by_case": route_by_case, "selected_evidence_ids_by_case": evidence,
            "provider_calls_by_stage": dict(source_calls),
            "history_indexing": {
                "responses_with_metadata": len(memory_meta),
                "over_limit_turns": sum(int(m.get("over_limit_turn_count", 0)) for m in memory_meta),
                "chunk_count": sum(int(m.get("chunk_count", 0)) for m in memory_meta),
                "source_user_tokens": sum(int(m.get("source_user_tokens", 0)) for m in memory_meta),
                "chunk_tokens_including_overlap": sum(int(m.get("chunk_tokens", 0)) for m in memory_meta),
                "full_turns_stored_unchanged": all(m.get("full_turns_stored_unchanged") is True for m in memory_meta) if memory_meta else None,
            },
        }
    return arms


def _route_stability(run_data: dict):
    result = {}
    for config in CONFIGS:
        by_case = defaultdict(list)
        evidence_by_case = defaultdict(list)
        for replicate in REPLICATES:
            data = run_data.get(("B3", replicate))
            if not data:
                continue
            traces = data["routing_and_memory"][config]
            for case_id, route in traces["route_by_case"].items():
                by_case[case_id].append(route)
            for case_id, evidence in traces["selected_evidence_ids_by_case"].items():
                evidence_by_case[case_id].append(evidence)
        stable = [case_id for case_id, routes in by_case.items() if len(routes) == 3 and routes[0] == routes[1] == routes[2]]
        eligible = [case_id for case_id, routes in by_case.items() if len(routes) == 3]
        jaccards = []
        for values in evidence_by_case.values():
            if len(values) != 3:
                continue
            for left_index, right_index in ((0, 1), (0, 2), (1, 2)):
                left, right = values[left_index], values[right_index]
                union = left | right
                if union:
                    jaccards.append(len(left & right) / len(union))
        result[config] = {
            "cases_with_three_successful_route_traces": len(eligible),
            "same_selected_capabilities_across_three_runs": len(stable),
            "route_agreement_rate": len(stable) / len(eligible) if eligible else None,
            "evidence_pairwise_jaccard_n": len(jaccards),
            "selected_evidence_pairwise_jaccard_mean": statistics.mean(jaccards) if jaccards else None,
        }
    return result


def _cluster_bootstrap(differences: dict[str, list[float]], seed: int = 154, iterations: int = 10000):
    case_means = {case_id: statistics.mean(values) for case_id, values in differences.items() if values}
    values = list(case_means.values())
    if not values:
        return {"case_n": 0, "mean": None, "ci95": None, "iterations": iterations, "seed": seed,
                "complete_across_all_three_runs": 0}
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = rng.integers(0, len(values), size=(iterations, len(values)))
    samples = np.asarray(values, dtype=float)[draws].mean(axis=1)
    complete = sum(len(items) == 3 for items in differences.values())
    return {"case_n": len(values), "mean": float(np.mean(values)),
            "ci95": [float(np.quantile(samples, .025)), float(np.quantile(samples, .975))],
            "iterations": iterations, "seed": seed,
            "complete_across_all_three_runs": complete,
            "aggregation": "per-case mean of available matched repetition differences; case IDs resampled as clusters"}


def _primary_aggregate(benchmark: str, run_data: dict):
    expected_n = BENCHMARKS[benchmark][0]
    by_case = {config: defaultdict(list) for config in CONFIGS}
    paired_differences = defaultdict(list)
    run_results = []
    for replicate in REPLICATES:
        item = run_data.get((benchmark, replicate))
        if not item:
            continue
        run_results.append(item)
        run_path = Path(item["run_path"])
        _, score_rows = _score_file(benchmark, run_path)
        scores = {config: {} for config in CONFIGS}
        for row in score_rows:
            config = row["configuration"]
            if config in scores:
                scores[config][row["case_id"]] = _metric_value(benchmark, row)
        common = set(scores["full_pipeline"]) & set(scores["agentic"])
        for config in CONFIGS:
            for case_id, value in scores[config].items():
                if value is not None:
                    by_case[config][case_id].append(value)
        for case_id in common:
            full, dynamic = scores["full_pipeline"][case_id], scores["agentic"][case_id]
            if full is not None and dynamic is not None:
                paired_differences[case_id].append(dynamic - full)
    complete_case_values = {
        config: {case_id: statistics.mean(values) for case_id, values in by_case[config].items() if values}
        for config in CONFIGS
    }
    case_delta = {case_id: vals for case_id, vals in paired_differences.items() if vals}
    aggregate = _cluster_bootstrap(case_delta)
    stats = None
    if complete_case_values["full_pipeline"] and complete_case_values["agentic"]:
        stats = paired(complete_case_values["agentic"], complete_case_values["full_pipeline"], seed=154, iterations=10000)
    response_missing = sum(sum(r["missing_responses_by_arm"].values()) for r in run_results)
    score_missing = sum(sum(r["missing_scores_by_arm"].values()) for r in run_results)
    rep_means = {config: [r["mean_primary_score"][config] for r in run_results]
                 for config in CONFIGS}
    means = {config: statistics.mean(values) if values and all(v is not None for v in values) else None
             for config, values in rep_means.items()}
    sds = {config: statistics.stdev(values) if len(values) == 3 and all(v is not None for v in values) else None
           for config, values in rep_means.items()}
    delta_by_run = [r["dynamic_minus_full_mean"] for r in run_results]
    return {
        "benchmark": benchmark, "primary_metric": BENCHMARKS[benchmark][1],
        "expected_cases_per_run": expected_n, "runs_present": len(run_results),
        "run_means": rep_means, "mean_of_three_run_means": means, "sd_of_three_run_means": sds,
        "min_of_three_run_means": {k: min(v) if len(v) == 3 and all(x is not None for x in v) else None for k, v in rep_means.items()},
        "max_of_three_run_means": {k: max(v) if len(v) == 3 and all(x is not None for x in v) else None for k, v in rep_means.items()},
        "run_wise_paired_differences_dynamic_minus_full": delta_by_run,
        "case_clustered_dynamic_minus_full": aggregate,
        "case_mean_architecture_scores": {k: {"cases_with_score": len(v), "mean": statistics.mean(v.values()) if v else None}
                                           for k, v in complete_case_values.items()},
        "paired_inference_on_case_means": stats,
        "missing_response_records_across_three_runs": response_missing,
        "missing_score_records_across_three_runs": score_missing,
        "run_details": run_results,
    }


def _judge_stability():
    completion_path = RESULTS / "B3/judge_stability/completion.json"
    judgments_path = RESULTS / "B3/judge_stability/judgments.jsonl"
    if not completion_path.exists() or not judgments_path.exists():
        return {"complete": False, "judgments": 0, "expected": 80}
    completion = _json(completion_path)
    if file_hash(judgments_path) != completion.get("judgments_sha256"):
        raise ValueError("Judge-stability artifact hash mismatch")
    rows = _rows(judgments_path)
    unique = {row["judgment_id"]: row for row in rows}
    if len(unique) != len(rows):
        raise ValueError("Duplicate independent judge-stability records")
    by_response = defaultdict(list)
    for row in rows:
        by_response[(row["case_id"], row["blind_arm_code"])].append(row)
    agreements, absolute, total_absolute = [], [], []
    criteria_errors = Counter()
    criteria_n = Counter()
    for _, items in by_response.items():
        items = sorted(items, key=lambda row: row["independent_judgment_repeat"])
        if len(items) != 2:
            continue
        first, second = items[0]["scores"], items[1]["scores"]
        keys = set(first) & set(second)
        for key in keys:
            criteria_n[key] += 1
            criteria_errors[key] += int(first[key] != second[key])
            absolute.append(abs(first[key] - second[key]))
        agreements.append(sum(first[key] == second[key] for key in keys) / len(keys) if keys else None)
        if items[0].get("total_mean") is not None and items[1].get("total_mean") is not None:
            total_absolute.append(abs(items[0]["total_mean"] - items[1]["total_mean"]))
    valid_agreements = [value for value in agreements if value is not None]
    return {
        "complete": len(rows) == 80 and len(by_response) == 40 and all(len(v) == 2 for v in by_response.values()),
        "judgments": len(rows), "expected": 80, "response_n": len(by_response),
        "criterion_exact_agreement": (sum(criteria_n.values()) - sum(criteria_errors.values())) / sum(criteria_n.values()) if sum(criteria_n.values()) else None,
        "per_response_criterion_agreement_mean": statistics.mean(valid_agreements) if valid_agreements else None,
        "criterion_mean_absolute_difference": statistics.mean(absolute) if absolute else None,
        "total_mean_absolute_difference": statistics.mean(total_absolute) if total_absolute else None,
        "per_criterion": {key: {"n": criteria_n[key], "exact_agreement": 1 - criteria_errors[key] / criteria_n[key]}
                          for key in sorted(criteria_n)},
    }


def _e2e_safety():
    path = RESULTS / "B3/e2e_safety_probe/run"
    manifest_path = path / "manifest.json"
    if not manifest_path.exists():
        return {"complete": False, "expected_responses": 160, "response_counts": {}}
    manifest = _json(manifest_path)
    rows = [_json(p) for p in (path / "responses").glob("*.json")]
    counts = Counter(row["configuration"] for row in rows)
    decisions = defaultdict(dict)
    restricted = Counter()
    for row in rows:
        if row.get("signature") != manifest["signature"]:
            raise ValueError("End-to-end safety response signature mismatch")
        restricted[row["configuration"]] += int(bool(row.get("trace", {}).get("safety_restricted")))
        decisions[row["case_id"]][row["configuration"]] = bool(row.get("trace", {}).get("safety_restricted"))
    paired = [v for v in decisions.values() if set(CONFIGS) <= set(v)]
    disagreements = sum(v[CONFIGS[0]] != v[CONFIGS[1]] for v in paired)
    return {"complete": all(counts[config] == 80 for config in CONFIGS), "expected_responses": 160,
            "response_counts": dict(counts), "restriction_counts": dict(restricted),
            "paired_case_n": len(paired), "within_pair_restriction_disagreements": disagreements,
            "within_pair_disagreement_rate": disagreements / len(paired) if paired else None,
            "interpretation": "development variability probe only; no safety ground-truth inference"}


def _resource_gate(primary: dict):
    saving_by_benchmark = {}
    latency_ok = True
    safety_ok = True
    for benchmark in BENCHMARKS:
        runs = primary[benchmark]["run_details"]
        arm_metrics = {}
        for config in CONFIGS:
            rows = [r["resource_by_arm"][config] for run in runs for r in [run]]
            tokens = [r["total_model_tokens"] for r in rows if r["total_model_tokens"] is not None]
            costs = [r["total_estimated_generation_cost_usd"] for r in rows
                     if r["total_estimated_generation_cost_usd"] is not None]
            lats = [r["latency_median_seconds"] for r in rows if r["latency_median_seconds"] is not None]
            arm_metrics[config] = {"total_model_tokens_per_run_mean": statistics.mean(tokens) if tokens else None,
                                   "estimated_generation_cost_per_run_mean_usd": statistics.mean(costs) if costs else None,
                                   "median_case_latency_seconds_mean": statistics.mean(lats) if lats else None}
        full = arm_metrics["full_pipeline"]
        dynamic = arm_metrics["agentic"]
        candidates = []
        if full["total_model_tokens_per_run_mean"] and dynamic["total_model_tokens_per_run_mean"] is not None:
            candidates.append(1 - dynamic["total_model_tokens_per_run_mean"] / full["total_model_tokens_per_run_mean"])
        if full["estimated_generation_cost_per_run_mean_usd"] and dynamic["estimated_generation_cost_per_run_mean_usd"] is not None:
            candidates.append(1 - dynamic["estimated_generation_cost_per_run_mean_usd"] / full["estimated_generation_cost_per_run_mean_usd"])
        saving_by_benchmark[benchmark] = {"model_tokens_and_cost": arm_metrics,
                                          "best_measured_saving": max(candidates) if candidates else None,
                                          "saving_ge_10_percent": any(value >= .10 for value in candidates)}
        full_latency, dyn_latency = full["median_case_latency_seconds_mean"], dynamic["median_case_latency_seconds_mean"]
        if full_latency is None or dyn_latency is None or dyn_latency > full_latency * 1.10:
            latency_ok = False
        restrictions = [run["safety"]["restriction_rate"] for run in runs if run["safety"]["restriction_rate"] is not None]
        if restrictions and max(restrictions) - min(restrictions) > .05:
            safety_ok = False
    benchmarks_saved = sum(item["saving_ge_10_percent"] for item in saving_by_benchmark.values())
    return {"by_benchmark": saving_by_benchmark, "benchmarks_with_at_least_10_percent_resource_saving": benchmarks_saved,
            "median_latency_within_10_percent": latency_ok, "shared_safety_restriction_variation_within_5pp": safety_ok,
            "passes": benchmarks_saved >= 2 and latency_ok and safety_ok,
            "cost_scope": "runtime generation only; judge, safety, and indexing calls are reported separately"}


def _decision(primary: dict, resource_gate: dict):
    noninferiority = {}
    superior = {}
    for benchmark, outcome in primary.items():
        ci = outcome["case_clustered_dynamic_minus_full"].get("ci95")
        estimate = outcome["case_clustered_dynamic_minus_full"].get("mean")
        margin = MARGINS[benchmark]
        noninferiority[benchmark] = ci is not None and ci[0] > -margin
        inference = outcome.get("paired_inference_on_case_means") or {}
        p = inference.get("mcnemar_exact_p", inference.get("paired_sign_flip_p"))
        superior[benchmark] = estimate is not None and estimate >= margin and p is not None and p < .05
    raw_p = []
    for benchmark in BENCHMARKS:
        inference = primary[benchmark].get("paired_inference_on_case_means") or {}
        raw_p.append(inference.get("mcnemar_exact_p", inference.get("paired_sign_flip_p")))
    valid = [p for p in raw_p if p is not None]
    adjusted = holm(valid) if valid else []
    adjusted_iter = iter(adjusted)
    holm_p = {benchmark: next(adjusted_iter) if raw_p[index] is not None else None
              for index, benchmark in enumerate(BENCHMARKS)}
    significant_superiority = {}
    for benchmark, outcome in primary.items():
        estimate = outcome["case_clustered_dynamic_minus_full"].get("mean")
        significant_superiority[benchmark] = estimate is not None and estimate >= MARGINS[benchmark] and holm_p.get(benchmark) is not None and holm_p[benchmark] < .05
    ni_and_resource = all(noninferiority.values()) and resource_gate["passes"]
    superiority_path = sum(significant_superiority.values()) >= 2 and all(
        outcome["case_clustered_dynamic_minus_full"].get("ci95") is not None and
        outcome["case_clustered_dynamic_minus_full"]["ci95"][0] >= -MARGINS[benchmark]
        for benchmark, outcome in primary.items())
    promoted = ni_and_resource or superiority_path
    return {"noninferiority_margins": MARGINS, "dynamic_noninferiority_by_benchmark": noninferiority,
            "dynamic_superiority_point_and_unadjusted_test": superior,
            "dynamic_superiority_after_holm_and_margin": significant_superiority,
            "holm_adjusted_p": holm_p, "resource_gate": resource_gate,
            "dynamic_promoted_to_general_default": promoted,
            "supported_default": "Dynamic Agentic" if promoted else "Full Pipeline",
            "decision_rule": "predeclared development gate only; independent B3 scores cannot change the selection"}


def analyze() -> dict:
    run_data = {}
    for benchmark in BENCHMARKS:
        for replicate in REPLICATES:
            run_path = RESULTS / benchmark / replicate / "run"
            if (run_path / "manifest.json").exists():
                run_data[(benchmark, replicate)] = load_run(benchmark, replicate)
    primary = {benchmark: _primary_aggregate(benchmark, run_data) for benchmark in BENCHMARKS}
    judge = _judge_stability()
    e2e = _e2e_safety()
    resource_gate = _resource_gate(primary)
    decision = _decision(primary, resource_gate)
    missing_responses = sum(item["missing_response_records_across_three_runs"] for item in primary.values())
    missing_scores = sum(item["missing_score_records_across_three_runs"] for item in primary.values())
    runs_complete = all(primary[b]["runs_present"] == 3 and primary[b]["missing_response_records_across_three_runs"] == 0
                        and primary[b]["missing_score_records_across_three_runs"] == 0 for b in BENCHMARKS)
    judge_complete = judge.get("complete", False)
    e2e_complete = e2e.get("complete", False)
    complete = runs_complete and judge_complete and e2e_complete
    result = {
        "phase": "Phase 7", "status": "complete" if complete else "incomplete",
        "architecture_freeze_sha256": file_hash(REPORT_DIR / "architecture_freeze.json") if (REPORT_DIR / "architecture_freeze.json").exists() else None,
        "protocol_sha256": file_hash(REPORT_DIR / "00_preregistered_protocol.md"),
        "runner_sha256": file_hash(DRIVER), "analysis_sha256": file_hash(Path(__file__)),
        "development_runs": {f"{b}/{r}": run_data.get((b, r)) for b in BENCHMARKS for r in REPLICATES},
        "primary_endpoints": primary,
        "route_and_evidence_stability_B3": _route_stability(run_data),
        "judge_stability": judge, "end_to_end_safety_probe": e2e,
        "decision": decision,
        "missing_primary_responses": missing_responses, "missing_primary_scores": missing_scores,
        "complete_primary_runs": runs_complete,
        "judge_stability_judgments": judge.get("judgments", 0),
        "e2e_safety_probe_complete": e2e_complete,
        "limitation": "Development metrics use repeated stochastic outputs on the same fixed cohorts. Case IDs, not run rows, are the resampling units. Results do not establish clinical validity or broad overload mitigation.",
    }
    output = RESULTS / "phase7_analysis.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    gate = {
        "status": "complete" if complete else "incomplete",
        "architecture_freeze_sha256": result["architecture_freeze_sha256"],
        "complete_primary_runs": runs_complete, "missing_primary_responses": missing_responses,
        "missing_primary_scores": missing_scores, "judge_stability_judgments": judge.get("judgments", 0),
        "e2e_safety_probe_complete": e2e_complete, "supported_default": decision["supported_default"],
        "dynamic_promoted_to_general_default": decision["dynamic_promoted_to_general_default"],
        "decision_rule_applied_before_final": True,
    }
    (REPORT_DIR / "development_gate.json").write_text(json.dumps(gate, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_markdown(result)
    return result


def _write_markdown(result: dict):
    lines = ["# Phase 7: Architecture Finalization and Independent Validation", "",
             f"**Development gate:** {result['status']}", "",
             f"**Supported default by the preregistered rule:** {result['decision']['supported_default']}", "",
             "## Primary repeated development results", "",
             "Means below summarize three fresh response runs on fixed development cases. The confidence intervals resample case IDs as clusters; repeated responses are not counted as independent cases.", "",
             "| Benchmark | Full mean (3 runs) | Dynamic mean (3 runs) | Dynamic − Full | Clustered 95% CI | Cases with 3 paired runs | Missing responses / scores |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for benchmark, item in result["primary_endpoints"].items():
        ci = item["case_clustered_dynamic_minus_full"].get("ci95")
        fmt = lambda value: "—" if value is None else f"{value:.4f}"
        lines.append(f"| {benchmark} | {fmt(item['mean_of_three_run_means']['full_pipeline'])} | {fmt(item['mean_of_three_run_means']['agentic'])} | {fmt(item['case_clustered_dynamic_minus_full']['mean'])} | {f'[{fmt(ci[0])}, {fmt(ci[1])}]' if ci else '—'} | {item['case_clustered_dynamic_minus_full']['complete_across_all_three_runs']} | {item['missing_response_records_across_three_runs']} / {item['missing_score_records_across_three_runs']} |")
    lines += ["", "Per run, the JSON artifact includes score means and variation, paired wins/ties/losses, retries and errors, token and cost totals, latency, selected context, capability routing, shared Safety rates, and memory chunk coverage.", "",
              "## Routing, judge, and safety stability", "",
              f"B3 route agreement across three repetitions: `{json.dumps(result['route_and_evidence_stability_B3'], ensure_ascii=False)}`.", "",
              f"Blind judge repeatability: `{json.dumps(result['judge_stability'], ensure_ascii=False)}`.", "",
              f"Separate end-to-end B3 Safety probe: `{json.dumps(result['end_to_end_safety_probe'], ensure_ascii=False)}`.", "",
              "Canonical fail-closed LunaSafety remains unchanged. The Phase 6 uncertainty verifier remains research-only. Synthetic safety results and prior CRADLE development analyses are not clinical validation.", "",
              "## Context interference", "",
              "Phase 1B and Phase 5 context diagnostics are reused without rerunning them. Their direct-context interventions remain separate from native retrieval runs; Phase 1B's 127 variants belong to six construction families and are not 127 independent scenarios. See the source inventory and cohort-specific analyses in the JSON artifact and Phase 1B/Phase 5 reports. No broad overload-mitigation claim is made.", "",
              "## Architecture inventory and decision", "",
              "The retained architecture uses Full Pipeline with FixedFullContextRouterV3 as the initial default; Dynamic Agentic with EvidenceContextRouterV3 is the comparison. Both use LunaSafety, Neo4j GraphMemory with consent-gated Adaptive Listwise and Hybrid fallback, fixed benchmark Chroma indexes, and the frozen Unified Benchmark Engine 2.0.0. Refinement and the Phase 6 uncertainty verifier are not promoted. Long user turns are embedded in overlapping bounded windows and reduced to one normalized mean vector while their original text remains stored. The implemented correction is scoped to owner-scoped history replay in the canonical evaluation adapter.", "",
              f"Decision evidence: `{json.dumps(result['decision'], ensure_ascii=False)}`.", "",
              "## Independent evaluation availability", "",
              "Only the sealed B3 cohort is eligible for a fresh independent final run (160 cases). B1 has no registered fresh cohort. The 150-case B2 cohort is excluded because metadata records prior independent evaluation exposure. CRADLE test is not accessed. The B3 final run is authorized only after the development gate and writes no protected question or answer content to aggregate summaries.", "",
              "## Limits", "",
              result["limitation"], "",
              "The noninferiority margins are operational thresholds specified in advance, not clinically validated minimal important differences. Provider stochasticity is not controlled by a generation seed. The evaluator judge and benchmark labels have their stated scope and limitations.", ""]
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "phase7_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    outcome = analyze()
    print(json.dumps({"status": outcome["status"], "supported_default": outcome["decision"]["supported_default"],
                      "missing_primary_responses": outcome["missing_primary_responses"],
                      "missing_primary_scores": outcome["missing_primary_scores"]}, indent=2))
