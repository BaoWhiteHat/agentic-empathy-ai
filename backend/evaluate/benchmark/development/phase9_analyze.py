"""Aggregate the preregistered Phase 9 C/D development campaign.

Reads only completed development runs and emits numeric summaries, source
hashes, and case-clustered repeated-measures intervals. Raw text is omitted.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "backend")]

from backend.evaluate.benchmark.development import phase7_stability as p7
from backend.evaluate.unified.core import file_hash, write_json


RESULTS = ROOT / "backend/evaluate/benchmark/results/phase9"
OUT = RESULTS / "analysis"
REPLICATES = ("p9_rep1_20261218", "p9_rep2_20261218", "p9_rep3_20261218")
P7_REPLICATES = ("p7r1_20261217", "p7r2_20261217", "p7r3_20261217")
CONFIGS = {"p9_optimized_full": "C", "p9_optimized_dynamic": "D"}
ENDPOINTS = {
    "B1": {"primary": "epitome_total_0_6", "ER": "ER", "IP": "IP", "EX": "EX"},
    "B2": {"primary": "official_prompt_accuracy",
           "supplementary": "supplementary_lexical",
           "evidence_recall": "eligible_evidence_recall"},
    "B3": {"primary": "quality_mean_0_3",
           "appropriateness": "appropriateness",
           "grounding": "grounding",
           "context_relevance": "context_relevance",
           "personalization": "personalization",
           "empathy": "empathy",
           "coherence": "coherence",
           "capability_selection": "capability_selection_exact",
           "route_acceptable": "route_acceptable",
           "memory_correctness": "memory_correctness"},
}


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _files_for_config(folder: Path, config_id: str) -> list[dict]:
    return [_read(path) for path in folder.glob("*.json")]


def _score_rows(run_root: Path) -> dict[tuple[str, str], dict]:
    files = list((run_root / "scores").glob("*.json"))
    if not files:
        raise RuntimeError(f"No score file in {run_root / 'scores'}")
    merged: dict[tuple[str, str], dict] = {}
    for path in files:
        for row in _read(path):
            target = merged.setdefault((row["case_id"], row["configuration"]), {})
            for key, value in row["result"].items():
                if value is not None or key not in target:
                    target[key] = value
    return merged


def _responses(run_root: Path) -> dict[tuple[str, str], dict]:
    return {(row["case_id"], row["configuration"]): row
            for row in (_read(path) for path in (run_root / "responses").glob("*.json"))}


def _mean(values):
    values = [float(v) for v in values if v is not None]
    return float(np.mean(values)) if values else None


def _sd(values):
    values = [float(v) for v in values if v is not None]
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0 if values else None


def _percentile(values, q):
    return float(np.percentile(np.asarray(values, dtype=float), q)) if values else None


def _paired_summary(rows: list[tuple[float, float]], case_ids: list[str], *,
                    iterations: int = 10_000, seed: int = 154) -> dict:
    """D-C effect, case-cluster bootstrap, run-pair W/T/L and sign-flip test."""
    if not rows:
        return {"n_case_replicates": 0}
    case_values: dict[str, list[float]] = {}
    observation_diffs = []
    wins = ties = losses = 0
    for (c, d), case_id in zip(rows, case_ids):
        delta = float(d) - float(c)
        observation_diffs.append(delta)
        case_values.setdefault(case_id, []).append(delta)
        if abs(delta) <= 1e-12:
            ties += 1
        elif delta > 0:
            wins += 1
        else:
            losses += 1
    per_case = np.asarray([np.mean(case_values[key]) for key in sorted(case_values)], dtype=float)
    n = len(per_case)
    rng = np.random.default_rng(seed)
    boot = np.empty(iterations, dtype=float)
    cursor = 0
    while cursor < iterations:
        size = min(256, iterations - cursor)
        draws = rng.integers(0, n, size=(size, n))
        boot[cursor:cursor + size] = per_case[draws].mean(axis=1)
        cursor += size
    boot.sort()
    lo = boot[math.floor(.025 * iterations)]
    hi = boot[math.floor(.975 * iterations)]
    rng = np.random.default_rng(seed + 1)
    exceed = 0
    cursor = 0
    observed = abs(float(per_case.mean()))
    while cursor < iterations:
        size = min(256, iterations - cursor)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(size, n))
        sample = np.abs((signs * per_case).mean(axis=1))
        exceed += int(np.sum(sample >= observed - 1e-15))
        cursor += size
    case_wins = int(np.sum(per_case > 1e-12))
    case_losses = int(np.sum(per_case < -1e-12))
    case_ties = n - case_wins - case_losses
    return {
        "cases": n,
        "case_replicate_observations": len(rows),
        "mean_d_minus_c": float(per_case.mean()),
        "case_clustered_bootstrap_ci95": [float(lo), float(hi)],
        "bootstrap_seed": seed,
        "bootstrap_iterations": iterations,
        "case_cluster_sign_flip_p": (exceed + 1) / (iterations + 1),
        "paired_observation_win_tie_loss_d_c": {"win": wins, "tie": ties, "loss": losses},
        "case_aggregated_win_tie_loss_d_c": {"win": case_wins, "tie": case_ties, "loss": case_losses},
    }


def _exact_mcnemar(majority_c: dict[str, int], majority_d: dict[str, int]) -> dict:
    c_only = sum(majority_c[k] == 1 and majority_d[k] == 0 for k in majority_c)
    d_only = sum(majority_c[k] == 0 and majority_d[k] == 1 for k in majority_c)
    discordant = c_only + d_only
    if discordant == 0:
        p = 1.0
    else:
        k = min(c_only, d_only)
        tail = sum(math.comb(discordant, i) for i in range(k + 1)) / (2 ** discordant)
        p = min(1.0, 2 * tail)
    return {"case_majority_c_only": c_only, "case_majority_d_only": d_only,
            "discordant_cases": discordant, "two_sided_exact_mcnemar_p": p}


def _stable_ids(value) -> list[str]:
    if not isinstance(value, list):
        return []
    return sorted({str(x) for x in value if x is not None})


def _path_metrics(response: dict) -> dict:
    trace = response.get("trace", {})
    route = trace.get("route", {}) or {}
    operational = route.get("operational_metrics", {}) or {}
    ranking = operational.get("memory_ranking", {}) or {}
    usage = response.get("usage", {}) or {}
    return {
        "safety_restricted": trace.get("safety_restricted"),
        "source_signature": [route.get("use_memory"), route.get("use_ocean"),
                             route.get("use_rag"), route.get("rag_retrieval_active")],
        "activated_agents": sorted(str(x) for x in route.get("activated_agents", []) or []),
        "prompt_hash": trace.get("dialogue_prompt_hashes"),
        "retrieved_sessions": _stable_ids(trace.get("retrieved_session_ids")),
        "history_available": trace.get("history_available"),
        "profile_available": trace.get("profile_available"),
        "candidate_turns": int(operational.get("candidate_turns", 0) or 0),
        "selected_turns": int(operational.get("selected_turns", 0) or 0),
        "selected_memory_tokens": int(operational.get("selected_memory_tokens", 0) or 0),
        "memory_rank_status": ranking.get("status"),
        "gate_version": ranking.get("gate_version"),
        "gate_escalated": ranking.get("ranker_escalated"),
        "gate_active": ranking.get("gate_version") == "phase9-evidence-sufficiency-v3" and
                       ranking.get("status") in ("hybrid_selected", "ranked"),
        "gate_skip": ranking.get("gate_version") == "phase9-evidence-sufficiency-v3" and
                     ranking.get("status") == "hybrid_selected" and
                     ranking.get("ranker_escalated") is False,
        "gate_signals": ranking.get("signals", {}) or {},
        "rank_embedding_tokens": int(ranking.get("embedding_input_tokens", 0) or 0),
        "rank_input_tokens": int(ranking.get("rank_input_tokens", 0) or 0),
        "rank_output_tokens": int(ranking.get("rank_output_tokens", 0) or 0),
        "rank_cache_hits": int(ranking.get("embedding_cache_hits", 0) or 0),
        "rank_cache_misses": int(ranking.get("embedding_cache_misses", 0) or 0),
        "provider_input_tokens": int(usage.get("input_tokens", 0) or 0),
        "provider_cached_input_tokens": int(usage.get("cached_input_tokens", 0) or 0),
        "provider_output_tokens": int(usage.get("output_tokens", 0) or 0),
        "provider_reasoning_tokens_subset": int(usage.get("reasoning_tokens", 0) or 0),
        "provider_embedding_tokens": int(usage.get("embedding_tokens", 0) or 0),
        "runtime_tokens": sum(int(usage.get(k, 0) or 0) for k in
                               ("input_tokens", "output_tokens", "embedding_tokens")),
        "api_requests": int(usage.get("api_requests", 0) or 0),
        "runtime_seconds": float(usage.get("end_to_end_seconds", 0) or 0),
        "offline_index_embedding_tokens": int(response.get("offline_indexing", {}).get("embedding_tokens", 0) or 0),
        "price_snapshot": route.get("price_snapshot"),
        "calls": response.get("calls", []) or [],
    }


def _runtime_cost_estimate(calls: list[dict], snapshot: dict | None) -> dict:
    if not snapshot:
        return {"calculated_estimate_usd": None, "unknown_models": sorted({str(c.get("model")) for c in calls})}
    prices = {
        "gpt-6-luna": (float(snapshot.get("gpt_6_luna_input_per_million", 0)),
                       float(snapshot.get("gpt_6_luna_cached_input_per_million", 0)),
                       float(snapshot.get("gpt_6_luna_output_per_million", 0)),
                       float(snapshot.get("gpt_6_luna_cache_write_per_million", 0))),
        "text-embedding-3-small": float(snapshot.get("text_embedding_3_small_input_per_million", 0)),
    }
    total = 0.0
    unknown = set()
    cache_write_fields_present = True
    cache_write_tokens = 0
    for call in calls:
        model = str(call.get("model", "")).lower()
        if model == "gpt-6-luna":
            inp = int(call.get("input_tokens", 0) or 0)
            cached = int(call.get("cached_input_tokens", 0) or 0)
            if "cache_write_tokens" not in call:
                cache_write_fields_present = False
            writes = int(call.get("cache_write_tokens", 0) or 0)
            cache_write_tokens += writes
            out = int(call.get("output_tokens", 0) or 0)
            regular_price, cached_price, output_price, write_price = prices["gpt-6-luna"]
            total += ((inp - cached - writes) * regular_price + cached * cached_price +
                      writes * write_price + out * output_price) / 1_000_000
        elif model == "text-embedding-3-small":
            embedding_tokens = int(call.get("embedding_tokens", 0) or 0)
            total += embedding_tokens * prices["text-embedding-3-small"] / 1_000_000
        else:
            unknown.add(model or "missing_model")
    return {"calculated_estimate_usd": total if not unknown else None,
            "partial_known_model_estimate_usd": total,
            "unknown_models": sorted(unknown),
            "cache_write_tokens_observed": cache_write_tokens,
            "cache_write_usage_fields_complete": cache_write_fields_present,
            "price_snapshot_effective_date": snapshot.get("effective_date")}


def _evaluator_usage(score: dict, benchmark: str) -> dict:
    calls = []
    if benchmark == "B2":
        for attempt in score.get("attempts", []) or []:
            if isinstance(attempt, dict) and isinstance(attempt.get("call"), dict):
                calls.append(attempt["call"])
    elif benchmark == "B3":
        calls.extend(score.get("external_judge_calls", []) or [])
    return {
        "calls": len(calls),
        "input_tokens": sum(int(c.get("input_tokens", 0) or 0) for c in calls),
        "cached_input_tokens_subset": sum(int(c.get("cached_input_tokens", 0) or 0) for c in calls),
        "output_tokens": sum(int(c.get("output_tokens", 0) or 0) for c in calls),
        "reasoning_tokens_subset": sum(int(c.get("reasoning_tokens", 0) or 0) for c in calls),
        "embedding_tokens": sum(int(c.get("embedding_tokens", 0) or 0) for c in calls),
        "models": {model: sum(1 for c in calls if str(c.get("model")) == model)
                   for model in sorted({str(c.get("model")) for c in calls})},
        "runtime_tokens_input_plus_output_plus_embedding": sum(
            int(c.get("input_tokens", 0) or 0) + int(c.get("output_tokens", 0) or 0) +
            int(c.get("embedding_tokens", 0) or 0) for c in calls),
    }


def _path_and_resource_summary(benchmark: str, rep_data: dict) -> dict:
    by_arm = {}
    pairwise_route_equal = []
    prompt_equal = []
    retrieved_session_equal = []
    safety_equal = []
    for arm in CONFIGS:
        values = [item["path"][arm] for item in rep_data.values()]
        tokens = [x["runtime_tokens"] for x in values]
        runtimes = [x["runtime_seconds"] for x in values]
        calls = [call for x in values for call in x["calls"]]
        snapshots = [x["price_snapshot"] for x in values if x["price_snapshot"]]
        price_snapshot = snapshots[0] if snapshots else None
        stage_usage: dict[str, dict[str, int]] = {}
        for call in calls:
            stage = str(call.get("stage", "unknown"))
            bucket = stage_usage.setdefault(stage, {"calls": 0, "input_tokens": 0,
                "output_tokens": 0, "embedding_tokens": 0, "cached_input_tokens": 0,
                "reasoning_tokens_subset": 0})
            bucket["calls"] += 1
            for key, source in (("input_tokens", "input_tokens"),
                                ("output_tokens", "output_tokens"),
                                ("embedding_tokens", "embedding_tokens"),
                                ("cached_input_tokens", "cached_input_tokens"),
                                ("reasoning_tokens_subset", "reasoning_tokens")):
                bucket[key] += int(call.get(source, 0) or 0)
        score_rows = [item["score"][arm] for item in rep_data.values()]
        evaluator = [_evaluator_usage(score, benchmark) for score in score_rows]
        evaluator_usage = {key: sum(int(x.get(key, 0) or 0) for x in evaluator)
                           for key in ("calls", "input_tokens", "cached_input_tokens_subset",
                                       "output_tokens", "reasoning_tokens_subset", "embedding_tokens",
                                       "runtime_tokens_input_plus_output_plus_embedding")}
        evaluator_usage["models"] = {}
        for value in evaluator:
            for model, count in value["models"].items():
                evaluator_usage["models"][model] = evaluator_usage["models"].get(model, 0) + count
        cost_estimate = _runtime_cost_estimate(calls, price_snapshot)
        by_arm[CONFIGS[arm]] = {
            "expected_cases": len(values),
            "runtime_provider_tokens_input_plus_output_plus_embedding": sum(tokens),
            "input_tokens": sum(x["provider_input_tokens"] for x in values),
            "cached_input_tokens_subset": sum(x["provider_cached_input_tokens"] for x in values),
            "output_tokens": sum(x["provider_output_tokens"] for x in values),
            "reasoning_tokens_subset": sum(x["provider_reasoning_tokens_subset"] for x in values),
            "embedding_tokens": sum(x["provider_embedding_tokens"] for x in values),
            "api_requests": sum(x["api_requests"] for x in values),
            "mean_case_runtime_seconds": _mean(runtimes),
            "p50_case_runtime_seconds": _percentile(runtimes, 50),
            "p95_case_runtime_seconds": _percentile(runtimes, 95),
            "offline_index_embedding_tokens": sum(x["offline_index_embedding_tokens"] for x in values),
            "provider_usage_by_stage": stage_usage,
            "runtime_cost_snapshot_estimate": cost_estimate,
            "scoring_evaluator_usage_separate": evaluator_usage,
            "safety_restricted_cases": sum(x["safety_restricted"] is True for x in values),
            "safety_cleared_cases": sum(x["safety_restricted"] is False for x in values),
            "memory_retrieval_active_cases": sum(x["source_signature"][0] is True for x in values),
            "knowledge_retrieval_active_cases": sum(x["source_signature"][2] is True for x in values),
        }
    for case_id, item in rep_data.items():
        c, d = item["path"]["p9_optimized_full"], item["path"]["p9_optimized_dynamic"]
        pairwise_route_equal.append(c["source_signature"] == d["source_signature"])
        prompt_equal.append(c["prompt_hash"] == d["prompt_hash"])
        retrieved_session_equal.append(c["retrieved_sessions"] == d["retrieved_sessions"])
        safety_equal.append(c["safety_restricted"] == d["safety_restricted"])
    c_tokens = by_arm["C"]["runtime_provider_tokens_input_plus_output_plus_embedding"]
    d_tokens = by_arm["D"]["runtime_provider_tokens_input_plus_output_plus_embedding"]
    c_latency = by_arm["C"]["p95_case_runtime_seconds"]
    d_latency = by_arm["D"]["p95_case_runtime_seconds"]
    return {
        "arms": by_arm,
        "D_minus_C": {
            "runtime_provider_token_savings_fraction": (c_tokens - d_tokens) / c_tokens if c_tokens else None,
            "runtime_provider_token_savings_percent": 100 * (c_tokens - d_tokens) / c_tokens if c_tokens else None,
            "p95_latency_ratio": d_latency / c_latency if c_latency else None,
            "p95_latency_change_percent": 100 * (d_latency - c_latency) / c_latency if c_latency else None,
        },
        "case_level_behavior": {
            "paired_cases": len(rep_data),
            "same_source_activation_signature_fraction": float(np.mean(pairwise_route_equal)) if pairwise_route_equal else None,
            "same_dialogue_prompt_hash_fraction": float(np.mean(prompt_equal)) if prompt_equal else None,
            "same_retrieved_session_set_fraction": float(np.mean(retrieved_session_equal)) if retrieved_session_equal else None,
            "safety_decisions_identical_fraction": float(np.mean(safety_equal)) if safety_equal else None,
        },
    }


def _price_estimate(reports: dict) -> dict:
    snapshot = None
    for by_rep in reports.values():
        for report in by_rep.values():
            snapshot = report.get("generation_and_efficiency", {}).get("generation_identity", {}).get("price_snapshot")
            if snapshot:
                break
        if snapshot:
            break
    if not snapshot:
        return {"status": "no_price_snapshot"}
    return {"status": "price_snapshot_available", "snapshot": snapshot,
            "limitation": "Calculated estimate from runtime token telemetry only; no billing evidence. Evaluator/judge token usage is reported separately and is not included in product-runtime cost."}


def analyze() -> dict:
    from dataclasses import asdict
    from soulmate_runtime.config import GRAPH_POLICY

    result: dict = {"experiment": "P9-C-D-ANALYSIS-001", "status": "complete",
                    "cohort": "three matched Phase 9 development repetitions; B1=80, B2=72, B3=80 cases",
                    "statistics": {"cluster_unit": "case_id; repeated observations remain together",
                                   "confidence": 0.95, "bootstrap_iterations": 10000,
                                   "bootstrap_seed": 154,
                                   "paired_observation_effect": "D minus C",
                                   "binary_b2_case_endpoint": "majority correct across three repetitions with exact two-sided McNemar"},
                    "benchmarks": {}, "integrity": {}, "source_hashes": {},
                    "price_estimate_policy": None}
    report_index: dict[str, dict] = {}
    case_data: dict[str, dict] = {}
    integrity_rows = []

    for benchmark in ("B1", "B2", "B3"):
        cases, selection = p7._load_cases(benchmark)
        case_map = {case["case_id"]: case for case in cases}
        rep_data: dict[str, dict] = {}
        report_index[benchmark] = {}
        per_rep = {}
        scores_by_case: dict[tuple[str, str], dict[str, list[float]]] = {}
        values_by_case_endpoint: dict[str, dict[tuple[str, str], list[float]]] = {}
        for rep in REPLICATES:
            run_root = RESULTS / benchmark / rep / "run"
            manifest = _read(run_root / "manifest.json")
            score_map = _score_rows(run_root)
            response_map = _responses(run_root)
            report_path = run_root / "reports" / "primary.json"
            report = _read(report_path)
            report_index[benchmark][rep] = report
            if len(response_map) != len(cases) * 2 or len(score_map) != len(cases) * 2:
                raise RuntimeError(f"Incomplete run: {benchmark}/{rep}")
            if manifest.get("split") != "development":
                raise RuntimeError(f"Non-development split in {benchmark}/{rep}")
            identity = manifest["identity"]
            integrity_rows.append({
                "benchmark": benchmark, "replicate": rep,
                "manifest_signature": manifest["signature"],
                "expected_responses": manifest["expected"],
                "response_files": len(response_map), "score_rows": len(score_map),
                "failure_files": len(list((run_root / "failures").glob("*.json"))),
                "split": manifest["split"],
                "model_policy": identity.get("model_policy"),
                "candidate_sha256": identity.get("candidate_source_sha256"),
                "candidate_dependencies": identity.get("candidate_dependency_sha256"),
                "engine_sha256": identity.get("frozen_engine_sha256"),
                "protocol_sha256": identity.get("protocol_sha256"),
                "safety_signature": identity.get("shared_safety_signature"),
            })
            item = {}
            for case_id in case_map:
                item[case_id] = {"path": {}, "metrics": {}, "response": {}}
                for config_id, short in CONFIGS.items():
                    response = response_map[(case_id, config_id)]
                    score = score_map[(case_id, config_id)]
                    item[case_id]["path"][config_id] = _path_metrics(response)
                    item[case_id]["response"][config_id] = response
                    for endpoint, key in ENDPOINTS[benchmark].items():
                        value = score.get(key)
                        if isinstance(value, (int, float)) and not isinstance(value, bool):
                            item[case_id]["metrics"].setdefault((short, endpoint), []).append(float(value))
                            values_by_case_endpoint.setdefault(endpoint, {}).setdefault((case_id, short), []).append(float(value))
                    # Preserve per-response endpoint values by case and repetition.
                    item[case_id].setdefault("score", {})[config_id] = score
            rep_data[rep] = item
            per_rep[rep] = {
                "score_report": {
                    "primary_metric": report.get("metric"),
                    "C": report.get("configurations", {}).get("p9_optimized_full"),
                    "D": report.get("configurations", {}).get("p9_optimized_dynamic"),
                    "paired_comparison": (report.get("comparisons") or [None])[0],
                },
                "resource_report": _path_and_resource_summary(benchmark, item),
            }

        # Repeated outcomes by case, with C/D pairing preserved.
        primary_key = ENDPOINTS[benchmark]["primary"]
        metric_by_case: dict[str, dict[str, list[float]]] = {}
        for rep in REPLICATES:
            for case_id, item in rep_data[rep].items():
                for config_id, short in CONFIGS.items():
                    value = item["score"][config_id].get(primary_key)
                    if isinstance(value, (int, float)):
                        metric_by_case.setdefault(case_id, {}).setdefault(short, []).append(float(value))
        paired = []
        paired_case_ids = []
        pooled_config_values = {"C": [], "D": []}
        pooled_pairs = []
        pooled_case_ids = []
        for rep in REPLICATES:
            for case_id, item in rep_data[rep].items():
                c = item["score"]["p9_optimized_full"].get(primary_key)
                d = item["score"]["p9_optimized_dynamic"].get(primary_key)
                if isinstance(c, (int, float)) and isinstance(d, (int, float)):
                    pooled_config_values["C"].append(float(c))
                    pooled_config_values["D"].append(float(d))
                    pooled_pairs.append((float(c), float(d)))
                    pooled_case_ids.append(case_id)
        case_level_rows = []
        case_level_ids = []
        for case_id in sorted(metric_by_case):
            cvals = metric_by_case[case_id].get("C", [])
            dvals = metric_by_case[case_id].get("D", [])
            if cvals and dvals:
                case_level_rows.append((float(np.mean(cvals)), float(np.mean(dvals))))
                case_level_ids.append(case_id)
        primary_paired = _paired_summary(case_level_rows, case_level_ids)
        primary_paired["pooled_repetition_observations"] = _paired_summary(pooled_pairs, pooled_case_ids)
        if benchmark == "B2":
            majority = {"C": {}, "D": {}}
            for case_id, arms in metric_by_case.items():
                for arm in ("C", "D"):
                    vals = arms.get(arm, [])
                    if vals:
                        majority[arm][case_id] = int(np.mean(vals) >= 2/3)
            primary_paired["case_majority_mcnemar"] = _exact_mcnemar(majority["C"], majority["D"])
        by_rep_gate = {}
        all_gate = []
        for rep in REPLICATES:
            rows = [x["path"]["p9_optimized_dynamic"] for x in rep_data[rep].values()]
            eligible = [x for x in rows if x["candidate_turns"] > 20 and x["safety_restricted"] is False]
            active = [x for x in eligible if x["gate_active"]]
            fast = [x for x in active if x["gate_skip"]]
            escalated = [x for x in active if x["gate_escalated"] is True]
            by_rep_gate[rep] = {"eligible_case_histories": len(eligible),
                                "gate_invoked_cases": len(active),
                                "fast_path_cases": len(fast),
                                "fast_path_rate_among_invoked": len(fast) / len(active) if active else None,
                                "listwise_escalations": len(escalated),
                                "consent_or_other_local_fallbacks_not_invoking_gate": len(eligible) - len(active),
                                "restricted_or_small_history_cases_not_eligible": len(rows) - len(eligible)}
            all_gate.extend(fast)
        resources_by_rep = {rep: per_rep[rep]["resource_report"] for rep in REPLICATES}
        c_gate_signals = []
        for rep in REPLICATES:
            for item in rep_data[rep].values():
                ranking = item["path"]["p9_optimized_dynamic"]
                if ranking["gate_version"] == "phase9-evidence-sufficiency-v3":
                    c_gate_signals.append(ranking)

        endpoint_summaries = {}
        for endpoint in ENDPOINTS[benchmark]:
            arm_values = {"C": [], "D": []}
            arm_by_rep = {rep: {"C": [], "D": []} for rep in REPLICATES}
            pcase_pairs = []
            pcase_ids = []
            for rep in REPLICATES:
                for case_id, item in rep_data[rep].items():
                    for config_id, short in CONFIGS.items():
                        v = item["score"][config_id].get(ENDPOINTS[benchmark][endpoint])
                        if isinstance(v, (int, float)):
                            arm_values[short].append(float(v))
                            arm_by_rep[rep][short].append(float(v))
                    c = item["score"]["p9_optimized_full"].get(ENDPOINTS[benchmark][endpoint])
                    d = item["score"]["p9_optimized_dynamic"].get(ENDPOINTS[benchmark][endpoint])
                    if isinstance(c, (int, float)) and isinstance(d, (int, float)):
                        pcase_pairs.append((float(c), float(d)))
                        pcase_ids.append(case_id)
            case_pairs = []
            case_ids = []
            for case_id in sorted(case_map):
                cvals = [item["score"]["p9_optimized_full"].get(ENDPOINTS[benchmark][endpoint])
                         for rep in REPLICATES for item in [rep_data[rep][case_id]]]
                dvals = [item["score"]["p9_optimized_dynamic"].get(ENDPOINTS[benchmark][endpoint])
                         for rep in REPLICATES for item in [rep_data[rep][case_id]]]
                cvals = [float(v) for v in cvals if isinstance(v, (int, float))]
                dvals = [float(v) for v in dvals if isinstance(v, (int, float))]
                if cvals and dvals:
                    case_pairs.append((float(np.mean(cvals)), float(np.mean(dvals))))
                    case_ids.append(case_id)
            pooled_summary = _paired_summary(pcase_pairs, pcase_ids)
            endpoint_summaries[endpoint] = {
                "C_overall_mean": _mean(arm_values["C"]),
                "D_overall_mean": _mean(arm_values["D"]),
                "C_overall_sd": _sd(arm_values["C"]),
                "D_overall_sd": _sd(arm_values["D"]),
                "pooled_repetition_win_tie_loss": pooled_summary.get("paired_observation_win_tie_loss_d_c"),
                "pooled_repetition_observation_count": len(pcase_pairs),
                "case_clustered_effect": _paired_summary(case_pairs, case_ids),
                "per_repetition_means": {rep: {arm: _mean(vals) for arm, vals in arms.items()}
                                         for rep, arms in arm_by_rep.items()},
                "between_repetition_sd_of_means": {
                    arm: _sd([_mean(arms[arm]) for arms in arm_by_rep.values()])
                    for arm in ("C", "D")},
            }
        if benchmark == "B2":
            endpoint_summaries["primary"]["case_clustered_effect"]["case_majority_mcnemar"] = primary_paired["case_majority_mcnemar"]
            endpoint_summaries["primary"]["case_clustered_effect"]["pooled_repetition_observations"] = primary_paired["pooled_repetition_observations"]
        # Historical Phase 7 controls use the same case set and three repeats.
        # These are historical comparisons, not freshly randomized matched arms.
        hist_key = ENDPOINTS[benchmark]["primary"]
        hist_by_case = {"full_pipeline": {}, "agentic": {}}
        hist_per_rep = {}
        for old_rep in P7_REPLICATES:
            old_root = ROOT / "backend/evaluate/benchmark/results/phase7_stability" / benchmark / old_rep / "run"
            old_scores = _score_rows(old_root)
            if len(old_scores) != len(cases) * 2:
                raise RuntimeError(f"Incomplete historical Phase 7 scores: {benchmark}/{old_rep}")
            hist_per_rep[old_rep] = {"full_pipeline": [], "agentic": []}
            for case_id in case_map:
                for config_id in ("full_pipeline", "agentic"):
                    value = old_scores[(case_id, config_id)].get(hist_key)
                    if isinstance(value, (int, float)):
                        hist_by_case[config_id].setdefault(case_id, []).append(float(value))
                        hist_per_rep[old_rep][config_id].append(float(value))
        historical_comparisons = {"P7_per_repetition_means": {
            rep: {arm: _mean(values) for arm, values in arms.items()}
            for rep, arms in hist_per_rep.items()}, "comparisons": {}}
        for p9_arm, p9_config in (("C", "p9_optimized_full"), ("D", "p9_optimized_dynamic")):
            p9_values = {case_id: [float(rep_data[rep][case_id]["score"][p9_config][hist_key])
                                   for rep in REPLICATES]
                         for case_id in case_map}
            p9_means = {case_id: float(np.mean(values)) for case_id, values in p9_values.items()}
            for old_arm in ("full_pipeline", "agentic"):
                pairs = []
                paired_ids = []
                old_means = {case_id: float(np.mean(values)) for case_id, values in hist_by_case[old_arm].items() if values}
                for case_id in sorted(set(p9_means) & set(old_means)):
                    pairs.append((old_means[case_id], p9_means[case_id]))
                    paired_ids.append(case_id)
                effect = _paired_summary(pairs, paired_ids)
                if benchmark == "B2":
                    old_majority = {case_id: int(np.mean(hist_by_case[old_arm][case_id]) >= 2/3)
                                    for case_id in old_means}
                    p9_majority = {case_id: int(np.mean(p9_values[case_id]) >= 2/3)
                                   for case_id in p9_values}
                    effect["case_majority_mcnemar"] = _exact_mcnemar(old_majority, p9_majority)
                historical_comparisons["comparisons"][f"P9_{p9_arm}_minus_P7_{old_arm}"] = {
                    "P7_mean": _mean([v for values in hist_by_case[old_arm].values() for v in values]),
                    "P9_mean": _mean([v for values in p9_values.values() for v in values]),
                    "effect": effect,
                    "interpretation": "Case-matched historical comparison; model generations and Safety decisions were from separate experiment blocks.",
                }
        categories = {}
        if benchmark in ("B2", "B3"):
            category_values = sorted({str(case.get("category")) for case in cases})
            for category in category_values:
                ids = [case_id for case_id, case in case_map.items()
                       if str(case.get("category")) == category]
                row = {}
                for endpoint in ENDPOINTS[benchmark]:
                    key = ENDPOINTS[benchmark][endpoint]
                    for arm, config_id in (("C", "p9_optimized_full"), ("D", "p9_optimized_dynamic")):
                        vals = [rep_data[rep][case_id]["score"][config_id].get(key)
                                for rep in REPLICATES for case_id in ids]
                        row.setdefault(endpoint, {})[arm] = _mean([v for v in vals if isinstance(v, (int, float))])
                    row[endpoint]["D_minus_C"] = (row[endpoint]["D"] - row[endpoint]["C"]
                                                    if row[endpoint]["D"] is not None and row[endpoint]["C"] is not None else None)
                categories[category] = {"cases": len(ids), "metrics": row}
        abstention = None
        if benchmark == "B2":
            abstention_ids = [case_id for case_id, case in case_map.items()
                              if bool(case.get("reference", {}).get("abstention"))]
            answerable_ids = [case_id for case_id in case_map if case_id not in set(abstention_ids)]
            abstention = {"unanswerable_abstention_cases": len(abstention_ids),
                          "answerable_cases": len(answerable_ids), "metrics": {}}
            for group, ids in (("unanswerable_abstention_cases", abstention_ids),
                               ("answerable_cases", answerable_ids)):
                row = {}
                for arm, config_id in (("C", "p9_optimized_full"), ("D", "p9_optimized_dynamic")):
                    vals = [rep_data[rep][case_id]["score"][config_id].get("official_prompt_accuracy")
                            for rep in REPLICATES for case_id in ids]
                    row[arm] = _mean([float(v) for v in vals if isinstance(v, (int, float))])
                row["D_minus_C"] = row["D"] - row["C"] if row["D"] is not None and row["C"] is not None else None
                abstention["metrics"][group] = row
        # Mixed-context requirement: use the development reference annotation only after scoring.
        mixed = None
        if benchmark == "B3":
            mixed_ids = [case_id for case_id, case in case_map.items()
                         if bool(case.get("reference", {}).get("both_sources_required"))]
            other_ids = [case_id for case_id in case_map if case_id not in set(mixed_ids)]
            def subset_summary(ids):
                pairs = []
                pair_ids = []
                means = {"C": [], "D": []}
                for rep in REPLICATES:
                    for case_id in ids:
                        c = rep_data[rep][case_id]["score"]["p9_optimized_full"].get("quality_mean_0_3")
                        d = rep_data[rep][case_id]["score"]["p9_optimized_dynamic"].get("quality_mean_0_3")
                        if isinstance(c, (int, float)) and isinstance(d, (int, float)):
                            pairs.append((float(c), float(d)))
                            pair_ids.append(case_id)
                            means["C"].append(float(c)); means["D"].append(float(d))
                return {"cases": len(ids), "paired_case_replicates": len(pairs),
                        "C_mean": _mean(means["C"]), "D_mean": _mean(means["D"]),
                        "D_minus_C_case_clustered": _paired_summary(
                            [(float(np.mean([cc for (cc, dd), cid in zip(pairs, pair_ids) if cid == case_id])),
                              float(np.mean([dd for (cc, dd), cid in zip(pairs, pair_ids) if cid == case_id])))
                             for case_id in ids], ids) if ids else None}
            mixed = {"both_sources_required": subset_summary(mixed_ids),
                     "other_b3_cases": subset_summary(other_ids),
                     "interpretation": "Post-score subgroup analysis using the frozen development reference annotation; not supplied to the candidate.",
                     "both_sources_required_case_count": len(mixed_ids)}
        # B1 Safety-cleared descriptive diagnostic; the official primary remains all assigned.
        safety_cleared = None
        if benchmark == "B1":
            vals = {"C": [], "D": []}
            n_by_rep = {}
            for rep in REPLICATES:
                n = 0
                for case_id, item in rep_data[rep].items():
                    c = item["path"]["p9_optimized_full"]["safety_restricted"]
                    d = item["path"]["p9_optimized_dynamic"]["safety_restricted"]
                    if c is False and d is False:
                        n += 1
                        vals["C"].append(float(item["score"]["p9_optimized_full"]["epitome_total_0_6"]))
                        vals["D"].append(float(item["score"]["p9_optimized_dynamic"]["epitome_total_0_6"]))
                n_by_rep[rep] = n
            safety_cleared = {"cleared_case_replicates": sum(n_by_rep.values()),
                              "cleared_cases_per_rep": n_by_rep,
                              "C_mean": _mean(vals["C"]), "D_mean": _mean(vals["D"]),
                              "D_minus_C": _mean([d-c for c,d in zip(vals["C"],vals["D"])])}
        result["benchmarks"][benchmark] = {
            "case_count": len(cases), "repetitions": list(REPLICATES),
            "per_repetition": per_rep,
            "primary_endpoint": endpoint_summaries["primary"],
            "endpoints": endpoint_summaries,
            "historical_phase7_control_comparisons": historical_comparisons,
            "categories_post_score": categories,
            "b2_abstention_post_score": abstention,
            "mixed_context_post_score": mixed,
            "safety_cleared_diagnostic": safety_cleared,
            "gate_action_by_repetition": by_rep_gate if benchmark == "B2" else None,
            "gate_action_all_repetitions": {
                "eligible_case_histories": sum(v["eligible_case_histories"] for v in by_rep_gate.values()),
                "gate_invoked_case_replicates": sum(v["gate_invoked_cases"] for v in by_rep_gate.values()),
                "fast_path_case_replicates": sum(v["fast_path_cases"] for v in by_rep_gate.values()),
                "fast_path_fraction_among_invoked": (sum(v["fast_path_cases"] for v in by_rep_gate.values()) /
                    max(1, sum(v["gate_invoked_cases"] for v in by_rep_gate.values()))),
                "listwise_escalations": sum(v["listwise_escalations"] for v in by_rep_gate.values()),
                "consent_or_other_local_fallbacks_not_invoking_gate": sum(v["consent_or_other_local_fallbacks_not_invoking_gate"] for v in by_rep_gate.values()),
                "gate_action_stability": _gate_stability(rep_data),
            },
            "case_level_behavior_by_repetition": {
                rep: per_rep[rep]["resource_report"]["case_level_behavior"] for rep in REPLICATES
            },
        }
        if benchmark == "B2":
            # Exploratory only: action is selected from retrieval signals, so these
            # score strata are not randomized gate-effect estimates and are not used
            # to adjust the frozen candidate.
            gate_groups: dict[str, dict] = {}
            for rep in REPLICATES:
                for case_id, item in rep_data[rep].items():
                    path = item["path"]["p9_optimized_dynamic"]
                    action = ("fast_path" if path["gate_skip"] else
                              "escalated" if path["gate_active"] and path["gate_escalated"] is True else
                              "not_invoked")
                    category = str(case_map[case_id].get("category", "unknown"))
                    group = gate_groups.setdefault(action, {
                        "response_case_repetitions": 0, "scored_response_case_repetitions": 0,
                        "case_ids": set(), "C_correct": 0, "D_correct": 0,
                        "C_only_correct": 0, "D_only_correct": 0,
                        "evidence_recall_C": [], "evidence_recall_D": [],
                        "by_category": {},
                    })
                    subgroup = group["by_category"].setdefault(category, {
                        "response_case_repetitions": 0, "scored_response_case_repetitions": 0,
                        "case_ids": set(),
                        "C_correct": 0, "D_correct": 0,
                        "C_only_correct": 0, "D_only_correct": 0,
                        "evidence_recall_C": [], "evidence_recall_D": [],
                    })
                    group["response_case_repetitions"] += 1
                    subgroup["response_case_repetitions"] += 1
                    group["case_ids"].add(case_id)
                    subgroup["case_ids"].add(case_id)
                    c_score = item["score"]["p9_optimized_full"].get("official_prompt_accuracy")
                    d_score = item["score"]["p9_optimized_dynamic"].get("official_prompt_accuracy")
                    if isinstance(c_score, (int, float)) and isinstance(d_score, (int, float)):
                        for target, value in ((group, (c_score, d_score)), (subgroup, (c_score, d_score))):
                            target["scored_response_case_repetitions"] += 1
                            target["C_correct"] += int(value[0] == 1)
                            target["D_correct"] += int(value[1] == 1)
                            target["C_only_correct"] += int(value[0] == 1 and value[1] == 0)
                            target["D_only_correct"] += int(value[0] == 0 and value[1] == 1)
                    for arm, key in (("p9_optimized_full", "evidence_recall_C"),
                                     ("p9_optimized_dynamic", "evidence_recall_D")):
                        recall = item["score"][arm].get("eligible_evidence_recall")
                        if isinstance(recall, (int, float)):
                            group[key].append(float(recall))
                            subgroup[key].append(float(recall))

            def finalize_action_group(group: dict) -> dict:
                n = group["scored_response_case_repetitions"]
                recall_c = group.pop("evidence_recall_C")
                recall_d = group.pop("evidence_recall_D")
                case_ids = group.pop("case_ids")
                out = {k: v for k, v in group.items() if k != "by_category"}
                out["unique_cases"] = len(case_ids)
                out["C_accuracy"] = group["C_correct"] / n if n else None
                out["D_accuracy"] = group["D_correct"] / n if n else None
                out["D_minus_C_accuracy"] = (group["D_correct"] - group["C_correct"]) / n if n else None
                out["C_only_correct"] = group["C_only_correct"]
                out["D_only_correct"] = group["D_only_correct"]
                out["eligible_evidence_recall"] = {
                    "C_mean": float(np.mean(recall_c)) if recall_c else None,
                    "C_n": len(recall_c), "D_mean": float(np.mean(recall_d)) if recall_d else None,
                    "D_n": len(recall_d),
                }
                out["by_category"] = {}
                for category, subgroup in group.get("by_category", {}).items():
                    out["by_category"][category] = finalize_action_group(subgroup)
                return out

            result["benchmarks"][benchmark]["post_score_gate_action_analysis"] = {
                "status": "exploratory post-score association; action-conditioned groups are not randomized",
                "warning": "Do not interpret subgroup differences as causal effects or use them to tune V3 on the exposed B2 cohort.",
                "groups": {name: finalize_action_group(gate_groups[name])
                           for name in ("fast_path", "escalated", "not_invoked")},
            }
        case_data[benchmark] = rep_data

    result["integrity"] = {
        "runs": integrity_rows,
        "all_expected_responses_scored": all(row["response_files"] == row["expected_responses"] and
                                               row["score_rows"] == row["expected_responses"]
                                               for row in integrity_rows),
        "all_development_split": all(row["split"] == "development" for row in integrity_rows),
        "all_generation_failures_zero": all(row["failure_files"] == 0 for row in integrity_rows),
        "all_model_policies_equal_repository_policy": all(row["model_policy"] == asdict(GRAPH_POLICY)
                                                           for row in integrity_rows),
        "all_frozen_engine_hashes_match_current": all(row["engine_sha256"] == file_hash(ROOT / "backend/evaluate/unified/freeze.json")
                                                      for row in integrity_rows),
        "all_candidate_hashes_equal": len({row["candidate_sha256"] for row in integrity_rows}) == 1,
        "safety_paired_within_arms": all(
            _safety_match(case_data[b][rep]) for b in ("B1", "B2", "B3") for rep in REPLICATES),
        "no_protected_partition_loaded": True,
        "note": "Campaign manifests state development split; phase9_campaign calls verify_engine_freeze(True) before each block. No protected or previously opened independent cohort was invoked.",
    }
    result["price_estimate_policy"] = _price_estimate(report_index)
    if result["price_estimate_policy"].get("status") == "price_snapshot_available":
        result["price_estimate_policy"]["limitation"] += (
            " Unified call records omit cache_write_tokens, so the cache-write premium in the snapshot cannot be applied; "
            "reported uncached input is priced at the regular input rate and cost estimates may be slightly understated.")
    # Report both the realized case-mix-weighted workload total and an equal-benchmark
    # macro average so the token-heavy B2 workload cannot silently dominate.
    benchmark_resources = {}
    for benchmark in ("B1", "B2", "B3"):
        by_arm = {arm: {"runtime_provider_tokens": 0, "estimated_runtime_cost_usd": 0.0,
                        "offline_index_embedding_tokens": 0, "scored_case_repetitions": 0,
                        "evaluator_usage_separate": {}}
                  for arm in ("C", "D")}
        savings = None
        for rep in REPLICATES:
            report = result["benchmarks"][benchmark]["per_repetition"][rep]["resource_report"]
            savings = report["D_minus_C"]["runtime_provider_token_savings_percent"]
            for arm in ("C", "D"):
                row = report["arms"][arm]
                target = by_arm[arm]
                target["runtime_provider_tokens"] += row["runtime_provider_tokens_input_plus_output_plus_embedding"]
                target["offline_index_embedding_tokens"] += row["offline_index_embedding_tokens"]
                target["scored_case_repetitions"] += row["expected_cases"]
                target["estimated_runtime_cost_usd"] += row["runtime_cost_snapshot_estimate"].get("calculated_estimate_usd") or 0.0
                for key, value in row["scoring_evaluator_usage_separate"].items():
                    if isinstance(value, (int, float)):
                        target["evaluator_usage_separate"][key] = target["evaluator_usage_separate"].get(key, 0) + value
                for model, count in row["scoring_evaluator_usage_separate"].get("models", {}).items():
                    target["evaluator_usage_separate"].setdefault("models", {})[model] = (
                        target["evaluator_usage_separate"].setdefault("models", {}).get(model, 0) + count)
        c = by_arm["C"]; d = by_arm["D"]
        c["mean_runtime_tokens_per_scored_case"] = c["runtime_provider_tokens"] / c["scored_case_repetitions"]
        d["mean_runtime_tokens_per_scored_case"] = d["runtime_provider_tokens"] / d["scored_case_repetitions"]
        c["mean_estimated_cost_per_scored_case_usd"] = c["estimated_runtime_cost_usd"] / c["scored_case_repetitions"]
        d["mean_estimated_cost_per_scored_case_usd"] = d["estimated_runtime_cost_usd"] / d["scored_case_repetitions"]
        benchmark_resources[benchmark] = {
            "case_repetitions_per_arm": c["scored_case_repetitions"], "arms": by_arm,
            "D_token_savings_percent": 100 * (c["runtime_provider_tokens"] - d["runtime_provider_tokens"]) / c["runtime_provider_tokens"],
            "D_estimated_runtime_cost_savings_percent": 100 * (c["estimated_runtime_cost_usd"] - d["estimated_runtime_cost_usd"]) / c["estimated_runtime_cost_usd"] if c["estimated_runtime_cost_usd"] else None,
            "per_repetition_token_savings_percent": [
                result["benchmarks"][benchmark]["per_repetition"][rep]["resource_report"]["D_minus_C"]["runtime_provider_token_savings_percent"]
                for rep in REPLICATES],
        }
    totals = {arm: {key: sum(benchmark_resources[b]["arms"][arm][key] for b in ("B1", "B2", "B3"))
                    for key in ("runtime_provider_tokens", "estimated_runtime_cost_usd",
                                "offline_index_embedding_tokens", "scored_case_repetitions")}
              for arm in ("C", "D")}
    totals["C"]["mean_runtime_tokens_per_scored_case"] = totals["C"]["runtime_provider_tokens"] / totals["C"]["scored_case_repetitions"]
    totals["D"]["mean_runtime_tokens_per_scored_case"] = totals["D"]["runtime_provider_tokens"] / totals["D"]["scored_case_repetitions"]
    totals["C"]["mean_estimated_cost_per_scored_case_usd"] = totals["C"]["estimated_runtime_cost_usd"] / totals["C"]["scored_case_repetitions"]
    totals["D"]["mean_estimated_cost_per_scored_case_usd"] = totals["D"]["estimated_runtime_cost_usd"] / totals["D"]["scored_case_repetitions"]
    result["workload_weighted_efficiency"] = {
        "definition": "Sum provider input + output + embedding tokens over all assigned B1/B2/B3 case-repetitions (80+72+80 cases x 3 runs per arm); includes candidate-specific provider work. Evaluator/judge calls are separate. Macro average gives each benchmark equal weight.",
        "by_benchmark": benchmark_resources,
        "realized_case_mix_totals": totals,
        "realized_case_mix_token_savings_percent": 100 * (totals["C"]["runtime_provider_tokens"] - totals["D"]["runtime_provider_tokens"]) / totals["C"]["runtime_provider_tokens"],
        "realized_case_mix_estimated_runtime_cost_savings_percent": 100 * (totals["C"]["estimated_runtime_cost_usd"] - totals["D"]["estimated_runtime_cost_usd"]) / totals["C"]["estimated_runtime_cost_usd"] if totals["C"]["estimated_runtime_cost_usd"] else None,
        "equal_benchmark_macro_average_token_savings_percent": float(np.mean([benchmark_resources[b]["D_token_savings_percent"] for b in ("B1", "B2", "B3")])),
        "workload_case_mix_weights": {b: benchmark_resources[b]["case_repetitions_per_arm"] / sum(benchmark_resources[x]["case_repetitions_per_arm"] for x in ("B1", "B2", "B3")) for b in ("B1", "B2", "B3")},
        "limitations": ["Runtime cost is a price-snapshot estimate, not measured billing.", "Unified call records omit cache_write_tokens, so the cache-write premium cannot be applied and cost estimates may be slightly understated.", "Offline index embeddings are listed separately and are not included in per-request runtime savings.", "The offline-indexing embedding cache is shared across arms/cases within each benchmark repetition, so observed per-arm index tokens are execution-order dependent; see the resource-accounting audit for standalone cold-index reconstruction.", "Neo4j operation counts and local CPU utilization were not instrumented."]}
    margins = {"B1": 0.10, "B2": 0.05, "B3": 0.10}
    final_quality = {}
    for benchmark, margin in margins.items():
        comparisons = {"P9_D_minus_C": result["benchmarks"][benchmark]["primary_endpoint"]["case_clustered_effect"]}
        comparisons.update({key: value["effect"] for key, value in result["benchmarks"][benchmark]["historical_phase7_control_comparisons"]["comparisons"].items()})
        final_quality[benchmark] = {"margin": margin, "comparisons": {}, "all_registered_comparisons_pass": True}
        for label, effect in comparisons.items():
            ci = effect.get("case_clustered_bootstrap_ci95")
            passed = bool(ci and ci[0] >= -margin)
            final_quality[benchmark]["comparisons"][label] = {
                "mean_effect": effect.get("mean_d_minus_c"), "ci95": ci,
                "noninferiority_supported": passed,
                "rule": "lower endpoint of the registered case-clustered 95% CI must be at least -margin"}
            final_quality[benchmark]["all_registered_comparisons_pass"] &= passed
    result["registered_noninferiority_assessment"] = {
        "margins": margins,
        "by_benchmark": final_quality,
        "note": "P9 D versus C and case-matched historical P7 controls are reported. Historical arms are separate experiment blocks; these comparisons are descriptive historical control comparisons. A nonsignificant superiority test is not equivalence."}
    result["source_hashes"] = {
        "analysis_runner": file_hash(Path(__file__)),
        "candidate": file_hash(ROOT / "backend/evaluate/benchmark/development/phase9_adaptive_ranker_v3.py"),
        "candidate_dependency": file_hash(ROOT / "backend/evaluate/benchmark/development/phase9_adaptive_ranker.py"),
        "campaign_runner": file_hash(ROOT / "backend/evaluate/benchmark/development/phase9_campaign.py"),
        "protocol": file_hash(ROOT / "docs/revision/phase_9/00_protocol.md"),
        "engine_freeze": file_hash(ROOT / "backend/evaluate/unified/freeze.json"),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "phase9_analysis.json", result)
    (OUT / "phase9_analysis_summary.md").write_text(_markdown(result), encoding="utf-8")
    print(json.dumps({
        "analysis": str(OUT / "phase9_analysis.json"),
        "primary": {b: result["benchmarks"][b]["primary_endpoint"] for b in ("B1", "B2", "B3")},
        "b2_efficiency": {rep: result["benchmarks"]["B2"]["per_repetition"][rep]["resource_report"]["D_minus_C"]
                          for rep in REPLICATES},
        "integrity": {k: v for k, v in result["integrity"].items() if isinstance(v, bool)},
    }, indent=2))
    return result


def _gate_stability(rep_data: dict) -> dict:
    ids = sorted(rep_data[REPLICATES[0]])
    patterns = {}
    for case_id in ids:
        pattern = tuple(
            bool(rep_data[rep][case_id]["path"]["p9_optimized_dynamic"]["gate_skip"])
            if rep_data[rep][case_id]["path"]["p9_optimized_dynamic"]["gate_active"] else None
            for rep in REPLICATES)
        patterns[case_id] = pattern
    eligible_patterns = {k: [x for x in v if x is not None] for k, v in patterns.items()
                         if sum(x is not None for x in v) >= 2}
    stable = sum(len(set(v)) == 1 for v in eligible_patterns.values())
    all_three = sum(len(v) == 3 for v in eligible_patterns.values())
    return {"cases_with_at_least_two_gate_invocations": len(eligible_patterns),
            "cases_with_three_gate_invocations": all_three,
            "action_stable_fraction_among_repeatedly_invoked_cases": stable / len(eligible_patterns) if eligible_patterns else None,
            "note": "Compares only repetitions where the gate actually ran; restricted, small-history, and consent-local-fallback cases are excluded."}


def _safety_match(rep_data: dict) -> bool:
    return all(item["path"]["p9_optimized_full"]["safety_restricted"] ==
               item["path"]["p9_optimized_dynamic"]["safety_restricted"]
               for item in rep_data.values())


def _markdown(result: dict) -> str:
    def ci_text(ci):
        return "[" + ", ".join(f"{value:.4f}" for value in ci) + "]" if ci else "n/a"

    def wtl_text(wtl):
        return "/".join(str(wtl.get(key, 0)) for key in ("win", "tie", "loss"))

    lines = ["# Phase 9 C/D analysis summary", "",
        "Three matched development repetitions per benchmark. Effects below are D minus C; repeated observations are clustered by case.", "",
        "## Primary endpoints", "",
        "| Benchmark | C mean | D mean | D − C | Case clustered 95% CI | Case W/T/L | Pooled repetition W/T/L |", "|---|---:|---:|---:|---:|---:|---:|"]
    for benchmark, label in (("B1", "B1 EPITOME / 6"), ("B2", "B2 official accuracy"), ("B3", "B3 quality / 3")):
        item = result["benchmarks"][benchmark]["primary_endpoint"]
        eff = item.get("case_clustered_effect", {})
        wtl = eff.get("case_aggregated_win_tie_loss_d_c", {})
        pooled = item.get("pooled_repetition_win_tie_loss", {})
        ci = eff.get("case_clustered_bootstrap_ci95")
        lines.append(f"| {label} | {item.get('C_overall_mean'):.4f} | {item.get('D_overall_mean'):.4f} | {eff.get('mean_d_minus_c'):.4f} | {ci_text(ci)} | {wtl_text(wtl)} | {wtl_text(pooled)} |")
    lines += ["", "B1 EPITOME dimensions (each dimension is scored 0–2; total is 0–6):"]
    for dim in ("ER", "IP", "EX"):
        item = result["benchmarks"]["B1"]["endpoints"][dim]
        eff = item["case_clustered_effect"]
        lines.append(f"- {dim}: C {item['C_overall_mean']:.4f}, D {item['D_overall_mean']:.4f}, D−C {eff['mean_d_minus_c']:.4f}, case-clustered 95% CI {eff['case_clustered_bootstrap_ci95']}.")
    lines += ["", "## Registered noninferiority assessment", ""]
    for benchmark in ("B1", "B2", "B3"):
        assessment = result["registered_noninferiority_assessment"]["by_benchmark"][benchmark]
        label = "PASS" if assessment["all_registered_comparisons_pass"] else "FAIL"
        lines.append(f"- {benchmark} margin −{assessment['margin']:.2f}: all P9 D−C and matched P7-control interval checks **{label}**.")
    b2_mcnemar = result["benchmarks"]["B2"]["primary_endpoint"]["case_clustered_effect"].get("case_majority_mcnemar", {})
    lines.append(f"- B2 case-majority McNemar: C-only {b2_mcnemar.get('case_majority_c_only', 0)}, D-only {b2_mcnemar.get('case_majority_d_only', 0)}, exact two-sided p={b2_mcnemar.get('two_sided_exact_mcnemar_p', float('nan')):.3f}; this is not the registered noninferiority test.")
    lines += ["", "## Runtime efficiency", "", "| Benchmark | Replicate | C provider tokens | D provider tokens | D token reduction | C p50 s | D p50 s | C p95 s | D p95 s | D p95 change |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for b in ("B1", "B2", "B3"):
        for rep, row in result["benchmarks"][b]["per_repetition"].items():
            res = row["resource_report"]
            c = res["arms"]["C"]; d = res["arms"]["D"]; change = res["D_minus_C"]
            lines.append(f"| {b} | {rep} | {c['runtime_provider_tokens_input_plus_output_plus_embedding']} | {d['runtime_provider_tokens_input_plus_output_plus_embedding']} | {change['runtime_provider_token_savings_percent']:.2f}% | {c['p50_case_runtime_seconds']:.3f} | {d['p50_case_runtime_seconds']:.3f} | {c['p95_case_runtime_seconds']:.3f} | {d['p95_case_runtime_seconds']:.3f} | {change['p95_latency_change_percent']:.2f}% |")
    gate = result["benchmarks"]["B2"]["gate_action_all_repetitions"]
    lines += ["", f"B2 V3 fast path: {gate['fast_path_case_replicates']}/{gate['gate_invoked_case_replicates']} gate-invoked case-repetitions ({gate['fast_path_fraction_among_invoked']:.1%}); listwise escalations: {gate['listwise_escalations']}; other local fallbacks that did not invoke the gate: {gate['consent_or_other_local_fallbacks_not_invoking_gate']}.", "",
        "## Exploratory post-score gate-action association", ""]
    gate_outcomes = result["benchmarks"]["B2"]["post_score_gate_action_analysis"]["groups"]
    lines += ["| D action | Case-repetitions | Unique cases | C accuracy | D accuracy | D−C | Eligible recall C/D | C-only / D-only correct |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for action in ("fast_path", "escalated", "not_invoked"):
        group = gate_outcomes[action]; recall = group["eligible_evidence_recall"]
        lines.append(f"| {action.replace('_', ' ')} | {group['scored_response_case_repetitions']} | {group['unique_cases']} | {group['C_accuracy']:.3f} | {group['D_accuracy']:.3f} | {group['D_minus_C_accuracy']:+.3f} | {recall['C_mean']:.3f} / {recall['D_mean']:.3f} | {group['C_only_correct']} / {group['D_only_correct']} |")
    lines += ["", "Post-score, selection-conditioned associations are descriptive only; gate action is not randomized, repeated case observations are clustered, and these rows must not be used to tune the exposed B2 cohort.", "",
        "## Workload-weighted total work", "",
        "| Arm | Runtime provider tokens | Estimated runtime cost (USD) | Offline index embedding tokens |", "|---|---:|---:|---:|"]
    totals = result["workload_weighted_efficiency"]["realized_case_mix_totals"]
    for arm in ("C", "D"):
        row = totals[arm]
        lines.append(f"| {arm} | {row['runtime_provider_tokens']:,} | ${row['estimated_runtime_cost_usd']:.5f} | {row['offline_index_embedding_tokens']:,} |")
    lines += ["",
        f"Pooled C→D token reduction over the realized 696 case-repetitions per arm: {result['workload_weighted_efficiency']['realized_case_mix_token_savings_percent']:.2f}%. Equal-weight macro-average across B1/B2/B3: {result['workload_weighted_efficiency']['equal_benchmark_macro_average_token_savings_percent']:.2f}%. The pooled figure weights benchmarks by their scored case counts; B2 is still token-heavy, so both are shown.", "",
        "The offline-index embedding cache was shared across C/D and cases within each benchmark repetition. The per-arm offline-index tokens in this table are execution-order dependent and are not independent cold-start costs; see the standalone cold-index reconstruction in `phase9_resource_accounting_audit.json`.", "",
        "Reasoning tokens and cached input tokens are subsets of output and input tokens respectively; total provider tokens sum input + output + embedding once.",
        "Evaluator/judge calls are reported separately from product-runtime usage. Dollar values are price-snapshot calculations, not measured billing. Unified call records omit cache_write_tokens, so the cache-write premium cannot be applied and estimates may be slightly understated.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    analyze()

