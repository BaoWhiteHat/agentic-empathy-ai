#!/usr/bin/env python3
"""Offline supplementary analysis of B3 Router v1 under LLM-adjudicated labels.

This script only reads frozen B3 artifacts and writes new supplementary CSVs.
It makes no network/API calls and never changes response, annotation, or score data.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy import stats


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "backend/evaluate/benchmark/results/b3_v1_expanded_240"
BOOT = 10_000
SEED = 42
ROUTES = ["rag_only", "memory", "ocean", "both"]
CONFIGS = ["RAG", "RAG+Memory", "RAG+OCEAN", "Agentic", "Full pipeline"]
PROFILE_KEYS = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]
UNRESOLVED_AMBIGUITY = "V2H-B008"
INTERNAL_BOTH_FLAG_CONFLICTS = {"V2H-D017", "V2H-D033"}
EXCLUDED_RESOLVED = {UNRESOLVED_AMBIGUITY}


def read_csv(name: str) -> list[dict[str, str]]:
    with (OUT / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(name: str) -> Any:
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def parse_list(value: str | list[Any] | None) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    try:
        result = ast.literal_eval(value)
        return result if isinstance(result, list) else []
    except (ValueError, SyntaxError):
        return []


def parse_dict(value: str | dict[str, Any] | None) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    try:
        result = ast.literal_eval(value)
        return result if isinstance(result, dict) else {}
    except (ValueError, SyntaxError):
        return {}


def as_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def safe_div(num: float, den: float) -> float | None:
    return float(num / den) if den else None


def binary_metrics(pred: np.ndarray, truth: np.ndarray) -> dict[str, Any]:
    tp = int(np.sum(pred & truth))
    fp = int(np.sum(pred & ~truth))
    fn = int(np.sum(~pred & truth))
    tn = int(np.sum(~pred & ~truth))
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall) if precision is not None and recall is not None and precision + recall else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "positive_support": tp + fn, "negative_support": tn + fp,
        "predicted_positive": tp + fp,
        "precision": 0.0 if precision is None else precision,
        "recall": 0.0 if recall is None else recall,
        "f1": float(f1),
        "unnecessary_activation_rate": safe_div(fp, fp + tn),
        "missed_relevant_activation_rate": safe_div(fn, fn + tp),
        "binary_accuracy": safe_div(tp + tn, tp + fp + fn + tn),
    }


def route_metrics(pred: list[str], preferred: list[str], acceptable: list[list[str]]) -> dict[str, Any]:
    p = np.asarray(pred, dtype=object)
    y = np.asarray(preferred, dtype=object)
    exact = p == y
    accept = np.asarray([a in pred_routes for a, pred_routes in zip(p, acceptable)], dtype=bool)
    per_route: dict[str, Any] = {}
    f1s = []
    confusion = {actual: {guessed: 0 for guessed in ROUTES} for actual in ROUTES}
    for actual, guessed in zip(y, p):
        confusion[str(actual)][str(guessed)] += 1
    for label in ROUTES:
        tp = int(np.sum((p == label) & (y == label)))
        fp = int(np.sum((p == label) & (y != label)))
        fn = int(np.sum((p != label) & (y == label)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1s.append(f1)
        per_route[label] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}
    return {
        "n": int(len(p)), "exact_n": int(exact.sum()), "exact_accuracy": float(exact.mean()) if len(exact) else None,
        "acceptable_n": int(accept.sum()), "acceptable_accuracy": float(accept.mean()) if len(accept) else None,
        "macro_f1": float(np.mean(f1s)) if f1s else None,
        "per_route": per_route, "confusion": confusion,
        "exact_correct": exact, "acceptable_correct": accept,
    }


def bootstrap_ci(values: list[Any], statistic: Callable[[np.ndarray], float], seed: int) -> tuple[float | None, float | None]:
    n = len(values)
    if not n:
        return None, None
    rng = np.random.default_rng(seed)
    arr = np.asarray(values)
    draws = np.empty(BOOT, dtype=float)
    for i in range(BOOT):
        idx = rng.integers(0, n, size=n)
        try:
            val = statistic(arr[idx])
            draws[i] = val if val is not None and np.isfinite(val) else np.nan
        except (ValueError, ZeroDivisionError):
            draws[i] = np.nan
    draws = draws[np.isfinite(draws)]
    if not len(draws):
        return None, None
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(low), float(high)


def _ci_from_draws(draws: np.ndarray) -> tuple[float | None, float | None]:
    draws = np.asarray(draws, dtype=float)
    draws = draws[np.isfinite(draws)]
    if not len(draws):
        return None, None
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(low), float(high)


def bootstrap_boolean_mean(values: np.ndarray, seed: int) -> tuple[float | None, float | None]:
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None, None
    idx = np.random.default_rng(seed).integers(0, len(values), size=(BOOT, len(values)))
    return _ci_from_draws(values[idx].mean(axis=1))


def macro_f1_draws(pred: np.ndarray, truth: np.ndarray, idx: np.ndarray) -> np.ndarray:
    p, y = pred[idx], truth[idx]
    scores = []
    for label in ROUTES:
        tp = np.sum((p == label) & (y == label), axis=1)
        fp = np.sum((p == label) & (y != label), axis=1)
        fn = np.sum((p != label) & (y == label), axis=1)
        denom = 2 * tp + fp + fn
        scores.append(np.divide(2 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom != 0))
    return np.mean(np.vstack(scores), axis=0)


def bootstrap_route_cis(pred: list[str], preferred: list[str], acceptable: list[list[str]], seed: int):
    p = np.asarray(pred, dtype=object)
    y = np.asarray(preferred, dtype=object)
    accepted = np.asarray([x in acc for x, acc in zip(p, acceptable)], dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(p), size=(BOOT, len(p)))
    exact_draws = (p[idx] == y[idx]).mean(axis=1)
    return _ci_from_draws(exact_draws), _ci_from_draws(accepted[idx].mean(axis=1)), _ci_from_draws(macro_f1_draws(p, y, idx))


def bootstrap_binary_metric_cis(pred: np.ndarray, truth: np.ndarray, seed: int) -> dict[str, tuple[float | None, float | None]]:
    pred, truth = np.asarray(pred, dtype=bool), np.asarray(truth, dtype=bool)
    if not len(pred):
        return {name: (None, None) for name in ["precision", "recall", "f1", "unnecessary_activation_rate", "missed_relevant_activation_rate"]}
    idx = np.random.default_rng(seed).integers(0, len(pred), size=(BOOT, len(pred)))
    p, t = pred[idx], truth[idx]
    tp = np.sum(p & t, axis=1)
    fp = np.sum(p & ~t, axis=1)
    fn = np.sum(~p & t, axis=1)
    tn = np.sum(~p & ~t, axis=1)
    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=(tp + fp) != 0)
    rec = np.divide(tp, tp + fn, out=np.zeros_like(tp, dtype=float), where=(tp + fn) != 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(prec), where=(prec + rec) != 0)
    unnecessary = np.divide(fp, fp + tn, out=np.full_like(fp, np.nan, dtype=float), where=(fp + tn) != 0)
    missed = np.divide(fn, fn + tp, out=np.full_like(fn, np.nan, dtype=float), where=(fn + tp) != 0)
    return {name: _ci_from_draws(values) for name, values in {
        "precision": prec, "recall": rec, "f1": f1,
        "unnecessary_activation_rate": unnecessary, "missed_relevant_activation_rate": missed,
    }.items()}


def _binary_metric_draws(pred: np.ndarray, truth: np.ndarray, idx: np.ndarray) -> dict[str, np.ndarray]:
    p, t = np.asarray(pred, dtype=bool)[idx], np.asarray(truth, dtype=bool)[idx]
    tp = np.sum(p & t, axis=1)
    fp = np.sum(p & ~t, axis=1)
    fn = np.sum(~p & t, axis=1)
    tn = np.sum(~p & ~t, axis=1)
    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=(tp + fp) != 0)
    rec = np.divide(tp, tp + fn, out=np.zeros_like(tp, dtype=float), where=(tp + fn) != 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(prec), where=(prec + rec) != 0)
    unnecessary = np.divide(fp, fp + tn, out=np.full_like(fp, np.nan, dtype=float), where=(fp + tn) != 0)
    missed = np.divide(fn, fn + tp, out=np.full_like(fn, np.nan, dtype=float), where=(fn + tp) != 0)
    return {"precision": prec, "recall": rec, "f1": f1,
            "unnecessary_activation_rate": unnecessary, "missed_relevant_activation_rate": missed}


def bootstrap_binary_metric_delta_cis(pred: np.ndarray, truth_a: np.ndarray, truth_b: np.ndarray, seed: int):
    n = len(pred)
    idx = np.random.default_rng(seed).integers(0, n, size=(BOOT, n))
    a = _binary_metric_draws(pred, truth_a, idx)
    b = _binary_metric_draws(pred, truth_b, idx)
    return {name: _ci_from_draws(a[name] - b[name]) for name in a}


def paired_bootstrap_delta(
    first: list[Any], second: list[Any], statistic: Callable[[np.ndarray], float], seed: int
) -> tuple[float | None, float | None, float | None]:
    if len(first) != len(second) or not first:
        return None, None, None
    a, b = np.asarray(first), np.asarray(second)
    rng = np.random.default_rng(seed)
    draws = np.empty(BOOT, dtype=float)
    for i in range(BOOT):
        idx = rng.integers(0, len(a), size=len(a))
        try:
            va, vb = statistic(a[idx]), statistic(b[idx])
            draws[i] = (va - vb) if va is not None and vb is not None and np.isfinite(va) and np.isfinite(vb) else np.nan
        except (ValueError, ZeroDivisionError):
            draws[i] = np.nan
    draws = draws[np.isfinite(draws)]
    low, high = (None, None) if not len(draws) else tuple(float(x) for x in np.percentile(draws, [2.5, 97.5]))
    return float(statistic(a) - statistic(b)), low, high


def holm(p_values: list[float | None]) -> list[float | None]:
    valid = [(i, float(p)) for i, p in enumerate(p_values) if p is not None and np.isfinite(p)]
    ordered = sorted(valid, key=lambda x: x[1])
    adjusted = [None] * len(p_values)
    running = 0.0
    m = len(ordered)
    for rank, (index, p) in enumerate(ordered):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[index] = running
    return adjusted


def mcnemar_exact(first: np.ndarray, second: np.ndarray) -> tuple[int, int, float | None]:
    a_only = int(np.sum(first & ~second))
    b_only = int(np.sum(~first & second))
    n = a_only + b_only
    p = float(stats.binomtest(min(a_only, b_only), n=n, p=0.5, alternative="two-sided").pvalue) if n else 1.0
    return a_only, b_only, p


def write_csv(name: str, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            clean = {}
            for key, value in row.items():
                if isinstance(value, (dict, list, tuple, np.ndarray)):
                    clean[key] = json.dumps(value.tolist() if isinstance(value, np.ndarray) else value,
                                            ensure_ascii=False, sort_keys=True, allow_nan=False)
                elif isinstance(value, (np.bool_, bool)):
                    clean[key] = str(bool(value)).lower()
                elif isinstance(value, (np.integer, int)):
                    clean[key] = int(value)
                elif isinstance(value, (np.floating, float)):
                    clean[key] = "" if not np.isfinite(value) else float(value)
                elif value is None:
                    clean[key] = ""
                else:
                    clean[key] = value
            writer.writerow(clean)


def main() -> None:
    # Hash all inputs so this offline analysis can assert it left source artifacts untouched.
    input_names = ["frozen_cases.json", "provisional_labels_private.json", "route_adjudication.csv",
                   "route_annotation_adjudicated_labels.csv", "cohort_case_manifest.csv",
                   "case_level_route_quality_results_PRIVATE.csv", "automated_llm_judge_scores.csv", "response_results.csv"]
    initial_hashes = {name: hashlib.sha256((OUT / name).read_bytes()).hexdigest() for name in input_names}

    cases = {x["case_id"]: x for x in read_json("frozen_cases.json")}
    provisional = {x["case_id"]: x for x in read_json("provisional_labels_private.json")}
    adjudicated_rows = read_csv("route_adjudication.csv")
    adjudicated = {x["case_id_private"]: x for x in adjudicated_rows}
    adjudicated_export = {x["case_id_private"]: x for x in read_csv("route_annotation_adjudicated_labels.csv")}
    manifest = read_csv("cohort_case_manifest.csv")
    difficult_ids = {x["case_id"] for x in manifest if "ambiguous_or_difficult" in json.loads(x["difficulty_tags"])}
    outcome_rows = read_csv("case_level_route_quality_results_PRIVATE.csv")
    outcomes = {(x["case_id"], x["configuration"]): x for x in outcome_rows}
    if not (len(cases) == len(provisional) == len(adjudicated) == 240 and len(difficult_ids) == 61):
        raise RuntimeError("Frozen B3 input coverage does not match the expected 240/61 cases.")
    if set(adjudicated) != set(adjudicated_export):
        raise RuntimeError("Canonical adjudication table and adjudicated-label export have different case IDs.")
    for cid in adjudicated:
        left, right = adjudicated[cid], adjudicated_export[cid]
        if (left["preferred_route"] != right["preferred_route_adjudicated"]
                or set(parse_list(left["acceptable_routes"])) != set(parse_list(right["acceptable_routes_adjudicated"]))
                or left["both_sources_needed"] != right["both_sources_needed"]
                or left["memory_relevance_0_2"] != right["memory_relevance_0_2"]
                or left["ocean_relevance_0_2"] != right["ocean_relevance_0_2"]):
            raise RuntimeError(f"Canonical adjudication mismatch in case {cid}.")
    if len(outcomes) != 1200 or any((cid, config) not in outcomes for cid in cases for config in CONFIGS):
        raise RuntimeError("Expected complete 240 x five response/outcome matrix.")

    # Normalized row records: provisional source relevance stays at its frozen binary meaning.
    records: dict[str, dict[str, Any]] = {}
    for cid in cases:
        a = adjudicated[cid]
        pr = provisional[cid]
        rel = parse_dict(pr["provisional_context_relevance"])
        acc_a = parse_list(a["acceptable_routes"])
        acc_p = parse_list(pr["provisional_acceptable_routes"])
        records[cid] = {
            "case_id": cid,
            "cohort_id": cases[cid]["cohort_id"],
            "difficult": cid in difficult_ids,
            "adjudicated_preferred": a["preferred_route"],
            "adjudicated_acceptable": acc_a,
            "adjudicated_both": as_bool(a["both_sources_needed"]),
            "memory_rel_ge1": int(a["memory_relevance_0_2"]) >= 1,
            "memory_rel_eq2": int(a["memory_relevance_0_2"]) == 2,
            "ocean_rel_ge1": int(a["ocean_relevance_0_2"]) >= 1,
            "ocean_rel_eq2": int(a["ocean_relevance_0_2"]) == 2,
            "ambiguity": int(a["ambiguity_0_2"]),
            "adjudicated_conflict": cid in INTERNAL_BOTH_FLAG_CONFLICTS,
            "provisional_preferred": pr["provisional_expected_route"],
            "provisional_acceptable": acc_p,
            "provisional_both": as_bool(pr["both_sources_required"]),
            "provisional_memory_rel": str(rel.get("memory", "")).strip().lower() == "relevant",
            "provisional_ocean_rel": str(rel.get("ocean", "")).strip().lower() == "useful",
            "profile": cases[cid].get("ocean_profile"),
        }
        profile = records[cid]["profile"]
        complete = isinstance(profile, dict) and all(
            isinstance(profile.get(k), (int, float)) and math.isfinite(float(profile[k])) and 0 <= float(profile[k]) <= 1
            for k in PROFILE_KEYS
        )
        records[cid]["profile_complete"] = bool(complete)
        records[cid]["profile_usable_non_neutral"] = bool(complete and any(float(profile[k]) != 0.5 for k in PROFILE_KEYS))
        records[cid]["profile_neutral_complete"] = bool(complete and all(float(profile[k]) == 0.5 for k in PROFILE_KEYS))
        for config in CONFIGS:
            result = outcomes[(cid, config)]
            records[cid][f"pred_{config}"] = result["predicted_effective_route"]
            records[cid][f"memory_on_{config}"] = as_bool(result["memory_activated"])
            records[cid][f"ocean_on_{config}"] = as_bool(result["ocean_activated"])
            records[cid][f"quality_{config}"] = float(result["quality_score_0_8"])

    # Identify the recorded cross-field conflicts; preferred route and acceptable set stay separately visible.
    conflict_ids = set()
    for cid, r in records.items():
        if r["adjudicated_both"] and r["adjudicated_preferred"] != "both" and "both" not in r["adjudicated_acceptable"]:
            conflict_ids.add(cid)
    if conflict_ids != INTERNAL_BOTH_FLAG_CONFLICTS:
        raise RuntimeError(f"Unexpected adjudicated both-flag cross-field conflicts: {sorted(conflict_ids)}")

    subset_ids = {
        "all_240": sorted(records),
        "ambiguous_difficult_61": sorted(difficult_ids),
    }
    scopes = {"all_recorded": set(), "resolved_only": EXCLUDED_RESOLVED}
    # Route labels remain usable for D017/D033; their conflict is limited to the separate both-needed flag.
    # Resolved-only route analysis excludes the one high-ambiguity case. Both-needed coverage additionally
    # excludes the two cases whose explicit flag conflicts with the preferred/acceptable route fields.

    # 1. Adjudicated route and source metrics, with case bootstrap CIs.
    route_rows: list[dict[str, Any]] = []
    for subset_name, subset in subset_ids.items():
        for scope_name, excluded in scopes.items():
            ids = [cid for cid in subset if cid not in excluded]
            for config in CONFIGS:
                pred = [records[cid][f"pred_{config}"] for cid in ids]
                pref = [records[cid]["adjudicated_preferred"] for cid in ids]
                acceptable = [records[cid]["adjudicated_acceptable"] for cid in ids]
                rm = route_metrics(pred, pref, acceptable)
                (exact_low, exact_high), (acc_low, acc_high), (macro_low, macro_high) = bootstrap_route_cis(
                    pred, pref, acceptable, SEED + len(route_rows) * 7 + 1
                )
                pred_arr = np.asarray(pred, dtype=object)
                pref_arr = np.asarray(pref, dtype=object)
                both_ids = [cid for cid in ids if not (scope_name == "resolved_only" and cid in INTERNAL_BOTH_FLAG_CONFLICTS)]
                both_truth = np.asarray([records[cid]["adjudicated_both"] for cid in both_ids], dtype=bool)
                both_on = np.asarray([records[cid]["memory_on_" + config] and records[cid]["ocean_on_" + config] for cid in both_ids], dtype=bool)
                both_denom = int(both_truth.sum())
                both_num = int(np.sum(both_truth & both_on))
                both_cov = both_num / both_denom if both_denom else None
                both_idx = np.random.default_rng(SEED + len(route_rows) * 7 + 4).integers(0, len(both_ids), size=(BOOT, len(both_ids)))
                both_num_draw = np.sum(both_on[both_idx] & both_truth[both_idx], axis=1)
                both_den_draw = np.sum(both_truth[both_idx], axis=1)
                both_draws = np.divide(both_num_draw, both_den_draw, out=np.full(BOOT, np.nan), where=both_den_draw != 0)
                both_low, both_high = _ci_from_draws(both_draws)
                source_metrics: dict[str, Any] = {}
                for source in ["memory", "ocean"]:
                    activation = np.asarray([records[cid][f"{source}_on_{config}"] for cid in ids], dtype=bool)
                    source_metrics[source] = {}
                    for threshold, key in [("relevance_ge_1", f"{source}_rel_ge1"), ("material_relevance_eq_2", f"{source}_rel_eq2")]:
                        truth = np.asarray([records[cid][key] for cid in ids], dtype=bool)
                        metric = binary_metrics(activation, truth)
                        # Paired case bootstrap of fixed predictions and adjudicated source labels.
                        booted = bootstrap_binary_metric_cis(
                            activation, truth,
                            SEED + len(route_rows) * 101 + (0 if source == "memory" else 40) + (0 if threshold == "relevance_ge_1" else 20),
                        )
                        booted_flat = {}
                        for metric_name, (low, high) in booted.items():
                            booted_flat[f"{metric_name}_ci95_low"] = low
                            booted_flat[f"{metric_name}_ci95_high"] = high
                        source_metrics[source][threshold] = {**metric, **booted_flat}
                route_rows.append({
                    "subset": subset_name, "label_scope": scope_name, "configuration": config,
                    "n_cases": len(ids), "excluded_case_ids_private": sorted(set(subset) & excluded),
                    "both_flag_conflict_cases_excluded_from_both_coverage_private": sorted(set(both_ids) & INTERNAL_BOTH_FLAG_CONFLICTS) if scope_name == "resolved_only" else [],
                    "adjudicated_preferred_route_counts": {r: pref.count(r) for r in ROUTES},
                    "exact_route_n": rm["exact_n"], "exact_route_accuracy": rm["exact_accuracy"], "exact_ci95_low": exact_low, "exact_ci95_high": exact_high,
                    "acceptable_route_n": rm["acceptable_n"], "acceptable_route_accuracy": rm["acceptable_accuracy"], "acceptable_ci95_low": acc_low, "acceptable_ci95_high": acc_high,
                    "macro_f1_four_routes": rm["macro_f1"], "macro_f1_ci95_low": macro_low, "macro_f1_ci95_high": macro_high,
                    "per_route_precision_recall_f1_support_json": rm["per_route"], "confusion_actual_by_predicted_json": rm["confusion"],
                    "source_metrics_json": source_metrics,
                    "both_required_cases_n": both_denom, "both_sources_covered_n": both_num,
                    "both_required_coverage": both_cov, "both_coverage_ci95_low": both_low, "both_coverage_ci95_high": both_high,
                    "both_source_definition": "adjudicated explicit both_sources_needed=True; conflicts retained only in all_recorded scope",
                    "source_primary_definition": "adjudicated relevance score >=1; score ==2 reported as material-relevance sensitivity",
                })

    # 2. Reference-label sensitivity, paired at the case level.
    sensitivity_rows: list[dict[str, Any]] = []
    label_specs = [
        ("exact_route_accuracy", "route", "exact"),
        ("acceptable_route_accuracy", "route", "acceptable"),
        ("four_route_macro_f1", "route", "macro_f1"),
        ("both_required_coverage", "both", "coverage"),
        ("memory_positive_prevalence", "source", "memory_prevalence"),
        ("ocean_positive_prevalence", "source", "ocean_prevalence"),
    ]
    for subset_name, subset in subset_ids.items():
        for scope_name, excluded in scopes.items():
            ids = [cid for cid in subset if cid not in excluded]
            for config in CONFIGS:
                pred = [records[cid][f"pred_{config}"] for cid in ids]
                pred_m = np.asarray([records[cid][f"memory_on_{config}"] for cid in ids], dtype=bool)
                pred_o = np.asarray([records[cid][f"ocean_on_{config}"] for cid in ids], dtype=bool)
                for metric_name, kind, which in label_specs:
                    row: dict[str, Any] = {"subset": subset_name, "label_scope": scope_name, "configuration": config,
                                           "metric": metric_name, "n_cases": len(ids), "estimate_definition": "adjudicated minus provisional; positive favors higher metric"}
                    if kind == "route":
                        if which == "macro_f1":
                            pv = route_metrics(pred, [records[c]["provisional_preferred"] for c in ids], [records[c]["provisional_acceptable"] for c in ids])["macro_f1"]
                            av = route_metrics(pred, [records[c]["adjudicated_preferred"] for c in ids], [records[c]["adjudicated_acceptable"] for c in ids])["macro_f1"]
                            values_p = [records[c]["provisional_preferred"] for c in ids]
                            values_a = [records[c]["adjudicated_preferred"] for c in ids]
                            idx = np.random.default_rng(SEED + len(sensitivity_rows) * 17).integers(0, len(ids), size=(BOOT, len(ids)))
                            pred_arr = np.asarray(pred, dtype=object)
                            delta_draws = macro_f1_draws(pred_arr, np.asarray(values_a, dtype=object), idx) - macro_f1_draws(pred_arr, np.asarray(values_p, dtype=object), idx)
                            low, high = _ci_from_draws(delta_draws)
                            raw_p = None
                            b1 = b2 = None
                        else:
                            p_accept = [records[c]["provisional_acceptable"] for c in ids]
                            a_accept = [records[c]["adjudicated_acceptable"] for c in ids]
                            p_pref = [records[c]["provisional_preferred"] for c in ids]
                            a_pref = [records[c]["adjudicated_preferred"] for c in ids]
                            p_out = route_metrics(pred, p_pref, p_accept)
                            a_out = route_metrics(pred, a_pref, a_accept)
                            pv = p_out["exact_accuracy" if which == "exact" else "acceptable_accuracy"]
                            av = a_out["exact_accuracy" if which == "exact" else "acceptable_accuracy"]
                            p_correct = p_out["exact_correct" if which == "exact" else "acceptable_correct"]
                            a_correct = a_out["exact_correct" if which == "exact" else "acceptable_correct"]
                            b1, b2, raw_p = mcnemar_exact(np.asarray(p_correct), np.asarray(a_correct))
                            low, high = bootstrap_boolean_mean(np.asarray(a_correct, dtype=int) - np.asarray(p_correct, dtype=int), SEED + len(sensitivity_rows) * 17)
                    elif kind == "source":
                        source = "memory" if which.startswith("memory") else "ocean"
                        activation = pred_m if source == "memory" else pred_o
                        p_truth = np.asarray([records[c][f"provisional_{source}_rel"] for c in ids], dtype=bool)
                        a_truth = np.asarray([records[c][f"{source}_rel_ge1"] for c in ids], dtype=bool)
                        if which.endswith("prevalence"):
                            pv, av = float(p_truth.mean()), float(a_truth.mean())
                            low, high = bootstrap_boolean_mean(a_truth.astype(int) - p_truth.astype(int), SEED + len(sensitivity_rows) * 17)
                            raw_p = b1 = b2 = None
                            row["source_activation_metrics_provisional_json"] = binary_metrics(activation, p_truth)
                            row["source_activation_metrics_adjudicated_json"] = binary_metrics(activation, a_truth)
                        else:
                            raise AssertionError(which)
                    elif kind == "both":
                        both_ids = [c for c in ids if not (scope_name == "resolved_only" and c in INTERNAL_BOTH_FLAG_CONFLICTS)]
                        row["metric_n_cases"] = len(both_ids)
                        both_on = np.asarray([records[c][f"memory_on_{config}"] and records[c][f"ocean_on_{config}"] for c in both_ids], dtype=bool)
                        p_truth = np.asarray([records[c]["provisional_both"] for c in both_ids], dtype=bool)
                        a_truth = np.asarray([records[c]["adjudicated_both"] for c in both_ids], dtype=bool)
                        pv = float(np.sum(both_on & p_truth) / np.sum(p_truth)) if np.any(p_truth) else None
                        av = float(np.sum(both_on & a_truth) / np.sum(a_truth)) if np.any(a_truth) else None
                        idx = np.random.default_rng(SEED + len(sensitivity_rows) * 17).integers(0, len(both_ids), size=(BOOT, len(both_ids)))
                        pden, aden = np.sum(p_truth[idx], axis=1), np.sum(a_truth[idx], axis=1)
                        prate = np.divide(np.sum(both_on[idx] & p_truth[idx], axis=1), pden,
                                          out=np.full(BOOT, np.nan), where=pden != 0)
                        arate = np.divide(np.sum(both_on[idx] & a_truth[idx], axis=1), aden,
                                          out=np.full(BOOT, np.nan), where=aden != 0)
                        low, high = _ci_from_draws(arate - prate)
                        b1 = b2 = raw_p = None
                    else:  # no additional source-specific metric family
                        raise AssertionError(kind)
                    row.update({"provisional_estimate": pv, "adjudicated_estimate": av, "delta_adjudicated_minus_provisional": av - pv,
                                "delta_ci95_low": low, "delta_ci95_high": high,
                                "paired_discordant_provisional_only": b1, "paired_discordant_adjudicated_only": b2,
                                "exact_mcnemar_p": raw_p, "holm_adjusted_p_within_family": None})
                    if kind == "source":
                        for source in ["memory", "ocean"]:
                            if metric_name != f"{source}_positive_prevalence":
                                continue
                            activation = pred_m if source == "memory" else pred_o
                            pt = np.asarray([records[c][f"provisional_{source}_rel"] for c in ids], dtype=bool)
                            at = np.asarray([records[c][f"{source}_rel_ge1"] for c in ids], dtype=bool)
                            pmet = binary_metrics(activation, pt)
                            amet = binary_metrics(activation, at)
                            delta_cis = bootstrap_binary_metric_delta_cis(activation, at, pt, SEED + len(sensitivity_rows) * 19)
                            for mname in ["precision", "recall", "f1", "unnecessary_activation_rate", "missed_relevant_activation_rate"]:
                                lo, hi = delta_cis[mname]
                                sensitivity_rows.append({
                                    "subset": subset_name, "label_scope": scope_name, "configuration": config,
                                    "metric": f"{source}_{mname}", "n_cases": len(ids),
                                    "provisional_estimate": pmet[mname], "adjudicated_estimate": amet[mname],
                                    "delta_adjudicated_minus_provisional": (amet[mname] if amet[mname] is not None else 0.0) - (pmet[mname] if pmet[mname] is not None else 0.0),
                                    "delta_ci95_low": lo, "delta_ci95_high": hi,
                                    "estimate_definition": "adjudicated >=1 vs provisional relevant/useful; label-sensitivity bootstrap; undefined operating rates omitted when denominator is zero",
                                    "paired_discordant_provisional_only": "", "paired_discordant_adjudicated_only": "",
                                    "exact_mcnemar_p": "", "holm_adjusted_p_within_family": "",
                                    "source_activation_metrics_provisional_json": pmet,
                                    "source_activation_metrics_adjudicated_json": amet,
                                })
                    sensitivity_rows.append(row)

    # Holm correction for the defined label-sensitivity route-accuracy families: separately exact and acceptable,
    # each containing five configurations x two subsets in the resolved-only population.
    for metric in ["exact_route_accuracy", "acceptable_route_accuracy"]:
        indices = [i for i, r in enumerate(sensitivity_rows) if r["metric"] == metric and r["label_scope"] == "resolved_only"]
        adjp = holm([sensitivity_rows[i]["exact_mcnemar_p"] for i in indices])
        for i, p_adj in zip(indices, adjp):
            sensitivity_rows[i]["holm_adjusted_p_within_family"] = p_adj

    # Paired Agentic-vs-fixed comparisons using adjudicated labels. The primary family is the
    # resolved-only full cohort (four fixed arms x exact/acceptable outcomes = eight tests).
    paired_route_rows: list[dict[str, Any]] = []
    paired_primary_indices: list[int] = []
    fixed_configs = [c for c in CONFIGS if c != "Agentic"]
    for subset_name, subset in subset_ids.items():
        for scope_name, excluded in scopes.items():
            ids = [cid for cid in subset if cid not in excluded]
            truth = np.asarray([records[c]["adjudicated_preferred"] for c in ids], dtype=object)
            acceptable = [records[c]["adjudicated_acceptable"] for c in ids]
            agentic_pred = np.asarray([records[c]["pred_Agentic"] for c in ids], dtype=object)
            for fixed in fixed_configs:
                fixed_pred = np.asarray([records[c][f"pred_{fixed}"] for c in ids], dtype=object)
                for outcome_name in ["exact_route_accuracy", "acceptable_route_accuracy"]:
                    if outcome_name == "exact_route_accuracy":
                        a_correct, f_correct = agentic_pred == truth, fixed_pred == truth
                    else:
                        a_correct = np.asarray([p in acc for p, acc in zip(agentic_pred, acceptable)], dtype=bool)
                        f_correct = np.asarray([p in acc for p, acc in zip(fixed_pred, acceptable)], dtype=bool)
                    discord_a, discord_f, pvalue = mcnemar_exact(a_correct, f_correct)
                    delta = a_correct.astype(int) - f_correct.astype(int)
                    low, high = bootstrap_boolean_mean(delta, SEED + len(paired_route_rows) * 31)
                    idx = np.random.default_rng(SEED + len(paired_route_rows) * 37).integers(0, len(ids), size=(BOOT, len(ids)))
                    macro_a = macro_f1_draws(agentic_pred, truth, idx)
                    macro_f = macro_f1_draws(fixed_pred, truth, idx)
                    macro_delta_low, macro_delta_high = _ci_from_draws(macro_a - macro_f)
                    actual_a = route_metrics(agentic_pred.tolist(), truth.tolist(), acceptable)
                    actual_f = route_metrics(fixed_pred.tolist(), truth.tolist(), acceptable)
                    is_primary = subset_name == "all_240" and scope_name == "resolved_only"
                    row = {
                        "subset": subset_name, "label_scope": scope_name, "comparison": f"Agentic - {fixed}",
                        "outcome": outcome_name, "n_paired_cases": len(ids),
                        "agentic_correct_n": actual_a["exact_n"] if outcome_name == "exact_route_accuracy" else actual_a["acceptable_n"],
                        "fixed_correct_n": actual_f["exact_n"] if outcome_name == "exact_route_accuracy" else actual_f["acceptable_n"],
                        "agentic_accuracy": actual_a["exact_accuracy"] if outcome_name == "exact_route_accuracy" else actual_a["acceptable_accuracy"],
                        "fixed_accuracy": actual_f["exact_accuracy"] if outcome_name == "exact_route_accuracy" else actual_f["acceptable_accuracy"],
                        "paired_mean_difference": float(np.mean(delta)), "paired_bootstrap_ci95_low": low, "paired_bootstrap_ci95_high": high,
                        "agentic_discordant_correct_only": discord_a, "fixed_discordant_correct_only": discord_f,
                        "mcnemar_exact_p": pvalue, "holm_adjusted_p_primary_eight_test_family": None,
                        "agentic_macro_f1": actual_a["macro_f1"], "fixed_macro_f1": actual_f["macro_f1"],
                        "macro_f1_difference": actual_a["macro_f1"] - actual_f["macro_f1"],
                        "macro_f1_difference_bootstrap_ci95_low": macro_delta_low,
                        "macro_f1_difference_bootstrap_ci95_high": macro_delta_high,
                        "primary_inference": is_primary,
                        "test_note": "Paired exact McNemar; primary resolved-only all-240 family Holm-corrected across four fixed arms x two route outcomes. Difficult-subset p values are exploratory and unadjusted.",
                    }
                    paired_route_rows.append(row)
                    if is_primary:
                        paired_primary_indices.append(len(paired_route_rows) - 1)
    primary_route_adj = holm([paired_route_rows[i]["mcnemar_exact_p"] for i in paired_primary_indices])
    for i, p_adj in zip(paired_primary_indices, primary_route_adj):
        paired_route_rows[i]["holm_adjusted_p_primary_eight_test_family"] = p_adj

    # 3. Existing response quality, stratified under each reference-label procedure.
    quality_rows: list[dict[str, Any]] = []
    quality_test_indices: list[int] = []
    for subset_name, subset in subset_ids.items():
        for scope_name, excluded in scopes.items():
            ids = [cid for cid in subset if cid not in excluded]
            for config in CONFIGS:
                scores = np.asarray([records[c][f"quality_{config}"] for c in ids], dtype=float)
                pred = [records[c][f"pred_{config}"] for c in ids]
                label_acceptance: dict[str, np.ndarray] = {}
                label_effects: dict[str, dict[str, Any]] = {}
                for basis in ["provisional_researcher", "adjudicated_llm"]:
                    preferred_key = "provisional_preferred" if basis == "provisional_researcher" else "adjudicated_preferred"
                    acceptable_key = "provisional_acceptable" if basis == "provisional_researcher" else "adjudicated_acceptable"
                    preferred = [records[c][preferred_key] for c in ids]
                    acceptable = [records[c][acceptable_key] for c in ids]
                    accepted = np.asarray([p in acc for p, acc in zip(pred, acceptable)], dtype=bool)
                    label_acceptance[basis] = accepted
                    groups: dict[str, list[float]] = {"preferred_route_match": [], "acceptable_alternative": [], "unacceptable_route": []}
                    for i, (guess, pref, acc) in enumerate(zip(pred, preferred, acceptable)):
                        group = "preferred_route_match" if guess == pref else "acceptable_alternative" if guess in acc else "unacceptable_route"
                        groups[group].append(float(scores[i]))
                    for group_name, group_scores in groups.items():
                        arr = np.asarray(group_scores, dtype=float)
                        low, high = bootstrap_ci(arr, lambda x: float(np.mean(x)), SEED + len(quality_rows) * 11 + 3)
                        quality_rows.append({
                            "row_type": "route_fit_stratum", "reference_label_procedure": basis,
                            "subset": subset_name, "label_scope": scope_name,
                            "configuration": config, "route_fit_category": group_name, "n_responses": len(group_scores),
                            "mean_quality_0_8": float(np.mean(arr)) if len(arr) else None,
                            "sd_quality_0_8": float(np.std(arr, ddof=1)) if len(arr) > 1 else None,
                            "mean_ci95_low": low, "mean_ci95_high": high,
                            "contrast": "", "mean_difference": "", "difference_ci95_low": "", "difference_ci95_high": "",
                            "welch_t_p": "", "holm_adjusted_p_resolved_family": "",
                            "interpretation_limit": "Descriptive strata of existing blinded LLM scores; route fit is not randomized and is not a causal effect.",
                        })
                    accepted_scores = scores[accepted]
                    unacceptable_scores = scores[~accepted]
                    diff = float(np.mean(accepted_scores) - np.mean(unacceptable_scores)) if len(accepted_scores) and len(unacceptable_scores) else None
                    if len(accepted_scores) and len(unacceptable_scores):
                        rng = np.random.default_rng(SEED + len(quality_rows) * 13)
                        draws = np.empty(BOOT, dtype=float)
                        for j in range(BOOT):
                            draws[j] = float(np.mean(rng.choice(accepted_scores, len(accepted_scores), replace=True)) - np.mean(rng.choice(unacceptable_scores, len(unacceptable_scores), replace=True)))
                        lo, hi = (float(x) for x in np.percentile(draws, [2.5, 97.5]))
                        pval = float(stats.ttest_ind(accepted_scores, unacceptable_scores, equal_var=False, alternative="two-sided").pvalue) if basis == "adjudicated_llm" else None
                    else:
                        lo = hi = pval = None
                    label_effects[basis] = {"effect": diff, "n_accepted": len(accepted_scores), "n_unacceptable": len(unacceptable_scores)}
                    contrast_index = len(quality_rows)
                    quality_rows.append({
                        "row_type": "acceptable_vs_unacceptable_contrast", "reference_label_procedure": basis,
                        "subset": subset_name, "label_scope": scope_name,
                        "configuration": config, "route_fit_category": "", "n_responses": len(ids),
                        "mean_quality_0_8": "", "sd_quality_0_8": "", "mean_ci95_low": "", "mean_ci95_high": "",
                        "contrast": "acceptable (preferred + accepted alternative) minus unacceptable",
                        "mean_difference": diff, "difference_ci95_low": lo, "difference_ci95_high": hi,
                        "welch_t_p": pval, "holm_adjusted_p_resolved_family": "",
                        "n_acceptable": len(accepted_scores), "n_unacceptable": len(unacceptable_scores),
                        "interpretation_limit": "Welch two-sample comparison; strata contain different cases, are observational, and are not causal. Provisional-label p values are omitted to preserve the original analysis; LLM-adjudicated resolved-only tests form the 10-test Holm family.",
                    })
                    if basis == "adjudicated_llm" and scope_name == "resolved_only":
                        quality_test_indices.append(contrast_index)

                # Direct label-procedure sensitivity of the accepted-vs-unacceptable quality contrast.
                if all(label_effects[b].get("effect") is not None for b in label_effects):
                    idx = np.random.default_rng(SEED + len(quality_rows) * 29).integers(0, len(ids), size=(BOOT, len(ids)))
                    sampled_scores = scores[idx]
                    effects = {}
                    for basis, accepted in label_acceptance.items():
                        sampled_accept = accepted[idx]
                        n_acc = sampled_accept.sum(axis=1)
                        n_unacc = len(ids) - n_acc
                        acc_mean = np.divide(np.sum(sampled_scores * sampled_accept, axis=1), n_acc,
                                             out=np.full(BOOT, np.nan), where=n_acc != 0)
                        unacc_mean = np.divide(np.sum(sampled_scores * ~sampled_accept, axis=1), n_unacc,
                                               out=np.full(BOOT, np.nan), where=n_unacc != 0)
                        effects[basis] = acc_mean - unacc_mean
                    lo, hi = _ci_from_draws(effects["adjudicated_llm"] - effects["provisional_researcher"])
                    quality_rows.append({
                        "row_type": "label_procedure_sensitivity", "reference_label_procedure": "adjudicated_minus_provisional",
                        "subset": subset_name, "label_scope": scope_name, "configuration": config,
                        "route_fit_category": "", "n_responses": len(ids),
                        "mean_quality_0_8": "", "sd_quality_0_8": "", "mean_ci95_low": "", "mean_ci95_high": "",
                        "contrast": "change in (acceptable minus unacceptable quality difference)",
                        "provisional_effect": label_effects["provisional_researcher"]["effect"],
                        "adjudicated_effect": label_effects["adjudicated_llm"]["effect"],
                        "mean_difference": label_effects["adjudicated_llm"]["effect"] - label_effects["provisional_researcher"]["effect"],
                        "difference_ci95_low": lo, "difference_ci95_high": hi,
                        "n_acceptable_provisional": label_effects["provisional_researcher"]["n_accepted"],
                        "n_unacceptable_provisional": label_effects["provisional_researcher"]["n_unacceptable"],
                        "n_acceptable_adjudicated": label_effects["adjudicated_llm"]["n_accepted"],
                        "n_unacceptable_adjudicated": label_effects["adjudicated_llm"]["n_unacceptable"],
                        "welch_t_p": "", "holm_adjusted_p_resolved_family": "",
                        "interpretation_limit": "Paired case bootstrap of the change in two observational stratification effects; sensitivity description, not causal and no hypothesis test.",
                    })
    quality_adj = holm([quality_rows[i]["welch_t_p"] for i in quality_test_indices])
    for i, p_adj in zip(quality_test_indices, quality_adj):
        quality_rows[i]["holm_adjusted_p_resolved_family"] = p_adj

    # 4. OCEAN contribution: adjudicated primary analysis plus provisional-label sensitivity
    # on the exact same usable-profile criteria, using only existing scores.
    ocean_rows: list[dict[str, Any]] = []
    ocean_primary_indices: list[int] = []
    profile_specs = [
        ("usable_non_neutral", "profile_usable_non_neutral"),
        ("complete_including_neutral_sensitivity", "profile_complete"),
    ]
    adjudicated_relevance_specs = [("ocean_relevance_ge_1_primary", "ocean_rel_ge1"), ("ocean_relevance_eq_2_sensitivity", "ocean_rel_eq2")]
    contrasts = [("RAG+OCEAN minus RAG", "RAG+OCEAN", "RAG"), ("Full pipeline minus RAG+Memory", "Full pipeline", "RAG+Memory")]
    for subset_name, subset in subset_ids.items():
        for resolved in [False, True]:
            excluded = EXCLUDED_RESOLVED if resolved else set()
            scope_name = "resolved_only" if resolved else "all_recorded"
            for profile_name, profile_field in profile_specs:
                for label_basis, relevance_specs in [
                    ("adjudicated_llm", adjudicated_relevance_specs),
                    ("provisional_researcher_sensitivity", [("provisional_ocean_useful", "provisional_ocean_rel")]),
                ]:
                    for relevance_name, relevance_field in relevance_specs:
                        ids = [cid for cid in subset if cid not in excluded and records[cid][profile_field] and records[cid][relevance_field]]
                        for contrast_name, config_a, config_b in contrasts:
                            a = np.asarray([records[c][f"quality_{config_a}"] for c in ids], dtype=float)
                            b = np.asarray([records[c][f"quality_{config_b}"] for c in ids], dtype=float)
                            delta = a - b
                            low, high = bootstrap_ci(delta, lambda x: float(np.mean(x)), SEED + len(ocean_rows) * 23)
                            if not len(ids):
                                pval = None
                            elif np.all(delta == 0):
                                pval = 1.0
                            else:
                                try:
                                    pval = float(stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided", method="auto").pvalue)
                                except ValueError:
                                    pval = 1.0
                            primary = label_basis == "adjudicated_llm" and profile_name == "usable_non_neutral" and relevance_name == "ocean_relevance_ge_1_primary" and scope_name == "resolved_only"
                            ocean_rows.append({
                                "subset": subset_name, "label_scope": scope_name,
                                "reference_label_procedure": label_basis,
                                "profile_definition": profile_name,
                                "ocean_relevance_definition": relevance_name, "contrast": contrast_name,
                                "configuration_a": config_a, "configuration_b": config_b,
                                "n_ocean_relevant_usable_profile_cases": len(ids),
                                "mean_quality_a": float(np.mean(a)) if len(a) else None,
                                "mean_quality_b": float(np.mean(b)) if len(b) else None,
                                "paired_mean_difference_a_minus_b": float(np.mean(delta)) if len(delta) else None,
                                "paired_bootstrap_ci95_low": low, "paired_bootstrap_ci95_high": high,
                                "wilcoxon_signed_rank_p": pval,
                                "holm_adjusted_p_primary_four_test_family": None,
                                "primary_test": primary,
                                "profile_eligibility": "complete five numeric traits in [0,1]; usable_non_neutral additionally requires at least one trait != 0.5",
                                "inference_note": "Existing response scores only; paired by case. Adjudicated primary tests are Holm-corrected across four contrasts; provisional-label and profile/relevance sensitivities are descriptive.",
                            })
                            if primary:
                                ocean_primary_indices.append(len(ocean_rows) - 1)
    ocean_adj = holm([ocean_rows[i]["wilcoxon_signed_rank_p"] for i in ocean_primary_indices])
    for i, p_adj in zip(ocean_primary_indices, ocean_adj):
        ocean_rows[i]["holm_adjusted_p_primary_four_test_family"] = p_adj

    # 5. The two constructs are retained distinctly, with private case-level reconciliation.
    reconciliation_rows: list[dict[str, Any]] = []
    both_case_rows: list[dict[str, Any]] = []
    for stage in ["provisional_researcher", "adjudicated_llm"]:
        cross = {}
        for cid, r in records.items():
            if stage == "provisional_researcher":
                preferred, flag, accepted = r["provisional_preferred"], r["provisional_both"], r["provisional_acceptable"]
                req = parse_list(provisional[cid].get("required_sources"))
            else:
                preferred, flag, accepted = r["adjudicated_preferred"], r["adjudicated_both"], r["adjudicated_acceptable"]
                req = []
            key = (preferred, flag, "both" in accepted)
            cross[key] = cross.get(key, 0) + 1
            if stage == "provisional_researcher":
                discrepancy = ("both_flag_true_but_preferred_not_both" if flag and preferred != "both" else
                               "preferred_both_but_flag_false" if preferred == "both" and not flag else "consistent_by_preferred_vs_flag")
                if cid == "B3M-D19":
                    discrepancy = "genuine_provisional_field_discrepancy: preferred memory; both flag true and required_sources include memory+ocean; OCEAN unavailable in case rationale/profile"
            else:
                if flag and preferred != "both" and "both" not in accepted:
                    discrepancy = "internal_conflict: both flag true; preferred route and acceptable set exclude both"
                elif flag and preferred != "both" and "both" in accepted:
                    discrepancy = "construct_difference: both needed flag true; preferred route differs; acceptable set permits both"
                else:
                    discrepancy = "consistent_by_preferred_and_flag" if (preferred == "both") == flag else "preferred_vs_flag_difference"
            if stage == "adjudicated_llm":
                both_flag_info = adjudicated[cid]
                ambiguity_score = both_flag_info["ambiguity_0_2"]
            else:
                ambiguity_score = ""
            both_case_rows.append({
                "case_id_private": cid, "stage": stage, "cohort_id": r["cohort_id"],
                "ambiguous_or_difficult_61": cid in difficult_ids,
                "preferred_route": preferred, "acceptable_routes": accepted,
                "both_sources_needed_flag": flag, "required_sources_provisional": req,
                "acceptable_set_contains_both": "both" in accepted,
                "reconciliation_classification": discrepancy, "adjudication_ambiguity_0_2": ambiguity_score,
            })
        for (preferred, flag, accepted_has_both), count in sorted(cross.items()):
            reconciliation_rows.append({
                "stage": stage, "row_type": "preferred_route_x_both_flag_x_acceptable_contains_both",
                "preferred_route": preferred, "both_sources_needed_flag": flag,
                "acceptable_set_contains_both": accepted_has_both, "case_count": count,
                "definition_note": "preferred route is the favored single route label; both_sources_needed is a separate Boolean necessity judgment; acceptable routes are a permitted-set judgment",
            })
        preferred_both = sum(1 for cid in records if (records[cid]["provisional_preferred"] if stage == "provisional_researcher" else records[cid]["adjudicated_preferred"]) == "both")
        flag_true = sum(1 for cid in records if (records[cid]["provisional_both"] if stage == "provisional_researcher" else records[cid]["adjudicated_both"]))
        reconciliation_rows.append({
            "stage": stage, "row_type": "summary", "preferred_route": "both (preferred-route count)",
            "both_sources_needed_flag": "mixed", "acceptable_set_contains_both": "see cross-tab",
            "case_count": preferred_both,
            "definition_note": f"Separately, both_sources_needed=True in {flag_true}/240. The two counts are not interchangeable.",
        })
    for row in both_case_rows:
        row["acceptable_routes"] = json.dumps(row["acceptable_routes"], ensure_ascii=False)
        row["required_sources_provisional"] = json.dumps(row["required_sources_provisional"], ensure_ascii=False)

    write_csv("adjudicated_route_metrics_supplementary.csv", route_rows, list(route_rows[0].keys()))
    write_csv("route_label_sensitivity_supplementary.csv", sensitivity_rows, list(dict.fromkeys(k for row in sensitivity_rows for k in row.keys())))
    write_csv("adjudicated_paired_route_comparisons_supplementary.csv", paired_route_rows, list(paired_route_rows[0].keys()))
    write_csv("intended_route_quality_adjudicated_supplementary.csv", quality_rows, list(dict.fromkeys(k for row in quality_rows for k in row.keys())))
    write_csv("ocean_contribution_adjudicated_supplementary.csv", ocean_rows, list(ocean_rows[0].keys()))
    write_csv("both_route_flag_reconciliation_supplementary.csv", reconciliation_rows, list(reconciliation_rows[0].keys()))
    write_csv("both_route_flag_case_reconciliation_PRIVATE.csv", both_case_rows, list(both_case_rows[0].keys()))

    # Rebuild the export inventory after adding six new supplementary CSV exports.
    inventory_rows = []
    for path in sorted(p for p in OUT.rglob("*.csv") if p.name != "export_inventory.csv"):
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, [])
            rows = list(reader)
        inventory_rows.append({"file": path.relative_to(OUT).as_posix(), "data_rows": len(rows), "columns": len(header),
                               "header_present": bool(header), "duplicate_header_names": len(header) - len(set(header))})
    write_csv("export_inventory.csv", inventory_rows, ["file", "data_rows", "columns", "header_present", "duplicate_header_names"])

    for name, expected in initial_hashes.items():
        actual = hashlib.sha256((OUT / name).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Protected analysis input changed unexpectedly: {name}")

    # Machine-readable analysis metadata (not a source dataset or outcome file).
    metadata = {
        "analysis": "supplementary post-hoc analysis using existing adjudicated LLM labels and existing responses/scores",
        "created_offline": True, "api_calls_made": 0, "response_generation_or_annotation_rerun": False,
        "case_count": len(cases), "difficult_subset_count": len(difficult_ids),
        "bootstrap_resamples": BOOT, "bootstrap_seed": SEED, "confidence_level": 0.95,
        "adjudicated_binary_source_relevance_primary": "score >=1; score ==2 sensitivity",
        "usable_ocean_profile_primary": "complete five numeric traits in [0,1], with at least one trait !=0.5",
        "resolved_only_exclusions_private": sorted(EXCLUDED_RESOLVED),
        "resolved_only_rule": "exclude the one adjudication with ambiguity_0_2=2 from route/source/quality/OCEAN analyses; retain D017 and D033 where preferred/acceptable route fields are defined, but exclude these two cross-field conflicts from resolved-only both-needed coverage only; all-recorded results also exported",
        "quality_stratification": "preferred route match / acceptable alternative / unacceptable; Welch test of acceptable vs unacceptable with Holm within five configurations x two subsets in resolved-only scope; descriptive, noncausal",
        "ocean_primary_test_family": "paired Wilcoxon tests for two source contrasts x all-240 and difficult-61 resolved-only subsets; Holm across four tests",
        "route_reference_sensitivity": "paired exact McNemar tests for exact/acceptable accuracy; Holm separately across five configurations x two subsets in resolved-only scope; bootstrap delta intervals",
        "input_sha256": initial_hashes,
        "exported_csvs": ["adjudicated_route_metrics_supplementary.csv", "route_label_sensitivity_supplementary.csv",
                          "adjudicated_paired_route_comparisons_supplementary.csv",
                          "intended_route_quality_adjudicated_supplementary.csv", "ocean_contribution_adjudicated_supplementary.csv",
                          "both_route_flag_reconciliation_supplementary.csv", "both_route_flag_case_reconciliation_PRIVATE.csv"],
        "annotation_status": "LLM annotation and adjudication; not human agreement, not validated ground truth",
    }
    (OUT / "adjudicated_label_supplementary_analysis_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps({
        "cases": len(cases), "difficult": len(difficult_ids), "adjudication_route_counts": {
            r: sum(records[c]["adjudicated_preferred"] == r for c in records) for r in ROUTES
        },
        "adjudicated_both_flag_true": sum(records[c]["adjudicated_both"] for c in records),
        "ambiguous_score_2_ids_private": [c for c in records if records[c]["ambiguity"] == 2],
        "resolved_exclusions_private": sorted(EXCLUDED_RESOLVED),
        "usable_ocean_profile_count": sum(records[c]["profile_usable_non_neutral"] for c in records),
        "usable_and_ocean_ge1_count": sum(records[c]["profile_usable_non_neutral"] and records[c]["ocean_rel_ge1"] for c in records),
        "outputs": metadata["exported_csvs"], "csv_inventory_count": len(inventory_rows),
        "input_hashes_unchanged": True,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
