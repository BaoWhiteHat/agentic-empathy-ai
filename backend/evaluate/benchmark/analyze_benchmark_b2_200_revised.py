"""Offline analysis for the revised LongMemEval-S Benchmark 2 run."""
from __future__ import annotations

import json
import math
import re
import string
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / "results" / "b2_200_revised"
HISTORICAL_DIR = SCRIPT_DIR / "results" / "b2_200"
CONFIGS = ["Baseline", "RAG", "RAG+Memory", "Full pipeline", "Agentic", "Simple History Retrieval"]
PAIRED_COMPARISONS = [
    ("RAG+Memory", "RAG"),
    ("RAG+Memory", "Simple History Retrieval"),
    ("Agentic", "RAG+Memory"),
    ("Agentic", "Full pipeline"),
    ("Agentic", "Simple History Retrieval"),
]
N_BOOTSTRAP = 10_000
RNG_SEED = 42


def _json(value: Any, default: Any = None) -> Any:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return default
    try:
        return json.loads(str(value))
    except (TypeError, ValueError):
        return default


def _number(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(0)


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return False
    return str(value).strip().casefold() in {"true", "1", "yes"}


def _wilson(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _exact_mcnemar_p(wins: int, losses: int) -> float:
    discordant = wins + losses
    if discordant == 0:
        return 1.0
    smaller = min(wins, losses)
    tail = sum(math.comb(discordant, k) for k in range(smaller + 1)) / (2 ** discordant)
    return min(1.0, 2 * tail)


def _holm(p_values: list[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [1.0] * len(p_values)
    running = 0.0
    count = len(p_values)
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (count - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def _normalize(value: Any) -> str:
    text = unicodedata.normalize("NFKC", "" if value is None else str(value)).casefold()
    text = "".join(
        " " if char in string.punctuation or unicodedata.category(char).startswith("P") else char
        for char in text
    )
    return re.sub(r"\s+", " ", text).strip()


def _correct(answer: Any, gold: Any) -> tuple[int, str]:
    a, g = _normalize(answer), _normalize(gold)
    if not a or not g:
        return 0, "empty"
    if a == g:
        return 1, "exact"
    if re.search(r"(?<!\w)" + re.escape(g) + r"(?!\w)", a):
        return 1, "whole_phrase_containment"
    return 0, "failed"


def _historical_original_correct(answer: Any, gold: Any) -> int:
    # Original evaluator removed ASCII punctuation (rather than replacing it).
    punct = str.maketrans("", "", string.punctuation)
    a = re.sub(r"\s+", " ", str(answer or "").lower().translate(punct)).strip()
    g = re.sub(r"\s+", " ", str(gold or "").lower().translate(punct)).strip()
    return int(bool(g and (a == g or g in a)))


def _summary_rows(frame: pd.DataFrame, group: str = "config") -> pd.DataFrame:
    rows = []
    for label, sub in frame.groupby(group, sort=False, dropna=False):
        n = len(sub)
        correct = int(_number(sub["is_correct"]).sum())
        low, high = _wilson(correct, n)
        rows.append({
            group: label, "n": n, "correct": correct, "accuracy": correct / n if n else np.nan,
            "wilson_95_low": low, "wilson_95_high": high,
        })
    return pd.DataFrame(rows)


def _paired_stats(frame: pd.DataFrame) -> pd.DataFrame:
    wide = frame.pivot(index="question_id", columns="config", values="is_correct")
    if wide.isna().any().any():
        raise ValueError("Paired inference requires complete question/config rows.")
    rng = np.random.default_rng(RNG_SEED)
    rows = []
    for a, b in PAIRED_COMPARISONS:
        xa = wide[a].astype(int).to_numpy()
        xb = wide[b].astype(int).to_numpy()
        d = xa - xb
        wins = int(np.sum(d == 1))
        losses = int(np.sum(d == -1))
        mean = float(d.mean())
        samples = rng.integers(0, len(d), size=(N_BOOTSTRAP, len(d)))
        boot = d[samples].mean(axis=1)
        rows.append({
            "config_a": a, "config_b": b, "n_pairs": len(d),
            "accuracy_a": float(xa.mean()), "accuracy_b": float(xb.mean()),
            "paired_accuracy_difference_a_minus_b": mean,
            "paired_bootstrap_95_low": float(np.quantile(boot, 0.025)),
            "paired_bootstrap_95_high": float(np.quantile(boot, 0.975)),
            "a_correct_b_wrong": wins, "a_wrong_b_correct": losses,
            "mcnemar_exact_two_sided_p": _exact_mcnemar_p(wins, losses),
        })
    result = pd.DataFrame(rows)
    result["holm_adjusted_p"] = _holm(result["mcnemar_exact_two_sided_p"].tolist())
    result["bootstrap_replicates"] = N_BOOTSTRAP
    result["bootstrap_seed"] = RNG_SEED
    return result


def _router_analysis(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    sub = frame[frame.config == "Agentic"].copy()
    raw_rows = []
    for _, row in sub.iterrows():
        raw = _json(row.get("raw_router_decision"), {}) or {}
        raw_rows.append({
            "question_id": row["question_id"],
            "raw_router_use_rag": _bool(raw.get("use_rag")),
            "raw_router_use_memory": _bool(raw.get("use_memory")),
            "raw_router_use_ocean": _bool(raw.get("use_ocean")),
            "raw_router_combination": (
                "+".join(label for key, label in [("use_rag", "RAG"), ("use_memory", "Memory"), ("use_ocean", "OCEAN")] if _bool(raw.get(key)))
                or ("no_raw_decision" if not raw else "none")
            ),
            "raw_router_reasoning": raw.get("reasoning", ""),
            "router_decision_source": row.get("router_decision_source", "unknown"),
            "effective_route": row.get("route", "unknown"),
            "effective_use_rag": _bool(row.get("effective_use_rag")),
            "effective_use_memory": _bool(row.get("effective_use_memory")),
            "effective_use_ocean": _bool(row.get("effective_use_ocean")),
            "safety_override": _bool(row.get("safety_override")),
            "risk_type": row.get("risk_type", "unknown"),
            "is_correct": int(row["is_correct"]),
        })
    trace = pd.DataFrame(raw_rows)
    decisions = []
    for col, label in [
        ("raw_router_use_rag", "RAG requested"),
        ("raw_router_use_memory", "Memory requested"),
        ("raw_router_use_ocean", "OCEAN requested"),
        ("effective_use_rag", "Effective RAG active"),
        ("effective_use_memory", "Effective Memory active"),
        ("effective_use_ocean", "Effective OCEAN active"),
        ("safety_override", "Safety/effective override"),
    ]:
        count = int(trace[col].sum()) if len(trace) else 0
        decisions.append({"measure": label, "count": count, "n": len(trace), "percent": count / len(trace) if len(trace) else np.nan})
    for column, prefix in [("raw_router_combination", "Raw router combination"), ("router_decision_source", "Decision source"), ("effective_route", "Effective route"), ("risk_type", "Risk type")]:
        for label, count in trace[column].fillna("unknown").value_counts().items():
            decisions.append({"measure": f"{prefix}: {label}", "count": int(count), "n": len(trace), "percent": count / len(trace) if len(trace) else np.nan})
    accuracy = []
    for column in ["effective_route", "router_decision_source"]:
        for label, group in trace.groupby(column, dropna=False):
            n = len(group)
            k = int(group.is_correct.sum())
            low, high = _wilson(k, n)
            accuracy.append({"group_by": column, "category": label, "n": n, "correct": k, "accuracy": k / n if n else np.nan, "wilson_95_low": low, "wilson_95_high": high})
    return pd.DataFrame(decisions), pd.DataFrame(accuracy)


def _retrieval_comparison(frame: pd.DataFrame) -> pd.DataFrame:
    configs = ["RAG+Memory", "Simple History Retrieval", "Full pipeline", "Agentic"]
    metrics = [
        "available_session_count", "available_history_turn_count", "retrieved_history_record_count",
        "retrieved_history_context_tokens", "rag_record_count", "rag_context_tokens",
        "context_token_estimate", "total_api_input_tokens", "total_api_output_tokens",
        "generation_input_tokens", "router_input_tokens", "retrieval_latency_seconds",
        "generation_latency_seconds", "router_latency_seconds", "end_to_end_latency_seconds",
        "estimated_api_cost_usd", "retrieved_answer_evidence_count", "available_answer_evidence_count",
        "is_correct",
    ]
    rows = []
    for config in configs:
        sub = frame[frame.config == config]
        if sub.empty:
            continue
        methods = ", ".join(sorted(set(sub.retrieved_history_method.dropna().astype(str))))
        row: dict[str, Any] = {"config": config, "history_method": methods, "n": len(sub)}
        for metric in metrics:
            vals = _number(sub[metric]) if metric in sub else pd.Series(dtype=float)
            row[f"mean_{metric}"] = float(vals.mean()) if len(vals) else np.nan
            row[f"median_{metric}"] = float(vals.median()) if len(vals) else np.nan
            row[f"total_{metric}"] = float(vals.sum()) if len(vals) else np.nan
        avail = float(_number(sub.available_answer_evidence_count).sum())
        retrieved = float(_number(sub.retrieved_answer_evidence_count).sum())
        row["available_answer_evidence_session_recall_micro"] = retrieved / avail if avail else np.nan
        row["cases_with_any_answer_evidence_available"] = int((_number(sub.available_answer_evidence_count) > 0).sum())
        row["cases_retrieving_any_answer_evidence"] = int((_number(sub.retrieved_answer_evidence_count) > 0).sum())
        model_ids: set[str] = set()
        for value in sub.actual_model_ids:
            model_ids.update(str(x) for x in (_json(value, []) or []))
        row["actual_model_ids"] = "; ".join(sorted(model_ids))
        rows.append(row)
    return pd.DataFrame(rows)


def _failure_audit(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    items = []
    for _, row in frame.iterrows():
        available = int(_number(pd.Series([row.get("available_answer_evidence_count", 0)])).iloc[0])
        retrieved = int(_number(pd.Series([row.get("retrieved_answer_evidence_count", 0)])).iloc[0])
        memory = _bool(row.get("effective_use_memory"))
        correct = int(row["is_correct"])
        categories = []
        if available == 0:
            categories.append("no_answer_evidence_accessible_by_question_date")
        elif memory and retrieved == 0:
            categories.append("memory_route_missed_gold_evidence_sessions")
        if retrieved > 0 and not correct:
            categories.append("retrieved_gold_evidence_but_lexical_score_failed")
        if row["config"] in {"Baseline", "RAG"} and not memory:
            categories.append("no_history_by_design")
        for category in categories:
            items.append({"question_id": row["question_id"], "config": row["config"], "question_type": row["question_type"], "category": category,
                          "available_answer_evidence_count": available, "retrieved_answer_evidence_count": retrieved,
                          "is_correct": correct, "effective_use_memory": memory})
    detail = pd.DataFrame(items, columns=["question_id", "config", "question_type", "category", "available_answer_evidence_count", "retrieved_answer_evidence_count", "is_correct", "effective_use_memory"])
    summary = (detail.groupby(["config", "category"], dropna=False).size().rename("case_config_rows").reset_index()) if not detail.empty else pd.DataFrame(columns=["config", "category", "case_config_rows"])
    return detail, summary


def _historical_analysis() -> pd.DataFrame:
    generated_path = HISTORICAL_DIR / "generated_responses_b2_200.csv"
    scored_path = HISTORICAL_DIR / "scored_responses_b2_200.csv"
    generated = pd.read_csv(generated_path)
    scored = pd.read_csv(scored_path)
    if len(generated) != 800 or len(scored) != 800:
        raise ValueError("Historical B2 artifacts should contain 800 rows across four configurations.")
    saved = scored[["case_id", "config", "response", "is_correct"]].copy()
    saved = saved.rename(columns={"response": "scored_response", "is_correct": "saved_is_correct"})
    saved["case_id"] = saved.case_id.astype(str)
    generated["case_id"] = generated.case_id.astype(str)
    merged = generated.merge(saved, on=["case_id", "config"], validate="one_to_one")
    merged["answer_text_differs_from_scored_row"] = merged.response != merged.scored_response
    merged["original_rule_on_scored_response"] = [_historical_original_correct(a, g) for a, g in zip(merged.scored_response, merged.gold_answer)]
    merged["corrected_on_scored_response"] = [_correct(a, g)[0] for a, g in zip(merged.scored_response, merged.gold_answer)]
    merged["corrected_match_type_scored"] = [_correct(a, g)[1] for a, g in zip(merged.scored_response, merged.gold_answer)]
    merged["original_rule_on_generated_response"] = [_historical_original_correct(a, g) for a, g in zip(merged.response, merged.gold_answer)]
    generated_rescored = [_correct(r.response, r.gold_answer) for r in merged.itertuples(index=False)]
    merged["corrected_on_generated_response"] = [x[0] for x in generated_rescored]
    merged["corrected_match_type_generated"] = [x[1] for x in generated_rescored]
    rows = []
    for config, sub in merged.groupby("config", sort=False):
        orig = int(_number(sub.saved_is_correct).sum())
        original_scored = int(sub.original_rule_on_scored_response.sum())
        corrected_scored = int(sub.corrected_on_scored_response.sum())
        original_generated = int(sub.original_rule_on_generated_response.sum())
        corrected_generated = int(sub.corrected_on_generated_response.sum())
        rows.append({
            "config": config, "n": len(sub), "saved_original_correct": orig,
            "original_rule_recomputed_on_scored_response": original_scored,
            "corrected_rule_on_scored_response": corrected_scored,
            "original_rule_on_archived_generated_response": original_generated,
            "corrected_rule_on_archived_generated_response": corrected_generated,
            "saved_original_accuracy": orig / len(sub),
            "corrected_scored_response_accuracy": corrected_scored / len(sub),
            "corrected_generated_response_accuracy": corrected_generated / len(sub),
            "generated_vs_scored_answer_text_mismatches": int(sub.answer_text_differs_from_scored_row.sum()),
            "original_rule_reproduces_saved_score_from_scored_text": bool((sub.original_rule_on_scored_response == sub.saved_is_correct).all()),
            "original_successes_not_exact_under_corrected_scored_text": int(((sub.saved_is_correct == 1) & (sub.corrected_match_type_scored != "exact")).sum()),
            "corrected_exact_matches_on_scored_text": int((sub.corrected_match_type_scored == "exact").sum()),
            "corrected_whole_phrase_matches_on_scored_text": int((sub.corrected_match_type_scored == "whole_phrase_containment").sum()),
        })
    return pd.DataFrame(rows)


def analyze() -> None:
    scored_path = RESULTS_DIR / "scored_answers.csv"
    if not scored_path.exists():
        raise FileNotFoundError(f"Scored answers missing: {scored_path}")
    frame = pd.read_csv(scored_path, keep_default_na=False)
    if len(frame) != 1200 or frame.duplicated(["question_id", "config"]).any():
        raise ValueError(f"Expected 1,200 unique rows, got {len(frame)}.")
    if set(frame.config) != set(CONFIGS) or any(frame.groupby("config").size().to_dict().get(c) != 200 for c in CONFIGS):
        raise ValueError("The final scored file must have exactly 200 rows for each of the six configurations.")
    id_sets = [set(frame.loc[frame.config == c, "question_id"].astype(str)) for c in CONFIGS]
    if any(ids != id_sets[0] for ids in id_sets[1:]):
        raise ValueError("Configuration question ID sets differ; paired statistics would be invalid.")

    summary = _summary_rows(frame)
    metric_rows = []
    numeric_metrics = [
        "total_api_input_tokens", "total_api_output_tokens", "cached_input_tokens", "generation_input_tokens",
        "generation_output_tokens", "router_input_tokens", "router_output_tokens", "embedding_input_tokens",
        "successful_api_call_count", "generation_call_count", "router_call_count", "embedding_call_count",
        "estimated_api_cost_usd", "retrieval_latency_seconds", "history_retrieval_latency_seconds",
        "rag_retrieval_latency_seconds", "generation_latency_seconds", "router_latency_seconds",
        "perception_latency_seconds", "end_to_end_latency_seconds", "context_token_estimate",
        "retrieved_history_context_tokens", "rag_context_tokens", "retrieved_history_record_count",
        "rag_record_count",
    ]
    for config, sub in frame.groupby("config", sort=False):
        row: dict[str, Any] = {"config": config, "n": len(sub)}
        model_ids: set[str] = set()
        for value in sub.actual_model_ids:
            model_ids.update(str(x) for x in (_json(value, []) or []))
        row["actual_model_ids"] = "; ".join(sorted(model_ids))
        for metric in numeric_metrics:
            vals = _number(sub[metric])
            row[f"mean_{metric}"] = float(vals.mean())
            row[f"total_{metric}"] = float(vals.sum())
            if metric.endswith("latency_seconds"):
                row[f"median_{metric}"] = float(vals.median())
        metric_rows.append(row)
    metrics = pd.DataFrame(metric_rows)
    summary = summary.merge(metrics, on=["config", "n"], how="left", validate="one_to_one")
    summary.to_csv(RESULTS_DIR / "summary_by_config.csv", index=False)

    paired = _paired_stats(frame)
    paired.to_csv(RESULTS_DIR / "paired_comparisons.csv", index=False)
    question_types = frame.assign(_correct_numeric=_number(frame.is_correct)).groupby(
        ["question_type", "config"], sort=True
    ).agg(n=("_correct_numeric", "size"), correct=("_correct_numeric", "sum")).reset_index()
    question_types["correct"] = question_types.correct.astype(int)
    intervals = question_types.apply(lambda row: _wilson(int(row.correct), int(row.n)), axis=1)
    question_types["accuracy"] = question_types.correct / question_types.n
    question_types["wilson_95_low"] = [x[0] for x in intervals]
    question_types["wilson_95_high"] = [x[1] for x in intervals]
    question_types.to_csv(RESULTS_DIR / "question_type_results.csv", index=False)

    router_summary, router_accuracy = _router_analysis(frame)
    router_summary.to_csv(RESULTS_DIR / "agentic_router_summary.csv", index=False)
    router_accuracy.to_csv(RESULTS_DIR / "agentic_accuracy_by_route.csv", index=False)
    retrieval = _retrieval_comparison(frame)
    retrieval.to_csv(RESULTS_DIR / "history_retrieval_comparison.csv", index=False)
    failures, failure_summary = _failure_audit(frame)
    failures.to_csv(RESULTS_DIR / "failure_audit.csv", index=False)
    failure_summary.to_csv(RESULTS_DIR / "failure_audit_summary.csv", index=False)
    historical = _historical_analysis()
    historical.to_csv(RESULTS_DIR / "historical_rescoring_audit.csv", index=False)

    run_summary = {
        "n_questions": int(frame.question_id.nunique()),
        "n_answer_records": int(len(frame)),
        "n_configurations": len(CONFIGS),
        "all_config_id_sets_equal": True,
        "score_method": "Unicode NFKC casefold, punctuation-to-space, whitespace collapse; exact or whole-token contiguous gold phrase containment; empty response/gold is incorrect.",
        "paired_bootstrap": {"replicates": N_BOOTSTRAP, "seed": RNG_SEED, "interval": "percentile 95% CI of paired question-level accuracy difference"},
        "paired_significance": "Exact two-sided McNemar tests on discordant paired binary outcomes; Holm adjustment across five planned comparisons.",
        "historical_scoring": "Saved historical decisions were reproduced against their associated scored-response text, then both the scored-response text and the separate final generated-response text were rescored with the original and revised lexical rules; the two archived answer columns differ for some pairs.",
        "overall_summary": summary.to_dict(orient="records"),
        "paired_comparisons": paired.to_dict(orient="records"),
        "router": router_summary.to_dict(orient="records"),
        "failure_categories": failure_summary.to_dict(orient="records"),
        "historical_rescoring": historical.to_dict(orient="records"),
        "artifacts": [
            "summary_by_config.csv", "paired_comparisons.csv", "question_type_results.csv",
            "agentic_router_summary.csv", "agentic_accuracy_by_route.csv", "history_retrieval_comparison.csv",
            "failure_audit.csv", "failure_audit_summary.csv", "historical_rescoring_audit.csv",
        ],
    }
    (RESULTS_DIR / "analysis_summary.json").write_text(json.dumps(run_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Offline analysis complete: 1,200 paired answer rows; CSV/JSON summaries saved.")


if __name__ == "__main__":
    analyze()
