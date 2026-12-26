"""Analyze the frozen 150-case matched memory-retrieval development run."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[4]
OUT_DIR = ROOT / "backend/evaluate/benchmark/results/phase5_refinement/v3_memory_controls_b2_additional150_20261215"
INPUT = OUT_DIR / "all_results.json"
ANALYSIS = OUT_DIR / "analysis.json"
SUMMARY_CSV = OUT_DIR / "summary.csv"
PAIRED_CSV = OUT_DIR / "paired_comparisons.csv"
PER_CASE_CSV = OUT_DIR / "per_case_metrics.csv"
METHODS = [
    "recent_history_native",
    "recent_history_budget_matched",
    "graphmemory_v1_native",
    "graphmemory_v1_budget_matched",
    "current_hybrid_v3_exact",
    "bm25",
    "hybrid_rrf_mmr_session",
    "hybrid_llm_listwise",
    "minilm_cross_encoder",
    "bge_reranker_v2_m3",
    "query_reformulation_rrf_mmr",
]
UNCAPPED = {"recent_history_native", "graphmemory_v1_native"}
DIMENSIONS = (
    "factual_grounding",
    "completeness",
    "appropriate_uncertainty",
    "relevance",
    "natural_supportive_tone",
)
HISTORICAL_CONTROLS = {
    "recent_history_native",
    "recent_history_budget_matched",
    "graphmemory_v1_native",
    "graphmemory_v1_budget_matched",
}
COMPARATORS = [method for method in METHODS if method != "bm25"]
ADVANCED_COMPARATORS = [method for method in COMPARATORS if method not in HISTORICAL_CONTROLS]


def bootstrap_ci(values: list[float], seed: int, reps: int = 20000) -> list[float]:
    array = np.asarray(values, dtype=np.float64)
    if not len(array):
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(array), size=(reps, len(array)))
    means = array[samples].mean(axis=1)
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def holm_adjust(p_values: list[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [1.0] * len(p_values)
    running = 0.0
    count = len(p_values)
    for rank, index in enumerate(order):
        value = min(1.0, (count - rank) * p_values[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted


def wilson(successes: int, total: int) -> list[float]:
    if total == 0:
        return [float("nan"), float("nan")]
    z = 1.959963984540054
    p = successes / total
    den = 1 + z * z / total
    center = (p + z * z / (2 * total)) / den
    half = z * ((p * (1 - p) / total + z * z / (4 * total * total)) ** 0.5) / den
    return [center - half, center + half]


def main() -> None:
    data = json.loads(INPUT.read_text(encoding="utf8"))
    rows = data.get("results", [])
    if len(rows) != 150 or len({str(row["case_id"]) for row in rows}) != 150:
        raise ValueError("Expected exactly 150 unique additional-development cases")
    if any(set(row.get("answers", {})) != set(METHODS) for row in rows):
        raise ValueError("A case is missing one or more generation arms")
    if any(set(row.get("exact_answer_correctness", {})) != set(METHODS) for row in rows):
        raise ValueError("A case is missing one or more scored arms")
    generator_models = {
        str(answer.get("model"))
        for row in rows
        for answer in row["answers"].values()
    }
    if generator_models != {"gpt-4o-mini-2024-07-18"}:
        raise ValueError(f"Generator mismatch across arms: {sorted(generator_models)}")

    per_case = []
    summary = []
    for method in METHODS:
        correctness = [int(row["exact_answer_correctness"][method]) for row in rows]
        evidence_recall = [float(row["retrieval"][method]["evidence_session_recall"]) for row in rows]
        evidence_hits = sum(int(row["retrieval"][method]["evidence_session_hits"]) for row in rows)
        evidence_available = sum(int(row["retrieval"][method]["available_evidence_sessions"]) for row in rows)
        contexts = [int(row["retrieval"][method]["selected_context_tokens_o200k"]) for row in rows]
        selected_turns = [int(row["retrieval"][method]["selected_turn_count"]) for row in rows]
        gen_in = [int(row["answers"][method].get("input_tokens") or 0) for row in rows]
        gen_out = [int(row["answers"][method].get("output_tokens") or 0) for row in rows]
        gen_latency = [float(row["answers"][method].get("latency_s") or 0) for row in rows]
        selection_latency = [float(row["retrieval"][method].get("selection_s") or 0) for row in rows]
        if method not in UNCAPPED and max(contexts, default=0) > 1500:
            raise ValueError(f"{method} exceeded the frozen 1,500-token context cap")
        summary.append({
            "method": method,
            "n": len(rows),
            "exact_correct": int(sum(correctness)),
            "exact_accuracy": float(np.mean(correctness)),
            "exact_accuracy_wilson_95ci": wilson(sum(correctness), len(correctness)),
            "evidence_session_hits": evidence_hits,
            "evidence_sessions_available": evidence_available,
            "pooled_evidence_session_recall": evidence_hits / max(1, evidence_available),
            "mean_case_evidence_session_recall": float(np.mean(evidence_recall)),
            "evidence_recall_bootstrap_95ci": bootstrap_ci(evidence_recall, 200 + METHODS.index(method)),
            "mean_selected_turns": float(np.mean(selected_turns)),
            "mean_context_tokens_o200k": float(np.mean(contexts)),
            "median_context_tokens_o200k": float(np.median(contexts)),
            "mean_generation_input_tokens": float(np.mean(gen_in)),
            "mean_generation_output_tokens": float(np.mean(gen_out)),
            "mean_generation_latency_s": float(np.mean(gen_latency)),
            "mean_selection_latency_s": float(np.mean(selection_latency)),
            "budget_policy": "native uncapped" if method in UNCAPPED else "1,500 o200k token cap",
        })
        for index, row in enumerate(rows):
            per_case.append({
                "case_id": row["case_id"],
                "question_type": row.get("question_type"),
                "method": method,
                "exact_correct": int(row["exact_answer_correctness"][method]),
                "evidence_session_recall": float(row["retrieval"][method]["evidence_session_recall"]),
                "evidence_session_hits": int(row["retrieval"][method]["evidence_session_hits"]),
                "evidence_sessions_available": int(row["retrieval"][method]["available_evidence_sessions"]),
                "selected_turns": int(row["retrieval"][method]["selected_turn_count"]),
                "context_tokens_o200k": int(row["retrieval"][method]["selected_context_tokens_o200k"]),
                "generation_input_tokens": gen_in[index],
                "generation_output_tokens": gen_out[index],
                "generation_latency_s": gen_latency[index],
                "selection_latency_s": selection_latency[index],
                "judge_mean_1_to_5": float(row["judge"]["method_ratings_1_to_5"][method]),
                **{
                    f"judge_{dimension}": int(row["judge"]["method_dimension_scores"][method][dim_index])
                    for dim_index, dimension in enumerate(DIMENSIONS)
                },
            })

    bm25_correct = np.asarray([int(row["exact_answer_correctness"]["bm25"]) for row in rows])
    bm25_quality = np.asarray([float(row["judge"]["method_ratings_1_to_5"]["bm25"]) for row in rows])
    exact_comparisons = []
    quality_comparisons = []
    raw_p_exact = []
    raw_p_quality = []
    for index, candidate in enumerate(COMPARATORS):
        candidate_correct = np.asarray([int(row["exact_answer_correctness"][candidate]) for row in rows])
        delta = candidate_correct - bm25_correct
        wins = int(np.sum(delta > 0))
        losses = int(np.sum(delta < 0))
        p_value = float(binomtest(min(wins, losses), wins + losses, 0.5).pvalue) if wins + losses else 1.0
        exact_ci = bootstrap_ci(delta.tolist(), 1700 + index)
        raw_p_exact.append(p_value)
        exact_comparisons.append({
            "candidate": candidate,
            "reference": "bm25",
            "candidate_correct": int(candidate_correct.sum()),
            "reference_correct": int(bm25_correct.sum()),
            "absolute_accuracy_difference": float(np.mean(delta)),
            "paired_bootstrap_95ci": exact_ci,
            "wins": wins,
            "ties": int(np.sum(delta == 0)),
            "losses": losses,
            "mcnemar_exact_p": p_value,
            "predeclared_lift_at_least_5pp": bool(np.mean(delta) >= 0.05),
            "predeclared_unadjusted_ci_excludes_zero": bool(exact_ci[0] > 0 or exact_ci[1] < 0),
        })
        candidate_quality = np.asarray([float(row["judge"]["method_ratings_1_to_5"][candidate]) for row in rows])
        quality_delta = candidate_quality - bm25_quality
        quality_wins = int(np.sum(quality_delta > 0))
        quality_losses = int(np.sum(quality_delta < 0))
        quality_p = float(binomtest(min(quality_wins, quality_losses), quality_wins + quality_losses, 0.5).pvalue) if quality_wins + quality_losses else 1.0
        quality_ci = bootstrap_ci(quality_delta.tolist(), 2700 + index)
        raw_p_quality.append(quality_p)
        quality_comparisons.append({
            "candidate": candidate,
            "reference": "bm25",
            "mean_quality_difference_1_to_5": float(np.mean(quality_delta)),
            "paired_bootstrap_95ci": quality_ci,
            "wins": quality_wins,
            "ties": int(np.sum(quality_delta == 0)),
            "losses": quality_losses,
            "paired_sign_test_p": quality_p,
        })
    advanced_indexes = [COMPARATORS.index(method) for method in ADVANCED_COMPARATORS]
    exact_adjusted = holm_adjust([raw_p_exact[index] for index in advanced_indexes])
    quality_adjusted = holm_adjust([raw_p_quality[index] for index in advanced_indexes])
    exact_adjusted_by_index = dict(zip(advanced_indexes, exact_adjusted))
    quality_adjusted_by_index = dict(zip(advanced_indexes, quality_adjusted))
    for index in range(len(COMPARATORS)):
        exact_comparisons[index]["holm_adjusted_p_6_advanced_candidates"] = exact_adjusted_by_index.get(index)
        exact_comparisons[index]["meets_all_candidate_retention_criteria"] = bool(
            index in exact_adjusted_by_index
            and exact_comparisons[index]["predeclared_lift_at_least_5pp"]
            and exact_comparisons[index]["predeclared_unadjusted_ci_excludes_zero"]
            and exact_adjusted_by_index[index] < 0.05
        )
        quality_comparisons[index]["holm_adjusted_p_6_advanced_candidates"] = quality_adjusted_by_index.get(index)

    total_input = int(sum(int(row.get("total_input_tokens") or 0) for row in rows))
    total_output = int(sum(int(row.get("total_output_tokens") or 0) for row in rows))
    total_cost = float(sum(float(row.get("estimated_api_cost_usd") or 0) for row in rows))
    total_embedding_input = int(sum(int(row["embedding_usage"].get("input_tokens") or 0) + int(row["rewrite_embedding_usage"].get("input_tokens") or 0) for row in rows))
    total_rewrite_tokens = {
        "input": int(sum(int(row["rewrite_usage"].get("input_tokens") or 0) for row in rows)),
        "output": int(sum(int(row["rewrite_usage"].get("output_tokens") or 0) for row in rows)),
    }
    total_listwise_tokens = {
        "input": int(sum(int(row["listwise_usage"].get("input_tokens") or 0) for row in rows)),
        "output": int(sum(int(row["listwise_usage"].get("output_tokens") or 0) for row in rows)),
    }
    total_judge_tokens = {
        "input": int(sum(int(row["judge"].get("input_tokens") or 0) for row in rows)),
        "output": int(sum(int(row["judge"].get("output_tokens") or 0) for row in rows)),
    }
    bge_total_latency = float(sum(float(row["cross_encoder_usage"].get("bge_latency_s") or 0) for row in rows))
    minilm_total_latency = float(sum(float(row["cross_encoder_usage"].get("minilm_latency_s") or 0) for row in rows))
    summary_obj = {
        "scope": "150-case additional LongMemEval-S development partition; not independent final validation",
        "case_count": len(rows),
        "methods": METHODS,
        "generation_models": sorted(generator_models),
        "primary_metric": "Exact or whole-token factual answer score from unchanged Phase 2B scorer",
        "common_quality_judge": "GPT-6 Luna blind five-dimension rubric; automated proxy, not human evaluation",
        "candidate_selection": {
            "primary_reference": "BM25",
            "advanced_comparisons": ADVANCED_COMPARATORS,
            "historical_control_comparisons_reported_separately": sorted(HISTORICAL_CONTROLS),
            "multiplicity_correction": "Holm across six advanced-candidate exact-answer comparisons; historical control contrasts are reported without candidate-selection correction.",
            "retain_candidate_only_if": "At least +5 percentage points, paired 95% bootstrap interval excludes zero, and Holm-adjusted p<.05",
        },
        "policy_reconstruction": "Recent History and GraphMemory v1 controls reproduced exactly against all 200 historical selected-ID logs before this run.",
        "method_summary": summary,
        "paired_exact_comparisons_vs_bm25": exact_comparisons,
        "paired_quality_comparisons_vs_bm25": quality_comparisons,
        "operational_totals": {
            "total_input_tokens_all_calls": total_input,
            "total_output_tokens_all_calls": total_output,
            "mean_total_input_tokens_per_case": total_input / len(rows),
            "mean_total_output_tokens_per_case": total_output / len(rows),
            "embedding_input_tokens_including_reformulations": total_embedding_input,
            "query_reformulation_tokens": total_rewrite_tokens,
            "listwise_ranker_tokens": total_listwise_tokens,
            "quality_judge_tokens": total_judge_tokens,
            "cross_encoder_local_seconds": {"minilm": minilm_total_latency, "bge": bge_total_latency},
            "estimated_api_cost_usd": total_cost,
            "cost_note": "Rate-based estimate from saved usage; not a provider invoice.",
        },
        "limitations": [
            "Development partition only; no final-holdout question or answer was decoded.",
            "Exact/whole-token scoring may reject valid paraphrases.",
            "The listwise ranker, query rewriter, and quality judge use the same GPT-6 Luna model family.",
            "Native historical controls are uncapped; their policy-preserving 1,500-token variants are reported separately.",
            "Query reformulation is one extra model call; its token, latency, and cost overhead are included.",
            "Cross-encoder rankings are limited to the shared top-50 RRF candidate pool and 512 pair tokens.",
        ],
    }
    ANALYSIS.write_text(json.dumps(summary_obj, ensure_ascii=False, indent=2), encoding="utf8")
    with SUMMARY_CSV.open("w", encoding="utf8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    comparison_rows = [
        {"outcome": "exact_answer", **row}
        for row in exact_comparisons
    ] + [
        {"outcome": "judge_quality", **row}
        for row in quality_comparisons
    ]
    with PAIRED_CSV.open("w", encoding="utf8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparison_rows[0]))
        writer.writeheader()
        writer.writerows(comparison_rows)
    with PER_CASE_CSV.open("w", encoding="utf8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_case[0]))
        writer.writeheader()
        writer.writerows(per_case)
    print(json.dumps({
        "analysis": str(ANALYSIS),
        "n": len(rows),
        "bm25_correct": int(bm25_correct.sum()),
        "retained_candidates": [row["candidate"] for row in exact_comparisons if row["meets_all_candidate_retention_criteria"]],
        "estimated_api_cost_usd": total_cost,
    }, indent=2))


if __name__ == "__main__":
    main()
