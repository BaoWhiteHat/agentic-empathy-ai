"""Exploratory available-case analysis for the completed 135-case paired subset.

This does not overwrite or replace the preregistered complete-150 analysis.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[4]
OUT_DIR = ROOT / "backend/evaluate/benchmark/results/phase5_refinement/v3_memory_controls_b2_additional150_20261215"
INPUT = OUT_DIR / "case_results.jsonl"
RUN_MANIFEST = OUT_DIR / "run_manifest.json"
SPLIT_MANIFEST = ROOT / "backend/evaluate/benchmark/results/independent_final/b2_longmemeval_s_split_manifest.json"
ANALYSIS = OUT_DIR / "interim_available_case_analysis.json"
SUMMARY_CSV = OUT_DIR / "interim_available_case_summary.csv"
PAIRED_CSV = OUT_DIR / "interim_available_case_paired_comparisons.csv"
PER_CASE_CSV = OUT_DIR / "interim_available_case_per_case_metrics.csv"
PRIOR_200_ANALYSIS = ROOT / "backend/evaluate/benchmark/results/phase5_refinement/v3_memory_controls_b2_200_analysis.json"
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
HISTORICAL_REFERENCE_METHODS = [
    "recent_history_native",
    "recent_history_budget_matched",
    "graphmemory_v1_native",
    "graphmemory_v1_budget_matched",
]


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
    run_manifest = json.loads(RUN_MANIFEST.read_text(encoding="utf8"))
    split = json.loads(SPLIT_MANIFEST.read_text(encoding="utf8"))
    allowlist = list(map(str, split["development_case_ids"]["additional_150"]))
    if run_manifest.get("development_case_ids_sha256") != __import__("hashlib").sha256("\n".join(allowlist).encode()).hexdigest():
        raise ValueError("Run manifest and frozen additional-development allowlist differ")
    rows = [json.loads(line) for line in INPUT.read_text(encoding="utf8").splitlines() if line.strip()]
    completed_n = int(run_manifest.get("completed_cases", -1))
    if len(rows) != completed_n or len(rows) < 100 or len({str(row["case_id"]) for row in rows}) != len(rows):
        raise ValueError("Available-case rows must be unique and match the checkpointed completed-case count")
    positions = {case_id: index for index, case_id in enumerate(allowlist)}
    if any(str(row["case_id"]) not in positions for row in rows):
        raise ValueError("Available-case checkpoint contains an ID outside the frozen development allowlist")
    completed_prefix = allowlist[:completed_n]
    if {str(row["case_id"]) for row in rows} != set(completed_prefix):
        raise ValueError("Checkpoint is not exactly the completed prefix; interim case selection needs separate review")
    rows.sort(key=lambda row: positions[str(row["case_id"])])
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
    judge_models = {str(row.get("judge", {}).get("model_returned")) for row in rows}
    if judge_models != {"gpt-6-luna"}:
        raise ValueError(f"Quality judge mismatch across cases: {sorted(judge_models)}")
    if run_manifest.get("final_holdout_accessed") is not False:
        raise ValueError("This interim analysis is restricted to development data")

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
        quality = [float(row["judge"]["method_ratings_1_to_5"][method]) for row in rows]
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
            "mean_blind_quality_rating_1_to_5": float(np.mean(quality)),
            "mean_factual_grounding": float(np.mean([row["judge"]["method_dimension_scores"][method][0] for row in rows])),
            "mean_completeness": float(np.mean([row["judge"]["method_dimension_scores"][method][1] for row in rows])),
            "mean_appropriate_uncertainty": float(np.mean([row["judge"]["method_dimension_scores"][method][2] for row in rows])),
            "mean_relevance": float(np.mean([row["judge"]["method_dimension_scores"][method][3] for row in rows])),
            "mean_natural_supportive_tone": float(np.mean([row["judge"]["method_dimension_scores"][method][4] for row in rows])),
            "blind_judge_winner_count": sum(row["judge"].get("winner_method") == method for row in rows),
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
        exact_comparisons[index]["formal_retention_decision"] = None
        quality_comparisons[index]["holm_adjusted_p_6_advanced_candidates"] = quality_adjusted_by_index.get(index)

    paired_control_comparisons = []
    for candidate_index, candidate in enumerate(ADVANCED_COMPARATORS):
        candidate_correct = np.asarray([int(row["exact_answer_correctness"][candidate]) for row in rows])
        candidate_quality = np.asarray([float(row["judge"]["method_ratings_1_to_5"][candidate]) for row in rows])
        for reference_index, reference in enumerate(HISTORICAL_REFERENCE_METHODS):
            reference_correct = np.asarray([int(row["exact_answer_correctness"][reference]) for row in rows])
            exact_delta = candidate_correct - reference_correct
            wins = int(np.sum(exact_delta > 0))
            losses = int(np.sum(exact_delta < 0))
            exact_p = float(binomtest(min(wins, losses), wins + losses, 0.5).pvalue) if wins + losses else 1.0
            reference_quality = np.asarray([float(row["judge"]["method_ratings_1_to_5"][reference]) for row in rows])
            quality_delta = candidate_quality - reference_quality
            quality_wins = int(np.sum(quality_delta > 0))
            quality_losses = int(np.sum(quality_delta < 0))
            quality_p = float(binomtest(min(quality_wins, quality_losses), quality_wins + quality_losses, 0.5).pvalue) if quality_wins + quality_losses else 1.0
            paired_control_comparisons.append({
                "candidate": candidate,
                "reference": reference,
                "exact_accuracy_difference": float(np.mean(exact_delta)),
                "exact_paired_bootstrap_95ci": bootstrap_ci(exact_delta.tolist(), 3700 + candidate_index * 10 + reference_index),
                "exact_wins": wins,
                "exact_ties": int(np.sum(exact_delta == 0)),
                "exact_losses": losses,
                "exact_mcnemar_exact_p_exploratory": exact_p,
                "mean_quality_difference_1_to_5": float(np.mean(quality_delta)),
                "quality_paired_bootstrap_95ci": bootstrap_ci(quality_delta.tolist(), 4700 + candidate_index * 10 + reference_index),
                "quality_wins": quality_wins,
                "quality_ties": int(np.sum(quality_delta == 0)),
                "quality_losses": quality_losses,
                "quality_paired_sign_p_exploratory": quality_p,
            })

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
    prior_200 = json.loads(PRIOR_200_ANALYSIS.read_text(encoding="utf8"))
    prior_ids = set(map(str, prior_200.get("case_ids", [])))
    interim_ids = {str(row["case_id"]) for row in rows}
    if not prior_ids or prior_ids & interim_ids:
        raise ValueError("Expected disjoint completed historical-200 and additional-development cases")
    prior_summary = {str(item["method"]): item for item in prior_200.get("summary", [])}
    interim_summary = {str(item["method"]): item for item in summary}
    common_methods = [method for method in METHODS if method in prior_summary and method in interim_summary]
    cross_split = {
        "interpretation": "Separate disjoint development samples; descriptive replication only, not pooled and not a new confirmatory test.",
        "historical_200_case_count": int(prior_200["n_cases"]),
        "additional_complete_case_count": len(rows),
        "case_id_overlap_count": len(prior_ids & interim_ids),
        "common_generation_model": "gpt-4o-mini-2024-07-18",
        "common_exact_scorer": "unchanged Phase 2B exact-or-whole-token scorer",
        "blind_quality_rating_comparison": "not compared across samples because the blind panel prompts differed in candidate count",
        "methods": [
            {
                "method": method,
                "historical_200_exact_accuracy": float(prior_summary[method]["exact_rate"]),
                "additional_135_exact_accuracy": float(interim_summary[method]["exact_accuracy"]),
                "accuracy_difference_additional_minus_historical": float(interim_summary[method]["exact_accuracy"] - prior_summary[method]["exact_rate"]),
                "historical_200_mean_evidence_session_recall": float(prior_summary[method]["mean_evidence_session_recall"]),
                "additional_135_mean_evidence_session_recall": float(interim_summary[method]["mean_case_evidence_session_recall"]),
                "historical_200_mean_context_tokens_o200k": float(prior_summary[method]["mean_context_tokens_o200k"]),
                "additional_135_mean_context_tokens_o200k": float(interim_summary[method]["mean_context_tokens_o200k"]),
            }
            for method in common_methods
        ],
        "source_artifact_sha256": {
            "historical_200_analysis": hashlib.sha256(PRIOR_200_ANALYSIS.read_bytes()).hexdigest(),
            "additional_150_case_checkpoint": hashlib.sha256(INPUT.read_bytes()).hexdigest(),
        },
    }
    summary_obj = {
        "scope": "Exploratory available-case subset from the frozen 150-case additional development partition; not independent final validation",
        "case_count": len(rows),
        "planned_partition_case_count": 150,
        "completed_case_ids": [str(row["case_id"]) for row in rows],
        "available_case_selection": "the first completed_cases IDs in the frozen additional_150 allowlist; no outcome-based replacement",
        "missing_case_count": 150 - len(rows),
        "run_status": run_manifest.get("status"),
        "full_partition_complete": False,
        "inferential_status": "Descriptive and paired exploratory analysis only; the final 15 allowlisted cases were not completed after API quota exhaustion, so effects and p-values are not confirmatory and no retention decision is made.",
        "methods": METHODS,
        "generation_models": sorted(generator_models),
        "primary_metric": "Exact or whole-token factual answer score from unchanged Phase 2B scorer",
        "common_quality_judge": "GPT-6 Luna blind five-dimension rubric; automated proxy, not human evaluation",
        "candidate_selection": {
            "primary_reference": "BM25",
            "advanced_comparisons": ADVANCED_COMPARATORS,
            "historical_control_comparisons_reported_separately": sorted(HISTORICAL_CONTROLS),
            "multiplicity_correction": "Holm across six advanced-candidate exact-answer comparisons; historical control contrasts are reported without candidate-selection correction.",
            "predeclared_full-run_retention_rule": "At least +5 percentage points, paired 95% bootstrap interval excludes zero, and Holm-adjusted p<.05; not applied to this incomplete interim subset",
        },
        "policy_reconstruction": "Recent History and GraphMemory v1 controls reproduced exactly against all 200 historical selected-ID logs before this run.",
        "method_summary": summary,
        "paired_exact_comparisons_vs_bm25": exact_comparisons,
        "paired_quality_comparisons_vs_bm25": quality_comparisons,
        "paired_advanced_candidate_comparisons_vs_recent_history_and_graphmemory_v1": paired_control_comparisons,
        "cross_split_development_replication": cross_split,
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
            "The completed 135 cases are the prefix of the frozen allowlist; the last 15 are missing after API quota exhaustion, so incomplete-case selection/order may limit generalization.",
            "Native historical controls are uncapped; their policy-preserving 1,500-token variants are reported separately.",
            "Query reformulation is one extra model call; its token, latency, and cost overhead are included.",
            "Cross-encoder rankings are limited to the shared top-50 RRF candidate pool and 512 pair tokens.",
        ],
    }
    ANALYSIS.write_text(json.dumps(summary_obj, ensure_ascii=False, indent=2), encoding="utf8")
    with SUMMARY_CSV.open("w", encoding="utf-8-sig", newline="") as stream:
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
    with PAIRED_CSV.open("w", encoding="utf-8-sig", newline="") as stream:
        comparison_fields = list(dict.fromkeys(key for row in comparison_rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=comparison_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(comparison_rows)
    control_comparison_path = OUT_DIR / "interim_available_case_control_comparisons.csv"
    with control_comparison_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired_control_comparisons[0]))
        writer.writeheader()
        writer.writerows(paired_control_comparisons)
    with PER_CASE_CSV.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_case[0]))
        writer.writeheader()
        writer.writerows(per_case)
    print(json.dumps({
        "analysis": str(ANALYSIS),
        "n": len(rows),
        "bm25_correct": int(bm25_correct.sum()),
        "full_partition_complete": False,
        "retention_decision": "not made",
        "estimated_api_cost_usd": total_cost,
    }, indent=2))


if __name__ == "__main__":
    main()
