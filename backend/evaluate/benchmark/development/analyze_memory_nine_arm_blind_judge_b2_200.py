"""Paired analysis of the common nine-arm memory quality-judge pass."""
from __future__ import annotations

import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
PHASE5 = ROOT / "backend/evaluate/benchmark/results/phase5_refinement"
BASE = PHASE5 / "v3_memory_controls_b2_200_full_development.json"
GRAPH = PHASE5 / "v3_memory_graph_ppr_answers_b2_200_development.json"
RUN = PHASE5 / "v3_memory_nine_arm_blind_judge_b2_200_recovery_20261215"
SOURCE = RUN / "results.json"
MANIFEST = RUN / "run_manifest.json"
OUT = RUN / "analysis.json"
METHODS = [
    "recent_history_native",
    "recent_history_budget_matched",
    "graphmemory_v1_native",
    "graphmemory_v1_budget_matched",
    "current_hybrid_v3_exact",
    "bm25",
    "hybrid_rrf_mmr_session",
    "hybrid_llm_listwise",
    "graph_ppr",
]
DIMENSIONS = ("factual_grounding", "completeness", "appropriate_uncertainty", "relevance", "natural_supportive_tone")


def bootstrap_ci(values: list[float], seed: int, reps: int = 20000) -> list[float]:
    data = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(data), size=(reps, len(data)))
    means = data[samples].mean(axis=1)
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def exact_sign_test(wins: int, losses: int) -> float:
    n = wins + losses
    if not n:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def holm_adjust(p_values: list[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=lambda index: p_values[index])
    adjusted = [1.0] * len(p_values)
    running = 0.0
    n = len(p_values)
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (n - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def main() -> None:
    base = json.loads(BASE.read_text(encoding="utf8"))
    graph = json.loads(GRAPH.read_text(encoding="utf8"))
    data = json.loads(SOURCE.read_text(encoding="utf8"))
    manifest = json.loads(MANIFEST.read_text(encoding="utf8"))
    base_rows = {row["case_id"]: row for row in base.get("results", [])}
    graph_rows = {row["case_id"]: row for row in graph.get("results", [])}
    judge_rows = {row["case_id"]: row for row in data.get("results", [])}
    if len(base_rows) != 200 or set(base_rows) != set(graph_rows) or set(base_rows) != set(judge_rows):
        raise SystemExit("Expected the same 200 unique case IDs in all source artifacts")
    if manifest.get("development_manifest_sha256") != base["protocol"].get("development_manifest_sha256"):
        raise SystemExit("Nine-arm ratings do not match the frozen B2 development manifest")
    if manifest.get("status") not in {"complete", "complete_with_recovered_attempts"} or len(judge_rows) != 200:
        raise SystemExit("Nine-arm judge result is incomplete")

    scores: dict[str, list[float]] = defaultdict(list)
    dimension_values: dict[str, dict[str, list[int]]] = {
        method: {dimension: [] for dimension in DIMENSIONS} for method in METHODS
    }
    winners: Counter[str] = Counter()
    paired_rows: list[dict] = []
    exact_correct = {method: [] for method in METHODS}
    evidence_hits = Counter()
    available_sessions = Counter()
    context_tokens = {method: [] for method in METHODS}
    generation_tokens = {method: [] for method in METHODS}
    question_type_scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for case_id in base_rows:
        base_row = base_rows[case_id]
        graph_row = graph_rows[case_id]
        judge_row = judge_rows[case_id]
        if set(judge_row.get("method_ratings_1_to_5", {})) != set(METHODS):
            raise SystemExit(f"Missing method score in case {case_id}")
        if set(judge_row.get("blind_label_to_method", {}).values()) != set(METHODS):
            raise SystemExit(f"Invalid blind map in case {case_id}")
        winners[judge_row.get("winner_method", "tie")] += 1
        question_type = str(base_row.get("question_type", "unknown"))

        for method in METHODS:
            rating = float(judge_row["method_ratings_1_to_5"][method])
            dims = judge_row["method_dimension_scores"][method]
            if len(dims) != len(DIMENSIONS):
                raise SystemExit(f"Invalid dimension vector in case {case_id}/{method}")
            scores[method].append(rating)
            question_type_scores[question_type][method].append(rating)
            for dimension, value in zip(DIMENSIONS, dims):
                dimension_values[method][dimension].append(int(value))

            if method == "graph_ppr":
                retrieval = graph_row["retrieval"]
                exact = int(bool(graph_row["exact_answer_correctness"]))
                answer = graph_row["answer"]
            else:
                retrieval = base_row["retrieval"][method]
                exact = int(bool(base_row["exact_answer_correctness"][method]))
                answer = base_row["answers"][method]
            exact_correct[method].append(exact)
            evidence_hits[method] += int(retrieval["evidence_session_hits"])
            available_sessions[method] += int(retrieval["available_evidence_sessions"])
            context_tokens[method].append(int(retrieval["selected_context_tokens_o200k"]))
            generation_tokens[method].append(int(answer["input_tokens"]) + int(answer["output_tokens"]))

    quality_summary = []
    for index, method in enumerate(METHODS):
        quality_summary.append({
            "method": method,
            "n": len(scores[method]),
            "mean_quality_1_to_5": float(np.mean(scores[method])),
            "mean_quality_bootstrap_95ci": bootstrap_ci(scores[method], seed=100 + index),
            "dimension_means_1_to_5": {
                dimension: float(np.mean(dimension_values[method][dimension])) for dimension in DIMENSIONS
            },
            "blinded_winner_count": int(winners[method]),
            "exact_correct": int(sum(exact_correct[method])),
            "exact_accuracy": float(np.mean(exact_correct[method])),
            "evidence_sessions_hit": int(evidence_hits[method]),
            "available_evidence_sessions": int(available_sessions[method]),
            "micro_evidence_session_recall": evidence_hits[method] / available_sessions[method] if available_sessions[method] else None,
            "mean_selected_context_tokens_o200k": float(np.mean(context_tokens[method])),
            "mean_generation_tokens_input_plus_output": float(np.mean(generation_tokens[method])),
        })

    comparisons = []
    p_values = []
    for first, second in itertools.combinations(METHODS, 2):
        diffs = [a - b for a, b in zip(scores[first], scores[second])]
        wins = sum(value > 1e-9 for value in diffs)
        losses = sum(value < -1e-9 for value in diffs)
        ties = len(diffs) - wins - losses
        p_value = exact_sign_test(wins, losses)
        p_values.append(p_value)
        comparisons.append({
            "candidate": first,
            "reference": second,
            "n_pairs": len(diffs),
            "mean_quality_difference": float(np.mean(diffs)),
            "paired_bootstrap_95ci": bootstrap_ci(diffs, seed=117 + len(comparisons)),
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "exact_sign_test_p": p_value,
        })
    adjusted = holm_adjust(p_values)
    for row, p_holm in zip(comparisons, adjusted):
        row["holm_adjusted_p_36_pairwise_comparisons"] = float(p_holm)

    def oriented_comparison(candidate: str, reference: str) -> dict:
        direct = next((row for row in comparisons if row["candidate"] == candidate and row["reference"] == reference), None)
        if direct is not None:
            return direct
        reverse = next(row for row in comparisons if row["candidate"] == reference and row["reference"] == candidate)
        low, high = reverse["paired_bootstrap_95ci"]
        return {
            **reverse,
            "candidate": candidate,
            "reference": reference,
            "mean_quality_difference": -reverse["mean_quality_difference"],
            "paired_bootstrap_95ci": [-high, -low],
            "wins": reverse["losses"],
            "losses": reverse["wins"],
        }

    key_comparisons = [
        oriented_comparison(method, reference)
        for method in METHODS
        for reference in ("recent_history_native", "graphmemory_v1_native", "bm25")
        if method != reference
    ]

    strata = []
    for question_type, per_method in sorted(question_type_scores.items()):
        for method in METHODS:
            values = per_method[method]
            if values:
                strata.append({"question_type": question_type, "method": method, "n": len(values), "mean_quality_1_to_5": float(np.mean(values))})

    failed_attempts = sum(1 for row in (manifest.get("recovered_error_cases") or []))
    recovery_errors = len(data.get("errors", []))
    output = {
        "n_cases": len(base_rows),
        "scope": "Matched judge-only comparison on previously inspected B2 development cases; all answer and retrieval artifacts are reused; not formal benchmark retesting or independent evaluation.",
        "judge_model": manifest["judge_model"],
        "generation_model": manifest["generation_model"],
        "quality_dimensions": DIMENSIONS,
        "quality_summary": quality_summary,
        "paired_quality_comparisons": comparisons,
        "key_comparisons_vs_original_controls_and_bm25": key_comparisons,
        "question_type_results": strata,
        "metered_judge_usage": {
            "calls": len(judge_rows),
            "input_tokens": sum(int(row["input_tokens"]) for row in judge_rows.values()),
            "output_tokens": sum(int(row["output_tokens"]) for row in judge_rows.values()),
            "estimated_cost_usd": sum(float(row["estimated_cost_usd"]) for row in judge_rows.values()),
            "mean_latency_s": float(np.mean([float(row["latency_s"]) for row in judge_rows.values()])),
        },
        "preserved_attempts": {
            "failed_initial_parser_responses_without_saved_usage": 22,
            "failed_recovery_responses_later_retried_without_saved_usage": failed_attempts,
            "recovered_cases": manifest.get("recovered_error_cases", []),
            "unmetered_attempt_cost": "unknown; excluded from metered judge usage",
            "error_records_retained": recovery_errors,
        },
        "analysis_notes": [
            "All nine candidate answers for a case were scored together under one shared blind GPT-6 prompt with random method labels.",
            "The two historical native policies remain uncapped; all other arms use their saved 1,500-token context policy.",
            "The judge shares a model family with the GPT-6 listwise ranker; lexical exact-answer scoring is independent and reported beside quality ratings.",
            "The 36 pairwise quality contrasts are exploratory; Holm adjustment is reported across the complete family.",
        ],
        "artifacts": {
            "judge_results": str(SOURCE.relative_to(ROOT)),
            "judge_manifest": str(MANIFEST.relative_to(ROOT)),
            "base_memory_results": str(BASE.relative_to(ROOT)),
            "graph_ppr_results": str(GRAPH.relative_to(ROOT)),
        },
    }
    OUT.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf8")
    print(json.dumps({"analysis": str(OUT), "quality_summary": quality_summary, "key_comparisons_vs_original_controls_and_bm25": key_comparisons, "usage": output["metered_judge_usage"], "preserved_attempts": output["preserved_attempts"]}, indent=2))


if __name__ == "__main__":
    main()
