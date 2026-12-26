"""Analyze the matched 40-case Recent History / GraphMemory / retrieval comparison."""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PHASE5 = ROOT / "results/phase5_refinement"
ARTIFACTS = [
    PHASE5 / "v3_memory_control_comparison_development.json",
    PHASE5 / "v3_memory_control_validation_cases_25_40.json",
]
SOURCE_ARTIFACTS = [
    PHASE5 / "v3_advanced_retrieval_development.json",
    PHASE5 / "v3_retrieval_validation_development.json",
    PHASE5 / "v3_retrieval_validation_tertiary_development.json",
    PHASE5 / "v3_query_complexity_gate_validation_development.json",
    PHASE5 / "v3_query_complexity_gate_followup_development.json",
]
OUT = PHASE5 / "v3_memory_control_comparison_validation_analysis.json"
METHODS = [
    "recent_history_native",
    "recent_history_budget_matched",
    "graphmemory_v1_native",
    "graphmemory_v1_budget_matched",
    "current_hybrid_v3_exact",
    "bm25",
    "hybrid_rrf_mmr_session",
    "hybrid_llm_listwise",
]
COMPARISONS = [
    "recent_history_native",
    "recent_history_budget_matched",
    "graphmemory_v1_native",
    "graphmemory_v1_budget_matched",
    "hybrid_rrf_mmr_session",
    "hybrid_llm_listwise",
]


def mean_ci(values: list[float], seed: int = 42, reps: int = 20000) -> list[float]:
    x = np.asarray(values, dtype=float)
    if not len(x):
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(x), size=(reps, len(x)))
    means = x[draws].mean(axis=1)
    return [float(value) for value in np.quantile(means, [0.025, 0.975])]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf8"))


def main() -> None:
    results: dict[str, dict] = {}
    for path in ARTIFACTS:
        data = read_json(path)
        for row in data["results"]:
            if row["case_id"] in results:
                raise ValueError(f"Repeated case across matched artifacts: {row['case_id']}")
            if set(row["answers"]) != set(METHODS) or set(row["retrieval"]) != set(METHODS):
                raise ValueError(f"Incomplete method set for {row['case_id']}")
            results[row["case_id"]] = row
    if len(results) != 40:
        raise ValueError(f"Expected 40 unique matched development cases, found {len(results)}")

    source_rows: dict[str, dict] = {}
    for path in SOURCE_ARTIFACTS:
        for row in read_json(path)["results"]:
            if row["case_id"] in source_rows:
                raise ValueError(f"Overlapping compatible candidate artifacts: {row['case_id']}")
            source_rows[row["case_id"]] = row

    for case_id, row in results.items():
        models = {row["answers"][method].get("model") for method in METHODS}
        if models != {"gpt-4o-mini-2024-07-18"}:
            raise ValueError(f"Generation model mismatch in {case_id}: {models}")
        if row["judge"]["judgment"].get("ratings") is None:
            raise ValueError(f"Missing blind ratings for {case_id}")
        if row["retrieval"]["current_hybrid_v3_exact"]["selected_context_tokens_o200k"] > 1500:
            raise ValueError(f"Hybrid context exceeded the shared budget for {case_id}")
        for method in METHODS:
            if method.endswith("budget_matched") or method in {
                "current_hybrid_v3_exact", "bm25", "hybrid_rrf_mmr_session", "hybrid_llm_listwise"
            }:
                if row["retrieval"][method]["selected_context_tokens_o200k"] > 1500:
                    raise ValueError(f"Budget-matched arm exceeded 1,500 tokens: {case_id}/{method}")

    summary = []
    for method in METHODS:
        exact = [int(results[c]["exact_answer_correctness"][method]) for c in results]
        retrieval = [results[c]["retrieval"][method] for c in results]
        answers = [results[c]["answers"][method] for c in results]
        ratings, judged_wins = [], 0
        for row in results.values():
            reverse = {method_name: label for label, method_name in row["judge"]["blinding"].items()}
            label = reverse[method]
            values = row["judge"]["judgment"]["ratings"][label]
            ratings.append(float(np.mean(values)))
            judged_wins += int(row["judge"]["judgment"].get("winner") == label)
        summary.append({
            "method": method,
            "n": len(exact),
            "exact_correct": int(sum(exact)),
            "exact_rate": float(np.mean(exact)),
            "exact_rate_bootstrap_95ci": mean_ci(exact),
            "evidence_sessions_hit": int(sum(item["evidence_session_hits"] for item in retrieval)),
            "available_evidence_sessions": int(sum(item["available_evidence_sessions"] for item in retrieval)),
            "mean_evidence_session_recall": float(np.mean([item["evidence_session_recall"] for item in retrieval])),
            "mean_context_tokens_o200k": float(np.mean([item["selected_context_tokens_o200k"] for item in retrieval])),
            "mean_turns": float(np.mean([item.get("selected_turn_count", len(item.get("selected_turn_ids", []))) for item in retrieval])),
            "mean_generation_input_tokens": float(np.mean([item["input_tokens"] for item in answers])),
            "mean_generation_output_tokens": float(np.mean([item["output_tokens"] for item in answers])),
            "mean_generation_latency_s": float(np.mean([item["latency_s"] for item in answers])),
            "mean_blind_quality_rating_1_to_5": float(np.mean(ratings)),
            "blind_judge_winner_count": int(judged_wins),
        })

    paired = []
    references = [
        "recent_history_native", "recent_history_budget_matched",
        "graphmemory_v1_native", "graphmemory_v1_budget_matched",
        "bm25", "hybrid_rrf_mmr_session",
    ]
    for candidate in ["current_hybrid_v3_exact", "hybrid_llm_listwise"]:
        for reference in references:
            diffs = [int(results[c]["exact_answer_correctness"][candidate]) - int(results[c]["exact_answer_correctness"][reference]) for c in results]
            ci = mean_ci(diffs, seed=117)
            paired.append({
                "candidate": candidate,
                "reference": reference,
                "n_pairs": len(diffs),
                "wins": sum(value > 0 for value in diffs),
                "ties": sum(value == 0 for value in diffs),
                "losses": sum(value < 0 for value in diffs),
                "mean_accuracy_difference": float(np.mean(diffs)),
                "paired_bootstrap_95ci": ci,
            })

    winner_counts: Counter[str] = Counter()
    judge_ties = 0
    for row in results.values():
        winner = row["judge"]["judgment"].get("winner", "tie")
        if winner == "tie" or winner not in row["judge"]["blinding"]:
            judge_ties += 1
        else:
            winner_counts[row["judge"]["blinding"][winner]] += 1

    embedding_tokens = []
    listwise_ranker_tokens = []
    for case_id, row in results.items():
        if "current_hybrid_v3_metrics" in row:
            embedding_tokens.append(int(row["current_hybrid_v3_metrics"].get("embedding_tokens", 0)))
        src = source_rows.get(case_id, {})
        ranker = src.get("ranker_usage") or src.get("ranker_calls", {}).get("llm_listwise") or {}
        if ranker:
            listwise_ranker_tokens.append(int(ranker.get("input_tokens", 0)) + int(ranker.get("output_tokens", 0)))

    result = {
        "description": "Matched 40-case development comparison of Recent History, original GraphMemory v1, current Hybrid v3, BM25, RRF/MMR and GPT-6 listwise evidence selection. First 24 cases reuse completed controls; the next 16 add the same controls to two compatible, pre-existing validation slices.",
        "protocol": {
            "cases": "40 unique cases from the already inspected 200-case B2 development manifest; zero final-holdout cases",
            "generation_model": "gpt-4o-mini-2024-07-18, temperature 0, max 220 output tokens",
            "candidate_models": "compatible prior methods reused only when model, prompt, tokenizer and 1,500-token cap match; new control and current-Hybrid arms use the same generator",
            "budget": "native historical policies retained as-is; all budget-matched arms use a 1,500-token o200k cap",
            "scoring": "preserved B2 exact/whole-token lexical scorer stored per answer; blind GPT-6 five-dimension ratings are secondary and same-family ranker/judge overlap applies",
            "retrieval_scope": "B2 isolates conversational memory evidence; ordinary production retains safety-cleared default RAG retrieval and separately gates example injection",
        },
        "n_cases": len(results),
        "case_ids": list(results),
        "summary": summary,
        "paired_vs_bm25": paired,
        "blind_judge_winner_counts": dict(winner_counts),
        "blind_judge_tie_count": judge_ties,
        "experimental_overhead": {
            "mean_embedding_input_tokens_per_case_from_compatible_runs": float(np.mean(embedding_tokens)) if embedding_tokens else None,
            "mean_listwise_ranker_input_plus_output_tokens_per_case_when_called": float(np.mean(listwise_ranker_tokens)) if listwise_ranker_tokens else None,
            "note": "Generation input/output tokens and latency are reported per method. Retrieval/ranker overhead comes from compatible source experiments and is not additive across shared cached candidate computations. Judge usage is evaluation overhead, not product-path overhead.",
        },
        "limitations": [
            "The 40-case result is still development evidence; exact-answer correctness is a lexical proxy and misses valid paraphrases.",
            "The listwise ranker and GPT-6 blind evaluator share a model family, so its quality ratings may favor listwise selection.",
            "Native Recent History and GraphMemory contexts can exceed 1,500 tokens by design; budget-matched variants provide the fair fixed-budget comparison.",
            "Current Hybrid retrieval re-embeds turn text at query time in this experiment; its recorded embedding input is an upper bound for an indexed/cached implementation, not an optimized production latency measurement.",
        ],
    }
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8")
    print(json.dumps({"output": OUT.as_posix(), "n_cases": len(results), "summary": summary,
                      "paired_vs_bm25": paired, "blind_judge_winner_counts": dict(winner_counts),
                      "blind_judge_ties": judge_ties}, indent=2))


if __name__ == "__main__":
    main()
