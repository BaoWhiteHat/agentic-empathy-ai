"""Paired analysis for the frozen 200-case memory retrieval development run."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
PHASE5 = ROOT / "results/phase5_refinement"
ARTIFACT = PHASE5 / "v3_memory_controls_b2_200_full_development.json"
OUT = PHASE5 / "v3_memory_controls_b2_200_analysis.json"
PAIRED_CSV = PHASE5 / "v3_memory_controls_b2_200_paired.csv"
STRATA_CSV = PHASE5 / "v3_memory_controls_b2_200_by_question_type.csv"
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
REFERENCES = [
    "recent_history_native",
    "recent_history_budget_matched",
    "graphmemory_v1_native",
    "graphmemory_v1_budget_matched",
    "bm25",
    "hybrid_rrf_mmr_session",
]
TOKEN_PRICES = {"text-embedding-3-small": (0.02, 0), "gpt-6-luna": (0.10, 0.50)}


def bootstrap_ci(values: list[float], seed: int = 117, reps: int = 20000) -> list[float]:
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(x), size=(reps, len(x)))
    return [float(v) for v in np.quantile(x[draws].mean(axis=1), [0.025, 0.975])]


def mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def main() -> None:
    data = json.loads(ARTIFACT.read_text(encoding="utf8"))
    rows = data["results"]
    expected_ids = data["protocol"].get("development_manifest_sha256")
    if len(rows) != 200 or len({row["case_id"] for row in rows}) != 200:
        raise ValueError(f"Expected 200 unique development cases; found {len(rows)} rows")
    if not expected_ids or data["protocol"].get("final_holdout_accessed") is not False:
        raise ValueError("Missing development manifest hash or final holdout access assertion")
    for row in rows:
        if set(row["answers"]) != set(METHODS) or set(row["retrieval"]) != set(METHODS):
            raise ValueError(f"Incomplete arm set in {row['case_id']}")
        models = {row["answers"][m].get("model") for m in METHODS}
        if models != {"gpt-4o-mini-2024-07-18"}:
            raise ValueError(f"Generation model mismatch in {row['case_id']}: {models}")
        for method in METHODS:
            ret = row["retrieval"][method]
            if method.endswith("budget_matched") or method in {
                "current_hybrid_v3_exact", "bm25", "hybrid_rrf_mmr_session", "hybrid_llm_listwise"
            }:
                if int(ret["selected_context_tokens_o200k"]) > 1500:
                    raise ValueError(f"Budget cap exceeded: {row['case_id']}/{method}")
            if method not in row["exact_answer_correctness"]:
                raise ValueError(f"Missing correctness label for {row['case_id']}/{method}")

    summaries = []
    judge_wins: Counter[str] = Counter()
    judge_ties = 0
    for method in METHODS:
        correct = [int(row["exact_answer_correctness"][method]) for row in rows]
        retrieval = [row["retrieval"][method] for row in rows]
        answers = [row["answers"][method] for row in rows]
        ratings = []
        for row in rows:
            blinding = row.get("judge", {}).get("blinding", {})
            judgment = row.get("judge", {}).get("judgment", {})
            winner = judgment.get("winner", "tie")
            if winner == "tie" or winner not in blinding:
                judge_ties += int(method == METHODS[0])
            else:
                judge_wins[blinding[winner]] += int(blinding[winner] == method)
            method_to_label = {arm: label for label, arm in blinding.items()}
            label = method_to_label.get(method)
            values = judgment.get("ratings", {}).get(label, []) if label else []
            if values:
                ratings.append(float(np.mean(values)))
        hits = sum(int(item["evidence_session_hits"]) for item in retrieval)
        available = sum(int(item["available_evidence_sessions"]) for item in retrieval)
        ctx = [int(item["selected_context_tokens_o200k"]) for item in retrieval]
        summaries.append({
            "method": method,
            "n": len(correct),
            "exact_correct": int(sum(correct)),
            "exact_rate": float(np.mean(correct)),
            "exact_rate_bootstrap_95ci": bootstrap_ci(correct, seed=42),
            "evidence_sessions_hit": hits,
            "available_evidence_sessions": available,
            "micro_evidence_session_recall": hits / available if available else None,
            "mean_evidence_session_recall": mean([float(x["evidence_session_recall"]) for x in retrieval]),
            "mean_context_tokens_o200k": mean(ctx),
            "median_context_tokens_o200k": float(np.median(ctx)),
            "mean_selected_turns": mean([int(x.get("selected_turn_count", len(x.get("selected_turn_ids", [])))) for x in retrieval]),
            "mean_generation_input_tokens": mean([int(x["input_tokens"]) for x in answers]),
            "mean_generation_output_tokens": mean([int(x["output_tokens"]) for x in answers]),
            "mean_generation_total_tokens": mean([int(x["input_tokens"]) + int(x["output_tokens"]) for x in answers]),
            "mean_generation_latency_s": mean([float(x["latency_s"]) for x in answers]),
            "mean_blind_quality_rating_1_to_5": mean(ratings),
            "blind_judge_winner_count": int(judge_wins[method]),
        })

    paired = []
    for candidate in ["current_hybrid_v3_exact", "hybrid_llm_listwise"]:
        for reference in REFERENCES:
            deltas = [
                int(row["exact_answer_correctness"][candidate])
                - int(row["exact_answer_correctness"][reference])
                for row in rows
            ]
            paired.append({
                "candidate": candidate,
                "reference": reference,
                "n_pairs": len(deltas),
                "wins": sum(x > 0 for x in deltas),
                "ties": sum(x == 0 for x in deltas),
                "losses": sum(x < 0 for x in deltas),
                "mean_accuracy_difference": float(np.mean(deltas)),
                "paired_bootstrap_95ci": bootstrap_ci(deltas),
                "discordant_pairs": sum(value != 0 for value in deltas),
                "mcnemar_exact_p": float(binomtest(min(sum(value > 0 for value in deltas), sum(value < 0 for value in deltas)),
                                                    sum(value != 0 for value in deltas), 0.5).pvalue)
                if any(value != 0 for value in deltas) else 1.0,
            })

    ordered_p = sorted((item["mcnemar_exact_p"], index) for index, item in enumerate(paired))
    adjusted = [1.0] * len(paired)
    running = 0.0
    total_tests = len(ordered_p)
    for rank, (p_value, index) in enumerate(ordered_p):
        running = max(running, min(1.0, (total_tests - rank) * p_value))
        adjusted[index] = running
    for item, p_holm in zip(paired, adjusted):
        item["mcnemar_exact_p_holm_12_comparisons"] = float(p_holm)

    paired_rows = []
    for row in rows:
        for candidate in ["current_hybrid_v3_exact", "hybrid_llm_listwise"]:
            for reference in REFERENCES:
                paired_rows.append({
                    "case_id": row["case_id"],
                    "question_type": row.get("question_type", "unknown"),
                    "candidate": candidate,
                    "reference": reference,
                    "candidate_correct": int(row["exact_answer_correctness"][candidate]),
                    "reference_correct": int(row["exact_answer_correctness"][reference]),
                    "difference": int(row["exact_answer_correctness"][candidate]) - int(row["exact_answer_correctness"][reference]),
                })
    pd.DataFrame(paired_rows).to_csv(PAIRED_CSV, index=False)

    strata = []
    by_type: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_type[str(row.get("question_type", "unknown"))].append(row)
    for question_type, subset in sorted(by_type.items()):
        for method in METHODS:
            exact = [int(row["exact_answer_correctness"][method]) for row in subset]
            hits = sum(int(row["retrieval"][method]["evidence_session_hits"]) for row in subset)
            available = sum(int(row["retrieval"][method]["available_evidence_sessions"]) for row in subset)
            strata.append({
                "question_type": question_type,
                "method": method,
                "n": len(subset),
                "exact_correct": sum(exact),
                "exact_rate": float(np.mean(exact)),
                "evidence_session_recall": hits / available if available else None,
            })
    pd.DataFrame(strata).to_csv(STRATA_CSV, index=False)

    # The first 40 answer sets were reused from compatible experiments. Report
    # online retrieval/ranker overhead only on the 160 cases actually run here.
    fresh = [row for row in rows if row.get("embedding_usage")]
    emb_tokens = [int(row["embedding_usage"].get("input_tokens", 0)) for row in fresh]
    emb_latency = [float(row["embedding_usage"].get("latency_s", 0)) for row in fresh]
    ranker_rows = [row for row in fresh if row.get("ranker_usage")]
    ranker_input = [int(row["ranker_usage"].get("input_tokens", 0)) for row in ranker_rows]
    ranker_output = [int(row["ranker_usage"].get("output_tokens", 0)) for row in ranker_rows]
    ranker_latency = [float(row["ranker_usage"].get("latency_s", 0)) for row in ranker_rows]
    fresh_answers = [answer for row in fresh for answer in row["answers"].values()]
    generation_input = [int(answer.get("input_tokens", 0)) for answer in fresh_answers]
    generation_output = [int(answer.get("output_tokens", 0)) for answer in fresh_answers]
    generation_latency = [float(answer.get("latency_s", 0)) for answer in fresh_answers]
    judge_rows = [row for row in fresh if row.get("judge_usage")]
    judge_input = [int(row["judge_usage"].get("input_tokens", 0)) for row in judge_rows]
    judge_output = [int(row["judge_usage"].get("output_tokens", 0)) for row in judge_rows]
    judge_latency = [float(row["judge_usage"].get("latency_s", 0)) for row in judge_rows]
    selection = defaultdict(list)
    for row in fresh:
        for method, value in (row.get("selection_latency_s") or {}).items():
            selection[method].append(float(value))
    overhead = {
        "fresh_cases_with_metered_retrieval": len(fresh),
        "embedding": {
            "model": "text-embedding-3-small",
            "input_tokens_total": sum(emb_tokens),
            "input_tokens_mean_per_fresh_case": mean(emb_tokens),
            "mean_latency_s": mean(emb_latency),
            "estimated_cost_usd_at_2026_12_14_public_rate": sum(emb_tokens) * 0.02 / 1_000_000,
        },
        "listwise_ranker": {
            "model": "gpt-6-luna",
            "calls": len(ranker_rows),
            "input_tokens_total": sum(ranker_input),
            "output_tokens_total": sum(ranker_output),
            "mean_input_plus_output_tokens_per_call": mean([a + b for a, b in zip(ranker_input, ranker_output)]),
            "mean_latency_s": mean(ranker_latency),
            "estimated_cost_usd_at_2026_12_14_public_rate": sum(ranker_input) * 0.10 / 1_000_000 + sum(ranker_output) * 0.50 / 1_000_000,
        },
        "generation": {
            "model": "gpt-4o-mini-2024-07-18",
            "calls": len(fresh_answers),
            "input_tokens_total": sum(generation_input),
            "output_tokens_total": sum(generation_output),
            "mean_latency_s_per_answer": mean(generation_latency),
            "estimated_cost_usd_at_2026_12_14_public_rate": sum(generation_input) * 0.15 / 1_000_000 + sum(generation_output) * 0.60 / 1_000_000,
        },
        "blind_judge": {
            "model": "gpt-6-luna",
            "calls": len(judge_rows),
            "input_tokens_total": sum(judge_input),
            "output_tokens_total": sum(judge_output),
            "mean_latency_s": mean(judge_latency),
            "estimated_cost_usd_at_2026_12_14_public_rate": sum(judge_input) * 0.10 / 1_000_000 + sum(judge_output) * 0.50 / 1_000_000,
        },
        "selection_latency": {k: {"n": len(v), "mean_s": mean(v), "median_s": float(np.median(v))} for k, v in selection.items()},
        "note": "The first 40 cases reuse completed compatible answers and do not have complete per-case retrieval telemetry in this journal; their original API use is preserved in source artifacts and is excluded from this fresh-160 subtotal. This subtotal includes new embedding, generation, blind-judge, and listwise-ranker usage for the 160 fresh cases.",
    }
    total_api = overhead["embedding"]["estimated_cost_usd_at_2026_12_14_public_rate"] + overhead["listwise_ranker"]["estimated_cost_usd_at_2026_12_14_public_rate"]
    overhead["metered_retrieval_and_ranker_cost_usd"] = total_api
    overhead["fresh_160_total_measured_api_cost_usd"] = total_api + overhead["generation"]["estimated_cost_usd_at_2026_12_14_public_rate"] + overhead["blind_judge"]["estimated_cost_usd_at_2026_12_14_public_rate"]

    output = {
        "description": "Matched 200-case development comparison of Recent History, original GraphMemory v1, current Hybrid v3, standalone BM25, RRF/MMR/session selection, and GPT-6 listwise evidence selection.",
        "protocol": data["protocol"],
        "n_cases": len(rows),
        "summary": summaries,
        "paired_exact_answer_comparisons": paired,
        "blind_judge_tie_count": judge_ties,
        "metered_overhead_on_160_fresh_cases": overhead,
        "question_type_results": strata,
        "case_ids": [row["case_id"] for row in rows],
        "limitations": [
            "These are development/regression cases drawn from the previously inspected 200-case sample; they are not an independent final evaluation.",
            "Exact/whole-token correctness is a lexical proxy and may mark valid paraphrases incorrect.",
            "Listwise ranker and blind evaluator use the same GPT-6 model family, which may favor the ranked arm.",
            "The native controls preserve their historical uncapped context policy; budget-matched arms cap complete turns at 1,500 o200k tokens.",
            "Dense retrieval embeds full user-plus-assistant turn text at query time for this research comparison. This is not identical to the production write path and is not a latency-optimized persistent index.",
            "Per-case retrieval overhead is complete for the 160 fresh cases only; the first 40 arms are reused from compatible saved experiments.",
            "The 160-case API cost subtotal includes generation and blind-judge calls as well as retrieval/ranking. The 40 reused cases are not re-counted here.",
        ],
        "artifacts": {
            "raw": str(ARTIFACT.relative_to(ROOT)),
            "paired_case_rows": str(PAIRED_CSV.relative_to(ROOT)),
            "question_type_strata": str(STRATA_CSV.relative_to(ROOT)),
        },
    }
    OUT.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf8")
    print(json.dumps({"output": str(OUT), "paired": paired, "overhead": overhead, "summary": summaries}, indent=2))


if __name__ == "__main__":
    main()
