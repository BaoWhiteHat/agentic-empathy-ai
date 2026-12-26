"""Paired answer-quality analysis for the graph PPR follow-up."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[4]
PHASE5 = ROOT / "backend/evaluate/benchmark/results/phase5_refinement"
BASE = PHASE5 / "v3_memory_controls_b2_200_full_development.json"
GRAPH = PHASE5 / "v3_memory_graph_ppr_answers_b2_200_development.json"
OUT = PHASE5 / "v3_memory_graph_ppr_b2_200_answer_analysis.json"
REFERENCES = ["bm25", "current_hybrid_v3_exact", "hybrid_rrf_mmr_session", "hybrid_llm_listwise"]


def ci(values: list[float], seed: int = 2718, reps: int = 20000) -> list[float]:
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(x), size=(reps, len(x)))
    return [float(v) for v in np.quantile(x[draws].mean(axis=1), [0.025, 0.975])]


def main() -> None:
    base = json.loads(BASE.read_text(encoding="utf8"))
    graph = json.loads(GRAPH.read_text(encoding="utf8"))
    base_rows = {row["case_id"]: row for row in base["results"]}
    graph_rows = {row["case_id"]: row for row in graph["results"]}
    if len(base_rows) != 200 or set(base_rows) != set(graph_rows):
        raise ValueError("Graph answer journal does not match the 200-case control journal")
    if graph["protocol"].get("final_holdout_accessed") is not False:
        raise ValueError("Graph answer journal does not assert sealed final data")

    summary = []
    all_methods = ["graph_ppr", "bm25", "current_hybrid_v3_exact", "hybrid_rrf_mmr_session", "hybrid_llm_listwise"]
    judge_wins: Counter[str] = Counter()
    judge_ties = 0
    case_rows = []
    for method in all_methods:
        correct = []
        judge_ratings = []
        input_tokens, output_tokens, latency, ctx_tokens = [], [], [], []
        for case_id in base_rows:
            b = base_rows[case_id]
            g = graph_rows[case_id]
            if method == "graph_ppr":
                row = g
                answer = str(g["answer"]["text"])
                is_correct = int(bool(g["exact_answer_correctness"]))
                context_count = int(g["retrieval"]["selected_context_tokens_o200k"])
                source = g.get("judge") or {}
            else:
                row = b["answers"][method]
                answer = str(row["text"])
                is_correct = int(bool(b["exact_answer_correctness"][method]))
                context_count = int(b["retrieval"][method]["selected_context_tokens_o200k"])
                source = g.get("judge") or {}
            correct.append(is_correct)
            if method == "graph_ppr":
                input_tokens.append(int(g["answer"].get("input_tokens", 0)))
                output_tokens.append(int(g["answer"].get("output_tokens", 0)))
                latency.append(float(g["answer"].get("latency_s", 0)))
            else:
                input_tokens.append(int(row.get("input_tokens", 0)))
                output_tokens.append(int(row.get("output_tokens", 0)))
                latency.append(float(row.get("latency_s", 0)))
            ctx_tokens.append(context_count)
            if source:
                blinding = source.get("blinding", {})
                judgment = source.get("judgment", {})
                label = source.get("method_to_label", {}).get(method)
                ratings = judgment.get("ratings", {}).get(label, []) if label else []
                if method == "graph_ppr":
                    winner = judgment.get("winner", "tie")
                    if winner == "tie" or winner not in blinding:
                        judge_ties += 1
                    else:
                        judge_wins[blinding[winner]] += 1
                if ratings:
                    judge_ratings.extend(float(v) for v in ratings)
            case_rows.append({"case_id": case_id, "question_type": b.get("question_type"),
                              "method": method, "exact_correct": is_correct,
                              "context_tokens_o200k": context_count})
        summary.append({"method": method, "n": len(correct), "exact_correct": sum(correct),
                        "exact_rate": float(np.mean(correct)), "exact_rate_bootstrap_95ci": ci(correct, seed=42),
                        "mean_context_tokens_o200k": float(np.mean(ctx_tokens)),
                        "mean_generation_input_tokens": float(np.mean(input_tokens)),
                        "mean_generation_output_tokens": float(np.mean(output_tokens)),
                        "mean_generation_latency_s": float(np.mean(latency)),
                        "mean_blind_judge_rating_component_1_to_5": float(np.mean(judge_ratings)) if judge_ratings else None,
                        "blind_judge_winner_count": int(judge_wins[method])})

    paired = []
    for reference in REFERENCES:
        diffs = [int(graph_rows[c]["exact_answer_correctness"]) - int(base_rows[c]["exact_answer_correctness"][reference]) for c in base_rows]
        wins, losses = sum(x > 0 for x in diffs), sum(x < 0 for x in diffs)
        paired.append({"candidate": "graph_ppr", "reference": reference, "n_pairs": len(diffs),
                       "wins": wins, "ties": sum(x == 0 for x in diffs), "losses": losses,
                       "mean_accuracy_difference": float(np.mean(diffs)), "paired_bootstrap_95ci": ci(diffs),
                       "discordant_pairs": wins + losses,
                       "mcnemar_exact_p": float(binomtest(min(wins, losses), wins + losses, 0.5).pvalue) if wins + losses else 1.0})
    ordered = sorted((row["mcnemar_exact_p"], i) for i, row in enumerate(paired))
    adjusted = [1.0] * len(paired); running = 0.0
    for rank, (p_value, index) in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - rank) * p_value))
        adjusted[index] = running
    for row, p_holm in zip(paired, adjusted):
        row["mcnemar_exact_p_holm_4_comparisons"] = p_holm

    frame = pd.DataFrame(case_rows)
    strata = frame.pivot_table(index="question_type", columns="method", values="exact_correct", aggfunc=["sum", "count", "mean"]).reset_index()
    strata.columns = ["_".join(str(x) for x in col if x) if isinstance(col, tuple) else str(col) for col in strata.columns]
    strata.to_csv(PHASE5 / "v3_memory_graph_ppr_b2_200_answer_by_question_type.csv", index=False)
    frame.to_csv(PHASE5 / "v3_memory_graph_ppr_b2_200_answer_per_case.csv", index=False)

    output = {
        "description": "Matched generation and blinded-score follow-up of graph PPR against previously generated BM25, current Hybrid, and GPT-6 listwise answers on the same 200 development cases.",
        "n_cases": 200,
        "summary": summary,
        "paired_exact_answer_comparisons": paired,
        "blind_judge_tie_count": judge_ties,
        "question_type_results": strata.to_dict(orient="records"),
        "limitations": [
            "Development evidence only; the 150-case final partition was not used.",
            "Exact-answer scoring is a lexical proxy and can reject valid paraphrases.",
            "The GPT-6 judge is also the listwise ranker family, so ratings and winner counts can favor that arm.",
            "The graph PPR arm adds no separate embedding or model call; graph construction and PPR latency were not captured in the generation journal and must be measured separately before operational comparison.",
        ],
        "artifacts": {"case_level": str((PHASE5 / "v3_memory_graph_ppr_b2_200_answer_per_case.csv").relative_to(ROOT)),
                      "by_question_type": str((PHASE5 / "v3_memory_graph_ppr_b2_200_answer_by_question_type.csv").relative_to(ROOT))},
    }
    OUT.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf8")
    print(json.dumps({"summary": summary, "paired": paired, "judge_ties": judge_ties}, indent=2))


if __name__ == "__main__":
    main()
