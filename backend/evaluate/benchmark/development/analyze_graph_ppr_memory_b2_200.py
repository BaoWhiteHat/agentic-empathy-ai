"""Matched retrieval-coverage analysis for the graph PPR development probe."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
PHASE5 = ROOT / "backend/evaluate/benchmark/results/phase5_refinement"
BASE = PHASE5 / "v3_memory_controls_b2_200_full_development.json"
GRAPH = PHASE5 / "v3_memory_graph_ppr_candidate_selection_b2_200.json"
OUT = PHASE5 / "v3_memory_graph_ppr_b2_200_analysis.json"
METHODS = ["recent_history_native", "recent_history_budget_matched", "graphmemory_v1_native", "graphmemory_v1_budget_matched", "current_hybrid_v3_exact", "bm25", "hybrid_rrf_mmr_session", "hybrid_llm_listwise"]


def main() -> None:
    base = json.loads(BASE.read_text(encoding="utf8"))
    graph = json.loads(GRAPH.read_text(encoding="utf8"))
    b = {row["case_id"]: row for row in base["results"]}
    g = {row["case_id"]: row for row in graph["results"]}
    if len(b) != 200 or set(b) != set(g):
        raise ValueError(f"Graph/base case mismatch: base={len(b)} graph={len(g)}")
    if base["protocol"]["development_manifest_sha256"] != graph["protocol"]["development_manifest_sha256"]:
        raise ValueError("Development manifest hash mismatch")
    all_methods = [*METHODS, "graph_ppr"]
    summary = []
    per_case = []
    for method in all_methods:
        hits, available, recalls, context, turns = [], [], [], [], []
        for case_id in b:
            ret = g[case_id]["retrieval"]["graph_ppr"] if method == "graph_ppr" else b[case_id]["retrieval"][method]
            h = int(ret["evidence_session_hits"])
            a = int(ret["available_evidence_sessions"])
            r = float(ret["evidence_session_recall"])
            c = int(ret["selected_context_tokens_o200k"])
            t = int(ret.get("selected_turn_count", len(ret.get("selected_turn_ids", []))))
            hits.append(h); available.append(a); recalls.append(r); context.append(c); turns.append(t)
            per_case.append({"case_id": case_id, "question_type": b[case_id].get("question_type"), "method": method,
                             "hits": h, "available": a, "recall": r, "context_tokens": c, "selected_turns": t})
        summary.append({"method": method, "n": len(hits), "evidence_sessions_hit": sum(hits),
                        "available_evidence_sessions": sum(available), "micro_recall": sum(hits)/sum(available) if sum(available) else None,
                        "mean_case_recall": float(np.mean(recalls)), "mean_context_tokens_o200k": float(np.mean(context)),
                        "mean_selected_turns": float(np.mean(turns))})
    comparisons = []
    for reference in ["bm25", "current_hybrid_v3_exact", "hybrid_rrf_mmr_session", "hybrid_llm_listwise", "graphmemory_v1_native", "recent_history_native"]:
        wins = ties = losses = 0
        differences = []
        for case_id in b:
            a = int(g[case_id]["retrieval"]["graph_ppr"]["evidence_session_hits"])
            r = int(b[case_id]["retrieval"][reference]["evidence_session_hits"])
            differences.append(a-r)
            wins += a > r; ties += a == r; losses += a < r
        comparisons.append({"candidate": "graph_ppr", "reference": reference, "n_pairs": len(differences), "wins": wins,
                           "ties": ties, "losses": losses, "mean_evidence_session_hit_difference": float(np.mean(differences))})
    frame = pd.DataFrame(per_case)
    strata = frame.groupby(["question_type", "method"], dropna=False).agg(
        n=("case_id", "count"), evidence_sessions_hit=("hits", "sum"), available_evidence_sessions=("available", "sum"),
        mean_case_recall=("recall", "mean"), mean_context_tokens_o200k=("context_tokens", "mean")).reset_index()
    strata.to_csv(PHASE5 / "v3_memory_graph_ppr_b2_200_by_question_type.csv", index=False)
    frame.to_csv(PHASE5 / "v3_memory_graph_ppr_b2_200_per_case.csv", index=False)
    output = {"description": "Retrieval-only session-coverage screening of graph PPR versus the eight matched answer arms; no answer generation was done.",
              "n_cases": 200, "summary": summary, "paired_coverage_comparisons": comparisons,
              "question_type_results": strata.to_dict(orient="records"),
              "interpretation_limit": "Evidence-session recall is a coarse coverage proxy; higher coverage alone does not establish answer quality or utility.",
              "artifacts": {"per_case": str((PHASE5 / 'v3_memory_graph_ppr_b2_200_per_case.csv').relative_to(ROOT)),
                            "by_question_type": str((PHASE5 / 'v3_memory_graph_ppr_b2_200_by_question_type.csv').relative_to(ROOT))}}
    OUT.write_text(json.dumps(output, indent=2), encoding="utf8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
