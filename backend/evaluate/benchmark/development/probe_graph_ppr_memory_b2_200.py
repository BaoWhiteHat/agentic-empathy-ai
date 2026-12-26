"""Offline, development-only graph expansion probe on the matched B2 journal.

The candidate creates an in-memory turn/session/concept graph, seeds it with
BM25 and current-hybrid turn candidates plus query concepts, and runs a fixed
Personalized PageRank pass. Complete original turn text remains the retrieved
evidence; no extracted fact replaces a turn. No model call is made here.
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "backend/evaluate/benchmark/development"))
import dev_v3_memory_control_comparison as controls  # noqa: E402
from agent.context_v3 import tokens  # noqa: E402

PHASE5 = ROOT / "backend/evaluate/benchmark/results/phase5_refinement"
BASE = PHASE5 / "v3_memory_controls_b2_200_full_development.json"
OUT = PHASE5 / "v3_memory_graph_ppr_candidate_selection_b2_200.json"
TOKEN_BUDGET = 1500
MAX_TURNS = 10
PPR_DAMPING = 0.20
PPR_STEPS = 12


def graph_ppr(question: str, turns: list[dict], bm25_ids: list[str], hybrid_ids: list[str]) -> tuple[list[str], dict]:
    if not turns:
        return [], {"graph_nodes": 0, "graph_edges": 0, "query_concept_count": 0}
    ids = [str(turn["record_id"]) for turn in turns]
    index = {turn_id: i for i, turn_id in enumerate(ids)}
    doc_terms = [set(tokens((turn.get("user_input") or "") + " " + (turn.get("assistant_response") or ""))) for turn in turns]
    df = Counter(term for doc in doc_terms for term in doc)
    max_df = max(5, math.ceil(0.08 * len(turns)))
    # Retain corpus-specific concepts while excluding common conversational hubs.
    concepts = {term for term, count in df.items() if 2 <= count <= max_df and len(term) >= 3}
    term_to_turns: dict[str, list[int]] = defaultdict(list)
    for i, doc in enumerate(doc_terms):
        for term in doc & concepts:
            term_to_turns[term].append(i)

    adjacency: dict[tuple[str, str], dict[tuple[str, str], float]] = defaultdict(dict)

    def link(left: tuple[str, str], right: tuple[str, str], weight: float) -> None:
        if left == right or weight <= 0:
            return
        adjacency[left][right] = adjacency[left].get(right, 0.0) + weight
        adjacency[right][left] = adjacency[right].get(left, 0.0) + weight

    session_turns: dict[str, list[int]] = defaultdict(list)
    for i, turn in enumerate(turns):
        session_turns[str(turn.get("session_id", ""))].append(i)
        turn_node = ("turn", ids[i])
        for term in doc_terms[i] & concepts:
            # Inverse document frequency downweights concepts shared widely.
            link(turn_node, ("concept", term), 1.0 / math.sqrt(df[term]))
    for session_id, members in session_turns.items():
        session_node = ("session", session_id)
        ordered = sorted(members, key=lambda i: (float(turns[i].get("timestamp", 0)), ids[i]))
        for i in ordered:
            link(("turn", ids[i]), session_node, 1.0 / math.sqrt(len(ordered)))
        for left, right in zip(ordered, ordered[1:]):
            link(("turn", ids[left]), ("turn", ids[right]), 0.35)

    nodes = set(adjacency)
    for neighbors in adjacency.values():
        nodes.update(neighbors)
    query_concepts = set(tokens(question)) & concepts
    seeds: dict[tuple[str, str], float] = defaultdict(float)
    if query_concepts:
        for term in query_concepts:
            seeds[("concept", term)] += 0.35 / len(query_concepts)

    def add_candidate_seeds(candidate_ids: list[str], mass: float) -> None:
        valid = [record_id for record_id in candidate_ids if record_id in index][:5]
        if valid:
            for rank, record_id in enumerate(valid):
                seeds[("turn", record_id)] += mass * (1.0 / (rank + 1))

    add_candidate_seeds(bm25_ids, 0.325)
    add_candidate_seeds(hybrid_ids, 0.325)
    if not seeds:
        # History-only newest turns are a deterministic cold-start seed.
        newest = sorted(range(len(turns)), key=lambda i: float(turns[i].get("timestamp", 0)), reverse=True)[:5]
        for i in newest:
            seeds[("turn", ids[i])] += 1.0
    total_seed = sum(seeds.values()) or 1.0
    scores = {node: seeds.get(node, 0.0) / total_seed for node in nodes}
    for _ in range(PPR_STEPS):
        nxt = {node: (1.0 - PPR_DAMPING) * seeds.get(node, 0.0) / total_seed for node in nodes}
        for node, score in scores.items():
            neighbors = adjacency.get(node, {})
            norm = sum(neighbors.values())
            if norm:
                for neighbor, weight in neighbors.items():
                    nxt[neighbor] += PPR_DAMPING * score * weight / norm
        scores = nxt

    turn_scores = {record_id: float(scores.get(("turn", record_id), 0.0)) for record_id in ids}
    ranked = sorted(range(len(turns)), key=lambda i: (-turn_scores[ids[i]], -float(turns[i].get("timestamp", 0)), ids[i]))
    chosen: list[int] = []
    turn_by_id = {str(turn["record_id"]): turn for turn in turns}
    for i in ranked:
        if turn_scores[ids[i]] <= 1e-12:
            continue
        candidate = [*chosen, i]
        candidate_ids = [ids[j] for j in candidate]
        if len(controls.ENC.encode(controls.render_context(candidate_ids, turn_by_id))) <= TOKEN_BUDGET:
            chosen.append(i)
        if len(chosen) >= MAX_TURNS:
            break
    selected_ids = sorted((ids[i] for i in chosen), key=lambda record_id: (float(turn_by_id[record_id]["timestamp"]), record_id))
    selected_sessions = sorted({str(turn_by_id[record_id]["session_id"]) for record_id in selected_ids})
    graph_hits = sum(1 for i in chosen if turn_scores[ids[i]] > 0)
    return selected_ids, {
        "candidate": "in-memory turn/session/concept graph with 12-step PPR; seeds combine query concepts, top-5 BM25 turns and top-5 current Hybrid turns",
        "graph_nodes": len(nodes),
        "graph_edges": sum(len(v) for v in adjacency.values()) // 2,
        "query_concept_count": len(query_concepts),
        "selected_scored_turn_count": graph_hits,
        "ppr_damping": PPR_DAMPING,
        "ppr_steps": PPR_STEPS,
        "token_budget_o200k": TOKEN_BUDGET,
        "selected_context_tokens_o200k": len(controls.ENC.encode(controls.render_context(selected_ids, turn_by_id))),
        "selected_turn_ids": selected_ids,
        "selected_session_ids": selected_sessions,
    }


def main() -> None:
    base = json.loads(BASE.read_text(encoding="utf8"))
    if len(base["results"]) != 200 or base["protocol"].get("final_holdout_accessed") is not False:
        raise ValueError("Graph probe requires the complete development journal and an untouched final partition")
    results = []
    for row in base["results"]:
        case_id = str(row["case_id"])
        if case_id not in controls.BY_ID:
            raise ValueError(f"Case outside frozen development manifest: {case_id}")
        case = controls.BY_ID[case_id]
        history = controls.prepare_history(case)
        turns = history["turns"]
        turn_by_id = {str(turn["record_id"]): turn for turn in turns}
        bm25 = row["retrieval"]["bm25"].get("selected_turn_ids", [])
        hybrid = row["retrieval"]["current_hybrid_v3_exact"].get("selected_turn_ids", [])
        selected, metrics = graph_ppr(row["question"], turns, bm25, hybrid)
        selected_sessions = {str(turn_by_id[record_id]["session_id"]) for record_id in selected}
        evidence = set(history["eligible_evidence_session_ids"])
        context = controls.render_context(selected, turn_by_id)
        results.append({
            "case_id": case_id,
            "question_type": row.get("question_type"),
            "retrieval": {
                "graph_ppr": {
                    **metrics,
                    "evidence_session_hits": len(selected_sessions & evidence),
                    "available_evidence_sessions": len(evidence),
                    "evidence_session_recall": len(selected_sessions & evidence) / max(1, len(evidence)),
                    "selected_turn_count": len(selected),
                },
            },
            "context": context,
        })
        print(case_id, metrics["query_concept_count"], len(selected), len(selected_sessions & evidence), flush=True)
    output = {
        "description": "Retrieval-only, no-generation graph PPR candidate on the same 200 LongMemEval development cases used by the matched memory control run.",
        "base_artifact": str(BASE.relative_to(ROOT)),
        "protocol": {
            "development_manifest_sha256": base["protocol"]["development_manifest_sha256"],
            "n_cases": 200,
            "final_holdout_accessed": False,
            "generator": "none; retrieval-only screen",
            "context_budget_o200k": TOKEN_BUDGET,
            "indexing": "per-case graph from original complete dated turn text; turn-session and temporal adjacency edges; inverse-frequency shared concept nodes",
            "query_seed": "matched query concept nodes plus saved top-five BM25 and current Hybrid candidates; no answer/gold text used for selection",
            "graph_parameters_frozen": {"damping": PPR_DAMPING, "steps": PPR_STEPS, "max_turns": MAX_TURNS},
        },
        "results": results,
    }
    OUT.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf8")
    print(json.dumps({"output": str(OUT), "n_cases": len(results)}, indent=2))


if __name__ == "__main__":
    main()
