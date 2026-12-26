"""Matched Memory shortlist experiment on allowlisted B2 development cases."""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import statistics
import time
from pathlib import Path

from agent.adaptive_memory_v3 import AdaptiveMemorySelectorV3
from agent.listwise_memory_v3b import truncate_for_embedding
from soulmate_runtime.config import GRAPH_POLICY
from soulmate_runtime.harnesses.memory import LexicalShortlistListwiseV4
from soulmate_runtime.runtime import Runtime, _estimated_cost, make_gateway, usage_scope
from soulmate_runtime.safety import LunaSafety

from .common import (BACKEND, BENCH, ROOT, append, clean, knowledge, local_memory,
                     owner_prefix, rows, save, setup_env, sha, system)
from .score import contrast

SPLIT = BENCH / "results/independent_final/b2_longmemeval_s_split_manifest.json"
SOURCE = BACKEND / "data/LongMemEval/longmemeval_s_cleaned.json"
PRIOR_DEV = BENCH / "results/phase5_refinement/v3_memory_controls_b2_additional150_20261215/case_results.jsonl"
OUTDIR = BENCH / "results/phase4_harness/memory_shortlist"
SHORTLIST_SIZE = 80
N_CASES = 64
ARMS = ("hybrid", "full_listwise", "lexical80_listwise")


def select_cases(n: int = N_CASES):
    """Choose only prior-completed additional-development IDs, stratified by type."""
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    if split.get("status") != "frozen_ids_only_do_not_load_final_questions_or_answers_until_architecture_freeze":
        raise ValueError("Unexpected frozen split status")
    allowed = set(map(str, split["development_case_ids"]["additional_150"]))
    final = set(map(str, split["independent_final_holdout"]["case_ids"]))
    if len(allowed) != 150 or allowed & final or sha(SOURCE) != split["source_sha256"]:
        raise ValueError("Development allowlist/source integrity check failed")

    previous = rows(PRIOR_DEV)
    if len(previous) != 135 or any(str(r["case_id"]) not in allowed | final for r in previous):
        raise ValueError("Expected prior completed development records")
    if any(str(r["case_id"]) in final for r in previous):
        raise ValueError("Prior development result unexpectedly includes a final ID")

    groups: dict[str, list[dict]] = {}
    for record in previous:
        groups.setdefault(str(record.get("question_type", "unknown")), []).append(record)
    for group in groups.values():
        group.sort(key=lambda r: hashlib.sha256(
            ("phase4-memory-shortlist-v1|" + str(r["case_id"])).encode()).hexdigest())

    # Deterministic proportional allocation with one case per type before
    # filling remaining slots. No answer or system score participates.
    chosen = []
    for key in sorted(groups):
        if len(chosen) < n and groups[key]:
            chosen.append(groups[key][0])
    remaining = [r for key in sorted(groups) for r in groups[key][1:]]
    remaining.sort(key=lambda r: hashlib.sha256(
        ("phase4-memory-shortlist-fill|" + str(r["case_id"])).encode()).hexdigest())
    chosen.extend(remaining[:n-len(chosen)])
    chosen = chosen[:n]
    ids = [str(r["case_id"]) for r in chosen]
    if len(set(ids)) != n or set(ids) & final or not set(ids) <= allowed:
        raise ValueError("Invalid Phase 4 case sample")

    # The streaming loader decodes only these explicitly allowlisted records.
    from longmemeval_selected_case_loader import load_selected_cases
    import sys
    dev = str(BENCH / "development")
    if dev not in sys.path:
        sys.path.insert(0, dev)
    return ids, load_selected_cases(SOURCE, ids), {r["case_id"]: r for r in chosen}


def seed_history(memory, uid: str, turns: list[dict], gateway):
    import tiktoken

    encoding = tiktoken.encoding_for_model(GRAPH_POLICY.embedding_model)
    vectors = []
    for start in range(0, len(turns), 24):
        batch = turns[start:start + 24]
        reply = gateway.embeddings.create(model=GRAPH_POLICY.embedding_model,
            input=[truncate_for_embedding(t["user_input"] or " ", encoding) for t in batch])
        vectors.extend(item.embedding for item in sorted(reply.data, key=lambda item: item.index))
    if len(vectors) != len(turns):
        raise ValueError("Incomplete history embedding response")
    payload = [{"record_id": t["record_id"], "input": t["user_input"],
                "response": t["assistant_response"], "time": t["timestamp"], "vector": v}
               for t, v in zip(turns, vectors)]
    with memory.driver.session() as session:
        session.run("MERGE (u:User {id:$uid}) SET u.remote_memory_ranking_consent=true", uid=uid).consume()
        return {r["graph_id"]: r["source_id"] for r in session.run("""MATCH (u:User {id:$uid})
            UNWIND $turns AS row
            CREATE (u)-[:HAS_TURN]->(t:Turn {user_input:row.input, ai_response:row.response,
                timestamp:row.time, embedding:row.vector, source_record_id:row.record_id,
                raw_stored:true, risk_level:'low', risk_type:'normal_support'})
            RETURN elementId(t) AS graph_id, row.record_id AS source_id""", uid=uid, turns=payload)}


def clear_rank_cache(memory, uid: str) -> None:
    with memory.driver.session() as session:
        session.run("""MATCH (:User {id:$uid})-[:HAS_TURN]->(t:Turn)
            REMOVE t.rank_embedding_v3, t.rank_embedding_sha256, t.rank_embedding_model""", uid=uid).consume()


def work(identity: str, case: dict, prior: dict, gateway, base, memory, prefix: str):
    from run_benchmark_b2_200_revised import prepare_history, score_answer

    history = prepare_history(case)
    turns = history["turns"]
    uid = prefix + identity
    result = {"case_id": identity, "question_type": prior.get("question_type", "unknown"),
              "available_turn_count": len(turns), "model_policy": {
                  "generation": GRAPH_POLICY.language_model,
                  "reasoning_effort": GRAPH_POLICY.reasoning_effort,
                  "embedding": GRAPH_POLICY.embedding_model}, "arms": {}}
    try:
        with usage_scope() as shared:
            safety = LunaSafety(gateway).classify(case["question"])
            graph_to_source = seed_history(memory, uid, turns, gateway) if not safety.restricted else {}
        result["shared_usage"] = shared
        result["safety_risk_type"] = safety.risk_type
        result["restricted"] = bool(safety.restricted)
        if safety.restricted:
            return result

        source_to_session = {t["record_id"]: str(t["session_id"]) for t in turns}
        evidence_sessions = set(map(str, history["eligible_evidence_session_ids"]))
        for arm in ARMS:
            clear_rank_cache(memory, uid)
            runtime = Runtime(system(base, memory), gateway)
            runtime.engine.audit_selection = True
            if arm == "hybrid":
                runtime.engine.memory_selector = None
            elif arm == "full_listwise":
                runtime.engine.memory_selector = AdaptiveMemorySelectorV3(gateway)
            else:
                runtime.engine.memory_selector = LexicalShortlistListwiseV4(
                    gateway, shortlist_size=SHORTLIST_SIZE)

            started = time.perf_counter()
            with usage_scope() as usage:
                # Gold answer and evidence IDs remain in the evaluator only.
                response, route, _ = asyncio.run(runtime.process_brain_agentic(
                    case["question"], uid, "neutral", save_ai_response=False,
                    persist_turn=False, precomputed_safety=safety,
                    question_date=case["question_date"], mode="full_pipeline"))
            op = route.get("operational_metrics", {})
            selected_graph_ids = list(op.get("selected_record_ids", []))
            selected_source_ids = [graph_to_source[x] for x in selected_graph_ids if x in graph_to_source]
            selected_sessions = {source_to_session[x] for x in selected_source_ids if x in source_to_session}
            normalized_gold, normalized_response, match_type, correct = score_answer(response, case["answer"])
            arms = result["arms"]
            arms[arm] = {
                "response": response,
                "correct": bool(correct),
                "answer_match": match_type,
                "session_recall": len(selected_sessions & evidence_sessions) / max(1, len(evidence_sessions)),
                "evidence_session_count": len(evidence_sessions),
                "selected_session_count": len(selected_sessions),
                "memory_tokens": int(op.get("selected_memory_tokens", 0) or 0),
                "candidate_turns": int(op.get("candidate_turns", 0) or 0),
                "ranking": op.get("memory_ranking", {}),
                "usage": usage,
                "estimated_cost_usd": _estimated_cost(usage),
                "elapsed_s": time.perf_counter() - started,
            }
            arms[arm]["normalized_gold_for_evaluation"] = normalized_gold
            arms[arm]["normalized_response_for_evaluation"] = normalized_response
        return result
    finally:
        clean(memory, uid, prefix)


def analyze(results: list[dict], ids: list[str]) -> dict:
    complete = [r for r in results if not r.get("restricted") and all(a in r.get("arms", {}) for a in ARMS)]
    metrics = {}
    for arm in ARMS:
        rows_a = [r["arms"][arm] for r in complete]
        events = [u for r in rows_a for u in r["usage"]]
        metrics[arm] = {
            "exact_accuracy": statistics.mean([int(r["correct"]) for r in rows_a]) if rows_a else None,
            "exact_correct": sum(int(r["correct"]) for r in rows_a),
            "n": len(rows_a),
            "mean_evidence_session_recall": statistics.mean([r["session_recall"] for r in rows_a]) if rows_a else None,
            "mean_memory_context_tokens": statistics.mean([r["memory_tokens"] for r in rows_a]) if rows_a else None,
            "mean_candidate_turns": statistics.mean([r["candidate_turns"] for r in rows_a]) if rows_a else None,
            "mean_embedding_input_tokens": statistics.mean([
                sum(int(e.get("input_tokens", 0)) for e in r["usage"] if e.get("kind") == "embedding")
                for r in rows_a]) if rows_a else None,
            "mean_language_input_tokens": statistics.mean([
                sum(int(e.get("input_tokens", 0)) for e in r["usage"] if e.get("kind") == "language")
                for r in rows_a]) if rows_a else None,
            "mean_language_output_tokens": statistics.mean([
                sum(int(e.get("output_tokens", 0)) for e in r["usage"] if e.get("kind") == "language")
                for r in rows_a]) if rows_a else None,
            "mean_reasoning_output_tokens": statistics.mean([
                sum(int(e.get("reasoning_output_tokens", 0)) for e in r["usage"] if e.get("kind") == "language")
                for r in rows_a]) if rows_a else None,
            "mean_latency_seconds": statistics.mean([r["elapsed_s"] for r in rows_a]) if rows_a else None,
            "estimated_provider_cost_usd_total": _estimated_cost(events),
            "estimated_provider_cost_usd_per_case": _estimated_cost(events) / len(rows_a) if rows_a else None,
            "ranking_status_counts": {},
        }
        for row in rows_a:
            status = str(row["ranking"].get("status", "missing"))
            metrics[arm]["ranking_status_counts"][status] = metrics[arm]["ranking_status_counts"].get(status, 0) + 1

    comparisons = {}
    for arm in ("full_listwise", "lexical80_listwise"):
        for ref in ("hybrid", "full_listwise"):
            if arm == ref:
                continue
            comparisons[f"{arm}_minus_{ref}"] = {
                "correctness": contrast([r["arms"][arm]["correct"] for r in complete],
                                         [r["arms"][ref]["correct"] for r in complete]),
                "evidence_session_recall": contrast([r["arms"][arm]["session_recall"] for r in complete],
                                                     [r["arms"][ref]["session_recall"] for r in complete]),
                "memory_context_tokens": contrast([r["arms"][arm]["memory_tokens"] for r in complete],
                                                   [r["arms"][ref]["memory_tokens"] for r in complete]),
                "latency_seconds": contrast([r["arms"][arm]["elapsed_s"] for r in complete],
                                             [r["arms"][ref]["elapsed_s"] for r in complete]),
            }

    summary = {
        "experiment": "P4-MEM-001",
        "scope": "Matched GPT-6 Luna medium comparisons on prior-completed additional-development allowlist cases only.",
        "planned_n": len(ids), "completed_matched_n": len(complete),
        "restricted_cases": sum(bool(r.get("restricted")) for r in results),
        "case_ids": [r["case_id"] for r in complete],
        "question_type_counts": {},
        "arms": metrics, "paired_comparisons": comparisons,
        "shared_index_and_safety_usage": {
            "events": [e for r in results for e in r.get("shared_usage", [])],
            "estimated_cost_usd_total": _estimated_cost(
                [e for r in results for e in r.get("shared_usage", [])]),
            "input_tokens": sum(int(e.get("input_tokens", 0) or 0)
                                for r in results for e in r.get("shared_usage", [])),
            "output_tokens": sum(int(e.get("output_tokens", 0) or 0)
                                 for r in results for e in r.get("shared_usage", [])),
            "note": "History indexing and one shared safety screen per case are separated from per-request retrieval arm costs.",
        },
        "limitations": [
            "64 matched cases are an exploratory development sample; this is not a final benchmark result.",
            "The sample expanded from an initial 32 to 64 after the matched quality interval overlapped zero; the second half followed the same deterministic type-stratified development-only rule.",
            "One generation per arm; exact whole-phrase scoring follows the established LongMemEval method.",
            "Luna generates and ranks, so the ranker and generator share model-family biases.",
            "BM25 top-80 has no formal recall guarantee; on no lexical overlap the runtime uses its existing Hybrid fallback.",
            "Index seeding and one shared safety screen are common to all arms and are reported separately.",
            "No final holdout question, answer, label, or evaluation artifact was loaded.",
        ],
    }
    for r in complete:
        t = str(r.get("question_type", "unknown"))
        summary["question_type_counts"][t] = summary["question_type_counts"].get(t, 0) + 1
    save(OUTDIR / "analysis.json", summary)
    with (OUTDIR / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["case_id", "question_type", "restricted"] +
            [f"{arm}_{field}" for arm in ARMS for field in
             ("correct", "session_recall", "memory_tokens", "candidate_turns", "embedding_input_tokens",
              "language_input_tokens", "language_output_tokens", "latency_seconds", "cost_usd", "ranking_status")])
        writer.writeheader()
        for r in results:
            row = {"case_id": r["case_id"], "question_type": r.get("question_type"),
                   "restricted": r.get("restricted")}
            for arm in ARMS:
                a = r.get("arms", {}).get(arm)
                if not a:
                    continue
                row.update({f"{arm}_correct": a["correct"],
                    f"{arm}_session_recall": a["session_recall"],
                    f"{arm}_memory_tokens": a["memory_tokens"],
                    f"{arm}_candidate_turns": a["candidate_turns"],
                    f"{arm}_embedding_input_tokens": sum(int(e.get("input_tokens", 0)) for e in a["usage"] if e.get("kind") == "embedding"),
                    f"{arm}_language_input_tokens": sum(int(e.get("input_tokens", 0)) for e in a["usage"] if e.get("kind") == "language"),
                    f"{arm}_language_output_tokens": sum(int(e.get("output_tokens", 0)) for e in a["usage"] if e.get("kind") == "language"),
                    f"{arm}_latency_seconds": a["elapsed_s"],
                    f"{arm}_cost_usd": a["estimated_cost_usd"],
                    f"{arm}_ranking_status": a["ranking"].get("status")})
            writer.writerow(row)
    return summary


def run(n: int = N_CASES) -> None:
    if n != N_CASES:
        raise ValueError(f"The preregistered exploratory comparison uses exactly {N_CASES} cases")
    setup_env()
    ids, cases, prior = select_cases(n)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    prefix = owner_prefix(OUTDIR)
    paths = [Path(__file__), Path(__file__).parents[1] / "harnesses/memory.py", SPLIT,
             PRIOR_DEV, ROOT / "backend/agent/adaptive_memory_v3.py",
             ROOT / "backend/agent/listwise_memory_v3b.py", ROOT / "backend/agent/cached_listwise_memory_v3.py",
             ROOT / "backend/soulmate_runtime/graph.py", ROOT / "backend/soulmate_runtime/runtime.py"]
    manifest_data = {
        "experiment": "phase4_memory_shortlist",
        "model": GRAPH_POLICY.language_model,
        "effort": GRAPH_POLICY.reasoning_effort,
        "embedding": GRAPH_POLICY.embedding_model,
        "sources": {str(Path(p).relative_to(ROOT)): sha(p) for p in paths},
        "settings": {
        "case_ids": ids, "arms": ARMS, "shortlist_size": SHORTLIST_SIZE,
        "scope": "additional-150 development cases already present in prior 135-case results",
        "model": GRAPH_POLICY.language_model, "reasoning_effort": GRAPH_POLICY.reasoning_effort,
        "owner_prefix": prefix, "memory_budget_tokens": 1200,
        "consent": "temporary explicit owner-scoped research grant; rows removed after case",
        "gold_access": "scoring after generation; never sent to runtime/ranker",
        "candidate_policy": "BM25 top-80 then existing owner-cached full-turn dense fusion and Luna listwise ranking",
        "long_turn_embedding": "truncate embedding-only user text at existing 8190-token full-turn cap; retain full stored turns"}}
    manifest_path = OUTDIR / "manifest.json"
    if manifest_path.exists():
        previous_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous_manifest != manifest_data:
            previous_ids = set(previous_manifest.get("settings", {}).get("case_ids", []))
            if (not previous_ids or not previous_ids <= set(ids)
                    or previous_manifest.get("settings", {}).get("shortlist_size") != SHORTLIST_SIZE):
                raise ValueError("Phase 4 Memory protocol changed after checkpoint")
            archive_path = OUTDIR / "manifest_initial_32case.json"
            if archive_path.exists():
                raise ValueError("Initial manifest archive already exists; inspect before expanding again")
            save(archive_path, previous_manifest)
            save(OUTDIR / "sample_expansion.json", {
                "reason": "The initial 29 non-restricted paired cases had overlapping quality intervals; add the next deterministic development-only cases.",
                "initial_case_ids": previous_manifest["settings"]["case_ids"],
                "expanded_case_ids": ids,
                "new_case_ids": [x for x in ids if x not in previous_ids],
                "arms_and_policy_unchanged": True,
            })
            save(manifest_path, manifest_data)
    else:
        save(manifest_path, manifest_data)
    output = OUTDIR / "generation.jsonl"
    done_rows = rows(output)
    if any(r.get("case_id") not in ids for r in done_rows):
        raise ValueError("Checkpoint includes an ID outside the frozen Phase 4 development sample")
    done = {r["case_id"] for r in done_rows}
    gateway = make_gateway(policy=GRAPH_POLICY)
    memory = local_memory()
    base = knowledge(gateway, BACKEND / "chroma_db_b2_revised")
    try:
        for identity in ids:
            if identity in done:
                continue
            result = work(identity, cases[identity], prior[identity], gateway, base, memory, prefix)
            append(output, result)
            done.add(identity)
            print(f"P4-MEM {len(done)}/{n} {identity} restricted={result['restricted']}", flush=True)
        if done != set(ids):
            raise RuntimeError("Matched Phase 4 Memory experiment did not complete")
        analyze(rows(output), ids)
    finally:
        memory.close()
        gateway.client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=N_CASES)
    args = parser.parse_args()
    run(args.n)
