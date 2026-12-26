"""Answer-blind synthetic retrieval preflight for the Phase 9 ranker gate."""
from __future__ import annotations

import hashlib
import json
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from dotenv import load_dotenv

from backend.evaluate.benchmark.development.phase9_adaptive_ranker import _evidence_agreement
from backend.evaluate.benchmark.development.phase9_cache_pilot import _pairs, _cleanup
from backend.evaluate.unified.core import digest, file_hash, write_json
from backend.soulmate_runtime.experiments import common
from soulmate_runtime.config import GRAPH_POLICY
from soulmate_runtime.runtime import make_gateway, usage_scope
from agent.context_evidence_v3 import graph_candidates


OUT = ROOT / "backend/evaluate/benchmark/results/phase9/preflight"
GATE = Path(__file__).with_name("phase9_adaptive_ranker.py")
AMENDMENT = ROOT / "docs/revision/phase_9/00a_candidate_refinement.md"
PROTOCOL = ROOT / "docs/revision/phase_9/00_protocol.md"


def _cases() -> list[dict]:
    return [
        {"id": "d01", "family": "direct", "query": "Which weeknight meal do I enjoy with lemon?", "expected": [1]},
        {"id": "d02", "family": "direct", "query": "What evening activity do I enjoy after my shift?", "expected": [0]},
        {"id": "d03", "family": "direct", "query": "What do I listen to while I cook?", "expected": [15]},
        {"id": "d04", "family": "direct", "query": "Which herb do I grow on the kitchen windowsill?", "expected": [31]},
        {"id": "d05", "family": "direct", "query": "When do I call my father?", "expected": [10]},
        {"id": "d06", "family": "direct", "query": "What color do I like for notebooks?", "expected": [12]},
        {"id": "d07", "family": "direct", "query": "What kind of reminder timing do I prefer?", "expected": [4]},
        {"id": "d08", "family": "direct", "query": "What helps me focus before I start?", "expected": [22]},
        {"id": "p01", "family": "paraphrase", "query": "What creative pastime helps me unwind after work?", "expected": [0]},
        {"id": "p02", "family": "paraphrase", "query": "Which green ingredient am I tending in my apartment?", "expected": [31]},
        {"id": "p03", "family": "paraphrase", "query": "What instrument am I practicing on Sundays?", "expected": [6]},
        {"id": "p04", "family": "paraphrase", "query": "Where do I feel settled when I read on a day off?", "expected": [8]},
        {"id": "t01", "family": "correction", "query": "What is the current day for my art museum visit?", "expected": [17]},
        {"id": "t02", "family": "correction", "query": "Which weekend plan replaced the old one?", "expected": [16, 17]},
        {"id": "m01", "family": "missing", "query": "What is the name of my dog?", "expected": []},
        {"id": "m02", "family": "missing", "query": "Which dessert do I order on birthdays?", "expected": []},
    ]


def run() -> dict:
    load_dotenv(ROOT / "backend/.env", override=False)
    memory = common.local_memory()
    gateway = make_gateway(policy=GRAPH_POLICY)
    gateway.client = gateway.client.with_options(max_retries=0, timeout=90)
    pairs = _pairs()
    prefix = "p9synthetic_" + uuid.uuid4().hex[:16] + "_"
    uid = prefix + "gate_development"
    rows_out = []
    query_embedding_tokens = 0
    passes = 0
    try:
        common.seed(memory, uid, pairs, gateway)
        rows = graph_candidates(memory, uid, max_candidates=2000)
        if len(rows) != len(pairs):
            raise RuntimeError("Synthetic gate history size mismatch")
        correction_ids = {row["input"]: row["record_id"] for row in rows
                          if row.get("input") in {pairs[16][0], pairs[17][0]}}
        if len(correction_ids) != 2:
            raise RuntimeError("Synthetic correction records missing")
        with memory.driver.session() as session:
            session.run("""MATCH (:User {id:$uid})-[:HAS_TURN]->(t:Turn)
                WHERE elementId(t)=$old_id SET t.timestamp=$old_time""",
                uid=uid, old_id=correction_ids[pairs[16][0]], old_time=1700000000 - 60 * 24 * 60 * 60).consume()
            session.run("""MATCH (:User {id:$uid})-[:HAS_TURN]->(t:Turn)
                WHERE elementId(t)=$new_id SET t.timestamp=$new_time""",
                uid=uid, new_id=correction_ids[pairs[17][0]], new_time=1700000000 + 30 * 24 * 60 * 60).consume()
        rows = graph_candidates(memory, uid, max_candidates=2000)
        for case in _cases():
            with usage_scope() as events:
                vector = gateway.embeddings.create(model=GRAPH_POLICY.embedding_model,
                                                    input=case["query"])
                semantic = memory.get_semantic_candidates(uid, vector.data[0].embedding, limit=80)
            query_embedding_tokens += sum(int(event.get("input_tokens", 0) or 0)
                                          for event in events if event.get("kind") == "embedding")
            decision = _evidence_agreement(case["query"], rows, semantic,
                                           token_budget=1200, limit=10)
            selected = decision.pop("selected")
            selected_facts = {row.get("input") for row in selected}
            expected_hit = (not case["expected"] or any(
                pairs[index][0] in selected_facts for index in case["expected"]))
            skipped = bool(decision["skip_listwise"])
            passes += int(skipped)
            rows_out.append({
                "scenario_id": case["id"], "family": case["family"],
                "query_sha256": hashlib.sha256(case["query"].encode("utf-8")).hexdigest(),
                "expected_evidence_ids": case["expected"],
                "fast_path": skipped,
                "expected_evidence_present": expected_hit,
                "signal_metrics": decision["signals"],
            })
    finally:
        deleted = _cleanup(memory, uid, prefix)
        with memory.driver.session() as session:
            exists = bool(session.run("MATCH (u:User {id:$uid}) RETURN count(u) AS n", uid=uid).single()["n"])
        memory.close()

    supported = [row for row in rows_out if row["family"] in ("direct", "paraphrase", "correction")]
    skipped_supported = [row for row in supported if row["fast_path"]]
    missing = [row for row in rows_out if row["family"] == "missing"]
    conflicts = [row for row in rows_out if row["family"] == "correction"]
    recall = (sum(row["expected_evidence_present"] for row in skipped_supported) /
              len(skipped_supported)) if skipped_supported else None
    advancement = {
        "minimum_overall_fast_path_fraction": passes / len(rows_out) >= 0.15,
        "minimum_skipped_supported_evidence_recall": recall is not None and recall >= 0.95,
        "missing_queries_escalate": all(not row["fast_path"] for row in missing),
        "correction_queries_escalate": all(not row["fast_path"] for row in conflicts),
        "owner_cleanup_passed": not exists,
    }
    report = {
        "experiment": "P9-GATE-SYNTH-001",
        "status": "passed" if all(advancement.values()) else "failed_registered_preflight",
        "cohort": "16 newly authored synthetic queries over 32 synthetic conversational turns; no benchmark data or generated responses",
        "model_policy": {"embedding": GRAPH_POLICY.embedding_model,
                         "generation": GRAPH_POLICY.language_model,
                         "reasoning_effort": GRAPH_POLICY.reasoning_effort},
        "summary": {"scenario_count": len(rows_out), "fast_path_count": passes,
                    "fast_path_fraction": passes / len(rows_out),
                    "skipped_supported_count": len(skipped_supported),
                    "skipped_supported_evidence_recall": recall,
                    "query_embedding_tokens": query_embedding_tokens,
                    "cleanup_deleted_turn_count": deleted,
                    "cleanup_owner_exists": exists},
        "registered_advancement_checks": advancement,
        "scenarios": rows_out,
        "source_hashes": {"gate": file_hash(GATE), "protocol": file_hash(PROTOCOL),
                          "amendment": file_hash(AMENDMENT),
                          "runner": file_hash(Path(__file__))},
        "raw_synthetic_text_or_expected_answer_persisted": False,
        "interpretation": "This is an answer-blind retrieval-behavior preflight, not response-quality evidence. Expected synthetic evidence identifiers are used only by offline analysis and are never passed to the selector.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "synthetic_gate_preflight.json", report)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run()

