"""Answer-blind Phase 9 V3 feasibility check on registered B2 dev inputs.

The gate decision uses request text and retrieved history only. Frozen Phase 7
Full traces supply resource telemetry solely to project removable ranker work.
"""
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

from backend.evaluate.benchmark.development import phase7_stability as p7
from backend.evaluate.benchmark.development.phase9_adaptive_ranker_v3 import _evidence_sufficiency
from backend.evaluate.unified.core import digest, file_hash, runtime_input, write_json
from backend.soulmate_runtime.experiments import common
from soulmate_runtime.config import GRAPH_POLICY
from soulmate_runtime.runtime import usage_scope
from agent.context_evidence_v3 import graph_candidates


OUT = ROOT / "backend/evaluate/benchmark/results/phase9/preflight"
REPLICATE = "p7r1_20261217"
GATE = Path(__file__).with_name("phase9_adaptive_ranker_v3.py")
PROTOCOL = ROOT / "docs/revision/phase_9/00_protocol.md"
AMENDMENT = ROOT / "docs/revision/phase_9/00b_candidate_refinement.md"


def _hash_case(case_id: str) -> str:
    return hashlib.sha256(case_id.encode("utf-8")).hexdigest()[:16]


def run() -> dict:
    load_dotenv(ROOT / "backend/.env", override=False)
    cases, _selection = p7._load_cases("B2")
    prior_root = ROOT / "backend/evaluate/benchmark/results/phase7_stability/B2" / REPLICATE
    prior_responses = {}
    for path in (prior_root / "run/responses").glob("*.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("configuration") == "full_pipeline":
            prior_responses[row["case_id"]] = row
    safety_path = prior_root / "safety/safety.jsonl"
    safety_by_case = {}
    if safety_path.is_file():
        for line in safety_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            safety_by_case[row["case_id"]] = row["decision"]

    adapter = p7._make_adapter("B2", cases, [])
    memory = adapter.system.memory
    gateway = adapter.gateway
    p7._EMBEDDING_CACHES["B2"] = {}
    row_outputs = []
    indexed_tokens = 0
    query_tokens = 0
    owner_prefix = "unified_p9pf_" + uuid.uuid4().hex[:12] + "_"
    try:
        for index, case in enumerate(cases, 1):
            case_id = case["case_id"]
            safety = safety_by_case.get(case_id, {})
            if safety.get("restricted"):
                row_outputs.append({"case_sha256": _hash_case(case_id), "eligible": False,
                                    "reason": "prior_phase7_safety_restriction"})
                continue
            uid = owner_prefix + str(index)
            safe_input = runtime_input(case)
            with usage_scope() as index_events:
                adapter.seed(uid, {"history": safe_input.get("history", []),
                                   "profile": safe_input.get("profile")})
            indexed_tokens += sum(int(event.get("input_tokens", 0) or 0)
                                  for event in index_events if event.get("kind") == "embedding")
            rows = graph_candidates(memory, uid, max_candidates=2000)
            eligible = len(rows) > 20
            if not eligible:
                row_outputs.append({"case_sha256": _hash_case(case_id), "eligible": False,
                                    "candidate_turns": len(rows), "reason": "small_history"})
                adapter.cleanup(uid)
                continue

            with usage_scope() as query_events:
                vector = gateway.embeddings.create(model=GRAPH_POLICY.embedding_model,
                                                    input=safe_input["message"])
                semantic = memory.get_semantic_candidates(uid, vector.data[0].embedding, limit=80)
            query_tokens += sum(int(event.get("input_tokens", 0) or 0)
                                for event in query_events if event.get("kind") == "embedding")
            decision = _evidence_sufficiency(safe_input["message"], rows, semantic,
                                             token_budget=1200, limit=10)
            prior = prior_responses.get(case_id, {})
            prior_metrics = prior.get("trace", {}).get("route", {}).get("operational_metrics", {}).get("memory_ranking", {})
            prior_usage = prior.get("usage", {})
            row_outputs.append({
                "case_sha256": _hash_case(case_id),
                "eligible": True, "candidate_turns": len(rows),
                "semantic_candidates": len(semantic),
                "fast_path": bool(decision["skip_listwise"]),
                "signals": decision["signals"],
                "phase7_full_rank_embedding_tokens": int(prior_metrics.get("embedding_input_tokens", 0) or 0),
                "phase7_full_rank_input_tokens": int(prior_metrics.get("rank_input_tokens", 0) or 0),
                "phase7_full_rank_output_tokens": int(prior_metrics.get("rank_output_tokens", 0) or 0),
                "phase7_full_total_provider_tokens": sum(int(prior_usage.get(name, 0) or 0)
                    for name in ("input_tokens", "output_tokens", "reasoning_tokens", "embedding_tokens")),
            })
            adapter.cleanup(uid)
            if index % 12 == 0 or index == len(cases):
                print(f"B2 answer-blind preflight {index}/{len(cases)}", flush=True)
    finally:
        # A failed case can leave the current synthetic research owner behind.
        with memory.driver.session() as session:
            session.run("""MATCH (u:User) WHERE u.id STARTS WITH $prefix
                OPTIONAL MATCH (u)-[:HAS_TURN]->(t:Turn)
                WITH u, collect(t) AS ts FOREACH (t IN ts | DETACH DELETE t) DETACH DELETE u""",
                prefix=owner_prefix).consume()
            remaining = int(session.run("MATCH (u:User) WHERE u.id STARTS WITH $prefix RETURN count(u) AS n",
                                        prefix=owner_prefix).single()["n"])
        memory.close()

    eligible = [row for row in row_outputs if row.get("eligible")]
    skipped = [row for row in eligible if row.get("fast_path")]
    full_tokens = sum(row["phase7_full_total_provider_tokens"] for row in eligible)
    skip_rank_tokens = sum(row["phase7_full_rank_embedding_tokens"] +
                           row["phase7_full_rank_input_tokens"] +
                           row["phase7_full_rank_output_tokens"] for row in skipped)
    report = {
        "experiment": "P9-B2-FEAS-V3-001",
        "status": "complete_answer_blind_feasibility_only",
        "cohort": "72 registered B2 development requests; gate decisions use only message/history and resource telemetry; answer, label, and score fields are not accessed by decision code",
        "gate_version": "phase9-evidence-sufficiency-v3",
        "candidate_source_sha256": file_hash(GATE),
        "protocol_sha256": file_hash(PROTOCOL),
        "amendment_sha256": file_hash(AMENDMENT),
        "phase7_full_trace_source": "p7r1_20261217; numeric ranker work projection only",
        "summary": {
            "cases": len(cases), "gate_eligible_cases": len(eligible),
            "fast_path_cases": len(skipped),
            "fast_path_fraction_of_eligible": len(skipped) / max(1, len(eligible)),
            "recorded_phase7_full_provider_tokens_for_eligible_cases": full_tokens,
            "projected_removed_rank_embedding_plus_ranker_tokens": skip_rank_tokens,
            "projected_share_of_full_provider_tokens": skip_rank_tokens / max(1, full_tokens),
            "query_embedding_tokens_used_in_this_offline_probe": query_tokens,
            "query_embedding_tokens_added_in_runtime_candidate": 0,
            "why_runtime_query_embedding_overhead_is_zero": "The Dynamic adapter exposes the same request vector already obtained by the mandatory Knowledge retrieval stage.",
            "offline_history_index_embedding_tokens": indexed_tokens,
            "additional_local_semantic_database_lookups": len(eligible),
            "database_operation_latency_counters_available": False,
            "owner_prefix_cleanup_passed": remaining == 0,
        },
        "cases": row_outputs,
        "raw_case_text_or_answer_persisted": False,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "b2_answer_blind_feasibility_v3.json", report)
    print(json.dumps(report["summary"], indent=2))
    return report


if __name__ == "__main__":
    run()

