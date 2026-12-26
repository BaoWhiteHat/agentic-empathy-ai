"""End-to-end experimental gate smoke on synthetic owner histories."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from backend.evaluate.benchmark.development import phase7_stability as p7
from backend.evaluate.benchmark.development.phase9_campaign import _P9Adapter
from backend.evaluate.benchmark.development.phase9_v3_synthetic_preflight import FACTS
from backend.evaluate.unified.core import digest, file_hash, write_json
from backend.soulmate_runtime.experiments import common
from soulmate_runtime.config import GRAPH_POLICY


OUT = ROOT / "backend/evaluate/benchmark/results/phase9/preflight"
GATE = Path(__file__).with_name("phase9_adaptive_ranker_v3.py")
CAMPAIGN = Path(__file__).with_name("phase9_campaign.py")


def run() -> dict:
    from dotenv import load_dotenv
    from backend.evaluate.unified.adapters import production_adapter

    load_dotenv(ROOT / "backend/.env", override=False)
    adapter = production_adapter(ROOT / "backend/chroma_db_b2_revised")
    adapter.gateway.policy = GRAPH_POLICY
    adapter.gateway.client = adapter.gateway.client.with_options(max_retries=0, timeout=90)
    adapter.embedding_cache = {}
    memory = adapter.system.memory
    original_cleanup = adapter.cleanup
    cleanup_rows = []

    def cleanup(uid):
        original_cleanup(uid)
        with memory.driver.session() as session:
            exists = bool(session.run("MATCH (u:User {id:$uid}) RETURN count(u) AS n", uid=uid).single()["n"])
        cleanup_rows.append({"owner_sha256": hashlib.sha256(uid.encode("utf-8")).hexdigest(),
                             "owner_deleted": not exists})

    adapter.cleanup = cleanup
    wrapped = _P9Adapter(adapter)
    pairs = [(fact, f"I will keep that in mind for our conversation, note {i + 1}.")
             for i, fact in enumerate(FACTS)]
    turns = []
    for user, assistant in pairs:
        turns.extend([{"role": "user", "content": user}, {"role": "assistant", "content": assistant}])
    history = [{"date": "2026-12-01", "session_id": "synthetic-session", "turns": turns}]
    inputs = [
        {"message": "What color do I like for notebooks?", "history": history,
         "question_date": "2026-12-18"},
        {"message": "What kind of bicycle ideas suit me?", "history": history,
         "question_date": "2026-12-18"},
        {"message": "What is my dog's name?", "history": history,
         "question_date": "2026-12-18"},
    ]
    config = next(row for row in p7._configurations() if row["id"] == "agentic")
    config = dict(config, id="p9_optimized_dynamic", routing="evidence")
    outputs = []
    try:
        for item in inputs:
            result = wrapped(item, config)
            trace = result.get("trace", {})
            route = trace.get("route", {})
            metrics = route.get("operational_metrics", {})
            ranking = metrics.get("memory_ranking", {})
            calls = result.get("calls", [])
            outputs.append({
                "input_sha256": digest(item),
                "safety_restricted": bool(trace.get("safety_restricted")),
                "candidate_turns": int(metrics.get("candidate_turns", 0) or 0),
                "semantic_candidates": int(metrics.get("semantic_candidates", 0) or 0),
                "ranking_status": ranking.get("status"),
                "gate_version": ranking.get("gate_version"),
                "ranker_escalated": ranking.get("ranker_escalated"),
                "escalation_reason": ranking.get("escalation_reason"),
                "signal_metrics": ranking.get("signals", {}),
                "provider_requests": len(calls),
                "embedding_tokens": sum(int(row.get("embedding_tokens", 0) or 0) for row in calls),
                "input_tokens": sum(int(row.get("input_tokens", 0) or 0) for row in calls),
                "output_tokens": sum(int(row.get("output_tokens", 0) or 0) for row in calls),
                "runtime_seconds": result.get("runtime_elapsed_seconds"),
            })
    finally:
        memory.close()

    report = {
        "experiment": "P9-GATE-V3-SMOKE-001",
        "status": "complete",
        "cohort": "3 newly authored synthetic requests over 32 fresh synthetic history records, including two supported retrievals and one missing-evidence query; no benchmark cases or answers",
        "candidate_source_sha256": file_hash(GATE),
        "campaign_source_sha256": file_hash(CAMPAIGN),
        "model_policy": {"generation": GRAPH_POLICY.language_model,
                         "reasoning_effort": GRAPH_POLICY.reasoning_effort,
                         "embedding": GRAPH_POLICY.embedding_model},
        "requests": outputs,
        "owner_cleanup": cleanup_rows,
        "cleanup_passed": len(cleanup_rows) == len(inputs) and all(row["owner_deleted"] for row in cleanup_rows),
        "raw_synthetic_text_or_model_output_persisted": False,
    }
    if not report["cleanup_passed"]:
        report["status"] = "cleanup_verification_failed"
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "candidate_v3_fastpath_smoke.json", report)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run()

