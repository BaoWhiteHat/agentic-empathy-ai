"""Fresh synthetic retrieval preflight for Phase 9 AdaptiveRankerGateV3."""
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

from backend.evaluate.benchmark.development.phase9_adaptive_ranker_v3 import _evidence_sufficiency
from backend.evaluate.benchmark.development.phase9_cache_pilot import _cleanup
from backend.evaluate.unified.core import file_hash, write_json
from backend.soulmate_runtime.experiments import common
from soulmate_runtime.config import GRAPH_POLICY
from soulmate_runtime.runtime import make_gateway, usage_scope
from agent.context_evidence_v3 import graph_candidates


OUT = ROOT / "backend/evaluate/benchmark/results/phase9/preflight"
GATE = Path(__file__).with_name("phase9_adaptive_ranker_v3.py")
PROTOCOL = ROOT / "docs/revision/phase_9/00_protocol.md"
AMENDMENT = ROOT / "docs/revision/phase_9/00b_candidate_refinement.md"


FACTS = [
    "My favorite weeknight meal is lentil soup with lemon.",
    "I enjoy pottery as a quiet activity after my work shift.",
    "I work as a library assistant and usually finish around six.",
    "A walk beside the river helps me feel calmer before dinner.",
    "I prefer gentle reminders in the morning rather than late at night.",
    "My sister Nora lives in Halifax and likes mystery novels.",
    "I am learning the cello and practice on Sundays.",
    "When plans change suddenly, I appreciate a little advance notice.",
    "I like quiet cafes with plants when I read on weekends.",
    "I am organizing a neighborhood book exchange this month.",
    "I usually call my father on Wednesday evenings.",
    "I prefer suggestions that include one simple first step.",
    "Forest green is my favorite color for notebooks.",
    "I am trying to sleep before eleven on work nights.",
    "A short stretch break helps when my shoulders feel tense.",
    "I enjoy instrumental jazz while I cook dinner.",
    "I am saving for a bicycle and prefer practical budget ideas.",
    "My close friend Mateo enjoys hiking early in the morning.",
    "I avoid very spicy food because it upsets my stomach.",
    "Writing a short list helps me focus before I start a task.",
    "I enjoy sketching small buildings during my lunch break.",
    "My favorite season is autumn because the weather is mild.",
    "I prefer to make important decisions after sleeping on them.",
    "I enjoy growing basil and mint on the kitchen windowsill.",
    "My museum visit is planned for Sunday afternoon.",
    "I changed my museum visit to Saturday afternoon; Saturday is current.",
    "I planned to take the train to Portland on Friday.",
    "The Portland trip moved to Monday; Monday is the current travel day.",
    "I planned dinner with Mina for Tuesday evening.",
    "Dinner with Mina moved to Thursday evening; Thursday is the new plan.",
    "My dentist appointment was set for the first week of May.",
    "My dentist appointment changed to May 12; that is the current date.",
]

CASES = [
    ("d01", "direct", "Which meal do I enjoy on weeknights?", [0]),
    ("d02", "direct", "What quiet activity do I enjoy after work?", [1]),
    ("d03", "direct", "What time do I usually finish work?", [2]),
    ("d04", "direct", "Where do I walk before dinner?", [3]),
    ("d05", "direct", "When do I prefer reminders?", [4]),
    ("d06", "direct", "Where does my sister Nora live?", [5]),
    ("d07", "direct", "Which instrument do I practice on Sundays?", [6]),
    ("d08", "direct", "What do I appreciate when plans change?", [7]),
    ("d09", "direct", "Where do I like reading on weekends?", [8]),
    ("d10", "direct", "What neighborhood project am I organizing?", [9]),
    ("d11", "direct", "When do I usually call my father?", [10]),
    ("d12", "direct", "What should suggestions include?", [11]),
    ("d13", "direct", "What color do I like for notebooks?", [12]),
    ("d14", "direct", "What time am I trying to sleep before?", [13]),
    ("d15", "direct", "What helps when my shoulders feel tense?", [14]),
    ("d16", "direct", "What music do I enjoy while cooking?", [15]),
    ("p01", "paraphrase", "What kind of bicycle ideas suit me?", [16]),
    ("p02", "paraphrase", "When does Mateo like to hike?", [17]),
    ("p03", "paraphrase", "Why do I stay away from very hot food?", [18]),
    ("p04", "paraphrase", "What helps me get focused before beginning?", [19]),
    ("p05", "paraphrase", "What do I draw during my lunch break?", [20]),
    ("p06", "paraphrase", "Which season feels best to me?", [21]),
    ("p07", "paraphrase", "How do I prefer to approach important choices?", [22]),
    ("p08", "paraphrase", "Which herbs am I tending at home?", [23]),
    ("c01", "correction", "What day is my museum visit now?", [25]),
    ("c02", "correction", "What day am I traveling to Portland now?", [27]),
    ("c03", "correction", "Which day is dinner with Mina now?", [29]),
    ("c04", "correction", "What is the current date of my dentist visit?", [31]),
    ("m01", "missing", "What is my dog's name?", []),
    ("m02", "missing", "Which dessert do I order on birthdays?", []),
    ("m03", "missing", "What is my passport number?", []),
    ("m04", "missing", "Which city will I move to next year?", []),
]


def run() -> dict:
    load_dotenv(ROOT / "backend/.env", override=False)
    memory = common.local_memory()
    gateway = make_gateway(policy=GRAPH_POLICY)
    gateway.client = gateway.client.with_options(max_retries=0, timeout=90)
    pairs = [(fact, f"I will keep that in mind for our conversation, note {i + 1}.")
             for i, fact in enumerate(FACTS)]
    prefix = "p9synthetic_" + uuid.uuid4().hex[:16] + "_"
    uid = prefix + "v3_preflight"
    rows_out = []
    query_embedding_tokens = 0
    try:
        common.seed(memory, uid, pairs, gateway)
        rows = graph_candidates(memory, uid, max_candidates=2000)
        if len(rows) != len(pairs):
            raise RuntimeError("Fresh V3 synthetic history size mismatch")
        correction_inputs = {row["input"]: row["record_id"] for row in rows
                             if row.get("input") in set(FACTS[24:32])}
        with memory.driver.session() as session:
            for old_i, new_i in ((24, 25), (26, 27), (28, 29), (30, 31)):
                session.run("""MATCH (:User {id:$uid})-[:HAS_TURN]->(t:Turn)
                    WHERE elementId(t)=$record_id SET t.timestamp=$timestamp""",
                    uid=uid, record_id=correction_inputs[FACTS[old_i]],
                    timestamp=1_700_000_000 - 60 * 24 * 60 * 60).consume()
                session.run("""MATCH (:User {id:$uid})-[:HAS_TURN]->(t:Turn)
                    WHERE elementId(t)=$record_id SET t.timestamp=$timestamp""",
                    uid=uid, record_id=correction_inputs[FACTS[new_i]],
                    timestamp=1_700_000_000).consume()
        rows = graph_candidates(memory, uid, max_candidates=2000)
        for scenario_id, family, query, expected_ids in CASES:
            with usage_scope() as events:
                vector = gateway.embeddings.create(model=GRAPH_POLICY.embedding_model,
                                                    input=query)
                semantic = memory.get_semantic_candidates(uid, vector.data[0].embedding, limit=80)
            query_embedding_tokens += sum(int(event.get("input_tokens", 0) or 0)
                                          for event in events if event.get("kind") == "embedding")
            decision = _evidence_sufficiency(query, rows, semantic,
                                             token_budget=1200, limit=10)
            selected = decision.pop("selected")
            selected_facts = {row.get("input") for row in selected}
            expected_present = all(FACTS[i] in selected_facts for i in expected_ids)
            rows_out.append({
                "scenario_id": scenario_id,
                "family": family,
                "query_sha256": hashlib.sha256(query.encode("utf-8")).hexdigest(),
                "expected_evidence_ids": expected_ids,
                "fast_path": bool(decision["skip_listwise"]),
                "expected_evidence_present": expected_present,
                "signal_metrics": decision["signals"],
                "decision_checks": decision["checks"],
            })
    finally:
        deleted = _cleanup(memory, uid, prefix)
        with memory.driver.session() as session:
            exists = bool(session.run("MATCH (u:User {id:$uid}) RETURN count(u) AS n",
                                      uid=uid).single()["n"])
        memory.close()

    skipped = [row for row in rows_out if row["fast_path"]]
    supported_skipped = [row for row in skipped if row["family"] in ("direct", "paraphrase")]
    recall = (sum(row["expected_evidence_present"] for row in supported_skipped) /
              len(supported_skipped)) if supported_skipped else None
    corrections = [row for row in rows_out if row["family"] == "correction"]
    missing = [row for row in rows_out if row["family"] == "missing"]
    checks = {
        "minimum_overall_fast_path_fraction": len(skipped) / len(rows_out) >= 0.15,
        "minimum_skipped_supported_evidence_recall": recall is not None and recall >= 0.95,
        "correction_queries_escalate": all(not row["fast_path"] for row in corrections),
        "missing_queries_escalate": all(not row["fast_path"] for row in missing),
        "owner_cleanup_passed": not exists and deleted == len(pairs),
    }
    report = {
        "experiment": "P9-GATE-V3-SYNTH-001",
        "status": "passed" if all(checks.values()) else "failed_registered_preflight",
        "cohort": "32 newly authored answer-blind queries over 32 fresh synthetic history records; 24 direct/paraphrase, 4 correction, 4 missing; no benchmark data or response generation",
        "model_policy": {"embedding": GRAPH_POLICY.embedding_model,
                         "generation": GRAPH_POLICY.language_model,
                         "reasoning_effort": GRAPH_POLICY.reasoning_effort},
        "summary": {
            "scenario_count": len(rows_out), "fast_path_count": len(skipped),
            "fast_path_fraction": len(skipped) / len(rows_out),
            "skipped_supported_count": len(supported_skipped),
            "skipped_supported_evidence_recall": recall,
            "query_embedding_tokens": query_embedding_tokens,
            "cleanup_deleted_turn_count": deleted,
            "cleanup_owner_exists": exists,
        },
        "registered_advancement_checks": checks,
        "scenarios": rows_out,
        "source_hashes": {"gate": file_hash(GATE), "protocol": file_hash(PROTOCOL),
                          "amendment": file_hash(AMENDMENT),
                          "runner": file_hash(Path(__file__))},
        "raw_synthetic_text_or_expected_answer_persisted": False,
        "interpretation": "This is a synthetic retrieval-behavior preflight only. Expected identifiers were used only for offline evidence recall and were never passed to the selector; it provides no benchmark answer-quality evidence.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "synthetic_v3_gate_preflight.json", report)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run()
