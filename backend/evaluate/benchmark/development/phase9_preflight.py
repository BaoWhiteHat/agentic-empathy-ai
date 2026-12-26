"""Answer-blind unit preflight for the Phase 9 Memory evidence gate."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))
from backend.evaluate.benchmark.development.phase9_adaptive_ranker import _evidence_agreement
from backend.evaluate.unified.core import digest, file_hash, write_json


OUT = ROOT / "backend/evaluate/benchmark/results/phase9/preflight"
GATE = Path(__file__).with_name("phase9_adaptive_ranker.py")
PROTOCOL = ROOT / "docs/revision/phase_9/00_protocol.md"


def _rows(n=10, *, start=1_700_000_000, stride=3600, text="I enjoy ceramics after work"):
    return [{"record_id": f"syn{i}", "input": f"{text}; activity note {i}",
             "response": f"I will remember activity note {i}.",
             "time": start + i * stride} for i in range(n)]


def run() -> dict:
    query = "What hobby do I enjoy after work?"
    rows = _rows()
    agreeing = [{**row, "similarity": 0.78 - i * .001} for i, row in enumerate(rows)]
    clear = _evidence_agreement(query, rows, agreeing, token_budget=1200, limit=10)
    assert clear["skip_listwise"], clear

    distractors = _rows(start=1_700_000_000, text="I read about orbital engineering")
    discordant = [{**row, "similarity": 0.81 - i * .001} for i, row in enumerate(distractors)]
    disagreement = _evidence_agreement(query, rows + distractors, discordant,
                                       token_budget=1200, limit=10)
    assert not disagreement["skip_listwise"], disagreement

    wide_rows = [{**row, "time": 1_700_000_000 + i * 30 * 24 * 60 * 60}
                 for i, row in enumerate(rows)]
    spread = [{**row, "similarity": 0.78 - i * .001} for i, row in enumerate(wide_rows)]
    temporal = _evidence_agreement(query, wide_rows, spread, token_budget=1200, limit=10)
    assert not temporal["skip_listwise"], temporal

    missing = _evidence_agreement(query, rows, [], token_budget=1200, limit=10)
    assert not missing["skip_listwise"], missing

    report = {
        "experiment": "P9-ABP-001",
        "status": "passed_answer_blind_mechanism_checks",
        "cohort": "4 deterministic researcher-authored synthetic signal fixtures; no benchmark input, labels, answers, or model response",
        "outcomes": {
            "independent_retrievers_agree": clear["skip_listwise"],
            "retriever_disagreement_escalates": not disagreement["skip_listwise"],
            "wide_temporal_spread_escalates": not temporal["skip_listwise"],
            "missing_semantic_view_escalates": not missing["skip_listwise"],
        },
        "source_hashes": {"gate": file_hash(GATE), "protocol": file_hash(PROTOCOL)},
        "fixture_hashes": {"agreement": digest(agreeing), "disagreement": digest(discordant),
                           "temporal": digest(spread), "missing": digest([])},
        "selection_signals": {name: obj["signals"] for name, obj in
            (("agreement", clear), ("disagreement", disagreement),
             ("temporal", temporal), ("missing", missing))},
        "interpretation": "Mechanism checks establish the branch behavior only. They do not establish retrieval recall, answer quality, resource savings, or generalization.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "answer_blind_preflight.json", report)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run()
