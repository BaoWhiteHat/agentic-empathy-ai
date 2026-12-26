"""Resume frozen B2 scoring with type-preserving text adaptation for numeric answers."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from backend.evaluate.benchmark.development import phase5c_unified as p5c
from backend.evaluate.unified import commands
from backend.evaluate.unified.__main__ import freeze as verify_freeze
from backend.evaluate.unified.core import file_hash, write_json
from backend.evaluate.unified import deterministic, longmemeval


def _coerce_numeric_answer(case):
    answer = case.get("reference", {}).get("answer")
    if isinstance(answer, (int, float)) and not isinstance(answer, bool):
        adapted = copy.deepcopy(case)
        adapted["reference"]["answer"] = str(answer)
        return adapted
    return case


def score_b2():
    verify_freeze(True)
    cases, selection = p5c._load_selection("B2")
    numeric_cases = [c for c in cases if isinstance(c.get("reference", {}).get("answer"), (int, float))
                     and not isinstance(c.get("reference", {}).get("answer"), bool)]
    run_path = p5c.OUT / "B2/run"
    note = {
        "adaptation": "For integer/float LongMemEval answer fields only, convert the scalar to its canonical decimal text with Python str() before invoking the frozen official judge and its local lexical helper. This preserves the answer's displayed value and changes no prompt, judge, metric, rubric, runtime input, or case selection.",
        "numeric_reference_cases": [{"case_id": c["case_id"], "answer_type": type(c["reference"]["answer"]).__name__}
                                    for c in numeric_cases],
        "affected_arm_count": len(numeric_cases) * len(p5c.CONFIG_IDS["B2"]),
        "selection_manifest_sha256": file_hash(p5c.OUT / "B2/selection_manifest.json"),
        "frozen_engine_sha256": file_hash(p5c.ROOT / "backend/evaluate/unified/freeze.json"),
        "adapter_sha256": file_hash(Path(__file__)),
        "official_engine_modified": False,
    }
    note_path = p5c.OUT / "B2/scoring_adapter_note.json"
    if note_path.exists() and {k:v for k,v in json.loads(note_path.read_text(encoding="utf-8")).items()
                               if k != "created_at_utc"} != note:
        raise ValueError("B2 external scoring adapter provenance changed")
    if not note_path.exists():
        from datetime import datetime, timezone
        note["created_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(note_path, note)

    original_official = longmemeval.score
    original_local = deterministic.score

    def official_with_numeric_text(case, response, client):
        return original_official(_coerce_numeric_answer(case), response, client)

    def local_with_numeric_text(case, response):
        return original_local(_coerce_numeric_answer(case), response)

    longmemeval.score = official_with_numeric_text
    deterministic.score = local_with_numeric_text
    try:
        primary = commands.score("B2", run_path, metric="primary")
        primary["external_numeric_answer_adapter"] = note
        write_json(p5c.OUT / "B2/primary_report.json", primary)
        print(f"B2 primary scoring complete: {primary.get('metric')}; numeric answer adapter cases={len(numeric_cases)}", flush=True)
        supplementary = commands.score("B2", run_path, metric="supplementary")
        supplementary["external_numeric_answer_adapter"] = note
        write_json(p5c.OUT / "B2/supplementary_report.json", supplementary)
        print(f"B2 supplementary scoring complete: {supplementary.get('metric')}", flush=True)
    finally:
        longmemeval.score = original_official
        deterministic.score = original_local
    p5c._export_case_level("B2")
    verify_freeze(True)


if __name__ == "__main__":
    score_b2()
