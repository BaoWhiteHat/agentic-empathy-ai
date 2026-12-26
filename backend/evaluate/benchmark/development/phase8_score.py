"""Score the saved Phase 8 screen with the frozen Phase 7 numeric lexical shim."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from backend.evaluate.benchmark.development import phase7_b2_score_compat as compat
from backend.evaluate.benchmark.development import phase7_stability as p7
from backend.evaluate.unified import commands
from backend.evaluate.unified.core import digest, file_hash, write_json


ROOT = Path(__file__).resolve().parents[4]
RUN_ID = sys.argv[1] if len(sys.argv) > 1 else "p8_b2_screen_v1_20261217"
RUN_ROOT = ROOT / "backend/evaluate/benchmark/results/phase8" / RUN_ID
RUN_PATH = RUN_ROOT / "run"


def main() -> None:
    p7.verify_engine_freeze(True)
    cases, _ = p7._load_cases("B2")
    manifest = json.loads((RUN_PATH / "manifest.json").read_text(encoding="utf-8"))
    selected_ids = set(manifest["case_ids"])
    selected = [case for case in cases if case["case_id"] in selected_ids]
    response_rows = [json.loads(path.read_text(encoding="utf-8"))
                     for path in (RUN_PATH / "responses").glob("*.json")]
    failure_rows = [json.loads(path.read_text(encoding="utf-8"))
                    for path in (RUN_PATH / "failures").glob("*.json")]
    response_pairs = {(row["case_id"], row["configuration"]) for row in response_rows}
    failed_pairs = {(row["case_id"], row["configuration"]) for row in failure_rows}
    expected_pairs = {(case_id, config["id"]) for case_id in selected_ids
                       for config in manifest["configurations"]}
    response_count = len(response_rows)
    failure_count = len(failure_rows)
    if (len(selected) != len(selected_ids) or len(response_pairs | failed_pairs) != manifest["expected"]
            or not (response_pairs | failed_pairs).issubset(expected_pairs)):
        raise ValueError("Saved screen response count differs from its registered manifest")
    invariance = compat.assert_official_prompt_invariance(selected)
    numeric_types = Counter(type(case["reference"]["answer"]).__name__ for case in selected
                            if not isinstance(case["reference"]["answer"], str))
    note = {
        "adaptation": "Reuse the Phase 7 external compatibility shim: numeric reference answers are converted to canonical display strings only at the frozen supplementary lexical helper boundary. The official judge receives the original case, and its prompt invariance is verified against the canonical display string.",
        "official_prompt_invariance": invariance,
        "numeric_reference_types": dict(sorted(numeric_types.items())),
        "selected_case_count": len(selected),
        "run_manifest_sha256": file_hash(RUN_PATH / "manifest.json"),
        "compatibility_adapter_sha256": file_hash(Path(compat.__file__)),
        "frozen_engine_sha256": file_hash(ROOT / "backend/evaluate/unified/freeze.json"),
        "scorer_source_sha256": file_hash(ROOT / "backend/evaluate/unified/commands.py"),
        "official_engine_modified": False,
    }
    note_path = RUN_ROOT / "scoring_adapter_note.json"
    if note_path.exists() and json.loads(note_path.read_text(encoding="utf-8")) != note:
        raise ValueError("Refusing to overwrite incompatible Phase 8 scoring adapter provenance")
    write_json(note_path, note)

    compat.install()
    primary = commands.score("B2", RUN_PATH, metric="primary")
    primary["external_numeric_answer_adapter"] = note
    write_json(RUN_PATH / "reports/primary.json", primary)
    supplementary = commands.score("B2", RUN_PATH, metric="supplementary")
    supplementary["external_numeric_answer_adapter"] = note
    write_json(RUN_PATH / "reports/supplementary.json", supplementary)
    p7.verify_engine_freeze(True)

    safety_rows = json.loads((RUN_ROOT / "safety/safety.json").read_text(encoding="utf-8"))
    result = {
        "run_id": RUN_ID,
        "manifest_signature": manifest["signature"],
        "expected_responses": manifest["expected"],
        "response_files": len(list((RUN_PATH / "responses").glob("*.json"))),
        "failure_files": failure_count,
        "unique_failed_arm_pairs": len(failed_pairs - response_pairs),
        "category_counts": manifest["identity"].get(
            "screen_category_counts", manifest["identity"].get("category_counts", {})),
        "safety_restricted_count": sum(bool(row["decision"]["restricted"]) for row in safety_rows),
        "primary_report_sha256": file_hash(RUN_PATH / "reports/primary.json"),
        "supplementary_report_sha256": file_hash(RUN_PATH / "reports/supplementary.json"),
        "scoring_adapter_note_sha256": file_hash(note_path),
        "candidate_source_sha256": manifest["identity"]["candidate_source_sha256"],
        "protocol_sha256": manifest["identity"]["protocol_sha256"],
    }
    write_json(RUN_ROOT / "screen_completion.json", result)
    print(json.dumps({"completion": result, "primary": primary, "supplementary": supplementary}, indent=2))


if __name__ == "__main__":
    main()
