"""Integrity-only audit for an interrupted additional-150 retrieval run.

This script checks allowlist membership, checkpoint completeness, arm schema,
error preservation, and holdout-access flags. It deliberately computes no
retrieval, answer, quality, latency, token, or cost metrics.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "backend/evaluate/benchmark/results/phase5_refinement/v3_memory_controls_b2_additional150_20261215"
SPLIT = ROOT / "backend/evaluate/benchmark/results/independent_final/b2_longmemeval_s_split_manifest.json"
OUT = RUN / "checkpoint_integrity_audit.json"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    manifest = json.loads((RUN / "run_manifest.json").read_text(encoding="utf-8"))
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    allowed = [str(value) for value in split["development_case_ids"]["additional_150"]]
    allowed_set = set(allowed)
    rows = read_jsonl(RUN / "case_results.jsonl")
    errors = read_jsonl(RUN / "errors.jsonl")
    methods = list(manifest["methods"])
    ids = [str(row["case_id"]) for row in rows]
    id_set = set(ids)
    duplicate_ids = sorted({value for value in ids if ids.count(value) > 1})
    outside = sorted(id_set - allowed_set)
    missing = sorted(allowed_set - id_set)
    incomplete_rows = [
        str(row.get("case_id"))
        for row in rows
        if set(row.get("answers", {})) != set(methods)
        or set(row.get("retrieval", {})) != set(methods)
        or not isinstance(row.get("judge"), dict)
        or set(row.get("exact_answer_correctness", {})) != set(methods)
    ]
    errors_by_case: dict[str, list[str]] = {}
    for error in errors:
        errors_by_case.setdefault(str(error.get("case_id")), []).append(str(error.get("error_type")))

    checks = {
        "expected_cases": 150,
        "allowlist_count": len(allowed),
        "allowlist_sha256_matches_manifest": hashlib.sha256("\n".join(allowed).encode("utf-8")).hexdigest()
        == manifest.get("development_case_ids_sha256"),
        "completed_checkpoint_rows": len(rows),
        "unique_completed_case_ids": len(id_set),
        "missing_case_ids": missing,
        "duplicate_case_ids": duplicate_ids,
        "out_of_allowlist_case_ids": outside,
        "rows_missing_one_or_more_arms": incomplete_rows,
        "preserved_error_event_count": len(errors),
        "preserved_errors_by_case": errors_by_case,
        "manifest_completed_case_count_matches_rows": manifest.get("completed_cases") == len(rows),
        "manifest_error_count_matches_log": manifest.get("error_cases") == len(errors),
        "sealed_final_holdout_accessed": manifest.get("final_holdout_accessed"),
        "run_status": manifest.get("status"),
        "all_results_written": (RUN / "all_results.json").exists(),
        "analysis_written": (RUN / "analysis.json").exists(),
        "performance_metrics_computed": False,
        "protocol_sha256_used_by_last_run": manifest.get("protocol_sha256"),
        "protocol_sha256_current_file": hashlib.sha256(
            (ROOT / "backend/evaluate/benchmark/development/memory_retrieval_b2_additional150_protocol.md").read_bytes()
        ).hexdigest(),
    }
    checks["integrity_passed"] = all(
        [
            checks["allowlist_count"] == checks["expected_cases"],
            checks["allowlist_sha256_matches_manifest"],
            checks["unique_completed_case_ids"] == checks["completed_checkpoint_rows"],
            not checks["duplicate_case_ids"],
            not checks["out_of_allowlist_case_ids"],
            not checks["rows_missing_one_or_more_arms"],
            checks["manifest_completed_case_count_matches_rows"],
            checks["manifest_error_count_matches_log"],
            checks["sealed_final_holdout_accessed"] is False,
            checks["run_status"] != "complete",
            not checks["all_results_written"],
            not checks["analysis_written"],
        ]
    )
    OUT.write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    if not checks["integrity_passed"]:
        raise SystemExit("Checkpoint integrity audit failed")


if __name__ == "__main__":
    main()
