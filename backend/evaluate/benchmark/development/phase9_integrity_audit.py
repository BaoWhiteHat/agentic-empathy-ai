"""Verify Phase 9 run-manifest, case, response, score, and source integrity.

Reads completed development artifacts only. Writes a compact audit with no raw
case text, responses, answers, or owner identifiers.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "backend")]

from backend.evaluate.benchmark.development import phase7_stability as p7
from backend.evaluate.benchmark.development import phase9_campaign as p9
from backend.evaluate.benchmark.development.phase9_analyze import REPLICATES, RESULTS, _read, _score_rows
from backend.evaluate.unified.core import digest, file_hash, write_json


def audit_run(benchmark: str, replicate: str) -> dict:
    cases, _selection = p7._load_cases(benchmark)
    run_root = RESULTS / benchmark / replicate / "run"
    manifest = _read(run_root / "manifest.json")
    expected = {(case["case_id"], config["id"])
                for case in cases for config in manifest["configurations"]}
    signature = digest({"cases": cases, "configurations": manifest["configurations"],
                        "identity": manifest["identity"], "version": manifest["version"]})
    current_sources = manifest["identity"].get("phase9_source_hashes", {})
    sources_match = all(file_hash(ROOT / relative_path) == expected_hash
                        for relative_path, expected_hash in current_sources.items())
    selection_hash_match = (
        file_hash(p7.P5C / benchmark / "selection_manifest.json") ==
        manifest["identity"].get("selection_manifest_sha256")
    )
    case_file_hash_match = (
        file_hash(p7.P5C / benchmark / "cases.jsonl") ==
        manifest["identity"].get("case_jsonl_sha256")
    )
    case_hashes_match = (
        manifest.get("case_ids") == [case["case_id"] for case in cases]
        and all(manifest.get("case_hashes", {}).get(case["case_id"]) == digest(case)
                for case in cases)
        and all(manifest.get("input_hashes", {}).get(case["case_id"]) ==
                digest(p7.runtime_input(case)) for case in cases)
    )

    response_rows: dict[tuple[str, str], dict] = {}
    response_hashes_match = True
    for path in (run_root / "responses").glob("*.json"):
        row = _read(path)
        key = (row.get("case_id"), row.get("configuration"))
        if key in response_rows:
            response_hashes_match = False
        response_rows[key] = row
        response_hashes_match &= (
            row.get("signature") == manifest.get("signature")
            and row.get("response_hash") == digest(row.get("response"))
            and row.get("trace_hash") == digest(row.get("trace", {}))
        )

    score_rows = _score_rows(run_root)
    scores_bound_to_responses = set(score_rows) == expected
    for path in (run_root / "scores").glob("*.json"):
        for row in _read(path):
            key = (row.get("case_id"), row.get("configuration"))
            response_hash = row.get("response_hash")
            if response_hash is not None:
                scores_bound_to_responses &= (
                    key in response_rows
                    and response_hash == response_rows[key].get("response_hash")
                )

    checks = {
        "manifest_digest_verified": manifest.get("signature") == signature,
        "development_split": manifest.get("split") == "development",
        "selection_manifest_hash_verified": selection_hash_match,
        "case_source_file_hash_verified": case_file_hash_match,
        "case_and_runtime_input_hashes_verified": case_hashes_match,
        "phase9_source_hashes_verified": sources_match,
        "response_trace_hashes_verified": response_hashes_match,
        "expected_response_pairs_complete": set(response_rows) == expected,
        "expected_score_pairs_complete_and_bound": scores_bound_to_responses,
        "zero_failure_artifacts": not list((run_root / "failures").glob("*.json")),
        "frozen_engine_hash_current": manifest["identity"].get("frozen_engine_sha256") ==
            file_hash(ROOT / "backend/evaluate/unified/freeze.json"),
    }
    return {
        "benchmark": benchmark,
        "replicate": replicate,
        "expected_pairs": len(expected),
        "response_pairs": len(response_rows),
        "score_pairs": len(score_rows),
        "manifest_digest": manifest.get("signature"),
        "checks": checks,
        "passed": all(checks.values()),
    }


def main() -> dict:
    runs = [audit_run(benchmark, replicate)
            for benchmark in ("B1", "B2", "B3") for replicate in REPLICATES]
    report = {
        "audit": "P9-INTEGRITY-AUDIT-001",
        "scope": "nine Phase 9 C/D development runs; no raw case text or response content included",
        "status": "passed" if all(row["passed"] for row in runs) else "failed",
        "runs": runs,
    }
    out = RESULTS / "analysis" / "phase9_integrity_audit.json"
    write_json(out, report)
    print(json.dumps({"artifact": str(out), "status": report["status"],
                      "runs": len(runs), "checks_per_run": len(runs[0]["checks"]),
                      "failed_runs": [row["benchmark"] + "/" + row["replicate"]
                                      for row in runs if not row["passed"]]}, indent=2))
    if report["status"] != "passed":
        raise SystemExit(1)
    return report


if __name__ == "__main__":
    main()
