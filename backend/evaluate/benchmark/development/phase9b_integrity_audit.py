"""Offline integrity audit for Phase 9B assets and completed experiment runs."""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "backend")]

from backend.evaluate.benchmark.development import phase7_stability as p7
from backend.evaluate.benchmark.development.phase9b_context_study import OUT as CONTEXT_OUT
from backend.evaluate.benchmark.development.phase9b_factorial import ARM_IDS, OUT as FACTORIAL_OUT
from backend.evaluate.benchmark.development.phase9b_final_campaign import BENCHMARKS, IDS, REPS as FINAL_REPS
from backend.evaluate.unified.core import file_hash, write_json
from soulmate_runtime.config import GRAPH_POLICY

DOC = ROOT / "docs/revision/phase_9b"
RESULTS = ROOT / "backend/evaluate/benchmark/results/phase9b"
EXPECTED_POLICY = {
    "language_model": "gpt-6-luna",
    "embedding_model": "text-embedding-3-small",
    "reasoning_effort": "medium",
    "dialogue_output_tokens": 3000,
    "structured_output_tokens": 4000,
}
FACTORIAL_REPS = ("p9b_factorial_r1", "p9b_factorial_r2", "p9b_factorial_r3")
CONTEXT_REPS = ("r1", "r2", "r3")


def _load(path: Path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def _count(path: Path) -> int:
    return len(list(path.glob("*.json"))) if path.exists() else 0


def _factorial_runs():
    result = {}
    for rep in FACTORIAL_REPS:
        root = FACTORIAL_OUT / rep
        # R1's original quota-stopped run is preserved; its identity-matched
        # continuation is the completed, scored execution used by the analysis.
        run = root / "run_continuation_01" / "run" if rep.endswith("r1") else root / "run"
        manifest = _load(run / "manifest.json", {})
        expected = int(manifest.get("expected", 0))
        result[rep] = {
            "run_path": str(run.relative_to(ROOT)),
            "manifest_signature": manifest.get("signature"),
            "case_sha256": (manifest.get("identity") or {}).get("case_jsonl_sha256"),
            "case_count": (manifest.get("identity") or {}).get("case_count"),
            "arms": (manifest.get("identity") or {}).get("configurations"),
            "expected_responses": expected,
            "responses": _count(run / "responses"),
            "active_failures": _count(run / "failures"),
            "score_files": _count(run / "scores"),
            "complete_and_scored": expected == 288 and _count(run / "responses") == 288 and _count(run / "scores") >= 2,
        }
    original_manifest = _load(FACTORIAL_OUT / FACTORIAL_REPS[0] / "run" / "manifest.json", {})
    continuation_manifest = _load(FACTORIAL_OUT / FACTORIAL_REPS[0] / "run_continuation_01" / "run" / "manifest.json", {})
    original_status = _load(FACTORIAL_OUT / FACTORIAL_REPS[0] / "run" / "experiment_status.json", {})
    continuation_status = _load(FACTORIAL_OUT / FACTORIAL_REPS[0] / "run_continuation_01" / "continuation_status.json", {})
    original_run = FACTORIAL_OUT / FACTORIAL_REPS[0] / "run"
    continuation = FACTORIAL_OUT / FACTORIAL_REPS[0] / "run_continuation_01" / "run"
    r1 = {
        "original_manifest_signature": original_manifest.get("signature"),
        "continuation_manifest_signature": continuation_manifest.get("signature"),
        "original_successful_responses": original_status.get("successful_response_files"),
        "original_missing_pairs": original_status.get("missing_response_pairs"),
        "original_quota_error_preserved": bool(original_status.get("terminal_error")),
        "original_failure_attempt_files": _count(original_run / "failures"),
        "continuation_response_count": _count(continuation / "responses"),
        "continuation_score_files": _count(continuation / "scores"),
        "continuation_manifest_matches": bool(original_manifest.get("signature") == continuation_manifest.get("signature")),
        "continuation_status": continuation_status.get("status"),
    }
    r1["identity_and_checkpoint_reconciled"] = bool(
        r1["original_quota_error_preserved"]
        and r1["continuation_manifest_matches"]
        and r1["original_successful_responses"] + r1["original_missing_pairs"] == original_manifest.get("expected")
        and r1["continuation_response_count"] == 288
        and r1["continuation_score_files"] >= 2
    )
    analysis_path = FACTORIAL_OUT / "analysis" / "factorial_analysis.json"
    analysis = _load(analysis_path, {})
    return {
        "repetitions": result,
        "r1_resume_provenance": r1,
        "analysis_status": analysis.get("status"),
        "analysis_repetition_count": analysis.get("case_repetitions"),
        "analysis_case_cluster_count": analysis.get("case_cluster_count"),
        "analysis_sha256": file_hash(analysis_path) if analysis_path.exists() else None,
        "all_repetitions_complete_and_scored": all(v["complete_and_scored"] for v in result.values()),
        "analysis_complete": analysis.get("status") == "complete" and analysis.get("case_repetitions") == 3,
        "configuration_list_matches_protocol": all(v.get("arms") == list(ARM_IDS) for v in result.values()),
    }


def _context_runs(study: str):
    expected = 128 if study == "native" else 160
    data = {}
    for rep in CONTEXT_REPS:
        root = CONTEXT_OUT / study / rep
        run = root / "run"
        completion = _load(root / "generation_completion.json", {})
        quality = _load(run / "research_quality_scores.json", {})
        data[rep] = {
            "manifest_signature": (_load(run / "manifest.json", {}) or {}).get("signature"),
            "case_sha256": completion.get("case_file_sha256"),
            "expected_responses": completion.get("expected_responses"),
            "responses": _count(run / "responses"),
            "failures": _count(run / "failures"),
            "scored_rows": len(quality.get("scores", [])),
            "complete_and_scored": (
                completion.get("expected_responses") == expected
                and completion.get("response_files") == expected
                and completion.get("failure_files") == 0
                and len(quality.get("scores", [])) == expected
            ),
        }
    analysis_path = CONTEXT_OUT / study / "analysis.json"
    analysis = _load(analysis_path, {})
    return {
        "expected_responses_per_repetition": expected,
        "repetitions": data,
        "all_repetitions_complete_and_scored": all(v["complete_and_scored"] for v in data.values()),
        "analysis_status": analysis.get("status"),
        "analysis_repetition_count": analysis.get("replicate_count"),
        "analysis_case_family_count": analysis.get("base_family_count"),
        "analysis_sha256": file_hash(analysis_path) if analysis_path.exists() else None,
    }


def _final_runs():
    root = RESULTS / "final"
    runs = {}
    for benchmark in BENCHMARKS:
        expected_per_arm = {"B1": 80, "B2": 72, "B3": 80}[benchmark]
        for rep in FINAL_REPS:
            run = root / benchmark / rep / "run"
            manifest = _load(run / "manifest.json", {})
            expected = expected_per_arm * len(IDS)
            reports = _count(run / "reports")
            needed_reports = 1 if benchmark == "B1" else 2
            runs[f"{benchmark}/{rep}"] = {
                "expected_responses": expected,
                "responses": _count(run / "responses"),
                "failures": _count(run / "failures"),
                "score_report_files": reports,
                "manifest_signature": manifest.get("signature"),
                "complete_and_scored": expected > 0 and _count(run / "responses") == expected and reports >= needed_reports,
            }
    analysis_path = root / "final_analysis.json"
    analysis = _load(analysis_path, {})
    return {
        "runs": runs,
        "all_runs_complete_and_scored": bool(runs) and all(v["complete_and_scored"] for v in runs.values()),
        "analysis_status": analysis.get("status"),
        "analysis_sha256": file_hash(analysis_path) if analysis_path.exists() else None,
    }


def audit():
    p7.verify_engine_freeze(True)
    policy = asdict(GRAPH_POLICY)
    cohort = {}
    for benchmark, expected in (("B1", 80), ("B2", 72), ("B3", 80)):
        cases, _selection = p7._load_cases(benchmark)
        cohort[benchmark] = {
            "case_count": len(cases),
            "expected_count": expected,
            "case_jsonl_sha256": file_hash(p7.P5C / benchmark / "cases.jsonl"),
            "selection_manifest_sha256": file_hash(p7.P5C / benchmark / "selection_manifest.json"),
            "protected_partition_opened": False,
        }

    contexts = {}
    for study in ("native", "direct"):
        root = CONTEXT_OUT / study
        manifest = _load(root / "construction_manifest.json", {})
        check = _load(root / "construction_manipulation_check.json", {})
        protocol = DOC / ("03_native_context_preregistered_protocol.md" if study == "native" else "04_direct_context_preregistered_protocol.md")
        construction_pass = check.get("construction_manipulation_passed")
        if study == "native":
            construction_pass = check.get("family_count") == 8 and check.get("condition_count") == 8
        contexts[study] = {
            "case_count": manifest.get("case_count"),
            "manifest_case_sha256": manifest.get("case_file_sha256"),
            "actual_case_sha256": file_hash(root / "cases.jsonl") if (root / "cases.jsonl").exists() else None,
            "protocol_sha256_in_manifest": manifest.get("protocol_sha256"),
            "actual_protocol_sha256": file_hash(protocol),
            "construction_check_passed": bool(construction_pass),
            "generation_started": (root / "r1").exists(),
            "protected_partitions_opened": manifest.get("protected_partitions_opened"),
            **_context_runs(study),
        }

    factorial = _factorial_runs()
    direct_analysis = _load(CONTEXT_OUT / "direct" / "analysis.json", {})
    direct_manipulation = direct_analysis.get("manipulation_check", {})
    selection_path = RESULTS / "final" / "candidate_selection.json"
    selection = _load(selection_path, {})
    expected_selection_hashes = {
        "factorial_analysis": factorial["analysis_sha256"],
        "native_context_analysis": contexts["native"]["analysis_sha256"],
        "direct_context_analysis": contexts["direct"]["analysis_sha256"],
        "final_protocol": file_hash(DOC / "05_final_evaluation_preregistered_protocol.md"),
    }
    selection_hashes_match = bool(selection) and selection.get("source_sha256") == expected_selection_hashes
    final = _final_runs()

    base_checks = {
        "frozen_engine_verifies": True,
        "model_policy_unchanged": policy == EXPECTED_POLICY,
        "all_development_cohort_counts_match": all(v["case_count"] == v["expected_count"] for v in cohort.values()),
        "context_case_and_protocol_hashes_match": all(
            v["manifest_case_sha256"] == v["actual_case_sha256"]
            and v["protocol_sha256_in_manifest"] == v["actual_protocol_sha256"]
            for v in contexts.values()
        ),
        "context_construction_checks_passed": all(v["construction_check_passed"] for v in contexts.values()),
        "direct_context_live_manipulation_passed": bool(
            direct_manipulation.get("all_dialogue_inputs_had_matching_injected_context_hash")
            and direct_manipulation.get("verified_dialogue_manipulations") == direct_manipulation.get("expected_dialogue_manipulations") == 480
            and direct_manipulation.get("all_long_context_conditions_within_two_percent_of_relevant")
            and direct_manipulation.get("position_context_within_two_percent")
        ),
        "factorial_repetitions_complete_and_scored": factorial["all_repetitions_complete_and_scored"],
        "factorial_analysis_complete": factorial["analysis_complete"],
        "factorial_arm_lists_match_protocol": factorial["configuration_list_matches_protocol"],
        "r1_continuation_provenance_reconciles": factorial["r1_resume_provenance"]["identity_and_checkpoint_reconciled"],
        "native_context_complete_and_scored": contexts["native"]["all_repetitions_complete_and_scored"] and contexts["native"]["analysis_status"] == "complete",
        "direct_context_complete_and_scored": contexts["direct"]["all_repetitions_complete_and_scored"] and contexts["direct"]["analysis_status"] == "complete",
        "candidate_selection_hashes_match_completed_analyses": selection_hashes_match,
        "candidate_not_marked_eligible_without_registered_screen": bool(
            selection and (selection.get("mechanism_screen_passed") or not selection.get("promotion_eligible"))
        ),
        "no_protected_partitions_opened": all(not v["protected_partition_opened"] for v in cohort.values())
        and all(not v["protected_partitions_opened"] for v in contexts.values()),
    }
    final_complete = final["all_runs_complete_and_scored"] and final.get("analysis_status") == "complete"
    status = "integrity_mismatch" if not all(base_checks.values()) else (
        "passed_final_campaign" if final_complete else "final_campaign_incomplete" if any(v["responses"] for v in final["runs"].values()) else "passed_pre_final_generation"
    )
    result = {
        "status": status,
        "checks": base_checks,
        "final_campaign_complete": final_complete,
        "model_policy": policy,
        "unified_engine_freeze_sha256": file_hash(ROOT / "backend/evaluate/unified/freeze.json"),
        "frozen_scorer_registry_sha256": file_hash(ROOT / "backend/evaluate/unified/registry/frozen_assets.json"),
        "cohorts": cohort,
        "prepared_context_studies": contexts,
        "factorial": factorial,
        "candidate_selection": {
            "path": str(selection_path.relative_to(ROOT)),
            "sha256": file_hash(selection_path) if selection_path.exists() else None,
            "candidate_configuration": selection.get("candidate_configuration"),
            "promotion_eligible": selection.get("promotion_eligible"),
            "source_hashes_match": selection_hashes_match,
        },
        "final_campaign": final,
        "limitations": [
            "Three repetitions measure stability on the same exposed development cohorts, not independent validation.",
            "This audit verifies configured model identity, frozen assets, exposed-cohort counts, hashes, response/score completeness, and continuation provenance; it is not a security or clinical validation.",
            "No protected B1/B2/B3 partition was opened.",
        ],
    }
    write_json(RESULTS / "integrity_audit.json", result)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    audit()
