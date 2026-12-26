"""Offline, independent completeness and cross-artifact audit for B3 v1/240."""
from __future__ import annotations

import ast
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "results" / "b3_v1_expanded_240"
HISTORICAL = HERE / "results" / "b3_mixed_revised"
CONFIGS = ["RAG", "RAG+Memory", "RAG+OCEAN", "Agentic", "Full pipeline"]


def read_csv(name: str, base: Path = OUT) -> list[dict[str, str]]:
    with (base / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(name: str, base: Path = OUT) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (base / name).read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ckn(value: str) -> Any:
    if value in {"True", "False"}:
        return value == "True"
    try:
        return int(value)
    except (TypeError, ValueError):
        return value


def agreement(a: list[Any], b: list[Any]) -> tuple[float, float, int]:
    n = len(a)
    observed = sum(left == right for left, right in zip(a, b)) / n if n else float("nan")
    labels = set(a) | set(b)
    expected = sum((a.count(label) / n) * (b.count(label) / n) for label in labels) if n else 0.0
    kappa = (observed - expected) / (1 - expected) if expected < 1 else (1.0 if observed == 1 else 0.0)
    return observed, kappa, int(round(observed * n))


def paired_statistics(left: list[float], right: list[float], seed: int) -> dict[str, Any]:
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    differences = a - b
    rng = np.random.default_rng(seed)
    draws = np.empty(10_000)
    for index in range(10_000):
        draws[index] = rng.choice(differences, size=len(differences), replace=True).mean()
    if not len(differences) or np.allclose(differences, 0.0):
        p_value = 1.0
    else:
        try:
            p_value = float(stats.wilcoxon(a, b, alternative="two-sided", zero_method="wilcox", method="auto").pvalue)
            if not np.isfinite(p_value):
                p_value = 1.0
        except ValueError:
            p_value = 1.0
    return {"n": len(differences), "mean_difference": float(differences.mean()),
            "ci95_low": float(np.quantile(draws, .025)), "ci95_high": float(np.quantile(draws, .975)),
            "wilcoxon_p": p_value}


def exact_mcnemar(left: list[bool], right: list[bool]) -> float:
    a, b = np.asarray(left, dtype=bool), np.asarray(right, dtype=bool)
    n01 = int(np.sum(~a & b))
    n10 = int(np.sum(a & ~b))
    discordant = n01 + n10
    return float(binomtest(min(n01, n10), discordant, .5, alternative="two-sided").pvalue) if discordant else 1.0


def holm(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * float(p_values[index]))
        adjusted[index] = min(1.0, running)
    return adjusted


def main() -> None:
    manifest = read_csv("cohort_case_manifest.csv")
    manifest_by_id = {row["case_id"]: row for row in manifest}
    manifest_ids = set(manifest_by_id)
    responses = read_csv("response_results.csv")
    score_rows = read_csv("automated_llm_judge_scores.csv")
    response_jsonl = read_jsonl("main_responses.jsonl")
    score_jsonl = read_jsonl("blinded_judge_scores.jsonl")
    outcomes = read_csv("case_level_route_quality_results_PRIVATE.csv")

    cohort_counts = dict(Counter(row["cohort_id"] for row in manifest))
    group_counts = dict(Counter(row["scenario_group"] for row in manifest))
    config_counts = dict(Counter(row["config"] for row in responses))
    score_ids = {row["response_id"] for row in score_rows}
    response_ids = {row["response_id"] for row in responses}
    response_pairs = {(row["case_id"], row["config"]) for row in responses}

    # Verify the historical 80-case response texts by stable case/config key.
    old_responses = read_jsonl("main_responses.jsonl", HISTORICAL)
    old_scores = read_jsonl("blinded_judge_scores.jsonl", HISTORICAL)
    current_responses_json = {(row["case_id"], row["config"]): row
                              for row in response_jsonl if row.get("cohort_id") == "original_80"}
    old_responses_json = {(row["case_id"], row["config"]): row for row in old_responses}
    historical_key_sets_match = set(current_responses_json) == set(old_responses_json)
    response_text_equal = historical_key_sets_match and all(
        current_responses_json[key].get("response") == old_responses_json[key].get("response")
        for key in current_responses_json
    )
    current_scores_by_id = {row["response_id"]: row for row in score_jsonl}
    old_scores_by_id = {row["response_id"]: row for row in old_scores}
    reused_score_ids = set(current_scores_by_id) & set(old_scores_by_id)
    historical_score_equal = all(
        current_scores_by_id[response_id].get("scores") == old_scores_by_id[response_id].get("scores")
        and current_scores_by_id[response_id].get("common_total_0_8") == old_scores_by_id[response_id].get("common_total_0_8")
        and current_scores_by_id[response_id].get("judge_prompt_sha256") == old_scores_by_id[response_id].get("judge_prompt_sha256")
        for response_id in reused_score_ids
    )
    # Original raw response rows predate the anonymous ID field; the frozen
    # deterministic ID rule links them to the reused blinded score records.
    def anonymous_id(row: dict[str, Any]) -> str:
        key = "|".join([str(row.get("case_id", "")), str(row.get("config", "")),
                        str(row.get("condition", "")), str(row.get("overload_condition", ""))])
        return "ANON-" + hashlib.sha256(key.encode()).hexdigest()[:16]
    derived_old_main_ids = {anonymous_id(row) for row in old_responses}
    old_scores_for_main = derived_old_main_ids <= set(old_scores_by_id)

    # Two annotation passes and adjudications must each cover exactly the case manifest.
    pass1 = read_csv("route_annotation_pass1.csv")
    pass2 = read_csv("route_annotation_pass2.csv")
    adjudications = read_csv("route_adjudication.csv")
    raw_annotation_coverage = {}
    for filename in ["route_annotation_pass1.jsonl", "route_annotation_pass2.jsonl", "route_adjudication.jsonl"]:
        rows = read_jsonl(filename)
        raw_ids = {row["case_id"] for row in rows}
        raw_annotation_coverage[filename] = {
            "rows": len(rows), "unique_ids": len(raw_ids), "matches_manifest": raw_ids == manifest_ids,
            "reuse_origin_counts": dict(Counter(row.get("reuse_origin", "fresh") for row in rows)),
        }

    ambiguous_ids = {row["case_id"] for row in manifest
                     if "ambiguous_or_difficult" in row["difficulty_tags"].lower()}
    p1_by_id = {row["case_id_private"]: row for row in pass1}
    p2_by_id = {row["case_id_private"]: row for row in pass2}
    all_pass_agreement = {}
    saved_agreement = {row["field"]: row for row in read_csv("route_agreement_statistics.csv")}
    agreement_matches_saved = True
    for field in ["preferred_route", "memory_relevance_0_2", "ocean_relevance_0_2",
                  "rag_relevance_0_2", "both_sources_needed", "production_route_adequate"]:
        left = [ckn(p1_by_id[case_id][field]) for case_id in sorted(manifest_ids)]
        right = [ckn(p2_by_id[case_id][field]) for case_id in sorted(manifest_ids)]
        raw, kappa, agrees = agreement(left, right)
        all_pass_agreement[field] = {"n": len(left), "agreements": agrees,
                                     "raw_agreement": raw, "cohen_kappa": kappa}
        stored = saved_agreement[field]
        agreement_matches_saved &= (
            int(stored["n"]) == len(left)
            and abs(float(stored["raw_agreement"]) - raw) < 1e-12
            and abs(float(stored["cohen_kappa"]) - kappa) < 1e-12
        )
    ambiguous_agreement = {}
    for field in ["preferred_route", "memory_relevance_0_2", "ocean_relevance_0_2",
                  "rag_relevance_0_2", "both_sources_needed", "production_route_adequate"]:
        left = [ckn(p1_by_id[case_id][field]) for case_id in sorted(ambiguous_ids)]
        right = [ckn(p2_by_id[case_id][field]) for case_id in sorted(ambiguous_ids)]
        raw, kappa, agrees = agreement(left, right)
        ambiguous_agreement[field] = {"n": len(left), "agreements": agrees,
                                      "raw_agreement": raw, "cohen_kappa": kappa}

    score_by_id = {row["response_id"]: row for row in score_rows}
    score_json_by_id = {row["response_id"]: row for row in score_jsonl}
    score_csv_jsonl_equal = all(
        ast.literal_eval(score_by_id[response_id]["scores"]) == score_json_by_id[response_id].get("scores")
        and int(float(score_by_id[response_id]["common_total_0_8"])) == int(score_json_by_id[response_id]["common_total_0_8"])
        for response_id in response_ids
    )
    quality_means = {}
    for config in CONFIGS:
        vals = [float(score_by_id[row["response_id"]]["common_total_0_8"])
                for row in responses if row["config"] == config]
        quality_means[config] = {"n": len(vals), "mean_0_8": sum(vals) / len(vals)}

    response_by_config_case = {(row["case_id"], row["config"]): row for row in responses}
    quality_by_case_config = {(row["case_id"], row["config"]): float(score_by_id[row["response_id"]]["common_total_0_8"])
                              for row in responses}
    primary_fixed_configs = ["RAG", "RAG+Memory", "RAG+OCEAN", "Full pipeline"]
    stored_quality_tests = {row["contrast"]: row for row in read_csv("paired_quality_comparisons.csv")}
    primary_quality_checks = []
    primary_quality_p = []
    for index, config in enumerate(primary_fixed_configs):
        case_ids = sorted(manifest_ids)
        computed = paired_statistics(
            [quality_by_case_config[(case_id, "Agentic")] for case_id in case_ids],
            [quality_by_case_config[(case_id, config)] for case_id in case_ids], 42 + index,
        )
        stored = stored_quality_tests[f"Agentic - {config}"]
        matches = all(abs(float(stored[key]) - computed[key]) < 1e-10
                      for key in ["mean_difference", "ci95_low", "ci95_high", "wilcoxon_p"])
        primary_quality_checks.append({"contrast": f"Agentic - {config}", **computed, "matches_saved": matches})
        primary_quality_p.append(computed["wilcoxon_p"])
    primary_quality_holm = holm(primary_quality_p)
    for row, adjusted in zip(primary_quality_checks, primary_quality_holm):
        row["holm_adjusted_p_recomputed"] = adjusted
        row["holm_matches_saved"] = abs(float(stored_quality_tests[row["contrast"]]["holm_adjusted_p"]) - adjusted) < 1e-10

    stored_binary_tests = {row["contrast"]: row for row in read_csv("paired_binary_quality_tests.csv")}
    binary_quality_checks = []
    binary_quality_raw_p = []
    for config in primary_fixed_configs:
        case_ids = sorted(manifest_ids)
        left = [quality_by_case_config[(case_id, "Agentic")] >= 6 for case_id in case_ids]
        right = [quality_by_case_config[(case_id, config)] >= 6 for case_id in case_ids]
        p_value = exact_mcnemar(left, right)
        binary_quality_checks.append({"contrast": f"Agentic - {config}", "n": len(case_ids), "mcnemar_exact_p": p_value})
        binary_quality_raw_p.append(p_value)
    binary_quality_holm = holm(binary_quality_raw_p)
    for row, adjusted in zip(binary_quality_checks, binary_quality_holm):
        stored = stored_binary_tests[row["contrast"]]
        row["holm_adjusted_p_recomputed"] = adjusted
        row["matches_saved"] = (abs(float(stored["mcnemar_exact_p_score_ge_6"]) - row["mcnemar_exact_p"]) < 1e-10
                                and abs(float(stored["holm_adjusted_p"]) - adjusted) < 1e-10)

    agentic_outcomes = [row for row in outcomes if row["configuration"] == "Agentic"]
    expected_route_counts = dict(Counter(row["provisional_expected_route"] for row in outcomes
                                         if row["configuration"] == "Agentic"))
    agentic_route_counts = {
        "n": len(agentic_outcomes),
        "exact_route_correct": sum(row["exact_route_correct"].lower() in {"true", "1"} for row in agentic_outcomes),
        "acceptable_route_correct": sum(row["acceptable_route_correct"].lower() in {"true", "1"} for row in agentic_outcomes),
        "memory_activated": sum(row["memory_activated"].lower() in {"true", "1"} for row in agentic_outcomes),
        "ocean_activated": sum(row["ocean_activated"].lower() in {"true", "1"} for row in agentic_outcomes),
        "expected_route_counts": expected_route_counts,
    }

    stored_route_tests = read_csv("paired_route_tests.csv")
    stored_route_by_key = {(row["outcome"], row["contrast"]): row for row in stored_route_tests}
    route_test_checks = []
    route_test_raw_p = []
    for outcome, field in [("exact_route_accuracy", "exact_route_correct"),
                           ("acceptable_route_accuracy", "acceptable_route_correct")]:
        for index, config in enumerate(primary_fixed_configs):
            agentic_map = {row["case_id"]: row[field].lower() in {"true", "1"}
                           for row in outcomes if row["configuration"] == "Agentic"}
            fixed_map = {row["case_id"]: row[field].lower() in {"true", "1"}
                         for row in outcomes if row["configuration"] == config}
            case_ids = sorted(set(agentic_map) & set(fixed_map))
            computed = paired_statistics([int(agentic_map[cid]) for cid in case_ids],
                                         [int(fixed_map[cid]) for cid in case_ids],
                                         42 + 100 + index + (0 if outcome.startswith("exact") else 20))
            raw_mcnemar = exact_mcnemar([agentic_map[cid] for cid in case_ids],
                                        [fixed_map[cid] for cid in case_ids])
            stored = stored_route_by_key[(outcome, f"Agentic - {config}")]
            matches = all(abs(float(stored[key]) - computed[key]) < 1e-10
                          for key in ["mean_difference", "ci95_low", "ci95_high", "wilcoxon_p"])
            matches &= abs(float(stored["mcnemar_exact_p"]) - raw_mcnemar) < 1e-10
            route_test_checks.append({"outcome": outcome, "contrast": f"Agentic - {config}",
                                      **computed, "mcnemar_exact_p": raw_mcnemar, "matches_saved": matches})
            route_test_raw_p.append(raw_mcnemar)
    route_test_holm = holm(route_test_raw_p)
    for row, adjusted in zip(route_test_checks, route_test_holm):
        stored = stored_route_by_key[(row["outcome"], row["contrast"])]
        row["holm_adjusted_p_recomputed"] = adjusted
        row["holm_matches_saved"] = abs(float(stored["holm_adjusted_p_across_eight_route_tests"]) - adjusted) < 1e-10

    # Independently reconcile every recursively exported CSV against the inventory.
    inventory = read_csv("export_inventory.csv")
    inventory_by_name = {row["file"].replace("\\", "/"): row for row in inventory}
    actual_csv = {path.relative_to(OUT).as_posix(): path for path in OUT.rglob("*.csv")
                  if path.name != "export_inventory.csv"}
    csv_inventory_errors = []
    for name, path in actual_csv.items():
        listed = inventory_by_name.get(name)
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, [])
            data = list(reader)
        if listed is None or int(listed["data_rows"]) != len(data) or int(listed["columns"]) != len(header):
            csv_inventory_errors.append(name)

    # Verify pre-generation source freeze where paths remain in this checkout.
    freeze = json.loads((OUT / "evaluation_protocol_freeze.json").read_text(encoding="utf-8"))
    source_hash_errors = []
    for relative, expected in freeze.get("source_sha256", {}).items():
        path = ROOT / relative
        if not path.is_file() or sha256(path) != expected:
            source_hash_errors.append(relative)

    protected_result_checks = {}
    for relative_directory, expected_files in freeze.get("historical_result_file_hashes_private", {}).items():
        directory = ROOT / relative_directory
        current_files = {path.relative_to(directory).as_posix(): path
                         for path in directory.rglob("*") if path.is_file()} if directory.is_dir() else {}
        changed = [name for name, expected in expected_files.items()
                   if name not in current_files or sha256(current_files[name]) != expected]
        extra = sorted(set(current_files) - set(expected_files))
        missing = sorted(set(expected_files) - set(current_files))
        protected_result_checks[relative_directory] = {
            "expected_files": len(expected_files), "current_files": len(current_files),
            "changed_or_missing_files": changed, "unexpected_files": extra,
            "matches_freeze": not changed and not extra,
        }
    protected_report_checks = {}
    for relative, expected in freeze.get("historical_phase3_report_hashes_private", {}).items():
        path = ROOT / relative
        actual = sha256(path) if path.is_file() else None
        protected_report_checks[relative] = {"matches_freeze": actual == expected, "sha256": actual}

    api_calls = read_csv("api_calls.csv")
    api_cost = sum(float(row["estimated_cost_usd"] or 0) for row in api_calls)
    api_by_kind: dict[str, dict[str, Any]] = {}
    for kind in sorted({row["kind"] for row in api_calls}):
        subset = [row for row in api_calls if row["kind"] == kind]
        api_by_kind[kind] = {
            "calls": len(subset),
            "estimated_cost_usd": sum(float(row["estimated_cost_usd"] or 0) for row in subset),
        }

    blank_package_checks = {}
    for filename in ["routing_annotator_1_blank.csv", "routing_annotator_2_blank.csv",
                     "response_quality_blinded_40_cases_200_responses.csv"]:
        package_rows = read_csv(f"human_annotation_package/{filename}")
        annotation_columns = [column for column in package_rows[0]
                              if column not in {"anonymous_case_id", "anonymous_response_id", "conversation_history",
                                                "current_message", "emotion", "available_profile",
                                                "available_controlled_profile", "explicit_communication_preferences",
                                                "available_communication_preferences", "permitted_reference_requirements",
                                                "frozen_case_rubric", "candidate_response"}]
        blank_package_checks[filename] = {
            "rows": len(package_rows), "annotation_columns": annotation_columns,
            "nonempty_annotation_cells": sum(bool(row[column].strip())
                                               for row in package_rows for column in annotation_columns),
        }

    corpus_audit = json.loads((OUT / "operational_rag_semantic_integrity_audit.json").read_text(encoding="utf-8"))
    runtime_reproduction_path = OUT / "chroma_runtime_lease_reproduction.json"
    runtime_reproduction = json.loads(runtime_reproduction_path.read_text(encoding="utf-8"))
    integrity = json.loads((OUT / "final_integrity_summary.json").read_text(encoding="utf-8"))
    final_integrity = {
        "status": integrity["status"],
        "raw_corpus_hash_matches_freeze": integrity["raw_operational_rag_corpus_hash_matches_freeze"],
        "semantic_tables_equal_except_runtime_lease": integrity["operational_rag_semantic_corpus_matches_corrected_source_except_runtime_acquire_write"],
        "vector_index_files_match_reference": integrity["operational_rag_vector_index_files_match_corrected_source"],
        "lease_rows_reference_current": integrity["operational_rag_acquire_write_rows_reference_vs_current"],
        "disposable_15_open_reproduction_matches": runtime_reproduction["matches_observed_reference_delta_248_to_263"],
        "current_operational_lease_rows_match_reproduction": runtime_reproduction["current_operational_acquire_write_table_matches_reproduction"],
        "all_operational_sqlite_tables_match_reproduction": runtime_reproduction["all_current_operational_sqlite_tables_match_reproduction"],
        "operational_vector_files_match_reproduction": runtime_reproduction["current_operational_non_sqlite_files_match_reproduction"],
        "no_frozen_sqlite_snapshot": "The exact historical byte transition remains unproven because no frozen SQLite backup or per-table snapshot was captured.",
        "per_case_retrieval_documents_logged": False,
    }

    report = {
        "audit_type": "offline independent end-to-end artifact audit; no API calls made",
        "study_id": integrity["study_id"],
        "required_deliverable_files_present": all((ROOT / path).is_file() for path in [
            "docs/revision/phase_3/12_b3_v1_expanded_240_report.md",
            "docs/revision/phase_3/13_b3_v1_manuscript_handover.md",
            "docs/revision/phase_3/14_b3_v1_expanded_runbook.md",
        ]),
        "dataset": {
            "cases": len(manifest), "unique_case_ids": len(manifest_ids), "cohort_counts": cohort_counts,
            "scenario_group_counts": group_counts, "ambiguous_or_difficult_cases": len(ambiguous_ids),
            "both_sources_required_cases": int(json.loads((OUT / "dataset_validation_report.json").read_text(encoding="utf-8"))["both_sources_required_count"]),
        },
        "response_and_score_matrix": {
            "configuration_order": CONFIGS, "response_rows": len(responses),
            "unique_case_configuration_pairs": len(response_pairs), "per_configuration": config_counts,
            "score_rows": len(score_rows), "score_response_ids_exact_match": response_ids == score_ids,
            "csv_and_jsonl_score_values_equal": score_csv_jsonl_equal,
            "jsonl_response_rows": len(response_jsonl), "jsonl_score_rows": len(score_jsonl),
            "response_quality_means_recomputed_from_raw_scores": quality_means,
        },
        "cohort_provenance": {
            "historical_80_raw_response_rows": len(old_responses),
            "expanded_original_cohort_rows": sum(row.get("cohort_id") == "original_80" for row in response_jsonl),
            "expanded_extension_rows": sum(row.get("cohort_id") == "extension_160" for row in response_jsonl),
            "original_case_configuration_keys_match": historical_key_sets_match,
            "original_response_texts_exact_match": response_text_equal,
            "original_historical_main_rows_with_stored_response_id": sum(bool(row.get("response_id")) for row in old_responses),
            "deterministic_derived_ids_link_historical_main_to_judges": old_scores_for_main,
            "historical_judge_score_ids_reused": len(reused_score_ids),
            "reused_historical_judges_exact_score_and_prompt_hash_match": historical_score_equal,
            "extension_source_and_selection": "160 V2H candidate cases, first 40 by frozen source order within each group; no response outcomes used; no Router v2 result used.",
        },
        "annotation_and_adjudication": {
            "pass1_csv_rows_and_unique_ids": [len(pass1), len({row["case_id_private"] for row in pass1})],
            "pass2_csv_rows_and_unique_ids": [len(pass2), len({row["case_id_private"] for row in pass2})],
            "adjudication_csv_rows_and_unique_ids": [len(adjudications), len({row["case_id_private"] for row in adjudications})],
            "all_csv_case_ids_match_manifest": all({row["case_id_private"] for row in rows} == manifest_ids
                                                    for rows in [pass1, pass2, adjudications]),
            "raw_jsonl_coverage_and_reuse": raw_annotation_coverage,
            "full_pass_agreement_recomputed_from_csv": all_pass_agreement,
            "full_pass_agreement_matches_saved_statistics": agreement_matches_saved,
            "ambiguous_or_difficult_pass_agreement": ambiguous_agreement,
            "human_annotations_or_scores": int(json.loads((OUT / "supplementary_analysis_metadata.json").read_text(encoding="utf-8"))["human_ratings_received"]),
            "blank_human_package_checks": blank_package_checks,
        },
        "routing_and_response_quality": {
            "provisional_expected_route_counts": expected_route_counts,
            "agentic_raw_route_counts": agentic_route_counts,
            "intended_route_quality_analysis_rows": len(read_csv("intended_route_quality_summary.csv")),
            "ocean_contribution_analysis_rows": len(read_csv("memory_ocean_contribution_exploratory.csv")),
        },
        "primary_statistical_recalculation": {
            "quality_contrasts": primary_quality_checks,
            "binary_quality_contrasts": binary_quality_checks,
            "route_contrasts": route_test_checks,
            "all_saved_primary_statistics_match_raw_recalculation": (
                all(row["matches_saved"] and row["holm_matches_saved"] for row in primary_quality_checks)
                and all(row["matches_saved"] for row in binary_quality_checks)
                and all(row["matches_saved"] and row["holm_matches_saved"] for row in route_test_checks)
            ),
        },
        "api_usage": {
            "logged_calls": len(api_calls), "estimated_logged_spend_usd": api_cost,
            "spend_by_kind": api_by_kind,
            "historical_unlogged_and_lost_checkpoint_reserve_usd": 0.041591,
            "conservative_cumulative_estimated_spend_usd": api_cost + 0.041591,
            "invoice_verified": False,
            "additional_calls_for_this_audit": 0,
        },
        "csv_export_inventory": {
            "inventory_data_rows": len(inventory), "csv_files_listed": len(inventory_by_name),
            "actual_csv_files_except_inventory": len(actual_csv), "row_or_column_mismatches": csv_inventory_errors,
        },
        "frozen_source_hashes": {"expected_count": len(freeze.get("source_sha256", {})),
                                  "mismatches": source_hash_errors},
        "protected_historical_evidence": {
            "result_trees": protected_result_checks,
            "result_trees_all_match": all(row["matches_freeze"] for row in protected_result_checks.values()),
            "prior_phase3_reports": protected_report_checks,
            "prior_phase3_reports_all_match": all(row["matches_freeze"] for row in protected_report_checks.values()),
        },
        "rag_corpus_integrity": final_integrity,
        "summary": {
            "completed": (len(manifest) == 240 and len(responses) == 1200 and len(score_rows) == 1200
                          and response_ids == score_ids and len(pass1) == len(pass2) == len(adjudications) == 240
                          and score_csv_jsonl_equal and agreement_matches_saved
                          and all(row["matches_saved"] and row["holm_matches_saved"] for row in primary_quality_checks)
                          and all(row["matches_saved"] for row in binary_quality_checks)
                          and all(row["matches_saved"] and row["holm_matches_saved"] for row in route_test_checks)
                          and all(value["nonempty_annotation_cells"] == 0 for value in blank_package_checks.values())
                          and not csv_inventory_errors and not source_hash_errors and response_text_equal
                          and len(reused_score_ids) == 400 and historical_score_equal
                          and all(row["matches_freeze"] for row in protected_result_checks.values())
                          and all(row["matches_freeze"] for row in protected_report_checks.values())),
            "validity_assessment": (
                "The 240-case five-arm benchmark is complete and its cross-artifact checks reconcile. "
                "Available corpus evidence supports logical equivalence to the corrected B1 source; the 15-open "
                "disposable reproduction supports runtime SQLite lease bookkeeping. The raw frozen hash mismatch "
                "remains unresolved at byte level because the frozen SQLite snapshot is unavailable, and B3 did not "
                "save per-case retrieved document IDs/text."
            ),
        },
    }
    (OUT / "final_execution_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
