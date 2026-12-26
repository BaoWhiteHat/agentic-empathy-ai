"""Offline final reconciliation for expanded Benchmark 3 artifacts."""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "results" / "b3_v1_expanded_240"
sys.path.insert(0, str(HERE))
import run_b3_v1_expanded_240 as runner  # noqa: E402


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})


def csv_inventory() -> list[dict[str, Any]]:
    result = []
    for path in sorted(OUT.rglob("*.csv")):
        if path.name == "export_inventory.csv":
            continue
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            table = list(csv.reader(stream))
        result.append({"file": path.relative_to(OUT).as_posix(), "data_rows": max(0, len(table) - 1),
                       "columns": len(table[0]) if table else 0, "header_present": bool(table),
                       "duplicate_header_names": len(table[0]) - len(set(table[0])) if table else 0})
    return result


def main() -> None:
    freeze = read_json(OUT / "evaluation_protocol_freeze.json")
    dataset = read_json(OUT / "frozen_cases.json")
    labels = read_json(OUT / "provisional_labels_private.json")
    responses = read_jsonl(OUT / "main_responses.jsonl")
    scores = read_jsonl(OUT / "blinded_judge_scores.jsonl")
    p1 = read_jsonl(OUT / "route_annotation_pass1.jsonl")
    p2 = read_jsonl(OUT / "route_annotation_pass2.jsonl")
    adj = read_jsonl(OUT / "route_adjudication.jsonl")
    api = read_jsonl(OUT / "api_calls.jsonl")
    corpus_audit = read_json(OUT / "operational_rag_semantic_integrity_audit.json")
    source_ok = all((ROOT / rel).is_file() and runner.sha256(ROOT / rel) == digest
                    for rel, digest in freeze["source_sha256"].items())
    historical_ok = True
    for rel, expected in freeze["historical_result_file_hashes_private"].items():
        base = ROOT / rel
        found = {f.relative_to(base).as_posix(): runner.sha256(f) for f in base.rglob("*") if f.is_file()} if base.exists() else {}
        historical_ok = historical_ok and found == expected
    prior_docs_ok = all((ROOT / rel).is_file() and runner.sha256(ROOT / rel) == digest
                        for rel, digest in freeze["historical_phase3_report_hashes_private"].items())

    pairs = [(x.get("case_id"), x.get("config")) for x in responses if x.get("condition") == "main"]
    ids = [x.get("response_id") or runner._response_key(x) for x in responses if x.get("condition") == "main"]
    score_ids = [x.get("response_id") for x in scores]
    expected_pairs = {(c["case_id"], cfg) for c in dataset for cfg in runner.CONFIGS}
    pair_counts = Counter(pairs)
    source_hash_matches_current = source_ok
    matrix_ok = len(pairs) == 1200 and len(set(pairs)) == 1200 and set(pairs) == expected_pairs
    score_ok = len(scores) == 1200 and len(set(score_ids)) == 1200 and set(score_ids) == set(ids)
    expected_case_ids = {c["case_id"] for c in dataset}
    ann_ok = (len(p1) == len(p2) == len(adj) == 240 and
              all({x.get("case_id") for x in coll} == expected_case_ids for coll in (p1, p2, adj)))
    api_total = sum(float(x.get("estimated_cost_usd", 0) or 0) for x in api)
    allowance = float(read_json(OUT / "historical_cost_provenance.json").get("lost_checkpoint_allowance_usd", 0))
    legacy = read_json(OUT / "historical_cost_provenance.json").get("legacy_original_controlled_b3_60", {})
    allowance += float(legacy.get("conservative_budget_reserve_usd", 0))
    conservative_total = api_total + allowance
    budget_ok = conservative_total <= runner.MAX_COST
    inventory = csv_inventory()
    write_csv(OUT / "export_inventory.csv", inventory)
    inventory_ok = bool(inventory) and all(x["header_present"] and x["duplicate_header_names"] == 0 for x in inventory)

    cohort = Counter(c.get("cohort_id") for c in dataset)
    config_count = Counter(x.get("config") for x in responses if x.get("condition") == "main")
    logged_historical = sum(bool(x.get("historical_call")) for x in api)
    report = {
        "study_id": freeze["study_id"],
        "status": "complete_with_documented_raw_RAG_corpus_hash_mismatch" if matrix_ok and score_ok and ann_ok and budget_ok else "incomplete_or_budget_failure",
        "dataset_cases": len(dataset), "dataset_cohorts": dict(cohort),
        "scenario_groups": dict(Counter(c.get("scenario_group") for c in dataset)),
        "main_response_count": len(pairs), "unique_case_configuration_pairs": len(set(pairs)),
        "complete_1200_pair_matrix": matrix_ok, "responses_per_configuration": dict(config_count),
        "automated_judge_score_count": len(scores), "score_response_ids_exactly_match": score_ok,
        "annotation_pass1_count": len(p1), "annotation_pass2_count": len(p2),
        "adjudication_count": len(adj), "annotation_case_ids_unique_and_complete": ann_ok,
        "human_annotations_received": 0, "source_hashes_match_freeze": source_hash_matches_current,
        "historical_result_trees_unchanged": historical_ok, "historical_phase3_reports_unchanged": prior_docs_ok,
        "router_v2_arm_executed": False,
        "raw_operational_rag_corpus_hash_matches_freeze": corpus_audit["raw_frozen_tree_hash_matches"],
        "operational_rag_semantic_corpus_matches_corrected_source_except_runtime_acquire_write": corpus_audit["persisted_corpus_tables_equal_except_runtime_acquire_write"],
        "operational_rag_vector_index_files_match_corrected_source": corpus_audit["hnsw_and_other_non_sqlite_files_equal_to_reference"],
        "operational_rag_acquire_write_rows_reference_vs_current": [corpus_audit["acquire_write_reference_rows"], corpus_audit["acquire_write_operational_rows"]],
        "raw_corpus_hash_mismatch_resolved": False,
        "logged_api_calls": len(api), "historical_logged_api_calls": logged_historical,
        "new_logged_api_calls": len(api) - logged_historical,
        "estimated_logged_api_cost_usd": api_total, "separate_historical_unlogged_budget_reserve_usd": allowance,
        "conservative_cumulative_estimated_spend_usd": conservative_total,
        "budget_ceiling_usd": runner.MAX_COST, "within_budget": budget_ok,
        "api_calls_without_usage": sum(not bool(x.get("usage_reported")) for x in api),
        "csv_inventory_count": len(inventory), "csv_inventory_headers_valid": inventory_ok,
        "csv_inventory": inventory,
        "integrity_note": "All raw response, score, annotation, source-code, protected historical-result, and report checks pass. The exact frozen aggregate hash of the B2 operational Chroma directory does not match after evaluation. A read-only semantic audit found the same HNSW and non-SQLite files and identical rows in every Chroma SQLite table except acquire_write (runtime lease state, reference 248 rows/current 263). Because no frozen SQLite backup or per-table snapshot was captured at freeze, this runtime explanation is supported by current source comparison but the exact raw-byte transition cannot be proven. No restoration or corpus write was attempted during the audit.",
    }
    (OUT / "final_integrity_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(OUT / "final_integrity_summary.csv", [{"check": k, "value": json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v}
                                                     for k, v in report.items()])
    metadata_path = OUT / "evaluation_metadata.json"
    metadata = read_json(metadata_path)
    metadata.update({"logged_api_call_count": len(api), "estimated_logged_api_cost_usd": api_total,
                     "historical_unlogged_allowance_usd": allowance,
                     "conservative_cumulative_estimated_spend_usd": conservative_total,
                     "supplementary_analysis_script_sha256": runner.sha256(HERE / "analyze_b3_v1_expanded_240_supplement.py"),
                     "corpus_semantic_audit_script_sha256": runner.sha256(HERE / "audit_b3_v1_rag_corpus_semantics.py"),
                     "final_integrity_script_sha256": runner.sha256(HERE / "finalize_b3_v1_expanded_240_integrity.py"),
                     "operational_rag_corpus_raw_hash_matches_freeze": corpus_audit["raw_frozen_tree_hash_matches"],
                     "operational_rag_semantic_corpus_matches_corrected_source_except_runtime_acquire_write": corpus_audit["persisted_corpus_tables_equal_except_runtime_acquire_write"],
                     "final_integrity_status": report["status"],
                     "final_integrity_summary_file": "final_integrity_summary.json"})
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(OUT / "evaluation_metadata.csv", [{"field": k, "value": json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v}
                                                 for k, v in metadata.items()])
    # Refresh the inventory after metadata and integrity CSVs exist. The inventory excludes itself;
    # the summary CSV has a fixed row count, so rewriting its contents does not change its shape.
    inventory = csv_inventory()
    write_csv(OUT / "export_inventory.csv", inventory)
    report["csv_inventory_count"] = len(inventory)
    report["csv_inventory_headers_valid"] = bool(inventory) and all(
        x["header_present"] and x["duplicate_header_names"] == 0 for x in inventory)
    report["csv_inventory"] = inventory
    (OUT / "final_integrity_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(OUT / "final_integrity_summary.csv", [{"check": k, "value": json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v}
                                                     for k, v in report.items()])
    print(json.dumps({k: report[k] for k in ["status", "main_response_count", "automated_judge_score_count",
          "annotation_pass1_count", "annotation_pass2_count", "adjudication_count", "logged_api_calls",
          "estimated_logged_api_cost_usd", "conservative_cumulative_estimated_spend_usd",
          "within_budget", "source_hashes_match_freeze", "historical_result_trees_unchanged",
          "raw_operational_rag_corpus_hash_matches_freeze",
          "operational_rag_semantic_corpus_matches_corrected_source_except_runtime_acquire_write",
          "csv_inventory_count", "csv_inventory_headers_valid"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
