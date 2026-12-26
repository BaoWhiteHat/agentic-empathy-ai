"""Create a label-blind LongMemEval-S development/final split from unseen case IDs.

This script reads only question IDs from prior experiment outputs. It never opens
question text, histories, or answers from the proposed final partition.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
SOURCE = REPO / "backend/data/LongMemEval/longmemeval_s_cleaned.json"
BASE_MANIFEST = REPO / "backend/evaluate/benchmark/results/b2_200_revised/evaluation_sample_manifest.json"
RESULTS = REPO / "backend/evaluate/benchmark/results"
PHASE5 = RESULTS / "phase5_refinement"
OUT_DIR = RESULTS / "independent_final"
OUT = OUT_DIR / "b2_longmemeval_s_split_manifest.json"
SEED = "BME11-154-B2-split-v1-2026-12-14"
DEV_NEW_N = 150


def h(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def collect_prior_ids(source_ids: set[str], prior_dev_ids: set[str]) -> tuple[set[str], list[str]]:
    found = set(prior_dev_ids)
    scanned = []
    folders = [RESULTS / "b2_200", RESULTS / "b2_200_recent_history", RESULTS / "b2_200_revised"]
    for folder in folders:
        if not folder.exists():
            continue
        for path in folder.rglob("*.csv"):
            scanned.append(path.relative_to(REPO).as_posix())
            with path.open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    for key in ("case_id", "question_id"):
                        value = row.get(key)
                        if value and str(value) in source_ids:
                            found.add(str(value))
        for path in folder.rglob("*.jsonl"):
            scanned.append(path.relative_to(REPO).as_posix())
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    for key in ("case_id", "question_id"):
                        value = row.get(key)
                        if value and str(value) in source_ids:
                            found.add(str(value))
    for path in PHASE5.rglob("*.json"):
        if path == OUT:
            continue
        scanned.append(path.relative_to(REPO).as_posix())
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        def walk(node):
            if isinstance(node, dict):
                for key in ("case_id", "question_id"):
                    value = node.get(key)
                    if value and str(value) in source_ids:
                        found.add(str(value))
                for child in node.values():
                    walk(child)
            elif isinstance(node, list):
                for child in node:
                    walk(child)

        walk(data)
    return found, sorted(set(scanned))


def main() -> None:
    raw = SOURCE.read_bytes()
    rows = json.loads(raw)
    source_ids = {str(row["question_id"]) for row in rows}
    if len(rows) != 500 or len(source_ids) != 500:
        raise SystemExit("Expected 500 unique LongMemEval-S records")
    manifest_bytes = BASE_MANIFEST.read_bytes()
    base = json.loads(manifest_bytes)
    prior_dev_ids = {str(row["question_id"]) for row in base["cases"]}
    if len(prior_dev_ids) != 200 or not prior_dev_ids <= source_ids:
        raise SystemExit("The established 200-case development manifest is inconsistent")

    seen, scanned = collect_prior_ids(source_ids, prior_dev_ids)
    pool = sorted(source_ids - seen)
    if len(pool) != 300:
        raise SystemExit(f"Expected 300 case IDs unseen in prior result logs; found {len(pool)}")
    ranked = sorted(pool, key=lambda case_id: hashlib.sha256(f"{SEED}|{case_id}".encode()).hexdigest())
    additional_dev = sorted(ranked[:DEV_NEW_N])
    final_holdout = sorted(ranked[DEV_NEW_N:])
    development_ids = sorted(prior_dev_ids | set(additional_dev))
    if len(development_ids) != 350 or len(final_holdout) != 150:
        raise SystemExit("Development and final partitions do not have the requested sizes")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result = {
        "status": "frozen_ids_only_do_not_load_final_questions_or_answers_until_architecture_freeze",
        "dataset": "LongMemEval-S cleaned local release",
        "source_sha256": h(raw),
        "existing_200_case_development_manifest_sha256": h(manifest_bytes),
        "partition_seed": SEED,
        "selection_method": "Exclude every case ID found in historical B2 results, manifests, or Phase 5 development JSON; hash-rank remaining IDs using seed and ID only; use first 150 as additional development and remaining 150 as final evaluation.",
        "audit": {
            "source_unique_ids": len(source_ids),
            "previously_seen_ids": len(seen),
            "unseen_candidate_pool": len(pool),
            "files_scanned_for_ids": scanned,
            "question_text_or_answers_for_new_ids_opened": False,
        },
        "development_case_ids": {
            "historical_200": sorted(prior_dev_ids),
            "additional_150": additional_dev,
            "combined_count": len(development_ids),
        },
        "independent_final_holdout": {
            "case_ids": final_holdout,
            "count": len(final_holdout),
            "labels_and_text_not_embedded": True,
            "must_not_be_used_for_architecture_tuning": True,
            "evaluation_permitted_after_architecture_and_protocol_freeze": True,
        },
    }
    encoded = json.dumps(result, indent=2, ensure_ascii=False).encode("utf-8")
    OUT.write_bytes(encoded)
    (OUT.with_suffix(".sha256")).write_text(h(encoded) + "  " + OUT.name + "\n", encoding="ascii")
    print(json.dumps({"manifest": OUT.as_posix(), "source_ids": 500, "previously_seen": len(seen),
                      "additional_development": len(additional_dev), "sealed_final_holdout": len(final_holdout),
                      "source_sha256": result["source_sha256"], "manifest_sha256": h(encoded)}, indent=2))


if __name__ == "__main__":
    main()
