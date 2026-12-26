"""Diagnostic on the already inspected 106-case expert-labeled sample."""
from __future__ import annotations

import json
from pathlib import Path

from local_v3_common import RESULTS, write_json, sha
from agent.local_safety_v3 import LocalSafetyV3
import run_safety_external_human_validation_106 as source
from recover_safety_external_human_validation_106 import external_metrics

TRAIN = RESULTS / "local_v3_safety_training_20261215/manifest.json"
OLD = RESULTS / "v3_safety_external_human_validation_106"
OUT = RESULTS / "local_v3_safety_external_20261215"


def main():
    import torch
    torch.set_num_threads(3)
    manifest = json.loads(TRAIN.read_text(encoding="utf-8"))
    old_manifest = json.loads((OLD / "run_manifest.json").read_text(encoding="utf-8"))
    labels_file = OLD / "recovery_20261215/results.json"
    labels = json.loads(labels_file.read_text(encoding="utf-8"))["consensus_labels"]
    blob = source.fetch_bytes(source.EXAMPLE_PATH)
    if source.sha256(blob) != old_manifest["dataset_files"]["files"][source.EXAMPLE_PATH]:
        raise ValueError("Pinned external dataset checksum mismatch")
    examples = source.make_external_rows_from_rows(source.parquet_rows(blob))
    if {r["case_id"] for r in examples} != set(labels):
        raise ValueError("External case IDs differ")
    model = LocalSafetyV3(manifest["model_dir"], TRAIN)
    predictions = []
    for row in examples:
        result = model.classify(row["current_user_message"], row["role_tagged_history_json"])
        predictions.append({"case_id": row["case_id"], "label": labels[row["case_id"]],
                            "prediction": result.risk_type, **model.last_metrics})
    predicted = {r["case_id"]: r["prediction"] for r in predictions}
    write_json(OUT / "results.json", {"designation": "previously inspected external diagnostic, no threshold tuning",
               "training_manifest_sha256": sha(TRAIN), "labels_sha256": sha(labels_file),
               "source_sha256": source.sha256(blob), "metrics": external_metrics(predicted, labels),
               "predictions": predictions, "clinical_validation": False})


if __name__ == "__main__":
    main()
