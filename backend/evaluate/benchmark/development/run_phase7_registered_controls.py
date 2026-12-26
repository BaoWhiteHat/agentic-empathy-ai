"""One-pass Phase 7 runs for registered non-primary development controls.

The Phase 7 architecture, adapters, and frozen scoring engine are reused as-is.
This supplementary runner creates independent manifests and never edits the
primary Phase 7 runner or the official Unified Benchmark Engine.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from backend.evaluate.benchmark.development import phase5c_unified as p5c
from backend.evaluate.benchmark.development import phase7_stability as p7
from backend.evaluate.unified.adapters import CONFIGURATIONS
from backend.evaluate.unified.core import file_hash, write_json
from backend.evaluate.unified import commands as frozen_commands


REPLICATE_ID = "p7controls_v1"
CONTROL_IDS = {
    benchmark: [config_id for config_id in p5c.CONFIG_IDS[benchmark]
                if config_id not in p7.PRIMARY_CONFIG_IDS]
    for benchmark in p7.BENCHMARKS
}
ADDENDUM = p7.REPORT_DIR / "registered_control_addendum.md"
RUNNER = Path(__file__)


def _configuration_map() -> dict[str, dict]:
    return {row["id"]: row for row in CONFIGURATIONS}


def run_registered_controls() -> dict:
    p7.verify_architecture()
    if not ADDENDUM.is_file():
        raise FileNotFoundError(ADDENDUM)
    registered = _configuration_map()
    report = {
        "phase": "Phase 7 supplementary registered-control pass",
        "status": "running",
        "replicate_id": REPLICATE_ID,
        "architecture_freeze_sha256": file_hash(p7.ARCHITECTURE_FREEZE),
        "addendum_sha256": file_hash(ADDENDUM),
        "runner_sha256": file_hash(RUNNER),
        "control_ids": CONTROL_IDS,
        "benchmarks": {},
        "interpretation": "one fresh generation per case and control; descriptive development evidence only",
    }
    for benchmark, case_count in p7.BENCHMARKS.items():
        cases, selection = p7._load_cases(benchmark)
        if len(cases) != case_count:
            raise ValueError(f"Unexpected {benchmark} development cohort size: {len(cases)}")
        configs = [copy.deepcopy(registered[config_id]) for config_id in CONTROL_IDS[benchmark]]
        if any(config_id in p7.PRIMARY_CONFIG_IDS for config_id in (c["id"] for c in configs)):
            raise ValueError("Primary arms must not be duplicated in the control pass")

        safety_rows = p7._run_safety(benchmark, REPLICATE_ID, cases, selection)
        adapter = p7._make_adapter(benchmark, cases, safety_rows)
        bound = p7._TrackedBoundAdapter(adapter, cases, safety_rows)
        identity = p7._identity(benchmark, REPLICATE_ID, selection, safety_rows, adapter)
        identity.update({
            "subphase": "registered controls, one pass per development case",
            "control_addendum_sha256": file_hash(ADDENDUM),
            "control_runner_sha256": file_hash(RUNNER),
            "control_ids": [row["id"] for row in configs],
            "shared_safety_binding": "one fresh canonical LunaSafety decision per case, shared across this benchmark's registered control arms",
            "cache_policy": "cold process-local embedding response cache at benchmark start; shared and measured across control arms within the benchmark",
            "architecture_selection_use": False,
        })
        run_path = p7.RESULTS / benchmark / REPLICATE_ID / "registered_controls"
        bound.install_shared_safety()
        try:
            manifest = p7._collect_resumable(cases, configs, bound, run_path, identity, "development")
        finally:
            bound.restore_safety()
            memory = getattr(getattr(adapter, "system", None), "memory", None)
            if memory is not None and hasattr(memory, "close"):
                memory.close()

        metrics = ("primary", "supplementary") if benchmark in ("B2", "B3") else ("primary",)
        if benchmark == "B2":
            from backend.evaluate.benchmark.development.phase7_b2_score_compat import (
                assert_official_prompt_invariance,
                install,
            )
            install()
            prompt_check = assert_official_prompt_invariance(cases)
            write_json(run_path / "b2_scoring_compatibility.json", prompt_check)
        else:
            prompt_check = None
        scored = {}
        for metric in metrics:
            score = frozen_commands.score(benchmark, run_path, metric=metric)
            write_json(run_path / "reports" / f"{metric}.json", score)
            scored[metric] = score

        report["benchmarks"][benchmark] = {
            "case_count": len(cases),
            "expected_generations": manifest["expected"],
            "control_ids": [row["id"] for row in configs],
            "run_path": run_path.relative_to(p7.ROOT).as_posix(),
            "manifest_sha256": file_hash(run_path / "manifest.json"),
            "score_files": {metric: file_hash(run_path / "reports" / f"{metric}.json")
                            for metric in metrics},
            "b2_official_prompt_invariance": prompt_check,
        }
        print(f"{benchmark}: control scoring complete ({len(configs)} arms × {len(cases)} cases)", flush=True)

    report["status"] = "complete"
    output = p7.REPORT_DIR / "registered_control_run_manifest.json"
    write_json(output, report)
    print(json.dumps({"status": report["status"], "manifest": str(output),
                      "benchmarks": report["benchmarks"]}, indent=2))
    return report


if __name__ == "__main__":
    run_registered_controls()
