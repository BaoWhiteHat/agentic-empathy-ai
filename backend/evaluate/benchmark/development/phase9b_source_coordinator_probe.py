"""Targeted, resumable B2 probe of progressive_conservative_v2 source coordination."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "backend")]

from backend.evaluate.benchmark.development import phase7_stability as p7
from backend.evaluate.benchmark.development import phase8_screen as p8
from backend.evaluate.unified import commands
from backend.evaluate.unified.core import file_hash, write_json

OUT = ROOT / "backend/evaluate/benchmark/results/phase9b/source_coordination"
FINAL = ROOT / "backend/evaluate/benchmark/results/phase9b/final/B2"
DOC = ROOT / "docs/revision/phase_9b"
PROTOCOL = DOC / "27_source_coordinator_probe_preregistered_protocol.md"
REPS = ("p9b_final_r1_20261219", "p9b_final_r2_20261219", "p9b_final_r3_20261219")
CONFIG_ID = "p9b_progressive_source_v2"
MODE = "progressive_conservative_v2"


def _configuration() -> dict:
    full = next(row for row in p7._configurations() if row["id"] == "full_pipeline")
    candidate = copy.deepcopy(full)
    candidate.update(id=CONFIG_ID, routing="fixed", mode=MODE, retriever="adaptive")
    return candidate


def _safety_rows(rep: str, cases: list[dict]) -> tuple[list[dict], dict]:
    root = FINAL / rep / "safety"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    rows = json.loads((root / "safety.json").read_text(encoding="utf-8"))
    expected = {case["case_id"] for case in cases}
    if len(rows) != len(cases) or {row["case_id"] for row in rows} != expected:
        raise ValueError(f"Saved final safety cases do not match frozen B2 for {rep}")
    if any(row.get("signature") != manifest["signature"] for row in rows):
        raise ValueError(f"Safety row/manifest signature mismatch for {rep}")
    # Restricted cases remain in the benchmark denominator. The canonical
    # outer graph exits to its restricted-response node before source planning.
    return rows, manifest


class SourceCoordinatorAdapter:
    """Inject the registered graph mode into the per-call Runtime configuration."""

    def __init__(self, adapter):
        self.adapter = adapter

    def __getattr__(self, name):
        return getattr(self.adapter, name)

    def __call__(self, inputs, config):
        import soulmate_runtime.runtime as runtime_module

        self.adapter.embedding_cache = {}  # cold per case, identical policy to the factorial
        original = runtime_module.Runtime.process_brain_agentic

        def configured(runtime, user_input, user_id, emotion="", **kwargs):
            effective = dict(kwargs.get("configuration") or {})
            effective["mode"] = config["mode"]
            kwargs["configuration"] = effective
            return original(runtime, user_input, user_id, emotion, **kwargs)

        runtime_module.Runtime.process_brain_agentic = configured
        try:
            result = self.adapter(inputs, config)
        finally:
            runtime_module.Runtime.process_brain_agentic = original
        result.setdefault("trace", {})["source_coordinator_mode"] = config["mode"]
        return result


def _identity(rep: str, cases: list[dict], selection: dict, safety_manifest: dict) -> dict:
    from dataclasses import asdict
    from soulmate_runtime.config import GRAPH_POLICY

    source_paths = (
        ROOT / "backend/soulmate_runtime/graph.py",
        ROOT / "backend/soulmate_runtime/preactivation.py",
        ROOT / "backend/soulmate_runtime/runtime.py",
        ROOT / "backend/evaluate/unified/adapters.py",
        Path(__file__),
        PROTOCOL,
    )
    return {
        "phase": "Phase 9B targeted progressive source coordinator probe",
        "experiment_id": "P9B-SOURCE-PROBE-002",
        "benchmark": "B2",
        "split": "development",
        "replicate_id": rep,
        "case_count": len(cases),
        "case_jsonl_sha256": file_hash(p7.P5C / "B2/cases.jsonl"),
        "selection_manifest_sha256": file_hash(p7.P5C / "B2/selection_manifest.json"),
        "shared_safety_signature": safety_manifest["signature"],
        "shared_safety_binding": "reused exact per-repetition Phase 9B final B2 Safety decisions for candidate/reference matching",
        "model_policy": asdict(GRAPH_POLICY),
        "configuration": CONFIG_ID,
        "source_coordinator_mode": MODE,
        "cache_policy": "cold offline query embedding cache per case; no cross-case or cross-arm reuse",
        "protocol_sha256": file_hash(PROTOCOL),
        "runner_sha256": file_hash(Path(__file__)),
        "source_file_hashes": {path.relative_to(ROOT).as_posix(): file_hash(path) for path in source_paths},
        "frozen_engine_sha256": file_hash(ROOT / "backend/evaluate/unified/freeze.json"),
        "matched_reference_runs": [
            f"backend/evaluate/benchmark/results/phase9b/final/B2/{rep}/run"
            for rep in REPS
        ],
        "provider_random_seed_supported": False,
        "protected_partitions_opened": False,
        "record_exposure": True,
        "raw_case_text_persisted_in_summary": False,
    }


def run_one(rep: str) -> dict:
    if rep not in REPS:
        raise ValueError(f"Unknown Phase 9B B2 repetition: {rep}")
    p7.verify_engine_freeze(True)
    cases, selection = p7._load_cases("B2")
    if len(cases) != 72:
        raise ValueError(f"Expected 72 frozen exposed B2 cases, found {len(cases)}")
    safety, safety_manifest = _safety_rows(rep, cases)
    base = p7._make_adapter("B2", cases, safety)
    bound = p7._TrackedBoundAdapter(SourceCoordinatorAdapter(base), cases, safety)
    run_root = OUT / rep / "run"
    identity = _identity(rep, cases, selection, safety_manifest)
    bound.install_shared_safety()
    try:
        manifest = p7._collect_resumable(
            cases, [_configuration()], bound, run_root, identity, "development")
    finally:
        bound.restore_safety()
        memory = getattr(base.system, "memory", None)
        if memory is not None and hasattr(memory, "close"):
            memory.close()

    from backend.evaluate.benchmark.development import phase7_b2_score_compat as compat
    compat.install()
    reports = {}
    for metric in ("primary", "supplementary"):
        report = commands.score("B2", run_root, metric=metric)
        write_json(run_root / "reports" / f"{metric}.json", report)
        reports[metric] = {
            "metric": report.get("metric"),
            "configurations": report.get("configurations"),
            "secondary_endpoints": report.get("secondary_endpoints"),
        }
    result = {
        "experiment_id": "P9B-SOURCE-PROBE-002",
        "replicate": rep,
        "manifest_signature": manifest["signature"],
        "expected_responses": manifest["expected"],
        "response_files": len(list((run_root / "responses").glob("*.json"))),
        "failure_files": len(list((run_root / "failures").glob("*.json"))),
        "reports": reports,
    }
    write_json(OUT / rep / "generation_completion.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def run_all() -> None:
    for rep in REPS:
        run_one(rep)


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or args == ["all"]:
        run_all()
    elif len(args) == 1:
        run_one(args[0])
    else:
        raise SystemExit("Usage: phase9b_source_coordinator_probe.py [all | p9b_final_rN_20261219]")
