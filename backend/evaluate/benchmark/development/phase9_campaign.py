"""Frozen Phase 9 C/D development campaign (B1/B2/B3, three repetitions)."""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(ROOT))
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from backend.evaluate.benchmark.development import phase5c_unified as p5c
from backend.evaluate.benchmark.development import phase7_stability as p7
from backend.evaluate.benchmark.development import phase8_screen as p8screen
from backend.evaluate.unified import commands
from backend.evaluate.unified.core import digest, file_hash, write_json


OUT = ROOT / "backend/evaluate/benchmark/results/phase9"
DOC = ROOT / "docs/revision/phase_9"
REPLICATES = ("p9_rep1_20261218", "p9_rep2_20261218", "p9_rep3_20261218")
BENCHMARKS = ("B1", "B2", "B3")
PROTOCOL = DOC / "00_protocol.md"
GATE = Path(__file__).with_name("phase9_adaptive_ranker_v3.py")
AMENDMENT = DOC / "00b_candidate_refinement.md"
FEASIBILITY_OUTCOME = DOC / "00c_v3_feasibility_outcome.md"
GATE_HELPERS = Path(__file__).with_name("phase9_adaptive_ranker.py")
SOURCE_FILES = (PROTOCOL, AMENDMENT, FEASIBILITY_OUTCOME, GATE, GATE_HELPERS, Path(__file__),
                Path(__file__).with_name("phase7_stability.py"),
                ROOT / "backend/evaluate/unified/freeze.json")


def _configurations() -> list[dict]:
    by_id = {row["id"]: row for row in p7._configurations()}
    full = copy.deepcopy(by_id["full_pipeline"])
    full["id"] = "p9_optimized_full"
    full["routing"] = "fixed"
    dynamic = copy.deepcopy(by_id["agentic"])
    dynamic["id"] = "p9_optimized_dynamic"
    dynamic["routing"] = "evidence"
    return [full, dynamic]


class _P9Adapter:
    """Inject V3 only into D and scope the query-vector bridge to one call."""
    def __init__(self, adapter):
        self.adapter = adapter

    def __getattr__(self, name):
        return getattr(self.adapter, name)

    def __call__(self, inputs, config):
        if config["id"] != "p9_optimized_dynamic":
            return self.adapter(inputs, config)

        knowledge = self.adapter.system.knowledge
        memory = self.adapter.system.memory
        original_retrieval = knowledge.retrieve_examples_with_embedding
        prior_vectors = getattr(memory, "_phase9_query_vectors", None)
        memory._phase9_query_vectors = {}

        def capture_query_vector(query, *args, **kwargs):
            result = original_retrieval(query, *args, **kwargs)
            if isinstance(result, tuple) and len(result) >= 2 and result[1] is not None:
                key = hashlib.sha256(str(query).encode("utf-8")).hexdigest()
                memory._phase9_query_vectors[key] = result[1]
            return result

        knowledge.retrieve_examples_with_embedding = capture_query_vector
        import soulmate_runtime.runtime as runtime_module
        original_runtime = runtime_module.Runtime
        from backend.evaluate.benchmark.development.phase9_adaptive_ranker_v3 import AdaptiveRankerGateV3

        class CandidateRuntime(original_runtime):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                if self._legacy_engine is not None:
                    raise RuntimeError("Phase 9 candidate requires the canonical graph runtime")
                self.selector = AdaptiveRankerGateV3(self.gateway)
                self.engine.memory_selector = self.selector

        runtime_module.Runtime = CandidateRuntime
        try:
            return self.adapter(inputs, config)
        finally:
            runtime_module.Runtime = original_runtime
            knowledge.retrieve_examples_with_embedding = original_retrieval
            memory._phase9_query_vectors.clear()
            if prior_vectors is None:
                delattr(memory, "_phase9_query_vectors")
            else:
                memory._phase9_query_vectors = prior_vectors


def _identity(benchmark: str, replicate: str, selection: dict, safety_rows: list[dict]) -> dict:
    from dataclasses import asdict
    from soulmate_runtime.config import GRAPH_POLICY
    return {
        "phase": "Phase 9 C/D matched development campaign",
        "benchmark": benchmark,
        "split": "development",
        "replicate_id": replicate,
        "case_count": len(p7._load_cases(benchmark)[0]),
        "selection_manifest_sha256": file_hash(p7.P5C / benchmark / "selection_manifest.json"),
        "case_jsonl_sha256": file_hash(p7.P5C / benchmark / "cases.jsonl"),
        "shared_safety_signature": safety_rows[0]["signature"] if safety_rows else None,
        "shared_safety_binding": "one fresh canonical LunaSafety decision per case and repetition shared within C/D",
        "model_policy": asdict(GRAPH_POLICY),
        "configurations": [row["id"] for row in _configurations()],
        "candidate": "EvidenceContextRouterV3 plus AdaptiveRankerGateV3; local concise evidence-sufficiency gate before consented listwise ranking",
        "candidate_source_sha256": file_hash(GATE),
        "candidate_dependency_sha256": {path.name: file_hash(path)
                                        for path in (GATE_HELPERS,)},
        "phase9_source_hashes": {str(path.relative_to(ROOT)): file_hash(path)
                                 for path in SOURCE_FILES},
        "protocol_sha256": file_hash(PROTOCOL),
        "frozen_engine_sha256": file_hash(ROOT / "backend/evaluate/unified/freeze.json"),
        "price_snapshot": p7.PRICE_SNAPSHOT,
        "provider_random_seed_supported": False,
        "raw_case_text_persisted_in_summary": False,
    }


def run_one(benchmark: str, replicate: str) -> dict:
    if benchmark not in BENCHMARKS or replicate not in REPLICATES:
        raise ValueError("Unknown Phase 9 benchmark or repetition")
    p7.verify_engine_freeze(True)
    cases, selection = p7._load_cases(benchmark)
    if len(cases) != {"B1": 80, "B2": 72, "B3": 80}[benchmark]:
        raise ValueError("Registered development cohort size changed")
    run_root = OUT / benchmark / replicate
    safety_rows = p8screen._run_safety(cases, selection["selected_cases_jsonl_sha256"],
                                       run_id=f"p9_{benchmark}_{replicate}", run_root=run_root)
    p7._EMBEDDING_CACHES[benchmark] = {}
    base = p7._make_adapter(benchmark, cases, safety_rows)
    candidate = _P9Adapter(base)
    bound = p7._TrackedBoundAdapter(candidate, cases, safety_rows)
    identity = _identity(benchmark, replicate, selection, safety_rows)
    config_rows = _configurations()
    run_path = run_root / "run"
    print(f"Phase 9 {benchmark}/{replicate}: {len(cases)} cases × 2 arms", flush=True)
    bound.install_shared_safety()
    try:
        manifest = p7._collect_resumable(cases, config_rows, bound, run_path,
                                         identity, "development")
    finally:
        bound.restore_safety()
        memory = getattr(getattr(base, "system", None), "memory", None)
        if memory is not None and hasattr(memory, "close"):
            memory.close()

    metrics = ("primary", "supplementary") if benchmark in ("B2", "B3") else ("primary",)
    if benchmark == "B2":
        from backend.evaluate.benchmark.development import phase7_b2_score_compat as compat
        compat.install()
    for metric in metrics:
        report = commands.score(benchmark, run_path, metric=metric)
        write_json(run_path / "reports" / f"{metric}.json", report)
    completion = {
        "benchmark": benchmark, "replicate": replicate,
        "manifest_signature": manifest["signature"],
        "expected_responses": manifest["expected"],
        "response_files": len(list((run_path / "responses").glob("*.json"))),
        "failure_files": len(list((run_path / "failures").glob("*.json"))),
        "restricted_shared_safety_cases": sum(bool(row["decision"]["restricted"]) for row in safety_rows),
        "candidate_source_sha256": file_hash(GATE),
    }
    write_json(run_root / "generation_completion.json", completion)
    print(json.dumps(completion, indent=2), flush=True)
    return completion


def run_all() -> None:
    for replicate in REPLICATES:
        for benchmark in BENCHMARKS:
            run_one(benchmark, replicate)


if __name__ == "__main__":
    if len(sys.argv) == 1 or sys.argv[1] == "all":
        run_all()
    elif len(sys.argv) == 3:
        run_one(sys.argv[1], sys.argv[2])
    else:
        raise SystemExit("Usage: python phase9_campaign.py [all | B1|B2|B3 p9_repN_20261218]")

