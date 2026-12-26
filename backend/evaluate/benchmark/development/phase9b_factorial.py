"""Phase 9B 2x2 Router x Memory Gate causal development ablation."""
from __future__ import annotations
import copy
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "backend")]

from backend.evaluate.benchmark.development import phase7_stability as p7
from backend.evaluate.benchmark.development import phase8_screen as p8
from backend.evaluate.benchmark.development import phase9_adaptive_ranker_v3 as gate
from backend.evaluate.unified import commands
from backend.evaluate.unified.core import digest, file_hash, write_json

OUT = ROOT / "backend/evaluate/benchmark/results/phase9b/factorial"
DOC = ROOT / "docs/revision/phase_9b"
PROTOCOL = DOC / "00_factorial_preregistered_protocol.md"
REPS = ("p9b_factorial_r1", "p9b_factorial_r2", "p9b_factorial_r3")
ARM_IDS = ("A_fixed_standard", "B_dynamic_standard", "C_fixed_gate_v3", "D_dynamic_gate_v3")
# Registered campaign source identity. The manifest serializer round-tripped
# the configuration tuple as a JSON list; this stable hash keeps that in-flight
# run resumable after normalizing the Python object to an explicit list below.
REGISTERED_RUNNER_SHA256 = "8f742134b683fc5840836789e08e22e2be4566cbdbd43bd82d963e4e32faf3db"


def configurations():
    registered = {row["id"]: row for row in p7._configurations()}
    rows = []
    for name, base, routing, use_gate in (
        (ARM_IDS[0], "full_pipeline", "fixed", False),
        (ARM_IDS[1], "agentic", "evidence", False),
        (ARM_IDS[2], "full_pipeline", "fixed", True),
        (ARM_IDS[3], "agentic", "evidence", True),
    ):
        row = copy.deepcopy(registered[base])
        row.update(id=name, routing=routing)
        row["phase9b_gate"] = "phase9-evidence-sufficiency-v3" if use_gate else "standard_adaptive_listwise"
        rows.append(row)
    return rows


class FactorialAdapter:
    def __init__(self, adapter):
        self.adapter = adapter
    def __getattr__(self, name):
        return getattr(self.adapter, name)
    def __call__(self, inputs, config):
        self.adapter.embedding_cache = {}  # cold, equal cache state for each case/arm
        use_gate = config["id"] in (ARM_IDS[2], ARM_IDS[3])
        if not use_gate:
            return self.adapter(inputs, config)
        knowledge, memory = self.adapter.system.knowledge, self.adapter.system.memory
        original_retrieval = knowledge.retrieve_examples_with_embedding
        old_vectors = getattr(memory, "_phase9_query_vectors", None)
        memory._phase9_query_vectors = {}
        def capture(query, *args, **kwargs):
            result = original_retrieval(query, *args, **kwargs)
            if isinstance(result, tuple) and len(result) > 1 and result[1] is not None:
                memory._phase9_query_vectors[hashlib.sha256(str(query).encode()).hexdigest()] = result[1]
            return result
        knowledge.retrieve_examples_with_embedding = capture
        import soulmate_runtime.runtime as runtime_module
        original_runtime = runtime_module.Runtime
        class GateRuntime(original_runtime):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                if self._legacy_engine is not None:
                    raise RuntimeError("Phase 9B requires canonical graph runtime")
                self.engine.memory_selector = gate.AdaptiveRankerGateV3(self.gateway)
        runtime_module.Runtime = GateRuntime
        try:
            return self.adapter(inputs, config)
        finally:
            runtime_module.Runtime = original_runtime
            knowledge.retrieve_examples_with_embedding = original_retrieval
            memory._phase9_query_vectors.clear()
            if old_vectors is None:
                delattr(memory, "_phase9_query_vectors")
            else:
                memory._phase9_query_vectors = old_vectors


def identity(rep, cases, selection, safety_rows):
    from dataclasses import asdict
    from soulmate_runtime.config import GRAPH_POLICY
    return {
        "phase": "Phase 9B Router x Gate causal factorial", "benchmark": "B2",
        "split": "development", "replicate_id": rep, "case_count": len(cases),
        "selection_manifest_sha256": file_hash(p7.P5C / "B2/selection_manifest.json"),
        "case_jsonl_sha256": file_hash(p7.P5C / "B2/cases.jsonl"),
        "shared_safety_signature": safety_rows[0]["signature"] if safety_rows else None,
        "shared_safety_binding": "one fresh canonical decision per case and repetition shared across all four factorial arms",
        "model_policy": asdict(GRAPH_POLICY), "configurations": list(ARM_IDS),
        "router_factor": {"fixed": "FixedFullContextRouterV3", "dynamic": "EvidenceContextRouterV3"},
        "gate_factor": {"standard": "registered Adaptive/Listwise ranking", "adaptive": gate.GATE_VERSION},
        "cache_policy": "offline query embedding cache cleared for every case-arm; cold-start matched",
        "protocol_sha256": file_hash(PROTOCOL), "gate_sha256": file_hash(Path(gate.__file__)),
        "adapter_sha256": file_hash(ROOT / "backend/evaluate/unified/adapters.py"),
        "provider_sha256": file_hash(ROOT / "backend/evaluate/unified/provider.py"),
        "frozen_engine_sha256": file_hash(ROOT / "backend/evaluate/unified/freeze.json"),
        "factorial_runner_sha256": (REGISTERED_RUNNER_SHA256 if rep == REPS[0]
                                    else file_hash(Path(__file__))),
        "p7_runner_sha256": file_hash(Path(p7.__file__)), "price_snapshot": p7.PRICE_SNAPSHOT,
        "provider_random_seed_supported": False, "protected_partitions_opened": False,
        "raw_case_text_persisted_in_summary": False,
    }


def run_one(rep):
    if rep not in REPS: raise ValueError(f"Unknown repetition: {rep}")
    p7.verify_engine_freeze(True)
    cases, selection = p7._load_cases("B2")
    if len(cases) != 72: raise ValueError("B2 exposed development cohort changed")
    root = OUT / rep
    safety = p8._run_safety(cases, file_hash(p7.P5C / "B2/selection_manifest.json"),
                            run_id=rep, run_root=root)
    base = p7._make_adapter("B2", cases, safety)
    bound = p7._TrackedBoundAdapter(FactorialAdapter(base), cases, safety)
    ident = identity(rep, cases, selection, safety)
    bound.install_shared_safety()
    try:
        manifest = p7._collect_resumable(cases, configurations(), bound, root / "run", ident, "development")
    finally:
        bound.restore_safety()
        memory = getattr(base.system, "memory", None)
        if memory is not None and hasattr(memory, "close"): memory.close()
    from backend.evaluate.benchmark.development import phase7_b2_score_compat as compat
    compat.install()
    reports = {}
    for metric in ("primary", "supplementary"):
        report = commands.score("B2", root / "run", metric=metric)
        write_json(root / "run/reports" / f"{metric}.json", report)
        reports[metric] = {"metric": report.get("metric"), "configurations": report.get("configurations")}
    completion = {"replicate": rep, "manifest_signature": manifest["signature"],
                  "expected_responses": manifest["expected"], "response_files": len(list((root / "run/responses").glob("*.json"))),
                  "failure_files": len(list((root / "run/failures").glob("*.json"))), "reports": reports}
    write_json(root / "generation_completion.json", completion)
    print(json.dumps(completion, indent=2), flush=True)
    return completion


if __name__ == "__main__":
    args = sys.argv[1:]
    for rep in (REPS if not args or args == ["all"] else args): run_one(rep)
