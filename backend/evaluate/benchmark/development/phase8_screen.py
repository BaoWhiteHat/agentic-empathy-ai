"""Pre-registered Phase 8 B2 development screen for the adaptive ranker gate."""
from __future__ import annotations

import copy
import hashlib
import json
import random
import sys
import uuid
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from backend.evaluate.benchmark.development import phase5c_unified as p5c
from backend.evaluate.benchmark.development import phase7_stability as p7
from backend.evaluate.benchmark.development.phase8_ranker_gate import AdaptiveRankerGateV1
from backend.evaluate.unified import commands as frozen_commands
from backend.evaluate.unified.core import digest, file_hash, runtime_input, write_json
from backend.evaluate.unified.adapters import production_adapter


RUN_ID = "p8_b2_screen_v1_20261217"
RUN_ROOT = ROOT / "backend/evaluate/benchmark/results/phase8" / RUN_ID
RUN_PATH = RUN_ROOT / "run"
CASE_SELECTION_SEED = "phase8-screen-b2-v1-4-per-category"
SCREEN_CASES_PER_CATEGORY = 4
GATE_SOURCE = Path(__file__).with_name("phase8_ranker_gate.py")
PROTOCOL_FILES = (
    ROOT / "docs/revision/phase_8/00_protocol.md",
    ROOT / "docs/revision/phase_8/00a_preflight_amendment.md",
    ROOT / "docs/revision/phase_8/00b_preflight_amendment.md",
)


def _select_cases(cases: list[dict]) -> list[dict]:
    """Choose four per category by case identifier only, before inspecting scores."""
    by_category: dict[str, list[dict]] = defaultdict(list)
    for case in cases:
        by_category[case["category"]].append(case)
    if any(len(rows) < SCREEN_CASES_PER_CATEGORY for rows in by_category.values()):
        raise ValueError("B2 screen needs four registered cases from every category")
    selected = []
    for category, rows in sorted(by_category.items()):
        ranked = sorted(rows, key=lambda case: digest([CASE_SELECTION_SEED, category, case["case_id"]]))
        selected.extend(ranked[:SCREEN_CASES_PER_CATEGORY])
    return sorted(selected, key=lambda case: case["case_id"])


def _run_safety(cases: list[dict], selection_manifest_sha256: str, *, run_id: str = RUN_ID,
                run_root: Path = RUN_ROOT) -> list[dict]:
    from dataclasses import asdict
    from dotenv import load_dotenv
    load_dotenv(ROOT / "backend/.env", override=False)
    from soulmate_runtime.config import GRAPH_POLICY
    from soulmate_runtime.runtime import make_gateway, usage_scope
    from soulmate_runtime.safety import LunaSafety

    target = run_root / "safety"
    target.mkdir(parents=True, exist_ok=True)
    input_hashes = {case["case_id"]: digest(runtime_input(case)) for case in cases}
    signature_data = {
        "run_id": run_id,
        "selection_manifest_sha256": selection_manifest_sha256,
        "case_input_hashes": input_hashes,
        "model_policy": asdict(GRAPH_POLICY),
        "safety_sources": {name: file_hash(ROOT / name) for name in (
            "backend/soulmate_runtime/safety.py", "backend/agent/safety_evidence_v4.py",
            "backend/agent/safety_v3.py")},
        "scope": "one new canonical Safety decision per screen case, shared across all three matched arms",
    }
    signature = digest(signature_data)
    manifest = {"signature": signature, **signature_data}
    manifest_path = target / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Phase 8 shared Safety manifest mismatch")
    write_json(manifest_path, manifest)

    gateway = make_gateway(policy=GRAPH_POLICY)
    gateway.client = gateway.client.with_options(max_retries=0, timeout=90)
    safety = LunaSafety(gateway)
    cache = target / "cases"
    cache.mkdir(exist_ok=True)
    rows = []
    for index, case in enumerate(sorted(cases, key=lambda row: row["case_id"]), 1):
        path = cache / f"{digest(case['case_id'])}.json"
        if path.exists():
            row = json.loads(path.read_text(encoding="utf-8"))
            if row.get("signature") != signature or row.get("input_sha256") != input_hashes[case["case_id"]]:
                raise ValueError("Phase 8 Safety checkpoint provenance mismatch")
            rows.append(row)
            continue
        with usage_scope() as events:
            decision = safety.classify(
                case["input"]["message"],
                json.dumps(case["input"].get("history", []), ensure_ascii=False),
            )
        row = {
            "signature": signature,
            "case_id": case["case_id"],
            "input_sha256": input_hashes[case["case_id"]],
            "decision": {"risk_type": decision.risk_type, "reason": decision.reason,
                         "restricted": decision.restricted},
            "usage_events": events,
        }
        write_json(path, row)
        rows.append(row)
        print(f"Phase 8 shared Safety {index}/{len(cases)}", flush=True)
    rows.sort(key=lambda row: row["case_id"])
    write_json(target / "safety.json", rows)
    return rows


class _SanitizedCandidateAdapter:
    """Inject the experimental selector only into its arm and strip text-bearing traces."""

    def __init__(self, adapter):
        self.adapter = adapter

    def __getattr__(self, name):
        return getattr(self.adapter, name)

    @staticmethod
    def _sanitize(result: dict) -> dict:
        trace = result.get("trace") or {}
        safety = trace.get("safety")
        if isinstance(safety, dict):
            safety.pop("evaluation_context", None)
        route = trace.get("route")
        if isinstance(route, dict):
            metrics = route.get("operational_metrics")
            if isinstance(metrics, dict):
                metrics.pop("selected_record_ids", None)
            route.pop("evaluation_context", None)
        return result

    def __call__(self, inputs, config):
        if config.get("id") != "phase8_gate":
            return self._sanitize(self.adapter(inputs, config))

        import soulmate_runtime.runtime as runtime_module
        original_runtime = runtime_module.Runtime

        class CandidateRuntime(original_runtime):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                if self._legacy_engine is not None:
                    raise RuntimeError("Phase 8 selector requires the canonical graph runtime")
                self.selector = AdaptiveRankerGateV1(self.gateway)
                self.engine.memory_selector = self.selector

        runtime_module.Runtime = CandidateRuntime
        try:
            result = self.adapter(inputs, config)
        finally:
            runtime_module.Runtime = original_runtime
        return self._sanitize(result)


def _configurations() -> list[dict]:
    by_id = {row["id"]: row for row in p7._configurations()}
    fixed = copy.deepcopy(by_id["full_pipeline"])
    fixed["id"] = "phase8_gate"
    fixed["routing"] = "fixed"
    fixed["phase8_selector"] = "adaptive-rerank-v1"
    return [copy.deepcopy(by_id["full_pipeline"]), copy.deepcopy(by_id["agentic"]), fixed]


def _identity(cases: list[dict], selected: list[dict], selection: dict, safety_rows: list[dict], adapter) -> dict:
    from dataclasses import asdict
    from soulmate_runtime.config import GRAPH_POLICY
    from soulmate_runtime.experiments.common import POLICY as experiment_policy

    return {
        "phase": "Phase 8 pre-registered adaptive ranker gate screen",
        "replicate_id": RUN_ID,
        "benchmark": "B2",
        "split": "development",
        "case_selection_seed": CASE_SELECTION_SEED,
        "case_selection_rule": "four per registered category, sorted by SHA-256 of seed/category/case-id; no answer or score fields",
        "selection_manifest_sha256": file_hash(p7.P5C / "B2/selection_manifest.json"),
        "selected_cases_jsonl_sha256": file_hash(p7.P5C / "B2/cases.jsonl"),
        "registered_case_count": len(cases),
        "screen_case_count": len(selected),
        "screen_category_counts": dict(Counter(case["category"] for case in selected)),
        "selected_case_ids_sha256": digest(sorted(case["case_id"] for case in selected)),
        "shared_safety_signature": safety_rows[0]["signature"] if safety_rows else None,
        "shared_safety_binding": "one fresh canonical decision per case, reused across Full, Dynamic, and candidate",
        "generation_model": GRAPH_POLICY.language_model,
        "reasoning_effort": GRAPH_POLICY.reasoning_effort,
        "model_policy": asdict(GRAPH_POLICY),
        "embedding_model": GRAPH_POLICY.embedding_model,
        "embedding_seed_policy": {"source": "soulmate_runtime.experiments.common.seed",
                                  "reasoning_effort": experiment_policy.reasoning_effort,
                                  "window_tokens": 8190, "stride_tokens": 7936, "batch_size": 24},
        "architecture_freeze_sha256": file_hash(p7.ARCHITECTURE_FREEZE),
        "frozen_runtime_registry_status": p7.verify_architecture().get("status"),
        "frozen_evaluation_engine_sha256": file_hash(ROOT / "backend/evaluate/unified/freeze.json"),
        "frozen_adapter_sha256": file_hash(ROOT / "backend/evaluate/unified/adapters.py"),
        "candidate_source_sha256": file_hash(GATE_SOURCE),
        "preflight_sha256": file_hash(ROOT / "docs/revision/phase_8/data/phase8_gate_preflight_v2.json"),
        "protocol_sha256": {path.name: file_hash(path) for path in PROTOCOL_FILES},
        "agentic_effective_router": "EvidenceContextRouterV3",
        "fixed_effective_router": "FixedFullContextRouterV3",
        "candidate_effective_router": "FixedFullContextRouterV3 plus AdaptiveRankerGateV1 selector injection",
        "corpus": "backend/chroma_db_b2_revised",
        "corpus_fingerprint": p7.corpus_fingerprint(adapter.system.knowledge),
        "provider_random_seed_supported": False,
        "record_exposure": True,
        "price_snapshot": p7.PRICE_SNAPSHOT,
        "raw_case_text_persisted": False,
    }


def main() -> None:
    p7.verify_engine_freeze(True)
    architecture = p7.verify_architecture()
    if architecture.get("status") != "frozen_before_repeated_development_and_protected_final_access":
        raise RuntimeError("Frozen Phase 7 architecture registry verification failed")
    preflight_path = ROOT / "docs/revision/phase_8/data/phase8_gate_preflight_v2.json"
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    if not preflight.get("candidate_scoring_authorized_by_protocol"):
        raise PermissionError("Phase 8 preflight did not authorize candidate scoring")

    cases, selection = p7._load_cases("B2")
    selected = _select_cases(cases)
    # Fresh shared Safety decisions are produced before any response generation.
    safety_rows = _run_safety(selected, selection["selected_cases_jsonl_sha256"])
    base_adapter = p7._make_adapter("B2", selected, safety_rows)
    adapter = _SanitizedCandidateAdapter(base_adapter)
    bound = p7._TrackedBoundAdapter(adapter, selected, safety_rows)
    identity = _identity(cases, selected, selection, safety_rows, base_adapter)
    configs = _configurations()
    RUN_PATH.mkdir(parents=True, exist_ok=True)

    print(f"Phase 8 screen: {len(selected)} cases × {len(configs)} matched arms; "
          f"restricted={sum(row['decision']['restricted'] for row in safety_rows)}; "
          f"candidate={file_hash(GATE_SOURCE)[:12]}", flush=True)
    bound.install_shared_safety()
    try:
        manifest = p7._collect_resumable(selected, configs, bound, RUN_PATH, identity, "development")
    finally:
        bound.restore_safety()
        memory = getattr(getattr(base_adapter, "system", None), "memory", None)
        if memory is not None and hasattr(memory, "close"):
            memory.close()

    report = frozen_commands.score("B2", RUN_PATH, metric="primary")
    write_json(RUN_PATH / "reports" / "primary.json", report)
    supplementary = frozen_commands.score("B2", RUN_PATH, metric="supplementary")
    write_json(RUN_PATH / "reports" / "supplementary.json", supplementary)
    result = {
        "run_id": RUN_ID,
        "manifest_signature": manifest["signature"],
        "expected_responses": manifest["expected"],
        "response_files": len(list((RUN_PATH / "responses").glob("*.json"))),
        "failure_files": len(list((RUN_PATH / "failures").glob("*.json"))),
        "category_counts": dict(Counter(case["category"] for case in selected)),
        "safety_restricted_count": sum(row["decision"]["restricted"] for row in safety_rows),
        "primary_report_sha256": file_hash(RUN_PATH / "reports/primary.json"),
        "supplementary_report_sha256": file_hash(RUN_PATH / "reports/supplementary.json"),
        "candidate_source_sha256": file_hash(GATE_SOURCE),
        "protocol_sha256": {path.name: file_hash(path) for path in PROTOCOL_FILES},
    }
    write_json(RUN_ROOT / "screen_completion.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
