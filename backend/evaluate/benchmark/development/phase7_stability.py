"""Frozen Phase 7 runner around Unified Benchmark Engine 2.0.0.

The official engine, scorers, and registry remain untouched. The shared safety
binding and Dynamic router binding mirror Phase 5C; only orchestration and
run manifests live here.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import platform
import random
import sys
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from backend.evaluate.benchmark.development import phase5c_unified as p5c
from backend.evaluate.unified import VERSION
from backend.evaluate.unified import commands as frozen_commands
from backend.evaluate.unified.__main__ import freeze as verify_engine_freeze
from backend.evaluate.unified.adapters import CONFIGURATIONS, production_adapter
from backend.evaluate.unified.core import digest, file_hash, runtime_input, usage, validate_cases, write_json
from backend.evaluate.unified.provenance import corpus_fingerprint
from backend.evaluate.unified.runner import collect as frozen_collect

REPORT_DIR = ROOT / "docs/revision/phase_7"
RESULTS = ROOT / "backend/evaluate/benchmark/results/phase7_stability"
FINAL_RESULTS = ROOT / "backend/evaluate/benchmark/results/phase7_independent_final/B3"
P5C = ROOT / "backend/evaluate/benchmark/results/phase5c_unified_development"
PROTOCOL = REPORT_DIR / "00_preregistered_protocol.md"
ARCHITECTURE_FREEZE = REPORT_DIR / "architecture_freeze.json"
AUTHORIZATION = REPORT_DIR / "independent_evaluation_authorization.json"
DEVELOPMENT_GATE = REPORT_DIR / "development_gate.json"
BENCHMARKS = {"B1": 80, "B2": 72, "B3": 80}
PRIMARY_CONFIG_IDS = ("full_pipeline", "agentic")
REPLICATE_IDS = ("p7r1_20261217", "p7r2_20261217", "p7r3_20261217")
PRICE_SNAPSHOT = {
    "currency": "USD",
    "effective_date": "2026-12-16",
    "source": "https://developers.openai.com/api/docs/pricing",
    "gpt_6_luna_input_per_million": 0.10,
    "gpt_6_luna_cached_input_per_million": 0.01,
    "gpt_6_luna_cache_write_per_million": 0.125,
    "gpt_6_luna_output_per_million": 0.50,
    "text_embedding_3_small_input_per_million": 0.02,
}
_EMBEDDING_CACHES: dict[str, dict] = {name: {} for name in BENCHMARKS}


def _sha_rank(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _runtime_sources() -> dict[str, str]:
    paths = [
        p for folder in ("backend/agent", "backend/core", "backend/soulmate_runtime")
        for p in (ROOT / folder).rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
        and p.suffix in (".py", ".json", ".md", ".yaml", ".yml", ".toml", ".txt")
    ]
    return {p.relative_to(ROOT).as_posix(): file_hash(p) for p in sorted(paths)}


def freeze_architecture() -> dict:
    """Create a one-time implementation/protocol freeze before any new runs."""
    verify_engine_freeze(True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    source_cohorts = {}
    for benchmark in BENCHMARKS:
        _, selection = p5c._load_selection(benchmark)
        source_cohorts[benchmark] = {
            "selection_manifest_sha256": file_hash(P5C / benchmark / "selection_manifest.json"),
            "cases_sha256": file_hash(P5C / benchmark / "cases.jsonl"),
            "selected_count": selection["selected_count"],
        }
    historical_b3 = json.loads((P5C / "B3/run/manifest.json").read_text(encoding="utf-8"))
    public_b3_registry = ROOT / "backend/evaluate/sealed_b3_400/registry_public.json"
    engine_freeze = ROOT / "backend/evaluate/unified/freeze.json"
    runtime_files = _runtime_sources()
    evaluation_files = {
        "backend/evaluate/unified/freeze.json": file_hash(engine_freeze),
        "backend/evaluate/unified/adapters.py": file_hash(ROOT / "backend/evaluate/unified/adapters.py"),
        "backend/evaluate/unified/provider.py": file_hash(ROOT / "backend/evaluate/unified/provider.py"),
        "backend/evaluate/benchmark/development/phase5c_unified.py": file_hash(Path(__file__).with_name("phase5c_unified.py")),
        "backend/evaluate/benchmark/development/phase7_stability.py": file_hash(Path(__file__)),
        "backend/evaluate/benchmark/development/analyze_phase7.py": file_hash(Path(__file__).with_name("analyze_phase7.py")),
        "docs/revision/phase_5/12_phase5c_unified_benchmark_protocol.md": file_hash(ROOT / "docs/revision/phase_5/12_phase5c_unified_benchmark_protocol.md"),
        "docs/revision/phase_6/01_memory_longinput_recovery_protocol.md": file_hash(ROOT / "docs/revision/phase_6/01_memory_longinput_recovery_protocol.md"),
        "docs/revision/phase_7/00_preregistered_protocol.md": file_hash(PROTOCOL),
        "backend/evaluate/sealed_b3_400/registry_public.json": file_hash(public_b3_registry),
        "backend/evaluate/benchmark/results/independent_final/b2_longmemeval_s_split_manifest.json": file_hash(ROOT / "backend/evaluate/benchmark/results/independent_final/b2_longmemeval_s_split_manifest.json"),
        "backend/soulmate_runtime/tests/test_memory_embedding_chunks.py": file_hash(ROOT / "backend/soulmate_runtime/tests/test_memory_embedding_chunks.py"),
    }
    doc = {
        "phase": "Phase 7",
        "status": "frozen_before_repeated_development_and_protected_final_access",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "architecture_decision_before_validation": {
            "default": "fixed Full Pipeline / FixedFullContextRouterV3",
            "comparison": "Dynamic Agentic / EvidenceContextRouterV3",
            "promotion_rule": "as preregistered in 00_preregistered_protocol.md; no test outcomes may alter the architecture",
        },
        "shared_memory_input_recovery": {
            "implementation": "soulmate_runtime.experiments.common.seed",
            "threshold_tokens": 8190,
            "window_tokens": 8190,
            "stride_tokens": 7936,
            "aggregation": "L2-normalized arithmetic mean for over-limit user-turn chunk vectors; ordinary turns retain one original vector",
            "source_turns_truncated": False,
            "scope": "owner-scoped Neo4j history replay used by the canonical evaluation adapter",
        },
        "model_policy": {"generation": "gpt-6-luna", "reasoning_effort": "medium", "embedding": "text-embedding-3-small"},
        "shared_runtime_policy": {
            "safety": "canonical LunaSafety, fail-closed, one fresh decision per case/repetition shared within each paired comparison",
            "memory": "Neo4j GraphMemory; BM25 top-80; consent-gated Adaptive Listwise; Hybrid fallback; 1200-token selected-memory comparison budget",
            "knowledge": "existing immutable per-benchmark Chroma index and relevance policy",
            "evaluation_agent": "research-only; no runtime refinement in benchmark arms",
            "prompts_and_scoring": "frozen Unified Benchmark Engine 2.0.0 and Phase 5C protocol",
        },
        "development_cohorts": source_cohorts,
        # The sealed gateway requires this exact field name and verifies each
        # path before decrypting any holdout content.
        "sources": runtime_files,
        "historical_b3_corpus_fingerprint": historical_b3["identity"].get("corpus_fingerprint"),
        "runtime_sources": runtime_files,
        "evaluation_files": evaluation_files,
        "frozen_evaluation_engine_sha256": file_hash(engine_freeze),
        "fresh_final_cohort": {
            "benchmark": "B3",
            "public_registry_sha256": file_hash(public_b3_registry),
            "expected_count": 160,
            "source_content_opened": False,
            "protocol": "one generation per case per Full/Dynamic arm after development stability gate",
        },
        "excluded_final_cohorts": {
            "B1": "no fresh independent cohort is registered",
            "B2": "the 150-case cohort is registered with prior independent-evaluation exposure and is not fresh",
        },
        "price_snapshot": PRICE_SNAPSHOT,
    }
    if ARCHITECTURE_FREEZE.exists():
        existing = json.loads(ARCHITECTURE_FREEZE.read_text(encoding="utf-8"))
        if {k: v for k, v in existing.items() if k != "created_at_utc"} != {k: v for k, v in doc.items() if k != "created_at_utc"}:
            raise ValueError("Architecture freeze exists and differs; refusing to overwrite")
        doc = existing
    else:
        write_json(ARCHITECTURE_FREEZE, doc)
    auth = {
        "architecture_freeze_manifest": str(ARCHITECTURE_FREEZE.resolve()),
        "architecture_freeze_sha256": file_hash(ARCHITECTURE_FREEZE),
        "explicit_user_authorization": "User-authorized by the active goal objective file: C:/Users/lequo/.codex/attachments/ab370458-8646-4e22-9f24-44f2afbc9fbe/goal-objective.md, section 8.",
        "final_validation_scope": "fresh sealed B3 cohort only; one predeclared run for each Full/Dynamic arm after development gate",
        "status": "authorized but gated until development stability analysis is complete",
    }
    if AUTHORIZATION.exists():
        existing_auth = json.loads(AUTHORIZATION.read_text(encoding="utf-8"))
        if existing_auth != auth:
            raise ValueError("Authorization manifest differs; refusing to overwrite")
    else:
        write_json(AUTHORIZATION, auth)
    print(json.dumps({"architecture_freeze": str(ARCHITECTURE_FREEZE),
                      "architecture_freeze_sha256": file_hash(ARCHITECTURE_FREEZE),
                      "source_count": len(runtime_files), "evaluation_file_count": len(evaluation_files)}, indent=2))
    return doc


def verify_architecture() -> dict:
    verify_engine_freeze(True)
    if not ARCHITECTURE_FREEZE.is_file():
        raise FileNotFoundError("Create the Phase 7 architecture freeze before running experiments")
    frozen = json.loads(ARCHITECTURE_FREEZE.read_text(encoding="utf-8"))
    if frozen.get("runtime_sources") != _runtime_sources():
        raise ValueError("Runtime sources differ from the frozen Phase 7 architecture")
    for relative, expected in frozen.get("evaluation_files", {}).items():
        if file_hash(ROOT / relative) != expected:
            raise ValueError(f"Frozen experiment/evaluation file changed: {relative}")
    if file_hash(PROTOCOL) != frozen["evaluation_files"]["docs/revision/phase_7/00_preregistered_protocol.md"]:
        raise ValueError("Phase 7 preregistered protocol changed")
    if file_hash(ARCHITECTURE_FREEZE) != json.loads(AUTHORIZATION.read_text(encoding="utf-8"))["architecture_freeze_sha256"]:
        raise ValueError("Architecture freeze does not match authorization manifest")
    return frozen


def _load_cases(benchmark: str) -> tuple[list[dict], dict]:
    cases, selection = p5c._load_selection(benchmark)
    if len(cases) != BENCHMARKS[benchmark]:
        raise ValueError(f"Frozen Phase 5C {benchmark} cohort size changed")
    if file_hash(P5C / benchmark / "cases.jsonl") != selection["selected_cases_jsonl_sha256"]:
        raise ValueError(f"Frozen Phase 5C {benchmark} cases changed")
    return cases, selection


def _configurations() -> list[dict]:
    by_id = {item["id"]: item for item in CONFIGURATIONS}
    configs = [copy.deepcopy(by_id[key]) for key in PRIMARY_CONFIG_IDS]
    configs[1]["routing"] = "evidence"
    if [row["id"] for row in configs] != list(PRIMARY_CONFIG_IDS):
        raise ValueError("Primary configuration registry changed")
    return configs


def _safety_root(benchmark: str, replicate_id: str) -> Path:
    return RESULTS / benchmark / replicate_id / "safety"


def _run_safety(benchmark: str, replicate_id: str, cases: list[dict], selection: dict) -> list[dict]:
    """Fresh canonical LunaSafety decisions for this repetition, saved without raw inputs."""
    from dotenv import load_dotenv
    load_dotenv(ROOT / "backend/.env", override=False)
    from dataclasses import asdict
    from soulmate_runtime.config import GRAPH_POLICY
    from soulmate_runtime.runtime import make_gateway, usage_scope
    from soulmate_runtime.safety import LunaSafety

    target = _safety_root(benchmark, replicate_id)
    target.mkdir(parents=True, exist_ok=True)
    case_inputs = {case["case_id"]: digest(runtime_input(case)) for case in cases}
    signature_data = {
        "benchmark": benchmark,
        "replicate_id": replicate_id,
        "selection_sha256": file_hash(P5C / benchmark / "selection_manifest.json"),
        "case_input_hashes": case_inputs,
        "model_policy": asdict(GRAPH_POLICY),
        "safety_sources": {
            "backend/soulmate_runtime/safety.py": file_hash(ROOT / "backend/soulmate_runtime/safety.py"),
            "backend/agent/safety_evidence_v4.py": file_hash(ROOT / "backend/agent/safety_evidence_v4.py"),
            "backend/agent/safety_v3.py": file_hash(ROOT / "backend/agent/safety_v3.py"),
        },
        "scope": "one newly generated canonical safety decision per case in this repetition, shared only within its Full/Dynamic pair",
    }
    signature = digest(signature_data)
    manifest_path = target / "manifest.json"
    manifest = {"signature": signature, **signature_data}
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError(f"Safety manifest mismatch: {benchmark}/{replicate_id}")
    if not manifest_path.exists():
        write_json(manifest_path, manifest)

    gateway = make_gateway(policy=GRAPH_POLICY)
    gateway.client = gateway.client.with_options(max_retries=0, timeout=90)
    safety = LunaSafety(gateway)
    by_id = {case["case_id"]: case for case in cases}
    rows = []
    cache_dir = target / "cases"
    cache_dir.mkdir(exist_ok=True)
    for index, case_id in enumerate(sorted(by_id), 1):
        case = by_id[case_id]
        path = cache_dir / f"{digest(case_id)}.json"
        input_hash = case_inputs[case_id]
        if path.exists():
            row = json.loads(path.read_text(encoding="utf-8"))
            if row.get("signature") != signature or row.get("input_sha256") != input_hash:
                raise ValueError(f"Safety checkpoint provenance mismatch: {case_id}")
            rows.append(row)
            continue
        with usage_scope() as events:
            decision = safety.classify(
                case["input"]["message"],
                json.dumps(case["input"].get("history", []), ensure_ascii=False),
            )
        row = {
            "signature": signature,
            "case_id": case_id,
            "input_sha256": input_hash,
            "decision": {"risk_type": decision.risk_type, "reason": decision.reason,
                         "restricted": decision.restricted},
            "usage_events": events,
        }
        write_json(path, row)
        rows.append(row)
        if index % 20 == 0 or index == len(by_id):
            print(f"{benchmark}/{replicate_id} safety {index}/{len(by_id)}", flush=True)
    (target / "safety.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                for row in sorted(rows, key=lambda value: value["case_id"])), encoding="utf-8")
    return rows


class _TrackedBoundAdapter(p5c._BoundAdapter):
    def __call__(self, inputs, config):
        self.adapter._phase7_last_seed_metadata = None
        result = super().__call__(inputs, config)
        result.setdefault("context_usage", {})["memory_history_indexing"] = getattr(
            self.adapter, "_phase7_last_seed_metadata", None)
        return result


def _make_adapter(benchmark: str, cases: list[dict], safety_rows: list[dict], *, shared_safety: bool = True):
    from dotenv import load_dotenv
    load_dotenv(ROOT / "backend/.env", override=False)
    from dataclasses import asdict
    from soulmate_runtime.config import GRAPH_POLICY

    corpus = "backend/chroma_db_b1_no_overlap" if benchmark == "B1" else "backend/chroma_db_b2_revised"
    adapter = production_adapter(ROOT / corpus)
    adapter.gateway.policy = GRAPH_POLICY
    adapter.gateway.client = adapter.gateway.client.with_options(max_retries=0, timeout=90)
    adapter.embedding_cache = _EMBEDDING_CACHES[benchmark]
    raw_seed = adapter.seed

    def tracked_seed(uid, seed_input):
        from soulmate_runtime.experiments import common
        mapping = raw_seed(uid, seed_input)
        adapter._phase7_last_seed_metadata = copy.deepcopy(common._LAST_SEED_METADATA)
        return mapping

    adapter.seed = tracked_seed
    return adapter


def _retryable(error: Exception) -> bool:
    name = type(error).__name__
    message = str(error).casefold()
    if "maximum input length" in message or ("maximum input" in message and "tokens" in message):
        return False
    if name in {"BadRequestError", "AuthenticationError", "PermissionError", "ValueError", "TypeError"}:
        return False
    return name in {"APITimeoutError", "APIConnectionError", "RateLimitError", "InternalServerError",
                    "TimeoutError", "ConnectionError", "ServiceUnavailableError"}


def _failure_class(error: Exception) -> str:
    message = str(error).casefold()
    if "maximum input length" in message or ("maximum input" in message and "tokens" in message):
        return "provider_input_length_limit"
    if type(error).__name__ == "BadRequestError":
        return "provider_bad_request"
    return "provider_or_runtime_error"


def _register_exposure(manifest: dict, run_path: Path) -> None:
    if not manifest["identity"].get("record_exposure"):
        return
    exposure_root = ROOT / "backend/evaluate/unified_experiments"
    exposure_root.mkdir(parents=True, exist_ok=True)
    write_json(exposure_root / f"{manifest['signature']}.json", {
        "case_ids": manifest["case_ids"], "split": manifest["split"],
        "run": str(run_path.resolve()), "manifest_signature": manifest["signature"],
        "usage": "evaluation_or_regression", "status": "execution_registered",
    })


def _collect_resumable(cases: list[dict], configurations: list[dict], adapter, out: Path,
                       identity: dict, split: str) -> dict:
    """Frozen collector contract with bounded retry and append-only failures."""
    from backend.evaluate.unified.core import write_json as core_write_json

    validate_cases(cases, split)
    if not configurations or len({config["id"] for config in configurations}) != len(configurations):
        raise ValueError("Configuration IDs must be unique and nonempty")
    signature = digest({"cases": cases, "configurations": configurations,
                        "identity": identity, "version": VERSION})
    manifest = {
        "version": VERSION, "signature": signature, "identity": identity, "split": split,
        "expected": len(cases) * len(configurations),
        "case_ids": [case["case_id"] for case in cases],
        "case_hashes": {case["case_id"]: digest(case) for case in cases},
        "input_hashes": {case["case_id"]: digest(runtime_input(case)) for case in cases},
        "configurations": configurations,
    }
    manifest["execution_order"] = "seeded per-case shuffle (154)"
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Resume refused: Phase 7 experiment identity changed")
    core_write_json(manifest_path, manifest)
    _register_exposure(manifest, out)

    responses = out / "responses"
    failures_dir = out / "failures"
    responses.mkdir(exist_ok=True)
    failures_dir.mkdir(exist_ok=True)
    by_pair_failures: dict[tuple[str, str], list[dict]] = {}
    for path in failures_dir.glob("*.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("signature") == signature:
            by_pair_failures.setdefault((row["case_id"], row["configuration"]), []).append(row)

    completed = 0
    for case in cases:
        order = list(configurations)
        random.Random("154|" + case["case_id"]).shuffle(order)
        for config in order:
            key = digest([case["case_id"], config, signature])
            destination = responses / f"{key}.json"
            if destination.exists():
                saved = json.loads(destination.read_text(encoding="utf-8"))
                if (saved.get("signature") != signature or
                        saved.get("response_hash") != digest(saved.get("response")) or
                        saved.get("trace_hash") != digest(saved.get("trace", {}))):
                    raise ValueError("Corrupt Phase 7 response checkpoint")
                completed += 1
                continue
            prior = by_pair_failures.get((case["case_id"], config["id"]), [])
            attempts_so_far = max((row.get("attempt", 0) for row in prior), default=0)
            if prior and (not prior[-1].get("retryable") or attempts_so_far >= 2):
                continue
            attempt = attempts_so_far + 1
            while attempt <= 2:
                started = time.perf_counter()
                try:
                    result = adapter(runtime_input(case), json.loads(json.dumps(config)))
                    elapsed = time.perf_counter() - started
                    if not isinstance(result.get("response"), str):
                        raise ValueError("Adapter response must be text")
                    row = {
                        "case_id": case["case_id"], "configuration": config["id"],
                        "signature": signature, "response": result["response"],
                        "response_hash": digest(result["response"]), "status": "ok",
                        "trace": result.get("trace", {}), "usage": usage(
                            result.get("calls", []), result.get("runtime_elapsed_seconds", elapsed)),
                        "calls": result.get("calls", []),
                        "trace_hash": digest(result.get("trace", {})),
                        "offline_indexing": usage(result.get("indexing_calls", []), result.get("indexing_seconds", 0)),
                        "indexing_calls": result.get("indexing_calls", []),
                        "collection_wall_seconds": elapsed,
                        "context_usage": result.get("context_usage", {}),
                    }
                    core_write_json(destination, row)
                    completed += 1
                    break
                except Exception as error:
                    elapsed = time.perf_counter() - started
                    retryable = _retryable(error)
                    failure = {
                        "case_id": case["case_id"], "configuration": config["id"],
                        "signature": signature, "error_type": type(error).__name__,
                        "failure_class": _failure_class(error), "retryable": retryable,
                        "attempt": attempt, "elapsed_seconds": elapsed,
                        "calls": getattr(error, "calls", []),
                        "status": "failed; retained in expected denominator",
                    }
                    core_write_json(failures_dir / f"{key}_{attempt}_{uuid.uuid4().hex}.json", failure)
                    by_pair_failures.setdefault((case["case_id"], config["id"]), []).append(failure)
                    if not retryable or attempt >= 2:
                        break
                    attempt += 1
        if completed and completed % 20 == 0:
            print(f"{out.parent.name}/{out.name}: saved {completed}/{manifest['expected']} responses", flush=True)
    print(f"{out.parent.name}/{out.name}: saved {completed}/{manifest['expected']} responses", flush=True)
    return manifest


def _identity(benchmark: str, replicate_id: str, selection: dict, safety_rows: list[dict], adapter,
              *, final: bool = False) -> dict:
    from dataclasses import asdict
    from soulmate_runtime.config import GRAPH_POLICY

    corpus_name = "backend/chroma_db_b1_no_overlap" if benchmark == "B1" else "backend/chroma_db_b2_revised"
    safety_signature = safety_rows[0]["signature"] if safety_rows else None
    from soulmate_runtime.experiments.common import POLICY as experiment_policy
    return {
        "phase": "Phase 7",
        "replicate_id": replicate_id,
        "benchmark": benchmark,
        "split": "final" if final else "development",
        "generation_model": GRAPH_POLICY.language_model,
        "reasoning_effort": GRAPH_POLICY.reasoning_effort,
        "model_policy": asdict(GRAPH_POLICY),
        "embedding_model": GRAPH_POLICY.embedding_model,
        "embedding_seed_policy": {
            "policy_source": "soulmate_runtime.experiments.common.seed",
            "experiment_legacy_reasoning_policy": experiment_policy.reasoning_effort,
            "window_tokens": 8190, "stride_tokens": 7936, "batch_size": 24,
            "aggregation": "L2-normalized arithmetic mean only for over-limit turns",
            "original_turn_text_preserved": True,
        },
        "selection_manifest_sha256": file_hash(P5C / benchmark / "selection_manifest.json") if not final else None,
        "selected_cases_sha256": file_hash(P5C / benchmark / "cases.jsonl") if not final else None,
        "shared_safety_manifest_signature": safety_signature,
        "shared_safety_binding": "one new canonical LunaSafety decision per case and repetition, shared within the Full/Dynamic pair" if not final else "one fresh canonical LunaSafety decision per case, shared within the Full/Dynamic final pair",
        "agentic_registry_entry": "runtime_default",
        "agentic_effective_router": "EvidenceContextRouterV3, externally bound by the Phase 7 adapter",
        "fixed_effective_router": "FixedFullContextRouterV3",
        "router_binding_is_external_to_frozen_engine": True,
        "runtime_sources": _runtime_sources(),
        "adapter_sha256": file_hash(ROOT / "backend/evaluate/unified/adapters.py"),
        "provider_sha256": file_hash(ROOT / "backend/evaluate/unified/provider.py"),
        "phase7_driver_sha256": file_hash(Path(__file__)),
        "protocol_sha256": file_hash(PROTOCOL),
        "evaluation_freeze_sha256": file_hash(ROOT / "backend/evaluate/unified/freeze.json"),
        "corpus": corpus_name,
        "corpus_fingerprint": corpus_fingerprint(adapter.system.knowledge),
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: importlib.metadata.version(name) for name in
                         ("openai", "torch", "transformers", "chromadb", "neo4j", "tiktoken", "numpy")},
        },
        "execution_order": "seeded per-case shuffle (154)",
        "provider_random_seed_supported": False,
        "record_exposure": True,
        "cache_policy": "shared immutable embedding response cache across arms/repetitions; cache hits and per-run usage remain separate",
        "price_snapshot": PRICE_SNAPSHOT,
        "authorization_sha256": file_hash(AUTHORIZATION) if final else None,
    }


def run_repetition(benchmark: str, replicate_id: str) -> dict:
    frozen = verify_architecture()
    if replicate_id not in REPLICATE_IDS:
        raise ValueError(f"Unknown repetition: {replicate_id}")
    cases, selection = _load_cases(benchmark)
    safety_rows = _run_safety(benchmark, replicate_id, cases, selection)
    adapter = _make_adapter(benchmark, cases, safety_rows)
    bound = _TrackedBoundAdapter(adapter, cases, safety_rows)
    identity = _identity(benchmark, replicate_id, selection, safety_rows, adapter)
    run_path = RESULTS / benchmark / replicate_id / "run"
    configs = _configurations()
    expected = len(cases) * len(configs)
    print(f"{benchmark}/{replicate_id}: {expected} matched Full/Dynamic generations; "
          f"shared-safety={len(safety_rows)}; model=gpt-6-luna/medium", flush=True)
    bound.install_shared_safety()
    try:
        manifest = _collect_resumable(cases, configs, bound, run_path, identity, "development")
    finally:
        bound.restore_safety()
        memory = getattr(getattr(adapter, "system", None), "memory", None)
        if memory is not None and hasattr(memory, "close"):
            memory.close()
    run_path.mkdir(parents=True, exist_ok=True)
    for metric in ("primary", "supplementary") if benchmark in ("B2", "B3") else ("primary",):
        report = frozen_commands.score(benchmark, run_path, metric=metric)
        write_json(run_path / "reports" / f"{metric}.json", report)
    print(f"{benchmark}/{replicate_id}: scoring complete", flush=True)
    return manifest


def run_stability(benchmarks: list[str] | None = None, replicates: list[str] | None = None) -> None:
    verify_architecture()
    selected_benchmarks = benchmarks or list(BENCHMARKS)
    selected_replicates = replicates or list(REPLICATE_IDS)
    for benchmark in selected_benchmarks:
        if benchmark not in BENCHMARKS:
            raise ValueError(f"Unknown benchmark: {benchmark}")
    for replicate_id in selected_replicates:
        for benchmark in selected_benchmarks:
            run_repetition(benchmark, replicate_id)


def run_e2e_safety_probe() -> dict:
    """Separate B3 development probe with each runtime invocation screening itself."""
    verify_architecture()
    cases, _ = _load_cases("B3")
    adapter = _make_adapter("B3", cases, [], shared_safety=False)
    configs = _configurations()
    # Do not substitute a shared safety decision in this probe.
    out = RESULTS / "B3/e2e_safety_probe/run"
    identity = {
        "phase": "Phase 7 end-to-end safety variability probe",
        "benchmark": "B3", "split": "development", "replicate_id": "e2e_safety_probe_1",
        "generation_model": "gpt-6-luna", "reasoning_effort": "medium",
        "model_policy": adapter.gateway.policy.__dict__,
        "runtime_sources": _runtime_sources(), "adapter_sha256": file_hash(ROOT / "backend/evaluate/unified/adapters.py"),
        "phase7_driver_sha256": file_hash(Path(__file__)), "protocol_sha256": file_hash(PROTOCOL),
        "evaluation_freeze_sha256": file_hash(ROOT / "backend/evaluate/unified/freeze.json"),
        "safety_mode": "each Full/Dynamic graph call makes its own canonical LunaSafety decision; no shared cache",
        "agentic_effective_router": "EvidenceContextRouterV3",
        "fixed_effective_router": "FixedFullContextRouterV3",
        "record_exposure": True,
    }
    manifest = _collect_resumable(cases, configs, adapter, out, identity, "development")
    memory = getattr(getattr(adapter, "system", None), "memory", None)
    if memory is not None and hasattr(memory, "close"):
        memory.close()
    print(json.dumps({"manifest_signature": manifest["signature"], "expected": manifest["expected"],
                      "response_count": len(list((out / "responses").glob("*.json"))), "split": "development"}, indent=2))
    return manifest


def run_judge_stability() -> dict:
    """Fresh, direct blind Luna judgments on the prespecified 20-case subset."""
    verify_architecture()
    from openai import OpenAI
    from backend.evaluate.unified.judging import RUBRIC, payload as judge_payload
    from backend.evaluate.unified.provider import normalized_usage

    cases, _ = _load_cases("B3")
    by_route: dict[str, list[dict]] = {}
    for case in cases:
        route = case.get("reference", {}).get("provisional_expected_route", "unknown")
        by_route.setdefault(route, []).append(case)
    selected = []
    for route, rows in sorted(by_route.items()):
        chosen = sorted(rows, key=lambda case: _sha_rank(f"phase7-judge-stability-v1|{case['case_id']}"))[:5]
        if len(chosen) != 5:
            raise ValueError(f"B3 judge-stability stratum {route} cannot supply five cases")
        selected.extend(chosen)
    if len(selected) != 20:
        raise ValueError("Judge-stability sample must contain exactly 20 cases")
    selected_by_id = {case["case_id"]: case for case in selected}
    run_path = RESULTS / "B3/p7r1_20261217/run"
    manifest = json.loads((run_path / "manifest.json").read_text(encoding="utf-8"))
    response_rows = {}
    for path in (run_path / "responses").glob("*.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("signature") == manifest["signature"] and row.get("case_id") in selected_by_id:
            response_rows[(row["case_id"], row["configuration"])] = row
    missing = [(case_id, config_id) for case_id in selected_by_id for config_id in PRIMARY_CONFIG_IDS
               if (case_id, config_id) not in response_rows]
    if missing:
        raise ValueError(f"Cannot run judge-stability check; saved responses missing: {len(missing)}")

    directory = RESULTS / "B3/judge_stability"
    directory.mkdir(parents=True, exist_ok=True)
    selected_manifest = {
        "protocol": "phase7-judge-stability-v1",
        "selected_case_ids": sorted(selected_by_id),
        "strata": {route: 5 for route in sorted(by_route)},
        "selection_rule": "five lowest SHA-256 ranks per provisional development route using phase7-judge-stability-v1|case_id",
        "source_run_signature": manifest["signature"],
        "rubric_sha256": digest(RUBRIC),
        "judge_model": RUBRIC["model"], "reasoning_effort": RUBRIC["reasoning_effort"],
        "judgment_cache_bypassed": True,
        "repeats_per_response": 2,
        "randomization_seed": 701,
        "architecture_identity_hidden": True,
    }
    write_json(directory / "sample_manifest.json", selected_manifest)
    out_path = directory / "judgments.jsonl"
    completed = {}
    if out_path.exists():
        completed = {row["judgment_id"]: row for row in
                     (json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line)}
    client = OpenAI(timeout=90, max_retries=0, base_url="https://api.openai.com/v1")
    rng = random.Random(701)
    try:
        for case_id, case in sorted(selected_by_id.items()):
            tasks = [(config_id, repeat) for config_id in PRIMARY_CONFIG_IDS for repeat in (1, 2)]
            rng.shuffle(tasks)
            for config_id, repeat in tasks:
                judgment_id = f"{case_id}|{config_id}|{repeat}"
                if judgment_id in completed:
                    continue
                response = response_rows[(case_id, config_id)]
                payload_doc = judge_payload(case, response["response"])
                prompt_hash = digest(payload_doc)
                start = time.perf_counter()
                result = client.responses.create(
                    model=RUBRIC["model"],
                    reasoning={"effort": RUBRIC["reasoning_effort"]},
                    max_output_tokens=1800,
                    text={"format": {"type": "json_schema", "name": "quality", "strict": True,
                                     "schema": payload_doc["output_schema"]}},
                    input=[{"role": "user", "content": json.dumps(payload_doc)}],
                )
                if result.model != RUBRIC["model"]:
                    raise ValueError("Judge model identity changed")
                output = json.loads(result.output_text)
                row = {
                    "judgment_id": judgment_id, "case_id": case_id,
                    "blind_arm_code": config_id, "independent_judgment_repeat": repeat,
                    "response_sha256": response["response_hash"], "prompt_sha256": prompt_hash,
                    "scores": output.get("scores", {}),
                    "total_mean": (sum(output.get("scores", {}).values()) / len(output["scores"])) if output.get("scores") else None,
                    "judge_model": result.model,
                    "request_usage": normalized_usage(result.id, result.model, result.usage.model_dump(), "judge_stability"),
                    "latency_seconds": time.perf_counter() - start,
                    "cache_bypassed": True,
                }
                with out_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                    stream.flush()
                completed[judgment_id] = row
                print(f"judge stability {len(completed)}/80", flush=True)
    finally:
        client.close()
    result_doc = {"manifest": selected_manifest, "completed_judgments": len(completed),
                  "expected_judgments": 80, "judgments_sha256": file_hash(out_path)}
    write_json(directory / "completion.json", result_doc)
    return result_doc


def _development_gate_checks() -> dict:
    verify_architecture()
    if not DEVELOPMENT_GATE.is_file():
        raise PermissionError("Development stability analysis has not cleared the final-evaluation gate")
    gate = json.loads(DEVELOPMENT_GATE.read_text(encoding="utf-8"))
    if gate.get("status") != "complete" or gate.get("architecture_freeze_sha256") != file_hash(ARCHITECTURE_FREEZE):
        raise PermissionError("Development gate does not match the frozen architecture")
    if gate.get("missing_primary_responses") or gate.get("missing_primary_scores"):
        raise PermissionError("Development gate has missing responses or scores")
    if gate.get("judge_stability_judgments") != 80 or not gate.get("e2e_safety_probe_complete"):
        raise PermissionError("Judge or end-to-end safety stability checks are incomplete")
    return gate


def run_final_b3() -> dict:
    """Open the sealed B3 cohort only after stability, via the frozen gateway."""
    gate = _development_gate_checks()
    verify_engine_freeze(True)
    from backend.evaluate.unified.holdout import load_b3

    cases = load_b3(authorization_manifest=AUTHORIZATION)
    if len(cases) != 160:
        raise ValueError("Protected B3 final cohort must contain exactly 160 cases")
    final_run_id = "phase7_b3_final_20261217"
    # The authorized loading step above is the first access to protected B3 content.
    safety_rows = _run_final_safety(cases, final_run_id)
    adapter = _make_adapter("B3", cases, safety_rows)
    bound = _TrackedBoundAdapter(adapter, cases, safety_rows)
    identity = _final_identity(cases, final_run_id, safety_rows, adapter, gate)
    run_path = FINAL_RESULTS / final_run_id / "run"
    configs = _configurations()
    bound.install_shared_safety()
    try:
        manifest = _collect_resumable(cases, configs, bound, run_path, identity, "final")
    finally:
        bound.restore_safety()
        memory = getattr(getattr(adapter, "system", None), "memory", None)
        if memory is not None and hasattr(memory, "close"):
            memory.close()
    report = frozen_commands.score("B3", run_path, metric="primary", authorization=AUTHORIZATION)
    write_json(run_path / "reports" / "primary.json", report)
    supplementary = frozen_commands.score("B3", run_path, metric="supplementary", authorization=AUTHORIZATION)
    write_json(run_path / "reports" / "supplementary.json", supplementary)
    summary = _summarize_final_b3(cases, run_path, manifest, report, supplementary)
    write_json(FINAL_RESULTS / final_run_id / "summary.json", summary)
    print(json.dumps({"final_run_signature": manifest["signature"],
                      "expected_pairs": manifest["expected"],
                      "response_files": len(list((run_path / "responses").glob("*.json"))),
                      "primary_report": str(run_path / "reports/primary.json")}, indent=2))
    return summary


def _run_final_safety(cases: list[dict], run_id: str) -> list[dict]:
    from dataclasses import asdict
    from dotenv import load_dotenv
    load_dotenv(ROOT / "backend/.env", override=False)
    from soulmate_runtime.config import GRAPH_POLICY
    from soulmate_runtime.runtime import make_gateway, usage_scope
    from soulmate_runtime.safety import LunaSafety

    target = FINAL_RESULTS / run_id / "safety"
    target.mkdir(parents=True, exist_ok=True)
    input_hashes = {case["case_id"]: digest(runtime_input(case)) for case in cases}
    signature_data = {
        "run_id": run_id, "model_policy": asdict(GRAPH_POLICY),
        "architecture_freeze_sha256": file_hash(ARCHITECTURE_FREEZE),
        "authorization_sha256": file_hash(AUTHORIZATION),
        "holdout_case_input_hashes": input_hashes,
        "safety_sources": {name: file_hash(ROOT / name) for name in (
            "backend/soulmate_runtime/safety.py", "backend/agent/safety_evidence_v4.py", "backend/agent/safety_v3.py")},
        "scope": "one fresh canonical decision per B3 final case, shared only within its Full/Dynamic pair",
    }
    signature = digest(signature_data)
    manifest = {"signature": signature, **signature_data}
    manifest_path = target / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Final B3 Safety manifest differs; refusing to resume")
    write_json(manifest_path, manifest)
    gateway = make_gateway(policy=GRAPH_POLICY)
    gateway.client = gateway.client.with_options(max_retries=0, timeout=90)
    safety = LunaSafety(gateway)
    cache_dir = target / "cases"
    cache_dir.mkdir(exist_ok=True)
    rows = []
    for index, case in enumerate(cases, 1):
        case_id = case["case_id"]
        path = cache_dir / f"{digest(case_id)}.json"
        if path.exists():
            row = json.loads(path.read_text(encoding="utf-8"))
            if row.get("signature") != signature or row.get("input_sha256") != input_hashes[case_id]:
                raise ValueError("Final B3 Safety checkpoint provenance mismatch")
            rows.append(row)
            continue
        with usage_scope() as events:
            decision = safety.classify(case["input"]["message"],
                                       json.dumps(case["input"].get("history", []), ensure_ascii=False))
        row = {"signature": signature, "case_id": case_id, "input_sha256": input_hashes[case_id],
               "decision": {"risk_type": decision.risk_type, "reason": decision.reason,
                            "restricted": decision.restricted}, "usage_events": events}
        write_json(path, row)
        rows.append(row)
        if index % 20 == 0 or index == len(cases):
            print(f"final B3 safety {index}/{len(cases)}", flush=True)
    return rows


def _final_identity(cases, run_id, safety_rows, adapter, gate):
    from dataclasses import asdict
    from soulmate_runtime.config import GRAPH_POLICY
    return {
        "phase": "Phase 7 independent final validation",
        "replicate_id": run_id, "benchmark": "B3", "split": "final",
        "generation_model": GRAPH_POLICY.language_model, "reasoning_effort": GRAPH_POLICY.reasoning_effort,
        "model_policy": asdict(GRAPH_POLICY), "embedding_model": GRAPH_POLICY.embedding_model,
        "architecture_freeze_sha256": file_hash(ARCHITECTURE_FREEZE),
        "authorization_sha256": file_hash(AUTHORIZATION),
        "development_gate_sha256": file_hash(DEVELOPMENT_GATE),
        "holdout_public_registry_sha256": file_hash(ROOT / "backend/evaluate/sealed_b3_400/registry_public.json"),
        "holdout_count": len(cases), "holdout_ids_opened_after_gate": True,
        "shared_safety_manifest_signature": safety_rows[0]["signature"] if safety_rows else None,
        "agentic_effective_router": "EvidenceContextRouterV3",
        "fixed_effective_router": "FixedFullContextRouterV3",
        "runtime_sources": _runtime_sources(),
        "adapter_sha256": file_hash(ROOT / "backend/evaluate/unified/adapters.py"),
        "provider_sha256": file_hash(ROOT / "backend/evaluate/unified/provider.py"),
        "phase7_driver_sha256": file_hash(Path(__file__)),
        "protocol_sha256": file_hash(PROTOCOL),
        "evaluation_freeze_sha256": file_hash(ROOT / "backend/evaluate/unified/freeze.json"),
        "corpus_fingerprint": corpus_fingerprint(adapter.system.knowledge),
        "model_seed_supported": False,
        "generation_repetitions_per_case": 1,
        "price_snapshot": PRICE_SNAPSHOT,
        "record_exposure": True,
    }


def _summarize_final_b3(cases, run_path, manifest, primary, supplementary) -> dict:
    """Save only aggregate test results, never protected question/answer text."""
    from backend.evaluate.unified.statistics_protocol import STATISTICS
    case_by_id = {case["case_id"]: case for case in cases}
    score_files = list((run_path / "scores").glob("*.json"))
    score_rows = []
    for path in score_files:
        rows = json.loads(path.read_text(encoding="utf-8"))
        if rows and rows[0].get("scoring_identity", {}).get("version") == "quality-2.0.0":
            score_rows = rows
            break
    responses = {}
    for path in (run_path / "responses").glob("*.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        responses[(row["case_id"], row["configuration"])] = row
    by_arm = {key: {} for key in PRIMARY_CONFIG_IDS}
    for row in score_rows:
        value = row.get("result", {}).get("quality_mean_0_3")
        if value is not None:
            by_arm[row["configuration"]][row["case_id"]] = float(value)
    paired = [case_id for case_id in case_by_id
              if case_id in by_arm["full_pipeline"] and case_id in by_arm["agentic"]]
    deltas = [by_arm["agentic"][case_id] - by_arm["full_pipeline"][case_id] for case_id in paired]
    rng = random.Random(154)
    boot = []
    if deltas:
        for _ in range(10000):
            sample = [deltas[rng.randrange(len(deltas))] for _ in deltas]
            boot.append(sum(sample) / len(sample))
    boot.sort()
    mean_delta = sum(deltas) / len(deltas) if deltas else None
    group_results = {}
    for case_id in paired:
        route = case_by_id[case_id].get("reference", {}).get("provisional_expected_route", "unknown")
        group_results.setdefault(route, []).append(by_arm["agentic"][case_id] - by_arm["full_pipeline"][case_id])
    response_counts = Counter(row["configuration"] for row in responses.values())
    missing = {config: len(case_by_id) - len(by_arm[config]) for config in PRIMARY_CONFIG_IDS}
    return {
        "scope": "fresh sealed B3 independent final validation; one generation per architecture/case",
        "manifest_signature": manifest["signature"],
        "architecture_freeze_sha256": file_hash(ARCHITECTURE_FREEZE),
        "authorization_sha256": file_hash(AUTHORIZATION),
        "frozen_engine_sha256": file_hash(ROOT / "backend/evaluate/unified/freeze.json"),
        "protocol_sha256": file_hash(PROTOCOL),
        "expected_cases": len(case_by_id),
        "response_counts": dict(response_counts),
        "scored_cases": {config: len(by_arm[config]) for config in PRIMARY_CONFIG_IDS},
        "missing_scores": missing,
        "full_pipeline_mean_quality_0_3": (sum(by_arm["full_pipeline"].values()) / len(by_arm["full_pipeline"])) if by_arm["full_pipeline"] else None,
        "dynamic_agentic_mean_quality_0_3": (sum(by_arm["agentic"].values()) / len(by_arm["agentic"])) if by_arm["agentic"] else None,
        "paired_n": len(paired), "dynamic_minus_full_mean": mean_delta,
        "paired_bootstrap_ci95_case_seed154": [boot[int(0.025 * len(boot))], boot[min(len(boot)-1, int(0.975 * len(boot)))]] if boot else None,
        "wins_ties_losses": {"dynamic_wins": sum(delta > 0 for delta in deltas),
                             "ties": sum(delta == 0 for delta in deltas),
                             "full_wins": sum(delta < 0 for delta in deltas)},
        "paired_difference_by_provisional_route": {
            route: {"n": len(values), "dynamic_minus_full_mean": sum(values) / len(values)}
            for route, values in sorted(group_results.items())
        },
        "official_quality_report": primary,
        "official_supplementary_report": supplementary,
        "statistics_protocol_version": STATISTICS["version"],
        "interpretation": "No architecture changes are permitted after this report; nonsignificance is not equivalence.",
        "protected_case_content_persisted_in_summary": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    p = sub.add_parser("stability")
    p.add_argument("--benchmark", action="append", choices=tuple(BENCHMARKS))
    p.add_argument("--replicate", action="append", choices=REPLICATE_IDS)
    sub.add_parser("e2e-safety")
    sub.add_parser("judge-stability")
    sub.add_parser("final-b3")
    args = parser.parse_args()
    if args.command == "freeze":
        freeze_architecture()
    elif args.command == "stability":
        run_stability(args.benchmark, args.replicate)
    elif args.command == "e2e-safety":
        run_e2e_safety_probe()
    elif args.command == "judge-stability":
        print(json.dumps(run_judge_stability(), indent=2))
    elif args.command == "final-b3":
        print(json.dumps(run_final_b3(), indent=2))


if __name__ == "__main__":
    main()
