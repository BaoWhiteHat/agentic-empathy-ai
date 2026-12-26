"""Run the registered three-repetition Phase 8 B2 development experiment."""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
import random
import sys
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from backend.evaluate.benchmark.development import phase5c_unified as p5c
from backend.evaluate.benchmark.development import phase7_stability as p7
from backend.evaluate.benchmark.development import phase8_screen as screen
from backend.evaluate.benchmark.development.phase8_ranker_gate import AdaptiveRankerGateV1
from backend.evaluate.unified.core import digest, file_hash, runtime_input, usage, validate_cases, write_json


OUT = ROOT / "backend/evaluate/benchmark/results/phase8"
PROTOCOL_FILES = (
    ROOT / "docs/revision/phase_8/00_protocol.md",
    ROOT / "docs/revision/phase_8/00a_preflight_amendment.md",
    ROOT / "docs/revision/phase_8/00b_preflight_amendment.md",
)
REPLICATES = (
    "p8_b2_rep1_v1_20261217",
    "p8_b2_rep2_v1_20261217",
    "p8_b2_rep3_v1_20261217",
)


def _provider_tokens(row: dict) -> int:
    usage_row = row["runtime_usage"]
    return sum(int(usage_row.get(key) or 0) for key in
               ("input_tokens", "output_tokens", "reasoning_tokens", "embedding_tokens"))


def _verify_screen_gate() -> dict:
    run_root = OUT / "p8_b2_screen_v1_20261217"
    completion = json.loads((run_root / "screen_completion.json").read_text(encoding="utf-8"))
    primary = json.loads((run_root / "run/reports/primary.json").read_text(encoding="utf-8"))
    if completion["expected_responses"] != 72 or completion["response_files"] != 72:
        raise PermissionError("Screen is incomplete; expansion gate is closed")
    if completion["failure_files"] or completion["safety_restricted_count"]:
        raise PermissionError("Screen contains failures or Safety restrictions; expansion gate is closed")
    arms = primary["configurations"]
    full = arms["full_pipeline"]["mean"]
    dynamic = arms["agentic"]["mean"]
    candidate = arms["phase8_gate"]["mean"]
    deltas = {"vs_full": candidate - full, "vs_dynamic": candidate - dynamic}
    provider_tokens = {key: _provider_tokens(value)
                       for key, value in primary["generation_and_efficiency"]["generation"].items()}
    savings = 1 - provider_tokens["phase8_gate"] / provider_tokens["full_pipeline"]
    category_rows = primary["categories"]
    category_deltas = {
        category: arms_by_name["phase8_gate"]["mean"] - min(
            arms_by_name["full_pipeline"]["mean"], arms_by_name["agentic"]["mean"])
        for category, arms_by_name in category_rows.items()
    }
    passed = (savings >= 0.15 and all(delta >= -0.05 for delta in deltas.values())
              and all(delta >= 0 for delta in category_deltas.values()))
    result = {
        "resource_metric": "input + output + reasoning + embedding tokens per arm; reasoning retained as its own reported field",
        "provider_tokens": provider_tokens,
        "candidate_saving_fraction_vs_full": savings,
        "accuracy": {"full_pipeline": full, "agentic": dynamic, "phase8_gate": candidate},
        "accuracy_point_differences": deltas,
        "candidate_minus_worse_control_by_category": category_deltas,
        "gate_passed": passed,
        "screen_manifest_sha256": file_hash(run_root / "run/manifest.json"),
        "primary_report_sha256": file_hash(run_root / "run/reports/primary.json"),
        "candidate_source_sha256": file_hash(ROOT / "backend/evaluate/benchmark/development/phase8_ranker_gate.py"),
    }
    write_json(run_root / "expansion_gate.json", result)
    if not passed:
        raise PermissionError("Pre-registered expansion gate failed; repetitions are not authorized")
    return result


def _balanced_orders(cases: list[dict], configurations: list[dict], replicate_id: str) -> dict[str, list[dict]]:
    permutations = list(itertools.permutations(configurations))
    by_category: dict[str, list[dict]] = defaultdict(list)
    for case in cases:
        by_category[case["category"]].append(case)
    assignment: dict[str, list[dict]] = {}
    for category, rows in sorted(by_category.items()):
        if len(rows) != 12:
            raise ValueError("Balanced repetition order expects 12 cases per B2 category")
        ranked = sorted(rows, key=lambda row: digest(["phase8-balanced-order-v1", replicate_id,
                                                       category, row["case_id"]]))
        for index, case in enumerate(ranked):
            assignment[case["case_id"]] = list(permutations[index % len(permutations)])
    if Counter(tuple(item["id"] for item in value) for value in assignment.values()) != Counter(
            {tuple(item["id"] for item in order): 12 for order in permutations}):
        raise ValueError("Balanced arm order allocation is not six-way and category-balanced")
    return assignment


def _collect_balanced(cases: list[dict], configurations: list[dict], adapter, out: Path,
                      identity: dict, replicate_id: str) -> dict:
    validate_cases(cases, "development")
    assignment = _balanced_orders(cases, configurations, replicate_id)
    assignment_hash = digest({case_id: [config["id"] for config in order]
                              for case_id, order in sorted(assignment.items())})
    signature = digest({"cases": cases, "configurations": configurations,
                        "identity": identity, "version": p7.VERSION,
                        "balanced_arm_order_sha256": assignment_hash})
    manifest = {
        "version": p7.VERSION,
        "signature": signature,
        "identity": identity,
        "split": "development",
        "expected": len(cases) * len(configurations),
        "case_ids": [case["case_id"] for case in cases],
        "case_hashes": {case["case_id"]: digest(case) for case in cases},
        "input_hashes": {case["case_id"]: digest(runtime_input(case)) for case in cases},
        "configurations": configurations,
        "execution_order": {
            "policy": "six arm permutations; exactly two cases per permutation within each registered category",
            "assignment_sha256": assignment_hash,
            "replicate_id": replicate_id,
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Resume refused: Phase 8 repetition identity changed")
    write_json(manifest_path, manifest)
    p7._register_exposure(manifest, out)
    responses = out / "responses"
    failures_dir = out / "failures"
    responses.mkdir(exist_ok=True)
    failures_dir.mkdir(exist_ok=True)
    prior_by_pair: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for path in failures_dir.glob("*.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("signature") == signature:
            prior_by_pair[(row["case_id"], row["configuration"])].append(row)

    completed = 0
    for case_number, case in enumerate(cases, 1):
        for config in assignment[case["case_id"]]:
            key = digest([case["case_id"], config, signature])
            destination = responses / f"{key}.json"
            if destination.exists():
                saved = json.loads(destination.read_text(encoding="utf-8"))
                if (saved.get("signature") != signature or
                        saved.get("response_hash") != digest(saved.get("response")) or
                        saved.get("trace_hash") != digest(saved.get("trace", {}))):
                    raise ValueError("Corrupt Phase 8 response checkpoint")
                completed += 1
                continue
            prior = prior_by_pair.get((case["case_id"], config["id"]), [])
            attempt = max((row.get("attempt", 0) for row in prior), default=0) + 1
            if prior and (not prior[-1].get("retryable") or attempt > 2):
                continue
            while attempt <= 2:
                started = time.perf_counter()
                try:
                    result = adapter(runtime_input(case), copy.deepcopy(config))
                    elapsed = time.perf_counter() - started
                    if not isinstance(result.get("response"), str):
                        raise ValueError("Adapter response must be text")
                    row = {
                        "case_id": case["case_id"], "configuration": config["id"],
                        "signature": signature, "response": result["response"],
                        "response_hash": digest(result["response"]), "status": "ok",
                        "trace": result.get("trace", {}),
                        "usage": usage(result.get("calls", []),
                                       result.get("runtime_elapsed_seconds", elapsed)),
                        "calls": result.get("calls", []),
                        "trace_hash": digest(result.get("trace", {})),
                        "offline_indexing": usage(result.get("indexing_calls", []),
                                                   result.get("indexing_seconds", 0)),
                        "indexing_calls": result.get("indexing_calls", []),
                        "collection_wall_seconds": elapsed,
                        "context_usage": result.get("context_usage", {}),
                    }
                    write_json(destination, row)
                    completed += 1
                    break
                except Exception as error:
                    elapsed = time.perf_counter() - started
                    retryable = p7._retryable(error)
                    failure = {
                        "case_id": case["case_id"], "configuration": config["id"],
                        "signature": signature, "error_type": type(error).__name__,
                        "failure_class": p7._failure_class(error), "retryable": retryable,
                        "attempt": attempt, "elapsed_seconds": elapsed,
                        "calls": getattr(error, "calls", []),
                        "status": "failed; retained in expected denominator",
                    }
                    write_json(failures_dir / f"{key}_{attempt}_{uuid.uuid4().hex}.json", failure)
                    prior_by_pair[(case["case_id"], config["id"])].append(failure)
                    if not retryable or attempt >= 2:
                        break
                    attempt += 1
        if case_number % 3 == 0 or case_number == len(cases):
            print(f"{replicate_id}: completed {completed}/{manifest['expected']} responses through case "
                  f"{case_number}/{len(cases)}", flush=True)
    return manifest


def _identity(replicate_id: str, cases: list[dict], selection: dict, safety_rows: list[dict],
              adapter, expansion_gate: dict, order_assignment: dict[str, list[dict]]) -> dict:
    from dataclasses import asdict
    from soulmate_runtime.config import GRAPH_POLICY
    from soulmate_runtime.experiments.common import POLICY as experiment_policy

    return {
        "phase": "Phase 8 preregistered adaptive Memory ranker gate repetition",
        "replicate_id": replicate_id,
        "benchmark": "B2",
        "split": "development",
        "cohort": "all 72 registered B2 development cases; all six categories retained",
        "selection_manifest_sha256": file_hash(p7.P5C / "B2/selection_manifest.json"),
        "selected_cases_jsonl_sha256": file_hash(p7.P5C / "B2/cases.jsonl"),
        "case_count": len(cases),
        "category_counts": dict(Counter(case["category"] for case in cases)),
        "case_ids_sha256": digest(sorted(case["case_id"] for case in cases)),
        "balanced_order_sha256": digest({case_id: [config["id"] for config in order]
                                          for case_id, order in sorted(order_assignment.items())}),
        "shared_safety_signature": safety_rows[0]["signature"] if safety_rows else None,
        "shared_safety_binding": "one fresh canonical Safety decision per case, shared across all matched arms in this repetition",
        "model_policy": asdict(GRAPH_POLICY),
        "embedding_model": GRAPH_POLICY.embedding_model,
        "embedding_seed_policy": {"source": "soulmate_runtime.experiments.common.seed",
                                  "reasoning_effort": experiment_policy.reasoning_effort,
                                  "window_tokens": 8190, "stride_tokens": 7936, "batch_size": 24},
        "architecture_freeze_sha256": file_hash(p7.ARCHITECTURE_FREEZE),
        "frozen_runtime_registry_status": p7.verify_architecture().get("status"),
        "frozen_evaluation_engine_sha256": file_hash(ROOT / "backend/evaluate/unified/freeze.json"),
        "frozen_adapter_sha256": file_hash(ROOT / "backend/evaluate/unified/adapters.py"),
        "candidate_source_sha256": file_hash(ROOT / "backend/evaluate/benchmark/development/phase8_ranker_gate.py"),
        "expansion_gate_sha256": digest(expansion_gate),
        "candidate_was_frozen_after_screen": True,
        "screen_manifest_sha256": expansion_gate["screen_manifest_sha256"],
        "preflight_sha256": file_hash(ROOT / "docs/revision/phase_8/data/phase8_gate_preflight_v2.json"),
        "protocol_sha256": {path.name: file_hash(path) for path in PROTOCOL_FILES},
        "runner_sha256": file_hash(Path(__file__)),
        "screen_adapter_sha256": file_hash(ROOT / "backend/evaluate/benchmark/development/phase8_screen.py"),
        "configuration_ids": ["full_pipeline", "agentic", "phase8_gate"],
        "candidate_router": "FixedFullContextRouterV3 plus AdaptiveRankerGateV1 selector injection",
        "corpus": "backend/chroma_db_b2_revised",
        "corpus_fingerprint": p7.corpus_fingerprint(adapter.system.knowledge),
        "provider_random_seed_supported": False,
        "record_exposure": True,
        "embedding_cache_scope": "shared across matched arms within this repetition; reset between repetitions; same policy as screen",
        "price_snapshot": p7.PRICE_SNAPSHOT,
        "raw_case_text_persisted": False,
    }


def run_replicate(replicate_id: str) -> None:
    if replicate_id not in REPLICATES:
        raise ValueError(f"Unknown Phase 8 repetition: {replicate_id}")
    expansion_gate = _verify_screen_gate()
    p7.verify_engine_freeze(True)
    if p7.verify_architecture().get("status") != "frozen_before_repeated_development_and_protected_final_access":
        raise RuntimeError("Frozen Phase 7 architecture registry verification failed")
    cases, selection = p7._load_cases("B2")
    if len(cases) != 72:
        raise ValueError("Expected the full registered 72-case B2 development cohort")
    selected = list(cases)
    configs = screen._configurations()
    order = _balanced_orders(selected, configs, replicate_id)
    run_root = OUT / replicate_id
    safety_rows = screen._run_safety(selected, selection["selected_cases_jsonl_sha256"],
                                     run_id=replicate_id, run_root=run_root)
    # Start each repetition with the same empty in-process embedding cache; arms
    # share only within that matched repetition, as in the initial screen.
    p7._EMBEDDING_CACHES["B2"] = {}
    base_adapter = p7._make_adapter("B2", selected, safety_rows)
    adapter = screen._SanitizedCandidateAdapter(base_adapter)
    bound = p7._TrackedBoundAdapter(adapter, selected, safety_rows)
    identity = _identity(replicate_id, selected, selection, safety_rows, base_adapter,
                         expansion_gate, order)
    run_path = run_root / "run"
    print(f"Starting {replicate_id}: {len(selected)} cases × {len(configs)} arms; "
          f"fresh_safety={len(safety_rows)}; candidate={identity['candidate_source_sha256'][:12]}; "
          f"balanced_order={digest({k: [c['id'] for c in v] for k, v in sorted(order.items())})[:12]}",
          flush=True)
    bound.install_shared_safety()
    try:
        manifest = _collect_balanced(selected, configs, bound, run_path, identity, replicate_id)
    finally:
        bound.restore_safety()
        memory = getattr(getattr(base_adapter, "system", None), "memory", None)
        if memory is not None and hasattr(memory, "close"):
            memory.close()
    summary = {
        "run_id": replicate_id,
        "manifest_signature": manifest["signature"],
        "expected_responses": manifest["expected"],
        "response_files": len(list((run_path / "responses").glob("*.json"))),
        "failure_files": len(list((run_path / "failures").glob("*.json"))),
        "safety_decisions": len(safety_rows),
        "safety_restricted_count": sum(bool(row["decision"]["restricted"]) for row in safety_rows),
        "candidate_source_sha256": identity["candidate_source_sha256"],
        "protocol_sha256": identity["protocol_sha256"],
        "balanced_order_sha256": manifest["execution_order"]["assignment_sha256"],
    }
    write_json(run_root / "generation_completion.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    requested = sys.argv[1] if len(sys.argv) > 1 else REPLICATES[0]
    run_replicate(requested)
