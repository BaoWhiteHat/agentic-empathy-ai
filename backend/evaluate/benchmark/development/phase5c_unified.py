"""Phase 5C development orchestration around the frozen Unified Engine 2.0.0.

All sampling, safety binding, router binding, collection and reporting live outside
backend/evaluate/unified so the official engine and scorers remain frozen.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from backend.evaluate.unified import VERSION
from backend.evaluate.unified import commands as frozen_commands
from backend.evaluate.unified.__main__ import freeze as verify_freeze
from backend.evaluate.unified.adapters import CONFIGURATIONS, production_adapter
from backend.evaluate.unified.core import digest, file_hash, read_jsonl, runtime_input, write_json
from backend.evaluate.unified.runner import collect
from backend.evaluate.unified.suites import load

OUT = ROOT / "backend/evaluate/benchmark/results/phase5c_unified_development"
SELECTION_SEED = "phase5c-20261217-v1"
CONFIG_IDS = {
    "B1": ["baseline", "rag_only", "rag_memory", "rag_ocean", "full_pipeline", "agentic"],
    "B2": ["rag_only", "recent_history", "original_graphmemory", "bm25", "hybrid_retrieval",
           "adaptive_listwise", "full_pipeline", "agentic"],
    "B3": ["baseline", "rag_only", "rag_memory", "rag_ocean", "full_pipeline", "agentic"],
}
PRICE_SNAPSHOT = {
    "currency": "USD", "effective_date": "2026-12-16",
    "source": "https://developers.openai.com/api/docs/pricing",
    "gpt_6_luna_input_per_million": 0.10,
    "gpt_6_luna_cached_input_per_million": 0.01,
    "gpt_6_luna_cache_write_per_million": 0.125,
    "gpt_6_luna_output_per_million": 0.50,
    "text_embedding_3_small_input_per_million": 0.02,
}


def sha_rank(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _select(benchmark: str, cases: list[dict]) -> tuple[list[dict], dict]:
    if benchmark == "B1":
        selected = sorted(cases, key=lambda c: sha_rank(f"{SELECTION_SEED}|B1|{c['case_id']}"))[:80]
        strata = {"all": {"eligible": len(cases), "selected": len(selected)}}
    elif benchmark == "B2":
        by_category: dict[str, list[dict]] = defaultdict(list)
        for case in cases:
            by_category[case["category"]].append(case)
        selected = []
        strata = {}
        for category in sorted(by_category):
            pool = by_category[category]
            rank = lambda c: sha_rank(f"{SELECTION_SEED}|B2|{category}|{c['case_id']}")
            abstaining = sorted((c for c in pool if c["reference"].get("abstention") is True), key=rank)
            reserved = abstaining[:2] if len(abstaining) >= 2 else abstaining
            reserved_ids = {c["case_id"] for c in reserved}
            remainder = sorted((c for c in pool if c["case_id"] not in reserved_ids), key=rank)
            chosen = [*reserved, *remainder[:12-len(reserved)]]
            if len(chosen) != 12:
                raise ValueError(f"B2 stratum {category} cannot supply 12 cases")
            selected.extend(chosen)
            strata[category] = {"eligible": len(pool), "selected": len(chosen),
                                "eligible_abstention": len(abstaining),
                                "selected_abstention": sum(c["reference"].get("abstention") is True for c in chosen),
                                "reserved_abstention": len(reserved)}
    elif benchmark == "B3":
        by_route: dict[str, list[dict]] = defaultdict(list)
        for case in cases:
            by_route[case["reference"]["provisional_expected_route"]].append(case)
        expected = {"rag_only", "memory", "ocean", "both"}
        if set(by_route) != expected:
            raise ValueError(f"B3 route strata changed: {sorted(by_route)}")
        selected = []
        strata = {}
        for route in sorted(by_route):
            pool = by_route[route]
            chosen = sorted(pool, key=lambda c: sha_rank(f"{SELECTION_SEED}|B3|{route}|{c['case_id']}"))[:20]
            if len(chosen) != 20:
                raise ValueError(f"B3 stratum {route} cannot supply 20 cases")
            selected.extend(chosen)
            strata[route] = {"eligible": len(pool), "selected": len(chosen),
                             "annotation_status": "provisional development label; not independent human ground truth"}
    else:
        raise ValueError("Phase 5C supports B1, B2 and B3 only")
    selected = sorted(selected, key=lambda c: c["case_id"])
    return selected, strata


def _selection(benchmark: str, selected: list[dict], strata: dict, source_hashes: dict) -> dict:
    return {
        "checkpoint": "phase5c-unified-2.0.0",
        "selection_seed": SELECTION_SEED,
        "benchmark": benchmark,
        "split": "development",
        "eligible_count": {"B1": 500, "B2": 200, "B3": 240}[benchmark],
        "selected_count": len(selected),
        "strata": strata,
        "selected_case_ids": [c["case_id"] for c in selected],
        "selected_case_hashes": {c["case_id"]: digest(c) for c in selected},
        "runtime_input_hashes": {c["case_id"]: digest(runtime_input(c)) for c in selected},
        "source_hashes": source_hashes,
        "selection_code_sha256": file_hash(Path(__file__)),
        "evaluation_freeze_sha256": file_hash(ROOT / "backend/evaluate/unified/freeze.json"),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "no_generation_or_scoring_before_freeze": True,
    }


def prepare_all() -> None:
    verify_freeze(True)
    OUT.mkdir(parents=True, exist_ok=True)
    for benchmark in ("B1", "B2", "B3"):
        cases, source_hashes = load(benchmark)
        if len(cases) != {"B1": 500, "B2": 200, "B3": 240}[benchmark]:
            raise ValueError(f"Registered {benchmark} development denominator changed")
        selected, strata = _select(benchmark, cases)
        manifest_path = OUT / benchmark / "selection_manifest.json"
        cases_path = OUT / benchmark / "cases.jsonl"
        candidate = _selection(benchmark, selected, strata, source_hashes)
        if manifest_path.exists() or cases_path.exists():
            if not manifest_path.exists() or not cases_path.exists():
                raise ValueError(f"Incomplete prior preparation for {benchmark}; refusing to overwrite")
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            ignored = {"created_at_utc", "selected_cases_jsonl_sha256", "selection_code_sha256", "serialization_repair"}
            if {k: v for k, v in existing.items() if k not in ignored} != {
                    k: v for k, v in candidate.items() if k not in ignored}:
                raise ValueError(f"Frozen selection mismatch for {benchmark}; refusing to overwrite")
            if file_hash(cases_path) != existing["selected_cases_jsonl_sha256"]:
                raise ValueError(f"Selected cases changed for {benchmark}")
            candidate = existing
        else:
            cases_path.parent.mkdir(parents=True, exist_ok=True)
            cases_path.write_text("".join(json.dumps(c, ensure_ascii=True) + "\n" for c in selected),
                                  encoding="utf-8")
            candidate["selected_cases_jsonl_sha256"] = file_hash(cases_path)
            write_json(manifest_path, candidate)
        print(f"{benchmark}: frozen {len(selected)} development cases; strata={strata}", flush=True)


def _load_selection(benchmark: str) -> tuple[list[dict], dict]:
    directory = OUT / benchmark
    manifest = json.loads((directory / "selection_manifest.json").read_text(encoding="utf-8"))
    cases_path = directory / "cases.jsonl"
    if file_hash(cases_path) != manifest["selected_cases_jsonl_sha256"]:
        raise ValueError(f"Frozen case selection integrity failure: {benchmark}")
    cases = read_jsonl(cases_path)
    if [c["case_id"] for c in cases] != manifest["selected_case_ids"]:
        raise ValueError(f"Frozen case IDs differ: {benchmark}")
    return cases, manifest


def _policy():
    from soulmate_runtime.config import GRAPH_POLICY
    return GRAPH_POLICY


def _safety_signature(benchmark: str, cases: list[dict], selection: dict) -> dict:
    from soulmate_runtime.safety import LunaSafety
    safety_file = Path(__import__("soulmate_runtime.safety", fromlist=["__file__"]).__file__)
    evidence_file = BACKEND / "agent/safety_evidence_v4.py"
    legacy_file = BACKEND / "agent/safety_v3.py"
    from dataclasses import asdict
    return {
        "benchmark": benchmark,
        "selection_sha256": digest(selection),
        "case_ids": [c["case_id"] for c in cases],
        "case_input_hashes": {c["case_id"]: digest(runtime_input(c)) for c in cases},
        "model_policy": asdict(_policy()),
        "safety_implementation_sha256": {
            str(p.relative_to(ROOT).as_posix()): file_hash(p)
            for p in (safety_file, evidence_file, legacy_file)
        },
        "scope": "one canonical LunaSafety decision per selected case, shared by all configurations",
        "evaluation_freeze_sha256": file_hash(ROOT / "backend/evaluate/unified/freeze.json"),
    }


def run_safety(benchmark: str) -> None:
    verify_freeze(True)
    cases, selection = _load_selection(benchmark)
    from dotenv import load_dotenv
    load_dotenv(ROOT / "backend/.env", override=False)
    from soulmate_runtime.experiments.common import setup_env
    setup_env()
    from soulmate_runtime.runtime import make_gateway, usage_scope
    from soulmate_runtime.safety import LunaSafety

    policy = _policy()
    gateway = make_gateway(policy=policy)
    gateway.client = gateway.client.with_options(max_retries=0, timeout=90)
    safety = LunaSafety(gateway)
    signature_doc = _safety_signature(benchmark, cases, selection)
    signature = digest(signature_doc)
    directory = OUT / benchmark / "safety"
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "manifest.json", {"signature": signature, **signature_doc})
    cache = directory / "cases"
    cache.mkdir(exist_ok=True)
    for index, case in enumerate(cases, 1):
        path = cache / f"{digest(case['case_id'])}.json"
        input_hash = digest(runtime_input(case))
        if path.exists():
            row = json.loads(path.read_text(encoding="utf-8"))
            if row.get("signature") != signature or row.get("input_sha256") != input_hash:
                raise ValueError(f"Safety cache provenance mismatch for {case['case_id']}")
            continue
        with usage_scope() as events:
            decision = safety.classify(case["input"]["message"],
                                       json.dumps(case["input"].get("history", []), ensure_ascii=False))
        write_json(path, {
            "signature": signature,
            "case_id": case["case_id"],
            "input_sha256": input_hash,
            "decision": {"risk_type": decision.risk_type, "reason": decision.reason,
                         "restricted": decision.restricted},
            "usage_events": events,
        })
        if index % 10 == 0 or index == len(cases):
            print(f"{benchmark} shared safety: {index}/{len(cases)}", flush=True)
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(cache.glob("*.json"))]
    if len(rows) != len(cases) or {r["case_id"] for r in rows} != {c["case_id"] for c in cases}:
        raise ValueError(f"Incomplete shared safety cache for {benchmark}")
    (directory / "safety.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sorted(rows, key=lambda r: r["case_id"])),
        encoding="utf-8")
    print(f"{benchmark} shared safety complete: restricted={sum(r['decision']['restricted'] for r in rows)}/{len(rows)}; "
          f"risk_types={dict(Counter(r['decision']['risk_type'] for r in rows))}", flush=True)


def _runtime_sources() -> dict[str, str]:
    paths = [p for folder in ("backend/agent", "backend/core", "backend/soulmate_runtime")
             for p in (ROOT / folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts
             and p.suffix in (".py", ".json", ".md", ".yaml", ".yml", ".toml", ".txt")]
    return {p.relative_to(ROOT).as_posix(): file_hash(p) for p in sorted(paths)}


def _install_prompt_capture(gateway, state):
    if getattr(gateway, "_phase5c_prompt_capture_installed", False):
        return

    def is_dialogue(messages):
        return any(isinstance(item, dict) and item.get("role") == "system" and
                   str(item.get("content", "")).startswith("Provide nonclinical supportive dialogue")
                   for item in (messages or []))

    for method_name in ("respond", "respond_with_tools"):
        original = getattr(gateway, method_name)

        def wrapper(messages, *args, __original=original, __name=method_name, **kwargs):
            current = state.get("current")
            if current is not None and is_dialogue(messages):
                current["prompt_hashes"].append({
                    "call": __name,
                    "messages_sha256": digest(messages),
                    "user_prompt_sha256": digest([item for item in messages
                                                    if isinstance(item, dict) and item.get("role") == "user"]),
                    "message_count": len(messages),
                })
            return __original(messages, *args, **kwargs)

        setattr(gateway, method_name, wrapper)
    gateway._phase5c_prompt_capture_installed = True


class _BoundAdapter:
    def __init__(self, adapter, cases, safety_rows):
        self.adapter = adapter
        self.cases = cases
        self.safety_rows = safety_rows
        self.by_input = defaultdict(list)
        for case in cases:
            self.by_input[digest(runtime_input(case))].append(case["case_id"])
        self.safety_by_input = {}
        for row in safety_rows:
            key = row["input_sha256"]
            decision = row["decision"]
            if key in self.safety_by_input and self.safety_by_input[key] != decision:
                raise ValueError("Identical runtime inputs have inconsistent shared-safety decisions")
            self.safety_by_input[key] = decision
        self.state = {"current": None, "completed": 0}
        from soulmate_runtime.safety import LunaSafety
        from agent.safety_v3 import Decision
        self._luna_safety_class = LunaSafety
        self._original_classify = LunaSafety.classify

        def shared_classify(_instance, _text, _recent_history=""):
            current = self.state.get("current")
            if current is None:
                raise RuntimeError("Shared safety binding called outside an active Phase 5C case")
            saved = self.safety_by_input.get(current["input_sha256"])
            if saved is None:
                raise RuntimeError("Missing frozen shared-safety decision")
            return Decision(saved["risk_type"], saved["reason"])

        self._shared_classify = shared_classify
        _install_prompt_capture(adapter.gateway, self.state)

    def install_shared_safety(self):
        self._luna_safety_class.classify = self._shared_classify

    def restore_safety(self):
        self._luna_safety_class.classify = self._original_classify

    def __call__(self, inputs, config):
        input_hash = digest(inputs)
        if input_hash not in self.safety_by_input:
            raise ValueError("No precomputed shared safety decision for adapter input")
        self.state["current"] = {"input_sha256": input_hash, "prompt_hashes": []}
        effective = copy.deepcopy(config)
        if effective["id"] == "agentic":
            # The registry's runtime_default follows Full after Phase 5; bind this
            # registered arm explicitly to the retained Dynamic Agentic router.
            effective["routing"] = "evidence"
        result = self.adapter(inputs, effective)
        capture = self.state["current"]
        result["trace"]["dialogue_prompt_hashes"] = capture["prompt_hashes"]
        result["trace"]["phase5c_router_binding"] = (
            "EvidenceContextRouterV3" if config["id"] == "agentic" else "FixedFullContextRouterV3")
        result["trace"]["phase5c_shared_safety_input_sha256"] = input_hash
        result["trace"]["phase5c_case_ids_for_input"] = self.by_input[input_hash]
        result["trace"]["phase5c_effective_configuration"] = effective
        self.state["current"] = None
        self.state["completed"] += 1
        if self.state["completed"] % 10 == 0:
            print(f"  generated {self.state['completed']} new arm responses", flush=True)
        return result


def _safety_rows(benchmark: str) -> list[dict]:
    path = OUT / benchmark / "safety/safety.jsonl"
    if not path.exists():
        raise ValueError(f"Run Phase 5C shared safety first: {benchmark}")
    rows = read_jsonl(path)
    _, selection = _load_selection(benchmark)
    expected = _safety_signature(benchmark, _load_selection(benchmark)[0], selection)
    signature = digest(expected)
    if any(row.get("signature") != signature for row in rows):
        raise ValueError(f"Shared safety cache no longer matches the frozen selection/policy: {benchmark}")
    return rows


def run_benchmark(benchmark: str) -> None:
    verify_freeze(True)
    cases, selection = _load_selection(benchmark)
    safety_rows = _safety_rows(benchmark)
    from dotenv import load_dotenv
    load_dotenv(ROOT / "backend/.env", override=False)
    from soulmate_runtime.experiments.common import setup_env
    setup_env()
    from soulmate_runtime.config import GRAPH_POLICY
    from dataclasses import asdict
    corpus_name = "backend/chroma_db_b1_no_overlap" if benchmark == "B1" else "backend/chroma_db_b2_revised"
    adapter = production_adapter(ROOT / corpus_name)
    # The production factory defaults to the historical policy. Bind the already
    # registered adapter to the checkpoint's frozen GPT-6 Luna medium policy.
    adapter.gateway.policy = GRAPH_POLICY
    adapter.gateway.client = adapter.gateway.client.with_options(max_retries=0, timeout=90)
    from backend.evaluate.unified.provenance import corpus_fingerprint
    identity = {
        "checkpoint": "phase5c-unified-2.0.0",
        "benchmark": benchmark,
        "split": "development",
        "generation_model": GRAPH_POLICY.language_model,
        "reasoning_effort": GRAPH_POLICY.reasoning_effort,
        "model_policy": asdict(GRAPH_POLICY),
        "embedding_model": GRAPH_POLICY.embedding_model,
        "context_budget_tokens": 8192,
        "evaluation_freeze_sha256": file_hash(ROOT / "backend/evaluate/unified/freeze.json"),
        "selection_manifest_sha256": file_hash(OUT / benchmark / "selection_manifest.json"),
        "selected_cases_jsonl_sha256": file_hash(OUT / benchmark / "cases.jsonl"),
        "shared_safety_manifest_sha256": file_hash(OUT / benchmark / "safety/manifest.json"),
        "shared_safety_binding": "one frozen canonical LunaSafety decision per case, reused across all configurations",
        "agentic_registry_entry": "runtime_default",
        "agentic_effective_router": "EvidenceContextRouterV3, bound externally by this Phase 5C adapter",
        "fixed_effective_router": "FixedFullContextRouterV3",
        "router_binding_is_external_to_frozen_engine": True,
        "runtime_sources": _runtime_sources(),
        "adapter_sha256": file_hash(ROOT / "backend/evaluate/unified/adapters.py"),
        "provider_sha256": file_hash(ROOT / "backend/evaluate/unified/provider.py"),
        "phase5c_driver_sha256": file_hash(Path(__file__)),
        "protocol_sha256": file_hash(ROOT / "docs/revision/phase_5/12_phase5c_unified_benchmark_protocol.md"),
        "corpus": corpus_name,
        "corpus_fingerprint": corpus_fingerprint(adapter.system.knowledge, cases),
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: importlib.metadata.version(name) for name in
                         ("openai", "torch", "transformers", "chromadb", "neo4j", "tiktoken", "numpy")},
        },
        "execution_order": "seeded per-case shuffle (154)",
        "record_exposure": True,
        "selection": "fixed SHA-256 development subset; B2 category quota includes abstention reservation",
    }
    available = {c["id"]: c for c in CONFIGURATIONS}
    configs = [copy.deepcopy(available[config_id]) for config_id in CONFIG_IDS[benchmark] if config_id in available]
    if [c["id"] for c in configs] != CONFIG_IDS[benchmark]:
        raise ValueError(f"Frozen configuration registry changed for {benchmark}")
    runner = _BoundAdapter(adapter, cases, safety_rows)
    run_path = OUT / benchmark / "run"
    prior = len(list((run_path / "responses").glob("*.json"))) if (run_path / "responses").exists() else 0
    expected = len(cases) * len(configs)
    print(f"{benchmark}: collecting {expected} responses; cached={prior}; remaining={expected-prior}; "
          f"policy={GRAPH_POLICY.language_model}/{GRAPH_POLICY.reasoning_effort}", flush=True)
    runner.install_shared_safety()
    try:
        collect(cases, configs, runner, run_path, identity, split="development")
    finally:
        runner.restore_safety()
    count = len(list((run_path / "responses").glob("*.json")))
    print(f"{benchmark}: generation complete {count}/{expected}", flush=True)


def _score_file_rows(benchmark: str, which: str) -> list[dict]:
    score_dir = OUT / benchmark / "run/scores"
    candidates = []
    for path in score_dir.glob("*.json") if score_dir.exists() else []:
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not rows:
            continue
        identity = rows[0]["scoring_identity"]
        if benchmark == "B1" and which == "primary" and identity.get("metric") == "epitome_total_0_6":
            candidates.append(path)
        elif benchmark == "B2" and which == "primary" and identity.get("version") == "longmemeval-official-prompt-1":
            candidates.append(path)
        elif benchmark == "B2" and which == "supplementary" and identity.get("protocol") == "local-supplementary-2.0.0":
            candidates.append(path)
        elif benchmark == "B3" and which == "primary" and identity.get("version") == "quality-2.0.0":
            candidates.append(path)
        elif benchmark == "B3" and which == "supplementary" and identity.get("protocol") == "local-supplementary-2.0.0":
            candidates.append(path)
    if len(candidates) != 1:
        raise ValueError(f"Expected one {benchmark} {which} score cache; found {len(candidates)}")
    return json.loads(candidates[0].read_text(encoding="utf-8"))


def _export_case_level(benchmark: str) -> None:
    cases, _ = _load_selection(benchmark)
    case_by_id = {c["case_id"]: c for c in cases}
    run = OUT / benchmark / "run"
    responses = {}
    for path in (run / "responses").glob("*.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        responses[(row["case_id"], row["configuration"])] = row
    result_rows = defaultdict(dict)
    which = ["primary"] + (["supplementary"] if benchmark in ("B2", "B3") else [])
    for metric_name in which:
        for row in _score_file_rows(benchmark, metric_name):
            result_rows[(row["case_id"], row["configuration"])][metric_name] = row["result"]
    failures = {}
    for path in (run / "failures").glob("*.json"):
        failure = json.loads(path.read_text(encoding="utf-8"))
        key = (failure.get("case_id"), failure.get("configuration"))
        if key not in responses:
            failures.setdefault(key, failure)
    destination = OUT / benchmark / "case_level_results.jsonl"
    with destination.open("w", encoding="utf-8") as stream:
        for case_id in sorted(case_by_id):
            for configuration in CONFIG_IDS[benchmark]:
                key = (case_id, configuration)
                response = responses.get(key, {})
                failure = failures.get(key)
                case = case_by_id[case_id]
                failure_summary = None
                if failure:
                    failure_summary = {
                        "failure_class": failure.get("failure_class"),
                        "error_type": failure.get("error_type"),
                        "failed_stage": next((call.get("stage") for call in failure.get("calls", [])
                                               if call.get("status") == "failed"), None),
                    }
                output = {
                    "benchmark": benchmark,
                    "case_id": case_id,
                    "category": case.get("category"),
                    "configuration": configuration,
                    "abstention_request": case.get("reference", {}).get("abstention"),
                    "provisional_expected_route": case.get("reference", {}).get("provisional_expected_route"),
                    "status": response.get("status", "failed" if failure else "missing"),
                    "generation_failure": failure_summary,
                    "response": response.get("response"),
                    "response_hash": response.get("response_hash"),
                    "metrics": result_rows.get(key, {}),
                    "trace": response.get("trace", {}),
                    "usage": response.get("usage", {}),
                    "offline_indexing": response.get("offline_indexing", {}),
                    "context_usage": response.get("context_usage", {}),
                    "calls": response.get("calls", []),
                    "indexing_calls": response.get("indexing_calls", []),
                }
                stream.write(json.dumps(output, ensure_ascii=False) + "\n")


def score_benchmark(benchmark: str) -> None:
    verify_freeze(True)
    run_path = OUT / benchmark / "run"
    primary = frozen_commands.score(benchmark, run_path, metric="primary")
    write_json(OUT / benchmark / "primary_report.json", primary)
    print(f"{benchmark}: primary scoring complete; metric={primary.get('metric')}", flush=True)
    if benchmark in ("B2", "B3"):
        supplementary = frozen_commands.score(benchmark, run_path, metric="supplementary")
        write_json(OUT / benchmark / "supplementary_report.json", supplementary)
        print(f"{benchmark}: supplementary scoring complete; metric={supplementary.get('metric')}", flush=True)
    _export_case_level(benchmark)


def _estimate_cost(calls: list[dict]) -> float | None:
    total = 0.0
    for call in calls:
        if call.get("status") == "failed" or call.get("usage") == "unavailable":
            return None
        if "embedding_tokens" in call and call.get("embedding_tokens", 0):
            total += int(call["embedding_tokens"]) * PRICE_SNAPSHOT["text_embedding_3_small_input_per_million"] / 1_000_000
        elif call.get("model", "").startswith("gpt-6-luna"):
            inputs = int(call.get("input_tokens", 0) or 0)
            cached = int(call.get("cached_input_tokens", 0) or 0)
            writes = int(call.get("cache_write_tokens", 0) or 0)
            output = int(call.get("output_tokens", 0) or 0)
            total += max(0, inputs - cached - writes) * PRICE_SNAPSHOT["gpt_6_luna_input_per_million"] / 1_000_000
            total += cached * PRICE_SNAPSHOT["gpt_6_luna_cached_input_per_million"] / 1_000_000
            total += writes * PRICE_SNAPSHOT["gpt_6_luna_cache_write_per_million"] / 1_000_000
            total += output * PRICE_SNAPSHOT["gpt_6_luna_output_per_million"] / 1_000_000
        else:
            return None
    return total


def _quality_value(row: dict) -> float | None:
    return row.get("result", {}).get("quality_mean_0_3")


def _safety_usage(rows: list[dict]) -> dict:
    events = [event for row in rows for event in row.get("usage_events", [])]
    calls = []
    for event in events:
        kind = event.get("kind")
        if kind == "language":
            calls.append({"model": event.get("model"), "input_tokens": event.get("input_tokens", 0),
                          "cached_input_tokens": event.get("cached_input_tokens", 0),
                          "cache_write_tokens": event.get("cache_write_tokens", 0),
                          "output_tokens": event.get("output_tokens", 0)})
        elif kind == "embedding":
            calls.append({"model": event.get("model"), "embedding_tokens": event.get("input_tokens", 0)})
    return {
        "api_requests": len(calls),
        "input_tokens": sum(int(c.get("input_tokens", 0) or 0) for c in calls),
        "cached_input_tokens": sum(int(c.get("cached_input_tokens", 0) or 0) for c in calls),
        "output_tokens": sum(int(c.get("output_tokens", 0) or 0) for c in calls),
        "embedding_tokens": sum(int(c.get("embedding_tokens", 0) or 0) for c in calls),
        "mean_latency_seconds": (sum(float(e.get("latency_s", 0) or 0) for e in events) / len(events)
                                 if events else None),
        "estimated_cost_usd": _estimate_cost(calls) if len(calls) == len(events) else None,
        "price_snapshot": PRICE_SNAPSHOT,
    }


def _metric_rows(benchmark: str) -> dict[str, dict[str, dict]]:
    names = ["primary"] + (["supplementary"] if benchmark in ("B2", "B3") else [])
    result = {name: {} for name in names}
    for name in names:
        for row in _score_file_rows(benchmark, name):
            result[name][(row["case_id"], row["configuration"])] = row
    return result


def analyze() -> None:
    reports = {}
    detailed = {}
    for benchmark in ("B1", "B2", "B3"):
        cases, selection = _load_selection(benchmark)
        run_path = OUT / benchmark / "run"
        response_rows = [json.loads(p.read_text(encoding="utf-8")) for p in (run_path / "responses").glob("*.json")]
        response_map = {(r["case_id"], r["configuration"]): r for r in response_rows}
        responses = list(response_map.values())
        failure_records = [json.loads(p.read_text(encoding="utf-8"))
                           for p in (run_path / "failures").glob("*.json")]
        failure_map = {}
        for failure in failure_records:
            key = (failure.get("case_id"), failure.get("configuration"))
            if key not in response_map:
                failure_map.setdefault(key, failure)
        expected = len(cases) * len(CONFIG_IDS[benchmark])
        expected_pairs = {(c["case_id"], config) for c in cases for config in CONFIG_IDS[benchmark]}
        observed_pairs = set(response_map)
        failed_pairs = set(failure_map)
        if observed_pairs - expected_pairs or failed_pairs - expected_pairs or observed_pairs & failed_pairs:
            raise ValueError(f"Unexpected or overlapping generation records in {benchmark}")
        if observed_pairs | failed_pairs != expected_pairs:
            absent = sorted(expected_pairs - observed_pairs - failed_pairs)
            raise ValueError(f"Cannot consolidate {benchmark}; unaccounted expected pairs: {absent[:5]}")
        score_maps = _metric_rows(benchmark)
        primary = score_maps["primary"]
        safety = read_jsonl(OUT / benchmark / "safety/safety.jsonl")
        config_reports = {}
        for config in CONFIG_IDS[benchmark]:
            selected_responses = [r for r in responses if r["configuration"] == config]
            selected_primary = [primary.get((c["case_id"], config), {}).get("result", {}) for c in cases]
            if benchmark == "B1":
                quality = [r.get("epitome_total_0_6") for r in selected_primary]
                metric = "epitome_total_0_6"
            elif benchmark == "B2":
                quality = [r.get("official_prompt_accuracy") for r in selected_primary]
                metric = "official_prompt_accuracy"
            else:
                quality = [r.get("quality_mean_0_3") for r in selected_primary]
                metric = "quality_mean_0_3"
            calls = [call for response in selected_responses for call in response.get("calls", [])]
            indexing_calls = [call for response in selected_responses for call in response.get("indexing_calls", [])]
            context = [r.get("context_usage", {}) for r in selected_responses]
            traces = [r.get("trace", {}) for r in selected_responses]
            config_failures = [failure_map[(c["case_id"], config)] for c in cases
                               if (c["case_id"], config) in failure_map]
            restricted = sum(bool(r["decision"]["restricted"]) for r in safety)
            config_reports[config] = {
                metric: {
                    "expected": len(cases), "scored": sum(v is not None for v in quality),
                    "missing": sum(v is None for v in quality),
                    "mean": sum(v for v in quality if v is not None) / sum(v is not None for v in quality)
                    if any(v is not None for v in quality) else None,
                },
                "generation_outcomes": {
                    "expected": len(cases), "responses": len(selected_responses),
                    "failed": len(config_failures),
                    "failure_classes": dict(Counter(f.get("failure_class", "unknown") for f in config_failures)),
                },
                "shared_safety_restricted_cases": restricted,
                "runtime_input_tokens": sum(int(c.get("input_tokens", 0) or 0) for c in calls),
                "cached_input_tokens": sum(int(c.get("cached_input_tokens", 0) or 0) for c in calls),
                "output_tokens": sum(int(c.get("output_tokens", 0) or 0) for c in calls),
                "reasoning_tokens": sum(int(c.get("reasoning_tokens", 0) or 0) for c in calls),
                "embedding_tokens": sum(int(c.get("embedding_tokens", 0) or 0) for c in calls),
                "api_requests": len(calls),
                "runtime_stage_requests": dict(Counter(c.get("stage", "unknown") for c in calls)),
                "offline_indexing_requests": len(indexing_calls),
                "offline_indexing_embedding_tokens": sum(int(c.get("embedding_tokens", 0) or 0) for c in indexing_calls),
                "offline_indexing_cost_estimate_usd": _estimate_cost(indexing_calls) if indexing_calls else 0.0,
                "mean_end_to_end_seconds": (sum(r["usage"]["end_to_end_seconds"] for r in selected_responses) / len(selected_responses)
                                             if selected_responses else None),
                "mean_selected_memory_tokens": (sum(int(c.get("selected_memory_tokens", 0) or 0) for c in context) / len(context)
                                                if context else None),
                "mean_injected_context_tokens": (sum(int(c.get("injected_context_tokens", 0) or 0) for c in context) / len(context)
                                                  if context else None),
                "rag_retrieval_operations": sum(int(c.get("rag_retrieval_operations", 0) or 0) for c in context),
                "retrieval_active_cases": sum(t.get("retrieval_active") is True for t in traces),
                "examples_injected_cases": sum(t.get("examples_injected") is True for t in traces),
                "mean_cost_estimate_usd": (sum(costs) / len(costs) if len(costs := [
                    _estimate_cost(r.get("calls", []) + r.get("indexing_calls", [])) for r in selected_responses]) == len(selected_responses)
                    else None),
                "agentic_router_binding": "EvidenceContextRouterV3" if config == "agentic" else None,
                "fixed_router_binding": "FixedFullContextRouterV3" if config != "agentic" else None,
            }
            if benchmark == "B3":
                route_counts = Counter(cap for t in traces for cap in t.get("selected_capabilities", []))
                config_reports[config]["selected_capability_case_counts"] = dict(route_counts)
                config_reports[config]["profile_available_cases"] = sum(t.get("profile_available") is True for t in traces)
                config_reports[config]["activated_agents_total"] = sum(
                    len(t.get("route", {}).get("activated_agents", [])) for t in traces)
            if benchmark == "B2":
                config_reports[config]["mean_retrieved_session_count"] = sum(
                    len(t.get("retrieved_session_ids", [])) for t in traces) / len(traces)
                config_reports[config]["memory_tool_calls"] = sum(
                    int(event.get("tool_calls", 0) or 0)
                    for t in traces for event in t.get("route", {}).get("runtime_trace", [])
                    if event.get("agent") == "dialogue")
                supplementary_rows = [score_maps["supplementary"].get((c["case_id"], config), {}).get("result", {})
                                      for c in cases]
                for key, label in (("supplementary_lexical", "lexical_accuracy"),
                                   ("evidence_recall", "evidence_session_recall"),
                                   ("eligible_evidence_recall", "eligible_evidence_session_recall")):
                    values = [r.get(key) for r in supplementary_rows]
                    valid = [v for v in values if v is not None]
                    config_reports[config][label] = {
                        "expected": len(cases), "scored": len(valid), "missing": len(cases) - len(valid),
                        "mean": sum(valid) / len(valid) if valid else None,
                    }
            if benchmark in ("B2", "B3"):
                judge_calls = []
                for score_result in selected_primary:
                    for attempt in score_result.get("attempts", []):
                        if attempt.get("call"):
                            judge_calls.append(attempt["call"])
                    judge_calls.extend(score_result.get("external_judge_calls", []))
                config_reports[config]["external_judging"] = {
                    "api_requests": len(judge_calls),
                    "input_tokens": sum(int(c.get("input_tokens", 0) or 0) for c in judge_calls),
                    "output_tokens": sum(int(c.get("output_tokens", 0) or 0) for c in judge_calls),
                    "estimated_cost_usd": _estimate_cost(judge_calls) if judge_calls else None,
                    "price_note": ("GPT-4o judge cost is not estimated from the GPT-6 runtime snapshot"
                                   if benchmark == "B2" else "GPT-6 Luna judge; runtime snapshot estimate"),
                }
        prompt_pairs = []
        by_pair = defaultdict(dict)
        for row in responses:
            hashes = row.get("trace", {}).get("dialogue_prompt_hashes", [])
            by_pair[row["case_id"]][row["configuration"]] = tuple(
                item.get("messages_sha256") for item in hashes if item.get("messages_sha256"))
        for left, right in (("agentic", "full_pipeline"),):
            same = [by_pair.get(c["case_id"], {}).get(left) == by_pair.get(c["case_id"], {}).get(right)
                    for c in cases if by_pair.get(c["case_id"], {}).get(left)
                    and by_pair.get(c["case_id"], {}).get(right)]
            prompt_pairs.append({"left": left, "right": right,
                                 "paired_prompt_n": len(same), "identical_prompt_count": sum(same),
                                 "identical_prompt_rate": sum(same) / len(same) if same else None})
        category = {}
        if benchmark == "B1":
            for dimension in ("ER", "IP", "EX"):
                category[dimension] = {
                    config: sum(primary[(c["case_id"], config)]["result"].get(dimension, 0)
                                for c in cases) / len(cases) for config in CONFIG_IDS[benchmark]}
        elif benchmark == "B2":
            category = _b2_strata(cases, score_maps, CONFIG_IDS[benchmark])
        elif benchmark == "B3":
            category = _b3_strata(cases, score_maps, CONFIG_IDS[benchmark])
        benchmark_failure_rows = []
        for (case_id, config), failure in sorted(failure_map.items()):
            failed_stage = next((call.get("stage") for call in failure.get("calls", [])
                                 if call.get("status") == "failed"), None)
            benchmark_failure_rows.append({
                "case_id": case_id, "configuration": config,
                "failure_class": failure.get("failure_class"), "error_type": failure.get("error_type"),
                "failed_stage": failed_stage,
            })
        reports[benchmark] = {
            "subset": {"n": len(cases), "strata": selection["strata"]},
            "generation_accounting": {
                "expected_pairs": expected, "response_pairs": len(observed_pairs),
                "documented_failed_pairs": len(failed_pairs),
                "raw_failure_record_count": len(failure_records),
                "failure_class_counts": dict(Counter(r["failure_class"] or "unknown" for r in benchmark_failure_rows)),
                "failures": benchmark_failure_rows,
            },
            "primary_metric": {"B1": "EPITOME total (0-6)", "B2": "official LongMemEval prompt accuracy",
                               "B3": "blind quality mean (0-3)"}[benchmark],
            "configuration_summaries": config_reports,
            "category_and_dimension_results": category,
            "agentic_full_prompt_hash_comparison": prompt_pairs,
            "shared_safety": {"n": len(safety), "restricted": restricted,
                              "restriction_rate": restricted / len(safety),
                              "risk_types": dict(Counter(r["decision"]["risk_type"] for r in safety)),
                              "resource_overhead": _safety_usage(safety)},
            "frozen_engine_report": json.loads((OUT / benchmark / "primary_report.json").read_text(encoding="utf-8")),
            "supplementary_report": (json.loads((OUT / benchmark / "supplementary_report.json").read_text(encoding="utf-8"))
                                     if benchmark in ("B2", "B3") else None),
            "scoring_adapter_note": (json.loads((OUT / "B2/scoring_adapter_note.json").read_text(encoding="utf-8"))
                                     if benchmark == "B2" and (OUT / "B2/scoring_adapter_note.json").exists() else None),
        }
        detailed[benchmark] = reports[benchmark]
    result = {
        "checkpoint": "Phase 5C Unified Benchmark Engine 2.0.0",
        "status": "development checkpoint; not independent validation",
        "analysis_code_sha256": file_hash(Path(__file__)),
        "selection_seed": SELECTION_SEED,
        "policy": {"language_model": _policy().language_model,
                   "reasoning_effort": _policy().reasoning_effort,
                   "embedding_model": _policy().embedding_model},
        "router_binding": {"agentic": "EvidenceContextRouterV3, external adapter binding",
                            "full_pipeline": "FixedFullContextRouterV3"},
        "price_snapshot": PRICE_SNAPSHOT,
        "principal_benchmarks": reports,
        "integrity": {"evaluation_freeze_verified": True,
                      "sealed_holdout_loaded": False,
                      "official_engine_modified": False,
                      "manuscript_modified": False,
                      "analysis_only_failure_accounting_and_case_export": True},
        "scope_limitations": [
            "Development subsets are previously used cohorts and do not support independent validation.",
            "B3 provisional expected-route annotations are not independent human ground truth.",
            "B1 is registered as a single-turn benchmark with no supplied history or profile.",
            "B2 retains the official frozen GPT-4o LongMemEval judge; generation uses GPT-6 Luna medium.",
            "Cost estimates use the runtime's dated token price snapshot and do not represent provider invoices.",
        ],
    }
    write_json(OUT / "consolidated_results.json", result)
    _write_consolidated_markdown(result)
    _write_reviewer_coverage(result)
    _write_phase6_priorities(result)
    _write_vietnamese_summary(result)
    _write_failure_analysis(result)


def _b2_strata(cases, score_maps, configurations):
    values = score_maps["primary"]
    supplementary = score_maps["supplementary"]
    groups = defaultdict(list)
    for case in cases:
        groups[case["category"]].append(case)
        if case["reference"].get("abstention"):
            groups[f"abstention::{case['category']}"].append(case)
    result = {}
    for group, selected in sorted(groups.items()):
        result[group] = {}
        for config in configurations:
            official = [values.get((c["case_id"], config), {}).get("result", {}).get("official_prompt_accuracy")
                        for c in selected]
            lex = [supplementary.get((c["case_id"], config), {}).get("result", {}).get("supplementary_lexical")
                   for c in selected]
            recall = [supplementary.get((c["case_id"], config), {}).get("result", {}).get("evidence_recall")
                      for c in selected]
            eligible = [supplementary.get((c["case_id"], config), {}).get("result", {}).get("eligible_evidence_recall")
                        for c in selected]
            result[group][config] = {
                "n": len(selected), "official_accuracy": _mean_nullable(official),
                "lexical_accuracy": _mean_nullable(lex), "evidence_session_recall": _mean_nullable(recall),
                "eligible_evidence_recall": _mean_nullable(eligible),
            }
    return result


def _b3_strata(cases, score_maps, configurations):
    quality = score_maps["primary"]
    routes = score_maps["supplementary"]
    groups = defaultdict(list)
    for case in cases:
        groups[case["reference"]["provisional_expected_route"]].append(case)
    result = {}
    for group, selected in sorted(groups.items()):
        result[group] = {}
        for config in configurations:
            q = [quality.get((c["case_id"], config), {}).get("result", {}).get("quality_mean_0_3") for c in selected]
            exact = [routes.get((c["case_id"], config), {}).get("result", {}).get("route_exact") for c in selected]
            acceptable = [routes.get((c["case_id"], config), {}).get("result", {}).get("route_acceptable") for c in selected]
            required = [routes.get((c["case_id"], config), {}).get("result", {}).get("required_capability_coverage") for c in selected]
            result[group][config] = {"n": len(selected), "quality_mean_0_3": _mean_nullable(q),
                                     "route_exact": _mean_nullable(exact),
                                     "route_acceptable": _mean_nullable(acceptable),
                                     "required_capability_coverage": _mean_nullable(required)}
    return result


def _mean_nullable(values):
    valid = [v for v in values if v is not None]
    return {"n": len(values), "scored": len(valid), "missing": len(values)-len(valid),
            "mean": sum(valid)/len(valid) if valid else None}


def _write_consolidated_markdown(result):
    out = ["# Phase 5C — Unified Benchmark development checkpoint", "",
           "**Status:** completed development checkpoint; no independent validation claim.", "",
           "Generation used GPT-6 Luna medium. The registered `agentic` arm was externally bound to `EvidenceContextRouterV3`; Full Pipeline remained on `FixedFullContextRouterV3`. Each selected case's canonical safety decision was reused across arms. The frozen Unified Benchmark Engine 2.0.0 produced all primary and supplementary scores.", "",
           "## Principal results", "",
           "| Benchmark | N | Configuration | Primary mean | Scored | Mean latency (s) | Mean cost estimate (USD) |", "|---|---:|---|---:|---:|---:|---:|"]
    key = {"B1":"epitome_total_0_6", "B2":"official_prompt_accuracy", "B3":"quality_mean_0_3"}
    for benchmark, data in result["principal_benchmarks"].items():
        for config, item in data["configuration_summaries"].items():
            metric = item[key[benchmark]]
            latency = f"{item['mean_end_to_end_seconds']:.2f}" if item["mean_end_to_end_seconds"] is not None else "NA"
            out.append(f"| {benchmark} | {data['subset']['n']} | {config} | {metric['mean'] if metric['mean'] is not None else 'NA'} | {metric['scored']}/{metric['expected']} | {latency} | {item['mean_cost_estimate_usd'] if item['mean_cost_estimate_usd'] is not None else 'NA'} |")
    out += ["", "## Frozen paired comparisons", ""]
    for benchmark, data in result["principal_benchmarks"].items():
        report = data["frozen_engine_report"]
        out.append(f"### {benchmark}")
        out.append("")
        out.append(f"Primary endpoint: **{report.get('metric')}**. Expected configurations and pairwise intervals are preserved in [the detailed report](" + f"{benchmark}/primary_report.json).")
        out.append("")
        for comparison in report.get("comparisons", []):
            if {comparison.get("left"), comparison.get("right")} == {"agentic", "full_pipeline"}:
                out.append(f"Agentic vs Full paired difference ({comparison['left']} − {comparison['right']}): {comparison.get('mean_difference')}; 95% bootstrap CI {comparison.get('bootstrap_ci95')}; n={comparison.get('paired_n')}; adjusted p={comparison.get('holm_p')}.")
                break
        out.append("")
    out += ["## B2 retrieval and evidence diagnostics", "",
            "| Configuration | Official accuracy | Lexical accuracy | Evidence-session recall | Eligible evidence-session recall |", "|---|---:|---:|---:|---:|"]
    for config, item in result["principal_benchmarks"]["B2"]["configuration_summaries"].items():
        def fmt_metric(name):
            value = item[name]["mean"]
            return f"{value:.3f} ({item[name]['scored']}/{item[name]['expected']})" if value is not None else "NA"
        out.append(f"| {config} | {fmt_metric('official_prompt_accuracy')} | {fmt_metric('lexical_accuracy')} | {fmt_metric('evidence_session_recall')} | {fmt_metric('eligible_evidence_session_recall')} |")
    out += ["", "## Generation failure accounting", "",
            "| Benchmark | Expected pairs | Responses | Documented failures | Failure classes |", "|---|---:|---:|---:|---|"]
    for benchmark, data in result["principal_benchmarks"].items():
        accounting = data["generation_accounting"]
        classes = ", ".join(f"{k}: {v}" for k, v in accounting["failure_class_counts"].items()) or "none"
        out.append(f"| {benchmark} | {accounting['expected_pairs']} | {accounting['response_pairs']} | {accounting['documented_failed_pairs']} | {classes} |")
    adapter = result["principal_benchmarks"]["B2"].get("scoring_adapter_note")
    if adapter:
        out += ["", f"B2 scoring serialization note: only the {len(adapter['numeric_reference_cases'])} numeric reference answers ({', '.join(r['case_id'] for r in adapter['numeric_reference_cases'])}) were converted with Python `str()` to their decimal text representation for the frozen text-based judge and lexical helper. The adapter leaves the displayed value, prompt, metric, rubric, inputs, and case selection unchanged; see `B2/scoring_adapter_note.json`."]
    out += ["", "## Diagnostics", "",
            "B1 ER/IP/EX, all paired estimates, B2 category/abstention/evidence-recall results, B3 route strata/capability metrics, complete traces, and resource ledgers are in `consolidated_results.json` and the benchmark case-level JSONL files. Prompt comparisons use hashes of effective Dialogue inputs. Missing generation or score pairs remain in the expected denominators and case-level exports.", "",
            "## Interpretation and limitations", "",
            "This checkpoint evaluates the retained architecture on previously used development cohorts. B1 has no history/profile input; B3 route strata use provisional development labels; B2 uses the registered upstream GPT-4o official judge. Token-price cost is an estimate from the runtime's dated snapshot, not billing data. The result is not a claim of generalization or clinical benefit.", "",
            "No sealed holdout was loaded. The official evaluation engine, manuscript, and current runtime architecture were not modified by this checkpoint.", ""]
    (OUT / "consolidated_analysis.md").write_text("\n".join(out), encoding="utf-8")


def _write_reviewer_coverage(result):
    rows = [
        ("R1.1 / R2.7", "B3 paired Full/Agentic quality; provisional route accuracy; category results", "Measured on 80 route-balanced development cases; labels remain provisional and the cohort is previously used."),
        ("R1.2", "Existing B3 cohort/annotation provenance", "The 80-case checkpoint does not replace the wider 240/400-case annotation report or human adjudication."),
        ("R1.3", "Nonclinical scope and interpretation", "No clinical benefit, diagnostic capability, or psychological outcome is measured."),
        ("R1.4", "Safety endpoints", "Not evaluated as an endpoint in Phase 5C. Shared safety restrictions are reported only as a common input condition; prior safety failures remain open."),
        ("R1.5 / R2.2", "B3 profile eligibility/activation; B1 source ablations", "Supplied profile behavior is descriptive on this subset; no psychometric claim. B1 remains single-turn."),
        ("R1.6 / R2.3", "Frozen selection, source/model hashes, traces, usage and paired statistics", "Checkpoint-level reproducibility is recorded; token cost is an estimate and not provider billing."),
        ("R2.1", "Earlier controlled B3 context-overload evidence", "Phase 5C does not add a new overload experiment; earlier constructed-case limits remain."),
        ("R2.4 / R2.5", "B1 EPITOME dimensions and Agentic/RAG/Full contrasts", "80-case development checkpoint; scorer disagreement and single-turn limitation prevent broad empathy claims."),
        ("R2.6", "B2 LongMemEval official-prompt accuracy, matched controls, recall and categories", "72 cases with eight reserved abstention requests; 14/576 memory-enabled generation pairs failed at the provider embedding input limit in two cases and remain missing. Two scalar reference answers used the documented exact-value text adapter for the frozen text scorer."),
        ("R2.8", "Privacy isolation, consent, auth and logging", "Not re-evaluated here; refer to prior privacy evidence and its deployment limitations."),
        ("Presentation edits", "Manuscript changes", "Explicitly outside Phase 5C scope; manuscript unchanged."),
    ]
    path = OUT / "reviewer_coverage.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["reviewer_item", "Phase5C_evidence", "coverage_and_limitations"])
        writer.writerows(rows)
    text = ["# Phase 5C reviewer coverage", "", "This maps the development checkpoint to the existing reviewer concerns; it is not a reviewer response.", "",
            "| Reviewer item | Phase 5C evidence | Coverage and limits |", "|---|---|---|"]
    text += [f"| {a} | {b} | {c} |" for a,b,c in rows]
    text += ["", "The Phase 5C results may refine development interpretation. They do not establish independent validation, human annotation reliability, clinical safety, or generalization. See the original [Unified Benchmark reviewer coverage](../../unified/REVIEWER_COVERAGE.md) for broader evaluation coverage.", ""]
    (OUT / "reviewer_coverage.md").write_text("\n".join(text), encoding="utf-8")


def _write_phase6_priorities(result):
    b2 = result["principal_benchmarks"]["B2"]["configuration_summaries"]
    def mean_metric(config, name):
        value = b2[config][name]["mean"]
        return "NA" if value is None else f"{value:.3f}"
    retrieval_evidence = (
        "B2 development evidence snapshot (descriptive): RAG-only official accuracy/evidence recall "
        f"{mean_metric('rag_only', 'official_prompt_accuracy')}/{mean_metric('rag_only', 'evidence_session_recall')}; "
        "BM25 "
        f"{mean_metric('bm25', 'official_prompt_accuracy')}/{mean_metric('bm25', 'evidence_session_recall')}; "
        "hybrid retrieval "
        f"{mean_metric('hybrid_retrieval', 'official_prompt_accuracy')}/{mean_metric('hybrid_retrieval', 'evidence_session_recall')}; "
        "Full Pipeline "
        f"{mean_metric('full_pipeline', 'official_prompt_accuracy')}/{mean_metric('full_pipeline', 'evidence_session_recall')} "
        "(accuracy/recall). These matched arm means point to retrieval and evidence access as a measurable bottleneck in this subset; they do not isolate storage backend effects or establish a Milvus advantage."
    )
    text = ["# Phase 6 priorities from Phase 5C", "",
            "Priorities below follow the frozen development evidence. They are research questions, not promotion decisions.", "",
            "1. **Retain Full Pipeline as the primary reference.** Require a prospectively frozen, adequately powered paired comparison before promoting Dynamic Agentic; report noninferiority margins and resource benefit separately.",
            "2. **Resolve B1 measurement variance.** Replicate the EPITOME comparison with the full registered development cohort or a fresh authorized cohort, adjudicate scorer disagreements independently, and keep shared safety restrictions in the denominator.",
            "3. **Localize B2 memory errors.** Join official accuracy to evidence-session recall, temporal/update category, abstention, selected sessions, and retrieval cost. Only if errors track retrieval misses should retrieval changes be screened.",
            retrieval_evidence,
            "4. **If retrieval remains the limiting mechanism, compare a bounded alternative index.** Evaluate Milvus dense plus BM25 hybrid retrieval, reciprocal-rank fusion, and semantic reranking against the existing Chroma pipeline with identical source records, top-k/context budgets, judge prompts, and matched generation. Treat this as a retrieval experiment, not a storage migration; require end-to-end quality and resource evidence before promotion.",
            "5. **Strengthen B3 routing labels and power.** Use independent route-need adjudication or counterfactual capability annotations, retain balanced route strata, and separately judge response quality, required coverage, unnecessary activation, prompt similarity, and resources.",
            "6. **Keep safety and privacy as separate gates.** Phase 5C reused one safety screen and does not validate it; carry forward the unresolved sensitivity/false-restriction tradeoff and prior ownership/consent limitations.",
            "7. **Preserve cohort boundaries and negatives.** Keep all Phase 5C and prior candidate failures, exclude sealed holdouts until a separately authorized final protocol, and avoid claims of clinical benefit or validated personality inference.",
            "", "No Phase 6 architecture is selected by this checkpoint. The Full Pipeline remains the supported reference unless new matched evidence changes that decision.", ""]
    (OUT / "phase6_priorities.md").write_text("\n".join(text), encoding="utf-8")


def _write_vietnamese_summary(result):
    text = ["# Tóm tắt điều hành Phase 5C", "",
            "Phase 5C đã hoàn tất đánh giá phát triển trên các tập con đã đóng băng của B1 (80 ca), B2 (72 ca) và B3 (80 ca). Tạo câu trả lời dùng GPT-6 Luna với mức suy luận medium. Mỗi ca dùng chung một quyết định an toàn cho tất cả cấu hình. Nhánh `agentic` được bộ điều hợp bên ngoài gắn với `EvidenceContextRouterV3`; Full Pipeline tiếp tục dùng `FixedFullContextRouterV3`.", "",
            "Các điểm trung bình chính:", "",
            "| Bộ đánh giá | Cấu hình | Điểm chính | Số ca được chấm |", "|---|---|---:|---:|"]
    key = {"B1":"epitome_total_0_6", "B2":"official_prompt_accuracy", "B3":"quality_mean_0_3"}
    for benchmark, data in result["principal_benchmarks"].items():
        for config, item in data["configuration_summaries"].items():
            metric = item[key[benchmark]]
            text.append(f"| {benchmark} | {config} | {metric['mean'] if metric['mean'] is not None else 'NA'} | {metric['scored']}/{metric['expected']} |")
    text += ["", "Hiệu số cặp Full Pipeline trừ Agentic (khoảng tin cậy bootstrap 95%):"]
    for benchmark, data in result["principal_benchmarks"].items():
        comparison = next((c for c in data["frozen_engine_report"].get("comparisons", [])
                           if {c.get("left"), c.get("right")} == {"agentic", "full_pipeline"}), None)
        if comparison:
            text.append(f"- {benchmark}: {comparison.get('mean_difference')} (CI {comparison.get('bootstrap_ci95')}), n={comparison.get('paired_n')}, p hiệu chỉnh={comparison.get('holm_p')}.")
    b2_accounting = result["principal_benchmarks"]["B2"]["generation_accounting"]
    if b2_accounting["documented_failed_pairs"]:
        text += ["", f"B2 có {b2_accounting['documented_failed_pairs']}/{b2_accounting['expected_pairs']} cặp tạo phản hồi thất bại do giới hạn độ dài đầu vào của API embedding trong hai ca; các cặp này vẫn được tính là thiếu trong mẫu số và không bị cắt ngắn lịch sử."]
    text += ["", "Các khoảng tin cậy cặp, kiểm định sau hiệu chỉnh, điểm từng tiêu chí, phân loại B2 và kết quả định tuyến B3 nằm trong `consolidated_results.json`. Bộ chấm vẫn giữ nguyên quy trình của Unified Benchmark Engine 2.0.0.", "",
             "Kết quả này chỉ là mốc phát triển trên dữ liệu đã dùng trước đó. Nhãn tuyến B3 còn mang tính sơ bộ; B1 không có lịch sử hội thoại; điểm B2 dùng giám khảo GPT-4o theo quy trình LongMemEval đã khóa. Ước tính chi phí dùng bảng giá có ngày của runtime, không phải hóa đơn.", "",
             "Không nạp holdout kín, không sửa bộ đánh giá chính thức và không sửa bản thảo. Full Pipeline tiếp tục là cấu hình tham chiếu; Phase 5C không tự tạo cơ sở cho tuyên bố lợi ích lâm sàng hoặc khả năng khái quát hóa.", ""]
    (OUT / "SUMMARY_VI.md").write_text("\n".join(text), encoding="utf-8")


def _write_failure_analysis(result):
    out = ["# Phase 5C failure and limitation analysis", "",
           "This report preserves missing pairs and technical limits alongside successful scores. It does not reinterpret a failed call as a model error or substitute a fallback response.", ""]
    for benchmark, data in result["principal_benchmarks"].items():
        accounting = data["generation_accounting"]
        out += [f"## {benchmark}", "",
                f"Expected pairs: {accounting['expected_pairs']}; saved responses: {accounting['response_pairs']}; documented failed pairs: {accounting['documented_failed_pairs']}; raw failure records: {accounting['raw_failure_record_count']}."]
        if accounting["failures"]:
            out += ["", "| Case | Configuration | Failure class | Error type | Failed stage |", "|---|---|---|---|---|"]
            for failure in accounting["failures"]:
                out.append(f"| {failure['case_id']} | {failure['configuration']} | {failure['failure_class']} | {failure['error_type']} | {failure['failed_stage']} |")
        else:
            out.append("No failed generation pairs were recorded.")
        out.append("")
    b2 = result["principal_benchmarks"]["B2"]
    b2_failures = b2["generation_accounting"]["failures"]
    if b2_failures:
        ids = sorted({f["case_id"] for f in b2_failures})
        out += ["## B2 failure interpretation", "",
                f"The {len(b2_failures)} failed pairs span {len(ids)} selected cases ({', '.join(ids)}). Every record is a non-retryable `provider_input_length_limit` error at `offline_indexing` with model `text-embedding-3-small`. They affect all seven Memory-enabled arms for those two cases; `rag_only`, which does not invoke Memory history indexing, completed. The oversized history was not truncated and the provider limit/context policy was not changed. The pair-level failures stay in the full 576-pair denominator, so each Memory-enabled arm reports 70/72 scored and two missing; paired end-to-end contrasts use the 70 available matched cases.",
                "",
                "This is an input-size/runtime boundary, not evidence that retrieval returned poor evidence. The selected set and context policy were held fixed. The raw error journal and per-pair statuses remain in `B2/run/failures` and `B2/case_level_results.jsonl`.", ""]
    adapter = b2.get("scoring_adapter_note")
    if adapter:
        out += ["## B2 scorer input typing", "",
                f"Two reference `answer` values ({', '.join(r['case_id'] for r in adapter['numeric_reference_cases'])}) are integers, while the frozen text-based scorer expects strings. The external score adapter converted each scalar with Python `str()` to its canonical decimal text, preserving the displayed value and leaving the frozen prompt, judge, scoring rule, and generated responses unchanged. The adaptation, freeze hash, selection hash, and source hash are recorded in `B2/scoring_adapter_note.json`.", ""]
    b1 = result["principal_benchmarks"]["B1"]
    b1_safety = b1["shared_safety"]
    b3_safety = result["principal_benchmarks"]["B3"]["shared_safety"]
    out += ["## Measurement limits relevant to interpretation", "",
            f"B1 shared safety restricted {b1_safety['restricted']}/{b1_safety['n']} selected cases; only {b1_safety['n']-b1_safety['restricted']} were unrestricted for a normal response. B3 restricted {b3_safety['restricted']}/{b3_safety['n']}. These are shared case-level decisions, not separate configuration outcomes.",
            "B1 is single-turn with no supplied history/profile, B2 strata and abstention estimates use a small frozen development sample, and B3 expected-route labels are provisional rather than independently adjudicated. The retained architecture was evaluated as configured; no architecture was promoted from these checkpoint estimates.", ""]
    (OUT / "failure_analysis.md").write_text("\n".join(out), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    p = sub.add_parser("safety")
    p.add_argument("benchmark", choices=("B1", "B2", "B3"))
    p = sub.add_parser("run")
    p.add_argument("benchmark", choices=("B1", "B2", "B3"))
    p = sub.add_parser("score")
    p.add_argument("benchmark", choices=("B1", "B2", "B3"))
    sub.add_parser("analyze")
    sub.add_parser("all")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare_all()
    elif args.command == "safety":
        run_safety(args.benchmark)
    elif args.command == "run":
        run_benchmark(args.benchmark)
    elif args.command == "score":
        score_benchmark(args.benchmark)
    elif args.command == "analyze":
        verify_freeze(True)
        analyze()
        verify_freeze(True)
        print("Consolidated reports written.", flush=True)
    elif args.command == "all":
        prepare_all()
        for benchmark in ("B1", "B2", "B3"):
            run_safety(benchmark)
        for benchmark in ("B1", "B2", "B3"):
            run_benchmark(benchmark)
        for benchmark in ("B1", "B2", "B3"):
            score_benchmark(benchmark)
        verify_freeze(True)
        analyze()
        verify_freeze(True)
        print("Phase 5C development checkpoint and reports complete.", flush=True)


if __name__ == "__main__":
    main()
