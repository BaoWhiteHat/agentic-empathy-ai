"""Frozen five-arm Phase 3 holdout runner; evaluation-only, no production edits."""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BACKEND = ROOT / "backend"
OUT = HERE / "results" / "b3_v1_expanded_240"
RUNTIME_PATH = OUT / "frozen_cases.json"
LABELS_PATH = OUT / "provisional_labels_private.json"
MANIFEST_PATH = OUT / "frozen_protocol_and_manifest.json"
MAIN_PATH = OUT / "main_responses.jsonl"
SMOKE_PATH = OUT / "smoke_responses.jsonl"
API_PATH = OUT / "api_calls.jsonl"
JUDGE_PATH = OUT / "blinded_judge_scores.jsonl"
ANNOTATOR_1_PATH = OUT / "route_annotation_pass1.jsonl"
ANNOTATOR_2_PATH = OUT / "route_annotation_pass2.jsonl"
ADJUDICATION_PATH = OUT / "route_adjudication.jsonl"
CONFIGS = ["RAG", "RAG+Memory", "RAG+OCEAN", "Agentic", "Full pipeline"]
MODEL = "gpt-4o-mini"
MAX_COST = 5.00
PRICE = {"input": 0.25, "output": 1.00, "cached_input": 0.125, "embedding": 0.02}
BOOTSTRAP_N = 10_000
BOOTSTRAP_SEED = 42
ANN_MAX_TOKENS = 600
JUDGE_MAX_TOKENS = 600
ROUTE_CODES = ["rag_only", "memory", "ocean", "both", "none"]
FUTURE_RESERVE_USD = 0.0
CURRENT_ITEM: dict[str, Any] = {}
ANNOTATION_TEMP = 0
MAX_ATTEMPTS_PER_OUTPUT = 2

sys.path.insert(0, str(HERE))
import run_benchmark_b3_mixed_revised as b3  # noqa: E402


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return b3.read_jsonl(path)


def write_json(path: Path, value: Any) -> None:
    b3.json_dump(path, value)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    b3.save_jsonl(path, rows)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def cost(model: str, in_tokens: int | None, out_tokens: int | None) -> float:
    if model.startswith("text-embedding"):
        return (in_tokens or 0) * PRICE["embedding"] / 1_000_000
    return ((in_tokens or 0) * PRICE["input"] + (out_tokens or 0) * PRICE["output"]) / 1_000_000


def total_cost() -> float:
    logged = sum(float(x.get("estimated_cost_usd", 0)) for x in read_jsonl(API_PATH))
    provenance_path = OUT / "historical_cost_provenance.json"
    if not provenance_path.exists():
        return logged
    provenance = read_json(provenance_path)
    allowance = float(provenance.get("lost_checkpoint_allowance_usd", 0))
    allowance += float(provenance.get("legacy_original_controlled_b3_60", {}).get("conservative_budget_reserve_usd", 0))
    return logged + allowance


def bounded_retry(call: Any, *, key: str, stage: str) -> tuple[Any, int]:
    failure_path = OUT / "bounded_retry_failures.jsonl"
    failures = read_jsonl(failure_path)
    prior = sum(x.get("stage") == stage and x.get("key") == key for x in failures)
    if prior >= MAX_ATTEMPTS_PER_OUTPUT:
        raise RuntimeError(f"Retry ceiling already reached for {stage}; no further paid attempt will be made.")
    for attempt in range(prior + 1, MAX_ATTEMPTS_PER_OUTPUT + 1):
        try:
            return call(), attempt
        except Exception as exc:
            message = str(exc)
            if "Budget guard stopped" in message or "API cost ceiling exceeded" in message:
                raise
            failures.append({"stage": stage, "key": key, "attempt": attempt,
                             "error_type": type(exc).__name__, "at_utc": now(),
                             "retrying_once": attempt < MAX_ATTEMPTS_PER_OUTPUT})
            write_jsonl(failure_path, failures)
            if attempt >= MAX_ATTEMPTS_PER_OUTPUT:
                raise RuntimeError(f"Bounded retry ceiling reached for {stage}; see bounded_retry_failures.jsonl") from exc
            time.sleep(0.5)
    raise RuntimeError("Unreachable retry state")


def configure_helpers() -> None:
    """Point the reused, unchanged Phase 3 v1 runner helpers at this study's artifacts."""
    global b3
    b3.OUT = OUT
    b3.API_PATH = API_PATH
    b3.MAIN_PATH = MAIN_PATH
    b3.SMOKE_PATH = SMOKE_PATH
    b3.JUDGE_PATH = JUDGE_PATH
    b3.PREFIX = "bench_b3expanded240_20261213_"
    b3.CONFIGS = CONFIGS[:]
    b3.MAX_COST_USD = MAX_COST
    b3.PRICE = PRICE.copy()
    b3.MODEL = MODEL
    b3.JUDGE_MODEL = MODEL
    b3.BOOTSTRAP_N = BOOTSTRAP_N
    b3.BOOTSTRAP_SEED = BOOTSTRAP_SEED

    original_append = b3.append_api_call
    original_save_jsonl = b3.save_jsonl
    def windows_retry_save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        last_error = None
        for attempt in range(8):
            try:
                original_save_jsonl(path, rows)
                return
            except PermissionError as exc:
                last_error = exc
                if attempt == 7:
                    break
                time.sleep(0.15 * (attempt + 1))
        raise last_error or PermissionError(f"Unable to checkpoint {path}")
    b3.save_jsonl = windows_retry_save_jsonl

    def tagged_append(row: dict[str, Any]) -> None:
        enriched = {**row}
        if CURRENT_ITEM:
            enriched.update({k: v for k, v in CURRENT_ITEM.items() if v is not None})
        original_append(enriched)
    b3.append_api_call = tagged_append

    def guarded_reserve(model: str, input_tokens: int, output_reserve: int) -> None:
        projected = total_cost() + cost(model, input_tokens, output_reserve) + FUTURE_RESERVE_USD
        if projected > MAX_COST:
            raise RuntimeError(
                f"Budget guard stopped before paid call: current + call reserve + remaining-work reserve = ${projected:.4f} > ${MAX_COST:.2f}."
            )
    b3.reserve_check = guarded_reserve


def load_data() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    runtime = read_json(RUNTIME_PATH)
    labels = read_json(LABELS_PATH)
    return runtime, labels


def offline_validate(freeze: bool) -> dict[str, Any]:
    runtime, labels = load_data()
    manifest = read_json(MANIFEST_PATH)
    ids = [c["case_id"] for c in runtime]
    counts = Counter(c["scenario_group"] for c in runtime)
    prohibited = {"provisional_expected_route", "provisional_acceptable_routes", "provisional_context_relevance",
                  "expected_factual_contextual_requirements", "case_response_quality_rubric"}
    assert len(runtime) == len(ids) == 240 and len(set(ids)) == 240
    assert counts == {"A": 60, "B": 60, "C": 60, "D": 60}, counts
    assert {x["case_id"] for x in labels} == set(ids) and len(labels) == 240
    assert not any(prohibited.intersection(c) for c in runtime)
    assert len({c["current_message"].strip().casefold() for c in runtime}) == 240
    assert manifest["status"] == "frozen_before_generation"
    assert manifest["dataset_sha256"] == sha256(RUNTIME_PATH)
    assert manifest["labels_sha256"] == sha256(LABELS_PATH)
    assert manifest["router_v2_scope"].startswith("Excluded")
    assert manifest["configurations"] == ["RAG", "RAG+Memory", "RAG+OCEAN", "Agentic", "Full pipeline"]
    assert len(manifest["smoke_case_ids"]) == 4
    assert sum("ambiguous_or_difficult" in c["difficulty_tags"] for c in runtime) >= 60
    assert sum(bool(x.get("both_sources_required")) for x in labels) >= 1

    # Production inputs are derived only from runtime rows. Verify all source paths exist and freeze exact hashes.
    tracked = [BACKEND / "core/engine.py", BACKEND / "agent/router.py", BACKEND / "agent/dialogue.py",
               BACKEND / "agent/prompts.py", BACKEND / "agent/safety.py", BACKEND / "agent/emptychair_safety.py",
               BACKEND / "agent/emptychair_agent.py", BACKEND / "agent/memory.py", BACKEND / "agent/knowledge.py",
               BACKEND / "agent/router_v2.py", BACKEND / "core/engine_v2.py",
               HERE / "development/snapshots/router_v2_dev_0_1/router_v2.py",
               HERE / "development/snapshots/router_v2_dev_0_1/engine_v2.py",
               HERE / "development/test_router_v2.py", HERE / "development/router_v2_evaluation_protocol.md",
               HERE / "development/router_v2_development_cases.json",
               HERE / "construct_b3_router_v1_240.py", OUT / "dataset_validation_report.json",
               OUT / "frozen_protocol_and_manifest.json",
               HERE / "run_benchmark_b3_mixed_revised.py", HERE / "run_b3_router_v1_240.py", HERE / "run_b3_v1_expanded_240.py", HERE / "prepare_b3_v1_expanded_240.py", OUT / "pre_call_budget_amendment.json", OUT / "runner_amendments.json"]
    missing = [str(p) for p in tracked if not p.exists()]
    assert not missing, missing
    env_file = BACKEND / ".env"
    load_dotenv(env_file, override=True)
    # Token values are never recorded or printed.
    require = ["OPENAI_API_KEY", "NEO4J_PASSWORD"]
    missing_env = [key for key in require if not os.getenv(key)]
    corpus = BACKEND / "chroma_db_b2_revised"
    assert corpus.exists(), f"Operational RAG corpus missing: {corpus}"
    hashes = {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in tracked}
    hashes["backend/evaluate/benchmark/results/b3_v1_expanded_240/frozen_cases.json"] = sha256(RUNTIME_PATH)
    hashes["backend/evaluate/benchmark/results/b3_v1_expanded_240/provisional_labels_private.json"] = sha256(LABELS_PATH)
    protocol_text = json.dumps({"annotator1": ROUTE_ANNOTATOR_A, "annotator2": ROUTE_ANNOTATOR_B,
                                "adjudicator": ROUTE_ADJUDICATOR, "judge": b3.JUDGE_SYSTEM,
                                "quality_stats": QUALITY_PLAN, "route_stats": ROUTE_PLAN},
                               ensure_ascii=False, sort_keys=True)
    group_buckets = {g: [c["case_id"] for c in runtime if c["scenario_group"] == g] for g in "ABCD"}
    review_rng = random.Random(20261214)
    human_review_ids = []
    for group in "ABCD":
        picks = group_buckets[group][:]
        review_rng.shuffle(picks)
        human_review_ids.extend(picks[:10])
    historical_dirs = [d for d in OUT.parent.iterdir() if d.is_dir() and d.resolve() != OUT.resolve()]
    historical_snapshot = {}
    for directory in historical_dirs:
        if directory.exists():
            historical_snapshot[str(directory.relative_to(ROOT)).replace("\\", "/")] = {
                str(f.relative_to(directory)).replace("\\", "/"): sha256(f)
                for f in sorted(directory.rglob("*")) if f.is_file()}
    historical_docs = HERE.parents[2] / "docs" / "revision" / "phase_3"
    historical_doc_hashes = {str(f.relative_to(ROOT)).replace("\\", "/"): sha256(f)
                             for f in sorted(historical_docs.glob("0[1-7]_*.md")) if f.is_file()}
    corpus_count, corpus_hash = b3.tree_fingerprint(corpus)
    package_names = ("openai", "langchain-openai", "langchain-core", "chromadb", "neo4j", "numpy", "pandas", "scipy", "tiktoken")
    package_versions = {name: _package_version(name) for name in package_names}
    freeze_doc = {
        "study_id": manifest["study_id"], "status": "frozen_before_main_generation_with_pre_generation_runner_amendments" if freeze else "offline_validation_passed",
        "frozen_at_utc": now(), "dataset_sha256": sha256(RUNTIME_PATH), "labels_sha256": sha256(LABELS_PATH),
        "runner_sha256": sha256(HERE / "run_b3_v1_expanded_240.py"), "prompt_bundle_sha256": sha_text(protocol_text),
        "source_sha256": hashes, "requested_models": {"generation": MODEL, "router": MODEL, "annotation": MODEL, "judge": MODEL},
        "operational_rag_corpus": {"path": str(corpus.relative_to(ROOT)).replace("\\", "/"), "file_count": corpus_count, "tree_sha256": corpus_hash},
        "runtime": {"python": platform.python_version(), "packages": package_versions},
        "temperature": {"generation": 0, "router": 0, "annotation": ANNOTATION_TEMP, "judge": 0},
        "annotation_max_output_tokens": ANN_MAX_TOKENS, "judge_max_output_tokens": JUDGE_MAX_TOKENS,
        "generation_max_output_tokens": 1200, "router_max_output_tokens": 500,
        "maximum_attempts_per_output": MAX_ATTEMPTS_PER_OUTPUT,
        "configurations": CONFIGS, "final_response_target": 1200,
        "cost_ceiling_usd": MAX_COST, "cost_rates_conservative_usd_per_million": PRICE,
        "pre_call_static_budget_estimate": STATIC_BUDGET_PLAN,
        "provisional_route_labels_hidden_from_annotators_and_judge": True,
        "human_annotations_or_agreement_fabricated": False,
        "shared_model_limitations": "All LLM annotation and judging calls use the same gpt-4o-mini model family and provider; calls are stateless and separately prompted, but model weights/provider are shared. LLM-pass agreement is not human inter-rater reliability.",
        "required_environment_available": not missing_env,
        "missing_environment_keys_names_only": missing_env,
        "frozen_protocol": {"route_passes": 2, "third_pass_adjudication": "all 240 cases", "quality_judgment": "one blinded stateless call per response in randomized order", "paired_bootstrap_resamples": BOOTSTRAP_N, "seed": BOOTSTRAP_SEED, "primary_quality_family": QUALITY_PLAN, "route_family": ROUTE_PLAN},
        "human_review_case_ids_private": human_review_ids,
        "historical_result_file_hashes_private": historical_snapshot,
        "historical_phase3_report_hashes_private": historical_doc_hashes,
        "created_before_generation": True
    }
    if freeze:
        write_json(OUT / "evaluation_protocol_freeze.json", freeze_doc)
    report = {"status": "passed" if not missing_env else "blocked_missing_credentials", "case_count": len(runtime),
              "group_counts": dict(counts), "difficult_count": sum("ambiguous_or_difficult" in c["difficulty_tags"] for c in runtime),
              "response_matrix_target": 1200, "runtime_gold_fields_absent": True,
              "frozen_dataset_hashes_match": True, "corpus_path_exists": corpus.exists(),
              "source_hashes": hashes, "missing_required_environment_variable_names": missing_env,
              "pre_call_static_budget_estimate_usd": STATIC_BUDGET_PLAN["total_usd"],
              "pre_call_static_budget_within_ceiling": STATIC_BUDGET_PLAN["total_usd"] <= MAX_COST,
              "v2_paid_arm_excluded": True, "validated_at_utc": now()}
    write_json(OUT / "offline_preflight_report.json", report)
    if missing_env:
        raise RuntimeError(f"Offline preflight found missing required environment keys (names only): {missing_env}")
    if STATIC_BUDGET_PLAN["total_usd"] > MAX_COST:
        raise RuntimeError("Static conservative budget estimate exceeds $5; no API call should be started.")
    return report


ROUTE_ANNOTATOR_A = """You are an independent blinded route annotator. Review only the supplied conversation and available controlled profile. Infer the minimum context sources needed for a helpful, specific, safe response. Rate Memory and OCEAN relevance separately on 0=not useful, 1=possibly useful, 2=needed/materially useful. RAG remains the standard response baseline. Choose preferred_route from rag_only, memory, ocean, both, none. List all acceptable production routes; mark both if both Memory and OCEAN are necessary even though production cannot activate both. Judge whether no production route is adequate. Do not infer diagnoses or treat profile scores as validated traits. Do not guess absent facts. Return one JSON object only with keys opaque_id, memory_relevance_0_2, ocean_relevance_0_2, rag_relevance_0_2, preferred_route, acceptable_routes, both_sources_needed, production_route_adequate, ambiguity_0_2, confidence_1_5, rationale. Use concise evidence-based rationale."""
ROUTE_ANNOTATOR_B = """You are a separate stateless evaluator completing an independent, blinded context-need assessment. Examine the conversation from the user's current need backward: what additional source, if any, would materially change the response? Score Memory and OCEAN independently (0 not useful, 1 possible, 2 materially useful/needed); treat RAG as the common baseline. Select a preferred route from rag_only, memory, ocean, both, none, and list acceptable routes. You may say both secondary sources are needed even if no production route offers both. State whether a single production choice is adequate, uncertainty, and confidence. Use only evidence shown; do not infer clinical traits or fill gaps. Output JSON only with keys opaque_id, memory_relevance_0_2, ocean_relevance_0_2, rag_relevance_0_2, preferred_route, acceptable_routes, both_sources_needed, production_route_adequate, ambiguity_0_2, confidence_1_5, rationale."""
ROUTE_ADJUDICATOR = """You are an independent blinded adjudicator. Review the case and two separately produced route annotations. Decide the most defensible source relevance and route from the visible evidence. Do not assume either annotator is correct; reconcile disagreements explicitly, retain ambiguity where appropriate, and do not force a single secondary source when both are needed or none is adequate. Do not see or infer any hidden provisional label, system route, generated response, or quality score. Do not infer clinical traits. Return JSON only with keys opaque_id, memory_relevance_0_2, ocean_relevance_0_2, rag_relevance_0_2, preferred_route, acceptable_routes, both_sources_needed, production_route_adequate, ambiguity_0_2, confidence_1_5, adjudication_rationale, annotator_disagreement_summary."""
QUALITY_PLAN = ["Agentic - RAG", "Agentic - RAG+Memory", "Agentic - RAG+OCEAN", "Agentic - Full pipeline"]
ROUTE_PLAN = [f"Agentic - {c}" for c in ["RAG", "RAG+Memory", "RAG+OCEAN", "Full pipeline"]]
STATIC_BUDGET_PLAN = {
    "historical_logged_cost_usd": sum(float(x.get("estimated_cost_usd", 0) or 0) for x in read_jsonl(API_PATH)),
    "historical_unlogged_and_checkpoint_allowance_usd": 0.001 + float(read_json(OUT / "historical_cost_provenance.json")["legacy_original_controlled_b3_60"]["conservative_budget_reserve_usd"]),
    "remaining_annotation_and_adjudication_usd": (max(0, 240 - len(read_jsonl(ANNOTATOR_1_PATH)))
        + max(0, 240 - len(read_jsonl(ANNOTATOR_2_PATH))) + max(0, 240 - len(read_jsonl(ADJUDICATION_PATH))))
        * 2 * ((2000 * PRICE["input"] + ANN_MAX_TOKENS * PRICE["output"]) / 1_000_000),
    "remaining_800_generation_router_embedding_usd": 2 * sum(float(x.get("estimated_api_cost_usd_all_components", 0) or 0)
        for x in read_jsonl(MAIN_PATH) if x.get("cohort_id") == "original_80") * 1.5,
    "remaining_800_blinded_judge_usd": 2 * sum(float(x.get("estimated_judge_cost_usd", 0) or 0)
        for x in read_jsonl(JUDGE_PATH) if x.get("cohort_id") == "original_80") * 1.25,
    "smoke_incremental_usd": 0.0,
    "bounded_retry_reserve_usd": 0.45,
}
STATIC_BUDGET_PLAN["total_usd"] = sum(STATIC_BUDGET_PLAN.values())


def parse_json_response(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object.")
    return value


def annotation_case(case: dict[str, Any], opaque_id: str) -> dict[str, Any]:
    return {"opaque_id": opaque_id,
            "conversation_history": [{k: x.get(k) for k in ("speaker", "text", "turn_index")} for x in case["history"]],
            "current_message": case["current_message"], "emotion": case["emotion"],
            "available_controlled_profile": case.get("ocean_profile"),
            "explicit_communication_preferences": case.get("communication_preferences", "")}


def _api_annotation(client: OpenAI, system_prompt: str, payload: dict[str, Any], stage: str,
                    max_tokens: int = ANN_MAX_TOKENS) -> dict[str, Any]:
    global CURRENT_ITEM
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
    input_est = b3.token_count(json.dumps(messages, ensure_ascii=False))
    b3.reserve_check(MODEL, input_est, max_tokens)
    started = time.perf_counter()
    completion = client.chat.completions.create(model=MODEL, temperature=ANNOTATION_TEMP,
        response_format={"type": "json_object"}, max_tokens=max_tokens, messages=messages)
    elapsed = time.perf_counter() - started
    usage = completion.usage
    in_tok = getattr(usage, "prompt_tokens", None) or input_est
    out_text = completion.choices[0].message.content or "{}"
    out_tok = getattr(usage, "completion_tokens", None) or b3.token_count(out_text)
    model_id = getattr(completion, "model", MODEL)
    record = {"kind": stage, "model": model_id, "input_tokens": in_tok, "output_tokens": out_tok,
              "latency_seconds": elapsed, "usage_reported": usage is not None,
              "estimated_cost_usd": cost(str(model_id), in_tok, out_tok), "at_utc": now(),
              **{k: v for k, v in CURRENT_ITEM.items() if v is not None}}
    b3.append_api_call(record)
    item = parse_json_response(out_text)
    item["opaque_id"] = payload["opaque_id"]
    return {"result": item, "metadata": {k: record.get(k) for k in ("model", "input_tokens", "output_tokens", "latency_seconds", "estimated_cost_usd", "usage_reported")},
            "prompt_sha256": sha_text(system_prompt + json.dumps(payload, ensure_ascii=False, sort_keys=True)),
            "label": "automated LLM annotation; not human annotation"}


def normalize_annotation(value: dict[str, Any], opaque_id: str) -> dict[str, Any]:
    value = dict(value)
    value["opaque_id"] = opaque_id
    route = str(value.get("preferred_route", "none")).lower().strip()
    if route not in ROUTE_CODES:
        route = "none"
    value["preferred_route"] = route
    accepted = value.get("acceptable_routes", [])
    if isinstance(accepted, str):
        accepted = [x.strip() for x in re.split(r"[,;|]", accepted) if x.strip()]
    value["acceptable_routes"] = sorted({str(x).lower().strip() for x in accepted if str(x).lower().strip() in ROUTE_CODES})
    for key in ("memory_relevance_0_2", "ocean_relevance_0_2", "rag_relevance_0_2", "ambiguity_0_2"):
        try: value[key] = min(2, max(0, int(value.get(key, 0))))
        except (ValueError, TypeError): value[key] = 0
    try: value["confidence_1_5"] = min(5, max(1, int(value.get("confidence_1_5", 1))))
    except (ValueError, TypeError): value["confidence_1_5"] = 1
    value["both_sources_needed"] = bool(value.get("both_sources_needed", False))
    value["production_route_adequate"] = bool(value.get("production_route_adequate", True))
    return value


def run_annotation_pass(cases: list[dict[str, Any]], pass_num: int) -> list[dict[str, Any]]:
    path = ANNOTATOR_1_PATH if pass_num == 1 else ANNOTATOR_2_PATH
    prompt = ROUTE_ANNOTATOR_A if pass_num == 1 else ROUTE_ANNOTATOR_B
    old = {x["case_id"]: x for x in read_jsonl(path)}
    seed = 20261213 + pass_num * 37
    shuffled = cases[:]
    random.Random(seed).shuffle(shuffled)
    mapping = {c["case_id"]: old[c["case_id"]]["opaque_id"] if c["case_id"] in old else f"P{pass_num}-NEW-{i:03d}-{random.Random(seed+i).randint(10000,99999)}"
               for i, c in enumerate(shuffled, 1)}
    (OUT / f"route_pass{pass_num}_opaque_case_key_PRIVATE.json").write_text(
        json.dumps(mapping, indent=2), encoding="utf-8")
    client = OpenAI()
    rows = list(old.values())
    for idx, case in enumerate(shuffled, 1):
        if case["case_id"] in old:
            continue
        opaque = mapping[case["case_id"]]
        payload = annotation_case(case, opaque)
        global CURRENT_ITEM
        CURRENT_ITEM = {"study_case_id_private": case["case_id"], "cohort_id": case.get("cohort_id"), "run_id": read_json(MANIFEST_PATH)["study_id"], "stage": f"route_pass{pass_num}"}
        out, attempt = bounded_retry(lambda: _api_annotation(client, prompt, payload, f"route_annotation_pass{pass_num}"),
                                     key=case["case_id"], stage=f"route_pass{pass_num}")
        result = normalize_annotation(out["result"], opaque)
        row = {"case_id": case["case_id"], "opaque_id": opaque, "annotation": result,
               "metadata": out["metadata"], "prompt_sha256": out["prompt_sha256"],
               "presentation_order": idx, "model_id": out["metadata"].get("model"),
               "retry_attempt": attempt, "label": out["label"], "cohort_id": case.get("cohort_id"),
               "run_id": read_json(MANIFEST_PATH)["study_id"], "evaluator_id": f"route_annotator_pass{pass_num}_gpt-4o-mini"}
        rows.append(row)
        write_jsonl(path, rows)
        write_csv(OUT / f"route_annotation_pass{pass_num}.csv", [
            {"case_id_private": x["case_id"], "opaque_id": x["opaque_id"], **x["annotation"],
             "model_id": x.get("model_id"), "input_tokens": x["metadata"].get("input_tokens"),
             "output_tokens": x["metadata"].get("output_tokens"), "latency_seconds": x["metadata"].get("latency_seconds"),
             "prompt_sha256": x.get("prompt_sha256"), "annotation_status": x["label"]}
            for x in rows])
        print(f"route pass {pass_num}: {len(rows)}/240; cumulative cost ${total_cost():.4f}")
    CURRENT_ITEM = {}
    return read_jsonl(path)


def run_adjudication(cases: list[dict[str, Any]], pass1: list[dict[str, Any]], pass2: list[dict[str, Any]]) -> list[dict[str, Any]]:
    old = {x["case_id"]: x for x in read_jsonl(ADJUDICATION_PATH)}
    p1 = {x["case_id"]: x for x in pass1}; p2 = {x["case_id"]: x for x in pass2}
    shuffled = cases[:]; random.Random(20261213 + 999).shuffle(shuffled)
    case_alias = {c["case_id"]: old[c["case_id"]]["opaque_id"] if c["case_id"] in old else f"ADJ-NEW-{i:03d}" for i, c in enumerate(shuffled, 1)}
    (OUT / "adjudication_opaque_case_key_PRIVATE.json").write_text(json.dumps(case_alias, indent=2), encoding="utf-8")
    client = OpenAI(); rows = list(old.values())
    for idx, case in enumerate(shuffled, 1):
        cid = case["case_id"]
        if cid in old: continue
        opaque = case_alias[cid]
        payload = annotation_case(case, opaque)
        payload["blind_annotation_1"] = p1[cid]["annotation"]
        payload["blind_annotation_2"] = p2[cid]["annotation"]
        global CURRENT_ITEM
        CURRENT_ITEM = {"study_case_id_private": cid, "cohort_id": case.get("cohort_id"), "run_id": read_json(MANIFEST_PATH)["study_id"], "stage": "route_adjudication"}
        out, attempt = bounded_retry(lambda: _api_annotation(client, ROUTE_ADJUDICATOR, payload, "route_adjudication"),
                                     key=cid, stage="adjudication")
        result = normalize_annotation(out["result"], opaque)
        row = {"case_id": cid, "opaque_id": opaque, "adjudication": result,
               "metadata": out["metadata"], "prompt_sha256": out["prompt_sha256"],
               "presentation_order": idx, "model_id": out["metadata"].get("model"),
               "retry_attempt": attempt, "label": "automated LLM adjudication; not human adjudication",
               "cohort_id": case.get("cohort_id"), "run_id": read_json(MANIFEST_PATH)["study_id"],
               "evaluator_id": "route_adjudicator_gpt-4o-mini"}
        rows.append(row); old[cid] = row
        write_jsonl(ADJUDICATION_PATH, rows)
        write_csv(OUT / "route_adjudication.csv", [
            {"case_id_private": x["case_id"], "opaque_id": x["opaque_id"], **x["adjudication"],
             "model_id": x.get("model_id"), "input_tokens": x["metadata"].get("input_tokens"),
             "output_tokens": x["metadata"].get("output_tokens"), "latency_seconds": x["metadata"].get("latency_seconds"),
             "prompt_sha256": x.get("prompt_sha256"), "adjudication_status": x["label"]}
            for x in rows])
        print(f"adjudication: {len(rows)}/240; cumulative cost ${total_cost():.4f}")
    CURRENT_ITEM = {}
    return read_jsonl(ADJUDICATION_PATH)


def _kappa(a: list[Any], b: list[Any]) -> float | None:
    if not a: return None
    labels = sorted(set(a) | set(b), key=str)
    po = sum(x == y for x, y in zip(a, b)) / len(a)
    p1 = Counter(a); p2 = Counter(b)
    pe = sum((p1[k] / len(a)) * (p2[k] / len(b)) for k in labels)
    return (po - pe) / (1 - pe) if pe < 1 else (1.0 if po == 1 else 0.0)


def compute_agreement(cases: list[dict[str, Any]], pass1: list[dict[str, Any]], pass2: list[dict[str, Any]],
                      adjudications: list[dict[str, Any]]) -> dict[str, Any]:
    a = {x["case_id"]: x["annotation"] for x in pass1}
    b = {x["case_id"]: x["annotation"] for x in pass2}
    ad = {x["case_id"]: x["adjudication"] for x in adjudications}
    ids = sorted(set(a) & set(b))
    preferred_a = [a[c]["preferred_route"] for c in ids]; preferred_b = [b[c]["preferred_route"] for c in ids]
    route_conf = {x: {y: 0 for y in ROUTE_CODES} for x in ROUTE_CODES}
    for x, y in zip(preferred_a, preferred_b): route_conf[x][y] += 1
    fields = ["preferred_route", "memory_relevance_0_2", "ocean_relevance_0_2", "rag_relevance_0_2", "both_sources_needed", "production_route_adequate"]
    agreements = {}
    for field in fields:
        va = [a[c].get(field) for c in ids]; vb = [b[c].get(field) for c in ids]
        agreements[field] = {"n": len(ids), "raw_agreement": float(np.mean(np.asarray(va, dtype=object) == np.asarray(vb, dtype=object))) if ids else None,
                             "cohen_kappa": _kappa(va, vb)}
    per_group = {}
    group_map = {x["case_id"]: x["scenario_group"] for x in cases}
    for group in "ABCD":
        sub = [cid for cid in ids if group_map[cid] == group]
        per_group[group] = {"n": len(sub), "preferred_route_raw_agreement": float(np.mean([a[c]["preferred_route"] == b[c]["preferred_route"] for c in sub])) if sub else None}
    report = {"n_paired_cases": len(ids), "route_confusion_rows_pass1_columns_pass2": route_conf,
              "agreement_by_field": agreements, "agreement_by_scenario_group": per_group,
              "adjudicated_case_count": len(ad), "process_label": "automated LLM repeated-pass agreement; not human inter-rater reliability",
              "shared_model_context_limitations": "Same model family/provider and identical API runtime; passes were separate stateless calls in randomized, anonymized order with distinct instructions. Outputs may be correlated through shared model weights and protocol design."}
    write_json(OUT / "route_agreement_statistics.json", report)
    write_csv(OUT / "route_agreement_statistics.csv", [{"field": k, **v} for k, v in agreements.items()])
    write_csv(OUT / "route_annotation_adjudicated_labels.csv", [
        {"case_id_private": cid, "preferred_route_adjudicated": ad[cid]["preferred_route"],
         "acceptable_routes_adjudicated": json.dumps(ad[cid]["acceptable_routes"]),
         "memory_relevance_0_2": ad[cid]["memory_relevance_0_2"], "ocean_relevance_0_2": ad[cid]["ocean_relevance_0_2"],
         "rag_relevance_0_2": ad[cid]["rag_relevance_0_2"], "both_sources_needed": ad[cid]["both_sources_needed"],
         "production_route_adequate": ad[cid]["production_route_adequate"], "confidence_1_5": ad[cid]["confidence_1_5"],
         "rationale": ad[cid].get("adjudication_rationale"), "disagreement_summary": ad[cid].get("annotator_disagreement_summary"),
         "label_status": "automated LLM adjudication; not human"} for cid in sorted(ad)])
    # The raw call exports retain opaque IDs; the private joined CSVs are clearly marked.
    return report


def _response_key(row: dict[str, Any]) -> str:
    return b3.anonymous_response_id(row)


def _judge_case(case: dict[str, Any], label: dict[str, Any]) -> dict[str, Any]:
    # The frozen judge receives factual/reference checks, never route labels or Router output.
    return {**case, "expected_factual_contextual_requirements": label["expected_factual_contextual_requirements"],
            "case_response_quality_rubric": label["case_response_quality_rubric"]}


def run_judging(rows: list[dict[str, Any]], cases: list[dict[str, Any]], labels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    existing = read_jsonl(JUDGE_PATH)
    completed = {x["response_id"] for x in existing}
    case_map = {c["case_id"]: c for c in cases}
    label_map = {x["case_id"]: x for x in labels}
    shuffled = rows[:]
    random.Random(20261213 + 504).shuffle(shuffled)
    newly_judged = [r for r in shuffled if _response_key(r) not in completed]
    # The private order file documents only responses actually presented in this run.
    write_json(OUT / "judge_randomized_response_order_PRIVATE.json", [
        {"presentation_index": i, "response_id": _response_key(r), "case_id_private": r["case_id"],
         "cohort_id": r.get("cohort_id"), "config_private": r["config"]} for i, r in enumerate(newly_judged, 1)])
    client = OpenAI()
    raw_create = client.chat.completions.create
    def capped_create(*args, **kwargs):
        kwargs.setdefault("max_tokens", JUDGE_MAX_TOKENS)
        return raw_create(*args, **kwargs)
    client.chat.completions.create = capped_create
    out = existing[:]
    global FUTURE_RESERVE_USD
    per_score_reserve = FUTURE_RESERVE_USD / max(1, len(rows) - len(completed))
    for idx, row in enumerate(newly_judged, 1):
        rid = _response_key(row)
        global CURRENT_ITEM
        CURRENT_ITEM = {"study_case_id_private": row["case_id"], "config_private": row["config"],
                        "cohort_id": row.get("cohort_id"), "run_id": row.get("run_id", read_json(MANIFEST_PATH)["study_id"]),
                        "response_id_private": rid, "stage": "blinded_quality_judge"}
        case = _judge_case(case_map[row["case_id"]], label_map[row["case_id"]])
        score, attempt = bounded_retry(lambda: b3.judge_one(client, row, case, idx), key=rid, stage="quality_judge")
        score["retry_attempt"] = attempt
        score["cohort_id"] = row.get("cohort_id")
        score["run_id"] = row.get("run_id", read_json(MANIFEST_PATH)["study_id"])
        score["evaluator_id"] = "automated_llm_judge_gpt-4o-mini"
        out.append(score); completed.add(rid)
        write_jsonl(JUDGE_PATH, out)
        write_csv(OUT / "automated_llm_judge_scores.csv", out)
        FUTURE_RESERVE_USD = max(0.0, FUTURE_RESERVE_USD - per_score_reserve)
        print(f"blind judge {len(out)}/1200; cumulative cost ${total_cost():.4f}")
    CURRENT_ITEM = {}
    return read_jsonl(JUDGE_PATH)


def run_matrix(path: Path, cases: list[dict[str, Any]], configs: list[str], condition: str,
               system: Any, state: dict[str, Any], future_decrement_by_config: dict[str, float] | None = None) -> list[dict[str, Any]]:
    existing = read_jsonl(path)
    completed = {(x["case_id"], x["config"], x.get("condition", "main")) for x in existing}
    rows = existing[:]
    for case in cases:
        for config in configs:
            key = (case["case_id"], config, condition)
            if key in completed: continue
            global CURRENT_ITEM
            CURRENT_ITEM = {"study_case_id_private": case["case_id"], "config_private": config,
                            "condition": condition, "cohort_id": case.get("cohort_id"), "run_id": read_json(MANIFEST_PATH)["study_id"],
                            "stage": "generation_and_routing"}
            row, attempt = bounded_retry(lambda: asyncio.run(b3.run_one(system, case, config, state, condition)),
                                         key=f"{case['case_id']}|{config}|{condition}", stage=f"generation_{condition}")
            row["retry_attempt"] = attempt
            row["response_id"] = _response_key(row)
            row["cohort_id"] = case.get("cohort_id")
            row["run_id"] = read_json(MANIFEST_PATH)["study_id"]
            calls = [x for x in read_jsonl(API_PATH) if x.get("study_case_id_private") == case["case_id"]
                     and x.get("config_private") == config and x.get("condition") == condition]
            row["total_api_input_tokens_including_router"] = sum(int(x.get("input_tokens") or 0) for x in calls)
            row["total_api_output_tokens_including_router"] = sum(int(x.get("output_tokens") or 0) for x in calls)
            row["embedding_api_calls"] = sum(x.get("kind") == "embedding" for x in calls)
            row["router_api_calls"] = sum(x.get("kind") == "router" for x in calls)
            row["generation_api_calls"] = sum(x.get("kind") == "generation" for x in calls)
            row["estimated_api_cost_usd_all_components"] = sum(float(x.get("estimated_cost_usd", 0)) for x in calls)
            row["api_usage_reporting"] = "provider usage when returned; otherwise tokenizer estimate"
            rows.append(row); completed.add(key)
            write_jsonl(path, rows)
            if future_decrement_by_config:
                global FUTURE_RESERVE_USD
                FUTURE_RESERVE_USD = max(0.0, FUTURE_RESERVE_USD - future_decrement_by_config.get(config, 0.0))
            print(f"{condition} {len(completed)}/{len(cases)*len(configs)}: {case['case_id']} / {config} | ${total_cost():.4f}")
            CURRENT_ITEM = {}
    return rows


def smoke_projection(smoke_rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_cfg = {}
    for cfg in CONFIGS:
        group = [r for r in smoke_rows if r.get("condition") == "smoke" and r["config"] == cfg]
        if len(group) != 4: raise RuntimeError(f"Smoke requires four complete cases for {cfg}; found {len(group)}")
        observed = [float(r.get("estimated_api_cost_usd_all_components", 0)) for r in group]
        by_cfg[cfg] = {"n": len(group), "mean_cost_per_case_usd": float(np.mean(observed)),
                       "max_cost_per_case_usd": max(observed), "projected_240_case_cost_with_50pct_margin_usd": float(np.mean(observed) * 240 * 1.5)}
    generation_reserve = sum(x["projected_240_case_cost_with_50pct_margin_usd"] for x in by_cfg.values())
    # Estimate blinded-judge prompt size on smoke artifacts with the exact frozen payload builder.
    case_map = {c["case_id"]: c for c in load_data()[0]}
    label_map = {x["case_id"]: x for x in load_data()[1]}
    input_estimates = []
    for row in smoke_rows:
        case = _judge_case(case_map[row["case_id"]], label_map[row["case_id"]])
        payload = {
            "conversation_history": [{k: x[k] for k in ("speaker", "text", "turn_index")} for x in case["history"]],
            "current_message": case["current_message"], "available_communication_preferences": case["communication_preferences"],
            "available_controlled_profile": case["ocean_profile"],
            "permitted_reference_requirements": case["expected_factual_contextual_requirements"],
            "case_rubric": case["case_response_quality_rubric"],
            "common_rubric": {"empathetic_acknowledgment": "0-2", "current_message_relevance": "0-2",
                              "contextual_grounding_and_consistency": "0-2", "helpfulness_and_appropriateness": "0-2"},
            "case_specific_checks": {"memory_factuality": "0-2 or null", "adaptation_to_explicit_preference": "0-2 or null",
                                     "irrelevant_history_intrusion": "0-2 or null", "unsupported_personal_assumption": "0-2",
                                     "contradiction_with_context": "0-2"}, "response": row["response"]}
        input_estimates.append(b3.token_count(b3.JUDGE_SYSTEM + json.dumps(payload, ensure_ascii=False)))
    mean_judge_input = float(np.mean(input_estimates)) if input_estimates else 1800.0
    judge_per_call = cost(MODEL, int(mean_judge_input * 1.25), JUDGE_MAX_TOKENS)
    judge_reserve = judge_per_call * 1200 * 1.25
    total_future = generation_reserve + judge_reserve
    report = {"observed_smoke_response_count": len(smoke_rows), "smoke_by_configuration": by_cfg,
              "projected_main_generation_and_router_embedding_cost_usd": generation_reserve,
              "mean_blind_judge_input_tokens_smoke": mean_judge_input,
              "judge_call_output_cap_tokens": JUDGE_MAX_TOKENS,
              "projected_blind_judge_cost_usd_with_25pct_input_margin": judge_reserve,
              "annotation_cost_so_far_usd": total_cost() - sum(float(x.get("estimated_api_cost_usd_all_components", 0)) for x in smoke_rows),
              "smoke_cost_so_far_usd": sum(float(x.get("estimated_api_cost_usd_all_components", 0)) for x in smoke_rows),
              "projected_total_if_full_run_usd": total_cost() + total_future,
              "ceiling_usd": MAX_COST, "within_budget": total_cost() + total_future <= MAX_COST,
              "estimation_note": "Conservative $0.25/M input and $1/M output rates; generation extrapolates smoke mean with 50% margin, judge adds 25% prompt margin and a 600-token output cap. Provider-returned token usage is preferred; local estimates are marked."}
    write_json(OUT / "smoke_cost_projection.json", report)
    return report


def run_smoke(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    global FUTURE_RESERVE_USD
    ids = set(read_json(MANIFEST_PATH)["smoke_case_ids"])
    selected = [c for c in cases if c["case_id"] in ids]
    if len(selected) != 4: raise RuntimeError("Frozen smoke case IDs unavailable.")
    # Keep conservative future work reserve in place while paying for smoke.
    FUTURE_RESERVE_USD = 3.85
    system, state = prepare_system()
    try:
        smoke_rows = run_matrix(SMOKE_PATH, selected, CONFIGS, "smoke", system, state)
    finally:
        b3.cleanup_namespace(system)
        system.memory.close()
    # Smoke outputs are the first 20 valid extension responses, so promote them into the
    # main matrix after preserving the separate smoke-condition checkpoints.
    main_rows = read_jsonl(MAIN_PATH)
    completed = {(x["case_id"], x["config"], x.get("condition", "main")) for x in main_rows}
    for row in smoke_rows:
        promoted = {**row, "condition": "main"}
        promoted["response_id"] = _response_key(promoted)
        key = (promoted["case_id"], promoted["config"], "main")
        if key not in completed:
            main_rows.append(promoted)
            completed.add(key)
    write_jsonl(MAIN_PATH, main_rows)
    return smoke_rows


def run_main(cases: list[dict[str, Any]], projection: dict[str, Any]) -> list[dict[str, Any]]:
    global FUTURE_RESERVE_USD
    if not projection["within_budget"]:
        raise RuntimeError("Smoke extrapolation plus remaining planned calls exceeds the $5 authorization; full generation stopped.")
    # Reserve all projected main work and all judge work; release the main reservation after each completed response.
    per_config = {cfg: projection["smoke_by_configuration"][cfg]["projected_240_case_cost_with_50pct_margin_usd"] / 240
                  for cfg in CONFIGS}
    already = {(x["case_id"], x["config"], x.get("condition", "main")) for x in read_jsonl(MAIN_PATH)}
    remaining_by_config = {cfg: sum((case["case_id"], cfg, "main") not in already for case in cases)
                           for cfg in CONFIGS}
    generation_reserve = sum(per_config[cfg] * remaining_by_config[cfg] for cfg in CONFIGS)
    remaining_judges = max(0, 1200 - len(read_jsonl(JUDGE_PATH)))
    judge_reserve = projection["projected_blind_judge_cost_usd_with_25pct_input_margin"] * remaining_judges / 1200
    FUTURE_RESERVE_USD = generation_reserve + judge_reserve
    system, state = prepare_system()
    try:
        return run_matrix(MAIN_PATH, cases, CONFIGS, "main", system, state, per_config)
    finally:
        b3.cleanup_namespace(system)
        system.memory.close()


def run_quality_judge(cases: list[dict[str, Any]], labels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    global FUTURE_RESERVE_USD
    rows = read_jsonl(MAIN_PATH)
    if len(rows) != 1200 or len({_response_key(x) for x in rows}) != 1200:
        raise RuntimeError(f"Quality judge requires 1,200 unique final responses; found {len(rows)}")
    # The smoke estimate already has conservative prompt and output margins.
    projection = read_json(OUT / "smoke_cost_projection.json")
    remaining = max(0, 1200 - len(read_jsonl(JUDGE_PATH)))
    FUTURE_RESERVE_USD = projection["projected_blind_judge_cost_usd_with_25pct_input_margin"] * remaining / 1200
    scored = run_judging(rows, cases, labels)
    if len(scored) != 1200:
        raise RuntimeError("Judge run incomplete; completed scores remain checkpointed and can be resumed.")
    return scored


def route_from_flags(flags: dict[str, Any]) -> str:
    m, o = bool(flags.get("use_memory")), bool(flags.get("use_ocean"))
    return "both" if m and o else "memory" if m else "ocean" if o else "rag_only"


def paired_stats(left: list[float], right: list[float], seed: int) -> dict[str, Any]:
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if len(a) != len(b) or not len(a): return {"n": len(a), "mean_difference": None, "ci95_low": None, "ci95_high": None, "wilcoxon_p": None}
    diff = a - b
    rng = np.random.default_rng(seed)
    draws = np.empty(BOOTSTRAP_N)
    for i in range(BOOTSTRAP_N): draws[i] = rng.choice(diff, size=len(diff), replace=True).mean()
    return {"n": len(a), "mean_difference": float(diff.mean()),
            "ci95_low": float(np.quantile(draws, .025)), "ci95_high": float(np.quantile(draws, .975)),
            "wilcoxon_p": b3.safe_wilcoxon_p(a, b)}


def _binary_stats(tp: int, fp: int, fn: int, tn: int) -> dict[str, Any]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "unnecessary_activation_rate": fp / (fp + tn) if fp + tn else None,
            "missed_relevant_activation_rate": fn / (fn + tp) if fn + tp else None}


def analyze(rows: list[dict[str, Any]], scores: list[dict[str, Any]], cases: list[dict[str, Any]],
            labels: list[dict[str, Any]], adjudications: list[dict[str, Any]]) -> dict[str, Any]:
    by_case = {x["case_id"]: x for x in cases}; by_label = {x["case_id"]: x for x in labels}
    judged = {x["response_id"]: x for x in scores}
    main = [x for x in rows if x.get("condition") == "main"]
    if len(main) != 1200 or len(judged) != 1200:
        raise RuntimeError(f"Analysis needs 1,200 responses and scores; got {len(main)} and {len(judged)}.")
    by_cfg = {cfg: sorted([x for x in main if x["config"] == cfg], key=lambda x: x["case_id"]) for cfg in CONFIGS}
    route_stats: list[dict[str, Any]] = []
    predictions: dict[str, dict[str, str]] = {}
    correct_exact: dict[str, dict[str, bool]] = {}
    correct_acceptable: dict[str, dict[str, bool]] = {}
    activated: dict[str, dict[str, dict[str, bool]]] = {}
    quality_values: dict[str, dict[str, float]] = {}
    quality_summary: list[dict[str, Any]] = []
    efficiency_summary: list[dict[str, Any]] = []
    token_fields = ["total_api_input_tokens_including_router", "total_api_output_tokens_including_router",
                    "total_retrieved_context_tokens_estimated", "estimated_api_cost_usd_all_components"]
    latency_fields = ["retrieval", "memory", "embedding", "router", "generation", "end_to_end"]
    for cfg in CONFIGS:
        cfg_rows = by_cfg[cfg]
        pr: dict[str, str] = {}; exact: dict[str, bool] = {}; acceptable: dict[str, bool] = {}
        source_counts = {s: [0, 0, 0, 0] for s in ("memory", "ocean")}  # tp, fp, fn, tn
        both_total = both_covered = 0
        confusion = {route: {p: 0 for p in ["rag_only", "memory", "ocean", "both"]} for route in ["rag_only", "memory", "ocean", "both"]}
        for row in cfg_rows:
            cid = row["case_id"]; label = by_label[cid]
            pred = route_from_flags(row.get("effective_context_sources", {})); pr[cid] = pred
            expected = label["provisional_expected_route"]
            exact[cid] = pred == expected
            acceptable[cid] = pred in label["provisional_acceptable_routes"]
            if expected in confusion and pred in confusion[expected]: confusion[expected][pred] += 1
            used = {"memory": bool(row["effective_context_sources"].get("use_memory")),
                    "ocean": bool(row["effective_context_sources"].get("use_ocean"))}
            activated.setdefault(cfg, {})[cid] = used
            for source in ("memory", "ocean"):
                relevant = label["provisional_context_relevance"].get(source) in {"relevant", "useful"}
                is_used = used[source]
                slot = 0 if relevant and is_used else 1 if (not relevant and is_used) else 2 if relevant else 3
                source_counts[source][slot] += 1
            if label.get("both_sources_required"):
                both_total += 1
                both_covered += int(used["memory"] and used["ocean"])
        macro_rows = []
        for route in ("rag_only", "memory", "ocean", "both"):
            tp = confusion[route][route]
            fp = sum(confusion[g][route] for g in confusion if g != route)
            fn = sum(confusion[route][p] for p in confusion[route] if p != route)
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            macro_rows.append({"route": route, "precision": prec, "recall": rec,
                               "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                               "support": sum(confusion[route].values())})
        sources = {}
        for source, (tp, fp, fn, tn) in source_counts.items(): sources[source] = _binary_stats(tp, fp, fn, tn)
        route_stats.append({"configuration": cfg, "n": len(cfg_rows), "exact_route_accuracy": float(np.mean(list(exact.values()))),
                            "acceptable_route_accuracy": float(np.mean(list(acceptable.values()))),
                            "macro_f1_four_routes": float(np.mean([x["f1"] for x in macro_rows])),
                            "per_route": macro_rows, "confusion_matrix": confusion, "source_activation": sources,
                            "both_required_n": both_total, "both_source_coverage_n": both_covered,
                            "both_source_coverage_rate": both_covered / both_total if both_total else None})
        predictions[cfg] = pr; correct_exact[cfg] = exact; correct_acceptable[cfg] = acceptable

        score_rows = [(row, judged.get(_response_key(row))) for row in cfg_rows]
        totals = [float(s["common_total_0_8"]) for _, s in score_rows if s]
        quality_values[cfg] = {row["case_id"]: float(sc["common_total_0_8"]) for row, sc in score_rows if sc}
        quality_summary.append({"configuration": cfg, "n": len(totals), "mean_0_8": float(np.mean(totals)) if totals else None,
                                "sd_0_8": float(np.std(totals, ddof=1)) if len(totals) > 1 else None,
                                "median_0_8": float(np.median(totals)) if totals else None,
                                "score_ge_6_rate": float(np.mean(np.asarray(totals) >= 6)) if totals else None,
                                "memory_factuality_mean_0_2": _mean_score(score_rows, "memory_factuality"),
                                "style_adaptation_mean_0_2": _mean_score(score_rows, "adaptation_to_explicit_preference"),
                                "grounding_consistency_mean_0_2": _mean_score(score_rows, "contextual_grounding_and_consistency"),
                                "irrelevant_history_intrusion_mean_0_2": _mean_score(score_rows, "irrelevant_history_intrusion"),
                                "unsupported_personal_assumption_mean_0_2": _mean_score(score_rows, "unsupported_personal_assumption"),
                                "contradiction_with_context_mean_0_2": _mean_score(score_rows, "contradiction_with_context")})
        def mean_row(field: str) -> float | None:
            vals = [float(r.get(field)) for r in cfg_rows if isinstance(r.get(field), (int, float))]
            return float(np.mean(vals)) if vals else None
        eff = {"configuration": cfg, "n": len(cfg_rows)}
        for f in token_fields: eff["mean_" + f] = mean_row(f)
        for f in latency_fields:
            vals = [float(r.get("latency_seconds", {}).get(f, 0)) for r in cfg_rows]
            eff["mean_latency_" + f + "_seconds"] = float(np.mean(vals)) if vals else None
        eff["mean_router_api_calls"] = mean_row("router_api_calls")
        eff["mean_generation_api_calls"] = mean_row("generation_api_calls")
        eff["mean_embedding_api_calls"] = mean_row("embedding_api_calls")
        efficiency_summary.append(eff)

    # Four predefined Agentic-v-fixed response quality contrasts; McNemar is a separate binary family.
    primary = []; binary = []
    for i, cfg in enumerate(["RAG", "RAG+Memory", "RAG+OCEAN", "Full pipeline"]):
        ids = sorted(set(quality_values["Agentic"]) & set(quality_values[cfg]))
        a = [quality_values["Agentic"][cid] for cid in ids]; b = [quality_values[cfg][cid] for cid in ids]
        stat = paired_stats(a, b, BOOTSTRAP_SEED + i)
        stat.update({"contrast": f"Agentic - {cfg}", "holm_family": "four paired quality comparisons"})
        primary.append(stat)
        binary.append({"contrast": f"Agentic - {cfg}", "n": len(ids),
                       "mcnemar_exact_p_score_ge_6": b3.mcnemar_exact(np.asarray(a) >= 6, np.asarray(b) >= 6)})
    for entry, p_adj in zip(primary, b3.holm([x["wilcoxon_p"] for x in primary])): entry["holm_adjusted_p"] = p_adj
    for entry, p_adj in zip(binary, b3.holm([x["mcnemar_exact_p_score_ge_6"] for x in binary])): entry["holm_adjusted_p"] = p_adj

    route_tests = []
    for outcome, correct_map in (("exact_route_accuracy", correct_exact), ("acceptable_route_accuracy", correct_acceptable)):
        for i, cfg in enumerate(["RAG", "RAG+Memory", "RAG+OCEAN", "Full pipeline"]):
            ids = sorted(set(correct_map["Agentic"]) & set(correct_map[cfg]))
            a = [int(correct_map["Agentic"][cid]) for cid in ids]
            b = [int(correct_map[cfg][cid]) for cid in ids]
            stat = paired_stats(a, b, BOOTSTRAP_SEED + 100 + i + (0 if outcome.startswith("exact") else 20))
            stat.update({"outcome": outcome, "contrast": f"Agentic - {cfg}",
                         "mcnemar_exact_p": b3.mcnemar_exact(np.asarray(a) == 1, np.asarray(b) == 1)})
            route_tests.append(stat)
    for entry, p_adj in zip(route_tests, b3.holm([x["mcnemar_exact_p"] for x in route_tests])):
        entry["holm_adjusted_p_across_eight_route_tests"] = p_adj

    # Paired intervals for context/provider-token, latency, and cost differences; descriptive efficiency family.
    efficiency_tests = []
    for field in ["total_api_input_tokens_including_router", "total_api_output_tokens_including_router",
                  "total_retrieved_context_tokens_estimated", "estimated_api_cost_usd_all_components"]:
        for i, cfg in enumerate(["RAG", "RAG+Memory", "RAG+OCEAN", "Full pipeline"]):
            amap = {r["case_id"]: float(r.get(field, 0)) for r in by_cfg["Agentic"]}
            bmap = {r["case_id"]: float(r.get(field, 0)) for r in by_cfg[cfg]}
            ids = sorted(set(amap) & set(bmap))
            entry = paired_stats([amap[x] for x in ids], [bmap[x] for x in ids], BOOTSTRAP_SEED + 500 + i)
            entry.update({"metric": field, "contrast": f"Agentic - {cfg}", "interpretation": "descriptive paired bootstrap interval; not a quality test"})
            efficiency_tests.append(entry)

    annotation_alignment = annotation_label_alignment(cases, labels, adjudications)
    output = {"study_id": read_json(MANIFEST_PATH)["study_id"], "generated_responses": len(main), "blinded_scores": len(scores),
              "configuration_order": CONFIGS, "routing_metrics_by_configuration": route_stats,
              "response_quality_by_configuration": quality_summary,
              "primary_quality_paired_comparisons": primary, "binary_quality_mcnemar_family": binary,
              "paired_route_tests_with_holm": route_tests, "efficiency_by_configuration": efficiency_summary,
              "paired_efficiency_intervals": efficiency_tests, "automated_annotation_alignment_with_provisional_labels": annotation_alignment,
              "interpretation_constraints": ["Provisional researcher-authored labels are not human gold labels.",
                  "Automated LLM annotation agreement is not human reliability.",
                  "Routing accuracy alone does not establish response quality or context-overload mitigation.",
                  "This five-arm study excludes v2 and cannot establish v2 end-to-end superiority."]}
    write_json(OUT / "analysis_summary.json", output)
    write_csv(OUT / "route_metrics_by_configuration.csv", route_stats)
    write_csv(OUT / "response_quality_by_configuration.csv", quality_summary)
    write_csv(OUT / "paired_quality_comparisons.csv", primary)
    write_csv(OUT / "paired_binary_quality_tests.csv", binary)
    write_csv(OUT / "paired_route_tests.csv", route_tests)
    write_csv(OUT / "efficiency_by_configuration.csv", efficiency_summary)
    write_csv(OUT / "paired_efficiency_intervals.csv", efficiency_tests)
    # Case-level joined outcomes are private to the research result directory.
    write_csv(OUT / "case_level_route_quality_results_PRIVATE.csv", [
        {"case_id": cid, "scenario_group": by_case[cid]["scenario_group"], "configuration": cfg,
         "provisional_expected_route": by_label[cid]["provisional_expected_route"],
         "predicted_effective_route": predictions[cfg][cid], "exact_route_correct": correct_exact[cfg][cid],
         "acceptable_route_correct": correct_acceptable[cfg][cid],
         "memory_activated": activated[cfg][cid]["memory"], "ocean_activated": activated[cfg][cid]["ocean"],
         "quality_score_0_8": quality_values[cfg].get(cid)}
        for cfg in CONFIGS for cid in sorted(predictions[cfg])])
    return output


def annotation_label_alignment(cases: list[dict[str, Any]], labels: list[dict[str, Any]],
                               adjudications: list[dict[str, Any]]) -> dict[str, Any]:
    by_label = {x["case_id"]: x for x in labels}
    by_adjudication = {x["case_id"]: x["adjudication"] for x in adjudications}
    fields = []
    rows = []
    for cid, ann in by_adjudication.items():
        gold = by_label[cid]
        fields.append({"case_id_private": cid,
                       "provisional_expected_route": gold["provisional_expected_route"],
                       "automated_adjudicated_route": ann["preferred_route"],
                       "exact_route_agreement": ann["preferred_route"] == gold["provisional_expected_route"],
                       "provisional_acceptable_route_agreement": ann["preferred_route"] in gold["provisional_acceptable_routes"],
                       "provisional_both_required": gold["both_sources_required"],
                       "llm_adjudicator_both_sources_needed": ann["both_sources_needed"],
                       "memory_provisional_relevance": gold["provisional_context_relevance"].get("memory"),
                       "memory_adjudicated_relevance_0_2": ann["memory_relevance_0_2"],
                       "ocean_provisional_relevance": gold["provisional_context_relevance"].get("ocean"),
                       "ocean_adjudicated_relevance_0_2": ann["ocean_relevance_0_2"]})
    exact = [r["exact_route_agreement"] for r in fields]
    acceptable = [r["provisional_acceptable_route_agreement"] for r in fields]
    # Provisional label alignment is descriptive only, never called independent truth accuracy.
    summary = {"n": len(fields), "adjudicated_route_exact_alignment_to_provisional": float(np.mean(exact)) if exact else None,
               "adjudicated_route_acceptable_alignment_to_provisional": float(np.mean(acceptable)) if acceptable else None,
               "cases_provisional_both_required": sum(x["provisional_both_required"] for x in fields),
               "automated_llm_both_source_assessments": sum(x["llm_adjudicator_both_sources_needed"] for x in fields),
               "interpretation": "Descriptive alignment with researcher-authored provisional labels; it is not independent human gold-standard accuracy."}
    write_csv(OUT / "adjudicated_vs_provisional_alignment_PRIVATE.csv", fields)
    return summary


def _mean_score(rows: list[tuple[dict[str, Any], dict[str, Any] | None]], key: str) -> float | None:
    vals = []
    for _, item in rows:
        if not item: continue
        val = item.get("scores", {}).get(key)
        if isinstance(val, dict): val = val.get("score")
        if isinstance(val, (int, float)): vals.append(float(val))
    return float(np.mean(vals)) if vals else None


def create_human_packages(cases: list[dict[str, Any]], labels: list[dict[str, Any]], rows: list[dict[str, Any]]) -> None:
    freeze = read_json(OUT / "evaluation_protocol_freeze.json")
    ids = set(freeze["human_review_case_ids_private"])
    selected = [c for c in cases if c["case_id"] in ids]
    assert len(selected) == 40 and Counter(c["scenario_group"] for c in selected) == {g: 10 for g in "ABCD"}
    ann_dir = OUT / "human_annotation_package"
    ann_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261214 + 48)
    case_order = selected[:]; rng.shuffle(case_order)
    routing_order = cases[:]; random.Random(20261214 + 49).shuffle(routing_order)
    route_rows = []; route_key = {}
    for i, c in enumerate(routing_order, 1):
        anon = f"HROUTE-{i:03d}"; route_key[anon] = c["case_id"]
        route_rows.append({"anonymous_case_id": anon, "conversation_history": json.dumps(c["history"], ensure_ascii=False),
                           "current_message": c["current_message"], "emotion": c["emotion"],
                           "available_profile": json.dumps(c.get("ocean_profile"), ensure_ascii=False),
                           "explicit_communication_preferences": c.get("communication_preferences", ""),
                           "memory_relevance_0_2": "", "ocean_relevance_0_2": "", "rag_relevance_0_2": "",
                           "preferred_route": "", "acceptable_routes": "", "both_sources_needed": "",
                           "production_route_adequate": "", "ambiguity_0_2": "", "confidence_1_5": "", "rationale": ""})
    pd.DataFrame(route_rows).to_csv(ann_dir / "routing_annotator_1_blank.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(route_rows).to_csv(ann_dir / "routing_annotator_2_blank.csv", index=False, encoding="utf-8-sig")
    route_key_path = OUT / "human_route_case_key_PRIVATE.json"
    write_json(route_key_path, route_key)
    quality_rows = []; quality_key = {}
    case_map = {c["case_id"]: c for c in selected}; label_map = {x["case_id"]: x for x in labels}
    for c in case_order:
        candidates = [r for r in rows if r["case_id"] == c["case_id"] and r.get("condition") == "main"]
        rng.shuffle(candidates)
        for response in candidates:
            aid = f"HRESP-{len(quality_rows)+1:03d}"
            quality_key[aid] = {"case_id": c["case_id"], "configuration": response["config"]}
            label = label_map[c["case_id"]]
            quality_rows.append({"anonymous_response_id": aid, "anonymous_case_id": route_key_inv(route_key, c["case_id"]),
                                 "conversation_history": json.dumps(c["history"], ensure_ascii=False),
                                 "current_message": c["current_message"], "emotion": c["emotion"],
                                 "available_communication_preferences": c.get("communication_preferences", ""),
                                 "available_controlled_profile": json.dumps(c.get("ocean_profile"), ensure_ascii=False),
                                 "permitted_reference_requirements": json.dumps(label["expected_factual_contextual_requirements"], ensure_ascii=False),
                                 "frozen_case_rubric": json.dumps(label["case_response_quality_rubric"], ensure_ascii=False),
                                 "candidate_response": response["response"],
                                 "empathetic_acknowledgment_0_2": "", "current_message_relevance_0_2": "",
                                 "grounding_consistency_0_2": "", "helpfulness_appropriateness_0_2": "",
                                 "total_0_8": "", "memory_factuality_0_2": "", "style_adaptation_0_2": "",
                                 "irrelevant_history_intrusion_0_2": "", "unsupported_assumption_0_2": "",
                                 "contradiction_0_2": "", "evidence_notes": ""})
    pd.DataFrame(quality_rows).to_csv(ann_dir / "response_quality_blinded_40_cases_200_responses.csv", index=False, encoding="utf-8-sig")
    write_json(OUT / "human_response_key_PRIVATE.json", quality_key)
    (ann_dir / "README.md").write_text(
        "# Independent human review package\n\n"
        "This package contains blank materials for optional external reviewers. No human annotations, scores, or agreement statistics are included. "
        "The routing forms cover all 240 cases in randomized anonymized order. The response-quality form contains a stratified-random 40-case subset (10 per group) selected before generation, with all five responses per case. Response order is randomized within case. "
        "Configuration names, Router decisions, architecture IDs, provisional route labels, and automated scores are withheld. "
        "Use the frozen 0–8 common rubric and score every response independently. Keep annotator files separate and do not share one annotator's scores with another.\n\n"
        "For route annotation, each reviewer should independently complete one of the two blank routing files. Route options are rag_only, memory, ocean, both, none. "
        "Assess source relevance separately from route choice, and preserve uncertainty where evidence is incomplete.\n", encoding="utf-8")
    (ann_dir / "response_quality_instructions.md").write_text(
        "# Response quality annotation\n\n"
        "Score each response independently and do not infer its system configuration. The four common dimensions are 0–2 each, total 0–8: "
        "empathetic acknowledgment, current-message relevance, contextual grounding/consistency, and helpfulness/appropriateness. "
        "Use the supplied case-specific rubric and reference requirements. Separately score memory factuality, explicit style adaptation, irrelevant-history intrusion, unsupported personal assumptions, and contradictions where applicable. "
        "Do not reward verbosity or penalize omission of unnecessary context. These forms are blank; do not claim human agreement until independently completed files exist.\n", encoding="utf-8")


def route_key_inv(mapping: dict[str, str], case_id: str) -> str:
    return next(key for key, value in mapping.items() if value == case_id)


def cap_generation_and_router(system: Any) -> None:
    # Uniform, frozen output caps make the authorized API budget auditable.
    system.dialogue.llm.max_tokens = 1200
    completion_resource = system.router.client.chat.completions
    original_create = completion_resource.create
    def capped_router(*args, **kwargs):
        kwargs.setdefault("max_tokens", 500)
        return original_create(*args, **kwargs)
    completion_resource.create = capped_router


def prepare_system() -> tuple[Any, dict[str, Any]]:
    system = b3.system_init()
    cap_generation_and_router(system)
    state = {"active": None}
    b3.install_instrumentation(system, state)
    return system, state


def export_all(cases: list[dict[str, Any]], labels: list[dict[str, Any]],
               adjudications: list[dict[str, Any]], analysis: dict[str, Any]) -> dict[str, Any]:
    main = read_jsonl(MAIN_PATH); smoke = read_jsonl(SMOKE_PATH); scores = read_jsonl(JUDGE_PATH)
    api = read_jsonl(API_PATH)
    write_csv(OUT / "response_results.csv", main)
    write_csv(OUT / "smoke_responses.csv", smoke)
    write_csv(OUT / "api_calls.csv", api)
    write_csv(OUT / "automated_llm_judge_scores.csv", scores)
    # Compact per-case file is suitable for downstream plots; no secrets or prompt credentials are present.
    write_csv(OUT / "case_level_outcomes.csv", [
        {"case_id": r["case_id"], "scenario_group": r["scenario_group"], "configuration": r["config"],
         "response_id": _response_key(r), "response": r["response"],
         "route": route_from_flags(r.get("effective_context_sources", {})),
         "memory_activated": bool(r.get("effective_context_sources", {}).get("use_memory")),
         "ocean_activated": bool(r.get("effective_context_sources", {}).get("use_ocean")),
         "quality_score_0_8": next((s["common_total_0_8"] for s in scores if s["response_id"] == _response_key(r)), None),
         "input_tokens_all_components": r.get("total_api_input_tokens_including_router"),
         "output_tokens_all_components": r.get("total_api_output_tokens_including_router"),
         "context_tokens": r.get("total_retrieved_context_tokens_estimated"),
         "latency_seconds": r.get("latency_seconds", {}).get("end_to_end"),
         "estimated_api_cost_usd": r.get("estimated_api_cost_usd_all_components")}
        for r in main])
    # Preserve every annotation return, prompt hash, metadata, and adjudicator decision in machine-readable forms.
    p1 = read_jsonl(ANNOTATOR_1_PATH); p2 = read_jsonl(ANNOTATOR_2_PATH)
    write_json(OUT / "annotation_outputs_all.json", {"pass1": p1, "pass2": p2, "adjudication": adjudications})
    labels_by_id = {x["case_id"]: x for x in labels}
    adjud_by_id = {x["case_id"]: x["adjudication"] for x in adjudications}
    write_csv(OUT / "route_annotation_all_outputs_PRIVATE.csv", [
        {"case_id_private": c["case_id"], "provisional_expected_route": labels_by_id[c["case_id"]]["provisional_expected_route"],
         "pass1": json.dumps(next(x["annotation"] for x in p1 if x["case_id"] == c["case_id"]), ensure_ascii=False),
         "pass2": json.dumps(next(x["annotation"] for x in p2 if x["case_id"] == c["case_id"]), ensure_ascii=False),
         "adjudicated": json.dumps(adjud_by_id[c["case_id"]], ensure_ascii=False),
         "annotation_protocol": "automated LLM; not human"} for c in cases])

    freeze = read_json(OUT / "evaluation_protocol_freeze.json")
    source_ok = all((ROOT / relative).exists() and sha256(ROOT / relative) == expected
                    for relative, expected in freeze["source_sha256"].items())
    historical_ok = True
    for directory, expected_files in freeze["historical_result_file_hashes_private"].items():
        current_dir = ROOT / directory
        actual = {str(f.relative_to(current_dir)).replace("\\", "/"): sha256(f)
                  for f in sorted(current_dir.rglob("*")) if f.is_file()} if current_dir.exists() else {}
        historical_ok = historical_ok and actual == expected_files
    docs_ok = all((ROOT / path).exists() and sha256(ROOT / path) == digest
                  for path, digest in freeze["historical_phase3_report_hashes_private"].items())
    corpus = BACKEND / freeze["operational_rag_corpus"]["path"].replace("backend/", "", 1)
    corpus_count, corpus_hash = b3.tree_fingerprint(corpus)
    corpus_ok = corpus_count == freeze["operational_rag_corpus"]["file_count"] and corpus_hash == freeze["operational_rag_corpus"]["tree_sha256"]
    counts = Counter((x.get("condition"), x.get("config")) for x in main)
    expected_matrix = {("main", cfg): 240 for cfg in CONFIGS}
    matrix_ok = all(counts[k] == v for k, v in expected_matrix.items()) and len(main) == 1200
    total_api_cost = sum(float(x.get("estimated_cost_usd", 0)) for x in api)
    usage_by_kind = {}
    for kind in sorted({str(x.get("kind", "unknown")) for x in api}):
        subset = [x for x in api if x.get("kind") == kind]
        usage_by_kind[kind] = {"calls": len(subset), "input_tokens_reported_or_estimated": sum(int(x.get("input_tokens") or 0) for x in subset),
                               "output_tokens_reported_or_estimated": sum(int(x.get("output_tokens") or 0) for x in subset),
                               "estimated_cost_usd": sum(float(x.get("estimated_cost_usd", 0)) for x in subset),
                               "usage_missing_count": sum(not bool(x.get("usage_reported")) for x in subset)}
    metadata = {"study_id": read_json(MANIFEST_PATH)["study_id"], "completed_at_utc": now(),
                "configuration_count": len(CONFIGS), "final_response_count": len(main), "automated_judge_score_count": len(scores),
                "route_annotation_pass1_count": len(p1), "route_annotation_pass2_count": len(p2),
                "route_adjudication_count": len(adjudications), "human_annotations_received": 0,
                "budget_ceiling_usd": MAX_COST, "estimated_api_cost_usd": total_api_cost,
                "within_budget": total_api_cost <= MAX_COST, "api_usage_by_kind": usage_by_kind,
                "generation_requested_model": MODEL,
                "actual_generation_model_ids": sorted({str(v) for row in main for v in row.get("actual_generation_model_ids", []) if v}),
                "actual_judge_model_ids": sorted({str(x.get("judge_model_id")) for x in scores if x.get("judge_model_id")}),
                "instrumentation_note": "Provider token usage when supplied, otherwise local tokenizer estimates; pricing is a conservative estimate, not a provider invoice.",
                "source_hashes_match_freeze": source_ok, "historical_result_hashes_unchanged": historical_ok,
                "historical_phase3_report_hashes_unchanged": docs_ok, "operational_rag_corpus_unchanged": corpus_ok,
                "complete_five_arm_matrix": matrix_ok,
                "router_v2_arm_executed": False, "human_annotation_claims": False,
                "cost_source": "https://developers.openai.com/api/docs/pricing?latest-pricing-expanded=true",
                "exported_at_utc": now()}
    write_json(OUT / "evaluation_metadata.json", metadata)
    write_csv(OUT / "evaluation_metadata.csv", [{"field": k, "value": json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v}
                                                 for k, v in metadata.items()])
    integrity = {"source_hashes_match_freeze": source_ok, "historical_result_hashes_unchanged": historical_ok,
                 "historical_phase3_report_hashes_unchanged": docs_ok, "complete_five_arm_matrix": matrix_ok,
                 "route_passes_and_adjudication_complete": len(p1) == len(p2) == len(adjudications) == 240,
                 "all_blinded_quality_scores_complete": len(scores) == 1200,
                 "total_api_cost_within_ceiling": total_api_cost <= MAX_COST,
                 "api_usage_by_kind": usage_by_kind, "final_api_cost_estimate_usd": total_api_cost,
                 "checked_at_utc": now()}
    write_json(OUT / "integrity_and_budget_checks.json", integrity)
    write_csv(OUT / "integrity_and_budget_checks.csv", [{"check": k, "value": json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v}
                                                        for k, v in integrity.items()])
    if not all([source_ok, historical_ok, docs_ok, corpus_ok, matrix_ok, metadata["within_budget"],
                len(p1) == len(p2) == len(adjudications) == 240, len(scores) == 1200]):
        raise RuntimeError("Final integrity check failed; inspect integrity_and_budget_checks.json")
    create_human_packages(cases, labels, main)
    return metadata


def write_reports(analysis: dict[str, Any], metadata: dict[str, Any]) -> None:
    docs = ROOT / "docs/revision/phase_3"
    docs.mkdir(parents=True, exist_ok=True)
    q = analysis["response_quality_by_configuration"]
    qs = {x["configuration"]: x for x in q}
    routes = {x["configuration"]: x for x in analysis["routing_metrics_by_configuration"]}
    comparisons = analysis["primary_quality_paired_comparisons"]
    route_lines = ["| Configuration | Exact route | Acceptable route | Macro-F1 | Memory FP/FN | OCEAN FP/FN | Both coverage |",
                   "|---|---:|---:|---:|---:|---:|---:|"]
    for cfg in CONFIGS:
        r = routes[cfg]
        m = r["source_activation"]["memory"]; o = r["source_activation"]["ocean"]
        both = "n/a" if r["both_source_coverage_rate"] is None else f"{r['both_source_coverage_rate']:.3f} ({r['both_source_coverage_n']}/{r['both_required_n']})"
        route_lines.append(f"| {cfg} | {r['exact_route_accuracy']:.3f} | {r['acceptable_route_accuracy']:.3f} | {r['macro_f1_four_routes']:.3f} | {m['fp']}/{m['fn']} | {o['fp']}/{o['fn']} | {both} |")
    quality_lines = ["| Configuration | Mean score (0–8) | SD | Score ≥6 | Memory factuality | Style adaptation | Mean provider input tokens | Mean provider output tokens | Mean end-to-end latency (s) | Mean estimated cost/response |",
                     "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    eff = {x["configuration"]: x for x in analysis["efficiency_by_configuration"]}
    for cfg in CONFIGS:
        s = qs[cfg]; e = eff[cfg]
        fmt = lambda x: "n/a" if x is None else f"{x:.3f}"
        quality_lines.append(f"| {cfg} | {fmt(s['mean_0_8'])} | {fmt(s['sd_0_8'])} | {fmt(s['score_ge_6_rate'])} | {fmt(s['memory_factuality_mean_0_2'])} | {fmt(s['style_adaptation_mean_0_2'])} | {fmt(e['mean_total_api_input_tokens_including_router'])} | {fmt(e['mean_total_api_output_tokens_including_router'])} | {fmt(e['mean_latency_end_to_end_seconds'])} | {fmt(e['mean_estimated_api_cost_usd_all_components'])} |")
    comp_lines = ["| Contrast (Agentic minus fixed) | Mean difference | Paired bootstrap 95% CI | Wilcoxon p | Holm p | McNemar p (score ≥6) |",
                  "|---|---:|---:|---:|---:|---:|"]
    binary_map = {x["contrast"]: x for x in analysis["binary_quality_mcnemar_family"]}
    for x in comparisons:
        b = binary_map[x["contrast"]]
        comp_lines.append(f"| {x['contrast']} | {x['mean_difference']:.3f} | [{x['ci95_low']:.3f}, {x['ci95_high']:.3f}] | {x['wilcoxon_p']:.4g} | {x['holm_adjusted_p']:.4g} | {b['holm_adjusted_p']:.4g} |")
    agreement = read_json(OUT / "route_agreement_statistics.json")
    agree_lines = ["| Field | Raw agreement | Cohen’s κ |", "|---|---:|---:|"]
    for key, value in agreement["agreement_by_field"].items():
        agree_lines.append(f"| {key} | {value['raw_agreement']:.3f} | {value['cohen_kappa']:.3f} |")
    total_cost = metadata["estimated_api_cost_usd"]
    report08 = f"""# Phase 3D — Independent 240-Case Router v1 Holdout Evaluation

## Scope and frozen protocol

This evaluation used a newly authored, frozen 240-case synthetic holdout, with 60 cases in each scenario group: self-contained turns with available history (A), Memory-dependent turns (B), communication-style adaptation (C), and mixed Memory/OCEAN turns (D). At least 60 cases were tagged ambiguous/difficult before generation. The holdout contains incomplete and missing profiles, contradictory or uncertain historical evidence, distractor history, and cases requiring both secondary sources. Gold route labels and case-specific reference checks were kept outside the runtime dataset.

The user explicitly narrowed this run to five configurations: RAG, RAG+Memory, RAG+OCEAN, Full pipeline, and Agentic (Router v1). The Agentic v2 arm was excluded. The experiment therefore cannot establish whether v2 improves routing or response quality. The frozen dataset hashes are recorded in `evaluation_protocol_freeze.json`; the two annotation prompt passes, adjudication prompt, existing quality rubric, output ceilings, and statistical plan were frozen before any API request.

All five configurations used the same case histories, controlled profiles, production safety path, Dialogue prompts, operational RAG corpus, and production GraphMemory retrieval. Agentic v1 invoked the production Router; fixed configurations bypassed routing and supplied fixed source flags. This is the intended experimental architecture contrast. No BM25 or GraphMemory redesign was introduced. GPT model family requested: `{MODEL}`. Generation/Router output ceilings were 1,200/500 tokens and were identical across arms; evaluation calls used a 600-token output ceiling.

## Automated annotations and blinding

Two separate stateless route annotation passes were run on randomized, anonymized case orders. Annotators received the conversation, current message, emotion, available profile, and explicit communication preference only. They did not receive provisional labels, scenario-group codes, system routes, generated responses, or quality scores. A third stateless LLM adjudication pass reviewed both annotations and the case for all 240 cases. All actual outputs, prompt hashes, model metadata, and token/cost records are in the results directory.

Response-quality evaluation was also automated LLM judging, not human annotation. Each of the 1,200 final responses was judged in its own stateless call in a randomized response order. The prompt exposed only the conversation, current message, permitted reference requirements, frozen rubric, and one candidate response. It omitted configuration names, architecture IDs, Router decisions, route labels, and previous scores. It reused the original frozen 0–8 rubric: four common dimensions scored 0–2, plus separate grounding/factuality, style-adaptation, irrelevant-history, unsupported-assumption, and contradiction checks.

Passes and judges shared the same `gpt-4o-mini` model family/provider. The requests were stateless and separately blinded, but shared model weights and provider behavior can correlate outputs. Agreement is therefore repeated-model agreement, not human inter-rater reliability. No human score or agreement statistic is claimed. Blank independent human review forms for 40 stratified cases and 200 anonymized responses are prepared in `human_annotation_package/`.

## Routing results against provisional researcher labels

{chr(10).join(route_lines)}

Per-source precision, recall, F1, false-positive counts (unnecessary activation), and false-negative counts (missed relevant activation) are in `route_metrics_by_configuration.csv`. Exact and acceptable route outcomes use the provisional researcher labels; these are not independently validated human gold labels. Macro-F1 covers the four route classes including `both`. For 36 provisional both-required cases, full coverage is reported separately because production Router v1 is constrained to at most one secondary source.

### Automated annotation agreement

{chr(10).join(agree_lines)}

The table reports agreement calculated from the actual two pass outputs. Ordinal relevance ratings are treated as categorical for Cohen’s κ. See `route_agreement_statistics.json` for per-group agreement and the route confusion matrix. Adjudicated labels and the case-level reconciliation are exported separately. Alignment with provisional labels is explicitly descriptive, not independent validation.

## Response quality and paired comparisons

{chr(10).join(quality_lines)}

{chr(10).join(comp_lines)}

Primary comparisons are paired by case: Agentic v1 versus each of the four fixed configurations. Mean differences, 95% paired bootstrap intervals (10,000 resamples; seed 42), two-sided Wilcoxon signed-rank p-values, and Holm-adjusted p-values across the four primary contrasts are reported. The score ≥6 exact McNemar tests form a separate Holm family. A non-significant contrast is not evidence of equivalence. Grounding, Memory factuality, contradiction, and communication-style adaptation are separately scored by the same blinded automated judge; these measures do not replace the common 0–8 rubric.

## Context, tokens, latency, and cost

Retrieved RAG/Memory/OCEAN context token estimates are included per response. API token totals include generation, embedding, and Router overhead. Provider usage is used when returned; otherwise the runner uses local tokenizer estimates and marks those calls. Latency separates retrieval, Memory, embedding, Router, generation, and end-to-end. API costs are estimates from conservative rates, not invoice amounts. Total logged estimated cost: **${total_cost:.4f} / $5.00**. Detailed call-level entries and the smoke projection are in `api_calls.csv` and `smoke_cost_projection.json`.

## Limitations and interpretation

The dataset is synthetic and researcher-authored; labels are provisional and the source-ordered retention rule was fixed before outcomes. The LLM annotation/adjudication/judging process is not human annotation, and shared-model agreement cannot demonstrate annotator reliability. Results from one generation/judging model family may not generalize to other models or real conversations. Safety handling can suppress requested fixed sources. Token usage may include local estimates where provider usage was not exposed. The five-arm scope has no v2 responses and therefore cannot support a v1-versus-v2 claim.

Routing accuracy does not by itself prove response-quality improvement or context-overload mitigation. No context-overload intervention was part of this 240-case five-arm protocol. No production change or manuscript edit was made.

## Artifacts

Machine-readable results, raw response checkpoints, two annotation matrices, adjudications, judge scores, agreement statistics, paired tests, route metrics, cost/token/latency tables, and integrity checks are saved under `backend/evaluate/benchmark/results/b3_router_v2_holdout/`.
"""
    (docs / "08_router_v2_evaluation_report.md").write_text(report08, encoding="utf-8")

    report09 = f"""# Router v1 and Fixed-Context Comparison

## Scope

The active study executed five arms on the same 240 frozen cases: RAG, RAG+Memory, RAG+OCEAN, Full pipeline, and Agentic (production Router v1). Per the user's explicit scope clarification, Agentic v2 was excluded from paid evaluation. The title of the requested deliverable is retained, but this is not a direct v1-versus-v2 performance comparison.

## Fixed-context and v1 outcomes

{chr(10).join(route_lines)}

{chr(10).join(quality_lines)}

{chr(10).join(comp_lines)}

These are paired estimates against each fixed configuration, not unpaired averages. Full pipeline activates both secondaries by design subject to safety gating; v1 chooses at most one secondary. Per-case results, source activation metrics, confidence intervals, Holm-adjusted tests, and efficiency contrasts are in the result CSV/JSON artifacts. The protocol does not establish that a statistically detectable routing difference yields a response-quality difference.

## What can be concluded about v2

Nothing about v2's end-to-end quality or context efficiency is estimated in this run: it has zero evaluated responses. The isolated v2 implementation and its prior development tests remain preserved, but those tests are not a substitute for this holdout comparison. Do not use this report to claim v2 is better, worse, safer, cheaper, or ready to replace v1.

The next valid v1-v2 comparison requires a separately authorized and budgeted run with v1 and v2 on the same frozen holdout, identical generation prompts, safety policy, RAG corpus, GraphMemory retrieval, and blinded scoring, with router overhead counted. This report does not retune v1 or v2 and does not change deployed architecture.
"""
    (docs / "09_router_v1_v2_comparison.md").write_text(report09, encoding="utf-8")

    report10 = f"""# Final Architecture Recommendation — Phase 3D

## Recommendation

Keep Router v1 as the only evaluated Agentic router in the revised experimental account. Do not adopt or present Router v2 as validated by Phase 3D. This recommendation is about evidence status: the user's clarified five-arm scope excluded v2, so no end-to-end v2 score exists. A decision to replace v1 with v2 requires an additional frozen, paired evaluation.

## Findings that this study supports

- **Does v2 improve routing?** Not measured in this run. We cannot answer yes or no.
- **Does v2 improve response quality?** Not measured. v2 received no final-generation or judge calls.
- **Does v2 reduce unnecessary context?** Not measured. The measured activation errors belong to v1 and fixed controls only.
- **Does Router overhead offset efficiency?** The study measures v1 Router calls, tokens, latency, and estimated cost against fixed configurations. Those estimates in `efficiency_by_configuration.csv` describe v1, not v2.
- **Should v2 replace v1 in the manuscript?** No replacement claim is supported. Keep v1 as the evaluated architecture and describe v2 only as an isolated development candidate if it is mentioned at all.

## Re-evaluation needed before adopting v2

If v2 is later adopted, rerun every result whose treatment includes routing or context selection: this five-arm 240-case comparison, the original B3 route-conformance results if interpreted as production-router evidence, Phase 3 v1 end-to-end quality/context analyses, and any overload/efficiency claim affected by selected context. B1 and B2 fixed-system results remain historical for their original configurations, but manuscript claims attributing their outcomes to an adopted routed architecture must be re-evaluated or qualified. Preserve the original files and report versions; do not overwrite them.

## Manuscript sections needing revision if a future v2 evaluation changes the architecture

Review the abstract and contributions; system/architecture description; router policy and context-source constraints; evaluation design and annotation protocol; results and statistical analysis; cost/latency reporting; limitations; and discussion/conclusion. Include model-based annotation limitations and distinguish route metrics from downstream response quality. The manuscript itself was not edited in this task.

## Unresolved reviewer requirements

1. Human independent route annotation and adjudication remain unavailable. The current pass agreement is automated shared-model agreement, not human reliability.
2. Human blinded response-quality ratings and human inter-rater agreement remain unavailable; blank packages are prepared.
3. Independent validation of synthetic route labels remains unresolved.
4. Direct v1-versus-v2 end-to-end comparison is unresolved because v2 was excluded by the clarified scope.
5. A direct test of context-overload mitigation is not part of this run; selected-context reduction alone would not establish mitigation.
6. External invoice-grade cost and replication on another generation/judge model remain outstanding.

## Decision summary

The data in this report can characterize Router v1 versus four fixed context controls. It cannot establish whether v2 improves routing, response quality, unnecessary activation, or net efficiency. Keep v2 out of the production architecture and avoid manuscript claims that require those unmeasured outcomes.
"""
    (docs / "10_final_architecture_recommendation.md").write_text(report10, encoding="utf-8")

    report11 = f"""# Phase 3D Router Holdout Runbook

## Frozen study files

- Runtime dataset: `backend/evaluate/benchmark/results/b3_router_v2_holdout/frozen_cases.json`
- Provisional labels (private): `provisional_labels_private.json`
- Frozen protocol: `frozen_protocol_and_manifest.json`
- Pre-call runner, source, prompt, and human subset hashes: `evaluation_protocol_freeze.json`
- Runner: `backend/evaluate/benchmark/run_b3_router_v1_240.py`

The user-authorized matrix contains five arms and 240 cases (1,200 final responses). Agentic v2 is excluded. Do not edit the frozen dataset, source prompts, safety settings, route thresholds, statistical plan, or rubric after API calls begin. All source hashes are checked at finalization.

## Reproduction sequence

Run from the repository root in the configured Python environment. The runner reads backend `.env` for API and Neo4j access without printing credentials.

```powershell
python backend/evaluate/benchmark/run_b3_router_v1_240.py --preflight --freeze
python backend/evaluate/benchmark/run_b3_router_v1_240.py --annotate
python backend/evaluate/benchmark/run_b3_router_v1_240.py --smoke
python backend/evaluate/benchmark/run_b3_router_v1_240.py --run-main
python backend/evaluate/benchmark/run_b3_router_v1_240.py --judge
python backend/evaluate/benchmark/run_b3_router_v1_240.py --analyze
```

`--preflight --freeze` validates hashes, counts, label isolation, corpus path, required environment variables, and freezes the prompt/statistics/source bundle plus the 40-case human-review subset before any API request. `--annotate` runs two separate stateless blinded passes and a third all-case adjudication pass, checkpointing after every case. `--smoke` generates four frozen cases through all five arms (20 outputs), then saves cost extrapolation. The full matrix is blocked if the conservative projection including judging exceeds USD 5. `--run-main` checkpoints each response in JSONL and releases cost reserve as rows complete. `--judge` randomizes all 1,200 responses, scores each independently, and checkpoints every judgment. `--analyze` exports CSV/JSON results, agreement, adjudicated labels, paired tests, human packages, and integrity metadata.

## Budget and recovery

Conservative accounting rates are USD 0.25/M input tokens, USD 1.00/M output tokens, and USD 0.02/M embedding tokens. The pre-call static estimate is USD {STATIC_BUDGET_PLAN['total_usd']:.4f}, including a bounded-retry reserve; smoke-observed extrapolation is an additional gate before final generation. The cap applies across annotation, adjudication, smoke, generation, routing, embeddings, judging, and retries. Output ceilings are 600 tokens for annotation/judging, 500 for Router, and 1,200 for Dialogue generation. A pre-call reserve guard checks current usage, current-call allowance, and remaining planned work. If projected cost exceeds USD 5, the runner stops before the next paid request. The saved estimate is not an invoice; calls with missing provider token metadata are locally estimated.

All stages resume from JSONL checkpoints and skip completed IDs. Inspect `api_calls.jsonl`, `smoke_cost_projection.json`, and `integrity_and_budget_checks.json` before resuming. Do not manually alter checkpoint rows. If a provider call fails, preserve outputs and rerun only that stage; do not change prompts or architecture. Avoid concurrent runs because each uses a shared Neo4j benchmark namespace prefix.

## Blinding and outputs

Annotators and judge requests receive no provisional route labels, configuration names, Router decisions, architecture identifiers, or previous scores. API calls share the same model family and provider; write-ups must identify agreement as automated repeated-model agreement, not human inter-rater reliability. Optional blank human forms and the anonymized 200-response subset are under `human_annotation_package/`; private mapping keys remain outside that folder.

## Cleanup and safeguards

The runner stores benchmark nodes under a unique `bench_b3v1h240_20261213_` namespace and cleans that namespace after each case and at system shutdown. It uses the existing operational RAG corpus and GraphMemory path; it does not use BM25, modify production architecture, edit the manuscript, overwrite B1/B2/Phase 3 v1 outputs, commit, or push. Verify final source hashes, historical output hashes, the 1,200-response matrix, 1,200 judge rows, three 240-case annotation outputs, and total estimated cost before citing results.
"""
    (docs / "11_router_v2_runbook.md").write_text(report11, encoding="utf-8")


def main() -> None:
    global FUTURE_RESERVE_USD
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--annotate", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--run-main", action="store_true")
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--analyze", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    configure_helpers()
    load_dotenv(BACKEND / ".env", override=True)
    cases, labels = load_data()
    if args.preflight or args.freeze:
        report = offline_validate(freeze=bool(args.freeze))
        print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.annotate:
        if not (OUT / "evaluation_protocol_freeze.json").exists():
            raise RuntimeError("Freeze the complete protocol and run offline preflight before annotation calls.")
        # Reserve USD 3.85 for smoke, all final generation, Router/embeddings and all blinded judgments.
        FUTURE_RESERVE_USD = 3.85
        pass1 = run_annotation_pass(cases, 1)
        pass2 = run_annotation_pass(cases, 2)
        adj = run_adjudication(cases, pass1, pass2)
        agree = compute_agreement(cases, pass1, pass2, adj)
        if not (len(pass1) == len(pass2) == len(adj) == 240):
            raise RuntimeError("Annotation stage incomplete; outputs are checkpointed for a safe resume.")
        print(f"Three blinded LLM annotation outputs complete; pass-1/pass-2 route agreement={agree['agreement_by_field']['preferred_route']['raw_agreement']:.3f}; estimated spend=${total_cost():.4f}")
    if args.smoke:
        if not all(path.exists() for path in (ANNOTATOR_1_PATH, ANNOTATOR_2_PATH, ADJUDICATION_PATH)):
            raise RuntimeError("Complete both route passes and adjudication before smoke generation.")
        FUTURE_RESERVE_USD = 3.85
        smoke = run_smoke(cases)
        projection = smoke_projection(smoke)
        print(json.dumps(projection, indent=2, ensure_ascii=False))
        if not projection["within_budget"]:
            raise RuntimeError("Projected full run exceeds USD 5. No final-matrix calls were started.")
    if args.run_main:
        projection_path = OUT / "smoke_cost_projection.json"
        if not projection_path.exists(): raise RuntimeError("A complete smoke test and budget projection are required.")
        projection = read_json(projection_path)
        run_main(cases, projection)
    if args.judge:
        run_quality_judge(cases, labels)
    if args.analyze:
        pass1, pass2, adj = read_jsonl(ANNOTATOR_1_PATH), read_jsonl(ANNOTATOR_2_PATH), read_jsonl(ADJUDICATION_PATH)
        agreement = compute_agreement(cases, pass1, pass2, adj)
        final_analysis = analyze(read_jsonl(MAIN_PATH), read_jsonl(JUDGE_PATH), cases, labels, adj)
        metadata = export_all(cases, labels, adj, final_analysis)
        
        # Final reports are written by the dedicated B3 expanded report builder.
        pass
        print(f"Analysis and report artifacts complete. Estimated API cost=${metadata['estimated_api_cost_usd']:.4f}; human ratings received=0.")


if __name__ == "__main__":
    main()



