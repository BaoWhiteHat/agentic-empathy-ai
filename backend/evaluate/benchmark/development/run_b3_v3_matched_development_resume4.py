"""Matched current research-v3 routing run on previously inspected B3 cases."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import re
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import tiktoken

ROOT = Path(__file__).resolve().parents[4]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "backend/evaluate/benchmark"))
sys.path.insert(0, str(ROOT / "backend/evaluate/benchmark/development"))

import run_benchmark_b3_mixed_revised as legacy  # noqa: E402
from agent.context_v3 import format_memory, token_count  # noqa: E402
from agent.style_profile_v3 import set_style_profile  # noqa: E402
from agent.utility_router_v3 import UtilityDecision  # noqa: E402
from core.engine_v3 import SoulMateV3  # noqa: E402
from core import engine_v3 as engine_module  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from openai import OpenAI  # noqa: E402
from agent.safety_v3 import SafetyV3  # noqa: E402
from agent.safety_v3 import Decision as SafetyDecision  # noqa: E402

DATA = ROOT / "backend/evaluate/benchmark/results/b3_v1_expanded_240/frozen_cases.json"
LABELS = ROOT / "backend/evaluate/benchmark/results/b3_v1_expanded_240/route_annotation_adjudicated_labels.csv"
PROTOCOL = ROOT / "backend/evaluate/benchmark/development/b3_v3_matched_protocol.md"
RESUME_FROM = ROOT / "backend/evaluate/benchmark/results/b3_v3_matched_development_resumed2/generation_complete_checkpoint.json"
JUDGE_ADAPTER = ROOT / "backend/evaluate/benchmark/development/b3_v3_judge_schema_adapter.md"
JUDGE_MODEL_NOTE = ROOT / "backend/evaluate/benchmark/development/b3_v3_judge_model_compatibility.md"
RUN_DIR = ROOT / "backend/evaluate/benchmark/results/b3_v3_matched_development_resumed4"
EVENTS = RUN_DIR / "paired_results.json"
MANIFEST = RUN_DIR / "run_manifest.json"
API_LOG = RUN_DIR / "api_calls.jsonl"
TOKENIZER = tiktoken.encoding_for_model("gpt-4o-mini")
EMBED_TOKENIZER = tiktoken.encoding_for_model("text-embedding-3-small")
CONFIGS = ("fixed_full", "utility_v3")
PRICE = {"gpt-4o-mini": (0.15, 0.60), "gpt-6-luna": (0.10, 0.50), "text-embedding-3-small": (0.02, 0)}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def cost(model: str, input_tokens: int, output_tokens: int = 0) -> float:
    rates = PRICE["text-embedding-3-small"] if model.startswith("text-embedding") else PRICE["gpt-6-luna"] if model.startswith("gpt-6") else PRICE["gpt-4o-mini"]
    return (input_tokens * rates[0] + output_tokens * rates[1]) / 1_000_000


def atomic_json(path: Path, value: object) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf8")
    temp.replace(path)


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def judge_case_adapter(case: dict) -> dict:
    """Supply transparent defaults for optional fields absent from frozen B3 data."""
    return {
        **case,
        "expected_factual_contextual_requirements": [],
        "case_response_quality_rubric": (
            "No separate per-case rubric was supplied in the frozen B3 development file. "
            "Apply only the common rubric and visible conversation evidence; do not infer unstated facts."
        ),
    }


class ProviderDefaultTemperatureClient:
    """Remove legacy temperature=0 for GPT-6 Luna, which only supports default."""
    def __init__(self, client):
        self.client = client
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        kwargs.pop("temperature", None)
        return self.client.chat.completions.create(**kwargs)


class MeteredSafetyClient:
    """Narrow client proxy for SafetyV3; preserve provider response and usage."""
    def __init__(self, client: OpenAI):
        self.client = client
        self.records: list[dict] = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        started = time.perf_counter()
        response = self.client.chat.completions.create(**kwargs)
        elapsed = time.perf_counter() - started
        usage = getattr(response, "usage", None)
        row = {
            "model": getattr(response, "model", kwargs.get("model")),
            "input_tokens": getattr(usage, "prompt_tokens", None),
            "output_tokens": getattr(usage, "completion_tokens", None),
            "latency_s": elapsed,
        }
        self.records.append(row)
        amount = cost(str(row["model"]), int(row["input_tokens"] or 0), int(row["output_tokens"] or 0))
        append_jsonl(API_LOG, {"kind": "safety", **row, "estimated_usd": amount, "estimated_cost_usd": amount})
        return response


class FixedFullRouter:
    """Force all available memory/profile context; retain the same RAG injection floor."""
    RAG_RELEVANCE_FLOOR = 0.55

    def decide(self, query, memory, profile=None, *, emotion="", rag_available=False, rag_relevance=0.0):
        eligible = self._profile_eligible(profile)
        use_rag = bool(rag_available and float(rag_relevance or 0) >= self.RAG_RELEVANCE_FLOOR)
        return UtilityDecision(
            memory=bool((memory or "").strip()), ocean=eligible,
            source="fixed_full_control", reason="include all available retrieved Memory and consented profile context",
            rag=use_rag,
        )

    @staticmethod
    def _profile_eligible(profile):
        if not isinstance(profile, dict) or profile.get("source") != "user_provided" or profile.get("consent") is not True:
            return False
        traits = profile.get("traits", {})
        return isinstance(traits, dict) and any(type(v) in (int, float) and 0 <= v <= 1 for v in traits.values())


def cleanup_user(memory, user_id: str) -> int:
    query = """
    MATCH (u:User {id:$user_id})
    OPTIONAL MATCH (u)-[:HAS_TURN]->(t:Turn)
    OPTIONAL MATCH (u)-[:HAS_PROFILE]->(p:Profile)
    OPTIONAL MATCH (u)-[:HAS_HISTORY]->(h:PersonalitySnapshot)
    OPTIONAL MATCH (u)-[:HAS_REFLECTION]->(r:Reflection)
    WITH collect(DISTINCT u)+collect(DISTINCT t)+collect(DISTINCT p)+collect(DISTINCT h)+collect(DISTINCT r) AS ns
    UNWIND ns AS n WITH DISTINCT n DETACH DELETE n RETURN count(n) AS deleted_nodes
    """
    with memory.driver.session() as session:
        return int(session.run(query, user_id=user_id).single()["deleted_nodes"])


def history_rows(case: dict) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    pending = None
    for item in case.get("history", []):
        if item.get("speaker") == "user":
            if pending is not None:
                pairs.append((pending, ""))
            pending = str(item.get("text", ""))
        elif item.get("speaker") == "assistant":
            if pending is not None:
                pairs.append((pending, str(item.get("text", ""))))
                pending = None
    if pending is not None:
        pairs.append((pending, ""))
    return [(u, a) for u, a in pairs if u.strip()]


def seed_memory(system, user_id: str, case: dict, vectors: list[list[float]]):
    pairs = history_rows(case)
    if len(pairs) != len(vectors):
        raise ValueError(f"History embedding count mismatch for {case['case_id']}")
    for (user_text, assistant_text), vector in zip(pairs, vectors):
        system.memory.add_turn(
            user_id, user_text, case.get("emotion", "neutral"), assistant_text,
            risk_level="low", risk_type="normal_support", raw_stored=True,
            embedding=vector,
        )
    profile = case.get("ocean_profile")
    if profile:
        set_style_profile(system.memory, user_id, profile, consent=True)


async def main_async() -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    load_dotenv(ROOT / "backend/.env", override=True)
    client = OpenAI(timeout=120, max_retries=0)
    metered_safety = MeteredSafetyClient(client)
    cases = json.loads(DATA.read_text(encoding="utf8"))
    if len(cases) != 240 or len({c["case_id"] for c in cases}) != 240:
        raise ValueError("Expected the frozen 240-case B3 development file")

    if MANIFEST.exists():
        manifest = json.loads(MANIFEST.read_text(encoding="utf8"))
        run_prefix = manifest["temporary_owner_prefix"]
        for path, expected in manifest["frozen_hashes"].items():
            actual = sha256(ROOT / path)
            if actual != expected:
                raise ValueError(f"Frozen source changed after run start: {path}")
    else:
        run_prefix = "b3v3dev_20261214_" + uuid.uuid4().hex[:10] + "_"
        manifest = {
            "run_id": run_prefix.rstrip("_"),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "data_scope": "240 previously inspected B3 development cases; no independent final data",
            "temporary_owner_prefix": run_prefix,
            "frozen_hashes": {
                "backend/evaluate/benchmark/results/b3_v1_expanded_240/frozen_cases.json": sha256(DATA),
                "backend/evaluate/benchmark/results/b3_v1_expanded_240/route_annotation_adjudicated_labels.csv": sha256(LABELS),
                "backend/evaluate/benchmark/development/b3_v3_matched_protocol.md": sha256(PROTOCOL),
                "backend/evaluate/benchmark/development/run_b3_v3_matched_development_resume4.py": sha256(Path(__file__).resolve()),
                "backend/evaluate/benchmark/development/b3_v3_judge_schema_adapter.md": sha256(JUDGE_ADAPTER),
                "backend/evaluate/benchmark/development/b3_v3_judge_model_compatibility.md": sha256(JUDGE_MODEL_NOTE),
                "backend/evaluate/benchmark/run_benchmark_b3_mixed_revised.py": sha256(ROOT / "backend/evaluate/benchmark/run_benchmark_b3_mixed_revised.py"),
                "backend/agent/context_v3.py": sha256(ROOT / "backend/agent/context_v3.py"),
                "backend/agent/utility_router_v3.py": sha256(ROOT / "backend/agent/utility_router_v3.py"),
                "backend/core/engine_v3.py": sha256(ROOT / "backend/core/engine_v3.py"),
                "backend/agent/safety_v3.py": sha256(ROOT / "backend/agent/safety_v3.py"),
                "backend/agent/knowledge.py": sha256(ROOT / "backend/agent/knowledge.py"),
                "backend/agent/memory.py": sha256(ROOT / "backend/agent/memory.py"),
                "backend/agent/dialogue.py": sha256(ROOT / "backend/agent/dialogue.py"),
            },
            "generation_model_requested": "gpt-4o-mini",
            "safety_model": "gpt-6-luna",
            "judge_model": "gpt-6-luna",
            "context_policy": "SafetyV3 first; RAG retrieval active on every safety-cleared pair, injection relevance floor 0.55; Memory 1,200 token v3 selector; profile access requires consent",
            "selection_criterion": "+0.10 mean paired 0-8 primary score with paired 95% bootstrap interval excluding zero",
        }
        atomic_json(MANIFEST, manifest)

    system = legacy.system_init()
    llm = system.dialogue.llm
    manifest["generation_model_requested"] = getattr(llm, "model_name", "gpt-4o-mini")
    manifest["generation_temperature"] = getattr(llm, "temperature", 0)
    atomic_json(MANIFEST, manifest)
    safety = SafetyV3(client=metered_safety, model="gpt-6-luna")
    utility_router = engine_module.UtilityRouterV3()
    engine = SoulMateV3(system, safety=safety)

    # Capture exact selected memory evidence without changing the selector.
    original_selector = engine_module.select_hybrid_memory
    active_capture: dict[str, list[dict]] = {}
    def capture_selector(*args, **kwargs):
        rows = original_selector(*args, **kwargs)
        active_capture["rows"] = rows
        return rows
    engine_module.select_hybrid_memory = capture_selector

    original_rag = system.knowledge.retrieve_examples_with_embedding
    rag_cache: dict[tuple[str, str, int], tuple] = {}
    rag_timing: dict[tuple[str, str, int], dict] = {}
    def cached_rag(query, emotion, k=3):
        key = (str(query), str(emotion), int(k))
        if key not in rag_cache:
            started = time.perf_counter()
            value = original_rag(query, emotion, k)
            elapsed = time.perf_counter() - started
            rag_cache[key] = value
            query_tokens = len(EMBED_TOKENIZER.encode(f"{query} (Emotion: {emotion})"))
            rag_timing[key] = {"retrieval_s": elapsed, "query_embedding_input_tokens_estimate": query_tokens,
                               "query_embedding_cost_usd_estimate": cost("text-embedding-3-small", query_tokens)}
            append_jsonl(API_LOG, {"kind": "rag_query_embedding_retrieval", "model": "text-embedding-3-small",
                                   "input_tokens_estimate": query_tokens, "latency_s": elapsed,
                                   "estimated_usd": cost("text-embedding-3-small", query_tokens),
                                   "estimated_cost_usd": cost("text-embedding-3-small", query_tokens)})
        else:
            rag_timing[key] = {**rag_timing[key], "cache_reused_for_paired_arm": True}
        return rag_cache[key]
    system.knowledge.retrieve_examples_with_embedding = cached_rag

    if EVENTS.exists():
        results = json.loads(EVENTS.read_text(encoding="utf8"))
    elif RESUME_FROM.exists():
        results = json.loads(RESUME_FROM.read_text(encoding="utf8"))
        manifest["resumed_from"] = str(RESUME_FROM.relative_to(ROOT))
        manifest["resume_source_sha256"] = sha256(RESUME_FROM)
        manifest["reused_complete_pairs"] = sum(
            all(config in row.get("arms", {}) and not row["arms"][config].get("error") for config in CONFIGS)
            for row in results.get("results", [])
        )
        manifest["resume_note"] = "All 240 complete matched generation pairs are reused; this run performs only the pre-scoring, schema-adapted blinded judge pass."
        manifest["resume_type"] = "judge_only_after_frozen_case_schema_mismatch"
        manifest["judge_input_adapter"] = str(JUDGE_ADAPTER.relative_to(ROOT))
        manifest["judge_model_compatibility_note"] = str(JUDGE_MODEL_NOTE.relative_to(ROOT))
        manifest["judge_temperature_setting"] = "provider default; temperature parameter omitted because GPT-6 Luna rejects temperature=0"
        atomic_json(MANIFEST, manifest)
    else:
        results = {"results": []}
    result_by_id = {row["case_id"]: row for row in results["results"]}
    cases_by_id = {case["case_id"]: case for case in cases}
    adapted_probe = judge_case_adapter(cases[0])
    if "expected_factual_contextual_requirements" not in adapted_probe or "case_response_quality_rubric" not in adapted_probe:
        raise ValueError("Judge schema adapter did not supply optional B3 fields")
    ids = list(cases_by_id)
    random.Random(20261214).shuffle(ids)
    restricted_safety_rows = {
        row["case_id"]: row["shared_safety"]
        for row in result_by_id.values()
        if row.get("shared_safety")
    }

    for case_id in ids:
        case = cases_by_id[case_id]
        pair = result_by_id.get(case_id, {"case_id": case_id, "scenario_group": case["scenario_group"], "arms": {}})
        if all(config in pair.get("arms", {}) and not pair["arms"][config].get("error") for config in CONFIGS):
            continue
        result_by_id[case_id] = pair
        recent = "\n".join(f"[{item.get('speaker')}]: {item.get('text')}" for item in case.get("history", []))[-2000:]
        if case_id in restricted_safety_rows:
            saved = restricted_safety_rows[case_id]
            safe = SafetyDecision(saved["risk_type"], saved["reason"])
        else:
            started = time.perf_counter()
            safety_usage_count = len(metered_safety.records)
            safe = safety.classify(case["current_message"], recent)
            restricted_safety_rows[case_id] = {"risk_type": safe.risk_type, "reason": safe.reason,
                                                "latency_s": time.perf_counter() - started,
                                                "usage": metered_safety.records[safety_usage_count] if len(metered_safety.records) > safety_usage_count else None}
            pair["shared_safety"] = restricted_safety_rows[case_id]

        history = history_rows(case)
        history_vectors: list[list[float]] = []
        index_usage = {"calls": 0, "input_tokens_estimate": 0, "latency_s": 0.0, "cost_usd_estimate": 0.0}
        if not safe.restricted and history:
            user_texts = [row[0] for row in history]
            started = time.perf_counter()
            # The same per-turn vectors are seeded into both isolated arms.
            for offset in range(0, len(user_texts), 64):
                batch = user_texts[offset:offset + 64]
                history_vectors.extend(system.knowledge.embedding_model.embed_documents(batch))
                index_usage["calls"] += 1
                n_tokens = sum(len(EMBED_TOKENIZER.encode(text)) for text in batch)
                index_usage["input_tokens_estimate"] += n_tokens
                index_usage["cost_usd_estimate"] += cost("text-embedding-3-small", n_tokens)
            index_usage["latency_s"] = time.perf_counter() - started
            append_jsonl(API_LOG, {"kind": "memory_history_index_embeddings", "model": "text-embedding-3-small",
                                   "input_tokens_estimate": index_usage["input_tokens_estimate"],
                                   "calls": index_usage["calls"], "latency_s": index_usage["latency_s"],
                                   "estimated_usd": index_usage["cost_usd_estimate"],
                                   "estimated_cost_usd": index_usage["cost_usd_estimate"]})

        arm_order = list(CONFIGS)
        random.Random(case_id + "|arm-order").shuffle(arm_order)
        for config in arm_order:
            if config in pair["arms"] and not pair["arms"][config].get("error"):
                continue
            arm_started = time.perf_counter()
            user_id = run_prefix + re.sub(r"[^a-zA-Z0-9_-]", "_", case_id) + "_" + config
            cleanup_user(system.memory, user_id)
            if not safe.restricted:
                seed_memory(system, user_id, case, history_vectors)
            engine.router = utility_router if config == "utility_v3" else FixedFullRouter()
            active_capture.clear()
            decisions = {}
            response = ""
            process_error = None
            try:
                response, decisions, safety_info = await engine.process_brain_agentic(
                    user_input=case["current_message"], user_id=user_id,
                    emotion=case.get("emotion", "neutral"), save_ai_response=False,
                    mode="messaging", recent_history=recent, precomputed_safety=safe,
                )
            except Exception as exc:
                process_error = f"{type(exc).__name__}: {exc}"
                safety_info = {"risk_type": safe.risk_type, "reason": safe.reason}
            if not safe.restricted and process_error is None:
                selected_rows = active_capture.get("rows", [])
                memory_text = format_memory(selected_rows)
                key = (case["current_message"], case.get("emotion", "neutral"), 2)
                rag_value = rag_cache.get(key, ("", None, 0.0))
                rag_text, _, rag_relevance = rag_value
                profile = {"source": "user_provided", "consent": True, "traits": case.get("ocean_profile") or {}}
                ocean_text = engine._style_guidance(profile["traits"]) if decisions.get("use_ocean") else ""
            else:
                selected_rows, memory_text, rag_text, rag_relevance, ocean_text = [], "", "", 0.0, ""
            gen = decisions.get("generation_usage", {})
            if gen and gen.get("input_tokens") is not None:
                gen_model = str(gen.get("model") or "gpt-4o-mini")
                gen_input = int(gen.get("input_tokens") or 0)
                gen_output = int(gen.get("output_tokens") or 0)
                append_jsonl(API_LOG, {"kind": "generation", "model": gen_model, "input_tokens": gen_input,
                                       "output_tokens": gen_output, "estimated_usd": cost(gen_model, gen_input, gen_output),
                                       "estimated_cost_usd": cost(gen_model, gen_input, gen_output)})
            arm = {
                "config": config,
                "response": response,
                "response_sha256": hashlib.sha256(response.encode("utf8")).hexdigest(),
                "decisions": decisions,
                "safety": safety_info,
                "context": {
                    "rag_retrieval_active": bool(decisions.get("rag_retrieval_active", False)),
                    "rag_examples_injected": bool(decisions.get("rag_examples_injected", False)),
                    "rag_relevance_cosine": float(rag_relevance or 0),
                    "rag_context_tokens": token_count(rag_text),
                    "selected_memory_turn_ids": [str(row.get("record_id", "")) for row in selected_rows],
                    "selected_memory_turn_count": len(selected_rows),
                    "selected_memory_context_tokens": token_count(memory_text),
                    "selected_profile_guidance_tokens": token_count(ocean_text),
                    "selected_total_context_tokens": token_count(rag_text) + token_count(memory_text) + token_count(ocean_text),
                },
                "generation_usage": gen,
                "arm_latency_s": time.perf_counter() - arm_started,
                "rag_shared_metrics": rag_timing.get((case["current_message"], case.get("emotion", "neutral"), 2)),
                "history_index_usage_shared": index_usage,
                "error": process_error,
                "temporary_user_id": user_id,
            }
            if user_id.startswith(run_prefix):
                deleted = cleanup_user(system.memory, user_id)
                with system.memory.driver.session() as session:
                    remaining = session.run("MATCH (u:User {id:$user_id}) RETURN count(u) AS n", user_id=user_id).single()["n"]
                arm["cleanup"] = {"deleted_nodes": deleted, "owner_remaining": int(remaining)}
                if remaining:
                    pair.setdefault("privacy_errors", []).append(f"temporary namespace failed cleanup: {user_id}")
                    atomic_json(EVENTS, {"results": list(result_by_id.values()), "completion": "blocked_cleanup_failure"})
                    raise RuntimeError("Synthetic owner namespace remains after cleanup; stopped before continuing")
            pair["arms"][config] = arm
            pair["shared_safety"] = restricted_safety_rows[case_id]
            pair["shared_history_index_usage"] = index_usage
            result_by_id[case_id] = pair
            atomic_json(EVENTS, {"results": list(result_by_id.values()), "completion": "generation_in_progress"})
            print(case_id, config, safe.risk_type, arm["context"]["selected_memory_turn_count"], arm["context"]["rag_examples_injected"], arm.get("error"), flush=True)

    incomplete = [case_id for case_id, pair in result_by_id.items()
                  if any(config not in pair.get("arms", {}) or pair["arms"][config].get("error") for config in CONFIGS)]
    if incomplete:
        atomic_json(EVENTS, {"results": list(result_by_id.values()), "completion": "generation_incomplete", "incomplete_case_ids": incomplete})
        manifest["status"] = "generation_incomplete_resume_required"
        atomic_json(MANIFEST, manifest)
        raise RuntimeError(f"Incomplete paired B3 cases after generation: {len(incomplete)}; rerun to resume")

    # Reuse the existing blinded, per-response B3 rubric and write its API log
    # to this new run directory, never to the historical B3 results folder.
    legacy.API_PATH = API_LOG
    legacy.OUT = RUN_DIR
    legacy.MAX_COST_USD = 1000.0
    legacy.JUDGE_MODEL = "gpt-6-luna"
    original_cost_for = legacy.cost_for
    def current_rate_cost(model, input_tokens=None, output_tokens=None, cached_tokens=0):
        return cost(str(model), int(input_tokens or 0), int(output_tokens or 0))
    legacy.cost_for = current_rate_cost
    legacy.append_api_call = lambda row: append_jsonl(API_LOG, row)
    def current_run_cost():
        if not API_LOG.exists():
            return 0.0
        return sum(float(json.loads(line).get("estimated_cost_usd", 0)) for line in API_LOG.read_text(encoding="utf8").splitlines() if line.strip())
    legacy.current_cost = current_run_cost
    legacy.reserve_check = lambda *args, **kwargs: None
    judge_order = [(case_id, config) for case_id in ids for config in CONFIGS]
    random.Random(20261214).shuffle(judge_order)
    judge_compatible_client = ProviderDefaultTemperatureClient(client)
    for index, (case_id, config) in enumerate(judge_order, 1):
        pair = result_by_id[case_id]
        arm = pair["arms"][config]
        if arm.get("judge") is not None or arm.get("error"):
            continue
        judge_row = {"case_id": case_id, "config": config, "condition": "main", "response": arm["response"]}
        judged = legacy.judge_one(judge_compatible_client, judge_row, judge_case_adapter(cases_by_id[case_id]), index)
        judged["judge_temperature"] = None
        judged["judge_temperature_setting"] = "provider_default_omitted"
        arm["judge"] = judged
        atomic_json(EVENTS, {"results": list(result_by_id.values()), "completion": "judging_in_progress"})
        if index % 20 == 0:
            print("judged", index, "of", len(judge_order), flush=True)

    missing_judges = [(case_id, config) for case_id, pair in result_by_id.items()
                      for config in CONFIGS if pair["arms"][config].get("judge") is None]
    if len(result_by_id) != 240 or missing_judges:
        manifest["status"] = "judging_incomplete_resume_required"
        manifest["missing_judges"] = len(missing_judges)
        atomic_json(MANIFEST, manifest)
        raise RuntimeError(f"Incomplete B3 development run: cases={len(result_by_id)}/240, missing_judges={len(missing_judges)}")

    atomic_json(EVENTS, {"results": list(result_by_id.values()), "completion": "complete"})
    manifest["status"] = "completed"
    manifest["n_cases"] = len(result_by_id)
    manifest["n_generation_pairs"] = sum(len(row.get("arms", {})) == 2 for row in result_by_id.values())
    manifest["n_judged_arms"] = sum(arm.get("judge") is not None for row in result_by_id.values() for arm in row.get("arms", {}).values())
    manifest["source_hashes_after_run"] = {k: sha256(ROOT / k) for k in manifest["frozen_hashes"]}
    atomic_json(MANIFEST, manifest)
    # Verify that no namespace from this run is still present.
    with system.memory.driver.session() as session:
        residual = int(session.run("MATCH (u:User) WHERE u.id STARTS WITH $prefix RETURN count(u) AS n", prefix=run_prefix).single()["n"])
    if residual:
        manifest["status"] = "complete_with_privacy_cleanup_error"
        manifest["residual_owner_count"] = residual
        atomic_json(MANIFEST, manifest)
        raise RuntimeError(f"{residual} synthetic owner nodes remain after final cleanup")
    manifest["privacy_cleanup_verified"] = True
    atomic_json(MANIFEST, manifest)
    legacy.cost_for = original_cost_for
    print(json.dumps({"status": manifest["status"], "n_cases": manifest["n_cases"], "n_judged_arms": manifest["n_judged_arms"], "run_dir": str(RUN_DIR)}, indent=2))


if __name__ == "__main__":
    asyncio.run(main_async())
