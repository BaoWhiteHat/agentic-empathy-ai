"""Matched EPITOME B1 development/regression run using the integrated research-v3 path.

The run reads the preserved 500-case no-overlap sample and corpus, writes only to
`results/b1_500_research_v3`, and journals every logical case/configuration so it
can resume without replacing historical outputs.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import os
import sys
import threading
import time
from contextvars import ContextVar
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from dotenv import load_dotenv
from openai import OpenAI

REPO = Path(__file__).resolve().parents[4]
BENCH = REPO / "backend/evaluate/benchmark"
BACKEND = REPO / "backend"
SOURCE_DIR = REPO / "backend/evaluate/benchmark/results/b1_500_no_overlap"
DB = REPO / "backend/chroma_db_b1_no_overlap"
DEFAULT_OUT = REPO / "backend/evaluate/benchmark/results/b1_500_research_v3"
SEEKERS = SOURCE_DIR / "test_seekers_b1_500.csv"
DATA_HASH = "96c6c63932c38e62ffca00f52a906f7bfbf3a3e9a94afc8ff0f7433bc955f36f"
CURRENT: ContextVar[dict | None] = ContextVar("b1_v3_event", default=None)
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BENCH))
FLAGS = ("use_rag", "use_memory", "use_ocean")
CONFIG_POLICY = {
    "Baseline": {"rag": False, "memory": False, "ocean": False},
    "RAG": {"rag": True, "memory": False, "ocean": False},
    "RAG+Memory": {"rag": True, "memory": True, "ocean": False},
    "RAG+OCEAN": {"rag": True, "memory": False, "ocean": True},
    "Agentic": None,
    "Full pipeline": {"rag": True, "memory": True, "ocean": True},
}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def risk_level(risk_type: str) -> str:
    return {
        "normal_support": "low",
        "high_distress": "high",
        "clinical_boundary": "high",
        "self_harm_or_suicide": "critical",
        "uncertain": "uncertain",
    }.get(risk_type, "uncertain")


class FixedBundleRouter:
    """Fixed experimental context bundle under the same SafetyV3 and relevance gate."""

    def __init__(self, policy: dict[str, bool]):
        self.policy = policy
        from agent.utility_router_v3 import UtilityRouterV3

        self.gate = UtilityRouterV3()
        self.RAG_RELEVANCE_FLOOR = self.gate.RAG_RELEVANCE_FLOOR

    def decide(self, query, memory, profile=None, *, emotion="", rag_available=False, rag_relevance=0.0):
        from agent.utility_router_v3 import UtilityDecision, eligible_profile

        rag = bool(self.policy["rag"] and rag_available and rag_relevance >= self.RAG_RELEVANCE_FLOOR)
        memory_on = bool(self.policy["memory"] and (memory or "").strip())
        ocean_on = bool(self.policy["ocean"] and eligible_profile(profile))
        requested = [key for key in ("rag", "memory", "ocean") if self.policy[key]]
        return UtilityDecision(
            memory=memory_on,
            ocean=ocean_on,
            source="fixed_control",
            reason="fixed bundle; unavailable sources omitted; RAG examples still relevance-gated",
            rag=rag,
        )


class CachedKnowledge:
    """Reuse one exact RAG retrieval result across the six paired B1 arms."""

    def __init__(self, knowledge):
        self.knowledge = knowledge
        self.lock = threading.Lock()
        self.cache = {}
        self.traces = {}
        original_search = knowledge.vector_db.similarity_search_by_vector_with_relevance_scores

        def observed_search(vector, *, k=4, filter=None):
            rows = original_search(vector, k=k, filter=filter)
            event = CURRENT.get()
            trace = [
                {
                    "id": getattr(doc, "id", None),
                    "distance": float(distance),
                    "emotion": doc.metadata.get("emotion"),
                    "source": doc.metadata.get("source"),
                    "response_quality_accepted": self.knowledge._usable_support_example(
                        (doc.metadata.get("response") or "").strip()
                    ),
                }
                for doc, distance in rows
            ]
            if event is not None:
                event.setdefault("retrieved_candidates", []).extend(trace)
            return rows

        knowledge.vector_db.similarity_search_by_vector_with_relevance_scores = observed_search

    @property
    def vector_db(self):
        return self.knowledge.vector_db

    def retrieve_examples_with_embedding(self, query, emotion, k=3):
        key = (query, emotion, k)
        with self.lock:
            if key not in self.cache:
                CURRENT.get()["rag_cache_hit"] = False
                value = self.knowledge.retrieve_examples_with_embedding(query, emotion, k)
                self.cache[key] = value
                self.traces[key] = CURRENT.get().get("retrieved_candidates", [])
                CURRENT.get()["rag_context"] = value[0]
                CURRENT.get()["rag_relevance"] = value[2]
                CURRENT.get()["rag_filter_stats"] = getattr(self.knowledge, "last_retrieval_filter_stats", {})
            else:
                CURRENT.get()["rag_cache_hit"] = True
                value = self.cache[key]
                CURRENT.get()["retrieved_candidates"] = self.traces.get(key, [])
                CURRENT.get()["rag_context"] = value[0]
                CURRENT.get()["rag_relevance"] = value[2]
        return value

    def retrieve_examples(self, query, emotion, k=3):
        return self.retrieve_examples_with_embedding(query, emotion, k)[0]


def observe_api():
    original = OpenAI.request

    def wrapped(client, cast_to, options, **kwargs):
        event = CURRENT.get()
        started = time.perf_counter()
        body = options.json_data or {}
        endpoint = options.url
        if endpoint == "/embeddings":
            kind = "embedding"
        elif event is not None and event.get("config") == "shared_safety":
            kind = "safety"
        else:
            kind = "generation"
        try:
            raw = original(client, cast_to, options, **kwargs)
            parsed = raw.parse() if hasattr(raw, "parse") else raw
            usage = getattr(parsed, "usage", None)
            messages = body.get("messages")
            call = {
                "kind": kind,
                "endpoint": endpoint,
                "model": body.get("model"),
                "latency_s": round(time.perf_counter() - started, 6),
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
                "total_tokens": getattr(usage, "total_tokens", None),
                "cached_tokens": getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", None),
                "prompt_hash": sha(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()) if messages else None,
                "messages": messages,
                "response_model": getattr(parsed, "model", None),
                "system_fingerprint": getattr(parsed, "system_fingerprint", None),
                "finish_reason": getattr(getattr(parsed, "choices", [None])[0], "finish_reason", None)
                if getattr(parsed, "choices", None) else None,
            }
            if event is not None:
                event.setdefault("calls", []).append(call)
            return raw
        except Exception as exc:
            if event is not None:
                event["api_error"] = {
                    "kind": kind,
                    "exception": type(exc).__name__,
                    "status": getattr(exc, "status_code", None),
                    "code": getattr(exc, "code", None),
                }
            raise

    return patch.object(OpenAI, "request", wrapped)


def load_posts() -> dict[str, str]:
    require(sha(SEEKERS.read_bytes()) == DATA_HASH, "B1 case manifest hash mismatch")
    with SEEKERS.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    posts = {row["sp_id"]: row["seeker_post"] for row in rows}
    require(len(posts) == 500, "expected exactly 500 unique B1 cases")
    return posts


def create_components():
    os.chdir(BACKEND)
    sys.path.insert(0, str(BACKEND))
    sys.path.insert(0, str(BENCH))
    load_dotenv(REPO / "backend/.env", override=True)
    for var in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):
        require(not os.getenv(var) or os.getenv(var).rstrip("/") == "https://api.openai.com/v1", "unexpected API endpoint")
    require(bool(os.environ.get("OPENAI_API_KEY")), "missing API credential")
    audit = json.loads((SOURCE_DIR / "corpus_audit.json").read_text(encoding="utf-8"))
    require(audit["validated"] and audit["path"] == DB.name and DB.is_dir(), "unverified B1 RAG corpus")

    from agent.dialogue import DialogueAgent
    from agent.knowledge import KnowledgeAgent
    from agent.perception import PerceptionAgent
    from agent.safety_v3 import SafetyV3
    from agent.utility_router_v3 import UtilityRouterV3
    from core.engine_v3 import SoulMateV3

    knowledge = KnowledgeAgent(db_path=str(DB), reset_db=False)
    ids = knowledge.vector_db._collection.get(include=[])["ids"]
    require(len(ids) == audit["after"]["count"] and sha("\n".join(sorted(ids)).encode()) == audit["after"]["ids_sha256"],
            "B1 RAG collection changed")
    knowledge = CachedKnowledge(knowledge)
    dialogue = DialogueAgent(model_name="gpt-4o-mini")
    perception = PerceptionAgent()
    require(perception.use_model, "local emotion model unavailable")
    safety_client = OpenAI(timeout=60, max_retries=1)
    safety = SafetyV3(client=safety_client, model=os.getenv("SOULMATE_SAFETY_MODEL", "gpt-6-luna"))

    class SafePolicy:
        @staticmethod
        def immediate_response(risk_type, text, emotion):
            return "I’m really sorry this feels so heavy. Are you in immediate danger right now? If you might act on these thoughts, contact local emergency services or a crisis service now, and if possible reach someone you trust to stay with you."

    system = SimpleNamespace(knowledge=knowledge, memory=None, dialogue=dialogue, safety=SimpleNamespace(policy=SafePolicy()))
    engines = {}
    for config, policy in CONFIG_POLICY.items():
        engine = SoulMateV3(system, safety=safety)
        if policy is not None:
            engine.router = FixedBundleRouter(policy)
        else:
            engine.router = UtilityRouterV3()
        engines[config] = engine
    return perception, safety, engines, safety_client


def read_journal(path: Path, experiment: str, posts: dict[str, str]) -> dict[tuple[str, str], dict]:
    rows = {}
    if not path.exists():
        return rows
    with path.open("rb+") as stream:
        while line := stream.readline():
            if not line.endswith(b"\n"):
                stream.seek(-len(line), 1)
                stream.truncate()
                break
            event = json.loads(line)
            key = (event["sp_id"], event["config"])
            require(key not in rows and event["experiment_id"] == experiment and event["benchmark_mode"] == "clean",
                    "duplicate or incompatible B1 journal row")
            require(posts.get(key[0]) == event["row"]["seeker_post"] and event["row"]["response"], "journal data mismatch")
            rows[key] = event
    return rows


def append(path: Path, event: dict) -> None:
    serialized = json.dumps(event, ensure_ascii=False, allow_nan=False)
    for name in ("OPENAI_API_KEY", "NEO4J_PASSWORD", "ELEVEN_API_KEY"):
        secret = os.environ.get(name)
        require(not secret or len(secret) < 8 or secret not in serialized, "credential detected in event")
    with path.open("ab") as stream:
        stream.write(serialized.encode("utf-8") + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def export(folder: Path, rows: dict[tuple[str, str], dict]) -> None:
    import pandas as pd
    import b1_500_utils as b1

    frame = pd.DataFrame([event["row"] for event in rows.values()], columns=b1.GENERATED_COLUMNS)
    frame = frame.sort_values(["sp_id", "config"])
    frame.to_csv(folder / "generated_responses_b1_500.csv", index=False)
    frame.to_csv(folder / "generated_responses_b1_500.partial.csv", index=False)
    decisions = b1.build_router_decisions(frame)
    decisions.to_csv(folder / "router_decisions_b1_500.csv", index=False)
    b1.build_safety_analysis(frame).to_csv(folder / "safety_analysis_b1_500.csv", index=False)


async def execute_case(sp_id: str, text: str, perception, safety, engines, folder: Path, existing: dict, experiment: str):
    import b1_500_utils as b1

    try:
        emotion = await asyncio.to_thread(lambda: perception.detect_emotion(text)["emotion"])
        safe_event = {"experiment_id": experiment, "sp_id": sp_id, "config": "shared_safety", "calls": []}
        CURRENT.set(safe_event)
        safety_decision = await asyncio.to_thread(safety.classify, text, "")
        safety_info = asdict(safety_decision)
        safety_info["risk_level"] = risk_level(safety_decision.risk_type)
        safety_info["safe_mode"] = safety_decision.risk_type in {"high_distress", "clinical_boundary", "uncertain"}
        safety_info["allow_rag"] = safety_decision.risk_type == "normal_support"
        safety_info["allow_memory"] = safety_decision.risk_type == "normal_support"
        safety_info["allow_ocean"] = safety_decision.risk_type == "normal_support"
        saved = []
        for config in b1.RUN_CONFIGS:
            key = (sp_id, config)
            if key in existing:
                saved.append(existing[key])
                continue
            event = {
                "experiment_id": experiment,
                "sp_id": sp_id,
                "config": config,
                "benchmark_mode": "clean",
                "emotion": emotion,
                "risk_type": safety_decision.risk_type,
                "safety_reason": safety_decision.reason,
                "rag_cache_hit": None,
                "rag_context": "",
                "calls": [],
            }
            CURRENT.set(event)
            start = time.perf_counter()
            response, route, state = await engines[config].process_brain_agentic(
                text,
                user_id=f"b1-v3-ephemeral-{sp_id}-{config.replace(' ', '_').replace('+','-')}",
                emotion=emotion,
                save_ai_response=False,
                mode="messaging",
                recent_history="",
                precomputed_safety=safety_decision,
            )
            event["elapsed_s"] = round(time.perf_counter() - start, 6)
            event["latency_s"] = event["elapsed_s"]
            event["route"] = route
            event["safety"] = state
            event["rag_retrieval_active"] = bool(route.get("rag_retrieval_active"))
            event["rag_examples_injected"] = bool(route.get("rag_examples_injected"))
            event["rag_relevance"] = route.get("operational_metrics", {}).get("rag_top_relevance")
            event["operational_metrics"] = route.get("operational_metrics", {})
            event["effective_flags"] = {
                "use_rag": bool(route.get("use_rag")),
                "use_memory": bool(route.get("use_memory")),
                "use_ocean": bool(route.get("use_ocean")),
            }
            event["router_decision"] = dict(event["effective_flags"])
            event["retrieved_ids"] = [candidate.get("id") for candidate in event.get("retrieved_candidates", []) if candidate.get("id")]
            event["retrieved_sources"] = [candidate.get("source") for candidate in event.get("retrieved_candidates", []) if candidate.get("id")]
            event["safety_override"] = state["risk_type"] if state["risk_type"] != "normal_support" else None
            event["response"] = str(response).strip()
            require(not event.get("api_error"), "API request failed")
            require(event["response"] and event["response"] != "Mình đang lắng nghe đây. Bạn kể tiếp đi...", "empty/fallback response")
            require(state["risk_type"] == safety_decision.risk_type, "safety state changed between shared arms")
            require(not state["risk_type"] == "normal_support" or event["rag_retrieval_active"], "normal-turn RAG retrieval inactive")
            if state["risk_type"] != "normal_support":
                require(not event["rag_retrieval_active"] and not event["rag_examples_injected"], "restricted turn accessed RAG")
            route_info = {
                "use_rag": route.get("use_rag", False),
                "use_memory": route.get("use_memory", False),
                "use_ocean": route.get("use_ocean", False),
                "reasoning": route.get("utility_source", route.get("version", "research-v3")),
            }
            event["row"] = b1._row_from_result(
                sp_id, text, "clean", None, None, None, config, event["response"], emotion,
                safety_info, route_info,
            )
            append(folder / "events.jsonl", event)
            existing[key] = event
            saved.append(event)
        append(folder / "shared_safety_events.jsonl", safe_event)
        return saved
    except Exception as exc:
        failure = {"experiment_id": experiment, "sp_id": sp_id, "error": type(exc).__name__, "detail": str(exc)[:500]}
        append(folder / "failures.jsonl", failure)
        raise


async def run(*, output: Path, limit: int | None, workers: int) -> None:
    import b1_500_utils as b1

    posts = load_posts()
    selected = dict(list(posts.items())[:limit]) if limit else posts
    experiment = "b1_500_research_v3" + (f"_first{limit}" if limit else "")
    output.mkdir(parents=True, exist_ok=True)
    existing = read_journal(output / "events.jsonl", experiment, posts)
    perception, safety, engines, safety_client = create_components()
    semaphore = asyncio.Semaphore(workers)
    stop = asyncio.Event()

    async def worker(sp_id, text):
        async with semaphore:
            if stop.is_set() or all((sp_id, config) in existing for config in b1.RUN_CONFIGS):
                return
            try:
                await execute_case(sp_id, text, perception, safety, engines, output, existing, experiment)
            except Exception:
                stop.set()
                raise
            if len(existing) and len(existing) % 30 == 0:
                export(output, existing)
                print(f"saved {len(existing)}/ {len(selected) * len(b1.RUN_CONFIGS)}", flush=True)

    original = OpenAI.request
    with observe_api():
        results = await asyncio.gather(*(worker(k, v) for k, v in selected.items()), return_exceptions=True)
    errors = [result for result in results if isinstance(result, BaseException)]
    safety_client.close()
    if errors:
        raise errors[0]
    require(len(existing) == len(selected) * len(b1.RUN_CONFIGS), "incomplete B1 matched run")
    export(output, existing)
    (output / "protocol.json").write_text(json.dumps({
        "experiment_id": experiment,
        "designation": "inspected development/regression; not independent validation",
        "source_case_manifest": str(SEEKERS),
        "source_case_sha256": DATA_HASH,
        "case_count": len(selected),
        "configurations": b1.RUN_CONFIGS,
        "generator": "gpt-4o-mini",
        "safety_model": safety.model,
        "emotion_model": "SamLowe/roberta-base-go_emotions",
        "rag_collection_path": str(DB),
        "rag_relevance_floor": 0.55,
        "token_budget": "per-source caps in research-v3; no overload context in this clean B1 sample",
        "all_normal_arms_keep_rag_retrieval_active": True,
        "baseline_policy": "RAG retrieval active; retrieved examples omitted from Dialogue",
        "memory_and_ocean_context": "none present in this one-turn EPITOME sample; no synthetic history/profile added",
        "scorer": "original B1 local EPITOME classifier; run b1_v3_score.py after full matched output",
    }, indent=2), encoding="utf-8")
    print(f"completed {len(selected)} cases x {len(b1.RUN_CONFIGS)} configs: {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.limit is not None and not (1 <= args.limit <= 500):
        raise SystemExit("--limit must be between 1 and 500")
    if not (1 <= args.workers <= 8):
        raise SystemExit("--workers must be between 1 and 8")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["ANONYMIZED_TELEMETRY"] = "False"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ["LANGSMITH_TRACING"] = "false"
    output = args.output if args.output.is_absolute() else REPO / args.output
    asyncio.run(run(output=output.resolve(), limit=args.limit, workers=args.workers))


if __name__ == "__main__":
    main()
