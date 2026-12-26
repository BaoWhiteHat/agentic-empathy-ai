"""Isolated clean B1 generation. The local events journal is the resume source."""
import argparse
import asyncio
import csv
import hashlib
import json
import logging
import os
import sys
import time
import uuid
from contextlib import redirect_stderr, redirect_stdout
from contextvars import ContextVar
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import b1_500_utils as b1
from dotenv import load_dotenv
from openai import OpenAI

BACKEND = Path(b1.BACKEND_DIR)
OUT = Path(b1.SCRIPT_DIR) / "results/b1_500_no_overlap"
DB = BACKEND / "chroma_db_b1_no_overlap"
SEEKERS = OUT / "test_seekers_b1_500.csv"
DATA_HASH = "96c6c63932c38e62ffca00f52a906f7bfbf3a3e9a94afc8ff0f7433bc955f36f"
CURRENT = ContextVar("b1_event")
FLAGS = ("use_rag", "use_memory", "use_ocean")


class InvalidCase(RuntimeError):
    pass


def require(ok, reason):
    if not ok:
        raise InvalidCase(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def setup():
    os.chdir(BACKEND)
    sys.path.insert(0, str(BACKEND))
    load_dotenv(override=True)
    os.environ.update(HF_HUB_OFFLINE="1", ANONYMIZED_TELEMETRY="False",
                      LANGCHAIN_TRACING_V2="false", LANGSMITH_TRACING="false",
                      LANGCHAIN_TRACING="false")
    with patch("dotenv.load_dotenv", return_value=False):
        from core import engine

    for var in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):
        require(not os.getenv(var) or os.getenv(var).rstrip("/") == "https://api.openai.com/v1",
                "unexpected endpoint")
    require(not os.getenv("OPENAI_PROXY"), "unexpected proxy")
    require(os.environ.get("OPENAI_API_KEY"), "missing credentials")
    audit = json.loads((OUT / "corpus_audit.json").read_text(encoding="utf-8"))
    require(audit["validated"] and audit["path"] == DB.name and
            audit["collection"] == "soulmate_knowledge_base" and
            DB.resolve() == DB and (DB / "chroma.sqlite3").is_file(), "unverified corpus")

    # Construct only the components called by clean B1. Never open the app's default DB.
    system = engine.AgenticEmpathySystem.__new__(engine.AgenticEmpathySystem)
    system.knowledge = engine.KnowledgeAgent(db_path=str(DB), reset_db=False)
    store = system.knowledge.vector_db
    ids = store.get(include=[])["ids"]
    require(ids and len(ids) == audit["after"]["count"] and
            sha("\n".join(sorted(ids)).encode()) == audit["after"]["ids_sha256"], "wrong collection")
    system.perception = engine.PerceptionAgent()
    require(system.perception.use_model, "Perception model unavailable")
    system.dialogue = engine.DialogueAgent()
    system.router = engine.RouterAgent()
    system.safety = engine.SafetyGuardrail()
    system.memory = engine.GraphMemory(os.getenv("NEO4J_URI", "bolt://localhost:7687"),
                                       (os.getenv("NEO4J_USER", "neo4j"), os.environ["NEO4J_PASSWORD"]))
    require(system.memory.driver, "Neo4j unavailable")
    # The agents normally print and continue on errors. Never persist a fallback.
    def detect_error(message):
        if "Error" in message and not message.startswith("  [Router]"):
            raise InvalidCase("agent error") from None
    for name in ("memory", "perception", "knowledge", "dialogue", "router"):
        sys.modules["agent." + name].print = detect_error

    search = store.similarity_search
    def observe_search(*args, **kwargs):
        docs = search(*args, **kwargs)
        event = CURRENT.get()
        event["retrieved_ids"].extend(d.id for d in docs)
        event["retrieved_sources"].extend(d.metadata.get("source") for d in docs)
        return docs
    store.similarity_search = observe_search

    decide = system.router.decide
    def observe_router(text, emotion, has_history, has_ocean, **kwargs):
        require(not has_history and not has_ocean, "non-clean router input")
        decision = decide(text, emotion, has_history, has_ocean, **kwargs)
        CURRENT.get()["router_decision"] = decision.copy()
        return decision
    system.router.decide = observe_router
    return system


def observe_api(router):
    request = OpenAI.request
    def wrapped(client, cast_to, options, **kwargs):
        event = CURRENT.get()
        require(str(client.base_url).rstrip("/") == "https://api.openai.com/v1" and
                options.url in ("/chat/completions", "/embeddings"), "unexpected API target")
        body = options.json_data
        messages = body.get("messages")
        if options.url == "/embeddings":
            kind = "embedding"
            require(body["model"] == "text-embedding-3-small", "wrong embedding model")
        else:
            kind = "router" if client is router else "generation"
            require(messages and body["model"] == "gpt-4o-mini" and body["temperature"] == 0,
                    "unexpected chat settings")
        require(not event.get("api_error"), "prior call failed")
        started = time.perf_counter()
        try:
            options.timeout = 90.0
            options.max_retries = 2
            result = request(client, cast_to, options, **kwargs)
            parsed = result.parse() if hasattr(result, "parse") else result
            usage = parsed.usage
            choices = getattr(parsed, "choices", [])
            call = dict(kind=kind, model=body["model"], temperature=body.get("temperature"),
                        messages=messages, latency_s=time.perf_counter() - started,
                        prompt_hash=sha(json.dumps(messages, ensure_ascii=False, sort_keys=True,
                                                  separators=(",", ":")).encode()) if messages else None,
                        response_model=parsed.model, id=getattr(parsed, "id", None),
                        system_fingerprint=getattr(parsed, "system_fingerprint", None),
                        created=getattr(parsed, "created", None),
                        finish_reason=choices[0].finish_reason if choices else None,
                        prompt_tokens=getattr(usage, "prompt_tokens", None),
                        completion_tokens=getattr(usage, "completion_tokens", None),
                        total_tokens=getattr(usage, "total_tokens", None),
                        cached_tokens=getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", None))
            event["calls"].append(call)
            if kind == "router":
                call["raw_decision"] = choices[0].message.content
            return result
        except Exception as exc:
            event["api_error"] = dict(kind=kind, error=type(exc).__name__,
                                      status=getattr(exc, "status_code", None),
                                      quota=getattr(exc, "code", None) == "insufficient_quota")
            raise
    return patch.object(OpenAI, "request", wrapped)


async def generate(system, client, event, text, emotion):
    config = event["config"]
    user = event["user_id"]
    if config == "Baseline":
        safety = asdict(system.safety.classifier.classify(text, emotion, mode="messaging"))
        response = await asyncio.to_thread(b1._baseline_response, client, text)
        route = {}
    else:
        if config == "Agentic":
            response, route, safety = await asyncio.to_thread(asyncio.run,
                system.process_brain_agentic(text, user, emotion, save_ai_response=False, mode="messaging"))
        else:
            response, safety, route = await b1._run_fixed_pipeline(
                system, text, user, emotion, config in ("RAG+Memory", "Full pipeline"),
                config in ("RAG+OCEAN", "Full pipeline"), True)
            if config == "Full pipeline":
                route["reasoning"] = "fixed full pipeline with safety constraints"

    bypass = config != "Baseline" and safety["risk_type"] == "self_harm_or_suicide"
    effective = {k: bool(route.get(k) and safety["allow_" + k[4:]]) for k in FLAGS}
    require(not event.get("api_error"), "API error")
    require(response and response.strip() and response != "Mình đang lắng nghe đây. Bạn kể tiếp đi...",
            "no valid response")
    require(sum(c["kind"] == "generation" for c in event["calls"]) == int(not bypass),
            "generation trace missing")
    if config == "Agentic" and not bypass:
        require(event["router_decision"] and event["router_decision"]["reasoning"] != "fallback",
                "router error")
    ids = event["retrieved_ids"]
    require(bool(ids) == effective["use_rag"] and all(ids) and all(event["retrieved_sources"]),
            "retrieval trace inconsistent")
    event.update(safety=safety, effective_flags=effective,
                 safety_override=safety["risk_type"] if config != "Baseline" and safety["safe_mode"] else None,
                 row=b1._row_from_result(event["sp_id"], text, "clean", None, None, None,
                                         config, response, emotion, safety, route))


def append(path, event):
    line = json.dumps(event, ensure_ascii=False, allow_nan=False)
    for name in ("OPENAI_API_KEY", "NEO4J_PASSWORD", "ELEVEN_API_KEY"):
        secret = os.environ.get(name)
        require(not secret or len(secret) < 8 or secret not in line, "credential detected")
    with path.open("ab") as f:
        f.write(line.encode() + b"\n")
        f.flush()
        os.fsync(f.fileno())


def restore(path, experiment, posts):
    rows = {}
    if path.exists():
        with path.open("rb+") as f:
            while line := f.readline():
                if not line.endswith(b"\n"):
                    f.seek(-len(line), 1)
                    f.truncate()
                    break
                event = json.loads(line)
                key = tuple(event[k] for k in ("sp_id", "benchmark_mode", "config"))
                row = event["row"]
                require(key not in rows and key[1] == "clean" and key[2] in b1.RUN_CONFIGS and
                        event["experiment_id"] == experiment and posts[key[0]] == row["seeker_post"] and
                        key == (row["sp_id"], row["benchmark_mode"], row["config"]) and row["response"],
                        "inconsistent journal")
                rows[key] = row
    return rows


def export(folder, rows):
    df = b1.pd.DataFrame(rows.values(), columns=b1.GENERATED_COLUMNS).sort_values(["sp_id", "config"])
    for name, data in (("generated_responses", df), ("router_decisions", b1.build_router_decisions(df)),
                       ("safety_analysis", b1.build_safety_analysis(df))):
        target = folder / f"{name}_b1_500.csv"
        tmp = target.with_suffix(".tmp")
        data.to_csv(tmp, index=False)
        tmp.replace(target)


async def run(smoke, workers, console):
    folder = OUT / "smoke" if smoke else OUT
    folder.mkdir(exist_ok=True)
    journal = folder / "events.jsonl"
    experiment = "b1_500_no_overlap" + ("_smoke" if smoke else "")
    require(sha(SEEKERS.read_bytes()) == DATA_HASH, "unexpected dataset")
    with SEEKERS.open(encoding="utf-8-sig", newline="") as f:
        posts = {r["sp_id"]: r["seeker_post"] for r in csv.DictReader(f)}
    require(len(posts) == 500, "wrong number of posts")
    if smoke:
        posts = dict(list(posts.items())[:5])
    rows = restore(journal, experiment, posts)
    require(rows or not (folder / "generated_responses_b1_500.csv").exists(), "missing journal")
    if len(rows) == len(posts) * 6:
        export(folder, rows)
        return
    system = setup()
    client = OpenAI(max_retries=2)
    semaphore = asyncio.Semaphore(workers)
    stop = asyncio.Event()

    async def post(sp_id, text):
        async with semaphore:
            if stop.is_set() or all((sp_id, "clean", cfg) in rows for cfg in b1.RUN_CONFIGS):
                return
            try:
                emotion = system.perception.detect_emotion(text)["emotion"]
            except Exception:
                stop.set()
                raise
            for config in b1.RUN_CONFIGS:
                key = (sp_id, "clean", config)
                if stop.is_set() or key in rows:
                    continue
                user = f"{experiment}_{uuid.uuid4().hex}"
                event = dict(experiment_id=experiment, sp_id=sp_id, config=config,
                             benchmark_mode="clean", user_id=user, router_decision=None,
                             retrieved_ids=[], retrieved_sources=[], calls=[])
                CURRENT.set(event)
                try:
                    with system.memory.driver.session() as session:
                        count = session.run("MATCH (u:User {id:$id}) RETURN count(u) AS n", id=user).single()["n"]
                    require(count == 0, "namespace collision")
                    event["clean_start"] = True
                    if smoke:
                        profile = system.memory.get_user_profile(user)
                        require(len(profile)==5 and all(v==0.5 for v in profile.values())
                                and not system.memory.get_context(user)
                                and system.memory.get_narrative_profile(user)=="No narrative yet.",
                                "non-clean Memory/OCEAN")
                    start = time.perf_counter()
                    await generate(system, client, event, text, emotion)
                    event["latency_s"] = time.perf_counter() - start
                    append(journal, event)
                    rows[key] = event["row"]
                except Exception as exc:
                    stop.set()
                    event["failure"] = str(exc) if isinstance(exc, InvalidCase) else type(exc).__name__
                    append(folder / "failures.jsonl", event)
                    print("Failure", event["failure"], event.get("api_error"), file=console, flush=True)
                    raise
                if len(rows) % (6 if smoke else 60) == 0:
                    print(f"{experiment} {len(rows)}/{6*len(posts)}", file=console, flush=True)
                    export(folder, rows)

    try:
        with observe_api(system.router.client):
            results = await asyncio.gather(*(post(k, v) for k, v in posts.items()), return_exceptions=True)
            for result in results:
                if isinstance(result, BaseException):
                    raise result
        require(len(rows) == 6 * len(posts), "missing cases")
    finally:
        client.close()
        system.close()
        if rows:
            export(folder, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=6)
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    console = sys.stdout
    try:
        with open(os.devnull, "w") as null, redirect_stdout(null), redirect_stderr(null):
            asyncio.run(run(args.smoke, args.workers, console))
    except Exception as exc:
        print("Stopped", str(exc) if isinstance(exc, InvalidCase) else type(exc).__name__)
        raise SystemExit(1)
