"""Canonical LangGraph adapter bound only to the isolated Phase 1B stores.

Only files below ``data/runtime`` are eligible for request loading. Development
annotations, expected responses, and direct-context diagnostic packages live in
separate directories and are never imported by this adapter.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
BACKEND = ROOT / "backend"
DB = "phase1b-research-sandbox"
SANDBOX_ID = "soulmate-phase1b-v1"
sys.path.insert(0, str(BACKEND))


class DatabaseScopedDriver:
    def __init__(self, driver, database: str = DB):
        self._driver = driver
        self.database = database

    def session(self, *args, **kwargs):
        kwargs.pop("database", None)
        return self._driver.session(*args, database=self.database, **kwargs)

    def close(self):
        self._driver.close()


def load_runtime_request(request_id: str) -> dict:
    path = BASE / "data" / "runtime" / "requests.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("request_id") == request_id:
            return {key: row[key] for key in ("request_id", "user_id", "message", "question_date")}
    raise KeyError(f"Unknown Phase 1B runtime request: {request_id}")


def create_adapter():
    from dotenv import load_dotenv
    from neo4j import GraphDatabase
    from agent.knowledge import KnowledgeAgent
    from agent.memory import GraphMemory
    from agent.perception import PerceptionAgent
    from agent.safety import SafetyGuardrail
    from soulmate_runtime.config import GRAPH_POLICY
    from soulmate_runtime.runtime import Runtime, make_gateway
    from soulmate_runtime.adapter import SoulMateGraphAdapter

    load_dotenv(BACKEND / ".env", override=False)
    if not os.getenv("OPENAI_API_KEY") or not os.getenv("NEO4J_PASSWORD"):
        raise RuntimeError("Phase 1B requires configured OpenAI and local Neo4j credentials")
    neo_uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    neo_auth = (os.getenv("NEO4J_USER", "neo4j"), os.environ["NEO4J_PASSWORD"])
    raw_driver = GraphDatabase.driver(neo_uri, auth=neo_auth, connection_timeout=8)
    memory = GraphMemory(neo_uri, neo_auth)
    if memory.driver:
        memory.driver.close()
    memory.driver = DatabaseScopedDriver(raw_driver, DB)
    gateway = make_gateway(policy=GRAPH_POLICY)
    knowledge_path = BASE / "index" / "chroma_phase1b"
    knowledge = KnowledgeAgent(db_path=str(knowledge_path), reset_db=False)
    embedding_cache = {}

    def embed_query(text):
        if text not in embedding_cache:
            embedding_cache[text] = gateway.embeddings.create(
                model=GRAPH_POLICY.embedding_model, input=text,
            ).data[0].embedding
        return embedding_cache[text]

    knowledge.embedding_model = SimpleNamespace(embed_query=embed_query)
    os.environ["HF_HUB_OFFLINE"] = "1"
    system = SimpleNamespace(knowledge=knowledge, memory=memory,
                             perception=PerceptionAgent(), safety=SafetyGuardrail())
    runtime = Runtime(system, gateway)
    # Runtime.__init__ binds the active KnowledgeAgent to the gateway. Restore
    # this adapter's owner-independent, process-local query cache afterward so
    # matched mode replays do not resend an identical embedding request.
    knowledge.embedding_model = SimpleNamespace(embed_query=embed_query)
    adapter = SoulMateGraphAdapter(runtime)

    def close():
        memory.close()
        gateway.client.close()

    return adapter, system, close


def generate(request_id: str, mode: str = "dynamic_agentic") -> dict:
    adapter, _, close = create_adapter()
    try:
        request = load_runtime_request(request_id)
        return adapter.generate({key: request[key] for key in ("user_id", "message", "question_date")},
                                {"mode": mode, "context_budget_tokens": 8192})
    finally:
        close()
