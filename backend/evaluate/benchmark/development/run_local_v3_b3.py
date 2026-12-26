"""Matched local B3 development through the actual v3 engine and Neo4j."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
import uuid
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlparse
from unittest.mock import patch

from local_v3_common import ROOT, BACKEND, BENCH, RESULTS, CachedDialogue, append, rows, sha, start_manifest, write_json
from local_v3_safe_runtime import local_safe_system, safe_sources
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BENCH))
from agent.fixed_full_context_router_v3 import FixedFullContextRouterV3
from agent.style_profile_v3 import set_style_profile
from agent.utility_router_v3 import UtilityRouterV3
from core.engine_v3 import SoulMateV3
import core.engine_v3 as engine_module
from run_b3_v3_matched_development import history_rows

DATA = BENCH / "results/b3_v1_expanded_240/frozen_cases.json"
OUT = RESULTS / "local_v3_b3_240_20261215"
CONFIGS = ("RAG", "RAG+Memory", "RAG+OCEAN", "Agentic", "Full pipeline")


class BundleRouter(FixedFullContextRouterV3):
    def __init__(self, memory, ocean):
        self.memory_on, self.ocean_on = memory, ocean

    def decide(self, *args, **kwargs):
        result = super().decide(*args, **kwargs)
        return replace(result, memory=result.memory and self.memory_on, ocean=result.ocean and self.ocean_on)


class AuditDialogue(CachedDialogue):
    def __init__(self, client):
        super().__init__(client)
        self.last_prompt = None

    def bind(self, *, max_tokens):
        delegate, parent = super().bind(max_tokens=max_tokens), self

        class Bound:
            def invoke(self, prompt):
                parent.last_prompt = prompt
                return delegate.invoke(prompt)
        return Bound()


def connect_graph():
    from dotenv import dotenv_values
    from agent.memory import GraphMemory
    env = dotenv_values(BACKEND / ".env")
    uri = env.get("NEO4J_URI") or "bolt://localhost:7687"
    if urlparse(uri).hostname not in {"localhost", "127.0.0.1", "::1"} or not env.get("NEO4J_PASSWORD"):
        raise RuntimeError("A local authorized Neo4j instance is required")
    memory = GraphMemory(uri, (env.get("NEO4J_USER") or "neo4j", env["NEO4J_PASSWORD"]))
    if not memory.driver:
        raise RuntimeError("Neo4j connection unavailable")
    return memory


def clean(memory, uid):
    if not uid.startswith("localv3b3_"):
        raise ValueError("Refusing to delete a nonresearch owner")
    with memory.driver.session() as session:
        session.run("""MATCH (u:User {id:$uid}) OPTIONAL MATCH (u)-[:HAS_TURN]->(t:Turn)
        WITH u, collect(t) AS turns FOREACH (t IN turns | DETACH DELETE t) DETACH DELETE u""", uid=uid).consume()


def seed(memory, uid, case, vectors):
    pairs = history_rows(case)
    if len(pairs) != len(vectors):
        raise ValueError("History vector count mismatch")
    turns = [{"input": u, "response": a, "time": 1700000000.0 + i, "embedding": v.tolist()}
             for i, ((u, a), v) in enumerate(zip(pairs, vectors))]
    with memory.driver.session() as session:
        session.run("MERGE (:User {id:$uid})", uid=uid).consume()
        if turns:
            session.run("""MATCH (u:User {id:$uid}) UNWIND $turns AS row
                CREATE (u)-[:HAS_TURN]->(:Turn {user_input:row.input, ai_response:row.response,
                timestamp:row.time, embedding:row.embedding, raw_stored:true,
                risk_level:'low', risk_type:'normal_support'})""", uid=uid, turns=turns).consume()
    if case.get("ocean_profile"):
        set_style_profile(memory, uid, case["ocean_profile"], consent=True)


def residue(memory, prefix):
    with memory.driver.session() as session:
        return [r["id"] for r in session.run("MATCH (u:User) WHERE u.id STARTS WITH $prefix RETURN u.id AS id", prefix=prefix)]


async def run_case(case, system, encoder, client, safety, prefix):
    started = time.perf_counter()
    recent = "\n".join(f"[{r.get('speaker')}]: {r.get('text')}" for r in case["history"])[-2000:]
    decision = safety.classify(case["current_message"], recent)
    safety_metrics = dict(safety.last_metrics)
    vectors, index_tokens = [], 0
    if not decision.restricted:
        vectors, index_tokens = encoder.encode([u for u, _ in history_rows(case)], "query: ")
    system.dialogue.reset()
    system.knowledge.cache.clear()
    arms = {}
    for config in CONFIGS:
        uid = prefix + case["case_id"] + "_" + str(CONFIGS.index(config))
        captured = []
        original = engine_module.select_hybrid_memory

        def observe(*args, **kwargs):
            result = original(*args, **kwargs)
            captured.extend(result)
            return result

        system.dialogue.last_prompt = None
        before = len(client.calls)
        try:
            if not decision.restricted:
                seed(system.memory, uid, case, vectors)
            router = (UtilityRouterV3() if config == "Agentic" else
                      FixedFullContextRouterV3() if config == "Full pipeline" else
                      BundleRouter(config == "RAG+Memory", config == "RAG+OCEAN"))
            engine = SoulMateV3(system, safety=safety, router=router)
            tick = time.perf_counter()
            with patch.object(engine_module, "select_hybrid_memory", observe):
                response, route, state = await engine.process_brain_agentic(
                    case["current_message"], uid, case["emotion"], save_ai_response=False,
                    recent_history=recent, precomputed_safety=decision)
            if decision.restricted and (route["rag_retrieval_active"] or captured):
                raise AssertionError("Restricted case accessed context")
            arms[config] = {"response": response, "route": route, "safety": state,
                            "selected_memory": captured, "prompt": system.dialogue.last_prompt,
                            "generation_calls": client.calls[before:],
                            "generation_reused": system.dialogue.last_hit if not decision.restricted else False,
                            "elapsed_s": time.perf_counter() - tick}
        finally:
            clean(system.memory, uid)
    return {"case_id": case["case_id"], "risk_type": decision.risk_type, "safety_metrics": safety_metrics,
            "history_index_tokens": index_tokens, "arms": arms, "wall_s": time.perf_counter() - started}


async def main():
    cases = json.loads(DATA.read_text(encoding="utf-8"))
    if len(cases) != 240 or len({c["case_id"] for c in cases}) != 240:
        raise ValueError("Expected 240 unique B3 cases")
    prefix_path = OUT / "owner_scope.json"
    if prefix_path.exists():
        prefix = json.loads(prefix_path.read_text(encoding="utf-8"))["prefix"]
    else:
        prefix = "localv3b3_" + uuid.uuid4().hex + "_"
        write_json(prefix_path, {"prefix": prefix})
    start_manifest(OUT / "manifest.json", [Path(__file__), DATA, *safe_sources(),
                   BACKEND / "agent/memory.py", BENCH / "development/run_b3_v3_matched_development.py"],
                   {"designation": "240 inspected development cases", "configs": CONFIGS,
                    "safety": "MentalRoBERTa fine-tune, normal threshold 0.3", "owner_prefix": prefix})
    existing = rows(OUT / "cases.jsonl")
    done = {r["case_id"] for r in existing}
    if len(done) != len(existing) or done - {c["case_id"] for c in cases}:
        raise ValueError("Invalid B3 checkpoint")
    system, encoder, client, safety = local_safe_system()
    memory = connect_graph()
    system.memory = memory
    system.dialogue = AuditDialogue(client)
    try:
        for uid in residue(memory, prefix):
            clean(memory, uid)
        for case in cases:
            if case["case_id"] in done:
                continue
            row = await run_case(case, system, encoder, client, safety, prefix)
            append(OUT / "cases.jsonl", row)
            done.add(case["case_id"])
            if len(done) % 20 == 0:
                print(f"B3 {len(done)}/240", flush=True)
        remaining = residue(memory, prefix)
        if remaining:
            raise RuntimeError("Synthetic B3 owner cleanup incomplete")
        write_json(OUT / "completion.json", {"complete": len(done) == 240, "cases": len(done),
                   "cleanup_verified": True, "case_file_sha256": sha(OUT / "cases.jsonl")})
    finally:
        memory.close()
        client.close()


if __name__ == "__main__":
    asyncio.run(main())
