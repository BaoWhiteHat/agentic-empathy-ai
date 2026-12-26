"""Live, isolated Neo4j Desktop check of GraphMemory semantic/hybrid retrieval."""
from __future__ import annotations

import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[4]
BACKEND = ROOT / "backend"
REPORT_DIR = ROOT / "docs/revision/phase_7"
load_dotenv(BACKEND / ".env", override=False)
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from neo4j import GraphDatabase
from openai import OpenAI

from agent.memory import GraphMemory
from agent.context_evidence_v3 import graph_candidates, select_hybrid_memory


def run() -> dict:
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    auth = (os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", ""))
    if not auth[1]:
        raise RuntimeError("NEO4J_PASSWORD is not configured in backend/.env")

    driver = GraphDatabase.driver(uri, auth=auth, connection_timeout=8)
    memory = None
    owner = "phase7-neo4j-retest-" + uuid.uuid4().hex
    isolation_owner = owner + "-isolation"
    result = {"uri": uri, "database": "neo4j"}
    try:
        driver.verify_connectivity()
        with driver.session(database="system") as session:
            component = session.run(
                "CALL dbms.components() YIELD name, versions, edition "
                "RETURN name, versions[0] AS version, edition LIMIT 1"
            ).single(strict=True)
            databases = sorted(
                row["name"] for row in session.run("SHOW DATABASES YIELD name RETURN name")
            )
        if "neo4j" not in databases:
            raise RuntimeError(f"neo4j database is not online; databases={databases}")
        result.update({"server": component["name"], "version": component["version"],
                       "edition": component["edition"], "online_databases": databases})

        texts = [
            "What time did I say my work shift starts?",
            "My work shift starts at 8:30 on weekdays.",
            "I usually like noodles for lunch.",
            "The bus leaves at seven on Saturdays.",
            "My work shift starts at 11:00 at night.",
        ]
        embeddings = OpenAI(timeout=30, max_retries=0).embeddings.create(
            model="text-embedding-3-small", input=texts
        )
        vectors = [row.embedding for row in embeddings.data]
        memory = GraphMemory(uri, auth)
        if not memory.driver:
            raise RuntimeError("GraphMemory could not initialize a Neo4j driver")
        memory.verify_connection()
        for text, vector in zip(texts[1:4], vectors[1:4]):
            memory.add_turn(owner, text, "neutral", "", embedding=vector)
        memory.add_turn(isolation_owner, texts[4], "neutral", "", embedding=vectors[4])

        owner_rows = graph_candidates(memory, owner)
        owner_semantic = memory.get_semantic_candidates(owner, vectors[0], 80)
        selected = select_hybrid_memory(
            texts[0], owner_rows, owner_semantic, limit=4, token_budget=1200
        )
        isolated_rows = graph_candidates(memory, isolation_owner)
        isolated_semantic = memory.get_semantic_candidates(isolation_owner, vectors[0], 80)
        semantic_hit = bool(owner_semantic and "8:30" in (owner_semantic[0].get("input") or ""))
        hybrid_hit = bool(selected and "8:30" in (selected[0].get("input") or ""))
        owner_scoped = (
            len(owner_rows) == 3 and len(isolated_rows) == 1
            and all("11:00" not in (row.get("input") or "") for row in owner_semantic)
            and all("8:30" not in (row.get("input") or "") for row in isolated_semantic)
        )
        result.update({
            "connectivity": "pass",
            "graphmemory_connection": "pass",
            "stored_turns_owner": len(owner_rows),
            "semantic_candidates_owner": len(owner_semantic),
            "hybrid_selected_count": len(selected),
            "semantic_top_match": semantic_hit,
            "hybrid_top_match": hybrid_hit,
            "owner_scope_isolation": owner_scoped,
            "embedding_model": embeddings.model,
            "embedding_tokens": embeddings.usage.prompt_tokens,
        })
    finally:
        try:
            with driver.session(database="neo4j") as session:
                session.run("MATCH (u:User {id:$id}) DETACH DELETE u", id=owner).consume()
                session.run("MATCH (u:User {id:$id}) DETACH DELETE u", id=isolation_owner).consume()
                result["cleanup_remaining_fixture_nodes"] = session.run(
                    "MATCH (u:User) WHERE u.id IN [$a,$b] RETURN count(u) AS n",
                    a=owner, b=isolation_owner,
                ).single(strict=True)["n"]
        finally:
            if memory:
                memory.close()
            driver.close()

    result["checks_passed"] = (
        result.get("cleanup_remaining_fixture_nodes") == 0
        and all(result.get(key) is True for key in
                ("semantic_top_match", "hybrid_top_match", "owner_scope_isolation"))
        and "test_error" not in result
    )
    result["tested_at_utc"] = datetime.now(timezone.utc).isoformat()
    result["test_scope"] = "authenticated Neo4j connection, GraphMemory write/read, semantic and hybrid retrieval, owner isolation, fixture cleanup"
    artifact = REPORT_DIR / "neo4j_retest_result.json"
    result["result_artifact"] = artifact.relative_to(ROOT).as_posix()
    artifact.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["checks_passed"]:
        raise SystemExit(1)
    return result


if __name__ == "__main__":
    run()
