"""Live synthetic cold/warm owner-cache pilot with privacy lifecycle checks.

This script uses only a new p9synthetic_* owner, real configured embedding and
ranking endpoints, and local Neo4j. It writes content hashes and usage metrics,
never the synthetic conversation text or model output.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BACKEND))

from dotenv import load_dotenv

from backend.evaluate.unified.core import file_hash, write_json
from backend.soulmate_runtime.experiments import common
from soulmate_runtime.config import GRAPH_POLICY
from soulmate_runtime.runtime import make_gateway, usage_scope
from agent.cached_listwise_memory_v3 import CachedOwnerListwiseV3, OwnerEmbeddingCache
from agent.listwise_memory_v3b import ListwiseMemorySelectorV3, document
from agent.memory_ranking_consent_v3 import set_remote_ranking_permission
from agent.context_evidence_v3 import format_memory, graph_candidates


OUT = ROOT / "backend/evaluate/benchmark/results/phase9/cache_pilot"
GATE = Path(__file__).with_name("phase9_adaptive_ranker.py")
CAMPAIGN = Path(__file__).with_name("phase9_campaign.py")
PROTOCOL = ROOT / "docs/revision/phase_9/00_protocol.md"


def _pairs() -> list[tuple[str, str]]:
    facts = [
        "I enjoy pottery after my shift and want a quiet evening activity.",
        "My favorite weeknight meal is lentil soup with lemon.",
        "I work as a library assistant and usually finish around six.",
        "I feel calmer after walking beside the river before dinner.",
        "I prefer gentle reminders in the morning, not late at night.",
        "My sister Nora lives in Halifax and likes mystery novels.",
        "I am learning to play the cello and practice on Sundays.",
        "When plans change suddenly I appreciate having a little notice.",
        "I like quiet cafes with plants when I read on weekends.",
        "My current project is organizing a neighborhood book exchange.",
        "I usually call my father on Wednesday evenings.",
        "I prefer suggestions that include one simple first step.",
        "My favorite color is forest green, especially for notebooks.",
        "I am trying to sleep before eleven on work nights.",
        "A short stretch break helps when my shoulders feel tense.",
        "I enjoy listening to instrumental jazz while cooking.",
        "I changed my weekend plan to visit the art museum Saturday.",
        "The old plan was Sunday, but Saturday is the current plan.",
        "I like clear explanations with a warm and direct tone.",
        "I am saving for a bicycle and prefer practical budget ideas.",
        "My close friend Mateo enjoys hiking in the early morning.",
        "I avoid very spicy food because it upsets my stomach.",
        "I feel more focused when I write a short list before starting.",
        "I enjoy sketching small buildings during my lunch break.",
        "My favorite season is autumn because the weather is mild.",
        "I prefer to make important decisions after sleeping on them.",
        "I have a dentist appointment next Thursday afternoon.",
        "When I am overwhelmed, a quiet check-in feels supportive.",
        "I like planning meals for three days at a time.",
        "I am learning basic Vietnamese phrases for a future trip.",
        "The library book club meets on the second Monday each month.",
        "I enjoy growing basil and mint on the kitchen windowsill.",
    ]
    return [(fact, f"I will keep that in mind for our conversation, note {i + 1}.")
            for i, fact in enumerate(facts)]


def _cleanup(memory, uid: str, prefix: str) -> int:
    if not prefix.startswith("p9synthetic_") or not uid.startswith(prefix):
        raise ValueError("Refusing cleanup outside the Phase 9 synthetic owner prefix")
    with memory.driver.session() as session:
        result = session.run("""MATCH (u:User {id:$uid})
            OPTIONAL MATCH (u)-[:HAS_TURN]->(t:Turn)
            WITH u, collect(t) AS turns
            WITH u, turns, size(turns) AS n
            FOREACH (t IN turns | DETACH DELETE t)
            DETACH DELETE u
            RETURN n""", uid=uid).single()
        return int(result["n"] or 0) if result else 0


def _cache_count(memory, uid: str) -> int:
    with memory.driver.session() as session:
        row = session.run("""MATCH (:User {id:$uid})-[:HAS_TURN]->(t:Turn)
            WHERE t.rank_embedding_v3 IS NOT NULL OR t.rank_embedding_sha256 IS NOT NULL OR t.rank_embedding_model IS NOT NULL
            RETURN count(t) AS n""", uid=uid).single()
        return int(row["n"] or 0)


def _owner_exists(memory, uid: str) -> bool:
    with memory.driver.session() as session:
        row = session.run("MATCH (u:User {id:$uid}) RETURN count(u) AS n", uid=uid).single()
        return bool(row and row["n"])


def _cache_scope(gateway, memory, uid: str) -> OwnerEmbeddingCache:
    # CachedOwnerEmbeddingCache needs Neo4j element IDs, so obtain them from the
    # just-created owner rather than using the synthetic labels above.
    rows = graph_candidates(memory, uid, max_candidates=2000)
    selector = ListwiseMemorySelectorV3(gateway)
    return OwnerEmbeddingCache(gateway, memory, uid, rows, selector.encoding)


def _summary_usage(events: list[dict]) -> dict:
    return {"events": len(events),
            "embedding_tokens": sum(int(row.get("input_tokens", 0) or 0) for row in events if row.get("kind") == "embedding"),
            "language_input_tokens": sum(int(row.get("input_tokens", 0) or 0) for row in events if row.get("kind") == "language"),
            "language_output_tokens": sum(int(row.get("output_tokens", 0) or 0) for row in events if row.get("kind") == "language"),
            "reasoning_tokens": sum(int(row.get("reasoning_output_tokens", 0) or 0) for row in events if row.get("kind") == "language"),
            "latency_seconds": round(sum(float(row.get("latency_s", 0) or 0) for row in events), 6)}


def run() -> dict:
    load_dotenv(ROOT / "backend/.env", override=False)
    memory = common.local_memory()
    gateway = make_gateway(policy=GRAPH_POLICY)
    gateway.client = gateway.client.with_options(max_retries=0, timeout=90)
    pairs = _pairs()
    prefix = "p9synthetic_" + uuid.uuid4().hex[:16] + "_"
    uid = prefix + "owner_a"
    uid_b = prefix + "owner_b"
    logs = {}
    report = None
    prompt_hashes = []
    original_rank_call = gateway.create

    def capture_rank_prompt(**kwargs):
        prompt_hashes.append(hashlib.sha256(json.dumps(
            kwargs.get("messages", []), ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest())
        return original_rank_call(**kwargs)

    gateway.create = capture_rank_prompt
    try:
        with usage_scope() as seed_events:
            common.seed(memory, uid, pairs, gateway)
        logs["seed"] = _summary_usage(seed_events)
        rows = graph_candidates(memory, uid, max_candidates=2000)
        if len(rows) != len(pairs):
            raise RuntimeError("Synthetic owner history size differs from the fixture")

        cached = CachedOwnerListwiseV3(gateway).for_user(memory, uid)
        query = "Which activities do I enjoy after work?"
        query_date = "2026-12-18"
        passes = []
        for label in ("cold", "warm_same_query", "warm_new_query"):
            current_query = query if label != "warm_new_query" else "What simple activity helps me unwind?"
            started = time.perf_counter()
            prompt_index = len(prompt_hashes)
            with usage_scope() as events:
                selected, metrics = cached.select(current_query, rows,
                    question_date=query_date, token_budget=1200, limit=10)
            passes.append({"condition": label, "selected_count": len(selected),
                "selected_evidence_sha256": hashlib.sha256(format_memory(selected).encode("utf-8")).hexdigest(),
                "rank_embedding_cache_hits": int(metrics.get("embedding_cache_hits", 0) or 0),
                "rank_embedding_cache_misses": int(metrics.get("embedding_cache_misses", 0) or 0),
                "selector_wall_seconds": round(time.perf_counter() - started, 6),
                "rank_prompt_sha256": prompt_hashes[prompt_index] if len(prompt_hashes) > prompt_index else None,
                "usage": _summary_usage(events)})
        logs["stateful_owner_passes"] = passes

        # Run the uncached implementation against the same owner data and query.
        # The model's listwise output may be nondeterministic; compare both vector
        # work and evidence hashes, and state that limitation explicitly.
        prompt_index = len(prompt_hashes)
        with usage_scope() as uncached_events:
            uncached_rows, uncached_metrics = ListwiseMemorySelectorV3(gateway).select(
                query, rows, question_date=query_date, token_budget=1200, limit=10)
        uncached_hash = hashlib.sha256(format_memory(uncached_rows).encode("utf-8")).hexdigest()
        logs["uncached_equivalence_control"] = {
            "embedding_tokens": int(uncached_metrics.get("embedding_input_tokens", 0) or 0),
            "selected_evidence_sha256": uncached_hash,
            "matches_cold_selected_evidence": uncached_hash == passes[0]["selected_evidence_sha256"],
            "rank_prompt_sha256": prompt_hashes[prompt_index] if len(prompt_hashes) > prompt_index else None,
            "cached_and_uncached_prompt_inputs_match": bool(
                prompt_hashes and prompt_hashes[0] == prompt_hashes[prompt_index]),
            "usage": _summary_usage(uncached_events),
            "interpretation": "Vector caching is lossless when text/model/hash match; the listwise generation itself is stochastic and its selected evidence hash is a single-pair diagnostic.",
        }

        # Cache keys are scoped by owner. B receives the same synthetic text but
        # must not be able to load A's stored rank vectors.
        with usage_scope() as seed_b_events:
            common.seed(memory, uid_b, pairs, gateway)
        logs["second_owner_seed"] = _summary_usage(seed_b_events)
        rows_b = graph_candidates(memory, uid_b, max_candidates=2000)
        scope_b = _cache_scope(gateway, memory, uid_b)
        if scope_b.hits != 0 or scope_b.cached:
            raise RuntimeError("Owner B unexpectedly read owner A's cache vectors")
        logs["owner_isolation"] = {"owner_a_cached_turns": _cache_count(memory, uid),
                                   "owner_b_cached_turns_before_rank": _cache_count(memory, uid_b),
                                   "owner_b_cache_rows_loaded": len(scope_b.cached),
                                   "passed": True}

        # Compare stored, owner-scoped vectors with a fresh call on identical
        # rank-document text. The direct equality check is separate from the
        # stochastic listwise output comparison above.
        cached_scope = OwnerEmbeddingCache(gateway, memory, uid, rows,
                                           ListwiseMemorySelectorV3(gateway).encoding)
        rank_docs = [document(row) for row in rows]
        first_batch = [query, *rank_docs[:23]]
        with usage_scope() as vector_check_events:
            fresh_first = gateway.embeddings.create(model=GRAPH_POLICY.embedding_model, input=first_batch)
            fresh_second = gateway.embeddings.create(model=GRAPH_POLICY.embedding_model, input=rank_docs[23:])
        fresh_items = (sorted(fresh_first.data, key=lambda item: item.index)[1:] +
                       sorted(fresh_second.data, key=lambda item: item.index))
        exact_vectors = 0
        close_vectors = 0
        cached_vectors_found = 0
        maximum_absolute_error = 0.0
        cosine_values = []
        for row, rank_doc, item in zip(rows, rank_docs, fresh_items):
            cached_vector = cached_scope.cached.get((row["record_id"], hashlib.sha256(rank_doc.encode("utf-8")).hexdigest()))
            if cached_vector is not None:
                cached_vectors_found += 1
                cached_array = np.asarray(cached_vector, dtype=np.float32)
                fresh_array = np.asarray(item.embedding, dtype=np.float32)
                cosine_values.append(float(np.dot(cached_array, fresh_array) /
                                           max(np.linalg.norm(cached_array) * np.linalg.norm(fresh_array), 1e-12)))
                if np.array_equal(cached_array, fresh_array):
                    exact_vectors += 1
                error = float(np.max(np.abs(cached_array - fresh_array)))
                maximum_absolute_error = max(maximum_absolute_error, error)
                if np.allclose(cached_array, fresh_array, rtol=0.0, atol=1e-6):
                    close_vectors += 1
        logs["vector_equivalence"] = {
            "cached_vectors_compared": len(rows),
            "cached_vectors_found": cached_vectors_found,
            "exact_float32_matches": exact_vectors,
            "within_1e-6_absolute_tolerance": close_vectors,
            "maximum_absolute_error": maximum_absolute_error,
            "mean_cosine_similarity": float(np.mean(cosine_values)) if cosine_values else None,
            "minimum_cosine_similarity": min(cosine_values) if cosine_values else None,
            "fresh_provider_embedding_tokens": int(getattr(fresh_first.usage, "prompt_tokens", 0) or 0) +
                int(getattr(fresh_second.usage, "prompt_tokens", 0) or 0),
            "usage": _summary_usage(vector_check_events),
            "passed": close_vectors == len(rows),
        }

        # A changed full-turn rank document invalidates its old content hash.
        set_remote_ranking_permission(memory, uid_b, True)
        owner_b_cache = OwnerEmbeddingCache(gateway, memory, uid_b, rows_b,
                                            ListwiseMemorySelectorV3(gateway).encoding)
        owner_b_cache.embed(model=GRAPH_POLICY.embedding_model,
                            input=[document(row) for row in rows_b])
        target_b_id = rows_b[0]["record_id"]
        with memory.driver.session() as session:
            session.run("""MATCH (:User {id:$uid})-[:HAS_TURN]->(t:Turn)
                WHERE elementId(t)=$id SET t.user_input=$value""",
                uid=uid_b, id=target_b_id, value="I now enjoy watercolour painting after work.").consume()
        changed_rows = graph_candidates(memory, uid_b, max_candidates=2000)
        old_count = _cache_count(memory, uid_b)
        scoped_changed = OwnerEmbeddingCache(gateway, memory, uid_b, changed_rows,
                                             ListwiseMemorySelectorV3(gateway).encoding)
        changed_row = next(row for row in changed_rows if row["record_id"] == target_b_id)
        changed_text = document(changed_row)
        changed_vector_result = scoped_changed.embed(model=GRAPH_POLICY.embedding_model,
                                                      input=[changed_text])
        logs["content_invalidation"] = {
            "cached_turns_before_change": old_count,
            "new_document_embedding_misses": scoped_changed.misses,
            "new_document_embedding_hits": scoped_changed.hits,
            "provider_embedding_tokens": int(getattr(changed_vector_result.usage, "prompt_tokens", 0) or 0),
            "passed": scoped_changed.misses == 1 and scoped_changed.hits == 0,
        }
        if not logs["content_invalidation"]["passed"]:
            raise RuntimeError("Content change did not invalidate the cached rank vector")

        # Deleting one turn removes its cached property by deleting the turn.
        with memory.driver.session() as session:
            session.run("""MATCH (:User {id:$uid})-[:HAS_TURN]->(t:Turn)
                WHERE elementId(t)=$id DETACH DELETE t""", uid=uid, id=rows[-1]["record_id"]).consume()
        logs["turn_deletion"] = {"remaining_cached_turns": _cache_count(memory, uid)}

        # Consent revocation clears all stored rank vectors for that owner.
        set_remote_ranking_permission(memory, uid, False)
        logs["consent_revocation"] = {"cached_turns_after_revoke": _cache_count(memory, uid),
                                      "permission": False,
                                      "passed": _cache_count(memory, uid) == 0}
        if not logs["consent_revocation"]["passed"]:
            raise RuntimeError("Consent revocation left rank vectors persisted")

        report = {
            "experiment": "P9-CACHE-001",
            "status": "complete" if logs["vector_equivalence"]["passed"] else "complete_with_vector_equivalence_failure",
            "cohort": "32 newly authored synthetic turns; two synthetic owners; local Neo4j; current configured embedding and ranker models",
            "owner_prefix_sha256": hashlib.sha256(prefix.encode("utf-8")).hexdigest(),
            "model_policy": {"generation": GRAPH_POLICY.language_model,
                             "reasoning_effort": GRAPH_POLICY.reasoning_effort,
                             "embedding": GRAPH_POLICY.embedding_model},
            "metrics": logs,
            "eviction": {"explicit_lru_or_ttl": False,
                         "available_lifecycle_deletion": "consent revocation removes rank vectors; turn deletion removes its rank vectors; owner cleanup deletes owner and turns",
                         "decision": "No cache-specific eviction policy exists. This is a storage growth limitation; the pilot verified revocation/turn deletion but did not invent a size cap without a workload basis."},
            "source_hashes": {str(path.relative_to(ROOT)): file_hash(path) for path in
                              (GATE, CAMPAIGN, PROTOCOL, Path(__file__),
                               ROOT / "backend/agent/cached_listwise_memory_v3.py",
                               ROOT / "backend/agent/listwise_memory_v3b.py")},
            "raw_synthetic_text_or_model_output_persisted": False,
        }
    finally:
        gateway.create = original_rank_call
        cleanup = {}
        try:
            if uid.startswith(prefix):
                cleanup["owner_a_deleted_turns"] = _cleanup(memory, uid, prefix)
            if uid_b.startswith(prefix):
                cleanup["owner_b_deleted_turns"] = _cleanup(memory, uid_b, prefix)
            cleanup["owner_a_still_exists"] = _owner_exists(memory, uid)
            cleanup["owner_b_still_exists"] = _owner_exists(memory, uid_b)
            cleanup["passed"] = not cleanup["owner_a_still_exists"] and not cleanup["owner_b_still_exists"]
        finally:
            memory.close()
        if report is not None:
            report["cleanup"] = cleanup
            OUT.mkdir(parents=True, exist_ok=True)
            write_json(OUT / "live_cache_pilot.json", report)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run()

