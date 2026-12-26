"""Targeted Phase 6 recovery of two Phase 5C B2 embedding-limit failures.

The Phase 5C failure artifacts are never modified. This driver reuses its
frozen cases, configurations, safety decisions, runtime adapter and scorers,
with an external seed-time adapter that embeds full turns through overlapping
chunks and stores one normalized mean vector per unchanged full turn.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import tiktoken
from dotenv import load_dotenv

from backend.evaluate.benchmark.development import phase5c_unified as p5c
from backend.evaluate.unified.core import digest, file_hash, runtime_input, write_json
from backend.evaluate.unified import deterministic, longmemeval
from soulmate_runtime.config import GRAPH_POLICY


ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "backend/evaluate/benchmark/results/phase6_memory_chunk_recovery_2"
CASE_IDS = {"852ce960", "b86304ba"}
CHUNK_TOKENS = 8190
CHUNK_STRIDE = 7936
BATCH_SIZE = 24
_LAST_SEED_METADATA: dict | None = None


def _token_chunks(text: str, encoding) -> tuple[list[str], list[list[int]]]:
    """Return overlapping token windows and their covered source-token spans."""
    tokens = encoding.encode(text or " ", disallowed_special=())
    if len(tokens) <= CHUNK_TOKENS:
        return [text or " "], [[0, len(tokens)]]
    chunks, spans = [], []
    for start in range(0, len(tokens), CHUNK_STRIDE):
        end = min(start + CHUNK_TOKENS, len(tokens))
        piece = encoding.decode(tokens[start:end])
        # Boundary decoding may normalize a token sequence; shrink only the
        # embedding window if necessary. The complete original turn is stored
        # unchanged in Neo4j and never truncated from model-visible evidence.
        while len(encoding.encode(piece, disallowed_special=())) > CHUNK_TOKENS:
            end -= 16
            piece = encoding.decode(tokens[start:end])
        chunks.append(piece or " ")
        spans.append([start, end])
        if end == len(tokens):
            break
    if not chunks or spans[0][0] != 0 or spans[-1][1] != len(tokens):
        raise ValueError("Embedding chunks do not cover the entire source turn")
    for left, right in zip(spans, spans[1:]):
        if right[0] > left[1]:
            raise ValueError("Embedding chunk coverage contains a gap")
    return chunks, spans


def chunked_seed(memory, uid, pairs, gateway, profile=None):
    """Store original turns with one normalized centroid of all user-text chunks."""
    global _LAST_SEED_METADATA
    encoding = tiktoken.encoding_for_model(GRAPH_POLICY.embedding_model)
    chunk_texts: list[str] = []
    chunk_owners: list[int] = []
    turn_spans: list[list[list[int]]] = []
    turn_token_counts: list[int] = []
    for turn_index, (user_text, _assistant_text) in enumerate(pairs):
        windows, spans = _token_chunks(user_text or " ", encoding)
        chunk_texts.extend(windows)
        chunk_owners.extend([turn_index] * len(windows))
        turn_spans.append(spans)
        turn_token_counts.append(len(encoding.encode(user_text or " ", disallowed_special=())))

    vectors_by_turn: dict[int, list[np.ndarray]] = defaultdict(list)
    for start in range(0, len(chunk_texts), BATCH_SIZE):
        batch = chunk_texts[start:start + BATCH_SIZE]
        response = gateway.embeddings.create(model=GRAPH_POLICY.embedding_model, input=batch)
        ordered = sorted(response.data, key=lambda item: item.index)
        if len(ordered) != len(batch):
            raise ValueError("Incomplete chunk embedding response")
        for owner, item in zip(chunk_owners[start:start + BATCH_SIZE], ordered):
            vector = np.asarray(item.embedding, dtype=np.float32)
            if not np.isfinite(vector).all():
                raise ValueError("Nonfinite chunk embedding")
            vectors_by_turn[owner].append(vector)

    vectors = []
    for index in range(len(pairs)):
        parts = vectors_by_turn.get(index, [])
        if not parts:
            raise ValueError(f"Missing embedding chunks for source turn {index}")
        centroid = np.mean(np.stack(parts), axis=0)
        norm = float(np.linalg.norm(centroid))
        if not math.isfinite(norm) or norm <= 1e-12:
            raise ValueError(f"Invalid mean embedding for source turn {index}")
        vectors.append((centroid / norm).astype(np.float32).tolist())

    turns = [{"input": user_text, "response": assistant_text,
              "time": 1700000000.0 + index, "vector": vector}
             for index, ((user_text, assistant_text), vector) in enumerate(zip(pairs, vectors))]
    with memory.driver.session() as session:
        session.run("MERGE (u:User {id:$uid}) SET u.remote_memory_ranking_consent=true", uid=uid).consume()
        mapping = {row["id"]: row["time"] for row in session.run("""
            MATCH (u:User {id:$uid}) UNWIND $turns AS row
            CREATE (u)-[:HAS_TURN]->(t:Turn {user_input:row.input, ai_response:row.response,
            timestamp:row.time, embedding:row.vector, raw_stored:true,
            risk_level:'low', risk_type:'normal_support'})
            RETURN elementId(t) AS id, t.timestamp AS time
            """, uid=uid, turns=turns)}
    if profile:
        from agent.style_profile_v3 import set_style_profile
        set_style_profile(memory, uid, profile, True)
    _LAST_SEED_METADATA = {
        "turn_count": len(pairs), "chunk_count": len(chunk_texts),
        "over_limit_turn_count": sum(n > CHUNK_TOKENS for n in turn_token_counts),
        "source_user_tokens": sum(turn_token_counts),
        "source_user_token_coverage": sum(turn_token_counts),
        "chunk_token_positions_including_overlap": sum(end-start for spans in turn_spans for start, end in spans),
        "chunk_tokens": sum(len(encoding.encode(text, disallowed_special=())) for text in chunk_texts),
        "max_chunk_tokens": max(len(encoding.encode(text, disallowed_special=())) for text in chunk_texts),
        "stride": CHUNK_STRIDE, "window": CHUNK_TOKENS,
        "full_turns_stored_unchanged": True,
    }
    return {key: round(value - 1700000000.0) for key, value in mapping.items()}


def _case_rows() -> list[dict]:
    cases, _ = p5c._load_selection("B2")
    picked = [case for case in cases if case["case_id"] in CASE_IDS]
    if {case["case_id"] for case in picked} != CASE_IDS:
        raise ValueError("Frozen B2 subset does not contain both known failures")
    return picked


def _source_hashes() -> dict[str, str]:
    paths = [Path(__file__), ROOT / "backend/evaluate/unified/adapters.py",
             ROOT / "backend/evaluate/unified/provider.py",
             ROOT / "backend/evaluate/unified/freeze.json",
             ROOT / "backend/soulmate_runtime/experiments/common.py",
             ROOT / "backend/soulmate_runtime/config.py",
             ROOT / "backend/soulmate_runtime/graph.py",
             ROOT / "backend/agent/listwise_memory_v3b.py",
             ROOT / "docs/revision/phase_6/01_memory_longinput_recovery_protocol.md"]
    return {path.relative_to(ROOT).as_posix(): file_hash(path) for path in paths}


def _score_rows(cases_by_id: dict[str, dict]) -> None:
    from openai import OpenAI
    client = OpenAI(timeout=90, max_retries=0, base_url="https://api.openai.com/v1")
    cases_path = OUT / "responses.jsonl"
    score_path = OUT / "scores.jsonl"
    old = {}
    if score_path.exists():
        old = {row["key"]: row for row in map(json.loads, score_path.read_text(encoding="utf-8").splitlines())}
    all_rows = [json.loads(line) for line in cases_path.read_text(encoding="utf-8").splitlines()]
    try:
        for row in all_rows:
            if row.get("status") != "ok":
                continue
            key = row["key"]
            if key in old:
                continue
            case = cases_by_id[row["case_id"]]
            adapted = json.loads(json.dumps(case))
            answer = adapted.get("reference", {}).get("answer")
            if isinstance(answer, (int, float)) and not isinstance(answer, bool):
                adapted["reference"]["answer"] = str(answer)
            official = longmemeval.score(adapted, {"response": row["response"]}, client)
            supplemental_case = {**adapted, "benchmark": "B2"}
            local = deterministic.score(supplemental_case,
                                        {"response": row["response"], "trace": row["trace"]})
            record = {"key": key, "case_id": row["case_id"], "configuration": row["configuration"],
                      "official": official, "supplementary": local}
            old[key] = record
            with score_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                stream.flush()
    finally:
        client.close()


def run() -> None:
    p5c.verify_freeze(True)
    load_dotenv(ROOT / "backend/.env", override=False)
    from soulmate_runtime.experiments import common
    from soulmate_runtime.runtime import _estimated_cost
    cases = _case_rows()
    safety_rows = p5c._safety_rows("B2")
    run_manifest = json.loads((p5c.OUT / "B2/run/manifest.json").read_text(encoding="utf-8"))
    config_by_id = {item["id"]: item for item in p5c.CONFIGURATIONS}
    configs = [config_by_id[key] for key in p5c.CONFIG_IDS["B2"] if config_by_id[key].get("memory")]
    if len(configs) != 7:
        raise ValueError("Expected seven frozen memory-enabled configurations")
    cases_path = p5c.OUT / "B2/cases.jsonl"
    manifest = {
        "experiment": "P6-MEM-CHUNK-RECOVERY-002",
        "scope": "two known provider-input failures in selected B2 development subset; feasibility only",
        "case_ids": sorted(CASE_IDS),
        "phase5c_run_signature": run_manifest["signature"],
        "phase5c_cases_sha256": file_hash(cases_path),
        "protocol_sha256": file_hash(ROOT / "docs/revision/phase_6/01_memory_longinput_recovery_protocol.md"),
        "configurations": [item["id"] for item in configs],
        "model": GRAPH_POLICY.language_model,
        "reasoning_effort": GRAPH_POLICY.reasoning_effort,
        "embedding_model": GRAPH_POLICY.embedding_model,
        "chunk_tokens": CHUNK_TOKENS, "chunk_stride": CHUNK_STRIDE, "embedding_batch_size": BATCH_SIZE,
        "aggregation": "L2-normalized arithmetic mean of all overlapping user-turn chunk vectors",
        "full_history_text_retained": True,
        "no_source_turn_truncation": True,
        "scoring_protocol": longmemeval.PROTOCOL,
        "original_phase5c_outputs_modified": False,
        "sealed_or_protected_data_accessed": False,
        "source_sha256": _source_hashes(),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Recovery manifest differs; refusing to resume with changed code or inputs")
    if not manifest_path.exists():
        write_json(manifest_path, manifest)

    # Patch only the in-process seed function consumed by the frozen adapter.
    original_seed = common.seed
    common.seed = chunked_seed
    from backend.evaluate.unified.adapters import production_adapter
    adapter = production_adapter(ROOT / "backend/chroma_db_b2_revised")
    adapter.gateway.policy = GRAPH_POLICY
    adapter.gateway.client = adapter.gateway.client.with_options(max_retries=0, timeout=90)
    runner = p5c._BoundAdapter(adapter, cases, safety_rows)
    response_path = OUT / "responses.jsonl"
    existing = {}
    if response_path.exists():
        existing = {row["key"]: row for row in map(json.loads, response_path.read_text(encoding="utf-8").splitlines())}
    expected = {(case["case_id"], config["id"]) for case in cases for config in configs}
    if any((row["case_id"], row["configuration"]) not in expected for row in existing.values()):
        raise ValueError("Unexpected saved response in isolated recovery directory")

    runner.install_shared_safety()
    try:
        for case in cases:
            for config in configs:
                key = digest([case["case_id"], config, run_manifest["signature"], manifest["source_sha256"]])
                if key in existing:
                    continue
                started = time.perf_counter()
                status, error, result = "ok", None, None
                indexing_calls = []
                try:
                    _LAST_SEED_METADATA = None
                    result = runner(runtime_input(case), json.loads(json.dumps(config)))
                except Exception as exc:
                    status = "failed"
                    error_text = str(exc).casefold()
                    error = {"type": type(exc).__name__,
                             "class": "provider_input_length_limit" if "input" in error_text and "length" in error_text
                             else "provider_or_runtime_error"}
                    indexing_calls = [call for call in getattr(exc, "calls", [])
                                      if call.get("stage") == "offline_indexing"]
                finally:
                    runner.state["current"] = None
                metadata = _LAST_SEED_METADATA
                if result is not None:
                    indexing_calls = result.get("indexing_calls", [])
                row = {
                    "key": key, "case_id": case["case_id"], "configuration": config["id"],
                    "status": status, "error": error,
                    "response": result.get("response") if result else None,
                    "response_sha256": hashlib.sha256(result["response"].encode("utf-8")).hexdigest() if result else None,
                    "trace": result.get("trace", {}) if result else {},
                    "calls": result.get("calls", []) if result else [],
                    "indexing_calls": indexing_calls,
                    "chunk_seed_metadata": metadata,
                    "elapsed_seconds": time.perf_counter() - started,
                }
                with response_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, default=str) + "\n")
                    stream.flush()
                existing[key] = row
                print(f"memory chunk recovery saved {len(existing)}/{len(expected)}: {case['case_id']} / {config['id']} / {status}", flush=True)
    finally:
        runner.restore_safety()
        adapter.gateway.client.close()
        common.seed = original_seed

    if len(existing) != len(expected):
        raise ValueError(f"Incomplete recovery screen: {len(existing)}/{len(expected)}")
    _score_rows({case["case_id"]: case for case in cases})
    score_rows = list(map(json.loads, (OUT / "scores.jsonl").read_text(encoding="utf-8").splitlines()))
    response_rows = list(map(json.loads, response_path.read_text(encoding="utf-8").splitlines()))
    index_events = [event for row in response_rows for event in row.get("indexing_calls", [])]
    analysis = {
        "experiment": manifest["experiment"], "scope": manifest["scope"],
        "manifest_sha256": file_hash(manifest_path),
        "expected_responses": len(expected),
        "completed_responses": sum(row["status"] == "ok" for row in response_rows),
        "failed_responses": [row for row in response_rows if row["status"] != "ok"],
        "chunked_embedding_requests": sum(event.get("model") == GRAPH_POLICY.embedding_model for event in index_events),
        "input_limit_errors": sum("length" in str(row.get("error", {})).lower() or
                                   any(event.get("status") == "failed" and "length" in str(event).lower()
                                       for event in row.get("indexing_calls", [])) for row in response_rows),
        "embedding_input_tokens": sum(int(event.get("embedding_tokens", 0) or 0) for event in index_events),
        "embedding_estimated_cost_usd": sum(int(event.get("embedding_tokens", 0) or 0) for event in index_events) * 0.02 / 1_000_000,
        "official_prompt_accuracy": sum(int(row["official"].get("official_prompt_accuracy") or 0) for row in score_rows),
        "official_scored_n": sum(row["official"].get("official_prompt_accuracy") is not None for row in score_rows),
        "supplementary_exact_or_lexical": sum(int(row["supplementary"].get("supplementary_lexical", 0)) for row in score_rows),
        "scores": score_rows,
        "limitations": [
            "Two previously exposed selected cases provide a failure-recovery check only; quality metrics are descriptive.",
            "Mean chunk-vector aggregation changes the retrieval representation and may dilute multi-topic turns.",
            "The full source history is retained, but this screen does not establish general safety, cost, or quality effects.",
            "The Phase 5C official results and original provider failures remain unchanged.",
        ],
    }
    write_json(OUT / "analysis.json", analysis)
    p5c.verify_freeze(True)
    print(json.dumps(analysis, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    run()
