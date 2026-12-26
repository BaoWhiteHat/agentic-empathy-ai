"""All-150 local open-weight matched B2 memory comparison.

This is a separate development experiment from the incomplete API-model run.
It makes no external model API calls and does not decode the sealed partition.
"""
from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
BACKEND = ROOT / "backend"
BENCHMARK = BACKEND / "evaluate/benchmark"
DEV = BENCHMARK / "development"
RESULTS = BENCHMARK / "results"
OUT_DIR = RESULTS / "phase5_refinement/v3_memory_controls_b2_additional150_local_20261215"
BASE_PATH = OUT_DIR / "base_retrieval.jsonl"
CASE_PATH = OUT_DIR / "case_results.jsonl"
JUDGE_PATH = OUT_DIR / "judge_results.jsonl"
ERROR_PATH = OUT_DIR / "errors.jsonl"
MANIFEST_PATH = OUT_DIR / "run_manifest.json"
PREFLIGHT_PATH = OUT_DIR / "preflight.json"
PROTOCOL_PATH = DEV / "memory_retrieval_b2_additional150_local_protocol.md"
VECTOR_DIR = OUT_DIR / "turn_embeddings"
SPLIT_PATH = RESULTS / "independent_final/b2_longmemeval_s_split_manifest.json"
SOURCE_PATH = BACKEND / "data/LongMemEval/longmemeval_s_cleaned.json"

sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BENCHMARK))
sys.path.insert(0, str(DEV))

from agent.context_v3 import select_hybrid_memory  # noqa: E402
from agent.perception import PerceptionAgent  # noqa: E402
from memory_local_model_client import GPU_PYTHON, LocalModelWorker  # noqa: E402
from run_benchmark_b2_200_revised import create_turn_document, prepare_history, score_answer  # noqa: E402
import dev_v3_memory_control_comparison as controls  # noqa: E402
import run_v3_memory_control_b2_200 as prior  # noqa: E402
import run_v3_memory_controls_b2_additional150 as source_helpers  # noqa: E402

MAX_TURNS = 10
TOKEN_BUDGET = 1500
RERANK_CANDIDATES = 50
LISTWISE_CANDIDATES = 20
LISTWISE_TEXT_TOKENS = 160
GENERATOR_MAX_TOKENS = 220
GENERATOR_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
GENERATOR_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
JUDGE_MODEL = "microsoft/Phi-4-mini-instruct"
JUDGE_REVISION = "cfbefacb99257ffa30c83adab238a50856ac3083"
EMBEDDER_MODEL = "intfloat/e5-small-v2"
EMBEDDER_REVISION = "ffb93f3bd4047442299a41ebb6fa998a38507c52"
METHODS = [
    "recent_history_native",
    "recent_history_budget_matched",
    "graphmemory_v1_native",
    "graphmemory_v1_budget_matched",
    "current_hybrid_v3_e5",
    "bm25",
    "hybrid_rrf_mmr_e5",
    "qwen_listwise_e5_rrf",
    "minilm_rerank_e5_rrf",
    "bge_rerank_e5_rrf",
    "qwen_query_reform_e5_rrf_mmr",
]
UNCAPPED = {"recent_history_native", "graphmemory_v1_native"}
DIMENSIONS = (
    "factual_grounding",
    "completeness",
    "appropriate_uncertainty",
    "relevance",
    "natural_supportive_tone",
)
GENERATION_SYSTEM = controls.SYSTEM_PROMPT
REWRITE_SYSTEM = source_helpers.REWRITE_PROMPT
LISTWISE_SYSTEM = (
    "Rank candidate conversational-memory passages for answering the user's question. Return only JSON "
    "as {\"ranked_ids\":[...]}, ordered from most to least useful. Favor direct factual evidence, evidence "
    "needed across sessions, and the correct time/version. Do not answer or invent facts."
)
JUDGE_SYSTEM = (
    "Blindly rate one conversational-memory answer using only its supplied retrieved history for factual support. "
    "Score factual_grounding, completeness, appropriate_uncertainty, relevance, and natural_supportive_tone as "
    "integers from 1 to 5. A 5 is strong and a 1 is poor; do not reward unsupported claims or infer the retrieval method. "
    "Return compact JSON only as {\"scores\":{\"factual_grounding\":1,\"completeness\":1,"
    "\"appropriate_uncertainty\":1,\"relevance\":1,\"natural_supportive_tone\":1}}."
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def historical_policy_fingerprint() -> dict[str, str]:
    paths = {
        "split_manifest": SPLIT_PATH,
        "source_dataset": SOURCE_PATH,
        "historical_case_manifest": RESULTS / "b2_200_revised/evaluation_sample_manifest.json",
        "historical_graphmemory_log": RESULTS / "b2_200_revised/retrieval_log.jsonl",
        "historical_recent_history_csv": RESULTS / "b2_200_recent_history/offline_recent_selection.csv",
        "historical_emotions_csv": source_helpers.OLD_B2_GENERATED,
        "historical_policy_code": Path(source_helpers.__file__),
        "control_reconstruction_code": Path(controls.__file__),
        "history_preparation_code": BENCHMARK / "run_benchmark_b2_200_revised.py",
    }
    return {key: sha256(path) for key, path in paths.items()}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, default=lambda item: item.item()) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def encode_jsonl(rows: list[dict], path: Path) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, default=lambda item: item.item()) + "\n" for row in rows),
        encoding="utf-8",
    )


def checkpoint_rows(path: Path, allowlist: list[str]) -> dict[str, dict]:
    rows = read_jsonl(path)
    by_id = {str(row["case_id"]): row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError(f"Duplicate case IDs in checkpoint: {path.name}")
    if set(by_id) - set(allowlist):
        raise ValueError(f"Checkpoint contains IDs outside the additional-development allowlist: {path.name}")
    return by_id


def save_manifest(split: dict, allowlist: list[str], status: str, counts: dict, extra: dict | None = None) -> None:
    manifest = {
        "status": status,
        "experiment": "All-150 matched local open-weight 11-arm memory comparison on additional B2 development IDs.",
        "designation": "development sensitivity analysis; distinct from GPT-4o-mini/GPT-6 API run and not final validation",
        "case_count": len(allowlist),
        "development_case_ids_sha256": hashlib.sha256("\n".join(allowlist).encode("utf-8")).hexdigest(),
        "development_split_manifest_sha256": sha256(SPLIT_PATH),
        "source_sha256": split["source_sha256"],
        "final_holdout_accessed": False,
        "decoded_case_allowlist": "development_case_ids.additional_150 only",
        "non_allowlisted_source_objects": "only first scalar question_id inspected to skip; non-allowlisted payloads are discarded without decoding",
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "models": {
            "generator_query_reformulator_listwise": {
                "id": GENERATOR_MODEL, "revision": GENERATOR_REVISION, "license": "Apache-2.0",
                "runtime": "NF4 4-bit double quantization; greedy decoding",
            },
            "quality_judge": {
                "id": JUDGE_MODEL, "revision": JUDGE_REVISION, "license": "MIT",
                "runtime": "NF4 4-bit double quantization; one unlabeled arm per call",
            },
            "dense_encoder": {
                "id": EMBEDDER_MODEL, "revision": EMBEDDER_REVISION, "license": "MIT",
                "pooling": "attention-mask mean pooling, L2 normalization, max cosine over 480-token passages with 96-token overlap",
            },
            "minilm": {"id": source_helpers.MINILM_ID, "revision": source_helpers.MINILM_REVISION, "pair_limit": 512},
            "bge": {"id": source_helpers.BGE_ID, "revision": source_helpers.BGE_REVISION, "pair_limit": 512, "license": "Apache-2.0"},
        },
        "generation_model": GENERATOR_MODEL,
        "judge_model": JUDGE_MODEL,
        "embedding_model": EMBEDDER_MODEL,
        "context_tokenizer": controls.ENC.name,
        "token_budget": TOKEN_BUDGET,
        "listwise_reranker_policy": {
            "candidate_pool": "top-20 from shared BM25+dense RRF pool",
            "passage_limit_tokens": LISTWISE_TEXT_TOKENS,
            "truncation": "right-truncate each candidate with the Qwen tokenizer before listwise ranking",
        },
        "native_uncapped_methods": sorted(UNCAPPED),
        "methods": METHODS,
        "generation_prompt_sha256": hashlib.sha256(GENERATION_SYSTEM.encode("utf-8")).hexdigest(),
        "rewrite_prompt_sha256": hashlib.sha256(REWRITE_SYSTEM.encode("utf-8")).hexdigest(),
        "listwise_prompt_sha256": hashlib.sha256(LISTWISE_SYSTEM.encode("utf-8")).hexdigest(),
        "judge_prompt_sha256": hashlib.sha256(JUDGE_SYSTEM.encode("utf-8")).hexdigest(),
        "local_api_expenditure_usd": 0.0,
        "counts": counts,
        "policy_reconstruction": "Recent History and GraphMemory v1 selectors match all 200 frozen historical B2 outputs exactly.",
    }
    if extra:
        manifest.update(extra)
    atomic_json(MANIFEST_PATH, manifest)


def local_embedding_scores(embedding: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    query = np.asarray(embedding["query_vector"], dtype=np.float32)
    nested = embedding["turn_vectors"]
    flat, owners = [], []
    for owner, chunks in enumerate(nested):
        for vector in chunks:
            flat.append(vector)
            owners.append(owner)
    flat_vectors = np.asarray(flat, dtype=np.float32)
    owner_array = np.asarray(owners, dtype=np.int32)
    scores = np.full(len(nested), -1.0, dtype=np.float32)
    dots = flat_vectors @ query
    np.maximum.at(scores, owner_array, dots)
    return query, flat_vectors, owner_array, scores


def save_turn_vectors(case_id: str, query: np.ndarray, vectors: np.ndarray, owners: np.ndarray) -> None:
    VECTOR_DIR.mkdir(parents=True, exist_ok=True)
    path = VECTOR_DIR / f"{case_id}.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, query=query, vectors=vectors, owners=owners)
    os.replace(tmp, path)


def load_turn_vectors(case_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = VECTOR_DIR / f"{case_id}.npz"
    with np.load(path) as pack:
        return pack["query"].astype(np.float32), pack["vectors"].astype(np.float32), pack["owners"].astype(np.int32)


def scores_for_query(query: np.ndarray, vectors: np.ndarray, owners: np.ndarray, turn_count: int) -> np.ndarray:
    values = np.full(turn_count, -1.0, dtype=np.float32)
    np.maximum.at(values, owners, vectors @ query)
    return values


def pack_method_contexts(selections: dict[str, list[str]], turn_by_id: dict[str, dict]) -> tuple[dict[str, str], dict[str, int]]:
    contexts = {method: controls.render_context(ids, turn_by_id) for method, ids in selections.items()}
    tokens = {
        method: len(controls.ENC.encode(context, disallowed_special=()))
        for method, context in contexts.items()
    }
    for method, count in tokens.items():
        if method not in UNCAPPED and count > TOKEN_BUDGET:
            raise AssertionError(f"{method} exceeded the 1,500-token context cap: {count}")
    return contexts, tokens


def evidence_metrics(
    selections: dict[str, list[str]],
    token_counts: dict[str, int],
    turn_by_id: dict[str, dict],
    evidence_sessions: set[str],
) -> dict:
    output = {}
    for method, ids in selections.items():
        sessions = [str(turn_by_id[record_id]["session_id"]) for record_id in ids]
        hits = set(sessions) & evidence_sessions
        output[method] = {
            "selected_turn_ids": ids,
            "selected_session_ids": sessions,
            "selected_turn_count": len(ids),
            "selected_context_tokens_o200k": int(token_counts[method]),
            "context_budget_policy": "historical native max-ten-turn policy, uncapped" if method in UNCAPPED else "1,500 o200k token cap",
            "evidence_session_hits": len(hits),
            "available_evidence_sessions": len(evidence_sessions),
            "evidence_session_recall": len(hits) / max(1, len(evidence_sessions)),
        }
    return output


def run_base_retrieval_case(
    case_id: str,
    case: dict,
    emotion: str,
    encoder: LocalModelWorker,
    crossencoder,
) -> dict:
    history = prepare_history(case)
    turns = history["turns"]
    if not turns:
        raise ValueError(f"No eligible history turns for allowlisted case {case_id}")
    question = str(case["question"])
    question_date = str(case["question_date"])
    turn_by_id = {str(turn["record_id"]): turn for turn in turns}
    docs = [create_turn_document(turn) for turn in turns]
    embedding = encoder.request("embed_history", question=question, documents=docs)
    query, flat_vectors, owners, cosine_scores = local_embedding_scores(embedding)

    recent_ids = [str(turn["record_id"]) for turn in turns[-MAX_TURNS:]]
    graph_ids = source_helpers.graphmemory_v1_ids(question, turns, emotion)
    recent_budget_ids = controls.pack_recent_budget(recent_ids, turn_by_id)
    graph_budget_ids = controls.pack_graphmemory_budget(graph_ids, turns, turn_by_id)
    bm_order, bm25_seconds = prior.bm25_order(question, turns, docs)
    dense_order = sorted(range(len(turns)), key=lambda i: (-float(cosine_scores[i]), -float(turns[i]["timestamp"]), i))
    fused_order, fused_scores = prior.rrf([bm_order, dense_order], turns)
    fused_candidates = fused_order[:min(RERANK_CANDIDATES, len(fused_order))]

    current_records = [
        {"input": turn["user_input"], "response": turn["assistant_response"], "time": turn["timestamp"], "record_id": turn["record_id"]}
        for turn in sorted(turns, key=lambda item: -float(item["timestamp"]))
    ]
    cosine_by_id = {str(turn["record_id"]): float(cosine_scores[index]) for index, turn in enumerate(turns)}
    semantic = sorted(
        [{**row, "similarity": cosine_by_id[str(row["record_id"])]} for row in current_records],
        key=lambda item: (-item["similarity"], -float(item["time"])),
    )[:80]
    selector_started = time.perf_counter()
    current_rows = select_hybrid_memory(
        question, current_records, semantic, limit=MAX_TURNS, token_budget=TOKEN_BUDGET
    )
    current_ids: list[str] = []
    for row in current_rows:
        candidate = [*current_ids, str(row["record_id"])]
        if len(controls.ENC.encode(controls.render_context(candidate, turn_by_id), disallowed_special=())) <= TOKEN_BUDGET:
            current_ids.append(str(row["record_id"]))
    current_seconds = time.perf_counter() - selector_started

    mmr_started = time.perf_counter()
    mmr_indices = prior.mmr_order(fused_order, fused_scores, turns, docs)
    mmr_seconds = time.perf_counter() - mmr_started
    mmr_ids = [str(turns[index]["record_id"]) for index in mmr_indices]

    minilm_docs = [docs[index] for index in fused_candidates]
    minilm_raw, minilm_tokens, minilm_seconds = crossencoder.score("minilm", question, minilm_docs)
    bge_raw, bge_tokens, bge_seconds = crossencoder.score("bge", question, minilm_docs)
    minilm_order = source_helpers.rank_from_scores(
        fused_candidates, {idx: minilm_raw[pos] for pos, idx in enumerate(fused_candidates)}, turns
    )
    bge_order = source_helpers.rank_from_scores(
        fused_candidates, {idx: bge_raw[pos] for pos, idx in enumerate(fused_candidates)}, turns
    )

    selections = {
        "recent_history_native": recent_ids,
        "recent_history_budget_matched": recent_budget_ids,
        "graphmemory_v1_native": graph_ids,
        "graphmemory_v1_budget_matched": graph_budget_ids,
        "current_hybrid_v3_e5": current_ids,
        "bm25": prior.pack_ranked(bm_order[:50], turns, turn_by_id),
        "hybrid_rrf_mmr_e5": mmr_ids,
        "minilm_rerank_e5_rrf": prior.pack_ranked(minilm_order, turns, turn_by_id),
        "bge_rerank_e5_rrf": prior.pack_ranked(bge_order, turns, turn_by_id),
    }
    contexts, context_tokens = pack_method_contexts(selections, turn_by_id)
    evidence_sessions = set(map(str, history["eligible_evidence_session_ids"]))
    retrieval = evidence_metrics(selections, context_tokens, turn_by_id, evidence_sessions)
    retrieval["bm25"]["selection_s"] = round(bm25_seconds, 6)
    retrieval["current_hybrid_v3_e5"]["selection_s"] = round(embedding["latency_s"] + current_seconds, 6)
    retrieval["hybrid_rrf_mmr_e5"]["selection_s"] = round(embedding["latency_s"] + mmr_seconds, 6)
    retrieval["minilm_rerank_e5_rrf"]["selection_s"] = round(embedding["latency_s"] + minilm_seconds, 6)
    retrieval["bge_rerank_e5_rrf"]["selection_s"] = round(embedding["latency_s"] + bge_seconds, 6)

    case_row = {
        "case_id": case_id,
        "question_type": case.get("question_type"),
        "question": question,
        "question_date": question_date,
        "gold_answer_for_posthoc_metrics_only": str(case["answer"]),
        "available_turn_count": len(turns),
        "available_evidence_session_count": len(evidence_sessions),
        "query_emotion": emotion,
        "turns": turns,
        "documents": docs,
        "evidence_sessions": sorted(evidence_sessions),
        "retrieval": retrieval,
        "contexts": contexts,
        "bm25_order": bm_order,
        "dense_order": dense_order,
        "fused_order": fused_order,
        "fused_scores": {str(key): float(value) for key, value in fused_scores.items()},
        "embedding_usage": {
            "model": embedding["model"],
            "revision": embedding["revision"],
            "input_tokens": int(embedding["input_tokens"]),
            "latency_s": float(embedding["latency_s"]),
            "chunks_per_turn": embedding["chunks_per_turn"],
            "indexed_turn_documents": len(docs),
        },
        "cross_encoder_usage": {
            "pool": "same top-50 local-E5 RRF candidates for both cross-encoders",
            "pair_max_length": 512,
            "minilm_token_count": int(minilm_tokens),
            "minilm_latency_s": float(minilm_seconds),
            "bge_token_count": int(bge_tokens),
            "bge_latency_s": float(bge_seconds),
            "device": crossencoder.info.get("device"),
        },
    }
    # Preserve a compressed vector file for the reformulated-query stage.
    nested = embedding["turn_vectors"]
    flat = np.asarray([vector for chunk_list in nested for vector in chunk_list], dtype=np.float32)
    owner_ids = np.asarray(
        [owner for owner, chunk_list in enumerate(nested) for _ in chunk_list],
        dtype=np.int32,
    )
    save_turn_vectors(case_id, query, flat, owner_ids)
    return case_row


def parse_json_object(text: str, *, return_repair: bool = False):
    def result(value: dict, repaired: bool = False):
        return (value, repaired) if return_repair else value

    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return result(value)
    except (TypeError, json.JSONDecodeError):
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            value = json.loads(match.group(0))
            if isinstance(value, dict):
                return result(value)
        except json.JSONDecodeError:
            pass
    # Some local judge completions stop immediately after a complete nested
    # score object. Accept only a syntactically complete object after adding
    # missing closing braces; never infer or fill missing dimensions/values.
    candidate = text.rstrip()
    for missing in range(1, 3):
        candidate += "}"
        try:
            value = json.loads(candidate)
            if isinstance(value, dict):
                return result(value, repaired=True)
        except json.JSONDecodeError:
            continue
    return ( {}, False) if return_repair else {}


def local_listwise_order(
    worker: LocalModelWorker,
    question: str,
    question_date: str,
    turns: list[dict],
    docs: list[str],
    candidates: list[int],
) -> tuple[list[int], dict]:
    shortlist = candidates[:LISTWISE_CANDIDATES]
    clipped = worker.request(
        "truncate_texts",
        texts=[docs[index] for index in shortlist],
        max_tokens=LISTWISE_TEXT_TOKENS,
    )
    candidate_rows = [
        {"id": str(index), "date": str(turns[index]["session_date"]), "text": clipped["texts"][position]}
        for position, index in enumerate(shortlist)
    ]
    started = time.perf_counter()
    result = worker.request(
        "generate",
        messages=[
            {"role": "system", "content": LISTWISE_SYSTEM},
            {"role": "user", "content": json.dumps({
                "question": question,
                "question_date": question_date,
                "candidate_memories": candidate_rows,
            }, ensure_ascii=False)},
        ],
        max_new_tokens=350,
    )
    payload, json_repaired = parse_json_object(result["text"], return_repair=True)
    raw = payload.get("ranked_ids", [])
    allowed = {str(index) for index in shortlist}
    order: list[int] = []
    for value in raw if isinstance(raw, list) else []:
        item = str(value)
        if item in allowed and int(item) not in order:
            order.append(int(item))
    valid_count = len(order)
    order.extend(index for index in shortlist if index not in order)
    order.extend(candidates[LISTWISE_CANDIDATES:])
    return order, {
        "model": result["model"],
        "revision": result["revision"],
        "input_tokens": int(result["input_tokens"]),
        "output_tokens": int(result["output_tokens"]),
        "latency_s": float(result["latency_s"]),
        "json_repaired_missing_closer": json_repaired,
        "shortlist_candidate_count": len(shortlist),
        "valid_order_count": valid_count,
        "passage_clip_tokens": LISTWISE_TEXT_TOKENS,
        "clipped_candidate_count": sum(int(value >= LISTWISE_TEXT_TOKENS) for value in clipped["token_counts"]),
        "selection_wall_s": round(time.perf_counter() - started, 6),
    }


def local_query_reformulation(worker: LocalModelWorker, question: str) -> tuple[list[str], dict]:
    started = time.perf_counter()
    result = worker.request(
        "generate",
        messages=[
            {"role": "system", "content": REWRITE_SYSTEM},
            {"role": "user", "content": json.dumps({"question": question}, ensure_ascii=False)},
        ],
        max_new_tokens=180,
    )
    payload = parse_json_object(result["text"])
    raw_queries = payload.get("queries", [])
    queries: list[str] = []
    if isinstance(raw_queries, list):
        for item in raw_queries:
            if isinstance(item, str):
                value = " ".join(item.split())[:256]
                if value and value.casefold() != question.casefold() and value not in queries:
                    queries.append(value)
            if len(queries) == 2:
                break
    return queries, {
        "model": result["model"],
        "revision": result["revision"],
        "queries": queries,
        "response_valid": isinstance(raw_queries, list),
        "input_tokens": int(result["input_tokens"]),
        "output_tokens": int(result["output_tokens"]),
        "latency_s": float(result["latency_s"]),
        "wall_s": round(time.perf_counter() - started, 6),
    }


def make_local_judgment(
    worker: LocalModelWorker,
    question: str,
    context: str,
    answer: str,
) -> dict:
    result = worker.request(
        "generate",
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": json.dumps({
                "question": question,
                "retrieved_history": context,
                "answer": answer,
            }, ensure_ascii=False)},
        ],
        max_new_tokens=160,
    )
    payload, json_repaired = parse_json_object(result["text"], return_repair=True)
    scores = payload.get("scores", {}) if isinstance(payload, dict) else {}
    if set(scores) != set(DIMENSIONS):
        raise ValueError(f"Phi judge returned malformed score object: {result['text'][:300]}")
    if any(type(scores[dimension]) is not int or not 1 <= scores[dimension] <= 5 for dimension in DIMENSIONS):
        raise ValueError("Phi judge scores must be integers in 1-5")
    return {
        "scores": [int(scores[dimension]) for dimension in DIMENSIONS],
        "input_tokens": int(result["input_tokens"]),
        "output_tokens": int(result["output_tokens"]),
        "latency_s": float(result["latency_s"]),
        "json_repaired_missing_closer": json_repaired,
    }


def build_answer_case(
    base: dict,
    encoder: LocalModelWorker,
    qwen: LocalModelWorker,
) -> dict:
    case_id = str(base["case_id"])
    turns = base["turns"]
    docs = base["documents"]
    question = str(base["question"])
    question_date = str(base["question_date"])
    turn_by_id = {str(turn["record_id"]): turn for turn in turns}
    bm_order = [int(value) for value in base["bm25_order"]]
    dense_rank = [int(value) for value in base["dense_order"]]
    fused_order = [int(value) for value in base["fused_order"]]
    fused_scores = {int(key): float(value) for key, value in base["fused_scores"].items()}

    rewrite_queries, rewrite_usage = local_query_reformulation(qwen, question)
    list_order, listwise_usage = local_listwise_order(
        qwen, question, question_date, turns, docs, fused_order
    )
    rewrite_embedding_usage = {
        "model": EMBEDDER_MODEL,
        "revision": EMBEDDER_REVISION,
        "queries_embedded": 0,
        "input_tokens": 0,
        "latency_s": 0.0,
    }
    rewrite_cosines: list[np.ndarray] = []
    if rewrite_queries:
        encoded = encoder.request("encode_queries", queries=rewrite_queries)
        _, vectors, owners = load_turn_vectors(case_id)
        rewrite_cosines = [
            scores_for_query(np.asarray(vector, dtype=np.float32), vectors, owners, len(turns))
            for vector in encoded["vectors"]
        ]
        rewrite_embedding_usage.update({
            "queries_embedded": len(encoded["vectors"]),
            "input_tokens": int(encoded["input_tokens"]),
            "latency_s": float(encoded["latency_s"]),
        })

    rewrite_lists = [bm_order, dense_rank]
    rewrite_bm25_seconds = 0.0
    for query in rewrite_queries:
        order, elapsed = prior.bm25_order(query, turns, docs)
        rewrite_lists.append(order)
        rewrite_bm25_seconds += elapsed
    rewrite_lists.extend(
        sorted(range(len(turns)), key=lambda i: (-float(scores[i]), -float(turns[i]["timestamp"]), i))
        for scores in rewrite_cosines
    )
    rewrite_fused_order, rewrite_fused_scores = prior.rrf(rewrite_lists, turns)
    rewrite_mmr_started = time.perf_counter()
    rewrite_mmr_indices = prior.mmr_order(rewrite_fused_order, rewrite_fused_scores, turns, docs)
    rewrite_mmr_seconds = time.perf_counter() - rewrite_mmr_started
    rewrite_ids = [str(turns[index]["record_id"]) for index in rewrite_mmr_indices]
    list_ids = prior.pack_ranked(list_order[:50], turns, turn_by_id)

    selections = {
        method: list(base["retrieval"][method]["selected_turn_ids"])
        for method in METHODS if method in base["retrieval"]
    }
    selections["qwen_listwise_e5_rrf"] = list_ids
    selections["qwen_query_reform_e5_rrf_mmr"] = rewrite_ids
    contexts, context_tokens = pack_method_contexts(selections, turn_by_id)
    evidence_sessions = set(map(str, base["evidence_sessions"]))
    retrieval = evidence_metrics(selections, context_tokens, turn_by_id, evidence_sessions)
    for method in retrieval:
        if method in base["retrieval"]:
            retrieval[method]["selection_s"] = float(base["retrieval"][method].get("selection_s") or 0.0)
    retrieval["qwen_listwise_e5_rrf"]["selection_s"] = float(listwise_usage["selection_wall_s"])
    retrieval["qwen_query_reform_e5_rrf_mmr"]["selection_s"] = round(
        float(rewrite_usage["wall_s"]) + float(rewrite_embedding_usage["latency_s"])
        + rewrite_bm25_seconds + rewrite_mmr_seconds,
        6,
    )

    generation_started = time.perf_counter()
    answers = {}
    for method in METHODS:
        result = qwen.request(
            "generate",
            messages=[
                {"role": "system", "content": GENERATION_SYSTEM},
                {"role": "user", "content": json.dumps({
                    "question": question,
                    "history": contexts[method],
                }, ensure_ascii=False)},
            ],
            max_new_tokens=GENERATOR_MAX_TOKENS,
        )
        answers[method] = {
            "text": result["text"],
            "input_tokens": int(result["input_tokens"]),
            "output_tokens": int(result["output_tokens"]),
            "latency_s": float(result["latency_s"]),
            "model": result["model"],
            "revision": result["revision"],
            "runner_attempt_count": 1,
            "runner_retry_wait_s": 0.0,
        }
    generation_wall_s = time.perf_counter() - generation_started
    correctness = {
        method: bool(score_answer(answers[method]["text"], base["gold_answer_for_posthoc_metrics_only"])[3] == 1)
        for method in METHODS
    }

    rewrite_in = int(rewrite_usage["input_tokens"])
    rewrite_out = int(rewrite_usage["output_tokens"])
    list_in = int(listwise_usage["input_tokens"])
    list_out = int(listwise_usage["output_tokens"])
    embed_in = int(base["embedding_usage"]["input_tokens"]) + int(rewrite_embedding_usage["input_tokens"])
    generation_in = sum(int(answer["input_tokens"]) for answer in answers.values())
    generation_out = sum(int(answer["output_tokens"]) for answer in answers.values())
    retrieval_in = int(base["cross_encoder_usage"]["minilm_token_count"]) + int(base["cross_encoder_usage"]["bge_token_count"])
    return {
        **{key: value for key, value in base.items() if key not in {"contexts", "fused_scores"}},
        "retrieval": retrieval,
        "contexts": contexts,
        "answers": answers,
        "exact_answer_correctness": correctness,
        "rewrite_usage": rewrite_usage,
        "rewrite_embedding_usage": rewrite_embedding_usage,
        "listwise_usage": listwise_usage,
        "generation_usage": {
            "input_tokens": generation_in,
            "output_tokens": generation_out,
            "wall_latency_s": round(generation_wall_s, 6),
        },
        "local_token_totals": {
            "embedding_input_tokens": embed_in,
            "qwen_ranker_rewriter_input_tokens": rewrite_in + list_in,
            "qwen_ranker_rewriter_output_tokens": rewrite_out + list_out,
            "qwen_generation_input_tokens": generation_in,
            "qwen_generation_output_tokens": generation_out,
            "phi_judge_input_tokens": 0,
            "phi_judge_output_tokens": 0,
            "cross_encoder_pair_tokens": retrieval_in,
        },
        "total_input_tokens": embed_in + rewrite_in + list_in + generation_in + retrieval_in,
        "total_output_tokens": rewrite_out + list_out + generation_out,
        "estimated_api_cost_usd": 0.0,
    }


def apply_judgment(row: dict, judge_record: dict) -> dict:
    row = dict(row)
    row["judge"] = judge_record
    row["local_token_totals"] = dict(row["local_token_totals"])
    row["local_token_totals"]["phi_judge_input_tokens"] = int(judge_record["input_tokens"])
    row["local_token_totals"]["phi_judge_output_tokens"] = int(judge_record["output_tokens"])
    row["total_input_tokens"] += int(judge_record["input_tokens"])
    row["total_output_tokens"] += int(judge_record["output_tokens"])
    return row


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--case-limit", type=int, help="Run a small checkpointed smoke subset, then resume the full 150 later")
    args = parser.parse_args()
    if args.case_limit is not None and args.case_limit < 1:
        raise SystemExit("--case-limit must be positive")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if (OUT_DIR / "analysis.json").exists():
        raise SystemExit("Analysis already exists; refusing to overwrite completed local experiment")
    split, allowlist, cases = source_helpers.load_partition()
    fingerprints = historical_policy_fingerprint()
    cached_preflight = {}
    if PREFLIGHT_PATH.exists():
        try:
            cached_preflight = json.loads(PREFLIGHT_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cached_preflight = {}
    if (
        cached_preflight.get("status") == "passed"
        and cached_preflight.get("historical_policy_fingerprint") == fingerprints
        and cached_preflight.get("case_ids_match_frozen_additional_allowlist") is True
    ):
        policy_check = cached_preflight["historical_policy_reconstruction"]
    else:
        policy_check = source_helpers.validate_policy_reconstruction()
    if policy_check.get("status") != "exact_match":
        raise ValueError("Historical Recent History/GraphMemory policy preflight did not match")
    allowlist_hash = hashlib.sha256("\n".join(allowlist).encode("utf-8")).hexdigest()
    if len(allowlist) != 150 or len(set(allowlist)) != 150:
        raise ValueError("Frozen additional-development allowlist must contain 150 unique cases")
    preflight = {
        "status": "passed",
        "case_count": len(allowlist),
        "development_case_ids_sha256": allowlist_hash,
        "historical_policy_fingerprint": fingerprints,
        "case_ids_match_frozen_additional_allowlist": set(cases) == set(allowlist),
        "final_holdout_payloads_decoded": False,
        "historical_policy_reconstruction": policy_check,
        "models_preflighted_synthetically": True,
        "local_gpu_python": str(GPU_PYTHON),
    }
    atomic_json(PREFLIGHT_PATH, preflight)
    if args.preflight_only:
        print(json.dumps(preflight, indent=2))
        return

    target_ids = allowlist if args.case_limit is None else allowlist[:args.case_limit]

    base_by_id = checkpoint_rows(BASE_PATH, allowlist)
    results_by_id = checkpoint_rows(CASE_PATH, allowlist)
    judges_by_id = checkpoint_rows(JUDGE_PATH, allowlist)
    if set(results_by_id) - set(base_by_id):
        raise ValueError("Answer checkpoint contains cases without base retrieval rows")

    initial_counts = {
        "base_retrieval_cases": len(base_by_id),
        "answer_cases": len(results_by_id),
        "judge_cases": len(judges_by_id),
        "error_events": len(read_jsonl(ERROR_PATH)),
    }
    save_manifest(split, allowlist, "in_progress", initial_counts, {
        "local_gpu_python": str(GPU_PYTHON),
        "policy_reconstruction": policy_check,
        "runtime_note": "No external model API calls; all answer/rank/judge models run locally.",
        "active_case_count": len(target_ids),
        "case_limit_smoke_run": args.case_limit is not None,
    })

    missing_base = [case_id for case_id in target_ids if case_id not in base_by_id]
    if missing_base:
        with LocalModelWorker("e5", OUT_DIR / "e5_worker_stderr.log") as encoder:
            crossencoder = source_helpers.CrossEncoderWorker()
            try:
                perception = PerceptionAgent()
                if not perception.use_model:
                    raise RuntimeError("Local PerceptionAgent model did not load for the GraphMemory control")
                for case_id in target_ids:
                    if case_id not in missing_base:
                        continue
                    try:
                        with contextlib.redirect_stdout(io.StringIO()):
                            emotion_result = perception.detect_emotion(str(cases[case_id]["question"]))
                        emotion = str(emotion_result.get("emotion", "neutral"))
                        base = run_base_retrieval_case(case_id, cases[case_id], emotion, encoder, crossencoder)
                        append_jsonl(BASE_PATH, base)
                        base_by_id[case_id] = base
                        counts = {
                            "base_retrieval_cases": len(base_by_id),
                            "answer_cases": len(results_by_id),
                            "judge_cases": len(judges_by_id),
                            "error_events": len(read_jsonl(ERROR_PATH)),
                            "last_completed_case_id": case_id,
                        }
                        save_manifest(split, allowlist, "in_progress", counts, {
                            "cross_encoder_worker": crossencoder.info,
                        })
                        print(f"retrieved {len(base_by_id)}/150: {case_id}", flush=True)
                    except Exception as exc:
                        append_jsonl(ERROR_PATH, {
                            "stage": "base_retrieval",
                            "case_id": case_id,
                            "error_type": type(exc).__name__,
                            "error_message": str(exc)[:1000],
                            "timestamp": time.time(),
                        })
                        save_manifest(split, allowlist, "in_progress_with_errors", {
                            "base_retrieval_cases": len(base_by_id),
                            "answer_cases": len(results_by_id),
                            "judge_cases": len(judges_by_id),
                            "error_events": len(read_jsonl(ERROR_PATH)),
                            "last_error_case_id": case_id,
                        })
                        raise
            finally:
                crossencoder.close()

    missing_answers = [case_id for case_id in target_ids if case_id not in results_by_id]
    if missing_answers:
        with LocalModelWorker("e5", OUT_DIR / "e5_generation_worker_stderr.log") as encoder:
            with LocalModelWorker("qwen", OUT_DIR / "qwen_worker_stderr.log") as qwen:
                for case_id in target_ids:
                    if case_id not in missing_answers:
                        continue
                    try:
                        row = build_answer_case(base_by_id[case_id], encoder, qwen)
                        append_jsonl(CASE_PATH, row)
                        results_by_id[case_id] = row
                        counts = {
                            "base_retrieval_cases": len(base_by_id),
                            "answer_cases": len(results_by_id),
                            "judge_cases": len(judges_by_id),
                            "error_events": len(read_jsonl(ERROR_PATH)),
                            "last_completed_case_id": case_id,
                        }
                        save_manifest(split, allowlist, "in_progress", counts, {
                            "qwen_worker": qwen.info,
                            "e5_worker": encoder.info,
                        })
                        print(f"generated {len(results_by_id)}/150: {case_id}", flush=True)
                    except Exception as exc:
                        append_jsonl(ERROR_PATH, {
                            "stage": "generation_and_advanced_selection",
                            "case_id": case_id,
                            "error_type": type(exc).__name__,
                            "error_message": str(exc)[:1000],
                            "timestamp": time.time(),
                        })
                        save_manifest(split, allowlist, "in_progress_with_errors", {
                            "base_retrieval_cases": len(base_by_id),
                            "answer_cases": len(results_by_id),
                            "judge_cases": len(judges_by_id),
                            "error_events": len(read_jsonl(ERROR_PATH)),
                            "last_error_case_id": case_id,
                        })
                        raise

    missing_judges = [case_id for case_id in target_ids if case_id not in judges_by_id]
    if missing_judges:
        with LocalModelWorker("phi", OUT_DIR / "phi_judge_worker_stderr.log") as phi:
            for case_id in target_ids:
                if case_id not in missing_judges:
                    continue
                row = results_by_id[case_id]
                order = list(METHODS)
                random.Random(case_id + "|local-phi-blind-judge-v1").shuffle(order)
                dimensions_by_method, call_by_method = {}, {}
                try:
                    for method in order:
                        call = make_local_judgment(
                            phi, row["question"], row["contexts"][method], row["answers"][method]["text"]
                        )
                        dimensions_by_method[method] = call["scores"]
                        call_by_method[method] = {
                            "input_tokens": call["input_tokens"],
                            "output_tokens": call["output_tokens"],
                            "latency_s": call["latency_s"],
                            "json_repaired_missing_closer": call["json_repaired_missing_closer"],
                        }
                    total_judge_in = sum(value["input_tokens"] for value in call_by_method.values())
                    total_judge_out = sum(value["output_tokens"] for value in call_by_method.values())
                    judge_row = {
                        "case_id": case_id,
                        "method_dimension_scores": dimensions_by_method,
                        "method_ratings_1_to_5": {
                            method: sum(scores) / len(scores) for method, scores in dimensions_by_method.items()
                        },
                        "per_method_calls": call_by_method,
                        "input_tokens": total_judge_in,
                        "output_tokens": total_judge_out,
                        "latency_s": sum(value["latency_s"] for value in call_by_method.values()),
                        "model": JUDGE_MODEL,
                        "revision": JUDGE_REVISION,
                        "blind_method_names_omitted": True,
                    }
                    append_jsonl(JUDGE_PATH, judge_row)
                    judges_by_id[case_id] = judge_row
                    counts = {
                        "base_retrieval_cases": len(base_by_id),
                        "answer_cases": len(results_by_id),
                        "judge_cases": len(judges_by_id),
                        "error_events": len(read_jsonl(ERROR_PATH)),
                        "last_completed_case_id": case_id,
                    }
                    save_manifest(split, allowlist, "in_progress", counts, {"phi_worker": phi.info})
                    print(f"judged {len(judges_by_id)}/150: {case_id}", flush=True)
                except Exception as exc:
                    append_jsonl(ERROR_PATH, {
                        "stage": "quality_judging",
                        "case_id": case_id,
                        "error_type": type(exc).__name__,
                        "error_message": str(exc)[:1000],
                        "timestamp": time.time(),
                    })
                    save_manifest(split, allowlist, "in_progress_with_errors", {
                        "base_retrieval_cases": len(base_by_id),
                        "answer_cases": len(results_by_id),
                        "judge_cases": len(judges_by_id),
                        "error_events": len(read_jsonl(ERROR_PATH)),
                        "last_error_case_id": case_id,
                    })
                    raise

    if args.case_limit is not None:
        if not set(target_ids).issubset(base_by_id) or not set(target_ids).issubset(results_by_id) or not set(target_ids).issubset(judges_by_id):
            raise RuntimeError("The limited smoke run is missing retrieval, answer, or judge rows")
        smoke_results = [apply_judgment(results_by_id[case_id], judges_by_id[case_id]) for case_id in target_ids]
        atomic_json(OUT_DIR / "smoke_results.json", {
            "designation": "development pipeline smoke subset; exclude from matched summary until full allowlist is complete",
            "case_ids": target_ids,
            "final_holdout_accessed": False,
            "results": smoke_results,
        })
        save_manifest(split, allowlist, "smoke_complete", {
            "base_retrieval_cases": len(base_by_id),
            "answer_cases": len(results_by_id),
            "judge_cases": len(judges_by_id),
            "error_events": len(read_jsonl(ERROR_PATH)),
            "smoke_cases": len(target_ids),
        }, {"analysis_ready": False, "sample_only": True, "final_holdout_accessed": False})
        print(json.dumps({"status": "smoke_complete", "cases": len(target_ids), "methods": len(METHODS), "path": str(OUT_DIR)}, indent=2))
        return

    if set(base_by_id) != set(allowlist) or set(results_by_id) != set(allowlist) or set(judges_by_id) != set(allowlist):
        raise RuntimeError("Local matched run is missing one or more allowlisted retrieval, answer, or judge rows")
    all_results = []
    for case_id in allowlist:
        row = apply_judgment(results_by_id[case_id], judges_by_id[case_id])
        if set(row["answers"]) != set(METHODS) or set(row["retrieval"]) != set(METHODS):
            raise ValueError(f"Incomplete matched arms for {case_id}")
        all_results.append(row)
    atomic_json(OUT_DIR / "all_results.json", {"results": all_results})
    counts = {
        "base_retrieval_cases": len(base_by_id),
        "answer_cases": len(results_by_id),
        "judge_cases": len(judges_by_id),
        "error_events": len(read_jsonl(ERROR_PATH)),
    }
    save_manifest(split, allowlist, "complete", counts, {
        "results_path": str(OUT_DIR / "all_results.json"),
        "analysis_ready": True,
        "final_holdout_accessed": False,
    })
    print(json.dumps({
        "status": "complete",
        "cases": len(all_results),
        "methods": len(METHODS),
        "final_holdout_accessed": False,
        "path": str(OUT_DIR),
    }, indent=2))


if __name__ == "__main__":
    main()
