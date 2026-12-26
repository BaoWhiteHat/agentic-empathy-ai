"""Matched 11-arm retrieval validation on the allowlisted additional B2 dev set."""
from __future__ import annotations

import concurrent.futures
import contextlib
import csv
import hashlib
import io
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import tiktoken
from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[4]
BACKEND = ROOT / "backend"
DEV = BACKEND / "evaluate/benchmark/development"
BENCHMARK = BACKEND / "evaluate/benchmark"
RESULTS = BACKEND / "evaluate/benchmark/results/phase5_refinement"
SPLIT_PATH = BACKEND / "evaluate/benchmark/results/independent_final/b2_longmemeval_s_split_manifest.json"
SOURCE_PATH = BACKEND / "data/LongMemEval/longmemeval_s_cleaned.json"
OLD_B2_GENERATED = BACKEND / "evaluate/benchmark/results/b2_200_revised/generated_answers.csv"
PROTOCOL_PATH = DEV / "memory_retrieval_b2_additional150_protocol.md"
OUT_DIR = RESULTS / "v3_memory_controls_b2_additional150_20261215"
CASES_PATH = OUT_DIR / "case_results.jsonl"
ERRORS_PATH = OUT_DIR / "errors.jsonl"
MANIFEST_PATH = OUT_DIR / "run_manifest.json"
SUMMARY_PATH = OUT_DIR / "analysis.json"

sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BENCHMARK))
sys.path.insert(0, str(DEV))
from longmemeval_selected_case_loader import load_selected_cases  # noqa: E402
from agent.perception import PerceptionAgent  # noqa: E402
from run_benchmark_b2_200_revised import create_turn_document, map_graph_context_to_records, prepare_history, score_answer  # noqa: E402
import dev_v3_memory_control_comparison as controls  # noqa: E402
import run_v3_memory_control_b2_200 as prior  # noqa: E402

load_dotenv(BACKEND / ".env", override=True)
CLIENT = OpenAI(timeout=120, max_retries=2)
controls.CLIENT = CLIENT

GENERATOR = "gpt-4o-mini-2024-07-18"
RANKER = "gpt-6-luna"
EMBEDDER = "text-embedding-3-small"
EMBED_PRICE = 0.02
GPT4O_MINI_PRICE = (0.15, 0.60)
GPT6_LUNA_PRICE = (0.10, 0.50)
MAX_TURNS = 10
TOKEN_BUDGET = 1500
RRF_K = 60
RERANK_CANDIDATES = 50
LISTWISE_CANDIDATES = 20
EMBED_INPUT_LIMIT = 8192
EMBED_CHUNK_OVERLAP = 256
EMBED_ENCODING = tiktoken.encoding_for_model(EMBEDDER)
ENC = controls.ENC
MINILM_ID = "cross-encoder/ms-marco-MiniLM-L6-v2"
MINILM_REVISION = "739bce82df32cacea8ff0edf73ab49ae315e5a5f"
BGE_ID = "BAAI/bge-reranker-v2-m3"
BGE_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
GPU_PYTHON = Path(os.environ.get("SOULMATE_GPU_PYTHON") or (Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/Python/Python313/python.exe"))
GPU_WORKER_PATH = DEV / "memory_crossencoder_gpu_worker.py"
METHODS = [
    "recent_history_native",
    "recent_history_budget_matched",
    "graphmemory_v1_native",
    "graphmemory_v1_budget_matched",
    "current_hybrid_v3_exact",
    "bm25",
    "hybrid_rrf_mmr_session",
    "hybrid_llm_listwise",
    "minilm_cross_encoder",
    "bge_reranker_v2_m3",
    "query_reformulation_rrf_mmr",
]
UNCAPPED = {"recent_history_native", "graphmemory_v1_native"}
DIMENSIONS = (
    "factual_grounding",
    "completeness",
    "appropriate_uncertainty",
    "relevance",
    "natural_supportive_tone",
)
JUDGE_PROMPT = (
    "Blindly compare eleven answers to this conversational-memory question. Use each answer's retrieved history as its only evidence. "
    "Score factual grounding, completeness, appropriate uncertainty, relevance, and natural/supportive tone from 1-5. "
    "Prefer correct, concise, evidence-grounded answers and penalize unsupported claims. "
    "Return compact JSON only with a ratings object mapping A-K to five integer scores, and winner as A-K or 'tie'. "
    "Each score list is ordered factual grounding, completeness, appropriate uncertainty, relevance, natural/supportive tone. "
    "Do not infer retrieval method."
)
REWRITE_PROMPT = (
    "Create at most two short search queries that preserve only facts explicitly present in the user's question. "
    "Use alternate wording or split a multi-part question into distinct searchable facets. Do not answer, guess, add entities, "
    "or use any conversation history. Return JSON only as {\"queries\":[\"...\",\"...\"]}; use an empty list if no reformulation helps."
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")
    os.replace(temp, path)


def append_jsonl(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_partition() -> tuple[dict, list[str], dict[str, dict]]:
    split = json.loads(SPLIT_PATH.read_text(encoding="utf8"))
    if split.get("status") != "frozen_ids_only_do_not_load_final_questions_or_answers_until_architecture_freeze":
        raise ValueError("B2 partition manifest status is not the expected sealed state")
    additional = [str(value) for value in split["development_case_ids"]["additional_150"]]
    historical = set(map(str, split["development_case_ids"]["historical_200"]))
    final_ids = set(map(str, split["independent_final_holdout"]["case_ids"]))
    if len(additional) != 150 or len(set(additional)) != 150:
        raise ValueError("The additional development allowlist must contain 150 unique IDs")
    if set(additional) & historical or set(additional) & final_ids:
        raise ValueError("Additional development IDs overlap historical development or sealed final IDs")
    if sha256(SOURCE_PATH) != split["source_sha256"]:
        raise ValueError("LongMemEval source hash differs from the frozen partition manifest")
    # The allowlist reader parses only question_id from non-target records and
    # decodes full objects only for these 150 development IDs.
    cases = load_selected_cases(SOURCE_PATH, additional)
    if set(cases) != set(additional):
        raise ValueError("Loaded cases differ from the frozen additional-development allowlist")
    return split, additional, cases


def _query_emotions_from_historical_run() -> dict[str, str]:
    emotions: dict[str, str] = {}
    with OLD_B2_GENERATED.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("config") == "RAG+Memory":
                emotions[str(row["question_id"])] = str(row["emotion"])
    return emotions


def graphmemory_v1_ids(question: str, turns: list[dict], current_emotion: str, limit: int = 10) -> list[str]:
    """Reproduce GraphMemory v1: three recent plus emotion/keyword older turns."""
    recent_desc = sorted(turns, key=lambda item: -float(item["timestamp"]))[:3]
    recent_ids = {str(item["record_id"]) for item in recent_desc}
    from agent.memory import GraphMemory
    keywords = [word for word in question.lower().split() if len(word) >= 3 and word not in GraphMemory._STOPWORDS]
    older_desc = sorted(
        (item for item in turns if str(item["record_id"]) not in recent_ids),
        key=lambda item: -float(item["timestamp"]),
    )
    older_matches = [
        item for item in older_desc
        if "neutral" == current_emotion
        or any(word.lower() in str(item.get("user_input") or "").lower() for word in keywords)
    ][: max(limit - 3, 4)]
    combined = sorted(older_matches, key=lambda item: float(item["timestamp"]))
    combined.extend(sorted(recent_desc, key=lambda item: float(item["timestamp"])))
    seen_inputs: set[str] = set()
    lines: list[str] = []
    for item in combined:
        user_input = str(item.get("user_input") or "").strip()
        if user_input in seen_inputs:
            continue
        seen_inputs.add(user_input)
        response = str(item.get("assistant_response") or "").strip()
        lines.append(f"User: {user_input}")
        if response and "System: Acknowledged" not in response:
            lines.append(f"Soulmate: {response}")
    # The B2 replay path maps GraphMemory's rendered text back to turn IDs
    # before adding session dates. Preserve that exact mapping behavior,
    # including multiline-message handling and its one-to-one disambiguation.
    raw_context = "\n".join(lines)
    mapped = map_graph_context_to_records(raw_context, turns)
    return [str(item["record_id"]) for item in mapped]


def validate_policy_reconstruction() -> dict:
    emotions = _query_emotions_from_historical_run()
    if set(emotions) != set(controls.BY_ID):
        raise ValueError("Historical B2 emotion outputs do not cover the frozen 200 development cases")
    recent_matches = 0
    graph_matches = 0
    for case_id, case in controls.BY_ID.items():
        history = prepare_history(case)
        turns = history["turns"]
        recent_ids = [str(turn["record_id"]) for turn in turns[-10:]]
        if recent_ids == [str(value) for value in controls.RECENT_IDS[case_id]]:
            recent_matches += 1
        reconstructed = graphmemory_v1_ids(case["question"], turns, emotions[case_id])
        if reconstructed == [str(value) for value in controls.GRAPH_IDS[case_id]]:
            graph_matches += 1
    if recent_matches != 200 or graph_matches != 200:
        raise ValueError(f"Policy reconstruction mismatch: recent={recent_matches}/200, GraphMemory={graph_matches}/200")
    return {
        "historical_recent_policy_id_matches": recent_matches,
        "historical_graphmemory_v1_policy_id_matches": graph_matches,
        "historical_cases": 200,
        "status": "exact_match",
    }


def split_embedding_text(text: str) -> list[str]:
    ids = EMBED_ENCODING.encode(text, disallowed_special=())
    if len(ids) <= EMBED_INPUT_LIMIT:
        return [text]
    chunks = []
    start = 0
    while start < len(ids):
        stop = min(start + EMBED_INPUT_LIMIT, len(ids))
        chunks.append(EMBED_ENCODING.decode(ids[start:stop]))
        if stop == len(ids):
            break
        start = stop - EMBED_CHUNK_OVERLAP
    return chunks


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = max(float(np.linalg.norm(left) * np.linalg.norm(right)), 1e-12)
    return float(np.dot(left, right) / denominator)


def embed_history(question: str, docs: list[str]) -> tuple[dict, np.ndarray, list[list[np.ndarray]], np.ndarray, list[int]]:
    if len(EMBED_ENCODING.encode(question, disallowed_special=())) > EMBED_INPUT_LIMIT:
        raise ValueError("Question exceeds the embedding model's input limit")
    chunks: list[str] = []
    chunk_owners: list[int] = []
    per_turn_chunks: list[int] = []
    for index, doc in enumerate(docs):
        turn_chunks = split_embedding_text(doc)
        per_turn_chunks.append(len(turn_chunks))
        chunks.extend(turn_chunks)
        chunk_owners.extend([index] * len(turn_chunks))
    started = time.perf_counter()
    response = CLIENT.embeddings.create(model=EMBEDDER, input=[question, *chunks])
    elapsed = time.perf_counter() - started
    values = sorted(response.data, key=lambda item: int(item.index))
    query_vector = np.asarray(values[0].embedding, dtype=np.float32)
    turn_vectors: list[list[np.ndarray]] = [[] for _ in docs]
    for owner, item in zip(chunk_owners, values[1:]):
        turn_vectors[owner].append(np.asarray(item.embedding, dtype=np.float32))
    dense_scores = np.asarray([
        max((cosine(query_vector, vector) for vector in vectors), default=-1.0)
        for vectors in turn_vectors
    ], dtype=np.float32)
    return {
        "model": response.model,
        "input_tokens": int(response.usage.prompt_tokens),
        "latency_s": round(elapsed, 6),
        "indexed_turn_documents": len(docs),
        "embedded_chunks": len(chunks),
        "chunked_turn_count": sum(value > 1 for value in per_turn_chunks),
        "maximum_chunks_for_one_turn": max(per_turn_chunks, default=0),
        "aggregation": "max cosine over the original turn text or its overlapping chunks",
    }, query_vector, turn_vectors, dense_scores, per_turn_chunks


def dense_order(scores: np.ndarray, turns: list[dict]) -> list[int]:
    return sorted(range(len(turns)), key=lambda i: (-float(scores[i]), -float(turns[i]["timestamp"]), i))


def query_reformulation(question: str) -> tuple[list[str], dict]:
    started = time.perf_counter()
    response = CLIENT.chat.completions.create(
        model=RANKER,
        reasoning_effort="low",
        max_completion_tokens=180,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": REWRITE_PROMPT},
            {"role": "user", "content": json.dumps({"question": question}, ensure_ascii=False)},
        ],
    )
    raw_text = response.choices[0].message.content or ""
    try:
        payload = json.loads(raw_text)
    except (TypeError, json.JSONDecodeError):
        payload = {}
    raw_queries = payload.get("queries", []) if isinstance(payload, dict) else []
    queries: list[str] = []
    if isinstance(raw_queries, list):
        for item in raw_queries:
            if isinstance(item, str):
                value = " ".join(item.split())[:256]
                if value and value.casefold() != question.casefold() and value not in queries:
                    queries.append(value)
            if len(queries) == 2:
                break
    usage = response.usage.model_dump() if response.usage else {}
    return queries, {
        "queries": queries,
        "response_valid": isinstance(raw_queries, list),
        "model_requested": RANKER,
        "model_returned": str(response.model),
        "input_tokens": int(usage.get("prompt_tokens") or 0),
        "output_tokens": int(usage.get("completion_tokens") or 0),
        "latency_s": round(time.perf_counter() - started, 6),
    }


def rewrite_embedding_scores(queries: list[str], turn_vectors: list[list[np.ndarray]]) -> tuple[list[np.ndarray], dict]:
    if not queries:
        return [], {"queries_embedded": 0, "input_tokens": 0, "latency_s": 0.0, "model": EMBEDDER}
    safe_queries = []
    for query in queries:
        tokens = EMBED_ENCODING.encode(query, disallowed_special=())
        safe_queries.append(EMBED_ENCODING.decode(tokens[:EMBED_INPUT_LIMIT]))
    started = time.perf_counter()
    response = CLIENT.embeddings.create(model=EMBEDDER, input=safe_queries)
    elapsed = time.perf_counter() - started
    values = sorted(response.data, key=lambda item: int(item.index))
    query_vectors = [np.asarray(item.embedding, dtype=np.float32) for item in values]
    scores = [np.asarray([
        max((cosine(query_vector, vector) for vector in vectors), default=-1.0)
        for vectors in turn_vectors
    ], dtype=np.float32) for query_vector in query_vectors]
    return scores, {
        "queries_embedded": len(query_vectors),
        "input_tokens": int(response.usage.prompt_tokens),
        "latency_s": round(elapsed, 6),
        "model": response.model,
    }


class CrossEncoderWorker:
    """Persistent GPU worker isolates CUDA torch from the project's CPU-only venv."""
    def __init__(self):
        if not GPU_PYTHON.exists():
            raise FileNotFoundError(f"GPU Python interpreter not found: {GPU_PYTHON}")
        self.stderr_path = OUT_DIR / "crossencoder_worker_stderr.log"
        self.stderr_file = self.stderr_path.open("a", encoding="utf8")
        self.process = subprocess.Popen(
            [str(GPU_PYTHON), str(GPU_WORKER_PATH)],
            cwd=str(ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr_file,
            text=True,
            encoding="utf8",
            bufsize=1,
            env={**os.environ, "TOKENIZERS_PARALLELISM": "false"},
        )
        if self.process.stdout is None:
            raise RuntimeError("Cross-encoder worker stdout pipe was not created")
        ready = self.process.stdout.readline()
        try:
            self.info = json.loads(ready)
        except json.JSONDecodeError as exc:
            self.close()
            raise RuntimeError("Cross-encoder worker failed before returning a startup record") from exc
        if not self.info.get("ready"):
            message = self.info.get("error", "unknown startup error")
            self.close()
            raise RuntimeError(f"Cross-encoder worker startup failed: {message}")

    def score(self, model_key: str, question: str, documents: list[str]) -> tuple[dict[int, float], int, float]:
        if self.process.poll() is not None or self.process.stdin is None or self.process.stdout is None:
            raise RuntimeError("Cross-encoder worker is not running")
        request_id = hashlib.sha256(f"{time.time_ns()}|{model_key}".encode()).hexdigest()[:16]
        request = {"request_id": request_id, "model": model_key, "question": question, "documents": documents}
        self.process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        raw = self.process.stdout.readline()
        try:
            response = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError("Cross-encoder worker returned invalid JSON") from exc
        if response.get("request_id") != request_id or not response.get("ok"):
            raise RuntimeError(f"Cross-encoder worker request failed: {response.get('error', 'request mismatch')}")
        values = response.get("scores")
        if not isinstance(values, list) or len(values) != len(documents):
            raise RuntimeError("Cross-encoder worker returned an incomplete score list")
        return {index: float(score) for index, score in enumerate(values)}, int(response["token_count"]), float(response["latency_s"])

    def close(self) -> None:
        process = getattr(self, "process", None)
        if process is not None and process.poll() is None:
            try:
                if process.stdin:
                    process.stdin.write(json.dumps({"command": "shutdown"}) + "\n")
                    process.stdin.flush()
                process.wait(timeout=10)
            except Exception:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except Exception:
                    process.kill()
        if getattr(self, "stderr_file", None):
            self.stderr_file.close()


def rank_from_scores(candidates: list[int], scores: dict[int, float], turns: list[dict]) -> list[int]:
    return sorted(candidates, key=lambda i: (-scores.get(i, -1e9), -float(turns[i]["timestamp"]), i))


def save_manifest(split: dict, additional_ids: list[str], model_device: str, policy_check: dict, status: str, extra: dict | None = None) -> None:
    result = {
        "status": status,
        "experiment": "Matched 11-arm memory retrieval comparison on the frozen 150-case additional development partition; not the independent final partition.",
        "case_count": len(additional_ids),
        "development_case_ids_sha256": hashlib.sha256("\n".join(additional_ids).encode("utf8")).hexdigest(),
        "development_split_manifest_sha256": sha256(SPLIT_PATH),
        "source_sha256": split["source_sha256"],
        "final_holdout_accessed": False,
        "decoded_case_allowlist": "development_case_ids.additional_150 only",
        "non_allowlisted_source_objects": "only first scalar question_id inspected for skip; payload fields are not decoded or stored",
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "generation_model": GENERATOR,
        "ranker_and_rewriter_model": RANKER,
        "quality_judge_model": RANKER,
        "embedding_model": EMBEDDER,
        "miniLM": {"id": MINILM_ID, "revision": MINILM_REVISION, "max_pair_tokens": 512},
        "bge_reranker": {"id": BGE_ID, "revision": BGE_REVISION, "license": "Apache-2.0", "max_pair_tokens": 512},
        "context_tokenizer": ENC.name,
        "context_tokenizer_special_text_policy": "disallowed_special=(); special-token-like source text is counted as ordinary user content",
        "token_budget": TOKEN_BUDGET,
        "native_uncapped_methods": sorted(UNCAPPED),
        "methods": METHODS,
        "candidate_policies_reproduced_on_historical_200": policy_check,
        "cross_encoder_device": model_device,
        "prompt_hashes": {
            "generation": hashlib.sha256(controls.SYSTEM_PROMPT.encode("utf8")).hexdigest(),
            "query_reformulation": hashlib.sha256(REWRITE_PROMPT.encode("utf8")).hexdigest(),
            "quality_judge": hashlib.sha256(JUDGE_PROMPT.encode("utf8")).hexdigest(),
        },
        "pricing_usd_per_million_tokens": {
            "embedding_input": EMBED_PRICE,
            "gpt_4o_mini_input_output": GPT4O_MINI_PRICE,
            "gpt_6_luna_input_output": GPT6_LUNA_PRICE,
        },
        "cost_note": "Rate-based estimates from recorded usage, not a provider invoice.",
        "generation_retry_policy": "up to six attempts per arm; honors retry-after/retry-after-ms up to 120 seconds, otherwise waits 10/20/40/60/60 seconds; successful-arm retry count and wait are recorded",
    }
    if extra:
        result.update(extra)
    atomic_json(MANIFEST_PATH, result)


def run_judge(question: str, contexts: dict[str, str], answers: dict[str, dict]) -> dict:
    ordered = list(METHODS)
    random.Random(question + "|memory-additional150-11-arm-judge-v1").shuffle(ordered)
    label_to_method = {chr(ord("A") + index): method for index, method in enumerate(ordered)}
    payload = {
        "question": question,
        "candidates": {
            label: {"retrieved_history": contexts[method], "answer": answers[method]["text"]}
            for label, method in label_to_method.items()
        },
    }
    digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf8")).hexdigest()
    started = time.perf_counter()
    response = CLIENT.chat.completions.create(
        model=RANKER,
        reasoning_effort="low",
        max_completion_tokens=2600,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
    )
    text = response.choices[0].message.content or ""
    try:
        judgment = json.loads(text)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Eleven-arm judge returned invalid JSON") from exc
    ratings = judgment.get("ratings")
    if not isinstance(ratings, dict) or set(ratings) != set(label_to_method):
        raise ValueError("Eleven-arm judge returned an incomplete rating map")
    scores_by_method = {}
    for label, method in label_to_method.items():
        scores = ratings[label]
        if isinstance(scores, dict) and set(scores) == set(DIMENSIONS):
            scores = [scores[dimension] for dimension in DIMENSIONS]
        if not isinstance(scores, list) or len(scores) != 5 or any(type(score) is not int or not 1 <= score <= 5 for score in scores):
            raise ValueError("Each judge arm must have five integer ratings in 1-5")
        scores_by_method[method] = scores
    winner = judgment.get("winner")
    if winner not in {*label_to_method, "tie"}:
        raise ValueError("Eleven-arm judge returned invalid winner label")
    usage = response.usage.model_dump() if response.usage else {}
    input_tokens = int(usage.get("prompt_tokens") or 0)
    output_tokens = int(usage.get("completion_tokens") or 0)
    return {
        "request_sha256": digest,
        "blind_label_to_method": label_to_method,
        "method_dimension_scores": scores_by_method,
        "method_ratings_1_to_5": {method: sum(values) / 5 for method, values in scores_by_method.items()},
        "winner_method": label_to_method.get(winner) if winner != "tie" else "tie",
        "model_requested": RANKER,
        "model_returned": str(response.model),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "latency_s": round(time.perf_counter() - started, 6),
        "usage_cost_estimate_usd": (input_tokens * GPT6_LUNA_PRICE[0] + output_tokens * GPT6_LUNA_PRICE[1]) / 1_000_000,
    }


def run_case(case_id: str, case: dict, emotion: str, crossencoder: CrossEncoderWorker) -> dict:
    history = prepare_history(case)
    turns = history["turns"]
    question = str(case["question"])
    question_date = str(case["question_date"])
    turn_by_id = {str(turn["record_id"]): turn for turn in turns}
    docs = [create_turn_document(turn) for turn in turns]
    if not turns:
        raise ValueError(f"No eligible history turns for allowlisted case {case_id}")

    recent_ids = [str(turn["record_id"]) for turn in turns[-10:]]
    graph_ids = graphmemory_v1_ids(question, turns, emotion)
    recent_budget_ids = controls.pack_recent_budget(recent_ids, turn_by_id)
    graph_budget_ids = controls.pack_graphmemory_budget(graph_ids, turns, turn_by_id)

    bm_order, bm25_s = prior.bm25_order(question, turns, docs)
    embedding_usage, query_vector, turn_vectors, cosine_scores, per_turn_chunks = embed_history(question, docs)
    dense_rank = dense_order(cosine_scores, turns)
    fused_order, fused_scores = prior.rrf([bm_order, dense_rank], turns)
    fused_candidates = fused_order[: min(RERANK_CANDIDATES, len(fused_order))]
    list_order, listwise_usage = prior.listwise_order(question, question_date, turns, docs, fused_order)

    rewrite_queries, rewrite_usage = query_reformulation(question)
    rewrite_cosines, rewrite_embedding_usage = rewrite_embedding_scores(rewrite_queries, turn_vectors)
    rewrite_rank_lists = [bm_order, dense_rank]
    rewrite_bm25_seconds = 0.0
    for rewrite in rewrite_queries:
        order, elapsed = prior.bm25_order(rewrite, turns, docs)
        rewrite_rank_lists.append(order)
        rewrite_bm25_seconds += elapsed
    rewrite_rank_lists.extend(dense_order(scores, turns) for scores in rewrite_cosines)
    rewrite_fused_order, rewrite_fused_scores = prior.rrf(rewrite_rank_lists, turns)

    current_records = [
        {"input": turn["user_input"], "response": turn["assistant_response"], "time": turn["timestamp"], "record_id": turn["record_id"]}
        for turn in sorted(turns, key=lambda item: -float(item["timestamp"]))
    ]
    cosine_by_id = {str(turn["record_id"]): float(cosine_scores[index]) for index, turn in enumerate(turns)}
    semantic_candidates = sorted(
        [{**record, "similarity": cosine_by_id[str(record["record_id"])]} for record in current_records],
        key=lambda item: (-item["similarity"], -float(item["time"])),
    )[:80]
    current_started = time.perf_counter()
    current_rows = controls.select_hybrid_memory(question, current_records, semantic_candidates, limit=MAX_TURNS, token_budget=TOKEN_BUDGET)
    current_ids = [str(item["record_id"]) for item in current_rows]
    packed_current: list[str] = []
    for record_id in current_ids:
        candidate = [*packed_current, record_id]
        if len(ENC.encode(controls.render_context(candidate, turn_by_id), disallowed_special=())) <= TOKEN_BUDGET:
            packed_current.append(record_id)
    current_s = time.perf_counter() - current_started

    mmr_started = time.perf_counter()
    mmr_indices = prior.mmr_order(fused_order, fused_scores, turns, docs)
    mmr_s = time.perf_counter() - mmr_started
    mmr_ids = [str(turns[index]["record_id"]) for index in mmr_indices]
    rerank_docs = [docs[index] for index in fused_candidates]
    minilm_scores_raw, minilm_tokens, minilm_s = crossencoder.score("minilm", question, rerank_docs)
    bge_scores_raw, bge_tokens, bge_s = crossencoder.score("bge", question, rerank_docs)
    minilm_scores = {candidate: minilm_scores_raw[position] for position, candidate in enumerate(fused_candidates)}
    bge_scores = {candidate: bge_scores_raw[position] for position, candidate in enumerate(fused_candidates)}
    minilm_order = rank_from_scores(fused_candidates, minilm_scores, turns)
    bge_order = rank_from_scores(fused_candidates, bge_scores, turns)
    rewrite_mmr_started = time.perf_counter()
    rewrite_mmr_indices = prior.mmr_order(rewrite_fused_order, rewrite_fused_scores, turns, docs)
    rewrite_mmr_s = time.perf_counter() - rewrite_mmr_started
    rewrite_mmr_ids = [str(turns[index]["record_id"]) for index in rewrite_mmr_indices]

    selections = {
        "recent_history_native": recent_ids,
        "recent_history_budget_matched": recent_budget_ids,
        "graphmemory_v1_native": graph_ids,
        "graphmemory_v1_budget_matched": graph_budget_ids,
        "current_hybrid_v3_exact": packed_current,
        "bm25": prior.pack_ranked(bm_order[:50], turns, turn_by_id),
        "hybrid_rrf_mmr_session": mmr_ids,
        "hybrid_llm_listwise": prior.pack_ranked(list_order[:50], turns, turn_by_id),
        "minilm_cross_encoder": prior.pack_ranked(minilm_order, turns, turn_by_id),
        "bge_reranker_v2_m3": prior.pack_ranked(bge_order, turns, turn_by_id),
        "query_reformulation_rrf_mmr": rewrite_mmr_ids,
    }
    contexts = {method: controls.render_context(ids, turn_by_id) for method, ids in selections.items()}
    token_counts = {method: len(ENC.encode(context, disallowed_special=())) for method, context in contexts.items()}
    if any(token_counts[method] > TOKEN_BUDGET for method in METHODS if method not in UNCAPPED):
        raise AssertionError("A budget-matched retrieval context exceeded 1,500 o200k tokens")

    retrieval = {}
    evidence_sessions = set(history["eligible_evidence_session_ids"])
    for method, ids in selections.items():
        sessions = [str(turn_by_id[record_id]["session_id"]) for record_id in ids]
        hits = set(sessions) & evidence_sessions
        retrieval[method] = {
            "selected_turn_ids": ids,
            "selected_session_ids": sessions,
            "selected_turn_count": len(ids),
            "selected_context_tokens_o200k": token_counts[method],
            "context_budget_policy": "historical native max-ten-turn policy, uncapped" if method in UNCAPPED else "1,500 o200k token cap",
            "evidence_session_hits": len(hits),
            "available_evidence_sessions": len(evidence_sessions),
            "evidence_session_recall": len(hits) / max(1, len(evidence_sessions)),
        }
    retrieval["bm25"]["selection_s"] = round(bm25_s, 6)
    retrieval["current_hybrid_v3_exact"]["selection_s"] = round(embedding_usage["latency_s"] + current_s, 6)
    retrieval["hybrid_rrf_mmr_session"]["selection_s"] = round(embedding_usage["latency_s"] + mmr_s, 6)
    retrieval["hybrid_llm_listwise"]["selection_s"] = round(embedding_usage["latency_s"] + float(listwise_usage.get("latency_s") or 0), 6)
    retrieval["minilm_cross_encoder"]["selection_s"] = round(embedding_usage["latency_s"] + minilm_s, 6)
    retrieval["bge_reranker_v2_m3"]["selection_s"] = round(embedding_usage["latency_s"] + bge_s, 6)
    retrieval["query_reformulation_rrf_mmr"]["selection_s"] = round(
        embedding_usage["latency_s"] + float(rewrite_usage["latency_s"]) + float(rewrite_embedding_usage["latency_s"]) + rewrite_bm25_seconds + rewrite_mmr_s,
        6,
    )

    generation_started = time.perf_counter()
    answers: dict[str, dict] = {}
    failures: list[dict] = []

    def generate_one(method: str) -> tuple[str, dict]:
        last_error = None
        retry_wait_s = 0.0
        max_attempts = 6
        for attempt in range(max_attempts):
            try:
                answer = controls.run_generation(question, contexts[method])
                answer["runner_attempt_count"] = attempt + 1
                answer["runner_retry_wait_s"] = round(retry_wait_s, 3)
                return method, answer
            except Exception as exc:  # retry transient provider failures by case/arm
                last_error = exc
                if attempt + 1 < max_attempts:
                    headers = getattr(getattr(exc, "response", None), "headers", {}) or {}
                    delay = None
                    for key, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
                        try:
                            if headers.get(key) is not None:
                                delay = max(0.0, min(120.0, float(headers[key]) * scale))
                                break
                        except (TypeError, ValueError):
                            pass
                    if delay is None:
                        delay = min(60.0, 10.0 * (2 ** attempt))
                    retry_wait_s += delay
                    time.sleep(delay)
        raise RuntimeError(f"generation failed for {method}: {type(last_error).__name__}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(generate_one, method) for method in METHODS]
        for future in concurrent.futures.as_completed(futures):
            method, answer = future.result()
            answers[method] = answer
    generation_wall_s = time.perf_counter() - generation_started
    exact = {method: bool(score_answer(answers[method]["text"], case["answer"])[3] == 1) for method in METHODS}
    judge = run_judge(question, contexts, answers)

    gen_in = sum(int(answer.get("input_tokens") or 0) for answer in answers.values())
    gen_out = sum(int(answer.get("output_tokens") or 0) for answer in answers.values())
    gpt6_calls = [rewrite_usage, listwise_usage]
    gpt6_in = sum(int(item.get("input_tokens") or 0) for item in gpt6_calls) + int(judge.get("input_tokens") or 0)
    gpt6_out = sum(int(item.get("output_tokens") or 0) for item in gpt6_calls) + int(judge.get("output_tokens") or 0)
    embed_in = int(embedding_usage.get("input_tokens") or 0) + int(rewrite_embedding_usage.get("input_tokens") or 0)
    estimated_cost = (
        (gen_in * GPT4O_MINI_PRICE[0] + gen_out * GPT4O_MINI_PRICE[1])
        + (gpt6_in * GPT6_LUNA_PRICE[0] + gpt6_out * GPT6_LUNA_PRICE[1])
        + (embed_in * EMBED_PRICE)
    ) / 1_000_000
    return {
        "case_id": case_id,
        "question_type": case.get("question_type"),
        "question": question,
        "question_date": question_date,
        "gold_answer_for_posthoc_metrics_only": case["answer"],
        "available_turn_count": len(turns),
        "available_evidence_session_count": len(evidence_sessions),
        "query_emotion": emotion,
        "retrieval": retrieval,
        "answers": answers,
        "exact_answer_correctness": exact,
        "judge": judge,
        "embedding_usage": embedding_usage,
        "rewrite_usage": rewrite_usage,
        "rewrite_embedding_usage": rewrite_embedding_usage,
        "listwise_usage": listwise_usage,
        "cross_encoder_usage": {
            "candidate_pool": "same top-50 RRF list for both cross-encoders",
            "pair_max_length": 512,
            "minilm_token_count": minilm_tokens,
            "minilm_latency_s": minilm_s,
            "bge_token_count": bge_tokens,
            "bge_latency_s": bge_s,
            "device": crossencoder.info.get("device"),
        },
        "generation_usage": {"input_tokens": gen_in, "output_tokens": gen_out, "wall_latency_s": generation_wall_s},
        "total_input_tokens": gen_in + gpt6_in + embed_in,
        "total_output_tokens": gen_out + gpt6_out,
        "estimated_api_cost_usd": estimated_cost,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if SUMMARY_PATH.exists():
        raise SystemExit("Analysis already exists; refusing to overwrite a completed experiment")
    split, additional_ids, cases = load_partition()
    policy_check = validate_policy_reconstruction()
    device = "separate cross-encoder worker; startup verifies CUDA"
    save_manifest(split, additional_ids, device, policy_check, "preflight_passed")
    preflight = {
        "status": "passed",
        "additional_development_cases": len(additional_ids),
        "loaded_case_ids_match_allowlist": set(cases) == set(additional_ids),
        "sealed_final_payloads_decoded": False,
        "policy_reconstruction": policy_check,
        "cross_encoder_device": device,
    }
    atomic_json(OUT_DIR / "preflight.json", preflight)
    if "--preflight-only" in sys.argv:
        print(json.dumps(preflight, indent=2))
        return

    completed_rows = read_jsonl(CASES_PATH)
    completed = {str(row["case_id"]): row for row in completed_rows}
    errors = read_jsonl(ERRORS_PATH)
    if len(completed) != len(completed_rows):
        raise ValueError("Duplicate completed case rows in resumable output")
    if set(completed) - set(additional_ids):
        raise ValueError("Checkpoint contains a case outside the additional-development allowlist")

    crossencoder = CrossEncoderWorker()
    device = crossencoder.info["device"]
    perception = PerceptionAgent()
    if not perception.use_model:
        crossencoder.close()
        raise RuntimeError("The established local PerceptionAgent model did not load; refusing an unmatched GraphMemory control")
    query_emotions: dict[str, str] = {}
    try:
        for case_id in additional_ids:
            if case_id in completed:
                continue
            with contextlib.redirect_stdout(io.StringIO()):
                emotion_result = perception.detect_emotion(str(cases[case_id]["question"]))
            query_emotions[case_id] = str(emotion_result.get("emotion", "neutral"))

        save_manifest(split, additional_ids, device, policy_check, "in_progress", {
        "completed_cases": len(completed),
        "error_cases": len(errors),
            "cross_encoder_worker": crossencoder.info,
            "gpu_python": str(GPU_PYTHON),
            "raw_content_policy": "Results preserve the public benchmark question, generated answers, and selected evidence for scientific audit; logs contain no user production data.",
        })
        for case_id in additional_ids:
            if case_id in completed:
                continue
            try:
                row = run_case(case_id, cases[case_id], query_emotions[case_id], crossencoder)
                append_jsonl(CASES_PATH, row)
                completed[case_id] = row
                save_manifest(split, additional_ids, device, policy_check, "in_progress", {
                    "completed_cases": len(completed),
                    "error_cases": len(errors),
                    "last_completed_case_id": case_id,
                    "cross_encoder_worker": crossencoder.info,
                    "gpu_python": str(GPU_PYTHON),
                })
                print(f"completed {len(completed)}/150: {case_id}", flush=True)
            except Exception as exc:
                error = {"case_id": case_id, "error_type": type(exc).__name__, "error_message": str(exc)[:1000], "timestamp": time.time()}
                append_jsonl(ERRORS_PATH, error)
                errors.append(error)
                save_manifest(split, additional_ids, device, policy_check, "in_progress_with_errors", {
                    "completed_cases": len(completed),
                    "error_cases": len(errors),
                    "last_error_case_id": case_id,
                    "cross_encoder_worker": crossencoder.info,
                    "gpu_python": str(GPU_PYTHON),
                })
                print(f"failed {case_id}: {type(exc).__name__}; saved for recovery", flush=True)
                raise

        if set(completed) != set(additional_ids):
            raise RuntimeError("Run did not complete exactly the 150 additional-development cases")
        atomic_json(OUT_DIR / "all_results.json", {"results": [completed[case_id] for case_id in additional_ids]})
        save_manifest(split, additional_ids, device, policy_check, "complete", {
            "completed_cases": len(completed),
            "error_cases": len(errors),
            "cross_encoder_worker": crossencoder.info,
            "gpu_python": str(GPU_PYTHON),
            "results_path": str(OUT_DIR / "all_results.json"),
        })
        print(f"saved {len(completed)} matched cases to {OUT_DIR}", flush=True)
    finally:
        crossencoder.close()


if __name__ == "__main__":
    main()
