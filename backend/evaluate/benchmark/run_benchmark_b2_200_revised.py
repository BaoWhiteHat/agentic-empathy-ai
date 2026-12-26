"""Reproducible, resumable Phase 2 Benchmark 2 runner.

The historical ``b2_200`` artifacts and runner are read-only inputs to this
experiment. All revised artifacts are written to ``results/b2_200_revised``.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import logging
import math
import os
import platform
import re
import shutil
import string
import subprocess
import sys
import time
import unicodedata
from collections import Counter
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chromadb
import numpy as np
import pandas as pd
import tiktoken
from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from openai import OpenAI


SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parents[1]
REPO_DIR = BACKEND_DIR.parent
RESULTS_DIR = SCRIPT_DIR / "results" / "b2_200_revised"
SMOKE_DIR = RESULTS_DIR / "smoke"
DATASET_PATH = BACKEND_DIR / "data" / "LongMemEval" / "longmemeval_s_cleaned.json"
SOURCE_CORPUS = BACKEND_DIR / "chroma_db_b1_no_overlap"
OPERATIONAL_CORPUS = BACKEND_DIR / "chroma_db_b2_revised"
HISTORICAL_RESULTS_DIR = SCRIPT_DIR / "results" / "b2_200"
HISTORICAL_GENERATED_PATH = HISTORICAL_RESULTS_DIR / "generated_responses_b2_200.csv"
HISTORICAL_SCORED_PATH = HISTORICAL_RESULTS_DIR / "scored_responses_b2_200.csv"
SAMPLE_MANIFEST_PATH = RESULTS_DIR / "evaluation_sample_manifest.json"
DATASET_AUDIT_PATH = RESULTS_DIR / "dataset_audit.json"
CORPUS_AUDIT_PATH = RESULTS_DIR / "corpus_overlap_audit.json"
EXPERIMENT_MANIFEST_PATH = RESULTS_DIR / "experiment_manifest.json"
GENERATED_PATH = RESULTS_DIR / "generated_answers.csv"
SCORED_PATH = RESULTS_DIR / "scored_answers.csv"
ERRORS_PATH = RESULTS_DIR / "failed_cases.jsonl"
API_LOG_PATH = RESULTS_DIR / "api_usage_log.jsonl"
RETRIEVAL_LOG_PATH = RESULTS_DIR / "retrieval_log.jsonl"

HF_REPO = "xiaowu0162/longmemeval-cleaned"
HF_REVISION = "98d7416c24c778c2fee6e6f3006e7a073259d48f"
HF_FILE_SHA256 = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
SAMPLE_SIZE = 200
SAMPLE_SEED = 42
HISTORY_TOP_K = 10
BM25_K1 = 1.5
BM25_B = 0.75
MAX_OUTER_RETRIES = 3
MAX_CONCURRENT_CASES = 4
EXPERIMENT_ID = f"20261213_{HF_FILE_SHA256[:8]}"
SMOKE_PREFIX = f"bench_b2rs_{EXPERIMENT_ID}_"
RUN_PREFIX = f"bench_b2r_{EXPERIMENT_ID}_"

CONFIGS = [
    "Baseline",
    "RAG",
    "RAG+Memory",
    "Full pipeline",
    "Agentic",
    "Simple History Retrieval",
]
MEMORY_CONFIGS = {"RAG+Memory", "Full pipeline", "Agentic", "Simple History Retrieval"}
RAG_CONFIGS = {"RAG", "RAG+Memory", "Full pipeline", "Agentic", "Simple History Retrieval"}
BASELINE_SYSTEM = (
    "You are a factual QA assistant. Answer the user's question briefly. "
    "Use only the information present in the question itself. "
    "If the question does not contain enough information, say you do not know."
)

CURRENT_TRACE: ContextVar["RunTrace | None"] = ContextVar("b2_revised_trace", default=None)

try:
    TOKENIZER = tiktoken.encoding_for_model("gpt-4o-mini")
    TOKENIZER_NAME = TOKENIZER.name
except Exception:
    TOKENIZER = tiktoken.get_encoding("cl100k_base")
    TOKENIZER_NAME = "cl100k_base-fallback"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_hashes(folder: Path) -> dict[str, str]:
    return {
        str(path.relative_to(folder)).replace("\\", "/"): sha256_file(path)
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def tree_fingerprint(hashes: dict[str, str]) -> str:
    serialized = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False, encoding="utf-8")
    # Windows can briefly deny replacement while the AV/indexer or an unlocked
    # progress reader has the prior CSV open. Retry the atomic swap briefly.
    for attempt in range(6):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.1 * (attempt + 1))


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temp, path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def normalize_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", "" if value is None else str(value)).casefold()
    text = "".join(
        " " if char in string.punctuation or unicodedata.category(char).startswith("P") else char
        for char in text
    )
    return re.sub(r"\s+", " ", text).strip()


def score_answer(response: Any, gold_answer: Any) -> tuple[str, str, str, int]:
    """Punctuation-to-space normalization plus exact or whole-token containment."""
    gold = normalize_text(gold_answer)
    answer = normalize_text(response)
    if not gold or not answer:
        return gold, answer, "empty", 0
    if answer == gold:
        return gold, answer, "exact", 1
    pattern = r"(?<!\w)" + re.escape(gold) + r"(?!\w)"
    if re.search(pattern, answer, flags=re.UNICODE):
        return gold, answer, "whole_phrase_containment", 1
    return gold, answer, "failed", 0


def count_tokens(text: str) -> int:
    return len(TOKENIZER.encode(text or ""))


def token_match_ids(texts: list[str], metadata: dict[str, Any] | None) -> list[str]:
    values = [str(value) for value in (metadata or {}).values() if value is not None]
    return values


def parse_dataset_date(value: str) -> datetime:
    # LongMemEval uses local, timezone-unspecified synthetic timestamps.
    return datetime.strptime(str(value), "%Y/%m/%d (%a) %H:%M")


def extract_message_text(message: Any) -> str:
    if not isinstance(message, dict):
        return ""
    content = message.get("content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                value = item.get("text")
                if value:
                    parts.append(str(value).strip())
            elif isinstance(item, str):
                parts.append(item.strip())
        return "\n".join(part for part in parts if part).strip()
    return str(content).strip()


def archive_case_rows() -> dict[str, dict[str, Any]]:
    if not HISTORICAL_GENERATED_PATH.exists():
        raise FileNotFoundError(f"Historical Benchmark 2 generated output missing: {HISTORICAL_GENERATED_PATH}")
    frame = pd.read_csv(HISTORICAL_GENERATED_PATH)
    baseline = frame[frame["config"] == "Baseline"].drop_duplicates("case_id")
    return {str(row.case_id): row._asdict() for row in baseline.itertuples(index=False)}


def select_and_validate_cases() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset missing: {DATASET_PATH}")
    dataset_sha = sha256_file(DATASET_PATH)
    if dataset_sha != HF_FILE_SHA256:
        raise ValueError(f"Pinned LongMemEval SHA-256 mismatch: {dataset_sha}")

    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    if not isinstance(data, list) or len(data) != 500:
        raise ValueError("Pinned LongMemEval-S cleaned data must be a 500-record top-level JSON array.")
    ids = [str(record.get("question_id", "")) for record in data]
    if len(set(ids)) != len(ids) or any(not value for value in ids):
        raise ValueError("LongMemEval data has missing or duplicate question IDs.")

    frame = pd.DataFrame(data)
    sampled = frame.sample(n=SAMPLE_SIZE, random_state=SAMPLE_SEED).sort_values("question_id")
    cases = sampled.to_dict(orient="records")
    if len(cases) != SAMPLE_SIZE or len({r["question_id"] for r in cases}) != SAMPLE_SIZE:
        raise ValueError("Evaluation sample does not contain 200 unique cases.")

    archive = archive_case_rows()
    sampled_ids = {str(row["question_id"]) for row in cases}
    if sampled_ids != set(archive):
        raise ValueError("Seed-42 sample IDs do not match all archived historical IDs.")
    question_match = all(
        str(archive[cid]["question"]) == str(next(r["question"] for r in cases if str(r["question_id"]) == cid))
        for cid in sampled_ids
    )
    gold_match = all(
        str(archive[cid]["gold_answer"]) == str(next(r["answer"] for r in cases if str(r["question_id"]) == cid))
        for cid in sampled_ids
    )
    if not question_match or not gold_match:
        raise ValueError("Archived question text or gold answers differ from the pinned dataset revision.")

    per_case_audit = []
    type_counts = Counter()
    future_session_cases = future_session_total = future_evidence_cases = future_evidence_total = 0
    evidence_unavailable_cases = partial_future_evidence_cases = 0
    source_order_inversion_cases = source_order_inversions = 0
    total_sessions = total_messages = eligible_sessions_total = 0
    for record in cases:
        question_id = str(record["question_id"])
        question = str(record.get("question", "")).strip()
        gold = str(record.get("answer", "")).strip()
        if not question or not gold:
            raise ValueError(f"Sample includes an empty question or gold answer: {question_id}")
        sessions = record.get("haystack_sessions", [])
        session_ids = record.get("haystack_session_ids", [])
        session_dates = record.get("haystack_dates", [])
        if not (len(sessions) == len(session_ids) == len(session_dates)):
            raise ValueError(f"Session/date/id arrays are misaligned for {question_id}")
        question_dt = parse_dataset_date(record["question_date"])
        dated = [(parse_dataset_date(d), i) for i, d in enumerate(session_dates)]
        inversions = sum(dated[i][0] > dated[i + 1][0] for i in range(len(dated) - 1))
        source_order_inversions += inversions
        source_order_inversion_cases += bool(inversions)
        future_indexes = [i for i, (dt, _) in enumerate(dated) if dt > question_dt]
        eligible_indexes = [i for i, (dt, _) in enumerate(dated) if dt <= question_dt]
        evidence_ids = {str(sid) for sid in record.get("answer_session_ids", [])}
        if not evidence_ids.issubset({str(sid) for sid in session_ids}):
            raise ValueError(f"Gold evidence references a missing session in {question_id}")
        future_evidence = {str(session_ids[i]) for i in future_indexes} & evidence_ids
        eligible_evidence = {str(session_ids[i]) for i in eligible_indexes} & evidence_ids
        future_session_cases += bool(future_indexes)
        future_session_total += len(future_indexes)
        future_evidence_cases += bool(future_evidence)
        future_evidence_total += len(future_evidence)
        evidence_unavailable_cases += bool(evidence_ids and not eligible_evidence)
        partial_future_evidence_cases += bool(eligible_evidence and future_evidence)
        eligible_sessions_total += len(eligible_indexes)
        total_sessions += len(sessions)
        total_messages += sum(len(session) for session in sessions if isinstance(session, list))
        qtype = str(record.get("question_type", "unknown"))
        type_counts[qtype] += 1
        per_case_audit.append({
            "question_id": question_id,
            "question_type": qtype,
            "is_abstention": question_id.endswith("_abs"),
            "question_date": record["question_date"],
            "source_sessions": len(sessions),
            "eligible_sessions_at_question_date": len(eligible_indexes),
            "future_sessions_excluded": len(future_indexes),
            "answer_evidence_session_count": len(evidence_ids),
            "eligible_answer_evidence_count": len(eligible_evidence),
            "future_answer_evidence_count": len(future_evidence),
            "answer_evidence_available_at_question_date": bool(eligible_evidence),
        })

    id_digest = hashlib.sha256("\n".join(sorted(sampled_ids)).encode("utf-8")).hexdigest()
    manifest_cases = []
    for record, audit in zip(cases, per_case_audit):
        manifest_cases.append({
            "question_id": str(record["question_id"]),
            "question_type": str(record.get("question_type", "unknown")),
            "is_abstention": str(record["question_id"]).endswith("_abs"),
            "question": str(record["question"]),
            "gold_answer": str(record["answer"]),
            "question_date": str(record["question_date"]),
            "answer_session_ids": [str(sid) for sid in record.get("answer_session_ids", [])],
            "source_session_count": audit["source_sessions"],
            "eligible_session_count": audit["eligible_sessions_at_question_date"],
            "future_session_count_excluded": audit["future_sessions_excluded"],
            "eligible_answer_evidence_count": audit["eligible_answer_evidence_count"],
        })

    dataset_audit = {
        "source": HF_REPO,
        "revision": HF_REVISION,
        "variant": "LongMemEval-S cleaned release",
        "file": DATASET_PATH.name,
        "sha256": dataset_sha,
        "source_record_count": len(data),
        "sample_size": len(cases),
        "sampling_method": "pandas DataFrame.sample(n=200, random_state=42), sorted by question_id for storage",
        "sampling_seed": SAMPLE_SEED,
        "original_historical_id_set_recovered": True,
        "sample_id_set_sha256_sorted_newline_joined": id_digest,
        "archived_question_text_exact_match_count": sum(question_match for _ in range(SAMPLE_SIZE)),
        "archived_gold_answer_exact_match_count": sum(gold_match for _ in range(SAMPLE_SIZE)),
        "question_type_counts": dict(sorted(type_counts.items())),
        "abstention_case_count": sum(r["question_id"].endswith("_abs") for r in cases),
        "source_session_count": total_sessions,
        "source_message_count": total_messages,
        "eligible_sessions_after_question_date_cutoff": eligible_sessions_total,
        "cases_with_future_sessions_excluded": future_session_cases,
        "future_sessions_excluded_total": future_session_total,
        "cases_with_future_answer_evidence": future_evidence_cases,
        "future_answer_evidence_session_references": future_evidence_total,
        "cases_with_no_answer_evidence_available_by_question_date": evidence_unavailable_cases,
        "cases_with_both_eligible_and_future_answer_evidence": partial_future_evidence_cases,
        "source_session_order_inversion_cases": source_order_inversion_cases,
        "source_session_timestamp_inversions": source_order_inversions,
        "cleaning_rules": [
            "No evaluation cases were excluded; the recovered 200 question IDs, questions, and gold answers are retained.",
            "Keep only history sessions whose timestamp is at or before question_date; excluded sessions are counted in the case audit.",
            "Stable-sort eligible sessions by parsed timestamp, using original array index as the tie-break.",
            "Skip empty message text; preserve user messages, assistant messages, and roles, including assistant-only turns.",
            "Do not replay question text, gold answers, answer_session_ids, or has_answer annotations.",
        ],
        "limitations": [
            "The original local dataset file and its hash were absent, so the historical source revision cannot be proven; the pinned official revision reproduces all archived IDs, questions, and gold answers.",
            "Five retained cases have no answer-evidence session dated on or before question_date after future sessions are removed; those original gold labels remain in the 200-case denominator.",
        ],
    }
    atomic_json(SAMPLE_MANIFEST_PATH, {
        "dataset": {k: v for k, v in dataset_audit.items() if k != "cleaning_rules" and k != "limitations"},
        "cases": manifest_cases,
        "note": "Question and gold fields are for evaluation/scoring only and are never sent to retrieval or generation.",
    })
    atomic_json(DATASET_AUDIT_PATH, dataset_audit)
    atomic_json(RESULTS_DIR / "history_cutoff_audit.json", {"cases": per_case_audit, "summary": dataset_audit})
    atomic_csv(RESULTS_DIR / "history_cutoff_audit.csv", pd.DataFrame(per_case_audit))
    return cases, dataset_audit


def _record_text(record: dict[str, Any]) -> str:
    return f"{record['user_input']}\n{record['assistant_response']}".strip()


def prepare_history(case: dict[str, Any]) -> dict[str, Any]:
    question_id = str(case["question_id"])
    qdate = parse_dataset_date(case["question_date"])
    source = list(zip(
        case.get("haystack_sessions", []),
        case.get("haystack_session_ids", []),
        case.get("haystack_dates", []),
        range(len(case.get("haystack_sessions", []))),
    ))
    eligible = []
    excluded_future = []
    for session, session_id, date_label, source_index in source:
        parsed = parse_dataset_date(date_label)
        if parsed <= qdate:
            eligible.append((parsed, source_index, session, str(session_id), str(date_label)))
        else:
            excluded_future.append((parsed, source_index, str(session_id), str(date_label)))
    eligible.sort(key=lambda item: (item[0], item[1]))

    turns: list[dict[str, Any]] = []
    empty_messages = 0
    unexpected_roles = 0
    total_nonempty_messages = 0
    for session_rank, (parsed, source_index, session, session_id, date_label) in enumerate(eligible):
        if not isinstance(session, list):
            raise ValueError(f"Malformed history session for {question_id}")
        pending_user: str | None = None
        local_turn = 0

        def add_turn(user_text: str, assistant_text: str, kind: str) -> None:
            nonlocal local_turn
            local_turn += 1
            turns.append({
                "record_id": f"{question_id}:s{source_index:03d}:t{local_turn:03d}",
                "session_id": session_id,
                "session_date": date_label,
                "timestamp": parsed.timestamp() + (session_rank * 0.1) + (local_turn * 0.001),
                "user_input": user_text.strip(),
                "assistant_response": assistant_text.strip(),
                "turn_kind": kind,
                "source_session_index": source_index,
                "session_rank": session_rank,
            })

        for message in session:
            text = extract_message_text(message)
            if not text:
                empty_messages += 1
                continue
            total_nonempty_messages += 1
            role = str(message.get("role", "")).lower() if isinstance(message, dict) else ""
            if role == "user":
                if pending_user is not None:
                    add_turn(pending_user, "", "user_only_before_next_user")
                pending_user = text
            elif role == "assistant":
                if pending_user is None:
                    add_turn("", text, "assistant_only")
                else:
                    add_turn(pending_user, text, "user_assistant_pair")
                    pending_user = None
            else:
                unexpected_roles += 1
        if pending_user is not None:
            add_turn(pending_user, "", "user_only_at_session_end")

    answer_session_ids = {str(x) for x in case.get("answer_session_ids", [])}
    eligible_evidence_ids = {turn["session_id"] for turn in turns} & answer_session_ids
    return {
        "question_date": str(case["question_date"]),
        "question_date_parsed": qdate,
        "source_session_count": len(source),
        "eligible_session_count": len(eligible),
        "future_sessions_excluded": len(excluded_future),
        "available_message_count": total_nonempty_messages,
        "empty_message_count": empty_messages,
        "unexpected_role_count": unexpected_roles,
        "turns": turns,
        "available_turn_count": len(turns),
        "eligible_evidence_session_ids": sorted(eligible_evidence_ids),
    }


def audit_corpus_and_copy() -> dict[str, Any]:
    if not SOURCE_CORPUS.exists():
        raise FileNotFoundError(f"Phase 1B corrected ChromaDB not found: {SOURCE_CORPUS}")
    source_hashes = tree_hashes(SOURCE_CORPUS)
    if len(source_hashes) < 2:
        raise ValueError("Corrected ChromaDB looks incomplete.")
    source_fingerprint = tree_fingerprint(source_hashes)

    b1_audit_path = SCRIPT_DIR / "results" / "b1_500_no_overlap" / "corpus_audit.json"
    b1_audit = json.loads(b1_audit_path.read_text(encoding="utf-8"))
    if b1_audit.get("after", {}).get("count") != 11774:
        raise ValueError("Phase 1B corpus audit does not identify the expected 11,774-record corpus.")
    expected_vector_hash = b1_audit.get("retained_vectors_sha256")
    expected_ids_hash = b1_audit.get("after", {}).get("ids_sha256")

    previous_audit = json.loads(CORPUS_AUDIT_PATH.read_text(encoding="utf-8")) if CORPUS_AUDIT_PATH.exists() else {}
    if OPERATIONAL_CORPUS.exists():
        # Chroma may update SQLite bookkeeping on open, so resume validation
        # uses semantic record/embedding fingerprints and immutable HNSW files.
        if previous_audit.get("source_file_sha256") and previous_audit["source_file_sha256"] != source_hashes:
            raise ValueError("Phase 1B source Chroma files changed since the B2 copy was prepared.")
        source_vectors = {k: v for k, v in source_hashes.items() if k != "chroma.sqlite3"}
        copy_vectors = {k: v for k, v in tree_hashes(OPERATIONAL_CORPUS).items() if k != "chroma.sqlite3"}
        if source_vectors != copy_vectors:
            raise ValueError("B2 operational HNSW files differ from the corrected Phase 1B corpus.")
        if previous_audit.get("copy_exact_match") is not True:
            raise ValueError("No prior record proves that the B2 operational copy began as a byte-exact source copy.")
    else:
        shutil.copytree(SOURCE_CORPUS, OPERATIONAL_CORPUS)
        initial_copy_hashes = tree_hashes(OPERATIONAL_CORPUS)
        if initial_copy_hashes != source_hashes:
            raise ValueError("B2 operational ChromaDB copy did not match source hashes.")
        previous_audit = {
            "copy_exact_match": True,
            "source_file_sha256": source_hashes,
            "source_tree_fingerprint_sha256": source_fingerprint,
            "operational_copy_fingerprint_sha256": tree_fingerprint(initial_copy_hashes),
        }

    raw_data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    frame = pd.DataFrame(raw_data).sample(n=SAMPLE_SIZE, random_state=SAMPLE_SEED)
    records = frame.to_dict(orient="records")
    q_by_id = {str(r["question_id"]): unicodedata.normalize("NFKC", str(r["question"])).casefold() for r in records}
    gold_by_id = {str(r["question_id"]): unicodedata.normalize("NFKC", str(r["answer"])).casefold() for r in records}

    client = chromadb.PersistentClient(path=str(OPERATIONAL_CORPUS))
    collection = client.get_collection("soulmate_knowledge_base")
    corpus_count = collection.count()
    if corpus_count != 11774:
        raise ValueError(f"B1 corrected corpus record count changed: {corpus_count}")
    corpus = collection.get(include=["documents", "metadatas", "embeddings"])
    docs = corpus["documents"] or []
    metadatas = corpus["metadatas"] or []
    ids = corpus["ids"]
    embeddings = corpus["embeddings"]

    sorted_ids = sorted(str(value) for value in ids)
    ids_hash = hashlib.sha256("\n".join(sorted_ids).encode("utf-8")).hexdigest()
    vector_hashes = {
        str(doc_id): hashlib.sha256(np.asarray(vector, dtype="<f4").tobytes()).hexdigest()
        for doc_id, vector in zip(ids, embeddings)
    }
    retained_vectors_hash = hashlib.sha256(json.dumps(vector_hashes, sort_keys=True).encode("utf-8")).hexdigest()
    records_for_hash = sorted(
        (
            str(doc_id),
            doc,
            metadata or {},
        )
        for doc_id, doc, metadata in zip(ids, docs, metadatas)
    )
    record_hash = hashlib.sha256()
    for record in records_for_hash:
        record_hash.update(json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        record_hash.update(b"\n")
    record_fingerprint = record_hash.hexdigest()
    if ids_hash != expected_ids_hash:
        raise ValueError("B2 operational collection IDs do not match the Phase 1B audited ID set.")
    if retained_vectors_hash != expected_vector_hash:
        raise ValueError("B2 operational embeddings do not match the Phase 1B retained-vector hash.")
    if previous_audit.get("operational_records_sha256") and previous_audit["operational_records_sha256"] != record_fingerprint:
        raise ValueError("B2 operational document/metadata records changed since preflight.")

    def simple_norm(value: Any) -> str:
        return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(value or "")).casefold()).strip()

    exact_question = substring_question = exact_gold_document = qa_same_record = id_mentions = 0
    metadata_keys: set[str] = set()
    for doc, metadata in zip(docs, metadatas):
        metadata_keys.update((metadata or {}).keys())
    normalized_records = []
    for doc_id, doc, metadata in zip(ids, docs, metadatas):
        normalized_doc = simple_norm(doc)
        normalized_fields = [simple_norm(value) for value in (metadata or {}).values()]
        combined = " ".join([normalized_doc] + normalized_fields)
        normalized_records.append((str(doc_id).casefold(), normalized_doc, normalized_fields, combined))
    for question_id, question in q_by_id.items():
        gold = gold_by_id[question_id]
        found_exact = found_question_substring = found_exact_gold = found_pair = found_id = False
        for doc_id, normalized_doc, normalized_fields, combined in normalized_records:
            if question and (question == normalized_doc or question in normalized_fields):
                found_exact = True
            if question and question in normalized_doc:
                found_question_substring = True
            if gold and gold == normalized_doc:
                found_exact_gold = True
            if question and gold and question in combined and gold in combined:
                found_pair = True
            if question_id.casefold() in str(doc_id).casefold() or question_id.casefold() in normalized_doc:
                found_id = True
        exact_question += found_exact
        substring_question += found_question_substring
        exact_gold_document += found_exact_gold
        qa_same_record += found_pair
        id_mentions += found_id

    del corpus, collection, client
    import gc
    gc.collect()
    if tree_hashes(SOURCE_CORPUS) != source_hashes:
        raise RuntimeError("The Phase 1B Chroma source changed while auditing its disposable copy.")

    audit = {
        "source_corpus": str(SOURCE_CORPUS.relative_to(REPO_DIR)).replace("\\", "/"),
        "operational_copy": str(OPERATIONAL_CORPUS.relative_to(REPO_DIR)).replace("\\", "/"),
        "collection": "soulmate_knowledge_base",
        "record_count": corpus_count,
        "embedding_model": "text-embedding-3-small",
        "retrieval_top_k": 3,
        "source_file_sha256": source_hashes,
        "source_tree_fingerprint_sha256": source_fingerprint,
        "operational_copy_fingerprint_sha256": previous_audit.get("operational_copy_fingerprint_sha256"),
        "operational_current_record_fingerprint_sha256": record_fingerprint,
        "operational_ids_sha256": ids_hash,
        "operational_embeddings_sha256": retained_vectors_hash,
        "copy_exact_match": previous_audit.get("copy_exact_match", False),
        "b2_direct_overlap_check": {
            "evaluation_sample_size": len(records),
            "normalized_exact_question_match_records": exact_question,
            "question_substring_in_document_records": substring_question,
            "exact_gold_as_document_records": exact_gold_document,
            "question_and_gold_in_same_corpus_record": qa_same_record,
            "evaluation_question_id_mentions": id_mentions,
            "additional_b2_overlap_filter_applied": False,
        },
        "metadata_keys": sorted(metadata_keys),
        "notes": [
            "The B2 operational copy began as a byte-exact Phase 1B corrected corpus copy; resume validation checks the audited ID set, embeddings, document/metadata fingerprint, and immutable HNSW files because Chroma may update operational SQLite bookkeeping.",
            "The B1 source is hashed but never opened by Chroma in this runner.",
            "The overlap scan checks normalized questions, question substrings, full gold answers, question-answer co-occurrence, IDs, and record metadata.",
        ],
    }
    atomic_json(CORPUS_AUDIT_PATH, audit)
    return audit


def create_turn_document(turn: dict[str, Any]) -> str:
    fields = []
    if turn["user_input"]:
        fields.append("User: " + turn["user_input"])
    if turn["assistant_response"]:
        fields.append("Assistant: " + turn["assistant_response"])
    return "\n".join(fields)


def bm25_retrieve(question: str, turns: list[dict[str, Any]], top_k: int = HISTORY_TOP_K) -> tuple[list[dict[str, Any]], list[float]]:
    """Small deterministic Okapi BM25 over the same user/assistant turn units as GraphMemory."""
    if not turns:
        return [], []
    word_re = re.compile(r"\w+", flags=re.UNICODE)
    query_tokens = word_re.findall(question.casefold())
    docs = [word_re.findall(create_turn_document(turn).casefold()) for turn in turns]
    n_docs = len(docs)
    lengths = [len(doc) for doc in docs]
    avg_len = (sum(lengths) / n_docs) if n_docs else 0.0
    dfs: Counter[str] = Counter()
    tfs: list[Counter[str]] = []
    for document in docs:
        tf = Counter(document)
        tfs.append(tf)
        dfs.update(tf.keys())
    scores = []
    for index, (doc, tf, length) in enumerate(zip(docs, tfs, lengths)):
        score = 0.0
        for term in query_tokens:
            freq = tf.get(term, 0)
            if not freq:
                continue
            idf = math.log(1.0 + (n_docs - dfs[term] + 0.5) / (dfs[term] + 0.5))
            norm = freq + BM25_K1 * (1.0 - BM25_B + BM25_B * (length / avg_len if avg_len else 0.0))
            score += idf * (freq * (BM25_K1 + 1.0)) / norm
        scores.append(score)
    ranked = sorted(
        range(len(turns)),
        key=lambda index: (-scores[index], -float(turns[index]["timestamp"]), index),
    )[: min(top_k, len(turns))]
    selected = sorted((turns[index] for index in ranked), key=lambda turn: (turn["timestamp"], turn["record_id"]))
    return selected, [scores[index] for index in ranked]


def format_dated_history(question_date: str, turns: list[dict[str, Any]]) -> str:
    if not turns:
        return ""
    lines = [f"Question date: {question_date}", "Relevant history (session dates are provided):"]
    for turn in turns:
        lines.append(f"Session date: {turn['session_date']}")
        if turn["user_input"]:
            lines.append("User: " + turn["user_input"])
        response = turn["assistant_response"]
        if response and "System: Acknowledged" not in response:
            lines.append("Soulmate: " + response)
    return "\n".join(lines)


def parse_memory_context(context: str) -> list[dict[str, str]]:
    pairs: list[dict[str, str]] = []
    current: dict[str, str] | None = None

    def finish() -> None:
        if current is not None:
            pairs.append(current.copy())

    for line in (context or "").splitlines():
        if line.startswith("User: "):
            finish()
            current = {"user_input": line[len("User: "):], "assistant_response": ""}
        elif line.startswith("Soulmate: ") and current is not None:
            current["assistant_response"] = line[len("Soulmate: "):]
        elif current is not None:
            key = "assistant_response" if current["assistant_response"] else "user_input"
            current[key] = (current[key] + "\n" + line).strip()
    finish()
    return pairs


def map_graph_context_to_records(context: str, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pairs = parse_memory_context(context)
    selected = []
    used: set[str] = set()
    for pair in pairs:
        user_text = pair["user_input"].strip()
        assistant_text = pair["assistant_response"].strip()
        candidates = [record for record in records if record["record_id"] not in used and record["user_input"].strip() == user_text]
        if assistant_text:
            exact = [record for record in candidates if record["assistant_response"].strip() == assistant_text]
            if exact:
                candidates = exact
        else:
            compatible = [
                record for record in candidates
                if not record["assistant_response"].strip()
                or record["assistant_response"].strip().startswith("System: Acknowledged")
            ]
            if compatible:
                candidates = compatible
        if candidates:
            record = candidates[0]
            used.add(record["record_id"])
            selected.append(record)
    return selected


class RunTrace:
    def __init__(self, case_id: str, config: str, user_id: str, is_smoke: bool):
        self.case_id = case_id
        self.config = config
        self.user_id = user_id
        self.is_smoke = is_smoke
        self.api_calls: list[dict[str, Any]] = []
        self.rag_searches: list[dict[str, Any]] = []
        self.rag_retrieved_ids: list[str] = []
        self.rag_context_text = ""
        self.rag_retrieval_seconds = 0.0
        self.history_retrieval_seconds = 0.0
        self.router_history_check_seconds = 0.0
        self.bm25_scores: list[float] = []
        self.history_method: str = "none"
        self.history_retrieved: list[dict[str, Any]] = []
        self.history_context_text = ""
        self.raw_router_decision: dict[str, Any] | None = None
        self.router_decision_source = "not_applicable"
        self.risk_info: dict[str, Any] = {}
        self.effective_decision: dict[str, Any] = {}
        self.safety_override = False
        self.emotion = "neutral"
        self.emotion_latency_seconds = 0.0

    def record_api_call(
        self,
        call_type: str,
        model: str | None,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        duration: float,
        prompt_hash: str = "",
        prompt_token_estimate: int | None = None,
        cached_tokens: int = 0,
        usage_reported: bool = True,
    ) -> None:
        self.api_calls.append({
            "question_id": self.case_id,
            "config": self.config,
            "call_type": call_type,
            "model_id": model or "unknown",
            "input_tokens": prompt_tokens,
            "output_tokens": completion_tokens,
            "cached_input_tokens": cached_tokens,
            "prompt_hash_sha256": prompt_hash,
            "prompt_token_estimate": prompt_token_estimate,
            "usage_reported_by_api": bool(usage_reported),
            "latency_seconds": round(float(duration), 6),
            "recorded_at_utc": utc_now(),
        })


def prompt_metadata(messages: list[dict[str, Any]]) -> tuple[str, int]:
    normalized = []
    text_parts = []
    for message in messages:
        role = message.get("role", "")
        content = str(message.get("content", ""))
        normalized.append({"role": role, "content": content})
        text_parts.append(f"{role}: {content}")
    encoded = json.dumps(normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest(), count_tokens("\n".join(text_parts))


class UsageCallback(BaseCallbackHandler):
    def __init__(self, trace: RunTrace, prompt_hash: str, prompt_estimate: int):
        self.trace = trace
        self.prompt_hash = prompt_hash
        self.prompt_estimate = prompt_estimate
        self.started: dict[str, float] = {}

    def on_llm_start(self, serialized: dict[str, Any], prompts: list[str], *, run_id: Any, **kwargs: Any) -> None:
        self.started[str(run_id)] = time.perf_counter()

    def on_chat_model_start(self, serialized: dict[str, Any], messages: list[list[Any]], *, run_id: Any, **kwargs: Any) -> None:
        self.started[str(run_id)] = time.perf_counter()

    def on_llm_end(self, response: Any, *, run_id: Any, **kwargs: Any) -> None:
        duration = time.perf_counter() - self.started.pop(str(run_id), time.perf_counter())
        llm_output = getattr(response, "llm_output", None) or {}
        usage = llm_output.get("token_usage") or llm_output.get("usage") or {}
        model_id = llm_output.get("model_name") or llm_output.get("model")
        generations = getattr(response, "generations", []) or []
        if generations and generations[0]:
            generation_info = getattr(generations[0][0], "generation_info", None) or {}
            usage = usage or generation_info.get("token_usage") or generation_info.get("usage") or {}
            model_id = model_id or generation_info.get("model_name") or generation_info.get("model")
        input_tokens = usage.get("prompt_tokens", usage.get("input_tokens")) if isinstance(usage, dict) else None
        output_tokens = usage.get("completion_tokens", usage.get("output_tokens")) if isinstance(usage, dict) else None
        cached = 0
        if isinstance(usage, dict):
            details = usage.get("prompt_tokens_details") or usage.get("input_token_details") or {}
            if isinstance(details, dict):
                cached = int(details.get("cached_tokens", details.get("cache_read", 0)) or 0)
        if not model_id and generations and generations[0]:
            message = getattr(generations[0][0], "message", None)
            metadata = getattr(message, "response_metadata", None) or {}
            model_id = metadata.get("model_name") or metadata.get("model")
        self.trace.record_api_call(
            "answer_generation", model_id or "unknown",
            int(input_tokens) if input_tokens is not None else None,
            int(output_tokens) if output_tokens is not None else None,
            duration, self.prompt_hash, self.prompt_estimate, cached,
            usage_reported=input_tokens is not None and output_tokens is not None,
        )


def patch_openai_resource(resource: Any, call_type: str) -> None:
    original = resource.create

    def tracked_create(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        prompt_hash = ""
        prompt_estimate = None
        if call_type == "router":
            messages = kwargs.get("messages", [])
            prompt_hash, prompt_estimate = prompt_metadata(messages)
        result = original(*args, **kwargs)
        duration = time.perf_counter() - start
        trace = CURRENT_TRACE.get()
        if trace is not None:
            usage = getattr(result, "usage", None)
            if call_type == "router":
                in_tokens = getattr(usage, "prompt_tokens", None)
                out_tokens = getattr(usage, "completion_tokens", None)
                details = getattr(usage, "prompt_tokens_details", None)
                cached = getattr(details, "cached_tokens", 0) if details else 0
            else:
                in_tokens = getattr(usage, "prompt_tokens", None)
                out_tokens = 0
                cached = 0
            trace.record_api_call(
                call_type,
                getattr(result, "model", None),
                int(in_tokens) if in_tokens is not None else None,
                int(out_tokens) if out_tokens is not None else None,
                duration,
                prompt_hash,
                prompt_estimate,
                int(cached or 0),
                usage_reported=in_tokens is not None,
            )
        return result

    resource.create = tracked_create


def install_instrumentation(system: Any, history_by_user: dict[str, dict[str, Any]]) -> None:
    base_memory_get_context = system.memory.get_context
    simple_retrieval_users: set[str] = set()
    system._b2_simple_retrieval_users = simple_retrieval_users

    def tracked_get_context(
        user_id: str,
        limit: int = 10,
        current_emotion: str | None = None,
        current_message: str | None = None,
    ) -> str:
        trace = CURRENT_TRACE.get()
        start = time.perf_counter()
        if current_message is not None and user_id in simple_retrieval_users:
            history = history_by_user[user_id]
            selected, scores = bm25_retrieve(current_message, history["turns"], HISTORY_TOP_K)
            text = format_dated_history(history["question_date"], selected)
            elapsed = time.perf_counter() - start
            if trace is not None:
                trace.history_method = "BM25"
                trace.history_retrieval_seconds += elapsed
                trace.history_retrieved = selected
                trace.bm25_scores = scores
                trace.history_context_text = text
            return text

        raw = base_memory_get_context(
            user_id,
            limit=limit,
            current_emotion=current_emotion,
            current_message=current_message,
        )
        elapsed = time.perf_counter() - start
        if current_message is None:
            if trace is not None:
                trace.router_history_check_seconds += elapsed
            return raw

        history = history_by_user.get(user_id)
        selected = map_graph_context_to_records(raw, history["turns"] if history else [])
        text = format_dated_history(history["question_date"], selected) if history else raw
        if history and history["turns"] and not selected:
            raise RuntimeError("Neo4j GraphMemory returned no traceable turns for a non-empty replayed history.")
        if trace is not None:
            trace.history_method = "Neo4j GraphMemory"
            trace.history_retrieval_seconds += elapsed
            trace.history_retrieved = selected
            trace.history_context_text = text
        return text

    system.memory.get_context = tracked_get_context

    original_retrieve = system.knowledge.retrieve_examples
    original_similarity_search = system.knowledge.vector_db.similarity_search

    def tracked_similarity_search(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        try:
            docs = original_similarity_search(*args, **kwargs)
        except Exception as exc:
            trace = CURRENT_TRACE.get()
            if trace is not None:
                trace.rag_searches.append({
                    "retrieval_mode": "filtered" if kwargs.get("filter") else "fallback_unfiltered",
                    "record_ids": [],
                    "record_count": 0,
                    "latency_seconds": round(time.perf_counter() - start, 6),
                    "error_type": type(exc).__name__,
                })
            raise
        trace = CURRENT_TRACE.get()
        if trace is not None:
            found_ids = [str(getattr(doc, "id", None) or doc.metadata.get("id") or "") for doc in docs]
            trace.rag_searches.append({
                "retrieval_mode": "emotion_filtered" if kwargs.get("filter") else "fallback_unfiltered",
                "record_ids": found_ids,
                "record_count": len(docs),
                "latency_seconds": round(time.perf_counter() - start, 6),
            })
        return docs

    system.knowledge.vector_db.similarity_search = tracked_similarity_search

    def tracked_retrieve(query: str, emotion: str, k: int = 3) -> str:
        trace = CURRENT_TRACE.get()
        start = time.perf_counter()
        text = original_retrieve(query, emotion, k=k)
        elapsed = time.perf_counter() - start
        if trace is not None:
            trace.rag_retrieval_seconds += elapsed
            trace.rag_context_text = text
            if trace.rag_searches and trace.rag_searches[-1].get("record_count", 0) > 0:
                trace.rag_retrieved_ids = trace.rag_searches[-1]["record_ids"]
            if not text or not trace.rag_retrieved_ids:
                raise RuntimeError("RAG retrieval returned no corpus records for a non-empty evaluation query.")
        return text

    system.knowledge.retrieve_examples = tracked_retrieve

    patch_openai_resource(system.router.client.chat.completions, "router")
    patch_openai_resource(system.knowledge.embedding_model.client, "embedding")

    def tracked_router_decide(
        seeker_post: str,
        emotion: str,
        has_history: bool,
        has_ocean: bool,
        narrative: str = "",
        ocean_profile: str = "",
    ) -> dict[str, Any]:
        decision = system._b2_original_router_decide(
            seeker_post, emotion, has_history, has_ocean, narrative=narrative, ocean_profile=ocean_profile
        )
        trace = CURRENT_TRACE.get()
        if trace is not None:
            trace.raw_router_decision = dict(decision)
            reasoning = str(decision.get("reasoning", ""))
            if reasoning.startswith("Guardrail:"):
                trace.router_decision_source = "production_guardrail"
            elif reasoning == "fallback":
                trace.router_decision_source = "production_fallback"
                raise RuntimeError("Production Router fell back after an API error; the case is not scored.")
            else:
                trace.router_decision_source = "production_router_llm"
        return decision

    system._b2_original_router_decide = system.router.decide
    system.router.decide = tracked_router_decide

    def tracked_generate_response(
        user_input: str,
        emotion: str,
        response_time: str,
        memory: str = "",
        long_term_profile: str = "No history",
        rag_examples: str = "",
        safe_mode: bool = False,
        risk_type: str = "normal_support",
        safety_instruction: str = "",
        **kwargs: Any,
    ) -> str:
        trace = CURRENT_TRACE.get()
        if trace is None:
            raise RuntimeError("Benchmark generation ran without an active trace recorder.")
        values = {
            "user_input": user_input,
            "emotion": emotion,
            "response_time": response_time,
            "memory": memory,
            "long_term_profile": long_term_profile,
            "rag_examples": rag_examples,
            "risk_type": risk_type,
            "safety_instruction": safety_instruction,
            "openness": kwargs.get("openness", 0.5),
            "conscientiousness": kwargs.get("conscientiousness", 0.5),
            "extraversion": kwargs.get("extraversion", 0.5),
            "agreeableness": kwargs.get("agreeableness", 0.5),
            "neuroticism": kwargs.get("neuroticism", 0.5),
        }
        prompt_template = system.dialogue.safe_prompt if safe_mode else system.dialogue.normal_prompt
        messages = prompt_template.format_messages(**values)
        rendered = [{"role": "user" if message.type == "human" else message.type, "content": message.content} for message in messages]
        prompt_hash, prompt_estimate = prompt_metadata(rendered)
        callback = UsageCallback(trace, prompt_hash, prompt_estimate)
        chain = system.dialogue.safe_chain if safe_mode else system.dialogue.normal_chain
        # Same production prompt, model, and output parser; only a token-usage callback is added.
        response = chain.invoke(values, config={"callbacks": [callback]})
        return str(response).strip().replace('"', "")

    system.dialogue.generate_response = tracked_generate_response


def safe_user_id(prefix: str, config: str, question_id: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", config.lower()).strip("_")
    return f"{prefix}{slug}_{question_id}"


def delete_benchmark_user(system: Any, user_id: str) -> None:
    if not system.memory or not system.memory.driver:
        raise RuntimeError("Neo4j is unavailable.")
    with system.memory.driver.session() as session:
        session.run("MATCH (u:User {id: $id}) DETACH DELETE u", id=user_id).consume()


def seed_benchmark_history(system: Any, user_id: str, turns: list[dict[str, Any]]) -> None:
    """Replay the production User-[:HAS_TURN]->Turn schema in one isolated transaction."""
    delete_benchmark_user(system, user_id)
    query = """
    MERGE (u:User {id: $user_id})
    WITH u
    UNWIND $turns AS turn
    CREATE (t:Turn {
        user_input: turn.user_input,
        ai_response: turn.assistant_response,
        emotion: 'neutral',
        timestamp: turn.timestamp,
        risk_level: 'low',
        risk_type: 'normal_support',
        raw_stored: true,
        b2_record_id: turn.record_id,
        b2_session_id: turn.session_id,
        b2_session_date: turn.session_date
    })
    CREATE (u)-[:HAS_TURN]->(t)
    """
    with system.memory.driver.session() as session:
        session.run(query, user_id=user_id, turns=turns).consume()


def _row_decision(flags: dict[str, Any], source: str = "fixed") -> dict[str, Any]:
    return {
        "use_rag": bool(flags.get("use_rag", False)),
        "use_memory": bool(flags.get("use_memory", False)),
        "use_ocean": bool(flags.get("use_ocean", False)),
        "reasoning": str(flags.get("reasoning", source)),
    }


def effective_route_label(row: dict[str, Any]) -> str:
    if row.get("risk_type") == "self_harm_or_suicide":
        return "safety_response"
    memory = bool(row.get("effective_use_memory"))
    ocean = bool(row.get("effective_use_ocean"))
    rag = bool(row.get("effective_use_rag"))
    if rag and memory and ocean:
        return "RAG+Memory+OCEAN"
    if rag and memory:
        return "RAG+Memory"
    if rag and ocean:
        return "RAG+OCEAN"
    if rag:
        return "RAG-only"
    return "none"


def load_existing_rows(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    # Preserve IDs such as 01493427. Numeric inference can strip their leading
    # zeros before a later string ID causes the column to become object dtype.
    frame = pd.read_csv(path, dtype={"question_id": "string"})
    if frame.empty:
        return frame
    if frame.duplicated(["question_id", "config"]).any():
        raise ValueError(f"Duplicate question/config keys found in resumable output {path}")
    return frame


def save_completed_row(path: Path, row: dict[str, Any]) -> None:
    frame = load_existing_rows(path)
    if not frame.empty and ((frame["question_id"].astype(str) == str(row["question_id"])) & (frame["config"] == row["config"])).any():
        return
    combined = pd.concat([frame, pd.DataFrame([row])], ignore_index=True) if not frame.empty else pd.DataFrame([row])
    combined = combined.drop_duplicates(["question_id", "config"], keep="first")
    combined = combined.sort_values(["question_id", "config"]).reset_index(drop=True)
    atomic_csv(path, combined)
    scored = []
    for item in combined.to_dict(orient="records"):
        normalized_gold, normalized_answer, match_type, correct = score_answer(item.get("answer", ""), item.get("gold_answer", ""))
        scored.append({
            **item,
            "normalized_gold": normalized_gold,
            "normalized_answer": normalized_answer,
            "match_type": match_type,
            "is_correct": int(correct),
        })
    scored_frame = pd.DataFrame(scored).sort_values(["question_id", "config"]).reset_index(drop=True)
    scored_path = path.with_name("scored_answers.csv")
    atomic_csv(scored_path, scored_frame)


def is_transient_error(exc: Exception) -> bool:
    code = getattr(exc, "status_code", None)
    if code in (408, 409, 429) or (isinstance(code, int) and code >= 500):
        return True
    name = type(exc).__name__.casefold()
    return any(term in name for term in ("timeout", "connection", "ratelimit", "internalserver", "serviceunavailable"))


def _serialize_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


async def run_one_configuration(
    system: Any,
    case: dict[str, Any],
    history: dict[str, Any],
    emotion: str,
    emotion_latency: float,
    config: str,
    prefix: str,
    output_path: Path,
    is_smoke: bool,
    output_lock: asyncio.Lock,
) -> dict[str, Any] | None:
    case_id = str(case["question_id"])
    user_id = safe_user_id(prefix, config, case_id)
    if config in MEMORY_CONFIGS:
        seed_benchmark_history(system, user_id, history["turns"])
        system._b2_history_by_user[user_id] = history
        if config == "Simple History Retrieval":
            system._b2_simple_retrieval_users.add(user_id)

    trace = RunTrace(case_id, config, user_id, is_smoke)
    trace.emotion = emotion
    trace.emotion_latency_seconds = emotion_latency
    token = CURRENT_TRACE.set(trace)
    start = time.perf_counter()
    answer = ""
    raw_decision: dict[str, Any] | None = None
    effective_decision: dict[str, Any] = {"use_rag": False, "use_memory": False, "use_ocean": False, "reasoning": "baseline"}
    risk_info: dict[str, Any] = {"risk_type": "not_assessed", "risk_level": "not_assessed"}
    try:
        if config == "Baseline":
            messages = [
                {"role": "system", "content": BASELINE_SYSTEM},
                {"role": "user", "content": str(case["question"])},
            ]
            prompt_hash, prompt_estimate = prompt_metadata(messages)
            client = system._b2_baseline_client
            completion = await asyncio.to_thread(
                client.chat.completions.create,
                model="gpt-4o-mini",
                temperature=0,
                messages=messages,
            )
            usage = completion.usage
            trace.record_api_call(
                "answer_generation", getattr(completion, "model", None),
                getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None),
                time.perf_counter() - start, prompt_hash, prompt_estimate,
                getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0,
                usage_reported=usage is not None,
            )
            answer = completion.choices[0].message.content.strip()

        elif config == "Agentic":
            answer, final_decision, safety_result = await system.process_brain_agentic(
                user_input=str(case["question"]),
                user_id=user_id,
                emotion=emotion,
                save_ai_response=False,
                mode="messaging",
            )
            raw_decision = trace.raw_router_decision
            effective_decision = _row_decision(final_decision, "production agentic decision")
            risk_info = dict(safety_result)
            if raw_decision is None:
                trace.router_decision_source = "safety_override_before_router"
            trace.safety_override = (
                raw_decision is None
                or any(bool(raw_decision.get(k, False)) != bool(final_decision.get(k, False)) for k in ("use_memory", "use_ocean", "use_rag"))
            )

        else:
            safety = system.safety.classifier.classify(str(case["question"]), emotion, mode="messaging")
            risk_info = {
                "risk_type": safety.risk_type,
                "risk_level": safety.risk_level,
                "allow_router": safety.allow_router,
                "allow_memory": safety.allow_memory,
                "allow_ocean": safety.allow_ocean,
                "allow_rag": safety.allow_rag,
                "safe_mode": safety.safe_mode,
                "reason": safety.reason,
            }
            if safety.risk_type == "self_harm_or_suicide":
                answer = system.safety.policy.immediate_response(safety.risk_type, str(case["question"]), emotion)
                effective_decision = {"use_rag": False, "use_memory": False, "use_ocean": False, "reasoning": "safety override"}
                trace.router_decision_source = "fixed_safety_override"
                trace.safety_override = True
            else:
                settings = {
                    "RAG": (False, False, True),
                    "RAG+Memory": (True, False, True),
                    "Full pipeline": (True, True, True),
                    "Simple History Retrieval": (True, False, True),
                }[config]
                use_memory, use_ocean, use_rag = settings
                answer = await system.process_brain(
                    user_input=str(case["question"]),
                    user_id=user_id,
                    emotion=emotion,
                    use_memory=use_memory,
                    use_ocean=use_ocean,
                    use_rag=use_rag,
                    save_ai_response=False,
                    safe_mode=safety.safe_mode,
                    risk_type=safety.risk_type,
                    safety_instruction=system.safety.policy.safe_instruction(safety.risk_type),
                    safety_decision=safety,
                )
                effective_decision = {
                    "use_rag": bool(use_rag and safety.allow_rag),
                    "use_memory": bool(use_memory and safety.allow_memory),
                    "use_ocean": bool(use_ocean and safety.allow_ocean),
                    "reasoning": "fixed configuration with production safety constraints",
                }
                trace.safety_override = any(
                    bool(settings_value) != bool(effective_decision[key])
                    for settings_value, key in zip(settings, ("use_memory", "use_ocean", "use_rag"))
                )
                trace.router_decision_source = "fixed_configuration"

        trace.risk_info = risk_info
        trace.effective_decision = effective_decision
        if config == "Agentic" and trace.raw_router_decision is not None:
            raw_decision = trace.raw_router_decision
        elapsed = time.perf_counter() - start
        if config in RAG_CONFIGS and effective_decision.get("use_rag") and not trace.rag_retrieved_ids:
            raise RuntimeError("RAG-enabled case completed without logged grounding-corpus records.")
        if effective_decision.get("use_memory") and history["turns"] and not trace.history_retrieved:
            raise RuntimeError("Memory-enabled case completed without logged retrieved history records.")

        model_calls = trace.api_calls
        answer_calls = [item for item in model_calls if item["call_type"] == "answer_generation"]
        router_calls = [item for item in model_calls if item["call_type"] == "router"]
        embedding_calls = [item for item in model_calls if item["call_type"] == "embedding"]
        selected_history = trace.history_retrieved
        answer_session_ids = {str(x) for x in case.get("answer_session_ids", [])}
        retrieved_session_ids = sorted({x["session_id"] for x in selected_history})
        retrieved_evidence_ids = sorted(answer_session_ids & set(retrieved_session_ids))
        answer_evidence_ids = set(answer_session_ids)
        eligible_evidence_ids = set(history["eligible_evidence_session_ids"])
        all_dialogue_prompt_tokens = sum(int(x["input_tokens"] or 0) for x in answer_calls)
        all_dialogue_output_tokens = sum(int(x["output_tokens"] or 0) for x in answer_calls)
        router_input_tokens = sum(int(x["input_tokens"] or 0) for x in router_calls)
        router_output_tokens = sum(int(x["output_tokens"] or 0) for x in router_calls)
        embedding_input_tokens = sum(int(x["input_tokens"] or 0) for x in embedding_calls)
        all_call_input = sum(int(x["input_tokens"] or 0) for x in model_calls)
        all_call_output = sum(int(x["output_tokens"] or 0) for x in model_calls)
        cached_tokens = sum(int(x.get("cached_input_tokens", 0) or 0) for x in model_calls)
        api_cost = estimate_cost(model_calls)
        actual_model_ids = sorted({str(x["model_id"]) for x in model_calls})
        row = {
            "question_id": case_id,
            "question_type": str(case.get("question_type", "unknown")),
            "is_abstention": case_id.endswith("_abs"),
            "question": str(case["question"]),
            "gold_answer": str(case["answer"]),
            "answer": str(answer or ""),
            "config": config,
            "user_namespace": user_id,
            "emotion": emotion,
            "risk_type": risk_info.get("risk_type", "not_assessed"),
            "risk_level": risk_info.get("risk_level", "not_assessed"),
            "router_decision_source": trace.router_decision_source,
            "raw_router_decision": _serialize_json(raw_decision) if raw_decision is not None else "",
            "effective_decision": _serialize_json(effective_decision),
            "effective_use_rag": bool(effective_decision.get("use_rag", False)),
            "effective_use_memory": bool(effective_decision.get("use_memory", False)),
            "effective_use_ocean": bool(effective_decision.get("use_ocean", False)),
            "safety_override": bool(trace.safety_override),
            "route": "",
            "source_session_count": history["source_session_count"],
            "available_session_count": history["eligible_session_count"],
            "future_sessions_excluded": history["future_sessions_excluded"],
            "available_message_count": history["available_message_count"],
            "available_history_turn_count": history["available_turn_count"],
            "available_answer_evidence_count": len(eligible_evidence_ids),
            "total_answer_evidence_count": len(answer_evidence_ids),
            "retrieved_history_method": trace.history_method,
            "retrieved_history_record_ids": _serialize_json([x["record_id"] for x in selected_history]),
            "retrieved_history_session_ids": _serialize_json(retrieved_session_ids),
            "retrieved_history_record_count": len(selected_history),
            "retrieved_answer_evidence_session_ids": _serialize_json(retrieved_evidence_ids),
            "retrieved_answer_evidence_count": len(retrieved_evidence_ids),
            "retrieved_history_context_tokens": count_tokens(trace.history_context_text),
            "rag_record_ids": _serialize_json(trace.rag_retrieved_ids),
            "rag_record_count": len(trace.rag_retrieved_ids),
            "rag_context_tokens": count_tokens(trace.rag_context_text),
            "context_token_estimate": count_tokens(trace.history_context_text) + count_tokens(trace.rag_context_text),
            "prompt_token_estimate": sum(int(x["prompt_token_estimate"] or 0) for x in model_calls),
            "generation_input_tokens": all_dialogue_prompt_tokens,
            "generation_output_tokens": all_dialogue_output_tokens,
            "router_input_tokens": router_input_tokens,
            "router_output_tokens": router_output_tokens,
            "embedding_input_tokens": embedding_input_tokens,
            "total_api_input_tokens": all_call_input,
            "total_api_output_tokens": all_call_output,
            "cached_input_tokens": cached_tokens,
            "successful_api_call_count": len(model_calls),
            "generation_call_count": len(answer_calls),
            "router_call_count": len(router_calls),
            "embedding_call_count": len(embedding_calls),
            "actual_model_ids": _serialize_json(actual_model_ids),
            "estimated_api_cost_usd": round(api_cost, 10),
            "generation_latency_seconds": round(sum(x["latency_seconds"] for x in answer_calls), 6),
            "router_latency_seconds": round(sum(x["latency_seconds"] for x in router_calls), 6),
            "history_retrieval_latency_seconds": round(trace.history_retrieval_seconds, 6),
            "rag_retrieval_latency_seconds": round(trace.rag_retrieval_seconds, 6),
            "router_history_check_latency_seconds": round(trace.router_history_check_seconds, 6),
            "retrieval_latency_seconds": round(trace.history_retrieval_seconds + trace.rag_retrieval_seconds, 6),
            "perception_latency_seconds": round(emotion_latency, 6),
            "end_to_end_latency_seconds": round(elapsed, 6),
            "prompt_hashes": _serialize_json([x["prompt_hash_sha256"] for x in model_calls]),
            "api_calls_json": _serialize_json(model_calls),
            "rag_retrieval_events_json": _serialize_json(trace.rag_searches),
            "bm25_scores_json": _serialize_json(trace.bm25_scores),
            "recorded_at_utc": utc_now(),
        }
        row["route"] = effective_route_label(row)
        async with output_lock:
            save_completed_row(output_path, row)
        return row
    except Exception as exc:
        # Error messages may include request details; persist only safe metadata.
        append_jsonl(ERRORS_PATH if not is_smoke else SMOKE_DIR / "failed_cases.jsonl", [{
            "question_id": case_id,
            "config": config,
            "error_type": type(exc).__name__,
            "status_code": getattr(exc, "status_code", None),
            "transient": is_transient_error(exc),
            "recorded_at_utc": utc_now(),
        }])
        raise
    finally:
        CURRENT_TRACE.reset(token)


def estimate_cost(calls: list[dict[str, Any]]) -> float:
    total = 0.0
    for call in calls:
        model = str(call.get("model_id", ""))
        input_tokens = int(call.get("input_tokens") or 0)
        output_tokens = int(call.get("output_tokens") or 0)
        cached = min(input_tokens, int(call.get("cached_input_tokens") or 0))
        if "embedding" in call.get("call_type", "") or model.startswith("text-embedding-3-small"):
            total += input_tokens * 0.02 / 1_000_000
        else:
            uncached = input_tokens - cached
            total += uncached * 0.15 / 1_000_000 + cached * 0.075 / 1_000_000
            total += output_tokens * 0.60 / 1_000_000
    return total


def validate_scoring() -> None:
    examples = [
        ("We paid $12.", "$12", 1),
        ("We paid $112.", "$12", 0),
        ("Twenty-one", "twenty one", 1),
        ("", "some answer", 0),
        ("An answer", "", 0),
    ]
    for answer, gold, expected in examples:
        if score_answer(answer, gold)[3] != expected:
            raise ValueError("Answer scoring preflight failed.")


def write_experiment_manifest(dataset_audit: dict[str, Any], corpus_audit: dict[str, Any], stage: str) -> None:
    prompt_files = [
        BACKEND_DIR / "agent" / "prompts.py",
        BACKEND_DIR / "agent" / "dialogue.py",
        BACKEND_DIR / "agent" / "router.py",
        BACKEND_DIR / "agent" / "safety.py",
        BACKEND_DIR / "agent" / "memory.py",
        BACKEND_DIR / "core" / "engine.py",
    ]
    prompt_hashes = {str(path.relative_to(REPO_DIR)).replace("\\", "/"): sha256_file(path) for path in prompt_files}
    manifest = {
        "experiment_id": EXPERIMENT_ID,
        "stage": stage,
        "started_at_utc": utc_now(),
        "implementation": {
            "runner_sha256": sha256_file(Path(__file__).resolve()),
            "analysis_script_sha256": sha256_file(SCRIPT_DIR / "analyze_benchmark_b2_200_revised.py"),
        },
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "package_versions": {
                package: importlib.metadata.version(package)
                for package in ["pandas", "numpy", "chromadb", "openai", "neo4j", "tiktoken", "langchain-openai"]
            },
        },
        "git_head": subprocess.run(
            ["git", "-C", str(REPO_DIR), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip(),
        "dataset": dataset_audit,
        "retrieval_corpus": corpus_audit,
        "configurations": CONFIGS,
        "generation_model_requested": "gpt-4o-mini",
        "generation_temperature": 0,
        "embedding_model_requested": "text-embedding-3-small",
        "knowledge_top_k": 3,
        "history_memory": {
            "neo4j_backing": "production GraphMemory User-[:HAS_TURN]->Turn schema, isolated benchmark namespaces",
            "production_retrieval": "3 most recent turns plus up to 7 older turns selected by exact emotion or keyword substring; GraphMemory deduplicates user inputs",
            "simple_history_retrieval": "Okapi BM25, k=10 user/assistant turn records, k1=1.5, b=0.75, relevance ranked with recency tie-break; same dated history and same Neo4j seed, retrieval only substituted",
            "retrieval_unit": "one user message paired with its next assistant message; unmatched user and assistant turns are preserved as role-specific turn records",
            "history_context_top_k": HISTORY_TOP_K,
            "question_date_cutoff": "sessions later than question_date excluded; eligible sessions sorted by parsed timestamp with source order as tie-break; session timestamps shown in dated context",
            "question_and_gold_inserted_into_memory": False,
            "dataset_has_answer_annotations_inserted": False,
        },
        "answer_scoring": {
            "method": "Unicode NFKC casefold, ASCII and Unicode punctuation-to-space, whitespace collapse; exact normalized match or whole-token contiguous gold phrase containment",
            "empty_gold_or_answer": "incorrect",
            "judge": "no LLM judge",
            "known_limit": "lexical matching misses paraphrases and can mis-score abstention explanations",
            "tokenizer": TOKENIZER_NAME,
        },
        "prompt_source_sha256": prompt_hashes,
        "baseline_prompt": BASELINE_SYSTEM,
        "result_paths": {
            "main": str(RESULTS_DIR.relative_to(REPO_DIR)).replace("\\", "/"),
            "smoke": str(SMOKE_DIR.relative_to(REPO_DIR)).replace("\\", "/"),
        },
        "api_call_plan": {
            "smoke_answer_calls": 5 * len(CONFIGS),
            "full_answer_generation_calls": SAMPLE_SIZE * len(CONFIGS),
            "max_router_calls_full": SAMPLE_SIZE,
            "rag_retrieval_invocations_full": SAMPLE_SIZE * len(RAG_CONFIGS),
            "embedding_api_calls_full_expected_range": [SAMPLE_SIZE * len(RAG_CONFIGS), 2 * SAMPLE_SIZE * len(RAG_CONFIGS)],
            "history_replay_namespaces": SAMPLE_SIZE * len(MEMORY_CONFIGS),
            "smoke_cases": 5,
            "safe_resume_key": ["question_id", "config"],
        },
        "pricing_usd_per_million_tokens": {
            "gpt-4o-mini_input": 0.15,
            "gpt-4o-mini_cached_input": 0.075,
            "gpt-4o-mini_output": 0.60,
            "text-embedding-3-small_input": 0.02,
            "pricing_source_checked_utc": "2026-12-13",
            "basis": "standard API rates; estimated from successful call usage, not an invoice",
        },
        "sensitive_content_policy": "Prompts and conversation text are not written to telemetry logs; generated answers remain local in ignored result outputs.",
    }
    atomic_json(EXPERIMENT_MANIFEST_PATH, manifest)


def initialize_system() -> Any:
    os.chdir(BACKEND_DIR)
    if str(BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(BACKEND_DIR))
    logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)
    load_dotenv(REPO_DIR / "backend" / ".env", override=True)
    from core.engine import AgenticEmpathySystem

    system = AgenticEmpathySystem(knowledge_db_path=str(OPERATIONAL_CORPUS))
    if not system.memory or not system.memory.driver:
        raise RuntimeError("Neo4j GraphMemory is not connected.")
    if system.knowledge.db_path != str(OPERATIONAL_CORPUS):
        raise RuntimeError("KnowledgeAgent did not load the isolated B2 operational corpus.")
    count = system.knowledge.vector_db._collection.count()
    if count != 11774:
        raise RuntimeError(f"B2 operational Chroma collection contains {count}, expected 11774.")
    system._b2_history_by_user = {}
    system._b2_baseline_client = OpenAI(max_retries=2)
    system._b2_simple_retrieval_users = set()
    install_instrumentation(system, system._b2_history_by_user)
    return system


def close_system_safely(system: Any) -> None:
    """Close only available resources; the production close method references a missing voice hook."""
    memory = getattr(system, "memory", None)
    if memory is not None:
        memory.close()
    voice = getattr(system, "voice_io", None)
    stop_audio = getattr(voice, "stop_all_audio", None)
    if callable(stop_audio):
        stop_audio()


def count_own_namespace(system: Any, prefix: str) -> int:
    query = "MATCH (u:User) WHERE u.id STARTS WITH $prefix RETURN count(u) AS n"
    with system.memory.driver.session() as session:
        record = session.run(query, prefix=prefix).single()
    return int(record["n"] if record else 0)


def cleanup_own_namespace(system: Any, prefix: str) -> int:
    query = "MATCH (u:User) WHERE u.id STARTS WITH $prefix DETACH DELETE u"
    with system.memory.driver.session() as session:
        summary = session.run(query, prefix=prefix).consume()
    return int(summary.counters.nodes_deleted)


def sync_jsonl_logs(output_path: Path) -> None:
    log_dir = output_path.parent
    api_path = log_dir / "api_usage_log.jsonl"
    retrieval_path = log_dir / "retrieval_log.jsonl"
    frame = load_existing_rows(output_path)
    api_rows = []
    retrieval_rows = []
    for row in frame.to_dict(orient="records"):
        try:
            calls = json.loads(row.get("api_calls_json") or "[]")
            for call in calls:
                api_rows.append(call)
        except Exception:
            pass
        retrieval_rows.append({
            "question_id": row["question_id"],
            "config": row["config"],
            "retrieved_history_method": row.get("retrieved_history_method"),
            "retrieved_history_record_ids": json.loads(row.get("retrieved_history_record_ids") or "[]"),
            "retrieved_history_session_ids": json.loads(row.get("retrieved_history_session_ids") or "[]"),
            "retrieved_history_count": int(row.get("retrieved_history_record_count", 0) or 0),
            "retrieved_history_context_tokens": int(row.get("retrieved_history_context_tokens", 0) or 0),
            "rag_record_ids": json.loads(row.get("rag_record_ids") or "[]"),
            "rag_record_count": int(row.get("rag_record_count", 0) or 0),
            "rag_context_tokens": int(row.get("rag_context_tokens", 0) or 0),
            "available_history_turn_count": int(row.get("available_history_turn_count", 0) or 0),
            "available_session_count": int(row.get("available_session_count", 0) or 0),
            "retrieval_latency_seconds": float(row.get("retrieval_latency_seconds", 0) or 0),
        })
    atomic_jsonl(api_path, api_rows)
    atomic_jsonl(retrieval_path, retrieval_rows)


async def run_stage(
    system: Any,
    cases: list[dict[str, Any]],
    histories: dict[str, dict[str, Any]],
    prefix: str,
    output_path: Path,
    is_smoke: bool,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lock = asyncio.Lock()
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_CASES)
    emotion_cache: dict[str, tuple[str, float]] = {}
    generated = load_existing_rows(output_path)

    async def run_case(case: dict[str, Any]) -> None:
        async with semaphore:
            case_id = str(case["question_id"])
            if case_id not in emotion_cache:
                start = time.perf_counter()
                detected = await asyncio.to_thread(system.perception.detect_emotion, str(case["question"]))
                emotion_cache[case_id] = (str(detected.get("emotion", "neutral")), time.perf_counter() - start)
            emotion, emotion_latency = emotion_cache[case_id]
            for config in CONFIGS:
                # Serialize all progress-file reads and writes on Windows. A
                # concurrent read can otherwise briefly block os.replace().
                async with lock:
                    previous = load_existing_rows(output_path)
                    already_done = not previous.empty and (
                        (previous["question_id"].astype(str) == case_id)
                        & (previous["config"] == config)
                    ).any()
                if already_done:
                    continue
                last_error: Exception | None = None
                for attempt in range(1, MAX_OUTER_RETRIES + 1):
                    try:
                        row = await run_one_configuration(
                            system, case, histories[case_id], emotion, emotion_latency,
                            config, prefix, output_path, is_smoke, lock,
                        )
                        if row is not None:
                            print(f"[{('SMOKE' if is_smoke else 'FULL')}] {case_id} | {config} | correct pending score | answer calls={row['generation_call_count']}")
                        last_error = None
                        break
                    except Exception as exc:
                        last_error = exc
                        if not is_transient_error(exc) or attempt >= MAX_OUTER_RETRIES:
                            break
                        await asyncio.sleep(min(2 ** (attempt - 1), 8))
                if last_error is not None:
                    raise RuntimeError(f"Benchmark 2 stopped at {case_id}/{config}; safe failure record saved.") from None

    await asyncio.gather(*(run_case(case) for case in cases))
    sync_jsonl_logs(output_path)
    result = load_existing_rows(output_path)
    expected = len(cases) * len(CONFIGS)
    if len(result) != expected or result.duplicated(["question_id", "config"]).any():
        raise RuntimeError(f"Stage output incomplete: {len(result)} unique rows, expected {expected}.")
    expected_ids = {str(case["question_id"]) for case in cases}
    for config in CONFIGS:
        present = set(result[result.config == config].question_id.astype(str))
        if present != expected_ids:
            raise RuntimeError(f"Configuration {config} does not have the exact case ID set.")


def smoke_preflight_checks(smoke_path: Path) -> None:
    frame = load_existing_rows(smoke_path)
    if len(frame) != 5 * len(CONFIGS) or frame.duplicated(["question_id", "config"]).any():
        raise RuntimeError("Smoke output does not contain 30 unique question/config pairs.")
    if set(frame["config"]) != set(CONFIGS):
        raise RuntimeError("Smoke output is missing one or more configurations.")
    memory_rows = frame[frame.config.isin(["RAG+Memory", "Simple History Retrieval"])]
    if not (memory_rows.retrieved_history_record_count.astype(int) > 0).any():
        raise RuntimeError("Smoke did not retrieve any historical records.")
    rag_rows = frame[frame.config.isin(RAG_CONFIGS) & frame.effective_use_rag.astype(bool)]
    if not (rag_rows.rag_record_count.astype(int) > 0).all():
        raise RuntimeError("Smoke RAG retrieval failed to return grounded corpus records.")
    agentic = frame[frame.config == "Agentic"]
    if not (agentic.router_decision_source.isin(["production_guardrail", "production_router_llm", "safety_override_before_router"]).all()):
        raise RuntimeError("Smoke Agentic execution lacks production routing traces.")
    model_ids = set()
    for serialized in frame.actual_model_ids:
        model_ids.update(json.loads(serialized or "[]"))
    if not model_ids or not any("gpt-4o-mini" in model for model in model_ids):
        raise RuntimeError("Smoke did not capture actual GPT-4o-mini model identifiers.")
    if (frame["answer"].isna()).any():
        raise RuntimeError("Smoke contains a missing generation output.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true", help="Recover, audit, sample and copy the corpus; no API calls.")
    parser.add_argument("--smoke", action="store_true", help="Run five cases across all six configurations.")
    parser.add_argument("--run", action="store_true", help="Run/resume the 1,200-answer full experiment.")
    parser.add_argument("--all", action="store_true", help="Prepare, preflight, smoke-check, then run the full experiment.")
    args = parser.parse_args()
    if not (args.prepare or args.smoke or args.run or args.all):
        parser.error("Choose --prepare, --smoke, --run, or --all.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    validate_scoring()
    cases, dataset_audit = select_and_validate_cases()
    corpus_audit = audit_corpus_and_copy()
    histories = {str(case["question_id"]): prepare_history(case) for case in cases}
    write_experiment_manifest(dataset_audit, corpus_audit, "prepared")
    if args.prepare:
        print(f"Prepared and froze {len(cases)} cases; no paid API calls were made.")
        return

    system = initialize_system()
    start_hashes = tree_hashes(SOURCE_CORPUS)
    try:
        print("Neo4j connected; no production data will be accessed outside isolated B2 namespaces.")
        existing_smoke = count_own_namespace(system, SMOKE_PREFIX)
        existing_run = count_own_namespace(system, RUN_PREFIX)
        print(f"Existing isolated benchmark users for smoke/full prefixes: {existing_smoke}/{existing_run}.")

        run_smoke = args.smoke or args.all
        run_full = args.run or args.all
        if run_smoke:
            smoke_cases = cases[:5]
            awaitable = run_stage(
                system, smoke_cases, histories, SMOKE_PREFIX,
                SMOKE_DIR / "generated_answers.csv", True,
            )
            asyncio.run(awaitable)
            smoke_preflight_checks(SMOKE_DIR / "generated_answers.csv")
            print("Smoke checks passed: sample IDs, Neo4j replay, GraphMemory, BM25, RAG, Router, scoring, and usage capture.")

        if run_full:
            # For --all this follows the five-case check without changing prompts, routes, or retrieval parameters.
            asyncio.run(run_stage(system, cases, histories, RUN_PREFIX, GENERATED_PATH, False))
            write_experiment_manifest(dataset_audit, corpus_audit, "full_complete")
            print("Full run completed: 1,200 unique answer records.")
    finally:
        try:
            deleted_smoke = cleanup_own_namespace(system, SMOKE_PREFIX)
            deleted_full = cleanup_own_namespace(system, RUN_PREFIX)
            print(f"Removed isolated B2 user nodes after run: {deleted_smoke + deleted_full}.")
        finally:
            close_system_safely(system)
    end_hashes = tree_hashes(SOURCE_CORPUS)
    if end_hashes != start_hashes:
        raise RuntimeError("Phase 1B source ChromaDB changed during Benchmark 2.")
    if run_full:
        write_experiment_manifest(dataset_audit, corpus_audit, "full_complete")
        from analyze_benchmark_b2_200_revised import analyze
        analyze()


if __name__ == "__main__":
    main()
