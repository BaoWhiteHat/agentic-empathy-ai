"""Extend matched retrieval controls to all 200 established B2 development cases.

The first 40 completed comparisons are reused unchanged. This runner generates
only cases 41-200, and never opens the separately frozen 150-case partition.
"""
from __future__ import annotations

import json
import hashlib
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import tiktoken

DEV = Path(__file__).resolve().parent
sys.path.insert(0, str(DEV))
import dev_v3_memory_control_comparison as controls  # noqa: E402
from agent.context_v3 import select_hybrid_memory  # noqa: E402

ROOT = DEV.parent / "results"
PHASE5 = ROOT / "phase5_refinement"
OUT = PHASE5 / "v3_memory_controls_b2_200_full_development.json"
FIRST24 = PHASE5 / "v3_memory_control_comparison_development.json"
NEXT16 = PHASE5 / "v3_memory_control_validation_cases_25_40.json"
SPLIT = ROOT / "independent_final/b2_longmemeval_s_split_manifest.json"
RANKER = "gpt-6-luna"
METHODS = [
    "recent_history_native", "recent_history_budget_matched",
    "graphmemory_v1_native", "graphmemory_v1_budget_matched",
    "current_hybrid_v3_exact", "bm25", "hybrid_rrf_mmr_session", "hybrid_llm_listwise",
]
MAX_TURNS = 10
TOKEN_BUDGET = 1500
EMBED_ENCODING = tiktoken.encoding_for_model("text-embedding-3-small")
EMBED_INPUT_LIMIT = 8192
EMBED_CHUNK_OVERLAP = 256
MANIFEST_PATH = ROOT / "b2_200_revised/evaluation_sample_manifest.json"
MANIFEST_SHA256 = hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest()


def bm25_order(question: str, turns: list[dict], docs: list[str]) -> tuple[list[int], float]:
    started = time.perf_counter()
    query = re.findall(r"\w+", question.casefold())
    parsed = [re.findall(r"\w+", document.casefold()) for document in docs]
    n = len(parsed)
    avg = sum(map(len, parsed)) / max(n, 1)
    df = Counter(term for doc in parsed for term in set(doc))
    scores = []
    for doc in parsed:
        tf = Counter(doc)
        score = 0.0
        for term in query:
            freq = tf[term]
            if freq:
                idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
                score += idf * (freq * 2.5) / (freq + 1.5 * (0.25 + 0.75 * len(doc) / avg if avg else 0.25))
        scores.append(score)
    order = sorted(range(n), key=lambda i: (-scores[i], -float(turns[i]["timestamp"]), i))
    return order, time.perf_counter() - started


def rrf(lists: list[list[int]], turns: list[dict]) -> tuple[list[int], dict[int, float]]:
    scores: Counter[int] = Counter()
    for ranked in lists:
        for rank, index in enumerate(ranked, 1):
            scores[index] += 1 / (60 + rank)
    order = sorted(scores, key=lambda i: (-scores[i], -float(turns[i]["timestamp"]), i))
    return order, dict(scores)


def embed_turn_documents(question: str, docs: list[str]):
    """Embed full turn text, splitting only overlength items and max-pooling per turn."""
    inputs = [question]
    owners: list[int | None] = [None]
    per_turn_chunks = [0] * len(docs)
    for index, document in enumerate(docs):
        tokens = EMBED_ENCODING.encode(document, disallowed_special=())
        if len(tokens) <= EMBED_INPUT_LIMIT:
            chunks = [document]
        else:
            chunks = []
            start = 0
            while start < len(tokens):
                stop = min(start + EMBED_INPUT_LIMIT, len(tokens))
                chunks.append(EMBED_ENCODING.decode(tokens[start:stop]))
                if stop == len(tokens):
                    break
                start = stop - EMBED_CHUNK_OVERLAP
        per_turn_chunks[index] = len(chunks)
        inputs.extend(chunks)
        owners.extend([index] * len(chunks))

    if len(EMBED_ENCODING.encode(question, disallowed_special=())) > EMBED_INPUT_LIMIT:
        raise ValueError("Query exceeds the embedding model's per-input token limit")
    response = controls.CLIENT.embeddings.create(model="text-embedding-3-small", input=inputs)
    vectors = np.asarray([item.embedding for item in response.data], dtype=np.float32)
    query_vector = vectors[0]
    q_norm = max(float(np.linalg.norm(query_vector)), 1e-12)
    scores = np.full(len(docs), -1.0, dtype=np.float32)
    for owner, vector in zip(owners[1:], vectors[1:]):
        norm = max(float(np.linalg.norm(vector)), 1e-12)
        similarity = float(np.dot(vector, query_vector) / (norm * q_norm))
        scores[owner] = max(scores[owner], similarity)
    return response, scores, per_turn_chunks


def pack_ranked(order: list[int], turns: list[dict], turn_by_id: dict[str, dict]) -> list[str]:
    selected: list[int] = []
    for index in order:
        if len(selected) >= MAX_TURNS:
            break
        candidate = [*selected, index]
        ids = [str(turns[i]["record_id"]) for i in candidate]
        if len(controls.ENC.encode(controls.render_context(ids, turn_by_id), disallowed_special=())) <= TOKEN_BUDGET:
            selected.append(index)
    return [str(turns[i]["record_id"]) for i in selected]


def mmr_order(order: list[int], fused: dict[int, float], turns: list[dict], docs: list[str]) -> list[int]:
    termsets = [set(re.findall(r"\w+", doc.casefold())) for doc in docs]
    remaining = set(order[:50])
    chosen: list[int] = []
    session_counts: Counter[str] = Counter()
    peak = max((fused.get(i, 0) for i in remaining), default=1) or 1
    while remaining and len(chosen) < MAX_TURNS:
        index = max(remaining, key=lambda i: (
            0.8 * fused.get(i, 0) / peak
            - 0.2 * max([len(termsets[i] & termsets[j]) / max(1, len(termsets[i] | termsets[j])) for j in chosen] or [0])
            - (0.12 if session_counts[str(turns[i]["session_id"])] else 0)
            + min(float(turns[i]["timestamp"]), 1e12) * 1e-15
        ))
        remaining.remove(index)
        candidate = [*chosen, index]
        ids = [str(turns[i]["record_id"]) for i in candidate]
        turn_by_id = {str(turn["record_id"]): turn for turn in turns}
        if len(controls.ENC.encode(controls.render_context(ids, turn_by_id), disallowed_special=())) > TOKEN_BUDGET:
            continue
        chosen.append(index)
        session_counts[str(turns[index]["session_id"])] += 1
    return chosen


def listwise_order(question: str, question_date: str, turns: list[dict], docs: list[str], candidates: list[int]) -> tuple[list[int], dict]:
    shortlist = candidates[:20]
    started = time.perf_counter()
    response = controls.CLIENT.chat.completions.create(
        model=RANKER,
        reasoning_effort="low",
        max_completion_tokens=350,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": (
                "Rank candidate conversational memory passages for answering the user's question. Return an ordered list of candidate IDs from most to least useful. "
                "Favor direct factual evidence, evidence needed across sessions, and the correct time/version. Do not answer or invent facts. "
                "Return JSON only as {\"ranked_ids\":[...]}."
            )},
            {"role": "user", "content": json.dumps({
                "question": question,
                "question_date": question_date,
                "candidate_memories": [
                    {"id": str(i), "date": turns[i]["session_date"], "text": docs[i]} for i in shortlist
                ],
            }, ensure_ascii=False)},
        ],
    )
    try:
        payload = json.loads(response.choices[0].message.content or "")
    except (TypeError, json.JSONDecodeError):
        payload = {}
    raw = payload.get("ranked_ids", []) if isinstance(payload, dict) else []
    allowed = {str(i) for i in shortlist}
    ranked: list[int] = []
    for value in raw if isinstance(raw, list) else []:
        value = str(value)
        if value in allowed and int(value) not in ranked:
            ranked.append(int(value))
    ranked.extend(i for i in shortlist if i not in ranked)
    ranked.extend(candidates[20:])
    return ranked, {
        "input_tokens": response.usage.prompt_tokens,
        "output_tokens": response.usage.completion_tokens,
        "latency_s": round(time.perf_counter() - started, 5),
        "model": response.model,
        "shortlist_candidate_count": len(shortlist),
        "valid_order_count": len(raw) if isinstance(raw, list) else 0,
    }


def score_and_measure(method_ids: dict[str, list[str]], turns: list[dict], evidence: set[str]) -> dict:
    turn_by_id = {str(turn["record_id"]): turn for turn in turns}
    retrieval = {}
    for method, ids in method_ids.items():
        sessions = [str(turn_by_id[record_id]["session_id"]) for record_id in ids]
        hits = set(sessions) & evidence
        context = controls.render_context(ids, turn_by_id)
        retrieval[method] = {
            "selected_turn_ids": ids,
            "selected_session_ids": sessions,
            "selected_turn_count": len(ids),
            "selected_context_tokens_o200k": len(controls.ENC.encode(context, disallowed_special=())),
            "evidence_session_hits": len(hits),
            "available_evidence_sessions": len(evidence),
            "evidence_session_recall": len(hits) / max(1, len(evidence)),
            "max_turns_from_one_session": max(Counter(sessions).values(), default=0),
        }
    return retrieval


def run_case(entry: dict) -> dict:
    case_id = str(entry["question_id"])
    case = controls.BY_ID[case_id]
    history = controls.prepare_history(case)
    turns = history["turns"]
    question = str(case["question"])
    turn_by_id = {str(turn["record_id"]): turn for turn in turns}
    docs = [controls.create_turn_document(turn) for turn in turns]

    recent_ids = [str(value) for value in controls.RECENT_IDS[case_id]]
    graph_ids = [str(value) for value in controls.GRAPH_IDS[case_id]]
    for name, ids in (("Recent History", recent_ids), ("GraphMemory v1", graph_ids)):
        if len(ids) > MAX_TURNS or set(ids) - set(turn_by_id):
            raise ValueError(f"Invalid frozen {name} selection for {case_id}")
    recent_budget_ids = controls.pack_recent_budget(recent_ids, turn_by_id)
    graph_budget_ids = controls.pack_graphmemory_budget(graph_ids, turns, turn_by_id)

    bm_order, bm_s = bm25_order(question, turns, docs)
    embed_started = time.perf_counter()
    embedding, cosine, per_turn_chunks = embed_turn_documents(question, docs)
    embedding_elapsed = time.perf_counter() - embed_started
    dense_order = sorted(range(len(turns)), key=lambda i: (-float(cosine[i]), -float(turns[i]["timestamp"]), i))
    fused_order, fused_scores = rrf([bm_order, dense_order], turns)
    records_current_order = [
        {"input": turn["user_input"], "response": turn["assistant_response"], "time": turn["timestamp"], "record_id": turn["record_id"]}
        for turn in sorted(turns, key=lambda value: -float(value["timestamp"]))
    ]
    cosine_by_id = {str(turn["record_id"]): float(cosine[index]) for index, turn in enumerate(turns)}
    current_semantic = sorted(
        [{**record, "similarity": cosine_by_id[str(record["record_id"])]} for record in records_current_order],
        key=lambda record: (-record["similarity"], -float(record["time"])),
    )[:80]
    current_started = time.perf_counter()
    current_v3 = select_hybrid_memory(question, records_current_order, current_semantic, limit=MAX_TURNS, token_budget=TOKEN_BUDGET)
    current_ids = [str(row["record_id"]) for row in current_v3]
    current_v3_ids = []
    for record_id in current_ids:
        candidate = [*current_v3_ids, record_id]
        if len(controls.ENC.encode(controls.render_context(candidate, turn_by_id), disallowed_special=())) <= TOKEN_BUDGET:
            current_v3_ids.append(record_id)
    current_s = time.perf_counter() - current_started

    mmr_started = time.perf_counter()
    mmr_ids = mmr_order(fused_order, fused_scores, turns, docs)
    mmr_s = time.perf_counter() - mmr_started
    list_order, ranker_usage = listwise_order(question, history["question_date"], turns, docs, fused_order)

    selections = {
        "recent_history_native": recent_ids,
        "recent_history_budget_matched": recent_budget_ids,
        "graphmemory_v1_native": graph_ids,
        "graphmemory_v1_budget_matched": graph_budget_ids,
        "current_hybrid_v3_exact": current_v3_ids,
        "bm25": pack_ranked(bm_order[:50], turns, turn_by_id),
        "hybrid_rrf_mmr_session": [str(turns[i]["record_id"]) for i in mmr_ids],
        "hybrid_llm_listwise": pack_ranked(list_order[:50], turns, turn_by_id),
    }
    retrieval = score_and_measure(selections, turns, set(history["eligible_evidence_session_ids"]))
    for method, duration in (("bm25", bm_s), ("current_hybrid_v3_exact", embedding_elapsed + current_s), ("hybrid_rrf_mmr_session", embedding_elapsed + mmr_s)):
        retrieval[method]["selection_s"] = round(float(duration), 6)
    retrieval["hybrid_llm_listwise"]["selection_s"] = round(embedding_elapsed + ranker_usage["latency_s"], 6)
    retrieval["hybrid_llm_listwise"]["ranker_usage"] = ranker_usage

    answers = {method: controls.run_generation(question, controls.render_context(ids, turn_by_id))
               for method, ids in selections.items()}
    exact = {method: bool(controls.score_answer(answer["text"], case["answer"])[3] == 1)
             for method, answer in answers.items()}
    blind_methods = list(answers)
    random.Random(question + "|control-judge").shuffle(blind_methods)
    labels = {chr(65 + index): method for index, method in enumerate(blind_methods)}
    judge_payload = {"question": question, "candidates": {
        label: {"retrieved_history": controls.render_context(selections[method], turn_by_id), "answer": answers[method]["text"]}
        for label, method in labels.items()
    }}
    judge_started = time.perf_counter()
    judged = controls.CLIENT.chat.completions.create(
        model=controls.JUDGE,
        reasoning_effort="low",
        max_completion_tokens=1600,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": (
                "Blindly compare eight answers to this conversational-memory question. Use each answer's retrieved history as its only evidence. "
                "Score factual grounding, completeness, appropriate uncertainty, relevance, and natural/supportive tone from 1-5. "
                "Prefer correct, concise, evidence-grounded answers and penalize unsupported claims. Return compact JSON only with ratings mapping A-H "
                "to five integers and winner as A-H or 'tie'. Do not infer retrieval method."
            )},
            {"role": "user", "content": json.dumps(judge_payload, ensure_ascii=False)},
        ],
    )
    try:
        judge_result = json.loads(judged.choices[0].message.content or "")
    except (TypeError, json.JSONDecodeError):
        judge_result = {"invalid_json": judged.choices[0].message.content or ""}

    return {
        "case_id": case_id,
        "question_type": case.get("question_type"),
        "question": question,
        "gold_answer_for_posthoc_metrics_only": case["answer"],
        "available_turn_count": len(turns),
        "available_evidence_session_count": len(history["eligible_evidence_session_ids"]),
        "retrieval": retrieval,
        "answers": answers,
        "exact_answer_correctness": exact,
        "judge": {"blinding": labels, "judgment": judge_result},
        "judge_usage": {
            "input_tokens": judged.usage.prompt_tokens,
            "output_tokens": judged.usage.completion_tokens,
            "latency_s": round(time.perf_counter() - judge_started, 5),
            "model": judged.model,
        },
        "embedding_usage": {
            "model": embedding.model,
            "input_tokens": embedding.usage.prompt_tokens,
            "latency_s": round(embedding_elapsed, 5),
            "indexed_turn_documents": len(docs),
            "embedded_chunks": int(sum(per_turn_chunks)),
            "chunked_turn_count": int(sum(count > 1 for count in per_turn_chunks)),
            "maximum_chunks_for_one_turn": max(per_turn_chunks, default=0),
            "aggregation": "maximum cosine over that turn's original text or overlapping chunks",
        },
        "ranker_usage": ranker_usage,
        "selection_latency_s": {"bm25": round(bm_s, 6), "current_hybrid_v3": round(current_s, 6), "rrf_mmr": round(mmr_s, 6)},
    }


def main() -> None:
    data = controls.MANIFEST
    split = json.loads(SPLIT.read_text(encoding="utf8"))
    reserved = set(split["independent_final_holdout"]["case_ids"])
    development = data["cases"]
    ids = {str(row["question_id"]) for row in development}
    if len(development) != 200 or ids & reserved:
        raise SystemExit("B2 development set is invalid or overlaps the sealed final partition")
    expected_first40 = {str(row["question_id"]) for row in development[:40]}
    reused = []
    for path in (FIRST24, NEXT16):
        reused.extend(json.loads(path.read_text(encoding="utf8"))["results"])
    if {row["case_id"] for row in reused} != expected_first40:
        raise SystemExit("The reusable 40-case artifact set does not match manifest entries 1-40")

    results = list(reused)
    if OUT.exists():
        saved = json.loads(OUT.read_text(encoding="utf8"))
        if saved.get("protocol", {}).get("development_manifest_sha256") != MANIFEST_SHA256:
            raise SystemExit("Existing output protocol hash mismatch")
        current = {row["case_id"]: row for row in saved["results"]}
        if set(current) & reserved:
            raise SystemExit("Existing development output includes reserved final IDs")
        # Keep the immutable reused first 40 from their original sources.
        results.extend(current[case_id] for case_id in current if case_id not in expected_first40)
    completed = {row["case_id"] for row in results}
    if completed & reserved:
        raise SystemExit("Refusing to process final partition IDs")

    def checkpoint() -> None:
        ordered = sorted(results, key=lambda row: next(i for i, item in enumerate(development) if str(item["question_id"]) == row["case_id"]))
        OUT.write_text(json.dumps({
            "description": "Matched Recent History, original GraphMemory v1, current Hybrid v3, BM25, RRF/MMR and GPT-6 listwise experiment on the established 200-case B2 development sample. Existing compatible 40-case outputs are reused; the remaining 160 cases are generated under the same answer/judge prompt, model, lexical scorer and 1,500-token budget where applicable. Native historical controls are retained alongside 1,500-token matched variants.",
            "protocol": {
                "development_manifest_sha256": MANIFEST_SHA256,
                "development_case_count": 200,
                "final_holdout_accessed": False,
                "generator": controls.GENERATOR,
                "ranker": RANKER,
                "judge": controls.JUDGE,
                "context_tokenizer": controls.ENC.name,
                "budget_matched_context_tokens": TOKEN_BUDGET,
                "native_controls": "Frozen recent-history last ten and original GraphMemory v1 three recent plus original matched older-turn selections, max ten turns, no token cap.",
                "budget_matched_controls": "Policy-preserving complete-turn selection capped at exactly 1,500 o200k tokens.",
                "dense_turn_representation": "Embed original full user-plus-assistant turn text; inputs up to 8,192 embedding tokens remain unchanged; longer turns are split with 256-token overlap and max-pooled to a parent-turn cosine score.",
                "production_rag_policy": "Orthogonal to this B2 memory isolation; safety-cleared production RAG remains default-active with example injection relevance-gated.",
            },
            "results": ordered,
        }, indent=2, ensure_ascii=False), encoding="utf8")

    checkpoint()
    for entry in development[40:]:
        case_id = str(entry["question_id"])
        if case_id in completed:
            continue
        result = run_case(entry)
        results.append(result)
        completed.add(case_id)
        checkpoint()
        print(case_id, {name: result["exact_answer_correctness"][name] for name in METHODS}, flush=True)
    print("saved", len(results), "matched development cases to", OUT)


if __name__ == "__main__":
    main()
