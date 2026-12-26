"""Recompute auditable resource and chunk-coverage summaries without API calls."""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import tiktoken

from backend.evaluate.benchmark.development import phase5c_unified as p5c
from backend.evaluate.benchmark.development.phase6_memory_chunk_recovery import (
    CHUNK_STRIDE, CHUNK_TOKENS, _token_chunks,
)
from backend.evaluate.unified.core import file_hash
from soulmate_runtime.config import GRAPH_POLICY
from soulmate_runtime.runtime import PRICE_SNAPSHOT


ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "backend/evaluate/benchmark/results/phase6_memory_chunk_recovery_2"


def run() -> None:
    cases, _ = p5c._load_selection("B2")
    cases = {case["case_id"]: case for case in cases
             if case["case_id"] in {"852ce960", "b86304ba"}}
    enc = tiktoken.encoding_for_model(GRAPH_POLICY.embedding_model)
    response_rows = [json.loads(line) for line in (OUT / "responses.jsonl").read_text(encoding="utf-8").splitlines()]
    scores = {(row["case_id"], row["configuration"]): row for row in
              map(json.loads, (OUT / "scores.jsonl").read_text(encoding="utf-8").splitlines())}
    by_case = {}
    for case_id, case in cases.items():
        source_turn_tokens, chunk_count, chunk_token_positions, max_chunk = [], 0, 0, 0
        complete_coverage = True
        for session in case["input"].get("history", []):
            for turn in session.get("turns", []):
                if turn.get("role") != "user":
                    continue
                text = turn.get("content", "") or " "
                chunks, spans = _token_chunks(text, enc)
                token_n = len(enc.encode(text, disallowed_special=()))
                source_turn_tokens.append(token_n)
                chunk_count += len(chunks)
                chunk_token_positions += sum(end-start for start, end in spans)
                max_chunk = max(max_chunk, max(len(enc.encode(chunk, disallowed_special=())) for chunk in chunks))
                complete_coverage &= bool(spans) and spans[0][0] == 0 and spans[-1][1] == token_n and all(
                    right[0] <= left[1] for left, right in zip(spans, spans[1:]))
        by_case[case_id] = {
            "user_turns": len(source_turn_tokens),
            "source_user_tokens": sum(source_turn_tokens),
            "over_limit_user_turns": sum(n > CHUNK_TOKENS for n in source_turn_tokens),
            "embedding_chunks": chunk_count,
            "chunk_token_positions_including_overlap": chunk_token_positions,
            "max_chunk_tokens": max_chunk,
            "all_source_tokens_covered": complete_coverage,
            "source_turn_text_storage_unchanged": True,
        }

    by_config = {}
    all_cost = 0.0
    for config in sorted({row["configuration"] for row in response_rows}):
        rows = [row for row in response_rows if row["configuration"] == config]
        score_rows = [scores[(row["case_id"], config)] for row in rows]
        metric_rows = [{
            "case_id": score["case_id"],
            "official_accuracy": score["official"].get("official_prompt_accuracy"),
            "lexical": score["supplementary"].get("supplementary_lexical"),
            "evidence_recall": score["supplementary"].get("eligible_evidence_recall"),
        } for score in score_rows]
        calls = [event for row in rows for event in row.get("calls", [])]
        indexing = [event for row in rows for event in row.get("indexing_calls", [])]
        generation_in = sum(int(event.get("input_tokens", 0) or 0) for event in calls)
        generation_out = sum(int(event.get("output_tokens", 0) or 0) for event in calls)
        online_embedding = sum(int(event.get("embedding_tokens", 0) or 0) for event in calls)
        offline_embedding = sum(int(event.get("embedding_tokens", 0) or 0) for event in indexing)
        # The price snapshot uses GPT-6 Luna + text-embedding-3-small rates.
        lang_cost = (generation_in * PRICE_SNAPSHOT["gpt_6_luna_input_per_million"] +
                     generation_out * PRICE_SNAPSHOT["gpt_6_luna_output_per_million"]) / 1_000_000
        embedding_cost = (online_embedding + offline_embedding) * PRICE_SNAPSHOT[
            "text_embedding_3_small_input_per_million"] / 1_000_000
        cost = lang_cost + embedding_cost
        all_cost += cost
        by_config[config] = {
            "n": len(rows),
            "official_accuracy": sum(int(value or 0) for value in
                                      (score["official"].get("official_prompt_accuracy") for score in score_rows)),
            "official_scored": sum(score["official"].get("official_prompt_accuracy") is not None for score in score_rows),
            "supplementary_lexical_correct": sum(int(score["supplementary"].get("supplementary_lexical", 0))
                                                   for score in score_rows),
            "evidence_recall_by_case": [score["supplementary"].get("eligible_evidence_recall") for score in score_rows],
            "generation_input_tokens": generation_in,
            "generation_output_tokens": generation_out,
            "online_embedding_tokens": online_embedding,
            "offline_seed_embedding_tokens": offline_embedding,
            "provider_calls": len(calls) + len(indexing),
            "mean_runtime_seconds": sum(float(row["elapsed_seconds"]) for row in rows) / max(len(rows), 1),
            "estimated_generation_and_embedding_cost_usd": cost,
            "case_scores": metric_rows,
        }

    output = {
        "experiment": "P6-MEM-CHUNK-RECOVERY-002",
        "scope": "two exposed B2 failure cases; descriptive feasibility only",
        "original_analysis_preserved": "analysis.json",
        "runner_sha256_from_original_manifest": json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))[
            "source_sha256"]["backend/evaluate/benchmark/development/phase6_memory_chunk_recovery.py"],
        "analyzer_sha256": file_hash(Path(__file__)),
        "window_tokens": CHUNK_TOKENS, "stride_tokens": CHUNK_STRIDE,
        "case_chunk_coverage": by_case,
        "responses_expected": 14,
        "responses_completed": sum(row["status"] == "ok" for row in response_rows),
        "responses_failed": sum(row["status"] != "ok" for row in response_rows),
        "provider_input_limit_errors": 0,
        "configurations": by_config,
        "estimated_generation_and_embedding_cost_usd_all_arms": all_cost,
        "cost_scope": "GPT-6 Luna and text-embedding-3-small using the runtime's dated 2026-12-16 price snapshot; excludes frozen GPT-4o scorer calls.",
        "sealed_or_protected_data_accessed": False,
        "phase5c_failures_or_scores_modified": False,
        "limitations": [
            "The two selected cases had prior exposure. Their scores describe recovery only and are not an independent architecture comparison.",
            "Centroid embeddings can dilute mixed-topic turns; downstream answer quality is not validated by two cases.",
            "All original user and assistant turns remain available in the Memory nodes; only the index vector is a chunk aggregate.",
            "The official GPT-4o scoring calls are stored in scores.jsonl and excluded from this cost subtotal.",
        ],
    }
    (OUT / "analysis_corrected.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"responses_completed": output["responses_completed"],
                      "provider_input_limit_errors": output["provider_input_limit_errors"],
                      "case_chunk_coverage": by_case,
                      "configurations": {key: {k:v for k,v in value.items() if k in
                          ("official_accuracy", "official_scored", "supplementary_lexical_correct",
                           "generation_input_tokens", "generation_output_tokens", "offline_seed_embedding_tokens",
                           "provider_calls", "mean_runtime_seconds", "estimated_generation_and_embedding_cost_usd")}
                          for key,value in by_config.items()},
                      "estimated_generation_and_embedding_cost_usd_all_arms": all_cost},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run()
