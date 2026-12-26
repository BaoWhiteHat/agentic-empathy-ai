"""Paired B2 retrieval and safety-path analysis from checkpointed cases."""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import binomtest

from local_v3_common import RESULTS, rows, sha, write_json
from run_local_v3_b2 import METHODS, CAP, load_cases


def paired(a, b):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(42)
    draws = np.concatenate([d[rng.integers(len(d), size=(250, len(d)))].mean(axis=1) for _ in range(80)])
    wins, losses = int((d > 0).sum()), int((d < 0).sum())
    p = binomtest(wins, wins + losses, .5).pvalue if wins + losses else 1.0
    return {"difference": float(d.mean()), "ci95": np.quantile(draws, [.025, .975]).tolist(),
            "wins": wins, "ties": int((d == 0).sum()), "losses": losses, "mcnemar_exact_p": float(p)}


def main(final=False):
    out = RESULTS / ("local_v3_b2_independent_20261215" if final else "local_v3_b2_additional150_20261215")
    data = rows(out / "cases.jsonl")
    # Validate against IDs in the partition manifest without reopening case payloads.
    import json
    from run_local_v3_b2 import SPLIT
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    expected = set(map(str, split["independent_final_holdout"]["case_ids"] if final else split["development_case_ids"]["additional_150"]))
    if len(data) != 150 or {r["case_id"] for r in data} != expected:
        raise ValueError("B2 analysis requires all 150 paired cases")
    flat = []
    for case in data:
        if set(case["arms"]) != set(METHODS):
            raise ValueError("Incomplete B2 arms")
        for method in METHODS:
            arm = case["arms"][method]
            calls = arm["generation_calls"]
            stages = case["shared_stage_seconds"]
            retrieval = (stages["rag"] if method in {"hybrid_v3", "rrf_mmr", "listwise", "rag", "rag_memory", "rag_ocean", "agentic", "full"} else 0)
            if method in {"hybrid_v3", "rag_memory", "agentic", "full"}:
                retrieval += stages["hybrid"]
            if method in {"rrf_mmr", "listwise"}:
                retrieval += stages["dense_bm25_fusion"] + stages["mmr" if method == "rrf_mmr" else "listwise"]
            if method == "bm25": retrieval += stages["bm25"]
            if method.startswith("graph_v1"): retrieval += stages["graph"]
            rank_calls = case["listwise"]["calls"] if method == "listwise" else []
            generation_in = sum(c["input_tokens"] for c in calls)
            generation_out = sum(c["output_tokens"] for c in calls)
            rank_in = sum(c["input_tokens"] for c in rank_calls)
            rank_out = sum(c["output_tokens"] for c in rank_calls)
            safety_tokens = case["safety_metrics"].get("input_tokens", 0)
            embeddings = case["embedding_tokens"]
            query_tokens = embeddings["rag_query"] if method in {"hybrid_v3", "rrf_mmr", "listwise", "rag", "rag_memory", "rag_ocean", "agentic", "full"} else 0
            index_tokens = (embeddings["stored_user_index"] if method in {"hybrid_v3", "rag_memory", "agentic", "full"}
                            else embeddings["full_turn_index"] if method in {"rrf_mmr", "listwise"} else 0)
            flat.append({"case_id": case["case_id"], "question_type": case["question_type"], "method": method,
                         "lexical_correct": int(arm["lexical_correct"]), "runtime_lexical_correct": int(arm["runtime_lexical_correct"]),
                         "session_recall": arm["evidence_session_recall"], "turn_recall": arm.get("evidence_turn_recall"),
                         "context_tokens": arm["context_tokens"], "generation_input": generation_in,
                         "generation_output": generation_out, "rank_input": rank_in, "rank_output": rank_out,
                         "safety_input": safety_tokens, "embedding_query_tokens": query_tokens, "index_tokens": index_tokens,
                         "total_online_tokens": generation_in + generation_out + rank_in + rank_out + safety_tokens + query_tokens,
                         "total_with_index_tokens": generation_in + generation_out + rank_in + rank_out + safety_tokens + query_tokens + index_tokens,
                         "retrieval_s": retrieval,
                         "generation_s": sum(c["latency_s"] for c in calls), "restricted": int(case["restricted"])})
    with (out / "paired.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0])); writer.writeheader(); writer.writerows(flat)
    grouped = {method: [r for r in flat if r["method"] == method] for method in METHODS}
    metrics = ("lexical_correct", "runtime_lexical_correct", "session_recall", "turn_recall", "context_tokens",
               "generation_input", "generation_output", "rank_input", "rank_output", "safety_input", "embedding_query_tokens",
               "index_tokens", "total_online_tokens", "total_with_index_tokens", "retrieval_s", "generation_s")
    means = {}
    for method, values in grouped.items():
        means[method] = {metric: float(np.mean([r[metric] for r in values if r[metric] is not None]))
                         if any(r[metric] is not None for r in values) else None for metric in metrics}
    comparisons = {}
    for target, others in (("hybrid_v3", [m for m in METHODS if m not in {"hybrid_v3", "rag", "rag_memory", "rag_ocean", "agentic", "full"}]),
                           ("full", ["rag", "rag_memory", "rag_ocean", "agentic", "bm25", "recent_native", "graph_v1_native"])):
        for other in others:
            comparisons[f"{target} minus {other}"] = paired([r["lexical_correct"] for r in grouped[target]],
                                                             [r["lexical_correct"] for r in grouped[other]])
    # Holm correction across the declared comparison family.
    ordered = sorted(comparisons, key=lambda k: comparisons[k]["mcnemar_exact_p"])
    previous = 0.0
    for i, name in enumerate(ordered):
        previous = max(previous, min(1.0, comparisons[name]["mcnemar_exact_p"] * (len(ordered) - i)))
        comparisons[name]["holm_p"] = previous
    strata = {}
    for method, values in grouped.items():
        by_type = defaultdict(list)
        for r in values: by_type[r["question_type"]].append(r["lexical_correct"])
        strata[method] = {k: {"n": len(v), "accuracy": float(np.mean(v))} for k, v in by_type.items()}
    write_json(out / "analysis.json", {"designation": "independent final" if final else "development only", "n": len(data),
               "means": means, "paired_comparisons": comparisons, "by_question_type": strata,
               "restricted_cases": sum(r["restricted"] for r in data),
               "listwise_status": dict(Counter(r["listwise"]["status"] for r in data)),
               "case_sha256": sha(out / "cases.jsonl"), "budget": CAP,
               "uncertainty": "20,000 paired case bootstrap draws, unadjusted intervals; exact McNemar with Holm p correction",
               "limitations": "Offline retrieval accuracy and safety-gated runtime accuracy are separate. Retrieval timing is a shared-stage estimate. Indexing tokens are shown separately and included in total_with_index_tokens; online totals assume pre-indexed history."})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--final", action="store_true")
    main(parser.parse_args().final)
