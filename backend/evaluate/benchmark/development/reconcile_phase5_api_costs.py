"""Reconcile saved Phase 5 development API usage without overwriting history."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("backend/evaluate/benchmark/results/phase5_refinement")
BASE = ROOT / "phase5_api_cost_estimate.json"
OUT = ROOT / "phase5_api_cost_estimate_reconciled.json"
ADDED_ARTIFACTS = [
    "v3_advanced_retrieval_development.json",
    "v3_retrieval_validation_development.json",
    "v3_retrieval_validation_tertiary_development.json",
    "v3_reader_capability_development.json",
    "v3_reader_capability_validation.json",
    "v3_rerank_session_memory_development.json",
    "v3_rerank_judge_recovery.json",
    "v3_memory_control_comparison_development.json",
    "v3_memory_control_comparison_failed_attempt_20261214.json",
    "v3_query_complexity_gate_validation_development.json",
    "v3_query_complexity_gate_followup_development.json",
    "v3_memory_controls_b2_200_full_development.json (fresh 160-case rows only; 40 reused-case calls already appear in earlier artifacts)",
    "v3_memory_graph_ppr_answers_b2_200_development.json (new Graph PPR generation and blind-judge calls only; baseline answers reused)",
    "v3_safety_positive_screen_followup_240_recovery_20261215/results.json",
    "v3_safety_positive_screen_followup_240_failed_attempt_20261215/results.json",
    "v3_memory_nine_arm_blind_judge_b2_200_recovery_20261215/results.json",
    "v3_memory_nine_arm_blind_judge_b2_200_failed_attempt_20261215/results.json",
]


def read_increment() -> dict:
    sums: dict[str, dict[str, int]] = {}

    def walk(node: object) -> None:
        if isinstance(node, dict):
            model = node.get("model")
            if not isinstance(model, str) and node.get("incremental_usage") is True:
                model = node.get("model_requested")
            if not isinstance(model, str):
                model = node.get("judge_model_requested")
            if isinstance(model, str) and ("input_tokens" in node or "output_tokens" in node):
                if "gpt-4o-mini" in model:
                    key = "gpt-4o-mini"
                elif "gpt-6-luna" in model:
                    key = "gpt-6-luna"
                else:
                    key = model
                row = sums.setdefault(key, {"input_tokens": 0, "output_tokens": 0, "calls": 0})
                row["input_tokens"] += int(node.get("input_tokens") or 0)
                row["output_tokens"] += int(node.get("output_tokens") or 0)
                row["calls"] += 1

            embedding_model = node.get("embedding_model")
            if isinstance(embedding_model, str) and (
                "embedding_tokens" in node or "embedding_tokens_recorded" in node
            ):
                row = sums.setdefault(
                    "text-embedding-3-small", {"input_tokens": 0, "output_tokens": 0, "calls": 0}
                )
                row["input_tokens"] += int(
                    node.get("embedding_tokens", node.get("embedding_tokens_recorded", 0)) or 0
                )
                row["calls"] += 1
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    memory_marker = "v3_memory_controls_b2_200_full_development.json (fresh 160-case rows only; 40 reused-case calls already appear in earlier artifacts)"
    graph_marker = "v3_memory_graph_ppr_answers_b2_200_development.json (new Graph PPR generation and blind-judge calls only; baseline answers reused)"
    for artifact in ADDED_ARTIFACTS:
        if artifact in {memory_marker, graph_marker}:
            continue
        data = json.loads((ROOT / artifact).read_text(encoding="utf-8"))
        walk(data)

    # Count only the fresh 160-case extension. The other 40 answer sets and
    # their original judge usage are already represented by the compatible
    # 24-case, retrieval-validation, and tertiary-validation artifacts above.
    memory = json.loads((ROOT / "v3_memory_controls_b2_200_full_development.json").read_text(encoding="utf-8"))
    fresh_rows = [row for row in memory.get("results", []) if row.get("embedding_usage")]

    def add_usage(model: str, input_tokens: int, output_tokens: int, calls: int = 1) -> None:
        if "gpt-4o-mini" in model:
            key = "gpt-4o-mini"
        elif "gpt-6-luna" in model:
            key = "gpt-6-luna"
        else:
            key = model
        row = sums.setdefault(key, {"input_tokens": 0, "output_tokens": 0, "calls": 0})
        row["input_tokens"] += input_tokens
        row["output_tokens"] += output_tokens
        row["calls"] += calls

    for case in fresh_rows:
        for answer in case.get("answers", {}).values():
            add_usage(str(answer.get("model") or "gpt-4o-mini-2024-07-18"), int(answer.get("input_tokens") or 0), int(answer.get("output_tokens") or 0))
        for usage_key in ("judge_usage", "ranker_usage"):
            usage = case.get(usage_key) or {}
            if usage:
                add_usage(str(usage.get("model") or "gpt-6-luna"), int(usage.get("input_tokens") or 0), int(usage.get("output_tokens") or 0))
        embedding = case.get("embedding_usage") or {}
        if embedding:
            row = sums.setdefault("text-embedding-3-small", {"input_tokens": 0, "output_tokens": 0, "calls": 0})
            row["input_tokens"] += int(embedding.get("input_tokens") or 0)
            row["calls"] += 1

    # The graph follow-up generates only its new Graph-PPR answer and the new
    # four-arm blind judgment; comparison-arm answers are reused from B2.
    graph = json.loads((ROOT / "v3_memory_graph_ppr_answers_b2_200_development.json").read_text(encoding="utf-8"))
    for case in graph.get("results", []):
        answer = case.get("answer") or {}
        if answer:
            add_usage(str(answer.get("model") or "gpt-4o-mini-2024-07-18"), int(answer.get("input_tokens") or 0), int(answer.get("output_tokens") or 0))
        judge_usage = (case.get("judge") or {}).get("usage") or {}
        if judge_usage:
            add_usage(str(judge_usage.get("model") or "gpt-6-luna"), int(judge_usage.get("input_tokens") or 0), int(judge_usage.get("output_tokens") or 0))
    return sums


def main() -> None:
    previous = json.loads(BASE.read_text(encoding="utf-8"))
    increment = read_increment()
    rates = dict(previous["standard_public_rates_per_million_tokens_usd"])
    rates["gpt-6.3-astra-healthcare"] = {
        "input": 8.0,
        "output": 40.0,
        "source": "https://developers.openai.com/api/docs/pricing",
    }
    merged = {}
    models = ("gpt-4o-mini", "gpt-6-luna", "text-embedding-3-small", "gpt-6.3-astra-healthcare")
    for model in models:
        old = previous["token_usage"].get(model, {})
        add = increment.get(model, {"input_tokens": 0, "output_tokens": 0, "calls": 0})
        rec_in = int(old.get("recorded_input", 0)) + add["input_tokens"]
        rec_out = int(old.get("recorded_output", 0)) + add["output_tokens"]
        est_in = int(old.get("estimated_unlogged_input", old.get("estimated_query_input_tokens", 0)))
        est_out = int(old.get("estimated_unlogged_output", 0))
        total_in = rec_in + est_in
        total_out = rec_out + est_out
        rate = rates[model]
        cost = (total_in * rate["input"] + total_out * rate.get("output", 0)) / 1_000_000
        merged[model] = {
            "recorded_input": rec_in,
            "recorded_output": rec_out if model != "text-embedding-3-small" else None,
            "estimated_unlogged_input": est_in,
            "estimated_unlogged_output": est_out if model != "text-embedding-3-small" else None,
            "added_recorded_input": add["input_tokens"],
            "added_recorded_output": add["output_tokens"] if model != "text-embedding-3-small" else None,
            "added_api_calls": add["calls"],
            "total_estimated_input": total_in,
            "total_estimated_output": total_out if model != "text-embedding-3-small" else None,
            "estimated_cost_usd": round(cost, 10),
        }
    total_cost = round(sum(row["estimated_cost_usd"] for row in merged.values()), 10)
    result = {
        "scope": "Phase 5 development usage in the previous ledger plus the listed advanced retrieval, memory-control, and safety recovery artifacts; not an invoice or the full multi-benchmark research total.",
        "base_ledger": BASE.as_posix(),
        "pricing_date": previous["pricing_date"],
        "rates": rates,
        "added_artifacts": ADDED_ARTIFACTS,
        "added_recorded_usage": increment,
        "reconciled_usage": merged,
        "total_estimated_usd": total_cost,
        "method": "Recursively sums saved model input/output usage and recorded embedding input tokens. Counterfactual gate token fields are excluded because the corresponding actual ranker calls are already counted. The preserved failed four-case control attempt is included because it incurred calls; the successful rerun is also counted. For the 200-case memory extension, only the 160 fresh cases are added: all eight answer arms, their blind judge, listwise ranker, and full-history embeddings. The first 40 compatible answer/judge sets are already present in earlier artifacts and are not double-counted. Graph PPR contributes only its new 200 generated answers and 200 four-arm blind-judge calls; its four comparison answers are reused. The nine-arm shared judge contributes 200 recovered scoring calls; 24 earlier returned responses without saved usage are excluded. The 165 successful safety recovery calls are counted from incremental rows only. The pre-existing ledger's one proxy-estimated unlogged request sequence and estimated embedding tokens are retained.",
        "unmetered_failed_attempts": [
            {
                "artifact": "v3_safety_positive_screen_followup_240_failed_attempt_20261215/results.json",
                "model": "gpt-6.3-astra-healthcare",
                "returned_responses_without_persisted_usage": 40,
                "cost": "unknown; excluded from estimated total"
            },
            {
                "artifact": "v3_memory_nine_arm_blind_judge_b2_200_failed_attempt_20261215/results.json",
                "model": "gpt-6-luna",
                "returned_responses_without_persisted_usage": 22,
                "cost": "unknown; excluded from estimated total"
            },
            {
                "artifact": "v3_memory_nine_arm_blind_judge_b2_200_recovery_20261215/results.json errors",
                "model": "gpt-6-luna",
                "returned_responses_without_persisted_usage": 2,
                "cost": "unknown; excluded from estimated total"
            }
        ],
        "limitations": [
            "Provider invoice data and cache discounts were unavailable.",
            "Failed attempts with 40 safety and 24 memory-judge responses have no persisted per-call token usage; their exact costs are unknown and excluded.",
            "Only Phase 5 development scope is included; subsequent full benchmark runs must be reconciled separately.",
            "Earlier knowledge-base corpus construction remains excluded as in the base ledger.",
        ],
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(OUT), "usage": increment, "total_estimated_usd": total_cost}, indent=2))


if __name__ == "__main__":
    main()
