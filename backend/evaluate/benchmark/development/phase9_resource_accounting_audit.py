"""Audit Phase 9 offline-index cache attribution and cold-index amortization.

Reconstructs embedding input tokens from the exact saved development histories
with the same tokenizer/chunking function used by the evaluation adapter. It
makes no provider calls and emits no raw history text.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "backend")]

import tiktoken

from backend.evaluate.benchmark.development import phase7_stability as p7
from backend.evaluate.benchmark.development.phase9_analyze import REPLICATES, RESULTS, _read
from backend.evaluate.unified.adapters import history_records
from backend.evaluate.unified.core import write_json
from soulmate_runtime.config import GRAPH_POLICY
from soulmate_runtime.experiments.common import _memory_embedding_chunks


def _cold_index_tokens(case: dict, encoding) -> tuple[int, int]:
    inputs = p7.runtime_input(case)
    token_total = 0
    turns = 0
    for record in history_records(inputs.get("history", [])):
        chunks, _spans, _source_tokens = _memory_embedding_chunks(
            record.get("user") or " ", encoding)
        token_total += sum(len(encoding.encode(text, disallowed_special=()))
                           for text in chunks)
        turns += 1
    return token_total, turns


def main() -> dict:
    analysis_path = RESULTS / "analysis" / "phase9_analysis.json"
    analysis = _read(analysis_path)
    encoding = tiktoken.encoding_for_model(GRAPH_POLICY.embedding_model)
    audit_benchmarks = {}

    for benchmark in ("B1", "B2", "B3"):
        cases, _selection = p7._load_cases(benchmark)
        per_rep = {}
        standalone_cold_tokens = 0
        actual_by_arm = {"C": {"tokens": 0, "cache_hit_calls": 0, "provider_calls": 0},
                         "D": {"tokens": 0, "cache_hit_calls": 0, "provider_calls": 0}}
        for replicate in REPLICATES:
            run_root = RESULTS / benchmark / replicate / "run"
            safety_rows = _read(run_root.parent / "safety" / "safety.json")
            restricted = {row["case_id"]: bool(row.get("decision", {}).get("restricted"))
                          for row in safety_rows}
            cold_tokens = 0
            eligible_cases = 0
            indexed_turns = 0
            for case in cases:
                if restricted.get(case["case_id"], True):
                    continue
                eligible_cases += 1
                case_tokens, turn_count = _cold_index_tokens(case, encoding)
                cold_tokens += case_tokens
                indexed_turns += turn_count
            standalone_cold_tokens += cold_tokens

            observed = {}
            for response_path in (run_root / "responses").glob("*.json"):
                response = _read(response_path)
                if response["configuration"] == "p9_optimized_full":
                    arm = "C"
                elif response["configuration"] == "p9_optimized_dynamic":
                    arm = "D"
                else:
                    raise ValueError(f"Unexpected configuration in {response_path}")
                observed.setdefault(arm, {"tokens": 0, "cache_hit_calls": 0,
                                          "provider_calls": 0})
                index_calls = response.get("indexing_calls", []) or []
                observed[arm]["tokens"] += int(response.get("offline_indexing", {}).get(
                    "embedding_tokens", 0) or 0)
                observed[arm]["provider_calls"] += len(index_calls)
                observed[arm]["cache_hit_calls"] += int(response.get("trace", {}).get(
                    "offline_embedding_cache_hits", 0) or 0)
            for arm in ("C", "D"):
                for key in actual_by_arm[arm]:
                    actual_by_arm[arm][key] += observed.get(arm, {}).get(key, 0)
            per_rep[replicate] = {
                "safety_cleared_cases": eligible_cases,
                "indexed_turn_count": indexed_turns,
                "standalone_cold_index_embedding_tokens_per_arm": cold_tokens,
                "observed_shared_cache_index_tokens_by_arm": observed,
                "observed_shared_cache_index_tokens_total": sum(
                    observed.get(arm, {}).get("tokens", 0) for arm in ("C", "D")),
            }

        runtime = analysis["workload_weighted_efficiency"]["by_benchmark"][benchmark]
        index_cost = standalone_cold_tokens * float(
            analysis["price_estimate_policy"]["snapshot"]["text_embedding_3_small_input_per_million"]
        ) / 1_000_000
        full_cold = {
            arm: {
                "runtime_tokens": runtime["arms"][arm]["runtime_provider_tokens"],
                "standalone_cold_index_embedding_tokens": standalone_cold_tokens,
                "all_in_tokens_at_one_request_per_index": (
                    runtime["arms"][arm]["runtime_provider_tokens"] + standalone_cold_tokens),
                "runtime_estimated_cost_usd": runtime["arms"][arm]["estimated_runtime_cost_usd"],
                "standalone_cold_index_cost_usd": index_cost,
            } for arm in ("C", "D")
        }
        c_all = full_cold["C"]["all_in_tokens_at_one_request_per_index"]
        d_all = full_cold["D"]["all_in_tokens_at_one_request_per_index"]
        audit_benchmarks[benchmark] = {
            "replicates": per_rep,
            "standalone_cold_index_embedding_tokens_per_arm_across_3_reps": standalone_cold_tokens,
            "standalone_cold_index_cost_usd_per_arm_across_3_reps": index_cost,
            "observed_shared_cache_index_usage_by_arm": actual_by_arm,
            "observed_shared_cache_index_usage_total_tokens": sum(
                actual_by_arm[arm]["tokens"] for arm in ("C", "D")),
            "cold_no_cache_total_tokens_for_two_separate_arms": 2 * standalone_cold_tokens,
            "shared_test_harness_index_tokens_avoided_vs_two_separate_cold_arms": max(
                0, 2 * standalone_cold_tokens - sum(
                    actual_by_arm[arm]["tokens"] for arm in ("C", "D"))),
            "one_request_all_in_token_savings_percent": (
                100 * (c_all - d_all) / c_all if c_all else None),
            "all_in_by_arm_at_one_request_per_index": full_cold,
            "runtime_tokens_by_arm": {
                arm: runtime["arms"][arm]["runtime_provider_tokens"] for arm in ("C", "D")},
            "runtime_cost_by_arm_usd": {
                arm: runtime["arms"][arm]["estimated_runtime_cost_usd"] for arm in ("C", "D")},
        }

    workload = analysis["workload_weighted_efficiency"]["realized_case_mix_totals"]
    standalone_index = sum(
        audit_benchmarks[b]["standalone_cold_index_embedding_tokens_per_arm_across_3_reps"]
        for b in ("B1", "B2", "B3"))
    standalone_index_cost = sum(
        audit_benchmarks[b]["standalone_cold_index_cost_usd_per_arm_across_3_reps"]
        for b in ("B1", "B2", "B3"))
    amortization = {}
    for requests_per_index in (1, 3, 10):
        c_tokens = workload["C"]["runtime_provider_tokens"] + standalone_index / requests_per_index
        d_tokens = workload["D"]["runtime_provider_tokens"] + standalone_index / requests_per_index
        c_cost = workload["C"]["estimated_runtime_cost_usd"] + standalone_index_cost / requests_per_index
        d_cost = workload["D"]["estimated_runtime_cost_usd"] + standalone_index_cost / requests_per_index
        amortization[str(requests_per_index)] = {
            "assumed_requests_per_index": requests_per_index,
            "C_tokens": c_tokens, "D_tokens": d_tokens,
            "D_token_savings_percent": 100 * (c_tokens - d_tokens) / c_tokens,
            "C_estimated_cost_usd": c_cost, "D_estimated_cost_usd": d_cost,
            "D_estimated_cost_savings_percent": 100 * (c_cost - d_cost) / c_cost,
        }
    amortization["unamortized_runtime_only_limit"] = {
        "D_token_savings_percent": analysis["workload_weighted_efficiency"][
            "realized_case_mix_token_savings_percent"],
        "D_estimated_cost_savings_percent": analysis["workload_weighted_efficiency"][
            "realized_case_mix_estimated_runtime_cost_savings_percent"],
    }
    report = {
        "audit": "P9-RESOURCE-ACCOUNTING-AUDIT-001",
        "status": "complete",
        "method": "Tokenizer-only cold-index reconstruction from the exact saved development histories; no provider calls.",
        "finding": "The Unified adapter's offline-indexing embedding cache is shared across C/D and cases within a benchmark repetition. Per-arm observed offline embedding token attribution therefore depends on execution order and cannot be interpreted as an independent arm cold-start cost. Product-runtime token results are unaffected because offline_indexing is reported separately.",
        "price_note": "Indexing cost uses the recorded embedding input rate. Runtime cost retains the analyzer's missing-cache-write-telemetry caveat.",
        "benchmarks": audit_benchmarks,
        "realized_workload_standalone_cold_index_embedding_tokens_per_arm": standalone_index,
        "realized_workload_standalone_cold_index_cost_usd_per_arm": standalone_index_cost,
        "amortization_scenarios_not_measured_repeated_user_workloads": amortization,
        "limitations": [
            "The request-count amortization values are scenarios; no naturalistic repeated-user request distribution was measured.",
            "Neo4j semantic lookup latency and database operation counters were not recorded.",
            "The test harness shared-cache behavior cannot be used as a production owner-scoped cache result.",
        ],
    }
    out = RESULTS / "analysis" / "phase9_resource_accounting_audit.json"
    write_json(out, report)
    print(json.dumps({"artifact": str(out),
                      "standalone_cold_index_tokens_per_arm": standalone_index,
                      "standalone_cold_index_cost_usd_per_arm": standalone_index_cost,
                      "one_request_all_in_savings_percent": amortization["1"]["D_token_savings_percent"],
                      "runtime_only_savings_percent": amortization["unamortized_runtime_only_limit"]["D_token_savings_percent"],
                      "observed_shared_cache_index_tokens": sum(
                          audit_benchmarks[b]["observed_shared_cache_index_usage_total_tokens"]
                          for b in ("B1", "B2", "B3"))}, indent=2))
    return report


if __name__ == "__main__":
    main()
