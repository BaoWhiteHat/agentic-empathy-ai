"""Offline Phase 8 B2 gate preflight; deliberately never reads answer fields."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from backend.evaluate.benchmark.development import phase7_stability as p7
from agent.context_evidence_v3 import format_memory
from backend.evaluate.benchmark.development.phase8_ranker_gate import gate_decision
from soulmate_runtime.graph import SoulMateGraph


ROOT = Path(__file__).resolve().parents[4]
RESULTS = ROOT / "backend/evaluate/benchmark/results/phase7_stability"
OUT = ROOT / "docs/revision/phase_8/data/phase8_gate_preflight_v2.json"
RUNS = ("p7r1_20261217", "p7r2_20261217", "p7r3_20261217")
INITIAL_COMPLEX_QUERY = re.compile(
    r"\b(when|date|day|year|month|before|after|since|until|latest|recent|previous|earlier|"
    r"first|last|current|changed|change|update|updated|correction|actually|instead|used to|"
    r"no longer|compare|compared|difference|versus|both|across|multiple|each|every|"
    r"how many|count|list|several|session|sessions|not mentioned|cannot tell|do not know|"
    r"unknown|abstain)\b", re.IGNORECASE)
PRICE_KEYS = {
    "gpt_6_luna_input_per_million", "gpt_6_luna_cached_input_per_million",
    "gpt_6_luna_output_per_million", "text_embedding_3_small_input_per_million",
}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def mean_map(rows: list[dict], fields: tuple[str, ...]) -> dict:
    if not rows:
        return {field: 0.0 for field in fields}
    return {field: sum(float(row.get(field) or 0) for row in rows) / len(rows) for field in fields}


def main() -> None:
    cases, selection = p7._load_cases("B2")
    totals: dict[str, Counter] = defaultdict(Counter)
    decisions_by_category: dict[str, list[dict]] = defaultdict(list)
    for case in cases:
        # Only message, history, and registered task category are consumed here.
        message = case["input"]["message"]
        records = SoulMateGraph._history_records(case["input"].get("history", []))
        decision = gate_decision(message, records)
        original_complex = bool(INITIAL_COMPLEX_QUERY.search(message or ""))
        original_skip = bool(decision["local_selected_count"]) and decision["query_term_coverage"] >= 0.50 and not original_complex
        row = {key: decision[key] for key in (
            "escalate", "reason", "query_complexity_cue", "query_term_coverage", "local_selected_count")}
        row["initial_gate_skip"] = original_skip
        row["amended_gate_skip"] = not decision["escalate"]
        decisions_by_category[case["category"]].append(row)

    # Retrieve the measured cost of one real listwise reranking from Full Pipeline
    # development traces. Route labels and final response costs are not used.
    ranker_trace_rows = []
    for run in RUNS:
        for path in (RESULTS / "B2" / run / "run" / "responses").glob("*.json"):
            response = json.loads(path.read_text(encoding="utf-8"))
            if response.get("configuration") != "full_pipeline":
                continue
            ops = (response.get("trace", {}).get("route", {}).get("operational_metrics", {}))
            ranking = ops.get("memory_ranking") or {}
            if ranking.get("status") != "ranked":
                continue
            auxiliary = [call for call in response.get("calls", []) if call.get("stage") == "auxiliary"]
            if not auxiliary:
                continue
            call = auxiliary[0]
            price = (response.get("trace", {}).get("route", {}).get("price_snapshot") or {})
            ranker_trace_rows.append({
                "embedding_tokens": float(ranking.get("embedding_input_tokens") or 0),
                "ranker_input_tokens": float(call.get("input_tokens") or 0),
                "ranker_cached_input_tokens": float(call.get("cached_input_tokens") or 0),
                "ranker_output_tokens": float(call.get("output_tokens") or 0),
                "ranker_reasoning_tokens": float(call.get("reasoning_tokens") or 0),
                "ranker_latency_seconds": float(call.get("latency_seconds") or 0),
                "embedding_latency_seconds": sum(float(x.get("latency_seconds") or 0)
                                                  for x in response.get("calls", [])
                                                  if x.get("stage") == "embedding"),
                "embedding_cache_hits": int(ranking.get("embedding_cache_hits") or 0),
                "embedding_cache_misses": int(ranking.get("embedding_cache_misses") or 0),
                "ranker_estimated_usd": None,
                "price_snapshot": {key: price[key] for key in PRICE_KEYS if key in price},
            })
            if ranker_trace_rows[-1]["price_snapshot"]:
                rates = ranker_trace_rows[-1]["price_snapshot"]
                embedding_cost = ranker_trace_rows[-1]["embedding_tokens"] * rates["text_embedding_3_small_input_per_million"] / 1_000_000
                input_cost = (ranker_trace_rows[-1]["ranker_input_tokens"] - ranker_trace_rows[-1]["ranker_cached_input_tokens"]) * rates["gpt_6_luna_input_per_million"] / 1_000_000
                cached_cost = ranker_trace_rows[-1]["ranker_cached_input_tokens"] * rates["gpt_6_luna_cached_input_per_million"] / 1_000_000
                output_cost = ranker_trace_rows[-1]["ranker_output_tokens"] * rates["gpt_6_luna_output_per_million"] / 1_000_000
                ranker_trace_rows[-1]["ranker_estimated_usd"] = embedding_cost + input_cost + cached_cost + output_cost

    n_skip_initial = sum(item["initial_gate_skip"] for values in decisions_by_category.values() for item in values)
    n_skip_amended = sum(item["amended_gate_skip"] for values in decisions_by_category.values() for item in values)
    stage = mean_map(ranker_trace_rows, ("embedding_tokens", "ranker_input_tokens", "ranker_cached_input_tokens",
                                         "ranker_output_tokens", "ranker_reasoning_tokens", "ranker_latency_seconds",
                                         "embedding_latency_seconds", "embedding_cache_hits", "embedding_cache_misses",
                                         "ranker_estimated_usd"))
    all_runs: dict[str, list[dict]] = defaultdict(list)
    for run in RUNS:
        for path in (RESULTS / "B2" / run / "run" / "responses").glob("*.json"):
            response = json.loads(path.read_text(encoding="utf-8"))
            if response.get("configuration") == "full_pipeline":
                all_runs[run].append(response)
    base_total = []
    for run, responses in all_runs.items():
        tokens = sum(sum(float(response.get("usage", {}).get(key) or 0)
                         for key in ("input_tokens", "output_tokens", "reasoning_tokens", "embedding_tokens"))
                     for response in responses)
        base_total.append(tokens)
    projected_saved_tokens = n_skip_amended * sum(stage[k] for k in
        ("embedding_tokens", "ranker_input_tokens", "ranker_output_tokens", "ranker_reasoning_tokens"))
    projected_saving_share = projected_saved_tokens / (sum(base_total) / len(base_total)) if base_total else None

    category_summary = {}
    for category, values in sorted(decisions_by_category.items()):
        category_summary[category] = {
            "cases": len(values),
            "initial_cue_skip": sum(row["initial_gate_skip"] for row in values),
            "amended_cue_skip": sum(row["amended_gate_skip"] for row in values),
            "amended_escalate": sum(not row["amended_gate_skip"] for row in values),
            "mean_query_term_coverage": round(sum(row["query_term_coverage"] for row in values) / len(values), 4),
        }
    output = {
        "experiment_id": "P8-PREFLIGHT-RANKER-GATE-001",
        "status": "pre-scoring; no generation or answer scoring",
        "cohort": "Phase 7 B2 registered development cohort; 72 cases; six categories; no independent cohort",
        "selection_manifest_sha256": selection["selected_cases_jsonl_sha256"],
        "cases_content_sha256": sha(json.dumps(sorted(sha(c["case_id"]) for c in cases))),
        "input_use": "message, owner history, category metadata only; reference answers and exposure scoring fields were not read",
        "category_summary": category_summary,
        "initial_gate_skip_cases": n_skip_initial,
        "amended_gate_skip_cases": n_skip_amended,
        "historical_full_pipeline_ranker_call_count": len(ranker_trace_rows),
        "measured_mean_per_ranker_call": stage,
        "historical_full_pipeline_provider_tokens_per_run_mean": sum(base_total) / len(base_total) if base_total else None,
        "projected_saved_provider_tokens_per_run": projected_saved_tokens,
        "projected_provider_token_saving_fraction": projected_saving_share,
        "projected_ranker_usd_per_call": stage["ranker_estimated_usd"],
        "projected_usd_savings_per_72_case_run": n_skip_amended * stage["ranker_estimated_usd"],
        "monetary_status": "calculated from recorded token usage and the Phase 7 price snapshot; not provider-billed cost",
        "preflight_gate": "passed" if projected_saving_share is not None and projected_saving_share >= 0.15 else "failed",
        "candidate_scoring_authorized_by_protocol": bool(projected_saving_share is not None and projected_saving_share >= 0.15),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: output[key] for key in (
        "experiment_id", "category_summary", "initial_gate_skip_cases", "amended_gate_skip_cases",
        "historical_full_pipeline_ranker_call_count", "measured_mean_per_ranker_call",
        "historical_full_pipeline_provider_tokens_per_run_mean", "projected_saved_provider_tokens_per_run",
        "projected_provider_token_saving_fraction", "projected_ranker_usd_per_call",
        "projected_usd_savings_per_72_case_run", "preflight_gate")}, indent=2))


if __name__ == "__main__":
    main()
