"""Case-level audit of the frozen Phase 7 development runs.

Reads only the three registered Phase 7 development cohorts. It does not read
the sealed independent B3 cohort and never writes request, answer, or evidence
text. Per-case identifiers are re-hashed before export.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[4]
PHASE7 = ROOT / "backend/evaluate/benchmark/results/phase7_stability"
OUT = ROOT / "docs/revision/phase_8/data"
BENCHMARKS = ("B1", "B2", "B3")
RUNS = ("p7r1_20261217", "p7r2_20261217", "p7r3_20261217")
ARMS = ("full_pipeline", "agentic")
USAGE_FIELDS = (
    "input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens",
    "embedding_tokens", "retrieval_operations", "tool_calls", "mcp_calls",
    "routing_calls", "auxiliary_calls", "evaluation_calls", "refinement_calls",
    "api_requests", "end_to_end_seconds",
)


def sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def canonical_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return " ".join(str(value).split())


def evidence_hashes(row: dict[str, Any]) -> dict[str, str]:
    state = row.get("trace", {}).get("safety", {})
    context = state.get("evaluation_context", {}).get("intermediate_evidence", {})
    result = {}
    for source in ("knowledge", "memory", "personalization"):
        item = context.get(source, {})
        fields = {
            "knowledge": ("retrieved_examples",),
            "memory": ("selected_evidence",),
            "personalization": ("guidance",),
        }[source]
        value = "\n".join(canonical_text(item.get(name)) for name in fields)
        result[source] = sha(value) if value else sha("")
    return result


def row_summary(path: Path, benchmark: str, run_name: str) -> dict[str, Any]:
    row = json.loads(path.read_text(encoding="utf-8"))
    trace = row.get("trace", {})
    route = trace.get("route", {})
    ops = route.get("operational_metrics", {})
    config = trace.get("phase5c_effective_configuration") or trace.get("configuration") or {}
    calls = row.get("calls", [])
    stage_totals: dict[str, dict[str, float]] = {}
    for call in calls:
        stage = str(call.get("stage", "unknown"))
        slot = stage_totals.setdefault(stage, {"calls": 0, "input_tokens": 0, "output_tokens": 0,
                                                 "embedding_tokens": 0, "reasoning_tokens": 0,
                                                 "latency_seconds": 0.0})
        slot["calls"] += 1
        for key in ("input_tokens", "output_tokens", "embedding_tokens", "reasoning_tokens"):
            slot[key] += int(call.get(key) or 0)
        slot["latency_seconds"] += float(call.get("latency_seconds") or 0)
    events = route.get("runtime_trace", [])
    event_path = [(str(event.get("agent", event.get("event", "unknown"))),
                   str(event.get("status", "ok")))
                  for event in events if isinstance(event, dict)]
    event_counts = Counter(str(event.get("agent", event.get("event", "unknown")))
                           for event in events if isinstance(event, dict))
    signature = {
        "source_activation": {key: bool(route.get(key)) for key in
                              ("use_memory", "use_ocean", "use_rag", "rag_retrieval_active",
                               "rag_examples_injected")},
        "context_policy": {key: route.get(key) for key in
                           ("context_use_mode", "heuristic_context_use_mode", "utility_source")},
        "ranking_status": ops.get("memory_ranking", {}).get("status")
                          if isinstance(ops.get("memory_ranking"), dict) else None,
        "selected_context": evidence_hashes(row),
        "context_tokens": int(row.get("context_usage", {}).get("injected_context_tokens") or 0),
        "selected_memory_tokens": int(row.get("context_usage", {}).get("selected_memory_tokens") or 0),
        "provider_stages": stage_totals,
        "runtime_events": dict(sorted(event_counts.items())),
    }
    metrics = row.get("usage", {})
    prompt_hashes = trace.get("dialogue_prompt_hashes", [])
    prompt_hashes = sorted(canonical_text(item) for item in prompt_hashes)
    case_id = str(row.get("case_id", ""))
    if not case_id:
        raise ValueError(f"Missing case identifier: {path}")
    return {
        "benchmark": benchmark,
        "run": run_name,
        "case": sha(case_id)[:20],
        "arm": str(row.get("configuration", "")),
        "status": row.get("status"),
        "safety_restricted": bool(trace.get("safety_restricted")),
        "router_binding": trace.get("phase5c_router_binding"),
        "source_activation": signature["source_activation"],
        "context_policy": signature["context_policy"],
        "ranking_status": signature["ranking_status"],
        "evidence_hashes": signature["selected_context"],
        "context_tokens": signature["context_tokens"],
        "selected_memory_tokens": signature["selected_memory_tokens"],
        "provider_stages": stage_totals,
        "runtime_events": dict(sorted(event_counts.items())),
        "event_path": event_path,
        "work_signature": json.dumps({"stages": stage_totals, "events": signature["runtime_events"]},
                                      sort_keys=True, separators=(",", ":")),
        "route_signature": json.dumps(signature["source_activation"], sort_keys=True, separators=(",", ":")),
        "selection_signature": json.dumps({"source": signature["source_activation"],
                                            "policy": signature["context_policy"],
                                            "ranker": signature["ranking_status"]},
                                           sort_keys=True, separators=(",", ":")),
        "evidence_signature": json.dumps(signature["selected_context"], sort_keys=True, separators=(",", ":")),
        "event_signature": json.dumps(event_path, sort_keys=True, separators=(",", ":")),
        "upstream_work_signature": json.dumps({k: v for k, v in stage_totals.items()
                                                if k != "final_generation"}, sort_keys=True,
                                               separators=(",", ":")),
        "generation_work_signature": json.dumps(stage_totals.get("final_generation", {}),
                                                 sort_keys=True, separators=(",", ":")),
        "prompt_signature": sha(json.dumps(prompt_hashes, sort_keys=True)),
        "response_hash": row.get("response_hash"),
        "usage": {key: metrics.get(key) for key in USAGE_FIELDS},
        "ops": {key: ops.get(key) for key in (
            "memory_retrieval_s", "candidate_turns", "semantic_candidates", "selected_turns",
            "selected_memory_tokens", "rag_retrieval_active", "rag_characters_available",
            "selected_rag_characters", "style_guidance_tokens", "memory_ranking",
            "memory_evidence_sufficiency", "context_assessment_status")},
        "fallbacks": json.dumps(route.get("errors_and_fallbacks", []), sort_keys=True, separators=(",", ":")),
        "call_count": len(calls),
        "est_cost_missing_calls": sum(c.get("estimated_cost") is None and c.get("recorded_cost") is None
                                       for c in calls),
    }


def pair_differences(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    arms: dict[str, dict[tuple[str, str], dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        arms[row["arm"]][(row["benchmark"], row["run"], row["case"])] = row
    pairs = []
    for key in sorted(set(arms.get(ARMS[0], {})) & set(arms.get(ARMS[1], {}))):
        full, dyn = arms[ARMS[0]][key], arms[ARMS[1]][key]
        pair = {
            "benchmark": key[0], "run": key[1], "case": key[2],
            "route_diff": full["route_signature"] != dyn["route_signature"],
            "selection_diff": full["selection_signature"] != dyn["selection_signature"],
            "evidence_diff": full["evidence_signature"] != dyn["evidence_signature"],
            "prompt_diff": full["prompt_signature"] != dyn["prompt_signature"],
            "work_diff": full["work_signature"] != dyn["work_signature"],
            "upstream_work_diff": full["upstream_work_signature"] != dyn["upstream_work_signature"],
            "node_path_diff": full["event_signature"] != dyn["event_signature"],
            "generation_work_diff": full["generation_work_signature"] != dyn["generation_work_signature"],
            "response_diff": full["response_hash"] != dyn["response_hash"],
            "full_context_tokens": full["context_tokens"], "dynamic_context_tokens": dyn["context_tokens"],
            "full_memory_tokens": full["selected_memory_tokens"], "dynamic_memory_tokens": dyn["selected_memory_tokens"],
            "full_router_binding": full["router_binding"], "dynamic_router_binding": dyn["router_binding"],
            "full_status": full["status"], "dynamic_status": dyn["status"],
            "full_safety_restricted": full["safety_restricted"], "dynamic_safety_restricted": dyn["safety_restricted"],
        }
        pairs.append(pair)
    summary = {}
    for benchmark in BENCHMARKS:
        subset = [pair for pair in pairs if pair["benchmark"] == benchmark]
        by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for pair in subset:
            by_case[pair["case"]].append(pair)
        summary[benchmark] = {
            "matched_request_run_pairs": len(subset),
            "unique_cases": len(by_case),
            "different_source_activation_pairs": sum(p["route_diff"] for p in subset),
            "different_route_or_ranking_policy_pairs": sum(p["selection_diff"] for p in subset),
            "different_evidence_pairs": sum(p["evidence_diff"] for p in subset),
            "different_dialogue_prompt_pairs": sum(p["prompt_diff"] for p in subset),
            "different_provider_work_pairs": sum(p["work_diff"] for p in subset),
            "different_upstream_provider_work_pairs": sum(p["upstream_work_diff"] for p in subset),
            "different_runtime_node_paths": sum(p["node_path_diff"] for p in subset),
            "different_dialogue_generation_work_pairs": sum(p["generation_work_diff"] for p in subset),
            "different_final_response_pairs": sum(p["response_diff"] for p in subset),
            "cases_differing_in_any_route_repeat": sum(any(p["route_diff"] for p in ps) for ps in by_case.values()),
            "cases_differing_in_any_selection_repeat": sum(any(p["selection_diff"] for p in ps) for ps in by_case.values()),
            "cases_differing_in_any_evidence_repeat": sum(any(p["evidence_diff"] for p in ps) for ps in by_case.values()),
            "cases_differing_in_any_work_repeat": sum(any(p["work_diff"] for p in ps) for ps in by_case.values()),
            "cases_differing_in_any_response_repeat": sum(any(p["response_diff"] for p in ps) for ps in by_case.values()),
            "interpretation": "Request-run pairs are repeated measures; distinct cases are the clustering unit.",
        }
    return pairs, summary


def summarize_resources(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for benchmark in BENCHMARKS:
        result[benchmark] = {}
        for arm in ARMS:
            subset = [r for r in rows if r["benchmark"] == benchmark and r["arm"] == arm]
            fields: dict[str, Any] = {}
            for field in USAGE_FIELDS:
                values = [float((r["usage"].get(field) or 0)) for r in subset]
                fields[field] = {
                    "sum": round(sum(values), 6),
                    "mean_per_response": round(statistics.mean(values), 6) if values else None,
                    "median_per_response": round(statistics.median(values), 6) if values else None,
                    "p95_per_response": round(sorted(values)[math.ceil(.95 * len(values)) - 1], 6) if values else None,
                }
            by_stage: dict[str, Any] = {}
            stages = sorted({stage for r in subset for stage in r["provider_stages"]})
            for stage in stages:
                stage_rows = [r["provider_stages"].get(stage, {}) for r in subset]
                by_stage[stage] = {key: round(sum(float(sr.get(key) or 0) for sr in stage_rows), 6)
                                   for key in ("calls", "input_tokens", "output_tokens", "embedding_tokens",
                                               "reasoning_tokens", "latency_seconds")}
            fields["by_provider_stage"] = by_stage
            fields["provider_cost_fields_missing"] = sum(r["est_cost_missing_calls"] for r in subset)
            fields["responses"] = len(subset)
            fields["activated_capabilities"] = dict(sorted(Counter(
                str(agent) for r in subset
                for agent in json.loads(r["event_signature"])
                if agent[0] not in ("preactivation", "route", "final_safety_gate", "memory_persisted")
            ).items()))
            fields["retrieval_count"] = dict(sorted(Counter(
                agent[0] for r in subset for agent in json.loads(r["event_signature"])
                if agent[0] in ("knowledge", "memory", "provided_history", "ocean")
            ).items()))
            result[benchmark][arm] = fields
    return result


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    source_files = []
    for benchmark in BENCHMARKS:
        for run_name in RUNS:
            response_dir = PHASE7 / benchmark / run_name / "run" / "responses"
            if not response_dir.exists():
                raise FileNotFoundError(response_dir)
            for path in sorted(response_dir.glob("*.json")):
                row = row_summary(path, benchmark, run_name)
                rows.append(row)
                source_files.append({"path": str(path.relative_to(ROOT)),
                                     "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    pairs, comparison = pair_differences(rows)
    resources = summarize_resources(rows)
    (OUT / "phase7_behavior_audit.json").write_text(json.dumps({
        "source": "Phase 7 repeated development runs only; no sealed independent cohort accessed",
        "source_sha256": source_files,
        "matched_comparison": comparison,
        "resources": resources,
        "limitations": [
            "Phase 7 does not expose database operation counters; graph node activations are used as an execution proxy.",
            "Response-text hashes reflect stochastic generation and are not evidence of routing differences.",
            "Provider dollar-cost fields are missing and are not estimated in this audit.",
            "Available-context preparation sizes are not interpreted as Dialogue input; effective prompt tokens are measured separately.",
        ],
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    fields = ["benchmark", "run", "case", "route_diff", "selection_diff", "evidence_diff", "prompt_diff",
              "upstream_work_diff", "node_path_diff", "generation_work_diff", "work_diff", "response_diff",
              "full_context_tokens", "dynamic_context_tokens", "full_memory_tokens",
              "dynamic_memory_tokens", "full_router_binding", "dynamic_router_binding", "full_status",
              "dynamic_status", "full_safety_restricted", "dynamic_safety_restricted"]
    with (OUT / "phase7_case_pairs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(pairs)
    print(json.dumps({"pairs": comparison, "B2_resources": resources["B2"]}, indent=2))


if __name__ == "__main__":
    main()
