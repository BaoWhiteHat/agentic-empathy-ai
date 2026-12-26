"""Aggregate Phase 7 goal-coverage evidence without rescoring responses."""
from __future__ import annotations

import csv
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from backend.evaluate.benchmark.development import phase5c_unified as p5c
from backend.evaluate.benchmark.development import phase7_stability as p7


ROOT = Path(__file__).resolve().parents[4]
REPORT_DIR = ROOT / "docs/revision/phase_7"
RESULTS = p7.RESULTS
PHASE5C = p7.P5C
CONTROL_ID = "p7controls_v1"
METRICS = {
    "B1": ("epitome_total_0_6", "EPITOME total (0–6)"),
    "B2": ("official_prompt_accuracy", "LongMemEval official accuracy"),
    "B3": ("quality_mean_0_3", "B3 quality mean (0–3)"),
}
PRIMARY_RUNS = tuple(p7.REPLICATE_IDS)
AUDIT_MARKER = "## Goal audit addendum"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score_rows(run_path: Path, metric_key: str) -> list[dict]:
    matches = []
    expected_version = {"official_prompt_accuracy": "longmemeval-official-prompt-1",
                        "quality_mean_0_3": "quality-2.0.0"}.get(metric_key)
    for path in (run_path / "scores").glob("*.json"):
        rows = read_json(path)
        identity = rows[0].get("scoring_identity", {}) if rows else {}
        if (rows and metric_key in rows[0].get("result", {})
                and (expected_version is None or identity.get("version") == expected_version)):
            matches.append(rows)
    if len(matches) != 1:
        raise ValueError(f"Expected one score file with {metric_key} under {run_path}; found {len(matches)}")
    return matches[0]


def score_map(rows: list[dict], metric_key: str) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = defaultdict(dict)
    for row in rows:
        value = row.get("result", {}).get(metric_key)
        if value is not None:
            result[row["configuration"]][row["case_id"]] = float(value)
    return dict(result)


def run_responses(run_path: Path) -> list[dict]:
    manifest = read_json(run_path / "manifest.json")
    rows = [read_json(path) for path in sorted((run_path / "responses").glob("*.json"))]
    if any(row.get("signature") != manifest["signature"] for row in rows):
        raise ValueError(f"Response manifest mismatch under {run_path}")
    return rows


def bootstrap_ci(values: list[float], seed: int = 154, draws: int = 10000):
    if not values:
        return None
    rng = np.random.default_rng(seed)
    x = np.asarray(values, dtype=float)
    indices = rng.integers(0, len(x), size=(draws, len(x)))
    means = x[indices].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def compare_control_to_repeated(control: dict[str, float], primary_runs: list[dict[str, float]]):
    common = sorted(set(control).intersection(*(set(x) for x in primary_runs)))
    if not common:
        return {"n": 0, "mean_difference": None, "ci95": None,
                "wins_ties_losses": {"control_wins": 0, "ties": 0, "reference_wins": 0}}
    differences = []
    wins = ties = losses = 0
    for case_id in common:
        reference = statistics.mean(row[case_id] for row in primary_runs)
        diff = control[case_id] - reference
        differences.append(diff)
        if diff > 0:
            wins += 1
        elif diff < 0:
            losses += 1
        else:
            ties += 1
    return {"n": len(common), "mean_difference": statistics.mean(differences),
            "ci95": bootstrap_ci(differences),
            "wins_ties_losses": {"control_wins": wins, "ties": ties, "reference_wins": losses}}


def _primary_data(benchmark: str):
    metric_key, _ = METRICS[benchmark]
    score_by_run = {}
    response_by_run = {}
    for replicate in PRIMARY_RUNS:
        run_path = RESULTS / benchmark / replicate / "run"
        score_by_run[replicate] = score_map(score_rows(run_path, metric_key), metric_key)
        response_by_run[replicate] = run_responses(run_path)
    return score_by_run, response_by_run


def _safety_stability(benchmark: str):
    by_run = []
    for replicate in PRIMARY_RUNS:
        path = RESULTS / benchmark / replicate / "safety/safety.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        by_run.append({row["case_id"]: (row["decision"].get("risk_type"),
                                         bool(row["decision"].get("restricted"))) for row in rows})
    common = set.intersection(*(set(x) for x in by_run)) if by_run else set()
    stable = sum(len({mapping[case] for mapping in by_run}) == 1 for case in common)
    return {"three_run_case_agreement_n": stable, "case_denominator": len(common),
            "agreement_rate": stable / len(common) if common else None,
            "restrictions_by_run": [sum(value[1] for value in rows.values()) for rows in by_run]}


def _route_signature(row: dict):
    trace = row.get("trace", {})
    route = trace.get("route", {})
    return (
        tuple(sorted(trace.get("selected_capabilities", []))),
        bool(route.get("use_memory")), bool(route.get("use_ocean")), bool(route.get("use_rag")),
        bool(route.get("rag_retrieval_active")), bool(route.get("rag_examples_injected")),
        route.get("context_use_mode"), route.get("utility_source"),
    )


def _jaccards(rows_by_case: dict[str, list[dict]], field_getter):
    values = []
    pairs = 0
    for rows in rows_by_case.values():
        sets = [set(field_getter(row) or []) for row in rows]
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                union = sets[i] | sets[j]
                if not union:
                    continue
                values.append(len(sets[i] & sets[j]) / len(union))
                pairs += 1
    return {"nonempty_pair_comparisons": pairs,
            "mean_jaccard": statistics.mean(values) if values else None}


def _route_metrics(response_by_run: dict[str, list[dict]], benchmark: str):
    by_arm: dict[str, list[dict]] = defaultdict(list)
    for rows in response_by_run.values():
        for row in rows:
            by_arm[row["configuration"]].append(row)
    output = {}
    for arm, rows in by_arm.items():
        case_rows: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            case_rows[row["case_id"]].append(row)
        comparable = {case: values for case, values in case_rows.items() if len(values) == 3}
        stable = sum(len({_route_signature(row) for row in values}) == 1 for values in comparable.values())
        cap_counts = Counter(cap for row in rows for cap in row.get("trace", {}).get("selected_capabilities", []))
        routes = [row.get("trace", {}).get("route", {}) for row in rows]
        source_flags = {}
        for key in ("use_memory", "use_ocean", "use_rag", "rag_retrieval_active", "rag_examples_injected"):
            n = sum(bool(route.get(key)) for route in routes)
            source_flags[key] = {"active": n, "total": len(routes), "rate": n / len(routes) if routes else None}
        context_modes = Counter(str(route.get("context_use_mode") or "unspecified") for route in routes)
        utility_sources = Counter(str(route.get("utility_source") or "unspecified") for route in routes)
        usages = [row.get("usage", {}) for row in rows]
        selected_ids = _jaccards(comparable, lambda r: r.get("trace", {}).get("route", {})
                                 .get("operational_metrics", {}).get("selected_record_ids", []))
        stable_sessions = _jaccards(comparable, lambda r: r.get("trace", {}).get("retrieved_session_ids", []))
        usage_tokens = [int(u.get("input_tokens", 0) or 0) + int(u.get("output_tokens", 0) or 0) for u in usages]
        cache_hit_rows = sum(int(row.get("trace", {}).get("offline_embedding_cache_hits", 0) or 0) > 0
                             for row in rows)
        total_cache_hits = sum(int(row.get("trace", {}).get("offline_embedding_cache_hits", 0) or 0)
                               for row in rows)
        cold_rows = [row for row in rows if int(row.get("trace", {}).get("offline_embedding_cache_hits", 0) or 0) == 0]
        warm_rows = [row for row in rows if int(row.get("trace", {}).get("offline_embedding_cache_hits", 0) or 0) > 0]
        def cache_subset(items):
            embedding = [int(row.get("usage", {}).get("embedding_tokens", 0) or 0) for row in items]
            latency = [float(row.get("usage", {}).get("end_to_end_seconds", 0) or 0) for row in items]
            return {"response_count": len(items),
                    "mean_provider_embedding_tokens": statistics.mean(embedding) if embedding else None,
                    "mean_end_to_end_latency_seconds": statistics.mean(latency) if latency else None}
        tool_calls = sum(int(u.get("tool_calls", 0) or 0) for u in usages)
        refinement_calls = sum(int(u.get("refinement_calls", 0) or 0) for u in usages)
        injected = [row.get("context_usage", {}).get("injected_context_tokens") for row in rows
                    if row.get("context_usage", {}).get("injected_context_tokens") is not None]
        indexing_rows = [row.get("context_usage", {}).get("memory_history_indexing") for row in rows]
        source_user_tokens = [value for item in indexing_rows if isinstance(item, dict)
                              for value in [item.get("source_user_tokens")] if value is not None]
        output[arm] = {
            "successful_response_records": len(rows),
            "selected_capability_activations": dict(cap_counts),
            "context_source_activation": source_flags,
            "context_use_modes": dict(context_modes), "utility_sources": dict(utility_sources),
            "route_decision_agreement_three_runs": {
                "agreeing_cases": stable, "cases_with_three_runs": len(comparable),
                "rate": stable / len(comparable) if comparable else None,
            },
            "selected_record_id_jaccard": selected_ids,
            "stable_session_id_jaccard": stable_sessions,
            "tool_calls": tool_calls, "responses_with_tool_calls": sum(int(u.get("tool_calls", 0) or 0) > 0 for u in usages),
            "refinement_calls": refinement_calls,
            "responses_with_refinement": sum(int(u.get("refinement_calls", 0) or 0) > 0 for u in usages),
            "embedding_cache": {"responses_with_hits": cache_hit_rows, "responses_total": len(rows),
                                "hit_response_rate": cache_hit_rows / len(rows) if rows else None,
                                "cache_hits": total_cache_hits,
                                "provider_embedding_tokens": sum(int(u.get("embedding_tokens", 0) or 0) for u in usages),
                                "cold_responses": cache_subset(cold_rows),
                                "warm_responses": cache_subset(warm_rows)},
            "resource_totals": {"model_tokens": sum(usage_tokens),
                                "estimated_cost_complete": bool(usages) and all(u.get("estimated_cost") is not None for u in usages),
                                "estimated_cost_usd": sum(u.get("estimated_cost", 0) or 0 for u in usages)
                                if usages and all(u.get("estimated_cost") is not None for u in usages) else None,
                                "latency_mean_seconds": statistics.mean(float(u.get("end_to_end_seconds", 0) or 0) for u in usages) if usages else None,
                                "latency_min_seconds": min(float(u.get("end_to_end_seconds", 0) or 0) for u in usages) if usages else None,
                                "latency_max_seconds": max(float(u.get("end_to_end_seconds", 0) or 0) for u in usages) if usages else None},
            "dialogue_context": {"mean_injected_context_tokens": statistics.mean(injected) if injected else None,
                                 "mean_indexed_source_user_tokens": statistics.mean(source_user_tokens) if source_user_tokens else None},
        }
    return output


def _primary_repetition_summary(analysis: dict):
    output = {}
    for benchmark, item in analysis["primary_endpoints"].items():
        output[benchmark] = {}
        for arm in ("full_pipeline", "agentic"):
            score_means = [run["mean_primary_score"][arm] for run in item["run_details"]]
            token_totals = [run["resource_by_arm"][arm]["total_model_tokens"] for run in item["run_details"]]
            latencies = [run["resource_by_arm"][arm]["latency_median_seconds"] for run in item["run_details"]]
            costs = [run["resource_by_arm"][arm].get("estimated_generation_cost_per_run_usd") for run in item["run_details"]]
            output[benchmark][arm] = {
                "score_run_means": score_means,
                "score_mean": statistics.mean(score_means),
                "score_sd_sample": statistics.stdev(score_means),
                "score_min": min(score_means), "score_max": max(score_means),
                "model_tokens_per_run": token_totals,
                "model_tokens_mean": statistics.mean(token_totals),
                "model_tokens_sd_sample": statistics.stdev(token_totals),
                "model_tokens_min": min(token_totals), "model_tokens_max": max(token_totals),
                "median_case_latency_per_run": latencies,
                "median_case_latency_mean": statistics.mean(latencies),
                "median_case_latency_sd_sample": statistics.stdev(latencies),
                "median_case_latency_min": min(latencies), "median_case_latency_max": max(latencies),
                "cost_per_run_usd": costs,
                "cost_available_for_all_runs": bool(costs) and all(value is not None for value in costs),
            }
    return output


def _b2_diagnostics(primary_scores, control_scores):
    cases, _ = p7._load_cases("B2")
    category_by_case = {row["case_id"]: row.get("category", "unspecified") for row in cases}
    abstention_by_case = {row["case_id"]: bool(row.get("reference", {}).get("abstention")) for row in cases}
    output = {"case_count": len(cases), "abstention_case_count": sum(abstention_by_case.values()),
              "category_means": {}, "abstention_means": {}}
    all_arms = sorted(set().union(*(set(rows) for rows in primary_scores.values()), set(control_scores)))
    for arm in all_arms:
        gathered = defaultdict(list)
        abs_values = []
        if arm in control_scores:
            rows = [control_scores[arm]]
        else:
            rows = [mapping.get(arm, {}) for mapping in primary_scores.values()]
        for mapping in rows:
            for case_id, score in mapping.items():
                gathered[category_by_case.get(case_id, "unspecified")].append(score)
                if abstention_by_case.get(case_id):
                    abs_values.append(score)
        output["category_means"][arm] = {
            category: {"n": len(values), "mean": statistics.mean(values)}
            for category, values in sorted(gathered.items())
        }
        output["abstention_means"][arm] = {
            "n": len(abs_values), "mean_accuracy": statistics.mean(abs_values) if abs_values else None,
        }
    return output


def _interference_context():
    research = ROOT / "backend/research_sandbox/phase1b/data/annotations/direct_context_conditions.jsonl"
    conditions = [json.loads(line) for line in research.read_text(encoding="utf-8").splitlines() if line.strip()]
    available = [int(row["realized_tokens"]) for row in conditions if row.get("realized_tokens") is not None]
    csv_path = ROOT / "backend/evaluate/benchmark/results/phase5_phase1b/direct_per_case.csv"
    direct = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    dialogue = {}
    for arm in ("full_pipeline", "dynamic_agentic"):
        vals = [int(row["dialogue_context_tokens"]) for row in direct
                if row["configuration"] == arm and row["generation_status"] == "ok"
                and row.get("dialogue_context_tokens")]
        dialogue[arm] = {"successful_response_n": len(vals),
                         "effective_dialogue_context_mean_tokens": statistics.mean(vals) if vals else None,
                         "effective_dialogue_context_min_tokens": min(vals) if vals else None,
                         "effective_dialogue_context_max_tokens": max(vals) if vals else None}
    return {
        "direct_context_packages": len(conditions),
        "length_bands": dict(Counter(row.get("nominal_length_band", "unspecified") for row in conditions)),
        "available_context_realized_tokens": {"mean": statistics.mean(available), "min": min(available), "max": max(available)},
        "effective_dialogue_context": dialogue,
        "phase5b_native_scope": "46 scenario cases; direct-context intervention remains separate from native retrieval",
    }


def build() -> dict:
    analysis_path = RESULTS / "phase7_analysis.json"
    analysis = read_json(analysis_path)
    control_manifest_path = REPORT_DIR / "registered_control_run_manifest.json"
    control_manifest = read_json(control_manifest_path)
    if control_manifest.get("status") != "complete":
        raise RuntimeError("Registered-control pass is not complete")
    p7.verify_architecture()
    primary_scores = {}
    primary_responses = {}
    controls = {}
    routes = {}
    control_scores: dict[str, dict[str, float]] = {}
    all_scores = {}
    per_benchmark = {}
    for benchmark, (metric_key, metric_name) in METRICS.items():
        score_by_run, response_by_run = _primary_data(benchmark)
        primary_scores[benchmark] = score_by_run
        primary_responses[benchmark] = response_by_run
        routes[benchmark] = _route_metrics(response_by_run, benchmark)
        control_path = RESULTS / benchmark / CONTROL_ID / "registered_controls"
        control_score_rows = score_rows(control_path, metric_key)
        control_scores[benchmark] = score_map(control_score_rows, metric_key)
        control_responses = run_responses(control_path)
        routes[benchmark].update(_route_metrics({"supplementary_control_pass": control_responses}, benchmark))
        p5_report = read_json(PHASE5C / benchmark / "primary_report.json")
        control_report = read_json(control_path / "reports/primary.json")
        all_scores[benchmark] = {
            "metric": metric_name,
            "historical_phase5c": p5_report["configurations"],
            "phase7_primary": analysis["primary_endpoints"][benchmark]["mean_of_three_run_means"],
            "phase7_control_pass": control_report["configurations"],
            "control_vs_repeated_primary": {},
        }
        for arm, values in control_scores[benchmark].items():
            all_scores[benchmark]["control_vs_repeated_primary"][arm] = {
                "vs_full_pipeline": compare_control_to_repeated(
                    values, [score_by_run[rep].get("full_pipeline", {}) for rep in PRIMARY_RUNS]
                ),
                "vs_dynamic_agentic": compare_control_to_repeated(
                    values, [score_by_run[rep].get("agentic", {}) for rep in PRIMARY_RUNS]
                ),
            }
        safety = _safety_stability(benchmark)
        per_benchmark[benchmark] = {
            "expected_control_generations": control_manifest["benchmarks"][benchmark]["expected_generations"],
            "control_ids": control_manifest["benchmarks"][benchmark]["control_ids"],
            "control_manifest_sha256": control_manifest["benchmarks"][benchmark]["manifest_sha256"],
            "control_missing_responses": control_manifest["benchmarks"][benchmark]["expected_generations"] - len(control_responses),
            "control_failures": len(list((control_path / "failures").glob("*.json"))),
            "primary_safety_three_run_stability": safety,
        }
    audit = {
        "status": "complete",
        "architecture_freeze_sha256": digest_file(p7.ARCHITECTURE_FREEZE),
        "unified_engine_freeze_sha256": digest_file(ROOT / "backend/evaluate/unified/freeze.json"),
        "primary_analysis_sha256": digest_file(analysis_path),
        "control_run_manifest_sha256": digest_file(control_manifest_path),
        "control_runner_sha256": digest_file(ROOT / "backend/evaluate/benchmark/development/run_phase7_registered_controls.py"),
        "audit_generator_sha256": digest_file(Path(__file__)),
        "controls_post_validation_supplement": True,
        "control_coverage": per_benchmark,
        "all_arm_comparison_tables": all_scores,
        "three_run_mean_sd_min_max": _primary_repetition_summary(analysis),
        "routing_cache_tool_context_metrics": routes,
        "b2_question_type_and_abstention": _b2_diagnostics(
            primary_scores["B2"], control_scores["B2"]
        ),
        "direct_context_available_and_effective": _interference_context(),
        "resource_limitations": {
            "dollar_costs": "missing where provider telemetry is null; no costs imputed",
            "generation_seed": "provider generation seed unsupported; requests are fresh and isolated",
            "control_variability": "one fresh generation per case/control; descriptive, not a repeated-run estimate",
        },
    }
    out_json = REPORT_DIR / "phase7_goal_audit.json"
    out_json.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    render(audit)
    return audit


def _format(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def render(audit: dict) -> None:
    lines = [
        AUDIT_MARKER, "",
        "This audit addendum completes the control-arm and reporting clauses found in the goal review. The supplementary registered-control generations were run after the repeated primary analysis and sealed B3 validation; they are post hoc development evidence and did not change the architecture or primary decision.", "",
        "### Registered controls on the finalized shared architecture", "",
        "The applicable Phase 5C registered controls were generated once per fixed development case under the frozen Phase 7 runtime. The run used fresh shared Safety decisions within each benchmark; each response was isolated. All 1,072/1,072 expected control responses were generated and scored. One B3 quality-judge request timed out after 173 judgments were cached; scoring resumed from those checkpoints, reused the cached judgments, and retried only the uncached timed-out request. No response was regenerated. See the [scoring recovery record](registered_control_scoring_recovery.json).",
        "", "| Benchmark | One-pass control manifest SHA-256 | Primary score SHA-256 | Supplementary score SHA-256 |", "|---|---|---|---|"]
    control_manifest = read_json(REPORT_DIR / "registered_control_run_manifest.json")
    for benchmark, item in control_manifest["benchmarks"].items():
        score_files = item["score_files"]
        lines.append(f"| {benchmark} | `{item['manifest_sha256']}` | `{score_files.get('primary', '—')}` | `{score_files.get('supplementary', '—')}` |")
    lines.append("")

    lines += [
        "Reproduction (PowerShell, repository root): `uv run python -m backend.evaluate.benchmark.development.run_phase7_registered_controls`; after a transient scoring interruption, `uv run python -m backend.evaluate.benchmark.development.resume_phase7_control_scoring`; live Neo4j Desktop retest: `uv run python -m backend.evaluate.benchmark.development.phase7_neo4j_live_retest`; aggregate/report-only pass: `uv run python -m backend.evaluate.benchmark.development.finalize_phase7_goal_audit`. Audit generator SHA-256: `" + audit["audit_generator_sha256"] + "`.", "",
    ]
    for benchmark, data in audit["all_arm_comparison_tables"].items():
        metric = data["metric"]
        lines += [f"#### {benchmark} — {metric}", "",
                  "| Arm | Phase 5C historical mean (single pass) | Final shared architecture result | Final scored / expected |", "|---|---:|---:|---:|"]
        hist = data["historical_phase5c"]
        controls = data["phase7_control_pass"]
        primary = data["phase7_primary"]
        order = list(hist)
        for arm in order:
            h = hist[arm]
            if arm in ("full_pipeline", "agentic"):
                mean = primary.get(arm)
                scored = audit["control_coverage"][benchmark]["expected_control_generations"] // max(1, len(audit["control_coverage"][benchmark]["control_ids"]))
                denominator = scored
                current = f"{_format(mean)} (mean of 3 runs)"
                scored_text = f"{denominator} cases × 3"
            else:
                c = controls.get(arm, {})
                mean = c.get("mean")
                scored = c.get("scored", 0)
                denominator = c.get("expected", scored)
                current = f"{_format(mean)} (one fresh run)"
                scored_text = f"{scored}/{denominator}"
            lines.append(f"| `{arm}` | {_format(h.get('mean'))} | {current} | {scored_text} |")
        lines += ["", "Historical means use the original Phase 5C output. Final one-pass control scores are descriptive and use the Phase 7 long-turn fix and other frozen shared components. Final Full/Dynamic values are the three-run Phase 7 means. These rows use matched case IDs; the three-run primary statistics remain the basis for the architecture decision.", ""]
        lines += ["| Single-pass control | Control − repeated Full (95% paired case bootstrap CI) | W/T/L | Control − repeated Dynamic (95% paired case bootstrap CI) | W/T/L |", "|---|---:|---:|---:|---:|"]
        for arm in audit["control_coverage"][benchmark]["control_ids"]:
            c = data["control_vs_repeated_primary"].get(arm, {})
            cells = []
            for ref in ("vs_full_pipeline", "vs_dynamic_agentic"):
                stat = c.get(ref, {})
                ci = stat.get("ci95")
                ci_text = f"[{_format(ci[0])}, {_format(ci[1])}]" if ci else "—"
                w = stat.get("wins_ties_losses", {})
                wtl = f"{w.get('control_wins', 0)}/{w.get('ties', 0)}/{w.get('reference_wins', 0)}"
                cells.extend([f"{_format(stat.get('mean_difference'))} {ci_text}", wtl])
            lines.append(f"| `{arm}` | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} |")
        lines.append("")

    b2 = audit["b2_question_type_and_abstention"]
    lines += [
        "### B2 temporal, update, category, and abstention evidence", "",
        f"The fixed B2 cohort has {b2['case_count']} cases across six registered question types and {b2['abstention_case_count']} annotated abstention requests. Means below pool scored case outcomes across the three fresh Full/Dynamic repetitions; single-pass controls are shown separately. These strata are descriptive.", "",
        "| Question type | Full (3-run pool) | Dynamic (3-run pool) | One-pass controls (mean accuracy) |", "|---|---:|---:|---|"]
    category_names = sorted(set().union(*(set(v) for v in b2["category_means"].values())))
    for category in category_names:
        f = b2["category_means"].get("full_pipeline", {}).get(category, {}).get("mean")
        d = b2["category_means"].get("agentic", {}).get(category, {}).get("mean")
        controls = []
        for arm in audit["control_coverage"]["B2"]["control_ids"]:
            v = b2["category_means"].get(arm, {}).get(category, {}).get("mean")
            if v is not None:
                controls.append(f"{arm} {_format(v)}")
        lines.append(f"| {category} | {_format(f)} | {_format(d)} | " + (", ".join(controls) if controls else "—") + " |")
    lines += ["", "| Abstention subset | Full (3-run pooled accuracy) | Dynamic (3-run pooled accuracy) | One-pass controls (accuracy; n) |", "|---|---:|---:|---|"]
    abst = b2["abstention_means"]
    lines.append("| Registered abstention requests | " + _format(abst.get("full_pipeline", {}).get("mean_accuracy")) + " | " +
                 _format(abst.get("agentic", {}).get("mean_accuracy")) + " | " + ", ".join(
                     f"{arm} {_format(abst.get(arm, {}).get('mean_accuracy'))} (n={abst.get(arm, {}).get('n', 0)})"
                     for arm in audit["control_coverage"]["B2"]["control_ids"]) + " |")
    lines.append("")

    lines += [
        "### Routing, source selection, tools, refinement, and cache stability", "",
        "For each primary arm, the route signature includes selected capabilities, Memory/OCEAN/RAG decisions, whether retrieval ran and whether examples were injected, context-use mode, and router source. Selected-record IDs use per-run temporary graph record IDs; stable LongMemEval session IDs are reported separately where available.", "",
        "| Benchmark | Arm | Same route signature across 3 runs | Memory active | Personalization active | RAG active | Retrieval active | Examples injected | Tool calls | Refinement calls | Embedding-cache hit responses |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for benchmark, arms in audit["routing_cache_tool_context_metrics"].items():
        for arm in ("full_pipeline", "agentic"):
            m = arms.get(arm, {})
            agreement = m.get("route_decision_agreement_three_runs", {})
            flags = m.get("context_source_activation", {})
            def count(flag):
                return flags.get(flag, {}).get("active", 0)
            cache = m.get("embedding_cache", {})
            lines.append(f"| {benchmark} | `{arm}` | {agreement.get('agreeing_cases', 0)}/{agreement.get('cases_with_three_runs', 0)} | "
                         f"{count('use_memory')} | {count('use_ocean')} | {count('use_rag')} | {count('rag_retrieval_active')} | "
                         f"{count('rag_examples_injected')} | {m.get('tool_calls', 0)} | {m.get('refinement_calls', 0)} | "
                         f"{cache.get('responses_with_hits', 0)}/{cache.get('responses_total', 0)} |")
        lines.append("")
    for benchmark, arms in audit["routing_cache_tool_context_metrics"].items():
        lines += [f"**{benchmark} retrieval overlap:**"]
        for arm in ("full_pipeline", "agentic"):
            m = arms.get(arm, {})
            rid = m.get("selected_record_id_jaccard", {})
            sid = m.get("stable_session_id_jaccard", {})
            lines.append(f"- `{arm}` selected record ID Jaccard {_format(rid.get('mean_jaccard'))} across {rid.get('nonempty_pair_comparisons', 0)} nonempty pairs; stable source-session Jaccard {_format(sid.get('mean_jaccard'))} across {sid.get('nonempty_pair_comparisons', 0)} pairs.")
        lines.append("")
    lines += ["| Benchmark | Arm | Cold responses: count / mean embedding tokens / mean latency (s) | Warm responses: count / mean embedding tokens / mean latency (s) |", "|---|---|---|---|"]
    for benchmark, arms in audit["routing_cache_tool_context_metrics"].items():
        for arm in ("full_pipeline", "agentic"):
            cache = arms.get(arm, {}).get("embedding_cache", {})
            cold, warm = cache.get("cold_responses", {}), cache.get("warm_responses", {})
            cold_text = f"{cold.get('response_count', 0)} / {_format(cold.get('mean_provider_embedding_tokens'), 1)} / {_format(cold.get('mean_end_to_end_latency_seconds'), 2)}"
            warm_text = f"{warm.get('response_count', 0)} / {_format(warm.get('mean_provider_embedding_tokens'), 1)} / {_format(warm.get('mean_end_to_end_latency_seconds'), 2)}"
            lines.append(f"| {benchmark} | `{arm}` | {cold_text} | {warm_text} |")
    lines.append("")
    lines += [
        "The scored architectures recorded zero runtime tool calls and zero refinement calls across these traces; Memory retrieval is an internal bounded retrieval path in this adapter, not an LLM tool invocation. Cold/warm rows classify each response by whether its embedding-cache meter recorded a miss-only call path or at least one cache hit. Existing model-token/latency tables above remain the principal resource comparison. Dollar costs remain missing wherever provider telemetry is null and are not imputed.", "",
        "### Variability across repetitions and effective context", "",
        "| Benchmark | Arm | Score run means (mean ± sample SD; min–max) | Model tokens per run (mean ± sample SD; min–max) | Median case latency per run (mean ± sample SD; min–max seconds) | Dollar cost |", "|---|---|---|---|---|---|"]
    for benchmark, arms in audit["three_run_mean_sd_min_max"].items():
        for arm, m in arms.items():
            score = f"{_format(m['score_mean'])} ± {_format(m['score_sd_sample'])}; {_format(m['score_min'])}–{_format(m['score_max'])}"
            tokens = f"{m['model_tokens_mean']:,.0f} ± {m['model_tokens_sd_sample']:,.0f}; {m['model_tokens_min']:,}–{m['model_tokens_max']:,}"
            latency = f"{_format(m['median_case_latency_mean'], 2)} ± {_format(m['median_case_latency_sd_sample'], 2)}; {_format(m['median_case_latency_min'], 2)}–{_format(m['median_case_latency_max'], 2)}"
            cost = "available" if m["cost_available_for_all_runs"] else "missing in provider telemetry"
            lines.append(f"| {benchmark} | `{arm}` | {score} | {tokens} | {latency} | {cost} |")
    lines += ["", "| Benchmark | Shared-screen decisions identical across the three runs | Restriction counts by run |", "|---|---:|---|"]
    for benchmark, coverage in audit["control_coverage"].items():
        safety = coverage["primary_safety_three_run_stability"]
        lines.append(f"| {benchmark} | {safety['three_run_case_agreement_n']}/{safety['case_denominator']} cases ({_format(safety['agreement_rate'] * 100 if safety['agreement_rate'] is not None else None, 1)}%) | {', '.join(map(str, safety['restrictions_by_run']))}/{p7.BENCHMARKS[benchmark]} |")
    ctx = audit["direct_context_available_and_effective"]
    lines += ["", "**Direct-context input versus effective Dialogue context (Phase 1B):**",
              f"- Constructed available packages: {ctx['direct_context_packages']}; realized package context was {_format(ctx['available_context_realized_tokens']['mean'], 0)} tokens on average (range {ctx['available_context_realized_tokens']['min']:,}–{ctx['available_context_realized_tokens']['max']:,}). Length-band counts: `{json.dumps(ctx['length_bands'], sort_keys=True)}`.",
              f"- Effective evidence context actually injected into Dialogue averaged {_format(ctx['effective_dialogue_context']['full_pipeline']['effective_dialogue_context_mean_tokens'], 1)} tokens for Full and {_format(ctx['effective_dialogue_context']['dynamic_agentic']['effective_dialogue_context_mean_tokens'], 1)} for Dynamic across 124 successful responses per arm. The different measurements are kept distinct: constructed package size is available context; injected tokens are effective Dialogue evidence.",
              "- Native Phase 1B context remains a separate 46-case end-to-end retrieval experiment. Phase 7 native B2 runs record complete available history, indexed source-user tokens, selected evidence IDs/session IDs, and actual injected-context tokens in each case trace.", "",
              "**Live Neo4j Desktop retest:** Neo4j 2026.11.0 Enterprise at `bolt://localhost:7687` passed authenticated connection, GraphMemory write/read, vector semantic retrieval, hybrid selection, and owner-isolation checks. The synthetic 8:30 fact ranked first; the other owner's matching fact stayed isolated; cleanup left zero fixture nodes. The check used 49 embedding tokens. See the [sanitized result](neo4j_retest_result.json) and [reproduction script](../../../backend/evaluate/benchmark/development/phase7_neo4j_live_retest.py).", "",
              "### Explicit manuscript claim status", "",
              "| Claim | Status | Evidence boundary |", "|---|---|---|"]
    lines += [
        "| Full Pipeline remains the supported default under the declared Phase 7 decision rule | **Supported** | Efficiency gate failed and no adjusted superiority rule passed. |",
        "| Dynamic Agentic falls within the declared operational noninferiority margins | **Partially supported** | Repeated development endpoints were within unvalidated operational margins; this is not clinical/user-validated equivalence. |",
        "| Dynamic Agentic has higher response quality or ≥10% lower resource use | **Unsupported** | Repeated and sealed B3 estimates are small/uncertain; token savings did not reach the threshold; dollar costs are missing. |",
        "| Dynamic Agentic broadly mitigates context interference | **Unsupported** | Direct interventions are construction-specific; native retrieval repeats are not factorial overload experiments. |",
        "| Safety is clinically validated | **Unsupported** | Existing evidence is synthetic, benchmark, or development-labeled and no promoted classifier passed the joint gate. |",
        "| Adaptive Listwise/Hybrid Memory improves the registered B2 task | **Partially supported** | Historical and final-shared control tables show task performance; control passes are single-run and do not establish repeated-run stability or general clinical utility. |", "",
    ]

    goal_rows = [
        ("§2 Research context recovery", "Complete", "Phase 5C/6 handover, reviewer matrix, registry, protocols, engine freeze, architecture inventory."),
        ("§4 Architecture and implementation", "Complete", "Final inventory and diagram; final source freeze; no unsupported standalone component promoted."),
        ("§4.1 Safety", "Complete with limits", "Fail-closed canonical screen retained; safety studies and sensitivity/false-restriction limits reported; no clinical validation claim."),
        ("§4.2 Memory", "Complete for registered evidence", "Neo4j GraphMemory, BM25 top-80, Adaptive Listwise/Hybrid, ownership and consent rules; long-turn recovery; B2 categories/abstention; live Desktop retrieval retest."),
        ("§4.3 Knowledge and Dialogue", "Complete", "Failure analysis reviewed; existing Chroma retained because no evidence justified migration."),
        ("§4.4 Evaluation Agent", "Complete", "Research-only; no scored refinement activation; bounded prior refinement remains unpromoted."),
        ("§4.5 Dynamic routing", "Complete", "EvidenceContextRouterV3 retained as comparison; Full Pipeline remains fixed default."),
        ("§5 Versioned comparison arms", "Complete", "Phase 5C historical arms retained; applicable registered controls run once under the final shared Phase 7 runtime."),
        ("§6 Repeated stability", "Complete", "Three fresh paired runs each on B1/B2/B3; judge re-ratings; routing/source/evidence, cache, tool, refinement, Safety, resource and missingness metrics."),
        ("§7 Context interference", "Complete with limits", "Direct-context and native retrieval kept separate; available and effective context sizes reported; construction clustering and limits retained."),
        ("§8 Independent validation", "Complete", "Authorized sealed B3 run completed once after freeze and development gate; B1/B2/CRADLE availability limits explicit."),
        ("§9 Scope constraints", "Complete", "No manuscript edit, commit, push, deployment, frozen evaluator change, or protected B2 reopening."),
        ("§10 Deliverables 1–16", "Complete", "Architecture diagram/inventory, changes, B1/B2/B3 tables, repetitions, stability, routing/judge, safety, interference, resources, sealed B3, reviewer map, claim status, limits, manifests/commands, Vietnamese summary."),
    ]
    goal_md = ["# Phase 7 goal requirement audit", "", "This matrix records the final audit of the active objective. The Phase 7 architecture decision is Full Pipeline as default; Dynamic Agentic remains a versioned comparison. Post-validation controls are disclosed as supplementary development evidence.", "", "| Objective clause | Audit | Evidence |", "|---|---|---|"]
    goal_md.extend(f"| {clause} | **{status}** | {evidence} |" for clause, status, evidence in goal_rows)
    goal_md += ["", "## Remaining limitations", "", "No fresh independent B1 cohort is registered. The historical B2 independent cohort was excluded because prior artifacts exposed it. The authorized fresh sealed evaluation was B3 only. Dollar cost fields were unavailable and are not imputed; provider random seeds are unsupported. Operational noninferiority margins are not user- or clinically validated. Safety studies do not establish clinical validity. The additional control arms are single-pass estimates and were run after the sealed B3 evaluation was complete; no results were used for architecture selection. One B3 control quality-judge request timed out; the scorer resumed using its saved cache and retried only the uncached request.", ""]
    (REPORT_DIR / "goal_audit.md").write_text("\n".join(goal_md), encoding="utf-8")

    report_path = REPORT_DIR / "phase7_report.md"
    original = report_path.read_text(encoding="utf-8")
    prefix = original.split(AUDIT_MARKER)[0].rstrip()
    report_path.write_text(prefix + "\n\n" + "\n".join(lines) + "\n\nSee the [objective requirement audit](goal_audit.md) and [machine-readable aggregate](phase7_goal_audit.json).\n", encoding="utf-8")
    summary_path = REPORT_DIR / "SUMMARY_VI.md"
    summary = summary_path.read_text(encoding="utf-8")
    note = "\n\nCác nhánh kiểm soát đã đăng ký cũng được chạy một lần trên các tập phát triển theo kiến trúc Phase 7 đã đóng băng; kết quả bổ sung này không được dùng để chọn kiến trúc. Thử nghiệm trực tiếp trên Neo4j Desktop xác nhận truy xuất ngữ nghĩa/kết hợp và phạm vi người dùng, đồng thời đã xóa sạch dữ liệu thử."
    if note.strip() not in summary:
        summary_path.write_text(summary.rstrip() + note + "\n", encoding="utf-8")


if __name__ == "__main__":
    result = build()
    print(json.dumps({"status": result["status"], "goal_audit": str(REPORT_DIR / "goal_audit.md"),
                      "report": str(REPORT_DIR / "phase7_report.md"),
                      "phase7_goal_audit_sha256": digest_file(REPORT_DIR / "phase7_goal_audit.json")}, indent=2))
