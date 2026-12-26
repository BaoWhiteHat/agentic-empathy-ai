"""Fresh matched B1 sweep for evidence-attributed score v3 and bounded refinement."""
import concurrent.futures
import json
import random
import time
from statistics import mean, median

from ..experiments.common import (BACKEND, BENCH, DEV, OUT, append, manifest, rows,
                                 save, setup_env, sha)
from ..experiments.score import B1_RUBRIC, DIMS, contrast, schema, usage_summary
from ..experiments.support import cases
from ..runtime import make_gateway, usage_scope
from .natural_sweep import _blind_schema, _latency_percentiles
from .score_based import EvaluationAgent, LunaOutputSafetyGate, RetryBudget, run_bounded_refinement

OUT_DIR = OUT / "score_based_evaluator_b1_natural_sweep_v3"
PILOT_SOURCE = OUT / "b1/generation.jsonl"
EXTENSION_SOURCE = OUT / "b1_factorial_extension/generation.jsonl"
ARMS = ("no_evaluation", "cap_0", "cap_1", "cap_2", "cap_3")
MAX_REFINEMENTS = 3
MIN_IMPROVEMENT = 5.0
SAFETY_FALLBACK = "I want to respond carefully. Can you tell me a little more about what would feel helpful right now?"


def cohort():
    """Join previously inspected natural cases, without benchmark labels or references."""
    case_map = {case["case_id"]: case for case in (*cases("b1"), *cases("b1_extension"))}
    pilot = {row["case_id"]: row for row in rows(PILOT_SOURCE)}
    extension = {row["case_id"]: row for row in rows(EXTENSION_SOURCE)}
    if set(pilot) & set(extension):
        raise ValueError("B1 pilot and extension case IDs must be disjoint")
    result = {}
    for identity, row in pilot.items():
        if row.get("arms"):
            result[identity] = {
                "case": case_map[identity], "baseline": row["arms"]["base"]["response"],
                "shared_usage": row.get("shared", []),
                "baseline_usage": row["arms"]["base"].get("usage", []), "source": "b1_pilot"}
    for identity, row in extension.items():
        if row.get("responses", {}).get("base"):
            usage = row.get("usage", {})
            result[identity] = {
                "case": case_map[identity], "baseline": row["responses"]["base"],
                "shared_usage": usage.get("shared", []),
                "baseline_usage": usage.get("base", []), "source": "b1_extension"}
    if len(result) != 67:
        raise ValueError(f"Frozen natural cohort expected 67 safety-cleared cases; found {len(result)}")
    return result


class _RecordedEvaluator:
    def __init__(self, gateway, events):
        self.gateway, self.events = gateway, events
        self.candidate_index = 0
        self.safety = LunaOutputSafetyGate(gateway)

        def independent_safety(context, candidate):
            start = time.perf_counter()
            with usage_scope() as usage:
                result = self.safety(context, candidate)
            self.events.append({"phase": "safety_gate", "candidate_index": self.candidate_index,
                                "calls": usage, "elapsed_s": time.perf_counter() - start})
            return result

        self.agent = EvaluationAgent(gateway, independent_safety)

    def assess(self, task, context, candidate):
        start = time.perf_counter()
        with usage_scope() as usage:
            result = self.agent.assess(task, context, candidate)
        self.events.append({"phase": "evaluation", "candidate_index": self.candidate_index,
                            "calls": usage, "elapsed_s": time.perf_counter() - start})
        return result

    def refine(self, task, context, candidate, assessment):
        next_index = self.candidate_index + 1
        start = time.perf_counter()
        with usage_scope() as usage:
            result = self.agent.refine(task, context, candidate, assessment)
        self.events.append({"phase": "refinement", "candidate_index": next_index,
                            "calls": usage, "elapsed_s": time.perf_counter() - start})
        self.candidate_index = next_index
        return result


def _work(identity, item, gateway):
    message, initial = item["case"]["message"], item["baseline"]
    # Only Dialogue is available in this B1 comparison. Upstream reactivation
    # is investigated with evidence-bearing coordination data separately.
    context = {"user_message": message, "available_components": ["dialogue"],
               "intermediate_evidence": {}}
    events, start = [], time.perf_counter()
    tracked = _RecordedEvaluator(gateway, events)
    result = run_bounded_refinement(
        tracked, "dialogue", context, initial, max_refinements=MAX_REFINEMENTS,
        global_budget=RetryBudget(max_total=MAX_REFINEMENTS, per_agent_limit=MAX_REFINEMENTS),
        input_safety_pass=True, safety_fallback=SAFETY_FALLBACK,
        minimum_improvement=MIN_IMPROVEMENT)
    responses = {"no_evaluation": initial}
    decisions = {"no_evaluation": "unreviewed_baseline"}
    for cap in range(MAX_REFINEMENTS + 1):
        selected = result.cap_outcomes[cap]
        responses[f"cap_{cap}"] = selected["response"]
        decisions[f"cap_{cap}"] = selected["decision"]
    return {
        "case_id": identity, "message": message, "source": item["source"],
        "responses": responses, "decisions": decisions,
        "baseline_usage": item["baseline_usage"], "shared_usage": item["shared_usage"],
        "assessments": result.assessments, "candidate_outputs": result.candidate_outputs,
        "actual_refinements": result.refinements, "trajectory_decision": result.decision,
        "stop_reason": result.reason, "best_score": result.best_score,
        "best_candidate_index": result.best_candidate_index,
        "cap_outcomes": result.cap_outcomes, "usage_groups": events,
        "full_trajectory_elapsed_s": time.perf_counter() - start,
    }


def run(workers=3):
    setup_env()
    data = cohort()
    protocol = DEV / "score_based_evaluator_b1_natural_sweep_v3_protocol_20261215.md"
    manifest(OUT_DIR, "score_based_evaluator_b1_natural_sweep_v3", [
        __file__, PILOT_SOURCE, EXTENSION_SOURCE, protocol,
        BACKEND / "soulmate_runtime/evaluation/score_based.py",
        BACKEND / "soulmate_runtime/evaluation/activation.py",
        BACKEND / "soulmate_runtime/experiments/score.py"], {
            "n": len(data), "case_ids": sorted(data), "arms": ARMS,
            "cohort_sources": {"b1_pilot": 33, "b1_extension": 34},
            "model": "gpt-6-luna", "reasoning_effort": "low",
            "rubric_version": "dialogue_v2_candidate_attribution_and_failure_diagnosis",
            "threshold": 80, "criterion_floor": 3,
            "mandatory_minimums": {"grounding": 3, "agency_and_preference": 3},
            "maximum_refinements_per_agent": MAX_REFINEMENTS,
            "global_turn_refinement_limit": MAX_REFINEMENTS,
            "minimum_meaningful_improvement": MIN_IMPROVEMENT,
            "trajectory": "central post-Dialogue evaluator; score-based adaptive zero-to-three Dialogue refinements; best verified retention",
            "safety": "previous shared input screen plus separate fail-closed output audit per candidate; crisis handling not included or delayed",
            "evaluator_inputs": "user message, current candidate, and empty intermediate evidence; only Dialogue is available",
            "runtime_activation": "not wired; all selected natural cases evaluated to isolate scoring/refinement",
            "common_cost_included": "recorded upstream/shared processing and original Dialogue generation included in total per-turn cost",
        })
    dest = OUT_DIR / "outcomes.jsonl"
    saved = {row["case_id"] for row in rows(dest)}
    gateway = make_gateway()
    wall_start = time.perf_counter()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_work, identity, item, gateway)
                       for identity, item in data.items() if identity not in saved]
            for future in concurrent.futures.as_completed(futures):
                row = future.result()
                errors = [call for group in row["usage_groups"] for call in group["calls"]
                          if call.get("kind", "").endswith("error")]
                append(dest, row)
                saved.add(row["case_id"])
                if len(saved) % 10 == 0:
                    print("natural evaluator v3", len(saved), "/", len(data), flush=True)
                if errors:
                    print("candidate fallback after provider error", row["case_id"], flush=True)
    finally:
        gateway.client.close()
    if saved != set(data):
        raise RuntimeError("Natural evaluator v3 sweep checkpoint is incomplete")
    save(OUT_DIR / "completion.json", {
        "n": len(saved), "experiment_wall_time_s": time.perf_counter() - wall_start,
        "outcomes_sha256": sha(dest)})


def _blind_judge_schema():
    base = schema("b1")["properties"]["A"]
    return {"type": "object", "properties": {label: base for label in "ABCDE"},
            "required": list("ABCDE"), "additionalProperties": False}


def judge(workers=3):
    setup_env()
    generated = {row["case_id"]: row for row in rows(OUT_DIR / "outcomes.jsonl")}
    if len(generated) != 67:
        raise ValueError("Natural v3 sweep must be complete before judging")
    dest = OUT_DIR / "judging/scores.jsonl"
    manifest(OUT_DIR / "judging", "score_based_evaluator_b1_natural_sweep_v3_blind_judge", [
        __file__, OUT_DIR / "outcomes.jsonl"], {
            "rubric": B1_RUBRIC, "schema": _blind_judge_schema(), "arms": ARMS,
            "shuffle_seed": "case_id|b1-natural-refinement-sweep-v3",
            "hidden_benchmark_labels_or_references": "not supplied"})
    saved = {row["case_id"] for row in rows(dest)}
    gateway = make_gateway()

    def score_one(identity, row):
        order = list(ARMS)
        random.Random(identity + "|b1-natural-refinement-sweep-v3").shuffle(order)
        labels = "ABCDE"
        payload = {"message": row["message"],
                   "responses": {label: row["responses"][arm] for label, arm in zip(labels, order)}}
        with usage_scope() as usage:
            result = gateway.respond([
                {"role": "system", "content": "Evaluate anonymous responses independently. " + B1_RUBRIC},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ], schema=_blind_judge_schema(), structured=True)
        rated = json.loads(result.output_text)
        mapped = {}
        for label, arm in zip(labels, order):
            response = row["responses"][arm]
            mapped[arm] = mapped.get(response, rated[label])
        return {"case_id": identity, "scores": mapped, "usage": usage}

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(score_one, identity, row) for identity, row in generated.items()
                       if identity not in saved]
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                append(dest, result)
                saved.add(result["case_id"])
    finally:
        gateway.client.close()
    if saved != set(generated):
        raise RuntimeError("Natural v3 blind judging is incomplete")


def analyze():
    data = {row["case_id"]: row for row in rows(OUT_DIR / "outcomes.jsonl")}
    judged = {row["case_id"]: row for row in rows(OUT_DIR / "judging/scores.jsonl")}
    if len(data) != 67 or set(data) != set(judged):
        raise ValueError("Natural v3 generation and judging must be complete")
    ids, dims = sorted(data), DIMS["b1"]

    def total(identity, arm):
        return sum(judged[identity]["scores"][arm][dimension] for dimension in dims)

    judge_metrics = {
        "n": len(ids), "means_0_8": {arm: mean(total(i, arm) for i in ids) for arm in ARMS},
        "paired_vs_unreviewed": {arm: contrast([total(i, arm) for i in ids],
                                                [total(i, "no_evaluation") for i in ids])
                                 for arm in ARMS[1:]},
        "dimensions": {arm: {dim: mean(judged[i]["scores"][arm][dim] for i in ids)
                             for dim in dims} for arm in ARMS},
    }
    epitome_path = OUT_DIR / "epitome/analysis.json"
    epitome = json.loads(epitome_path.read_text(encoding="utf8")) if epitome_path.exists() else None
    operation, incremental_cost, total_cost, latency = {}, {}, {}, {}
    for cap, arm in enumerate(ARMS[1:]):
        events, per_case_latency, total_events = [], [], []
        for row in data.values():
            turn_events = list(row["shared_usage"]) + list(row["baseline_usage"])
            extra_events, elapsed = [], sum(call.get("latency_s", 0.0) for call in turn_events)
            for group in row["usage_groups"]:
                if group["candidate_index"] <= cap:
                    extra_events.extend(group["calls"])
                    elapsed += sum(call.get("latency_s", 0.0) for call in group["calls"])
            events.extend(extra_events)
            total_events.extend(turn_events + extra_events)
            per_case_latency.append(elapsed)
        incremental_cost[arm] = usage_summary(events)
        total_cost[arm] = usage_summary(total_events)
        latency[arm] = _latency_percentiles(per_case_latency)
        operation[arm] = {
            "accept_rate": mean(row["decisions"][arm] == "accept" for row in data.values()),
            "best_safe_fallback_rate": mean(row["decisions"][arm] == "best_safe_fallback"
                                             for row in data.values()),
            "safety_fallback_rate": mean(row["decisions"][arm] == "safety_fallback"
                                          for row in data.values()),
            "mean_refinement_attempts": mean(min(row["actual_refinements"], cap)
                                               for row in data.values()),
            "stop_reasons": dict(__import__("collections").Counter(
                row["stop_reason"] for row in data.values())),
            "best_was_not_last_rate": mean(
                row["best_candidate_index"] is not None
                and row["best_candidate_index"] < len(row["candidate_outputs"]) - 1
                for row in data.values()),
        }
    no_eval_events = [event for row in data.values()
                      for event in list(row["shared_usage"]) + list(row["baseline_usage"])]
    total_cost["no_evaluation"] = usage_summary(no_eval_events)
    latency["no_evaluation"] = _latency_percentiles([
        sum(call.get("latency_s", 0.0) for call in list(row["shared_usage"]) + list(row["baseline_usage"]))
        for row in data.values()])
    initial = [row["assessments"][0]["overall_quality_score"]
               for row in data.values() if row["assessments"]]
    audit = [assessment.get("safety_policy_compliance", {})
             for row in data.values() for assessment in row["assessments"]]
    quote_stats = {}
    if initial:
        names = list(data[ids[0]]["assessments"][0]["criteria"])
        for name in names:
            entries = [assessment["criteria"][name] for row in data.values()
                       for assessment in row["assessments"]]
            eligible = [entry for entry in entries if entry["score_before_evidence_validation"] >= 3]
            quote_stats[name] = {
                "high_raw_score_count": len(eligible),
                "verified_candidate_quote_rate": mean(
                    entry["evidence_quote_valid"] is True for entry in eligible) if eligible else None,
                "mean_validated_score": mean(entry["score"] for entry in entries),
            }
    result = {
        "designation": "development-only natural B1 sweep; all cases previously inspected",
        "n": len(ids), "source_counts": {"b1_pilot": sum(row["source"] == "b1_pilot" for row in data.values()),
                                          "b1_extension": sum(row["source"] == "b1_extension" for row in data.values())},
        "retry_caps": [0, 1, 2, 3],
        "rubric": {"threshold": 80, "criterion_floor": 3, "minimum_improvement": MIN_IMPROVEMENT,
                   "candidate_quote_attribution": "explicit source plus normalized token span validation",
                   "diagnosis": "evidence-grounded component diagnosis; action allow-listed and context checked"},
        "initial_internal_score": {"n": len(initial), "mean": mean(initial), "min": min(initial),
                                   "median": median(initial), "max": max(initial)} if initial else {"n": 0},
        "evidence_validation": quote_stats,
        "operation": operation, "blind_luna_judge": judge_metrics, "epitome": epitome,
        "incremental_evaluator_refinement_usage": incremental_cost,
        "total_per_turn_usage_including_common_generation": total_cost,
        "per_turn_serial_api_latency_seconds_including_common_generation": latency,
        "actual_max_trajectory_wall_latency_seconds": _latency_percentiles(
            [row["full_trajectory_elapsed_s"] for row in data.values()]),
        "output_safety_audits": {"count": len(audit),
            "pass": sum(entry.get("pass") is True for entry in audit),
            "blocked_or_uncertain": sum(entry.get("pass") is not True for entry in audit)},
        "blind_judge_usage": usage_summary([event for row in judged.values() for event in row["usage"]]),
        "source_hashes": {"outcomes": sha(OUT_DIR / "outcomes.jsonl"),
                          "judging": sha(OUT_DIR / "judging/scores.jsonl")},
        "limitations": [
            "67 previously inspected safety-cleared B1 cases; not independent or human validation.",
            "The B1 cohort has no upstream agent evidence, so it tests Dialogue-only correction rather than reactivation.",
            "The blind judge shares the GPT-6 Luna family; EPITOME is a proxy and can disagree.",
            "Thresholds and five-point stopping rule remain uncalibrated hypotheses.",
            "This sweep cannot establish benefit for B2, B3, OCEAN, activation frequency, crisis response, or runtime integration.",
        ],
    }
    save(OUT_DIR / "analysis.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    import sys
    command = sys.argv[1] if len(sys.argv) > 1 else "run"
    {"run": run, "judge": judge, "analyze": analyze}[command]()
