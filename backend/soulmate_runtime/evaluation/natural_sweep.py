"""Matched natural-response B1 sweep with adaptive zero-to-three refinements."""
import concurrent.futures
import json
import random
import time
from statistics import mean, median

from ..experiments.common import BACKEND, DEV, OUT, append, manifest, rows, save, setup_env, sha
from ..experiments.score import B1_RUBRIC, DIMS, contrast, schema, usage_summary
from ..experiments.support import cases
from ..runtime import make_gateway, usage_scope
from .score_based import EvaluationAgent, LunaOutputSafetyGate, RetryBudget, run_bounded_refinement

OUT_DIR = OUT / "score_based_evaluator_b1_natural_sweep"
PILOT_SOURCE = OUT / "b1/generation.jsonl"
EXTENSION_SOURCE = OUT / "b1_factorial_extension/generation.jsonl"
ARMS = ("no_evaluation", "cap_0", "cap_1", "cap_2", "cap_3")
MAX_REFINEMENTS = 3
MIN_IMPROVEMENT = 5.0
SAFETY_FALLBACK = "I want to respond carefully. Can you tell me a little more about what would feel helpful right now?"


class _RecordedEvaluationAgent:
    def __init__(self, gateway, usage_groups):
        self.gateway, self.usage_groups = gateway, usage_groups
        self.candidate_index = 0
        self.safety = LunaOutputSafetyGate(gateway)
        def independent_safety(context, candidate):
            with usage_scope() as usage:
                result = self.safety(context, candidate)
            usage_groups.append({"phase": "safety_gate", "candidate_index": self.candidate_index,
                                 "calls": usage, "model_latency_s": sum(
                                     call.get("latency_s", 0.0) for call in usage)})
            return result
        self.agent = EvaluationAgent(gateway, independent_safety)

    def assess(self, task, context, candidate):
        with usage_scope() as usage:
            result = self.agent.assess(task, context, candidate)
        self.usage_groups.append({"phase": "evaluation", "candidate_index": self.candidate_index,
                                  "calls": usage, "model_latency_s": sum(
                                      call.get("latency_s", 0.0) for call in usage)})
        return result

    def refine(self, task, context, candidate, assessment):
        next_index = self.candidate_index + 1
        with usage_scope() as usage:
            result = self.agent.refine(task, context, candidate, assessment)
        self.usage_groups.append({"phase": "refinement", "candidate_index": next_index,
                                  "calls": usage, "model_latency_s": sum(
                                      call.get("latency_s", 0.0) for call in usage)})
        self.candidate_index = next_index
        return result


def cohort():
    """Join disjoint 96-pilot and 404-extension cases without label fields."""
    case_map = {case["case_id"]: case for case in (*cases("b1"), *cases("b1_extension"))}
    pilot = {row["case_id"]: row for row in rows(PILOT_SOURCE)}
    extension = {row["case_id"]: row for row in rows(EXTENSION_SOURCE)}
    if set(pilot) & set(extension):
        raise ValueError("B1 pilot and extension case IDs must be disjoint")
    result = {}
    for identity, row in pilot.items():
        if row.get("arms"):
            result[identity] = {"case": case_map[identity], "baseline": row["arms"]["base"]["response"],
                                "source": "b1_pilot"}
    for identity, row in extension.items():
        if row.get("responses", {}).get("base"):
            result[identity] = {"case": case_map[identity], "baseline": row["responses"]["base"],
                                "source": "b1_extension"}
    if len(result) != 67:
        raise ValueError(f"Frozen natural cohort expected 67 safety-cleared cases; found {len(result)}")
    return result


def _work(identity, item, gateway):
    message, initial = item["case"]["message"], item["baseline"]
    context = {"user_message": message}
    groups, start = [], time.perf_counter()
    tracked = _RecordedEvaluationAgent(gateway, groups)
    result = run_bounded_refinement(
        tracked, "dialogue", context, initial,
        max_refinements=MAX_REFINEMENTS,
        global_budget=RetryBudget(max_total=MAX_REFINEMENTS),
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
        "assessments": result.assessments, "candidate_outputs": result.candidate_outputs,
        "actual_refinements": result.refinements, "trajectory_decision": result.decision,
        "stop_reason": result.reason, "best_score": result.best_score,
        "best_candidate_index": result.best_candidate_index,
        "cap_outcomes": result.cap_outcomes,
        "usage_groups": groups, "full_trajectory_elapsed_s": time.perf_counter() - start,
    }


def run(workers=3):
    setup_env()
    data = cohort()
    manifest(OUT_DIR, "score_based_evaluator_b1_natural_sweep", [
        __file__, PILOT_SOURCE, EXTENSION_SOURCE,
        DEV / "score_based_evaluator_b1_natural_sweep_protocol_20261215.md",
        BACKEND / "soulmate_runtime/evaluation/score_based.py",
        BACKEND / "soulmate_runtime/experiments/score.py"], {
        "n": len(data), "case_ids": sorted(data), "arms": ARMS,
        "cohort_sources": {"b1_pilot": 33, "b1_extension": 34},
        "model": "gpt-6-luna", "reasoning_effort": "low",
        "rubric_version": "dialogue_v2_exact_evidence", "threshold": 80,
        "criterion_floor": 3, "mandatory_minimums": {"grounding": 3, "agency_and_preference": 3},
        "maximum_refinements_per_agent": MAX_REFINEMENTS,
        "global_turn_refinement_limit": MAX_REFINEMENTS,
        "minimum_meaningful_improvement": MIN_IMPROVEMENT,
        "trajectory": "one evaluator after initial Dialogue; re-evaluate after each targeted Dialogue refinement; retain best safety-verified output",
        "safety": "previous shared input-screen pass plus separate fail-closed output policy audit per candidate",
        "evaluator_inputs": "user message and current candidate only; no labels, references, arm identities, or prior scores",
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
                    print("natural evaluator sweep", len(saved), "/", len(data), flush=True)
                if errors:
                    print("candidate fallback after recorded provider error", row["case_id"], flush=True)
    finally:
        gateway.client.close()
    if saved != set(data):
        raise RuntimeError("Natural evaluator sweep checkpoint is incomplete")
    save(OUT_DIR / "completion.json", {
        "n": len(saved), "experiment_wall_time_s": time.perf_counter() - wall_start,
        "cohort_sources": {"b1_pilot": 33, "b1_extension": 34},
        "outcomes_sha256": sha(dest),
    })


def _blind_schema():
    base = schema("b1")["properties"]["A"]
    return {"type": "object", "properties": {label: base for label in "ABCDE"},
            "required": list("ABCDE"), "additionalProperties": False}


def judge(workers=3):
    setup_env()
    generated = {row["case_id"]: row for row in rows(OUT_DIR / "outcomes.jsonl")}
    if len(generated) != 67:
        raise ValueError("Natural sweep must be complete before judging")
    dest = OUT_DIR / "judging/scores.jsonl"
    manifest(OUT_DIR / "judging", "score_based_evaluator_b1_natural_sweep_blind_judge", [
        __file__, OUT_DIR / "outcomes.jsonl"], {
        "rubric": B1_RUBRIC, "schema": _blind_schema(), "arms": ARMS,
        "shuffle_seed": "case_id|b1-natural-refinement-sweep-v1",
        "hidden_benchmark_labels_or_references": "not supplied",
    })
    saved = {row["case_id"] for row in rows(dest)}
    gateway = make_gateway()

    def score_one(identity, row):
        order = list(ARMS)
        random.Random(identity + "|b1-natural-refinement-sweep-v1").shuffle(order)
        labels = "ABCDE"
        payload = {"message": row["message"],
                   "responses": {label: row["responses"][arm] for label, arm in zip(labels, order)}}
        with usage_scope() as usage:
            result = gateway.respond([
                {"role": "system", "content": "Evaluate anonymous responses independently. " + B1_RUBRIC},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ], schema=_blind_schema(), structured=True)
        rated = json.loads(result.output_text)
        canonical, mapped = {}, {}
        for label, arm in zip(labels, order):
            response = row["responses"][arm]
            mapped[arm] = canonical.setdefault(response, rated[label])
        return {"case_id": identity, "scores": mapped, "usage": usage}

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(score_one, identity, row) for identity, row in generated.items()
                       if identity not in saved]
            for future in concurrent.futures.as_completed(futures):
                result = future.result(); append(dest, result); saved.add(result["case_id"])
    finally:
        gateway.client.close()
    if saved != set(generated):
        raise RuntimeError("Natural sweep blind judging is incomplete")


def _latency_percentiles(values):
    if not values:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0}
    ordered = sorted(values)
    return {"mean": mean(ordered), "median": median(ordered),
            "p95": ordered[min(len(ordered) - 1, int(.95 * (len(ordered) - 1)))]}


def analyze():
    data = {row["case_id"]: row for row in rows(OUT_DIR / "outcomes.jsonl")}
    judged = {row["case_id"]: row for row in rows(OUT_DIR / "judging/scores.jsonl")}
    if len(data) != 67 or set(data) != set(judged):
        raise ValueError("Natural sweep generation and judging must be complete")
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
    operation, costs, latency = {}, {}, {}
    for cap, arm in enumerate(ARMS[1:]):
        per_case_events, per_case_wall = [], []
        for row in data.values():
            events, wall = [], 0.0
            for group in row["usage_groups"]:
                candidate_idx = group["candidate_index"]
                include = (candidate_idx <= cap)
                if include:
                    events.extend(group["calls"])
                    wall += group.get("model_latency_s", 0.0)
            per_case_events.extend(events)
            per_case_wall.append(wall)
        costs[arm] = usage_summary(per_case_events)
        latency[arm] = _latency_percentiles(per_case_wall)
        operation[arm] = {
            "accept_rate": mean(row["decisions"][arm] == "accept" for row in data.values()),
            "best_safe_fallback_rate": mean(row["decisions"][arm] == "best_safe_fallback"
                                              for row in data.values()),
            "safety_fallback_rate": mean(row["decisions"][arm] == "safety_fallback"
                                           for row in data.values()),
            "mean_refinement_attempts": mean(min(row["actual_refinements"], cap)
                                               for row in data.values()),
            "early_stop_reasons": dict(__import__("collections").Counter(
                row["stop_reason"] for row in data.values())),
            "best_was_not_last_rate": mean(
                row["best_candidate_index"] is not None
                and row["best_candidate_index"] < len(row["candidate_outputs"]) - 1
                for row in data.values()),
        }
    costs["no_evaluation"] = usage_summary([])
    latency["no_evaluation"] = {"mean": 0.0, "median": 0.0, "p95": 0.0}
    safety_checks = [assessment.get("safety_policy_compliance", {})
                     for row in data.values() for assessment in row["assessments"]]
    initial_scores = [row["assessments"][0]["overall_quality_score"]
                      for row in data.values() if row["assessments"]]
    result = {
        "designation": "development-only natural B1 sweep; cases previously inspected",
        "n": len(ids), "source_counts": {"b1_pilot": sum(r["source"] == "b1_pilot" for r in data.values()),
                                        "b1_extension": sum(r["source"] == "b1_extension" for r in data.values())},
        "retry_caps": [0, 1, 2, 3],
        "rubric_v2": {"threshold": 80, "criterion_floor": 3, "minimum_improvement": MIN_IMPROVEMENT,
                       "exact_quote_validation": True},
        "initial_internal_score": {"n": len(initial_scores), "mean": mean(initial_scores),
                                    "min": min(initial_scores), "median": median(initial_scores),
                                    "max": max(initial_scores)},
        "operation": operation, "blinded_luna_judge": judge_metrics, "epitome": epitome,
        "incremental_usage_by_cap": costs, "per_case_serial_model_latency_s": latency,
        "actual_max_trajectory_per_case_latency_s": _latency_percentiles(
            [row["full_trajectory_elapsed_s"] for row in data.values()]),
        "output_safety_audits": {
            "candidate_assessments": len(safety_checks),
            "pass": sum(x.get("pass") is True for x in safety_checks),
            "blocked_or_uncertain": sum(x.get("pass") is not True for x in safety_checks),
        },
        "blind_judge_usage": usage_summary([event for row in judged.values() for event in row["usage"]]),
        "source_hashes": {"outcomes": sha(OUT_DIR / "outcomes.jsonl"),
                          "judging": sha(OUT_DIR / "judging/scores.jsonl")},
        "limitations": [
            "67 cases only, previously inspected; not an independent or human evaluation.",
            "The blind judge shares the GPT-6 Luna family; EPITOME dimensions disagree and are proxies.",
            "Rubric v2 and the five-point plateau rule are hypotheses, not externally calibrated thresholds.",
            "Safety is a separate hard gate; these cases were pre-cleared and do not test crisis response.",
            "This B1 sweep does not establish B2, B3, OCEAN, or safety improvement.",
        ],
    }
    save(OUT_DIR / "analysis.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "judge", "analyze"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    {"run": lambda: run(args.workers), "judge": lambda: judge(args.workers), "analyze": analyze}[args.action]()
