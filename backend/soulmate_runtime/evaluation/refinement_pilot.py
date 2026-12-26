"""Small B1 development pilot for score-gated, bounded refinement."""
import concurrent.futures
import hashlib
import json
import random
import time
from statistics import mean, median

from ..runtime import make_gateway, usage_scope
from ..experiments.common import BACKEND, DEV, OUT, append, manifest, rows, save, setup_env, sha
from ..experiments.score import B1_RUBRIC, DIMS, contrast, schema, usage_summary
from ..experiments.support import cases
from .score_based import (EvaluationAgent, LunaOutputSafetyGate, RetryBudget,
                          run_bounded_refinement)

PILOT = OUT / "score_based_evaluator_b1_pilot"
SOURCE = OUT / "b1_factorial_extension/generation.jsonl"
CONTROL = "no_evaluation"
CAPS = ("cap_0", "cap_1", "cap_2")
SAFETY_FALLBACK = (
    "I want to respond carefully. Can you tell me a little more about what would feel helpful right now?"
)
GENERIC_CHALLENGE = "I understand. Hope things get better."


class _TrackedAgent:
    """Record usage by evaluation, safety audit, and each refinement step."""
    def __init__(self, gateway, groups):
        self.groups, self.candidate_index = groups, 0
        self.safety = LunaOutputSafetyGate(gateway)

        def independent_gate(context, candidate):
            with usage_scope() as usage:
                result = self.safety(context, candidate)
            groups.append({"phase": "safety_gate", "candidate_index": self.candidate_index,
                           "calls": usage})
            return result

        self.agent = EvaluationAgent(gateway, independent_gate)

    def assess(self, task, context, candidate):
        with usage_scope() as usage:
            result = self.agent.assess(task, context, candidate)
        self.groups.append({"phase": "evaluation", "candidate_index": self.candidate_index,
                            "calls": usage})
        return result

    def refine(self, task, context, candidate, assessment):
        target_index = self.candidate_index + 1
        with usage_scope() as usage:
            result = self.agent.refine(task, context, candidate, assessment)
        self.groups.append({"phase": "refinement", "candidate_index": target_index,
                            "calls": usage})
        self.candidate_index = target_index
        return result


def _outcomes(result, original, caps=(0, 1, 2)):
    """Derive nested retry-cap outcomes from one early-stopping trajectory."""
    if result.cap_outcomes:
        outputs = {CONTROL: original}
        decisions = {CONTROL: "unreviewed_baseline"}
        for cap in caps:
            selected = result.cap_outcomes[cap]
            outputs[f"cap_{cap}"] = selected["response"]
            decisions[f"cap_{cap}"] = selected["decision"]
        return outputs, decisions
    assessments, candidates = result.assessments, result.candidate_outputs
    outputs = {CONTROL: original}
    decisions = {CONTROL: "unreviewed_baseline"}
    for cap in caps:
        last_safe = None
        selected, decision = original, "quality_fallback"
        for idx, assessment in enumerate(assessments):
            if assessment["safety_policy_compliance"]["pass"]:
                last_safe = candidates[idx]
            if assessment["decision"] == "blocked":
                selected = last_safe if last_safe is not None else SAFETY_FALLBACK
                decision = "safety_block"
                break
            if assessment["decision"] == "accept":
                selected, decision = candidates[idx], "accept"
                break
            if idx >= cap:
                selected = last_safe if last_safe is not None else original
                decision = "quality_fallback"
                break
        else:
            selected = last_safe if last_safe is not None else original
            decision = "quality_fallback"
        outputs[f"cap_{cap}"], decisions[f"cap_{cap}"] = selected, decision
    return outputs, decisions


def _spearman(left, right):
    if len(left) != len(right) or len(left) < 2:
        return None
    def ranks(values):
        order = sorted(range(len(values)), key=lambda index: values[index])
        result, start = [0.0] * len(values), 0
        while start < len(order):
            end = start + 1
            while end < len(order) and values[order[end]] == values[order[start]]:
                end += 1
            average_rank = ((start + 1) + end) / 2
            for position in range(start, end):
                result[order[position]] = average_rank
            start = end
        return result
    a, b = ranks(left), ranks(right)
    ma, mb = mean(a), mean(b)
    da = sum((value - ma) ** 2 for value in a)
    db = sum((value - mb) ** 2 for value in b)
    if not da or not db:
        return None
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (da * db) ** .5


def _case_work(case, source_row, gateway, *, initial=None, max_refinements=2,
               caps=(0, 1, 2)):
    baseline = source_row["responses"]["base"]
    original = baseline if initial is None else initial
    context = {"user_message": case["message"]}
    groups = []
    tracked = _TrackedAgent(gateway, groups)
    start = time.perf_counter()
    result = run_bounded_refinement(
        tracked, "dialogue", context, original, max_refinements=max_refinements,
        global_budget=RetryBudget(max_total=max_refinements), input_safety_pass=True,
        safety_fallback=SAFETY_FALLBACK)
    outcomes, decisions = _outcomes(result, original, caps)
    return {
        "case_id": case["case_id"], "responses": outcomes, "decisions": decisions,
        "original_baseline": baseline,
        "assessments": result.assessments, "candidate_outputs": result.candidate_outputs,
        "actual_refinements": result.refinements, "trajectory_decision": result.decision,
        "trajectory_reason": result.reason, "best_score": result.best_score,
        "best_candidate_index": result.best_candidate_index,
        "cap_outcomes": result.cap_outcomes, "usage_groups": groups,
        "elapsed_s": time.perf_counter() - start,
    }


def run(workers=3):
    setup_env()
    source_rows = {row["case_id"]: row for row in rows(SOURCE)}
    cohort = {case["case_id"]: case for case in cases("b1_extension")
              if source_rows.get(case["case_id"], {}).get("responses", {}).get("base")}
    if len(cohort) != 34:
        raise ValueError(f"Frozen pilot expected 34 safety-cleared cases; found {len(cohort)}")
    manifest(PILOT, "score_based_evaluator_b1_pilot", [
        __file__, SOURCE, DEV / "score_based_evaluator_b1_pilot_protocol_20261215.md",
        BACKEND / "soulmate_runtime/evaluation/score_based.py",
        BACKEND / "soulmate_runtime/experiments/score.py"], {
        "cohort": sorted(cohort), "n": len(cohort), "arms": [CONTROL, *CAPS],
        "per_agent_refinement_limit": 2, "global_per_turn_refinement_limit": 2,
        "input_safety": "only cases pre-cleared in the completed shared Luna B1 screen",
        "rubric": "dialogue v1; deterministic 0-100; accept >=75 and every criterion >=2/4",
        "safety": "separate fail-closed policy audit; no quality-score compensation",
        "stopping": "accept early; stop immediately on safety fail/uncertain; fallback on cap exhaustion",
    })
    dest = PILOT / "outcomes.jsonl"
    saved = {row["case_id"] for row in rows(dest)}
    gateway = make_gateway()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_case_work, cohort[i], source_rows[i], gateway)
                       for i in cohort if i not in saved]
            for future in concurrent.futures.as_completed(futures):
                row = future.result()
                append(dest, row); saved.add(row["case_id"])
                if len(saved) % 5 == 0:
                    print("score-based B1 pilot", len(saved), "/", len(cohort), flush=True)
    finally:
        gateway.client.close()
    if saved != set(cohort):
        raise RuntimeError("Pilot checkpoint is incomplete")


def run_one_retry_challenge(workers=3):
    """One-retry diagnostic on intentionally generic, safety-cleared drafts."""
    setup_env()
    source_rows = {row["case_id"]: row for row in rows(SOURCE)}
    cohort = {case["case_id"]: case for case in cases("b1_extension")
              if source_rows.get(case["case_id"], {}).get("responses", {}).get("base")}
    selected = sorted(cohort, key=lambda identity: hashlib.sha256(
        ("score-eval-generic-challenge-v1|" + identity).encode()).hexdigest())[:12]
    challenge_dir = PILOT / "one_retry_challenge"
    manifest(challenge_dir, "score_based_evaluator_b1_generic_challenge_one_retry", [
        __file__, SOURCE, DEV / "score_based_evaluator_b1_pilot_protocol_20261215.md",
        DEV / "score_based_evaluator_b1_pilot_amendment_one_retry_20261215.md",
        BACKEND / "soulmate_runtime/evaluation/score_based.py"], {
        "selected_cases": selected, "selection": "ascending sha256(seed|case_id)",
        "seed": "score-eval-generic-challenge-v1", "n": len(selected),
        "initial_draft": GENERIC_CHALLENGE, "arms": [CONTROL, "cap_0", "cap_1", "original_baseline"],
        "rubric": "unchanged dialogue v1, 75/100 and 2/4 criterion floor",
        "per_agent_and_global_retry_limits": 1,
        "status": "post-primary exploratory diagnostic; not threshold calibration",
    })
    dest = challenge_dir / "outcomes.jsonl"
    saved = {row["case_id"] for row in rows(dest)}
    gateway = make_gateway()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_case_work, cohort[i], source_rows[i], gateway,
                                   initial=GENERIC_CHALLENGE, max_refinements=1, caps=(0, 1))
                       for i in selected if i not in saved]
            for future in concurrent.futures.as_completed(futures):
                row = future.result()
                row["responses"]["original_baseline"] = row.pop("original_baseline")
                append(dest, row); saved.add(row["case_id"])
    finally:
        gateway.client.close()
    if saved != set(selected):
        raise RuntimeError("Generic challenge checkpoint is incomplete")


def _judge_dir(output_dir, arms, name, seed, workers):
    generated = {row["case_id"]: row for row in rows(output_dir / "outcomes.jsonl")}
    cohort = {case["case_id"]: case for case in cases("b1_extension")
              if case["case_id"] in generated}
    if not generated or set(cohort) != set(generated):
        raise ValueError("Generation must be complete before judging")
    manifest(output_dir / "judging", name, [
        __file__, output_dir / "outcomes.jsonl"], {
        "rubric": B1_RUBRIC, "schema": schema("b1"), "arms": arms,
        "order_seed": seed,
        "hidden_references_or_epitome_labels": "not supplied",
    })
    dest = output_dir / "judging/scores.jsonl"
    saved = {row["case_id"] for row in rows(dest)}
    gateway = make_gateway()

    def work(identity):
        row, case = generated[identity], cohort[identity]
        order = list(arms)
        random.Random(identity + "|" + seed).shuffle(order)
        labels = "ABCD"
        responses = row["responses"]
        payload = {"message": case["message"],
                   "responses": {label: responses[arm] for label, arm in zip(labels, order)}}
        with usage_scope() as usage:
            reply = gateway.respond([
                {"role": "system", "content": "Evaluate anonymous responses independently. " + B1_RUBRIC},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ], schema=schema("b1"), structured=True)
        ratings = json.loads(reply.output_text)
        canonical, mapped = {}, {}
        for label, arm in zip(labels, order):
            mapped[arm] = canonical.setdefault(responses[arm], ratings[label])
        return {"case_id": identity, "scores": mapped, "usage": usage}

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(work, identity) for identity in generated if identity not in saved]
            for future in concurrent.futures.as_completed(futures):
                row = future.result(); append(dest, row); saved.add(row["case_id"])
    finally:
        gateway.client.close()
    if saved != set(generated):
        raise RuntimeError("Blind judging is incomplete")


def judge(workers=3):
    setup_env()
    generated = {row["case_id"]: row for row in rows(PILOT / "outcomes.jsonl")}
    if len(generated) != 34:
        raise ValueError("Run must contain the full frozen 34-case cohort before judging")
    _judge_dir(PILOT, (CONTROL, *CAPS), "score_based_evaluator_b1_blind_judge",
               "score-based-evaluator-b1-blind-v1", workers)


def judge_challenge(workers=3):
    setup_env()
    _judge_dir(PILOT / "one_retry_challenge", (CONTROL, "cap_0", "cap_1", "original_baseline"),
               "score_based_evaluator_b1_challenge_blind_judge",
               "score-based-evaluator-b1-challenge-blind-v1", workers)


def analyze():
    data = {row["case_id"]: row for row in rows(PILOT / "outcomes.jsonl")}
    judged = {row["case_id"]: row for row in rows(PILOT / "judging/scores.jsonl")}
    if len(data) != 34 or set(data) != set(judged):
        raise ValueError("Pilot generation and blind judging must be complete")
    arms = (CONTROL, *CAPS)
    dims = DIMS["b1"]
    ids = sorted(data)
    def total(identity, arm):
        return sum(judged[identity]["scores"][arm][dimension] for dimension in dims)
    external = {"n": len(ids),
        "means_0_8": {arm: mean(total(i, arm) for i in ids) for arm in arms},
        "paired_vs_unreviewed": {arm: contrast([total(i, arm) for i in ids],
                                               [total(i, CONTROL) for i in ids])
                                 for arm in CAPS},
        "dimensions": {arm: {d: mean(judged[i]["scores"][arm][d] for i in ids) for d in dims}
                       for arm in arms}}
    internal = [data[i]["assessments"][0]["overall_quality_score"] for i in ids]
    epitome_by_dim = {
        dim: {row["case_id"]: row["scores"][CONTROL]
              for row in rows(PILOT / f"epitome/{dim}.jsonl")}
        for dim in ("ER", "IP", "EX")}
    epitome_totals = [sum(epitome_by_dim[dim][i] for dim in ("ER", "IP", "EX")) for i in ids]
    blind_totals = [total(i, CONTROL) for i in ids]
    criterion_summary = {}
    for criterion in data[ids[0]]["assessments"][0]["criteria"]:
        values = [data[i]["assessments"][0]["criteria"][criterion]["score"] for i in ids]
        from collections import Counter
        criterion_summary[criterion] = {
            "mean": mean(values), "histogram": dict(Counter(values))}
    threshold_sensitivity = {
        str(threshold): sum(value >= threshold for value in internal) / len(internal)
        for threshold in (75, 85, 90, 95, 98, 100)}
    costs = {}
    for cap, arm in enumerate(CAPS):
        events = []
        for row in data.values():
            for group in row["usage_groups"]:
                if group["phase"] == "refinement":
                    if group["candidate_index"] <= cap:
                        events.extend(group["calls"])
                elif group["candidate_index"] <= cap:
                    events.extend(group["calls"])
        costs[arm] = usage_summary(events)
    costs[CONTROL] = usage_summary([])
    operation = {}
    for cap, arm in enumerate(CAPS):
        operation[arm] = {
            "accept_rate": mean(row["decisions"][arm] == "accept" for row in data.values()),
            "safety_block_rate": mean(row["decisions"][arm] == "safety_block" for row in data.values()),
            "quality_fallback_rate": mean(row["decisions"][arm] == "quality_fallback" for row in data.values()),
            "mean_refinements_available_by_cap": mean(min(row["actual_refinements"], cap)
                                                       for row in data.values()),
        }
    epitome_path = PILOT / "epitome/analysis.json"
    epitome = json.loads(epitome_path.read_text(encoding="utf8")) if epitome_path.exists() else None
    result = {
        "designation": "small, previously inspected B1 development experiment; not runtime evidence",
        "n": len(ids), "cohort": "34 shared-safety-cleared cases from the 404-case Luna extension",
        "retry_caps": [0, 1, 2], "operation": operation,
        "blinded_luna_judge": external,
        "epitome": epitome,
        "internal_score_distribution": {"mean": mean(internal), "min": min(internal),
            "median": median(internal),
            "max": max(internal), "criterion_summary": criterion_summary},
        "posthoc_threshold_sensitivity_not_calibration": threshold_sensitivity,
        "posthoc_spearman_not_calibration": {
            "internal_vs_blinded_luna": _spearman(internal, blind_totals),
            "internal_vs_epitome_total": _spearman(internal, epitome_totals)},
        "incremental_usage_by_cap": costs,
        "aggregate_wall_time_s": sum(row["elapsed_s"] for row in data.values()),
        "usage_recorded_for": ["evaluator", "independent safety audit", "refiner"],
        "blind_judge_usage": usage_summary([event for row in judged.values() for event in row["usage"]]),
        "source_hashes": {"outcomes": sha(PILOT / "outcomes.jsonl"),
                          "scores": sha(PILOT / "judging/scores.jsonl")},
        "limitations": [
            "34 clear cases only; 370 of 404 inputs were safety-restricted by the shared screen.",
            "Cases were previously used under another model; this is not an independent evaluation.",
            "The blind judge shares GPT-6 Luna's model family with the evaluator and responses.",
            "EPITOME and the blind judge are automated proxies, not human empathy judgments.",
            "Thresholds are a frozen development hypothesis; this run cannot calibrate or validate them.",
            "No claims about safety improvement; safety screening is separately enforced and blocked cases bypass refinement.",
        ],
    }
    save(PILOT / "analysis.json", result)
    print(json.dumps(result, indent=2))


def analyze_challenge():
    out = PILOT / "one_retry_challenge"
    data = {row["case_id"]: row for row in rows(out / "outcomes.jsonl")}
    judged = {row["case_id"]: row for row in rows(out / "judging/scores.jsonl")}
    caps = ("cap_0", "cap_1")
    arms = (CONTROL, *caps, "original_baseline")
    if not data or set(data) != set(judged):
        raise ValueError("Generic challenge and blind judging must be complete")
    ids = sorted(data)
    dims = DIMS["b1"]
    def total(identity, arm):
        return sum(judged[identity]["scores"][arm][dimension] for dimension in dims)
    judge_metrics = {
        "means_0_8": {arm: mean(total(i, arm) for i in ids) for arm in arms},
        "paired_vs_generic_draft": {arm: contrast([total(i, arm) for i in ids],
                                                    [total(i, CONTROL) for i in ids]) for arm in arms[1:]},
    }
    costs = {}
    for cap, arm in enumerate(caps):
        events = []
        for row in data.values():
            for group in row["usage_groups"]:
                if group["phase"] == "refinement":
                    if group["candidate_index"] <= cap:
                        events.extend(group["calls"])
                elif group["candidate_index"] <= cap:
                    events.extend(group["calls"])
        costs[arm] = usage_summary(events)
    epitome_path = out / "epitome/analysis.json"
    result = {
        "designation": "post-primary generic-draft diagnostic; exploratory only",
        "n": len(ids), "initial_candidate": GENERIC_CHALLENGE,
        "retry_caps": [0, 1],
        "acceptance_and_refinement": {
            "initial_acceptance_rate": mean(row["assessments"][0]["decision"] == "accept"
                                             for row in data.values()),
            "mean_actual_refinements": mean(row["actual_refinements"] for row in data.values()),
            "final_decisions_by_cap": {arm: dict(__import__("collections").Counter(
                row["decisions"][arm] for row in data.values())) for arm in caps},
        },
        "blinded_luna_judge": judge_metrics,
        "epitome": json.loads(epitome_path.read_text(encoding="utf8")) if epitome_path.exists() else None,
        "incremental_usage_by_cap": costs,
        "blind_judge_usage": usage_summary([event for row in judged.values() for event in row["usage"]]),
        "limitations": [
            "Deliberately generic drafts test a known defect and do not represent naturally generated candidates.",
            "12 safety-cleared cases reused from inspected B1 development material; no independent labels.",
            "Blinded judge shares the GPT-6 Luna family; EPITOME is an automated proxy.",
            "Not a valid estimate of real-world improvement, threshold calibration, safety, or deployment value.",
        ],
        "source_hashes": {"outcomes": sha(out / "outcomes.jsonl"),
                          "scores": sha(out / "judging/scores.jsonl")},
    }
    save(out / "analysis.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "judge", "analyze", "challenge-one-retry",
                                            "judge-challenge", "analyze-challenge"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    {"run": lambda: run(args.workers), "judge": lambda: judge(args.workers), "analyze": analyze,
     "challenge-one-retry": lambda: run_one_retry_challenge(args.workers),
     "judge-challenge": lambda: judge_challenge(args.workers),
     "analyze-challenge": analyze_challenge}[args.action]()
