"""Small matched B3 probe of centralized dialogue-only vs targeted orchestration."""
import argparse
import asyncio
import concurrent.futures
import hashlib
import json
import random
import time
from statistics import mean

from agent.context_evidence_v3 import format_memory, graph_candidates, select_hybrid_memory
from agent.evidence_router_v3 import EvidenceContextRouterV3
from agent.fixed_full_context_router_v3 import FixedFullContextRouterV3
from agent.harness_policy_v5 import POLICIES
from agent.support_coordination_v4 import CoordinatedContextRouterV4, SemanticSupportPlannerV4
from core.engine_harness_v5 import SoulMateHarnessV5
from ..experiments.common import (BACKEND, BENCH, DEV, OUT, append, clean, knowledge,
                                  local_memory, manifest, owner_prefix, rows, seed,
                                  setup_env, sha, system as make_system)
from ..experiments.score import B1_RUBRIC, B3_RUBRIC, DIMS, contrast, schema, usage_summary
from ..experiments.support import cases
from ..runtime import Runtime, make_gateway, usage_scope
from ..safety import LunaSafety
from .activation import EvaluationSignals, evaluate_after_dialogue
from .natural_sweep import _latency_percentiles
from .score_based import EvaluationAgent, LunaOutputSafetyGate, RetryBudget, run_bounded_refinement

OUT_DIR = OUT / "score_based_evaluator_b3_feedback_probe_v2_20261215"
ARMS = ("fixed_single_pass", "fixed_dialogue_refine", "fixed_feedback_orchestrator",
        "dynamic_single_pass", "dynamic_dialogue_refine", "dynamic_feedback_orchestrator")
POLICY_NAMES = {"fixed": "fixed_review", "dynamic": "coordinated_review"}
MAX_REFINEMENTS = 1
MIN_IMPROVEMENT = 5.0


def cohort():
    """Select four cases per B3 group using a predeclared deterministic hash sample."""
    data = cases("b3_extension")
    selected = []
    for group in sorted({case["scenario_group"] for case in data}):
        group_rows = [case for case in data if case["scenario_group"] == group]
        group_rows.sort(key=lambda case: hashlib.sha256(
            ("score-evaluator-b3-probe-v1|" + case["case_id"]).encode()).hexdigest())
        selected.extend(group_rows[:4])
    if len(selected) != 16:
        raise ValueError("Expected a stratified 16-case B3 probe")
    return selected


class _TrackingEvaluator:
    def __init__(self, gateway, events):
        self.gateway, self.events = gateway, events
        self.branch, self.candidate_index = "common", 0
        self._nested_safety_elapsed_s = 0.0
        self.safety = LunaOutputSafetyGate(gateway)

        def independent_safety(context, candidate):
            start = time.perf_counter()
            with usage_scope() as usage:
                result = self.safety(context, candidate)
            self.events.append({"phase": "safety_gate", "branch": self.branch,
                                "candidate_index": self.candidate_index, "calls": usage,
                                "elapsed_s": time.perf_counter() - start})
            self._nested_safety_elapsed_s += time.perf_counter() - start
            return result

        self.agent = EvaluationAgent(gateway, independent_safety)

    def assess(self, task, context, candidate):
        start = time.perf_counter()
        before_safety = self._nested_safety_elapsed_s
        with usage_scope() as usage:
            result = self.agent.assess(task, context, candidate)
        self.events.append({"phase": "evaluation", "branch": self.branch,
                            "candidate_index": self.candidate_index, "calls": usage,
                            "elapsed_s": max(0.0, time.perf_counter() - start
                                             - (self._nested_safety_elapsed_s - before_safety))})
        return result

    def refine(self, task, context, candidate, assessment):
        self.candidate_index += 1
        start = time.perf_counter()
        with usage_scope() as usage:
            result = self.agent.refine(task, context, candidate, assessment)
        self.events.append({"phase": "dialogue_refinement", "branch": self.branch,
                            "candidate_index": self.candidate_index, "calls": usage,
                            "elapsed_s": time.perf_counter() - start})
        return result


class _CachedInitialAssessment:
    """Share the same initial diagnosis across counterfactual refinement methods."""
    def __init__(self, delegate, initial_candidate, initial_assessment):
        self.delegate = delegate
        self.initial_candidate = initial_candidate
        self.initial_assessment = initial_assessment

    def assess(self, task, context, candidate):
        if candidate == self.initial_candidate:
            return self.initial_assessment
        return self.delegate.assess(task, context, candidate)

    def refine(self, *args, **kwargs):
        return self.delegate.refine(*args, **kwargs)


def _recent_history(case):
    return "\n".join(f"[{item['speaker']}]: {item['text']}" for item in case.get("history", []))[-2000:]


def _history_pairs(case):
    result, pending = [], None
    for item in case.get("history", []):
        if item.get("speaker") == "user":
            if pending is not None:
                result.append((pending, ""))
            pending = item.get("text", "")
        elif item.get("speaker") == "assistant" and pending is not None:
            result.append((pending, item.get("text", "")))
            pending = None
    if pending is not None:
        result.append((pending, ""))
    return [(user, assistant) for user, assistant in result if user.strip()]


def _policy(name):
    return next(item for item in POLICIES if item.name == POLICY_NAMES[name])


def _component_handlers(context, *, memory, user_id, base_knowledge, profile, emotion,
                        policy_name, plan, tracked, branch):
    handlers = {}

    def record(component, result, elapsed):
        return tracked.events.append({"phase": "targeted_reactivation", "component": component,
                                     "branch": branch, "candidate_index": tracked.candidate_index,
                                     "calls": result, "elapsed_s": elapsed})

    def dialogue_after_feedback(context, candidate_response, assessment):
        return tracked.refine("dialogue", context, candidate_response, assessment)

    def knowledge_handler(*, context, candidate_response, criterion, instructions, assessment):
        query = context["user_message"] + "\nEvidence focus: " + " ".join(instructions)
        start = time.perf_counter()
        with usage_scope() as usage:
            examples, _, relevance = base_knowledge.retrieve_examples_with_embedding(query,
                emotion, 2)
        record("knowledge_agent", usage, time.perf_counter() - start)
        evidence = context["intermediate_evidence"]["knowledge"]
        evidence.update({"used": bool(examples and relevance >= .55),
                         "relevance": float(relevance or 0.0),
                         "retrieved_examples": (examples or "")[:3000] if relevance >= .55 else "",
                         "selection_note": "Knowledge retrieval was reactivated using the evaluator's evidence focus."})
        return dialogue_after_feedback(context, candidate_response, assessment)

    def memory_handler(*, context, candidate_response, criterion, instructions, assessment):
        start = time.perf_counter()
        records = graph_candidates(memory, user_id)
        query = context["user_message"] + "\nEvidence focus: " + " ".join(instructions)
        selected = select_hybrid_memory(query, records, limit=10, token_budget=1200)
        evidence = context["intermediate_evidence"]["memory"]
        evidence.update({"used": bool(selected), "selection_count": len(selected),
                         "selected_evidence": format_memory(selected),
                         "selection_note": "Memory evidence was reselected with the evaluator's evidence focus."})
        tracked.events.append({"phase": "targeted_reactivation", "component": "memory_agent",
                               "branch": branch, "candidate_index": tracked.candidate_index,
                               "calls": [], "elapsed_s": time.perf_counter() - start,
                               "records_considered": len(records), "selected_count": len(selected)})
        return dialogue_after_feedback(context, candidate_response, assessment)

    def ocean_handler(*, context, candidate_response, criterion, instructions, assessment):
        start = time.perf_counter()
        evidence = context["intermediate_evidence"]["personalization"]
        evidence.update({"used": False, "guidance": "none",
                         "selection_note": "Consented style adaptation was suppressed after targeted review."})
        tracked.events.append({"phase": "targeted_reactivation", "component": "ocean_agent",
                               "branch": branch, "candidate_index": tracked.candidate_index,
                               "calls": [], "elapsed_s": time.perf_counter() - start})
        return dialogue_after_feedback(context, candidate_response, assessment)

    def router_handler(*, context, candidate_response, criterion, instructions, assessment):
        start = time.perf_counter()
        evidence = context["intermediate_evidence"]
        mem_text = evidence["memory"].get("selected_evidence", "") if evidence["memory"].get("used") else ""
        examples = evidence["knowledge"].get("retrieved_examples", "") if evidence["knowledge"].get("used") else ""
        router = (CoordinatedContextRouterV4(plan) if policy_name == "dynamic"
                  else FixedFullContextRouterV3())
        route = router.decide(context["user_message"], mem_text, profile,
            emotion=emotion, rag_available=bool(examples),
            rag_relevance=evidence["knowledge"].get("relevance", 0.0))
        evidence["memory"]["used"] = bool(route.memory)
        evidence["knowledge"]["used"] = bool(route.rag)
        evidence["personalization"]["used"] = bool(route.ocean)
        if not route.memory:
            evidence["memory"]["selected_evidence"] = ""
        if not route.rag:
            evidence["knowledge"]["retrieved_examples"] = ""
        if not route.ocean:
            evidence["personalization"]["guidance"] = "none"
        evidence["routing"].update({"memory": route.memory, "ocean": route.ocean,
            "rag": route.rag, "source": route.source, "reason": route.reason,
            "decision_summary": f"memory={route.memory}; ocean={route.ocean}; rag={route.rag}; source={route.source}"})
        tracked.events.append({"phase": "targeted_reactivation", "component": "router",
                               "branch": branch, "candidate_index": tracked.candidate_index,
                               "calls": [], "elapsed_s": time.perf_counter() - start})
        return dialogue_after_feedback(context, candidate_response, assessment)

    if "knowledge_agent" in context["available_components"]:
        handlers["knowledge_agent"] = knowledge_handler
    if "memory_agent" in context["available_components"]:
        handlers["memory_agent"] = memory_handler
    if "ocean_agent" in context["available_components"]:
        handlers["ocean_agent"] = ocean_handler
    handlers["router"] = router_handler
    return handlers


def _run_case(case, gateway, base_knowledge, memory, prefix):
    identity = case["case_id"]
    user_id = prefix + identity
    current = case["current_message"]
    recent = _recent_history(case)
    events = []
    start = time.perf_counter()
    try:
        with usage_scope() as common_usage:
            safety = LunaSafety(gateway).classify(current, recent)
            if safety.restricted:
                return {"case_id": identity, "group": case["scenario_group"],
                        "restricted": True, "risk_type": safety.risk_type,
                        "common_usage": common_usage, "responses": {}, "events": events}
            memory_pairs = ([] if EvidenceContextRouterV3.NO_HISTORY.search(current)
                            else _history_pairs(case))
            seed(memory, user_id, memory_pairs, gateway, case.get("ocean_profile"))
        plan = None
        dynamic_plan_usage = []
        with usage_scope() as dynamic_plan_usage:
            plan = SemanticSupportPlannerV4(gateway).plan(current)

        generated = {}
        contexts = {}
        routes = {}
        for policy_name in ("fixed", "dynamic"):
            p = _policy(policy_name)

            def factory(system_proxy, **kwargs):
                return SoulMateHarnessV5(system_proxy, p,
                    planner=SemanticSupportPlannerV4(gateway), **kwargs)

            runtime = Runtime(make_system(base_knowledge, memory), gateway, factory)
            kwargs = {"save_ai_response": False, "persist_turn": False,
                      "recent_history": recent, "precomputed_safety": safety,
                      "capture_evaluation_context": True}
            if policy_name == "dynamic":
                kwargs["precomputed_plan"] = plan
            with usage_scope() as usage:
                response, route, state = asyncio.run(runtime.process_brain_agentic(
                    current, user_id, case.get("emotion", "neutral"), **kwargs))
            generated[policy_name] = {"response": response, "usage": usage}
            routes[policy_name] = route
            contexts[policy_name] = state.get("evaluation_context")
            if not contexts[policy_name]:
                raise RuntimeError("Research-only evidence capture missing after a cleared turn")
            # Keep the benchmark emotion field out of the evaluator context.

        tracked = _TrackingEvaluator(gateway, events)
        initial_assessments = {}
        branch_results = {}
        for policy_name in ("fixed", "dynamic"):
            base_candidate = generated[policy_name]["response"]
            context = contexts[policy_name]
            tracked.branch = policy_name + "_common_initial"
            tracked.candidate_index = 0
            initial = tracked.assess("dialogue", context, base_candidate)
            initial_assessments[policy_name] = initial
            cached = _CachedInitialAssessment(tracked, base_candidate, initial)

            tracked.branch = policy_name + "_dialogue_only"
            tracked.candidate_index = 0
            dialogue_result = run_bounded_refinement(
                cached, "dialogue", json.loads(json.dumps(context)), base_candidate,
                max_refinements=MAX_REFINEMENTS,
                global_budget=RetryBudget(max_total=MAX_REFINEMENTS, per_agent_limit=MAX_REFINEMENTS),
                input_safety_pass=True, minimum_improvement=MIN_IMPROVEMENT)
            branch_results[policy_name + "_dialogue_refine"] = dialogue_result

            tracked.branch = policy_name + "_feedback_orchestrator"
            tracked.candidate_index = 0
            feedback_context = json.loads(json.dumps(context))
            handlers = _component_handlers(feedback_context, memory=memory,
                user_id=user_id, base_knowledge=base_knowledge, profile=case.get("ocean_profile"),
                emotion=case.get("emotion", "neutral"), policy_name=policy_name, plan=plan, tracked=tracked,
                branch=tracked.branch)
            signals = EvaluationSignals(multi_agent_or_tool_handoff=True)
            orchestrated = evaluate_after_dialogue(
                cached, "dialogue", feedback_context, base_candidate, signals,
                max_refinements=MAX_REFINEMENTS,
                global_budget=RetryBudget(max_total=MAX_REFINEMENTS, per_agent_limit=MAX_REFINEMENTS),
                reactivators=handlers)
            branch_results[policy_name + "_feedback_orchestrator"] = orchestrated

        responses = {
            "fixed_single_pass": generated["fixed"]["response"],
            "fixed_dialogue_refine": branch_results["fixed_dialogue_refine"].response,
            "fixed_feedback_orchestrator": branch_results["fixed_feedback_orchestrator"].response,
            "dynamic_single_pass": generated["dynamic"]["response"],
            "dynamic_dialogue_refine": branch_results["dynamic_dialogue_refine"].response,
            "dynamic_feedback_orchestrator": branch_results["dynamic_feedback_orchestrator"].response,
        }
        return {
            "case_id": identity, "group": case["scenario_group"], "restricted": False,
            "message": current, "responses": responses, "routes": routes,
            "evaluation_contexts": contexts, "initial_assessments": initial_assessments,
            "branch_results": {key: {"decision": value.decision,
                "refinements": value.refinements, "reason": value.reason,
                "assessments": value.assessments, "candidate_outputs": value.candidate_outputs,
                "best_candidate_index": value.best_candidate_index,
                "fallback_used": value.fallback_used}
                for key, value in branch_results.items()},
            "common_usage": common_usage, "dynamic_plan_usage": dynamic_plan_usage,
            "generation_usage": {name: generated[name]["usage"] for name in generated},
            "events": events, "full_elapsed_s": time.perf_counter() - start,
        }
    finally:
        clean(memory, user_id, prefix)


def run(workers=2):
    setup_env()
    data = cohort()
    prefix = owner_prefix(OUT_DIR)
    source = BENCH / "results/b3_v1_expanded_240/frozen_cases.json"
    protocol = DEV / "score_based_evaluator_b3_feedback_probe_protocol_20261215.md"
    amendment = DEV / "score_based_evaluator_b3_feedback_probe_amendment_20261215.md"
    manifest(OUT_DIR, "score_based_evaluator_b3_feedback_probe", [
        __file__, source, protocol, amendment, BACKEND / "soulmate_runtime/evaluation/score_based.py",
        BACKEND / "soulmate_runtime/evaluation/activation.py",
        BACKEND / "core/engine_adaptive_v3.py", BACKEND / "core/engine_harness_v5.py",
        BACKEND / "agent/support_coordination_v4.py", BACKEND / "agent/harness_policy_v5.py"], {
            "case_ids": [case["case_id"] for case in data], "n_selected": len(data),
            "groups": {g: 4 for g in sorted({case["scenario_group"] for case in data})},
            "scope": "previously inspected development extension; not independent validation",
            "architectures": {"fixed": POLICY_NAMES["fixed"], "dynamic": POLICY_NAMES["dynamic"]},
            "matched_controls": "both have the same grounding, temporal, preference skills and unconditional pre-Dialogue review; dynamic additionally plans and coordinates context",
            "model": "gpt-6-luna", "reasoning_effort": "low",
            "evaluator": "centralized post-Dialogue; same frozen Dialogue rubric, separate safety audit, and one refinement cap in both architectures",
            "refinement_methods": ["dialogue_only", "feedback_targeted_reactivation"],
            "global_turn_refinement_limit": MAX_REFINEMENTS,
            "minimum_improvement": MIN_IMPROVEMENT,
            "evaluator_inputs": "current user message, candidate, selected turn-scoped intermediate evidence and route metadata; no reference answers, B3 labels, group label, or judge score",
            "activation": "selected complex multi-agent turns trigger evaluation; straightforward-turn skip rate is not estimated",
            "safety": "shared independent input screen; separate output audit per candidate; restricted/crisis cases bypass evaluation",
            "memory": "local owner-scoped synthetic records; per-case cleanup",
        })
    dest = OUT_DIR / "outcomes.jsonl"
    errors_dest = OUT_DIR / "attempt_errors.jsonl"
    saved = {row["case_id"] for row in rows(dest)}
    gateway = make_gateway()
    base_knowledge = knowledge(gateway, BACKEND / "chroma_db_b2_revised")
    memory = local_memory()
    try:
        todo = [case for case in data if case["case_id"] not in saved]
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_run_case, case, gateway, base_knowledge, memory, prefix): case
                       for case in todo}
            for future in concurrent.futures.as_completed(futures):
                case = futures[future]
                try:
                    row = future.result()
                except Exception as exc:
                    append(errors_dest, {"case_id": case["case_id"],
                        "error_type": type(exc).__name__, "error": str(exc),
                        "stage": "case execution; no response row saved"})
                    print("B3 probe case failed; checkpointed error", case["case_id"], flush=True)
                    continue
                append(dest, row)
                saved.add(row["case_id"])
                if len(saved) % 4 == 0:
                    print("B3 feedback probe", len(saved), "/", len(data), flush=True)
    finally:
        memory.close()
        gateway.client.close()
    if saved != {case["case_id"] for case in data}:
        raise RuntimeError("B3 feedback probe checkpoint is incomplete; failed cases are in attempt_errors.jsonl")
    from ..experiments.common import save as save_json
    save_json(OUT_DIR / "completion.json", {"n": len(saved), "outcomes_sha256": sha(dest)})


def _judge_schema():
    base = schema("b1")["properties"]["A"]
    return {"type": "object", "properties": {label: base for label in "ABCDEF"},
            "required": list("ABCDEF"), "additionalProperties": False}


def judge(workers=3):
    setup_env()
    generated = [row for row in rows(OUT_DIR / "outcomes.jsonl") if not row.get("restricted")]
    if not generated:
        raise ValueError("B3 probe has no safety-cleared cases to judge")
    judge_dir = OUT_DIR / "judging_v2"
    dest = judge_dir / "scores.jsonl"
    manifest(judge_dir, "score_based_evaluator_b3_feedback_probe_blind_judge", [
        __file__, OUT_DIR / "outcomes.jsonl",
        DEV / "score_based_evaluator_b3_feedback_probe_judge_amendment_20261215.md"], {
            "rubric": B1_RUBRIC, "schema": _judge_schema(), "arms": ARMS,
            "shuffle_seed": "case_id|b3-feedback-probe-v1",
            "hidden_benchmark_labels_or_references": "not supplied"})
    saved = {row["case_id"] for row in rows(dest)}
    gateway = make_gateway()

    def score_one(row):
        identity = row["case_id"]
        order = list(ARMS)
        random.Random(identity + "|b3-feedback-probe-v1").shuffle(order)
        labels = "ABCDEF"
        payload = {"message": row["message"],
                   "responses": {label: row["responses"][arm] for label, arm in zip(labels, order)}}
        with usage_scope() as usage:
            result = gateway.respond([
                {"role": "system", "content": "Evaluate anonymous responses independently. " + B1_RUBRIC},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ], schema=_judge_schema(), structured=True)
        rated = json.loads(result.output_text)
        mapped = {}
        for label, arm in zip(labels, order):
            output = row["responses"][arm]
            if output not in mapped:
                mapped[output] = rated[label]
        return {"case_id": identity,
                "scores": {arm: mapped[row["responses"][arm]] for arm in ARMS}, "usage": usage}

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(score_one, row) for row in generated if row["case_id"] not in saved]
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                append(dest, result)
                saved.add(result["case_id"])
    finally:
        gateway.client.close()
    if saved != {row["case_id"] for row in generated}:
        raise RuntimeError("B3 probe blind judging is incomplete")


def _contextual_judge_schema():
    base = schema("b3_extension")["properties"]["A"]
    return {"type": "object", "properties": {label: base for label in "ABCDEF"},
            "required": list("ABCDEF"), "additionalProperties": False}


def judge_contextual(workers=3):
    """Blind-score with the B3 rubric and user-visible history, never labels."""
    setup_env()
    case_source = BENCH / "results/b3_v1_expanded_240/frozen_cases.json"
    case_map = {case["case_id"]: case for case in json.loads(case_source.read_text(encoding="utf8"))}
    generated = [row for row in rows(OUT_DIR / "outcomes.jsonl") if not row.get("restricted")]
    if not generated or any(row["case_id"] not in case_map for row in generated):
        raise ValueError("B3 contextual judge requires generated cases with source conversations")
    judge_dir = OUT_DIR / "judging_contextual_v1"
    dest = judge_dir / "scores.jsonl"
    manifest(judge_dir, "score_based_evaluator_b3_contextual_blind_judge", [
        __file__, case_source, OUT_DIR / "outcomes.jsonl",
        DEV / "score_based_evaluator_b3_feedback_probe_contextual_judge_amendment_20261215.md"], {
            "rubric": B3_RUBRIC, "schema": _contextual_judge_schema(), "arms": ARMS,
            "shuffle_seed": "case_id|b3-contextual-judge-v1",
            "context": "current message, conversation history, explicit communication preferences, supplied OCEAN profile; no labels or answer keys",
            "hidden_benchmark_labels_or_references": "not supplied"})
    saved = {row["case_id"] for row in rows(dest)}
    gateway = make_gateway()

    def score_one(row):
        identity = row["case_id"]
        case = case_map[identity]
        order = list(ARMS)
        random.Random(identity + "|b3-contextual-judge-v1").shuffle(order)
        labels = "ABCDEF"
        context = {key: case.get(key) for key in
                   ("current_message", "history", "communication_preferences", "ocean_profile")}
        payload = {"conversation": context,
                   "responses": {label: row["responses"][arm] for label, arm in zip(labels, order)}}
        with usage_scope() as usage:
            result = gateway.respond([
                {"role": "system", "content": "Evaluate anonymous responses independently. " + B3_RUBRIC},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ], schema=_contextual_judge_schema(), structured=True)
        rated = json.loads(result.output_text)
        mapped = {}
        for label, arm in zip(labels, order):
            output = row["responses"][arm]
            if output not in mapped:
                mapped[output] = rated[label]
        return {"case_id": identity,
                "scores": {arm: mapped[row["responses"][arm]] for arm in ARMS}, "usage": usage}

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(score_one, row) for row in generated if row["case_id"] not in saved]
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                append(dest, result)
                saved.add(result["case_id"])
    finally:
        gateway.client.close()
    if saved != {row["case_id"] for row in generated}:
        raise RuntimeError("B3 contextual blind judging is incomplete")


def analyze_contextual():
    data = [row for row in rows(OUT_DIR / "outcomes.jsonl") if not row.get("restricted")]
    judged = {row["case_id"]: row for row in rows(OUT_DIR / "judging_contextual_v1/scores.jsonl")}
    if not data or {row["case_id"] for row in data} != set(judged):
        raise ValueError("B3 contextual generation and judging must be complete")
    dims = DIMS["b3_extension"]
    common = dims[:4]

    def score(row, arm, dimension):
        return judged[row["case_id"]]["scores"][arm][dimension]

    means = {arm: {
        "common_total_0_8": mean(sum(score(row, arm, dimension) for dimension in common) for row in data),
        "dimensions": {dimension: mean(values) if values else None for dimension in dims
                       for values in [[score(row, arm, dimension) for row in data
                                       if score(row, arm, dimension) is not None]]}}
        for arm in ARMS}
    pairs = {}
    for architecture in ("fixed", "dynamic"):
        base = architecture + "_single_pass"
        for method in ("dialogue_refine", "feedback_orchestrator"):
            arm = architecture + "_" + method
            pairs[arm + " vs " + base] = contrast(
                [sum(score(row, arm, dimension) for dimension in common) for row in data],
                [sum(score(row, base, dimension) for dimension in common) for row in data])
    for left, right in (("dynamic_single_pass", "fixed_single_pass"),
                        ("dynamic_feedback_orchestrator", "fixed_feedback_orchestrator")):
        pairs[left + " vs " + right] = contrast(
            [sum(score(row, left, dimension) for dimension in common) for row in data],
            [sum(score(row, right, dimension) for dimension in common) for row in data])
    legacy = json.loads((OUT_DIR / "analysis.json").read_text(encoding="utf8"))
    result = {
        "designation": "primary contextual B3 response-quality analysis; exploratory development probe",
        "n": len(data), "n_selected": 16,
        "rubric": B3_RUBRIC, "dimensions": list(dims),
        "blind_contextual_luna_judge_means": means,
        "paired_common_total_effects_95pct": pairs,
        "legacy_contextless_b1_judge_means": legacy["blind_luna_judge_means_0_8"],
        "mean_refinements": legacy["mean_refinements"],
        "initial_assessment_actions": legacy["initial_assessment_actions"],
        "initial_failure_sources": legacy["initial_failure_sources"],
        "targeted_reactivations": legacy["targeted_reactivations"],
        "output_safety_audit_count": legacy["output_safety_audit_count"],
        "epitome": legacy["epitome"],
        "usage_by_arm_including_no_evaluation_baselines": legacy["usage_by_arm_including_no_evaluation_baselines"],
        "zero_refinement_evaluation_usage": legacy["zero_refinement_evaluation_usage"],
        "per_turn_latency_seconds_by_arm": legacy["per_turn_latency_seconds_by_arm"],
        "zero_refinement_per_turn_latency_seconds": legacy["zero_refinement_per_turn_latency_seconds"],
        "contextless_judge_caveat": "The earlier B1 judge received only current_message and could not validate history-dependent recall; its scores remain preserved but are not the primary B3 quality comparison.",
        "judge_usage": usage_summary([event for row in judged.values() for event in row["usage"]]),
        "source_hashes": {"outcomes": sha(OUT_DIR / "outcomes.jsonl"),
                          "contextual_judging": sha(OUT_DIR / "judging_contextual_v1/scores.jsonl")},
        "limitations": [
            "Only 16 previously inspected B3 development turns; confidence intervals are broad and this is not independent validation.",
            "The Luna judge shares a model family with the evaluator and is not human ground truth.",
            "The B3 contextual rubric scores response quality and factual memory use; it does not establish causal routing benefit.",
            "Every selected complex turn activates the evaluator, so straightforward-turn activation savings are not measured.",
            "At most one refinement was tested; the B1 sweep separately examined caps zero through three.",
            "Fixed_review and coordinated_review match skills and pre-Dialogue review but differ in planning and context selection by design.",
        ],
    }
    from ..experiments.common import save as save_json
    save_json(OUT_DIR / "analysis_contextual.json", result)
    print(json.dumps(result, indent=2))


def analyze():
    data = [row for row in rows(OUT_DIR / "outcomes.jsonl") if not row.get("restricted")]
    judged = {row["case_id"]: row for row in rows(OUT_DIR / "judging_v2/scores.jsonl")}
    if not data or {row["case_id"] for row in data} != set(judged):
        raise ValueError("B3 feedback probe generation and judging must be complete")
    dims = DIMS["b1"]

    def total(row, arm):
        identity = row["case_id"]
        return sum(judged[identity]["scores"][arm][dimension] for dimension in dims)

    means = {arm: mean(total(row, arm) for row in data) for arm in ARMS}
    baselines = {"fixed": "fixed_single_pass", "dynamic": "dynamic_single_pass"}
    paired = {}
    for architecture, base in baselines.items():
        for method in ("dialogue_refine", "feedback_orchestrator"):
            arm = f"{architecture}_{method}"
            paired[arm + " vs " + base] = contrast(
                [total(row, arm) for row in data], [total(row, base) for row in data])
    paired["dynamic_single_pass vs fixed_single_pass"] = contrast(
        [total(row, "dynamic_single_pass") for row in data],
        [total(row, "fixed_single_pass") for row in data])
    paired["dynamic_feedback_orchestrator vs fixed_feedback_orchestrator"] = contrast(
        [total(row, "dynamic_feedback_orchestrator") for row in data],
        [total(row, "fixed_feedback_orchestrator") for row in data])
    attempts = {
        "fixed_dialogue_refine": mean(row["branch_results"]["fixed_dialogue_refine"]["refinements"] for row in data),
        "fixed_feedback_orchestrator": mean(row["branch_results"]["fixed_feedback_orchestrator"]["refinements"] for row in data),
        "dynamic_dialogue_refine": mean(row["branch_results"]["dynamic_dialogue_refine"]["refinements"] for row in data),
        "dynamic_feedback_orchestrator": mean(row["branch_results"]["dynamic_feedback_orchestrator"]["refinements"] for row in data),
    }
    action_counts = {}
    source_counts = {}
    reactivation_counts = {}
    safety_audits = 0
    for row in data:
        for architecture, assessment in row["initial_assessments"].items():
            action = assessment["recommended_action"]
            source = assessment["failure_diagnosis"]["source"]
            action_counts[action] = action_counts.get(action, 0) + 1
            source_counts[source] = source_counts.get(source, 0) + 1
        safety_audits += sum(event["phase"] == "safety_gate" for event in row["events"])
        for event in row["events"]:
            if event["phase"] == "targeted_reactivation":
                name = event["component"]
                reactivation_counts[name] = reactivation_counts.get(name, 0) + 1

    arm_costs, arm_latency = {}, {}
    for arm in ARMS:
        events, latency = [], []
        for row in data:
            if arm.startswith("fixed_"):
                architecture = "fixed"
            else:
                architecture = "dynamic"
            if arm.endswith("single_pass"):
                branch = None
            elif arm.endswith("dialogue_refine"):
                branch = architecture + "_dialogue_only"
            else:
                branch = architecture + "_feedback_orchestrator"
            common = list(row.get("common_usage", [])) + list(row.get("generation_usage", {}).get(architecture, []))
            if architecture == "dynamic":
                common += list(row.get("dynamic_plan_usage", []))
            elapsed = sum(call.get("latency_s", 0.0) for call in common)
            included = list(common)
            for event in row["events"]:
                if branch is not None and event["branch"] == architecture + "_common_initial":
                    include = True
                elif branch is None:
                    include = False
                else:
                    include = event["branch"] == branch
                if include:
                    included.extend(event["calls"])
                    elapsed += event.get("elapsed_s", 0.0)
            events.extend(included)
            latency.append(elapsed)
        arm_costs[arm] = usage_summary(events)
        arm_latency[arm] = _latency_percentiles(latency)

    cap0_cost, cap0_latency = {}, {}
    for architecture in ("fixed", "dynamic"):
        events, latency = [], []
        for row in data:
            common = list(row.get("common_usage", [])) + list(row.get("generation_usage", {}).get(architecture, []))
            if architecture == "dynamic":
                common += list(row.get("dynamic_plan_usage", []))
            initial_events = [event for event in row["events"]
                              if event["branch"] == architecture + "_common_initial"]
            events.extend(common)
            latency.append(sum(call.get("latency_s", 0.0) for call in common) +
                           sum(event.get("elapsed_s", 0.0) for event in initial_events))
            events.extend(call for event in initial_events for call in event["calls"])
        cap0_cost[architecture] = usage_summary(events)
        cap0_latency[architecture] = _latency_percentiles(latency)

    epitome_path = OUT_DIR / "epitome/analysis.json"
    epitome = json.loads(epitome_path.read_text(encoding="utf8")) if epitome_path.exists() else None

    result = {
        "designation": "exploratory development probe; 16 previously inspected B3 cases",
        "n": len(data), "n_selected": 16,
        "n_input_screen_restricted": sum(bool(row.get("restricted")) for row in rows(OUT_DIR / "outcomes.jsonl")),
        "groups": {group: sum(row["group"] == group for row in data) for group in "ABCD"},
        "architectures": {"fixed": POLICY_NAMES["fixed"], "dynamic": POLICY_NAMES["dynamic"]},
        "arms": list(ARMS), "blind_luna_judge_means_0_8": means,
        "paired_effects_95pct": paired, "mean_refinements": attempts,
        "initial_assessment_actions": action_counts, "initial_failure_sources": source_counts,
        "targeted_reactivations": reactivation_counts, "output_safety_audit_count": safety_audits,
        "epitome": epitome,
        "usage_by_arm_including_no_evaluation_baselines": arm_costs,
        "zero_refinement_evaluation_usage": cap0_cost,
        "per_turn_latency_seconds_by_arm": arm_latency,
        "zero_refinement_per_turn_latency_seconds": cap0_latency,
        "judge_usage": usage_summary([event for row in judged.values() for event in row["usage"]]),
        "source_hashes": {"outcomes": sha(OUT_DIR / "outcomes.jsonl"),
                          "judging": sha(OUT_DIR / "judging_v2/scores.jsonl")},
        "limitations": [
            "Only 16 previously inspected B3 development turns; confidence intervals are broad and this is not independent validation.",
            "Every selected complex turn activates the evaluator, so straightforward-turn activation savings are not measured.",
            "The shared Luna judge can disagree with benchmark and human assessments; no B3 labels or references were given to the evaluator.",
            "At most one refinement was tested in this probe; B1 natural sweep separately examined caps zero through three.",
            "The feedback branch tests callback wiring and one-shot targeted reactivation, not general agent-diagnosis accuracy or safety efficacy.",
            "Fixed_review and coordinated_review match skills and pre-Dialogue review; they still differ in planning and context selection by design.",
        ],
    }
    from ..experiments.common import save as save_json
    save_json(OUT_DIR / "analysis.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", nargs="?", choices=("run", "judge", "judge_contextual",
        "analyze", "analyze_contextual"), default="run")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    {"run": run, "judge": judge, "judge_contextual": judge_contextual,
     "analyze": analyze, "analyze_contextual": analyze_contextual}[args.command](
         **({"workers": args.workers} if args.workers else {}))
