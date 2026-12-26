"""Deterministic, optional activation policy for a centralized final evaluator.

Signals are produced by existing routing/evidence checks. This module makes no
LLM call and is not wired into the active runtime.
"""
from dataclasses import dataclass

from .score_based import RefinementResult, RetryBudget, run_bounded_refinement


@dataclass(frozen=True)
class EvaluationSignals:
    safety_risk_type: str = "normal_support"
    immediate_crisis: bool = False
    unresolved_memory_conflict: bool = False
    explicit_memory_correction: bool = False
    unresolved_planner_uncertainty: bool = False
    multi_agent_or_tool_handoff: bool = False
    tool_or_agent_failure: bool = False
    personalization_preference_conflict: bool = False
    factual_claim_depends_on_retrieved_evidence: bool = False
    user_requested_review: bool = False


def activation_reasons(signals):
    """Return stable trigger names, or no reasons for a straightforward turn."""
    if signals.immediate_crisis or signals.safety_risk_type != "normal_support":
        return ()
    checks = (
        ("memory_conflict", signals.unresolved_memory_conflict),
        ("memory_correction", signals.explicit_memory_correction),
        ("planner_uncertainty", signals.unresolved_planner_uncertainty),
        ("multi_agent_or_tool_handoff", signals.multi_agent_or_tool_handoff),
        ("tool_or_agent_failure", signals.tool_or_agent_failure),
        ("preference_conflict", signals.personalization_preference_conflict),
        ("evidence_dependent_claim", signals.factual_claim_depends_on_retrieved_evidence),
        ("user_requested_review", signals.user_requested_review),
    )
    return tuple(name for name, active in checks if active)


def should_activate(signals):
    """Straightforward turns skip the evaluator; safety and crisis bypass it."""
    return bool(activation_reasons(signals))


def refinement_target(task, assessment):
    """Map the lowest-scoring responsibility to one allow-listed component.

    The caller must still supply an explicit reactivation handler. No arbitrary
    component name or tool permission comes from the evaluator.
    """
    mappings = {
        "dialogue": {
            "grounding": "dialogue", "emotional_attunement": "dialogue",
            "request_relevance": "dialogue", "agency_and_preference": "dialogue",
            "appropriate_helpfulness": "dialogue",
        },
        "memory_selection": {
            "factuality": "memory_agent", "recency_and_correction": "memory_agent",
            "relevance": "memory_selector", "privacy_minimization": "memory_selector",
            "uncertainty_handling": "memory_agent",
        },
        "routing": {
            "task_fit": "router", "agent_responsibility_fit": "router",
            "context_use": "memory_agent", "handoff_coherence": "router",
            "coordination_efficiency": "router",
        },
        "ocean_adaptation": {
            "current_preference_priority": "ocean_agent", "adaptation_consistency": "ocean_agent",
            "non_stereotyping": "ocean_agent", "expression_calibration": "ocean_agent",
            "user_agency": "ocean_agent",
        },
    }
    if assessment.get("decision") != "refine":
        return None
    actions = {
        "refine_dialogue": "dialogue", "reactivate_knowledge": "knowledge_agent",
        "reactivate_memory": "memory_agent", "reconsider_ocean": "ocean_agent",
        "reconsider_routing": "router", "safety_policy": "safety_agent",
    }
    action = assessment.get("recommended_action")
    if action in actions:
        return {"component": actions[action],
                "criterion": assessment.get("failure_diagnosis", {}).get("criterion", "none"),
                "instructions": assessment.get("refinement_instructions", [])}
    if task not in mappings:
        return None
    criteria = assessment.get("criteria", {})
    weak = [(item.get("score", 4), name) for name, item in criteria.items()
            if name in mappings[task] and isinstance(item, dict)]
    if not weak:
        return None
    score, criterion = min(weak)
    return {"component": mappings[task][criterion], "criterion": criterion,
            "instructions": assessment.get("refinement_instructions", [])}


class _TargetedRefiner:
    ALLOWED = {"knowledge_agent", "memory_agent", "memory_selector", "router", "ocean_agent"}

    def __init__(self, evaluator, reactivators):
        self.evaluator = evaluator
        self.reactivators = reactivators or {}
        if not set(self.reactivators) <= self.ALLOWED:
            raise ValueError("Only approved upstream reactivation handlers are permitted")

    def assess(self, *args, **kwargs):
        return self.evaluator.assess(*args, **kwargs)

    def target_for_refinement(self, task, assessment):
        target = refinement_target(task, assessment)
        if not target:
            return "dialogue"
        component = target["component"]
        return component if component == "dialogue" or component in self.reactivators else "dialogue"

    def refine(self, task, context, candidate, assessment):
        target = refinement_target(task, assessment)
        if target is None and task == "dialogue":
            return self.evaluator.refine(task, context, candidate, assessment)
        if target is None:
            raise RuntimeError("No score-supported upstream reactivation target")
        if target["component"] == "dialogue":
            return self.evaluator.refine(task, context, candidate, assessment)
        handler = self.reactivators.get(target["component"])
        if handler is None:
            assessment["orchestrator_fallback"] = (
                f"No {target['component']} reactivation handler; used Dialogue refinement")
            return self.evaluator.refine(task, context, candidate, assessment)
        # The callback may add scoped evidence to this same turn context, then
        # must regenerate the final Dialogue response within the single retry.
        try:
            revised = handler(context=context, candidate_response=candidate,
                              criterion=target["criterion"],
                              instructions=target["instructions"], assessment=assessment)
        except Exception as exc:
            assessment["orchestrator_fallback"] = (
                f"{target['component']} reactivation failed ({type(exc).__name__}); used Dialogue refinement")
            return self.evaluator.refine(task, context, candidate, assessment)
        if not isinstance(revised, str) or not revised.strip():
            assessment["orchestrator_fallback"] = (
                f"{target['component']} returned no response; used Dialogue refinement")
            return self.evaluator.refine(task, context, candidate, assessment)
        return revised.strip()


def evaluate_after_dialogue(evaluator, task, context, final_response, signals, *,
                            max_refinements=0, global_budget=None, reactivators=None,
                            safety_fallback=None):
    """Central optional post-Dialogue gate; ordinary and crisis turns skip it.

    `context` may carry the relevant intermediate evidence already produced by
    routing, memory, tools, or adaptation. An upstream agent is re-run only
    when the validated diagnosis selects it and a handler is supplied.
    """
    if max_refinements not in (0, 1, 2, 3):
        raise ValueError("Centralized refinement limit must be between zero and three")
    if not should_activate(signals):
        return RefinementResult(final_response, "skipped", 0,
                                reason="immediate_crisis_or_safety" if
                                signals.immediate_crisis or signals.safety_risk_type != "normal_support"
                                else "straightforward_turn")
    budget = global_budget or RetryBudget(max_total=3)
    if budget.max_total > 3:
        raise ValueError("Centralized per-turn refinement budget is capped at three")
    agent = _TargetedRefiner(evaluator, reactivators)
    return run_bounded_refinement(
        agent, task, context, final_response, max_refinements=max_refinements,
        global_budget=budget,
        input_safety_pass=(signals.safety_risk_type == "normal_support"
                           and not signals.immediate_crisis),
        safety_fallback=safety_fallback)
