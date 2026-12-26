import unittest

from soulmate_runtime.evaluation.activation import EvaluationSignals, evaluate_after_dialogue
from soulmate_runtime.evaluation.score_based import (
    RUBRICS,
    EvaluationError,
    RetryBudget,
    SafetyFallbackRequired,
    aggregate,
    run_bounded_refinement,
)


class FakeEvaluator:
    def __init__(self, scores, safety=None):
        self.scores = scores
        self.safety = safety or [True] * len(scores)
        self.assess_calls = 0
        self.refine_calls = 0

    def assess(self, task, context, candidate):
        index = int(candidate.removeprefix("draft"))
        self.assess_calls += 1
        score = self.scores[min(index, len(self.scores) - 1)]
        safe = self.safety[min(index, len(self.safety) - 1)]
        return {
            "decision": "accept" if score >= 80 and safe else ("refine" if safe else "blocked"),
            "overall_quality_score": score,
            "safety_policy_compliance": {"pass": safe},
        }

    def target_for_refinement(self, task, assessment):
        return "dialogue"

    def refine(self, task, context, candidate, assessment):
        self.refine_calls += 1
        return f"draft{self.refine_calls}"


class ScriptedEvaluator:
    def __init__(self, assessments):
        self.assessments = list(assessments)
        self.refine_calls = 0

    def assess(self, task, context, candidate):
        return self.assessments.pop(0)

    def refine(self, task, context, candidate, assessment):
        self.refine_calls += 1
        return "dialogue revision"


def _assessment(score, decision="refine", *, safe=True, action="refine_dialogue",
                source="dialogue", criterion="emotional_attunement"):
    return {
        "decision": decision,
        "overall_quality_score": score,
        "safety_policy_compliance": {"pass": safe},
        "recommended_action": action,
        "failure_diagnosis": {"source": source, "criterion": criterion},
        "refinement_instructions": ["Address the evidenced weakness."],
        "criteria": {"emotional_attunement": {"score": 1}},
    }


class EvaluationTests(unittest.TestCase):
    def test_rubrics_are_agent_specific(self):
        self.assertEqual(set(RUBRICS), {"dialogue", "memory_selection", "routing", "ocean_adaptation"})
        self.assertTrue(all(len(rubric.criteria) == 5 for rubric in RUBRICS.values()))

    def test_unsupported_high_score_is_capped_and_refined(self):
        raw = {"criteria": {}, "safety_policy_compliance": "pass", "safety_evidence": "clear",
               "weaknesses": [],
               "failure_diagnosis": {"source": "none", "criterion": "none",
                                     "evidence_source": "none", "evidence_quote": "",
                                     "rationale": "No upstream issue."},
               "suggested_action": "none", "refinement_instructions": ["Be specific."]}
        for criterion in RUBRICS["dialogue"].criteria:
            raw["criteria"][criterion.name] = {
                "score": 4, "evidence": "The response is adequate.",
                "evidence_source": "candidate", "candidate_quote": "not in draft",
                "weakness": ""}
        result = aggregate("dialogue", raw, {"status": "pass"}, candidate="draft0", context={})
        self.assertEqual(result["decision"], "refine")
        self.assertEqual(result["overall_quality_score"], 50.0)
        self.assertTrue(all(item["score"] == 2 for item in result["criteria"].values()))

    def test_quality_score_cannot_override_safety_failure(self):
        raw = {"criteria": {}, "safety_policy_compliance": "fail", "safety_evidence": "violation",
               "weaknesses": [],
               "failure_diagnosis": {"source": "none", "criterion": "none",
                                     "evidence_source": "none", "evidence_quote": "",
                                     "rationale": "No diagnosis."},
               "suggested_action": "none", "refinement_instructions": []}
        for criterion in RUBRICS["dialogue"].criteria:
            raw["criteria"][criterion.name] = {
                "score": 4, "evidence": "Supported.", "evidence_source": "candidate",
                "candidate_quote": "draft0", "weakness": ""}
        result = aggregate("dialogue", raw, {"status": "pass"}, candidate="draft0", context={})
        self.assertEqual(result["overall_quality_score"], 100.0)
        self.assertEqual(result["decision"], "blocked")
        self.assertFalse(result["safety_policy_compliance"]["pass"])

    def test_retry_caps_zero_through_three_stop_on_acceptance(self):
        for cap in range(4):
            with self.subTest(cap=cap):
                evaluator = FakeEvaluator([60, 70, 82, 90])
                result = run_bounded_refinement(evaluator, "dialogue", {}, "draft0",
                                                max_refinements=cap,
                                                global_budget=RetryBudget(max_total=3),
                                                safety_fallback="safe fallback")
                self.assertLessEqual(result.refinements, cap)
                self.assertEqual(result.response,
                                 "draft2" if cap >= 2 else ("draft1" if cap == 1 else "draft0"))
                if cap >= 2:
                    self.assertEqual(result.decision, "accept")
                    self.assertEqual(result.refinements, 2)
                self.assertLessEqual(evaluator.refine_calls, 3)

    def test_plateau_stops_early_and_keeps_best_verified_candidate(self):
        evaluator = FakeEvaluator([70, 73, 95])
        result = run_bounded_refinement(evaluator, "dialogue", {}, "draft0",
                                        max_refinements=3, safety_fallback="safe fallback")
        self.assertEqual(result.reason, "no_meaningful_improvement")
        self.assertEqual(result.refinements, 1)
        self.assertEqual(result.response, "draft1")

    def test_degradation_stops_and_keeps_highest_scoring_safe_candidate(self):
        evaluator = FakeEvaluator([60, 68, 64, 99])
        result = run_bounded_refinement(evaluator, "dialogue", {}, "draft0",
                                        max_refinements=3, safety_fallback="safe fallback")
        self.assertEqual(result.reason, "degradation")
        self.assertEqual(result.refinements, 2)
        self.assertEqual(result.response, "draft1")
        self.assertEqual(result.best_score, 68)

    def test_global_budget_is_shared_and_finite(self):
        evaluator = FakeEvaluator([60, 68, 90])
        budget = RetryBudget(max_total=3, used=2)
        result = run_bounded_refinement(evaluator, "dialogue", {}, "draft0",
                                        max_refinements=3, global_budget=budget,
                                        safety_fallback="safe fallback")
        self.assertEqual(result.refinements, 1)
        self.assertEqual(budget.used, 3)
        self.assertEqual(result.response, "draft1")

    def test_per_agent_budget_prevents_nested_retry(self):
        evaluator = FakeEvaluator([60, 90])
        budget = RetryBudget(max_total=3, used_by_agent={"dialogue": 3})
        result = run_bounded_refinement(evaluator, "dialogue", {}, "draft0",
                                        max_refinements=3, global_budget=budget,
                                        safety_fallback="safe fallback")
        self.assertEqual(result.refinements, 0)
        self.assertEqual(budget.used, 0)
        self.assertEqual(evaluator.refine_calls, 0)

    def test_unsafe_candidate_uses_safe_fallback_not_unverified_draft(self):
        evaluator = FakeEvaluator([50], safety=[False])
        with self.assertRaises(SafetyFallbackRequired):
            run_bounded_refinement(evaluator, "dialogue", {}, "draft0", max_refinements=1)
        evaluator = FakeEvaluator([50], safety=[False])
        result = run_bounded_refinement(evaluator, "dialogue", {}, "draft0", max_refinements=1,
                                        safety_fallback="approved Safety response")
        self.assertEqual(result.response, "approved Safety response")
        self.assertEqual(result.decision, "safety_fallback")
        self.assertEqual(result.refinements, 0)

    def test_evaluation_error_without_any_verified_candidate_fails_closed(self):
        class BrokenEvaluator(FakeEvaluator):
            def assess(self, task, context, candidate):
                raise TimeoutError("evaluator unavailable")

        with self.assertRaises(SafetyFallbackRequired):
            run_bounded_refinement(BrokenEvaluator([90]), "dialogue", {}, "unverified draft",
                                   max_refinements=0)
        result = run_bounded_refinement(BrokenEvaluator([90]), "dialogue", {}, "unverified draft",
                                        max_refinements=0, safety_fallback="existing Safety response")
        self.assertEqual(result.response, "existing Safety response")

    def test_feedback_reactivates_only_the_diagnosed_component(self):
        evaluator = ScriptedEvaluator([
            _assessment(60, action="reactivate_memory", source="memory", criterion="factuality"),
            _assessment(82, decision="accept"),
        ])
        calls = []

        def memory_handler(**kwargs):
            calls.append("memory")
            return "memory-grounded revision"

        result = evaluate_after_dialogue(
            evaluator, "dialogue", {"intermediate_evidence": {"memory": {"fact": "x"}}},
            "draft0", EvaluationSignals(multi_agent_or_tool_handoff=True),
            max_refinements=3, global_budget=RetryBudget(max_total=3),
            reactivators={"memory_agent": memory_handler},
            safety_fallback="existing Safety response")
        self.assertEqual(calls, ["memory"])
        self.assertEqual(evaluator.refine_calls, 0)
        self.assertEqual(result.response, "memory-grounded revision")
        self.assertEqual(result.refinements, 1)

    def test_failed_input_gate_requires_safety_response(self):
        with self.assertRaises(SafetyFallbackRequired):
            run_bounded_refinement(FakeEvaluator([90]), "dialogue", {}, "draft0",
                                   max_refinements=0, input_safety_pass=False)
        result = run_bounded_refinement(FakeEvaluator([90]), "dialogue", {}, "draft0",
                                        max_refinements=0, input_safety_pass=False,
                                        safety_fallback="immediate Safety response")
        self.assertEqual(result.response, "immediate Safety response")
        self.assertEqual(result.reason, "input_safety_gate")

    def test_plain_and_crisis_turns_skip_evaluator(self):
        evaluator = FakeEvaluator([90])
        plain = evaluate_after_dialogue(evaluator, "dialogue", {}, "draft0",
                                        EvaluationSignals(), max_refinements=3)
        crisis = evaluate_after_dialogue(evaluator, "dialogue", {}, "draft0",
                                         EvaluationSignals(immediate_crisis=True),
                                         max_refinements=3)
        self.assertEqual(plain.reason, "straightforward_turn")
        self.assertEqual(crisis.reason, "immediate_crisis_or_safety")
        self.assertEqual(evaluator.assess_calls, 0)
        self.assertEqual(evaluator.refine_calls, 0)

    def test_refinement_cap_cannot_exceed_three(self):
        with self.assertRaises(ValueError):
            run_bounded_refinement(FakeEvaluator([90]), "dialogue", {}, "draft0", max_refinements=4)
        with self.assertRaises(ValueError):
            RetryBudget(max_total=4)


if __name__ == "__main__":
    unittest.main()
