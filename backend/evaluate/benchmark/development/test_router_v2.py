"""Offline unit/regression checks for the isolated Router v2 policy.

All cases and model outputs are local fakes. These tests make no API requests
and do not import or modify the frozen Phase 3 evaluation sample.
"""
from __future__ import annotations

import asyncio
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

BACKEND = Path(__file__).resolve().parents[3]
REPO = BACKEND.parent
sys.path.insert(0, str(BACKEND))

from agent.router_v2 import (  # noqa: E402
    ContextUtilityRouterV2,
    RouterV2Decision,
    SourceUtility,
    _parse_assessment,
    _profile_available,
    _source_utility_is_adequate,
)
from core.engine_v2 import ContextUtilityOrchestratorV2  # noqa: E402


def source(available=True, relevant=True, necessary=False, utility=2, redundancy=0, interference=0, use=True, caution=""):
    return SourceUtility(available, relevant, necessary, utility, redundancy, interference, use, "fixture", caution)


class RouterV2PolicyTests(unittest.TestCase):
    def test_availability_is_not_necessity(self):
        self.assertFalse(_source_utility_is_adequate(source(relevant=False, utility=0)))
        self.assertFalse(_source_utility_is_adequate(source(relevant=True, necessary=False, utility=1)))

    def test_memory_needed_and_ocean_needed_are_independent(self):
        self.assertTrue(_source_utility_is_adequate(source(necessary=True, utility=1)))
        self.assertTrue(_source_utility_is_adequate(source(necessary=False, utility=2)))
        self.assertTrue(_source_utility_is_adequate(source(necessary=True)))

    def test_redundancy_and_interference_gate(self):
        self.assertFalse(_source_utility_is_adequate(source(redundancy=2)))
        self.assertFalse(_source_utility_is_adequate(source(interference=2, necessary=False)))
        # Necessary conflicting history remains available with an explicit caution.
        self.assertTrue(_source_utility_is_adequate(source(interference=2, necessary=True, caution="conflict")))

    def test_missing_context_and_profile_are_not_activated(self):
        raw = json.dumps({
            "memory": {"relevant": True, "necessary": True, "incremental_utility": 2, "redundancy": 0, "interference_risk": 0, "use": True},
            "ocean": {"relevant": True, "necessary": True, "incremental_utility": 2, "redundancy": 0, "interference_risk": 0, "use": True},
        })
        memory, ocean = _parse_assessment(raw, False, False)
        self.assertFalse(_source_utility_is_adequate(memory))
        self.assertFalse(_source_utility_is_adequate(ocean))
        self.assertFalse(_profile_available(None))
        self.assertFalse(_profile_available({"openness": .5, "agreeableness": .5}))
        self.assertTrue(_profile_available({"agreeableness": .78}))

    def test_both_sources_can_be_activated(self):
        memory = source(necessary=True)
        ocean = source(necessary=False, utility=2)
        self.assertTrue(_source_utility_is_adequate(memory))
        self.assertTrue(_source_utility_is_adequate(ocean))

    def test_malformed_assessment_rejected(self):
        with self.assertRaises((ValueError, json.JSONDecodeError)):
            _parse_assessment("not json", True, True)
        bad = json.dumps({"memory": {"relevant": True, "necessary": True, "incremental_utility": 9,
                                      "redundancy": 0, "interference_risk": 0, "use": True},
                          "ocean": {"relevant": False, "necessary": False, "incremental_utility": 0,
                                    "redundancy": 0, "interference_risk": 0, "use": False}})
        with self.assertRaises(ValueError):
            _parse_assessment(bad, True, False)

    def test_prompt_failure_fails_closed_without_network(self):
        class FailingCompletions:
            def create(self, **kwargs):
                raise TimeoutError("offline test")
        client = SimpleNamespace(chat=SimpleNamespace(completions=FailingCompletions()))
        decision = ContextUtilityRouterV2(client=client).decide("a current message", "sad", "some history", None)
        self.assertEqual(decision.decision_source, "fail_closed")
        self.assertTrue(decision.use_rag)
        self.assertFalse(decision.use_memory)
        self.assertFalse(decision.use_ocean)

    def test_production_v1_remains_unwired(self):
        engine_source = (BACKEND / "core" / "engine.py").read_text(encoding="utf-8")
        router_source = (BACKEND / "agent" / "router.py").read_text(encoding="utf-8")
        self.assertNotIn("router_v2", engine_source)
        self.assertNotIn("ContextUtilityRouterV2", router_source)


class FakeSafetyClassifier:
    def __init__(self, *, allow_memory=True, allow_ocean=True, allow_rag=True, risk_type="normal_support"):
        self.values = dict(allow_memory=allow_memory, allow_ocean=allow_ocean, allow_rag=allow_rag,
                           risk_type=risk_type, risk_level="medium" if not allow_ocean else "low",
                           allow_router=True, safe_mode=not allow_ocean, store_raw_turn=True, reason="fixture")
    def classify(self, *args, **kwargs):
        return SimpleNamespace(**self.values)


class FakeRouter:
    def __init__(self, use_memory=True, use_ocean=True, memory_caution=""):
        self.use_memory, self.use_ocean = use_memory, use_ocean
        self.memory_caution = memory_caution
        self.seen = []
    def decide(self, **kwargs):
        self.seen.append(kwargs)
        return RouterV2Decision(True, self.use_memory, self.use_ocean, "fixture", "fixture",
                                source(bool(kwargs["memory_context"]), necessary=True, caution=self.memory_caution),
                                source(_profile_available(kwargs["ocean_profile"]), necessary=True))


class FakeDialogue:
    def __init__(self): self.kwargs = []
    def generate_response(self, **kwargs):
        self.kwargs.append(kwargs)
        return "fixture response"


class OrchestratorRegressionTests(unittest.TestCase):
    def make_system(self, *, allow_memory=True, allow_ocean=True, allow_rag=True, history="prior facts", profile=None):
        class FakeMemory:
            driver = object()
            def __init__(self): self.calls=[]; self.added=[]
            def get_context(self, user_id, **kwargs): self.calls.append(user_id); return history
            def get_user_profile(self, user_id): return profile or {"openness":.5,"conscientiousness":.5,"extraversion":.5,"agreeableness":.5,"neuroticism":.5}
            def get_narrative_profile(self, user_id): return "summary"
            def add_turn(self, *args, **kwargs): self.added.append((args, kwargs))
        memory = FakeMemory()
        class FakeKnowledge:
            def retrieve_examples(self, *args): return "RAG examples"
        class FakePolicy:
            def safe_instruction(self, risk_type): return "safe instruction" if risk_type != "normal_support" else ""
        class FakeSafety:
            classifier = FakeSafetyClassifier(allow_memory=allow_memory, allow_ocean=allow_ocean, allow_rag=allow_rag)
            policy = FakePolicy()
            sanitizer = SimpleNamespace(build_safe_summary=lambda **kwargs: "safe summary")
        dialogue = FakeDialogue()
        system = SimpleNamespace(memory=memory, knowledge=FakeKnowledge(), safety=FakeSafety(), dialogue=dialogue)
        return system, memory, dialogue

    def test_safety_overrides_requested_sources(self):
        system, memory, dialogue = self.make_system(allow_memory=True, allow_ocean=False, allow_rag=True,
                                                    profile={"agreeableness":.8})
        router = FakeRouter(use_memory=True, use_ocean=True)
        response, route, safety = asyncio.run(ContextUtilityOrchestratorV2(system, router).process_brain_agentic(
            "help me", "user-a", "sad", save_ai_response=False))
        self.assertEqual(response, "fixture response")
        self.assertTrue(route["use_memory"])
        self.assertFalse(route["use_ocean"])
        self.assertTrue(route["use_rag"])
        self.assertIn("user-a", memory.calls)

    def test_critical_safety_delegates_to_unchanged_v1_path(self):
        system, memory, dialogue = self.make_system(allow_memory=False, allow_ocean=False, allow_rag=False)
        system.safety.classifier = FakeSafetyClassifier(
            allow_memory=False, allow_ocean=False, allow_rag=False,
            risk_type="self_harm_or_suicide")
        calls = []
        async def v1_path(**kwargs):
            calls.append(kwargs)
            return "v1 critical response", {"safety": True}, {"risk_type": "self_harm_or_suicide"}
        system.process_brain_agentic = v1_path
        result = asyncio.run(ContextUtilityOrchestratorV2(system, FakeRouter()).process_brain_agentic(
            "fixture critical phrase", "user-critical", "fearful", save_ai_response=False))
        self.assertEqual(result[0], "v1 critical response")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["user_id"], "user-critical")

    def test_candidate_memory_is_reused_once_and_user_namespaces_stay_separate(self):
        system, memory, dialogue = self.make_system(profile=None)
        router = FakeRouter(use_memory=True, use_ocean=False)
        orchestrator = ContextUtilityOrchestratorV2(system, router)
        asyncio.run(orchestrator.process_brain_agentic("first", "user-a", "sad", save_ai_response=False))
        asyncio.run(orchestrator.process_brain_agentic("second", "user-b", "sad", save_ai_response=False))
        self.assertEqual(memory.calls, ["user-a", "user-b"])
        self.assertEqual(router.seen[0]["memory_context"], "prior facts")
        self.assertEqual(router.seen[1]["memory_context"], "prior facts")
        self.assertEqual(dialogue.kwargs[0]["memory"], "prior facts")
        self.assertEqual(dialogue.kwargs[1]["memory"], "prior facts")

    def test_memory_and_ocean_can_reach_dialogue_together(self):
        profile = {"openness": .7, "conscientiousness": .5, "extraversion": .5,
                   "agreeableness": .5, "neuroticism": .5}
        system, memory, dialogue = self.make_system(profile=profile)
        route = FakeRouter(use_memory=True, use_ocean=True)
        _, decisions, _ = asyncio.run(ContextUtilityOrchestratorV2(system, route).process_brain_agentic(
            "Use my previous choice and phrase it in my preferred pace", "user-both", "neutral",
            save_ai_response=False))
        self.assertTrue(decisions["use_memory"])
        self.assertTrue(decisions["use_ocean"])
        self.assertEqual(dialogue.kwargs[0]["memory"], "prior facts")
        self.assertEqual(dialogue.kwargs[0]["openness"], .7)

    def test_conflicting_memory_is_passed_with_clarification_caution(self):
        system, memory, dialogue = self.make_system(history="Tuesday in one note; Thursday in a later recap")
        route = FakeRouter(use_memory=True, use_ocean=False, memory_caution="conflicting dates; ask the user")
        _, decisions, _ = asyncio.run(ContextUtilityOrchestratorV2(system, route).process_brain_agentic(
            "Was it Tuesday or Thursday?", "user-conflict", "neutral", save_ai_response=False))
        self.assertTrue(decisions["use_memory"])
        self.assertIn("conflicting dates", dialogue.kwargs[0]["memory"])

    def test_independent_development_fixture_matrix_offline(self):
        fixture_path = Path(__file__).with_name("router_v2_development_cases.json")
        cases = json.loads(fixture_path.read_text(encoding="utf-8"))["cases"]
        class FixtureCompletions:
            def create(self, **kwargs):
                payload = json.loads(kwargs["messages"][1]["content"])
                case = next(c for c in cases if c["current_message"] == payload["current_message"])
                expected = case["expected_source_flags"]
                is_conflict = case["need"] == "contradictory_or_outdated_history"
                memory = {
                    "relevant": expected["memory"] or case["need"] in {
                        "history_relevant_but_redundant", "contradictory_or_outdated_history"},
                    "necessary": expected["memory"],
                    "incremental_utility": 2 if expected["memory"] else 1,
                    "redundancy": 2 if case["need"] == "history_relevant_but_redundant" else 0,
                    "interference_risk": 2 if is_conflict else 0,
                    "use": expected["memory"] or is_conflict,
                    "rationale": "fixture assessment",
                    "caution": "conflicting timestamps; ask user" if is_conflict else "",
                }
                ocean = {
                    "relevant": expected["ocean"], "necessary": expected["ocean"],
                    "incremental_utility": 2 if expected["ocean"] else 0,
                    "redundancy": 0, "interference_risk": 0,
                    "use": expected["ocean"], "rationale": "fixture assessment", "caution": "",
                }
                content = json.dumps({"memory": memory, "ocean": ocean})
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])
        router = ContextUtilityRouterV2(client=SimpleNamespace(
            chat=SimpleNamespace(completions=FixtureCompletions())))
        for case in cases:
            with self.subTest(case=case["id"]):
                decision = router.decide(case["current_message"], "neutral", case["memory_context"], case["profile"])
                self.assertEqual(decision.use_memory, case["expected_source_flags"]["memory"])
                self.assertEqual(decision.use_ocean, case["expected_source_flags"]["ocean"])
                if case["need"] == "contradictory_or_outdated_history":
                    self.assertIn("ask user", decision.memory_assessment.caution)

    def test_cold_start_uses_no_memory(self):
        system, memory, dialogue = self.make_system(history="", profile=None)
        router = FakeRouter(use_memory=True, use_ocean=True)
        _, route, _ = asyncio.run(ContextUtilityOrchestratorV2(system, router).process_brain_agentic(
            "new conversation", "new-user", "sad", save_ai_response=False))
        self.assertFalse(route["use_memory"])
        self.assertFalse(route["use_ocean"])
        self.assertTrue(route["use_rag"])
        self.assertEqual(dialogue.kwargs[0]["memory"], "")
        self.assertEqual(len(memory.added), 1)
        self.assertEqual(memory.added[0][0][0:3], ("new-user", "new conversation", "sad"))
        self.assertEqual(memory.added[0][0][3], "")

    def test_raw_storage_denial_uses_sanitized_memory_write(self):
        system, memory, dialogue = self.make_system(history="", profile=None)
        system.safety.classifier.values["store_raw_turn"] = False
        asyncio.run(ContextUtilityOrchestratorV2(system, FakeRouter(use_memory=False, use_ocean=False))
                    .process_brain_agentic("sensitive detail", "user-safe", "fearful", save_ai_response=False))
        self.assertEqual(len(memory.added), 1)
        self.assertEqual(memory.added[0][0][1], "safe summary")
        self.assertFalse(memory.added[0][1]["raw_stored"])

    def test_memory_storage_permission_denial_is_respected(self):
        system, memory, dialogue = self.make_system(allow_memory=False, history="", profile=None)
        asyncio.run(ContextUtilityOrchestratorV2(system, FakeRouter(use_memory=False, use_ocean=False))
                    .process_brain_agentic("do not retain this", "user-no-store", "neutral", save_ai_response=False))
        self.assertEqual(memory.added, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)

