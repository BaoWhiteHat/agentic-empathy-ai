from __future__ import annotations

import unittest
import asyncio
from types import SimpleNamespace

from agent.safety_v3 import Decision
from soulmate_runtime.graph import GraphControls
from soulmate_runtime.harnesses.dialogue import EvidenceAwareDialogueHarness
from soulmate_runtime.harnesses.dialogue_tools import DialogueToolHarness
from soulmate_runtime.harnesses.skills import SelectiveDialogueSkills
from soulmate_runtime.runtime import Runtime


class DialogueHarnessTests(unittest.TestCase):
    def test_policy_is_compact_and_does_not_call_model(self):
        prompt = "prior evidence: none\nCurrent message: hello"
        result = EvidenceAwareDialogueHarness().apply(prompt)
        self.assertTrue(result.startswith("prior evidence: none\n\nEvidence-use check:"))
        self.assertIn("clearly dated, explicit correction", result)
        self.assertIn("ask one focused question only if", result)
        self.assertTrue(result.endswith("\nCurrent message: hello"))

    def test_dialogue_policy_is_opt_in_in_graph_controls(self):
        controls = GraphControls(memory_selector=None)
        self.assertIsNone(controls.dialogue_harness)
        harness = EvidenceAwareDialogueHarness()
        selected = GraphControls(memory_selector=None, dialogue_harness=harness)
        self.assertIs(harness, selected.dialogue_harness)

    def test_opt_in_policy_reaches_canonical_graph_dialogue_prompt(self):
        class FakeGateway:
            def __init__(self):
                self.policy = SimpleNamespace(language_model="gpt-6-luna", embedding_model="text-embedding-3-small",
                                              reasoning_effort="medium", dialogue_output_tokens=3000,
                                              structured_output_tokens=4000)
                self.messages = []
            def respond(self, messages, *, schema=None, structured=False, **kwargs):
                self.messages.append(messages)
                return SimpleNamespace(output_text="I hear you.", status="completed", usage=SimpleNamespace(
                    input_tokens=10, output_tokens=4,
                    input_tokens_details=SimpleNamespace(cached_tokens=0, cache_write_tokens=0),
                    output_tokens_details=SimpleNamespace(reasoning_tokens=0)))

        gateway = FakeGateway()
        system = SimpleNamespace(knowledge=None, memory=None, perception=None, safety=None)
        runtime = Runtime(system, gateway, dialogue_harness=EvidenceAwareDialogueHarness())
        asyncio.run(runtime.process_brain_agentic("Can you remind me?", "synthetic", "",
            precomputed_safety=Decision("normal_support", "synthetic clear"),
            persist_turn=False, save_ai_response=False))
        prompt = gateway.messages[-1][1]["content"]
        self.assertIn("Evidence-use check:", prompt)
        self.assertTrue(prompt.endswith("Current message: Can you remind me?"))

    def test_canonical_runtime_selects_evidence_policy_by_default(self):
        class FakeGateway:
            policy = SimpleNamespace(language_model="gpt-6-luna", embedding_model="text-embedding-3-small",
                                     reasoning_effort="medium", dialogue_output_tokens=3000,
                                     structured_output_tokens=4000)
            def respond(self, *_args, **_kwargs):
                raise AssertionError("No provider call expected during construction")
        runtime = Runtime(SimpleNamespace(knowledge=None, memory=None, perception=None, safety=None), FakeGateway())
        self.assertIsInstance(runtime.engine.dialogue_harness, EvidenceAwareDialogueHarness)
        self.assertIsNone(runtime.engine.skill_harness)
        self.assertIsInstance(runtime.engine.dialogue_tool_harness, DialogueToolHarness)

    def test_selective_skills_are_opt_in_and_reach_canonical_dialogue(self):
        class FakeGateway:
            policy = SimpleNamespace(language_model="gpt-6-luna", embedding_model="text-embedding-3-small",
                                     reasoning_effort="medium", dialogue_output_tokens=3000,
                                     structured_output_tokens=4000)
            def respond(self, *_args, **_kwargs):
                return SimpleNamespace(output_text="One small step could be to set out your sketchbook tonight.",
                    status="completed", usage=SimpleNamespace(input_tokens=10, output_tokens=5,
                        input_tokens_details=SimpleNamespace(cached_tokens=0, cache_write_tokens=0),
                        output_tokens_details=SimpleNamespace(reasoning_tokens=0)))
        harness = SelectiveDialogueSkills()
        runtime = Runtime(SimpleNamespace(knowledge=None, memory=None, perception=None, safety=None),
                          FakeGateway(), skill_harness=harness)
        response, route, _ = asyncio.run(runtime.process_brain_agentic(
            "I feel overwhelmed trying to return to drawing. Recall my routine, suggest a gentle step, and keep it brief.",
            "synthetic", "", precomputed_safety=Decision("normal_support", "synthetic clear"),
            persist_turn=False, save_ai_response=False))
        self.assertIn("One small step", response)
        dialogue_event = next(x for x in route["runtime_trace"]
                              if x.get("event") == "agent" and x.get("agent") == "dialogue")
        self.assertEqual(dialogue_event["skill_loaded"], "supportive_planning")


if __name__ == "__main__":
    unittest.main()
