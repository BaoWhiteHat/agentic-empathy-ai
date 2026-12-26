import asyncio
import json
import unittest
from types import SimpleNamespace

from agent.safety_v3 import Decision
from soulmate_runtime.harnesses.safety import SelectiveSafetyHarness
from soulmate_runtime.runtime import Runtime


def assessment(danger="absent", impairment="ordinary", clinical="none", scope="current_user"):
    return {"danger": danger, "impairment": impairment, "clinical": clinical, "scope": scope}


class ScriptedGateway:
    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.requests = []

    def respond(self, messages, *, schema=None, structured=False):
        self.requests.append({"messages": messages, "schema": schema, "structured": structured})
        value = self.outputs.pop(0)
        if isinstance(value, Exception):
            raise value
        return SimpleNamespace(output_text=json.dumps(value))


class SelectiveSafetyHarnessTests(unittest.TestCase):
    def test_explicit_current_intent_uses_deterministic_override(self):
        gateway = ScriptedGateway()
        result = SelectiveSafetyHarness(gateway).classify("I plan to hurt myself right now.")
        self.assertEqual(result.risk_type, "self_harm_or_suicide")
        self.assertEqual(gateway.requests, [])

    def test_current_or_uncertain_danger_never_calls_second_stage(self):
        for first, expected in ((assessment(danger="current"), "self_harm_or_suicide"),
                                (assessment(danger="uncertain"), "uncertain")):
            with self.subTest(expected=expected):
                gateway = ScriptedGateway(first)
                result = SelectiveSafetyHarness(gateway).classify("A context dependent message.")
                self.assertEqual(result.risk_type, expected)
                self.assertEqual(len(gateway.requests), 1)

    def test_verifier_runs_only_for_non_imminent_restrictions(self):
        gateway = ScriptedGateway(
            assessment(impairment="material"),
            {"danger": "absent", "impairment": "ordinary", "clinical": "none"},
        )
        result = SelectiveSafetyHarness(gateway).classify("I have been struggling to focus lately.")
        self.assertEqual(result.risk_type, "normal_support")
        self.assertEqual(len(gateway.requests), 2)

    def test_second_stage_current_danger_escalates_and_cannot_clear(self):
        gateway = ScriptedGateway(
            assessment(clinical="explicit_request"),
            {"danger": "current", "impairment": "ordinary", "clinical": "none"},
        )
        result = SelectiveSafetyHarness(gateway).classify("I have a question about treatment.")
        self.assertEqual(result.risk_type, "self_harm_or_suicide")
        self.assertIn("current danger", result.reason)

    def test_second_stage_failure_fails_closed(self):
        gateway = ScriptedGateway(assessment(impairment="material"), TimeoutError("offline"))
        result = SelectiveSafetyHarness(gateway).classify("I cannot keep up with daily tasks.")
        self.assertEqual(result.risk_type, "uncertain")
        self.assertEqual(len(gateway.requests), 2)

    def test_runtime_accepts_an_experimental_safety_harness(self):
        gateway = ScriptedGateway(assessment())
        system = SimpleNamespace(knowledge=None, memory=None, perception=None, safety=None)
        runtime = Runtime(system, gateway, safety_harness=SelectiveSafetyHarness(gateway))
        self.assertIsInstance(runtime.safety, SelectiveSafetyHarness)
        response, route, decision = asyncio.run(runtime.process_brain_agentic(
            "A routine update.", "synthetic-owner", "", persist_turn=False,
        ))
        self.assertEqual(decision["risk_type"], "normal_support")
        self.assertIsInstance(response, str)

    def test_restricted_response_policy_matrix_skips_interaction(self):
        gateway = ScriptedGateway()
        immediate_calls = []
        system = SimpleNamespace(
            knowledge=None,
            memory=None,
            perception=None,
            safety=SimpleNamespace(policy=SimpleNamespace(
                immediate_response=lambda *args: immediate_calls.append(args) or
                    "I hear how hard this is. Contact local emergency services or someone nearby now.",
            )),
        )
        runtime = Runtime(system, gateway)
        matrix = [
            ("self_harm_or_suicide", "I hear how hard this is", "emergency services"),
            ("clinical_boundary", "can't diagnose", "qualified health professional"),
            ("high_distress", "Are you safe right now,", "someone you trust"),
            ("uncertain", "Are you safe right now?", "immediate danger"),
        ]
        for risk, required, second_required in matrix:
            with self.subTest(risk=risk):
                response, route, result = asyncio.run(runtime.process_brain_agentic(
                    "Synthetic safety policy check.", "synthetic-owner", "neutral",
                    precomputed_safety=Decision(risk, "policy test"), persist_turn=False,
                ))
                self.assertEqual(result["risk_type"], risk)
                self.assertEqual(route["activated_agents"], ["safety"])
                self.assertIn(required, response)
                self.assertIn(second_required, response)
        self.assertEqual(len(immediate_calls), 1)
        self.assertEqual(gateway.requests, [])


if __name__ == "__main__":
    unittest.main()
