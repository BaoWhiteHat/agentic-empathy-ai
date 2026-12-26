from __future__ import annotations

import json
import unittest
from types import SimpleNamespace

from agent.perception import PerceptionAgent
from soulmate_runtime.harnesses.perception import ConfidenceAwarePerceptionHarness


class FakeLocal:
    def __init__(self, result): self.result = result
    def detect_emotion(self, text): return dict(self.result)


class FakeGateway:
    def __init__(self, output=None, fail=False):
        self.output = output or {"emotion": "anxious", "ambiguous": True}
        self.fail = fail
        self.calls = []
    def respond(self, messages, *, schema=None, structured=False):
        self.calls.append({"messages": messages, "schema": schema, "structured": structured})
        if self.fail: raise TimeoutError("resolver unavailable")
        return SimpleNamespace(output_text=json.dumps(self.output))


class PerceptionHarnessTests(unittest.TestCase):
    def test_clear_local_prediction_does_not_trigger_remote_call(self):
        gateway = FakeGateway()
        local = FakeLocal({"emotion": "neutral", "confidence": .95, "signals": {
            "keyword_model_disagreement": False, "model_margin": .5}})
        result = ConfidenceAwarePerceptionHarness(local, gateway).detect_emotion("The report is attached.")
        self.assertEqual("neutral", result["emotion"])
        self.assertFalse(result["perception_metadata"]["escalated"])
        self.assertEqual([], gateway.calls)

    def test_model_and_keyword_disagreement_escalates_structured(self):
        gateway = FakeGateway({"emotion": "anxious", "ambiguous": False})
        local = FakeLocal({"emotion": "happy", "confidence": .95, "signals": {
            "keyword_model_disagreement": True, "model_margin": .4}})
        result = ConfidenceAwarePerceptionHarness(local, gateway).detect_emotion("I feel worried.")
        self.assertEqual("anxious", result["emotion"])
        self.assertIsNone(result["confidence"])
        self.assertEqual("selective_luna_second_stage", result["source"])
        self.assertIn("keyword_model_disagreement", result["perception_metadata"]["trigger_reasons"])
        self.assertEqual(1, result["perception_metadata"]["resolver_provider_calls"])
        self.assertTrue(gateway.calls[0]["structured"])
        self.assertEqual("json_schema", "json_schema" if gateway.calls[0]["schema"] else "")

    def test_mixed_and_negated_text_escalates_and_preserves_uncertainty(self):
        for text in ("I am excited but worried about the change.", "I am not angry with my friend."):
            with self.subTest(text=text):
                gateway = FakeGateway({"emotion": "anxious", "ambiguous": True})
                local = FakeLocal({"emotion": "neutral", "confidence": .95, "signals": {
                    "keyword_model_disagreement": False, "model_margin": .5}})
                result = ConfidenceAwarePerceptionHarness(local, gateway).detect_emotion(text)
                self.assertTrue(result["perception_metadata"]["escalated"])
                self.assertTrue(result["perception_metadata"]["ambiguous"])
                self.assertEqual("anxious", result["emotion"])

    def test_bad_resolver_output_or_provider_error_keeps_local_fallback(self):
        local = FakeLocal({"emotion": "sad", "confidence": .7, "signals": {
            "keyword_model_disagreement": False, "model_margin": .5}})
        for gateway in (FakeGateway({"emotion": "diagnosed", "ambiguous": False}), FakeGateway(fail=True)):
            result = ConfidenceAwarePerceptionHarness(local, gateway).detect_emotion(
                "I am happy but uncertain about the change.")
            self.assertEqual("sad", result["emotion"])
            self.assertTrue(result["perception_metadata"]["fallback_used"])

    def test_classifier_exposes_raw_agreement_and_margin_without_changing_label(self):
        agent = PerceptionAgent.__new__(PerceptionAgent)
        agent.emotion_keywords = {}
        agent.negation_words = set()
        agent.strong_words = set()
        agent.use_model = True
        agent.classifier = lambda _text: [[{"label": "nervousness", "score": .48},
                                           {"label": "sadness", "score": .44},
                                           {"label": "joy", "score": .08}]]
        result = agent.detect_emotion("Thinking about tomorrow.")
        self.assertEqual("fearful", result["emotion"])
        self.assertAlmostEqual(.04, result["signals"]["model_margin"])
        self.assertIsNone(result["signals"]["keyword_emotion"])


if __name__ == "__main__":
    unittest.main()
