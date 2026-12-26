from __future__ import annotations

import asyncio
import contextlib
import io
import unittest
from types import SimpleNamespace

from agent.inference import InferenceAgent
from agent.memory import GraphMemory
from agent.perception import PerceptionAgent
from core.engine import AgenticEmpathySystem


SENSITIVE_SENTINEL = "PRIVATE_SYNTHETIC_PROMPT_SENTINEL"


class FailingSession:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def run(self, *_args, **_kwargs):
        raise RuntimeError(SENSITIVE_SENTINEL)


class FailingDriver:
    def session(self):
        return FailingSession()


class PrivacyLoggingTests(unittest.TestCase):
    def test_graph_memory_errors_never_print_exception_payloads(self):
        memory = GraphMemory.__new__(GraphMemory)
        memory.driver = FailingDriver()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            memory.add_turn("synthetic-user", SENSITIVE_SENTINEL, "sad", "response")
            memory.get_user_profile("synthetic-user")
            memory.save_narrative_profile("synthetic-user", SENSITIVE_SENTINEL)
            memory.add_reflection("synthetic-user", "title", SENSITIVE_SENTINEL)
        self.assertNotIn(SENSITIVE_SENTINEL, output.getvalue())
        self.assertIn("RuntimeError", output.getvalue())

    def test_inference_and_perception_errors_never_print_input_payloads(self):
        class FailingChain:
            def invoke(self, *_args, **_kwargs):
                raise RuntimeError(SENSITIVE_SENTINEL)

        inference = InferenceAgent.__new__(InferenceAgent)
        inference.chain_ocean = FailingChain()
        inference.chain_reflect = FailingChain()
        perception = PerceptionAgent.__new__(PerceptionAgent)
        perception.emotion_keywords = {}
        perception.negation_words = set()
        perception.strong_words = set()
        perception.use_model = True

        class FailingClassifier:
            def __call__(self, *_args, **_kwargs):
                raise RuntimeError(SENSITIVE_SENTINEL)

        perception.classifier = FailingClassifier()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            inference.infer_traits(SENSITIVE_SENTINEL, "sad", "normal", "")
            inference.reflect_on_history(SENSITIVE_SENTINEL, "")
            perception.detect_emotion(SENSITIVE_SENTINEL)
        self.assertNotIn(SENSITIVE_SENTINEL, output.getvalue())
        self.assertIn("RuntimeError", output.getvalue())

    def test_background_personality_and_history_inference_are_inert_without_consent(self):
        class Forbidden:
            def __getattribute__(self, name):
                raise AssertionError(f"unexpected sensitive access: {name}")

        engine = AgenticEmpathySystem.__new__(AgenticEmpathySystem)
        engine.memory = Forbidden()
        engine.inference = Forbidden()
        engine.user_turn_counters = {}

        asyncio.run(engine.background_learning(SENSITIVE_SENTINEL, "synthetic-user", "sad"))
        asyncio.run(engine.manage_reflection("synthetic-user"))
        engine._run_reflection_logic("synthetic-user")
        self.assertEqual(engine.user_turn_counters, {})


if __name__ == "__main__":
    unittest.main()
