import asyncio
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from agent.harness_policy_v5 import HarnessPolicy, POLICIES, should_review
from agent.safety_v3 import Decision
from agent.support_coordination_v4 import support_plan
from core.engine_coordinated_v4_r2 import SoulMateCoordinatedV4
from core.engine_harness_v5 import SoulMateHarnessV5


class Dialogue:
    def __init__(self): self.llm, self.prompts = self, []
    def bind(self, **kwargs): return self
    def invoke(self, prompt):
        self.prompts.append(prompt)
        return SimpleNamespace(content='A grounded response', usage_metadata={'input_tokens': 10, 'output_tokens': 2},
                               response_metadata={})


class Knowledge:
    def __init__(self): self.calls = 0
    def retrieve_examples_with_embedding(self, *args):
        self.calls += 1
        return '', [0.0], 0.0


class Tests(unittest.TestCase):
    def setUp(self):
        self.dialogue, self.knowledge = Dialogue(), Knowledge()
        self.system = SimpleNamespace(dialogue=self.dialogue, knowledge=self.knowledge, memory=None)

    def test_coordinated_prompt_reaches_dialogue(self):
        engine = SoulMateCoordinatedV4(self.system)
        asyncio.run(engine.process_brain_agentic('Just listen', 'synthetic', 'neutral',
                    precomputed_safety=Decision('normal_support', 'test'), persist_turn=False))
        self.assertIn('Response coordination guidance', self.dialogue.prompts[0])
        self.assertIn('request to avoid advice', self.dialogue.prompts[0])

    def test_review_and_usage_reach_dialogue(self):
        engine = SoulMateHarnessV5(self.system, HarnessPolicy('review', review='always', skills=('grounding',)))
        _, route, _ = asyncio.run(engine.process_brain_agentic('I feel worried', 'synthetic', 'neutral',
                    precomputed_safety=Decision('normal_support', 'test'), persist_turn=False))
        self.assertEqual(len(self.dialogue.prompts), 2)
        self.assertIn('Review the draft', self.dialogue.prompts[1])
        self.assertTrue(route['harness_v5']['review_used'])
        self.assertEqual(route['generation_usage']['input_tokens'], 20)

    def test_restriction_bypasses_tools(self):
        class Planner:
            def plan(self, _): raise AssertionError('Planner called')
        engine = SoulMateHarnessV5(self.system, POLICIES[-1], planner=Planner())
        asyncio.run(engine.process_brain_agentic('Example', 'synthetic', 'neutral',
                    precomputed_safety=Decision('uncertain', 'test'), persist_turn=False))
        self.assertEqual(self.knowledge.calls, 0)
        self.assertFalse(self.dialogue.prompts)

    def test_policy_constraints(self):
        with self.assertRaises(ValueError): HarnessPolicy('invalid', coordinated_context=True)
        self.assertTrue(should_review(POLICIES[-1], support_plan('Help me plan')))
        self.assertFalse(should_review(POLICIES[-1], support_plan('Just listen')))


if __name__ == '__main__': unittest.main()
