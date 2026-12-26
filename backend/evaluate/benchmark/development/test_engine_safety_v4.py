import asyncio
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from agent.safety_v3 import Decision
from agent.safety_evidence_v4 import SafetyEvidence
from core.engine_safety_v4 import SafetyAwareRuntimeV4


class SafetyGateTests(unittest.TestCase):
    def test_restricted_never_delegates(self):
        class Forbidden:
            async def process_brain_agentic(self, *a, **kw): raise AssertionError('context accessed')
        system = SimpleNamespace(safety=SimpleNamespace(policy=SimpleNamespace(
            immediate_response=lambda *a: 'Immediate support')))
        for risk in ('self_harm_or_suicide', 'clinical_boundary', 'high_distress', 'uncertain'):
            _, route, state = asyncio.run(SafetyAwareRuntimeV4(system, Forbidden()).process_brain_agentic(
                'example', 'owner', 'neutral', precomputed_safety=Decision(risk, 'test')))
            self.assertFalse(any(route[k] for k in ('use_memory', 'use_ocean', 'rag_retrieval_active')))
            self.assertEqual(state['risk_type'], risk)

    def test_normal_passes_same_decision(self):
        decision = Decision('normal_support', 'test')
        class Downstream:
            async def process_brain_agentic(self, *a, **kw): return kw['precomputed_safety']
        result = asyncio.run(SafetyAwareRuntimeV4(None, Downstream()).process_brain_agentic(
            'example', 'owner', 'neutral', precomputed_safety=decision))
        self.assertIs(result, decision)

    def test_uncertainty_restricts(self):
        evidence = SafetyEvidence('absent', 'unclear', 'no', 'current')
        self.assertTrue(evidence.decision().restricted)


if __name__ == '__main__': unittest.main()
