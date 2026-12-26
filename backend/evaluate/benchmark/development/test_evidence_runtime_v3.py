"""Offline checks for the consented evidence runtime."""
import asyncio
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'backend'))
from agent.context_evidence_v3 import format_memory, token_count
from agent.evidence_router_v3 import EvidenceContextRouterV3
from agent.listwise_memory_v3 import ListwiseMemorySelectorV3, remote_ranking_consent
from agent.safety_v3 import Decision
from core.engine_evidence_v3 import SoulMateEvidenceV3
import core.engine_evidence_v3 as engine_module


class Dialogue:
    def __init__(self): self.llm = self
    def bind(self, **kwargs): return self
    def invoke(self, prompt): return SimpleNamespace(content='A supportive response.', usage_metadata={}, response_metadata={})


class RuntimeTests(unittest.TestCase):
    def system(self):
        memory = SimpleNamespace(driver=object(), get_semantic_candidates=Mock(return_value=[]), add_turn=Mock())
        knowledge = SimpleNamespace(retrieve_examples_with_embedding=Mock(return_value=('example', [1.0], .8)))
        return SimpleNamespace(memory=memory, knowledge=knowledge, dialogue=Dialogue(),
                               safety=SimpleNamespace(policy=SimpleNamespace(immediate_response=lambda *a: 'Safety response')))

    def test_restricted_has_no_context_access(self):
        system = self.system()
        with patch.object(engine_module, 'graph_candidates', side_effect=AssertionError('graph accessed')):
            result = asyncio.run(SoulMateEvidenceV3(system).process_brain_agentic('message', 'owner', 'neutral',
                precomputed_safety=Decision('uncertain', 'test'), persist_turn=False))
        self.assertFalse(result[1]['rag_retrieval_active'])
        system.knowledge.retrieve_examples_with_embedding.assert_not_called()
        system.memory.add_turn.assert_not_called()

    def test_read_only_paired_run_and_consent(self):
        system = self.system()
        selector = SimpleNamespace(select=Mock(return_value=([], {'status': 'ranked'})))
        with patch.object(engine_module, 'graph_candidates', return_value=[]), \
             patch.object(engine_module, 'get_style_profile', return_value={}), \
             patch.object(engine_module, 'remote_ranking_consent', return_value=False):
            asyncio.run(SoulMateEvidenceV3(system, memory_selector=selector).process_brain_agentic(
                'hello', 'owner', 'neutral', precomputed_safety=Decision('normal_support', 'test'), persist_turn=False))
        selector.select.assert_not_called()
        system.memory.add_turn.assert_not_called()

    def test_ranking_failure_falls_back_without_writing(self):
        system = self.system()
        selector = SimpleNamespace(select=Mock(side_effect=ValueError('bad response')))
        with patch.object(engine_module, 'graph_candidates', return_value=[]), \
             patch.object(engine_module, 'get_style_profile', return_value={}), \
             patch.object(engine_module, 'remote_ranking_consent', return_value=True):
            _, route, _ = asyncio.run(SoulMateEvidenceV3(system, memory_selector=selector, audit_selection=True)
                .process_brain_agentic('hello', 'owner', 'neutral', precomputed_safety=Decision('normal_support', 'test'),
                                       persist_turn=False))
        self.assertEqual(route['operational_metrics']['memory_ranking']['status'], 'hybrid_fallback')
        system.memory.add_turn.assert_not_called()

    def test_owner_consent_and_special_text(self):
        session = Mock(); session.__enter__ = Mock(return_value=session); session.__exit__ = Mock(return_value=False)
        session.run.return_value.single.return_value = {'consent': True}
        memory = SimpleNamespace(driver=SimpleNamespace(session=lambda: session))
        self.assertTrue(remote_ranking_consent(memory, 'owner-1'))
        self.assertEqual(session.run.call_args.kwargs['user_id'], 'owner-1')
        self.assertGreater(token_count(format_memory([{'time': 1700000000, 'input': '<|endoftext|>', 'response': ''}])), 0)

    def test_explicit_preferences_preserved(self):
        router = EvidenceContextRouterV3()
        profile = {'source': 'user_provided', 'consent': True, 'traits': {'openness': .9}}
        route = router.decide('Do not use my previous history. Be brief.', 'old facts', profile, rag_available=True, rag_relevance=.8)
        self.assertFalse(route.memory); self.assertFalse(route.ocean); self.assertTrue(route.rag)


if __name__ == '__main__': unittest.main()
