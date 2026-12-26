"""Offline tests for adaptive routing, explicit consent and authentication."""
import asyncio
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'backend'))
from agent.adaptive_memory_v3 import AdaptiveMemorySelectorV3
from agent.safety_v3 import Decision
from core.engine_adaptive_v3 import SoulMateAdaptiveV3
from core.engine_v3 import SoulMateV3
import core.engine_adaptive_v3 as engine
from core.auth import AuthenticationMiddleware, owned_path
from api.profile import router
from fastapi import FastAPI
from fastapi.testclient import TestClient
from core.dependencies import get_system


class Dialogue:
    def __init__(self): self.llm = self; self.prompts = []
    def bind(self, **kwargs): return self
    def invoke(self, prompt):
        self.prompts.append(prompt)
        return SimpleNamespace(content='A response.', usage_metadata={}, response_metadata={})


class AdaptiveTests(unittest.TestCase):
    def system(self):
        memory = SimpleNamespace(driver=object(), get_semantic_candidates=Mock(return_value=[]), add_turn=Mock())
        knowledge = SimpleNamespace(retrieve_examples_with_embedding=Mock(return_value=('example', [1.0], .8)))
        return SimpleNamespace(memory=memory, knowledge=knowledge, dialogue=Dialogue(),
            safety=SimpleNamespace(policy=SimpleNamespace(immediate_response=lambda *a: 'Safety response')))

    def test_threshold_and_consent(self):
        selector = AdaptiveMemorySelectorV3(object())
        self.assertFalse(selector.should_rank([{}] * 20)); self.assertTrue(selector.should_rank([{}] * 21))
        system = self.system(); selector = SimpleNamespace(should_rank=Mock(return_value=False), for_user=Mock())
        with patch.object(engine, 'graph_candidates', return_value=[{'input': 'fact', 'response': '', 'time': 1}]), \
             patch.object(engine, 'get_style_profile', return_value={}), \
             patch.object(engine, 'remote_ranking_consent', return_value=True):
            _, route, _ = asyncio.run(SoulMateAdaptiveV3(system, memory_selector=selector).process_brain_agentic(
                'fact', 'owner', 'neutral', precomputed_safety=Decision('normal_support', 'test'), persist_turn=False))
        selector.for_user.assert_not_called()
        self.assertEqual(route['operational_metrics']['memory_ranking']['status'], 'hybrid_selected')

    def test_history_opt_out_precedes_graph_and_remote_calls(self):
        system = self.system(); selector = SimpleNamespace(should_rank=Mock(return_value=True), for_user=Mock())
        with patch.object(engine, 'graph_candidates', side_effect=AssertionError('history accessed')), \
             patch.object(engine, 'get_style_profile', return_value={}):
            _, route, _ = asyncio.run(SoulMateAdaptiveV3(system, memory_selector=selector).process_brain_agentic(
                'Do not use my previous history. Hello.', 'owner', 'neutral',
                precomputed_safety=Decision('normal_support', 'test'), persist_turn=False))
        self.assertFalse(route['use_memory']); self.assertTrue(route['rag_retrieval_active'])
        selector.for_user.assert_not_called(); system.memory.add_turn.assert_not_called()

    def test_restricted_precedes_all_context(self):
        system = self.system()
        with patch.object(engine, 'graph_candidates', side_effect=AssertionError('history accessed')):
            _, route, _ = asyncio.run(SoulMateAdaptiveV3(system).process_brain_agentic(
                'message', 'owner', 'neutral', precomputed_safety=Decision('uncertain', 'test'), persist_turn=False))
        self.assertFalse(route['rag_retrieval_active']); system.knowledge.retrieve_examples_with_embedding.assert_not_called()

    def test_single_turn_prompt_matches_b1_runtime(self):
        system = self.system(); system.memory = None
        safety = Decision('normal_support', 'test')
        asyncio.run(SoulMateV3(system).process_brain_agentic('hello', 'owner', 'neutral', precomputed_safety=safety))
        asyncio.run(SoulMateAdaptiveV3(system).process_brain_agentic(
            'hello', 'owner', 'neutral', precomputed_safety=safety, persist_turn=False))
        self.assertEqual(system.dialogue.prompts[0], system.dialogue.prompts[1])

    def test_endpoint_owner_and_csrf(self):
        app = FastAPI(); app.add_middleware(AuthenticationMiddleware); app.include_router(router)
        app.dependency_overrides[get_system] = lambda: SimpleNamespace(memory=SimpleNamespace(driver=object()))
        env = {'SOULMATE_AUTH_TOKENS': '{"alice":"' + 'a'*32 + '","bob":"' + 'b'*32 + '"}'}
        with patch.dict(os.environ, env), patch('api.profile.set_remote_ranking_permission') as setter:
            client = TestClient(app); auth = {'Authorization': 'Bearer ' + 'a'*32}
            self.assertEqual(owned_path('/api/memory-ranking/alice'), 'alice')
            self.assertEqual(client.put('/api/memory-ranking/bob', headers=auth, json={'consent': True}).status_code, 403)
            self.assertEqual(client.put('/api/memory-ranking/alice', json={'consent': True}).status_code, 401)
            self.assertEqual(client.put('/api/memory-ranking/alice', headers=auth, json={'consent': 'true'}).status_code, 422)
            self.assertEqual(client.put('/api/memory-ranking/alice', headers=auth, json={'consent': True}).status_code, 200)
            setter.assert_called_once()


if __name__ == '__main__': unittest.main()
