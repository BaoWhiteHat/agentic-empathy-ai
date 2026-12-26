import asyncio
import unittest

from agent.safety_v3 import Decision
from soulmate_runtime.preactivation import plan_sources
import test_langgraph_runtime as fixtures


class PreActivationTests(unittest.TestCase):
    setUp = fixtures.GraphRuntimeTests.setUp
    def test_narrow_plan_and_ambiguity(self):
        self.assertFalse(plan_sources("Define empathy", "preactivate_selective").knowledge)
        p = plan_sources("I am anxious about my studies", "preactivate_selective")
        self.assertTrue(p.knowledge and p.memory and p.profile)
        self.assertTrue(plan_sources("Define empathy", "dynamic_agentic").knowledge)

    def test_actual_retrieval_is_gated(self):
        history = [{"turns": [{"role": "user", "content": "A past fact"}]}]
        _, route, _ = asyncio.run(self.runtime.process_brain_agentic(
            "Define empathy", "owner", "neutral", contextual_history=history,
            configuration={"mode": "preactivate_selective"},
            precomputed_safety=Decision("normal_support", "fixture"), persist_turn=False))
        self.assertEqual(self.knowledge.calls, 0)
        self.assertFalse(route["rag_retrieval_active"])
        self.assertFalse(route["use_memory"])
        self.assertFalse(any(e.get("agent") == "provided_history" for e in route["runtime_trace"]))

    def test_restricted_route_never_preplans(self):
        _, route, _ = asyncio.run(self.runtime.process_brain_agentic(
            "I am going to hurt myself tonight.", "owner", "neutral",
            configuration={"mode": "preactivate_selective"}, persist_turn=False))
        self.assertEqual(self.knowledge.calls, 0)
        self.assertFalse(any(e.get("event") == "preactivation" for e in route["runtime_trace"]))

    def test_conservative_progressive_retains_implicit_memory_but_honors_opt_out(self):
        implicit = plan_sources("Can you help me with the next step in my plan?",
                                "progressive_conservative_v2")
        opted_out = plan_sources("Don't use anything from earlier chats; define empathy.",
                                 "progressive_conservative_v2")
        standalone = plan_sources("Define empathy", "progressive_conservative_v2")
        self.assertTrue(implicit.memory)
        self.assertFalse(opted_out.memory)
        self.assertFalse(standalone.memory)

    def test_progressive_mode_bounds_initial_history_and_labels_context_use(self):
        history = [{"session_id": "s1", "turns": [
            {"role": "user", "content": f"I planned a short study session number {i}."},
            {"role": "assistant", "content": f"We can return to session number {i}."},
        ]} for i in range(6)]
        _, route, _ = asyncio.run(self.runtime.process_brain_agentic(
            "Can you help me with the next step in my plan?", "owner", "neutral",
            contextual_history=history,
            configuration={"mode": "progressive_conservative_v2"},
            precomputed_safety=Decision("normal_support", "fixture"), persist_turn=False))
        self.assertTrue(route["use_memory"])
        self.assertEqual(route["context_use_mode"], "implicit_continuity")
        operational = route["operational_metrics"]
        self.assertEqual(operational["memory_selection_policy"], "progressive_top3_450_tokens")
        self.assertLessEqual(operational["selected_turns"], 3)
        self.assertLessEqual(operational["selected_memory_tokens"], 450)


class HybridPlannerTests(unittest.TestCase):
    setUp = fixtures.GraphRuntimeTests.setUp
    def test_skips_workers_only_after_valid_plan(self):
        from types import SimpleNamespace
        original = self.gateway.respond
        def response(messages, *, schema=None, structured=False, **kwargs):
            if schema and "memory" in schema.get("properties", {}):
                return SimpleNamespace(output_text='{"memory":"skip","knowledge":"skip"}')
            return original(messages, schema=schema, structured=structured, **kwargs)
        self.gateway.respond = response
        _, route, _ = asyncio.run(self.runtime.process_brain_agentic(
            "I feel sad today", "owner", "neutral",
            contextual_history=[{"turns":[{"role":"user","content":"past"}]}],
            configuration={"mode":"preactivate_hybrid"},
            precomputed_safety=Decision("normal_support", "fixture"), persist_turn=False))
        self.assertEqual(self.knowledge.calls, 0)
        self.assertFalse(route["use_memory"])
        self.assertFalse(route["rag_retrieval_active"])

    def test_invalid_plan_fails_open_to_all_authorized_sources(self):
        from types import SimpleNamespace
        original = self.gateway.respond
        def response(messages, *, schema=None, structured=False, **kwargs):
            if schema and "memory" in schema.get("properties", {}):
                return SimpleNamespace(output_text='{}')
            return original(messages, schema=schema, structured=structured, **kwargs)
        self.gateway.respond = response
        _, route, _ = asyncio.run(self.runtime.process_brain_agentic(
            "I feel sad today", "owner", "neutral", configuration={"mode":"preactivate_hybrid"},
            precomputed_safety=Decision("normal_support", "fixture"), persist_turn=False))
        self.assertEqual(self.knowledge.calls, 1)
        event = next(e for e in route["runtime_trace"] if e.get("event") == "preactivation")
        self.assertTrue(event["fallback"])


class MemoryEmbeddingTests(unittest.TestCase):
    setUp = fixtures.GraphRuntimeTests.setUp
    def test_memory_retains_semantic_query_when_knowledge_skipped(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        original = self.gateway.respond
        def response(messages, *, schema=None, structured=False, **kwargs):
            if schema and "memory" in schema.get("properties", {}):
                return SimpleNamespace(output_text='{"memory":"retrieve","knowledge":"skip"}')
            return original(messages, schema=schema, structured=structured, **kwargs)
        self.gateway.respond = response
        calls = []
        self.gateway.embeddings = SimpleNamespace(create=lambda **kw: (calls.append(kw) or
            SimpleNamespace(data=[SimpleNamespace(embedding=[0.1,0.2])])))
        memory = SimpleNamespace(driver=object(), get_semantic_candidates=lambda *a: [])
        self.system.memory = memory
        row = {"input":"I take the bus", "response":"Okay", "time":1,
               "record_id":"synthetic:1", "source":"test"}
        with patch('soulmate_runtime.graph.graph_candidates',return_value=[row]), \
             patch('soulmate_runtime.graph.get_style_profile',return_value={}):
            _, route, _ = asyncio.run(self.runtime.process_brain_agentic(
                "Which bus?", "owner", "neutral", configuration={"mode":"preactivate_hybrid_v2"},
                precomputed_safety=Decision("normal_support", "fixture"), persist_turn=False))
        self.assertEqual(self.knowledge.calls, 0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(route['operational_metrics']['query_embedding_source'], 'memory_query')


class FactorialTests(unittest.TestCase):
    setUp = fixtures.GraphRuntimeTests.setUp
    def test_fixed_plans_gate_actual_knowledge_worker(self):
        for mode, expect in [('factorial_none',0),('factorial_k',1)]:
            self.knowledge.calls=0
            _,route,_=asyncio.run(self.runtime.process_brain_agentic(
                'A routine would help', 'owner','neutral',configuration={'mode':mode},
                precomputed_safety=Decision('normal_support','fixture'),persist_turn=False))
            self.assertEqual(self.knowledge.calls,expect)
            self.assertEqual(route['rag_retrieval_active'],bool(expect))
            self.assertFalse(route['use_memory'])
            self.assertFalse(route['use_ocean'])
