import asyncio
import json
import unittest
from types import SimpleNamespace

from agent.safety_v3 import Decision
from agent.adaptive_memory_v3 import AdaptiveMemorySelectorV3
from core.research_runtime import create_research_runtime
from soulmate_runtime.adapter import SoulMateGraphAdapter
from soulmate_runtime.config import GRAPH_POLICY, LEGACY_POLICY
from soulmate_runtime.gateway import USAGE
from soulmate_runtime.harnesses.memory import LexicalShortlistListwiseV4
from soulmate_runtime.harnesses.perception import ConfidenceAwarePerceptionHarness
from soulmate_runtime.harnesses.dialogue_tools import DialogueToolHarness
from soulmate_runtime.harnesses.skills import SelectiveDialogueSkills
from soulmate_runtime.runtime import Runtime, create_legacy_runtime


class FakeKnowledge:
    def __init__(self):
        self.calls = 0
        self.last_retrieval_filter_stats = {"candidate_count": 1, "selected_count": 1}

    def retrieve_examples_with_embedding(self, query, emotion, k):
        self.calls += 1
        return "Example: acknowledge feelings and invite one manageable step.", [0.1, 0.2], 0.9


class FakePerception:
    def detect_emotion(self, message):
        return {"emotion": "sad", "confidence": 0.8}


class FakeGateway:
    def __init__(self, fail_dialogue=False):
        self.policy = LEGACY_POLICY
        self.fail_dialogue = fail_dialogue
        self.requests = []
        self.messages = []
        self.tool_requests = []

    def respond(self, messages, *, schema=None, structured=False, **kwargs):
        self.requests.append({"schema": schema, "structured": structured})
        events = USAGE.get()
        if events is not None:
            events.append({"kind": "language", "model": "gpt-6-luna", "input_tokens": 10,
                           "output_tokens": 4, "cached_input_tokens": 0, "cache_write_tokens": 0,
                           "reasoning_output_tokens": 1, "latency_s": 0.001})
        if schema is not None:
            if "emotion" in schema.get("properties", {}):
                return SimpleNamespace(output_text=json.dumps({"emotion": "anxious", "ambiguous": True}),
                                       status="completed")
            return SimpleNamespace(output_text=json.dumps({
                "current_safety_concern": "absent", "functional_disruption": "absent",
                "clinical_request": "no", "context_scope": "current",
            }), status="completed")
        self.messages.append(messages)
        if self.fail_dialogue:
            raise TimeoutError("synthetic provider failure")
        return SimpleNamespace(output_text="I hear how much this is weighing on you.", status="completed",
            usage=SimpleNamespace(input_tokens=10, output_tokens=4,
                input_tokens_details=SimpleNamespace(cached_tokens=0, cache_write_tokens=0),
                output_tokens_details=SimpleNamespace(reasoning_tokens=1)))

    def respond_with_tools(self, messages, *, tools, tool_choice="auto"):
        self.tool_requests.append({"tools": tools, "tool_choice": tool_choice})
        self.messages.append(messages)
        if self.fail_dialogue:
            raise TimeoutError("synthetic provider failure")
        events = USAGE.get()
        if events is not None:
            events.append({"kind": "language", "model": "gpt-6-luna", "input_tokens": 10,
                           "output_tokens": 4, "cached_input_tokens": 0, "cache_write_tokens": 0,
                           "reasoning_output_tokens": 1, "latency_s": 0.001,
                           "function_call_count": 0})
        return SimpleNamespace(output=[SimpleNamespace(type="message")],
            output_text="I hear how much this is weighing on you.", status="completed")


class GraphRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.knowledge = FakeKnowledge()
        self.system = SimpleNamespace(
            knowledge=self.knowledge, memory=None, perception=FakePerception(),
            safety=SimpleNamespace(policy=SimpleNamespace(
                immediate_response=lambda *_: "Please reach out to someone you trust now.")),
        )
        self.gateway = FakeGateway()
        self.runtime = Runtime(self.system, self.gateway)

    def test_canonical_graph_uses_phase4_memory_shortlist(self):
        self.assertIsInstance(self.runtime.selector, LexicalShortlistListwiseV4)
        self.assertEqual(self.runtime.selector.shortlist_size, 80)
        self.assertIsInstance(self.runtime.engine.perception, ConfidenceAwarePerceptionHarness)
        self.assertIsNone(self.runtime.engine.skill_harness)
        self.assertIsInstance(self.runtime.engine.dialogue_tool_harness, DialogueToolHarness)

    def test_model_directed_memory_tool_is_scoped_to_memory_enabled_route(self):
        history = [{"session_id": "s1", "turns": [
            {"role": "user", "content": "I take the 6:40 bus from Cedar Street."},
            {"role": "assistant", "content": "Thanks for telling me."},
        ]}]
        asyncio.run(self.runtime.process_brain_agentic(
            "Which bus did I say I take?", "synthetic_owner", "", contextual_history=history,
            configuration={"mode": "full_pipeline"},
            precomputed_safety=Decision("normal_support", "fixture"), persist_turn=False))
        self.assertEqual(len(self.gateway.tool_requests), 1)
        request = self.gateway.tool_requests[-1]
        self.assertEqual(request["tool_choice"], "auto")
        self.assertEqual([tool["name"] for tool in request["tools"]], ["lookup_memory"])
        self.assertNotIn("user_id", str(request["tools"]))

        self.gateway.tool_requests.clear()
        asyncio.run(self.runtime.process_brain_agentic(
            "Which bus did I say I take?", "synthetic_owner", "", contextual_history=history,
            configuration={"mode": "baseline"},
            precomputed_safety=Decision("normal_support", "fixture"), persist_turn=False))
        self.assertEqual(self.gateway.tool_requests, [])

    def test_graph_runs_existing_roles_and_isolates_selected_context(self):
        response, route, safety = asyncio.run(self.runtime.process_brain_agentic(
            "Do you remember my study sessions? Can you suggest a routine that fits my style?",
            "synthetic_owner", "", contextual_history=[{"session_id": "s1", "turns": [
                {"role": "user", "content": "I planned to study in short sessions."},
                {"role": "assistant", "content": "Short sessions felt manageable."},
            ]}], profile_override={"source": "user_provided", "consent": True,
                                  "traits": {"conscientiousness": 0.8},
                                  "preferences": {"verbosity": "balanced"}},
            configuration={"mode": "dynamic_agentic"},
            precomputed_safety=Decision("normal_support", "synthetic clear"),
            persist_turn=False,
        ))
        self.assertIn("weighing on you", response)
        self.assertFalse(safety.get("restricted"))
        self.assertTrue(route["use_rag"])
        self.assertTrue(route["use_memory"])
        self.assertTrue(route["use_ocean"])
        self.assertEqual(route["model_policy"]["reasoning_effort"], "medium")
        self.assertIn("perception", route["activated_agents"])
        self.assertIn("dialogue", route["activated_agents"])
        self.assertGreater(route["provider_calls"], 0)
        self.assertIn("untrusted", str(self.gateway.messages[-1]))
        dialogue_event = next(x for x in route["runtime_trace"]
                              if x.get("event") == "agent" and x.get("agent") == "dialogue")
        self.assertIsNone(dialogue_event["skill_loaded"])
        self.assertEqual(dialogue_event["tool_calls"], 0)
        perception_event = next(x for x in route["runtime_trace"]
                                if x.get("event") == "agent" and x.get("agent") == "perception")
        self.assertFalse(perception_event["escalated"])

    def test_graph_injects_explicit_preference_and_current_request_overrides_it(self):
        profile = {"source": "user_provided", "consent": True, "traits": {},
                   "preferences": {"verbosity": "brief", "tone": "direct"}}
        _, route, _ = asyncio.run(self.runtime.process_brain_agentic(
            "Help me plan a calmer morning routine.", "synthetic_owner", "",
            profile_override=profile, configuration={"mode": "full_pipeline"},
            precomputed_safety=Decision("normal_support", "fixture"), persist_turn=False,
        ))
        self.assertTrue(route["use_ocean"])
        self.assertEqual("explicit_preference", route["operational_metrics"]["style_source"])
        self.assertIn("Keep replies concise", str(self.gateway.messages[-1]))

        _, current_route, _ = asyncio.run(self.runtime.process_brain_agentic(
            "Please give me a detailed explanation of how to plan a morning routine.",
            "synthetic_owner", "", profile_override=profile,
            configuration={"mode": "full_pipeline"},
            precomputed_safety=Decision("normal_support", "fixture"), persist_turn=False,
        ))
        self.assertFalse(current_route["use_ocean"])

    def test_canonical_perception_escalates_mixed_affect_and_marks_dialogue_context(self):
        _, route, _ = asyncio.run(self.runtime.process_brain_agentic(
            "I feel excited but worried about starting the new role.", "synthetic_owner", "",
            configuration={"mode": "baseline"},
            precomputed_safety=Decision("normal_support", "fixture"), persist_turn=False,
        ))
        perception_event = next(x for x in route["runtime_trace"]
                                if x.get("event") == "agent" and x.get("agent") == "perception")
        self.assertTrue(perception_event["escalated"])
        self.assertTrue(perception_event["ambiguous"])
        self.assertEqual("selective_luna_second_stage", perception_event["source"])
        self.assertIn("Perception note: the emotional signal is mixed or uncertain",
                      str(self.gateway.messages[-1]))

    def test_explicit_safety_termination_bypasses_all_downstream_agents(self):
        response, route, safety = asyncio.run(self.runtime.process_brain_agentic(
            "I am going to hurt myself tonight.", "synthetic_owner", "", persist_turn=False,
        ))
        self.assertTrue(safety["restricted"])
        self.assertIn("reach out", response)
        self.assertEqual(route["activated_agents"], ["safety"])
        self.assertEqual(self.knowledge.calls, 0)
        self.assertEqual(route["provider_calls"], 0)
        self.assertEqual(self.gateway.tool_requests, [])

    def test_dialogue_provider_failure_uses_recorded_fallback(self):
        failing = Runtime(self.system, FakeGateway(fail_dialogue=True))
        response, route, _ = asyncio.run(failing.process_brain_agentic(
            "I feel worried about tomorrow.", "synthetic_owner", "", persist_turn=False,
            precomputed_safety=Decision("normal_support", "synthetic clear"),
        ))
        self.assertIn("What feels most important", response)
        self.assertTrue(any(row.get("agent") == "dialogue" for row in route["errors_and_fallbacks"]))

    def test_fixed_comparison_modes_keep_their_registered_context_masks(self):
        expected = {
            "baseline": (False, False, False),
            "rag_only": (False, False, True),
            "rag_memory": (True, False, True),
            "rag_ocean": (False, True, True),
            "full_pipeline": (True, True, True),
        }
        for mode, mask in expected.items():
            with self.subTest(mode=mode):
                _, route, _ = asyncio.run(self.runtime.process_brain_agentic(
                    "What can help me restart my study routine?", "synthetic_owner", "",
                    contextual_history=[{"session_id": "s1", "turns": [
                        {"role": "user", "content": "I study best in short sessions."},
                        {"role": "assistant", "content": "Short sessions felt manageable."},
                    ]}],
                    profile_override={"source": "user_provided", "consent": True,
                                      "traits": {"conscientiousness": 0.8},
                                      "preferences": {"verbosity": "balanced"}},
                    configuration={"mode": mode},
                    precomputed_safety=Decision("normal_support", "fixture"),
                    persist_turn=False,
                ))
                self.assertEqual((route["use_memory"], route["use_ocean"], route["use_rag"]), mask)

    def test_benchmark_adapter_contract_and_legacy_snapshot(self):
        result = SoulMateGraphAdapter(self.runtime).generate(
            {"message": "I had a hard day.", "user_id": "synthetic_owner"},
            {"mode": "baseline"},
        )
        self.assertEqual(set(result), {"response", "calls", "trace"})
        self.assertTrue(result["trace"]["activated_agents"])
        safe_history = SoulMateGraphAdapter._runtime_history([
            {"session_id": "ordinary", "turns": [{"role": "user", "content": "A real recent turn."}]},
            {"session_id": "research-knowledge-context", "turns": [
                {"role": "assistant", "content": "[Research context candidate; source=failed_esconv] unsafe corpus text"}
            ]},
        ])
        self.assertIn("A real recent turn", safe_history)
        self.assertNotIn("unsafe corpus text", safe_history)
        legacy = create_legacy_runtime(self.system, gateway=FakeGateway())
        self.assertIsNone(legacy.graph)
        self.assertEqual(legacy.gateway.policy.reasoning_effort, "low")
        self.assertEqual(legacy.engine.__class__.__name__, "SoulMateAdaptiveV3")
        self.assertIsInstance(legacy.selector, AdaptiveMemorySelectorV3)
        shared_decision = Decision("normal_support", "comparison fixture")
        graph_response, _, _ = asyncio.run(self.runtime.process_brain_agentic(
            "I had a difficult day.", "synthetic_owner", "", precomputed_safety=shared_decision,
            persist_turn=False,
        ))
        legacy_response, _, _ = asyncio.run(legacy.process_brain_agentic(
            "I had a difficult day.", "synthetic_owner", "", precomputed_safety=shared_decision,
            persist_turn=False,
        ))
        self.assertEqual(graph_response, legacy_response)
        migrated = create_research_runtime(self.system, gateway=FakeGateway())
        self.assertIsNotNone(migrated.graph)
        self.assertEqual(migrated.gateway.policy.reasoning_effort, "medium")


if __name__ == "__main__":
    unittest.main()
