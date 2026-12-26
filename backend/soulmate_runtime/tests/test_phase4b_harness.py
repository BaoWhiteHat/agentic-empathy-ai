import json
import unittest
from types import SimpleNamespace

from soulmate_runtime.harnesses.dialogue_tools import DialogueToolHarness
from soulmate_runtime.harnesses.skills import DialogueSkillRegistry, SelectiveDialogueSkills


class FakeToolGateway:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.requests = []

    def respond_with_tools(self, messages, *, tools, tool_choice="auto"):
        self.requests.append({"messages": messages, "tools": tools, "tool_choice": tool_choice})
        return self.outputs.pop(0)

    def respond(self, messages):
        self.requests.append({"messages": messages, "tools": [], "tool_choice": "none"})
        return answer("I can help with that.")


def function_call(call_id, name="lookup_memory", arguments=None):
    return SimpleNamespace(type="function_call", call_id=call_id, name=name,
                           arguments=json.dumps(arguments or {"query": "bus route", "limit": 2}))


def answer(text):
    return SimpleNamespace(type="message", output_text=text, output=[], status="completed")


class Phase4BHarnessTests(unittest.TestCase):
    def test_selective_skills_load_one_relevant_body(self):
        harness = SelectiveDialogueSkills()
        self.assertEqual(harness.select("I felt hurt after my friend cancelled."), "active_listening")
        self.assertEqual(harness.select("I feel overwhelmed. Help me plan one manageable step."), "supportive_planning")
        self.assertEqual(harness.select("I feel overwhelmed trying to return. Recall my routine, suggest a gentle step."), "supportive_planning")
        self.assertIsNone(harness.select("How many minutes are in two hours?"))
        self.assertEqual(len(harness.all_bodies().split("[")) - 1, 2)
        body = DialogueSkillRegistry().load("active_listening")
        self.assertNotIn("name: active_listening", body)

    def test_skill_registry_rejects_unlisted_path(self):
        with self.assertRaises(PermissionError): DialogueSkillRegistry().load("../../backend/.env")

    def test_memory_tool_uses_preloaded_records_and_excludes_selected(self):
        gateway = FakeToolGateway([SimpleNamespace(type="function_call", output=[function_call("c1")], output_text="", status="completed"),
                                  SimpleNamespace(type="message", output=[], output_text="You said you take the 6:40 bus from Cedar Street.", status="completed")])
        harness = DialogueToolHarness(gateway)
        selected = {"record_id": "recent", "input": "Work has been busy.", "response": "I hear that.", "time": 1796083200}
        candidates = [selected, {"record_id": "older", "input": "I take the 6:40 bus from Cedar Street.", "response": "", "time": 1790812800}]
        audit = []
        result, trace = harness.invoke("What bus do I take?", candidates=candidates,
            selected_records=[selected], allow_memory=True,
            audit_callback=lambda name, args, data: audit.append(data))
        self.assertIn("6:40", result)
        self.assertEqual(trace["tool_calls"], 1)
        self.assertEqual(trace["tools_available"], ["lookup_memory"])
        self.assertEqual(audit[0]["records"][0]["record_id"], "older")
        self.assertNotIn("user_id", str(gateway.requests[0]["tools"]))
        self.assertFalse(gateway.requests[0]["tools"][0].get("strict") is False)
        self.assertEqual(gateway.requests[0]["tools"][0]["parameters"]["additionalProperties"], False)

    def test_memory_tool_is_not_exposed_without_runtime_grant(self):
        gateway = FakeToolGateway([answer("I can help with that.")])
        response, trace = DialogueToolHarness(gateway).invoke("Help me with today.",
            candidates=[{"record_id": "r1", "input": "private", "response": ""}],
            allow_memory=False)
        self.assertEqual(response, "I can help with that.")
        self.assertEqual(trace["tool_calls"], 0)
        self.assertEqual(trace["tools_available"], [])
        self.assertEqual(gateway.requests[0]["tools"], [])
        self.assertEqual(gateway.requests[0]["tool_choice"], "none")

    def test_supplementary_calls_are_capped_at_two(self):
        gateway = FakeToolGateway([
            SimpleNamespace(type="function_call", output=[function_call("c1")], output_text="", status="completed"),
            SimpleNamespace(type="function_call", output=[function_call("c2", arguments={"query": "route", "limit": 1})], output_text="", status="completed"),
            answer("The records do not contain more detail."),
        ])
        response, trace = DialogueToolHarness(gateway).invoke("Where do I take the bus?",
            candidates=[{"record_id": "r1", "input": "I take the bus from Cedar Street.", "response": "", "time": 1790812800}], allow_memory=True)
        self.assertEqual(trace["tool_calls"], 2)
        self.assertEqual(len(gateway.requests), 3)
        self.assertEqual(gateway.requests[-1]["tools"], [])
        self.assertEqual(response, "The records do not contain more detail.")

    def test_memory_lookup_rejects_unbounded_query_length(self):
        gateway = FakeToolGateway([SimpleNamespace(type="function_call", output=[function_call(
            "c1", arguments={"query": "x" * 301, "limit": 1})], output_text="", status="completed")])
        with self.assertRaises(ValueError):
            DialogueToolHarness(gateway).invoke("find something",
                candidates=[{"record_id": "r1", "input": "record", "time": 1790812800}], allow_memory=True)


if __name__ == "__main__": unittest.main()
