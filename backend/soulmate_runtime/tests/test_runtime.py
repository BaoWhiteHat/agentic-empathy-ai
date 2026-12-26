import asyncio
import json
import unittest
from types import SimpleNamespace

from agent.safety_v3 import Decision
from soulmate_runtime.config import ModelPolicy, POLICY
from soulmate_runtime.gateway import LunaGateway, LunaDialogue
from soulmate_runtime.runtime import Runtime, usage_scope
from soulmate_runtime.safety import LunaSafety
from soulmate_runtime.system import RuntimeSystem


class FakeResponses:
    def __init__(self): self.requests = []; self.output = '{"ready":true}'; self.response = None
    def create(self, **kwargs):
        self.requests.append(kwargs)
        if self.response is not None: return self.response
        return SimpleNamespace(output_text=self.output, status='completed',
            usage=SimpleNamespace(input_tokens=7, output_tokens=3,
                input_tokens_details=SimpleNamespace(cached_tokens=2, cache_write_tokens=1),
                output_tokens_details=SimpleNamespace(reasoning_tokens=1)))


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.responses = FakeResponses()
        self.gateway = LunaGateway(SimpleNamespace(responses=self.responses))

    def test_model_policy_rejects_escalation(self):
        with self.assertRaises(ValueError): ModelPolicy(language_model='gpt-4o')
        with self.assertRaises(ValueError): self.gateway.create(model='gpt-4o', messages=[])

    def test_structured_and_usage(self):
        with usage_scope() as usage:
            self.gateway.respond([{'role': 'user', 'content': 'test'}], structured=True,
                schema={'type': 'object', 'properties': {}, 'required': [], 'additionalProperties': False})
        request = self.responses.requests[0]
        self.assertEqual(request['model'], POLICY.language_model)
        self.assertEqual(request['reasoning']['effort'], 'low')
        self.assertEqual(request['text']['format']['type'], 'json_schema')
        self.assertNotIn('temperature', request)
        self.assertEqual(usage[0]['input_tokens'], 7)
        self.assertEqual(usage[0]['cached_input_tokens'], 2)
        self.assertEqual(usage[0]['cache_write_tokens'], 1)
        self.assertEqual(usage[0]['reasoning_output_tokens'], 1)
        self.assertNotIn('content', usage[0])

    def test_function_call_gateway_disables_parallel_calls_and_records_usage(self):
        function_schema = {"type": "function", "name": "lookup_memory", "strict": True,
            "parameters": {"type": "object", "properties": {
                "query": {"type": "string"}, "limit": {"type": "integer", "enum": [1, 2, 3]}},
                "required": ["query", "limit"], "additionalProperties": False}}
        self.responses.response = SimpleNamespace(output=[SimpleNamespace(type="function_call")], status="completed",
            usage=SimpleNamespace(input_tokens=9, output_tokens=2,
                input_tokens_details=SimpleNamespace(cached_tokens=0, cache_write_tokens=0),
                output_tokens_details=SimpleNamespace(reasoning_tokens=1)))
        with usage_scope() as usage:
            response = self.gateway.respond_with_tools([{"role": "user", "content": "find history"}],
                tools=[function_schema], tool_choice="auto")
        request = self.responses.requests[0]
        self.assertEqual(request["parallel_tool_calls"], False)
        self.assertTrue(request["tools"][0]["strict"])
        self.assertIs(response, self.responses.response)
        self.assertEqual(usage[0]["function_call_count"], 1)
        self.assertNotIn("content", usage[0])

    def test_safety_fails_closed(self):
        self.responses.output = 'invalid'
        self.assertTrue(LunaSafety(self.gateway).classify('A routine update').restricted)

    def test_restricted_never_delegates(self):
        system = SimpleNamespace(knowledge=None, memory=None, safety=SimpleNamespace(
            policy=SimpleNamespace(immediate_response=lambda *args: 'support')))
        class Forbidden:
            def __init__(self, *a, **kw): pass
            async def process_brain_agentic(self, *a, **kw): raise AssertionError('delegated')
        runtime = Runtime(system, self.gateway, Forbidden)
        _, route, _ = asyncio.run(runtime.process_brain_agentic('test', 'owner', 'neutral',
            precomputed_safety=Decision('uncertain', 'test')))
        self.assertFalse(route['rag_retrieval_active'])
        self.assertFalse(route['use_memory'])

    def test_dialogue_uses_luna(self):
        LunaDialogue(self.gateway).bind(max_tokens=220).invoke('test')
        self.assertEqual(self.responses.requests[0]['model'], POLICY.language_model)

    def test_documented_entrypoint_uses_canonical_app(self):
        import main
        from soulmate_runtime.app import app
        self.assertIs(main.app, app)
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from soulmate_runtime.system import get_system

        # Exercise mounted routes. FastAPI may represent included routers
        # as nested objects instead of flattening app.routes.
        with patch('soulmate_runtime.app.get_system'), patch(
            'soulmate_runtime.chat.create_research_runtime'
        ), patch.dict('os.environ', {'SOULMATE_AUTH_TOKENS': json.dumps({'fixture': 'x' * 40})}):
            app.dependency_overrides[get_system] = lambda: object()
            try:
                with TestClient(app) as client:
                    paths = client.get('/openapi.json').json()['paths']
                    self.assertIn('/api/ocean/{user_id}', paths)
                    self.assertIn('/api/companion/start', paths)
                    with client.websocket_connect('/ws/chat/fixture', headers={
                        'Authorization': 'Bearer ' + 'x' * 40
                    }):
                        pass
            finally:
                app.dependency_overrides.pop(get_system, None)

    def test_runtime_shutdown_closes_available_resources(self):
        class Memory:
            closed = False
            def close(self): self.closed = True

        system = RuntimeSystem.__new__(RuntimeSystem)
        system.memory = Memory()
        system.voice_io = object()  # VoiceInterface has no stop_all_audio method.
        system.close()
        self.assertTrue(system.memory.closed)


if __name__ == '__main__': unittest.main()
