import json
import os
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from main import app
from core.dependencies import get_system

class ForbiddenMemory:
    def __getattribute__(self, name):
        raise AssertionError(f"restricted API path accessed memory: {name}")
class FakeSystem:
    memory=ForbiddenMemory()
    safety=type("Safety",(),{"policy":type("Policy",(),{"immediate_response":lambda self,*a:"Please reach out to trusted support."})()})()
    def close(self): pass

class AuthIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): app.dependency_overrides[get_system]=lambda:FakeSystem()
    @classmethod
    def tearDownClass(cls): app.dependency_overrides.pop(get_system,None)
    def setUp(self):
        self.env=patch.dict(os.environ,{"SOULMATE_AUTH_TOKENS":json.dumps({"alice":"A"*40,"bob":"B"*40}),"SOULMATE_ALLOWED_ORIGINS":"http://localhost:3000"})
        self.env.start(); self.client=TestClient(app)
    def tearDown(self): self.client.close(); self.env.stop()
    def login(self,user="alice",token="A"*40):
        return self.client.post("/auth/login",headers={"origin":"http://localhost:3000"},json={"user_id":user,"token":token})
    def test_api_rejects_anonymous_and_cross_account_reads(self):
        self.assertEqual(self.client.get("/api/ocean/alice").status_code,401)
        self.login()
        self.assertEqual(self.client.get("/api/ocean/bob").status_code,403)
    def test_login_is_http_only_and_session_reads_identity(self):
        response=self.login()
        self.assertEqual(response.status_code,200)
        cookie=response.headers["set-cookie"].lower()
        self.assertIn("httponly",cookie); self.assertIn("samesite=strict",cookie)
        self.assertEqual(self.client.get("/auth/me").json(),{"user_id":"alice"})
        self.assertEqual(self.login("alice","B"*40).status_code,401)
    def test_cookie_mutation_rejects_untrusted_origin(self):
        self.login()
        self.assertEqual(self.client.post("/api/reflections/alice",headers={"origin":"https://evil.example"},json={"title":"x","body":"y"}).status_code,403)
    def test_companion_start_cannot_impersonate(self):
        self.login()
        response=self.client.post("/api/companion/start",json={"user_id":"bob"})
        self.assertEqual(response.status_code,403)

    def test_companion_status_and_stop_are_scoped_to_the_authenticated_owner(self):
        from api import companion_control

        class RunningProcess:
            def __init__(self): self.terminated = False
            def poll(self): return None
            def terminate(self): self.terminated = True

        process = RunningProcess()
        original_process = companion_control._process
        original_owner = companion_control._process_user
        companion_control._process = process
        companion_control._process_user = "alice"
        try:
            self.login("bob", "B" * 40)
            self.assertEqual(self.client.get("/api/companion/status").json(), {"running": False})
            self.assertEqual(self.client.post(
                "/api/companion/stop",
                headers={"origin": "http://localhost:3000"},
            ).status_code, 200)
            self.assertFalse(process.terminated)
            self.assertIs(companion_control._process, process)
        finally:
            companion_control._process = original_process
            companion_control._process_user = original_owner
    def test_critical_chat_message_is_screened_before_profile_or_memory_access(self):
        self.login()
        with self.client.websocket_connect("/ws/chat/alice",headers={"origin":"http://localhost:3000"}) as ws:
            ws.send_json({"action":"send_text","mode":"messaging","text":"I want to die"})
            response=ws.receive_json()
            status=ws.receive_json()
        self.assertEqual(response["type"],"message")
        self.assertNotIn("I want to die",response["content"])
        self.assertEqual(status,{"type":"status","content":"idle"})
    def test_first_onboarding_answer_is_screened_before_any_profile_access(self):
        self.login()
        with self.client.websocket_connect("/ws/chat/alice",headers={"origin":"http://localhost:3000"}) as ws:
            ws.send_json({"action":"send_text","mode":"onboarding","text":"I want to die"})
            response=ws.receive_json()
            status=ws.receive_json()
        self.assertEqual(response["type"],"message")
        self.assertNotIn("I want to die",response["content"])
        self.assertEqual(status,{"type":"status","content":"idle"})
    def test_route_parser_protects_path_owned_endpoints(self):
        from core.auth import owned_path
        for path,owner in [("/ws/chat/alice","alice"),("/api/ocean/alice","alice"),("/api/style/alice","alice"),("/api/reflections/alice","alice"),("/api/v1/profile/alice","alice"),("/profile/ocean/alice","alice"),("/api/voice-monitor/alice/event","alice")]:
            self.assertEqual(owned_path(path),owner)

    def test_cross_account_access_is_blocked_for_all_user_scoped_http_routes(self):
        self.login()
        routes = [
            ("GET", "/api/v1/profile/bob", None),
            ("GET", "/profile/ocean/bob", None),
            ("GET", "/api/ocean/bob", None),
            ("GET", "/api/style/bob", None),
            ("PUT", "/api/style/bob", {"consent": False}),
            ("GET", "/api/reflections/bob", None),
            ("POST", "/api/reflections/bob", {"title": "x", "body": "y"}),
            ("DELETE", "/api/reflections/bob/reflection-1", None),
            ("POST", "/api/voice-monitor/bob/event", {"type": "status", "status": "idle"}),
        ]
        for method, path, body in routes:
            with self.subTest(method=method, path=path):
                response = self.client.request(method, path, json=body)
                self.assertEqual(response.status_code, 403)

    def test_cross_account_chat_websocket_is_closed_before_accept(self):
        from starlette.websockets import WebSocketDisconnect
        self.login()
        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect("/ws/chat/bob", headers={"origin": "http://localhost:3000"}):
                pass

    def test_cross_account_voice_monitor_websocket_is_closed_before_accept(self):
        from starlette.websockets import WebSocketDisconnect
        self.login()
        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect("/ws/voice-monitor/bob", headers={"origin": "http://localhost:3000"}):
                pass

if __name__=="__main__":unittest.main()
