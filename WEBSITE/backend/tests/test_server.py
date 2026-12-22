"""Artifact-free API tests: the server must start and degrade cleanly without model or LLM."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "WEBSITE" / "backend"))
sys.path.insert(0, str(ROOT / "AGENTIC_AI" / "tests"))

from fastapi.testclient import TestClient  # noqa: E402

import server  # noqa: E402
from llm_backends import Reply  # noqa: E402
from test_agent import FakeService, ScriptedBackend  # noqa: E402


class OfflineServerTests(unittest.TestCase):
    """Real PCOSService with artifacts missing (true in CI / fresh clones)."""

    def setUp(self) -> None:
        self.client = TestClient(server.app)

    def test_frontend_routes_and_api_404(self) -> None:
        # Works whether or not the React app is built (built app or "not built" help page).
        self.assertIn("OvaSense", self.client.get("/").text)
        self.assertIn("OvaSense", self.client.get("/assess").text)  # client-side route falls back to index
        self.assertEqual(self.client.get("/api/nope").status_code, 404)
        self.assertIn("available", self.client.get("/api/research").json())
        self.assertEqual(self.client.get("/../server.py").status_code in (200, 404), True)
        self.assertNotIn("import uvicorn", self.client.get("/..%2fbackend%2fserver.py").text)  # no path traversal

    def test_health_and_catalog_report_state(self) -> None:
        health = self.client.get("/api/health").json()
        self.assertIn("available", health["model"])
        catalog = self.client.get("/api/catalog").json()
        self.assertEqual(len(catalog["features"]), 41)
        if not health["model"]["available"]:
            self.assertIsNone(catalog["schema"])
            self.assertEqual(self.client.post("/api/predict", json={"features": {"bmi": 25}}).status_code, 503)

    def test_sample_profile_endpoints(self) -> None:
        listed = self.client.get("/api/profiles").json()
        self.assertIn("sample-diya", [p["id"] for p in listed])
        self.assertEqual(self.client.get("/api/profiles/sample-diya").json()["preferred_name"], "Diya")
        self.assertEqual(self.client.get("/api/profiles/nobody").status_code, 404)
        started = self.client.post("/api/profiles/sample-diya/start", json={})
        if server.service.available:
            body = started.json()
            sid = body["result"]["session_id"]
            self.assertEqual(server._sessions[sid].profile["id"], "sample-diya")
            self.assertTrue(self.client.post("/api/profiles/clear", json={"session_id": sid}).json()["ok"])
            self.assertIsNone(server._sessions[sid].profile)
        else:
            self.assertEqual(started.status_code, 503)

    def test_model_card_always_responds(self) -> None:
        card = self.client.get("/api/model").json()
        self.assertEqual(card["parameters"], 18305)
        self.assertTrue(card["limitations"])


class StubbedServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._service, self._agent_service = server.service, server.agent.service
        fake = FakeService()
        fake.complete_record = lambda values: dict(values)
        server.service = fake
        server.agent.service = fake
        server.agent.executor.service = fake
        self.client = TestClient(server.app)

    def tearDown(self) -> None:
        server.service = self._service
        server.agent.service = self._agent_service
        server.agent.executor.service = self._agent_service
        server.agent._backend = None

    def test_predict_then_chat_uses_session_assessment(self) -> None:
        result = self.client.post("/api/predict", json={"features": {"BMI": 30}}).json()
        self.assertAlmostEqual(result["probability"], 0.6)
        server.agent._backend = ScriptedBackend([
            Reply("", [{"id": "c1", "name": "assess_pcos_risk", "arguments": {}}]),
            Reply("Your estimate is 60.0%."),
        ])
        chat = self.client.post("/api/chat", json={"message": "result?", "session_id": result["session_id"]}).json()
        self.assertTrue(chat["has_assessment"])
        self.assertEqual(chat["trace"][0]["result"]["probability"], "60.0%")

    def test_chat_rejects_empty_message(self) -> None:
        self.assertEqual(self.client.post("/api/chat", json={"message": ""}).status_code, 422)


if __name__ == "__main__":
    unittest.main()
