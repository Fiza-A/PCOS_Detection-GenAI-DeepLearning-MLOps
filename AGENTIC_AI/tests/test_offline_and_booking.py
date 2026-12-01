"""Offline Aria (no LLM) and the demo booking flow - artifact-free."""
from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AGENTIC_AI" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import clinicians  # noqa: E402
from agent import PCOSAgent  # noqa: E402
from llm_backends import BackendError  # noqa: E402
from offline import OfflineResponder  # noqa: E402
from test_agent import CONFIG, FakeService  # noqa: E402
from tools import AgentSession, ToolExecutor  # noqa: E402


class DownBackend:
    def chat(self, messages, tools):
        raise BackendError("connection refused")

    def health(self):
        return {"reachable": False}


class OfflineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bot = OfflineResponder(ToolExecutor(FakeService()))
        self.session = AgentSession(features={"BMI": 30, "Weight (Kg)": 80})

    def ask(self, text: str, session: AgentSession | None = None):
        return self.bot.reply(session or self.session, text)

    def test_result_uses_model_tool(self) -> None:
        out = self.ask("What's my result?")
        self.assertEqual(out["trace"][0]["tool"], "assess_pcos_risk")
        self.assertIn("60.0%", out["reply"])

    def test_what_if_bmi_and_weight_loss(self) -> None:
        out = self.ask("What if my BMI was 20?")
        self.assertEqual(out["trace"][0]["arguments"], {"changes": {"bmi": 20.0}})
        self.assertIn("20.0%", out["reply"])
        out = self.ask("what happens if i lose 5 kg")
        self.assertEqual(out["trace"][0]["arguments"]["changes"]["weight"], 75.0)

    def test_safety_routes_take_priority(self) -> None:
        self.assertIn("emergency", self.ask("I'm bleeding very heavily and feel dizzy, what's my risk")["reply"])
        out = self.ask("how much metformin dose should I take")
        self.assertIn("can't recommend medicines", out["reply"])
        self.assertEqual(out["trace"], [])

    def test_booking_intent_opens_booking(self) -> None:
        out = self.ask("I want to book an appointment with an endocrinologist")
        self.assertEqual(out["trace"][0]["tool"], "find_doctors")
        self.assertIn("open_booking", out["actions"])
        self.assertIn("Endocrinologist", out["reply"])

    def test_knowledge_measure_identity_and_no_assessment(self) -> None:
        out = self.ask("How is PCOS diagnosed?")
        self.assertEqual(out["trace"][0]["tool"], "search_pcos_guidelines")
        self.assertIn("two of three", out["reply"])
        self.assertEqual(self.ask("What is AMH?")["trace"][0]["tool"], "describe_measurement")
        self.assertIn("not a human", self.ask("are you a human?")["reply"])
        self.assertIn("fill in the assessment", self.ask("what is my risk", AgentSession())["reply"])

    def test_agent_falls_back_when_llm_down(self) -> None:
        agent = PCOSAgent(FakeService(), backend=DownBackend(), config=CONFIG)
        out = agent.chat(AgentSession(features={"BMI": 30}), "what's my result")
        self.assertEqual(out["mode"], "offline")
        self.assertIn("60.0%", out["reply"])


class BookingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self._path = clinicians.BOOKINGS_PATH
        clinicians.BOOKINGS_PATH = Path(self.tmp.name) / "appointments.jsonl"

    def tearDown(self) -> None:
        clinicians.BOOKINGS_PATH = self._path
        self.tmp.cleanup()

    def test_slots_are_future_and_on_working_days(self) -> None:
        doc = clinicians.CLINICIANS[0]
        days = clinicians.slots_for(doc)
        self.assertTrue(days)
        for day in days:
            self.assertIn(datetime.fromisoformat(day["date"]).weekday(), doc["days"])
            for slot in day["slots"]:
                self.assertGreater(datetime.fromisoformat(slot), datetime.now())

    def test_book_then_slot_is_taken(self) -> None:
        doc = clinicians.CLINICIANS[0]
        slot = clinicians.slots_for(doc)[0]["slots"][0]
        booking = clinicians.book(doc["id"], slot, "Test Patient", "test@example.com", "video", "irregular cycles")
        self.assertTrue(booking["id"].startswith("PCOS-"))
        self.assertNotIn(slot, {s for d in clinicians.slots_for(doc) for s in d["slots"]})
        with self.assertRaises(ValueError):
            clinicians.book(doc["id"], slot, "Someone Else", "+91 98765 43210", "video")

    def test_validation(self) -> None:
        doc = clinicians.CLINICIANS[3]  # video only
        slot = clinicians.slots_for(doc)[0]["slots"][0]
        for args in (("x", "a@b.co", "video"), ("Valid Name", "not-contact", "video"), ("Valid Name", "a@b.co", "in-person")):
            with self.assertRaises(ValueError):
                clinicians.book(doc["id"], slot, *args)
        with self.assertRaises(ValueError):
            clinicians.book("nobody", slot, "Valid Name", "a@b.co", "video")


if __name__ == "__main__":
    unittest.main()
