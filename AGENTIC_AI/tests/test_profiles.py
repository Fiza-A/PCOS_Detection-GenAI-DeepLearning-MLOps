"""User profiles personalise Aria's conversation without changing any numbers - artifact-free."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AGENTIC_AI" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent import PCOSAgent  # noqa: E402
from feature_catalog import public_catalog  # noqa: E402
from llm_backends import Reply  # noqa: E402
from offline import OfflineResponder  # noqa: E402
from profiles import get_profile, list_profiles, prompt_summary  # noqa: E402
from test_agent import CONFIG, FakeService, ScriptedBackend  # noqa: E402
from tools import AgentSession, ToolExecutor  # noqa: E402


class ProfileTests(unittest.TestCase):
    def setUp(self) -> None:
        self.profile = get_profile("sample-diya")

    def test_sample_profile_is_listed_and_valid(self) -> None:
        self.assertIn("sample-diya", [p["id"] for p in list_profiles()])
        self.assertTrue(self.profile["sample"])
        unknown = set(self.profile["assessment"]) - {f["column"] for f in public_catalog()["features"]}
        self.assertEqual(unknown, set(), "assessment keys must be model input columns")

    def test_prompt_summary_mentions_name_goals_and_guardrail(self) -> None:
        text = prompt_summary(self.profile)
        self.assertIn("Diya", text)
        self.assertIn(self.profile["goals"][0], text)
        self.assertIn("numbers must still come from tools", text)

    def test_llm_sees_profile_only_when_signed_in(self) -> None:
        backend = ScriptedBackend([Reply(content="Hi Diya!"), Reply(content="Hi!")])
        agent = PCOSAgent(FakeService(), backend=backend, config=CONFIG)
        agent.chat(AgentSession(features={"BMI": 27}, profile=self.profile), "Tell me about PCOS")
        agent.chat(AgentSession(), "Tell me about PCOS")
        with_profile, without = backend.calls[0][1]["content"], backend.calls[1][1]["content"]
        self.assertIn("You are talking with Diya", with_profile)
        self.assertNotIn("Diya", without)

    def test_quick_mode_greets_by_name(self) -> None:
        bot = OfflineResponder(ToolExecutor(FakeService()))
        self.assertIn("Hi Diya", bot.reply(AgentSession(profile=self.profile), "hello")["reply"])
        self.assertNotIn("Diya", bot.reply(AgentSession(), "hello")["reply"])


class SpeedTests(unittest.TestCase):
    def test_plain_greeting_is_answered_instantly_without_the_llm(self) -> None:
        backend = ScriptedBackend([])  # any LLM call would fail: no scripted replies
        agent = PCOSAgent(FakeService(), backend=backend, config=CONFIG)
        out = agent.chat(AgentSession(profile=get_profile("sample-diya")), "hello how are you")
        self.assertEqual(out["mode"], "instant")
        self.assertIn("Diya", out["reply"])
        self.assertEqual(backend.calls, [])

    def test_system_message_is_identical_for_every_session(self) -> None:
        backend = ScriptedBackend([Reply(content="a"), Reply(content="b")])
        agent = PCOSAgent(FakeService(), backend=backend, config=CONFIG)
        agent.chat(AgentSession(features={"BMI": 27}, profile=get_profile("sample-diya")), "Is running safe?")
        agent.chat(AgentSession(), "What should I eat?")
        self.assertEqual(backend.calls[0][0], backend.calls[1][0])  # cacheable prefix


class LifestyleKnowledgeTests(unittest.TestCase):
    """Exercise / diet / stress questions must reach real guidance, not a refusal."""

    def test_lifestyle_questions_find_the_right_topic(self) -> None:
        from knowledge import search

        cases = {  # the right topic must be in the top two notes the app attaches
            "is it safe for me runningggg or u prefer walking": "Exercise",
            "can I go to the gym": "Exercise",
            "what should I eat": "Diet",
            "I feel so stressed": "Mental health",
            "What is PCOS?": "What PCOS is",
            "baal bahut jhad rahe hain": "Hair thinning",
            "is PMOS the same as PCOS": "New name",
        }
        for question, title in cases.items():
            self.assertTrue(any(h["title"].startswith(title) for h in search(question)), question)

    def test_quick_mode_answers_exercise_with_guideline(self) -> None:
        bot = OfflineResponder(ToolExecutor(FakeService()))
        reply = bot.reply(AgentSession(), "Is it safe for me to run or should I just walk?")["reply"]
        self.assertIn("150 minutes", reply)


if __name__ == "__main__":
    unittest.main()
