"""Artifact-free tests for the agentic layer (no model weights, data, or LLM server needed)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AGENTIC_AI" / "src"))

from agent import PCOSAgent  # noqa: E402
from feature_catalog import BY_COLUMN, FEATURES, category_label, resolve  # noqa: E402
from knowledge import search  # noqa: E402
from llm_backends import Reply, parse_tool_calls  # noqa: E402
from service import ModelUnavailable  # noqa: E402
from tools import TOOL_NAMES, TOOL_SCHEMAS, AgentSession, ToolExecutor  # noqa: E402

# The 41 raw model inputs exactly as the fitted pipeline expects them (from the original dashboard).
EXPECTED_COLUMNS = {
    " Age (yrs)", "Weight (Kg)", "Height(Cm) ", "BMI", "Blood Group", "Pulse rate(bpm) ", "RR (breaths/min)", "Hb(g/dl)",
    "Cycle(R/I)", "Cycle length(days)", "Marraige Status (Yrs)", "Pregnant(Y/N)", "No. of abortions",
    "  I   beta-HCG(mIU/mL)", "II    beta-HCG(mIU/mL)", "FSH(mIU/mL)", "LH(mIU/mL)", "FSH/LH", "TSH (mIU/L)", "AMH(ng/mL)",
    "PRL(ng/mL)", "Vit D3 (ng/mL)", "PRG(ng/mL)", "RBS(mg/dl)", "Weight gain(Y/N)", "hair growth(Y/N)", "Skin darkening (Y/N)",
    "Hair loss(Y/N)", "Pimples(Y/N)", "Fast food (Y/N)", "Reg.Exercise(Y/N)", "Hip(inch)", "Waist(inch)", "Waist:Hip Ratio",
    "BP _Systolic (mmHg)", "BP _Diastolic (mmHg)", "Follicle No. (L)", "Follicle No. (R)", "Avg. F size (L) (mm)",
    "Avg. F size (R) (mm)", "Endometrium (mm)",
}


class FakeService:
    """Deterministic stand-in for PCOSService: probability rises with BMI."""

    def __init__(self, available: bool = True) -> None:
        self._available = available

    def predict(self, values: dict[str, Any], explain: bool = True) -> dict[str, Any]:
        if not self._available:
            raise ModelUnavailable("no artifacts")
        record = {resolve(k) or k: v for k, v in values.items()}
        bmi = float(record.get("BMI") or 25)
        p = min(max((bmi - 15) / 25, 0.0), 1.0)
        out = {"probability": p, "predicted_label": int(p >= 0.5), "threshold": 0.5, "inputs_provided": len(record), "inputs_imputed": []}
        if explain:
            out["explanation"] = {"baseline_probability": 0.3, "top_factors": [
                {"label": "BMI", "value": bmi, "unit": "kg/m²", "imputed": False, "contribution": p - 0.3}]}
        return out

    def model_card(self) -> dict[str, Any]:
        return {"test_metrics": {"accuracy": 0.89, "recall": 0.93, "precision": 0.78, "roc_auc": 0.97}, "limitations": ["small"]}

    feature_info = staticmethod(lambda name: {"name": "AMH", "unit": "ng/mL", "description": "d"} if resolve(name) else None)
    feature_aliases = staticmethod(lambda: [f.alias for f in FEATURES])


class ScriptedBackend:
    """Replays a fixed list of replies and records what it was sent."""

    def __init__(self, replies: list[Reply]) -> None:
        self.replies, self.calls = list(replies), []

    def chat(self, messages, tools):
        self.calls.append(messages)
        return self.replies.pop(0)

    def health(self):
        return {"reachable": True}


CONFIG = {"llm": {"backend": "fake", "model": "fake"}, "max_tool_steps": 3, "history_turns": 4}


class CatalogTests(unittest.TestCase):
    def test_catalog_covers_exact_model_inputs(self) -> None:
        self.assertEqual({f.column for f in FEATURES}, EXPECTED_COLUMNS)

    def test_aliases_are_unique_and_resolve(self) -> None:
        aliases = [f.alias for f in FEATURES]
        self.assertEqual(len(aliases), len(set(aliases)))
        for f in FEATURES:
            self.assertEqual(resolve(f.alias), f.column)
            self.assertEqual(resolve(f.column), f.column)
        self.assertEqual(resolve("BMI"), "BMI")
        self.assertEqual(resolve("Follicle No. (L)"), "Follicle No. (L)")
        self.assertIsNone(resolve("favourite colour"))

    def test_category_labels(self) -> None:
        self.assertEqual(category_label("Pimples(Y/N)", "1.0"), "Yes")
        self.assertEqual(category_label("Cycle(R/I)", 4), "Irregular")
        self.assertEqual(category_label("Blood Group", "15"), "O+")


class ParserTests(unittest.TestCase):
    def test_lfm3_xml_calls_verified_against_chat_template(self) -> None:
        # Exact completion rendered by LiquidAI/LFM3-1.7B's chat template (enable_thinking=False).
        raw = '<tool_call>\n<function=assess_pcos_risk>\n<parameter=changes>\n{"bmi": 23}\n</parameter>\n</function>\n</tool_call><|im_end|>\n'
        text, calls = parse_tool_calls(raw.replace("<|im_end|>", ""))
        self.assertEqual(text, "")
        self.assertEqual(calls[0]["name"], "assess_pcos_risk")
        self.assertEqual(calls[0]["arguments"], {"changes": {"bmi": 23}})

    def test_lfm3_string_parameter_and_no_args(self) -> None:
        raw = ("<tool_call>\n<function=search_pcos_guidelines>\n<parameter=query>\nhow is pcos diagnosed\n</parameter>\n"
               "</function>\n</tool_call><tool_call>\n<function=get_model_performance>\n</function>\n</tool_call>")
        _, calls = parse_tool_calls(raw)
        self.assertEqual(calls[0]["arguments"], {"query": "how is pcos diagnosed"})
        self.assertEqual((calls[1]["name"], calls[1]["arguments"]), ("get_model_performance", {}))

    def test_think_blocks_are_hidden(self) -> None:
        self.assertEqual(parse_tool_calls("<think>user wants info</think>PCOS is common.")[0], "PCOS is common.")
        self.assertEqual(parse_tool_calls("</think>Hello")[0], "Hello")
        self.assertEqual(parse_tool_calls("<think>unfinished reasoning")[0], "")

    def test_lfm_pythonic_calls(self) -> None:
        text, calls = parse_tool_calls('<|tool_call_start|>[assess_pcos_risk(changes={"bmi": 23})]<|tool_call_end|>Checking.')
        self.assertEqual(text, "Checking.")
        self.assertEqual(calls[0]["name"], "assess_pcos_risk")
        self.assertEqual(calls[0]["arguments"], {"changes": {"bmi": 23}})

    def test_multiple_pythonic_calls(self) -> None:
        _, calls = parse_tool_calls('<|tool_call_start|>[get_model_performance(), describe_measurement(name="amh")]<|tool_call_end|>')
        self.assertEqual([c["name"] for c in calls], ["get_model_performance", "describe_measurement"])

    def test_json_calls(self) -> None:
        _, calls = parse_tool_calls('<tool_call>{"name": "search_pcos_guidelines", "arguments": {"query": "diagnosis"}}</tool_call>')
        self.assertEqual(calls[0]["arguments"], {"query": "diagnosis"})

    def test_plain_text_has_no_calls(self) -> None:
        text, calls = parse_tool_calls("PCOS is a hormonal condition.")
        self.assertEqual(calls, [])
        self.assertEqual(text, "PCOS is a hormonal condition.")

    def test_malformed_call_is_ignored(self) -> None:
        _, calls = parse_tool_calls("<|tool_call_start|>[not valid python(<|tool_call_end|>")
        self.assertEqual(calls, [])


class ToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.executor = ToolExecutor(FakeService())
        self.session = AgentSession(features={"BMI": 30})

    def test_schemas_are_well_formed(self) -> None:
        self.assertEqual(len(TOOL_NAMES), len(TOOL_SCHEMAS))
        for schema in TOOL_SCHEMAS:
            self.assertEqual(schema["type"], "function")
            self.assertEqual(schema["function"]["parameters"]["type"], "object")

    def test_assess_and_what_if(self) -> None:
        result = self.executor.run("assess_pcos_risk", {"changes": {"bmi": 20}}, self.session)
        self.assertEqual(result["probability"], "60.0%")
        self.assertEqual(result["what_if"]["probability"], "20.0%")
        self.assertEqual(result["what_if"]["difference"], "-40.0 points")

    def test_assess_without_assessment_returns_guidance(self) -> None:
        result = self.executor.run("assess_pcos_risk", {}, AgentSession())
        self.assertIn("error", result)

    def test_unknown_alias_and_tool_return_errors(self) -> None:
        self.assertIn("error", self.executor.run("assess_pcos_risk", {"changes": {"shoe_size": 7}}, self.session))
        self.assertIn("error", self.executor.run("delete_everything", {}, self.session))
        self.assertIn("error", self.executor.run("describe_measurement", {"wrong": 1}, self.session))

    def test_model_unavailable_is_reported_not_raised(self) -> None:
        result = ToolExecutor(FakeService(available=False)).run("assess_pcos_risk", {}, self.session)
        self.assertIn("not loaded", result["error"])

    def test_knowledge_search(self) -> None:
        self.assertIn("diagnosed", search("how is pcos diagnosed")[0]["title"])
        self.assertEqual(search("zzzz"), [])


class AgentLoopTests(unittest.TestCase):
    def test_tool_call_then_answer(self) -> None:
        backend = ScriptedBackend([
            Reply("", [{"id": "c1", "name": "assess_pcos_risk", "arguments": {}}]),
            Reply("Your estimate is 60.0%. Please see a doctor."),
        ])
        agent = PCOSAgent(FakeService(), backend=backend, config=CONFIG)
        session = AgentSession(features={"BMI": 30})
        out = agent.chat(session, "What's my result?")
        # Numbers are put into words by the checked template, not free LLM text, and no second LLM call is made.
        self.assertIn("60.0%", out["reply"])
        self.assertIn("likely", out["reply"])
        self.assertNotIn("have PCOS", out["reply"])
        self.assertEqual(out["trace"][0]["tool"], "assess_pcos_risk")
        self.assertEqual(len(backend.calls), 1)
        self.assertEqual(len(session.history), 2)

    def test_direct_answer_without_tools(self) -> None:
        agent = PCOSAgent(FakeService(), backend=ScriptedBackend([Reply("Hello!")]), config=CONFIG)
        self.assertEqual(agent.chat(AgentSession(), "hi")["trace"], [])

    def test_step_limit_produces_fallback(self) -> None:
        looping = [Reply("", [{"id": f"c{i}", "name": "search_pcos_guidelines", "arguments": {"query": "x"}}]) for i in range(10)]
        agent = PCOSAgent(FakeService(), backend=ScriptedBackend(looping), config=CONFIG)
        out = agent.chat(AgentSession(), "accuracy?")
        self.assertIn("couldn't complete", out["reply"])
        self.assertLessEqual(len(out["trace"]), CONFIG["max_tool_steps"] + 1)

    def test_system_prompt_mentions_assessment_state(self) -> None:
        backend = ScriptedBackend([Reply("ok")])
        PCOSAgent(FakeService(), backend=backend, config=CONFIG).chat(AgentSession(features={"BMI": 30}), "What does my result mean?")
        self.assertIn("1 of 41 inputs", backend.calls[0][1]["content"])


class FollowUpTests(unittest.TestCase):
    def test_yes_please_runs_the_offered_action(self) -> None:
        backend = ScriptedBackend([Reply("No single diet is best. A dietitian can help tailor a plan - would you like me to find one?")])
        agent = PCOSAgent(FakeService(), backend=backend, config=CONFIG)
        session = AgentSession(features={"BMI": 30})
        agent.chat(session, "what diet do you suggest for me")
        out = agent.chat(session, "yes please")
        self.assertEqual(out["trace"][0]["tool"], "find_doctors")
        self.assertEqual(out["trace"][0]["arguments"], {"specialty": "dietitian"})
        self.assertIn("Dietitian", out["reply"])
        self.assertIn("open_booking", out["actions"])
        self.assertEqual(len(backend.calls), 1)  # the follow-up needed no LLM call


class TransformedFeatureGroupingTests(unittest.TestCase):
    def test_grouping_maps_one_hot_columns_to_sources(self) -> None:
        try:
            sys.path.insert(0, str(ROOT / "DLNN" / "src"))
            from local_explain import _group_transformed_features
        except ImportError:
            self.skipTest("torch not installed")
        owners = _group_transformed_features(
            ["numeric__BMI", "categorical__Blood Group_15", "categorical__Pregnant(Y/N)_1"],
            ["BMI"], ["Blood Group", "Pregnant(Y/N)"],
        )
        self.assertEqual(owners, ["BMI", "Blood Group", "Pregnant(Y/N)"])
        self.assertTrue(all(o in BY_COLUMN for o in owners))


if __name__ == "__main__":
    unittest.main()
