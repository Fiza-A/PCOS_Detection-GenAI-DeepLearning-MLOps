"""Offline mode for Aria: deterministic intent routing over the SAME tools and templates.

Used automatically when the LFM3 server is unreachable, so the assistant (and the
voice conversation) keeps working on any laptop. It is less flexible than the
LLM but cannot hallucinate: every number still comes from a tool result.
"""
from __future__ import annotations

import random
import re
from typing import Any

from feature_catalog import resolve
from responses import (
    ASSISTANT_NAME, MEDICATION_REPLY, NO_ASSESSMENT_REPLY, OFF_TOPIC_REPLY, URGENT_REPLY,
    answer_doctors, answer_knowledge, answer_measure, answer_performance, answer_result, answer_what_if, answer_why,
)
from tools import AgentSession, ToolExecutor

URGENT = re.compile(r"\b(severe|unbearable|faint|fainted|fainting|dizzy|very heavy|heavy bleeding|bleeding a lot|suicid|kill myself|self[- ]harm|emergency|can'?t breathe)\b")
MEDICATION = re.compile(r"\b(dose|dosage|mg|metformin|inositol|spironolactone|letrozole|clomiphene|clomid|tablet|pill|medicine|medication|drug|prescri)\w*")
BOOKING = re.compile(r"\b(book|appointment|schedule|consult|consultation|see a doctor|meet a doctor|which doctor|find a doctor|doctors?|specialist|gyn(a)?ecologist|endocrinologist|dietitian|nutritionist|dermatologist|psychologist)\b")
GREETING = re.compile(r"^\s*(hi|hey|hello|hii+|good (morning|afternoon|evening)|namaste)\b")
THANKS = re.compile(r"\b(thanks|thank you|thx|great|awesome|ok(ay)?|cool)\b")
IDENTITY = re.compile(r"\b(who are you|your name|what are you|are you (a )?(human|real|bot|ai))\b")
WHY = re.compile(r"\b(why|explain my|what (is )?driv|which (of my )?(values|factors|inputs)|factors?|break ?down|contribut)\b")
RESULT = re.compile(r"\b(result|risk|probability|chance|likely|do i have|positive|negative|score|prediction|predict)\b")
PERFORMANCE = re.compile(r"\b(accura|reliab|trust|performance|recall|precision|roc|auc|how good|validated)\w*")
WHAT_IS = re.compile(r"\b(what(?:'s| is| are| does)|meaning of|explain|tell me about)\b\s+(?:an? |the |my )?(.+?)(?:\s+mean)?\s*\??$")
SPECIALTIES = ("gynaecologist", "gynecologist", "endocrinologist", "dietitian", "nutritionist", "dermatologist", "fertility", "psychologist")


def _what_if_changes(text: str, session: AgentSession) -> dict[str, Any]:
    changes: dict[str, Any] = {}
    if m := re.search(r"\blose\s+(\d+(?:\.\d+)?)\s*(?:kg|kgs|kilos?)", text):
        weight = session.features.get("Weight (Kg)")
        if weight not in (None, ""):
            changes["weight"] = round(float(weight) - float(m.group(1)), 1)
    for alias, pattern in (("bmi", r"bmi"), ("weight", r"weight|weigh"), ("waist", r"waist"), ("amh", r"amh"),
                           ("lh", r"\blh"), ("fsh", r"fsh"), ("follicles_left", r"left follicles?|follicles? (?:on the )?left"),
                           ("follicles_right", r"right follicles?|follicles? (?:on the )?right")):
        if m := re.search(rf"(?:{pattern})\s*(?:was|were|is|of|to|at|=|became|drops? to|goes? to)?\s*(\d+(?:\.\d+)?)", text):
            changes[alias] = float(m.group(1))
    if re.search(r"\birregular\b", text):
        changes["cycle_pattern"] = "irregular"
    elif re.search(r"\bregular (?:cycles?|periods?)\b|(?:cycles?|periods?) (?:were|was|became|are) regular", text):
        changes["cycle_pattern"] = "regular"
    if re.search(r"exercis", text):
        changes["exercise"] = "no" if re.search(r"stop(ped)? exercis|no exercise|didn'?t exercise", text) else "yes"
    if "fast food" in text or "junk food" in text:
        changes["fast_food"] = "yes" if re.search(r"more fast|start(ed)? eating", text) else "no"
    return changes


class OfflineResponder:
    def __init__(self, executor: ToolExecutor) -> None:
        self.executor = executor

    def _run(self, trace: list[dict[str, Any]], session: AgentSession, name: str, args: dict[str, Any]) -> dict[str, Any]:
        result = self.executor.run(name, args, session)
        trace.append({"tool": name, "arguments": args, "result": result})
        return result

    def reply(self, session: AgentSession, message: str) -> dict[str, Any]:
        text = message.lower().strip()
        rng = random.Random(len(session.history) + len(text))
        trace: list[dict[str, Any]] = []
        actions: list[str] = []

        if URGENT.search(text):
            answer = URGENT_REPLY
        elif MEDICATION.search(text):
            answer = MEDICATION_REPLY
        elif IDENTITY.search(text):
            answer = (f"I'm {ASSISTANT_NAME}, an AI assistant - not a human or a doctor. I run this project's PCOS model on your "
                      "answers, explain what drove the result, and can help you book a consultation with a clinician.")
        elif BOOKING.search(text):
            specialty = next((s for s in SPECIALTIES if s in text), None)
            args = {"specialty": specialty.replace("gynecologist", "gynaecologist").replace("nutritionist", "dietitian")} if specialty else {}
            answer = answer_doctors(self._run(trace, session, "find_doctors", args))
            actions.append("open_booking")
        elif (changes := _what_if_changes(text, session)) and re.search(r"\b(what if|if i|if my|would|lose|could|suppose|imagine)\b", text):
            result = self._run(trace, session, "assess_pcos_risk", {"changes": changes})
            answer = result["error"] if "error" in result else answer_what_if(result, rng)
        elif WHY.search(text) and (session.features or "my" in text):
            result = self._run(trace, session, "explain_assessment", {})
            answer = NO_ASSESSMENT_REPLY if "error" in result else answer_why(result, rng)
        elif PERFORMANCE.search(text):
            answer = answer_performance(self._run(trace, session, "get_model_performance", {}))
        elif RESULT.search(text) and ("my" in text or " i " in f" {text} " or session.features):
            result = self._run(trace, session, "assess_pcos_risk", {})
            answer = NO_ASSESSMENT_REPLY if "error" in result else answer_result(result, rng)
            if "error" not in result:
                actions.append("open_booking")
        elif (m := WHAT_IS.search(text)) and resolve(m.group(2).strip(" ?.")) is not None:
            answer = answer_measure(self._run(trace, session, "describe_measurement", {"name": m.group(2).strip(" ?.")}))
        elif GREETING.search(text):
            answer = (f"Hi, I'm {ASSISTANT_NAME}! I can explain your PCOS assessment, try what-if changes, answer general "
                      "PCOS questions, or help you book a doctor. What would you like to know?")
        else:
            result = self._run(trace, session, "search_pcos_guidelines", {"query": text})
            if result.get("results"):
                answer = answer_knowledge(result)
            elif THANKS.search(text):
                trace.clear()
                answer = "You're welcome! Is there anything else you'd like to know?"
            else:
                trace.clear()
                answer = OFF_TOPIC_REPLY
        return {"reply": answer, "trace": trace, "actions": actions}
