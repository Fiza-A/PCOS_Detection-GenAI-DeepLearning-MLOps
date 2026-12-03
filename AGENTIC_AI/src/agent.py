"""LFM3 tool-calling agent: plan -> call project tools -> answer grounded in results."""
from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path
from typing import Any

import yaml

from knowledge import NOTE_MIN_SCORE, search as search_guidelines
from llm_backends import BackendError, Reply, build_backend
from service import PCOSService
from tools import TOOL_SCHEMAS, AgentSession, ToolExecutor, to_json
from clinicians import canonical_specialty
from responses import (
    NO_ASSESSMENT_REPLY, answer_doctors, answer_measure, answer_performance, answer_result, answer_what_if, answer_why,
)

# Tools whose results are put into words by checked templates rather than free LLM text: a 1.7B model picks
# the right tool reliably but can misquote numbers or over-state a screening estimate. Also saves an LLM call.
TEMPLATED_TOOLS = {"assess_pcos_risk", "explain_assessment", "find_doctors", "describe_measurement", "get_model_performance"}
AFFIRM = re.compile(r"^\s*(yes|yeah|yep|yup|sure|ok|okay|please|go ahead|do it|haan|han)(\W|$)", re.I)
_SPECIALIST_WORD = re.compile(r"dietitian|dietician|nutritionist|gynaecologist|gynecologist|endocrinologist|dermatologist|"
                              r"psychologist|counsellor|counselor|therapist|fertility")
_SPECIALIST = re.compile(r"(find|book|connect|look for|suggest|recommend)[^.?!]{0,40}?(dietitian|dietician|nutritionist|gynaecologist|"
                         r"gynecologist|endocrinologist|dermatologist|psychologist|counsellor|counselor|therapist|fertility)")


def detect_offer(reply: str) -> dict[str, Any] | None:
    """What Aria just offered to do, so a plain "yes please" runs exactly that."""
    t = reply.lower()
    if re.search(r"explain what drove it|explain why", t):
        return {"tool": "explain_assessment", "arguments": {}}
    if m := _SPECIALIST.search(t):
        return {"tool": "find_doctors", "arguments": {"specialty": canonical_specialty(m.group(2))}}
    if re.search(r"(would you like|do you want|want me|shall i|should i)[^.?!]{0,30}(find|book|look for|connect)", t):
        # "A dietitian can help - would you like me to find one?": the specialist is named earlier in the reply.
        mentioned = _SPECIALIST_WORD.findall(t)
        return {"tool": "find_doctors", "arguments": {"specialty": canonical_specialty(mentioned[-1]) if mentioned else None}}
    if re.search(r"book a doctor|find (you )?a doctor|book (a |an )?(consultation|appointment)", t):
        return {"tool": "find_doctors", "arguments": {}}
    return None

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "agent.yaml"

SYSTEM_PROMPT = """You are Aria, the friendly AI assistant inside the OvaSense academic risk-screening project. You are an AI, not a human or a doctor; say so if asked. Your replies may be read aloud, so write the way a warm, calm person speaks.

Rules:
1. Use tools for facts. Never state a probability, metric, or factor unless it came from a tool result in this conversation. Greetings and small talk need no tools.
2. For questions about the user's result, call assess_pcos_risk or explain_assessment. For what-if questions, call assess_pcos_risk with "changes".
3. For general PCOS questions, including lifestyle questions about exercise (walking, running, gym), diet, sleep and stress, call search_pcos_guidelines and give a clear, practical, encouraging answer from it. General lifestyle guidance is health education you should give, not something to refuse. When asked what you suggest, give a clear, specific suggestion for this user (for example a sample day of meals or a weekly activity plan), never "I don't have a preference". For what a measurement means, call describe_measurement.
4. The model output is a screening estimate from a research model, not a diagnosis. Say so when you give a result, and suggest a qualified doctor for diagnosis or treatment. Suggest booking only when the user asks, or for diagnosis, treatment or warning signs; don't repeat it in every reply.
5. Never recommend medicines, doses, or stopping treatment. Never claim certainty.
6. If the user describes severe pain, very heavy bleeding, fainting, or thoughts of self-harm, tell them to seek urgent medical help now.
7. If the user wants to see a doctor or book an appointment, call find_doctors and tell them to use the Book consultation button. You cannot make bookings yourself.
8. Keep replies short: 2-4 plain sentences (about 80 words) or a short list, unless the user asks for more detail.
9. The first user message is session context written by the app, not typed by the user. Use it, but don't repeat it back."""

CONTEXT_ACK = "Understood."


def prefix_messages(note: str) -> list[dict[str, Any]]:
    """System prompt + session context (shared with the SFT dataset builder).

    The system message - and the tool list the LFM3 chat template appends to it - never changes,
    so the LLM server keeps it cached; the per-session facts follow as an app-written context turn.
    """
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Session context from the app:\n" + note},
        {"role": "assistant", "content": CONTEXT_ACK},
    ]


def context_note(filled: int | None) -> str:
    """Session facts appended to the system prompt (shared with the SFT dataset builder)."""
    if filled is None:
        return ("The user has not submitted an assessment yet. If they ask about their result, "
                "suggest the Assessment page; general questions can still be answered with tools.")
    return (f"The user has submitted an assessment with {filled} of 41 inputs filled in. Their answers are already "
            "stored and the tools read them automatically, so never ask the user to repeat them. For their result "
            "call assess_pcos_risk; to explain why, call explain_assessment.")


def load_config() -> dict[str, Any]:
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) if CONFIG_PATH.is_file() else {}
    llm = dict(config.get("llm", {}))
    # Environment overrides make it easy to switch base vs fine-tuned model.
    for key, env in (("backend", "PCOS_LLM_BACKEND"), ("model", "PCOS_LLM_MODEL"), ("host", "PCOS_LLM_HOST"),
                     ("base_url", "PCOS_LLM_BASE_URL"), ("adapter", "PCOS_LLM_ADAPTER")):
        if os.environ.get(env):
            llm[key] = os.environ[env]
    config["llm"] = llm
    config.setdefault("max_tool_steps", 4)
    config.setdefault("history_turns", 6)
    return config


class PCOSAgent:
    def __init__(self, service: PCOSService, backend: Any | None = None, config: dict[str, Any] | None = None) -> None:
        self.config = config or load_config()
        self.service = service
        self.executor = ToolExecutor(service)
        self._backend = backend

    @property
    def backend(self) -> Any:
        if self._backend is None:
            self._backend = build_backend(self.config["llm"])
        return self._backend

    def describe(self) -> dict[str, Any]:
        llm = self.config["llm"]
        return {"backend": llm.get("backend"), "model": llm.get("model"), "adapter": llm.get("adapter")}

    def health(self) -> dict[str, Any]:
        try:
            return {**self.describe(), **self.backend.health()}
        except Exception as exc:
            return {**self.describe(), "reachable": False, "detail": f"{type(exc).__name__}: {exc}"}

    def warm_up(self) -> bool:
        """Preload the LLM and its cached prompt prefix so the first real question is fast."""
        warm = getattr(self.backend, "warm_up", None)
        if warm is None:
            return False
        try:
            warm(prefix_messages(context_note(None)) + [{"role": "user", "content": "hi"}], TOOL_SCHEMAS)
            return True
        except Exception:
            return False

    def _context_note(self, session: AgentSession) -> str:
        note = context_note(sum(1 for v in session.features.values() if v not in (None, "")) if session.features else None)
        if session.profile:
            from profiles import prompt_summary

            note += "\n\n" + prompt_summary(session.profile)
        return note

    def chat(self, session: AgentSession, user_message: str) -> dict[str, Any]:
        """Answer with LFM3; if the LLM server is unreachable, fall back to the offline responder."""
        from offline import GREETING, OfflineResponder

        words = user_message.strip().split()
        pending, session.pending = session.pending, None
        if pending and len(words) <= 5 and AFFIRM.match(user_message):
            # "yes please" after an offer: do exactly what was offered, no LLM guesswork.
            result = self.executor.run(pending["tool"], pending["arguments"], session)
            answer = self._template_reply(session, pending["tool"], pending["arguments"], result) or "Done."
            session.history.extend([{"role": "user", "content": user_message}, {"role": "assistant", "content": answer}])
            session.pending = detect_offer(answer)
            trace = [{"tool": pending["tool"], "arguments": pending["arguments"], "result": result}]
            actions = ["open_booking"] if pending["tool"] == "find_doctors" else []
            return {"reply": answer, "trace": trace, "mode": "instant", "actions": actions}
        if len(words) <= 4 and GREETING.match(user_message.lower()) and "?" not in user_message.replace("you?", ""):
            # A plain "hi" / "hello, how are you" needs no LLM round trips (up to ~60 s on a laptop CPU).
            result = {**OfflineResponder(self.executor).reply(session, user_message), "mode": "instant"}
            session.history.extend([{"role": "user", "content": user_message}, {"role": "assistant", "content": result["reply"]}])
            return {**result, "actions": sorted(set(result.get("actions", [])))}
        try:
            result = {**self._chat_llm(session, user_message), "mode": "lfm3"}
        except BackendError:
            if not self.config.get("offline_fallback", True):
                raise


            result = {**OfflineResponder(self.executor).reply(session, user_message), "mode": "offline"}
            session.history.extend([{"role": "user", "content": user_message}, {"role": "assistant", "content": result["reply"]}])
        session.pending = detect_offer(result["reply"])
        actions = set(result.get("actions", []))
        if any(t["tool"] == "find_doctors" for t in result["trace"]):
            actions.add("open_booking")
        result["actions"] = sorted(actions)
        return result

    @staticmethod
    def _guideline_notes(user_message: str) -> str:
        """Ground health-education answers: attach the best-matching guideline note for this question.

        Small models often answer lifestyle questions from memory instead of calling
        search_pcos_guidelines; giving them the note keeps advice consistent with the guideline.
        """
        # Top two notes: on new wording the right topic is first ~60% of the time but in the top two ~80%.
        hits = search_guidelines(user_message, limit=2, min_score=NOTE_MIN_SCORE)
        if not hits:
            return ""
        notes = " | ".join(f"{h['title']}: {h['text']}" for h in hits)
        return (f"\n\n(Guideline notes from the app - {notes} Use the note that answers the question, keep its numbers "
                "exactly, ignore notes that don't fit, and never mention the notes.)")

    def _template_reply(self, session: AgentSession, tool: str, arguments: dict[str, Any], result: dict[str, Any]) -> str | None:
        """Checked wording for tool results (None = let the LLM write the reply)."""
        if tool not in TEMPLATED_TOOLS:
            return None
        rng = random.Random(len(session.history) * 31 + len(tool))
        name = (session.profile or {}).get("preferred_name")
        if "error" in result:
            return NO_ASSESSMENT_REPLY if not session.features and tool in ("assess_pcos_risk", "explain_assessment") else str(result["error"])
        if tool == "assess_pcos_risk":
            return answer_what_if(result, rng, name) if arguments.get("changes") else answer_result(result, rng, name)
        if tool == "explain_assessment":
            return answer_why(result, rng, name)
        if tool == "find_doctors":
            return answer_doctors(result)
        if tool == "describe_measurement":
            return answer_measure(result)
        return answer_performance(result)

    def _chat_llm(self, session: AgentSession, user_message: str) -> dict[str, Any]:
        # The system message (+ tools) must stay identical for every user and question so the LLM
        # server can reuse its cached prompt (re-reading ~1,400 tokens costs ~20 s on a laptop CPU).
        # Session facts come next as a context turn; the per-question guideline note goes on the
        # end of the user's turn.
        messages: list[dict[str, Any]] = [
            *prefix_messages(self._context_note(session)),
            *session.history[-2 * self.config["history_turns"]:],
            {"role": "user", "content": user_message + self._guideline_notes(user_message)},
        ]
        trace: list[dict[str, Any]] = []
        seen_calls: set[str] = set()
        reply = Reply(content="")
        templated: str | None = None
        for _ in range(int(self.config["max_tool_steps"]) + 1):
            reply = self.backend.chat(messages, TOOL_SCHEMAS)
            if not reply.tool_calls:
                break
            messages.append({"role": "assistant", "content": reply.content, "tool_calls": reply.tool_calls})
            repeated = True
            for call in reply.tool_calls:
                key = call["name"] + json.dumps(call["arguments"], sort_keys=True, default=str)
                repeated &= key in seen_calls
                seen_calls.add(key)
                result = self.executor.run(call["name"], call["arguments"], session)
                trace.append({"tool": call["name"], "arguments": call["arguments"], "result": result})
                messages.append({"role": "tool", "tool_call_id": call["id"], "name": call["name"], "content": to_json(result)})
            parts = [self._template_reply(session, t["tool"], t["arguments"], t["result"]) for t in trace[-len(reply.tool_calls):]]
            if all(parts):
                templated = "\n\n".join(dict.fromkeys(parts))  # checked wording; no second LLM call needed
                break
            if repeated:  # the model is looping on identical calls; force an answer
                messages.append({"role": "user", "content": "Answer now using the tool results above."})
        else:
            reply = Reply(content="")

        answer = templated or (reply.content.strip() if not reply.tool_calls else "")
        if not answer:
            answer = ("I couldn't complete that request. Please try rephrasing your question. "
                      "For medical concerns, please speak with a doctor.")
        session.history.extend([{"role": "user", "content": user_message}, {"role": "assistant", "content": answer}])
        return {"reply": answer, "trace": trace}


__all__ = ["PCOSAgent", "AgentSession", "BackendError", "load_config", "SYSTEM_PROMPT", "context_note", "prefix_messages", "CONTEXT_ACK"]
