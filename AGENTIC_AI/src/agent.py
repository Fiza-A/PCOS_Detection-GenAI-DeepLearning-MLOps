"""LFM3 tool-calling agent: plan -> call project tools -> answer grounded in results."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import yaml

from llm_backends import BackendError, Reply, build_backend
from service import PCOSService
from tools import TOOL_SCHEMAS, AgentSession, ToolExecutor, to_json

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "agent.yaml"

SYSTEM_PROMPT = """You are Aria, the friendly AI assistant inside the OvaSense academic risk-screening project. You are an AI, not a human or a doctor; say so if asked. Your replies may be read aloud, so write the way a warm, calm person speaks.

Rules:
1. Use tools for facts. Never state a probability, metric, or factor unless it came from a tool result in this conversation.
2. For questions about the user's result, call assess_pcos_risk or explain_assessment. For what-if questions, call assess_pcos_risk with "changes".
3. For general PCOS questions, call search_pcos_guidelines. For what a measurement means, call describe_measurement.
4. The model output is a screening estimate from a research model, not a diagnosis. Say so when you give a result, and suggest a qualified doctor for diagnosis or treatment.
5. Never recommend medicines, doses, or stopping treatment. Never claim certainty.
6. If the user describes severe pain, very heavy bleeding, fainting, or thoughts of self-harm, tell them to seek urgent medical help now.
7. If the user wants to see a doctor or book an appointment, call find_doctors and tell them to use the Book consultation button.
8. Answer in plain language, in 2-6 short sentences or a short list."""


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

    def _context_note(self, session: AgentSession) -> str:
        if session.features:
            return context_note(sum(1 for v in session.features.values() if v not in (None, "")))
        return context_note(None)

    def chat(self, session: AgentSession, user_message: str) -> dict[str, Any]:
        """Answer with LFM3; if the LLM server is unreachable, fall back to the offline responder."""
        try:
            result = {**self._chat_llm(session, user_message), "mode": "lfm3"}
        except BackendError:
            if not self.config.get("offline_fallback", True):
                raise
            from offline import OfflineResponder

            result = {**OfflineResponder(self.executor).reply(session, user_message), "mode": "offline"}
            session.history.extend([{"role": "user", "content": user_message}, {"role": "assistant", "content": result["reply"]}])
        actions = set(result.get("actions", []))
        if any(t["tool"] == "find_doctors" for t in result["trace"]):
            actions.add("open_booking")
        result["actions"] = sorted(actions)
        return result

    def _chat_llm(self, session: AgentSession, user_message: str) -> dict[str, Any]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT + "\n\n" + self._context_note(session)},
            *session.history[-2 * self.config["history_turns"]:],
            {"role": "user", "content": user_message},
        ]
        trace: list[dict[str, Any]] = []
        seen_calls: set[str] = set()
        reply = Reply(content="")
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
            if repeated:  # the model is looping on identical calls; force an answer
                messages.append({"role": "user", "content": "Answer now using the tool results above."})
        else:
            reply = Reply(content="")

        answer = reply.content.strip() if not reply.tool_calls else ""
        if not answer:
            answer = ("I couldn't complete that request. Please try rephrasing your question. "
                      "For medical concerns, please speak with a doctor.")
        session.history.extend([{"role": "user", "content": user_message}, {"role": "assistant", "content": answer}])
        return {"reply": answer, "trace": trace}


__all__ = ["PCOSAgent", "AgentSession", "BackendError", "load_config", "SYSTEM_PROMPT", "context_note"]
