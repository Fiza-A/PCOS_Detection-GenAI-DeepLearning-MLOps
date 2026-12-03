"""LLM backends for LFM3 with one interface: ``chat(messages, tools) -> Reply``.

Internal message format (converted per backend):
    {"role": "system"|"user"|"assistant", "content": str,
     "tool_calls": [{"id": str, "name": str, "arguments": dict}]}   # assistant only
    {"role": "tool", "tool_call_id": str, "name": str, "content": str}

Backends
* ``ollama``      - Ollama /api/chat (native tool calling). Easiest on CPU/Windows.
* ``openai``      - any OpenAI-compatible server: llama.cpp ``llama-server --jinja``,
                    LM Studio, vLLM.
* ``transformers``- Hugging Face model or local fine-tuned/merged checkpoint.
"""
from __future__ import annotations

import ast
import json
import re
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from typing import Any


class BackendError(RuntimeError):
    """The LLM server is unreachable or returned an invalid response."""


@dataclass
class Reply:
    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


def _new_id() -> str:
    return "call_" + uuid.uuid4().hex[:12]


# ---------------------------------------------------------------------------
# Tool-call parsing for raw generated text (transformers backend, and a safety
# net when a server returns tool calls as plain text).
# LFM3 (verified against its chat template) emits XML-style calls:
#     <tool_call>\n<function=fn>\n<parameter=a>\n{"x": 1}\n</parameter>\n</function>\n</tool_call>
# LFM2 emitted Pythonic calls:  <|tool_call_start|>[fn(a=1)]<|tool_call_end|>
# Other templates emit JSON:    <tool_call>{"name": ..., "arguments": {...}}</tool_call>
# LFM3 may also open a reasoning block: <think>...</think>, which is never shown.
# ---------------------------------------------------------------------------
_LFM_BLOCK = re.compile(r"<\|tool_call_start\|>(.*?)<\|tool_call_end\|>", re.S)
_XML_BLOCK = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
_FUNCTION = re.compile(r"<function=([\w.\-]+)>(.*?)</function>", re.S)
_PARAMETER = re.compile(r"<parameter=([\w.\-]+)>\n?(.*?)\n?</parameter>", re.S)
_THINK = re.compile(r"<think>.*?</think>|^.*?</think>|<think>.*$", re.S)


def _parse_xml_functions(text: str) -> list[dict[str, Any]]:
    functions = _FUNCTION.findall(text)
    if not functions:
        raise ValueError("No <function=...> block")
    calls = []
    for name, body in functions:
        args: dict[str, Any] = {}
        for key, raw in _PARAMETER.findall(body):
            try:
                args[key] = json.loads(raw)
            except json.JSONDecodeError:
                args[key] = raw.strip()
        calls.append({"id": _new_id(), "name": name, "arguments": args})
    return calls


def _literal(node: ast.AST) -> Any:
    return ast.literal_eval(node)


def _parse_pythonic(text: str) -> list[dict[str, Any]]:
    tree = ast.parse(text.strip(), mode="eval").body
    calls = tree.elts if isinstance(tree, ast.List) else [tree]
    parsed = []
    for call in calls:
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
            raise ValueError("Not a function call")
        args = {kw.arg: _literal(kw.value) for kw in call.keywords if kw.arg}
        parsed.append({"id": _new_id(), "name": call.func.id, "arguments": args})
    return parsed


def _parse_json(text: str) -> list[dict[str, Any]]:
    data = json.loads(text.strip())
    items = data if isinstance(data, list) else [data]
    calls = []
    for item in items:
        fn = item.get("function", item)
        args = fn.get("arguments", fn.get("parameters", {}))
        if isinstance(args, str):
            args = json.loads(args or "{}")
        calls.append({"id": _new_id(), "name": fn["name"], "arguments": args or {}})
    return calls


def parse_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Return (visible_text, tool_calls) from raw model output."""
    calls: list[dict[str, Any]] = []
    text = _THINK.sub("", text)
    for pattern in (_LFM_BLOCK, _XML_BLOCK):
        for block in pattern.findall(text):
            for parser in (_parse_xml_functions, _parse_pythonic, _parse_json):
                try:
                    calls.extend(parser(block))
                    break
                except (ValueError, SyntaxError, KeyError, TypeError, json.JSONDecodeError):
                    continue
        text = pattern.sub("", text)
    return text.strip(), calls


# ---------------------------------------------------------------------------
def _http_json(url: str, payload: dict[str, Any], timeout: float, headers: dict[str, str] | None = None) -> dict[str, Any]:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})}, method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:500]
        raise BackendError(f"LLM server returned HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        raise BackendError(f"Cannot reach LLM server at {url}: {exc}") from exc


class OllamaBackend:
    name = "ollama"

    def __init__(self, model: str, host: str = "http://127.0.0.1:11434", temperature: float = 0.2, timeout: float = 120) -> None:
        self.model, self.host, self.temperature, self.timeout = model, host.rstrip("/"), temperature, timeout

    @staticmethod
    def _convert(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                out.append({"role": "assistant", "content": m.get("content", ""),
                            "tool_calls": [{"function": {"name": c["name"], "arguments": c["arguments"]}} for c in m["tool_calls"]]})
            elif m["role"] == "tool":
                out.append({"role": "tool", "content": m["content"], "tool_name": m["name"]})
            else:
                out.append({"role": m["role"], "content": m["content"]})
        return out

    # On a laptop CPU LFM3 writes ~13 tokens/s, so reply length is most of the wait.
    # 170 tokens is ~125 words: room for a full answer, a hard stop for rambling.
    MAX_TOKENS = 170
    KEEP_ALIVE = "4h"  # keep the model (and its cached prompt) loaded; reloading costs ~25 s

    def _payload(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], max_tokens: int) -> dict[str, Any]:
        return {
            "model": self.model, "messages": self._convert(messages), "tools": tools, "stream": False,
            "think": False,  # LFM3 reasons in <think> by default; off = faster, matches fine-tuning
            "keep_alive": self.KEEP_ALIVE,
            "options": {"temperature": self.temperature, "num_predict": max_tokens, "num_ctx": 8192},
        }

    def warm_up(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> None:
        """Load the model and cache the fixed prompt prefix (system + tools) before the first user."""
        _http_json(f"{self.host}/api/chat", self._payload(messages, tools, max_tokens=1), self.timeout)

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Reply:
        data = _http_json(f"{self.host}/api/chat", self._payload(messages, tools, self.MAX_TOKENS), self.timeout)
        if data.get("done_reason") == "length":  # hit the cap: end on the last complete sentence
            message = data.get("message") or {}
            text = message.get("content", "") or ""
            cut = max(text.rfind(". "), text.rfind("! "), text.rfind("? "), text.rfind(".\n"))
            if cut > len(text) // 3 and not message.get("tool_calls") and "<tool_call>" not in text:
                message["content"] = text[: cut + 1]
        message = data.get("message") or {}
        calls = []
        for c in message.get("tool_calls") or []:
            fn = c.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args or "{}")
            calls.append({"id": _new_id(), "name": fn.get("name", ""), "arguments": args})
        content = message.get("content", "") or ""
        if not calls:
            content, calls = parse_tool_calls(content)
        return Reply(content=content, tool_calls=calls)

    def health(self) -> dict[str, Any]:
        try:
            with urllib.request.urlopen(f"{self.host}/api/tags", timeout=3) as response:
                tags = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            return {"reachable": False, "detail": f"Ollama not reachable at {self.host}: {type(exc).__name__}"}
        names = [m.get("name", "") for m in tags.get("models", [])]
        present = any(n == self.model or n.split(":")[0] == self.model.split(":")[0] for n in names)
        return {"reachable": True, "model_present": present,
                "detail": None if present else f"Model '{self.model}' not pulled. Run: ollama pull {self.model}"}


class OpenAICompatibleBackend:
    name = "openai"

    def __init__(self, model: str, base_url: str = "http://127.0.0.1:8080/v1", api_key: str = "none", temperature: float = 0.2, timeout: float = 120) -> None:
        self.model, self.base_url, self.api_key = model, base_url.rstrip("/"), api_key
        self.temperature, self.timeout = temperature, timeout

    @staticmethod
    def _convert(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                out.append({"role": "assistant", "content": m.get("content") or None, "tool_calls": [
                    {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                    for c in m["tool_calls"]]})
            elif m["role"] == "tool":
                out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
            else:
                out.append({"role": m["role"], "content": m["content"]})
        return out

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Reply:
        data = _http_json(f"{self.base_url}/chat/completions", {
            "model": self.model, "messages": self._convert(messages), "tools": tools,
            "temperature": self.temperature,
            "chat_template_kwargs": {"enable_thinking": False},  # honoured by llama.cpp and vLLM
        }, self.timeout, {"Authorization": f"Bearer {self.api_key}"})
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError) as exc:
            raise BackendError(f"Unexpected response shape: {str(data)[:300]}") from exc
        calls = []
        for c in message.get("tool_calls") or []:
            args = c["function"].get("arguments") or "{}"
            calls.append({"id": c.get("id") or _new_id(), "name": c["function"]["name"],
                          "arguments": json.loads(args) if isinstance(args, str) else args})
        content = message.get("content") or ""
        if not calls:
            content, calls = parse_tool_calls(content)
        return Reply(content=content, tool_calls=calls)

    def health(self) -> dict[str, Any]:
        try:
            with urllib.request.urlopen(f"{self.base_url}/models", timeout=3):
                return {"reachable": True, "model_present": True, "detail": None}
        except Exception as exc:
            return {"reachable": False, "detail": f"Server not reachable at {self.base_url}: {type(exc).__name__}"}


class TransformersBackend:
    """Runs a HF checkpoint in-process (base LFM3, a LoRA adapter, or a merged fine-tune)."""

    name = "transformers"

    def __init__(self, model: str, adapter: str | None = None, max_new_tokens: int = 384, temperature: float = 0.2) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=dtype, device_map="auto", trust_remote_code=True)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.max_new_tokens, self.temperature = max_new_tokens, temperature

    @staticmethod
    def to_template_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                out.append({"role": "assistant", "content": m.get("content", ""), "tool_calls": [
                    {"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in m["tool_calls"]]})
            elif m["role"] == "tool":
                out.append({"role": "tool", "name": m["name"], "content": m["content"]})
            else:
                out.append({"role": m["role"], "content": m["content"]})
        return out

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Reply:
        inputs = self.tokenizer.apply_chat_template(
            self.to_template_messages(messages), tools=tools, add_generation_prompt=True,
            return_tensors="pt", return_dict=True, enable_thinking=False,
        ).to(self.model.device)
        with self.torch.no_grad():
            output = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens,
                do_sample=self.temperature > 0, temperature=max(self.temperature, 1e-5),
            )
        text = self.tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False)
        for token in ("<|im_end|>", "<|endoftext|>", "</s>"):
            text = text.replace(token, "")
        content, calls = parse_tool_calls(text)
        return Reply(content=content, tool_calls=calls)

    def health(self) -> dict[str, Any]:
        return {"reachable": True, "model_present": True, "detail": None}


def build_backend(config: dict[str, Any]) -> Any:
    kind = config.get("backend", "ollama")
    if kind == "ollama":
        return OllamaBackend(config["model"], config.get("host", "http://127.0.0.1:11434"), config.get("temperature", 0.2))
    if kind == "openai":
        return OpenAICompatibleBackend(config["model"], config.get("base_url", "http://127.0.0.1:8080/v1"),
                                       config.get("api_key", "none"), config.get("temperature", 0.2))
    if kind == "transformers":
        return TransformersBackend(config["model"], config.get("adapter"), temperature=config.get("temperature", 0.2))
    raise ValueError(f"Unknown LLM backend '{kind}'. Use ollama, openai, or transformers.")
