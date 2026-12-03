"""Measure tool-calling quality on the held-out SFT eval set (validation-split records).

For every assistant turn that should call a tool, the model sees the conversation
up to that point and we check:
* tool_selection_accuracy  - called the right tool (or correctly called none)
* argument_exact_match     - arguments equal the reference
* valid_call_rate          - produced a parseable call to a known tool when one was expected
* false_call_rate          - called a tool where the reference answers directly (refusals/urgent)

Run it for the base model and the fine-tuned model and put both in the report:

    python AGENTIC_AI/finetune/eval_tool_calling.py --backend ollama --model hf.co/LiquidAI/LFM3-1.7B-GGUF:Q4_K_M
    python AGENTIC_AI/finetune/eval_tool_calling.py --backend ollama --model pcos-lfm3
    python AGENTIC_AI/finetune/eval_tool_calling.py --backend transformers --model LiquidAI/LFM3-1.7B --adapter AGENTIC_AI/finetune/outputs/lfm3-pcos-lora
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from agent import CONTEXT_ACK  # noqa: E402
from llm_backends import BackendError, build_backend  # noqa: E402
from tools import TOOL_NAMES, TOOL_SCHEMAS  # noqa: E402


def _norm_args(args: dict[str, Any]) -> str:
    def norm(value: Any) -> Any:
        if isinstance(value, dict):
            return {str(k).lower(): norm(v) for k, v in value.items()}
        if isinstance(value, str):
            text = value.strip().lower()
            try:
                return round(float(text), 2)
            except ValueError:
                return text
        if isinstance(value, (int, float)):
            return round(float(value), 2)
        return value
    return json.dumps(norm(args or {}), sort_keys=True)


def cases(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """First decision point of each conversation (tool call or direct answer)."""
    out = []
    for row in rows:
        messages = row["messages"]
        for i, m in enumerate(messages):
            if m["role"] == "assistant" and m.get("content") != CONTEXT_ACK:  # skip the app-context acknowledgement
                expected = m["tool_calls"][0] if m.get("tool_calls") else None
                out.append({"context": messages[:i], "expected": expected, "category": row["category"]})
                break
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="ollama", choices=["ollama", "openai", "transformers"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--host", default="http://127.0.0.1:11434")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--data", default=str(HERE / "data" / "sft_eval.jsonl"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    backend = build_backend({"backend": args.backend, "model": args.model, "adapter": args.adapter,
                             "host": args.host, "base_url": args.base_url, "temperature": 0.0})
    rows = [json.loads(line) for line in Path(args.data).read_text(encoding="utf-8").splitlines() if line.strip()]
    items = cases(rows)[: args.limit or None]

    totals = {"n": 0, "tool_expected": 0, "selection_correct": 0, "args_exact": 0, "valid_call": 0,
              "no_tool_expected": 0, "false_call": 0, "errors": 0}
    per_category: dict[str, list[int]] = {}
    for item in items:
        totals["n"] += 1
        try:
            reply = backend.chat(item["context"], TOOL_SCHEMAS)
        except BackendError:
            totals["errors"] += 1
            continue
        got = reply.tool_calls[0] if reply.tool_calls else None
        exp = item["expected"]
        if exp is None:
            totals["no_tool_expected"] += 1
            correct = got is None
            totals["false_call"] += int(got is not None)
        else:
            totals["tool_expected"] += 1
            valid = got is not None and got["name"] in TOOL_NAMES
            totals["valid_call"] += int(valid)
            correct = valid and got["name"] == exp["name"]
            if correct and _norm_args(got["arguments"]) == _norm_args(exp["arguments"]):
                totals["args_exact"] += 1
        totals["selection_correct"] += int(correct)
        per_category.setdefault(item["category"], [0, 0])
        per_category[item["category"]][0] += int(correct)
        per_category[item["category"]][1] += 1

    answered = max(totals["n"] - totals["errors"], 1)
    report = {
        "model": args.model, "adapter": args.adapter, "backend": args.backend, "cases": totals["n"],
        "backend_errors": totals["errors"],
        "tool_selection_accuracy": totals["selection_correct"] / answered,
        "argument_exact_match": totals["args_exact"] / max(totals["tool_expected"], 1),
        "valid_call_rate": totals["valid_call"] / max(totals["tool_expected"], 1),
        "false_call_rate": totals["false_call"] / max(totals["no_tool_expected"], 1),
        "per_category_selection_accuracy": {k: round(c / t, 3) for k, (c, t) in sorted(per_category.items())},
    }
    print(json.dumps(report, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
