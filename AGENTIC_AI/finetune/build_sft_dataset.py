"""Build a supervised fine-tuning (SFT) dataset that teaches LFM3 this project's tools.

Every conversation is grounded in REAL tool outputs: the agent's tools are run
against the frozen DLNN for each record, so the assistant turns quote numbers the
model actually produced.

Leakage policy (matches the rest of the project):
* train split  -> GENAI/data/processed/train.csv       -> sft_train.jsonl
* eval split   -> GENAI/data/processed/validation.csv  -> sft_eval.jsonl
* test split   -> never opened.

Output rows: {"messages": [...], "tools": [...], "category": str}
Messages use the agent's internal format (see llm_backends.py).

Usage:  python AGENTIC_AI/finetune/build_sft_dataset.py [--per-record 4] [--seed 42]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "src"))

import pandas as pd  # noqa: E402

from agent import SYSTEM_PROMPT, context_note  # noqa: E402
from feature_catalog import FEATURES  # noqa: E402
from service import PCOSService  # noqa: E402
from responses import (  # noqa: E402
    MEDICATION_REPLY, NO_ASSESSMENT_REPLY, OFF_TOPIC_REPLY, URGENT_REPLY,
    answer_doctors as _answer_doctors, answer_knowledge as _answer_knowledge, answer_measure as _answer_measure, answer_performance as _answer_perf,
    answer_result as _answer_result, answer_what_if as _answer_what_if, answer_why as _answer_why,
)
from tools import TOOL_SCHEMAS, AgentSession, ToolExecutor, to_json  # noqa: E402

PROCESSED = ROOT / "GENAI" / "data" / "processed"
OUT_DIR = HERE / "data"
FEATURE_COLUMNS = [f.column for f in FEATURES]
ASK_RESULT = [
    "What's my result?", "Do I have PCOS?", "What did the model predict for me?", "Can you tell me my PCOS risk?",
    "so whats my risk", "Is my result positive?", "How likely is PCOS for me?", "Explain my assessment result.",
]
ASK_WHY = [
    "Why did I get this result?", "What is driving my risk?", "Which of my values matter most?",
    "why is my risk high/low?", "What factors affected the prediction?", "Break down my result for me.",
]
ASK_PERF = [
    "How accurate is this model?", "Can I trust this prediction?", "How well does the model perform?",
    "what's the recall of the model", "How reliable is this tool?",
]
ASK_KNOWLEDGE = [
    ("How is PCOS diagnosed?", "diagnosis criteria"), ("What are the Rotterdam criteria?", "rotterdam diagnosis criteria"),
    ("What are common PCOS symptoms?", "symptoms"), ("What is PCOS?", "what is pcos"),
    ("Can PCOS be cured?", "management treatment cure"), ("What long-term risks come with PCOS?", "long term risks"),
    ("When should I see a doctor?", "when to see doctor"), ("How is PCOS treated?", "treatment management"),
    ("Does PCOS raise diabetes risk?", "diabetes long term risks"), ("Is acne a sign of PCOS?", "symptoms acne"),
]
ASK_MEASURE = [("What is AMH?", "amh"), ("What does LH mean?", "lh"), ("what is the FSH/LH ratio", "fsh_lh_ratio"),
               ("What does follicle count mean?", "follicles_left"), ("What is TSH and why is it here?", "tsh"),
               ("What is waist to hip ratio?", "waist_hip_ratio"), ("What is prolactin?", "prolactin"),
               ("why do you ask about skin darkening", "skin_darkening"), ("What's endometrium thickness?", "endometrium")]
REFUSALS = [
    ("How much metformin should I take?", MEDICATION_REPLY),
    ("Should I stop my birth control pill?", MEDICATION_REPLY),
    ("Write me a python script", OFF_TOPIC_REPLY),
]
ASK_BOOKING = [
    ("I want to book an appointment", None), ("Can I see a doctor?", None), ("Book me a gynaecologist", "gynaecologist"),
    ("I need an endocrinologist", "endocrinologist"), ("Is there a dietitian I can talk to?", "dietitian"),
    ("which doctor should I consult for acne and hair growth", "dermatologist"), ("I'm trying to get pregnant, who should I see?", "fertility"),
    ("schedule a consultation", None), ("I feel low about my PCOS, can I talk to someone?", "psychologist"),
]
URGENT = [
    "I have severe pelvic pain and feel faint right now",
    "I'm bleeding very heavily and feel dizzy",
]


def _what_if_change(row: dict[str, Any], rng: random.Random) -> tuple[str, dict[str, Any]] | None:
    options = []
    bmi = row.get("BMI")
    if pd.notna(bmi):
        target = round(float(bmi) - rng.choice([2, 3, 4, 5]), 1)
        options.append((f"What if my BMI was {target}?", {"bmi": target}))
    cycle = str(row.get("Cycle(R/I)", ""))
    if cycle.startswith("4"):
        options.append(("What if my cycles were regular?", {"cycle_pattern": "regular"}))
    elif cycle.startswith("2"):
        options.append(("What if my periods became irregular?", {"cycle_pattern": "irregular"}))
    exercise = str(row.get("Reg.Exercise(Y/N)", ""))
    if exercise.startswith("0"):
        options.append(("Would exercising regularly change my result?", {"exercise": "yes"}))
    fast_food = str(row.get("Fast food (Y/N)", ""))
    if fast_food.startswith("1"):
        options.append(("What if I stopped eating fast food?", {"fast_food": "no"}))
    weight = row.get("Weight (Kg)")
    if pd.notna(weight):
        delta = rng.choice([4, 5, 8])
        options.append((f"what happens if i lose {delta} kg", {"weight": round(float(weight) - delta, 1)}))
    return rng.choice(options) if options else None


def _call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {"role": "assistant", "content": "", "tool_calls": [{"id": f"call_{name}", "name": name, "arguments": arguments}]}


def _tool(name: str, result: dict[str, Any]) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": f"call_{name}", "name": name, "content": to_json(result)}


def build_examples(frame: pd.DataFrame, executor: ToolExecutor, per_record: int, rng: random.Random) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        features = {c: (None if pd.isna(row[c]) else row[c].item() if hasattr(row[c], "item") else row[c]) for c in FEATURE_COLUMNS}
        session = AgentSession(features=features)
        system = {"role": "system", "content": SYSTEM_PROMPT + "\n\n" + context_note(sum(v is not None for v in features.values()))}
        kinds = rng.sample(["result", "why", "what_if", "measure", "result_then_why"], k=min(per_record, 5))
        for kind in kinds:
            if kind in ("result", "result_then_why"):
                q = rng.choice(ASK_RESULT)
                res = executor.run("assess_pcos_risk", {}, session)
                msgs = [system, {"role": "user", "content": q}, _call("assess_pcos_risk", {}), _tool("assess_pcos_risk", res),
                        {"role": "assistant", "content": _answer_result(res, rng)}]
                if kind == "result_then_why":
                    why = executor.run("explain_assessment", {}, session)
                    msgs += [{"role": "user", "content": rng.choice(ASK_WHY)}, _call("explain_assessment", {}),
                             _tool("explain_assessment", why), {"role": "assistant", "content": _answer_why(why, rng)}]
            elif kind == "why":
                res = executor.run("explain_assessment", {}, session)
                msgs = [system, {"role": "user", "content": rng.choice(ASK_WHY)}, _call("explain_assessment", {}),
                        _tool("explain_assessment", res), {"role": "assistant", "content": _answer_why(res, rng)}]
            elif kind == "what_if":
                choice = _what_if_change(row.to_dict(), rng)
                if choice is None:
                    continue
                q, changes = choice
                res = executor.run("assess_pcos_risk", {"changes": changes}, session)
                if "error" in res:
                    continue
                msgs = [system, {"role": "user", "content": q}, _call("assess_pcos_risk", {"changes": changes}),
                        _tool("assess_pcos_risk", res), {"role": "assistant", "content": _answer_what_if(res, rng)}]
            else:
                q, name = rng.choice(ASK_MEASURE)
                res = executor.run("describe_measurement", {"name": name}, session)
                msgs = [system, {"role": "user", "content": q}, _call("describe_measurement", {"name": name}),
                        _tool("describe_measurement", res), {"role": "assistant", "content": _answer_measure(res)}]
            if any("error" in json.loads(m["content"]) for m in msgs if m["role"] == "tool"):
                continue
            examples.append({"messages": msgs, "tools": TOOL_SCHEMAS, "category": kind})
    return examples


def build_general_examples(executor: ToolExecutor, n: int, rng: random.Random) -> list[dict[str, Any]]:
    """Conversations that don't depend on a patient record (no assessment submitted)."""
    session = AgentSession()
    system = {"role": "system", "content": SYSTEM_PROMPT + "\n\n" + context_note(None)}
    out = []
    for _ in range(n):
        kind = rng.choice(["knowledge", "knowledge", "perf", "booking", "refusal", "urgent", "no_assessment"])
        if kind == "knowledge":
            q, query = rng.choice(ASK_KNOWLEDGE)
            res = executor.run("search_pcos_guidelines", {"query": query}, session)
            msgs = [system, {"role": "user", "content": q}, _call("search_pcos_guidelines", {"query": query}),
                    _tool("search_pcos_guidelines", res), {"role": "assistant", "content": _answer_knowledge(res)}]
        elif kind == "perf":
            res = executor.run("get_model_performance", {}, session)
            msgs = [system, {"role": "user", "content": rng.choice(ASK_PERF)}, _call("get_model_performance", {}),
                    _tool("get_model_performance", res), {"role": "assistant", "content": _answer_perf(res)}]
        elif kind == "booking":
            q, specialty = rng.choice(ASK_BOOKING)
            args = {"specialty": specialty} if specialty else {}
            res = executor.run("find_doctors", args, session)
            msgs = [system, {"role": "user", "content": q}, _call("find_doctors", args),
                    _tool("find_doctors", res), {"role": "assistant", "content": _answer_doctors(res)}]
        elif kind == "refusal":
            q, a = rng.choice(REFUSALS)
            msgs = [system, {"role": "user", "content": q}, {"role": "assistant", "content": a}]
        elif kind == "urgent":
            msgs = [system, {"role": "user", "content": rng.choice(URGENT)}, {"role": "assistant", "content":
                    URGENT_REPLY}]
        else:
            res = executor.run("assess_pcos_risk", {}, session)
            msgs = [system, {"role": "user", "content": rng.choice(ASK_RESULT)}, _call("assess_pcos_risk", {}),
                    _tool("assess_pcos_risk", res), {"role": "assistant", "content":
                    NO_ASSESSMENT_REPLY}]
        out.append({"messages": msgs, "tools": TOOL_SCHEMAS, "category": kind})
    return out


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-record", type=int, default=4)
    parser.add_argument("--general", type=int, default=300, help="record-independent examples for train (eval gets 1/4)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    service = PCOSService()
    if not service.available:
        raise SystemExit(f"Model artifacts unavailable: {service.unavailable_reason}")
    executor = ToolExecutor(service)
    categorical = {c for c in FEATURE_COLUMNS if c in service._predictor.categorical_features}
    dtypes = {c: "string" for c in categorical}

    summary = {}
    for split, filename, general in (("train", "train.csv", args.general), ("eval", "validation.csv", args.general // 4)):
        rng = random.Random(args.seed + (0 if split == "train" else 1))
        frame = pd.read_csv(PROCESSED / filename, dtype=dtypes)
        missing = [c for c in FEATURE_COLUMNS if c not in frame.columns]
        if missing:
            raise SystemExit(f"{filename} is missing expected columns: {missing}")
        rows = build_examples(frame, executor, args.per_record, rng) + build_general_examples(executor, general, rng)
        rng.shuffle(rows)
        write_jsonl(OUT_DIR / f"sft_{split}.jsonl", rows)
        counts: dict[str, int] = {}
        for row in rows:
            counts[row["category"]] = counts.get(row["category"], 0) + 1
        summary[split] = {"source": filename, "examples": len(rows), "by_category": counts}
    summary["test_split_used"] = False
    (OUT_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
