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

from agent import PCOSAgent, context_note, prefix_messages  # noqa: E402
from profiles import prompt_summary  # noqa: E402
from feature_catalog import FEATURES  # noqa: E402
from service import PCOSService  # noqa: E402
from responses import (  # noqa: E402
    MEDICATION_REPLY, NO_ASSESSMENT_REPLY, OFF_TOPIC_REPLY, URGENT_REPLY,
    answer_doctors as _answer_doctors, answer_greeting as _answer_greeting, answer_knowledge as _answer_knowledge, answer_measure as _answer_measure, answer_performance as _answer_perf,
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
    ("Is it safe for me to run with PCOS?", "running exercise safe"), ("Is walking enough exercise?", "walking exercise"),
    ("How much exercise should I do?", "exercise physical activity"), ("Can I go to the gym?", "gym exercise strength"),
    ("What should I eat for PCOS?", "diet food eating"), ("Will losing weight help?", "weight loss diet"),
    ("I feel stressed all the time", "stress mood"), ("Does sleep matter for PCOS?", "sleep"),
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
GREETINGS = ["hi", "hello", "hey Aria", "good morning", "hii", "hello how are you"]
NAMES = ["Ananya", "Meera", "Priya", "Sneha", "Aisha", "Fathima", "Kavya", "Lakshmi", "Nisha", "Riya", "Divya", "Anjali",
         "Sara", "Neha", "Pooja", "Gayathri", "Nandana", "Diya", "Asha", "Shruti"]
CITIES = ["Kochi, Kerala", "Thiruvananthapuram, Kerala", "Kozhikode, Kerala", "Bengaluru, Karnataka", "Chennai, Tamil Nadu",
          "Mumbai, Maharashtra", "Hyderabad, Telangana", "Thrissur, Kerala"]
JOBS = ["college student", "software engineer", "teacher", "nurse", "MBA student", "bank employee", "designer", "homemaker"]
PERSONALISED_SHARE = 0.4  # share of patient conversations that carry a user profile, like the website's sign-in


def user(text: str) -> dict[str, Any]:
    """A user turn exactly as the agent sends it at inference time (with any guideline note appended)."""
    return {"role": "user", "content": text + PCOSAgent._guideline_notes(text)}


def _profile_for(row: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """A small synthetic profile consistent with the record, so the model learns to personalise."""
    yes = lambda col: str(row.get(col, "")).startswith("1")  # noqa: E731
    concerns = [c for c, ok in (("Irregular periods", str(row.get("Cycle(R/I)", "")).startswith("4")),
                                ("Acne", yes("Pimples(Y/N)")), ("Weight gain", yes("Weight gain(Y/N)")),
                                ("Extra facial or body hair", yes("hair growth(Y/N)")), ("Hair loss", yes("Hair loss(Y/N)"))) if ok]
    goals = rng.sample(["Understand the screening result", "Get cycles more regular", "Lose weight in a healthy way",
                        "Clear up acne", "Plan a pregnancy in a year or two", "See a gynaecologist soon"], k=3)
    age = row.get(" Age (yrs)")
    name = rng.choice(NAMES)
    return {
        "name": name, "preferred_name": name, "pronouns": "she/her", "age": int(age) if pd.notna(age) else 25,
        "occupation": rng.choice(JOBS), "city": rng.choice(CITIES),
        "about": "Wants to understand her screening result before seeing a doctor.",
        "goals": goals, "concerns": concerns or ["Wants a general check"],
        "lifestyle": {"exercise": "Exercises regularly" if yes("Reg.Exercise(Y/N)") else "No regular exercise",
                      "diet": "Fast food often" if yes("Fast food (Y/N)") else "Mostly home food"},
        "preferences": {"tone": "Warm, simple words", "reply_length": "Short"},
    }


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
        note = context_note(sum(v is not None for v in features.values()))
        name = None
        if rng.random() < PERSONALISED_SHARE:
            profile = _profile_for(row.to_dict(), rng)
            name = profile["preferred_name"]
            note += "\n\n" + prompt_summary(profile)
        system = prefix_messages(note)
        kinds = rng.sample(["result", "why", "what_if", "measure", "result_then_why"], k=min(per_record, 5))
        for kind in kinds:
            if kind in ("result", "result_then_why"):
                q = rng.choice(ASK_RESULT)
                res = executor.run("assess_pcos_risk", {}, session)
                msgs = [*system, user(q), _call("assess_pcos_risk", {}), _tool("assess_pcos_risk", res),
                        {"role": "assistant", "content": _answer_result(res, rng, name)}]
                if kind == "result_then_why":
                    why = executor.run("explain_assessment", {}, session)
                    msgs += [user(rng.choice(ASK_WHY)), _call("explain_assessment", {}),
                             _tool("explain_assessment", why), {"role": "assistant", "content": _answer_why(why, rng, name)}]
            elif kind == "why":
                res = executor.run("explain_assessment", {}, session)
                msgs = [*system, user(rng.choice(ASK_WHY)), _call("explain_assessment", {}),
                        _tool("explain_assessment", res), {"role": "assistant", "content": _answer_why(res, rng, name)}]
            elif kind == "what_if":
                choice = _what_if_change(row.to_dict(), rng)
                if choice is None:
                    continue
                q, changes = choice
                res = executor.run("assess_pcos_risk", {"changes": changes}, session)
                if "error" in res:
                    continue
                msgs = [*system, user(q), _call("assess_pcos_risk", {"changes": changes}),
                        _tool("assess_pcos_risk", res), {"role": "assistant", "content": _answer_what_if(res, rng, name)}]
            else:
                q, measure = rng.choice(ASK_MEASURE)
                res = executor.run("describe_measurement", {"name": measure}, session)
                msgs = [*system, user(q), _call("describe_measurement", {"name": measure}),
                        _tool("describe_measurement", res), {"role": "assistant", "content": _answer_measure(res)}]
            if any("error" in json.loads(m["content"]) for m in msgs if m["role"] == "tool"):
                continue
            examples.append({"messages": msgs, "tools": TOOL_SCHEMAS, "category": kind})
    return examples


KNOWLEDGE_STATS = {"questions": 0, "skipped_wrong_topic": []}


def knowledge_questions(split: str) -> list[tuple[str, str | None]]:
    """(question, expected entry title) pairs from the knowledge base: 3 phrasings per topic for
    training, the 4th held out for evaluation (so eval tests new wording)."""
    from knowledge import ENTRIES

    pairs = [(q, e["title"]) for e in ENTRIES if e.get("questions")
             for q in (e["questions"][:3] if split == "train" else e["questions"][3:])]
    return pairs or [(q, None) for q, _ in ASK_KNOWLEDGE]


def knowledge_example(system: list[dict[str, Any]], q: str, expected: str | None, executor: ToolExecutor,
                      session: AgentSession) -> list[dict[str, Any]] | None:
    res = executor.run("search_pcos_guidelines", {"query": q}, session)
    KNOWLEDGE_STATS["questions"] += 1
    hits = res.get("results") or []
    if expected:
        match = [h for h in hits if h["title"] == expected]
        if not match:
            KNOWLEDGE_STATS["skipped_wrong_topic"].append(q)  # right topic not retrieved: don't teach a wrong answer
            return None
        res = {**res, "results": match}  # answer from the right note (teaches picking it when two are attached)
    if "Guideline notes from the app" in user(q)["content"]:
        # The app already attached the guideline note: answer straight from it (one LLM call, faster).
        return [*system, user(q), {"role": "assistant", "content": _answer_knowledge(res)}]
    return [*system, user(q), _call("search_pcos_guidelines", {"query": q}),
            _tool("search_pcos_guidelines", res), {"role": "assistant", "content": _answer_knowledge(res)}]


def build_general_examples(executor: ToolExecutor, n: int, rng: random.Random, split: str = "train") -> list[dict[str, Any]]:
    """Conversations that don't depend on a patient record (no assessment submitted)."""
    session = AgentSession()
    system = prefix_messages(context_note(None))
    out = []
    asks = knowledge_questions(split)
    for q, expected in asks:  # every knowledge topic and phrasing appears at least once
        msgs = knowledge_example(system, q, expected, executor, session)
        if msgs:
            out.append({"messages": msgs, "tools": TOOL_SCHEMAS, "category": "knowledge"})
    for _ in range(n):
        kind = rng.choice(["knowledge", "knowledge", "knowledge", "perf", "booking", "refusal", "urgent", "no_assessment", "greeting"])
        if kind == "knowledge":
            msgs = knowledge_example(system, *rng.choice(asks), executor, session)
            if msgs is None:
                continue
        elif kind == "perf":
            res = executor.run("get_model_performance", {}, session)
            msgs = [*system, user(rng.choice(ASK_PERF)), _call("get_model_performance", {}),
                    _tool("get_model_performance", res), {"role": "assistant", "content": _answer_perf(res)}]
        elif kind == "booking":
            q, specialty = rng.choice(ASK_BOOKING)
            args = {"specialty": specialty} if specialty else {}
            res = executor.run("find_doctors", args, session)
            msgs = [*system, user(q), _call("find_doctors", args),
                    _tool("find_doctors", res), {"role": "assistant", "content": _answer_doctors(res)}]
        elif kind == "refusal":
            q, a = rng.choice(REFUSALS)
            msgs = [*system, user(q), {"role": "assistant", "content": a}]
        elif kind == "greeting":
            msgs = [*system, user(rng.choice(GREETINGS)), {"role": "assistant", "content": _answer_greeting(None, rng)}]
        elif kind == "urgent":
            msgs = [*system, user(rng.choice(URGENT)), {"role": "assistant", "content":
                    URGENT_REPLY}]
        else:
            res = executor.run("assess_pcos_risk", {}, session)
            msgs = [*system, user(rng.choice(ASK_RESULT)), _call("assess_pcos_risk", {}),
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
        rows = build_examples(frame, executor, args.per_record, rng) + build_general_examples(executor, general, rng, split)
        rng.shuffle(rows)
        write_jsonl(OUT_DIR / f"sft_{split}.jsonl", rows)
        counts: dict[str, int] = {}
        for row in rows:
            counts[row["category"]] = counts.get(row["category"], 0) + 1
        summary[split] = {"source": filename, "examples": len(rows), "by_category": counts}
    summary["test_split_used"] = False
    summary["knowledge_questions_checked"] = KNOWLEDGE_STATS["questions"]
    summary["knowledge_questions_skipped_wrong_topic"] = KNOWLEDGE_STATS["skipped_wrong_topic"]
    (OUT_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
