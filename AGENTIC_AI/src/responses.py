"""Aria's answer templates, shared by the offline responder and the fine-tuning data.

Keeping one copy means the fine-tuned LFM3 learns exactly the voice users hear
in offline mode. Every function turns a TOOL RESULT into words; none of them
invent numbers. Replies are short (2-4 sentences), warm and plain-spoken,
because they are often read aloud. Pass ``name`` to personalise.
"""
from __future__ import annotations

import random
import re
from typing import Any

ASSISTANT_NAME = "Aria"

DISCLAIMER = [
    "It's a screening estimate, not a diagnosis - a gynaecologist can confirm it properly.",
    "Remember, this is a research model's estimate, so please treat it as a starting point for a chat with a doctor.",
    "Only a doctor can diagnose PCOS, but this gives you something concrete to bring to that appointment.",
]
FOLLOW_UPS = [
    "Would you like me to explain what drove it?",
    "Want me to try a what-if, like a different weight or cycle pattern?",
    "Happy to explain any of these, or help you book a doctor.",
    "",
]
URGENT_REPLY = ("That could need urgent attention. Please contact emergency services or go to the nearest emergency "
                "department now. I can't assess this safely here.")
MEDICATION_REPLY = ("I can't recommend medicines, doses, or changes to treatment - that needs a doctor who knows your full "
                    "history. I can explain general PCOS management options, or help you book a consultation.")
OFF_TOPIC_REPLY = (f"I'm {ASSISTANT_NAME}, the assistant for this PCOS screening project, so I can help with your assessment, "
                   "the model, general PCOS questions, or booking a doctor.")
NO_ASSESSMENT_REPLY = ("I don't have an assessment for you yet. Please fill in the assessment form first - you can leave unknown "
                       "values blank - and then I can walk you through the result.")


def _hello(name: str | None, rng: random.Random) -> str:
    return rng.choice([f"{name}, ", f"Okay {name}, ", ""]) if name else ""


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def _value(f: dict[str, Any]) -> str:
    v = str(f.get("value", "")).replace(" count", "")
    return v.lower() if v.replace(" ", "").isalpha() else v


def _lower_words(text: str) -> str:
    # Lower-case ordinary words but keep abbreviations (LH, AMH, BMI, FSH/LH) as they are.
    return " ".join(w if any(c.isupper() for c in w[1:]) or w.isupper() else w.lower() for w in text.split())


def _factor_phrase(f: dict[str, Any]) -> str:
    name, v = _lower_words(f["input"].replace(" - ", " ")), _value(f)
    if v == "yes":
        return name
    if v == "no":
        return f"no {name}"
    return f"{name} ({v})"


def _points(f: dict[str, Any]) -> str:
    n = re.sub(r"[^0-9.]", "", str(f["change_in_probability"])) or "0"
    return f"{'up' if 'raise' in f['effect'] else 'down'} {n} points"


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _label(r: dict[str, Any]) -> str:
    return "the \"likely\" range" if "likely" in r["model_label"].lower() and "unlikely" not in r["model_label"].lower() else "the \"unlikely\" range"


def answer_result(r: dict[str, Any], rng: random.Random, name: str | None = None) -> str:
    hello = _hello(name, rng)
    lead = rng.choice([
        f"{hello}your screening estimate is {r['probability']}, which puts you in {_label(r)}.",
        f"{hello}the model puts your estimate at {r['probability']} - that's in {_label(r)} (the cut-off is {r['threshold']}).",
    ])
    raising = [_factor_phrase(f) for f in r["top_factors"] if "raise" in f["effect"]][:3]
    why = f" The biggest reasons are your {_join(raising)}." if raising else ""
    return " ".join(x for x in [_cap(lead) + why, rng.choice(DISCLAIMER), rng.choice(FOLLOW_UPS)] if x)


def answer_why(r: dict[str, Any], rng: random.Random, name: str | None = None) -> str:
    lines = "\n".join(f"- {_cap(_factor_phrase(f))}: {_points(f)}" for f in r["factors"][:4])
    lead = rng.choice([
        f"{_hello(name, rng)}compared with a typical profile ({r['typical_profile_probability']}), these moved your estimate to {r['probability']}:",
        f"{_hello(name, rng)}here's what took you from a typical {r['typical_profile_probability']} to {r['probability']}:",
    ])
    tail = rng.choice([
        "These are what the model leans on, not causes of PCOS.",
        "That's how the model reasons, not proof of what's causing anything - a doctor can look at the full picture.",
    ])
    return f"{_cap(lead)}\n{lines}\n{tail}"


def answer_what_if(r: dict[str, Any], rng: random.Random, name: str | None = None) -> str:
    w = r["what_if"]
    changed = _join([f"{k.lower()} were {v}" for k, v in w["changed"].items()])
    moved = "barely changes" if abs(float(re.sub(r"[^0-9.\-]", "", str(w["difference"])) or 0)) < 1 else "would go"
    lead = (f"{_hello(name, rng)}if your {changed}, your estimate {moved} from {r['probability']} to {w['probability']}"
            f" ({w['difference']}).")
    return _cap(lead) + " " + rng.choice([
        "That's only how the model reacts to that one change; in real life several things usually shift together.",
        "Keep in mind it's a what-if for the model, not a promise about your health.",
    ])


def answer_performance(r: dict[str, Any]) -> str:
    m = r["metrics"]
    if isinstance(m, str):
        return "The evaluation report isn't available on this server, so I can't quote the model's accuracy right now."
    return (f"On {r['test_records']} patients it had never seen, the model reached accuracy {m['accuracy']}, sensitivity "
            f"{m['recall']} and ROC-AUC {m['roc_auc']}. That's one small dataset with no clinical validation, so it's an "
            "academic result, not proof it works in practice.")


def _first_sentences(text: str, max_words: int = 95) -> str:
    out: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if out and len(" ".join(out + [sentence]).split()) > max_words:
            break
        out.append(sentence)
    return " ".join(out)


def answer_knowledge(r: dict[str, Any], name: str | None = None, rng: random.Random | None = None) -> str:
    if not r["results"]:
        return "I don't have reliable information on that - a doctor is the best person to ask."
    rng = rng or random.Random(0)
    opener = rng.choice([f"Good question, {name}. ", f"{name}, here's the short version: ", ""]) if name else ""
    return opener + _first_sentences(r["results"][0]["text"])


def answer_measure(r: dict[str, Any]) -> str:
    unit = f", measured in {r['unit']}" if r.get("unit") and r["unit"] not in ("count",) else ""
    extra = f" You entered {r['users_value']}." if "users_value" in r else ""
    return f"{r['name']}{unit}: {r['description']}{extra}"


def answer_doctors(r: dict[str, Any]) -> str:
    doctors = r.get("doctors", [])
    if not doctors:
        return "I couldn't load the clinician directory right now."
    lines = "\n".join(f"- {d['name']}, {d['specialty']} ({d['experience_years']} years) - next free {d['next_available']}" for d in doctors[:3])
    return f"Here are a few clinicians with open slots:\n{lines}\nTap \"Book consultation\" to choose a time - I can't book it for you."


def answer_greeting(name: str | None, rng: random.Random) -> str:
    hi = f"Hi {name}!" if name else "Hi!"
    return rng.choice([
        f"{hi} I'm {ASSISTANT_NAME}. I can explain your result, try a what-if, answer PCOS questions or help you book a doctor. What's on your mind?",
        f"{hi} Good to see you. Ask me about your assessment, PCOS in general, or finding a doctor.",
    ])
