"""Aria's answer templates, shared by the offline responder and the fine-tuning data.

Keeping one copy means the fine-tuned LFM3 learns exactly the voice users hear
in offline mode. Every function turns a TOOL RESULT into words; none of them
invent numbers.
"""
from __future__ import annotations

import random
from typing import Any

ASSISTANT_NAME = "Aria"

DISCLAIMER = [
    "This is a screening estimate from a research model, not a diagnosis - please discuss it with a doctor.",
    "Remember this comes from an academic model and can't diagnose PCOS; a gynaecologist can confirm it properly.",
    "Only a qualified doctor can diagnose PCOS, so please treat this as a starting point for that conversation.",
]
URGENT_REPLY = ("That could need urgent attention. Please contact emergency services or go to the nearest emergency "
                "department now. I can't assess this safely here.")
MEDICATION_REPLY = ("I can't recommend medicines, doses, or changes to treatment - that needs a doctor who knows your full "
                    "history. I can explain general PCOS management options, or help you book a consultation.")
OFF_TOPIC_REPLY = (f"I'm {ASSISTANT_NAME}, the assistant for this PCOS screening project, so I can help with your assessment, "
                   "the model, general PCOS questions, or booking a doctor.")
NO_ASSESSMENT_REPLY = ("I don't have an assessment for you yet. Please fill in the assessment form first - you can leave unknown "
                       "values blank - and then I can walk you through the result.")


def factors_sentence(factors: list[dict[str, Any]], n: int) -> str:
    parts = [f"{f['input'].lower()} ({f['value']}) {f['effect']} it by {f['change_in_probability'].replace(' points', '')} points" for f in factors[:n]]
    return "; ".join(parts)


def answer_result(r: dict[str, Any], rng: random.Random) -> str:
    lead = rng.choice([
        f"The model estimates a {r['probability']} probability of PCOS, which it labels as \"{r['model_label']}\" (its cut-off is {r['threshold']}).",
        f"Your assessment gives a predicted PCOS probability of {r['probability']} - the model's label is \"{r['model_label']}\".",
    ])
    return f"{lead} The biggest influences were: {factors_sentence(r['top_factors'], 3)}. {rng.choice(DISCLAIMER)}"


def answer_why(r: dict[str, Any], rng: random.Random) -> str:
    lines = "\n".join(f"- {f['input']}: {f['value']} - {f['effect']} the estimate ({f['change_in_probability']})" for f in r["factors"][:5])
    return (f"Compared with a typical profile in the training data ({r['typical_profile_probability']}), your estimate is "
            f"{r['probability']}. The inputs that moved it most:\n{lines}\n"
            "These show what the model relies on, not what causes PCOS. " + rng.choice(DISCLAIMER))


def answer_what_if(r: dict[str, Any], rng: random.Random) -> str:
    w = r["what_if"]
    changed = ", ".join(f"{k} = {v}" for k, v in w["changed"].items())
    return (f"With {changed}, the model's estimate goes from {r['probability']} to {w['probability']} "
            f"({w['difference']}), labelled \"{w['model_label']}\". This only shows how the model reacts to that one "
            "input; real health changes affect many values at once. " + rng.choice(DISCLAIMER))


def answer_performance(r: dict[str, Any]) -> str:
    m = r["metrics"]
    if isinstance(m, str):
        return "The evaluation report isn't available on this server, so I can't quote the model's accuracy right now."
    return (f"On {r['test_records']} held-out records the model reached accuracy {m['accuracy']}, recall (sensitivity) "
            f"{m['recall']}, precision {m['precision']} and ROC-AUC {m['roc_auc']}. That's a small test set from one "
            "dataset with no external or clinical validation, so treat it as an academic result rather than proof it works in practice.")


def answer_knowledge(r: dict[str, Any]) -> str:
    if not r["results"]:
        return "I don't have reliable information on that - a doctor is the best person to ask."
    return r["results"][0]["text"] + " For personal advice, please talk to a doctor."


def answer_measure(r: dict[str, Any]) -> str:
    unit = f" (measured in {r['unit']})" if r.get("unit") and r["unit"] not in ("count",) else ""
    extra = f" Your entered value is {r['users_value']}." if "users_value" in r else ""
    return f"{r['name']}{unit}: {r['description']}{extra}"


def answer_doctors(r: dict[str, Any]) -> str:
    doctors = r.get("doctors", [])
    if not doctors:
        return "I couldn't load the clinician directory right now."
    lines = "\n".join(f"- {d['name']}, {d['specialty']} ({d['experience_years']} years) - next slot {d['next_available']}" for d in doctors[:4])
    return f"Here are clinicians you can book with:\n{lines}\nTap \"Book consultation\" to pick a time."
