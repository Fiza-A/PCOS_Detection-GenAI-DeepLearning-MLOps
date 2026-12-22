"""Small curated knowledge base the agent can cite instead of relying on model memory.

Content is general health education summarised from the 2023 International
Evidence-based Guideline for the Assessment and Management of PCOS and WHO fact
sheets. It deliberately contains no drug doses or individual treatment advice.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

KNOWLEDGE: tuple[dict[str, str], ...] = (
    {
        "id": "what_is_pcos",
        "title": "What PCOS is",
        "keywords": "pcos polycystic ovary syndrome definition what is overview hormone condition",
        "text": (
            "Polycystic ovary syndrome (PCOS) is a common hormonal condition affecting an estimated "
            "6-13% of women of reproductive age (WHO). It involves irregular ovulation, higher androgen "
            "('male-type' hormone) levels, and often many small follicles on the ovaries. Many people "
            "with PCOS are undiagnosed. It is a long-term condition that can be managed."
        ),
    },
    {
        "id": "diagnosis_criteria",
        "title": "How PCOS is diagnosed (Rotterdam criteria)",
        "keywords": "diagnosis diagnose criteria rotterdam how test confirmed doctor ultrasound amh",
        "text": (
            "In adults, PCOS is usually diagnosed when at least two of three features are present, after "
            "other causes (such as thyroid disease or high prolactin) are excluded: (1) irregular or absent "
            "ovulation, often seen as irregular cycles; (2) signs of high androgens, either clinical "
            "(excess hair growth, acne, scalp hair loss) or on blood tests; (3) polycystic ovarian "
            "morphology on ultrasound. The 2023 international guideline allows a raised AMH level as an "
            "alternative to ultrasound in adults. In adolescents, both irregular cycles and high androgens "
            "are required, and ultrasound is not recommended within 8 years of the first period."
        ),
    },
    {
        "id": "symptoms",
        "title": "Common signs and symptoms",
        "keywords": "symptoms signs acne hair growth hirsutism hair loss weight gain irregular periods skin darkening infertility",
        "text": (
            "Common signs include irregular, infrequent or absent periods; excess facial or body hair; "
            "acne; scalp hair thinning; weight gain or difficulty losing weight; dark velvety skin patches "
            "(acanthosis nigricans, linked to insulin resistance); and difficulty becoming pregnant. "
            "Symptoms vary widely and not everyone has all of them."
        ),
    },
    {
        "id": "long_term_health",
        "title": "Associated long-term health risks",
        "keywords": "risk risks long term diabetes heart cardiovascular endometrial cancer depression anxiety sleep apnea complications",
        "text": (
            "PCOS is associated with higher risk of insulin resistance and type 2 diabetes, gestational "
            "diabetes, unfavourable cholesterol and blood pressure, endometrial changes when periods are "
            "infrequent, sleep apnoea, and anxiety and depression. Regular check-ups such as blood-sugar "
            "and blood-pressure screening are generally recommended."
        ),
    },
    {
        "id": "management",
        "title": "How PCOS is managed",
        "keywords": "treatment treat treated manage managed management cure cured curable medication lifestyle metformin pill fertility therapy",
        "text": (
            "There is no cure, but symptoms can be managed. Healthy lifestyle habits (balanced diet, "
            "regular physical activity, sleep) are recommended for everyone with PCOS. Depending on goals "
            "and symptoms, a clinician may discuss options for cycle regulation, androgen-related symptoms, "
            "metabolic health, or fertility. Treatment choices are individual and must be made with a "
            "qualified healthcare professional."
        ),
    },
    {
        "id": "exercise",
        "title": "Exercise and physical activity (walking, running, gym)",
        "keywords": "exercise physical activity active run running jog jogging walk walking gym workout sport sports yoga "
                    "swim swimming cycling cardio strength weights training fitness safe steps",
        "text": (
            "Yes - physical activity is safe and recommended for people with PCOS, and PCOS itself does not rule out "
            "walking or running. The best exercise is one you enjoy and can keep doing; no single type is better than "
            "another. Guideline targets for adults: at least 150 minutes a week of moderate activity (like brisk "
            "walking) or 75 minutes of vigorous activity (like running), or a mix, plus muscle-strengthening "
            "exercise on 2 non-consecutive days. For modest weight loss or to avoid regaining weight, aim for about "
            "250 minutes moderate or 150 minutes vigorous a week. Sitting less also helps. Exercise improves insulin "
            "sensitivity, heart health and mood even without weight loss. If you are new to running, build up "
            "gradually, for example by mixing walking and jogging. Check with a doctor first if you are pregnant, "
            "have chest pain, fainting, a heart condition or an injury."
        ),
    },
    {
        "id": "diet",
        "title": "Diet and weight",
        "keywords": "diet food eat eating nutrition weight lose loss calories sugar carbs keto vegetarian meal "
                   "junk fast healthy",
        "text": (
            "No single diet has been shown to be best for PCOS; general healthy eating suited to your culture, budget "
            "and tastes is recommended: plenty of vegetables, fruit, whole grains, pulses and protein, with fewer "
            "sugary drinks, fried and highly processed foods. If you carry extra weight, losing even 5-10% of body "
            "weight can improve cycles, insulin resistance and other symptoms. Very restrictive or fad diets are "
            "hard to sustain; steady habits work better. A dietitian can help build a plan around your routine."
        ),
    },
    {
        "id": "sleep_stress_mood",
        "title": "Sleep, stress and emotional wellbeing",
        "keywords": "sleep tired fatigue stress stressed anxiety anxious depression depressed mood sad emotional "
                    "mental health wellbeing worry worried body image",
        "text": (
            "Anxiety, low mood and body-image worries are more common with PCOS, and it is worth talking about them "
            "with a doctor or counsellor. Regular sleep (about 7-9 hours for adults), a consistent bedtime, physical "
            "activity and stress-management habits such as breathing exercises, yoga or time outdoors all help. "
            "Loud snoring or daytime sleepiness can be checked by a doctor, as sleep apnoea is more common with PCOS."
        ),
    },
    {
        "id": "when_to_see_doctor",
        "title": "When to see a doctor",
        "keywords": "doctor see visit when gynecologist endocrinologist appointment help urgent consult",
        "text": (
            "See a doctor or gynaecologist if periods are irregular, absent for several months, very heavy, "
            "or if there is excess hair growth, persistent acne, unexplained weight change, or difficulty "
            "conceiving. Seek urgent care for very heavy bleeding with dizziness, severe pelvic pain, or "
            "signs of pregnancy complications."
        ),
    },
    {
        "id": "about_this_model",
        "title": "About this project's prediction model",
        "keywords": "model accuracy reliable how works dlnn neural network data dataset limitations trust",
        "text": (
            "The prediction comes from a small neural network (DLNN, 58 -> 128 -> 64 -> 32 -> 1) trained on "
            "378 records from one public dataset of 541 patients from Kerala, India. It was evaluated once on "
            "82 held-out records. It has not been externally or clinically validated, the data's units and "
            "labelling process are not fully documented, and several inputs (follicle counts, cycle "
            "pattern) overlap with the diagnostic criteria themselves. It is an academic demonstration, not "
            "a diagnostic tool."
        ),
    },
)


STOPWORDS = frozenset(
    "a an the is are am be was it its i me my you your u we what how why when which who do does did can could "
    "should would will to of in on for or and with about this that there have has any some so pcos pcod "
    # common Hinglish filler words
    "hai kya se me mein ke ka ki ko hota hoti hain bahut "
    # words about the user's own assessment, answered by tools rather than guideline notes
    "result results high low factor factors affect affected prediction predicted estimate score".split()
)
KB_FILE = Path(__file__).resolve().parents[1] / "knowledge" / "pcos_kb.json"


def _load_entries() -> list[dict[str, Any]]:
    """The curated guideline knowledge base (knowledge/pcos_kb.json) plus the built-in model card.

    Falls back to the small built-in set above if the file is missing.
    """
    if not KB_FILE.is_file():
        return list(KNOWLEDGE)
    entries = json.loads(KB_FILE.read_text(encoding="utf-8"))
    return entries + [e for e in KNOWLEDGE if e["id"] == "about_this_model"]


def _stem(w: str) -> str:
    if w in ("pcos", "pmos", "pcod") or w in STOPWORDS:
        return w
    for suffix in ("ing", "ed", "es", "s"):
        if len(w) > len(suffix) + 2 and w.endswith(suffix) and not w.endswith("ss"):
            w = w[: -len(suffix)]
            if suffix in ("ing", "ed") and len(w) > 2 and w[-1] == w[-2] and w[-1] not in "lsz":
                w = w[:-1]  # running -> runn -> run
            return w
    return w


def _tokens(text: str) -> list[str]:
    # Collapse stretched typing ("runningggg" -> "running"), then stem simply ("periods" -> "period").
    text = re.sub(r"([a-z]){2,}", r"", text.lower())
    return [_stem(w) for w in re.findall(r"[a-z]+", text)]


def _document(entry: dict[str, Any]) -> list[str]:
    # Title counts twice; 3 example questions are indexed, the 4th is held out to test new wording.
    parts = [entry["title"], entry["title"], entry.get("keywords", ""), entry["text"], *entry.get("questions", [])[:3]]
    return [t for t in _tokens(" ".join(parts)) if t not in STOPWORDS]


ENTRIES = _load_entries()
_DOCS = [_document(e) for e in ENTRIES]
_N = len(ENTRIES)
_AVG = sum(map(len, _DOCS)) / max(_N, 1)
_DF: dict[str, int] = {}
for _doc in _DOCS:
    for _w in set(_doc):
        _DF[_w] = _DF.get(_w, 0) + 1
_TF = [{w: d.count(w) for w in set(d)} for d in _DOCS]

# Guideline notes are only attached when the best match is at least this strong.
NOTE_MIN_SCORE = 2.5


def _bm25(words: list[str], i: int, k1: float = 1.2, b: float = 0.75) -> float:
    score, tf, length = 0.0, _TF[i], len(_DOCS[i])
    for w in words:
        f = tf.get(w, 0)
        if f:
            idf = math.log(1 + (_N - _DF[w] + 0.5) / (_DF[w] + 0.5))
            score += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * length / _AVG))
    return score


def search(query: str, limit: int = 2, min_score: float = 0.0) -> list[dict[str, str]]:
    """BM25 retrieval over title, keywords, text and example questions; deterministic, no dependencies."""
    all_words = list(dict.fromkeys(_tokens(query)))
    words = [w for w in all_words if w not in STOPWORDS]
    if not words:  # e.g. "What is PCOS?" - only filler words left: answer with the overview topic
        overview = [e for e in ENTRIES if e["id"] in ("what_is_pcos",)]
        return [{"title": e["title"], "text": e["text"]} for e in overview][:limit] if {"pcos", "pcod"} & set(all_words) else []
    scored = [(s, -i, e) for i, e in enumerate(ENTRIES) if (s := _bm25(words, i)) > min_score]
    scored.sort(key=lambda item: (-item[0], -item[1]))
    return [{"title": e["title"], "text": e["text"]} for _, _, e in scored[:limit]]
