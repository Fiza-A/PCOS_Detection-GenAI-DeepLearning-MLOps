"""Small curated knowledge base the agent can cite instead of relying on model memory.

Content is general health education summarised from the 2023 International
Evidence-based Guideline for the Assessment and Management of PCOS and WHO fact
sheets. It deliberately contains no drug doses or individual treatment advice.
"""
from __future__ import annotations

import re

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
        "keywords": "treatment manage management cure medication lifestyle diet exercise metformin pill fertility therapy",
        "text": (
            "There is no cure, but symptoms can be managed. Healthy lifestyle habits (balanced diet, "
            "regular physical activity, sleep) are recommended for everyone with PCOS. Depending on goals "
            "and symptoms, a clinician may discuss options for cycle regulation, androgen-related symptoms, "
            "metabolic health, or fertility. Treatment choices are individual and must be made with a "
            "qualified healthcare professional."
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


def search(query: str, limit: int = 2) -> list[dict[str, str]]:
    """Keyword-overlap retrieval; deterministic and dependency-free."""
    words = set(re.findall(r"[a-z]+", query.lower()))
    scored = []
    for entry in KNOWLEDGE:
        haystack = set(re.findall(r"[a-z]+", (entry["keywords"] + " " + entry["title"]).lower()))
        score = len(words & haystack)
        if score:
            scored.append((score, entry))
    scored.sort(key=lambda item: -item[0])
    return [{"title": e["title"], "text": e["text"]} for _, e in scored[:limit]]
