"""Single source of human-facing metadata for the 41 raw model input columns.

The raw column names (including their irregular whitespace) come from the source
CSV and must match the fitted preprocessing pipeline exactly. Everything else here
- labels, units, aliases, descriptions - is presentation metadata only and never
changes what the model receives.

Descriptions are educational summaries, not clinical reference ranges. The Phase 1
audit found that units and expected ranges are not established for this dataset,
so no "normal range" is asserted here.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Feature:
    column: str               # exact raw CSV column name
    label: str                # display label
    alias: str                # short snake_case name used by the agent's tools
    section: str
    unit: str = ""
    description: str = ""
    extra_aliases: tuple[str, ...] = field(default_factory=tuple)


SECTIONS = (
    ("profile", "Profile & vitals"),
    ("cycle", "Menstrual & reproductive history"),
    ("symptoms", "Symptoms & lifestyle"),
    ("body", "Body measurements & blood pressure"),
    ("labs", "Laboratory results"),
    ("ultrasound", "Ultrasound findings"),
)

FEATURES: tuple[Feature, ...] = (
    # Profile & vitals
    Feature(" Age (yrs)", "Age", "age", "profile", "years", "Age at the time of the record."),
    Feature("Weight (Kg)", "Weight", "weight", "profile", "kg", "Body weight."),
    Feature("Height(Cm) ", "Height", "height", "profile", "cm", "Standing height."),
    Feature("BMI", "BMI", "bmi", "profile", "kg/m²", "Body-mass index: weight (kg) divided by height (m) squared. Calculated automatically when weight and height are entered."),
    Feature("Blood Group", "Blood group", "blood_group", "profile", "", "ABO/Rh blood group, stored as a numeric code in the source data."),
    Feature("Pulse rate(bpm) ", "Pulse rate", "pulse", "profile", "bpm", "Resting heart rate.", ("heart_rate",)),
    Feature("RR (breaths/min)", "Respiratory rate", "respiratory_rate", "profile", "breaths/min", "Breaths per minute at rest.", ("rr",)),
    Feature("Hb(g/dl)", "Hemoglobin", "hemoglobin", "profile", "g/dL", "Blood hemoglobin concentration.", ("hb",)),
    # Menstrual & reproductive
    Feature("Cycle(R/I)", "Cycle pattern", "cycle_pattern", "cycle", "", "Whether menstrual cycles are regular or irregular. Irregular or absent ovulation is one of the three Rotterdam criteria for PCOS.", ("cycle", "cycle_regularity")),
    Feature("Cycle length(days)", "Cycle length (as recorded)", "cycle_length", "cycle", "days", "Recorded menstrual cycle length field. In this dataset values are mostly 0-12, so it likely records bleeding days; the source does not document this."),
    Feature("Marraige Status (Yrs)", "Years married", "marriage_years", "cycle", "years", "Duration of marriage in years, as recorded in the source data.", ("marriage_status",)),
    Feature("Pregnant(Y/N)", "Currently pregnant", "pregnant", "cycle", "", "Pregnancy status at the time of the record."),
    Feature("No. of abortions", "Previous abortions", "abortions", "cycle", "count", "Number of previous pregnancy losses or terminations recorded."),
    # Symptoms & lifestyle
    Feature("Weight gain(Y/N)", "Recent weight gain", "weight_gain", "symptoms", "", "Self-reported weight gain. Weight gain and insulin resistance are common in PCOS."),
    Feature("hair growth(Y/N)", "Excess hair growth", "hair_growth", "symptoms", "", "Excess facial or body hair (hirsutism), a clinical sign of high androgen levels.", ("hirsutism",)),
    Feature("Skin darkening (Y/N)", "Skin darkening", "skin_darkening", "symptoms", "", "Dark, velvety skin patches (acanthosis nigricans), often linked to insulin resistance."),
    Feature("Hair loss(Y/N)", "Hair thinning / loss", "hair_loss", "symptoms", "", "Scalp hair thinning, which can be androgen-related."),
    Feature("Pimples(Y/N)", "Acne", "pimples", "symptoms", "", "Persistent acne, which can be a sign of high androgen levels.", ("acne",)),
    Feature("Fast food (Y/N)", "Frequent fast food", "fast_food", "symptoms", "", "Self-reported regular fast-food consumption."),
    Feature("Reg.Exercise(Y/N)", "Regular exercise", "exercise", "symptoms", "", "Self-reported regular physical exercise.", ("regular_exercise",)),
    # Body measurements
    Feature("Hip(inch)", "Hip circumference", "hip", "body", "inch", "Hip circumference."),
    Feature("Waist(inch)", "Waist circumference", "waist", "body", "inch", "Waist circumference."),
    Feature("Waist:Hip Ratio", "Waist-to-hip ratio", "waist_hip_ratio", "body", "", "Waist divided by hip circumference; a marker of central fat distribution. Calculated automatically.", ("whr",)),
    Feature("BP _Systolic (mmHg)", "Systolic blood pressure", "bp_systolic", "body", "mmHg", "Upper blood-pressure value.", ("systolic",)),
    Feature("BP _Diastolic (mmHg)", "Diastolic blood pressure", "bp_diastolic", "body", "mmHg", "Lower blood-pressure value.", ("diastolic",)),
    # Labs
    Feature("  I   beta-HCG(mIU/mL)", "beta-hCG (first test)", "beta_hcg_1", "labs", "mIU/mL", "Pregnancy hormone, first measurement.", ("hcg_1",)),
    Feature("II    beta-HCG(mIU/mL)", "beta-hCG (second test)", "beta_hcg_2", "labs", "mIU/mL", "Pregnancy hormone, second measurement.", ("hcg_2",)),
    Feature("FSH(mIU/mL)", "FSH", "fsh", "labs", "mIU/mL", "Follicle-stimulating hormone, which drives follicle development."),
    Feature("LH(mIU/mL)", "LH", "lh", "labs", "mIU/mL", "Luteinizing hormone. A raised LH relative to FSH is often seen in PCOS."),
    Feature("FSH/LH", "FSH/LH ratio", "fsh_lh_ratio", "labs", "", "FSH divided by LH. Calculated automatically.", ("fsh_lh",)),
    Feature("TSH (mIU/L)", "TSH", "tsh", "labs", "mIU/L", "Thyroid-stimulating hormone. Thyroid disorders can mimic PCOS symptoms and are usually ruled out first."),
    Feature("AMH(ng/mL)", "AMH", "amh", "labs", "ng/mL", "Anti-Müllerian hormone, made by small ovarian follicles. Often raised in PCOS because of a higher follicle count."),
    Feature("PRL(ng/mL)", "Prolactin", "prolactin", "labs", "ng/mL", "Prolactin. High prolactin can cause irregular cycles and is usually ruled out first.", ("prl",)),
    Feature("Vit D3 (ng/mL)", "Vitamin D3", "vitamin_d3", "labs", "ng/mL", "Vitamin D level.", ("vit_d3", "vitamin_d")),
    Feature("PRG(ng/mL)", "Progesterone", "progesterone", "labs", "ng/mL", "Progesterone, which rises after ovulation.", ("prg",)),
    Feature("RBS(mg/dl)", "Random blood sugar", "blood_sugar", "labs", "mg/dL", "Random blood glucose.", ("rbs", "glucose")),
    # Ultrasound
    Feature("Follicle No. (L)", "Follicles - left ovary", "follicles_left", "ultrasound", "count", "Number of follicles seen in the left ovary on ultrasound. A high follicle count (polycystic ovarian morphology) is one of the Rotterdam criteria."),
    Feature("Follicle No. (R)", "Follicles - right ovary", "follicles_right", "ultrasound", "count", "Number of follicles seen in the right ovary on ultrasound."),
    Feature("Avg. F size (L) (mm)", "Avg follicle size - left", "follicle_size_left", "ultrasound", "mm", "Average follicle diameter, left ovary."),
    Feature("Avg. F size (R) (mm)", "Avg follicle size - right", "follicle_size_right", "ultrasound", "mm", "Average follicle diameter, right ovary."),
    Feature("Endometrium (mm)", "Endometrial thickness", "endometrium", "ultrasound", "mm", "Thickness of the uterine lining on ultrasound."),
)

# Human-readable meanings for the numeric category codes in the source data.
# Blood-group codes follow the public Kaggle PCOS dataset convention.
CATEGORY_LABELS: dict[str, dict[str, str]] = {
    "Blood Group": {"11": "A+", "12": "A-", "13": "B+", "14": "B-", "15": "O+", "16": "O-", "17": "AB+", "18": "AB-"},
    "Cycle(R/I)": {"2": "Regular", "4": "Irregular", "5": "Irregular (code 5)"},
}
YES_NO_LABELS = {"0": "No", "1": "Yes"}

# Inputs derived from other inputs; the web UI computes these automatically.
DERIVED = {
    "BMI": ("Weight (Kg)", "Height(Cm) "),
    "Waist:Hip Ratio": ("Waist(inch)", "Hip(inch)"),
    "FSH/LH": ("FSH(mIU/mL)", "LH(mIU/mL)"),
}

BY_COLUMN: dict[str, Feature] = {f.column: f for f in FEATURES}


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


_ALIAS_INDEX: dict[str, str] = {}
for _f in FEATURES:
    for _key in (_f.column, _f.label, _f.alias, *_f.extra_aliases):
        _ALIAS_INDEX.setdefault(_norm(_key), _f.column)


def resolve(name: str) -> str | None:
    """Map an alias, label, or raw column name (any casing/spacing) to the raw column."""
    return _ALIAS_INDEX.get(_norm(str(name)))


def normalize_code(value: object) -> str:
    """'1.0' -> '1', 15 -> '15'; leaves non-numeric text unchanged."""
    text = str(value).strip()
    try:
        number = float(text)
    except ValueError:
        return text
    return str(int(number)) if number.is_integer() else text


def category_label(column: str, value: object) -> str:
    code = normalize_code(value)
    if column in CATEGORY_LABELS:
        return CATEGORY_LABELS[column].get(code, code)
    if column.endswith("(Y/N)") or column == "Reg.Exercise(Y/N)":
        return YES_NO_LABELS.get(code, code)
    return code


def public_catalog() -> dict:
    """JSON-serializable catalog for the web UI and the agent."""
    return {
        "sections": [{"id": sid, "title": title} for sid, title in SECTIONS],
        "features": [
            {
                "column": f.column, "label": f.label, "alias": f.alias, "section": f.section,
                "unit": f.unit, "description": f.description,
                "derived_from": list(DERIVED.get(f.column, ())),
            }
            for f in FEATURES
        ],
        "category_labels": CATEGORY_LABELS,
        "yes_no_labels": YES_NO_LABELS,
    }
