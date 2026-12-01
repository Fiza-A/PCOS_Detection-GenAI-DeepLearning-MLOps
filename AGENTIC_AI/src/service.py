"""Shared, read-only access to the frozen DLNN and project reports.

Used by both the web API and the agent's tools so predictions come from exactly
one code path. Loading is lazy and failure-tolerant: if the gitignored artifacts
(dataset, checkpoint, reports) are absent, callers get a clear ``unavailable``
reason instead of a crash.
"""
from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DL_SRC = ROOT / "DLNN" / "src"
MLOPS_SRC = ROOT / "MLOPS" / "src"
DL_REPORTS = ROOT / "DLNN" / "reports"
GENAI_REPORTS = ROOT / "GENAI" / "reports"
MLOPS_REGISTRY = ROOT / "MLOPS" / "model_registry" / "registry.json"

for _path in (DL_SRC, MLOPS_SRC):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from feature_catalog import BY_COLUMN, FEATURES, category_label, normalize_code, resolve  # noqa: E402


def _fmt_number(value: Any) -> Any:
    """Display form of a numeric input: at most 2 decimals, no trailing zeros."""
    try:
        number = round(float(value), 2)
    except (TypeError, ValueError):
        return value
    return int(number) if number.is_integer() else number


class ModelUnavailable(RuntimeError):
    """Raised when the frozen model artifacts cannot be loaded."""


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


class PCOSService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._predictor: Any = None
        self._explainer: Any = None
        self._error: str | None = None
        self._loaded = False

    # ------------------------------------------------------------------ loading
    def _load(self) -> None:
        with self._lock:
            if self._loaded:
                return
            try:
                from predict import PCOSPredictor  # imports torch; deferred on purpose
                from local_explain import LocalExplainer

                self._predictor = PCOSPredictor()
                self._explainer = LocalExplainer(self._predictor)
            except Exception as exc:  # surfaced to the UI as a readable reason
                self._error = f"{type(exc).__name__}: {exc}"
            self._loaded = True

    @property
    def available(self) -> bool:
        self._load()
        return self._predictor is not None

    @property
    def unavailable_reason(self) -> str | None:
        self._load()
        return self._error

    def _require(self) -> Any:
        if not self.available:
            raise ModelUnavailable(self._error or "Model artifacts are not loaded.")
        return self._predictor

    # --------------------------------------------------------------- inference
    def schema(self) -> dict[str, Any]:
        predictor = self._require()
        schema = predictor.schema()
        schema["categories"] = {
            column: [{"value": v, "label": category_label(column, v)} for v in values]
            for column, values in schema["categories"].items()
        }
        schema.pop("feature_names", None)
        return schema

    def complete_record(self, values: dict[str, Any]) -> dict[str, Any]:
        """Accept raw columns or aliases; fill unspecified inputs with None (imputed)."""
        predictor = self._require()
        record: dict[str, Any] = {column: None for column in predictor.input_features}
        unknown = []
        for key, value in values.items():
            column = key if key in record else resolve(key)
            if column is None or column not in record:
                unknown.append(key)
                continue
            record[column] = value
        if unknown:
            raise ValueError("Unknown input field(s): " + ", ".join(map(str, unknown)))
        for column in predictor.categorical_features:
            if record[column] not in (None, ""):
                record[column] = self._match_category(column, record[column], predictor.categories[column])
        return record

    @staticmethod
    def _match_category(column: str, value: Any, categories: list[str]) -> str:
        """Accept codes ('1', 1, '1.0') or labels ('yes', 'Irregular', 'O+') for encoder categories."""
        text = str(value).strip()
        if text in categories:
            return text
        synonyms = {"y": "yes", "true": "yes", "n": "no", "false": "no"}
        wanted = synonyms.get(text.lower(), text.lower())
        for category in categories:
            if normalize_code(category) == normalize_code(text) or category_label(column, category).lower() == wanted:
                return category
        options = ", ".join(category_label(column, c) for c in categories)
        raise ValueError(f"{BY_COLUMN[column].label}: '{value}' is not a recorded category. Use one of: {options}.")

    def predict(self, values: dict[str, Any], explain: bool = True, top_k: int = 8) -> dict[str, Any]:
        predictor = self._require()
        record = self.complete_record(values)
        result = predictor.predict(record)
        provided = [c for c, v in record.items() if v is not None and str(v).strip() != ""]
        result["inputs_provided"] = len(provided)
        result["inputs_imputed"] = [BY_COLUMN[c].label for c in record if c not in provided]
        if explain:
            explanation = self._explainer.explain(record)
            factors = []
            for column, contribution in list(explanation["contributions"].items())[:top_k]:
                feature = BY_COLUMN[column]
                raw = record[column]
                factors.append({
                    "column": column,
                    "label": feature.label,
                    "alias": feature.alias,
                    "value": None if raw is None or str(raw).strip() == "" else (
                        category_label(column, raw) if column in predictor.categorical_features else _fmt_number(raw)
                    ),
                    "unit": feature.unit,
                    "imputed": column not in provided,
                    "contribution": contribution,
                })
            explanation["top_factors"] = factors
            explanation.pop("contributions")
            result["explanation"] = explanation
        return result

    # ------------------------------------------------------------------ reports
    def model_card(self) -> dict[str, Any]:
        evaluation = _read_json(DL_REPORTS / "test_evaluation.json")
        training = _read_json(DL_REPORTS / "training_summary.json")
        genai = {}
        for generator in ("ctgan", "tvae"):
            gate = _read_json(GENAI_REPORTS / "quality_gate" / f"{generator}.json")
            if gate:
                genai[generator.upper()] = {
                    "status": gate.get("status"),
                    "numerical_fidelity": gate["criteria"]["numerical_fidelity"].get("value"),
                    "categorical_fidelity": gate["criteria"]["categorical_fidelity"].get("value"),
                    "association_fidelity": gate["criteria"]["association_fidelity"].get("value"),
                }
        registry = _read_json(MLOPS_REGISTRY)
        return {
            "model": "PCOSDLNN (58 → 128 → 64 → 32 → 1)",
            "parameters": 18305,
            "training_data": "378 real records (no synthetic data); 81 validation; 82 held-out test",
            "threshold": evaluation.get("threshold") if evaluation else 0.5,
            "test_metrics": evaluation.get("metrics") if evaluation else None,
            "confusion_matrix": evaluation.get("confusion_matrix") if evaluation else None,
            "test_class_counts": evaluation.get("test_class_counts") if evaluation else None,
            "best_epoch": training.get("best_epoch") if training else None,
            "epochs_run": training.get("epochs_run") if training else None,
            "genai_generators": genai or None,
            "registry": {
                "registered_models": len(registry.get("registered_models", [])),
                "production": registry.get("production_model"),
                "quality_gate": next(
                    (m.get("quality_gate_result") for m in reversed(registry.get("registered_models", []) + registry.get("tracked_models", []))),
                    None,
                ),
            } if registry else None,
            "limitations": [
                "Single public dataset (541 patients); no external or clinical validation.",
                "One held-out test set of 82 records; metrics carry wide uncertainty.",
                "Units and label adjudication are not documented in the source data.",
                "Some inputs (follicle counts, cycle pattern) overlap with the diagnostic criteria.",
            ],
            "reports_available": evaluation is not None,
        }

    @staticmethod
    def feature_info(name: str) -> dict[str, Any] | None:
        column = resolve(name)
        if column is None:
            return None
        f = BY_COLUMN[column]
        return {"name": f.label, "alias": f.alias, "unit": f.unit, "description": f.description}

    @staticmethod
    def feature_aliases() -> list[str]:
        return [f.alias for f in FEATURES]
