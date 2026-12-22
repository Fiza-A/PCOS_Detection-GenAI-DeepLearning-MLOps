"""Tools the LFM3 agent can call. Every number the agent states must come from here.

Design choices for a ~2B model:
* tiny argument lists (0-1 args each) with friendly aliases ("bmi", "amh"),
* the user's submitted assessment lives in the session, so the model never
  re-types 41 inputs - it only passes ``changes`` for what-if questions,
* compact JSON results so the context stays short.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from feature_catalog import BY_COLUMN, resolve
from knowledge import search
from service import ModelUnavailable, PCOSService

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "assess_pcos_risk",
            "description": (
                "Run the project's trained PCOS neural network on the user's current assessment and return "
                "the predicted probability. Pass 'changes' only for what-if questions, e.g. {\"bmi\": 23}."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "changes": {
                        "type": "object",
                        "description": (
                            "Optional inputs to override, keyed by short name: bmi, weight, waist, amh, lh, fsh, "
                            "cycle_pattern (regular/irregular), follicles_left, follicles_right, hair_growth, "
                            "weight_gain, skin_darkening, pimples, exercise, fast_food (yes/no)."
                        ),
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "explain_assessment",
            "description": "Explain which of the user's inputs pushed the model's PCOS probability up or down.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_model_performance",
            "description": "Get the prediction model's test-set accuracy, recall, ROC-AUC and known limitations.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_pcos_guidelines",
            "description": "Look up general PCOS health information: diagnosis criteria, symptoms, long-term risks, management, when to see a doctor.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "What to look up."}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "describe_measurement",
            "description": "Explain what one input measurement means, e.g. AMH, LH, FSH/LH ratio, follicle count, waist-to-hip ratio.",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string", "description": "Measurement name, e.g. amh."}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_doctors",
            "description": "List clinicians the user can book a consultation with, and their next free slot. Use when the user wants to see a doctor or book an appointment.",
            "parameters": {
                "type": "object",
                "properties": {"specialty": {"type": "string", "description": "Optional, e.g. gynaecologist, endocrinologist, dietitian, dermatologist, fertility, psychologist."}},
                "required": [],
            },
        },
    },
]

TOOL_NAMES = {schema["function"]["name"] for schema in TOOL_SCHEMAS}


@dataclass
class AgentSession:
    """Per-conversation state. ``features`` maps raw column -> submitted value."""

    features: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    profile: dict[str, Any] | None = None  # optional user profile that personalises replies (profiles.py)
    pending: dict[str, Any] | None = None  # the action Aria just offered, run if the user says "yes"


def _pct(probability: float) -> str:
    return f"{probability * 100:.1f}%"


def _factor_lines(factors: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    lines = []
    for f in factors[:limit]:
        value = "not provided (typical value assumed)" if f["imputed"] else f"{f['value']} {f['unit']}".strip()
        lines.append({
            "input": f["label"],
            "value": value,
            "effect": "raises" if f["contribution"] > 0 else "lowers",
            "change_in_probability": f"{f['contribution'] * 100:+.1f} points",
        })
    return lines


class ToolExecutor:
    def __init__(self, service: PCOSService) -> None:
        self.service = service
        self._handlers: dict[str, Callable[..., dict[str, Any]]] = {
            "assess_pcos_risk": self._assess,
            "explain_assessment": self._explain,
            "get_model_performance": self._performance,
            "search_pcos_guidelines": self._guidelines,
            "describe_measurement": self._describe,
            "find_doctors": self._doctors,
        }

    def run(self, name: str, arguments: dict[str, Any] | None, session: AgentSession) -> dict[str, Any]:
        """Execute a tool; errors come back as data so the model can recover."""
        if name not in self._handlers:
            return {"error": f"Unknown tool '{name}'. Available: {sorted(TOOL_NAMES)}"}
        try:
            return self._handlers[name](session=session, **(arguments or {}))
        except ModelUnavailable as exc:
            return {"error": "The prediction model is not loaded on this server.", "detail": str(exc)}
        except TypeError as exc:
            return {"error": f"Invalid arguments for {name}: {exc}"}
        except ValueError as exc:
            return {"error": str(exc)}

    # ----------------------------------------------------------------- tools
    def _assess(self, session: AgentSession, changes: dict[str, Any] | None = None) -> dict[str, Any]:
        if not session.features and not changes:
            return {"error": "No assessment has been submitted yet. Ask the user to complete the assessment form first."}
        base = self.service.predict(session.features, explain=True)
        out: dict[str, Any] = {
            "probability": _pct(base["probability"]),
            "model_label": "PCOS likely" if base["predicted_label"] == 1 else "PCOS unlikely",
            "threshold": _pct(base["threshold"]),
            "inputs_provided": base["inputs_provided"],
            "top_factors": _factor_lines(base["explanation"]["top_factors"], 3),
        }
        if changes:
            if not isinstance(changes, dict):
                raise ValueError("'changes' must be an object such as {\"bmi\": 23}.")
            resolved = {}
            for key, value in changes.items():
                column = resolve(key)
                if column is None:
                    raise ValueError(f"Unknown input '{key}'. Use short names like bmi, amh, lh, cycle_pattern.")
                resolved[column] = value
            what_if = self.service.predict({**session.features, **resolved}, explain=False)
            out["what_if"] = {
                "changed": {BY_COLUMN[c].label: v for c, v in resolved.items()},
                "probability": _pct(what_if["probability"]),
                "model_label": "PCOS likely" if what_if["predicted_label"] == 1 else "PCOS unlikely",
                "difference": f"{(what_if['probability'] - base['probability']) * 100:+.1f} points",
            }
        return out

    def _explain(self, session: AgentSession) -> dict[str, Any]:
        if not session.features:
            return {"error": "No assessment has been submitted yet."}
        result = self.service.predict(session.features, explain=True)
        exp = result["explanation"]
        return {
            "probability": _pct(result["probability"]),
            "typical_profile_probability": _pct(exp["baseline_probability"]),
            "factors": _factor_lines(exp["top_factors"], 6),
            "method": "Integrated gradients relative to a typical training-set profile.",
        }

    def _performance(self, session: AgentSession) -> dict[str, Any]:
        card = self.service.model_card()
        metrics = card["test_metrics"]
        return {
            "test_records": 82,
            "metrics": {k: round(v, 3) for k, v in metrics.items()} if metrics else "evaluation report not available on this server",
            "limitations": card["limitations"],
        }

    def _guidelines(self, session: AgentSession, query: str) -> dict[str, Any]:
        hits = search(query)
        return {"results": hits} if hits else {"results": [], "note": "No matching entry; answer only if confident, and suggest a clinician."}

    def _describe(self, session: AgentSession, name: str) -> dict[str, Any]:
        info = self.service.feature_info(name)
        if info is None:
            return {"error": f"Unknown measurement '{name}'.", "known": self.service.feature_aliases()}
        value = session.features.get(resolve(name) or "")
        if value not in (None, ""):
            info["users_value"] = value
        return info


    def _doctors(self, session: AgentSession, specialty: str | None = None) -> dict[str, Any]:
        from clinicians import directory

        return {"doctors": [
            {"name": d["name"], "specialty": d["specialty"], "experience_years": d["experience_years"],
             "focus": d["focus"], "next_available": d["next_available"]}
            for d in directory(specialty)
        ], "note": "Fictional demo clinicians. The user books with the Book consultation button."}


def to_json(result: dict[str, Any]) -> str:
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))
