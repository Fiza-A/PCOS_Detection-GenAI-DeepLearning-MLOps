"""User profiles that personalise Aria (demo: one fictional sample user).

A profile holds who the user is, their goals, concerns, lifestyle and how they like to be
spoken to, plus a saved assessment. ``prompt_summary`` turns it into a short block that is
added to the system prompt, so the LLM (and quick mode) can address the user by name and
relate answers to what matters to them. Profiles never change tool behaviour or the model's
numbers; only the conversation is personalised.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

PROFILE_DIR = Path(__file__).resolve().parents[1] / "profiles"


@lru_cache(maxsize=None)
def _load_all() -> dict[str, dict[str, Any]]:
    profiles = {}
    for path in sorted(PROFILE_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        profiles[data["id"]] = data
    return profiles


def list_profiles() -> list[dict[str, Any]]:
    keys = ("id", "name", "preferred_name", "age", "city", "occupation", "sample")
    return [{k: p.get(k) for k in keys} for p in _load_all().values()]


def get_profile(profile_id: str) -> dict[str, Any] | None:
    return _load_all().get(profile_id)


def prompt_summary(profile: dict[str, Any]) -> str:
    """Short, LLM-friendly description of the user and how to personalise replies."""
    name = profile.get("preferred_name") or profile.get("name", "the user")
    life = profile.get("lifestyle", {})
    med = profile.get("medical", {})
    prefs = profile.get("preferences", {})
    obj = (profile.get("pronouns") or "they/them").split("/")[-1]  # "her", "him", "them"
    cycles = [c["length_days"] for c in profile.get("cycle_log", []) if c.get("length_days")]
    lines = [
        f"You are talking with {name} ({profile.get('age')}, {profile.get('occupation')}, {profile.get('city')}). "
        f"Call {obj} {name}.",
        f"About {name}: {profile.get('about', '')}",
        f"{name}'s goals: " + "; ".join(profile.get("goals", [])) + ".",
        f"{name}'s concerns: " + "; ".join(profile.get("concerns", [])) + ".",
        "Lifestyle: " + "; ".join(f"{k} - {v}" for k, v in life.items()) + ".",
    ]
    if cycles:
        lines.append(f"Recent cycle lengths {name} logged: {', '.join(map(str, cycles))} days.")
    if med:
        lines.append("Health background shared: " + "; ".join(f"{k.replace('_', ' ')} - {v}" for k, v in med.items()) + ".")
    if prefs:
        # The doctor preference is left out: a small model kept pushing bookings into unrelated answers.
        shown = {k: v for k, v in prefs.items() if k != "doctor"}
        lines.append(f"How {name} likes replies: " + "; ".join(f"{k.replace('_', ' ')} - {v}" for k, v in shown.items()) + ".")
    lines.append(
        f"Personalise: use {name}'s name now and then, connect answers to {name}'s goals and concerns, and match the preferred "
        "tone and length. When giving lifestyle guidance from search_pcos_guidelines, relate it to the user's current habits. The profile is background, "
        "not a diagnosis: numbers must still come from tools. The profile is NOT a model input: never say a profile "
        "detail (such as logged cycle lengths) changed the probability; name only the factors and points that appear in "
        "tool results. Call the result a screening estimate, never the chance that the user has PCOS."
    )
    return "\n".join(lines)


__all__ = ["list_profiles", "get_profile", "prompt_summary", "PROFILE_DIR"]
