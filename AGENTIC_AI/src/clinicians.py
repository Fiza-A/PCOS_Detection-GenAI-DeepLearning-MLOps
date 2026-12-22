"""Demo clinician directory and appointment booking.

The clinicians are FICTIONAL profiles for this academic demo (the UI says so).
Bookings are stored in a local JSON-lines file that is gitignored; contact
details are never logged or sent anywhere.
"""
from __future__ import annotations

import json
import re
import threading
import uuid
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
BOOKINGS_PATH = ROOT / "WEBSITE" / "backend" / "data" / "appointments.jsonl"
SLOT_MINUTES = 30
DAYS_AHEAD = 10

CLINICIANS: tuple[dict[str, Any], ...] = (
    {
        "id": "ananya-menon", "name": "Dr. Ananya Menon", "title": "MBBS, MS (OBG), DNB",
        "specialty": "Gynaecologist", "focus": "PCOS diagnosis, irregular cycles, adolescent gynaecology",
        "experience_years": 14, "languages": ["English", "Malayalam", "Hindi"], "rating": 4.9, "reviews": 312,
        "modes": ["video", "in-person"], "fee_inr": 800, "color": "from-violet-500 to-fuchsia-500",
        "days": [0, 1, 2, 3, 4], "hours": (10, 16),
        "bio": "Leads a PCOS clinic focused on getting the diagnosis right first: cycle history, androgen testing and ultrasound, with other causes ruled out.",
    },
    {
        "id": "rahul-varma", "name": "Dr. Rahul Varma", "title": "MD, DM (Endocrinology)",
        "specialty": "Endocrinologist", "focus": "Insulin resistance, thyroid and hormonal disorders",
        "experience_years": 18, "languages": ["English", "Hindi", "Tamil"], "rating": 4.8, "reviews": 254,
        "modes": ["video", "in-person"], "fee_inr": 1000, "color": "from-sky-500 to-indigo-500",
        "days": [0, 2, 4], "hours": (11, 18),
        "bio": "Treats the metabolic side of PCOS: blood sugar, weight and cholesterol, alongside thyroid and prolactin conditions that can mimic it.",
    },
    {
        "id": "fathima-rasheed", "name": "Dr. Fathima Rasheed", "title": "MBBS, MS (OBG), Fellowship in Reproductive Medicine",
        "specialty": "Fertility specialist", "focus": "Ovulation problems, trying to conceive with PCOS",
        "experience_years": 11, "languages": ["English", "Malayalam", "Arabic"], "rating": 4.9, "reviews": 198,
        "modes": ["video", "in-person"], "fee_inr": 1200, "color": "from-rose-500 to-pink-500",
        "days": [1, 3, 5], "hours": (9, 14),
        "bio": "Helps people with PCOS who are planning a pregnancy understand ovulation, timing and the stepwise options available.",
    },
    {
        "id": "kavya-iyer", "name": "Dr. Kavya Iyer", "title": "MD (Dermatology)",
        "specialty": "Dermatologist", "focus": "Acne, excess hair growth, hair thinning, skin darkening",
        "experience_years": 9, "languages": ["English", "Tamil", "Kannada"], "rating": 4.7, "reviews": 176,
        "modes": ["video"], "fee_inr": 700, "color": "from-amber-500 to-orange-500",
        "days": [0, 1, 3, 4, 5], "hours": (12, 19),
        "bio": "Focuses on the skin and hair signs of high androgens, which are often the most visible and distressing part of PCOS.",
    },
    {
        "id": "sneha-joseph", "name": "Sneha Joseph", "title": "MSc Clinical Nutrition, Registered Dietitian",
        "specialty": "Dietitian", "focus": "PCOS-friendly nutrition, sustainable weight management",
        "experience_years": 8, "languages": ["English", "Malayalam"], "rating": 4.8, "reviews": 221,
        "modes": ["video"], "fee_inr": 500, "color": "from-emerald-500 to-teal-500",
        "days": [0, 1, 2, 3, 4, 5], "hours": (8, 13),
        "bio": "Builds realistic eating plans around Indian home cooking that support insulin sensitivity without crash diets.",
    },
    {
        "id": "arjun-nair", "name": "Dr. Arjun Nair", "title": "MPhil, PhD (Clinical Psychology)",
        "specialty": "Clinical psychologist", "focus": "Anxiety, low mood and body image with chronic conditions",
        "experience_years": 12, "languages": ["English", "Malayalam", "Hindi"], "rating": 4.9, "reviews": 143,
        "modes": ["video"], "fee_inr": 900, "color": "from-cyan-500 to-blue-500",
        "days": [1, 2, 4], "hours": (14, 20),
        "bio": "Supports the emotional side of living with PCOS, which affects mood and confidence far more often than people expect.",
    },
)
BY_ID = {c["id"]: c for c in CLINICIANS}
_lock = threading.Lock()


def _booked() -> set[tuple[str, str]]:
    if not BOOKINGS_PATH.is_file():
        return set()
    taken = set()
    for line in BOOKINGS_PATH.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(line)
            taken.add((item["doctor_id"], item["slot"]))
        except (ValueError, KeyError):
            continue
    return taken


def slots_for(doctor: dict[str, Any], now: datetime | None = None) -> list[dict[str, Any]]:
    """Free 30-minute slots over the next DAYS_AHEAD days (local server time)."""
    now = now or datetime.now()
    taken = _booked()
    days = []
    for offset in range(DAYS_AHEAD + 1):
        day: date = (now + timedelta(days=offset)).date()
        if day.weekday() not in doctor["days"]:
            continue
        start_h, end_h = doctor["hours"]
        times = []
        t = datetime.combine(day, time(start_h))
        while t < datetime.combine(day, time(end_h)):
            # Skip past times and keep a deterministic lunch break 13:00-13:30.
            if t > now + timedelta(minutes=30) and not (t.hour == 13 and t.minute == 0) and (doctor["id"], t.isoformat(timespec="minutes")) not in taken:
                times.append(t.isoformat(timespec="minutes"))
            t += timedelta(minutes=SLOT_MINUTES)
        if times:
            days.append({"date": day.isoformat(), "slots": times})
    return days


def public_profile(doctor: dict[str, Any], with_slots: bool = True) -> dict[str, Any]:
    profile = {k: v for k, v in doctor.items() if k not in ("days", "hours")}
    slots = slots_for(doctor)
    first = slots[0]["slots"][0] if slots else None
    profile["next_available"] = datetime.fromisoformat(first).strftime("%a %d %b, %I:%M %p") if first else "fully booked"
    if with_slots:
        profile["availability"] = slots
    return profile


SPECIALTY_SYNONYMS = {
    "gynaecologist": ("gyn", "gynae", "gyne", "obgyn", "ob-gyn", "women's doctor", "lady doctor"),
    "endocrinologist": ("endocrin", "hormone", "thyroid", "diabetes", "insulin"),
    "fertility": ("ivf", "conceive", "pregnan", "infertil"),
    "dermatologist": ("derma", "skin", "acne", "hair"),
    "dietitian": ("dietician", "nutrition", "diet", "food", "weight"),
    "psychologist": ("psych", "therap", "counsel", "mental", "mood", "stress", "anxiety"),
}


def canonical_specialty(text: str | None) -> str | None:
    """Map free text ("gynecologist", "nutritionist", "someone for my skin") to a directory specialty."""
    if not text:
        return None
    t = text.lower()
    for canonical, hints in SPECIALTY_SYNONYMS.items():
        if canonical[:5] in t or any(h in t for h in hints):
            return canonical
    return None


def directory(specialty: str | None = None) -> list[dict[str, Any]]:
    items = [public_profile(c, with_slots=False) for c in CLINICIANS]
    if specialty:
        wanted = canonical_specialty(specialty) or specialty.lower()
        items = [d for d in items if wanted in d["specialty"].lower() or wanted in d["focus"].lower()] or items
    return items


_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_PHONE = re.compile(r"^[+\d][\d\s-]{6,18}$")


def book(doctor_id: str, slot: str, name: str, contact: str, mode: str, reason: str = "") -> dict[str, Any]:
    doctor = BY_ID.get(doctor_id)
    if doctor is None:
        raise ValueError("Unknown clinician.")
    name, contact, reason = name.strip(), contact.strip(), reason.strip()[:500]
    if not 2 <= len(name) <= 80:
        raise ValueError("Please enter your name.")
    if not (_EMAIL.match(contact) or _PHONE.match(contact)):
        raise ValueError("Please enter a valid email address or phone number.")
    if mode not in doctor["modes"]:
        raise ValueError(f"{doctor['name']} offers: {', '.join(doctor['modes'])}.")
    with _lock:
        free = {s for d in slots_for(doctor) for s in d["slots"]}
        if slot not in free:
            raise ValueError("That time is no longer available. Please pick another slot.")
        booking = {
            "id": "PCOS-" + uuid.uuid4().hex[:6].upper(),
            "doctor_id": doctor_id, "slot": slot, "mode": mode,
            "name": name, "contact": contact, "reason": reason,
            "created": datetime.now().isoformat(timespec="seconds"),
        }
        BOOKINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with BOOKINGS_PATH.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(booking) + "\n")
    start = datetime.fromisoformat(slot)
    return {
        "id": booking["id"],
        "doctor": {"id": doctor_id, "name": doctor["name"], "specialty": doctor["specialty"]},
        "slot": slot,
        "end": (start + timedelta(minutes=SLOT_MINUTES)).isoformat(timespec="minutes"),
        "mode": mode,
        "when": start.strftime("%A %d %B %Y, %I:%M %p"),
        "name": name,
    }
