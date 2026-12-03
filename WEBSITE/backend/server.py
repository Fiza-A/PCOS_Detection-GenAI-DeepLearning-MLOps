"""OvaSense web application: assessment UI, explanations, research results, and LFM3 assistant.

    cd WEBSITE/frontend && npm install && npm run build     # once, builds the React app
    python WEBSITE/backend/server.py                        # http://127.0.0.1:8000

Serves on localhost only by default. Submitted inputs are kept in memory for the
chat session and are never written to disk or logs; MLOps logging records only
the outcome (label, probability, latency), as in the original dashboard.
"""
from __future__ import annotations

import os
import sys
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT / "AGENTIC_AI" / "src", ROOT / "MLOPS" / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse, HTMLResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from agent import AgentSession, BackendError, PCOSAgent  # noqa: E402
from feature_catalog import public_catalog  # noqa: E402
from profiles import get_profile, list_profiles  # noqa: E402
from service import ModelUnavailable, PCOSService  # noqa: E402

FRONTEND_DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"
RESEARCH_SUMMARY = ROOT / "DLNN" / "reports" / "experiments" / "research_summary.json"
MAX_SESSIONS = 200
NOT_BUILT = """<!doctype html><meta charset="utf-8"><title>OvaSense</title>
<body style="font-family:system-ui;max-width:640px;margin:80px auto;padding:0 16px;line-height:1.6">
<h1>Frontend not built yet</h1><p>The API is running. Build the React app once:</p>
<pre style="background:#f3f0fa;padding:12px;border-radius:8px">cd WEBSITE/frontend
npm install
npm run build</pre><p>then reload this page. API docs: <a href="/api/docs">/api/docs</a></p></body>"""

service = PCOSService()
agent = PCOSAgent(service)
app = FastAPI(title="OvaSense", version="1.0.0", docs_url="/api/docs", redoc_url=None)


@app.on_event("startup")
def _warm_up_llm() -> None:
    # Load LFM3 and cache its fixed prompt in the background, so the first chat isn't slow.
    threading.Thread(target=agent.warm_up, name="llm-warm-up", daemon=True).start()

_sessions: "OrderedDict[str, AgentSession]" = OrderedDict()
_sessions_lock = threading.Lock()


def _session(session_id: str | None) -> tuple[str, AgentSession]:
    with _sessions_lock:
        if session_id and session_id in _sessions:
            _sessions.move_to_end(session_id)
            return session_id, _sessions[session_id]
        new_id = uuid.uuid4().hex
        _sessions[new_id] = AgentSession()
        while len(_sessions) > MAX_SESSIONS:
            _sessions.popitem(last=False)
        return new_id, _sessions[new_id]


def _log(status: str, started: float, result: dict[str, Any] | None = None, error: str | None = None) -> None:
    try:
        from prediction_logging import current_model_version, log_prediction

        kwargs: dict[str, Any] = {"model_version": current_model_version(), "status": status,
                                  "inference_duration_ms": (time.perf_counter() - started) * 1000}
        if result:
            kwargs.update(predicted_label=result["predicted_label"], probability=result["probability"])
        else:
            kwargs["error_category"] = error
        log_prediction(**kwargs)
    except Exception as exc:  # monitoring must never change the response
        print(f"MLOps prediction logging unavailable: {type(exc).__name__}")


class PredictRequest(BaseModel):
    features: dict[str, Any] = Field(..., description="Raw column names or aliases -> values; blanks are imputed.")
    session_id: str | None = None


class AppointmentRequest(BaseModel):
    doctor_id: str = Field(..., max_length=64)
    slot: str = Field(..., max_length=32, description="ISO local time from /api/doctors/{id}")
    name: str = Field(..., max_length=80)
    contact: str = Field(..., max_length=80, description="Email or phone")
    mode: str = Field("video", max_length=16)
    reason: str = Field("", max_length=500)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = None


class SessionRequest(BaseModel):
    session_id: str | None = None


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "model": {"available": service.available, "detail": service.unavailable_reason},
        "assistant": agent.health(),
    }


@app.get("/api/catalog")
def catalog() -> dict[str, Any]:
    data = public_catalog()
    try:
        data["schema"] = service.schema()
    except ModelUnavailable as exc:
        data["schema"] = None
        data["schema_error"] = str(exc)
    return data


@app.get("/api/model")
def model_card() -> dict[str, Any]:
    return service.model_card()


@app.post("/api/predict")
def predict(request: PredictRequest) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        result = service.predict(request.features, explain=True)
    except ModelUnavailable as exc:
        raise HTTPException(503, f"Prediction model is not loaded: {exc}") from exc
    except ValueError as exc:
        _log("FAILURE", started, error="input_validation")
        raise HTTPException(400, str(exc)) from exc
    _log("SUCCESS", started, result=result)
    session_id, session = _session(request.session_id)
    session.features = service.complete_record(request.features)
    session.history.clear()  # a new assessment starts a fresh conversation
    return {**result, "session_id": session_id}


@app.post("/api/chat")
def chat(request: ChatRequest) -> dict[str, Any]:
    session_id, session = _session(request.session_id)
    try:
        response = agent.chat(session, request.message.strip())
    except BackendError as exc:
        raise HTTPException(503, f"The LFM3 assistant is offline. {exc}") from exc
    return {**response, "session_id": session_id, "has_assessment": bool(session.features)}


@app.get("/api/profiles")
def profiles() -> list[dict[str, Any]]:
    return list_profiles()


@app.get("/api/profiles/{profile_id}")
def profile(profile_id: str) -> dict[str, Any]:
    data = get_profile(profile_id)
    if data is None:
        raise HTTPException(404, "Unknown profile.")
    return data


@app.post("/api/profiles/{profile_id}/start")
def start_profile(profile_id: str, request: SessionRequest) -> dict[str, Any]:
    """Sign in as a (sample) profile: score its saved assessment and personalise the chat session."""
    data = get_profile(profile_id)
    if data is None:
        raise HTTPException(404, "Unknown profile.")
    result = predict(PredictRequest(features=data["assessment"], session_id=request.session_id))
    _, session = _session(result["session_id"])
    session.profile = data
    return {"profile": data, "result": result}


@app.post("/api/profiles/clear")
def clear_profile(request: SessionRequest) -> dict[str, Any]:
    if request.session_id and request.session_id in _sessions:
        session = _sessions[request.session_id]
        session.profile, session.features = None, {}
        session.history.clear()
    return {"ok": True}


@app.get("/api/doctors")
def doctors() -> list[dict[str, Any]]:
    import clinicians

    return [clinicians.public_profile(c) for c in clinicians.CLINICIANS]


@app.post("/api/appointments")
def book_appointment(request: AppointmentRequest) -> dict[str, Any]:
    import clinicians

    try:
        return clinicians.book(request.doctor_id, request.slot, request.name, request.contact, request.mode, request.reason)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/research")
def research() -> dict[str, Any]:
    """Robustness experiments written by DLNN/src/experiments.py (baselines, CIs, calibration, ablation, TSTR)."""
    import json

    try:
        return {"available": True, **json.loads(RESEARCH_SUMMARY.read_text(encoding="utf-8"))}
    except (OSError, ValueError):
        return {"available": False}


@app.get("/api/{rest:path}", include_in_schema=False)
def api_not_found(rest: str) -> None:
    raise HTTPException(404, f"Unknown API route: /api/{rest}")


@app.get("/{path:path}", include_in_schema=False)
def frontend(path: str) -> Any:
    """Serve the built React app; unknown paths fall back to index.html for client-side routing."""
    if not (FRONTEND_DIST / "index.html").is_file():
        return HTMLResponse(NOT_BUILT)
    candidate = (FRONTEND_DIST / path).resolve()
    if path and candidate.is_file() and FRONTEND_DIST.resolve() in candidate.parents:
        return FileResponse(candidate)
    return FileResponse(FRONTEND_DIST / "index.html")


def main() -> None:
    import uvicorn

    host = os.environ.get("PCOS_HOST", "127.0.0.1")
    port = int(os.environ.get("PCOS_PORT", "8000"))
    print(f"OvaSense web app: http://{host}:{port}   (API docs: /api/docs)")
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
