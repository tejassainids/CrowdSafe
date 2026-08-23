from __future__ import annotations

import json
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

ROOT = Path(__file__).resolve().parents[1]
FALLBACK_RESULTS = ROOT / "data" / "output" / "live_cctv_results.json"

RISK_SCORE = {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
HISTORY_MAX = 120


class LiveStateStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: dict[str, Any] | None = None
        self._crowd_history: deque[int] = deque(maxlen=HISTORY_MAX)
        self._risk_history: deque[int] = deque(maxlen=HISTORY_MAX)
        self._updated_at: float | None = None
        self._frames_received = 0
        self._pipeline_active = False
        self._started_at = time.time()
        self._fallback_loaded = False

    def update(self, live_result: dict[str, Any]) -> None:
        with self._lock:
            self._latest = live_result
            self._frames_received += 1
            self._pipeline_active = True
            self._updated_at = time.time()
            overall = live_result.get("overall", {})
            people = overall.get("total_people")
            if people is not None:
                self._crowd_history.append(int(people))
            risk_score = RISK_SCORE.get(
                str(overall.get("risk", "")).upper(), 0
            )
            self._risk_history.append(risk_score)

    def mark_stopped(self) -> None:
        with self._lock:
            self._pipeline_active = False

    def _load_fallback(self) -> None:
        if self._fallback_loaded or not FALLBACK_RESULTS.is_file():
            return
        try:
            data = json.loads(FALLBACK_RESULTS.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                last = data[-1]
                self._latest = last
                for entry in data[-HISTORY_MAX:]:
                    overall = entry.get("overall", {})
                    people = overall.get("total_people")
                    if people is not None:
                        self._crowd_history.append(int(people))
                    self._risk_history.append(
                        RISK_SCORE.get(str(overall.get("risk", "")).upper(), 0)
                    )
                self._updated_at = None
                self._fallback_loaded = True
        except (json.JSONDecodeError, OSError):
            pass

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            if self._latest is None:
                self._load_fallback()
            latest = dict(self._latest) if self._latest else None
            return {
                "latest": latest,
                "crowd_history": list(self._crowd_history),
                "risk_history": list(self._risk_history),
                "updated_at": self._updated_at,
                "frames_received": self._frames_received,
                "pipeline_active": self._pipeline_active,
                "started_at": self._started_at,
            }


store = LiveStateStore()


def _worst_zone(zones: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    best = None
    for zone_id, zone in zones.items():
        if best is None or zone.get("score", 0) > best[1].get("score", 0):
            best = (zone_id, zone)
    return best


def _aggregate_fusion(raw: dict[str, Any]) -> dict[str, Any]:
    sources = raw.get("source_inputs", {})
    fused = raw.get("fused_sources", {})
    cctv_total = sum(
        float(s.get("cctv", 0.0)) for s in sources.values()
    )
    cellular_total = sum(
        float(s.get("cellular", 0.0)) for s in sources.values()
    )
    wifi_total = sum(
        float(s.get("wifi_ble", 0.0)) for s in sources.values()
    )
    fused_total = sum(
        float(f.get("fused_people", 0.0)) for f in fused.values()
    )
    confidences = [
        float(f.get("confidence", 0.0))
        for f in fused.values()
        if f.get("confidence") is not None
    ]
    return {
        "cctv": round(cctv_total, 2),
        "cellular": round(cellular_total, 2),
        "wifi_ble": round(wifi_total, 2),
        "fused_people": round(fused_total, 2),
        "confidence": (
            round(min(confidences) * 100, 1) if confidences else None
        ),
        "per_zone": fused,
    }


def build_frontend_state() -> dict[str, Any]:
    snap = store.snapshot()
    raw = snap["latest"]

    system: dict[str, Any] = {
        "cctv": True,
        "backend": True,
        "last_update": (
            datetime.fromtimestamp(snap["updated_at"]).strftime("%H:%M:%S")
            if snap["updated_at"]
            else None
        ),
    }

    if raw is None:
        return {
            "mode": "waiting",
            "overall": {"risk": None, "total_people": None, "trend": None},
            "zones": {},
            "fusion": {
                "cctv": None,
                "cellular": None,
                "wifi_ble": None,
                "fused_people": None,
                "confidence": None,
            },
            "prediction": {
                "trend": None,
                "warning_level": None,
                "prediction": None,
                "time_to_critical_minutes": None,
            },
            "alert": {"active": False},
            "interventions": [],
            "analytics": {"crowd_history": [], "risk_history": []},
            "system": system,
            "health": _health_payload(snap),
        }

    zones_raw = raw.get("zones", {})
    zones_out: dict[str, Any] = {}
    for zone_id, zone in zones_raw.items():
        flow = zone.get("flow") or {}
        zones_out[zone_id] = {
            **zone,
            "people_count": zone.get("cctv_people"),
            "flow_per_minute": flow.get("net_flow"),
        }

    worst = _worst_zone(zones_raw)

    prediction = {
        "trend": worst[1].get("trend") if worst else None,
        "warning_level": worst[1].get("warning_level") if worst else None,
        "prediction": worst[1].get("prediction") if worst else None,
        "time_to_critical_minutes": (
            worst[1].get("time_to_critical_minutes") if worst else None
        ),
    }

    overall_trend = worst[1].get("trend") if worst else None

    state = {
        "mode": "live" if snap["pipeline_active"] else "replay",
        "timestamp": raw.get("timestamp"),
        "frame_id": raw.get("frame_id"),
        "overall": {
            "risk": raw.get("overall", {}).get("risk"),
            "total_people": raw.get("overall", {}).get("total_people"),
            "average_speed": raw.get("overall", {}).get("average_speed"),
            "trend": overall_trend,
        },
        "zones": zones_out,
        "cctv": raw.get("cctv"),
        "fusion": _aggregate_fusion(raw),
        "prediction": prediction,
        "alert": raw.get("alert"),
        "interventions": raw.get("interventions", []),
        "source_inputs": raw.get("source_inputs"),
        "analytics": {
            "crowd_history": snap["crowd_history"],
            "risk_history": snap["risk_history"],
        },
        "system": system,
        "health": _health_payload(snap),
    }
    return state


def _health_payload(snap: dict[str, Any]) -> dict[str, Any]:
    updated = snap["updated_at"]
    return {
        "status": "ok",
        "pipeline_active": snap["pipeline_active"],
        "mode": (
            "live"
            if snap["pipeline_active"]
            else ("replay" if snap["latest"] else "waiting")
        ),
        "frames_processed": snap["frames_received"],
        "last_update_epoch": updated,
        "last_update_age_seconds": (
            round(time.time() - updated, 2) if updated else None
        ),
        "uptime_seconds": round(time.time() - snap["started_at"], 2),
    }


app = FastAPI(title="CrowdSafe Live API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/live-state")
def get_live_state() -> JSONResponse:
    return JSONResponse(build_frontend_state())


@app.get("/health")
def get_health() -> JSONResponse:
    return JSONResponse(_health_payload(store.snapshot()))


_server_started = threading.Lock()


def start_api_server(host: str = "127.0.0.1", port: int = 8000) -> bool:
    if not _server_started.acquire(blocking=False):
        return False

    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    return True
