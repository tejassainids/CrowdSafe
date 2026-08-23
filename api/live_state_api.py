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

RISK_SCORE = {
    "LOW": 1,
    "MEDIUM": 2,
    "HIGH": 3,
    "CRITICAL": 4,
}

HISTORY_MAX = 120

# Public-demo replay speed.
# Every 0.75 seconds, the API advances to the next recorded frame.
REPLAY_INTERVAL_SECONDS = 0.75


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

        # Replay state for public deployment.
        self._fallback_loaded = False
        self._replay_data: list[dict[str, Any]] = []
        self._last_replay_index: int | None = None

    # ------------------------------------------------------------------
    # REAL LIVE PIPELINE SUPPORT
    # ------------------------------------------------------------------

    def update(self, live_result: dict[str, Any]) -> None:
        """
        Called by the real CCTV pipeline.

        When the real pipeline sends data, that data becomes the
        source of truth and replay is automatically bypassed.
        """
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
                str(overall.get("risk", "")).upper(),
                0,
            )

            self._risk_history.append(risk_score)

    def mark_stopped(self) -> None:
        """
        Marks the real CCTV pipeline as stopped.
        """
        with self._lock:
            self._pipeline_active = False

    # ------------------------------------------------------------------
    # REPLAY SUPPORT
    # ------------------------------------------------------------------

    def _load_fallback(self) -> None:
        """
        Load all recorded CCTV-analysis frames once.

        We intentionally keep the complete list because the public
        demo replays these frames over time.
        """
        if self._fallback_loaded:
            return

        if not FALLBACK_RESULTS.is_file():
            return

        try:
            data = json.loads(
                FALLBACK_RESULTS.read_text(
                    encoding="utf-8"
                )
            )
        except (json.JSONDecodeError, OSError):
            return

        if not isinstance(data, list):
            return

        valid_frames = [
            item
            for item in data
            if isinstance(item, dict)
        ]

        if not valid_frames:
            return

        self._replay_data = valid_frames
        self._fallback_loaded = True
        self._last_replay_index = None

    def _update_history_locked(
        self,
        current_index: int,
    ) -> None:
        """
        Build the analytics history around the current replay position.

        Caller must hold self._lock.
        """
        self._crowd_history.clear()
        self._risk_history.clear()

        if not self._replay_data:
            return

        history_count = min(
            HISTORY_MAX,
            len(self._replay_data),
        )

        start_index = current_index - history_count + 1

        for offset in range(history_count):
            index = (
                start_index + offset
            ) % len(self._replay_data)

            frame = self._replay_data[index]

            overall = frame.get(
                "overall",
                {},
            )

            people = overall.get(
                "total_people"
            )

            if people is not None:
                self._crowd_history.append(
                    int(people)
                )

            risk_score = RISK_SCORE.get(
                str(
                    overall.get(
                        "risk",
                        "",
                    )
                ).upper(),
                0,
            )

            self._risk_history.append(
                risk_score
            )

    def _advance_replay_locked(self) -> None:
        """
        Select the replay frame based on elapsed server time.

        This is deliberately time-based rather than thread-based so it
        behaves reliably on hosted services such as Render.
        """
        if self._pipeline_active:
            return

        if not self._replay_data:
            return

        elapsed = max(
            0.0,
            time.time() - self._started_at,
        )

        current_index = (
            int(
                elapsed
                / REPLAY_INTERVAL_SECONDS
            )
            % len(self._replay_data)
        )

        # Don't rebuild state if the replay frame hasn't changed.
        if current_index == self._last_replay_index:
            return

        self._last_replay_index = current_index

        frame = self._replay_data[
            current_index
        ]

        self._latest = frame
        self._updated_at = time.time()
        self._frames_received += 1

        self._update_history_locked(
            current_index
        )

    # ------------------------------------------------------------------
    # SNAPSHOT
    # ------------------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        """
        Return the current live/replay state.

        If a real CCTV pipeline isn't connected, the API automatically
        replays the stored CCTV results.
        """
        with self._lock:
            if not self._fallback_loaded:
                self._load_fallback()

            self._advance_replay_locked()

            latest = (
                dict(self._latest)
                if self._latest
                else None
            )

            return {
                "latest": latest,
                "crowd_history": list(
                    self._crowd_history
                ),
                "risk_history": list(
                    self._risk_history
                ),
                "updated_at": self._updated_at,
                "frames_received": self._frames_received,
                "pipeline_active": self._pipeline_active,
                "started_at": self._started_at,
            }


store = LiveStateStore()


# ----------------------------------------------------------------------
# DATA PROCESSING
# ----------------------------------------------------------------------


def _worst_zone(
    zones: dict[str, Any],
) -> tuple[str, dict[str, Any]] | None:
    best: tuple[
        str,
        dict[str, Any],
    ] | None = None

    for zone_id, zone in zones.items():
        if best is None:
            best = (
                zone_id,
                zone,
            )
            continue

        current_score = zone.get(
            "score",
            0,
        )

        best_score = best[1].get(
            "score",
            0,
        )

        if current_score > best_score:
            best = (
                zone_id,
                zone,
            )

    return best


def _aggregate_fusion(
    raw: dict[str, Any],
) -> dict[str, Any]:
    sources = raw.get(
        "source_inputs",
        {},
    )

    fused = raw.get(
        "fused_sources",
        {},
    )

    cctv_total = sum(
        float(
            source.get(
                "cctv",
                0.0,
            )
        )
        for source in sources.values()
    )

    cellular_total = sum(
        float(
            source.get(
                "cellular",
                0.0,
            )
        )
        for source in sources.values()
    )

    wifi_total = sum(
        float(
            source.get(
                "wifi_ble",
                0.0,
            )
        )
        for source in sources.values()
    )

    fused_total = sum(
        float(
            item.get(
                "fused_people",
                0.0,
            )
        )
        for item in fused.values()
    )

    confidences = [
        float(
            item.get(
                "confidence",
                0.0,
            )
        )
        for item in fused.values()
        if item.get("confidence") is not None
    ]

    # Calculate source agreement.
    # If the independent estimates differ, confidence decreases.
    agreement_scores = []

    for source in sources.values():

        values = [
            float(source.get("cctv", 0.0)),
            float(source.get("cellular", 0.0)),
            float(source.get("wifi_ble", 0.0)),
        ]

        mean_value = sum(values) / len(values)

        if mean_value <= 0:
            continue

        spread = (
            max(values) - min(values)
        ) / mean_value

        agreement = max(
            0.0,
            min(
                1.0,
                1.0 - spread
            ),
        )

        agreement_scores.append(
            agreement
        )

    if confidences:
        base_confidence = min(
            confidences
        )
    else:
        base_confidence = 0.0

    if agreement_scores:
        source_agreement = sum(
            agreement_scores
        ) / len(
            agreement_scores
        )
    else:
        source_agreement = 0.0

    # Combine model confidence with agreement
    # between independent sensing sources.
    final_confidence = (
        base_confidence *
        source_agreement *
        100
    )

    return {
        "cctv": round(
            cctv_total,
            2,
        ),
        "cellular": round(
            cellular_total,
            2,
        ),
        "wifi_ble": round(
            wifi_total,
            2,
        ),
        "fused_people": round(
            fused_total,
            2,
        ),
        "confidence": (
            round(
                final_confidence,
                1,
            )
            if confidences
            else None
        ),
        "per_zone": fused,
    }

# ----------------------------------------------------------------------
# FRONTEND STATE
# ----------------------------------------------------------------------


def build_frontend_state() -> dict[str, Any]:
    snap = store.snapshot()
    raw = snap["latest"]

    system: dict[str, Any] = {
        "cctv": True,
        "backend": True,
        "last_update": (
            datetime.fromtimestamp(
                snap["updated_at"]
            ).strftime("%H:%M:%S")
            if snap["updated_at"]
            else None
        ),
    }

    if raw is None:
        return {
            "mode": "waiting",
            "overall": {
                "risk": None,
                "total_people": None,
                "trend": None,
            },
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
            "alert": {
                "active": False,
            },
            "interventions": [],
            "analytics": {
                "crowd_history": [],
                "risk_history": [],
            },
            "system": system,
            "health": _health_payload(snap),
        }

    zones_raw = raw.get(
        "zones",
        {},
    )

    zones_out: dict[str, Any] = {}

    for zone_id, zone in zones_raw.items():
        flow = zone.get(
            "flow"
        ) or {}

        zones_out[zone_id] = {
            **zone,
            "people_count": zone.get(
                "cctv_people"
            ),
            "flow_per_minute": flow.get(
                "net_flow"
            ),
        }

    worst = _worst_zone(
        zones_raw
    )

    prediction = {
        "trend": (
            worst[1].get("trend")
            if worst
            else None
        ),
        "warning_level": (
            worst[1].get(
                "warning_level"
            )
            if worst
            else None
        ),
        "prediction": (
            worst[1].get(
                "prediction"
            )
            if worst
            else None
        ),
        "time_to_critical_minutes": (
            worst[1].get(
                "time_to_critical_minutes"
            )
            if worst
            else None
        ),
    }

    overall_trend = (
        worst[1].get("trend")
        if worst
        else None
    )

    return {
        "mode": (
            "live"
            if snap["pipeline_active"]
            else "replay"
        ),
        "timestamp": raw.get(
            "timestamp"
        ),
        "frame_id": raw.get(
            "frame_id"
        ),
        "overall": {
            "risk": raw.get(
                "overall",
                {},
            ).get(
                "risk"
            ),
            "total_people": raw.get(
                "overall",
                {},
            ).get(
                "total_people"
            ),
            "average_speed": raw.get(
                "overall",
                {},
            ).get(
                "average_speed"
            ),
            "trend": overall_trend,
        },
        "zones": zones_out,
        "cctv": raw.get(
            "cctv"
        ),
        "fusion": _aggregate_fusion(
            raw
        ),
        "prediction": prediction,
        "alert": raw.get(
            "alert"
        ),
        "interventions": raw.get(
            "interventions",
            [],
        ),
        "source_inputs": raw.get(
            "source_inputs"
        ),
        "analytics": {
            "crowd_history": snap[
                "crowd_history"
            ],
            "risk_history": snap[
                "risk_history"
            ],
        },
        "system": system,
        "health": _health_payload(
            snap
        ),
    }


# ----------------------------------------------------------------------
# HEALTH
# ----------------------------------------------------------------------


def _health_payload(
    snap: dict[str, Any],
) -> dict[str, Any]:
    updated = snap[
        "updated_at"
    ]

    return {
        "status": "ok",
        "pipeline_active": snap[
            "pipeline_active"
        ],
        "mode": (
            "live"
            if snap["pipeline_active"]
            else (
                "replay"
                if snap["latest"]
                else "waiting"
            )
        ),
        "frames_processed": snap[
            "frames_received"
        ],
        "last_update_epoch": updated,
        "last_update_age_seconds": (
            round(
                time.time() - updated,
                2,
            )
            if updated
            else None
        ),
        "uptime_seconds": round(
            time.time()
            - snap["started_at"],
            2,
        ),
    }


# ----------------------------------------------------------------------
# FASTAPI APP
# ----------------------------------------------------------------------


app = FastAPI(
    title="CrowdSafe Live API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get(
    "/api/live-state"
)
def get_live_state() -> JSONResponse:
    return JSONResponse(
        build_frontend_state()
    )


@app.get(
    "/health"
)
def get_health() -> JSONResponse:
    return JSONResponse(
        _health_payload(
            store.snapshot()
        )
    )


# ----------------------------------------------------------------------
# OPTIONAL LOCAL SERVER SUPPORT
# ----------------------------------------------------------------------


_server_started = threading.Lock()


def start_api_server(
    host: str = "127.0.0.1",
    port: int = 8000,
) -> bool:
    if not _server_started.acquire(
        blocking=False
    ):
        return False

    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="warning",
        access_log=False,
    )

    server = uvicorn.Server(
        config
    )

    thread = threading.Thread(
        target=server.run,
        daemon=True,
    )

    thread.start()

    return True


# ----------------------------------------------------------------------
# DIRECT EXECUTION
# ----------------------------------------------------------------------


if __name__ == "__main__":
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000,
    )