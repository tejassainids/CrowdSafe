from __future__ import annotations

import time
from typing import Any


SEVERITY = {
    "LOW": 0,
    "MEDIUM": 1,
    "HIGH": 2,
    "VERY HIGH": 3,
    "CRITICAL": 4,
}


class AlertStateManager:
    """
    Maintains a readable alert state while CCTV processing continues.

    Alerts are latched for a short period rather than appearing/disappearing
    every frame.
    """

    def __init__(
        self,
        display_seconds: float = 5.0,
    ) -> None:

        self.display_seconds = display_seconds

        self.active = False
        self.level = "LOW"
        self.zone: str | None = None
        self.message = ""

        self.created_at = 0.0
        self.expires_at = 0.0

        self.interventions: list[
            dict[str, Any]
        ] = []

    def clear(self) -> None:
        self.active = False
        self.level = "LOW"
        self.zone = None
        self.message = ""

        self.created_at = 0.0
        self.expires_at = 0.0

        self.interventions = []

    def update(
        self,
        zone_id: str,
        risk_level: str,
        warning_level: str,
        interventions: list[dict[str, Any]],
        *,
        now: float | None = None,
    ) -> None:

        if now is None:
            now = time.time()

        risk = str(
            risk_level
        ).upper()

        warning = str(
            warning_level
        ).upper()

        risk_score = SEVERITY.get(
            risk,
            0,
        )

        warning_score = SEVERITY.get(
            warning,
            0,
        )

        current_level = (
            risk
            if risk_score >= warning_score
            else warning
        )

        # Only HIGH or above creates a visible alert.
        if SEVERITY.get(
            current_level,
            0,
        ) < SEVERITY["HIGH"]:

            self._expire_if_needed(
                now
            )

            return

        current_score = SEVERITY.get(
            current_level,
            0,
        )

        existing_score = SEVERITY.get(
            self.level,
            0,
        )

        should_replace = (
            not self.active
            or self.zone != zone_id
            or current_score > existing_score
        )

        if should_replace:

            self.active = True

            self.level = current_level

            self.zone = zone_id

            self.message = (
                "Unusual crowd condition detected"
            )

            self.created_at = now

            self.expires_at = (
                now
                + self.display_seconds
            )

            self.interventions = list(
                interventions
            )

            return

        # Same active alert:
        # keep it visible and readable.
        self.expires_at = max(
            self.expires_at,
            now + self.display_seconds,
        )

        self.interventions = list(
            interventions
        )

    def _expire_if_needed(
        self,
        now: float,
    ) -> None:

        if (
            self.active
            and now >= self.expires_at
        ):
            self.clear()

    def get(
        self,
        *,
        now: float | None = None,
    ) -> dict[str, Any]:

        if now is None:
            now = time.time()

        self._expire_if_needed(
            now
        )

        remaining = 0.0

        if self.active:
            remaining = max(
                0.0,
                self.expires_at - now,
            )

        return {
            "active": self.active,

            "level": (
                self.level
                if self.active
                else "LOW"
            ),

            "zone": self.zone,

            "message": self.message,

            "remaining_seconds": round(
                remaining,
                2,
            ),

            "duration_seconds": (
                self.display_seconds
            ),

            "interventions":
                self.interventions,
        }