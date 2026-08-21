"""Per-zone bottleneck analysis for CrowdSafe CV.

Operates on existing zone analytics (density, speed, direction) to produce
a bottleneck indicator signal per zone.  This is a **CV-level indicator
only** — not a risk score.

Multi-camera: each ``BottleneckAnalyzer`` instance maintains independent
density history per zone.  Create one per ``CrowdSafePipeline`` for
camera-level isolation.

Algorithm
---------
Four weighted indicators are evaluated each frame:

  * **HIGH_DENSITY** (weight 0.35) — zone occupancy status is HIGH.
  * **DENSITY_INCREASING** (weight 0.25) — recent average density exceeds
    the earlier average by a configurable margin.
  * **LOW_SPEED** (weight 0.25) — average movement speed in the zone is
    below a configurable px/frame threshold.
  * **DIRECTIONAL_CONCENTRATION** (weight 0.15) — the dominant direction
    accounts for more than a configurable fraction of zone members,
    suggesting accumulating flow.

``bottleneck_score`` = sum of triggered indicator weights, clamped to [0, 1].
``bottleneck`` = ``bottleneck_score >= bottleneck_threshold``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from cv.config import CVConfig


# Indicator weights (sum to 1.0)
_W_HIGH_DENSITY = 0.35
_W_DENSITY_INCREASING = 0.25
_W_LOW_SPEED = 0.25
_W_DIRECTIONAL_CONCENTRATION = 0.15


@dataclass
class BottleneckSnapshot:
    """Bottleneck result for a single zone in one frame."""

    zone_id: str
    name: str
    bottleneck: bool
    bottleneck_score: float
    bottleneck_reasons: list[str] = field(default_factory=list)
    people_count: int = 0
    occupancy: str = "LOW"
    average_speed_px_per_frame: float = 0.0
    dominant_direction: str = "STATIONARY"
    capacity: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_id": self.zone_id,
            "name": self.name,
            "bottleneck": bool(self.bottleneck),
            "bottleneck_score": round(float(self.bottleneck_score), 3),
            "bottleneck_reasons": list(self.bottleneck_reasons),
            "people_count": int(self.people_count),
            "occupancy": str(self.occupancy).upper(),
            "average_speed_px_per_frame": round(float(self.average_speed_px_per_frame), 3),
            "dominant_direction": str(self.dominant_direction),
            "capacity": self.capacity,
        }


class BottleneckAnalyzer:
    """Evaluate bottleneck conditions per zone each frame.

    Parameters are read from ``CVConfig`` when provided; individual
    thresholds can be overridden for tuning.
    """

    def __init__(
        self,
        config: CVConfig | None = None,
        *,
        enabled: bool | None = None,
        high_density_weight: float = _W_HIGH_DENSITY,
        density_increasing_weight: float = _W_DENSITY_INCREASING,
        low_speed_weight: float = _W_LOW_SPEED,
        directional_weight: float = _W_DIRECTIONAL_CONCENTRATION,
    ) -> None:
        self.config = config or CVConfig()

        self.enabled = enabled if enabled is not None else getattr(
            self.config, "bottleneck_enabled", True
        )
        self.bottleneck_threshold = float(getattr(
            self.config, "bottleneck_threshold", 0.50
        ))
        self.low_speed_threshold = float(getattr(
            self.config, "bottleneck_low_speed_threshold", 1.0
        ))
        self.density_increase_threshold = float(getattr(
            self.config, "bottleneck_density_increase_threshold", 0.10
        ))
        self.directional_fraction_threshold = float(getattr(
            self.config, "bottleneck_directional_fraction_threshold", 0.60
        ))
        self.density_history_window = int(getattr(
            self.config, "bottleneck_density_history_window", 10
        ))

        self.w_high_density = high_density_weight
        self.w_density_increasing = density_increasing_weight
        self.w_low_speed = low_speed_weight
        self.w_directional = directional_weight

        self._density_history: dict[str, deque[float]] = {}
        self._history_maxlen = max(3, self.density_history_window)

    def reset(self) -> None:
        self._density_history.clear()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze_zones(
        self,
        zone_snapshots: list[Any],
    ) -> list[BottleneckSnapshot]:
        """Evaluate bottleneck per zone from ZoneSnapshot objects.

        Returns a ``BottleneckSnapshot`` for every input zone, in order.
        """
        if not self.enabled:
            return [self._disabled_snapshot(z) for z in zone_snapshots]

        results: list[BottleneckSnapshot] = []
        for zs in zone_snapshots:
            results.append(self._evaluate_zone(zs))
        return results

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _get_density_history(self, zone_id: str) -> deque[float]:
        if zone_id not in self._density_history:
            self._density_history[zone_id] = deque(maxlen=self._history_maxlen)
        return self._density_history[zone_id]

    def _evaluate_zone(self, zs: Any) -> BottleneckSnapshot:
        zone_id = str(getattr(zs, "zone_id", "unknown"))
        name = str(getattr(zs, "name", zone_id))
        people_count = int(getattr(zs, "people_count", 0))
        occupancy = str(getattr(zs, "occupancy", "LOW")).upper()
        avg_speed = float(getattr(zs, "average_speed_px_per_frame", 0.0))
        dominant_dir = str(getattr(zs, "dominant_direction", "STATIONARY"))
        capacity = getattr(zs, "capacity", None)

        # Track density history
        density = float(getattr(zs, "relative_density", 0.0))
        history = self._get_density_history(zone_id)
        history.append(density)

        # Evaluate indicators
        reasons: list[str] = []
        score = 0.0

        if self._check_high_density(occupancy):
            reasons.append("HIGH_DENSITY")
            score += self.w_high_density

        if self._check_density_increasing(history):
            reasons.append("DENSITY_INCREASING")
            score += self.w_density_increasing

        if self._check_low_speed(avg_speed, people_count):
            reasons.append("LOW_SPEED")
            score += self.w_low_speed

        if self._check_directional_concentration(
            zs, people_count, dominant_dir
        ):
            reasons.append("DIRECTIONAL_CONCENTRATION")
            score += self.w_directional

        score = max(0.0, min(1.0, score))
        bottleneck = score >= self.bottleneck_threshold

        return BottleneckSnapshot(
            zone_id=zone_id,
            name=name,
            bottleneck=bottleneck,
            bottleneck_score=score,
            bottleneck_reasons=reasons,
            people_count=people_count,
            occupancy=occupancy,
            average_speed_px_per_frame=avg_speed,
            dominant_direction=dominant_dir,
            capacity=capacity,
        )

    def _check_high_density(self, occupancy: str) -> bool:
        return occupancy == "HIGH"

    def _check_density_increasing(self, history: deque[float]) -> bool:
        if len(history) < 3:
            return False
        mid = len(history) // 2
        older = list(history)[:mid]
        newer = list(history)[mid:]
        if not older or not newer:
            return False
        older_avg = sum(older) / len(older)
        newer_avg = sum(newer) / len(newer)
        return (newer_avg - older_avg) >= self.density_increase_threshold

    def _check_low_speed(
        self, avg_speed: float, people_count: int
    ) -> bool:
        if people_count == 0:
            return False
        return avg_speed < self.low_speed_threshold

    def _check_directional_concentration(
        self,
        zs: Any,
        people_count: int,
        dominant_dir: str,
    ) -> bool:
        if people_count == 0 or dominant_dir == "STATIONARY":
            return False
        stationary_pct = float(getattr(zs, "stationary_percentage", 0.0))
        moving_fraction = 1.0 - (stationary_pct / 100.0)
        return (
            moving_fraction >= self.directional_fraction_threshold
            and dominant_dir != "STATIONARY"
        )

    def _disabled_snapshot(self, zs: Any) -> BottleneckSnapshot:
        return BottleneckSnapshot(
            zone_id=str(getattr(zs, "zone_id", "unknown")),
            name=str(getattr(zs, "name", "")),
            bottleneck=False,
            bottleneck_score=0.0,
            bottleneck_reasons=[],
            people_count=int(getattr(zs, "people_count", 0)),
            occupancy=str(getattr(zs, "occupancy", "LOW")).upper(),
            average_speed_px_per_frame=float(
                getattr(zs, "average_speed_px_per_frame", 0.0)
            ),
            dominant_direction=str(
                getattr(zs, "dominant_direction", "STATIONARY")
            ),
            capacity=getattr(zs, "capacity", None),
        )
