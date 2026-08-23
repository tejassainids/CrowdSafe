"""
Core data models for the CrowdSafe simulation engine.
Source of truth: Implementation Specification, Section 2 & 3.
"""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Gate:
    id: str
    position: tuple  # (x, y)
    # list of (t_start_seconds, spawn_rate_persons_per_sec), active until the next entry
    spawn_rate_schedule: list

    def current_rate(self, t: float) -> float:
        rate = 0.0
        for t_start, r in self.spawn_rate_schedule:
            if t >= t_start:
                rate = r
            else:
                break
        return rate


@dataclass
class Zone:
    id: str
    bounds: tuple  # (xmin, ymin, xmax, ymax)
    is_bottleneck: bool = False

    @property
    def area_m2(self) -> float:
        xmin, ymin, xmax, ymax = self.bounds
        return (xmax - xmin) * (ymax - ymin)

    def contains(self, positions: np.ndarray) -> np.ndarray:
        """positions: (N, 2) array. Returns boolean mask (N,)."""
        xmin, ymin, xmax, ymax = self.bounds
        if positions.shape[0] == 0:
            return np.zeros(0, dtype=bool)
        return (
            (positions[:, 0] >= xmin) & (positions[:, 0] <= xmax) &
            (positions[:, 1] >= ymin) & (positions[:, 1] <= ymax)
        )


@dataclass
class Venue:
    bounds: tuple  # (xmin, ymin, xmax, ymax)
    gates: dict            # gate_id -> Gate
    zones: dict             # zone_id -> Zone
    bottleneck_waypoint: tuple  # (x, y) — the funnel point agents converge on
    exit_point: tuple            # (x, y) — final destination
    route_templates: dict = field(default_factory=dict)  # gate_id -> future-spawn waypoint list
    alternate_exit_point: tuple | None = None
    exit_split_ratio: float = 0.0  # fraction of future routes using the alternate exit

    def route_for_gate(self, gate_id: str, rng=None) -> list:
        """Return the route assigned to agents spawned at a gate from this point forward."""
        route = list(self.route_templates.get(gate_id, [self.bottleneck_waypoint, self.exit_point]))
        if (
            self.exit_split_ratio > 0.0
            and self.alternate_exit_point is not None
            and rng is not None
            and rng.random() < self.exit_split_ratio
        ):
            route[-1] = self.alternate_exit_point
        return route
