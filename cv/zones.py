"""Configurable zone-based crowd analysis for CrowdSafe CV.

Assigns tracked people to zones by bounding-box center. Uses existing
``TrackMeta`` motion fields (px/frame). Visualization is intentionally
separate — this module only computes structured analytics.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence


class TrackLike(Protocol):
    track_id: int
    center: tuple[float, float]
    active: bool
    speed_px_per_frame: float
    direction: str
    is_stationary: bool


Point = tuple[float, float]


def _point_on_segment(px: float, py: float, ax: float, ay: float, bx: float, by: float, eps: float = 1e-6) -> bool:
    """True if P lies on segment AB (inclusive boundary)."""
    cross = (px - ax) * (by - ay) - (py - ay) * (bx - ax)
    if abs(cross) > eps:
        return False
    dot = (px - ax) * (bx - ax) + (py - ay) * (by - ay)
    if dot < -eps:
        return False
    len_sq = (bx - ax) ** 2 + (by - ay) ** 2
    if dot - len_sq > eps:
        return False
    return True


def point_in_polygon(x: float, y: float, polygon: Sequence[Point]) -> bool:
    """Ray-casting point-in-polygon; boundary points count as **inside** (deterministic)."""
    if len(polygon) < 3:
        return False

    # Explicit boundary inclusion
    for i in range(len(polygon)):
        ax, ay = polygon[i]
        bx, by = polygon[(i + 1) % len(polygon)]
        if _point_on_segment(x, y, ax, ay, bx, by):
            return True

    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) if (yj - yi) != 0 else 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


@dataclass(frozen=True)
class Zone:
    """A named analysis region in image coordinates (pixels or normalized)."""

    zone_id: str
    name: str
    polygon: tuple[Point, ...]  # absolute pixels when resolved; may be normalized until resolve
    capacity: int | None = None
    normalized: bool = False

    def resolved(self, frame_width: int | None, frame_height: int | None) -> Zone:
        """Return a zone with absolute pixel polygon."""
        if not self.normalized:
            return self
        if not frame_width or not frame_height:
            raise ValueError(
                f"Zone {self.zone_id!r} uses normalized coordinates but frame size is unknown"
            )
        w, h = float(frame_width), float(frame_height)
        poly = tuple((x * w, y * h) for x, y in self.polygon)
        return Zone(
            zone_id=self.zone_id,
            name=self.name,
            polygon=poly,
            capacity=self.capacity,
            normalized=False,
        )

    def contains(self, x: float, y: float) -> bool:
        return point_in_polygon(x, y, self.polygon)

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_id": self.zone_id,
            "name": self.name,
            "polygon": [[float(x), float(y)] for x, y in self.polygon],
            "capacity": self.capacity,
            "normalized": self.normalized,
        }

    @staticmethod
    def from_rect(
        zone_id: str,
        name: str,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        capacity: int | None = None,
        normalized: bool = False,
    ) -> Zone:
        # Inclusive rectangle as a closed polygon (TL → TR → BR → BL)
        poly = ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
        return Zone(zone_id=zone_id, name=name, polygon=poly, capacity=capacity, normalized=normalized)

    @staticmethod
    def from_dict(data: dict[str, Any]) -> Zone:
        zone_id = str(data["zone_id"])
        name = str(data.get("name", zone_id))
        capacity = data.get("capacity")
        capacity_i = int(capacity) if capacity is not None else None

        if "polygon_norm" in data:
            pts = tuple((float(p[0]), float(p[1])) for p in data["polygon_norm"])
            return Zone(zone_id=zone_id, name=name, polygon=pts, capacity=capacity_i, normalized=True)
        if "rect_norm" in data:
            x1, y1, x2, y2 = (float(v) for v in data["rect_norm"])
            return Zone.from_rect(zone_id, name, x1, y1, x2, y2, capacity=capacity_i, normalized=True)
        if "polygon" in data:
            pts = tuple((float(p[0]), float(p[1])) for p in data["polygon"])
            return Zone(zone_id=zone_id, name=name, polygon=pts, capacity=capacity_i, normalized=False)
        if "rect" in data:
            x1, y1, x2, y2 = (float(v) for v in data["rect"])
            return Zone.from_rect(zone_id, name, x1, y1, x2, y2, capacity=capacity_i, normalized=False)
        raise ValueError(f"Zone {zone_id!r} needs polygon, rect, polygon_norm, or rect_norm")


@dataclass
class ZoneSnapshot:
    """Per-zone analytics for one frame."""

    zone_id: str
    name: str
    people_count: int
    track_ids: list[int] = field(default_factory=list)
    relative_density: float = 0.0
    occupancy: str = "LOW"
    average_speed_px_per_frame: float = 0.0
    dominant_direction: str = "STATIONARY"
    stationary_percentage: float = 0.0
    capacity: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_id": self.zone_id,
            "name": self.name,
            "people_count": int(self.people_count),
            "track_ids": [int(i) for i in self.track_ids],
            "relative_density": round(float(self.relative_density), 3),
            "occupancy": str(self.occupancy).upper(),
            "average_speed_px_per_frame": round(float(self.average_speed_px_per_frame), 3),
            "dominant_direction": str(self.dominant_direction),
            "stationary_percentage": round(float(self.stationary_percentage), 2),
            "capacity": self.capacity,
        }


def _occupancy_label(density: float, low: float, high: float) -> str:
    if density < low:
        return "LOW"
    if density < high:
        return "MEDIUM"
    return "HIGH"


def _dominant_direction(tracks: list[TrackLike]) -> str:
    if not tracks:
        return "STATIONARY"
    # Prefer non-stationary headings; if all stationary, report STATIONARY.
    moving = [t.direction for t in tracks if not t.is_stationary and t.direction != "STATIONARY"]
    if not moving:
        return "STATIONARY"
    return Counter(moving).most_common(1)[0][0]


class ZoneAnalyzer:
    """Assign active tracks to configurable zones and aggregate metrics."""

    def __init__(
        self,
        zones: Sequence[Zone] | None = None,
        *,
        overlap_mode: str = "first",
        density_low: float = 0.35,
        density_high: float = 0.70,
        default_capacity: int = 25,
    ) -> None:
        self.zones = list(zones or [])
        mode = (overlap_mode or "first").lower()
        if mode not in {"first", "all"}:
            raise ValueError("overlap_mode must be 'first' or 'all'")
        self.overlap_mode = mode
        self.density_low = float(density_low)
        self.density_high = float(density_high)
        self.default_capacity = max(1, int(default_capacity))

    def set_zones(self, zones: Sequence[Zone]) -> None:
        self.zones = list(zones)

    def analyze(
        self,
        tracks: Sequence[TrackLike],
        *,
        frame_width: int | None = None,
        frame_height: int | None = None,
    ) -> tuple[list[ZoneSnapshot], list[int], dict[int, list[str]]]:
        """Assign **active** tracks to zones by center point.

        Returns
        -------
        zone_snapshots, unassigned_track_ids, assignment_map
            ``assignment_map`` maps track_id → list of zone_ids (length 1 in
            ``first`` mode; may be longer in ``all`` mode).
        """
        resolved = [z.resolved(frame_width, frame_height) for z in self.zones]
        active = [t for t in tracks if t.active]
        assignment: dict[int, list[str]] = {t.track_id: [] for t in active}

        members: dict[str, list[TrackLike]] = {z.zone_id: [] for z in resolved}

        for track in active:
            cx, cy = track.center
            hits: list[Zone] = [z for z in resolved if z.contains(cx, cy)]
            if not hits:
                continue
            if self.overlap_mode == "first":
                hits = hits[:1]
            for zone in hits:
                members[zone.zone_id].append(track)
                assignment[track.track_id].append(zone.zone_id)

        unassigned = sorted(tid for tid, zids in assignment.items() if not zids)

        snapshots: list[ZoneSnapshot] = []
        for zone in resolved:
            group = members.get(zone.zone_id, [])
            snapshots.append(self._summarize(zone, group))
        return snapshots, unassigned, assignment

    def _summarize(self, zone: Zone, tracks: list[TrackLike]) -> ZoneSnapshot:
        count = len(tracks)
        track_ids = sorted(t.track_id for t in tracks)
        capacity = zone.capacity if zone.capacity is not None else self.default_capacity
        capacity = max(1, int(capacity))
        density = min(1.0, float(count) / float(capacity))
        occupancy = _occupancy_label(density, self.density_low, self.density_high)

        if count == 0:
            avg_speed = 0.0
            stationary_pct = 0.0
            direction = "STATIONARY"
        else:
            avg_speed = sum(t.speed_px_per_frame for t in tracks) / count
            stationary_n = sum(1 for t in tracks if t.is_stationary)
            stationary_pct = 100.0 * stationary_n / count
            direction = _dominant_direction(tracks)

        return ZoneSnapshot(
            zone_id=zone.zone_id,
            name=zone.name,
            people_count=count,
            track_ids=track_ids,
            relative_density=density,
            occupancy=occupancy,
            average_speed_px_per_frame=avg_speed,
            dominant_direction=direction,
            stationary_percentage=stationary_pct,
            capacity=zone.capacity,
        )


def load_zones_from_file(path: str | Path) -> list[Zone]:
    """Load zones from a JSON file: ``{"zones": [ {...}, ... ]}`` or a bare list."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        items = raw.get("zones", [])
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError(f"Unsupported zones file format: {path}")
    return [Zone.from_dict(item) for item in items]


def load_zones_from_config_data(items: Sequence[dict[str, Any]] | None) -> list[Zone]:
    if not items:
        return []
    return [Zone.from_dict(item) for item in items]


def default_third_zones() -> list[Zone]:
    """Normalized left / center / right thirds — useful for demos without custom files."""
    return [
        Zone.from_rect("left", "Left", 0.0, 0.0, 1.0 / 3.0, 1.0, capacity=12, normalized=True),
        Zone.from_rect("center", "Center", 1.0 / 3.0, 0.0, 2.0 / 3.0, 1.0, capacity=15, normalized=True),
        Zone.from_rect("right", "Right", 2.0 / 3.0, 0.0, 1.0, 1.0, capacity=12, normalized=True),
    ]
