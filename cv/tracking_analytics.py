"""Session-level tracking analytics for CrowdSafe CV.

Independent from visualization. Consumes per-frame ``TrackResult`` lists and
produces structured snapshots suitable for later live-monitoring hand-off.

Movement metrics use persistent track IDs and a short center-point history.
Speed is **relative / pixel-based** (pixels per frame) unless physical camera
calibration is supplied (it is not in this MVP).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Iterable

from cv.config import CVConfig
from cv.schemas import TrackResult
from cv.zones import Zone, ZoneAnalyzer, default_third_zones, load_zones_from_config_data, load_zones_from_file
from cv.bottleneck import BottleneckAnalyzer, BottleneckSnapshot

# (frame_id, cx, cy)
_HistoryPoint = tuple[int, float, float]

_CARDINALS = (
    "E",
    "NE",
    "N",
    "NW",
    "W",
    "SW",
    "S",
    "SE",
)


def _center(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (0.5 * (x1 + x2), 0.5 * (y1 + y2))


def _cardinal_from_vector(dx: float, dy: float) -> str:
    """Map a displacement vector to an 8-way screen direction.

    Image coordinates: +x right, +y down. ``N`` means toward the top of the frame.
    """
    if dx == 0.0 and dy == 0.0:
        return "STATIONARY"
    # atan2(-dy, dx): invert y so up is positive for compass-like labels.
    angle = math.degrees(math.atan2(-dy, dx))  # [-180, 180], 0 = East
    # Bucket into 8 sectors centered on E, NE, N, ...
    idx = int((angle + 22.5) % 360 // 45)
    return _CARDINALS[idx]


def compute_motion(
    history: deque[_HistoryPoint] | list[_HistoryPoint],
    *,
    stationary_threshold: float,
) -> tuple[float, float, float, float, str, bool]:
    """Estimate smoothed pixel speed and direction from center history.

    Returns
    -------
    speed_px_per_frame, velocity_x, velocity_y, direction_deg, direction_label, is_stationary

    - ``speed_px_per_frame``: mean step length (pixels / frame) over consecutive
      history samples (relative; not m/s).
    - ``direction_deg``: heading in degrees (0 = East / +x, CCW, image y inverted
      for labels). ``None``-like NaN avoided — returns 0.0 when stationary.
    """
    points = list(history)
    if len(points) < 2:
        return 0.0, 0.0, 0.0, 0.0, "STATIONARY", True

    vx_sum = 0.0
    vy_sum = 0.0
    steps = 0
    for (f0, x0, y0), (f1, x1, y1) in zip(points, points[1:]):
        df = max(1, int(f1 - f0))
        vx_sum += (x1 - x0) / df
        vy_sum += (y1 - y0) / df
        steps += 1

    if steps == 0:
        return 0.0, 0.0, 0.0, 0.0, "STATIONARY", True

    vx = vx_sum / steps
    vy = vy_sum / steps
    speed = math.hypot(vx, vy)
    stationary = speed < float(stationary_threshold)
    if stationary:
        return float(speed), float(vx), float(vy), 0.0, "STATIONARY", True

    direction_deg = math.degrees(math.atan2(-vy, vx))
    label = _cardinal_from_vector(vx, vy)
    return float(speed), float(vx), float(vy), float(direction_deg), label, False


@dataclass
class TrackMeta:
    """Metadata for an active or recently seen track."""

    track_id: int
    confidence: float
    bbox: tuple[float, float, float, float]
    center: tuple[float, float]
    age: int
    last_seen_frame: int
    first_seen_frame: int
    active: bool = True
    # Relative motion (pixels / frame) — not physically calibrated.
    speed_px_per_frame: float = 0.0
    velocity: tuple[float, float] = (0.0, 0.0)  # (vx, vy) px/frame
    direction_deg: float = 0.0
    direction: str = "STATIONARY"  # E/NE/N/... or STATIONARY
    is_stationary: bool = True
    # Zone membership for this frame (empty if outside all zones / inactive)
    zone_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": int(self.track_id),
            "confidence": float(self.confidence),
            "bbox": [float(v) for v in self.bbox],
            "center": [float(self.center[0]), float(self.center[1])],
            "age": int(self.age),
            "last_seen_frame": int(self.last_seen_frame),
            "first_seen_frame": int(self.first_seen_frame),
            "active": bool(self.active),
            "speed_px_per_frame": round(float(self.speed_px_per_frame), 3),
            "velocity": [round(float(self.velocity[0]), 3), round(float(self.velocity[1]), 3)],
            "direction_deg": round(float(self.direction_deg), 2),
            "direction": str(self.direction),
            "is_stationary": bool(self.is_stationary),
            "zone_ids": list(self.zone_ids),
        }


@dataclass
class AnalyticsSnapshot:
    """Structured tracking analytics for one frame / session checkpoint."""

    frame: int
    people_count: int
    unique_tracks: int
    max_people: int
    average_people: float
    entries: int
    exits: int
    occupancy: str
    crowd_trend: str  # RISING | STABLE | FALLING
    tracks: list[TrackMeta] = field(default_factory=list)
    # Optional extras for consumers (not required by the example payload)
    frames_processed: int = 0
    unique_track_ids: list[int] = field(default_factory=list)
    zones: list[Any] = field(default_factory=list)
    unassigned_track_ids: list[int] = field(default_factory=list)
    bottlenecks: list[Any] = field(default_factory=list)  # list[BottleneckSnapshot]

    def to_dict(self) -> dict[str, Any]:
        """Compact payload shaped for live-monitoring consumption."""
        return {
            "frame": int(self.frame),
            "people_count": int(self.people_count),
            "unique_tracks": int(self.unique_tracks),
            "max_people": int(self.max_people),
            "average_people": round(float(self.average_people), 2),
            "entries": int(self.entries),
            "exits": int(self.exits),
            "occupancy": str(self.occupancy).upper(),
            "crowd_trend": str(self.crowd_trend).upper(),
            "tracks": [t.to_dict() for t in self.tracks],
            "frames_processed": int(self.frames_processed),
            "unique_track_ids": [int(i) for i in self.unique_track_ids],
            "zones": [z.to_dict() if hasattr(z, "to_dict") else z for z in self.zones],
            "unassigned_track_ids": [int(i) for i in self.unassigned_track_ids],
            "bottlenecks": [b.to_dict() if hasattr(b, "to_dict") else b for b in self.bottlenecks],
        }


class TrackingAnalytics:
    """Accumulate session analytics from sequential tracked frames.

    Entry / exit estimation
    -----------------------
    - **Entry**: a track ID is observed for the first time in the session, or
      returns after it was previously counted as exited.
    - **Exit**: an active track is missing for ``exit_grace_frames`` consecutive
      frames (avoids counting brief occlusions as exits).

    Crowd trend (temporally smoothed)
    ---------------------------------
    Maintains a sliding window of recent person counts. Compares the mean of
    the newer half of the window to the older half. If the absolute delta is
    below ``trend_delta_threshold``, the trend is ``STABLE``; otherwise
    ``RISING`` or ``FALLING``.

    Movement speed / direction
    --------------------------
    For each persistent track ID, stores a short history of bbox centers and
    estimates smoothed velocity in **pixels per frame**. Direction is an
    8-way label (plus ``STATIONARY``).     Occlusion gaps do not append history
    points; motion resumes when the ID is seen again.

    Zone analysis (optional)
    ------------------------
    When zones are configured, active track centers are assigned to zones and
    per-zone counts / relative occupancy / motion aggregates are attached to
    the snapshot. Motion math is unchanged.
    """

    def __init__(
        self,
        config: CVConfig | None = None,
        zone_analyzer: ZoneAnalyzer | None = None,
        zones: list[Zone] | None = None,
        bottleneck_analyzer: BottleneckAnalyzer | None = None,
    ) -> None:
        self.config = config or CVConfig()
        self.zone_analyzer = zone_analyzer
        self._zones_explicit = zones
        self.bottleneck_analyzer = bottleneck_analyzer
        self.reset()

    def reset(self) -> None:
        self._frames_processed = 0
        self._count_sum = 0
        self._max_people = 0
        self._unique_ids: set[int] = set()
        self._entries = 0
        self._exits = 0
        self._track_state: dict[int, TrackMeta] = {}
        self._missing_streak: dict[int, int] = {}
        self._exited_ids: set[int] = set()
        self._count_history: deque[int] = deque(maxlen=max(3, int(self.config.trend_window)))
        hist_len = max(2, int(self.config.motion_history_len))
        self._motion_history: dict[int, deque[_HistoryPoint]] = {}
        self._history_maxlen = hist_len
        self._last_snapshot: AnalyticsSnapshot | None = None
        self._frame_width: int | None = None
        self._frame_height: int | None = None
        if self.zone_analyzer is None:
            self.zone_analyzer = self._build_zone_analyzer()
        if self.bottleneck_analyzer is None:
            self.bottleneck_analyzer = BottleneckAnalyzer(self.config)
        self.bottleneck_analyzer.reset()

    def _build_zone_analyzer(self) -> ZoneAnalyzer | None:
        zones: list[Zone] = []
        if self._zones_explicit is not None:
            zones = list(self._zones_explicit)
        elif getattr(self.config, "zones", None):
            zones = load_zones_from_config_data(self.config.zones)
        elif getattr(self.config, "zones_config_path", None):
            zones = load_zones_from_file(self.config.zones_config_path)
        elif getattr(self.config, "use_default_zones", False):
            zones = default_third_zones()

        if not zones:
            return None
        return ZoneAnalyzer(
            zones,
            overlap_mode=str(getattr(self.config, "zone_overlap_mode", "first")),
            density_low=float(self.config.density_low),
            density_high=float(self.config.density_high),
            default_capacity=int(self.config.max_expected_people),
        )

    def set_frame_size(self, width: int | None, height: int | None) -> None:
        """Optional frame size for resolving normalized zone coordinates."""
        if width:
            self._frame_width = int(width)
        if height:
            self._frame_height = int(height)

    @property
    def last_snapshot(self) -> AnalyticsSnapshot | None:
        return self._last_snapshot

    def _history_for(self, track_id: int) -> deque[_HistoryPoint]:
        hist = self._motion_history.get(track_id)
        if hist is None:
            hist = deque(maxlen=self._history_maxlen)
            self._motion_history[track_id] = hist
        return hist

    def _apply_motion(self, meta: TrackMeta, frame_id: int, center: tuple[float, float]) -> None:
        hist = self._history_for(meta.track_id)
        hist.append((int(frame_id), float(center[0]), float(center[1])))
        speed, vx, vy, deg, label, stationary = compute_motion(
            hist,
            stationary_threshold=float(self.config.stationary_speed_threshold),
        )
        meta.speed_px_per_frame = speed
        meta.velocity = (vx, vy)
        meta.direction_deg = deg
        meta.direction = label
        meta.is_stationary = stationary

    def update(
        self,
        frame_id: int,
        tracks: Iterable[TrackResult],
        *,
        occupancy: str = "low",
        frame_width: int | None = None,
        frame_height: int | None = None,
    ) -> AnalyticsSnapshot:
        """Ingest one frame of tracks and return the latest analytics snapshot."""
        if frame_width is not None or frame_height is not None:
            self.set_frame_size(frame_width, frame_height)

        track_list = list(tracks)
        active_ids = {t.track_id for t in track_list}
        people_count = len(track_list)

        self._frames_processed += 1
        self._count_sum += people_count
        self._max_people = max(self._max_people, people_count)
        self._count_history.append(people_count)

        # --- Entries: first sighting or re-entry after exit ---
        for track in track_list:
            tid = track.track_id
            center = _center(track.bbox)
            if tid not in self._unique_ids:
                self._unique_ids.add(tid)
                self._entries += 1
                meta = TrackMeta(
                    track_id=tid,
                    confidence=track.confidence,
                    bbox=track.bbox,
                    center=center,
                    age=1,
                    last_seen_frame=frame_id,
                    first_seen_frame=frame_id,
                    active=True,
                )
                self._apply_motion(meta, frame_id, center)
                self._track_state[tid] = meta
            elif tid in self._exited_ids:
                # Same ID returned after a counted exit → re-entry.
                self._exited_ids.discard(tid)
                self._entries += 1
                prev = self._track_state.get(tid)
                first = prev.first_seen_frame if prev else frame_id
                # Fresh motion history after a counted exit.
                self._motion_history[tid] = deque(maxlen=self._history_maxlen)
                meta = TrackMeta(
                    track_id=tid,
                    confidence=track.confidence,
                    bbox=track.bbox,
                    center=center,
                    age=(frame_id - first) + 1,
                    last_seen_frame=frame_id,
                    first_seen_frame=first,
                    active=True,
                )
                self._apply_motion(meta, frame_id, center)
                self._track_state[tid] = meta
            else:
                prev = self._track_state[tid]
                meta = TrackMeta(
                    track_id=tid,
                    confidence=track.confidence,
                    bbox=track.bbox,
                    center=center,
                    age=(frame_id - prev.first_seen_frame) + 1,
                    last_seen_frame=frame_id,
                    first_seen_frame=prev.first_seen_frame,
                    active=True,
                )
                self._apply_motion(meta, frame_id, center)
                self._track_state[tid] = meta
            self._missing_streak[tid] = 0

        # --- Exits / occlusion: missing tracks do not advance motion history ---
        grace = max(1, int(self.config.exit_grace_frames))
        for tid, meta in list(self._track_state.items()):
            if tid in active_ids:
                continue
            if tid in self._exited_ids:
                meta.active = False
                continue
            streak = self._missing_streak.get(tid, 0) + 1
            self._missing_streak[tid] = streak
            meta.active = False
            # Freeze last known motion while occluded / briefly missing.
            if streak >= grace:
                self._exits += 1
                self._exited_ids.add(tid)

        average = (
            float(self._count_sum) / float(self._frames_processed)
            if self._frames_processed > 0
            else 0.0
        )
        trend = self._compute_trend()

        # Active + recent (not yet fully exited) track metadata for consumers.
        recent_tracks = [
            m
            for m in self._track_state.values()
            if m.active or (frame_id - m.last_seen_frame) < grace
        ]
        recent_tracks.sort(key=lambda m: m.track_id)

        # --- Zone assignment (additive; does not alter motion) ---
        zone_snapshots: list[Any] = []
        unassigned: list[int] = []
        for meta in recent_tracks:
            meta.zone_ids = []
        if self.zone_analyzer is not None:
            zone_snapshots, unassigned, assignment = self.zone_analyzer.analyze(
                [m for m in recent_tracks if m.active],
                frame_width=self._frame_width,
                frame_height=self._frame_height,
            )
            for meta in recent_tracks:
                if meta.active:
                    meta.zone_ids = list(assignment.get(meta.track_id, []))

        # --- Bottleneck analysis (per-zone CV indicator) ---
        bottleneck_snapshots: list[BottleneckSnapshot] = []
        if self.bottleneck_analyzer is not None and zone_snapshots:
            bottleneck_snapshots = self.bottleneck_analyzer.analyze_zones(zone_snapshots)

        snapshot = AnalyticsSnapshot(
            frame=int(frame_id),
            people_count=people_count,
            unique_tracks=len(self._unique_ids),
            max_people=self._max_people,
            average_people=average,
            entries=self._entries,
            exits=self._exits,
            occupancy=str(occupancy).upper(),
            crowd_trend=trend,
            tracks=recent_tracks,
            frames_processed=self._frames_processed,
            unique_track_ids=sorted(self._unique_ids),
            zones=zone_snapshots,
            unassigned_track_ids=unassigned,
            bottlenecks=bottleneck_snapshots,
        )
        self._last_snapshot = snapshot
        return snapshot

    def _compute_trend(self) -> str:
        history = list(self._count_history)
        if len(history) < 3:
            return "STABLE"

        # Split window into older vs newer halves for temporal smoothing.
        mid = len(history) // 2
        older = history[:mid] or history
        newer = history[mid:] or history
        older_mean = sum(older) / len(older)
        newer_mean = sum(newer) / len(newer)
        delta = newer_mean - older_mean
        threshold = float(self.config.trend_delta_threshold)
        if abs(delta) < threshold:
            return "STABLE"
        return "RISING" if delta > 0 else "FALLING"
