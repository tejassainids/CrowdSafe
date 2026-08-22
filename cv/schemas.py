"""Structured detection / tracking result schemas for CrowdSafe CV."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Detection:
    """Single person detection in one frame (no track ID)."""

    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    class_id: int = 0
    class_name: str = "person"

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox": [float(v) for v in self.bbox],
            "confidence": float(self.confidence),
            "class_id": int(self.class_id),
            "class_name": self.class_name,
        }


@dataclass(frozen=True)
class TrackResult:
    """A tracked person with a persistent track ID."""

    track_id: int
    bbox: tuple[float, float, float, float]
    confidence: float
    class_id: int = 0
    class_name: str = "person"

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": int(self.track_id),
            "bbox": [float(v) for v in self.bbox],
            "confidence": float(self.confidence),
            "class_id": int(self.class_id),
            "class_name": self.class_name,
        }


@dataclass
class FrameResult:
    """Per-frame structured output for backend / API consumption later."""

    frame_id: int
    timestamp: float | None
    person_count: int
    tracks: list[TrackResult] = field(default_factory=list)
    crowd_density: float = 0.0
    occupancy_status: str = "low"  # low | medium | high
    frame_width: int | None = None
    frame_height: int | None = None
    source: str | None = None
    # Optional session analytics (populated by TrackingAnalytics when enabled).
    # Kept optional so existing consumers of FrameResult.to_dict() stay compatible.
    analytics: Any | None = None
    # Live mode FPS (populated by pipeline in live mode, None otherwise)
    fps: float | None = None
    # Inference FPS — how fast the model runs per frame (None if not tracked)
    inference_fps: float | None = None

    @property
    def active_track_ids(self) -> list[int]:
        return [t.track_id for t in self.tracks]

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "frame_id": int(self.frame_id),
            "timestamp": None if self.timestamp is None else float(self.timestamp),
            "person_count": int(self.person_count),
            "tracks": [t.to_dict() for t in self.tracks],
            "active_track_ids": self.active_track_ids,
            "crowd_density": float(self.crowd_density),
            "occupancy_status": self.occupancy_status,
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
            "source": self.source,
        }
        if self.analytics is not None and hasattr(self.analytics, "to_dict"):
            payload["analytics"] = self.analytics.to_dict()
        if self.fps is not None:
            payload["fps"] = float(self.fps)
        if self.inference_fps is not None:
            payload["inference_fps"] = float(self.inference_fps)
        return payload

    def to_json_dict(self) -> dict[str, Any]:
        """Alias used by callers that expect JSON-serializable dicts."""
        return self.to_dict()


def frame_result_from_dict(data: dict[str, Any]) -> FrameResult:
    """Rehydrate a ``FrameResult`` from a dict (useful in tests)."""
    tracks = [
        TrackResult(
            track_id=int(t["track_id"]),
            bbox=tuple(float(x) for x in t["bbox"]),  # type: ignore[arg-type]
            confidence=float(t["confidence"]),
            class_id=int(t.get("class_id", 0)),
            class_name=str(t.get("class_name", "person")),
        )
        for t in data.get("tracks", [])
    ]
    return FrameResult(
        frame_id=int(data["frame_id"]),
        timestamp=data.get("timestamp"),
        person_count=int(data["person_count"]),
        tracks=tracks,
        crowd_density=float(data.get("crowd_density", 0.0)),
        occupancy_status=str(data.get("occupancy_status", "low")),
        frame_width=data.get("frame_width"),
        frame_height=data.get("frame_height"),
        source=data.get("source"),
    )


def as_plain_dict(obj: Any) -> dict[str, Any]:
    """Dataclass helper for debugging."""
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    return asdict(obj)
