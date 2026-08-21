"""Crowd counting and relative occupancy / density analysis."""

from __future__ import annotations

from cv.config import CVConfig
from cv.schemas import FrameResult, TrackResult


class CrowdAnalyzer:
    """Derive person count, density proxy, and occupancy status per frame.

    Density is a **relative occupancy metric**, not a calibrated physical
    people/m² estimate. See ``CVConfig`` for the formula documentation.
    """

    def __init__(self, config: CVConfig | None = None) -> None:
        self.config = config or CVConfig()

    def analyze(
        self,
        frame_id: int,
        tracks: list[TrackResult],
        *,
        timestamp: float | None = None,
        frame_width: int | None = None,
        frame_height: int | None = None,
        source: str | None = None,
    ) -> FrameResult:
        person_count = len(tracks)
        density = self.compute_density(tracks, frame_width, frame_height, person_count)
        status = self.occupancy_status(density)
        return FrameResult(
            frame_id=frame_id,
            timestamp=timestamp,
            person_count=person_count,
            tracks=list(tracks),
            crowd_density=density,
            occupancy_status=status,
            frame_width=frame_width,
            frame_height=frame_height,
            source=source,
        )

    def compute_density(
        self,
        tracks: list[TrackResult],
        frame_width: int | None,
        frame_height: int | None,
        person_count: int | None = None,
    ) -> float:
        """Return a value in ``[0.0, 1.0]`` using the configured density mode."""
        count = person_count if person_count is not None else len(tracks)
        mode = (self.config.density_mode or "bbox_area").lower()

        if mode == "count":
            denom = max(1, int(self.config.max_expected_people))
            return float(min(1.0, count / denom))

        # Default: bbox_area occupancy proxy
        if not frame_width or not frame_height or frame_width <= 0 or frame_height <= 0:
            # Without frame size, fall back to count-based proxy
            denom = max(1, int(self.config.max_expected_people))
            return float(min(1.0, count / denom))

        frame_area = float(frame_width * frame_height)
        if frame_area <= 0:
            return 0.0

        total_bbox_area = 0.0
        for track in tracks:
            x1, y1, x2, y2 = track.bbox
            total_bbox_area += max(0.0, x2 - x1) * max(0.0, y2 - y1)

        scale = float(self.config.density_scale) if self.config.density_scale else 1.0
        raw = total_bbox_area / (frame_area * scale)
        return float(min(1.0, max(0.0, raw)))

    def occupancy_status(self, density: float) -> str:
        if density < self.config.density_low:
            return "low"
        if density < self.config.density_high:
            return "medium"
        return "high"
