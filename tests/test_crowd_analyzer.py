"""Tests for crowd analyzer person count and density calculations."""

from __future__ import annotations

import pytest

from cv.config import CVConfig
from cv.crowd_analyzer import CrowdAnalyzer
from cv.schemas import TrackResult


def _tracks(*boxes: tuple[float, float, float, float]) -> list[TrackResult]:
    return [
        TrackResult(track_id=i + 1, bbox=box, confidence=0.9)
        for i, box in enumerate(boxes)
    ]


def test_person_count():
    analyzer = CrowdAnalyzer(CVConfig())
    tracks = _tracks((0, 0, 10, 10), (20, 20, 30, 40))
    result = analyzer.analyze(frame_id=5, tracks=tracks, timestamp=1.5, frame_width=100, frame_height=100)
    assert result.person_count == 2
    assert result.frame_id == 5
    assert result.timestamp == 1.5
    assert result.active_track_ids == [1, 2]


def test_density_bbox_area():
    # One 50x50 box on 100x100 frame → occupancy 0.25
    cfg = CVConfig(density_mode="bbox_area", density_scale=1.0, density_low=0.25, density_high=0.6)
    analyzer = CrowdAnalyzer(cfg)
    tracks = _tracks((0, 0, 50, 50))
    density = analyzer.compute_density(tracks, 100, 100)
    assert density == pytest.approx(0.25)
    assert analyzer.occupancy_status(density) == "medium"


def test_density_count_mode():
    cfg = CVConfig(density_mode="count", max_expected_people=10, density_low=0.3, density_high=0.7)
    analyzer = CrowdAnalyzer(cfg)
    tracks = _tracks((0, 0, 1, 1), (1, 1, 2, 2), (2, 2, 3, 3))
    density = analyzer.compute_density(tracks, 640, 480, person_count=3)
    assert density == pytest.approx(0.3)
    assert analyzer.occupancy_status(density) == "medium"


def test_density_clamped_to_one():
    cfg = CVConfig(density_mode="bbox_area", density_scale=1.0)
    analyzer = CrowdAnalyzer(cfg)
    # Boxes larger than frame → clamp
    tracks = _tracks((0, 0, 200, 200), (0, 0, 200, 200))
    density = analyzer.compute_density(tracks, 100, 100)
    assert density == 1.0


def test_frame_result_schema():
    analyzer = CrowdAnalyzer(CVConfig(density_mode="count", max_expected_people=5))
    result = analyzer.analyze(
        frame_id=120,
        tracks=_tracks((10, 10, 40, 80)),
        timestamp=4.0,
        frame_width=640,
        frame_height=480,
        source="demo.mp4",
    )
    payload = result.to_dict()
    assert payload["frame_id"] == 120
    assert payload["timestamp"] == 4.0
    assert payload["person_count"] == 1
    assert "tracks" in payload
    assert "crowd_density" in payload
    assert "occupancy_status" in payload
    assert payload["tracks"][0]["track_id"] == 1
