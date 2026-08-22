"""Tests for session-level tracking analytics (no camera / no YOLO)."""

from __future__ import annotations

import pytest

from cv.config import CVConfig
from cv.schemas import TrackResult
from cv.tracking_analytics import TrackingAnalytics


def _t(track_id: int, x: float = 10.0, conf: float = 0.9) -> TrackResult:
    return TrackResult(
        track_id=track_id,
        bbox=(x, 10.0, x + 20.0, 60.0),
        confidence=conf,
    )


def test_current_count_and_empty_frames():
    analytics = TrackingAnalytics(CVConfig(exit_grace_frames=2, trend_window=10))
    snap = analytics.update(0, [_t(1), _t(2)], occupancy="medium")
    assert snap.people_count == 2
    empty = analytics.update(1, [], occupancy="low")
    assert empty.people_count == 0


def test_unique_ids_and_entries():
    analytics = TrackingAnalytics(CVConfig(exit_grace_frames=5, trend_window=10))
    analytics.update(0, [_t(1)], occupancy="low")
    analytics.update(1, [_t(1), _t(2)], occupancy="medium")
    snap = analytics.update(2, [_t(1), _t(2), _t(3)], occupancy="high")
    assert snap.unique_tracks == 3
    assert snap.entries == 3
    assert snap.unique_track_ids == [1, 2, 3]


def test_maximum_and_average_count():
    analytics = TrackingAnalytics(CVConfig(exit_grace_frames=5, trend_window=10))
    analytics.update(0, [_t(1)], occupancy="low")
    analytics.update(1, [_t(1), _t(2), _t(3)], occupancy="high")
    snap = analytics.update(2, [_t(1), _t(2)], occupancy="medium")
    assert snap.max_people == 3
    assert snap.average_people == pytest.approx((1 + 3 + 2) / 3)


def test_entry_exit_estimation():
    cfg = CVConfig(exit_grace_frames=2, trend_window=10, trend_delta_threshold=0.5)
    analytics = TrackingAnalytics(cfg)
    analytics.update(0, [_t(1), _t(2)], occupancy="medium")
    # ID 2 disappears
    analytics.update(1, [_t(1)], occupancy="low")
    snap = analytics.update(2, [_t(1)], occupancy="low")  # grace reached for ID 2
    assert snap.entries == 2
    assert snap.exits == 1
    # ID 2 returns → re-entry
    snap = analytics.update(3, [_t(1), _t(2)], occupancy="medium")
    assert snap.entries == 3
    assert snap.exits == 1


def test_tracks_appearing_and_disappearing_metadata():
    cfg = CVConfig(exit_grace_frames=3, trend_window=10)
    analytics = TrackingAnalytics(cfg)
    analytics.update(0, [_t(7, x=100, conf=0.88)], occupancy="low")
    snap = analytics.update(1, [_t(7, x=105, conf=0.91)], occupancy="low")
    meta = {t.track_id: t for t in snap.tracks}
    assert 7 in meta
    assert meta[7].active is True
    assert meta[7].age == 2
    assert meta[7].last_seen_frame == 1
    assert meta[7].confidence == pytest.approx(0.91)
    assert meta[7].center[0] == pytest.approx(115.0)

    analytics.update(2, [], occupancy="low")
    snap = analytics.update(3, [], occupancy="low")
    meta = {t.track_id: t for t in snap.tracks}
    # Still recent (within grace), but inactive
    assert meta[7].active is False


def test_trend_rising_stable_falling():
    cfg = CVConfig(exit_grace_frames=20, trend_window=6, trend_delta_threshold=0.5)
    analytics = TrackingAnalytics(cfg)

    # Build a rising sequence
    for i, n in enumerate([1, 1, 1, 3, 3, 4]):
        tracks = [_t(j + 1) for j in range(n)]
        snap = analytics.update(i, tracks, occupancy="medium")
    assert snap.crowd_trend == "RISING"

    analytics.reset()
    # Stable around 2
    for i in range(6):
        snap = analytics.update(i, [_t(1), _t(2)], occupancy="medium")
    assert snap.crowd_trend == "STABLE"

    analytics.reset()
    # Falling
    for i, n in enumerate([4, 4, 4, 2, 1, 1]):
        tracks = [_t(j + 1) for j in range(n)]
        snap = analytics.update(i, tracks, occupancy="medium")
    assert snap.crowd_trend == "FALLING"


def test_snapshot_schema_example_shape():
    analytics = TrackingAnalytics(CVConfig(exit_grace_frames=5, trend_window=8))
    for i in range(5):
        snap = analytics.update(i, [_t(1), _t(2)], occupancy="high")
    payload = snap.to_dict()
    for key in (
        "frame",
        "people_count",
        "unique_tracks",
        "max_people",
        "average_people",
        "entries",
        "exits",
        "occupancy",
        "crowd_trend",
    ):
        assert key in payload
    assert payload["occupancy"] == "HIGH"
    assert payload["crowd_trend"] in {"RISING", "STABLE", "FALLING"}
