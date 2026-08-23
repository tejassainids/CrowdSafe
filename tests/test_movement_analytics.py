"""Tests for per-track movement speed and direction analytics."""

from __future__ import annotations

import pytest

from cv.config import CVConfig
from cv.schemas import TrackResult
from cv.tracking_analytics import TrackingAnalytics, compute_motion


def _box(track_id: int, cx: float, cy: float = 50.0, conf: float = 0.9) -> TrackResult:
    """Build a 20x40 box centered at (cx, cy)."""
    return TrackResult(
        track_id=track_id,
        bbox=(cx - 10.0, cy - 20.0, cx + 10.0, cy + 20.0),
        confidence=conf,
    )


def test_speed_rightward_motion():
    cfg = CVConfig(
        exit_grace_frames=10,
        motion_history_len=6,
        stationary_speed_threshold=1.0,
    )
    analytics = TrackingAnalytics(cfg)
    # Move +10 px per frame in x
    for i in range(6):
        snap = analytics.update(i, [_box(1, cx=100.0 + 10.0 * i)], occupancy="low")
    meta = {t.track_id: t for t in snap.tracks}[1]
    assert meta.speed_px_per_frame == pytest.approx(10.0, abs=0.2)
    assert meta.velocity[0] == pytest.approx(10.0, abs=0.2)
    assert meta.is_stationary is False
    assert meta.direction == "E"


def test_direction_cardinals():
    cfg = CVConfig(exit_grace_frames=10, motion_history_len=5, stationary_speed_threshold=0.5)
    analytics = TrackingAnalytics(cfg)
    # Move upward on screen (decreasing y) → N
    for i in range(5):
        snap = analytics.update(i, [_box(2, cx=200.0, cy=200.0 - 8.0 * i)], occupancy="low")
    assert {t.track_id: t for t in snap.tracks}[2].direction == "N"

    analytics.reset()
    for i in range(5):
        snap = analytics.update(i, [_box(3, cx=200.0 - 8.0 * i, cy=200.0)], occupancy="low")
    assert {t.track_id: t for t in snap.tracks}[3].direction == "W"


def test_stationary_track():
    cfg = CVConfig(exit_grace_frames=10, motion_history_len=5, stationary_speed_threshold=2.0)
    analytics = TrackingAnalytics(cfg)
    for i in range(5):
        # Tiny jitter well below threshold
        snap = analytics.update(i, [_box(4, cx=150.0 + (0.2 if i % 2 else -0.2))], occupancy="low")
    meta = {t.track_id: t for t in snap.tracks}[4]
    assert meta.is_stationary is True
    assert meta.direction == "STATIONARY"
    assert meta.speed_px_per_frame < 2.0


def test_noisy_movement_is_smoothed():
    """Alternating jitter around a steady rightward drift should still read East."""
    cfg = CVConfig(exit_grace_frames=10, motion_history_len=8, stationary_speed_threshold=1.0)
    analytics = TrackingAnalytics(cfg)
    # Base +5 px/frame with ±3 px noise on y
    xs = [0, 5, 10, 15, 20, 25, 30, 35]
    ys = [50, 53, 47, 52, 48, 51, 49, 50]
    for i, (x, y) in enumerate(zip(xs, ys)):
        snap = analytics.update(i, [_box(5, cx=float(x), cy=float(y))], occupancy="low")
    meta = {t.track_id: t for t in snap.tracks}[5]
    assert meta.speed_px_per_frame == pytest.approx(5.0, abs=1.5)
    assert meta.direction == "E"
    assert meta.is_stationary is False


def test_missing_occluded_track_freezes_motion_history():
    cfg = CVConfig(exit_grace_frames=5, motion_history_len=6, stationary_speed_threshold=1.0)
    analytics = TrackingAnalytics(cfg)
    for i in range(4):
        analytics.update(i, [_box(9, cx=50.0 + 10.0 * i)], occupancy="low")
    # Occlusion: no observations for two frames — history must not invent motion
    snap_miss = analytics.update(4, [], occupancy="low")
    meta_miss = {t.track_id: t for t in snap_miss.tracks}[9]
    assert meta_miss.active is False
    frozen_speed = meta_miss.speed_px_per_frame
    frozen_dir = meta_miss.direction

    snap_miss2 = analytics.update(5, [], occupancy="low")
    meta_miss2 = {t.track_id: t for t in snap_miss2.tracks}[9]
    assert meta_miss2.speed_px_per_frame == pytest.approx(frozen_speed)
    assert meta_miss2.direction == frozen_dir

    # Reappear further to the right — motion resumes from new points + retained history
    snap = analytics.update(6, [_box(9, cx=50.0 + 10.0 * 6)], occupancy="low")
    meta = {t.track_id: t for t in snap.tracks}[9]
    assert meta.active is True
    assert meta.speed_px_per_frame > 0
    assert "speed_px_per_frame" in meta.to_dict()
    assert "direction" in meta.to_dict()


def test_compute_motion_helper_insufficient_history():
    speed, vx, vy, deg, label, stationary = compute_motion(
        [(0, 10.0, 10.0)],
        stationary_threshold=1.0,
    )
    assert speed == 0.0
    assert label == "STATIONARY"
    assert stationary is True
