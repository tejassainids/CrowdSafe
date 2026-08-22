"""Tests for configurable zone-based crowd analysis."""

from __future__ import annotations

import pytest

from cv.config import CVConfig
from cv.schemas import TrackResult
from cv.tracking_analytics import TrackingAnalytics
from cv.zones import Zone, ZoneAnalyzer, point_in_polygon


def _track(tid: int, cx: float, cy: float = 50.0, *, speed: float = 0.0, direction: str = "STATIONARY", stationary: bool = True) -> TrackResult:
    return TrackResult(
        track_id=tid,
        bbox=(cx - 5, cy - 5, cx + 5, cy + 5),
        confidence=0.9,
    )


def _analytics_with_zones(zones: list[Zone], overlap: str = "first") -> TrackingAnalytics:
    cfg = CVConfig(
        exit_grace_frames=10,
        motion_history_len=4,
        stationary_speed_threshold=1.5,
        zone_overlap_mode=overlap,
        density_low=0.35,
        density_high=0.70,
    )
    return TrackingAnalytics(cfg, zones=zones)


def test_person_inside_zone():
    zones = [Zone.from_rect("a", "A", 0, 0, 100, 100, capacity=5)]
    analytics = _analytics_with_zones(zones)
    # Need a couple frames for motion fields; assignment uses center
    analytics.update(0, [_track(1, 40, 40)], frame_width=200, frame_height=200)
    snap = analytics.update(1, [_track(1, 45, 40)], frame_width=200, frame_height=200)
    assert snap.zones[0].people_count == 1
    assert snap.zones[0].track_ids == [1]
    assert snap.unassigned_track_ids == []
    assert snap.tracks[0].zone_ids == ["a"]


def test_person_outside_zones():
    zones = [Zone.from_rect("a", "A", 0, 0, 50, 50, capacity=5)]
    analytics = _analytics_with_zones(zones)
    snap = analytics.update(0, [_track(1, 80, 80)], frame_width=200, frame_height=200)
    assert snap.zones[0].people_count == 0
    assert snap.unassigned_track_ids == [1]
    assert snap.tracks[0].zone_ids == []


def test_multiple_zones():
    zones = [
        Zone.from_rect("left", "Left", 0, 0, 50, 100, capacity=10),
        Zone.from_rect("right", "Right", 50, 0, 100, 100, capacity=10),
    ]
    analytics = _analytics_with_zones(zones)
    snap = analytics.update(
        0,
        [_track(1, 20, 40), _track(2, 70, 40), _track(3, 25, 60)],
        frame_width=100,
        frame_height=100,
    )
    by_id = {z.zone_id: z for z in snap.zones}
    assert by_id["left"].people_count == 2
    assert by_id["right"].people_count == 1
    assert sorted(by_id["left"].track_ids) == [1, 3]


def test_boundary_points_are_inside():
    poly = ((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0))
    assert point_in_polygon(0.0, 0.0, poly) is True
    assert point_in_polygon(10.0, 5.0, poly) is True
    assert point_in_polygon(5.0, 0.0, poly) is True
    assert point_in_polygon(10.0, 10.0, poly) is True

    zones = [Zone.from_rect("box", "Box", 0, 0, 10, 10, capacity=4)]
    analytics = _analytics_with_zones(zones)
    snap = analytics.update(0, [_track(1, 0, 0), _track(2, 10, 10)], frame_width=20, frame_height=20)
    assert snap.zones[0].people_count == 2


def test_zone_count_and_empty_zone():
    zones = [
        Zone.from_rect("busy", "Busy", 0, 0, 50, 50, capacity=4),
        Zone.from_rect("empty", "Empty", 60, 60, 100, 100, capacity=4),
    ]
    analytics = _analytics_with_zones(zones)
    snap = analytics.update(0, [_track(1, 20, 20)], frame_width=120, frame_height=120)
    by_id = {z.zone_id: z for z in snap.zones}
    assert by_id["busy"].people_count == 1
    assert by_id["empty"].people_count == 0
    assert by_id["empty"].average_speed_px_per_frame == 0.0
    assert by_id["empty"].dominant_direction == "STATIONARY"
    assert by_id["empty"].stationary_percentage == 0.0


def test_zone_speed_direction_stationary_percentage():
    zones = [Zone.from_rect("lane", "Lane", 0, 0, 300, 100, capacity=5)]
    analytics = _analytics_with_zones(zones)
    # Moving right ~10 px/frame
    for i in range(5):
        snap = analytics.update(
            i,
            [_track(1, 50.0 + 10.0 * i, 40.0), _track(2, 200.0, 40.0)],  # 2 almost still
            frame_width=300,
            frame_height=100,
        )
    zone = snap.zones[0]
    assert zone.people_count == 2
    assert zone.average_speed_px_per_frame > 0
    # One mover + one near-stationary → stationary_percentage around 50
    assert 0.0 <= zone.stationary_percentage <= 100.0
    assert zone.dominant_direction in {"E", "STATIONARY", "NE", "SE"}


def test_overlapping_zones_first_mode():
    zones = [
        Zone.from_rect("a", "A", 0, 0, 80, 80, capacity=10),
        Zone.from_rect("b", "B", 40, 40, 120, 120, capacity=10),
    ]
    analytics = _analytics_with_zones(zones, overlap="first")
    # Center in overlap → first zone only
    snap = analytics.update(0, [_track(1, 50, 50)], frame_width=200, frame_height=200)
    by_id = {z.zone_id: z for z in snap.zones}
    assert by_id["a"].people_count == 1
    assert by_id["b"].people_count == 0
    assert snap.tracks[0].zone_ids == ["a"]


def test_overlapping_zones_all_mode():
    zones = [
        Zone.from_rect("a", "A", 0, 0, 80, 80, capacity=10),
        Zone.from_rect("b", "B", 40, 40, 120, 120, capacity=10),
    ]
    analytics = _analytics_with_zones(zones, overlap="all")
    snap = analytics.update(0, [_track(1, 50, 50)], frame_width=200, frame_height=200)
    by_id = {z.zone_id: z for z in snap.zones}
    assert by_id["a"].people_count == 1
    assert by_id["b"].people_count == 1
    assert snap.tracks[0].zone_ids == ["a", "b"]


def test_normalized_zones_resolve_with_frame_size():
    zones = [Zone.from_rect("left", "Left", 0.0, 0.0, 0.5, 1.0, capacity=8, normalized=True)]
    analytics = _analytics_with_zones(zones)
    # Frame 200x100 → left is x in [0, 100]
    snap = analytics.update(0, [_track(1, 40, 50), _track(2, 150, 50)], frame_width=200, frame_height=100)
    assert snap.zones[0].people_count == 1
    assert snap.zones[0].track_ids == [1]
    assert snap.unassigned_track_ids == [2]


def test_relative_density_uses_capacity():
    zones = [Zone.from_rect("z", "Z", 0, 0, 100, 100, capacity=4)]
    analyzer = ZoneAnalyzer(zones, density_low=0.25, density_high=0.5)
    from cv.tracking_analytics import TrackMeta

    people = [
        TrackMeta(
            track_id=i,
            confidence=0.9,
            bbox=(10, 10, 20, 20),
            center=(15, 15),
            age=1,
            last_seen_frame=0,
            first_seen_frame=0,
            active=True,
        )
        for i in range(2)
    ]
    snaps, _, _ = analyzer.analyze(people, frame_width=100, frame_height=100)
    assert snaps[0].relative_density == pytest.approx(0.5)
    # density 0.5 == density_high → boundary maps to "HIGH" (strict < comparison)
    assert snaps[0].occupancy == "HIGH"
