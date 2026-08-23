"""Tests for sequential live-frame usage — simulates a live camera feed.

Verifies that process_frame() works correctly when called frame-by-frame
with no video file, no webcam, and no YOLO model required.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from cv.config import CVConfig
from cv.crowd_analyzer import CrowdAnalyzer
from cv.detector import PersonDetector
from cv.pipeline import CrowdSafePipeline
from cv.schemas import Detection, FrameResult, TrackResult
from cv.tracker import IoUTracker
from cv.tracking_analytics import TrackingAnalytics
from cv.zones import Zone, ZoneAnalyzer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class FakeDetector(PersonDetector):
    """Returns pre-scripted detections per frame index."""

    def __init__(self, scripted: dict[int, list[Detection]] | None = None) -> None:
        self._scripted = scripted or {}
        self._call_count = 0

    def detect(self, frame: np.ndarray) -> list[Detection]:
        self._call_count += 1
        return list(self._scripted.get(self._call_count - 1, []))

    def close(self) -> None:
        return None


def _det(track_id: int, cx: float, cy: float, w: float = 20, h: float = 40) -> Detection:
    """Build a Detection centered at (cx, cy)."""
    return Detection(
        bbox=(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2),
        confidence=0.9,
    )


def _frame(w: int = 640, h: int = 480) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


# ---------------------------------------------------------------------------
# 1. Sequential frames maintain stable track IDs
# ---------------------------------------------------------------------------

class TestSequentialTrackIdStability:
    def test_single_person_stable_id_across_frames(self):
        cfg = CVConfig(
            tracker_backend="iou",
            show_visualization=False,
            save_json=False,
            analytics_enabled=False,
            match_iou_threshold=0.3,
            track_buffer=10,
        )
        # Same person drifts slightly right each frame
        scripted = {
            0: [_det(1, cx=100, cy=100)],
            1: [_det(1, cx=105, cy=100)],
            2: [_det(1, cx=110, cy=100)],
            3: [_det(1, cx=115, cy=100)],
        }
        detector = FakeDetector(scripted)
        pipeline = CrowdSafePipeline(config=cfg, detector=detector, tracker=IoUTracker(cfg))

        ids = []
        for i in range(4):
            result = pipeline.process_frame(_frame(), frame_id=i, timestamp=i * 0.033)
            ids.append(result.tracks[0].track_id if result.tracks else None)

        assert all(tid == ids[0] for tid in ids), f"IDs drifted: {ids}"
        assert ids[0] is not None

    def test_two_people_stable_ids(self):
        cfg = CVConfig(
            tracker_backend="iou",
            show_visualization=False,
            save_json=False,
            analytics_enabled=False,
            match_iou_threshold=0.3,
            track_buffer=10,
        )
        scripted = {
            0: [_det(1, cx=100, cy=100), _det(2, cx=400, cy=100)],
            1: [_det(1, cx=102, cy=100), _det(2, cx=403, cy=100)],
            2: [_det(1, cx=104, cy=100), _det(2, cx=406, cy=100)],
        }
        detector = FakeDetector(scripted)
        pipeline = CrowdSafePipeline(config=cfg, detector=detector, tracker=IoUTracker(cfg))

        id_sets = []
        for i in range(3):
            result = pipeline.process_frame(_frame(), frame_id=i)
            id_sets.append(sorted(t.track_id for t in result.tracks))

        assert id_sets[0] == id_sets[1] == id_sets[2]


# ---------------------------------------------------------------------------
# 2. Speed accumulates from previous frames
# ---------------------------------------------------------------------------

class TestSpeedAcrossFrames:
    def test_speed_zero_when_no_movement(self):
        cfg = CVConfig(
            tracker_backend="iou",
            show_visualization=False,
            save_json=False,
            analytics_enabled=True,
            match_iou_threshold=0.3,
            track_buffer=10,
            motion_history_len=6,
            stationary_speed_threshold=1.0,
        )
        scripted = {i: [_det(1, cx=200, cy=200)] for i in range(6)}
        detector = FakeDetector(scripted)
        pipeline = CrowdSafePipeline(config=cfg, detector=detector, tracker=IoUTracker(cfg))

        for i in range(6):
            result = pipeline.process_frame(_frame(), frame_id=i)

        snap = result.analytics
        assert snap is not None
        meta = {t.track_id: t for t in snap.tracks}[1]
        assert meta.is_stationary is True
        assert meta.speed_px_per_frame < 1.0

    def test_speed_increases_with_movement(self):
        cfg = CVConfig(
            tracker_backend="iou",
            show_visualization=False,
            save_json=False,
            analytics_enabled=True,
            match_iou_threshold=0.3,
            track_buffer=10,
            motion_history_len=6,
            stationary_speed_threshold=1.0,
        )
        # Move right 10 px per frame
        scripted = {i: [_det(1, cx=100.0 + 10.0 * i, cy=100)] for i in range(6)}
        detector = FakeDetector(scripted)
        pipeline = CrowdSafePipeline(config=cfg, detector=detector, tracker=IoUTracker(cfg))

        for i in range(6):
            result = pipeline.process_frame(_frame(), frame_id=i)

        snap = result.analytics
        meta = {t.track_id: t for t in snap.tracks}[1]
        assert meta.speed_px_per_frame == pytest.approx(10.0, abs=0.5)
        assert meta.is_stationary is False


# ---------------------------------------------------------------------------
# 3. Direction changes across frames
# ---------------------------------------------------------------------------

class TestDirectionAcrossFrames:
    def test_direction_east_when_moving_right(self):
        cfg = CVConfig(
            tracker_backend="iou",
            show_visualization=False,
            save_json=False,
            analytics_enabled=True,
            match_iou_threshold=0.3,
            track_buffer=10,
            motion_history_len=6,
            stationary_speed_threshold=1.0,
        )
        scripted = {i: [_det(1, cx=50.0 + 10.0 * i, cy=100)] for i in range(6)}
        detector = FakeDetector(scripted)
        pipeline = CrowdSafePipeline(config=cfg, detector=detector, tracker=IoUTracker(cfg))

        for i in range(6):
            result = pipeline.process_frame(_frame(), frame_id=i)

        meta = {t.track_id: t for t in result.analytics.tracks}[1]
        assert meta.direction == "E"

    def test_direction_north_when_moving_up(self):
        cfg = CVConfig(
            tracker_backend="iou",
            show_visualization=False,
            save_json=False,
            analytics_enabled=True,
            match_iou_threshold=0.3,
            track_buffer=10,
            motion_history_len=6,
            stationary_speed_threshold=1.0,
        )
        # Move upward (decreasing y)
        scripted = {i: [_det(1, cx=300, cy=300.0 - 10.0 * i)] for i in range(6)}
        detector = FakeDetector(scripted)
        pipeline = CrowdSafePipeline(config=cfg, detector=detector, tracker=IoUTracker(cfg))

        for i in range(6):
            result = pipeline.process_frame(_frame(), frame_id=i)

        meta = {t.track_id: t for t in result.analytics.tracks}[1]
        assert meta.direction == "N"

    def test_direction_changes_dynamically(self):
        cfg = CVConfig(
            tracker_backend="iou",
            show_visualization=False,
            save_json=False,
            analytics_enabled=True,
            match_iou_threshold=0.3,
            track_buffer=10,
            motion_history_len=4,
            stationary_speed_threshold=1.0,
        )
        # First 4 frames: move east; next 4 frames: move south
        scripted = {
            0: [_det(1, cx=100, cy=100)],
            1: [_det(1, cx=110, cy=100)],
            2: [_det(1, cx=120, cy=100)],
            3: [_det(1, cx=130, cy=100)],
            4: [_det(1, cx=130, cy=110)],
            5: [_det(1, cx=130, cy=120)],
            6: [_det(1, cx=130, cy=130)],
            7: [_det(1, cx=130, cy=140)],
        }
        detector = FakeDetector(scripted)
        pipeline = CrowdSafePipeline(config=cfg, detector=detector, tracker=IoUTracker(cfg))

        results = []
        for i in range(8):
            result = pipeline.process_frame(_frame(), frame_id=i)
            results.append(result)

        # Early frames → East
        meta_early = {t.track_id: t for t in results[3].analytics.tracks}[1]
        assert meta_early.direction == "E"

        # Later frames → South
        meta_late = {t.track_id: t for t in results[7].analytics.tracks}[1]
        assert meta_late.direction == "S"


# ---------------------------------------------------------------------------
# 4. Zone membership updates frame-by-frame
# ---------------------------------------------------------------------------

class TestZoneMembershipFrameByFrame:
    def test_person_crossing_zone_boundary(self):
        zones = [
            Zone.from_rect("left", "Left", 0, 0, 200, 480, capacity=10),
            Zone.from_rect("right", "Right", 200, 0, 400, 480, capacity=10),
        ]
        cfg = CVConfig(
            tracker_backend="iou",
            show_visualization=False,
            save_json=False,
            analytics_enabled=True,
            match_iou_threshold=0.3,
            track_buffer=10,
            motion_history_len=6,
            stationary_speed_threshold=1.0,
        )
        detector = FakeDetector()
        pipeline = CrowdSafePipeline(
            config=cfg, detector=detector, tracker=IoUTracker(cfg)
        )
        # Manually inject zones into analytics
        pipeline.analytics.zone_analyzer = ZoneAnalyzer(zones, default_capacity=10)

        # Person moves from left zone to right zone
        scripted = {
            0: [_det(1, cx=100, cy=200)],  # left zone
            1: [_det(1, cx=100, cy=200)],  # left zone
            2: [_det(1, cx=150, cy=200)],  # left zone
            3: [_det(1, cx=250, cy=200)],  # right zone
            4: [_det(1, cx=300, cy=200)],  # right zone
        }
        detector._scripted = scripted

        zone_history = []
        for i in range(5):
            result = pipeline.process_frame(_frame(w=400, h=480), frame_id=i)
            zones_snapshot = result.analytics.zones if result.analytics else []
            by_id = {z.zone_id: z.people_count for z in zones_snapshot}
            zone_history.append(by_id)

        # Person starts in left zone
        assert zone_history[0]["left"] == 1
        assert zone_history[0]["right"] == 0

        # Person ends in right zone
        assert zone_history[4]["left"] == 0
        assert zone_history[4]["right"] == 1


# ---------------------------------------------------------------------------
# 5. Analytics update correctly frame-by-frame
# ---------------------------------------------------------------------------

class TestAnalyticsFrameByFrame:
    def test_people_count_matches(self):
        cfg = CVConfig(
            tracker_backend="iou",
            show_visualization=False,
            save_json=False,
            analytics_enabled=True,
            match_iou_threshold=0.3,
            track_buffer=10,
        )
        scripted = {
            0: [_det(1, cx=100, cy=100)],
            1: [_det(1, cx=100, cy=100), _det(2, cx=300, cy=100)],
            2: [_det(1, cx=100, cy=100), _det(2, cx=300, cy=100), _det(3, cx=500, cy=100)],
        }
        detector = FakeDetector(scripted)
        pipeline = CrowdSafePipeline(config=cfg, detector=detector, tracker=IoUTracker(cfg))

        counts = []
        for i in range(3):
            result = pipeline.process_frame(_frame(), frame_id=i)
            counts.append(result.person_count)

        assert counts == [1, 2, 3]

    def test_unique_tracks_increments(self):
        cfg = CVConfig(
            tracker_backend="iou",
            show_visualization=False,
            save_json=False,
            analytics_enabled=True,
            match_iou_threshold=0.3,
            track_buffer=10,
        )
        scripted = {
            0: [_det(1, cx=100, cy=100)],
            1: [_det(1, cx=100, cy=100), _det(2, cx=300, cy=100)],
        }
        detector = FakeDetector(scripted)
        pipeline = CrowdSafePipeline(config=cfg, detector=detector, tracker=IoUTracker(cfg))

        results = []
        for i in range(2):
            result = pipeline.process_frame(_frame(), frame_id=i)
            results.append(result)

        assert results[0].analytics.unique_tracks == 1
        assert results[1].analytics.unique_tracks == 2

    def test_entries_count_matches_unique_ids(self):
        cfg = CVConfig(
            tracker_backend="iou",
            show_visualization=False,
            save_json=False,
            analytics_enabled=True,
            match_iou_threshold=0.3,
            track_buffer=10,
            exit_grace_frames=5,
        )
        scripted = {
            0: [_det(1, cx=100, cy=100)],
            1: [_det(1, cx=100, cy=100), _det(2, cx=300, cy=100)],
            2: [_det(1, cx=100, cy=100), _det(2, cx=300, cy=100), _det(3, cx=500, cy=100)],
        }
        detector = FakeDetector(scripted)
        pipeline = CrowdSafePipeline(config=cfg, detector=detector, tracker=IoUTracker(cfg))

        for i in range(3):
            result = pipeline.process_frame(_frame(), frame_id=i)

        snap = result.analytics
        assert snap.entries == 3
        assert snap.unique_tracks == 3

    def test_exit_counted_after_grace_period(self):
        cfg = CVConfig(
            tracker_backend="iou",
            show_visualization=False,
            save_json=False,
            analytics_enabled=True,
            match_iou_threshold=0.3,
            track_buffer=10,
            exit_grace_frames=2,
        )
        # Person appears, then disappears for 3 frames (exceeds grace of 2)
        scripted = {
            0: [_det(1, cx=100, cy=100)],
            1: [_det(1, cx=100, cy=100)],
        }
        detector = FakeDetector(scripted)
        pipeline = CrowdSafePipeline(config=cfg, detector=detector, tracker=IoUTracker(cfg))

        # Frame 0: person present
        r0 = pipeline.process_frame(_frame(), frame_id=0)
        # Frame 1: person present
        r1 = pipeline.process_frame(_frame(), frame_id=1)
        # Frame 2: empty
        r2 = pipeline.process_frame(_frame(), frame_id=2)
        # Frame 3: empty (grace exceeded)
        r3 = pipeline.process_frame(_frame(), frame_id=3)

        assert r3.analytics.exits >= 1

    def test_max_people_tracks_peak(self):
        cfg = CVConfig(
            tracker_backend="iou",
            show_visualization=False,
            save_json=False,
            analytics_enabled=True,
            match_iou_threshold=0.3,
            track_buffer=10,
        )
        scripted = {
            0: [_det(1, cx=100, cy=100), _det(2, cx=200, cy=100)],
            1: [_det(1, cx=100, cy=100), _det(2, cx=200, cy=100), _det(3, cx=300, cy=100)],
            2: [_det(1, cx=100, cy=100)],
        }
        detector = FakeDetector(scripted)
        pipeline = CrowdSafePipeline(config=cfg, detector=detector, tracker=IoUTracker(cfg))

        for i in range(3):
            result = pipeline.process_frame(_frame(), frame_id=i)

        assert result.analytics.max_people == 3

    def test_average_people(self):
        cfg = CVConfig(
            tracker_backend="iou",
            show_visualization=False,
            save_json=False,
            analytics_enabled=True,
            match_iou_threshold=0.3,
            track_buffer=10,
        )
        scripted = {
            0: [_det(1, cx=100, cy=100)],
            1: [_det(1, cx=100, cy=100), _det(2, cx=200, cy=100)],
        }
        detector = FakeDetector(scripted)
        pipeline = CrowdSafePipeline(config=cfg, detector=detector, tracker=IoUTracker(cfg))

        for i in range(2):
            result = pipeline.process_frame(_frame(), frame_id=i)

        # (1 + 2) / 2 = 1.5
        assert result.analytics.average_people == pytest.approx(1.5)


# ---------------------------------------------------------------------------
# 6. Empty frames interleaved with detections
# ---------------------------------------------------------------------------

class TestEmptyFrameInterleaving:
    def test_empty_frame_returns_zero_count(self):
        cfg = CVConfig(
            tracker_backend="iou",
            show_visualization=False,
            save_json=False,
            analytics_enabled=True,
        )
        detector = FakeDetector()
        pipeline = CrowdSafePipeline(config=cfg, detector=detector, tracker=IoUTracker(cfg))

        result = pipeline.process_frame(_frame(), frame_id=0)
        assert result.person_count == 0
        assert result.tracks == []

    def test_person_disappears_and_reappears(self):
        cfg = CVConfig(
            tracker_backend="iou",
            show_visualization=False,
            save_json=False,
            analytics_enabled=True,
            match_iou_threshold=0.3,
            track_buffer=10,
        )
        scripted = {
            0: [_det(1, cx=100, cy=100)],
            # Frame 1: empty (person occluded)
            # Frame 2: person returns
            2: [_det(1, cx=100, cy=100)],
        }
        detector = FakeDetector(scripted)
        pipeline = CrowdSafePipeline(config=cfg, detector=detector, tracker=IoUTracker(cfg))

        r0 = pipeline.process_frame(_frame(), frame_id=0)
        r1 = pipeline.process_frame(_frame(), frame_id=1)
        r2 = pipeline.process_frame(_frame(), frame_id=2)

        assert r0.person_count == 1
        assert r1.person_count == 0
        assert r2.person_count == 1
        # ID should survive brief occlusion (track_buffer=10)
        assert r0.tracks[0].track_id == r2.tracks[0].track_id

    def test_all_empty_frames(self):
        cfg = CVConfig(
            tracker_backend="iou",
            show_visualization=False,
            save_json=False,
            analytics_enabled=True,
        )
        detector = FakeDetector()
        pipeline = CrowdSafePipeline(config=cfg, detector=detector, tracker=IoUTracker(cfg))

        for i in range(5):
            result = pipeline.process_frame(_frame(), frame_id=i)
            assert result.person_count == 0
            assert result.analytics.people_count == 0


# ---------------------------------------------------------------------------
# 7. No video file required — pure process_frame() workflow
# ---------------------------------------------------------------------------

class TestNoVideoFileRequired:
    def test_full_analytics_without_video(self):
        cfg = CVConfig(
            tracker_backend="iou",
            show_visualization=False,
            save_json=False,
            analytics_enabled=True,
            match_iou_threshold=0.3,
            track_buffer=10,
            motion_history_len=6,
            stationary_speed_threshold=1.0,
            exit_grace_frames=5,
        )
        scripted = {
            0: [_det(1, cx=100, cy=100), _det(2, cx=300, cy=100)],
            1: [_det(1, cx=110, cy=100), _det(2, cx=300, cy=100)],
            2: [_det(1, cx=120, cy=100), _det(2, cx=300, cy=100)],
            3: [_det(1, cx=130, cy=100), _det(2, cx=300, cy=100)],
        }
        detector = FakeDetector(scripted)
        pipeline = CrowdSafePipeline(config=cfg, detector=detector, tracker=IoUTracker(cfg))

        for i in range(4):
            result = pipeline.process_frame(_frame(), frame_id=i, timestamp=i * 0.033)

        snap = result.analytics
        assert snap is not None
        assert snap.people_count == 2
        assert snap.unique_tracks == 2
        assert snap.max_people == 2
        assert snap.entries == 2
        assert snap.frames_processed == 4

        # Verify JSON serializable
        payload = result.to_dict()
        serialized = json.dumps(payload)
        assert len(serialized) > 0

    def test_frame_result_has_all_expected_keys(self):
        cfg = CVConfig(
            tracker_backend="iou",
            show_visualization=False,
            save_json=False,
            analytics_enabled=True,
        )
        detector = FakeDetector({0: [_det(1, cx=100, cy=100)]})
        pipeline = CrowdSafePipeline(config=cfg, detector=detector, tracker=IoUTracker(cfg))

        result = pipeline.process_frame(_frame(), frame_id=0, timestamp=0.0, source="live_cam")
        payload = result.to_dict()

        assert payload["frame_id"] == 0
        assert payload["timestamp"] == 0.0
        assert payload["person_count"] == 1
        assert payload["source"] == "live_cam"
        assert "tracks" in payload
        assert "crowd_density" in payload
        assert "occupancy_status" in payload
        assert "analytics" in payload


# ---------------------------------------------------------------------------
# 8. Multiple independent pipeline instances
# ---------------------------------------------------------------------------

class TestIndependentPipelines:
    def test_two_pipelines_have_separate_state(self):
        cfg = CVConfig(
            tracker_backend="iou",
            show_visualization=False,
            save_json=False,
            analytics_enabled=True,
            match_iou_threshold=0.3,
            track_buffer=10,
        )
        detector_a = FakeDetector({0: [_det(1, cx=100, cy=100)]})
        detector_b = FakeDetector({0: [_det(2, cx=200, cy=200)]})

        pipeline_a = CrowdSafePipeline(config=cfg, detector=detector_a, tracker=IoUTracker(cfg))
        pipeline_b = CrowdSafePipeline(config=cfg, detector=detector_b, tracker=IoUTracker(cfg))

        ra = pipeline_a.process_frame(_frame(), frame_id=0)
        rb = pipeline_b.process_frame(_frame(), frame_id=0)

        # Each pipeline tracks different people
        assert ra.person_count == 1
        assert rb.person_count == 1
        assert ra.tracks[0].track_id != rb.tracks[0].track_id or \
               ra.tracks[0].bbox != rb.tracks[0].bbox

    def test_pipeline_reset_clears_state(self):
        cfg = CVConfig(
            tracker_backend="iou",
            show_visualization=False,
            save_json=False,
            analytics_enabled=True,
            match_iou_threshold=0.3,
            track_buffer=10,
        )
        detector = FakeDetector({
            0: [_det(1, cx=100, cy=100)],
            1: [_det(1, cx=100, cy=100)],
        })
        pipeline = CrowdSafePipeline(config=cfg, detector=detector, tracker=IoUTracker(cfg))

        pipeline.process_frame(_frame(), frame_id=0)
        pipeline.process_frame(_frame(), frame_id=1)
        snap = pipeline.analytics.last_snapshot
        assert snap.unique_tracks == 1

        pipeline.reset()
        assert pipeline.analytics._unique_ids == set()
        assert pipeline.analytics._entries == 0


# ---------------------------------------------------------------------------
# 9. Zone analysis across sequential frames
# ---------------------------------------------------------------------------

class TestZoneAnalysisSequential:
    def test_zone_counts_update_per_frame(self):
        zones = [
            Zone.from_rect("a", "A", 0, 0, 200, 480, capacity=10),
            Zone.from_rect("b", "B", 200, 0, 400, 480, capacity=10),
        ]
        cfg = CVConfig(
            tracker_backend="iou",
            show_visualization=False,
            save_json=False,
            analytics_enabled=True,
            match_iou_threshold=0.3,
            track_buffer=10,
            zone_overlap_mode="first",
            density_low=0.35,
            density_high=0.70,
        )
        detector = FakeDetector()
        pipeline = CrowdSafePipeline(
            config=cfg, detector=detector, tracker=IoUTracker(cfg)
        )
        pipeline.analytics.zone_analyzer = ZoneAnalyzer(zones, default_capacity=10)

        # Two people in zone A, then one moves to zone B
        scripted = {
            0: [_det(1, cx=100, cy=200), _det(2, cx=150, cy=200)],
            1: [_det(1, cx=100, cy=200), _det(2, cx=150, cy=200)],
            2: [_det(1, cx=100, cy=200), _det(2, cx=300, cy=200)],
        }
        detector._scripted = scripted

        results = []
        for i in range(3):
            result = pipeline.process_frame(_frame(w=400, h=480), frame_id=i)
            results.append(result)

        # Frame 0: both in A
        zones_0 = {z.zone_id: z.people_count for z in results[0].analytics.zones}
        assert zones_0["a"] == 2
        assert zones_0["b"] == 0

        # Frame 2: one in A, one in B
        zones_2 = {z.zone_id: z.people_count for z in results[2].analytics.zones}
        assert zones_2["a"] == 1
        assert zones_2["b"] == 1

    def test_zone_speed_updates_per_frame(self):
        zones = [Zone.from_rect("lane", "Lane", 0, 0, 400, 480, capacity=10)]
        cfg = CVConfig(
            tracker_backend="iou",
            show_visualization=False,
            save_json=False,
            analytics_enabled=True,
            match_iou_threshold=0.3,
            track_buffer=10,
            motion_history_len=6,
            stationary_speed_threshold=1.0,
            zone_overlap_mode="first",
            density_low=0.35,
            density_high=0.70,
        )
        detector = FakeDetector()
        pipeline = CrowdSafePipeline(
            config=cfg, detector=detector, tracker=IoUTracker(cfg)
        )
        pipeline.analytics.zone_analyzer = ZoneAnalyzer(zones, default_capacity=10)

        # Person accelerates from stationary to moving
        scripted = {
            0: [_det(1, cx=100, cy=200)],
            1: [_det(1, cx=101, cy=200)],
            2: [_det(1, cx=103, cy=200)],
            3: [_det(1, cx=106, cy=200)],
            4: [_det(1, cx=110, cy=200)],
            5: [_det(1, cx=120, cy=200)],
        }
        detector._scripted = scripted

        for i in range(6):
            result = pipeline.process_frame(_frame(w=400, h=480), frame_id=i)

        zone = result.analytics.zones[0]
        assert zone.average_speed_px_per_frame > 1.0
        assert zone.dominant_direction in {"E", "NE", "SE"}


# ---------------------------------------------------------------------------
# 10. Multi-camera isolation — independent pipelines per camera/zone
# ---------------------------------------------------------------------------

def _make_pipeline(
    scripted: dict[int, list[Detection]],
    *,
    analytics: bool = True,
    zones: list[Zone] | None = None,
) -> CrowdSafePipeline:
    cfg = CVConfig(
        tracker_backend="iou",
        show_visualization=False,
        save_json=False,
        analytics_enabled=analytics,
        match_iou_threshold=0.3,
        track_buffer=10,
        motion_history_len=6,
        stationary_speed_threshold=1.0,
        exit_grace_frames=5,
    )
    detector = FakeDetector(scripted)
    pipeline = CrowdSafePipeline(config=cfg, detector=detector, tracker=IoUTracker(cfg))
    if zones:
        pipeline.analytics.zone_analyzer = ZoneAnalyzer(zones, default_capacity=10)
    return pipeline


class TestMultiCameraIsolation:
    """Proves that separate pipeline instances never share state."""

    def test_track_ids_are_independent_per_camera(self):
        cam1 = _make_pipeline({0: [_det(1, cx=100, cy=100)]})
        cam2 = _make_pipeline({0: [_det(1, cx=100, cy=100)]})

        r1 = cam1.process_frame(_frame(), frame_id=0, source="camera_1")
        r2 = cam2.process_frame(_frame(), frame_id=0, source="camera_2")

        assert r1.tracks[0].track_id == 1
        assert r2.tracks[0].track_id == 1
        assert r1.source == "camera_1"
        assert r2.source == "camera_2"

    def test_motion_history_does_not_leak_between_cameras(self):
        cam1 = _make_pipeline(
            {i: [_det(1, cx=100.0 + 10.0 * i, cy=100)] for i in range(6)}
        )
        cam2 = _make_pipeline(
            {i: [_det(1, cx=200, cy=200)] for i in range(6)}
        )

        for i in range(6):
            r1 = cam1.process_frame(_frame(), frame_id=i)
            r2 = cam2.process_frame(_frame(), frame_id=i)

        meta1 = {t.track_id: t for t in r1.analytics.tracks}[1]
        meta2 = {t.track_id: t for t in r2.analytics.tracks}[1]

        assert meta1.speed_px_per_frame > 5.0
        assert meta2.is_stationary is True
        assert meta1.direction == "E"
        assert meta2.direction == "STATIONARY"

    def test_entries_exits_are_independent(self):
        cam1 = _make_pipeline({
            0: [_det(1, cx=100, cy=100)],
            1: [_det(1, cx=100, cy=100), _det(2, cx=200, cy=100)],
            2: [_det(1, cx=100, cy=100), _det(2, cx=200, cy=100), _det(3, cx=300, cy=100)],
        })
        cam2 = _make_pipeline({
            0: [_det(1, cx=500, cy=100)],
        })

        for i in range(3):
            r1 = cam1.process_frame(_frame(), frame_id=i)
            r2 = cam2.process_frame(_frame(), frame_id=i)

        assert r1.analytics.unique_tracks == 3
        assert r1.analytics.entries == 3
        assert r2.analytics.unique_tracks == 1
        assert r2.analytics.entries == 1

    def test_occupancy_is_independent(self):
        cam1 = _make_pipeline({
            0: [_det(i, cx=50.0 * i, cy=100) for i in range(1, 21)],
        })
        cam2 = _make_pipeline({
            0: [_det(1, cx=100, cy=100)],
        })

        r1 = cam1.process_frame(_frame(), frame_id=0)
        r2 = cam2.process_frame(_frame(), frame_id=0)

        assert r1.person_count == 20
        assert r2.person_count == 1
        assert r1.occupancy_status == "high"
        assert r2.occupancy_status == "low"

    def test_crowd_trend_is_independent(self):
        cam1 = _make_pipeline({
            0: [_det(1, cx=100, cy=100)],
            1: [_det(1, cx=100, cy=100), _det(2, cx=200, cy=100)],
            2: [_det(1, cx=100, cy=100), _det(2, cx=200, cy=100), _det(3, cx=300, cy=100)],
            3: [_det(1, cx=100, cy=100), _det(2, cx=200, cy=100), _det(3, cx=300, cy=100), _det(4, cx=400, cy=100)],
        })
        cam2 = _make_pipeline({
            i: [_det(1, cx=100, cy=100), _det(2, cx=200, cy=100)]
            for i in range(6)
        })

        for i in range(4):
            cam1.process_frame(_frame(), frame_id=i)
        for i in range(6):
            r2 = cam2.process_frame(_frame(), frame_id=i)

        r1_snap = cam1.analytics.last_snapshot
        assert r1_snap.crowd_trend in {"RISING", "STABLE"}
        assert r2.analytics.crowd_trend == "STABLE"

    def test_zone_analysis_is_isolated_per_camera(self):
        cam1_zones = [
            Zone.from_rect("entrance", "Entrance", 0, 0, 300, 480, capacity=10),
        ]
        cam2_zones = [
            Zone.from_rect("food_court", "Food Court", 0, 0, 640, 480, capacity=20),
        ]

        cam1 = _make_pipeline(
            {i: [_det(1, cx=150, cy=200)] for i in range(3)},
            zones=cam1_zones,
        )
        cam2 = _make_pipeline(
            {i: [_det(1, cx=300, cy=200)] for i in range(3)},
            zones=cam2_zones,
        )

        for i in range(3):
            r1 = cam1.process_frame(_frame(), frame_id=i)
            r2 = cam2.process_frame(_frame(w=640, h=480), frame_id=i)

        zone_ids_1 = {z.zone_id for z in r1.analytics.zones}
        zone_ids_2 = {z.zone_id for z in r2.analytics.zones}

        assert zone_ids_1 == {"entrance"}
        assert zone_ids_2 == {"food_court"}

    def test_reset_only_affects_one_camera(self):
        cam1 = _make_pipeline({
            0: [_det(1, cx=100, cy=100)],
            1: [_det(1, cx=100, cy=100)],
        })
        cam2 = _make_pipeline({
            0: [_det(1, cx=500, cy=100)],
            1: [_det(1, cx=500, cy=100)],
        })

        for i in range(2):
            cam1.process_frame(_frame(), frame_id=i)
            cam2.process_frame(_frame(), frame_id=i)

        assert cam1.analytics._unique_ids == {1}
        assert cam2.analytics._unique_ids == {1}

        cam1.reset()

        assert cam1.analytics._unique_ids == set()
        assert cam1.analytics._entries == 0
        # cam2 must be untouched
        assert cam2.analytics._unique_ids == {1}
        assert cam2.analytics._entries == 1

    def test_three_cameras_run_independently(self):
        cam1 = _make_pipeline({i: [_det(1, cx=100, cy=100)] for i in range(4)})
        cam2 = _make_pipeline({i: [_det(1, cx=100, cy=100), _det(2, cx=200, cy=100)] for i in range(4)})
        cam3 = _make_pipeline({i: [_det(1, cx=100, cy=100), _det(2, cx=200, cy=100), _det(3, cx=300, cy=100)] for i in range(4)})

        for i in range(4):
            r1 = cam1.process_frame(_frame(), frame_id=i, source="cam_entrance")
            r2 = cam2.process_frame(_frame(), frame_id=i, source="cam_foodcourt")
            r3 = cam3.process_frame(_frame(), frame_id=i, source="cam_exit")

        assert r1.person_count == 1
        assert r2.person_count == 2
        assert r3.person_count == 3
        assert r1.analytics.unique_tracks == 1
        assert r2.analytics.unique_tracks == 2
        assert r3.analytics.unique_tracks == 3
        # Verify source propagated
        assert r1.source == "cam_entrance"
        assert r2.source == "cam_foodcourt"
        assert r3.source == "cam_exit"
