"""Tests for per-zone bottleneck analysis."""

from __future__ import annotations

import json

import numpy as np
import pytest

from cv.bottleneck import BottleneckAnalyzer, BottleneckSnapshot
from cv.config import CVConfig
from cv.detector import PersonDetector
from cv.pipeline import CrowdSafePipeline
from cv.schemas import Detection, TrackResult
from cv.tracker import IoUTracker
from cv.tracking_analytics import TrackingAnalytics
from cv.zones import Zone, ZoneAnalyzer, ZoneSnapshot


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class FakeDetector(PersonDetector):
    def __init__(self, scripted: dict[int, list[Detection]] | None = None) -> None:
        self._scripted = scripted or {}
        self._call_count = 0

    def detect(self, frame: np.ndarray) -> list[Detection]:
        self._call_count += 1
        return list(self._scripted.get(self._call_count - 1, []))

    def close(self) -> None:
        return None


def _det(cx: float, cy: float, w: float = 20, h: float = 40) -> Detection:
    return Detection(
        bbox=(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2),
        confidence=0.9,
    )


def _frame(w: int = 640, h: int = 480) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


def _zone_snapshot(
    zone_id: str = "z",
    name: str = "Z",
    people_count: int = 0,
    occupancy: str = "LOW",
    avg_speed: float = 0.0,
    direction: str = "STATIONARY",
    stationary_pct: float = 100.0,
    capacity: int = 10,
) -> ZoneSnapshot:
    return ZoneSnapshot(
        zone_id=zone_id,
        name=name,
        people_count=people_count,
        track_ids=list(range(people_count)),
        relative_density=min(1.0, people_count / max(1, capacity)),
        occupancy=occupancy,
        average_speed_px_per_frame=avg_speed,
        dominant_direction=direction,
        stationary_percentage=stationary_pct,
        capacity=capacity,
    )


def _cfg(**overrides) -> CVConfig:
    defaults = dict(
        tracker_backend="iou",
        show_visualization=False,
        save_json=False,
        analytics_enabled=True,
        match_iou_threshold=0.3,
        track_buffer=10,
        motion_history_len=6,
        stationary_speed_threshold=1.0,
        exit_grace_frames=5,
        bottleneck_enabled=True,
        bottleneck_threshold=0.50,
        bottleneck_low_speed_threshold=1.0,
        bottleneck_density_increase_threshold=0.10,
        bottleneck_directional_fraction_threshold=0.60,
        bottleneck_density_history_window=10,
    )
    defaults.update(overrides)
    return CVConfig(**defaults)


def _pipeline(scripted, *, zones=None, **cfg_overrides):
    cfg = _cfg(**cfg_overrides)
    detector = FakeDetector(scripted)
    pipeline = CrowdSafePipeline(config=cfg, detector=detector, tracker=IoUTracker(cfg))
    if zones:
        pipeline.analytics.zone_analyzer = ZoneAnalyzer(zones, default_capacity=10)
    return pipeline


# ---------------------------------------------------------------------------
# 1. Low-density zone → no bottleneck
# ---------------------------------------------------------------------------

class TestLowDensityNoBottleneck:
    def test_empty_zone_no_bottleneck(self):
        analyzer = BottleneckAnalyzer(_cfg())
        zs = _zone_snapshot(people_count=0, occupancy="LOW", avg_speed=0.0)
        results = analyzer.analyze_zones([zs])
        assert results[0].bottleneck is False
        assert results[0].bottleneck_score == 0.0
        assert results[0].bottleneck_reasons == []

    def test_few_people_no_bottleneck(self):
        analyzer = BottleneckAnalyzer(_cfg())
        zs = _zone_snapshot(
            people_count=3, occupancy="LOW", avg_speed=3.0,
            direction="E", stationary_pct=70.0, capacity=10,
        )
        results = analyzer.analyze_zones([zs])
        assert results[0].bottleneck is False
        assert results[0].bottleneck_score == 0.0
        assert results[0].bottleneck_reasons == []


# ---------------------------------------------------------------------------
# 2. High density but normal movement → verify behavior
# ---------------------------------------------------------------------------

class TestHighDensityNormalMovement:
    def test_high_density_good_speed_no_bottleneck(self):
        analyzer = BottleneckAnalyzer(_cfg())
        zs = _zone_snapshot(
            people_count=8, occupancy="HIGH", avg_speed=5.0,
            direction="E", stationary_pct=50.0, capacity=10,
        )
        results = analyzer.analyze_zones([zs])
        snap = results[0]
        # Only HIGH_DENSITY triggers (0.35) — below 0.50 threshold
        assert snap.bottleneck is False
        assert snap.bottleneck_score == pytest.approx(0.35, abs=0.01)
        assert "HIGH_DENSITY" in snap.bottleneck_reasons
        assert "LOW_SPEED" not in snap.bottleneck_reasons
        assert "DIRECTIONAL_CONCENTRATION" not in snap.bottleneck_reasons


# ---------------------------------------------------------------------------
# 3. High density + low speed → bottleneck
# ---------------------------------------------------------------------------

class TestHighDensityLowSpeed:
    def test_bottleneck_detected(self):
        analyzer = BottleneckAnalyzer(_cfg())
        zs = _zone_snapshot(
            people_count=8, occupancy="HIGH", avg_speed=0.3,
            direction="E", stationary_pct=70.0, capacity=10,
        )
        results = analyzer.analyze_zones([zs])
        snap = results[0]
        # HIGH_DENSITY (0.35) + LOW_SPEED (0.25) = 0.60 → bottleneck
        assert snap.bottleneck is True
        assert snap.bottleneck_score == pytest.approx(0.60, abs=0.01)
        assert "HIGH_DENSITY" in snap.bottleneck_reasons
        assert "LOW_SPEED" in snap.bottleneck_reasons

    def test_high_density_low_speed_directional(self):
        analyzer = BottleneckAnalyzer(_cfg())
        zs = _zone_snapshot(
            people_count=8, occupancy="HIGH", avg_speed=0.3,
            direction="E", stationary_pct=30.0, capacity=10,
        )
        results = analyzer.analyze_zones([zs])
        snap = results[0]
        # HIGH_DENSITY (0.35) + LOW_SPEED (0.25) + DIRECTIONAL (0.15) = 0.75
        assert snap.bottleneck is True
        assert snap.bottleneck_score == pytest.approx(0.75, abs=0.01)
        assert len(snap.bottleneck_reasons) == 3


# ---------------------------------------------------------------------------
# 4. Increasing density + low speed → stronger bottleneck
# ---------------------------------------------------------------------------

class TestIncreasingDensity:
    def test_density_increasing_triggers(self):
        analyzer = BottleneckAnalyzer(_cfg())
        # Feed low density first, then high density
        for _ in range(3):
            analyzer.analyze_zones([_zone_snapshot(
                people_count=2, occupancy="LOW", avg_speed=0.3,
                direction="STATIONARY", stationary_pct=100.0, capacity=10,
            )])
        # Now feed higher density
        for _ in range(3):
            results = analyzer.analyze_zones([_zone_snapshot(
                people_count=8, occupancy="HIGH", avg_speed=0.3,
                direction="E", stationary_pct=70.0, capacity=10,
            )])
        snap = results[0]
        assert "DENSITY_INCREASING" in snap.bottleneck_reasons
        assert snap.bottleneck is True

    def test_density_not_increasing(self):
        analyzer = BottleneckAnalyzer(_cfg())
        # Constant high density — no increase
        for _ in range(6):
            results = analyzer.analyze_zones([_zone_snapshot(
                people_count=8, occupancy="HIGH", avg_speed=0.3,
                direction="E", stationary_pct=70.0, capacity=10,
            )])
        snap = results[0]
        assert "DENSITY_INCREASING" not in snap.bottleneck_reasons


# ---------------------------------------------------------------------------
# 5. Score remains between 0 and 1
# ---------------------------------------------------------------------------

class TestScoreClamping:
    def test_score_always_in_range(self):
        analyzer = BottleneckAnalyzer(_cfg())
        scenarios = [
            _zone_snapshot(people_count=0, occupancy="LOW"),
            _zone_snapshot(people_count=10, occupancy="HIGH", avg_speed=0.1,
                           direction="E", stationary_pct=20.0),
            _zone_snapshot(people_count=5, occupancy="MEDIUM", avg_speed=0.5,
                           direction="W", stationary_pct=40.0),
        ]
        for zs in scenarios:
            results = analyzer.analyze_zones([zs])
            snap = results[0]
            assert 0.0 <= snap.bottleneck_score <= 1.0

    def test_all_indicators_max_score(self):
        analyzer = BottleneckAnalyzer(_cfg())
        # Build up density history first
        for _ in range(3):
            analyzer.analyze_zones([_zone_snapshot(
                people_count=1, occupancy="LOW", avg_speed=5.0,
            )])
        zs = _zone_snapshot(
            people_count=10, occupancy="HIGH", avg_speed=0.1,
            direction="E", stationary_pct=30.0, capacity=10,
        )
        results = analyzer.analyze_zones([zs])
        snap = results[0]
        # All 4 indicators: 0.35 + 0.25 + 0.25 + 0.15 = 1.0
        assert snap.bottleneck_score == pytest.approx(1.0, abs=0.01)
        assert len(snap.bottleneck_reasons) == 4


# ---------------------------------------------------------------------------
# 6. Reasons are correctly reported
# ---------------------------------------------------------------------------

class TestReasons:
    def test_only_high_density_reason(self):
        analyzer = BottleneckAnalyzer(_cfg())
        zs = _zone_snapshot(
            people_count=8, occupancy="HIGH", avg_speed=5.0,
            direction="E", stationary_pct=50.0, capacity=10,
        )
        results = analyzer.analyze_zones([zs])
        assert results[0].bottleneck_reasons == ["HIGH_DENSITY"]

    def test_only_low_speed_reason(self):
        analyzer = BottleneckAnalyzer(_cfg())
        zs = _zone_snapshot(
            people_count=5, occupancy="MEDIUM", avg_speed=0.3,
            direction="STATIONARY", stationary_pct=80.0, capacity=10,
        )
        results = analyzer.analyze_zones([zs])
        reasons = results[0].bottleneck_reasons
        assert "LOW_SPEED" in reasons
        assert "HIGH_DENSITY" not in reasons

    def test_directional_concentration_reason(self):
        analyzer = BottleneckAnalyzer(_cfg())
        zs = _zone_snapshot(
            people_count=6, occupancy="MEDIUM", avg_speed=2.0,
            direction="E", stationary_pct=30.0, capacity=10,
        )
        results = analyzer.analyze_zones([zs])
        reasons = results[0].bottleneck_reasons
        assert "DIRECTIONAL_CONCENTRATION" in reasons

    def test_directional_not_triggered_when_mostly_stationary(self):
        analyzer = BottleneckAnalyzer(_cfg())
        zs = _zone_snapshot(
            people_count=6, occupancy="MEDIUM", avg_speed=0.5,
            direction="E", stationary_pct=80.0, capacity=10,
        )
        results = analyzer.analyze_zones([zs])
        reasons = results[0].bottleneck_reasons
        assert "DIRECTIONAL_CONCENTRATION" not in reasons


# ---------------------------------------------------------------------------
# 7. Empty zone
# ---------------------------------------------------------------------------

class TestEmptyZone:
    def test_empty_zone_all_zeros(self):
        analyzer = BottleneckAnalyzer(_cfg())
        zs = _zone_snapshot(people_count=0, occupancy="LOW", capacity=10)
        results = analyzer.analyze_zones([zs])
        snap = results[0]
        assert snap.bottleneck is False
        assert snap.bottleneck_score == 0.0
        assert snap.bottleneck_reasons == []
        assert snap.people_count == 0

    def test_empty_zone_from_pipeline(self):
        zones = [Zone.from_rect("z", "Z", 0, 0, 640, 480, capacity=10)]
        pipeline = _pipeline({}, zones=zones)
        result = pipeline.process_frame(_frame(), frame_id=0)
        bn = result.analytics.bottlenecks[0]
        assert bn.bottleneck is False
        assert bn.bottleneck_score == 0.0


# ---------------------------------------------------------------------------
# 8. Multiple zones
# ---------------------------------------------------------------------------

class TestMultipleZones:
    def test_mixed_zones(self):
        zones = [
            Zone.from_rect("busy", "Busy", 0, 0, 300, 480, capacity=5),
            Zone.from_rect("calm", "Calm", 300, 0, 640, 480, capacity=20),
        ]
        scripted = {
            i: [_det(cx=150, cy=200), _det(cx=180, cy=200), _det(cx=120, cy=200),
                _det(cx=160, cy=200), _det(cx=140, cy=200)]
            for i in range(6)
        }
        # Busy zone: 5 people in capacity 5 → HIGH density, stationary
        # Calm zone: 0 people → LOW density
        pipeline = _pipeline(scripted, zones=zones)
        for i in range(6):
            result = pipeline.process_frame(_frame(), frame_id=i)

        bottlenecks = {b.zone_id: b for b in result.analytics.bottlenecks}
        # Busy zone has 5 people in capacity 5 → density 1.0 → HIGH
        busy = bottlenecks["busy"]
        calm = bottlenecks["calm"]
        assert busy.people_count == 5
        assert calm.people_count == 0
        assert calm.bottleneck is False
        # Busy zone bottleneck depends on speed (stationary = low speed)
        assert busy.bottleneck_score > 0.0

    def test_independent_zone_bottleneck_scores(self):
        analyzer = BottleneckAnalyzer(_cfg())
        zs1 = _zone_snapshot(
            zone_id="a", name="A", people_count=8, occupancy="HIGH",
            avg_speed=0.2, direction="E", stationary_pct=70.0, capacity=10,
        )
        zs2 = _zone_snapshot(
            zone_id="b", name="B", people_count=2, occupancy="LOW",
            avg_speed=5.0, direction="E", stationary_pct=20.0, capacity=10,
        )
        results = analyzer.analyze_zones([zs1, zs2])
        by_id = {r.zone_id: r for r in results}
        assert by_id["a"].bottleneck is True
        assert by_id["b"].bottleneck is False


# ---------------------------------------------------------------------------
# 9. Multi-camera isolation
# ---------------------------------------------------------------------------

class TestMultiCameraIsolation:
    def test_bottleneck_state_independent_per_pipeline(self):
        zones = [Zone.from_rect("z", "Z", 0, 0, 640, 480, capacity=10)]

        # Cam1: builds up density history then gets crowded + slow
        cam1_scripted = {
            i: [_det(cx=100 + i * 10, cy=200)] for i in range(3)
        }
        cam1_scripted.update({
            i: [_det(cx=50 + i * 5, cy=200) for _ in range(8)]
            for i in range(3, 8)
        })
        cam1 = _pipeline(cam1_scripted, zones=zones)

        # Cam2: always low density
        cam2_scripted = {i: [_det(cx=400, cy=200)] for i in range(8)}
        cam2 = _pipeline(cam2_scripted, zones=zones)

        for i in range(8):
            r1 = cam1.process_frame(_frame(), frame_id=i)
            r2 = cam2.process_frame(_frame(), frame_id=i)

        bn1 = r1.analytics.bottlenecks[0]
        bn2 = r2.analytics.bottlenecks[0]

        # Cam1 bottleneck score should be higher than Cam2
        assert bn1.bottleneck_score > bn2.bottleneck_score
        # Cam2 has only 1 person → low density → no bottleneck
        assert bn2.bottleneck is False

    def test_reset_clears_bottleneck_state(self):
        analyzer = BottleneckAnalyzer(_cfg())
        for _ in range(5):
            analyzer.analyze_zones([_zone_snapshot(
                people_count=2, occupancy="LOW", avg_speed=3.0,
            )])
        assert len(analyzer._density_history) > 0

        analyzer.reset()
        assert len(analyzer._density_history) == 0


# ---------------------------------------------------------------------------
# 10. Sequential live-frame behavior
# ---------------------------------------------------------------------------

class TestSequentialLiveFrame:
    def test_bottleneck_appears_after_crowding(self):
        zones = [Zone.from_rect("z", "Z", 0, 0, 640, 480, capacity=5)]
        scripted = {
            0: [_det(cx=100, cy=200)],
            1: [_det(cx=110, cy=200)],
            2: [_det(cx=120, cy=200)],
            3: [_det(cx=100, cy=200), _det(cx=150, cy=200), _det(cx=200, cy=200),
                _det(cx=250, cy=200), _det(cx=300, cy=200)],
            4: [_det(cx=100, cy=200), _det(cx=150, cy=200), _det(cx=200, cy=200),
                _det(cx=250, cy=200), _det(cx=300, cy=200)],
        }
        pipeline = _pipeline(scripted, zones=zones)

        scores = []
        for i in range(5):
            result = pipeline.process_frame(_frame(), frame_id=i)
            bn = result.analytics.bottlenecks[0]
            scores.append(bn.bottleneck_score)

        # Early frames: 1 person, low density → low score
        # (single stationary person may trigger LOW_SPEED at 0.25)
        assert scores[0] <= 0.30
        assert scores[1] <= 0.30
        # Later frames: 5 people in capacity-5 zone → HIGH density + stationary → high score
        assert scores[4] > scores[0]
        assert scores[4] >= 0.50

    def test_bottleneck_resolves_when_crowd_clears(self):
        zones = [Zone.from_rect("z", "Z", 0, 0, 640, 480, capacity=5)]
        scripted = {
            0: [_det(cx=100, cy=200), _det(cx=150, cy=200), _det(cx=200, cy=200),
                _det(cx=250, cy=200), _det(cx=300, cy=200)],
            1: [_det(cx=100, cy=200), _det(cx=150, cy=200), _det(cx=200, cy=200),
                _det(cx=250, cy=200), _det(cx=300, cy=200)],
            # Frame 2: crowd leaves
            2: [_det(cx=300, cy=200)],
            3: [_det(cx=300, cy=200)],
        }
        pipeline = _pipeline(scripted, zones=zones)

        results = []
        for i in range(4):
            result = pipeline.process_frame(_frame(), frame_id=i)
            results.append(result)

        bn_early = results[0].analytics.bottlenecks[0]
        bn_late = results[3].analytics.bottlenecks[0]
        # Score should decrease when crowd clears
        assert bn_late.bottleneck_score < bn_early.bottleneck_score

    def test_bottleneck_in_result_to_dict(self):
        zones = [Zone.from_rect("z", "Z", 0, 0, 640, 480, capacity=5)]
        scripted = {
            0: [_det(cx=100, cy=200), _det(cx=150, cy=200), _det(cx=200, cy=200),
                _det(cx=250, cy=200), _det(cx=300, cy=200)],
        }
        pipeline = _pipeline(scripted, zones=zones)
        result = pipeline.process_frame(_frame(), frame_id=0)

        payload = result.to_dict()
        assert "bottlenecks" in payload["analytics"]
        bn_list = payload["analytics"]["bottlenecks"]
        assert len(bn_list) == 1
        assert "bottleneck" in bn_list[0]
        assert "bottleneck_score" in bn_list[0]
        assert "bottleneck_reasons" in bn_list[0]

        # Verify JSON serializable
        serialized = json.dumps(payload)
        assert len(serialized) > 0


# ---------------------------------------------------------------------------
# 11. Reset clears bottleneck state
# ---------------------------------------------------------------------------

class TestResetClearsState:
    def test_analytics_reset_clears_bottleneck_history(self):
        zones = [Zone.from_rect("z", "Z", 0, 0, 640, 480, capacity=10)]
        scripted = {
            i: [_det(cx=300, cy=200) for _ in range(8)]
            for i in range(5)
        }
        pipeline = _pipeline(scripted, zones=zones)
        for i in range(5):
            pipeline.process_frame(_frame(), frame_id=i)

        # Bottleneck analyzer should have density history
        assert len(pipeline.analytics.bottleneck_analyzer._density_history) > 0

        pipeline.reset()

        # After reset, density history is cleared
        assert len(pipeline.analytics.bottleneck_analyzer._density_history) == 0


# ---------------------------------------------------------------------------
# 12. BottleneckAnalyzer standalone
# ---------------------------------------------------------------------------

class TestBottleneckAnalyzerStandalone:
    def test_disabled_analyzer_always_returns_no_bottleneck(self):
        analyzer = BottleneckAnalyzer(_cfg(bottleneck_enabled=False))
        zs = _zone_snapshot(
            people_count=10, occupancy="HIGH", avg_speed=0.1,
            direction="E", stationary_pct=30.0, capacity=10,
        )
        results = analyzer.analyze_zones([zs])
        assert results[0].bottleneck is False
        assert results[0].bottleneck_score == 0.0
        assert results[0].bottleneck_reasons == []

    def test_custom_thresholds(self):
        # Very strict threshold → bottleneck even with just HIGH_DENSITY
        cfg = _cfg(bottleneck_threshold=0.30)
        analyzer = BottleneckAnalyzer(cfg)
        zs = _zone_snapshot(
            people_count=8, occupancy="HIGH", avg_speed=5.0,
            direction="E", stationary_pct=30.0, capacity=10,
        )
        results = analyzer.analyze_zones([zs])
        # HIGH_DENSITY (0.35) >= 0.30 → bottleneck
        assert results[0].bottleneck is True

    def test_snapshot_to_dict(self):
        snap = BottleneckSnapshot(
            zone_id="exit_A",
            name="Exit A",
            bottleneck=True,
            bottleneck_score=0.81,
            bottleneck_reasons=["HIGH_DENSITY", "LOW_SPEED", "DENSITY_INCREASING"],
            people_count=48,
            occupancy="HIGH",
            average_speed_px_per_frame=0.42,
            dominant_direction="E",
            capacity=50,
        )
        d = snap.to_dict()
        assert d["zone_id"] == "exit_A"
        assert d["bottleneck"] is True
        assert d["bottleneck_score"] == 0.81
        assert len(d["bottleneck_reasons"]) == 3
        assert d["people_count"] == 48
        assert d["capacity"] == 50
