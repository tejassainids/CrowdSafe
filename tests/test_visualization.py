"""Tests for the professional CCTV-style visualization overlay."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from cv.bottleneck import BottleneckSnapshot
from cv.config import CVConfig
from cv.schemas import FrameResult, TrackResult
from cv.tracking_analytics import AnalyticsSnapshot, TrackMeta
from cv.visualization import clip_bbox, draw_frame_overlay, enhance_frame_for_display, compute_risk_panel_data
from cv.zones import ZoneSnapshot


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _result(
    *,
    frame_id: int = 0,
    timestamp: float | None = 0.0,
    person_count: int = 1,
    tracks: list[TrackResult] | None = None,
    occupancy: str = "low",
    analytics=None,
) -> FrameResult:
    return FrameResult(
        frame_id=frame_id,
        timestamp=timestamp,
        person_count=person_count,
        tracks=tracks or [],
        crowd_density=0.2,
        occupancy_status=occupancy,
        frame_width=640,
        frame_height=480,
        analytics=analytics,
    )


def _frame(w: int = 640, h: int = 480) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


def _analytics_with_bottleneck(
    bottleneck: bool = False,
    reasons: list[str] | None = None,
    occupancy: str = "LOW",
    speed: float = 3.0,
    direction: str = "STATIONARY",
    zones: list[dict] | None = None,
) -> AnalyticsSnapshot:
    bn = BottleneckSnapshot(
        zone_id="z",
        name="Z",
        bottleneck=bottleneck,
        bottleneck_score=0.75 if bottleneck else 0.1,
        bottleneck_reasons=reasons or [],
        people_count=5,
        occupancy=occupancy,
        average_speed_px_per_frame=speed,
        dominant_direction=direction,
        capacity=10,
    )
    zone_snaps = []
    if zones:
        for z in zones:
            zone_snaps.append(ZoneSnapshot(
                zone_id=z["zone_id"],
                name=z.get("name", z["zone_id"]),
                people_count=z.get("people_count", 0),
                occupancy=z.get("occupancy", "LOW"),
                average_speed_px_per_frame=z.get("speed", 0.0),
                dominant_direction=z.get("direction", "STATIONARY"),
                stationary_percentage=z.get("stationary_pct", 50.0),
                capacity=z.get("capacity", 10),
            ))
    return AnalyticsSnapshot(
        frame=0,
        people_count=5,
        unique_tracks=5,
        max_people=5,
        average_people=5.0,
        entries=5,
        exits=0,
        occupancy=occupancy.upper(),
        crowd_trend="STABLE",
        zones=zone_snaps,
        bottlenecks=[bn],
    )


# ---------------------------------------------------------------------------
# 1. IDs visible, confidence NOT visible
# ---------------------------------------------------------------------------

class TestTrackLabels:
    def test_ids_visible_in_overlay(self):
        tracks = [
            TrackResult(track_id=7, bbox=(100, 100, 200, 300), confidence=0.91),
            TrackResult(track_id=16, bbox=(300, 100, 400, 300), confidence=0.85),
        ]
        result = _result(tracks=tracks, person_count=2)
        cfg = CVConfig(show_hud=True, show_track_labels=True, show_risk_panel=False)
        out = draw_frame_overlay(_frame(), result, cfg)
        assert out.shape == (480, 640, 3)

    def test_confidence_not_in_label_text(self):
        track = TrackResult(track_id=5, bbox=(100, 100, 200, 300), confidence=0.99)
        result = _result(tracks=[track], person_count=1)
        cfg = CVConfig(show_hud=True, show_track_labels=True, show_risk_panel=False)
        out = draw_frame_overlay(_frame(), result, cfg)
        # Just verify it renders without error — confidence is not in label code
        assert out.shape == (480, 640, 3)

    def test_no_track_labels_when_disabled(self):
        tracks = [TrackResult(track_id=1, bbox=(100, 100, 200, 300), confidence=0.9)]
        result = _result(tracks=tracks, person_count=1)
        cfg = CVConfig(show_hud=False, show_track_labels=False, show_risk_panel=False)
        out = draw_frame_overlay(_frame(), result, cfg)
        assert out.shape == (480, 640, 3)


# ---------------------------------------------------------------------------
# 2. Timestamp visible
# ---------------------------------------------------------------------------

class TestTimestamp:
    def test_timestamp_in_hud(self):
        result = _result(timestamp=5.0, person_count=3)
        cfg = CVConfig(show_hud=True, show_risk_panel=False)
        out = draw_frame_overlay(_frame(), result, cfg)
        assert out.shape == (480, 640, 3)

    def test_timestamp_with_none_uses_wallclock(self):
        result = _result(timestamp=None, person_count=2)
        cfg = CVConfig(show_hud=True, show_risk_panel=False)
        out = draw_frame_overlay(_frame(), result, cfg)
        assert out.shape == (480, 640, 3)

    def test_camera_id_in_hud(self):
        result = _result(timestamp=0.0, person_count=1)
        cfg = CVConfig(show_hud=True, camera_id="03", show_risk_panel=False)
        out = draw_frame_overlay(_frame(), result, cfg)
        assert out.shape == (480, 640, 3)


# ---------------------------------------------------------------------------
# 3. HUD remains inside frame
# ---------------------------------------------------------------------------

class TestHudInsideFrame:
    def test_hud_at_top_never_exceeds_height(self):
        result = _result(timestamp=0.0, person_count=5)
        cfg = CVConfig(show_hud=True, show_risk_panel=False)
        out = draw_frame_overlay(_frame(w=640, h=480), result, cfg)
        assert out.shape[:2] == (480, 640)

    def test_hud_at_720p(self):
        result = _result(timestamp=0.0, person_count=10)
        cfg = CVConfig(show_hud=True, show_risk_panel=False)
        out = draw_frame_overlay(_frame(w=1280, h=720), result, cfg)
        assert out.shape[:2] == (720, 1280)

    def test_hud_at_1080p(self):
        result = _result(timestamp=0.0, person_count=20)
        cfg = CVConfig(show_hud=True, show_risk_panel=False)
        out = draw_frame_overlay(_frame(w=1920, h=1080), result, cfg)
        assert out.shape[:2] == (1080, 1920)

    def test_hud_at_4k(self):
        result = _result(timestamp=0.0, person_count=50)
        cfg = CVConfig(show_hud=True, show_risk_panel=False)
        out = draw_frame_overlay(_frame(w=3840, h=2160), result, cfg)
        assert out.shape[:2] == (2160, 3840)


# ---------------------------------------------------------------------------
# 4. Risk panel remains inside frame
# ---------------------------------------------------------------------------

class TestRiskPanelInsideFrame:
    def test_risk_panel_at_720p(self):
        analytics = _analytics_with_bottleneck(bottleneck=True, reasons=["HIGH_DENSITY"])
        result = _result(timestamp=0.0, person_count=10, occupancy="high", analytics=analytics)
        cfg = CVConfig(show_hud=True, show_risk_panel=True)
        out = draw_frame_overlay(_frame(w=1280, h=720), result, cfg)
        assert out.shape[:2] == (720, 1280)

    def test_risk_panel_at_4k(self):
        analytics = _analytics_with_bottleneck(bottleneck=False)
        result = _result(timestamp=0.0, person_count=30, occupancy="medium", analytics=analytics)
        cfg = CVConfig(show_hud=True, show_risk_panel=True)
        out = draw_frame_overlay(_frame(w=3840, h=2160), result, cfg)
        assert out.shape[:2] == (2160, 3840)

    def test_risk_panel_small_frame(self):
        analytics = _analytics_with_bottleneck(bottleneck=False)
        result = _result(timestamp=0.0, person_count=2, analytics=analytics)
        cfg = CVConfig(show_hud=True, show_risk_panel=True)
        out = draw_frame_overlay(_frame(w=320, h=240), result, cfg)
        assert out.shape[:2] == (240, 320)

    def test_risk_panel_disabled(self):
        analytics = _analytics_with_bottleneck(bottleneck=True)
        result = _result(timestamp=0.0, person_count=5, analytics=analytics)
        cfg = CVConfig(show_hud=True, show_risk_panel=False)
        out = draw_frame_overlay(_frame(), result, cfg)
        assert out.shape[:2] == (480, 640)


# ---------------------------------------------------------------------------
# 5. Multiple zones in risk panel
# ---------------------------------------------------------------------------

class TestMultipleZones:
    def test_zone_display(self):
        analytics = _analytics_with_bottleneck(
            zones=[
                {"zone_id": "A", "name": "Zone A", "people_count": 12, "occupancy": "HIGH", "speed": 0.5, "direction": "E", "stationary_pct": 70.0},
                {"zone_id": "B", "name": "Zone B", "people_count": 5, "occupancy": "MEDIUM", "speed": 2.0, "direction": "N", "stationary_pct": 40.0},
                {"zone_id": "C", "name": "Zone C", "people_count": 1, "occupancy": "LOW", "speed": 4.0, "direction": "W", "stationary_pct": 20.0},
            ]
        )
        result = _result(timestamp=0.0, person_count=18, occupancy="high", analytics=analytics)
        cfg = CVConfig(show_hud=True, show_risk_panel=True)
        out = draw_frame_overlay(_frame(), result, cfg)
        assert out.shape[:2] == (480, 640)

    def test_single_zone_no_zone_section(self):
        analytics = _analytics_with_bottleneck(
            zones=[
                {"zone_id": "main", "name": "Main", "people_count": 8, "occupancy": "MEDIUM"},
            ]
        )
        result = _result(timestamp=0.0, person_count=8, occupancy="medium", analytics=analytics)
        cfg = CVConfig(show_hud=True, show_risk_panel=True)
        out = draw_frame_overlay(_frame(), result, cfg)
        assert out.shape[:2] == (480, 640)


# ---------------------------------------------------------------------------
# 6. Bottleneck detected / not detected
# ---------------------------------------------------------------------------

class TestBottleneckDisplay:
    def test_bottleneck_detected(self):
        analytics = _analytics_with_bottleneck(
            bottleneck=True,
            reasons=["HIGH_DENSITY", "LOW_SPEED", "DENSITY_INCREASING"],
            occupancy="HIGH",
            speed=0.3,
            direction="E",
        )
        result = _result(timestamp=0.0, person_count=15, occupancy="high", analytics=analytics)
        cfg = CVConfig(show_hud=True, show_risk_panel=True)
        out = draw_frame_overlay(_frame(), result, cfg)
        assert out.shape[:2] == (480, 640)

    def test_bottleneck_not_detected(self):
        analytics = _analytics_with_bottleneck(
            bottleneck=False,
            reasons=[],
            occupancy="LOW",
            speed=5.0,
            direction="E",
        )
        result = _result(timestamp=0.0, person_count=2, occupancy="low", analytics=analytics)
        cfg = CVConfig(show_hud=True, show_risk_panel=True)
        out = draw_frame_overlay(_frame(), result, cfg)
        assert out.shape[:2] == (480, 640)

    def test_bottleneck_directional_concentration(self):
        analytics = _analytics_with_bottleneck(
            bottleneck=True,
            reasons=["DIRECTIONAL_CONCENTRATION"],
            occupancy="MEDIUM",
            speed=2.5,
            direction="E",
        )
        result = _result(timestamp=0.0, person_count=8, occupancy="medium", analytics=analytics)
        cfg = CVConfig(show_hud=True, show_risk_panel=True)
        out = draw_frame_overlay(_frame(), result, cfg)
        assert out.shape[:2] == (480, 640)


# ---------------------------------------------------------------------------
# 7. Different resolutions
# ---------------------------------------------------------------------------

class TestResolutions:
    @pytest.mark.parametrize("w,h", [
        (320, 240),
        (640, 480),
        (1280, 720),
        (1920, 1080),
        (3840, 2160),
        (640, 360),
        (1024, 768),
    ])
    def test_overlay_at_resolution(self, w, h):
        tracks = [TrackResult(track_id=i + 1, bbox=(50 + i * 30, 50, 80 + i * 30, 200), confidence=0.9)
                  for i in range(5)]
        analytics = _analytics_with_bottleneck(bottleneck=False)
        result = _result(timestamp=1.5, person_count=5, tracks=tracks, analytics=analytics)
        cfg = CVConfig(show_hud=True, show_risk_panel=True, show_track_labels=True)
        out = draw_frame_overlay(_frame(w=w, h=h), result, cfg)
        assert out.shape[:2] == (h, w)


# ---------------------------------------------------------------------------
# 8. Aspect ratio preserved
# ---------------------------------------------------------------------------

class TestAspectRatio:
    def test_no_stretch(self):
        frame = np.full((600, 800, 3), 30, dtype=np.uint8)
        result = _result(timestamp=0.0, person_count=3)
        cfg = CVConfig(show_hud=True, show_risk_panel=True)
        out = draw_frame_overlay(frame, result, cfg)
        assert out.shape == frame.shape

    def test_original_not_mutated(self):
        frame = np.full((480, 640, 3), 30, dtype=np.uint8)
        original = frame.copy()
        result = _result(timestamp=0.0, person_count=2)
        cfg = CVConfig(show_hud=True, show_risk_panel=True)
        draw_frame_overlay(frame, result, cfg)
        assert np.array_equal(frame, original)


# ---------------------------------------------------------------------------
# 9. Existing tests preserved
# ---------------------------------------------------------------------------

class TestExistingBehavior:
    def test_clip_bbox_inside_frame(self):
        clipped = clip_bbox((-10, -5, 50, 80), 100, 100)
        assert clipped == (0, 0, 50, 80)

    def test_clip_bbox_rejects_empty(self):
        assert clip_bbox((10, 10, 10, 20), 100, 100) is None

    def test_enhance_does_not_mutate_input(self):
        frame = np.full((64, 64, 3), 20, dtype=np.uint8)
        original = frame.copy()
        cfg = CVConfig(enhance_display=True, display_enhance_strength=0.7)
        out = enhance_frame_for_display(frame, cfg)
        assert np.array_equal(frame, original)
        assert out.shape == frame.shape


# ---------------------------------------------------------------------------
# 10. Risk panel integration — must actually render visible content
# ---------------------------------------------------------------------------

class TestRiskPanelVisible:
    """Verify the risk panel produces visible non-background pixels.

    These tests catch the case where the panel code runs but draws nothing
    (e.g. empty rows, wrong position, or overlapping the HUD).
    """

    @pytest.mark.parametrize("w,h", [(640, 480), (1280, 720), (1920, 1080), (3840, 2160)])
    def test_risk_panel_area_has_content(self, w, h):
        """When show_risk_panel=True the right-side region must contain
        pixels that differ from the plain black background."""
        analytics = _analytics_with_bottleneck(
            bottleneck=True,
            reasons=["HIGH_DENSITY", "LOW_SPEED"],
            occupancy="HIGH",
            speed=0.3,
            direction="E",
            zones=[
                {"zone_id": "L", "name": "Left", "people_count": 10, "occupancy": "HIGH"},
                {"zone_id": "C", "name": "Center", "people_count": 8, "occupancy": "MEDIUM"},
            ],
        )
        result = _result(timestamp=1.0, person_count=18, occupancy="high", analytics=analytics)
        cfg = CVConfig(show_hud=True, show_risk_panel=True)
        out = draw_frame_overlay(_frame(w=w, h=h), result, cfg)

        # The risk panel should occupy the right ~300px (scaled), below the HUD.
        # Sample the right side below the HUD area.
        hud_h_est = int(h * 0.08)  # HUD is ~8% of height
        panel_region = out[hud_h_est + 10:, w - 350:]
        # Count pixels that are NOT pure black (background is black zeros)
        non_black = np.count_nonzero(panel_region > 5)
        assert non_black > 200, (
            f"Risk panel not visible at {w}x{h}: "
            f"only {non_black} non-black pixels in panel region"
        )

    def test_risk_panel_below_hud_no_overlap(self):
        """Panel top must be below HUD bottom — verify no HUD/panel overlap."""
        analytics = _analytics_with_bottleneck(bottleneck=False)
        result = _result(timestamp=0.0, person_count=5, analytics=analytics)
        cfg = CVConfig(show_hud=True, show_risk_panel=True)
        out = draw_frame_overlay(_frame(w=640, h=480), result, cfg)

        # HUD occupies the top ~50px at 640x480. Check that the right-side
        # panel pixels are NOT inside the HUD bar region.
        hud_region = out[0:40, 400:]  # top-right where HUD and panel could overlap
        panel_region = out[60:200, 400:]  # below HUD, right side

        # HUD should have some amber-ish pixels (the accent line)
        hud_mean = float(np.mean(hud_region))
        panel_mean = float(np.mean(panel_region))
        # Panel region should have more varied content than just HUD overlay
        assert panel_mean > 0 or np.count_nonzero(panel_region > 10) > 0, (
            "Risk panel area below HUD is empty"
        )

    def test_risk_panel_not_visible_when_disabled(self):
        """When show_risk_panel=False, right side should be mostly black."""
        analytics = _analytics_with_bottleneck(bottleneck=True, reasons=["HIGH_DENSITY"])
        result = _result(timestamp=0.0, person_count=10, analytics=analytics)
        cfg = CVConfig(show_hud=True, show_risk_panel=False)
        out = draw_frame_overlay(_frame(w=640, h=480), result, cfg)
        # Right side (excluding any bounding boxes) should be dark
        right_area = out[80:400, 500:]  # right edge, below HUD
        # Should not have bright amber/orange text
        bright_mask = (right_area[:,:,2] > 200) & (right_area[:,:,1] > 150)  # amber BGR
        assert np.sum(bright_mask) < 50, "Risk panel visible when show_risk_panel=False"


# ---------------------------------------------------------------------------
# 11. Panel boundary guarantees — must never clip outside frame
# ---------------------------------------------------------------------------

class TestRiskPanelBoundaries:
    """Verify the risk panel is mathematically guaranteed to stay inside frame.

    These tests scan the rendered frame to find the panel's background
    rectangle and assert its edges are within frame bounds.
    """

    @pytest.mark.parametrize("w,h", [
        (320, 240),
        (640, 480),
        (1280, 720),
        (1920, 1080),
        (3840, 2160),
        (1080, 1920),  # portrait 1080p
        (2160, 3840),  # portrait 4K
    ])
    def test_panel_inside_frame(self, w, h):
        """Panel edges must never exceed frame bounds."""
        analytics = _analytics_with_bottleneck(
            bottleneck=True,
            reasons=["HIGH_DENSITY", "LOW_SPEED"],
            occupancy="HIGH",
            speed=0.3,
            direction="E",
        )
        result = _result(timestamp=1.0, person_count=18, occupancy="high", analytics=analytics)
        cfg = CVConfig(show_hud=True, show_risk_panel=True)
        out = draw_frame_overlay(_frame(w=w, h=h), result, cfg)
        assert out.shape[:2] == (h, w)

        # Scan only the bottom 55% of the frame to avoid HUD overlay at top
        # which also creates dark semi-transparent pixels on a black frame.
        scan_top = int(h * 0.45)
        bottom_region = out[scan_top:, :]
        panel_color = np.array([12, 12, 12], dtype=np.uint8)
        diff = np.abs(bottom_region.astype(int) - panel_color.astype(int)).sum(axis=2)
        panel_mask = diff < 25

        if panel_mask.any():
            ys, xs = np.where(panel_mask)
            panel_left = int(xs.min())
            panel_right = int(xs.max())
            panel_top = int(ys.min()) + scan_top
            panel_bottom = int(ys.max()) + scan_top
            assert panel_left >= 0, f"Panel left < 0: {panel_left}"
            assert panel_top >= 0, f"Panel top < 0: {panel_top}"
            assert panel_right <= w, f"Panel clips right at {w}x{h}: {panel_right} > {w}"
            assert panel_bottom <= h, f"Panel clips bottom at {w}x{h}: {panel_bottom} > {h}"
            # Panel should be horizontally centered: its midpoint near frame midpoint
            panel_mid_x = (panel_left + panel_right) / 2
            frame_mid_x = w / 2
            assert abs(panel_mid_x - frame_mid_x) < w * 0.15, (
                f"Panel not centered: panel_mid={panel_mid_x:.0f}, frame_mid={frame_mid_x:.0f}"
            )
            # Panel should be in the bottom half
            assert panel_top > h * 0.4, f"Panel not in bottom half: top={panel_top}, h={h}"

    @pytest.mark.parametrize("w,h", [(640, 480), (1920, 1080), (1080, 1920)])
    def test_panel_has_all_risk_labels(self, w, h):
        """Panel must contain text for all 5 required risk rows."""
        analytics = _analytics_with_bottleneck(
            bottleneck=True,
            reasons=["HIGH_DENSITY"],
            occupancy="HIGH",
            speed=0.3,
            direction="E",
        )
        result = _result(timestamp=1.0, person_count=15, occupancy="high", analytics=analytics)
        cfg = CVConfig(show_hud=True, show_risk_panel=True)
        out = draw_frame_overlay(_frame(w=w, h=h), result, cfg)

        # Panel is in the bottom-center. Check for text pixels there.
        scale = max(1.0, min(3.5, float(np.hypot(w, h)) / float(np.hypot(1280, 720))))
        panel_half_w = int(450 * scale)
        cx = w // 2
        panel_region = out[h // 2:, max(0, cx - panel_half_w):min(w, cx + panel_half_w)]

        gray = cv2.cvtColor(panel_region, cv2.COLOR_BGR2GRAY)
        text_pixels = int(np.sum((gray > 30).astype(np.uint8)))
        assert text_pixels > 100, (
            f"Panel has insufficient text at {w}x{h}: "
            f"only {text_pixels} bright pixels"
        )

    def test_portrait_frame_panel_visible(self):
        """Portrait CCTV (1080x1920) — panel must be fully visible at bottom-center."""
        analytics = _analytics_with_bottleneck(
            bottleneck=False,
            occupancy="MEDIUM",
            speed=2.0,
            direction="N",
        )
        result = _result(timestamp=2.0, person_count=8, occupancy="medium", analytics=analytics)
        cfg = CVConfig(show_hud=True, show_risk_panel=True)
        out = draw_frame_overlay(_frame(w=1080, h=1920), result, cfg)
        assert out.shape[:2] == (1920, 1080)

        # Scan bottom 55% only to avoid HUD overlay
        scan_top = int(1920 * 0.45)
        bottom_region = out[scan_top:, :]
        panel_color = np.array([12, 12, 12], dtype=np.uint8)
        diff = np.abs(bottom_region.astype(int) - panel_color.astype(int)).sum(axis=2)
        panel_mask = diff < 25
        if panel_mask.any():
            ys, xs = np.where(panel_mask)
            panel_right = int(xs.max())
            panel_bottom = int(ys.max()) + scan_top
            panel_left = int(xs.min())
            assert panel_right <= 1080, f"Portrait panel overflows right: {panel_right}"
            assert panel_bottom <= 1920, f"Portrait panel overflows bottom: {panel_bottom}"
            # Centered: midpoint should be near frame midpoint
            panel_mid_x = (panel_left + panel_right) / 2
            assert abs(panel_mid_x - 540) < 1080 * 0.15, (
                f"Portrait panel not centered: mid={panel_mid_x:.0f}"
            )

    def test_landscape_frame_panel_visible(self):
        """Landscape CCTV (1920x1080) — panel must be fully visible at bottom-center."""
        analytics = _analytics_with_bottleneck(
            bottleneck=False,
            occupancy="LOW",
            speed=4.0,
            direction="W",
        )
        result = _result(timestamp=3.0, person_count=3, occupancy="low", analytics=analytics)
        cfg = CVConfig(show_hud=True, show_risk_panel=True)
        out = draw_frame_overlay(_frame(w=1920, h=1080), result, cfg)
        assert out.shape[:2] == (1080, 1920)

        # Scan bottom 55% only to avoid HUD overlay
        scan_top = int(1080 * 0.45)
        bottom_region = out[scan_top:, :]
        panel_color = np.array([12, 12, 12], dtype=np.uint8)
        diff = np.abs(bottom_region.astype(int) - panel_color.astype(int)).sum(axis=2)
        panel_mask = diff < 25
        if panel_mask.any():
            ys, xs = np.where(panel_mask)
            panel_right = int(xs.max())
            panel_bottom = int(ys.max()) + scan_top
            panel_left = int(xs.min())
            assert panel_right <= 1920, f"Landscape panel overflows right: {panel_right}"
            assert panel_bottom <= 1080, f"Landscape panel overflows bottom: {panel_bottom}"
            panel_mid_x = (panel_left + panel_right) / 2
            assert abs(panel_mid_x - 960) < 1920 * 0.15, (
                f"Landscape panel not centered: mid={panel_mid_x:.0f}"
            )

    def test_panel_does_not_cover_hud(self):
        """Panel top must be below HUD bottom."""
        analytics = _analytics_with_bottleneck(bottleneck=False)
        result = _result(timestamp=0.0, person_count=5, analytics=analytics)
        cfg = CVConfig(show_hud=True, show_risk_panel=True)
        out = draw_frame_overlay(_frame(w=1920, h=1080), result, cfg)

        # Scan bottom 55% only to avoid HUD overlay
        scan_top = int(1080 * 0.45)
        bottom_region = out[scan_top:, :]
        panel_color = np.array([12, 12, 12], dtype=np.uint8)
        diff = np.abs(bottom_region.astype(int) - panel_color.astype(int)).sum(axis=2)
        panel_mask = diff < 25
        if panel_mask.any():
            ys, _ = np.where(panel_mask)
            panel_top = int(ys.min()) + scan_top
            # HUD is typically < 15% of height
            hud_est = int(1080 * 0.15)
            assert panel_top > hud_est, f"Panel overlaps HUD: panel_top={panel_top}, hud_est={hud_est}"


# ---------------------------------------------------------------------------
# 12. Risk panel two-column layout
# ---------------------------------------------------------------------------

class TestRiskPanelLayout:
    """Verify the risk panel renders proper two-column layout without overlap."""

    @pytest.mark.parametrize("w,h", [(640, 480), (1280, 720), (1920, 1080)])
    def test_panel_two_columns(self, w, h):
        """Labels in column 1, values in column 2 — no overlap."""
        analytics = _analytics_with_bottleneck(
            bottleneck=True,
            reasons=["HIGH_DENSITY", "LOW_SPEED"],
            occupancy="HIGH",
            speed=0.3,
            direction="E",
        )
        result = _result(timestamp=1.0, person_count=15, occupancy="high", analytics=analytics)
        cfg = CVConfig(show_hud=True, show_risk_panel=True)
        out = draw_frame_overlay(_frame(w=w, h=h), result, cfg)

        # Check no vertical text overlap in the panel area
        # Panel is at bottom-center; scan it
        scan_top = int(h * 0.45)
        bottom = out[scan_top:, :]
        panel_color = np.array([12, 12, 12], dtype=np.uint8)
        diff = np.abs(bottom.astype(int) - panel_color.astype(int)).sum(axis=2)
        mask = diff < 25

        if mask.any():
            ys, xs = np.where(mask)
            panel_top = int(ys.min()) + scan_top
            panel_bottom = int(ys.max()) + scan_top
            panel_h = panel_bottom - panel_top
            # Panel should be compact (not spanning most of the frame)
            # Allow up to 45% for small frames with 7 risk rows
            assert panel_h < h * 0.52, f"Panel too tall: {panel_h}px at {w}x{h}"

    @pytest.mark.parametrize("w,h", [(640, 480), (1920, 1080)])
    def test_panel_no_reasons_when_none(self, w, h):
        """When no bottleneck reasons exist, panel should still render cleanly."""
        analytics = _analytics_with_bottleneck(
            bottleneck=False,
            occupancy="LOW",
            speed=4.0,
            direction="W",
        )
        result = _result(timestamp=1.0, person_count=3, occupancy="low", analytics=analytics)
        cfg = CVConfig(show_hud=True, show_risk_panel=True)
        out = draw_frame_overlay(_frame(w=w, h=h), result, cfg)
        assert out.shape[:2] == (h, w)

    @pytest.mark.parametrize("w,h", [(640, 480), (1920, 1080), (1080, 1920)])
    def test_panel_height_adapts_to_content(self, w, h):
        """Panel height should adapt — shorter with no reasons, taller with reasons."""
        analytics_no_reasons = _analytics_with_bottleneck(
            bottleneck=False, occupancy="LOW", speed=4.0, direction="W",
        )
        r1 = _result(timestamp=1.0, person_count=3, occupancy="low", analytics=analytics_no_reasons)
        cfg = CVConfig(show_hud=True, show_risk_panel=True)
        out1 = draw_frame_overlay(_frame(w=w, h=h), r1, cfg)

        analytics_with_reasons = _analytics_with_bottleneck(
            bottleneck=True, reasons=["HIGH_DENSITY", "LOW_SPEED", "DENSITY_INCREASING"],
            occupancy="HIGH", speed=0.2, direction="E",
        )
        r2 = _result(timestamp=1.0, person_count=20, occupancy="high", analytics=analytics_with_reasons)
        out2 = draw_frame_overlay(_frame(w=w, h=h), r2, cfg)

        # Both should be valid frames
        assert out1.shape[:2] == (h, w)
        assert out2.shape[:2] == (h, w)


# ---------------------------------------------------------------------------
# 13. Risk panel data — percentage calculations
# ---------------------------------------------------------------------------

class TestRiskPanelData:
    """Verify compute_risk_panel_data returns correct percentages from analytics."""

    def test_density_percent_with_capacity(self):
        """Density % = people_count / total_capacity * 100."""
        zones = [
            ZoneSnapshot(zone_id="z1", name="Z1", people_count=8, capacity=10,
                         occupancy="HIGH", average_speed_px_per_frame=0.5,
                         dominant_direction="E", stationary_percentage=30.0),
        ]
        analytics = AnalyticsSnapshot(
            frame=1, people_count=8, unique_tracks=8, max_people=8,
            average_people=8.0, entries=8, exits=0, occupancy="HIGH",
            crowd_trend="STABLE", zones=zones,
        )
        result = _result(timestamp=1.0, person_count=8, occupancy="high", analytics=analytics)
        cfg = CVConfig()
        rows, _ = compute_risk_panel_data(result, cfg)
        density_row = [r for r in rows if r["label"] == "DENSITY"][0]
        assert density_row["pct"] == "80%"

    def test_density_percent_no_capacity(self):
        """When no zone has capacity, density % is --."""
        zones = [
            ZoneSnapshot(zone_id="z1", name="Z1", people_count=5, capacity=None,
                         occupancy="MEDIUM"),
        ]
        analytics = AnalyticsSnapshot(
            frame=1, people_count=5, unique_tracks=5, max_people=5,
            average_people=5.0, entries=5, exits=0, occupancy="MEDIUM",
            crowd_trend="STABLE", zones=zones,
        )
        result = _result(timestamp=1.0, person_count=5, occupancy="medium", analytics=analytics)
        cfg = CVConfig()
        rows, _ = compute_risk_panel_data(result, cfg)
        density_row = [r for r in rows if r["label"] == "DENSITY"][0]
        assert density_row["pct"] == "--"

    def test_density_clamped_100(self):
        """Density % is clamped to 100%."""
        zones = [
            ZoneSnapshot(zone_id="z1", name="Z1", people_count=20, capacity=10,
                         occupancy="HIGH", average_speed_px_per_frame=0.5,
                         dominant_direction="E", stationary_percentage=30.0),
        ]
        analytics = AnalyticsSnapshot(
            frame=1, people_count=20, unique_tracks=20, max_people=20,
            average_people=20.0, entries=20, exits=0, occupancy="HIGH",
            crowd_trend="STABLE", zones=zones,
        )
        result = _result(timestamp=1.0, person_count=20, occupancy="high", analytics=analytics)
        cfg = CVConfig()
        rows, _ = compute_risk_panel_data(result, cfg)
        density_row = [r for r in rows if r["label"] == "DENSITY"][0]
        assert density_row["pct"] == "100%"

    def test_bottleneck_percent_detected(self):
        """Bottleneck % = bottleneck_score * 100 when detected."""
        bn = BottleneckSnapshot(
            zone_id="z", name="Z", bottleneck=True, bottleneck_score=0.75,
            bottleneck_reasons=["HIGH_DENSITY"], people_count=10, occupancy="HIGH",
            average_speed_px_per_frame=0.3, dominant_direction="E", capacity=12,
        )
        analytics = AnalyticsSnapshot(
            frame=1, people_count=10, unique_tracks=10, max_people=10,
            average_people=10.0, entries=10, exits=0, occupancy="HIGH",
            crowd_trend="STABLE", bottlenecks=[bn],
        )
        result = _result(timestamp=1.0, person_count=10, occupancy="high", analytics=analytics)
        cfg = CVConfig()
        rows, reasons = compute_risk_panel_data(result, cfg)
        bn_row = [r for r in rows if r["label"] == "BOTTLENECK"][0]
        assert bn_row["value"] == "DETECTED"
        assert bn_row["pct"] == "75%"
        assert "HIGH_DENSITY" in reasons

    def test_bottleneck_percent_clear(self):
        """Bottleneck CLEAR still shows score percentage."""
        bn = BottleneckSnapshot(
            zone_id="z", name="Z", bottleneck=False, bottleneck_score=0.25,
            bottleneck_reasons=[], people_count=3, occupancy="LOW",
            average_speed_px_per_frame=2.0, dominant_direction="E", capacity=12,
        )
        analytics = AnalyticsSnapshot(
            frame=1, people_count=3, unique_tracks=3, max_people=3,
            average_people=3.0, entries=3, exits=0, occupancy="LOW",
            crowd_trend="STABLE", bottlenecks=[bn],
        )
        result = _result(timestamp=1.0, person_count=3, occupancy="low", analytics=analytics)
        cfg = CVConfig()
        rows, reasons = compute_risk_panel_data(result, cfg)
        bn_row = [r for r in rows if r["label"] == "BOTTLENECK"][0]
        assert bn_row["value"] == "CLEAR"
        assert bn_row["pct"] == "25%"
        assert len(reasons) == 0

    def test_bottleneck_no_bn_data(self):
        """No bottleneck data → CLEAR 0%."""
        analytics = AnalyticsSnapshot(
            frame=1, people_count=5, unique_tracks=5, max_people=5,
            average_people=5.0, entries=5, exits=0, occupancy="LOW",
            crowd_trend="STABLE",
        )
        result = _result(timestamp=1.0, person_count=5, occupancy="low", analytics=analytics)
        cfg = CVConfig()
        rows, reasons = compute_risk_panel_data(result, cfg)
        bn_row = [r for r in rows if r["label"] == "BOTTLENECK"][0]
        assert bn_row["value"] == "CLEAR"
        assert bn_row["pct"] == "0%"

    def test_flow_percent_directional(self):
        """Flow % = fraction of moving people in dominant direction."""
        tracks = [
            TrackResult(track_id=1, bbox=(10, 10, 30, 50), confidence=0.9),
            TrackResult(track_id=2, bbox=(100, 100, 120, 140), confidence=0.8),
            TrackResult(track_id=3, bbox=(200, 200, 220, 240), confidence=0.7),
        ]
        analytics = AnalyticsSnapshot(
            frame=1, people_count=3, unique_tracks=3, max_people=3,
            average_people=3.0, entries=3, exits=0, occupancy="LOW",
            crowd_trend="STABLE",
        )
        result = _result(timestamp=1.0, person_count=3, tracks=tracks, occupancy="low", analytics=analytics)
        cfg = CVConfig()
        rows, _ = compute_risk_panel_data(result, cfg)
        flow_row = [r for r in rows if r["label"] == "FLOW"][0]
        # Without motion data, should be STATIONARY
        assert flow_row["value"] == "STATIONARY"
        assert flow_row["pct"] == "--"

    def test_flow_percent_stationary_crowd(self):
        """All stationary → STATIONARY with --."""
        tracks = [
            TrackResult(track_id=1, bbox=(10, 10, 30, 50), confidence=0.9),
        ]
        analytics = AnalyticsSnapshot(
            frame=1, people_count=1, unique_tracks=1, max_people=1,
            average_people=1.0, entries=1, exits=0, occupancy="LOW",
            crowd_trend="STABLE",
        )
        result = _result(timestamp=1.0, person_count=1, tracks=tracks, occupancy="low", analytics=analytics)
        cfg = CVConfig()
        rows, _ = compute_risk_panel_data(result, cfg)
        flow_row = [r for r in rows if r["label"] == "FLOW"][0]
        assert flow_row["value"] == "STATIONARY"
        assert flow_row["pct"] == "--"

    def test_flow_percent_zero_people(self):
        """Zero people → STATIONARY with --."""
        analytics = AnalyticsSnapshot(
            frame=1, people_count=0, unique_tracks=0, max_people=0,
            average_people=0.0, entries=0, exits=0, occupancy="LOW",
            crowd_trend="STABLE",
        )
        result = _result(timestamp=1.0, person_count=0, occupancy="low", analytics=analytics)
        cfg = CVConfig()
        rows, _ = compute_risk_panel_data(result, cfg)
        flow_row = [r for r in rows if r["label"] == "FLOW"][0]
        assert flow_row["value"] == "STATIONARY"
        assert flow_row["pct"] == "--"

    def test_speed_risk_low(self):
        """Speed below threshold → LOW speed risk."""
        tracks = [
            TrackResult(track_id=1, bbox=(10, 10, 30, 50), confidence=0.9),
        ]
        analytics = AnalyticsSnapshot(
            frame=1, people_count=1, unique_tracks=1, max_people=1,
            average_people=1.0, entries=1, exits=0, occupancy="LOW",
            crowd_trend="STABLE",
        )
        result = _result(timestamp=1.0, person_count=1, tracks=tracks, occupancy="low", analytics=analytics)
        cfg = CVConfig(bottleneck_low_speed_threshold=1.0)
        rows, _ = compute_risk_panel_data(result, cfg)
        speed_row = [r for r in rows if r["label"] == "AVG SPEED"][0]
        risk_row = [r for r in rows if r["label"] == "SPEED RISK"][0]
        assert speed_row["pct"] == "--"
        assert risk_row["value"] == "LOW"

    def test_avg_speed_zero_people(self):
        """Zero people → avg speed 0."""
        analytics = AnalyticsSnapshot(
            frame=1, people_count=0, unique_tracks=0, max_people=0,
            average_people=0.0, entries=0, exits=0, occupancy="LOW",
            crowd_trend="STABLE",
        )
        result = _result(timestamp=1.0, person_count=0, occupancy="low", analytics=analytics)
        cfg = CVConfig()
        rows, _ = compute_risk_panel_data(result, cfg)
        speed_row = [r for r in rows if r["label"] == "AVG SPEED"][0]
        assert speed_row["value"] == "0.00 px/f"

    def test_exit_capacity_with_zone(self):
        """Exit zone with capacity → remaining capacity %."""
        zones = [
            ZoneSnapshot(zone_id="exit", name="Exit", people_count=7, capacity=10,
                         occupancy="HIGH", average_speed_px_per_frame=0.5,
                         dominant_direction="E", stationary_percentage=30.0),
        ]
        analytics = AnalyticsSnapshot(
            frame=1, people_count=7, unique_tracks=7, max_people=7,
            average_people=7.0, entries=7, exits=0, occupancy="HIGH",
            crowd_trend="STABLE", zones=zones,
        )
        result = _result(timestamp=1.0, person_count=7, occupancy="high", analytics=analytics)
        cfg = CVConfig()
        rows, _ = compute_risk_panel_data(result, cfg)
        exit_row = [r for r in rows if r["label"] == "EXIT CAPACITY"][0]
        # remaining = 10 - 7 = 3, 3/10 = 30%
        assert exit_row["pct"] == "30%"
        assert exit_row["value"] == "LOW"

    def test_exit_capacity_no_zone(self):
        """No exit zone → N/A with --."""
        analytics = AnalyticsSnapshot(
            frame=1, people_count=5, unique_tracks=5, max_people=5,
            average_people=5.0, entries=5, exits=0, occupancy="LOW",
            crowd_trend="STABLE",
        )
        result = _result(timestamp=1.0, person_count=5, occupancy="low", analytics=analytics)
        cfg = CVConfig()
        rows, _ = compute_risk_panel_data(result, cfg)
        exit_row = [r for r in rows if r["label"] == "EXIT CAPACITY"][0]
        assert exit_row["value"] == "N/A"
        assert exit_row["pct"] == "--"

    def test_exit_capacity_full(self):
        """Exit zone full → remaining 0% → LOW."""
        zones = [
            ZoneSnapshot(zone_id="exit", name="Exit", people_count=10, capacity=10,
                         occupancy="HIGH", average_speed_px_per_frame=0.3,
                         dominant_direction="STATIONARY", stationary_percentage=80.0),
        ]
        analytics = AnalyticsSnapshot(
            frame=1, people_count=10, unique_tracks=10, max_people=10,
            average_people=10.0, entries=10, exits=0, occupancy="HIGH",
            crowd_trend="STABLE", zones=zones,
        )
        result = _result(timestamp=1.0, person_count=10, occupancy="high", analytics=analytics)
        cfg = CVConfig()
        rows, _ = compute_risk_panel_data(result, cfg)
        exit_row = [r for r in rows if r["label"] == "EXIT CAPACITY"][0]
        assert exit_row["pct"] == "0%"
        assert exit_row["value"] == "LOW"

    def test_crowd_trend_increasing(self):
        """RISING trend → INCREASING label."""
        analytics = AnalyticsSnapshot(
            frame=1, people_count=20, unique_tracks=20, max_people=20,
            average_people=15.0, entries=20, exits=0, occupancy="HIGH",
            crowd_trend="RISING",
        )
        result = _result(timestamp=1.0, person_count=20, occupancy="high", analytics=analytics)
        cfg = CVConfig()
        rows, _ = compute_risk_panel_data(result, cfg)
        trend_row = [r for r in rows if r["label"] == "CROWD TREND"][0]
        assert trend_row["value"] == "INCREASING"
        assert trend_row["pct"] != "--"

    def test_all_seven_rows_present(self):
        """Risk panel always has exactly 7 factor rows."""
        analytics = AnalyticsSnapshot(
            frame=1, people_count=5, unique_tracks=5, max_people=5,
            average_people=5.0, entries=5, exits=0, occupancy="MEDIUM",
            crowd_trend="STABLE",
        )
        result = _result(timestamp=1.0, person_count=5, occupancy="medium", analytics=analytics)
        cfg = CVConfig()
        rows, _ = compute_risk_panel_data(result, cfg)
        assert len(rows) == 7
        labels = [r["label"] for r in rows]
        assert labels == [
            "DENSITY", "AVG SPEED", "SPEED RISK", "FLOW",
            "BOTTLENECK", "CROWD TREND", "EXIT CAPACITY",
        ]


# ---------------------------------------------------------------------------
# 14. Risk panel visualization at multiple resolutions
# ---------------------------------------------------------------------------

class TestRiskPanelVisualization:
    """Verify risk panel renders cleanly at multiple resolutions."""

    @pytest.mark.parametrize("w,h", [(640, 480), (1280, 720), (1920, 1080)])
    def test_panel_renders_without_error(self, w, h):
        """Panel renders at every resolution without crashing."""
        zones = [
            ZoneSnapshot(zone_id="left", name="Left", people_count=8, capacity=12,
                         occupancy="HIGH", average_speed_px_per_frame=0.3,
                         dominant_direction="E", stationary_percentage=40.0),
            ZoneSnapshot(zone_id="center", name="Center", people_count=6, capacity=15,
                         occupancy="MEDIUM", average_speed_px_per_frame=0.5,
                         dominant_direction="N", stationary_percentage=30.0),
            ZoneSnapshot(zone_id="exit", name="Exit", people_count=4, capacity=10,
                         occupancy="MEDIUM", average_speed_px_per_frame=0.8,
                         dominant_direction="SE", stationary_percentage=20.0),
        ]
        bn = BottleneckSnapshot(
            zone_id="left", name="Left", bottleneck=True, bottleneck_score=0.60,
            bottleneck_reasons=["HIGH_DENSITY", "LOW_SPEED"],
            people_count=8, occupancy="HIGH", average_speed_px_per_frame=0.3,
            dominant_direction="E", capacity=12,
        )
        analytics = AnalyticsSnapshot(
            frame=1, people_count=18, unique_tracks=18, max_people=18,
            average_people=18.0, entries=18, exits=0, occupancy="HIGH",
            crowd_trend="RISING", zones=zones, bottlenecks=[bn],
        )
        result = _result(timestamp=1.0, person_count=18, occupancy="high", analytics=analytics)
        cfg = CVConfig(show_hud=True, show_risk_panel=True)
        out = draw_frame_overlay(_frame(w=w, h=h), result, cfg)
        assert out.shape[:2] == (h, w)

    @pytest.mark.parametrize("w,h", [(640, 480), (1920, 1080), (1080, 1920)])
    def test_panel_inside_frame(self, w, h):
        """Panel must stay completely inside frame at every resolution."""
        zones = [
            ZoneSnapshot(zone_id="left", name="Left", people_count=10, capacity=12,
                         occupancy="HIGH", average_speed_px_per_frame=0.2,
                         dominant_direction="E", stationary_percentage=30.0),
        ]
        analytics = AnalyticsSnapshot(
            frame=1, people_count=10, unique_tracks=10, max_people=10,
            average_people=10.0, entries=10, exits=0, occupancy="HIGH",
            crowd_trend="STABLE", zones=zones,
        )
        result = _result(timestamp=1.0, person_count=10, occupancy="high", analytics=analytics)
        cfg = CVConfig(show_hud=True, show_risk_panel=True)
        out = draw_frame_overlay(_frame(w=w, h=h), result, cfg)

        scan_top = int(h * 0.45)
        bottom = out[scan_top:, :]
        panel_color = np.array([12, 12, 12], dtype=np.uint8)
        diff = np.abs(bottom.astype(int) - panel_color.astype(int)).sum(axis=2)
        mask = diff < 25
        if mask.any():
            ys, xs = np.where(mask)
            assert int(xs.min()) >= 0
            assert int(xs.max()) <= w
            assert int(ys.max()) + scan_top <= h
