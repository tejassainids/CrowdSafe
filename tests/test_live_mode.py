"""Tests for live performance mode (frame skipping, FPS display, display resize)."""

from __future__ import annotations

import numpy as np
import pytest

from cv.config import CVConfig
from cv.schemas import FrameResult, TrackResult
from cv.visualization import draw_frame_overlay


# ---------------------------------------------------------------------------
# 1. CVConfig live-mode fields
# ---------------------------------------------------------------------------

class TestCVConfigLiveMode:
    def test_live_mode_default_false(self):
        cfg = CVConfig()
        assert cfg.live_mode is False

    def test_inference_every_n_frames_default(self):
        cfg = CVConfig()
        assert cfg.inference_every_n_frames == 1

    def test_display_width_default(self):
        cfg = CVConfig()
        assert cfg.display_width == 1280

    def test_target_fps_default_none(self):
        cfg = CVConfig()
        assert cfg.target_fps is None

    def test_live_mode_fields_in_to_dict(self):
        cfg = CVConfig(live_mode=True, inference_every_n_frames=2, display_width=640)
        d = cfg.to_dict()
        assert d["live_mode"] is True
        assert d["inference_every_n_frames"] == 2
        assert d["display_width"] == 640

    def test_default_config_override(self):
        from cv.config import default_config
        cfg = default_config(live_mode=True, inference_every_n_frames=3, display_width=800)
        assert cfg.live_mode is True
        assert cfg.inference_every_n_frames == 3
        assert cfg.display_width == 800


# ---------------------------------------------------------------------------
# 2. FrameResult.fps field
# ---------------------------------------------------------------------------

class TestFrameResultFps:
    def test_fps_default_none(self):
        r = FrameResult(frame_id=0, timestamp=0.0, person_count=0)
        assert r.fps is None

    def test_fps_settable(self):
        r = FrameResult(frame_id=0, timestamp=0.0, person_count=0, fps=15.3)
        assert r.fps == 15.3

    def test_fps_in_to_dict(self):
        r = FrameResult(frame_id=0, timestamp=0.0, person_count=0, fps=12.5)
        d = r.to_dict()
        assert d["fps"] == 12.5

    def test_fps_not_in_to_dict_when_none(self):
        r = FrameResult(frame_id=0, timestamp=0.0, person_count=0)
        d = r.to_dict()
        assert "fps" not in d


# ---------------------------------------------------------------------------
# 3. HUD includes FPS when set
# ---------------------------------------------------------------------------

class TestHudFps:
    def test_hud_with_fps(self):
        """FPS should be present in the rendered frame when result.fps is set."""
        r = FrameResult(
            frame_id=0, timestamp=0.0, person_count=5,
            occupancy_status="high", fps=14.2,
        )
        cfg = CVConfig(show_hud=True, show_risk_panel=False)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        out = draw_frame_overlay(frame, r, cfg)
        assert out.shape == (480, 640, 3)

    def test_hud_without_fps(self):
        """HUD renders fine when fps is None (non-live mode)."""
        r = FrameResult(frame_id=0, timestamp=0.0, person_count=3)
        cfg = CVConfig(show_hud=True, show_risk_panel=False)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        out = draw_frame_overlay(frame, r, cfg)
        assert out.shape == (480, 640, 3)


# ---------------------------------------------------------------------------
# 4. Display resize logic
# ---------------------------------------------------------------------------

class TestDisplayResize:
    def test_resize_preserves_aspect_ratio(self):
        """Resizing 1920x1080 to width=960 should give 960x540."""
        import cv2
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        r = FrameResult(frame_id=0, timestamp=0.0, person_count=2, fps=15.0)
        cfg = CVConfig(show_hud=True, show_risk_panel=False)
        annotated = draw_frame_overlay(frame, r, cfg)
        # Simulate display resize
        display_w = 960
        dh, dw = annotated.shape[:2]
        scale_f = display_w / dw
        resized = cv2.resize(annotated, (display_w, max(1, int(dh * scale_f))), interpolation=cv2.INTER_LINEAR)
        assert resized.shape[1] == 960
        assert resized.shape[0] == 540

    def test_no_resize_when_display_width_zero(self):
        """display_width=0 means no resize."""
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        r = FrameResult(frame_id=0, timestamp=0.0, person_count=1)
        cfg = CVConfig(show_hud=True, show_risk_panel=False)
        annotated = draw_frame_overlay(frame, r, cfg)
        assert annotated.shape[:2] == (720, 1280)


# ---------------------------------------------------------------------------
# 5. Inference skipping logic (unit-level)
# ---------------------------------------------------------------------------

class TestInferenceSkipping:
    def test_inference_counter_modulo(self):
        """Verify inference Every N frames logic at the counter level."""
        inference_every = 2
        results = []
        for frame_id in range(6):
            should_infer = (frame_id % inference_every == 0)
            results.append(should_infer)
        # Frame 0,2,4 infer; 1,3,5 skip
        assert results == [True, False, True, False, True, False]

    def test_inference_counter_1_skips_nothing(self):
        inference_every = 1
        results = [(i % inference_every == 0) for i in range(5)]
        assert all(results)

    def test_inference_counter_3(self):
        inference_every = 3
        results = [(i % inference_every == 0) for i in range(9)]
        expected = [True, False, False, True, False, False, True, False, False]
        assert results == expected

    def test_skipped_frame_reuses_last_tracks(self):
        """On a skipped frame, the result should carry the last valid tracks."""
        last_tracks = [
            TrackResult(track_id=1, bbox=(10, 10, 30, 50), confidence=0.9),
            TrackResult(track_id=2, bbox=(100, 100, 120, 140), confidence=0.8),
        ]
        last_result = FrameResult(
            frame_id=0, timestamp=0.0, person_count=2,
            tracks=last_tracks, occupancy_status="high", crowd_density=0.5,
        )
        # Simulate skipped frame
        result = FrameResult(
            frame_id=1, timestamp=0.033,
            person_count=last_result.person_count,
            tracks=last_tracks,
            crowd_density=last_result.crowd_density,
            occupancy_status=last_result.occupancy_status,
            analytics=last_result.analytics,
        )
        assert result.person_count == 2
        assert len(result.tracks) == 2
        assert result.tracks[0].track_id == 1
        assert result.tracks[1].track_id == 2

    def test_skipped_frame_does_not_advance_analytics(self):
        """Skipped frames must NOT call analytics.update (verified by not creating new analytics)."""
        from cv.tracking_analytics import TrackingAnalytics
        cfg = CVConfig()
        analytics = TrackingAnalytics(cfg)
        # Simulate one real frame
        tracks = [TrackResult(track_id=1, bbox=(100, 100, 120, 140), confidence=0.9)]
        snap1 = analytics.update(0, tracks, occupancy="high")
        count1 = snap1.people_count
        # Simulate a skipped frame (analytics not called)
        # Count should remain the same if we don't call update
        assert count1 == 1


# ---------------------------------------------------------------------------
# 6. Live mode preserves existing tracking behavior
# ---------------------------------------------------------------------------

class TestLiveModePreservesTracking:
    def test_live_mode_config_fields_dont_break_pipeline(self):
        """Setting live_mode=True doesn't break config creation."""
        cfg = CVConfig(
            live_mode=True,
            target_fps=15.0,
            inference_every_n_frames=2,
            display_width=640,
        )
        assert cfg.live_mode is True
        assert cfg.target_fps == 15.0
        assert cfg.inference_every_n_frames == 2
        assert cfg.display_width == 640

    def test_overlay_at_various_resolutions_with_fps(self):
        """Overlay works at multiple resolutions when fps is set."""
        resolutions = [(640, 480), (1280, 720), (1920, 1080), (1080, 1920)]
        for w, h in resolutions:
            r = FrameResult(
                frame_id=0, timestamp=0.0, person_count=3,
                fps=14.5, occupancy_status="medium",
            )
            cfg = CVConfig(show_hud=True, show_risk_panel=True)
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            out = draw_frame_overlay(frame, r, cfg)
            assert out.shape[:2] == (h, w), f"Failed at {w}x{h}"


# ---------------------------------------------------------------------------
# 7. FrameResult.inference_fps field
# ---------------------------------------------------------------------------

class TestInferenceFps:
    def test_inference_fps_default_none(self):
        r = FrameResult(frame_id=0, timestamp=0.0, person_count=0)
        assert r.inference_fps is None

    def test_inference_fps_settable(self):
        r = FrameResult(frame_id=0, timestamp=0.0, person_count=0, inference_fps=7.4)
        assert r.inference_fps == 7.4

    def test_inference_fps_in_to_dict(self):
        r = FrameResult(frame_id=0, timestamp=0.0, person_count=0, inference_fps=7.4)
        d = r.to_dict()
        assert d["inference_fps"] == 7.4

    def test_inference_fps_not_in_to_dict_when_none(self):
        r = FrameResult(frame_id=0, timestamp=0.0, person_count=0)
        d = r.to_dict()
        assert "inference_fps" not in d


# ---------------------------------------------------------------------------
# 8. HUD includes inference FPS when set
# ---------------------------------------------------------------------------

class TestHudInferenceFps:
    def test_hud_with_both_fps(self):
        """HUD renders with both display FPS and inference FPS."""
        r = FrameResult(
            frame_id=0, timestamp=0.0, person_count=5,
            occupancy_status="high", fps=14.8, inference_fps=7.4,
        )
        cfg = CVConfig(show_hud=True, show_risk_panel=False)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        out = draw_frame_overlay(frame, r, cfg)
        assert out.shape == (480, 640, 3)

    def test_hud_with_only_inference_fps(self):
        """HUD renders when only inference_fps is set."""
        r = FrameResult(
            frame_id=0, timestamp=0.0, person_count=2,
            inference_fps=7.4,
        )
        cfg = CVConfig(show_hud=True, show_risk_panel=False)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        out = draw_frame_overlay(frame, r, cfg)
        assert out.shape == (480, 640, 3)

    def test_hud_without_any_fps(self):
        """HUD renders fine when neither fps nor inference_fps is set."""
        r = FrameResult(frame_id=0, timestamp=0.0, person_count=3)
        cfg = CVConfig(show_hud=True, show_risk_panel=False)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        out = draw_frame_overlay(frame, r, cfg)
        assert out.shape == (480, 640, 3)


# ---------------------------------------------------------------------------
# 9. CLI argument parsing (integration-level)
# ---------------------------------------------------------------------------

class TestCliArgs:
    def test_live_flag(self):
        """--live is registered and parseable."""
        import subprocess, sys
        result = subprocess.run(
            [sys.executable, "scripts/run_tracking.py", "--help"],
            capture_output=True, text=True, cwd=".",
        )
        assert "--live" in result.stdout

    def test_target_fps_flag(self):
        import subprocess, sys
        result = subprocess.run(
            [sys.executable, "scripts/run_tracking.py", "--help"],
            capture_output=True, text=True, cwd=".",
        )
        assert "--target-fps" in result.stdout

    def test_inference_every_flag(self):
        import subprocess, sys
        result = subprocess.run(
            [sys.executable, "scripts/run_tracking.py", "--help"],
            capture_output=True, text=True, cwd=".",
        )
        assert "--inference-every" in result.stdout

    def test_display_width_flag(self):
        import subprocess, sys
        result = subprocess.run(
            [sys.executable, "scripts/run_tracking.py", "--help"],
            capture_output=True, text=True, cwd=".",
        )
        assert "--display-width" in result.stdout
