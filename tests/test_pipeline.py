"""Pipeline smoke tests with fake detector (no camera / no YOLO)."""

from __future__ import annotations

import numpy as np

from cv.config import CVConfig
from cv.detector import PersonDetector
from cv.pipeline import CrowdSafePipeline
from cv.schemas import Detection
from cv.tracker import IoUTracker


class ScriptedDetector(PersonDetector):
    def __init__(self) -> None:
        self.calls = 0

    def detect(self, frame: np.ndarray) -> list[Detection]:
        self.calls += 1
        # Stable box across calls
        return [Detection(bbox=(20, 20, 60, 100), confidence=0.95)]

    def close(self) -> None:
        return None


def test_process_frame_structured_output():
    cfg = CVConfig(tracker_backend="iou", show_visualization=False, save_json=False)
    pipeline = CrowdSafePipeline(
        config=cfg,
        detector=ScriptedDetector(),
        tracker=IoUTracker(cfg),
    )
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    r1 = pipeline.process_frame(frame, frame_id=0, timestamp=0.0)
    r2 = pipeline.process_frame(frame, frame_id=1, timestamp=0.04)
    assert r1.person_count == 1
    assert r2.person_count == 1
    assert r1.tracks[0].track_id == r2.tracks[0].track_id
    payload = r2.to_dict()
    assert payload["frame_id"] == 1
    assert "crowd_density" in payload
    assert "occupancy_status" in payload
    assert "analytics" in payload
    assert payload["analytics"]["people_count"] == 1
    assert payload["analytics"]["unique_tracks"] == 1
    assert payload["analytics"]["crowd_trend"] in {"RISING", "STABLE", "FALLING"}
