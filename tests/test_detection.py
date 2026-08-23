"""Tests for detection output format (no camera / no real YOLO required)."""

from __future__ import annotations

import numpy as np
import pytest

from cv.config import CVConfig
from cv.detector import PersonDetector
from cv.schemas import Detection


class FakeDetector(PersonDetector):
    def __init__(self, detections: list[Detection] | None = None) -> None:
        self._detections = detections or []

    def detect(self, frame: np.ndarray) -> list[Detection]:
        assert frame is not None
        return list(self._detections)

    def close(self) -> None:
        return None


def test_detection_output_format():
    det = Detection(bbox=(10.0, 20.0, 30.0, 40.0), confidence=0.91, class_id=0, class_name="person")
    payload = det.to_dict()
    assert payload["bbox"] == [10.0, 20.0, 30.0, 40.0]
    assert payload["confidence"] == pytest.approx(0.91)
    assert payload["class_id"] == 0
    assert payload["class_name"] == "person"


def test_fake_detector_returns_persons_only_shape():
    detector = FakeDetector(
        [
            Detection(bbox=(1, 2, 3, 4), confidence=0.8),
            Detection(bbox=(5, 6, 7, 8), confidence=0.7),
        ]
    )
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    results = detector.detect(frame)
    assert len(results) == 2
    assert all(r.class_name == "person" for r in results)
    assert all(len(r.bbox) == 4 for r in results)


def test_config_confidence_is_readable():
    cfg = CVConfig(confidence_threshold=0.42)
    assert cfg.confidence_threshold == 0.42
