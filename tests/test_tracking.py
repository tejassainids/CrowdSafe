"""Tests for tracking output format and ID stability (no camera)."""

from __future__ import annotations

import numpy as np

from cv.config import CVConfig
from cv.schemas import Detection
from cv.tracker import IoUTracker


def test_tracking_output_format():
    tracker = IoUTracker(CVConfig(match_iou_threshold=0.3, track_buffer=5))
    dets = [Detection(bbox=(10, 10, 50, 80), confidence=0.9)]
    tracks = tracker.update(dets)
    assert len(tracks) == 1
    t = tracks[0]
    payload = t.to_dict()
    assert "track_id" in payload
    assert payload["bbox"] == [10.0, 10.0, 50.0, 80.0]
    assert payload["confidence"] == 0.9
    assert isinstance(payload["track_id"], int)


def test_stable_track_ids_across_sequential_frames():
    tracker = IoUTracker(CVConfig(match_iou_threshold=0.3, track_buffer=10))
    # Person moves slightly across frames — IoU remains high
    sequence = [
        [Detection(bbox=(100, 100, 140, 200), confidence=0.9)],
        [Detection(bbox=(102, 101, 142, 201), confidence=0.88)],
        [Detection(bbox=(104, 103, 144, 203), confidence=0.87)],
        [Detection(bbox=(106, 104, 146, 204), confidence=0.9)],
    ]
    ids = []
    for dets in sequence:
        tracks = tracker.update(dets)
        assert len(tracks) == 1
        ids.append(tracks[0].track_id)
    assert len(set(ids)) == 1, f"Expected stable ID, got {ids}"


def test_new_id_when_person_enters_and_old_persists():
    tracker = IoUTracker(CVConfig(match_iou_threshold=0.3, track_buffer=10))
    frame1 = [Detection(bbox=(10, 10, 40, 80), confidence=0.9)]
    t1 = tracker.update(frame1)
    id_a = t1[0].track_id

    frame2 = [
        Detection(bbox=(11, 10, 41, 80), confidence=0.9),
        Detection(bbox=(200, 20, 240, 100), confidence=0.85),
    ]
    t2 = tracker.update(frame2)
    ids = {t.track_id for t in t2}
    assert id_a in ids
    assert len(ids) == 2


def test_track_removed_after_leaving_buffer():
    tracker = IoUTracker(CVConfig(match_iou_threshold=0.3, track_buffer=2))
    tracker.update([Detection(bbox=(10, 10, 40, 80), confidence=0.9)])
    # Empty frames → miss buffer expires
    tracker.update([])
    tracker.update([])
    tracks = tracker.update([])
    assert tracks == []


def test_person_count_matches_active_tracks():
    tracker = IoUTracker(CVConfig())
    dets = [
        Detection(bbox=(0, 0, 20, 40), confidence=0.9),
        Detection(bbox=(50, 0, 70, 40), confidence=0.8),
        Detection(bbox=(100, 0, 120, 40), confidence=0.7),
    ]
    tracks = tracker.update(dets, frame=np.zeros((100, 200, 3), dtype=np.uint8))
    assert len(tracks) == 3
