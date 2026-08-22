"""Multi-object tracking with persistent person track IDs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np

from cv.config import CVConfig
from cv.schemas import Detection, TrackResult


def _iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


@dataclass
class _TrackState:
    track_id: int
    bbox: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str
    misses: int = 0


class BaseTracker(ABC):
    """Tracker interface: consume detections, emit persistent track IDs."""

    @abstractmethod
    def update(self, detections: list[Detection], frame: np.ndarray | None = None) -> list[TrackResult]:
        """Associate detections to tracks; return active tracks for this frame."""

    @abstractmethod
    def reset(self) -> None:
        """Clear all track state (e.g. when switching video sources)."""


class IoUTracker(BaseTracker):
    """Lightweight multi-object tracker using greedy IoU association.

    Suitable for hackathon demos and unit tests. Handles enter/leave via a
    miss buffer (``track_buffer``). Not as strong as ByteTrack under heavy
    occlusion, but keeps IDs stable across consecutive frames when boxes overlap.
    """

    def __init__(self, config: CVConfig | None = None) -> None:
        self.config = config or CVConfig()
        self._next_id = 1
        self._tracks: list[_TrackState] = []

    def reset(self) -> None:
        self._next_id = 1
        self._tracks = []

    def update(self, detections: list[Detection], frame: np.ndarray | None = None) -> list[TrackResult]:
        del frame  # unused; interface compatibility with ByteTrack backend
        if not self._tracks and not detections:
            return []

        track_indices = list(range(len(self._tracks)))
        det_indices = list(range(len(detections)))
        matches: list[tuple[int, int]] = []

        # Greedy best-IoU matching
        candidates: list[tuple[float, int, int]] = []
        for ti in track_indices:
            for di in det_indices:
                score = _iou(self._tracks[ti].bbox, detections[di].bbox)
                if score >= self.config.match_iou_threshold:
                    candidates.append((score, ti, di))
        candidates.sort(reverse=True, key=lambda x: x[0])

        used_t: set[int] = set()
        used_d: set[int] = set()
        for _, ti, di in candidates:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            matches.append((ti, di))

        # Update matched tracks
        for ti, di in matches:
            det = detections[di]
            state = self._tracks[ti]
            state.bbox = det.bbox
            state.confidence = det.confidence
            state.class_id = det.class_id
            state.class_name = det.class_name
            state.misses = 0

        # Unmatched tracks: increment miss count
        for ti in track_indices:
            if ti not in used_t:
                self._tracks[ti].misses += 1

        # Remove expired tracks
        self._tracks = [t for t in self._tracks if t.misses <= self.config.track_buffer]

        # Unmatched detections → new tracks
        for di in det_indices:
            if di in used_d:
                continue
            det = detections[di]
            track_id = self._next_id
            self._next_id += 1
            if self._next_id > self.config.max_track_id:
                self._next_id = 1
            self._tracks.append(
                _TrackState(
                    track_id=track_id,
                    bbox=det.bbox,
                    confidence=det.confidence,
                    class_id=det.class_id,
                    class_name=det.class_name,
                    misses=0,
                )
            )

        # Active = seen this frame (misses == 0)
        active = [t for t in self._tracks if t.misses == 0]
        return [
            TrackResult(
                track_id=t.track_id,
                bbox=t.bbox,
                confidence=t.confidence,
                class_id=t.class_id,
                class_name=t.class_name,
            )
            for t in active
        ]


class ByteTrackTracker(BaseTracker):
    """Person tracker using Ultralytics YOLO ``track`` + ByteTrack.

    Detection and association run together via Ultralytics. ``update`` ignores
    the ``detections`` argument and runs on ``frame`` so IDs stay consistent
    with the internal ByteTrack state. Prefer this backend for demos when
    ultralytics is installed.
    """

    def __init__(self, config: CVConfig | None = None, model: Any | None = None) -> None:
        self.config = config or CVConfig()
        if model is not None:
            self._model = model
        else:
            try:
                from ultralytics import YOLO
            except ImportError as exc:  # pragma: no cover
                raise ImportError(
                    "ultralytics is required for ByteTrackTracker. "
                    "Use tracker_backend='iou' or install requirements.txt."
                ) from exc
            self._model = YOLO(self.config.model_path)

    def reset(self) -> None:
        # Ultralytics persists tracker state on the model; clear if present.
        predictors = getattr(self._model, "predictors", None)
        if predictors:
            for predictor in predictors.values() if isinstance(predictors, dict) else []:
                if hasattr(predictor, "trackers"):
                    predictor.trackers = []
        # Also clear common private attrs used across versions
        for attr in ("tracker", "trackers"):
            if hasattr(self._model, attr):
                try:
                    setattr(self._model, attr, None)
                except Exception:
                    pass

    def update(self, detections: list[Detection], frame: np.ndarray | None = None) -> list[TrackResult]:
        del detections  # ByteTrack path uses the frame end-to-end
        if frame is None or frame.size == 0:
            return []

        track_kwargs: dict[str, Any] = {
            "persist": True,
            "conf": self.config.confidence_threshold,
            "iou": self.config.iou_threshold,
            "imgsz": int(self.config.imgsz),
            "classes": [self.config.person_class_id],
            "tracker": self.config.tracker_config,
            "verbose": self.config.verbose,
        }
        if self.config.device:
            track_kwargs["device"] = self.config.device

        results = self._model.track(frame, **track_kwargs)
        return self._parse_tracks(results)

    def _parse_tracks(self, results: Any) -> list[TrackResult]:
        tracks: list[TrackResult] = []
        if not results:
            return tracks

        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return tracks

        names = getattr(result, "names", None) or {0: "person"}
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        ids = boxes.id
        if ids is None:
            # First frames or failed association: fall back to ephemeral IDs
            for i, (bbox, conf, cls_id) in enumerate(zip(xyxy, confs, clss)):
                if int(cls_id) != int(self.config.person_class_id):
                    continue
                tracks.append(
                    TrackResult(
                        track_id=i + 1,
                        bbox=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                        confidence=float(conf),
                        class_id=int(cls_id),
                        class_name=str(names.get(int(cls_id), "person")),
                    )
                )
            return tracks

        id_vals = ids.cpu().numpy().astype(int)
        for bbox, conf, cls_id, track_id in zip(xyxy, confs, clss, id_vals):
            if int(cls_id) != int(self.config.person_class_id):
                continue
            tracks.append(
                TrackResult(
                    track_id=int(track_id),
                    bbox=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                    confidence=float(conf),
                    class_id=int(cls_id),
                    class_name=str(names.get(int(cls_id), "person")),
                )
            )
        return tracks


def create_tracker(config: CVConfig, model: Any | None = None) -> BaseTracker:
    """Factory: select ByteTrack or IoU backend from config."""
    backend = (config.tracker_backend or "bytetrack").lower()
    if backend == "iou":
        return IoUTracker(config)
    if backend in {"bytetrack", "byte", "ultralytics"}:
        return ByteTrackTracker(config, model=model)
    raise ValueError(f"Unknown tracker_backend: {config.tracker_backend}")
