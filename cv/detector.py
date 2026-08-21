"""Person detector abstraction and YOLO implementation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from cv.config import CVConfig
from cv.schemas import Detection


class PersonDetector(ABC):
    """Replaceable person-detection interface."""

    @abstractmethod
    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run person detection on a BGR frame; return person detections only."""

    @abstractmethod
    def close(self) -> None:
        """Release resources if needed."""


class YOLOPersonDetector(PersonDetector):
    """Ultralytics YOLO detector filtered to the person class."""

    def __init__(self, config: CVConfig | None = None, **overrides: Any) -> None:
        self.config = config or CVConfig()
        for key, value in overrides.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)

        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - env dependent
            raise ImportError(
                "ultralytics is required for YOLOPersonDetector. "
                "Install dependencies from requirements.txt into the project .venv."
            ) from exc

        self._model = YOLO(self.config.model_path)
        self._class_names: dict[int, str] = getattr(self._model, "names", {0: "person"}) or {
            0: "person"
        }

    @property
    def model(self) -> Any:
        return self._model

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if frame is None or frame.size == 0:
            return []

        predict_kwargs: dict[str, Any] = {
            "conf": self.config.confidence_threshold,
            "iou": self.config.iou_threshold,
            "imgsz": int(self.config.imgsz),
            "classes": [self.config.person_class_id],
            "verbose": self.config.verbose,
        }
        if self.config.device:
            predict_kwargs["device"] = self.config.device

        results = self._model.predict(frame, **predict_kwargs)
        return self._parse_results(results)

    def _parse_results(self, results: Any) -> list[Detection]:
        detections: list[Detection] = []
        if not results:
            return detections

        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)

        for bbox, conf, cls_id in zip(xyxy, confs, clss):
            if int(cls_id) != int(self.config.person_class_id):
                continue
            class_name = str(self._class_names.get(int(cls_id), "person"))
            detections.append(
                Detection(
                    bbox=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                    confidence=float(conf),
                    class_id=int(cls_id),
                    class_name=class_name,
                )
            )
        return detections

    def close(self) -> None:
        self._model = None
