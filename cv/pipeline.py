"""End-to-end CrowdSafe detection + tracking pipeline."""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path
from typing import Generator, Iterable

import cv2
import numpy as np

from cv.config import CVConfig
from cv.crowd_analyzer import CrowdAnalyzer
from cv.detector import PersonDetector, YOLOPersonDetector
from cv.schemas import FrameResult
from cv.tracker import BaseTracker, ByteTrackTracker, create_tracker
from cv.tracking_analytics import TrackingAnalytics
from cv.visualization import draw_frame_overlay


class CrowdSafePipeline:
    """Person detection → multi-object tracking → crowd analysis.

    Public interface intended for later backend/API integration:

    - ``process_frame(frame, frame_id=..., timestamp=...)`` → ``FrameResult``
    - ``process_video(source)`` → yields / collects ``FrameResult``
    """

    def __init__(
        self,
        config: CVConfig | None = None,
        detector: PersonDetector | None = None,
        tracker: BaseTracker | None = None,
        analyzer: CrowdAnalyzer | None = None,
        analytics: TrackingAnalytics | None = None,
    ) -> None:
        self.config = config or CVConfig()
        self.analyzer = analyzer or CrowdAnalyzer(self.config)
        self.analytics = analytics
        if self.analytics is None and self.config.analytics_enabled:
            self.analytics = TrackingAnalytics(self.config)

        backend = (self.config.tracker_backend or "bytetrack").lower()
        self._bytetrack_mode = backend in {"bytetrack", "byte", "ultralytics"}

        if detector is not None:
            self.detector = detector
        elif self._bytetrack_mode:
            # ByteTrack owns detection internally; lazy-load detector only if needed.
            self.detector = None
        else:
            self.detector = YOLOPersonDetector(self.config)

        if tracker is not None:
            self.tracker = tracker
        elif self._bytetrack_mode:
            model = None
            if isinstance(self.detector, YOLOPersonDetector):
                model = self.detector.model
            self.tracker = ByteTrackTracker(self.config, model=model)
        else:
            self.tracker = create_tracker(self.config)

        self._source_label: str | None = None

    def reset(self) -> None:
        self.tracker.reset()
        if self.analytics is not None:
            self.analytics.reset()

    def process_frame(
        self,
        frame: np.ndarray,
        frame_id: int = 0,
        timestamp: float | None = None,
        source: str | None = None,
    ) -> FrameResult:
        """Run detection + tracking + analysis on a single BGR frame."""
        if frame is None or not hasattr(frame, "shape") or frame.size == 0:
            result = self.analyzer.analyze(
                frame_id=frame_id,
                tracks=[],
                timestamp=timestamp,
                frame_width=None,
                frame_height=None,
                source=source or self._source_label,
            )
            return self._attach_analytics(result)

        height, width = int(frame.shape[0]), int(frame.shape[1])

        if self._bytetrack_mode and isinstance(self.tracker, ByteTrackTracker):
            tracks = self.tracker.update([], frame=frame)
        else:
            if self.detector is None:
                self.detector = YOLOPersonDetector(self.config)
            detections = self.detector.detect(frame)
            tracks = self.tracker.update(detections, frame=frame)

        result = self.analyzer.analyze(
            frame_id=frame_id,
            tracks=tracks,
            timestamp=timestamp,
            frame_width=width,
            frame_height=height,
            source=source or self._source_label,
        )
        return self._attach_analytics(result)

    def _attach_analytics(self, result: FrameResult) -> FrameResult:
        if self.analytics is None or not self.config.analytics_enabled:
            return result
        snapshot = self.analytics.update(
            result.frame_id,
            result.tracks,
            occupancy=result.occupancy_status,
            frame_width=result.frame_width,
            frame_height=result.frame_height,
        )
        result.analytics = snapshot
        return result

    def process_video(
        self,
        source: str | int | None = None,
        *,
        collect: bool = False,
        visualize: bool | None = None,
    ) -> list[FrameResult] | Generator[FrameResult, None, None]:
        """Process a video file path, webcam index, or configured input source.

        Parameters
        ----------
        source:
            File path, webcam index (e.g. ``0``), or ``None`` to use
            ``config.input_source``.
        collect:
            If ``True``, return a list of all ``FrameResult`` objects.
            If ``False``, return a generator (lower memory — preferred).
        visualize:
            Override ``config.show_visualization``.
        """
        resolved = self._resolve_source(source)
        self._source_label = str(resolved)
        self.reset()

        generator = self._iter_video(resolved, visualize=visualize)
        if collect:
            return list(generator)
        return generator

    def _resolve_source(self, source: str | int | None) -> str | int:
        if source is not None:
            return source
        src = self.config.input_source
        if isinstance(src, int):
            return src
        path = Path(str(src))
        if path.is_dir():
            videos = sorted(
                list(path.glob("*.mp4"))
                + list(path.glob("*.avi"))
                + list(path.glob("*.mov"))
                + list(path.glob("*.mkv"))
            )
            if not videos:
                raise FileNotFoundError(
                    f"No video files found in {path}. Place a video in data/input/ "
                    "or pass an explicit source path / webcam index."
                )
            return str(videos[0])
        return str(src)

    def _iter_video(
        self,
        source: str | int,
        *,
        visualize: bool | None = None,
    ) -> Generator[FrameResult, None, None]:
        show = self.config.show_visualization if visualize is None else visualize
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video source: {source}")

        source_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        if source_fps <= 1e-3:
            source_fps = 30.0

        # In live mode use target_fps for display pacing; otherwise use source FPS.
        live = self.config.live_mode
        display_fps = float(self.config.target_fps or source_fps) if live else source_fps
        inference_every = max(1, int(self.config.inference_every_n_frames))
        display_w = int(self.config.display_width) if self.config.display_width else 0

        writer: cv2.VideoWriter | None = None
        jsonl_file = None
        out_dir = self.config.resolved_output_dir()

        # Live-mode state
        last_tracks = []
        last_result: FrameResult | None = None
        inference_counter = 0
        fps_history: deque[float] = deque(maxlen=60)
        inference_fps_history: deque[float] = deque(maxlen=60)
        wait_ms = max(1, int(1000.0 / display_fps)) if live else 1

        try:
            if self.config.save_json and self.config.write_frame_jsonl:
                jsonl_path = out_dir / "frames.jsonl"
                jsonl_file = open(jsonl_path, "w", encoding="utf-8")

            frame_id = 0
            while True:
                if self.config.max_frames is not None and frame_id >= self.config.max_frames:
                    break

                ok, frame = cap.read()
                if not ok:
                    break

                t_frame_start = time.perf_counter()
                timestamp = frame_id / source_fps if source_fps > 0 else None

                should_infer = (inference_counter % inference_every == 0)

                if should_infer or last_result is None:
                    # Full inference frame
                    t_infer_start = time.perf_counter()
                    result = self.process_frame(
                        frame,
                        frame_id=frame_id,
                        timestamp=timestamp,
                        source=str(source),
                    )
                    t_infer_end = time.perf_counter()
                    inference_fps_history.append(t_infer_end - t_infer_start)
                    last_result = result
                    last_tracks = list(result.tracks)
                else:
                    # Skipped frame — reuse last tracks, do NOT advance analytics motion history
                    h, w = frame.shape[:2]
                    result = FrameResult(
                        frame_id=frame_id,
                        timestamp=timestamp,
                        person_count=last_result.person_count,
                        tracks=last_tracks,
                        crowd_density=last_result.crowd_density,
                        occupancy_status=last_result.occupancy_status,
                        frame_width=w,
                        frame_height=h,
                        source=str(source),
                        analytics=last_result.analytics,
                    )

                inference_counter += 1

                # FPS tracking
                t_frame_end = time.perf_counter()
                fps_history.append(t_frame_end - t_frame_start)
                if fps_history:
                    actual_fps = 1.0 / (sum(fps_history) / len(fps_history))
                else:
                    actual_fps = 0.0
                result.fps = round(actual_fps, 1)
                # Inference FPS (how fast the model runs, not display FPS)
                if inference_fps_history:
                    infer_fps = 1.0 / (sum(inference_fps_history) / len(inference_fps_history))
                    result.inference_fps = round(infer_fps, 1)
                else:
                    result.inference_fps = None

                if jsonl_file is not None:
                    jsonl_file.write(json.dumps(result.to_dict()) + "\n")

                if show or self.config.save_annotated_video:
                    annotated = draw_frame_overlay(frame, result, self.config)

                    if show:
                        # Resize display copy to display_width (preserves aspect ratio)
                        if display_w > 0:
                            dh, dw = annotated.shape[:2]
                            if dw != display_w:
                                scale_f = display_w / dw
                                interp = cv2.INTER_NEAREST if live else cv2.INTER_LINEAR
                                display_frame = cv2.resize(
                                    annotated,
                                    (display_w, max(1, int(dh * scale_f))),
                                    interpolation=interp,
                                )
                            else:
                                display_frame = annotated
                        else:
                            display_frame = annotated

                        cv2.imshow(self.config.visualization_window, display_frame)
                        key = cv2.waitKey(wait_ms) & 0xFF
                        if key in (27, ord("q")):
                            break

                    if self.config.save_annotated_video:
                        if writer is None:
                            # Write at source FPS (not display FPS) so video speed is preserved
                            h, w = annotated.shape[:2]
                            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                            writer = cv2.VideoWriter(
                                str(out_dir / "annotated.mp4"),
                                fourcc,
                                source_fps,
                                (w, h),
                            )
                        writer.write(annotated)

                yield result
                frame_id += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if jsonl_file is not None:
                jsonl_file.close()
            if show:
                try:
                    cv2.destroyWindow(self.config.visualization_window)
                except cv2.error:
                    cv2.destroyAllWindows()

            if self.config.save_json:
                out_dir.mkdir(parents=True, exist_ok=True)


def save_results_summary(results: Iterable[FrameResult], output_dir: str | Path) -> Path:
    """Write a compact summary JSON for a processed clip."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    results_list = list(results)
    last_analytics = None
    for result in reversed(results_list):
        if result.analytics is not None and hasattr(result.analytics, "to_dict"):
            last_analytics = result.analytics.to_dict()
            break
    payload = {
        "frame_count": len(results_list),
        "max_person_count": max((r.person_count for r in results_list), default=0),
        "unique_track_ids": sorted({t.track_id for r in results_list for t in r.tracks}),
        "analytics": last_analytics,
        "frames": [r.to_dict() for r in results_list],
    }
    path = out / "summary.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if last_analytics is not None:
        analytics_path = out / "analytics.json"
        analytics_path.write_text(json.dumps(last_analytics, indent=2), encoding="utf-8")
    return path
