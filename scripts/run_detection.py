#!/usr/bin/env python3
"""Run person detection (no tracking) on a video file or webcam."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running as `python scripts/run_detection.py` from repo root
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2

from cv.config import CVConfig
from cv.detector import YOLOPersonDetector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CrowdSafe person detection (YOLO, person class only)")
    parser.add_argument(
        "--source",
        default=None,
        help="Video path or webcam index (default: first video in data/input, else 0)",
    )
    parser.add_argument("--model", default="yolov8n.pt", help="Ultralytics YOLO weights path")
    parser.add_argument("--conf", type=float, default=0.15, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.50, help="NMS IoU threshold")
    parser.add_argument("--imgsz", type=int, default=1280, help="YOLO inference image size")
    parser.add_argument("--device", default="", help="Device override, e.g. cpu or 0")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame limit")
    parser.add_argument("--no-show", action="store_true", help="Disable OpenCV window")
    parser.add_argument(
        "--output",
        default="data/output/detections.jsonl",
        help="JSONL output path for per-frame detections",
    )
    return parser.parse_args()


def resolve_source(raw: str | None) -> str | int:
    if raw is None:
        input_dir = ROOT / "data" / "input"
        videos = sorted(input_dir.glob("*.mp4")) + sorted(input_dir.glob("*.avi"))
        if videos:
            return str(videos[0])
        return 0
    if raw.isdigit():
        return int(raw)
    return raw


def main() -> int:
    args = parse_args()
    source = resolve_source(args.source)
    config = CVConfig(
        model_path=args.model,
        confidence_threshold=args.conf,
        iou_threshold=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        show_visualization=not args.no_show,
        max_frames=args.max_frames,
    )
    detector = YOLOPersonDetector(config)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"ERROR: could not open source: {source}", file=sys.stderr)
        return 1

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    frame_id = 0
    with out_path.open("w", encoding="utf-8") as fh:
        while True:
            if args.max_frames is not None and frame_id >= args.max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break
            detections = detector.detect(frame)
            record = {
                "frame_id": frame_id,
                "person_count": len(detections),
                "detections": [d.to_dict() for d in detections],
            }
            fh.write(json.dumps(record) + "\n")

            if not args.no_show:
                for det in detections:
                    x1, y1, x2, y2 = [int(v) for v in det.bbox]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 180, 70), 2)
                    cv2.putText(
                        frame,
                        f"person {det.confidence:.2f}",
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (40, 180, 70),
                        2,
                    )
                cv2.putText(
                    frame,
                    f"People: {len(detections)} | Frame: {frame_id}",
                    (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (240, 240, 240),
                    2,
                )
                cv2.imshow("CrowdSafe Detection", frame)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
            frame_id += 1

    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    print(f"Wrote {frame_id} frames to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
