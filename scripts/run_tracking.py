#!/usr/bin/env python3
"""Run person detection + multi-object tracking on a video file or webcam."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cv.config import CVConfig
from cv.pipeline import CrowdSafePipeline, save_results_summary


def _detect_device() -> str:
    """Return 'cuda' if available, else 'cpu'."""
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CrowdSafe person tracking (YOLO + ByteTrack/IoU) with crowd metrics"
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Video path or webcam index (default: first video in data/input, else 0)",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="Ultralytics YOLO weights (e.g. yolov8n.pt or yolov8s.pt for higher quality)",
    )
    parser.add_argument("--conf", type=float, default=0.15, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.50, help="NMS IoU threshold")
    parser.add_argument(
        "--imgsz",
        type=int,
        default=1280,
        help="YOLO inference image size (e.g. 640 or 1280 for small/distant people)",
    )
    parser.add_argument(
        "--tracker",
        default="bytetrack",
        choices=["bytetrack", "iou"],
        help="Tracking backend",
    )
    parser.add_argument("--device", default="", help="Device override, e.g. cpu or 0")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame limit")
    parser.add_argument("--no-show", action="store_true", help="Disable OpenCV window")
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Write annotated video to data/output/annotated.mp4 (source video is never overwritten)",
    )
    parser.add_argument("--output-dir", default="data/output", help="Output directory")
    parser.add_argument(
        "--density-mode",
        default="count",
        choices=["bbox_area", "count"],
        help="Relative occupancy mode (count is clearer for demos)",
    )
    parser.add_argument(
        "--max-people",
        type=int,
        default=25,
        help="Expected capacity for count-based occupancy",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Clean hackathon presentation mode (thin boxes, HUD, mild brightness enhance)",
    )
    parser.add_argument(
        "--no-enhance",
        action="store_true",
        help="Disable display brightness/contrast enhancement",
    )
    parser.add_argument(
        "--box-style",
        default="full",
        choices=["corners", "full"],
        help="full = thin rectangles (default); corners = L-brackets",
    )
    parser.add_argument(
        "--show-rel-occupancy",
        action="store_true",
        help="Show relative occupancy %% in HUD (off by default)",
    )
    parser.add_argument(
        "--zones",
        default=None,
        help="Path to zones JSON (rect/polygon, absolute or *_norm). Demo enables default thirds if omitted.",
    )
    parser.add_argument(
        "--zone-overlap",
        default="first",
        choices=["first", "all"],
        help="Overlapping zone policy: first match wins, or count in all",
    )
    # Live performance mode
    parser.add_argument(
        "--live",
        action="store_true",
        help="Enable live performance mode (skip inference on alternate frames, resize display)",
    )
    parser.add_argument(
        "--target-fps",
        type=float,
        default=15.0,
        help="Target FPS for live mode (default: 15)",
    )
    parser.add_argument(
        "--inference-every",
        type=int,
        default=2,
        help="Run YOLO inference every N frames in live mode (default: 2)",
    )
    parser.add_argument(
        "--display-width",
        type=int,
        default=1280,
        help="Display window width in live mode (default: 1280, 0=no resize)",
    )
    return parser.parse_args()


def resolve_source(raw: str | None) -> str | int:
    if raw is None:
        input_dir = ROOT / "data" / "input"
        videos = (
            sorted(input_dir.glob("*.mp4"))
            + sorted(input_dir.glob("*.avi"))
            + sorted(input_dir.glob("*.mov"))
            + sorted(input_dir.glob("*.mkv"))
        )
        if videos:
            return str(videos[0])
        return 0
    if raw.isdigit():
        return int(raw)
    return raw


def main() -> int:
    args = parse_args()
    source = resolve_source(args.source)
    # Auto-load zones from data/input/zones.json if no zones specified
    zones_path = args.zones
    if zones_path is None:
        default_zones = ROOT / "data" / "input" / "zones.json"
        if default_zones.is_file():
            zones_path = str(default_zones)

    # Auto-detect CUDA if device not specified
    device = args.device
    if not device:
        device = _detect_device()

    config = CVConfig(
        model_path=args.model,
        confidence_threshold=args.conf,
        iou_threshold=args.iou,
        imgsz=args.imgsz,
        tracker_backend=args.tracker,
        device=device,
        show_visualization=not args.no_show,
        save_annotated_video=args.save_video,
        output_dir=args.output_dir,
        max_frames=args.max_frames,
        density_mode=args.density_mode,
        max_expected_people=args.max_people,
        enhance_display=not args.no_enhance,
        show_density_in_hud=args.show_rel_occupancy,
        box_style=args.box_style,
        zones_config_path=zones_path,
        zone_overlap_mode=args.zone_overlap,
        save_json=True,
        write_frame_jsonl=True,
        live_mode=args.live,
        target_fps=args.target_fps,
        inference_every_n_frames=args.inference_every,
        display_width=args.display_width,
    )
    if args.demo:
        config.apply_demo_defaults()
        config.enhance_display = not args.no_enhance
        config.show_density_in_hud = args.show_rel_occupancy
        config.density_mode = args.density_mode
        config.max_expected_people = args.max_people
        config.box_style = args.box_style
        config.confidence_threshold = args.conf
        config.imgsz = args.imgsz
        config.model_path = args.model
        config.zone_overlap_mode = args.zone_overlap
        if args.zones:
            config.zones_config_path = args.zones
            config.use_default_zones = False

    pipeline = CrowdSafePipeline(config)
    print(f"Source: {source}")
    print(
        f"Tracker: {config.tracker_backend} | Model: {config.model_path} | "
        f"imgsz: {config.imgsz} | conf: {config.confidence_threshold} | device: {config.device}"
    )
    if config.demo_mode:
        print("Demo mode: ON (clean HUD + thin boxes + display enhance)")
    if config.live_mode:
        print(
            f"Live mode: ON (inference every {config.inference_every_n_frames} frames, "
            f"target {config.target_fps:.0f} FPS, display {config.display_width}px)"
        )

    results = pipeline.process_video(source, collect=True, visualize=not args.no_show)
    summary_path = save_results_summary(results, config.resolved_output_dir())
    max_count = max((r.person_count for r in results), default=0)
    unique_ids = sorted({t.track_id for r in results for t in r.tracks})
    print(f"Processed {len(results)} frames")
    print(f"Max person count: {max_count}")
    print(f"Unique track IDs: {unique_ids}")

    last = results[-1] if results else None
    if last is not None and last.analytics is not None:
        a = last.analytics.to_dict()
        print(
            "Analytics: "
            f"people={a['people_count']} unique={a['unique_tracks']} "
            f"max={a['max_people']} avg={a['average_people']} "
            f"entries={a['entries']} exits={a['exits']} "
            f"occupancy={a['occupancy']} trend={a['crowd_trend']}"
        )
        if a.get("zones"):
            print("Zones:")
            for z in a["zones"]:
                print(
                    f"  - {z['zone_id']}: count={z['people_count']} "
                    f"density={z['relative_density']} occupancy={z['occupancy']} "
                    f"avg_speed={z['average_speed_px_per_frame']} "
                    f"dir={z['dominant_direction']} stationary%={z['stationary_percentage']}"
                )
            print(f"  unassigned: {a.get('unassigned_track_ids', [])}")
        print(f"Analytics JSON: {Path(args.output_dir) / 'analytics.json'}")

    print(f"Summary: {summary_path}")
    print(f"Per-frame JSONL: {Path(args.output_dir) / 'frames.jsonl'}")
    if args.save_video:
        print(f"Annotated video: {Path(args.output_dir) / 'annotated.mp4'}")
        print(f"Original source left unchanged: {source}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
