from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from cv.config import CVConfig
from cv.pipeline import CrowdSafePipeline
from cv.backend_adapter import frame_result_to_backend
from cv.visualization import draw_frame_overlay

from live_monitoring.live_monitor import (
    StatefulCCTVMonitor,
)

from api.live_state_api import (
    start_api_server,
    store as live_state_store,
)


ROOT = Path(
    __file__
).resolve().parents[1]

VIDEO = (
    ROOT
    / "data"
    / "input"
    / "mot20-03.mp4"
)

ZONES = (
    ROOT
    / "data"
    / "input"
    / "zones.json"
)

OUTPUT_JSON = (
    ROOT
    / "data"
    / "output"
    / "live_cctv_results.json"
)

OUTPUT_VIDEO = (
    ROOT
    / "data"
    / "output"
    / "live_cctv_alert_demo.mp4"
)


def main() -> int:

    parser = argparse.ArgumentParser(
        description=(
            "CrowdSafe real CCTV monitoring demo"
        )
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help=(
            "Maximum number of frames to process."
        ),
    )

    args = parser.parse_args()

    # ------------------------------------------------------
    # Live state API (FastAPI in background thread)
    # ------------------------------------------------------

    if start_api_server(
        host="127.0.0.1",
        port=8000,
    ):

        print(
            "Live API serving on "
            "http://127.0.0.1:8000/api/live-state"
        )

    # ------------------------------------------------------
    # Validate inputs
    # ------------------------------------------------------

    if not VIDEO.is_file():

        raise FileNotFoundError(
            f"CCTV video not found: {VIDEO}"
        )

    if not ZONES.is_file():

        raise FileNotFoundError(
            f"Zones file not found: {ZONES}"
        )

    # ------------------------------------------------------
    # CV configuration
    # ------------------------------------------------------

    config = CVConfig(
        model_path="yolov8s.pt",
        confidence_threshold=0.25,
        iou_threshold=0.50,
        imgsz=1280,
        tracker_backend="bytetrack",
        analytics_enabled=True,
        show_visualization=False,
        save_annotated_video=False,
        save_json=False,
        write_frame_jsonl=False,
        zones_config_path=str(ZONES),
        zone_overlap_mode="first",
    )

    pipeline = CrowdSafePipeline(
        config
    )

    monitor = StatefulCCTVMonitor()

    results = []

    # ------------------------------------------------------
    # Open source video
    # ------------------------------------------------------

    capture = cv2.VideoCapture(
        str(VIDEO)
    )

    if not capture.isOpened():

        raise RuntimeError(
            f"Could not open video: {VIDEO}"
        )

    fps = (
        capture.get(
            cv2.CAP_PROP_FPS
        )
        or 25.0
    )

    width = int(
        capture.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    height = int(
        capture.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )

    if width <= 0 or height <= 0:

        capture.release()

        raise RuntimeError(
            "Could not determine video dimensions."
        )

    # ------------------------------------------------------
    # Output video writer
    # ------------------------------------------------------

    OUTPUT_VIDEO.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fourcc = cv2.VideoWriter_fourcc(
        *"mp4v"
    )

    writer = cv2.VideoWriter(
        str(OUTPUT_VIDEO),
        fourcc,
        fps,
        (
            width,
            height,
        ),
    )

    if not writer.isOpened():

        capture.release()

        raise RuntimeError(
            "Could not create output video."
        )

    print(
        "Starting real CCTV -> CrowdSafe pipeline"
    )

    print(
        f"Video: {VIDEO}"
    )

    print(
        f"Output video: {OUTPUT_VIDEO}"
    )

    if args.max_frames is not None:

        print(
            f"Max frames: "
            f"{args.max_frames}"
        )

    print()

    # ------------------------------------------------------
    # Run CV pipeline
    # ------------------------------------------------------

    cv_results = pipeline.process_video(
        str(VIDEO),
        collect=False,
        visualize=False,
    )

    try:

        for frame_number, frame_result in enumerate(
            cv_results,
            start=1,
        ):

            if (
                args.max_frames is not None
                and frame_number
                > args.max_frames
            ):
                break

            # ----------------------------------------------
            # Read matching original frame
            # ----------------------------------------------

            ok, frame = capture.read()

            if not ok:

                print(
                    "Source video ended."
                )

                break

            # ----------------------------------------------
            # CV -> backend
            # ----------------------------------------------

            payload = (
                frame_result_to_backend(
                    frame_result
                )
            )

            # ----------------------------------------------
            # Stateful CrowdSafe backend
            # ----------------------------------------------

            live_result = (
                monitor.process_frame(
                    payload
                )
            )

            live_state_store.update(
                live_result
            )

            results.append(
                live_result
            )

            # ----------------------------------------------
            # Visualize CCTV
            # ----------------------------------------------

            annotated = draw_frame_overlay(
                frame,
                frame_result,
                config,
                alert=live_result.get(
                    "alert"
                ),
            )

            writer.write(
                annotated
            )

            # ----------------------------------------------
            # Terminal progress
            # ----------------------------------------------

            if (
                frame_number == 1
                or frame_number % 25 == 0
            ):

                overall = (
                    live_result[
                        "overall"
                    ]
                )

                print(
                    f"Frame {frame_number} | "
                    f"people={overall['total_people']} | "
                    f"risk={overall['risk']}"
                )

                for zone_id, zone in (
                    live_result[
                        "zones"
                    ].items()
                ):

                    print(
                        f"  {zone_id}: "
                        f"count={zone['cctv_people']} "
                        f"fused={zone['fused_people']:.2f} "
                        f"risk={zone['risk']} "
                        f"warning={zone['warning_level']}"
                    )

                alert = (
                    live_result.get(
                        "alert"
                    )
                )

                if (
                    alert
                    and alert.get(
                        "active",
                        False,
                    )
                ):

                    print(
                        f"  ALERT: "
                        f"{alert['level']} | "
                        f"{alert['zone']} | "
                        f"remaining="
                        f"{alert['remaining_seconds']}s"
                    )

                print()

    finally:

        capture.release()
        writer.release()
        live_state_store.mark_stopped()

    # ------------------------------------------------------
    # Save backend results
    # ------------------------------------------------------

    with OUTPUT_JSON.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            indent=2,
        )

    print(
        f"Processed "
        f"{len(results)} CCTV frames."
    )

    print(
        f"Results saved to: "
        f"{OUTPUT_JSON}"
    )

    print(
        f"Annotated CCTV saved to: "
        f"{OUTPUT_VIDEO}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )