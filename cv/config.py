"""Central configuration for the CrowdSafe detection and tracking module."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class CVConfig:
    """All tunable settings for detection, tracking, density, and I/O.

    Density formula (relative occupancy, not calibrated physical density)
    ------------------------------------------------------------------
    When ``density_mode == "count"`` (default for demos):

        crowd_density = min(1.0, person_count / max_expected_people)

    When ``density_mode == "bbox_area"``:

        crowd_density = min(1.0, sum(bbox_areas) / (frame_area * density_scale))

    where ``bbox_areas`` are pixel areas of active person boxes and ``frame_area``
    is ``frame_width * frame_height``. This is a relative occupancy proxy only.
    It is **not** people-per-square-meter unless camera calibration and real-world
    ROI geometry are supplied (they are not in this MVP).

    Occupancy status thresholds use ``density_low`` / ``density_high`` against
    the same 0–1 density value.
    """

    # Model / detection
    # Lightweight default: yolov8n.pt — use yolov8s.pt for a sharper hackathon demo.
    model_path: str = "yolov8n.pt"
    confidence_threshold: float = 0.15
    iou_threshold: float = 0.45
    imgsz: int = 1280  # YOLO inference size — 1280 needed for small/distant people
    person_class_id: int = 0  # COCO "person"
    device: str = ""  # "" = ultralytics auto (cpu/cuda)

    # Tracking
    # "bytetrack" uses Ultralytics YOLO.track + bytetrack.yaml
    # "iou" uses a lightweight IoU association tracker (good for tests / CPU)
    tracker_backend: str = "bytetrack"
    tracker_config: str = "bytetrack.yaml"
    track_buffer: int = 30
    match_iou_threshold: float = 0.3
    max_track_id: int = 10_000

    # Crowd density / occupancy
    # Prefer "count" for meaningful occupancy status in demos; "bbox_area" often
    # saturates to 1.0 when many boxes cover the frame.
    density_mode: str = "count"  # "bbox_area" | "count"
    density_scale: float = 1.0
    max_expected_people: int = 25
    density_low: float = 0.35
    density_high: float = 0.70

    # I/O / visualization
    input_source: str | int = "data/input"
    output_dir: str = "data/output"
    save_json: bool = True
    save_annotated_video: bool = False
    show_visualization: bool = True
    visualization_window: str = "CrowdSafe CV"
    target_fps: float | None = None  # None = use source FPS when available
    max_frames: int | None = None  # None = process entire source
    write_frame_jsonl: bool = True

    # Live performance mode
    live_mode: bool = False  # enable live performance optimizations
    inference_every_n_frames: int = 1  # run YOLO every N frames (1 = every frame)
    display_width: int = 1280  # resize display window to this width (0 = no resize)

    # Display / demo overlay (does not affect detection coordinates)
    demo_mode: bool = False
    enhance_display: bool = True
    display_enhance_strength: float = 0.85
    box_thickness: int = 1
    box_style: str = "full"  # "full" | "corners"
    label_font_scale: float = 0.48
    hud_font_scale: float = 0.55
    show_hud: bool = True
    show_track_labels: bool = True
    show_confidence_labels: bool = False  # never show confidence in labels
    show_density_in_hud: bool = False  # hide raw density; occupancy status is clearer
    show_risk_panel: bool = True  # show bottleneck/risk panel in overlay
    camera_id: str = "01"  # displayed in HUD as "CAMERA XX"
    camera_label: str = ""  # optional extra label (e.g. "Main Entrance")

    # Tracking analytics (session-level; independent of visualization)
    analytics_enabled: bool = True
    trend_window: int = 30  # frames used for smoothed crowd trend
    trend_delta_threshold: float = 0.75  # min mean-count change to leave STABLE
    exit_grace_frames: int = 15  # missing frames before counting an exit
    # Relative motion (pixels / frame) — no physical calibration in this MVP
    motion_history_len: int = 8  # center samples used for smoothed velocity
    stationary_speed_threshold: float = 1.5  # px/frame below this → STATIONARY

    # Zone-based crowd analysis (optional; empty = disabled)
    zones: list[dict[str, Any]] = field(default_factory=list)
    zones_config_path: str | None = None
    zone_overlap_mode: str = "first"  # "first" | "all"
    use_default_zones: bool = False  # normalized left/center/right thirds

    # Bottleneck analysis (per-zone CV-level indicator)
    bottleneck_enabled: bool = True
    bottleneck_threshold: float = 0.50  # score >= this → bottleneck detected
    bottleneck_low_speed_threshold: float = 1.0  # px/frame below this → LOW_SPEED
    bottleneck_density_increase_threshold: float = 0.10  # min density delta for DENSITY_INCREASING
    bottleneck_directional_fraction_threshold: float = 0.60  # min moving fraction for DIRECTIONAL_CONCENTRATION
    bottleneck_density_history_window: int = 10  # frames for density trend

    # Misc
    verbose: bool = False

    def apply_demo_defaults(self) -> None:
        """Tune overlay + occupancy for a clean hackathon presentation."""
        self.demo_mode = True
        self.enhance_display = True
        self.display_enhance_strength = max(self.display_enhance_strength, 0.85)
        self.box_thickness = 1
        self.box_style = "full"
        self.show_hud = True
        self.show_track_labels = True
        self.show_confidence_labels = True
        self.show_density_in_hud = False
        self.density_mode = "count"
        self.max_expected_people = max(self.max_expected_people, 25)
        # Slightly stricter conf reduces oversized/weak boxes in demos.
        self.confidence_threshold = max(self.confidence_threshold, 0.10)
        # Enable normalized third-zones when no custom zones are configured.
        if not self.zones and not self.zones_config_path:
            self.use_default_zones = True

    def resolved_output_dir(self) -> Path:
        path = Path(self.output_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_path": self.model_path,
            "confidence_threshold": self.confidence_threshold,
            "iou_threshold": self.iou_threshold,
            "imgsz": self.imgsz,
            "person_class_id": self.person_class_id,
            "device": self.device,
            "demo_mode": self.demo_mode,
            "enhance_display": self.enhance_display,
            "show_density_in_hud": self.show_density_in_hud,
            "tracker_backend": self.tracker_backend,
            "tracker_config": self.tracker_config,
            "track_buffer": self.track_buffer,
            "match_iou_threshold": self.match_iou_threshold,
            "density_mode": self.density_mode,
            "density_scale": self.density_scale,
            "max_expected_people": self.max_expected_people,
            "density_low": self.density_low,
            "density_high": self.density_high,
            "show_visualization": self.show_visualization,
            "save_json": self.save_json,
            "save_annotated_video": self.save_annotated_video,
            "max_frames": self.max_frames,
            "analytics_enabled": self.analytics_enabled,
            "trend_window": self.trend_window,
            "trend_delta_threshold": self.trend_delta_threshold,
            "exit_grace_frames": self.exit_grace_frames,
            "motion_history_len": self.motion_history_len,
            "stationary_speed_threshold": self.stationary_speed_threshold,
            "zones_config_path": self.zones_config_path,
            "zone_overlap_mode": self.zone_overlap_mode,
            "use_default_zones": self.use_default_zones,
            "zones_count": len(self.zones),
            "bottleneck_enabled": self.bottleneck_enabled,
            "bottleneck_threshold": self.bottleneck_threshold,
            "bottleneck_low_speed_threshold": self.bottleneck_low_speed_threshold,
            "bottleneck_density_increase_threshold": self.bottleneck_density_increase_threshold,
            "bottleneck_directional_fraction_threshold": self.bottleneck_directional_fraction_threshold,
            "bottleneck_density_history_window": self.bottleneck_density_history_window,
            "live_mode": self.live_mode,
            "inference_every_n_frames": self.inference_every_n_frames,
            "display_width": self.display_width,
        }


def default_config(**overrides: Any) -> CVConfig:
    """Build a ``CVConfig``, applying optional keyword overrides."""
    cfg = CVConfig()
    for key, value in overrides.items():
        if not hasattr(cfg, key):
            raise AttributeError(f"Unknown CVConfig field: {key}")
        setattr(cfg, key, value)
    return cfg
