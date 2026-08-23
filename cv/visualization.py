"""Professional CCTV-style visualization overlays for CrowdSafe CV.

Provides:
- CCTV HUD
- Risk analysis panel
- Tracking bounding boxes
- Track IDs
- Persistent CrowdSafe alert overlay
- Recommended intervention overlay

The original frame is never mutated.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from typing import Any

import cv2
import numpy as np

from cv.config import CVConfig
from cv.schemas import FrameResult, TrackResult


# ---------------------------------------------------------------------------
# Colour palette (BGR)
# ---------------------------------------------------------------------------

_ACCENT = (0, 200, 255)
_ACCENT_DIM = (0, 140, 200)

_HUD_FG = (235, 235, 235)
_HUD_BG = (18, 18, 18)
_HUD_BG_ALPHA = 0.82

_LABEL_BG = (18, 18, 18)

_RISK_BG = (12, 12, 12)
_RISK_HIGH = (60, 60, 220)
_RISK_MED = (30, 180, 220)
_RISK_LOW = (60, 200, 120)

_ALERT_HIGH = (60, 60, 220)
_ALERT_VERY_HIGH = (40, 70, 255)
_ALERT_CRITICAL = (20, 20, 255)

_DIM = (140, 140, 140)


# ---------------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------------

def _scale_for_frame(
    width: int,
    height: int,
) -> float:
    diagonal = float(
        np.hypot(width, height)
    )

    baseline = float(
        np.hypot(1280, 720)
    )

    return max(
        1.0,
        min(
            3.5,
            diagonal / baseline,
        ),
    )


def _font(
    scale: float,
) -> tuple[int, float, int]:
    font = cv2.FONT_HERSHEY_SIMPLEX

    font_scale = 0.45 * scale

    thickness = max(
        1,
        int(
            round(1.0 * scale)
        ),
    )

    return (
        font,
        font_scale,
        thickness,
    )


def enhance_frame_for_display(
    frame: np.ndarray,
    config: CVConfig,
) -> np.ndarray:
    if not config.enhance_display:
        return frame

    strength = float(
        config.display_enhance_strength
    )

    strength = max(
        0.0,
        min(
            1.0,
            strength,
        ),
    )

    if strength <= 0:
        return frame

    # Faster enhancement in live mode.
    if config.live_mode:
        alpha = (
            1.10
            + 0.30 * strength
        )

        beta = int(
            15 * strength
        )

        return cv2.convertScaleAbs(
            frame,
            alpha=alpha,
            beta=beta,
        )

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY,
    )

    mean_luma = float(
        np.mean(gray)
    )

    if mean_luma < 70:
        strength = max(
            strength,
            0.90,
        )
    elif mean_luma < 100:
        strength = max(
            strength,
            0.75,
        )

    alpha = (
        1.10
        + 0.70 * strength
    )

    beta = int(
        28 * strength
    )

    lifted = cv2.convertScaleAbs(
        frame,
        alpha=alpha,
        beta=beta,
    )

    lab = cv2.cvtColor(
        lifted,
        cv2.COLOR_BGR2LAB,
    )

    luminance, a_ch, b_ch = cv2.split(
        lab
    )

    clip = (
        2.0
        + 3.5 * strength
    )

    clahe = cv2.createCLAHE(
        clipLimit=clip,
        tileGridSize=(8, 8),
    )

    enhanced_l = clahe.apply(
        luminance
    )

    enhanced = cv2.cvtColor(
        cv2.merge(
            [
                enhanced_l,
                a_ch,
                b_ch,
            ]
        ),
        cv2.COLOR_LAB2BGR,
    )

    blend = (
        0.65
        + 0.30 * strength
    )

    return cv2.addWeighted(
        enhanced,
        blend,
        frame,
        1.0 - blend,
        0,
    )


def clip_bbox(
    bbox: tuple[
        float,
        float,
        float,
        float,
    ],
    width: int,
    height: int,
) -> tuple[
    int,
    int,
    int,
    int,
] | None:

    x1, y1, x2, y2 = bbox

    x1_i = int(
        max(
            0,
            min(
                width - 1,
                round(x1),
            ),
        )
    )

    y1_i = int(
        max(
            0,
            min(
                height - 1,
                round(y1),
            ),
        )
    )

    x2_i = int(
        max(
            0,
            min(
                width - 1,
                round(x2),
            ),
        )
    )

    y2_i = int(
        max(
            0,
            min(
                height - 1,
                round(y2),
            ),
        )
    )

    if (
        x2_i <= x1_i
        or y2_i <= y1_i
    ):
        return None

    return (
        x1_i,
        y1_i,
        x2_i,
        y2_i,
    )


def _format_timestamp(
    result: FrameResult,
    config: CVConfig,
) -> str:

    if result.timestamp is not None:

        total_seconds = float(
            result.timestamp
        )

        hours = int(
            total_seconds // 3600
        ) % 24

        minutes = int(
            total_seconds % 3600
        ) // 60

        seconds = int(
            total_seconds % 60
        )

        return (
            f"{hours:02d}:"
            f"{minutes:02d}:"
            f"{seconds:02d}"
        )

    now = (
        datetime.now(
            timezone.utc
        ).astimezone()
    )

    return now.strftime(
        "%H:%M:%S"
    )


def _format_date(
    result: FrameResult,
    config: CVConfig,
) -> str:
    return (
        datetime.now(
            timezone.utc
        ).astimezone().strftime(
            "%d-%m-%Y"
        )
    )


# ---------------------------------------------------------------------------
# HUD
# ---------------------------------------------------------------------------

def _draw_hud(
    canvas: np.ndarray,
    result: FrameResult,
    config: CVConfig,
    scale: float,
) -> int:

    _, width = canvas.shape[:2]

    font, font_scale, thickness = _font(
        scale
    )

    camera_label = (
        f"CAMERA {config.camera_id}"
    )

    if config.camera_label:
        camera_label += (
            f" | {config.camera_label}"
        )

    date_str = _format_date(
        result,
        config,
    )

    time_str = _format_timestamp(
        result,
        config,
    )

    line1 = (
        f"CROWDSAFE | "
        f"{camera_label} | "
        f"{date_str} {time_str}"
    )

    tracking = (
        "ACTIVE"
        if result.person_count > 0
        else "IDLE"
    )

    occupancy = (
        result.occupancy_status
        .upper()
    )

    fps_parts = []

    if result.fps is not None:
        fps_parts.append(
            f"FPS: {result.fps:.1f}"
        )

    if result.inference_fps is not None:
        fps_parts.append(
            f"INF: {result.inference_fps:.1f}"
        )

    fps_string = ""

    if fps_parts:
        fps_string = (
            "  |  "
            + "  |  ".join(fps_parts)
        )

    line2 = (
        f"PEOPLE: {result.person_count}"
        f"  |  TRACKING: {tracking}"
        f"  |  OCCUPANCY: {occupancy}"
        f"{fps_string}"
    )

    (
        _,
        line1_h,
    ), line1_bl = cv2.getTextSize(
        line1,
        font,
        font_scale,
        thickness,
    )

    (
        _,
        line2_h,
    ), line2_bl = cv2.getTextSize(
        line2,
        font,
        font_scale * 0.90,
        max(
            1,
            thickness - 1,
        ),
    )

    pad_x = max(
        10,
        int(12 * scale),
    )

    pad_y = max(
        6,
        int(8 * scale),
    )

    gap = max(
        2,
        int(3 * scale),
    )

    bar_height = (
        pad_y
        + line1_h
        + line1_bl
        + gap
        + line2_h
        + line2_bl
        + pad_y
    )

    overlay = canvas.copy()

    cv2.rectangle(
        overlay,
        (0, 0),
        (width, bar_height),
        _HUD_BG,
        -1,
    )

    cv2.addWeighted(
        overlay,
        _HUD_BG_ALPHA,
        canvas,
        1.0 - _HUD_BG_ALPHA,
        0,
        canvas,
    )

    cv2.line(
        canvas,
        (0, bar_height - 1),
        (width, bar_height - 1),
        _ACCENT,
        max(
            1,
            int(scale),
        ),
    )

    y_cursor = (
        pad_y + line1_h
    )

    cv2.putText(
        canvas,
        line1,
        (
            pad_x,
            y_cursor,
        ),
        font,
        font_scale,
        _HUD_FG,
        thickness,
        cv2.LINE_AA,
    )

    y_cursor += (
        gap
        + line2_h
        + line2_bl
    )

    cv2.putText(
        canvas,
        line2,
        (
            pad_x,
            y_cursor,
        ),
        font,
        font_scale * 0.90,
        _ACCENT,
        max(
            1,
            thickness - 1,
        ),
        cv2.LINE_AA,
    )

    return bar_height


# ---------------------------------------------------------------------------
# Risk panel
# ---------------------------------------------------------------------------

def _risk_label(
    value: str,
) -> tuple[int, int, int]:

    value_upper = value.upper()

    if value_upper in (
        "HIGH",
        "DETECTED",
        "INCREASING",
    ):
        return _RISK_HIGH

    if value_upper in (
        "MEDIUM",
        "MED",
    ):
        return _RISK_MED

    if value_upper in (
        "LOW",
        "CLEAR",
        "STABLE",
        "DECREASING",
    ):
        return _RISK_LOW

    return _DIM


def compute_risk_panel_data(
    result: FrameResult,
    config: CVConfig,
) -> tuple[
    list[dict[str, str]],
    list[str],
]:

    analytics = result.analytics

    analytics_tracks = list(
        getattr(
            analytics,
            "tracks",
            [],
        )
        if analytics
        else []
    )

    active_meta = [
        track
        for track in analytics_tracks
        if getattr(
            track,
            "active",
            True,
        )
    ]

    bottlenecks = getattr(
        analytics,
        "bottlenecks",
        [],
    ) if analytics else []

    worst_bottleneck = None

    if bottlenecks:

        worst_bottleneck = max(
            (
                item.to_dict()
                if hasattr(
                    item,
                    "to_dict",
                )
                else item
                for item in bottlenecks
            ),
            key=lambda item:
                item.get(
                    "bottleneck_score",
                    0,
                ),
        )

    zones = getattr(
        analytics,
        "zones",
        [],
    ) if analytics else []

    total_capacity = 0
    total_people_in_zones = 0
    exit_zone = None

    for zone in zones:

        zone_data = (
            zone.to_dict()
            if hasattr(
                zone,
                "to_dict",
            )
            else zone
        )

        capacity = zone_data.get(
            "capacity"
        )

        if capacity is not None:
            total_capacity += int(
                capacity
            )

        total_people_in_zones += int(
            zone_data.get(
                "people_count",
                0,
            )
        )

        zone_name = str(
            zone_data.get(
                "name",
                "",
            )
        ).lower()

        if "exit" in zone_name:
            exit_zone = zone_data

    people_count = max(
        total_people_in_zones,
        result.person_count,
    )

    # ------------------------------------------------------
    # Density
    # ------------------------------------------------------

    density_label = str(
        getattr(
            result,
            "occupancy_status",
            "LOW",
        )
    ).upper()

    density_pct = "--"

    if total_capacity > 0:

        density_percentage = min(
            100.0,
            max(
                0.0,
                (
                    people_count
                    / total_capacity
                    * 100.0
                ),
            ),
        )

        density_pct = (
            f"{density_percentage:.0f}%"
        )

    # ------------------------------------------------------
    # Average speed
    # ------------------------------------------------------

    if active_meta:

        average_speed = (
            sum(
                getattr(
                    track,
                    "speed_px_per_frame",
                    0.0,
                )
                for track
                in active_meta
            )
            / len(active_meta)
        )

    elif zones:

        zone_speeds = []

        for zone in zones:

            zone_data = (
                zone.to_dict()
                if hasattr(
                    zone,
                    "to_dict",
                )
                else zone
            )

            count = int(
                zone_data.get(
                    "people_count",
                    0,
                )
            )

            if count > 0:

                zone_speeds.extend(
                    [
                        zone_data.get(
                            "average_speed_px_per_frame",
                            0.0,
                        )
                    ]
                    * count
                )

        average_speed = (
            sum(zone_speeds)
            / len(zone_speeds)
            if zone_speeds
            else 0.0
        )

    else:
        average_speed = 0.0

    average_speed_label = (
        f"{average_speed:.2f} px/f"
    )

    # ------------------------------------------------------
    # Speed risk
    # ------------------------------------------------------

    low_threshold = float(
        config.bottleneck_low_speed_threshold
    )

    high_threshold = (
        low_threshold * 3.0
    )

    if average_speed < low_threshold:

        speed_risk_label = "LOW"

        speed_risk_value = min(
            100.0,
            (
                1.0
                - (
                    average_speed
                    / max(
                        low_threshold,
                        0.01,
                    )
                )
            )
            * 100.0,
        )

    elif average_speed < high_threshold:

        speed_risk_label = "MEDIUM"

        speed_risk_value = min(
            100.0,
            (
                (
                    average_speed
                    - low_threshold
                )
                / max(
                    high_threshold
                    - low_threshold,
                    0.01,
                )
            )
            * 100.0,
        )

    else:

        speed_risk_label = "HIGH"

        speed_risk_value = min(
            100.0,
            (
                average_speed
                / max(
                    high_threshold,
                    0.01,
                )
            )
            * 100.0,
        )

    speed_risk_pct = (
        f"{speed_risk_value:.0f}%"
    )

    # ------------------------------------------------------
    # Flow
    # ------------------------------------------------------

    if active_meta:

        moving_tracks = [
            track
            for track in active_meta
            if not getattr(
                track,
                "is_stationary",
                True,
            )
            and getattr(
                track,
                "direction",
                "STATIONARY",
            ) != "STATIONARY"
        ]

        if moving_tracks:

            directions = [
                getattr(
                    track,
                    "direction",
                    "STATIONARY",
                )
                for track
                in moving_tracks
            ]

            most_common = (
                Counter(
                    directions
                ).most_common(1)[0]
            )

            flow_label = most_common[0]

            flow_percentage = (
                most_common[1]
                / len(directions)
                * 100.0
            )

            flow_pct = (
                f"{flow_percentage:.0f}%"
            )

        else:

            flow_label = "STATIONARY"
            flow_pct = "--"

    elif zones:

        direction_votes = []

        for zone in zones:

            zone_data = (
                zone.to_dict()
                if hasattr(
                    zone,
                    "to_dict",
                )
                else zone
            )

            direction = zone_data.get(
                "dominant_direction",
                "STATIONARY",
            )

            count = int(
                zone_data.get(
                    "people_count",
                    0,
                )
            )

            if (
                direction != "STATIONARY"
                and count > 0
            ):

                direction_votes.extend(
                    [direction] * count
                )

        if direction_votes:

            most_common = (
                Counter(
                    direction_votes
                ).most_common(1)[0]
            )

            flow_label = most_common[0]

            flow_percentage = (
                most_common[1]
                / len(direction_votes)
                * 100.0
            )

            flow_pct = (
                f"{flow_percentage:.0f}%"
            )

        else:

            flow_label = "STATIONARY"
            flow_pct = "--"

    else:

        flow_label = "STATIONARY"
        flow_pct = "--"

    # ------------------------------------------------------
    # Bottleneck
    # ------------------------------------------------------

    bottleneck_reasons = []

    if (
        worst_bottleneck
        and worst_bottleneck.get(
            "bottleneck",
            False,
        )
    ):

        bottleneck_label = "DETECTED"

        bottleneck_percentage = min(
            100.0,
            float(
                worst_bottleneck.get(
                    "bottleneck_score",
                    0.0,
                )
            )
            * 100.0,
        )

        bottleneck_pct = (
            f"{bottleneck_percentage:.0f}%"
        )

        bottleneck_reasons = (
            worst_bottleneck.get(
                "bottleneck_reasons",
                [],
            )
        )

    else:

        bottleneck_label = "CLEAR"

        bottleneck_score = (
            float(
                worst_bottleneck.get(
                    "bottleneck_score",
                    0.0,
                )
            )
            if worst_bottleneck
            else 0.0
        )

        bottleneck_pct = (
            f"{bottleneck_score * 100.0:.0f}%"
        )

    # ------------------------------------------------------
    # Crowd trend
    # ------------------------------------------------------

    raw_trend = str(
        getattr(
            analytics,
            "crowd_trend",
            "STABLE",
        )
        if analytics
        else "STABLE"
    ).upper()

    trend_map = {
        "RISING": "INCREASING",
        "FALLING": "DECREASING",
    }

    crowd_trend_label = (
        trend_map.get(
            raw_trend,
            raw_trend,
        )
    )

    trend_pct = "--"

    if analytics:

        average_people = float(
            getattr(
                analytics,
                "average_people",
                0.0,
            )
        )

        if average_people > 0:

            trend_percentage = min(
                100.0,
                (
                    abs(
                        people_count
                        - average_people
                    )
                    / average_people
                    * 100.0
                ),
            )

            trend_pct = (
                f"{trend_percentage:.0f}%"
            )

    # ------------------------------------------------------
    # Exit capacity
    # ------------------------------------------------------

    if (
        exit_zone
        and exit_zone.get(
            "capacity"
        )
    ):

        exit_capacity = int(
            exit_zone[
                "capacity"
            ]
        )

        exit_people = int(
            exit_zone.get(
                "people_count",
                0,
            )
        )

        remaining = max(
            0,
            exit_capacity
            - exit_people,
        )

        remaining_percentage = (
            remaining
            / exit_capacity
            * 100.0
        )

        if remaining_percentage > 60:
            exit_label = "HIGH"

        elif remaining_percentage > 30:
            exit_label = "MEDIUM"

        else:
            exit_label = "LOW"

        exit_pct = (
            f"{remaining_percentage:.0f}%"
        )

    else:

        exit_label = "N/A"
        exit_pct = "--"

    rows = [
        {
            "label": "DENSITY",
            "value": density_label,
            "pct": density_pct,
        },
        {
            "label": "AVG SPEED",
            "value": average_speed_label,
            "pct": "--",
        },
        {
            "label": "SPEED RISK",
            "value": speed_risk_label,
            "pct": speed_risk_pct,
        },
        {
            "label": "FLOW",
            "value": flow_label,
            "pct": flow_pct,
        },
        {
            "label": "BOTTLENECK",
            "value": bottleneck_label,
            "pct": bottleneck_pct,
        },
        {
            "label": "CROWD TREND",
            "value": crowd_trend_label,
            "pct": trend_pct,
        },
        {
            "label": "EXIT CAPACITY",
            "value": exit_label,
            "pct": exit_pct,
        },
    ]

    return (
        rows,
        bottleneck_reasons,
    )


def _draw_risk_panel(
    canvas: np.ndarray,
    result: FrameResult,
    config: CVConfig,
    scale: float,
    hud_height: int = 0,
) -> None:

    height, width = canvas.shape[:2]

    panel_width = min(
        int(width * 0.48),
        960,
    )

    margin = max(
        12,
        int(20 * scale),
    )

    pad_x = max(
        8,
        int(14 * scale),
    )

    pad_y = max(
        6,
        int(10 * scale),
    )

    gap = max(
        3,
        int(5 * scale),
    )

    border = max(
        1,
        int(scale),
    )

    font = cv2.FONT_HERSHEY_SIMPLEX

    title_scale = 0.58 * scale
    title_thickness = max(
        2,
        int(
            round(
                2.0 * scale
            )
        ),
    )

    row_scale = 0.50 * scale
    row_thickness = max(
        2,
        int(
            round(
                1.8 * scale
            )
        ),
    )

    percentage_scale = (
        0.50 * scale
    )

    percentage_thickness = max(
        2,
        int(
            round(
                1.8 * scale
            )
        ),
    )

    reason_scale = 0.40 * scale

    reason_thickness = max(
        1,
        int(
            round(
                1.2 * scale
            )
        ),
    )

    (
        _,
        title_height,
    ), title_baseline = cv2.getTextSize(
        "RISK ANALYSIS",
        font,
        title_scale,
        title_thickness,
    )

    (
        _,
        sample_height,
    ), sample_baseline = cv2.getTextSize(
        "DENSITY",
        font,
        row_scale,
        row_thickness,
    )

    row_height = (
        sample_height
        + sample_baseline
        + max(
            2,
            int(4 * scale),
        )
    )

    rows, reasons = (
        compute_risk_panel_data(
            result,
            config,
        )
    )

    panel_height = (
        pad_y
        + title_height
        + title_baseline
        + gap
        + gap
        + len(rows)
        * row_height
        + pad_y
    )

    if reasons:

        (
            _,
            reason_height,
        ), reason_baseline = (
            cv2.getTextSize(
                "HIGH DENSITY",
                font,
                reason_scale,
                reason_thickness,
            )
        )

        reason_lines = min(
            2,
            (
                len(reasons)
                + 1
            )
            // 2,
        )

        panel_height += (
            max(
                2,
                int(3 * scale),
            )
            + (
                reason_height
                + reason_baseline
                + max(
                    1,
                    int(2 * scale),
                )
            )
            * reason_lines
            + max(
                2,
                int(2 * scale),
            )
        )

    x0 = (
        width
        - panel_width
    ) // 2

    y0 = (
        height
        - panel_height
        - margin
    )

    if y0 < (
        hud_height
        + gap
    ):
        y0 = (
            hud_height
            + gap
        )

    if (
        y0
        + panel_height
        > height
        - margin
    ):
        panel_height = (
            height
            - y0
            - margin
        )

    x0 = max(
        0,
        x0,
    )

    y0 = max(
        0,
        y0,
    )

    overlay = canvas.copy()

    cv2.rectangle(
        overlay,
        (
            x0,
            y0,
        ),
        (
            x0 + panel_width,
            y0 + panel_height,
        ),
        _RISK_BG,
        -1,
    )

    cv2.addWeighted(
        overlay,
        0.85,
        canvas,
        0.15,
        0,
        canvas,
    )

    cv2.rectangle(
        canvas,
        (
            x0,
            y0,
        ),
        (
            x0 + panel_width,
            y0 + panel_height,
        ),
        _ACCENT_DIM,
        border,
    )

    title_y = (
        y0
        + pad_y
        + title_height
    )

    (
        title_width,
        _,
    ), _ = cv2.getTextSize(
        "RISK ANALYSIS",
        font,
        title_scale,
        title_thickness,
    )

    title_x = (
        x0
        + (
            panel_width
            - title_width
        )
        // 2
    )

    cv2.putText(
        canvas,
        "RISK ANALYSIS",
        (
            title_x,
            title_y,
        ),
        font,
        title_scale,
        _ACCENT,
        title_thickness,
        cv2.LINE_AA,
    )

    cursor_y = (
        title_y
        + title_baseline
        + gap
    )

    cv2.line(
        canvas,
        (
            x0 + pad_x,
            cursor_y,
        ),
        (
            x0
            + panel_width
            - pad_x,
            cursor_y,
        ),
        _ACCENT_DIM,
        border,
    )

    cursor_y += gap

    col1_x = (
        x0
        + pad_x
    )

    col2_x = (
        x0
        + int(
            panel_width
            * 0.42
        )
    )

    col3_x = (
        x0
        + panel_width
        - pad_x
    )

    for row in rows:

        cursor_y += row_height

        if (
            cursor_y
            > y0
            + panel_height
            - pad_y
        ):
            break

        label = row[
            "label"
        ]

        value = row[
            "value"
        ]

        percentage = row[
            "pct"
        ]

        cv2.putText(
            canvas,
            label,
            (
                col1_x,
                cursor_y,
            ),
            font,
            row_scale,
            _DIM,
            row_thickness,
            cv2.LINE_AA,
        )

        if value:

            colour = _risk_label(
                value
            )

            cv2.putText(
                canvas,
                value,
                (
                    col2_x,
                    cursor_y,
                ),
                font,
                row_scale,
                colour,
                row_thickness,
                cv2.LINE_AA,
            )

        if percentage:

            (
                percentage_width,
                _,
            ), _ = cv2.getTextSize(
                percentage,
                font,
                percentage_scale,
                percentage_thickness,
            )

            cv2.putText(
                canvas,
                percentage,
                (
                    col3_x
                    - percentage_width,
                    cursor_y,
                ),
                font,
                percentage_scale,
                _DIM,
                percentage_thickness,
                cv2.LINE_AA,
            )

    if reasons:

        labels = {
            "HIGH_DENSITY":
                "HIGH DENSITY",
            "LOW_SPEED":
                "LOW SPEED",
            "DENSITY_INCREASING":
                "DENSITY INCREASING",
            "DIRECTIONAL_CONCENTRATION":
                "DIR. CONCENTRATION",
        }

        cursor_y += max(
            2,
            int(
                3 * scale
            ),
        )

        full_text = (
            " . ".join(
                labels.get(
                    reason,
                    reason,
                )
                for reason in reasons
            )
        )

        (
            full_width,
            full_height,
        ), full_baseline = cv2.getTextSize(
            full_text,
            font,
            reason_scale,
            reason_thickness,
        )

        max_width = (
            panel_width
            - 2 * pad_x
        )

        if (
            full_width <= max_width
            or len(reasons) <= 1
        ):

            text_x = (
                x0
                + (
                    panel_width
                    - full_width
                )
                // 2
            )

            cursor_y += (
                full_height
                + full_baseline
            )

            cv2.putText(
                canvas,
                full_text,
                (
                    text_x,
                    cursor_y,
                ),
                font,
                reason_scale,
                _DIM,
                reason_thickness,
                cv2.LINE_AA,
            )

        else:

            middle = (
                len(reasons)
                + 1
            ) // 2

            groups = [
                reasons[:middle],
                reasons[middle:],
            ]

            for group in groups:

                if not group:
                    continue

                group_text = (
                    " . ".join(
                        labels.get(
                            reason,
                            reason,
                        )
                        for reason
                        in group
                    )
                )

                (
                    group_width,
                    group_height,
                ), group_baseline = (
                    cv2.getTextSize(
                        group_text,
                        font,
                        reason_scale,
                        reason_thickness,
                    )
                )

                cursor_y += (
                    group_height
                    + group_baseline
                    + max(
                        1,
                        int(
                            2 * scale
                        ),
                    )
                )

                text_x = (
                    x0
                    + (
                        panel_width
                        - group_width
                    )
                    // 2
                )

                cv2.putText(
                    canvas,
                    group_text,
                    (
                        text_x,
                        cursor_y,
                    ),
                    font,
                    reason_scale,
                    _DIM,
                    reason_thickness,
                    cv2.LINE_AA,
                )


# ---------------------------------------------------------------------------
# Bounding boxes + labels
# ---------------------------------------------------------------------------

def _draw_track(
    canvas: np.ndarray,
    track: TrackResult,
    config: CVConfig,
    scale: float,
    hud_height: int,
) -> None:

    height, width = canvas.shape[:2]

    clipped = clip_bbox(
        track.bbox,
        width,
        height,
    )

    if clipped is None:
        return

    x1, y1, x2, y2 = clipped

    y1_draw = max(
        y1,
        hud_height,
    )

    if y2 <= y1_draw:
        return

    color = _ACCENT

    thickness = max(
        1,
        int(
            round(
                config.box_thickness
                * scale
            )
        ),
    )

    style = (
        config.box_style
        or "full"
    ).lower()

    if style == "corners":

        _draw_corner_box(
            canvas,
            x1,
            y1_draw,
            x2,
            y2,
            color,
            thickness,
        )

    else:

        cv2.rectangle(
            canvas,
            (
                x1,
                y1_draw,
            ),
            (
                x2,
                y2,
            ),
            color,
            thickness,
            lineType=cv2.LINE_AA,
        )

    if config.show_track_labels:

        label = (
            f"#{track.track_id}"
        )

        font, label_scale, label_thickness = (
            _font(scale)
        )

        label_scale *= 0.85

        label_thickness = max(
            1,
            label_thickness - 1,
        )

        _draw_label(
            canvas,
            label,
            x1,
            y1_draw,
            color,
            font,
            label_scale,
            label_thickness,
            min_y=hud_height,
        )


def _draw_corner_box(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    thickness: int,
    corner_ratio: float = 0.18,
) -> None:

    box_width = max(
        1,
        x2 - x1,
    )

    box_height = max(
        1,
        y2 - y1,
    )

    corner_length = max(
        8,
        int(
            min(
                box_width,
                box_height,
            )
            * corner_ratio
        ),
    )

    line_thickness = max(
        1,
        thickness,
    )

    cv2.line(
        canvas,
        (
            x1,
            y1,
        ),
        (
            x1 + corner_length,
            y1,
        ),
        color,
        line_thickness,
        cv2.LINE_AA,
    )

    cv2.line(
        canvas,
        (
            x1,
            y1,
        ),
        (
            x1,
            y1 + corner_length,
        ),
        color,
        line_thickness,
        cv2.LINE_AA,
    )

    cv2.line(
        canvas,
        (
            x2,
            y1,
        ),
        (
            x2 - corner_length,
            y1,
        ),
        color,
        line_thickness,
        cv2.LINE_AA,
    )

    cv2.line(
        canvas,
        (
            x2,
            y1,
        ),
        (
            x2,
            y1 + corner_length,
        ),
        color,
        line_thickness,
        cv2.LINE_AA,
    )

    cv2.line(
        canvas,
        (
            x1,
            y2,
        ),
        (
            x1 + corner_length,
            y2,
        ),
        color,
        line_thickness,
        cv2.LINE_AA,
    )

    cv2.line(
        canvas,
        (
            x1,
            y2,
        ),
        (
            x1,
            y2 - corner_length,
        ),
        color,
        line_thickness,
        cv2.LINE_AA,
    )

    cv2.line(
        canvas,
        (
            x2,
            y2,
        ),
        (
            x2 - corner_length,
            y2,
        ),
        color,
        line_thickness,
        cv2.LINE_AA,
    )

    cv2.line(
        canvas,
        (
            x2,
            y2,
        ),
        (
            x2,
            y2 - corner_length,
        ),
        color,
        line_thickness,
        cv2.LINE_AA,
    )


def _draw_label(
    canvas: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
    font: int,
    font_scale: float,
    thickness: int,
    min_y: int,
) -> None:

    (
        text_width,
        text_height,
    ), baseline = cv2.getTextSize(
        text,
        font,
        font_scale,
        thickness,
    )

    padding = max(
        3,
        int(
            round(
                3 * font_scale
            )
        ),
    )

    height, width = canvas.shape[:2]

    text_y = (
        y
        - max(
            4,
            int(
                6 * font_scale
            ),
        )
    )

    box_y1 = (
        text_y
        - text_height
        - padding
    )

    if box_y1 < min_y:

        text_y = min(
            height - 4,
            y
            + text_height
            + padding
            + max(
                4,
                int(
                    6 * font_scale
                ),
            ),
        )

        box_y1 = (
            text_y
            - text_height
            - padding
        )

    box_x1 = x

    box_x2 = (
        x
        + text_width
        + padding * 2
    )

    box_y2 = (
        text_y
        + baseline
        + 1
    )

    if box_x2 > width:

        shift = (
            box_x2
            - width
        )

        box_x1 -= shift
        box_x2 -= shift

    if box_x1 < 0:

        box_x2 -= box_x1
        box_x1 = 0

    if box_y1 < min_y:

        shift = (
            min_y
            - box_y1
        )

        box_y1 = min_y
        box_y2 += shift
        text_y += shift

    if box_y2 > height:

        shift = (
            box_y2
            - height
        )

        box_y1 -= shift
        box_y2 -= shift
        text_y -= shift

    cv2.rectangle(
        canvas,
        (
            box_x1,
            box_y1,
        ),
        (
            box_x2,
            box_y2,
        ),
        _LABEL_BG,
        -1,
    )

    cv2.rectangle(
        canvas,
        (
            box_x1,
            box_y1,
        ),
        (
            box_x2,
            box_y2,
        ),
        color,
        max(
            1,
            thickness,
        ),
    )

    cv2.putText(
        canvas,
        text,
        (
            box_x1 + padding,
            text_y,
        ),
        font,
        font_scale,
        _HUD_FG,
        thickness,
        cv2.LINE_AA,
    )


# ---------------------------------------------------------------------------
# CrowdSafe alert + intervention overlay
# ---------------------------------------------------------------------------

def draw_alert_overlay(
    canvas: np.ndarray,
    alert: dict[str, Any] | None,
) -> np.ndarray:
    """
    Draw a readable CrowdSafe warning and recommended actions.

    The CCTV remains visible and continues processing underneath.
    """

    if not alert:
        return canvas

    if not alert.get(
        "active",
        False,
    ):
        return canvas

    level = str(
        alert.get(
            "level",
            "HIGH",
        )
    ).upper()

    if level == "CRITICAL":

        accent = _ALERT_CRITICAL

    elif level == "VERY HIGH":

        accent = _ALERT_VERY_HIGH

    else:

        accent = _ALERT_HIGH

    zone = str(
        alert.get(
            "zone",
            "UNKNOWN",
        )
    ).upper()

    message = str(
        alert.get(
            "message",
            "Unusual crowd condition detected",
        )
    )

    interventions = (
        alert.get(
            "interventions",
            [],
        )
        or []
    )

    height, width = canvas.shape[:2]

    scale = _scale_for_frame(
        width,
        height,
    )

    panel_width = min(
        int(
            width * 0.38
        ),
        600,
    )

    panel_x = (
        width
        - panel_width
        - int(
            24 * scale
        )
    )

    panel_y = int(
        24 * scale
    )

    padding = int(
        18 * scale
    )

    font = cv2.FONT_HERSHEY_SIMPLEX

    title_scale = (
        0.72
        * scale
    )

    body_scale = (
        0.48
        * scale
    )

    action_scale = (
        0.42
        * scale
    )

    title_thickness = max(
        2,
        int(
            1.5 * scale
        ),
    )

    body_thickness = max(
        1,
        int(
            1.0 * scale
        ),
    )

    # ------------------------------------------------------
    # Wrap helper
    # ------------------------------------------------------

    def wrap_text(
        text: str,
        max_chars: int,
    ) -> list[str]:

        words = text.split()

        lines = []

        current = ""

        for word in words:

            candidate = (
                word
                if not current
                else f"{current} {word}"
            )

            if (
                len(candidate)
                <= max_chars
            ):

                current = candidate

            else:

                if current:
                    lines.append(
                        current
                    )

                current = word

        if current:
            lines.append(
                current
            )

        return lines

    title = (
        f"{level} RISK"
    )

    zone_text = (
        f"ZONE: {zone}"
    )

    message_lines = wrap_text(
        message,
        34,
    )

    action_lines = []

    for intervention in interventions[:3]:

        action = str(
            intervention.get(
                "action",
                "",
            )
        ).strip()

        priority = str(
            intervention.get(
                "priority",
                "",
            )
        ).upper()

        if not action:
            continue

        prefix = ""

        if priority:
            prefix = (
                f"[{priority}] "
            )

        action_lines.extend(
            wrap_text(
                f"• {prefix}{action}",
                36,
            )
        )

    # ------------------------------------------------------
    # Measuring
    # ------------------------------------------------------

    def measure_height(
        text: str,
        text_scale: float,
        text_thickness: int,
    ) -> int:

        (
            _,
            text_height,
        ), baseline = cv2.getTextSize(
            text,
            font,
            text_scale,
            text_thickness,
        )

        return (
            text_height
            + baseline
            + int(
                7 * scale
            )
        )

    panel_height = int(
        30 * scale
    )

    panel_height += measure_height(
        title,
        title_scale,
        title_thickness,
    )

    panel_height += measure_height(
        zone_text,
        body_scale,
        body_thickness,
    )

    for line in message_lines:

        panel_height += measure_height(
            line,
            body_scale,
            body_thickness,
        )

    if action_lines:

        panel_height += int(
            18 * scale
        )

        for line in action_lines:

            panel_height += measure_height(
                line,
                action_scale,
                body_thickness,
            )

    panel_height += int(
        20 * scale
    )

    panel_y = max(
        10,
        min(
            panel_y,
            height
            - panel_height
            - 10,
        ),
    )

    # ------------------------------------------------------
    # Background
    # ------------------------------------------------------

    overlay = canvas.copy()

    cv2.rectangle(
        overlay,
        (
            panel_x,
            panel_y,
        ),
        (
            panel_x + panel_width,
            panel_y + panel_height,
        ),
        (12, 12, 12),
        -1,
    )

    cv2.addWeighted(
        overlay,
        0.90,
        canvas,
        0.10,
        0,
        canvas,
    )

    cv2.rectangle(
        canvas,
        (
            panel_x,
            panel_y,
        ),
        (
            panel_x + panel_width,
            panel_y + panel_height,
        ),
        accent,
        max(
            2,
            int(
                2.5 * scale
            ),
        ),
        cv2.LINE_AA,
    )

    strip_height = max(
        6,
        int(
            8 * scale
        ),
    )

    cv2.rectangle(
        canvas,
        (
            panel_x,
            panel_y,
        ),
        (
            panel_x + panel_width,
            panel_y + strip_height,
        ),
        accent,
        -1,
    )

    # ------------------------------------------------------
    # Header
    # ------------------------------------------------------

    cursor_y = (
        panel_y
        + padding
        + int(
            25 * scale
        )
    )

    cv2.putText(
        canvas,
        title,
        (
            panel_x + padding,
            cursor_y,
        ),
        font,
        title_scale,
        accent,
        title_thickness,
        cv2.LINE_AA,
    )

    cursor_y += int(
        34 * scale
    )

    cv2.putText(
        canvas,
        zone_text,
        (
            panel_x + padding,
            cursor_y,
        ),
        font,
        body_scale,
        (
            235,
            235,
            235,
        ),
        body_thickness,
        cv2.LINE_AA,
    )

    cursor_y += int(
        28 * scale
    )

    # ------------------------------------------------------
    # Alert message
    # ------------------------------------------------------

    for line in message_lines:

        cv2.putText(
            canvas,
            line,
            (
                panel_x + padding,
                cursor_y,
            ),
            font,
            body_scale,
            (
                235,
                235,
                235,
            ),
            body_thickness,
            cv2.LINE_AA,
        )

        cursor_y += int(
            24 * scale
        )

    # ------------------------------------------------------
    # Recommended actions
    # ------------------------------------------------------

    if action_lines:

        cursor_y += int(
            10 * scale
        )

        cv2.line(
            canvas,
            (
                panel_x + padding,
                cursor_y,
            ),
            (
                panel_x
                + panel_width
                - padding,
                cursor_y,
            ),
            (90, 90, 90),
            max(
                1,
                int(scale),
            ),
        )

        cursor_y += int(
            25 * scale
        )

        cv2.putText(
            canvas,
            "RECOMMENDED ACTIONS",
            (
                panel_x + padding,
                cursor_y,
            ),
            font,
            action_scale,
            accent,
            max(
                1,
                body_thickness + 1,
            ),
            cv2.LINE_AA,
        )

        cursor_y += int(
            25 * scale
        )

        for line in action_lines:

            cv2.putText(
                canvas,
                line,
                (
                    panel_x + padding,
                    cursor_y,
                ),
                font,
                action_scale,
                (
                    235,
                    235,
                    235,
                ),
                body_thickness,
                cv2.LINE_AA,
            )

            cursor_y += int(
                23 * scale
            )

    return canvas


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def draw_frame_overlay(
    frame: np.ndarray,
    result: FrameResult,
    config: CVConfig,
    alert: dict[str, Any] | None = None,
) -> np.ndarray:
    """
    Draw normal CCTV visualization and optional CrowdSafe alert.

    Existing code remains compatible because `alert` is optional.
    """

    canvas = frame.copy()

    canvas = enhance_frame_for_display(
        canvas,
        config,
    )

    height, width = canvas.shape[:2]

    scale = _scale_for_frame(
        width,
        height,
    )

    hud_height = 0

    if config.show_hud:

        hud_height = _draw_hud(
            canvas,
            result,
            config,
            scale,
        )

    tracks = sorted(
        result.tracks,
        key=lambda track:
            track.track_id,
    )

    for track in tracks:

        _draw_track(
            canvas,
            track,
            config,
            scale,
            hud_height,
        )

    if config.show_risk_panel:

        _draw_risk_panel(
            canvas,
            result,
            config,
            scale,
            hud_height,
        )

    # Alert is intentionally drawn last so it remains readable.
    if alert:

        canvas = draw_alert_overlay(
            canvas,
            alert,
        )

    return canvas