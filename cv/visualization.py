"""Professional CCTV-style visualization overlays for CrowdSafe CV.

Provides a compact HUD, risk panel, and clean bounding boxes that scale
with resolution.  Never mutates the original input frame.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from typing import Any

import cv2
import numpy as np

from cv.config import CVConfig
from cv.schemas import FrameResult, TrackResult

# Colour palette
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
_DIM = (140, 140, 140)


def _scale_for_frame(width: int, height: int) -> float:
    diagonal = float(np.hypot(width, height))
    baseline = float(np.hypot(1280, 720))
    return max(1.0, min(3.5, diagonal / baseline))


def _font(scale: float) -> tuple[int, float, int]:
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = 0.45 * scale
    th = max(1, int(round(1.0 * scale)))
    return font, fs, th


def enhance_frame_for_display(frame: np.ndarray, config: CVConfig) -> np.ndarray:
    if not config.enhance_display:
        return frame
    strength = float(config.display_enhance_strength)
    strength = max(0.0, min(1.0, strength))
    if strength <= 0:
        return frame
    # In live mode, skip expensive CLAHE for better FPS
    if config.live_mode:
        alpha = 1.10 + (0.30 * strength)
        beta = int(15 * strength)
        return cv2.convertScaleAbs(frame, alpha=alpha, beta=beta)
    mean_luma = float(np.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))
    if mean_luma < 70:
        strength = max(strength, 0.9)
    elif mean_luma < 100:
        strength = max(strength, 0.75)
    alpha = 1.10 + (0.70 * strength)
    beta = int(28 * strength)
    lifted = cv2.convertScaleAbs(frame, alpha=alpha, beta=beta)
    lab = cv2.cvtColor(lifted, cv2.COLOR_BGR2LAB)
    luminance, a_ch, b_ch = cv2.split(lab)
    clip = 2.0 + (3.5 * strength)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(luminance)
    enhanced = cv2.cvtColor(cv2.merge([enhanced_l, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    blend = 0.65 + (0.30 * strength)
    return cv2.addWeighted(enhanced, blend, frame, 1.0 - blend, 0)


def clip_bbox(
    bbox: tuple[float, float, float, float], width: int, height: int,
) -> tuple[int, int, int, int] | None:
    x1, y1, x2, y2 = bbox
    x1_i = int(max(0, min(width - 1, round(x1))))
    y1_i = int(max(0, min(height - 1, round(y1))))
    x2_i = int(max(0, min(width - 1, round(x2))))
    y2_i = int(max(0, min(height - 1, round(y2))))
    if x2_i <= x1_i or y2_i <= y1_i:
        return None
    return x1_i, y1_i, x2_i, y2_i


def _format_timestamp(result: FrameResult, config: CVConfig) -> str:
    if result.timestamp is not None:
        total_s = float(result.timestamp)
        h = int(total_s // 3600) % 24
        m = int(total_s % 3600) // 60
        s = int(total_s % 60)
        return f"{h:02d}:{m:02d}:{s:02d}"
    now = datetime.now(timezone.utc).astimezone()
    return now.strftime("%H:%M:%S")


def _format_date(result: FrameResult, config: CVConfig) -> str:
    return datetime.now(timezone.utc).astimezone().strftime("%d-%m-%Y")


# ---------------------------------------------------------------------------
# HUD
# ---------------------------------------------------------------------------

def _draw_hud(
    canvas: np.ndarray, result: FrameResult, config: CVConfig, scale: float,
) -> int:
    h, w = canvas.shape[:2]
    font, fs, th = _font(scale)

    cam_label = f"CAMERA {config.camera_id}"
    if config.camera_label:
        cam_label += f" | {config.camera_label}"
    date_str = _format_date(result, config)
    time_str = _format_timestamp(result, config)
    line1 = f"CROWDSAFE | {cam_label} | {date_str} {time_str}"

    tracking = "ACTIVE" if result.person_count > 0 else "IDLE"
    occupancy = result.occupancy_status.upper()
    fps_parts = []
    if result.fps is not None:
        fps_parts.append(f"FPS: {result.fps:.1f}")
    if result.inference_fps is not None:
        fps_parts.append(f"INF: {result.inference_fps:.1f}")
    fps_str = f"  |  {'  |  '.join(fps_parts)}" if fps_parts else ""
    line2 = f"PEOPLE: {result.person_count}  |  TRACKING: {tracking}  |  OCCUPANCY: {occupancy}{fps_str}"

    (_, th1), bl1 = cv2.getTextSize(line1, font, fs, th)
    (_, th2), bl2 = cv2.getTextSize(line2, font, fs * 0.90, max(1, th - 1))

    pad_x = max(10, int(12 * scale))
    pad_y = max(6, int(8 * scale))
    gap = max(2, int(3 * scale))
    bar_h = pad_y + th1 + bl1 + gap + th2 + bl2 + pad_y

    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), _HUD_BG, -1)
    cv2.addWeighted(overlay, _HUD_BG_ALPHA, canvas, 1.0 - _HUD_BG_ALPHA, 0, canvas)
    cv2.line(canvas, (0, bar_h - 1), (w, bar_h - 1), _ACCENT, max(1, int(scale)))

    y_cursor = pad_y + th1
    cv2.putText(canvas, line1, (pad_x, y_cursor), font, fs, _HUD_FG, th, cv2.LINE_AA)
    y_cursor += gap + th2 + bl2
    cv2.putText(canvas, line2, (pad_x, y_cursor), font, fs * 0.90, _ACCENT, max(1, th - 1), cv2.LINE_AA)
    return bar_h


# ---------------------------------------------------------------------------
# Risk panel — 7 factors with percentages
# ---------------------------------------------------------------------------

def _risk_label(value: str) -> tuple[int, int, int]:
    v = value.upper()
    if v in ("HIGH", "DETECTED", "INCREASING"):
        return _RISK_HIGH
    if v in ("MEDIUM", "MED"):
        return _RISK_MED
    if v in ("LOW", "CLEAR", "STABLE", "DECREASING"):
        return _RISK_LOW
    return _DIM


def compute_risk_panel_data(
    result: FrameResult, config: CVConfig,
) -> tuple[list[dict[str, str]], list[str]]:
    """Compute 7 risk-panel factors with values and percentages.

    Returns (rows, bottleneck_reasons).
    Each row: {"label": str, "value": str, "pct": str}.
    Percentages are mathematically derived from existing analytics — never faked.
    """
    tracks = [t for t in result.tracks if getattr(t, "active", True)]
    analytics = result.analytics

    # Use analytics tracks (TrackMeta) for speed/flow — they carry motion data
    analytics_tracks = list(getattr(analytics, "tracks", []) if analytics else [])
    active_meta = [t for t in analytics_tracks if getattr(t, "active", True)]

    # Bottleneck data (worst zone)
    bottlenecks = getattr(analytics, "bottlenecks", []) if analytics else []
    worst_bn = None
    if bottlenecks:
        worst_bn = max(
            (b.to_dict() if hasattr(b, "to_dict") else b for b in bottlenecks),
            key=lambda b: b.get("bottleneck_score", 0),
        )

    # Zone data
    zones = getattr(analytics, "zones", []) if analytics else []
    total_capacity = 0
    total_people_in_zones = 0
    exit_zone = None
    for z in zones:
        zd = z.to_dict() if hasattr(z, "to_dict") else z
        cap = zd.get("capacity")
        if cap is not None:
            total_capacity += int(cap)
        total_people_in_zones += int(zd.get("people_count", 0))
        zname = str(zd.get("name", "")).lower()
        if "exit" in zname:
            exit_zone = zd

    people_count = max(total_people_in_zones, result.person_count)

    # 1. DENSITY — people_count / total_capacity * 100
    density_label = str(getattr(result, "occupancy_status", "LOW")).upper()
    density_pct = "--"
    if total_capacity > 0:
        raw_pct = min(100.0, max(0.0, people_count / total_capacity * 100.0))
        density_pct = f"{raw_pct:.0f}%"

    # 2. AVG SPEED — use analytics tracks (TrackMeta) which carry speed data
    if active_meta:
        avg_speed = sum(getattr(t, "speed_px_per_frame", 0.0) for t in active_meta) / len(active_meta)
    elif zones:
        zone_speeds = []
        for z in zones:
            zd = z.to_dict() if hasattr(z, "to_dict") else z
            cnt = int(zd.get("people_count", 0))
            if cnt > 0:
                zone_speeds.extend([zd.get("average_speed_px_per_frame", 0.0)] * cnt)
        avg_speed = sum(zone_speeds) / len(zone_speeds) if zone_speeds else 0.0
    else:
        avg_speed = 0.0
    avg_speed_label = f"{avg_speed:.2f} px/f"

    # 3. SPEED RISK — derived from bottleneck_low_speed_threshold
    low_thr = config.bottleneck_low_speed_threshold
    high_thr = low_thr * 3.0
    if avg_speed < low_thr:
        speed_risk_label = "LOW"
        speed_risk_pct = f"{min(100.0, (1.0 - avg_speed / max(low_thr, 0.01)) * 100.0):.0f}%"
    elif avg_speed < high_thr:
        speed_risk_label = "MEDIUM"
        speed_risk_pct = f"{min(100.0, (avg_speed - low_thr) / max(high_thr - low_thr, 0.01) * 100.0):.0f}%"
    else:
        speed_risk_label = "HIGH"
        speed_risk_pct = f"{min(100.0, (avg_speed / high_thr) * 100.0):.0f}%"

    # 4. FLOW / DIRECTION — fraction of moving people in dominant direction
    if active_meta:
        moving_tracks = [
            t for t in active_meta
            if not getattr(t, "is_stationary", True)
            and getattr(t, "direction", "STATIONARY") != "STATIONARY"
        ]
        if moving_tracks:
            dirs = [getattr(t, "direction", "STATIONARY") for t in moving_tracks]
            flow_label = Counter(dirs).most_common(1)[0][0]
            flow_count = Counter(dirs).most_common(1)[0][1]
            flow_pct = f"{flow_count / len(dirs) * 100.0:.0f}%"
        else:
            flow_label = "STATIONARY"
            flow_pct = "--"
    elif zones:
        dir_votes = []
        for z in zones:
            zd = z.to_dict() if hasattr(z, "to_dict") else z
            d = zd.get("dominant_direction", "STATIONARY")
            cnt = int(zd.get("people_count", 0))
            if d != "STATIONARY" and cnt > 0:
                dir_votes.extend([d] * cnt)
        if dir_votes:
            flow_label = Counter(dir_votes).most_common(1)[0][0]
            flow_count = Counter(dir_votes).most_common(1)[0][1]
            flow_pct = f"{flow_count / len(dir_votes) * 100.0:.0f}%"
        else:
            flow_label = "STATIONARY"
            flow_pct = "--"
    else:
        flow_label = "STATIONARY"
        flow_pct = "--"

    # 5. BOTTLENECK — bottleneck_score * 100
    bn_reasons: list[str] = []
    if worst_bn and worst_bn.get("bottleneck", False):
        bn_label = "DETECTED"
        bn_pct = f"{worst_bn.get('bottleneck_score', 0.0) * 100.0:.0f}%"
        bn_reasons = worst_bn.get("bottleneck_reasons", [])
    else:
        bn_label = "CLEAR"
        bn_score = worst_bn.get("bottleneck_score", 0.0) if worst_bn else 0.0
        bn_pct = f"{bn_score * 100.0:.0f}%"

    # 6. CROWD TREND — existing trend label + delta-based confidence
    raw_trend = str(
        getattr(analytics, "crowd_trend", "STABLE") if analytics else "STABLE"
    ).upper()
    trend_map = {"RISING": "INCREASING", "FALLING": "DECREASING"}
    crowd_trend_label = trend_map.get(raw_trend, raw_trend)
    trend_pct = "--"
    if analytics:
        avg_ppl = getattr(analytics, "average_people", 0.0)
        if avg_ppl > 0:
            delta_pct = abs(people_count - avg_ppl) / avg_ppl * 100.0
            trend_pct = f"{min(100.0, delta_pct):.0f}%"

    # 7. EXIT CAPACITY — remaining capacity in exit zone
    if exit_zone and exit_zone.get("capacity"):
        exit_cap = int(exit_zone["capacity"])
        exit_people = int(exit_zone.get("people_count", 0))
        remaining = max(0, exit_cap - exit_people)
        remaining_pct = remaining / exit_cap * 100.0
        if remaining_pct > 60:
            exit_label = "HIGH"
        elif remaining_pct > 30:
            exit_label = "MEDIUM"
        else:
            exit_label = "LOW"
        exit_pct = f"{remaining_pct:.0f}%"
    else:
        exit_label = "N/A"
        exit_pct = "--"

    rows = [
        {"label": "DENSITY", "value": density_label, "pct": density_pct},
        {"label": "AVG SPEED", "value": avg_speed_label, "pct": "--"},
        {"label": "SPEED RISK", "value": speed_risk_label, "pct": speed_risk_pct},
        {"label": "FLOW", "value": flow_label, "pct": flow_pct},
        {"label": "BOTTLENECK", "value": bn_label, "pct": bn_pct},
        {"label": "CROWD TREND", "value": crowd_trend_label, "pct": trend_pct},
        {"label": "EXIT CAPACITY", "value": exit_label, "pct": exit_pct},
    ]

    return rows, bn_reasons


def _draw_risk_panel(
    canvas: np.ndarray, result: FrameResult, config: CVConfig,
    scale: float, hud_h: int = 0,
) -> None:
    h, w = canvas.shape[:2]

    panel_w = min(int(w * 0.48), 960)
    margin = max(12, int(20 * scale))
    pad_x = max(8, int(14 * scale))
    pad_y = max(6, int(10 * scale))
    gap = max(3, int(5 * scale))
    border = max(1, int(scale))

    font = cv2.FONT_HERSHEY_SIMPLEX
    title_pfs = 0.58 * scale
    title_pth = max(2, int(round(2.0 * scale)))
    row_pfs = 0.50 * scale
    row_pth = max(2, int(round(1.8 * scale)))
    pct_pfs = 0.50 * scale
    pct_pth = max(2, int(round(1.8 * scale)))
    reason_pfs = 0.40 * scale
    reason_pth = max(1, int(round(1.2 * scale)))

    (_, title_h), title_bl = cv2.getTextSize("RISK ANALYSIS", font, title_pfs, title_pth)
    title_line_h = title_h + title_bl

    (_, sample_h), sample_bl = cv2.getTextSize("DENSITY", font, row_pfs, row_pth)
    row_h = sample_h + sample_bl + max(2, int(4 * scale))

    rows, bn_reasons = compute_risk_panel_data(result, config)

    num_rows = len(rows)
    panel_h = pad_y + title_line_h + gap + max(1, int(2 * scale)) + gap + num_rows * row_h + pad_y
    if bn_reasons:
        (_, rh), rbl = cv2.getTextSize("HIGH DENSITY", font, reason_pfs, reason_pth)
        reason_lines = min(2, (len(bn_reasons) + 1) // 2)
        panel_h += max(2, int(3 * scale)) + (rh + rbl + max(1, int(2 * scale))) * reason_lines + max(2, int(2 * scale))

    x0 = (w - panel_w) // 2
    y0 = h - panel_h - margin
    if y0 < hud_h + gap:
        y0 = hud_h + gap
    if y0 + panel_h > h - margin:
        panel_h = h - y0 - margin

    x0 = max(0, x0)
    y0 = max(0, y0)
    assert x0 >= 0 and y0 >= 0
    assert x0 + panel_w <= w
    assert y0 + panel_h <= h

    overlay = canvas.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), _RISK_BG, -1)
    cv2.addWeighted(overlay, 0.85, canvas, 0.15, 0, canvas)
    cv2.rectangle(canvas, (x0, y0), (x0 + panel_w, y0 + panel_h), _ACCENT_DIM, border)

    ty = y0 + pad_y + title_h
    (tw, _), _ = cv2.getTextSize("RISK ANALYSIS", font, title_pfs, title_pth)
    tx = x0 + (panel_w - tw) // 2
    cv2.putText(canvas, "RISK ANALYSIS", (tx, ty), font, title_pfs, _ACCENT, title_pth, cv2.LINE_AA)

    ty += title_bl + gap
    cv2.line(canvas, (x0 + pad_x, ty), (x0 + panel_w - pad_x, ty), _ACCENT_DIM, border)
    ty += gap

    col1_x = x0 + pad_x
    col2_x = x0 + int(panel_w * 0.42)
    col3_x = x0 + panel_w - pad_x

    for row in rows:
        ty += row_h
        if ty > y0 + panel_h - pad_y:
            break
        label = row["label"]
        value = row["value"]
        pct = row["pct"]

        cv2.putText(canvas, label, (col1_x, ty), font, row_pfs, _DIM, row_pth, cv2.LINE_AA)

        if value:
            colour = _risk_label(value)
            cv2.putText(canvas, value, (col2_x, ty), font, row_pfs, colour, row_pth, cv2.LINE_AA)

        if pct:
            (pw, _), _ = cv2.getTextSize(pct, font, pct_pfs, pct_pth)
            cv2.putText(canvas, pct, (col3_x - pw, ty), font, pct_pfs, _DIM, pct_pth, cv2.LINE_AA)

    if bn_reasons:
        reason_labels = {
            "HIGH_DENSITY": "HIGH DENSITY",
            "LOW_SPEED": "LOW SPEED",
            "DENSITY_INCREASING": "DENSITY INCREASING",
            "DIRECTIONAL_CONCENTRATION": "DIR. CONCENTRATION",
        }
        ty += max(2, int(3 * scale))
        reasons_text = " . ".join(reason_labels.get(r, r) for r in bn_reasons)
        (rw, rh), rbl = cv2.getTextSize(reasons_text, font, reason_pfs, reason_pth)
        reasons_w = panel_w - 2 * pad_x
        if rw > reasons_w and len(bn_reasons) > 1:
            (rh_w, _), _ = cv2.getTextSize("REASONS:", font, reason_pfs, reason_pth)
            rh_x = x0 + (panel_w - rh_w) // 2
            ty += rh + rbl
            cv2.putText(canvas, "REASONS:", (rh_x, ty - rbl), font, reason_pfs, _ACCENT_DIM, reason_pth, cv2.LINE_AA)
            mid = (len(bn_reasons) + 1) // 2
            for line_parts in [bn_reasons[:mid], bn_reasons[mid:]]:
                if not line_parts:
                    continue
                line_text = " . ".join(reason_labels.get(r, r) for r in line_parts)
                (lw, lh), lbl = cv2.getTextSize(line_text, font, reason_pfs, reason_pth)
                lx = x0 + (panel_w - lw) // 2
                ty += lh + lbl + max(1, int(2 * scale))
                cv2.putText(canvas, line_text, (lx, ty), font, reason_pfs, _DIM, reason_pth, cv2.LINE_AA)
        else:
            lx = x0 + (panel_w - rw) // 2
            ty += rh + rbl
            cv2.putText(canvas, reasons_text, (lx, ty), font, reason_pfs, _DIM, reason_pth, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Bounding boxes + ID labels
# ---------------------------------------------------------------------------

def _draw_track(
    canvas: np.ndarray, track: TrackResult, config: CVConfig,
    scale: float, hud_h: int,
) -> None:
    h, w = canvas.shape[:2]
    clipped = clip_bbox(track.bbox, w, h)
    if clipped is None:
        return
    x1, y1, x2, y2 = clipped
    y1_draw = max(y1, hud_h)
    if y2 <= y1_draw:
        return

    color = _ACCENT
    thickness = max(1, int(round(config.box_thickness * scale)))

    style = (config.box_style or "full").lower()
    if style == "corners":
        _draw_corner_box(canvas, x1, y1_draw, x2, y2, color, thickness)
    else:
        cv2.rectangle(canvas, (x1, y1_draw), (x2, y2), color, thickness, lineType=cv2.LINE_AA)

    if config.show_track_labels:
        label = f"#{track.track_id}"
        font, lfs, lth = _font(scale)
        lfs *= 0.85
        lth = max(1, lth - 1)
        _draw_label(canvas, label, x1, y1_draw, color, font, lfs, lth, min_y=hud_h)


def _draw_corner_box(
    canvas: np.ndarray, x1: int, y1: int, x2: int, y2: int,
    color: tuple[int, int, int], thickness: int, corner_ratio: float = 0.18,
) -> None:
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    cl = max(8, int(min(bw, bh) * corner_ratio))
    t = max(1, thickness)
    cv2.line(canvas, (x1, y1), (x1 + cl, y1), color, t, cv2.LINE_AA)
    cv2.line(canvas, (x1, y1), (x1, y1 + cl), color, t, cv2.LINE_AA)
    cv2.line(canvas, (x2, y1), (x2 - cl, y1), color, t, cv2.LINE_AA)
    cv2.line(canvas, (x2, y1), (x2, y1 + cl), color, t, cv2.LINE_AA)
    cv2.line(canvas, (x1, y2), (x1 + cl, y2), color, t, cv2.LINE_AA)
    cv2.line(canvas, (x1, y2), (x1, y2 - cl), color, t, cv2.LINE_AA)
    cv2.line(canvas, (x2, y2), (x2 - cl, y2), color, t, cv2.LINE_AA)
    cv2.line(canvas, (x2, y2), (x2, y2 - cl), color, t, cv2.LINE_AA)


def _draw_label(
    canvas: np.ndarray, text: str, x: int, y: int,
    color: tuple[int, int, int], font: int, font_scale: float,
    thickness: int, min_y: int,
) -> None:
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad = max(3, int(round(3 * font_scale)))
    h, w = canvas.shape[:2]

    text_y = y - max(4, int(6 * font_scale))
    box_y1 = text_y - th - pad
    if box_y1 < min_y:
        text_y = min(h - 4, y + th + pad + max(4, int(6 * font_scale)))
        box_y1 = text_y - th - pad

    box_x1 = x
    box_x2 = x + tw + pad * 2
    box_y2 = text_y + baseline + 1

    if box_x2 > w:
        shift = box_x2 - w
        box_x1 -= shift
        box_x2 -= shift
    if box_x1 < 0:
        box_x2 -= box_x1
        box_x1 = 0
    if box_y1 < min_y:
        shift = min_y - box_y1
        box_y1 = min_y
        box_y2 += shift
        text_y += shift
    if box_y2 > h:
        shift = box_y2 - h
        box_y1 -= shift
        box_y2 -= shift
        text_y -= shift

    cv2.rectangle(canvas, (box_x1, box_y1), (box_x2, box_y2), _LABEL_BG, -1)
    cv2.rectangle(canvas, (box_x1, box_y1), (box_x2, box_y2), color, max(1, thickness))
    cv2.putText(canvas, text, (box_x1 + pad, text_y), font, font_scale, _HUD_FG, thickness, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def draw_frame_overlay(frame: np.ndarray, result: FrameResult, config: CVConfig) -> np.ndarray:
    canvas = frame.copy()
    canvas = enhance_frame_for_display(canvas, config)
    h, w = canvas.shape[:2]
    scale = _scale_for_frame(w, h)

    hud_h = 0
    if config.show_hud:
        hud_h = _draw_hud(canvas, result, config, scale)

    tracks = sorted(result.tracks, key=lambda t: t.track_id)
    for track in tracks:
        _draw_track(canvas, track, config, scale, hud_h)

    if config.show_risk_panel:
        _draw_risk_panel(canvas, result, config, scale, hud_h)

    return canvas
