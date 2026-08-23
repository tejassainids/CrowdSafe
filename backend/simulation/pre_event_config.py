"""
Pre-Event Simulation configuration.

Converts operator-facing inputs (attendance, gates, arrival patterns, duration,
and venue layout elements) into structured data compatible with the existing
simulation engine models.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

from .models import Gate, Venue, Zone
from .venue_elements import (
    VenueLayout,
)


class ArrivalPattern(Enum):
    UNIFORM = "uniform"
    EARLY_PEAK = "early_peak"
    LATE_PEAK = "late_peak"
    CUSTOM = "custom"


@dataclass
class GateConfig:
    name: str
    capacity: float
    gate_type: Literal["entry", "exit"]


@dataclass
class PreEventConfig:
    expected_attendance: int
    entry_gates: list[GateConfig]
    exit_gates: list[GateConfig]
    arrival_pattern: ArrivalPattern
    event_duration_s: float
    custom_schedule: list[tuple[float, float]] | None = None
    venue_layout: VenueLayout = field(default_factory=VenueLayout)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _validate_bounds(name: str, bounds: tuple, errors: list[str]) -> None:
    if len(bounds) != 4:
        errors.append(f"'{name}' bounds must have 4 values (xmin, ymin, xmax, ymax).")
        return
    xmin, ymin, xmax, ymax = bounds
    if xmin >= xmax or ymin >= ymax:
        errors.append(
            f"'{name}' bounds invalid: xmin ({xmin}) must be < xmax ({xmax}), "
            f"ymin ({ymin}) must be < ymax ({ymax})."
        )


def validate_config(config: PreEventConfig) -> list[str]:
    """Return a list of validation error strings. Empty list means valid."""
    errors: list[str] = []

    if config.expected_attendance <= 0:
        errors.append("Expected attendance must be positive.")
    if not config.entry_gates:
        errors.append("At least one entry gate is required.")
    if not config.exit_gates:
        errors.append("At least one exit gate is required.")
    for gate in config.entry_gates + config.exit_gates:
        if gate.capacity <= 0:
            errors.append(f"Gate '{gate.name}' capacity must be positive.")
    if config.event_duration_s <= 0:
        errors.append("Event duration must be positive.")
    if config.arrival_pattern == ArrivalPattern.CUSTOM and not config.custom_schedule:
        errors.append("Custom arrival pattern requires a schedule.")

    layout = config.venue_layout

    for z in layout.zones:
        _validate_bounds(f"Zone '{z.name}'", z.bounds, errors)
        if z.capacity is not None and z.capacity <= 0:
            errors.append(f"Zone '{z.name}' capacity must be positive.")
        if z.risk_threshold is not None and z.risk_threshold <= 0:
            errors.append(f"Zone '{z.name}' risk threshold must be positive.")

    for bn in layout.bottlenecks:
        if bn.width <= 0 or bn.height <= 0:
            errors.append(f"Bottleneck '{bn.name}' dimensions must be positive.")
        if bn.capacity <= 0:
            errors.append(f"Bottleneck '{bn.name}' capacity must be positive.")
        if bn.density_threshold <= 0:
            errors.append(f"Bottleneck '{bn.name}' density threshold must be positive.")

    for rt in layout.routes:
        if len(rt.waypoints) < 2:
            errors.append(f"Route '{rt.name}' must have at least 2 waypoints.")
        if rt.width is not None and rt.width <= 0:
            errors.append(f"Route '{rt.name}' width must be positive.")

    for bd in layout.barricades:
        _validate_bounds(f"Barricade '{bd.name}'", bd.bounds, errors)

    for ec in layout.emergency_corridors:
        if len(ec.waypoints) < 2:
            errors.append(f"Emergency corridor '{ec.name}' must have at least 2 waypoints.")
        if ec.width <= 0:
            errors.append(f"Emergency corridor '{ec.name}' width must be positive.")
        if ec.capacity is not None and ec.capacity <= 0:
            errors.append(f"Emergency corridor '{ec.name}' capacity must be positive.")

    for mc in layout.medical_centers:
        if mc.radius <= 0:
            errors.append(f"Medical center '{mc.name}' radius must be positive.")
        if mc.capacity is not None and mc.capacity <= 0:
            errors.append(f"Medical center '{mc.name}' capacity must be positive.")

    for ra in layout.restricted_areas:
        _validate_bounds(f"Restricted area '{ra.name}'", ra.bounds, errors)

    return errors


# ---------------------------------------------------------------------------
# Spawn schedule builder
# ---------------------------------------------------------------------------

def _build_spawn_schedule(
    pattern: ArrivalPattern,
    total_attendance: int,
    num_entry_gates: int,
    duration_s: float,
    custom_schedule: list[tuple[float, float]] | None,
) -> list[tuple[float, float]]:
    """Build a spawn_rate_schedule for a single entry gate."""
    if num_entry_gates == 0:
        return [(0.0, 0.0)]

    base_rate = total_attendance / duration_s / num_entry_gates
    t_mid = duration_s / 2.0

    if pattern == ArrivalPattern.UNIFORM:
        return [(0.0, base_rate)]

    if pattern == ArrivalPattern.EARLY_PEAK:
        early_rate = (total_attendance * 0.7) / t_mid / num_entry_gates
        late_rate = (total_attendance * 0.3) / t_mid / num_entry_gates
        return [(0.0, early_rate), (t_mid, late_rate)]

    if pattern == ArrivalPattern.LATE_PEAK:
        early_rate = (total_attendance * 0.3) / t_mid / num_entry_gates
        late_rate = (total_attendance * 0.7) / t_mid / num_entry_gates
        return [(0.0, early_rate), (t_mid, late_rate)]

    if custom_schedule:
        return list(custom_schedule)
    return [(0.0, base_rate)]


# ---------------------------------------------------------------------------
# Venue builder
# ---------------------------------------------------------------------------

def build_venue_from_config(config: PreEventConfig) -> Venue:
    """Convert a PreEventConfig (including venue layout) into a simulation Venue."""
    area_m2 = config.expected_attendance / 2.0
    venue_w = max(20.0, (area_m2 * 4 / 3) ** 0.5)
    venue_h = max(15.0, venue_w * 0.75)

    layout = config.venue_layout

    # Entry gates (bottom edge)
    entry_gates: dict[str, Gate] = {}
    n_entry = len(config.entry_gates)
    for i, gc in enumerate(config.entry_gates):
        x = venue_w * (i + 1) / (n_entry + 1)
        y = venue_h * 0.85
        schedule = _build_spawn_schedule(
            config.arrival_pattern, config.expected_attendance,
            n_entry, config.event_duration_s, config.custom_schedule,
        )
        entry_gates[gc.name] = Gate(
            id=gc.name, position=(round(x, 1), round(y, 1)),
            spawn_rate_schedule=schedule,
        )

    # Exit gates (top edge)
    exit_gates: dict[str, Gate] = {}
    n_exit = len(config.exit_gates)
    for i, gc in enumerate(config.exit_gates):
        x = venue_w * (i + 1) / (n_exit + 1)
        y = venue_h * 0.15
        exit_gates[gc.name] = Gate(
            id=gc.name, position=(round(x, 1), round(y, 1)),
            spawn_rate_schedule=[(0.0, 0.0)],
        )

    all_gates = {**entry_gates, **exit_gates}

    # Build zones from layout elements
    zones: dict[str, Zone] = {}

    for ze in layout.zones:
        zones[f"zone_{ze.name}"] = Zone(
            id=f"zone_{ze.name}", bounds=ze.bounds, is_bottleneck=False,
        )

    for bn in layout.bottlenecks:
        zones[f"bn_{bn.name}"] = Zone(
            id=f"bn_{bn.name}", bounds=bn.bounds, is_bottleneck=True,
        )

    for rt in layout.routes:
        if len(rt.waypoints) >= 2:
            xs = [p[0] for p in rt.waypoints]
            ys = [p[1] for p in rt.waypoints]
            w = rt.width or 2.0
            zones[f"route_{rt.name}"] = Zone(
                id=f"route_{rt.name}",
                bounds=(min(xs) - w / 2, min(ys) - w / 2,
                        max(xs) + w / 2, max(ys) + w / 2),
                is_bottleneck=False,
            )

    for bd in layout.barricades:
        zones[f"barricade_{bd.name}"] = Zone(
            id=f"barricade_{bd.name}", bounds=bd.bounds, is_bottleneck=False,
        )

    for ec in layout.emergency_corridors:
        if len(ec.waypoints) >= 2:
            xs = [p[0] for p in ec.waypoints]
            ys = [p[1] for p in ec.waypoints]
            w = ec.width
            zones[f"corridor_{ec.name}"] = Zone(
                id=f"corridor_{ec.name}",
                bounds=(min(xs) - w / 2, min(ys) - w / 2,
                        max(xs) + w / 2, max(ys) + w / 2),
                is_bottleneck=False,
            )

    for mc in layout.medical_centers:
        r = mc.radius
        zones[f"medical_{mc.name}"] = Zone(
            id=f"medical_{mc.name}",
            bounds=(mc.center[0] - r, mc.center[1] - r,
                    mc.center[0] + r, mc.center[1] + r),
            is_bottleneck=False,
        )

    for ra in layout.restricted_areas:
        zones[f"restricted_{ra.name}"] = Zone(
            id=f"restricted_{ra.name}", bounds=ra.bounds, is_bottleneck=False,
        )

    # Default zones if none defined
    if not any(z.is_bottleneck for z in zones.values()):
        bw = venue_w * 0.20
        bh = venue_h * 0.20
        bx0 = (venue_w - bw) / 2
        by0 = (venue_h - bh) / 2
        zones["bottleneck"] = Zone(
            id="bottleneck",
            bounds=(round(bx0, 1), round(by0, 1),
                    round(bx0 + bw, 1), round(by0 + bh, 1)),
            is_bottleneck=True,
        )

    if not any(not z.is_bottleneck for z in zones.values()):
        zones["main_area"] = Zone(
            id="main_area",
            bounds=(round(venue_w * 0.05, 1), round(venue_h * 0.3, 1),
                    round(venue_w * 0.95, 1), round(venue_h * 0.7, 1)),
        )

    # Waypoints
    bn_zones = [z for z in zones.values() if z.is_bottleneck]
    if bn_zones:
        bz = bn_zones[0]
        bottleneck_waypoint = (
            (bz.bounds[0] + bz.bounds[2]) / 2,
            (bz.bounds[1] + bz.bounds[3]) / 2,
        )
    else:
        bottleneck_waypoint = (round(venue_w / 2, 1), round(venue_h / 2, 1))

    exit_point = (round(venue_w / 2, 1), round(venue_h * 0.05, 1))

    return Venue(
        bounds=(0.0, 0.0, round(venue_w, 1), round(venue_h, 1)),
        gates=all_gates, zones=zones,
        bottleneck_waypoint=bottleneck_waypoint, exit_point=exit_point,
    )


# ---------------------------------------------------------------------------
# SVG visualization of the venue layout
# ---------------------------------------------------------------------------

def venue_layout_svg(
    config: PreEventConfig,
    venue: Venue | None = None,
    width: int = 760,
    height: int = 500,
) -> str:
    """Render a 2D SVG of the configured venue layout."""
    if venue is None:
        venue = build_venue_from_config(config)

    xmin, ymin, xmax, ymax = venue.bounds
    pad = 35
    sx = (width - 2 * pad) / max(xmax - xmin, 1)
    sy = (height - 2 * pad) / max(ymax - ymin, 1)

    def pt(p):
        return pad + (p[0] - xmin) * sx, height - pad - (p[1] - ymin) * sy

    def rect_bounds(bounds):
        x0, y0 = pt((bounds[0], bounds[3]))
        x1, y1 = pt((bounds[2], bounds[1]))
        return x0, y0, x1 - x0, y1 - y0

    els: list[str] = []

    # Background
    els.append(
        f'<rect x="{pad}" y="{pad}" width="{width - 2 * pad}" '
        f'height="{height - 2 * pad}" fill="#0f172a" stroke="#334155" '
        f'stroke-width="2" rx="8"/>'
    )

    layout = config.venue_layout

    # Restricted areas (lowest layer)
    for ra in layout.restricted_areas:
        x, y, w, h = rect_bounds(ra.bounds)
        els.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
            f'fill="#7c3aed33" stroke="#7c3aed" stroke-width="2" '
            f'stroke-dasharray="6,3"/>'
        )
        els.append(
            f'<text x="{x + 4}" y="{y + 14}" fill="#c4b5fd" font-size="11">'
            f'RESTRICTED: {ra.name}</text>'
        )

    # Barricades
    for bd in layout.barricades:
        x, y, w, h = rect_bounds(bd.bounds)
        fill = "#f97316aa" if bd.behavior == "block" else "#f9731655"
        els.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
            f'fill="{fill}" stroke="#f97316" stroke-width="2"/>'
        )
        els.append(
            f'<text x="{x + 4}" y="{y + 14}" fill="#fed7aa" font-size="11">'
            f'BARRICADE: {bd.name}</text>'
        )

    # Routes
    for rt in layout.routes:
        if len(rt.waypoints) < 2:
            continue
        points = " ".join(f"{pt(p)[0]:.1f},{pt(p)[1]:.1f}" for p in rt.waypoints)
        color = "#22d3ee" if rt.route_type == "primary" else (
            "#a78bfa" if rt.route_type == "secondary" else "#ef4444")
        els.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" '
            f'stroke-width="3" stroke-linecap="round" '
            f'stroke-linejoin="round" opacity="0.7"/>'
        )
        mid = rt.waypoints[len(rt.waypoints) // 2]
        mx, my = pt(mid)
        els.append(
            f'<text x="{mx + 5}" y="{my - 5}" fill="{color}" font-size="11">'
            f'ROUTE: {rt.name}</text>'
        )

    # Emergency corridors
    for ec in layout.emergency_corridors:
        if len(ec.waypoints) < 2:
            continue
        points = " ".join(f"{pt(p)[0]:.1f},{pt(p)[1]:.1f}" for p in ec.waypoints)
        sw = max(3, int(ec.width * sx * 0.1))
        els.append(
            f'<polyline points="{points}" fill="none" stroke="#ef4444" '
            f'stroke-width="{sw}" stroke-linecap="round" '
            f'stroke-dasharray="8,4" opacity="0.6"/>'
        )
        mid = ec.waypoints[len(ec.waypoints) // 2]
        mx, my = pt(mid)
        els.append(
            f'<text x="{mx + 5}" y="{my - 5}" fill="#fca5a5" font-size="11">'
            f'EMERGENCY: {ec.name}</text>'
        )

    # Operator-defined zones
    for ze in layout.zones:
        x, y, w, h = rect_bounds(ze.bounds)
        els.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
            f'fill="#60a5fa20" stroke="#60a5fa" stroke-width="2"/>'
        )
        els.append(
            f'<text x="{x + 4}" y="{y + 14}" fill="#93c5fd" font-size="11">'
            f'{ze.name}</text>'
        )

    # Bottlenecks
    for bn in layout.bottlenecks:
        x, y, w, h = rect_bounds(bn.bounds)
        els.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
            f'fill="#ef444444" stroke="#ef4444" stroke-width="2"/>'
        )
        els.append(
            f'<text x="{x + 4}" y="{y + 14}" fill="#fca5a5" font-size="11">'
            f'BOTTLENECK: {bn.name}</text>'
        )
        cap_text = f"{bn.capacity:.1f} p/s"
        els.append(
            f'<text x="{x + 4}" y="{y + 28}" fill="#fca5a5" font-size="10">'
            f'Capacity: {cap_text} | Threshold: {bn.density_threshold} p/m2</text>'
        )

    # Medical centers
    for mc in layout.medical_centers:
        cx, cy = pt(mc.center)
        r = max(8, mc.radius * min(sx, sy) * 0.3)
        els.append(
            f'<circle cx="{cx}" cy="{cy}" r="{r}" '
            f'fill="#10b98133" stroke="#10b981" stroke-width="2"/>'
        )
        els.append(
            f'<text x="{cx - 5}" y="{cy + 4}" fill="#6ee7b7" font-size="14">'
            f'+</text>'
        )
        els.append(
            f'<text x="{cx + r + 4}" y="{cy + 4}" fill="#6ee7b7" font-size="11">'
            f'MED: {mc.name}</text>'
        )

    # Gates
    for gate in venue.gates.values():
        gx, gy = pt(gate.position)
        is_entry = any(s[1] > 0 for s in gate.spawn_rate_schedule)
        color = "#22c55e" if is_entry else "#3b82f6"
        label_prefix = "IN" if is_entry else "OUT"
        els.append(
            f'<rect x="{gx - 6}" y="{gy - 6}" width="12" height="12" '
            f'fill="{color}" rx="2"/>'
        )
        els.append(
            f'<text x="{gx + 9}" y="{gy + 4}" fill="{color}" font-size="12">'
            f'{label_prefix}: {gate.id}</text>'
        )

    # Legend
    legend_y = pad + 14
    legend_x = pad + 8
    legend_items = [
        ("#22c55e", "Entry Gate"),
        ("#3b82f6", "Exit Gate"),
        ("#ef4444", "Bottleneck"),
        ("#60a5fa", "Zone"),
        ("#f97316", "Barricade"),
        ("#7c3aed", "Restricted"),
        ("#22d3ee", "Route"),
        ("#10b981", "Medical"),
    ]
    for color, label in legend_items:
        els.append(
            f'<rect x="{legend_x}" y="{legend_y - 8}" width="10" height="10" '
            f'fill="{color}" rx="2"/>'
        )
        els.append(
            f'<text x="{legend_x + 14}" y="{legend_y}" fill="#94a3b8" font-size="10">'
            f'{label}</text>'
        )
        legend_x += 90
        if legend_x > width - 80:
            legend_x = pad + 8
            legend_y += 16

    return (
        f'<svg width="100%" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="Venue layout">{"".join(els)}</svg>'
    )
