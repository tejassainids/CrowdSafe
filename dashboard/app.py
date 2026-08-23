"""CrowdSafe dashboard — Pre-Event Simulation (4-stage workflow)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import html

import streamlit as st

st.set_page_config(
    page_title="CrowdSafe",
    page_icon="\U0001f6df",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Global CSS — page background + header workflow tracker styles
# ---------------------------------------------------------------------------
st.markdown("""
<style>
.stApp { background-color: #0f172a; }
[data-testid="stSidebar"] { background-color: #1e293b; border-right: 1px solid #334155; }
[data-testid="stSidebar"] p, [data-testid="stSidebar"] span, [data-testid="stSidebar"] label { color: #cbd5e1 !important; }
.pre-header-bar { background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%); border: 1px solid #334155; border-radius: 10px; padding: 12px 24px; display: flex; align-items: center; justify-content: space-between; }
.pre-header-bar .brand { font-size: 1.1rem; font-weight: 700; color: #f1f5f9; letter-spacing: 0.5px; }
.pre-header-bar .workflow-tracker { display: flex; align-items: center; justify-content: center; gap: 0; padding: 4px 0; }
.pre-header-bar .workflow-step { display: flex; flex-direction: column; align-items: center; gap: 4px; min-width: 90px; }
.pre-header-bar .workflow-circle { width: 36px; height: 36px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-size: 14px; font-weight: 700; }
.pre-header-bar .workflow-circle.completed { background: #16a34a; color: #ffffff; box-shadow: 0 0 8px rgba(22,163,74,0.4); }
.pre-header-bar .workflow-circle.active { background: #7c3aed; color: #ffffff; box-shadow: 0 0 12px rgba(124,58,237,0.5); }
.pre-header-bar .workflow-circle.upcoming { background: #334155; color: #64748b; border: 2px solid #475569; }
.pre-header-bar .workflow-label { font-size: 12px; font-weight: 600; text-align: center; }
.pre-header-bar .workflow-label.completed { color: #4ade80; }
.pre-header-bar .workflow-label.active { color: #a78bfa; }
.pre-header-bar .workflow-label.upcoming { color: #64748b; }
.pre-header-bar .workflow-status { font-size: 10px; text-align: center; margin-top: -2px; }
.pre-header-bar .workflow-status.completed { color: #22c55e; }
.pre-header-bar .workflow-status.active { color: #8b5cf6; }
.pre-header-bar .workflow-status.upcoming { color: #475569; }
.pre-header-bar .workflow-line { width: 60px; height: 3px; margin-top: -18px; border-radius: 2px; }
.pre-header-bar .workflow-line.completed { background: #22c55e; }
.pre-header-bar .workflow-line.active { background: linear-gradient(90deg, #22c55e, #7c3aed); }
.pre-header-bar .workflow-line.upcoming { background: #334155; }
</style>
""", unsafe_allow_html=True)


def venue_svg(venue: dict) -> str:
    xmin, ymin, xmax, ymax = venue["bounds"]
    width, height, pad = 760, 500, 35
    scale_x = (width - 2 * pad) / (xmax - xmin)
    scale_y = (height - 2 * pad) / (ymax - ymin)

    def point(position):
        x, y = position
        return (
            pad + (x - xmin) * scale_x,
            height - pad - (y - ymin) * scale_y,
        )

    elements = [
        f'<rect x="{pad}" y="{pad}" '
        f'width="{width - 2 * pad}" '
        f'height="{height - 2 * pad}" '
        f'fill="#101827" stroke="#334155" '
        f'stroke-width="2" rx="8"/>'
    ]

    for zone in venue["zones"]:
        zx0, zy0, zx1, zy1 = zone["bounds"]
        x0, y0 = point((zx0, zy1))
        x1, y1 = point((zx1, zy0))

        fill = (
            "#ef444444"
            if zone["is_bottleneck"]
            else "#60a5fa20"
        )
        stroke = (
            "#ef4444"
            if zone["is_bottleneck"]
            else "#60a5fa"
        )

        elements.append(
            f'<rect x="{x0}" y="{y0}" '
            f'width="{x1-x0}" height="{y1-y0}" '
            f'fill="{fill}" stroke="{stroke}" '
            f'stroke-width="2"/>'
        )

        elements.append(
            f'<text x="{x0 + 5}" y="{y0 + 16}" '
            f'fill="{stroke}" font-size="13">'
            f'{html.escape(zone["id"].replace("_", " ").title())}'
            f'</text>'
        )

    for x, y in venue["active_positions"]:
        px, py = point((x, y))
        elements.append(
            f'<circle cx="{px}" cy="{py}" r="2.5" '
            f'fill="#fbbf24" opacity="0.82"/>'
        )

    for gate in venue["gates"]:
        px, py = point(gate["position"])
        label = gate["id"].replace("_", " ").title()

        elements.append(
            f'<rect x="{px - 6}" y="{py - 6}" '
            f'width="12" height="12" '
            f'fill="#22c55e" rx="2"/>'
        )

        elements.append(
            f'<text x="{px + 9}" y="{py + 4}" '
            f'fill="#d1fae5" font-size="13">'
            f'{label}</text>'
        )

    return (
        f'<svg width="100%" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="CrowdSafe venue at decision point">'
        f'{"".join(elements)}</svg>'
    )


def _parse_waypoints(
    text: str,
) -> list[tuple[float, float]]:
    result = []

    for token in text.strip().split():
        parts = token.split(",")

        if len(parts) == 2:
            try:
                result.append(
                    (
                        float(parts[0]),
                        float(parts[1]),
                    )
                )
            except ValueError:
                pass

    return result


# ---------------------------------------------------------------------------
# Sidebar Branding
# ---------------------------------------------------------------------------
st.sidebar.markdown(
    """<div style="text-align:center;padding:16px 12px 12px;
border-bottom:1px solid #334155;margin-bottom:12px;">
<h2 style="color:#f1f5f9;font-size:1.3rem;font-weight:700;
margin:0;letter-spacing:0.5px;">&#x1f6e1; CrowdSafe</h2>
<p style="color:#94a3b8;font-size:0.75rem;margin:4px 0 0;
font-style:italic;">Simulate. Analyze. Prevent.</p>
</div>""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Pre-Event Simulation Workflow (sidebar)
# ---------------------------------------------------------------------------
st.sidebar.markdown(
    '<div style="color:#94a3b8;font-size:0.65rem;'
    'font-weight:700;text-transform:uppercase;letter-spacing:1.5px;'
    'padding:8px 12px 4px;margin-top:8px;">WORKFLOW</div>',
    unsafe_allow_html=True,
)

_stage_order = [
    "simulate",
    "identify_risk",
    "redesign",
    "prevent",
]

_stage_labels = [
    "Simulate",
    "Identify Risk",
    "Redesign",
    "Prevent",
]

_stage_subitems = {
    "simulate": [
        "Event Configuration",
        "Venue Layout",
        "What-If Scenarios",
    ],
    "identify_risk": [
        "Simulation Results",
        "Risk Analysis",
        "Bottleneck Analysis",
    ],
    "redesign": [
        "Recommendations",
        "Apply & Re-Simulate",
    ],
    "prevent": [
        "Prevention Summary",
    ],
}

_current_stage = st.session_state.get(
    "pre_current_stage",
    "simulate",
)

_stage_idx = (
    _stage_order.index(_current_stage)
    if _current_stage in _stage_order
    else 0
)

_sidebar_steps_html = ""

for _si, (_skey, _sname) in enumerate(
    zip(_stage_order, _stage_labels)
):
    if _si < _stage_idx:
        _state = "completed"
        _icon = "&#x2713;"
        _bg = "rgba(34,197,94,0.08)"
        _border = ""
        _ml = "8px"
        _clr = "#4ade80"
        _icon_bg = "#16a34a"
        _icon_clr = "#fff"

    elif _si == _stage_idx:
        _state = "active"
        _icon = "&#x25cf;"
        _bg = "rgba(124,58,237,0.12)"
        _border = "3px solid #7c3aed"
        _ml = "5px"
        _clr = "#c4b5fd"
        _icon_bg = "#7c3aed"
        _icon_clr = "#fff"

    else:
        _state = "upcoming"
        _icon = str(_si + 1)
        _bg = "transparent"
        _border = ""
        _ml = "8px"
        _clr = "#64748b"
        _icon_bg = "#334155"
        _icon_clr = "#64748b"

    _border_css = (
        f"border-left:{_border};"
        if _border
        else ""
    )

    _icon_border = (
        "border:1px solid #475569;"
        if _state == "upcoming"
        else ""
    )

    _sidebar_steps_html += f"""<div style="display:flex;
align-items:center;gap:10px;padding:8px 12px;border-radius:6px;
margin:2px {_ml};{_border_css}background:{_bg};">
<div style="width:24px;height:24px;border-radius:50%;
display:flex;align-items:center;justify-content:center;font-size:12px;
font-weight:700;flex-shrink:0;background:{_icon_bg};color:{_icon_clr};
{_icon_border}">{_icon}</div>
<span style="font-size:0.82rem;font-weight:
{'600' if _state == 'active' else '500'};color:{_clr};">
{_sname}</span>
</div>"""

    if _si < 3:
        _conn_clr = (
            "#22c55e"
            if _si < _stage_idx
            else "#334155"
        )

        _sidebar_steps_html += (
            f'<div style="width:2px;height:12px;'
            f'background:{_conn_clr};margin-left:22px;"></div>'
        )

st.sidebar.markdown(
    _sidebar_steps_html,
    unsafe_allow_html=True,
)


# ===========================================================================
# PRE-EVENT SIMULATION  (refactored wizard)
# ===========================================================================

import pandas as pd

from backend.simulation.engine import run_simulation

from backend.simulation.pre_event_config import (
    ArrivalPattern,
    GateConfig,
    PreEventConfig,
    build_venue_from_config,
    validate_config,
    venue_layout_svg,
)

from backend.simulation.risk_analysis import compute_risk_analysis

from backend.simulation.redesign import (
    RedesignAction,
    apply_redesign,
    build_comparison,
    generate_redesign_recommendations,
    run_redesigned_simulation,
)

from backend.simulation.venue_elements import (
    BarricadeElement,
    BottleneckElement,
    EmergencyCorridorElement,
    MedicalCenterElement,
    RestrictedAreaElement,
    RouteElement,
    VenueLayout,
    ZoneElement,
)


# ------------------------------------------------------------------
# Session state defaults
# ------------------------------------------------------------------
_defaults = {
    "pre_current_stage": "simulate",
    "pre_current_step": 1,
    "simulation_complete": False,
    "pre_entry_gates": [
        {
            "name": "Entry A",
            "capacity": 3.0,
        }
    ],
    "pre_exit_gates": [
        {
            "name": "Exit 1",
            "capacity": 4.0,
        }
    ],
    "pre_zones": [],
    "pre_bottlenecks": [],
    "pre_routes": [],
    "pre_barricades": [],
    "pre_emergency_corridors": [],
    "pre_medical_centers": [],
    "pre_restricted_areas": [],
    "pre_scenarios": [],
    "pre_sim_result": None,
    "pre_scenario_results": None,
    "pre_redesign_actions": None,
    "pre_redesign_result": None,
    "pre_redesign_comparison": None,
    "pre_risk_analysis": None,
    "pre_scenario_risk_analyses": None,
    "pre_expanded_element": None,
}

for k, v in _defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ------------------------------------------------------------------
# Helper: build PreEventConfig from session state
# ------------------------------------------------------------------
def _build_config():
    entry_gates = [
        GateConfig(
            name=g["name"],
            capacity=g["capacity"],
            gate_type="entry",
        )
        for g in st.session_state.pre_entry_gates
    ]

    exit_gates = [
        GateConfig(
            name=g["name"],
            capacity=g["capacity"],
            gate_type="exit",
        )
        for g in st.session_state.pre_exit_gates
    ]

    venue_layout = VenueLayout(
        zones=[
            ZoneElement(
                name=z["name"],
                bounds=(
                    z["x0"],
                    z["y0"],
                    z["x1"],
                    z["y1"],
                ),
                zone_type=z["zone_type"],
                capacity=z.get("capacity") or None,
                risk_threshold=z.get("risk_threshold") or None,
            )
            for z in st.session_state.pre_zones
        ],
        bottlenecks=[
            BottleneckElement(
                name=bn["name"],
                center=(
                    bn["cx"],
                    bn["cy"],
                ),
                width=bn["width"],
                height=bn["height"],
                capacity=bn["capacity"],
                density_threshold=bn["density_threshold"],
            )
            for bn in st.session_state.pre_bottlenecks
        ],
        routes=[
            RouteElement(
                name=rt["name"],
                waypoints=_parse_waypoints(
                    rt["waypoints_text"]
                ),
                route_type=rt["route_type"],
                width=rt["width"],
            )
            for rt in st.session_state.pre_routes
        ],
        barricades=[
            BarricadeElement(
                name=bd["name"],
                bounds=(
                    bd["x0"],
                    bd["y0"],
                    bd["x1"],
                    bd["y1"],
                ),
                behavior=bd["behavior"],
            )
            for bd in st.session_state.pre_barricades
        ],
        emergency_corridors=[
            EmergencyCorridorElement(
                name=ec["name"],
                waypoints=_parse_waypoints(
                    ec["waypoints_text"]
                ),
                width=ec["width"],
                capacity=ec["capacity"],
            )
            for ec in st.session_state.pre_emergency_corridors
        ],
        medical_centers=[
            MedicalCenterElement(
                name=mc["name"],
                center=(
                    mc["cx"],
                    mc["cy"],
                ),
                radius=mc["radius"],
            )
            for mc in st.session_state.pre_medical_centers
        ],
        restricted_areas=[
            RestrictedAreaElement(
                name=ra["name"],
                bounds=(
                    ra["x0"],
                    ra["y0"],
                    ra["x1"],
                    ra["y1"],
                ),
                restriction_type=ra["restriction_type"],
            )
            for ra in st.session_state.pre_restricted_areas
        ],
    )

    return PreEventConfig(
        expected_attendance=st.session_state.get(
            "pre_attendance",
            500,
        ),
        entry_gates=entry_gates,
        exit_gates=exit_gates,
        arrival_pattern=st.session_state.get(
            "pre_arrival_pattern",
            ArrivalPattern.UNIFORM,
        ),
        event_duration_s=st.session_state.get(
            "pre_duration_s",
            3600.0,
        ),
        custom_schedule=st.session_state.get(
            "pre_custom_schedule"
        ),
        venue_layout=venue_layout,
    )


# ------------------------------------------------------------------
# Helper: run simulation + scenarios
# ------------------------------------------------------------------
def _run_simulation():
    config = _build_config()

    errors = validate_config(
        config
    )

    if errors:
        return errors

    venue = build_venue_from_config(
        config
    )

    history, population = run_simulation(
        venue,
        duration_s=config.event_duration_s,
    )

    timestamps = [
        s.timestamp
        for s in history
    ]

    bn_zones = [
        zid
        for zid, z in venue.zones.items()
        if z.is_bottleneck
    ]

    bn_key = (
        bn_zones[0]
        if bn_zones
        else "bottleneck"
    )

    bottleneck_density = [
        s.zone_densities.get(
            bn_key,
            0.0,
        )
        for s in history
    ]

    total_active = [
        sum(s.zone_counts.values())
        for s in history
    ]

    peak_density = (
        max(bottleneck_density)
        if bottleneck_density
        else 0.0
    )

    peak_time = (
        timestamps[
            bottleneck_density.index(
                peak_density
            )
        ]
        if bottleneck_density
        else 0.0
    )

    bn_zone_obj = venue.zones.get(
        bn_key
    )

    st.session_state.pre_sim_result = {
        "venue": venue,
        "history": history,
        "population": population,
        "config": config,
        "timestamps": timestamps,
        "bottleneck_density": bottleneck_density,
        "total_active": total_active,
        "peak_density": peak_density,
        "peak_time": peak_time,
        "spawned": population.n_spawned,
        "exited": population.n_exited,
        "still_active": int(
            population.active.sum()
        ),
        "bn_key": bn_key,
        "bn_zone": bn_zone_obj,
    }

    scenario_results = []

    if st.session_state.pre_scenarios:
        from backend.simulation.scenarios import (
            Scenario,
            ScenarioType,
            run_scenario_simulation,
        )

        baseline_venue_for_scenarios = (
            build_venue_from_config(
                config
            )
        )

        scenario_results = []

        for sc in st.session_state.pre_scenarios:
            sc_type = ScenarioType(
                sc["scenario_type"]
            )

            scenario = Scenario(
                id=sc["id"],
                name=sc["name"],
                description=sc.get(
                    "description",
                    "",
                ),
                scenario_type=sc_type,
                parameters=sc["parameters"],
            )

            result_s = run_scenario_simulation(
                config,
                scenario,
                duration_s=config.event_duration_s,
                seed=0,
            )

            scenario_results.append(
                result_s
            )

        st.session_state.pre_scenario_results = (
            scenario_results
        )

    risk_analysis = compute_risk_analysis(
        history,
        population,
    )

    scenario_risk_analyses = []

    if scenario_results:
        for sr in scenario_results:
            ra = compute_risk_analysis(
                sr.history,
                sr.final_population,
            )

            scenario_risk_analyses.append(
                {
                    "scenario": sr,
                    "risk": ra,
                }
            )

    st.session_state.pre_risk_analysis = (
        risk_analysis
    )

    st.session_state.pre_scenario_risk_analyses = (
        scenario_risk_analyses
    )

    # Generate redesign recommendations from risk analysis
    redesign_actions = (
        generate_redesign_recommendations(
            config,
            history,
            population,
            risk_analysis,
        )
    )

    st.session_state.pre_redesign_actions = (
        redesign_actions
    )

    st.session_state.pre_redesign_result = None
    st.session_state.pre_redesign_comparison = None

    return []


# ------------------------------------------------------------------
# Header bar with workflow progress tracker
# ------------------------------------------------------------------
STAGE_LABELS = [
    "Simulate",
    "Identify Risk",
    "Redesign",
    "Prevent",
]

STAGE_FULL_NAMES = [
    "Simulate",
    "Identify Risk",
    "Redesign",
    "Prevent",
]

current_stage = st.session_state.get(
    "pre_current_stage",
    "simulate",
)

_stage_idx_h = (
    [
        "simulate",
        "identify_risk",
        "redesign",
        "prevent",
    ].index(current_stage)
    if current_stage in [
        "simulate",
        "identify_risk",
        "redesign",
        "prevent",
    ]
    else 0
)

_steps_html = ""

for _hi in range(4):
    _step_num = _hi + 1

    if _step_num <= _stage_idx_h:
        _hstate = "completed"
        _hicon = "&#x2713;"
        _hstatus = "Completed"

    elif _step_num == _stage_idx_h + 1:
        if _step_num == 4:
            _hstate = "completed"
            _hicon = "&#x2713;"
            _hstatus = "Completed"
        else:
            _hstate = "active"
            _hicon = "&#x25cf;"
            _hstatus = "In Progress"

    else:
        _hstate = "upcoming"
        _hicon = str(_step_num)
        _hstatus = "Upcoming"

    _steps_html += f"""
        <div class="workflow-step">
            <div class="workflow-circle {_hstate}">{_hicon}</div>
            <div class="workflow-label {_hstate}">
                {STAGE_LABELS[_hi]}
            </div>
            <div class="workflow-status {_hstate}">
                {_hstatus}
            </div>
        </div>
        """

    if _hi < 3:
        if _hi + 1 <= _stage_idx_h:
            _lstate = "completed"
        elif _hi + 1 == _stage_idx_h + 1:
            _lstate = "active"
        else:
            _lstate = "upcoming"

        _steps_html += (
            f'<div class="workflow-line {_lstate}"></div>'
        )

_header_html = f"""<div class="pre-header-bar">
<div class="brand">&#x1f6e1; CrowdSafe</div>
<div class="workflow-tracker">{_steps_html}</div>
<div style="min-width:120px;"></div>
</div>"""

st.markdown(
    _header_html,
    unsafe_allow_html=True,
)

st.markdown("---")


# ==================================================================
# STAGE ROUTING
# ==================================================================

current_step = st.session_state.get(
    "pre_current_step",
    1,
)


if current_stage == "identify_risk":
    # ============================================================
    # STAGE 2 -- IDENTIFY RISK: Full Analysis & Results
    # ============================================================
    result = st.session_state.get(
        "pre_sim_result"
    )

    ra = st.session_state.get(
        "pre_risk_analysis"
    )

    if result is None:
        st.warning(
            "No simulation results yet. Run a simulation first."
        )

        if st.button(
            "\u2190 Back to Simulate",
            key="risk_back_1",
        ):
            st.session_state.pre_current_stage = (
                "simulate"
            )
            st.rerun()

    else:
        bn_key = result["bn_key"]
        bn_zone = result["bn_zone"]

        st.markdown(
            "### Analysis & Results"
        )

        # A. Simulation Result
        st.markdown(
            "#### Simulation Result"
        )

        rc1, rc2, rc3, rc4, rc5, rc6 = st.columns(6)

        rc1.metric(
            "Peak Density",
            f'{result["peak_density"]:.3f} p/m\u00b2',
        )

        rc2.metric(
            "Peak Time",
            f'{result["peak_time"]:.0f} s',
        )

        rc3.metric(
            "People Spawned",
            result["spawned"],
        )

        rc4.metric(
            "People Exited",
            result["exited"],
        )

        rc5.metric(
            "Still Inside",
            result["still_active"],
        )

        cap_str = "N/A"

        if bn_zone:
            for bnc in result["config"].venue_layout.bottlenecks:
                if f"bn_{bnc.name}" == bn_key:
                    cap_str = (
                        f"{bnc.capacity:.1f} p/s"
                    )
                    break

        rc6.metric(
            "Bottleneck Cap.",
            cap_str,
        )

        st.markdown("---")

        # B. Risk Analysis
        st.markdown(
            "#### Risk Analysis"
        )

        if ra is not None:
            level = ra.risk_level.upper()

            colors = {
                "LOW": "green",
                "MODERATE": "orange",
                "HIGH": "red",
                "CRITICAL": "red",
            }

            color = colors.get(
                level,
                "gray",
            )

            st.markdown(
                f":{color}[**{level} RISK**] — "
                f"{ra.explanation}"
            )

            ri1, ri2, ri3 = st.columns(3)

            ri1.metric(
                "Highest-Risk Location",
                ra.highest_risk_location,
            )

            ri2.metric(
                "Critical Duration",
                f"{ra.critical_duration_s:.1f} s",
            )

            ri3.metric(
                "Crowd Trend",
                ra.crowd_trend,
            )

            if ra.supporting_factors:
                st.markdown(
                    "**Key Risk Factors**"
                )

                for f in ra.supporting_factors:
                    st.write(
                        f"\u2022 {f}"
                    )

        else:
            peak = result["peak_density"]

            if peak >= 0.07:
                st.error(
                    "\U0001f534 **CRITICAL RISK** — "
                    "Crowd density is dangerously high."
                )

            elif peak >= 0.05:
                st.warning(
                    "\U0001f7e0 **HIGH RISK** — "
                    "Crowd density is approaching unsafe levels."
                )

            elif peak >= 0.03:
                st.info(
                    "\U0001f7e1 **MODERATE RISK** — "
                    "Monitor crowd flow closely."
                )

            else:
                st.success(
                    "\U0001f7e2 **LOW RISK** — "
                    "Crowd density is within safe limits."
                )

        st.markdown("---")

        # C. Charts
        st.markdown(
            "#### Crowd Density Over Time"
        )

        df = pd.DataFrame(
            {
                "Time (s)": result["timestamps"],
                "Bottleneck Density (p/m\u00b2)": result[
                    "bottleneck_density"
                ],
            }
        )

        st.line_chart(
            df.set_index(
                "Time (s)"
            )
        )

        st.markdown(
            "#### People in Venue Over Time"
        )

        df2 = pd.DataFrame(
            {
                "Time (s)": result["timestamps"],
                "People": result[
                    "total_active"
                ],
            }
        )

        st.line_chart(
            df2.set_index(
                "Time (s)"
            )
        )

        st.markdown("---")

        # D. Bottleneck Analysis
        if ra is not None and ra.bottleneck_results:
            st.markdown(
                "#### Bottleneck Analysis"
            )

            bn_data = [
                {
                    "Bottleneck": b.zone_id,
                    "Peak Density": (
                        f"{b.peak_density:.3f} p/m\u00b2"
                    ),
                    "Threshold": (
                        f"{b.threshold:.1f} p/m\u00b2"
                    ),
                    "Status": b.status,
                }
                for b in ra.bottleneck_results
            ]

            st.dataframe(
                bn_data,
                use_container_width=True,
                hide_index=True,
            )

            st.markdown("---")

        # E. What-If Scenario Comparison
        scenario_results = (
            st.session_state.get(
                "pre_scenario_results"
            )
        )

        scenario_risk_analyses = (
            st.session_state.get(
                "pre_scenario_risk_analyses",
                [],
            )
        )

        if scenario_results:
            st.markdown(
                "#### What-If Scenario Comparison"
            )

            baseline_risk_label = (
                ra.risk_level.upper()
                if ra
                else "N/A"
            )

            comp_rows = [
                {
                    "Scenario": "**Baseline**",
                    "Peak Density": (
                        f'{result["peak_density"]:.3f} p/m\u00b2'
                    ),
                    "Spawned": result["spawned"],
                    "Exited": result["exited"],
                    "Active": result["still_active"],
                    "Risk": baseline_risk_label,
                }
            ]

            for sra in scenario_risk_analyses:
                sr = sra["scenario"]

                comp_rows.append(
                    {
                        "Scenario": sr.name,
                        "Peak Density": (
                            f'{sr.peak_density:.3f} p/m\u00b2'
                        ),
                        "Spawned": sr.spawned_count,
                        "Exited": sr.exited_count,
                        "Active": sr.final_active,
                        "Risk": sra[
                            "risk"
                        ].risk_level.upper(),
                    }
                )

            st.dataframe(
                comp_rows,
                use_container_width=True,
                hide_index=True,
            )

            all_risks = [
                (
                    "Baseline",
                    result["peak_density"],
                )
            ] + [
                (
                    sr.name,
                    sr.peak_density,
                )
                for sr in scenario_results
            ]

            best = min(
                all_risks,
                key=lambda x: x[1],
            )

            if best[0] != "Baseline":
                st.success(
                    f"**Best option:** {best[0]} "
                    f"has the lowest peak density "
                    f"at {best[1]:.3f} p/m\u00b2."
                )
            else:
                st.info(
                    "The baseline configuration performs "
                    "best among all tested scenarios."
                )

            sc_names = [
                sr.name
                for sr in scenario_results
            ]

            sel = st.selectbox(
                "View scenario chart",
                ["Baseline"] + sc_names,
                key="risk_sc_chart",
            )

            if sel == "Baseline":
                cdf = pd.DataFrame(
                    {
                        "Time (s)": result[
                            "timestamps"
                        ],
                        "Density": result[
                            "bottleneck_density"
                        ],
                    }
                )
            else:
                sel_sr = next(
                    sr
                    for sr in scenario_results
                    if sr.name == sel
                )

                ts = [
                    s.timestamp
                    for s in sel_sr.history
                ]

                bd = [
                    s.zone_densities.get(
                        result["bn_key"],
                        0.0,
                    )
                    for s in sel_sr.history
                ]

                cdf = pd.DataFrame(
                    {
                        "Time (s)": ts,
                        "Density": bd,
                    }
                )

            st.line_chart(
                cdf.set_index(
                    "Time (s)"
                )
            )

            st.markdown("---")

        # F. Redesign / Preventive Measures
        redesign_actions = (
            st.session_state.get(
                "pre_redesign_actions",
                [],
            )
        )

        if redesign_actions:
            st.markdown(
                "#### Recommended Preventive Measures"
            )

            for action in redesign_actions:
                with st.container(
                    border=True
                ):
                    st.markdown(
                        f"**{action.short_label()}**"
                    )

                    st.caption(
                        f"**Problem:** {action.reason}"
                    )

                    st.caption(
                        f"**Expected effect:** "
                        f"{action.expected_effect}"
                    )

                    if st.button(
                        "Apply",
                        key=f"risk_apply_{action.action_id}",
                    ):
                        with st.spinner(
                            "Running redesigned simulation..."
                        ):
                            from backend.simulation.redesign import (
                                run_redesigned_simulation as _rrs,
                                build_comparison as _bc,
                            )

                            from backend.simulation.risk_analysis import (
                                compute_risk_analysis as _cra,
                            )

                            red_hist, red_pop = (
                                _rrs(
                                    result["config"],
                                    [action],
                                    seed=0,
                                )
                            )

                            red_risk = _cra(
                                red_hist,
                                red_pop,
                            )

                            comparison = _bc(
                                ra,
                                red_risk,
                                [action],
                            )

                            st.session_state.pre_redesign_result = {
                                "history": red_hist,
                                "population": red_pop,
                                "risk": red_risk,
                            }

                            st.session_state.pre_redesign_comparison = (
                                comparison
                            )

                        st.rerun()

        elif ra and ra.risk_level in (
            "HIGH",
            "CRITICAL",
        ):
            st.info(
                "Risk is elevated but no specific "
                "preventive actions could be generated "
                "for this configuration."
            )

        else:
            st.success(
                "Risk levels are low. No additional "
                "preventive action was generated."
            )

        st.markdown("---")

        # G. Before/After Redesign Result
        comp = st.session_state.get(
            "pre_redesign_comparison"
        )

        red_risk_data = st.session_state.get(
            "pre_redesign_result"
        )

        if (
            comp is not None
            and red_risk_data is not None
        ):
            st.markdown(
                "#### Before/After Redesign Result"
            )

            col_b, col_a = st.columns(2)

            with col_b:
                st.markdown(
                    "**Before (Original)**"
                )

                risk_color_b = {
                    "LOW": "green",
                    "MODERATE": "orange",
                    "HIGH": "red",
                    "CRITICAL": "red",
                }.get(
                    comp.baseline_risk_level,
                    "gray",
                )

                st.metric(
                    "Peak Density",
                    f"{comp.baseline_peak_density:.3f} p/m\u00b2",
                )

                st.markdown(
                    f":{risk_color_b}[**"
                    f"{comp.baseline_risk_level}"
                    f"**]"
                )

            with col_a:
                st.markdown(
                    "**After (Redesigned)**"
                )

                risk_color_a = {
                    "LOW": "green",
                    "MODERATE": "orange",
                    "HIGH": "red",
                    "CRITICAL": "red",
                }.get(
                    comp.redesigned_risk_level,
                    "gray",
                )

                st.metric(
                    "Peak Density",
                    f"{comp.redesigned_peak_density:.3f} p/m\u00b2",
                    delta=(
                        f"{comp.density_reduction_pct:.1f}% reduction"
                        if comp.density_reduction_pct > 0
                        else None
                    ),
                    delta_color="normal",
                )

                st.markdown(
                    f":{risk_color_a}[**"
                    f"{comp.redesigned_risk_level}"
                    f"**]"
                )

            if comp.risk_improved:
                st.success(
                    f"Risk improved from "
                    f"{comp.baseline_risk_level} "
                    f"to {comp.redesigned_risk_level}."
                )

            elif comp.density_reduction_pct > 0:
                st.info(
                    f"Peak density reduced by "
                    f"{comp.density_reduction_pct:.1f}%."
                )

            else:
                st.warning(
                    "No improvement detected. "
                    "The redesign may not affect this bottleneck."
                )

            if comp.actions_applied:
                st.caption(
                    "Actions applied: "
                    + ", ".join(
                        comp.actions_applied
                    )
                )

            st.markdown("---")

        # Navigation
        nc1, nc2 = st.columns(2)

        with nc1:
            if st.button(
                "\u2190 Back to Simulate",
                key="risk_back_2",
            ):
                st.session_state.pre_current_stage = (
                    "simulate"
                )
                st.rerun()

        with nc2:
            if st.button(
                "Continue to Redesign \u2192",
                type="primary",
                key="risk_fwd",
            ):
                st.session_state.pre_current_stage = (
                    "redesign"
                )
                st.rerun()

    st.stop()


elif current_stage == "redesign":
    # ============================================================
    # STAGE 3 -- REDESIGN: Recommendations + What-If Scenarios
    # ============================================================
    import pandas as pd

    ra = st.session_state.get(
        "pre_risk_analysis"
    )

    redesign_actions = st.session_state.get(
        "pre_redesign_actions",
        [],
    )

    result = st.session_state.get(
        "pre_sim_result"
    )

    comp = st.session_state.get(
        "pre_redesign_comparison"
    )

    red_risk_data = st.session_state.get(
        "pre_redesign_result"
    )

    st.markdown(
        "### Redesign"
    )

    # What-If Scenario Comparison
    scenario_results = st.session_state.get(
        "pre_scenario_results"
    )

    scenario_risk_analyses = (
        st.session_state.get(
            "pre_scenario_risk_analyses",
            [],
        )
    )

    if scenario_results and result:
        st.markdown(
            "#### What-If Scenario Comparison"
        )

        baseline_risk_label = (
            ra.risk_level.upper()
            if ra
            else "N/A"
        )

        comp_rows = [
            {
                "Scenario": "**Baseline**",
                "Peak Density": (
                    f'{result["peak_density"]:.3f} p/m\u00b2'
                ),
                "Spawned": result["spawned"],
                "Exited": result["exited"],
                "Active": result["still_active"],
                "Risk": baseline_risk_label,
            }
        ]

        for sra in scenario_risk_analyses:
            sr = sra["scenario"]

            comp_rows.append(
                {
                    "Scenario": sr.name,
                    "Peak Density": (
                        f'{sr.peak_density:.3f} p/m\u00b2'
                    ),
                    "Spawned": sr.spawned_count,
                    "Exited": sr.exited_count,
                    "Active": sr.final_active,
                    "Risk": sra[
                        "risk"
                    ].risk_level.upper(),
                }
            )

        st.dataframe(
            comp_rows,
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("---")

    elif not scenario_results:
        st.info(
            "No What-If scenarios were configured. "
            "You can add them in the Simulate stage."
        )

        st.markdown("---")

    # Redesign Recommendations
    st.markdown(
        "#### Redesign Recommendations"
    )

    if not redesign_actions and (
        ra is None
        or ra.risk_level in ("LOW",)
    ):
        st.success(
            "Risk levels are low. "
            "No redesign actions are needed."
        )

    elif not redesign_actions and ra and ra.risk_level in (
        "HIGH",
        "CRITICAL",
    ):
        st.info(
            "Risk is elevated but no specific "
            "redesign actions could be generated "
            "for this configuration."
        )

    else:
        for action in redesign_actions:
            with st.container(
                border=True
            ):
                st.markdown(
                    f"**{action.short_label()}**"
                )

                st.caption(
                    f"**Why:** {action.reason}"
                )

                st.caption(
                    f"**Expected effect:** "
                    f"{action.expected_effect}"
                )

                if st.button(
                    "Apply",
                    key=f"redesign_apply_{action.action_id}",
                ):
                    with st.spinner(
                        "Running redesigned simulation..."
                    ):
                        from backend.simulation.redesign import (
                            run_redesigned_simulation as _rrs2,
                            build_comparison as _bc2,
                        )

                        from backend.simulation.risk_analysis import (
                            compute_risk_analysis as _cra2,
                        )

                        red_hist, red_pop = _rrs2(
                            result["config"],
                            [action],
                            seed=0,
                        )

                        red_risk = _cra2(
                            red_hist,
                            red_pop,
                        )

                        comparison = _bc2(
                            ra,
                            red_risk,
                            [action],
                        )

                        st.session_state.pre_redesign_result = {
                            "history": red_hist,
                            "population": red_pop,
                            "risk": red_risk,
                        }

                        st.session_state.pre_redesign_comparison = (
                            comparison
                        )

                    st.rerun()

    # Show before/after comparison if available
    if (
        comp is not None
        and red_risk_data is not None
    ):
        st.markdown("---")
        st.markdown(
            "#### Before/After Redesign Result"
        )

        col_b, col_a = st.columns(2)

        with col_b:
            st.markdown(
                "**Original Event**"
            )

            risk_color_b = {
                "LOW": "green",
                "MODERATE": "orange",
                "HIGH": "red",
                "CRITICAL": "red",
            }.get(
                comp.baseline_risk_level,
                "gray",
            )

            st.metric(
                "Peak Density",
                f"{comp.baseline_peak_density:.3f} p/m\u00b2",
            )

            st.markdown(
                f":{risk_color_b}[**"
                f"{comp.baseline_risk_level}"
                f"**]"
            )

        with col_a:
            st.markdown(
                "**Redesigned Event**"
            )

            risk_color_a = {
                "LOW": "green",
                "MODERATE": "orange",
                "HIGH": "red",
                "CRITICAL": "red",
            }.get(
                comp.redesigned_risk_level,
                "gray",
            )

            st.metric(
                "Peak Density",
                f"{comp.redesigned_peak_density:.3f} p/m\u00b2",
                delta=(
                    f"{comp.density_reduction_pct:.1f}% reduction"
                    if comp.density_reduction_pct > 0
                    else None
                ),
                delta_color="normal",
            )

            st.markdown(
                f":{risk_color_a}[**"
                f"{comp.redesigned_risk_level}"
                f"**]"
            )

        if comp.risk_improved:
            st.success(
                f"Risk reduced from "
                f"{comp.baseline_risk_level} "
                f"to {comp.redesigned_risk_level}."
            )

        elif comp.density_reduction_pct > 0:
            st.info(
                f"Peak density reduced by "
                f"{comp.density_reduction_pct:.1f}%."
            )

        else:
            st.warning(
                "No improvement detected. "
                "The redesign may not affect this bottleneck."
            )

        if comp.actions_applied:
            st.caption(
                "Actions applied: "
                + ", ".join(
                    comp.actions_applied
                )
            )

        # Navigation: Apply & Re-Simulate
        st.markdown("---")

        nav1, nav2, nav3 = st.columns(3)

        with nav1:
            if st.button(
                "\u2190 Back to Results",
                key="redesign_back",
            ):
                st.session_state.pre_current_stage = (
                    "identify_risk"
                )
                st.rerun()

        with nav2:
            if comp.risk_improved:
                if st.button(
                    "Apply & Re-Simulate",
                    type="primary",
                    key="redesign_resim",
                ):
                    with st.spinner(
                        "Re-running simulation with redesign..."
                    ):
                        from backend.simulation.redesign import (
                            run_redesigned_simulation as _rrs3,
                            apply_redesign as _ard,
                        )

                        from backend.simulation.risk_analysis import (
                            compute_risk_analysis as _cra3,
                        )

                        from backend.simulation.engine import (
                            run_simulation as _rs,
                        )

                        from backend.simulation.pre_event_config import (
                            build_venue_from_config as _bvc,
                        )

                        new_cfg = _ard(
                            result["config"],
                            [redesign_actions[0]],
                        )

                        venue = _bvc(
                            new_cfg
                        )

                        hist, pop = _rs(
                            venue,
                            duration_s=new_cfg.event_duration_s,
                        )

                        new_ra = _cra3(
                            hist,
                            pop,
                        )

                        st.session_state.pre_risk_analysis = (
                            new_ra
                        )

                        bn_zones = [
                            zid
                            for zid, z in venue.zones.items()
                            if z.is_bottleneck
                        ]

                        bn_key = (
                            bn_zones[0]
                            if bn_zones
                            else "bottleneck"
                        )

                        timestamps = [
                            s.timestamp
                            for s in hist
                        ]

                        bottleneck_density = [
                            s.zone_densities.get(
                                bn_key,
                                0.0,
                            )
                            for s in hist
                        ]

                        total_active = [
                            sum(
                                s.zone_counts.values()
                            )
                            for s in hist
                        ]

                        peak_density = (
                            max(
                                bottleneck_density
                            )
                            if bottleneck_density
                            else 0.0
                        )

                        peak_time = (
                            timestamps[
                                bottleneck_density.index(
                                    peak_density
                                )
                            ]
                            if bottleneck_density
                            else 0.0
                        )

                        st.session_state.pre_sim_result = {
                            "venue": venue,
                            "history": hist,
                            "population": pop,
                            "config": new_cfg,
                            "timestamps": timestamps,
                            "bottleneck_density": bottleneck_density,
                            "total_active": total_active,
                            "peak_density": peak_density,
                            "peak_time": peak_time,
                            "spawned": pop.n_spawned,
                            "exited": pop.n_exited,
                            "still_active": int(
                                pop.active.sum()
                            ),
                            "bn_key": bn_key,
                            "bn_zone": venue.zones.get(
                                bn_key
                            ),
                        }

                    st.session_state.pre_current_stage = (
                        "identify_risk"
                    )
                    st.rerun()

        with nav3:
            if st.button(
                "Continue to Prevent \u2192",
                type="primary",
                key="redesign_fwd",
            ):
                st.session_state.pre_current_stage = (
                    "prevent"
                )
                st.rerun()

    else:
        # No comparison yet - show navigation
        st.markdown("---")

        nc1, nc2 = st.columns(2)

        with nc1:
            if st.button(
                "\u2190 Back to Results",
                key="redesign_back_2",
            ):
                st.session_state.pre_current_stage = (
                    "identify_risk"
                )
                st.rerun()

        with nc2:
            if st.button(
                "Continue to Prevent \u2192",
                type="primary",
                key="redesign_fwd_2",
            ):
                st.session_state.pre_current_stage = (
                    "prevent"
                )
                st.rerun()

    st.stop()


elif current_stage == "prevent":
    # ============================================================
    # STAGE 4 -- PREVENT: Final Summary
    # ============================================================
    result = st.session_state.get(
        "pre_sim_result"
    )

    ra = st.session_state.get(
        "pre_risk_analysis"
    )

    comp = st.session_state.get(
        "pre_redesign_comparison"
    )

    redesign_actions = st.session_state.get(
        "pre_redesign_actions",
        [],
    )

    st.markdown(
        "### Prevention Summary"
    )

    if result is None:
        st.info(
            "No simulation results available."
        )

    else:
        st.write(
            "**SIMULATE** → "
            "**IDENTIFY RISK** → "
            "**RECOMMEND REDESIGN** → "
            "**APPLY** → "
            "**SIMULATE AGAIN** → "
            "**COMPARE**"
        )

        st.markdown("---")

        if comp and comp.risk_improved:
            st.success(
                f"Recommended action: Apply "
                f"**{comp.actions_applied[0]}** "
                f"to reduce peak density from "
                f"{comp.baseline_peak_density:.3f} "
                f"to {comp.redesigned_peak_density:.3f} p/m\u00b2."
            )

            st.metric(
                "Improvement",
                f"{comp.density_reduction_pct:.1f}% reduction",
            )

        elif (
            ra
            and ra.risk_level in (
                "HIGH",
                "CRITICAL",
            )
        ):
            if redesign_actions:
                st.warning(
                    "Apply a recommended redesign to reduce risk."
                )
            else:
                st.warning(
                    "Risk is elevated. "
                    "Adjust your event configuration."
                )

        else:
            st.success(
                "Risk levels are acceptable. "
                "No immediate action required."
            )

        # Event summary
        st.markdown("---")

        st.markdown(
            "#### Event Configuration Summary"
        )

        att = st.session_state.get(
            "pre_attendance",
            500,
        )

        dur_min = st.session_state.get(
            "pre_duration_min",
            60,
        )

        st.write(
            f"**Attendance:** {att:,} | "
            f"**Duration:** {dur_min} min"
        )

        # Venue summary
        st.markdown(
            "#### Venue Summary"
        )

        _vs = [
            (
                "Zones",
                len(
                    st.session_state.pre_zones
                ),
            ),
            (
                "Bottlenecks",
                len(
                    st.session_state.pre_bottlenecks
                ),
            ),
            (
                "Routes",
                len(
                    st.session_state.pre_routes
                ),
            ),
            (
                "Barricades",
                len(
                    st.session_state.pre_barricades
                ),
            ),
            (
                "Corridors",
                len(
                    st.session_state.pre_emergency_corridors
                ),
            ),
            (
                "Medical",
                len(
                    st.session_state.pre_medical_centers
                ),
            ),
            (
                "Restricted",
                len(
                    st.session_state.pre_restricted_areas
                ),
            ),
        ]

        st.write(
            " • ".join(
                f"{lbl}: {cnt}"
                for lbl, cnt in _vs
            )
        )

        # Navigation
        st.markdown("---")

        nc1, nc2 = st.columns(2)

        with nc1:
            if st.button(
                "\u2190 Modify Configuration",
                key="prevent_modify",
            ):
                st.session_state.pre_current_stage = (
                    "simulate"
                )

                st.session_state.pre_current_step = 1

                st.rerun()

        with nc2:
            if st.button(
                "Finish / New Simulation",
                type="primary",
                key="prevent_finish",
            ):
                st.session_state.pre_current_stage = (
                    "simulate"
                )

                st.session_state.pre_current_step = 1

                st.session_state.simulation_complete = False

                st.session_state.pre_sim_result = None
                st.session_state.pre_risk_analysis = None
                st.session_state.pre_scenario_results = None
                st.session_state.pre_scenario_risk_analyses = None
                st.session_state.pre_redesign_actions = None
                st.session_state.pre_redesign_result = None
                st.session_state.pre_redesign_comparison = None

                st.rerun()

    st.stop()


# ==================================================================
# STAGE 1 -- SIMULATE: Configuration Only
# ==================================================================

current = current_step

# Consume and clear expanded element target
_exp_target = st.session_state.pop(
    "pre_expanded_element",
    None,
)


# ----------------------------------------------------------
# STEP 1 -- Event Configuration
# ----------------------------------------------------------
if current == 1:
    st.markdown(
        "## Step 1: Event Configuration"
    )

    st.caption(
        "Tell CrowdSafe about your event."
    )

    st.session_state[
        "pre_attendance"
    ] = st.number_input(
        "Expected Attendance",
        min_value=1,
        value=st.session_state.get(
            "pre_attendance",
            500,
        ),
        step=50,
        help="How many people are expected to attend the event?",
    )

    dur_min = st.number_input(
        "Event Duration (minutes)",
        min_value=1,
        value=st.session_state.get(
            "pre_duration_min",
            60,
        ),
        step=5,
        help="How long will the event operate?",
    )

    st.session_state[
        "pre_duration_min"
    ] = dur_min

    st.session_state[
        "pre_duration_s"
    ] = dur_min * 60.0

    pattern_options = {
        "Uniform — people arrive steadily": ArrivalPattern.UNIFORM,
        "Early Peak — most arrive near the beginning": ArrivalPattern.EARLY_PEAK,
        "Late Peak — most arrive near the end": ArrivalPattern.LATE_PEAK,
        "Custom — define your own pattern": ArrivalPattern.CUSTOM,
    }

    pat_label = st.selectbox(
        "Arrival Pattern",
        options=list(
            pattern_options.keys()
        ),
        index=(
            list(
                pattern_options.values()
            ).index(
                st.session_state.get(
                    "pre_arrival_pattern",
                    ArrivalPattern.UNIFORM,
                )
            )
            if st.session_state.get(
                "pre_arrival_pattern",
                ArrivalPattern.UNIFORM,
            )
            in pattern_options.values()
            else 0
        ),
        help="When are most people expected to arrive?",
    )

    st.session_state[
        "pre_arrival_pattern"
    ] = pattern_options[
        pat_label
    ]

    if (
        st.session_state[
            "pre_arrival_pattern"
        ]
        == ArrivalPattern.CUSTOM
    ):
        custom_text = st.text_area(
            "Custom Schedule (one pair per line: time_sec,rate)",
            value=st.session_state.get(
                "pre_custom_text",
                "0,2.0\n60,4.0\n120,1.0",
            ),
        )

        st.session_state[
            "pre_custom_text"
        ] = custom_text

        custom_schedule = []

        for line in custom_text.strip().splitlines():
            line = line.strip()

            if not line:
                continue

            parts = line.split(",")

            if len(parts) == 2:
                try:
                    custom_schedule.append(
                        (
                            float(
                                parts[0].strip()
                            ),
                            float(
                                parts[1].strip()
                            ),
                        )
                    )
                except ValueError:
                    pass

        st.session_state[
            "pre_custom_schedule"
        ] = (
            custom_schedule
            if custom_schedule
            else None
        )

    else:
        st.session_state[
            "pre_custom_schedule"
        ] = None

    st.markdown("---")

    st.markdown(
        "##### Entry Gates"
    )

    st.caption(
        "Where will people enter the venue?"
    )

    for i, gate in enumerate(
        st.session_state.pre_entry_gates
    ):
        c1, c2, c3 = st.columns(
            [3, 2, 1]
        )

        with c1:
            st.session_state.pre_entry_gates[
                i
            ]["name"] = st.text_input(
                f"Gate {i+1} name",
                value=gate["name"],
                key=f"entry_name_{i}",
                label_visibility="collapsed",
            )

        with c2:
            st.session_state.pre_entry_gates[
                i
            ]["capacity"] = st.number_input(
                f"Gate {i+1} capacity (p/s)",
                min_value=0.1,
                value=gate["capacity"],
                step=0.5,
                key=f"entry_cap_{i}",
                label_visibility="collapsed",
            )

        with c3:
            if st.button(
                "\u2715",
                key=f"entry_rm_{i}",
                help="Remove gate",
            ):
                st.session_state.pre_entry_gates.pop(
                    i
                )
                st.rerun()

    if st.button(
        "+ Add Entry Gate"
    ):
        n = len(
            st.session_state.pre_entry_gates
        )

        st.session_state.pre_entry_gates.append(
            {
                "name": f"Entry {chr(65 + n)}",
                "capacity": 3.0,
            }
        )

        st.session_state.pre_expanded_element = (
            "entry_gates",
            n,
        )

        st.rerun()

    st.markdown(
        "##### Exit Gates"
    )

    st.caption(
        "Where will people leave the venue?"
    )

    for i, gate in enumerate(
        st.session_state.pre_exit_gates
    ):
        c1, c2, c3 = st.columns(
            [3, 2, 1]
        )

        with c1:
            st.session_state.pre_exit_gates[
                i
            ]["name"] = st.text_input(
                f"Exit {i+1} name",
                value=gate["name"],
                key=f"exit_name_{i}",
                label_visibility="collapsed",
            )

        with c2:
            st.session_state.pre_exit_gates[
                i
            ]["capacity"] = st.number_input(
                f"Exit {i+1} capacity (p/s)",
                min_value=0.1,
                value=gate["capacity"],
                step=0.5,
                key=f"exit_cap_{i}",
                label_visibility="collapsed",
            )

        with c3:
            if st.button(
                "\u2715",
                key=f"exit_rm_{i}",
                help="Remove gate",
            ):
                st.session_state.pre_exit_gates.pop(
                    i
                )
                st.rerun()

    if st.button(
        "+ Add Exit Gate"
    ):
        n = len(
            st.session_state.pre_exit_gates
        )

        st.session_state.pre_exit_gates.append(
            {
                "name": f"Exit {n + 1}",
                "capacity": 4.0,
            }
        )

        st.session_state.pre_expanded_element = (
            "exit_gates",
            n,
        )

        st.rerun()

    st.markdown("---")

    if st.button(
        "Done & Continue \u2192",
        type="primary",
        use_container_width=True,
    ):
        st.session_state.pre_current_step = 2
        st.rerun()


# ----------------------------------------------------------
# STEP 2 -- Venue Layout
# ----------------------------------------------------------
elif current == 2:
    st.markdown(
        "## Step 2: Venue Layout"
    )

    st.caption(
        "Describe the important areas of the venue "
        "so CrowdSafe can simulate how people may move through it."
    )

    _zone_types = [
        "general",
        "gathering",
        "corridor",
        "staging",
    ]

    _route_types = [
        "primary",
        "secondary",
        "emergency",
    ]

    _bar_behaviors = [
        "block",
        "slow",
        "filter",
    ]

    _restriction_types = [
        "no_entry",
        "staff_only",
        "emergency_only",
    ]

    # -- Zones --
    st.markdown(
        "##### Zones"
    )

    st.caption(
        "Add important areas where people will gather or move."
    )

    _zl = st.session_state.pre_zones

    for _zi, _zitem in enumerate(_zl):
        _is_expanded = (
            _exp_target
            == ("zones", _zi)
        )

        with st.expander(
            f'Zone {_zi + 1}: {_zitem.get("name", "?")}',
            expanded=_is_expanded,
        ):
            _zc1, _zc2 = st.columns(
                [4, 1]
            )

            with _zc1:
                _zl[_zi]["name"] = st.text_input(
                    "Name",
                    value=_zitem["name"],
                    key=(
                        "pre_zone_name_%d"
                        % _zi
                    ),
                    label_visibility="collapsed",
                )

                _zcols = st.columns(3)

                with _zcols[0]:
                    _zti = (
                        _zone_types.index(
                            _zitem["zone_type"]
                        )
                        if _zitem["zone_type"]
                        in _zone_types
                        else 0
                    )

                    _zl[_zi][
                        "zone_type"
                    ] = st.selectbox(
                        "Type",
                        _zone_types,
                        index=_zti,
                        key=(
                            "pre_zone_type_%d"
                            % _zi
                        ),
                        label_visibility="collapsed",
                    )

                with _zcols[1]:
                    _zl[_zi][
                        "capacity"
                    ] = st.number_input(
                        "Capacity",
                        value=float(
                            _zitem.get(
                                "capacity"
                            )
                            or 0
                        ),
                        min_value=0.0,
                        step=10.0,
                        key=(
                            "pre_zone_cap_%d"
                            % _zi
                        ),
                        label_visibility="collapsed",
                        help="0 = no limit",
                    )

                with _zcols[2]:
                    _zl[_zi][
                        "risk_threshold"
                    ] = st.number_input(
                        "Threshold",
                        value=float(
                            _zitem.get(
                                "risk_threshold"
                            )
                            or 0
                        ),
                        min_value=0.0,
                        step=0.5,
                        key=(
                            "pre_zone_thresh_%d"
                            % _zi
                        ),
                        label_visibility="collapsed",
                        help="0 = default",
                    )

                with st.expander(
                    "Advanced positioning",
                    expanded=False,
                ):
                    _zac = st.columns(4)

                    with _zac[0]:
                        _zl[_zi]["x0"] = st.number_input(
                            "x0",
                            value=_zitem["x0"],
                            step=1.0,
                            key=(
                                "pre_zone_x0_%d"
                                % _zi
                            ),
                        )

                    with _zac[1]:
                        _zl[_zi]["y0"] = st.number_input(
                            "y0",
                            value=_zitem["y0"],
                            step=1.0,
                            key=(
                                "pre_zone_y0_%d"
                                % _zi
                            ),
                        )

                    with _zac[2]:
                        _zl[_zi]["x1"] = st.number_input(
                            "x1",
                            value=_zitem["x1"],
                            step=1.0,
                            key=(
                                "pre_zone_x1_%d"
                                % _zi
                            ),
                        )

                    with _zac[3]:
                        _zl[_zi]["y1"] = st.number_input(
                            "y1",
                            value=_zitem["y1"],
                            step=1.0,
                            key=(
                                "pre_zone_y1_%d"
                                % _zi
                            ),
                        )

            with _zc2:
                if st.button(
                    "\u2715 Remove",
                    key=(
                        "pre_zone_rm_%d"
                        % _zi
                    ),
                ):
                    _zl.pop(_zi)
                    st.rerun()

    if not _zl:
        st.caption(
            "No zones added yet."
        )

    if st.button(
        "+ Add Zone",
        key="pre_zone_add",
    ):
        _zl.append(
            {
                "name": "Zone %d"
                % (
                    len(_zl) + 1
                ),
                "x0": 5.0,
                "y0": 5.0,
                "x1": 15.0,
                "y1": 10.0,
                "zone_type": "general",
                "capacity": 0.0,
                "risk_threshold": 0.0,
            }
        )

        st.session_state.pre_expanded_element = (
            "zones",
            len(_zl) - 1,
        )

        st.rerun()

    st.markdown("---")

    # -- Bottlenecks --
    st.markdown(
        "##### Bottlenecks / Narrow Passages"
    )

    st.caption(
        "Add narrow areas where people may become crowded."
    )

    _bl = st.session_state.pre_bottlenecks

    for _bi, _bitem in enumerate(_bl):
        _is_expanded = (
            _exp_target
            == (
                "bottlenecks",
                _bi,
            )
        )

        with st.expander(
            f'Bottleneck {_bi + 1}: {_bitem.get("name", "?")}',
            expanded=_is_expanded,
        ):
            _bc1, _bc2 = st.columns(
                [4, 1]
            )

            with _bc1:
                _bl[_bi]["name"] = st.text_input(
                    "Name",
                    value=_bitem["name"],
                    key=(
                        "pre_bn_name_%d"
                        % _bi
                    ),
                    label_visibility="collapsed",
                )

                _bcols = st.columns(2)

                with _bcols[0]:
                    _bl[_bi][
                        "capacity"
                    ] = st.number_input(
                        "Capacity (p/s)",
                        value=_bitem[
                            "capacity"
                        ],
                        min_value=0.1,
                        step=0.5,
                        key=(
                            "pre_bn_cap_%d"
                            % _bi
                        ),
                    )

                with _bcols[1]:
                    _bl[_bi][
                        "density_threshold"
                    ] = st.number_input(
                        "Threshold (p/m\u00b2)",
                        value=_bitem[
                            "density_threshold"
                        ],
                        min_value=0.1,
                        step=0.5,
                        key=(
                            "pre_bn_thresh_%d"
                            % _bi
                        ),
                    )

                with st.expander(
                    "Advanced positioning",
                    expanded=False,
                ):
                    _bac = st.columns(4)

                    with _bac[0]:
                        _bl[_bi]["cx"] = st.number_input(
                            "Center X",
                            value=_bitem["cx"],
                            step=1.0,
                            key=(
                                "pre_bn_cx_%d"
                                % _bi
                            ),
                        )

                    with _bac[1]:
                        _bl[_bi]["cy"] = st.number_input(
                            "Center Y",
                            value=_bitem["cy"],
                            step=1.0,
                            key=(
                                "pre_bn_cy_%d"
                                % _bi
                            ),
                        )

                    with _bac[2]:
                        _bl[_bi][
                            "width"
                        ] = st.number_input(
                            "Width (m)",
                            value=_bitem[
                                "width"
                            ],
                            min_value=0.1,
                            step=0.5,
                            key=(
                                "pre_bn_w_%d"
                                % _bi
                            ),
                        )

                    with _bac[3]:
                        _bl[_bi][
                            "height"
                        ] = st.number_input(
                            "Height (m)",
                            value=_bitem[
                                "height"
                            ],
                            min_value=0.1,
                            step=0.5,
                            key=(
                                "pre_bn_h_%d"
                                % _bi
                            ),
                        )

            with _bc2:
                if st.button(
                    "\u2715 Remove",
                    key=(
                        "pre_bn_rm_%d"
                        % _bi
                    ),
                ):
                    _bl.pop(_bi)
                    st.rerun()

    if not _bl:
        st.caption(
            "No bottlenecks added yet."
        )

    if st.button(
        "+ Add Bottleneck",
        key="pre_bn_add",
    ):
        _bl.append(
            {
                "name": "Passage %d"
                % (
                    len(_bl) + 1
                ),
                "cx": 20.0,
                "cy": 15.0,
                "width": 4.0,
                "height": 4.0,
                "capacity": 3.0,
                "density_threshold": 4.0,
            }
        )

        st.session_state.pre_expanded_element = (
            "bottlenecks",
            len(_bl) - 1,
        )

        st.rerun()

    st.markdown("---")

    # -- Pedestrian Routes --
    st.markdown(
        "##### Pedestrian Routes"
    )

    st.caption(
        "Show the paths people are expected to follow."
    )

    _rl = st.session_state.pre_routes

    for _ri, _ritem in enumerate(_rl):
        _is_expanded = (
            _exp_target
            == ("routes", _ri)
        )

        with st.expander(
            f'Route {_ri + 1}: {_ritem.get("name", "?")}',
            expanded=_is_expanded,
        ):
            _rc1, _rc2 = st.columns(
                [4, 1]
            )

            with _rc1:
                _rl[_ri]["name"] = st.text_input(
                    "Name",
                    value=_ritem["name"],
                    key=(
                        "pre_route_name_%d"
                        % _ri
                    ),
                    label_visibility="collapsed",
                )

                _rl[_ri][
                    "waypoints_text"
                ] = st.text_input(
                    "Waypoints (x,y pairs separated by spaces)",
                    value=_ritem[
                        "waypoints_text"
                    ],
                    key=(
                        "pre_route_wp_%d"
                        % _ri
                    ),
                )

                _rcols = st.columns(2)

                with _rcols[0]:
                    _rti = (
                        _route_types.index(
                            _ritem[
                                "route_type"
                            ]
                        )
                        if _ritem[
                            "route_type"
                        ]
                        in _route_types
                        else 0
                    )

                    _rl[_ri][
                        "route_type"
                    ] = st.selectbox(
                        "Type",
                        _route_types,
                        index=_rti,
                        key=(
                            "pre_route_type_%d"
                            % _ri
                        ),
                    )

                with _rcols[1]:
                    _rl[_ri][
                        "width"
                    ] = st.number_input(
                        "Width (m)",
                        value=_ritem[
                            "width"
                        ],
                        min_value=0.1,
                        step=0.5,
                        key=(
                            "pre_route_w_%d"
                            % _ri
                        ),
                    )

            with _rc2:
                if st.button(
                    "\u2715 Remove",
                    key=(
                        "pre_route_rm_%d"
                        % _ri
                    ),
                ):
                    _rl.pop(_ri)
                    st.rerun()

    if not _rl:
        st.caption(
            "No routes added yet."
        )

    if st.button(
        "+ Add Route",
        key="pre_route_add",
    ):
        _rl.append(
            {
                "name": "Route %d"
                % (
                    len(_rl) + 1
                ),
                "waypoints_text": "5,25 20,15 35,5",
                "route_type": "primary",
                "width": 3.0,
            }
        )

        st.session_state.pre_expanded_element = (
            "routes",
            len(_rl) - 1,
        )

        st.rerun()

    st.markdown("---")

    # -- Barricades --
    st.markdown(
        "##### Barricades"
    )

    st.caption(
        "Add barriers that can block or slow people."
    )

    _bal = st.session_state.pre_barricades

    for _bai, _baitem in enumerate(_bal):
        _is_expanded = (
            _exp_target
            == ("barricades", _bai)
        )

        with st.expander(
            f'Barricade {_bai + 1}: {_baitem.get("name", "?")}',
            expanded=_is_expanded,
        ):
            _bac1, _bac2 = st.columns(
                [4, 1]
            )

            with _bac1:
                _bal[_bai]["name"] = st.text_input(
                    "Name",
                    value=_baitem["name"],
                    key=(
                        "pre_bar_name_%d"
                        % _bai
                    ),
                    label_visibility="collapsed",
                )

                _bahi = (
                    _bar_behaviors.index(
                        _baitem["behavior"]
                    )
                    if _baitem[
                        "behavior"
                    ]
                    in _bar_behaviors
                    else 0
                )

                _bal[_bai][
                    "behavior"
                ] = st.selectbox(
                    "Behavior",
                    _bar_behaviors,
                    index=_bahi,
                    key=(
                        "pre_bar_beh_%d"
                        % _bai
                    ),
                )

                with st.expander(
                    "Advanced positioning",
                    expanded=False,
                ):
                    _baac = st.columns(4)

                    with _baac[0]:
                        _bal[_bai]["x0"] = st.number_input(
                            "x0",
                            value=_baitem["x0"],
                            step=1.0,
                            key=(
                                "pre_bar_x0_%d"
                                % _bai
                            ),
                        )

                    with _baac[1]:
                        _bal[_bai]["y0"] = st.number_input(
                            "y0",
                            value=_baitem["y0"],
                            step=1.0,
                            key=(
                                "pre_bar_y0_%d"
                                % _bai
                            ),
                        )

                    with _baac[2]:
                        _bal[_bai]["x1"] = st.number_input(
                            "x1",
                            value=_baitem["x1"],
                            step=1.0,
                            key=(
                                "pre_bar_x1_%d"
                                % _bai
                            ),
                        )

                    with _baac[3]:
                        _bal[_bai]["y1"] = st.number_input(
                            "y1",
                            value=_baitem["y1"],
                            step=1.0,
                            key=(
                                "pre_bar_y1_%d"
                                % _bai
                            ),
                        )

            with _bac2:
                if st.button(
                    "\u2715 Remove",
                    key=(
                        "pre_bar_rm_%d"
                        % _bai
                    ),
                ):
                    _bal.pop(_bai)
                    st.rerun()

    if not _bal:
        st.caption(
            "No barricades added yet."
        )

    if st.button(
        "+ Add Barricade",
        key="pre_bar_add",
    ):
        _bal.append(
            {
                "name": "Wall %d"
                % (
                    len(_bal) + 1
                ),
                "x0": 10.0,
                "y0": 10.0,
                "x1": 12.0,
                "y1": 12.0,
                "behavior": "block",
            }
        )

        st.session_state.pre_expanded_element = (
            "barricades",
            len(_bal) - 1,
        )

        st.rerun()

    st.markdown("---")

    # -- Emergency Corridors --
    st.markdown(
        "##### Emergency Corridors"
    )

    st.caption(
        "Reserve clear paths for emergency movement."
    )

    _ecl = st.session_state.pre_emergency_corridors

    for _eci, _ecitem in enumerate(_ecl):
        _is_expanded = (
            _exp_target
            == ("corridors", _eci)
        )

        with st.expander(
            f'Corridor {_eci + 1}: {_ecitem.get("name", "?")}',
            expanded=_is_expanded,
        ):
            _ecc1, _ecc2 = st.columns(
                [4, 1]
            )

            with _ecc1:
                _ecl[_eci]["name"] = st.text_input(
                    "Name",
                    value=_ecitem["name"],
                    key=(
                        "pre_corr_name_%d"
                        % _eci
                    ),
                    label_visibility="collapsed",
                )

                _ecl[_eci][
                    "waypoints_text"
                ] = st.text_input(
                    "Waypoints (x,y pairs separated by spaces)",
                    value=_ecitem[
                        "waypoints_text"
                    ],
                    key=(
                        "pre_corr_wp_%d"
                        % _eci
                    ),
                )

                _eccols = st.columns(2)

                with _eccols[0]:
                    _ecl[_eci][
                        "width"
                    ] = st.number_input(
                        "Width (m)",
                        value=_ecitem[
                            "width"
                        ],
                        min_value=0.1,
                        step=0.5,
                        key=(
                            "pre_corr_w_%d"
                            % _eci
                        ),
                    )

                with _eccols[1]:
                    _ecl[_eci][
                        "capacity"
                    ] = st.number_input(
                        "Capacity (p/s)",
                        value=_ecitem[
                            "capacity"
                        ],
                        min_value=0.1,
                        step=0.5,
                        key=(
                            "pre_corr_cap_%d"
                            % _eci
                        ),
                    )

            with _ecc2:
                if st.button(
                    "\u2715 Remove",
                    key=(
                        "pre_corr_rm_%d"
                        % _eci
                    ),
                ):
                    _ecl.pop(_eci)
                    st.rerun()

    if not _ecl:
        st.caption(
            "No emergency corridors added yet."
        )

    if st.button(
        "+ Add Emergency Corridor",
        key="pre_corr_add",
    ):
        _ecl.append(
            {
                "name": "Exit Route %d"
                % (
                    len(_ecl) + 1
                ),
                "waypoints_text": "20,15 20,3",
                "width": 3.0,
                "capacity": 5.0,
            }
        )

        st.session_state.pre_expanded_element = (
            "corridors",
            len(_ecl) - 1,
        )

        st.rerun()

    st.markdown("---")

    # -- Medical Centers --
    st.markdown(
        "##### Medical Centers"
    )

    st.caption(
        "Mark locations where medical help will be available."
    )

    _mcl = st.session_state.pre_medical_centers

    for _mci, _mcitem in enumerate(_mcl):
        _is_expanded = (
            _exp_target
            == ("medical", _mci)
        )

        with st.expander(
            f'Medical Center {_mci + 1}: {_mcitem.get("name", "?")}',
            expanded=_is_expanded,
        ):
            _mcc1, _mcc2 = st.columns(
                [4, 1]
            )

            with _mcc1:
                _mcl[_mci]["name"] = st.text_input(
                    "Name",
                    value=_mcitem["name"],
                    key=(
                        "pre_med_name_%d"
                        % _mci
                    ),
                    label_visibility="collapsed",
                )

                _mcl[_mci][
                    "radius"
                ] = st.number_input(
                    "Radius (m)",
                    value=_mcitem["radius"],
                    min_value=0.1,
                    step=0.5,
                    key=(
                        "pre_med_r_%d"
                        % _mci
                    ),
                )

                with st.expander(
                    "Advanced positioning",
                    expanded=False,
                ):
                    _mcac = st.columns(2)

                    with _mcac[0]:
                        _mcl[_mci]["cx"] = st.number_input(
                            "Center X",
                            value=_mcitem["cx"],
                            step=1.0,
                            key=(
                                "pre_med_cx_%d"
                                % _mci
                            ),
                        )

                    with _mcac[1]:
                        _mcl[_mci]["cy"] = st.number_input(
                            "Center Y",
                            value=_mcitem["cy"],
                            step=1.0,
                            key=(
                                "pre_med_cy_%d"
                                % _mci
                            ),
                        )

            with _mcc2:
                if st.button(
                    "\u2715 Remove",
                    key=(
                        "pre_med_rm_%d"
                        % _mci
                    ),
                ):
                    _mcl.pop(_mci)
                    st.rerun()

    if not _mcl:
        st.caption(
            "No medical centers added yet."
        )

    if st.button(
        "+ Add Medical Center",
        key="pre_med_add",
    ):
        _mcl.append(
            {
                "name": "First Aid %d"
                % (
                    len(_mcl) + 1
                ),
                "cx": 5.0,
                "cy": 5.0,
                "radius": 3.0,
            }
        )

        st.session_state.pre_expanded_element = (
            "medical",
            len(_mcl) - 1,
        )

        st.rerun()

    st.markdown("---")

    # -- Restricted Areas --
    st.markdown(
        "##### Restricted Areas"
    )

    st.caption(
        "Mark areas where visitors should not enter."
    )

    _ral = st.session_state.pre_restricted_areas

    for _rai, _raitem in enumerate(_ral):
        _is_expanded = (
            _exp_target
            == (
                "restricted",
                _rai,
            )
        )

        with st.expander(
            f'Restricted Area {_rai + 1}: {_raitem.get("name", "?")}',
            expanded=_is_expanded,
        ):
            _rac1, _rac2 = st.columns(
                [4, 1]
            )

            with _rac1:
                _ral[_rai]["name"] = st.text_input(
                    "Name",
                    value=_raitem["name"],
                    key=(
                        "pre_res_name_%d"
                        % _rai
                    ),
                    label_visibility="collapsed",
                )

                _rati = (
                    _restriction_types.index(
                        _raitem[
                            "restriction_type"
                        ]
                    )
                    if _raitem[
                        "restriction_type"
                    ]
                    in _restriction_types
                    else 0
                )

                _ral[_rai][
                    "restriction_type"
                ] = st.selectbox(
                    "Restriction",
                    _restriction_types,
                    index=_rati,
                    key=(
                        "pre_res_type_%d"
                        % _rai
                    ),
                )

                with st.expander(
                    "Advanced positioning",
                    expanded=False,
                ):
                    _raac = st.columns(4)

                    with _raac[0]:
                        _ral[_rai]["x0"] = st.number_input(
                            "x0",
                            value=_raitem["x0"],
                            step=1.0,
                            key=(
                                "pre_res_x0_%d"
                                % _rai
                            ),
                        )

                    with _raac[1]:
                        _ral[_rai]["y0"] = st.number_input(
                            "y0",
                            value=_raitem["y0"],
                            step=1.0,
                            key=(
                                "pre_res_y0_%d"
                                % _rai
                            ),
                        )

                    with _raac[2]:
                        _ral[_rai]["x1"] = st.number_input(
                            "x1",
                            value=_raitem["x1"],
                            step=1.0,
                            key=(
                                "pre_res_x1_%d"
                                % _rai
                            ),
                        )

                    with _raac[3]:
                        _ral[_rai]["y1"] = st.number_input(
                            "y1",
                            value=_raitem["y1"],
                            step=1.0,
                            key=(
                                "pre_res_y1_%d"
                                % _rai
                            ),
                        )

            with _rac2:
                if st.button(
                    "\u2715 Remove",
                    key=(
                        "pre_res_rm_%d"
                        % _rai
                    ),
                ):
                    _ral.pop(_rai)
                    st.rerun()

    if not _ral:
        st.caption(
            "No restricted areas added yet."
        )

    if st.button(
        "+ Add Restricted Area",
        key="pre_res_add",
    ):
        _ral.append(
            {
                "name": "No-Go %d"
                % (
                    len(_ral) + 1
                ),
                "x0": 0.0,
                "y0": 0.1,
                "x1": 5.0,
                "y1": 5.0,
                "restriction_type": "no_entry",
            }
        )

        st.session_state.pre_expanded_element = (
            "restricted",
            len(_ral) - 1,
        )

        st.rerun()

    st.markdown("---")

    bc1, bc2 = st.columns(2)

    with bc1:
        if st.button(
            "\u2190 Back"
        ):
            st.session_state.pre_current_step = 1
            st.rerun()

    with bc2:
        if st.button(
            "Done & Continue \u2192",
            type="primary",
            use_container_width=True,
        ):
            st.session_state.pre_current_step = 3
            st.rerun()


# ----------------------------------------------------------
# STEP 3 -- What-If Scenarios + Run Simulation
# ----------------------------------------------------------
elif current == 3:
    st.markdown(
        "## Step 3: What-If Scenarios"
    )

    st.caption(
        "Test situations that could happen during the event "
        "before it actually begins."
    )

    type_labels = {
        "additional_crowd": (
            "Extra Crowd at a Gate"
        ),
        "exit_unavailable": (
            "Exit Becomes Unavailable"
        ),
        "crowd_movement": (
            "Sudden Crowd Movement"
        ),
    }

    type_descs = {
        "additional_crowd": (
            "What happens if many more people enter through one gate?"
        ),
        "exit_unavailable": (
            "What happens if one exit cannot be used?"
        ),
        "crowd_movement": (
            "What happens if a large group suddenly moves toward one area?"
        ),
    }

    for i, sc in enumerate(
        st.session_state.pre_scenarios
    ):
        _is_expanded = (
            _exp_target
            == (
                "scenarios",
                i,
            )
        )

        with st.expander(
            f"Scenario {i+1}: {sc['name']}",
            expanded=_is_expanded,
        ):
            entry_names = [
                g["name"]
                for g in st.session_state.pre_entry_gates
            ]

            exit_names = [
                g["name"]
                for g in st.session_state.pre_exit_gates
            ]

            params = sc.get(
                "parameters",
                {},
            )

            st.session_state.pre_scenarios[
                i
            ]["name"] = st.text_input(
                "Name",
                value=sc["name"],
                key=f"sc_name_{i}",
            )

            chosen_label = type_labels.get(
                sc["scenario_type"],
                "Extra Crowd at a Gate",
            )

            new_label = st.selectbox(
                "Type",
                list(
                    type_labels.values()
                ),
                index=list(
                    type_labels.values()
                ).index(
                    chosen_label
                ),
                key=f"sc_type_{i}",
            )

            rev = {
                v: k
                for k, v in type_labels.items()
            }

            st.session_state.pre_scenarios[
                i
            ]["scenario_type"] = rev[
                new_label
            ]

            sc_t = st.session_state.pre_scenarios[
                i
            ]["scenario_type"]

            st.caption(
                type_descs.get(
                    sc_t,
                    "",
                )
            )

            if sc_t == "additional_crowd":
                st.session_state.pre_scenarios[
                    i
                ]["parameters"]["gate_id"] = (
                    st.selectbox(
                        "Entry Gate",
                        entry_names,
                        index=(
                            entry_names.index(
                                params.get(
                                    "gate_id",
                                    entry_names[0],
                                )
                            )
                            if params.get(
                                "gate_id",
                                entry_names[0],
                            )
                            in entry_names
                            else 0
                        ),
                        key=f"sc_gate_{i}",
                    )
                )

                extra = st.number_input(
                    "Additional People",
                    min_value=1,
                    value=int(
                        params.get(
                            "extra_count",
                            100,
                        )
                    ),
                    step=50,
                    key=f"sc_extra_{i}",
                )

                st.session_state.pre_scenarios[
                    i
                ]["parameters"][
                    "extra_count"
                ] = extra

                if extra > 10000:
                    st.warning(
                        "Very large simulation — "
                        "execution may be slow."
                    )
                elif extra > 2000:
                    st.info(
                        "Large simulation — "
                        "may take longer than usual."
                    )

            elif sc_t == "exit_unavailable":
                st.session_state.pre_scenarios[
                    i
                ]["parameters"]["gate_id"] = (
                    st.selectbox(
                        "Exit Gate to Block",
                        exit_names,
                        index=(
                            exit_names.index(
                                params.get(
                                    "gate_id",
                                    exit_names[0],
                                )
                            )
                            if params.get(
                                "gate_id",
                                exit_names[0],
                            )
                            in exit_names
                            else 0
                        ),
                        key=f"sc_exit_{i}",
                    )
                )

            elif sc_t == "crowd_movement":
                st.session_state.pre_scenarios[
                    i
                ]["parameters"][
                    "source_gate_id"
                ] = st.selectbox(
                    "Source Entry Gate",
                    entry_names,
                    index=(
                        entry_names.index(
                            params.get(
                                "source_gate_id",
                                entry_names[0],
                            )
                        )
                        if params.get(
                            "source_gate_id",
                            entry_names[0],
                        )
                        in entry_names
                        else 0
                    ),
                    key=f"sc_src_{i}",
                )

                st.session_state.pre_scenarios[
                    i
                ]["parameters"][
                    "target_zone_id"
                ] = st.text_input(
                    "Target Zone ID",
                    value=params.get(
                        "target_zone_id",
                        "bottleneck",
                    ),
                    key=f"sc_tgt_{i}",
                )

                col_t1, col_t2 = st.columns(2)

                with col_t1:
                    st.session_state.pre_scenarios[
                        i
                    ]["parameters"][
                        "redirect_start"
                    ] = st.number_input(
                        "Redirect Start (s)",
                        min_value=0.0,
                        value=float(
                            params.get(
                                "redirect_start",
                                60.0,
                            )
                        ),
                        step=10.0,
                        key=f"sc_rstart_{i}",
                    )

                with col_t2:
                    st.session_state.pre_scenarios[
                        i
                    ]["parameters"][
                        "redirect_end"
                    ] = st.number_input(
                        "Redirect End (s)",
                        min_value=0.0,
                        value=float(
                            params.get(
                                "redirect_end",
                                180.0,
                            )
                        ),
                        step=10.0,
                        key=f"sc_rend_{i}",
                    )

                extra_mov = st.number_input(
                    "Additional People",
                    min_value=1,
                    value=int(
                        params.get(
                            "extra_count",
                            100,
                        )
                    ),
                    step=50,
                    key=f"sc_mov_extra_{i}",
                )

                st.session_state.pre_scenarios[
                    i
                ]["parameters"][
                    "extra_count"
                ] = extra_mov

                if extra_mov > 10000:
                    st.warning(
                        "Very large simulation — "
                        "execution may be slow."
                    )
                elif extra_mov > 2000:
                    st.info(
                        "Large simulation — "
                        "may take longer than usual."
                    )

            if st.button(
                "Remove Scenario",
                key=f"sc_rm_{i}",
            ):
                st.session_state.pre_scenarios.pop(
                    i
                )
                st.rerun()

    if st.button(
        "+ Add What-If Scenario"
    ):
        n = len(
            st.session_state.pre_scenarios
        )

        st.session_state.pre_scenarios.append(
            {
                "id": f"scenario_{n+1}",
                "name": f"Scenario {n+1}",
                "description": "",
                "scenario_type": "additional_crowd",
                "parameters": {
                    "gate_id": (
                        st.session_state.pre_entry_gates[
                            0
                        ]["name"]
                        if st.session_state.pre_entry_gates
                        else "Entry A"
                    ),
                    "extra_count": 100,
                },
            }
        )

        st.session_state.pre_expanded_element = (
            "scenarios",
            n,
        )

        st.rerun()

    if not st.session_state.pre_scenarios:
        st.caption(
            "No scenarios configured. "
            "Add one to compare alternative outcomes."
        )

    st.markdown("---")

    # Run Simulation Button
    if st.button(
        "Run Simulation \u2192",
        type="primary",
        use_container_width=True,
    ):
        if st.session_state.get(
            "simulation_complete",
            False,
        ):
            st.session_state.pre_current_stage = (
                "identify_risk"
            )

            st.rerun()

        else:
            with st.spinner(
                "Running simulation..."
            ):
                try:
                    errors = _run_simulation()

                except Exception as e:
                    st.error(
                        f"Simulation failed: {e}"
                    )

                    errors = [
                        "Simulation failed due to an internal error."
                    ]

            if errors:
                for err in errors:
                    st.error(err)

            else:
                st.session_state.simulation_complete = True

                st.session_state.pre_current_stage = (
                    "identify_risk"
                )

                st.rerun()

    bc1, bc2 = st.columns(2)

    with bc1:
        if st.button(
            "\u2190 Back"
        ):
            st.session_state.pre_current_step = 2
            st.rerun()


# ----------------------------------------------------------
# STEP 4 -- (unused, kept for backward compat)
# ----------------------------------------------------------
elif current == 4:
    st.markdown(
        "## Analysis Complete"
    )

    st.success(
        "Simulation finished. Review the full CrowdSafe "
        "analysis on the results page."
    )

    st.markdown("---")

    bc1, bc2 = st.columns(2)

    with bc1:
        if st.button(
            "\u2190 Modify Configuration"
        ):
            st.session_state.pre_current_stage = (
                "simulate"
            )

            st.session_state.pre_current_step = 1

            st.rerun()

    with bc2:
        if st.button(
            "View Results",
            type="primary",
            use_container_width=True,
        ):
            st.session_state.pre_current_stage = (
                "identify_risk"
            )

            st.rerun()