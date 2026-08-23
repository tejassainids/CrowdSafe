"""MVP Streamlit dashboard for the verified canonical CrowdSafe demonstration."""
from __future__ import annotations

import html

import streamlit as st

from backend.dashboard_data import (
    build_dashboard_data,
    build_detection_data,
    build_canonical_dashboard_data,
    build_canonical_detection_data,
)

st.set_page_config(page_title="CrowdSafe Demo", page_icon="🛟", layout="wide")


@st.cache_data(show_spinner="Preparing deterministic scenario…")
def load_dashboard_data(initial_attendance: int) -> dict:
    return build_canonical_dashboard_data() if initial_attendance == 0 else build_dashboard_data(initial_attendance)


@st.cache_data(show_spinner="Loading deterministic decision state…")
def load_detection_data(initial_attendance: int) -> dict:
    return (
        build_canonical_detection_data()
        if initial_attendance == 0
        else build_detection_data(initial_attendance)
    )


def venue_svg(venue: dict) -> str:
    xmin, ymin, xmax, ymax = venue["bounds"]
    width, height, pad = 760, 500, 35
    scale_x = (width - 2 * pad) / (xmax - xmin)
    scale_y = (height - 2 * pad) / (ymax - ymin)

    def point(position):
        x, y = position
        return pad + (x - xmin) * scale_x, height - pad - (y - ymin) * scale_y

    elements = [
        f'<rect x="{pad}" y="{pad}" width="{width - 2 * pad}" height="{height - 2 * pad}" fill="#101827" stroke="#334155" stroke-width="2" rx="8"/>'
    ]
    for zone in venue["zones"]:
        zx0, zy0, zx1, zy1 = zone["bounds"]
        x0, y0 = point((zx0, zy1))
        x1, y1 = point((zx1, zy0))
        fill = "#ef444444" if zone["is_bottleneck"] else "#60a5fa20"
        stroke = "#ef4444" if zone["is_bottleneck"] else "#60a5fa"
        elements.append(f'<rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
        elements.append(f'<text x="{x0 + 5}" y="{y0 + 16}" fill="{stroke}" font-size="13">{html.escape(zone["id"].replace("_", " ").title())}</text>')
    for x, y in venue["active_positions"]:
        px, py = point((x, y))
        elements.append(f'<circle cx="{px}" cy="{py}" r="2.5" fill="#fbbf24" opacity="0.82"/>')
    for gate in venue["gates"]:
        px, py = point(gate["position"])
        label = gate["id"].replace("_", " ").title()
        elements.append(f'<rect x="{px - 6}" y="{py - 6}" width="12" height="12" fill="#22c55e" rx="2"/>')
        elements.append(f'<text x="{px + 9}" y="{py + 4}" fill="#d1fae5" font-size="13">{label}</text>')
    return f'<svg width="100%" viewBox="0 0 {width} {height}" role="img" aria-label="CrowdSafe venue at decision point">{"".join(elements)}</svg>'


if "analysis_complete" not in st.session_state:
    st.session_state.analysis_complete = False
if "analysis_attendance" not in st.session_state:
    st.session_state.analysis_attendance = 0

st.title("CrowdSafe · Prevention Demo")
st.caption("A deterministic simulation forecast — not live data and not an AI/ML prediction.")
initial_attendance = int(st.number_input(
    "Initial attendance at t = 0",
    min_value=0,
    max_value=200,
    value=0,
    step=10,
    help=(
        "People already present at the beginning of the event. They are staged at "
        "active ingress gates and move normally; this does not change gate inflow rates."
    ),
))
if (
    st.session_state.analysis_complete
    and initial_attendance != st.session_state.analysis_attendance
):
    st.session_state.analysis_complete = False

detection = load_detection_data(initial_attendance)
steps = ["1. Detect", "2. Forecast", "3. Simulate options", "4. Compare", "5. Recommend"]
completed = 5 if st.session_state.analysis_complete else 1
step_cols = st.columns(5)
for index, (column, step) in enumerate(zip(step_cols, steps), start=1):
    with column:
        if index <= completed:
            st.success(step)
        else:
            st.caption(step)

left, right = st.columns([1.35, 1])
with left:
    st.markdown("#### Venue at the decision point")
    st.components.v1.html(venue_svg(detection["venue"]), height=520, scrolling=False)
    st.caption("Yellow dots are simulated people at t = 100 s. Red outline: bottleneck monitoring zone.")
with right:
    st.markdown("#### Detect: current crowd state")
    st.error("HIGH RISK")
    st.metric("Current bottleneck density", f'{detection["current_bottleneck_density"]:.4f} persons/m²')
    st.metric("Forecast horizon", f'{detection["forecast_horizon_s"]:.0f} seconds')
    st.write(f'Decision timestamp: **t = {detection["decision_timestamp_s"]:.0f} s**')
    st.write(f'Initial attendance: **{detection["initial_attendance"]} people at t = 0**')
    st.info("Each option begins from this exact same simulated crowd state.")
    if not st.session_state.analysis_complete:
        if st.button("Run Prevention Analysis", type="primary", use_container_width=True):
            st.session_state.analysis_attendance = initial_attendance
            st.session_state.analysis_complete = True
            st.rerun()
        st.caption("Uses a deterministic simulation state and the verified Prevention Engine.")
    else:
        if st.button("Reset demo", use_container_width=True):
            st.session_state.analysis_complete = False
            st.rerun()

if not st.session_state.analysis_complete:
    st.info("Analysis is ready. Run it to forecast the existing scenario and compare the verified interventions.")
    st.stop()

with st.spinner("Running the verified deterministic Prevention Engine…"):
    data = load_dashboard_data(st.session_state.analysis_attendance)
demo = data["demo"]

st.markdown("#### Forecast → Simulate options → Compare")
rows = [
    {
        "Intervention": item["label"] + ("  ★ Recommended" if item["recommended"] else ""),
        "Future peak density": round(item["post_decision_peak_density"], 4),
        "Density exposure": round(item["density_exposure"], 4),
        "Final bottleneck occupancy": item["final_bottleneck_occupancy"],
        "Exits": item["exits_during_horizon"],
        "Critical reached": "Yes" if item["critical_density_reached"] else "No",
    }
    for item in data["comparisons"]
]
st.dataframe(rows, use_container_width=True, hide_index=True)

winner = next(item for item in data["comparisons"] if item["recommended"])
st.success(f'RECOMMEND: {winner["label"]}. It has the lowest future peak density, sustained density exposure, and remaining bottleneck occupancy.')
st.metric("Improvement vs No Action", f'{demo["comparison_vs_no_action"]["density_exposure_improvement_pct"]:.2f}% lower density exposure')
if data["unavailable_note"]:
    st.caption(data["unavailable_note"])
