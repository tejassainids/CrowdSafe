"""CrowdSafe dashboard — Existing Demo + Pre-Event Simulation wizard."""
from __future__ import annotations

import html

import streamlit as st

from backend.dashboard_data import (
    build_canonical_dashboard_data,
    build_canonical_detection_data,
)

st.set_page_config(page_title="CrowdSafe", page_icon="\U0001f6df", layout="wide")


# ---------------------------------------------------------------------------
# Existing Demo helpers (unchanged)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner="Preparing verified canonical scenario\u2026")
def load_dashboard_data() -> dict:
    return build_canonical_dashboard_data()


@st.cache_data(show_spinner="Loading verified decision state\u2026")
def load_detection_data() -> dict:
    return build_canonical_detection_data()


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


def _parse_waypoints(text: str) -> list[tuple[float, float]]:
    result = []
    for token in text.strip().split():
        parts = token.split(",")
        if len(parts) == 2:
            try:
                result.append((float(parts[0]), float(parts[1])))
            except ValueError:
                pass
    return result


# ---------------------------------------------------------------------------
# Sidebar mode selector
# ---------------------------------------------------------------------------
mode = st.sidebar.radio("Mode", ["Existing Demo", "Pre-Event Simulation"], index=0)
st.sidebar.caption("Switch between the verified prevention demo and pre-event configuration.")


# ===========================================================================
# EXISTING DEMO  (unchanged)
# ===========================================================================
if mode == "Existing Demo":
    if "analysis_complete" not in st.session_state:
        st.session_state.analysis_complete = False

    detection = load_detection_data()
    st.title("CrowdSafe \u00b7 Prevention Demo")
    st.caption("A deterministic simulation forecast \u2014 not live data and not an AI/ML prediction.")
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
        st.metric("Current bottleneck density", f'{detection["current_bottleneck_density"]:.4f} persons/m\u00b2')
        st.metric("Forecast horizon", f'{detection["forecast_horizon_s"]:.0f} seconds')
        st.write(f'Decision timestamp: **t = {detection["decision_timestamp_s"]:.0f} s**')
        st.info("Each option begins from this exact same simulated crowd state.")
        if not st.session_state.analysis_complete:
            if st.button("Run Prevention Analysis", type="primary", use_container_width=True):
                st.session_state.analysis_complete = True
                st.rerun()
            st.caption("Uses the fixed canonical simulation state and deterministic Prevention Engine.")
        else:
            if st.button("Reset demo", use_container_width=True):
                st.session_state.analysis_complete = False
                st.rerun()

    if not st.session_state.analysis_complete:
        st.info("Analysis is ready. Run it to forecast the existing scenario and compare the verified interventions.")
        st.stop()

    with st.spinner("Running the verified deterministic Prevention Engine\u2026"):
        data = load_dashboard_data()
    demo = data["demo"]

    st.markdown("#### Forecast \u2192 Simulate options \u2192 Compare")
    rows = [
        {
            "Intervention": item["label"] + ("  \u2605 Recommended" if item["recommended"] else ""),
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
    st.caption(data["unavailable_note"])


# ===========================================================================
# PRE-EVENT SIMULATION  (refactored wizard)
# ===========================================================================
else:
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
        "pre_current_step": 1,
        "pre_entry_gates": [{"name": "Entry A", "capacity": 3.0}],
        "pre_exit_gates": [{"name": "Exit 1", "capacity": 4.0}],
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
    }
    for k, v in _defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # ------------------------------------------------------------------
    # Helper: build PreEventConfig from session state
    # ------------------------------------------------------------------
    def _build_config():
        entry_gates = [
            GateConfig(name=g["name"], capacity=g["capacity"], gate_type="entry")
            for g in st.session_state.pre_entry_gates
        ]
        exit_gates = [
            GateConfig(name=g["name"], capacity=g["capacity"], gate_type="exit")
            for g in st.session_state.pre_exit_gates
        ]
        venue_layout = VenueLayout(
            zones=[ZoneElement(name=z["name"], bounds=(z["x0"], z["y0"], z["x1"], z["y1"]),
                               zone_type=z["zone_type"])
                   for z in st.session_state.pre_zones],
            bottlenecks=[BottleneckElement(name=bn["name"], center=(bn["cx"], bn["cy"]),
                                            width=bn["width"], height=bn["height"],
                                            capacity=bn["capacity"],
                                            density_threshold=bn["density_threshold"])
                          for bn in st.session_state.pre_bottlenecks],
            routes=[RouteElement(name=rt["name"],
                                  waypoints=_parse_waypoints(rt["waypoints_text"]),
                                  route_type=rt["route_type"], width=rt["width"])
                    for rt in st.session_state.pre_routes],
            barricades=[BarricadeElement(name=bd["name"],
                                          bounds=(bd["x0"], bd["y0"], bd["x1"], bd["y1"]),
                                          behavior=bd["behavior"])
                         for bd in st.session_state.pre_barricades],
            emergency_corridors=[
                EmergencyCorridorElement(name=ec["name"],
                                         waypoints=_parse_waypoints(ec["waypoints_text"]),
                                         width=ec["width"], capacity=ec["capacity"])
                for ec in st.session_state.pre_emergency_corridors
            ],
            medical_centers=[
                MedicalCenterElement(name=mc["name"], center=(mc["cx"], mc["cy"]),
                                     radius=mc["radius"])
                for mc in st.session_state.pre_medical_centers
            ],
            restricted_areas=[
                RestrictedAreaElement(name=ra["name"],
                                      bounds=(ra["x0"], ra["y0"], ra["x1"], ra["y1"]),
                                      restriction_type=ra["restriction_type"])
                for ra in st.session_state.pre_restricted_areas
            ],
        )
        return PreEventConfig(
            expected_attendance=st.session_state.get("pre_attendance", 500),
            entry_gates=entry_gates,
            exit_gates=exit_gates,
            arrival_pattern=st.session_state.get("pre_arrival_pattern", ArrivalPattern.UNIFORM),
            event_duration_s=st.session_state.get("pre_duration_s", 3600.0),
            custom_schedule=st.session_state.get("pre_custom_schedule"),
            venue_layout=venue_layout,
        )

    # ------------------------------------------------------------------
    # Helper: run simulation + scenarios
    # ------------------------------------------------------------------
    def _run_simulation():
        config = _build_config()
        errors = validate_config(config)
        if errors:
            return errors
        venue = build_venue_from_config(config)
        history, population = run_simulation(venue, duration_s=config.event_duration_s)
        timestamps = [s.timestamp for s in history]
        bn_zones = [zid for zid, z in venue.zones.items() if z.is_bottleneck]
        bn_key = bn_zones[0] if bn_zones else "bottleneck"
        bottleneck_density = [s.zone_densities.get(bn_key, 0.0) for s in history]
        total_active = [sum(s.zone_counts.values()) for s in history]
        peak_density = max(bottleneck_density) if bottleneck_density else 0.0
        peak_time = timestamps[bottleneck_density.index(peak_density)] if bottleneck_density else 0.0
        bn_zone_obj = venue.zones.get(bn_key)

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
            "still_active": int(population.active.sum()),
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
            scenario_results = []
            for sc in st.session_state.pre_scenarios:
                sc_type = ScenarioType(sc["scenario_type"])
                scenario = Scenario(
                    id=sc["id"], name=sc["name"],
                    description=sc.get("description", ""),
                    scenario_type=sc_type,
                    parameters=sc["parameters"],
                )
                result_s = run_scenario_simulation(
                    config, scenario,
                    duration_s=config.event_duration_s, seed=0,
                )
                scenario_results.append(result_s)
            st.session_state.pre_scenario_results = scenario_results

        risk_analysis = compute_risk_analysis(history, population)
        scenario_risk_analyses = []
        if scenario_results:
            for sr in scenario_results:
                ra = compute_risk_analysis(sr.history, sr.population)
                scenario_risk_analyses.append({"scenario": sr, "risk": ra})
        st.session_state.pre_risk_analysis = risk_analysis
        st.session_state.pre_scenario_risk_analyses = scenario_risk_analyses

        # Generate redesign recommendations from risk analysis
        redesign_actions = generate_redesign_recommendations(
            config, history, population, risk_analysis,
        )
        st.session_state.pre_redesign_actions = redesign_actions
        st.session_state.pre_redesign_result = None
        st.session_state.pre_redesign_comparison = None
        return []

    # ------------------------------------------------------------------
    # Progress indicator
    # ------------------------------------------------------------------
    STEP_LABELS = ["Event", "Venue", "Scenarios", "Analysis"]
    current = st.session_state.pre_current_step

    prog_cols = st.columns([1] * 7)
    for idx in range(4):
        col_idx = idx * 2
        with prog_cols[col_idx]:
            if idx + 1 < current:
                st.markdown(f"<span style='color:#22c55e;font-weight:600;'>&#9711; {STEP_LABELS[idx]}</span>", unsafe_allow_html=True)
            elif idx + 1 == current:
                st.markdown(f"<span style='color:#60a5fa;font-weight:700;'>&#9679; {STEP_LABELS[idx]}</span>", unsafe_allow_html=True)
            else:
                st.markdown(f"<span style='color:#64748b;'>&#9711; {STEP_LABELS[idx]}</span>", unsafe_allow_html=True)
        if idx < 3:
            with prog_cols[col_idx + 1]:
                st.markdown("<span style='color:#475569;'>\u2192</span>", unsafe_allow_html=True)

    st.markdown("---")

    # ==================================================================
    # LEFT + RIGHT COLUMNS
    # ==================================================================
    left_col, right_col = st.columns([2, 3])

    # ==================================================================
    # RIGHT COLUMN — persistent CrowdSafe Analysis panel
    # ==================================================================
    with right_col:
        st.markdown("### CrowdSafe Analysis")

        # -- Event Overview --
        st.markdown("#### Event Overview")
        att = st.session_state.get("pre_attendance", 500)
        dur_min = st.session_state.get("pre_duration_min", 60)
        pat = st.session_state.get("pre_arrival_pattern", ArrivalPattern.UNIFORM)
        pat_label = {ArrivalPattern.UNIFORM: "Uniform", ArrivalPattern.EARLY_PEAK: "Early Peak",
                     ArrivalPattern.LATE_PEAK: "Late Peak", ArrivalPattern.CUSTOM: "Custom"}.get(pat, "Uniform")
        r1c1, r1c2, r1c3 = st.columns(3)
        r1c1.metric("Attendance", f"{att:,}")
        r1c2.metric("Duration", f"{dur_min} min")
        r1c3.metric("Arrival", pat_label)

        entry_names = [g["name"] for g in st.session_state.pre_entry_gates]
        exit_names = [g["name"] for g in st.session_state.pre_exit_gates]
        r2c1, r2c2 = st.columns(2)
        r2c1.write(f"**Entry gates:** {', '.join(entry_names) if entry_names else 'None'}")
        r2c2.write(f"**Exit gates:** {', '.join(exit_names) if exit_names else 'None'}")

        # -- Venue Summary --
        total_elements = (len(st.session_state.pre_zones) + len(st.session_state.pre_bottlenecks)
                          + len(st.session_state.pre_routes) + len(st.session_state.pre_barricades)
                          + len(st.session_state.pre_emergency_corridors) + len(st.session_state.pre_medical_centers)
                          + len(st.session_state.pre_restricted_areas))
        st.markdown("#### Venue Summary")
        if total_elements > 0:
            parts = []
            labels = [("Zones", st.session_state.pre_zones), ("Bottlenecks", st.session_state.pre_bottlenecks),
                      ("Routes", st.session_state.pre_routes), ("Barricades", st.session_state.pre_barricades),
                      ("Corridors", st.session_state.pre_emergency_corridors), ("Medical", st.session_state.pre_medical_centers),
                      ("Restricted", st.session_state.pre_restricted_areas)]
            for lbl, lst in labels:
                if lst:
                    parts.append(f"{lbl}: {len(lst)}")
            st.write(" \u2022 ".join(parts))
        else:
            st.caption("No venue layout elements configured yet. Default layout will be used.")

        # -- Venue Map --
        st.markdown("#### Venue Map")
        try:
            preview_config = _build_config()
            svg = venue_layout_svg(preview_config)
            st.components.v1.html(svg, height=460, scrolling=False)
        except Exception as e:
            st.warning(f"Venue preview unavailable: {e}")

        st.markdown("---")

        # -- Simulation Results (if available) --
        result = st.session_state.pre_sim_result
        ra = st.session_state.get("pre_risk_analysis")
        if result is not None:
            st.markdown("#### Simulation Result")
            bn_key = result["bn_key"]
            bn_zone = result["bn_zone"]

            rc1, rc2, rc3 = st.columns(3)
            rc1.metric("Peak Density", f'{result["peak_density"]:.3f} p/m\u00b2')
            rc2.metric("Peak Time", f'{result["peak_time"]:.0f} s')
            rc3.metric("Spawned", result["spawned"])

            rc4, rc5, rc6 = st.columns(3)
            rc4.metric("Exited", result["exited"])
            rc5.metric("Still Inside", result["still_active"])
            cap_str = "N/A"
            if bn_zone:
                for bnc in result["config"].venue_layout.bottlenecks:
                    if f"bn_{bnc.name}" == bn_key:
                        cap_str = f"{bnc.capacity:.1f} p/s"
                        break
            rc6.metric("Bottleneck Cap.", cap_str)

            # Structured risk badge from RiskAnalysis
            if ra is not None:
                level = ra.risk_level.upper()
                colors = {"LOW": "green", "MODERATE": "orange", "HIGH": "red", "CRITICAL": "red"}
                color = colors.get(level, "gray")
                st.markdown(f":{color}[**{level} RISK**] — {ra.explanation}")

                # Key Risk Factors
                if ra.supporting_factors:
                    st.markdown("##### Key Risk Factors")
                    for f in ra.supporting_factors:
                        st.write(f"\u2022 {f}")

                # Bottleneck analysis
                if ra.bottleneck_results:
                    st.markdown("##### Bottleneck Analysis")
                    bn_data = [{"Bottleneck": b.zone_id, "Peak Density": f"{b.peak_density:.3f} p/m\u00b2",
                                "Threshold": f"{b.threshold:.1f} p/m\u00b2", "Status": b.status}
                               for b in ra.bottleneck_results]
                    st.dataframe(bn_data, use_container_width=True, hide_index=True)
            else:
                # Fallback if risk analysis not yet computed
                peak = result["peak_density"]
                if peak >= 0.07:
                    st.error("\U0001f534 **CRITICAL RISK** \u2014 Crowd density is dangerously high.")
                elif peak >= 0.05:
                    st.warning("\U0001f7e0 **HIGH RISK** \u2014 Crowd density is approaching unsafe levels.")
                elif peak >= 0.03:
                    st.info("\U0001f7e1 **MODERATE RISK** \u2014 Monitor crowd flow closely.")
                else:
                    st.success("\U0001f7e2 **LOW RISK** \u2014 Crowd density is within safe limits.")

            # Density chart
            st.markdown("##### Crowd Density Over Time")
            df = pd.DataFrame({
                "Time (s)": result["timestamps"],
                "Bottleneck Density (p/m\u00b2)": result["bottleneck_density"],
            })
            st.line_chart(df.set_index("Time (s)"))

            # People count chart
            st.markdown("##### People in Venue Over Time")
            df2 = pd.DataFrame({
                "Time (s)": result["timestamps"],
                "People": result["total_active"],
            })
            st.line_chart(df2.set_index("Time (s)"))

            # Scenario comparison
            scenario_results = st.session_state.pre_scenario_results
            scenario_risk_analyses = st.session_state.get("pre_scenario_risk_analyses", [])
            if scenario_results:
                st.markdown("##### What-If Comparison")
                baseline_risk_label = ra.risk_level.upper() if ra else "N/A"
                comp_rows = [{"Scenario": "**Baseline**", "Peak Density": f'{result["peak_density"]:.3f} p/m\u00b2',
                              "Spawned": result["spawned"], "Exited": result["exited"],
                              "Active": result["still_active"], "Risk": baseline_risk_label}]
                for sra in scenario_risk_analyses:
                    sr = sra["scenario"]
                    comp_rows.append({"Scenario": sr.name, "Peak Density": f'{sr.peak_density:.3f} p/m\u00b2',
                                      "Spawned": sr.spawned_count, "Exited": sr.exited_count,
                                      "Active": sr.final_active, "Risk": sra["risk"].risk_level.upper()})
                st.dataframe(comp_rows, use_container_width=True, hide_index=True)

                # Find best option
                all_risks = [("Baseline", result["peak_density"])] + [(sr.name, sr.peak_density) for sr in scenario_results]
                best = min(all_risks, key=lambda x: x[1])
                if best[0] != "Baseline":
                    st.success(f"**Best option:** {best[0]} has the lowest peak density at {best[1]:.3f} p/m\u00b2.")
                else:
                    st.info("The baseline configuration performs best among all tested scenarios.")

                # Scenario chart selector
                sc_names = [sr.name for sr in scenario_results]
                sel = st.selectbox("View scenario chart", ["Baseline"] + sc_names, key="sc_chart_sel")
                if sel == "Baseline":
                    cdf = pd.DataFrame({"Time (s)": result["timestamps"], "Density": result["bottleneck_density"]})
                else:
                    sel_sr = next(sr for sr in scenario_results if sr.name == sel)
                    ts = [s.timestamp for s in sel_sr.history]
                    bd = [s.zone_densities.get(result["bn_key"], 0.0) for s in sel_sr.history]
                    cdf = pd.DataFrame({"Time (s)": ts, "Density": bd})
                st.line_chart(cdf.set_index("Time (s)"))

            # Redesign recommendations — structured actions from risk analysis
            redesign_actions = st.session_state.get("pre_redesign_actions", [])
            if redesign_actions:
                st.markdown("##### Recommended Changes")
                for action in redesign_actions:
                    with st.container(border=True):
                        st.markdown(f"**{action.short_label()}**")
                        st.caption(f"**Why:** {action.reason}")
                        st.caption(f"**Expected effect:** {action.expected_effect}")
                        if st.button(
                            "Apply",
                            key=f"apply_{action.action_id}",
                        ):
                            # Store selected action and run redesigned simulation
                            with st.spinner("Running redesigned simulation..."):
                                red_hist, red_pop = run_redesigned_simulation(
                                    result["config"], [action], seed=0,
                                )
                                red_risk = compute_risk_analysis(red_hist, red_pop)
                                comparison = build_comparison(ra, red_risk, [action])
                                st.session_state.pre_redesign_result = {
                                    "history": red_hist,
                                    "population": red_pop,
                                    "risk": red_risk,
                                }
                                st.session_state.pre_redesign_comparison = comparison
                            st.rerun()
            elif ra and ra.risk_level in ("HIGH", "CRITICAL"):
                st.info("Risk is elevated but no specific redesign actions could be generated for this configuration.")

            # Redesign before/after comparison
            comp = st.session_state.get("pre_redesign_comparison")
            red_risk_data = st.session_state.get("pre_redesign_result")
            if comp is not None and red_risk_data is not None:
                st.markdown("---")
                st.markdown("##### Redesign Result")
                col_b, col_a = st.columns(2)
                with col_b:
                    st.markdown("**Original Event**")
                    risk_color_b = {"LOW": "green", "MODERATE": "orange", "HIGH": "red", "CRITICAL": "red"}.get(comp.baseline_risk_level, "gray")
                    st.metric("Peak Density", f"{comp.baseline_peak_density:.3f} p/m\u00b2")
                    st.markdown(f":{risk_color_b}[**{comp.baseline_risk_level}**]")
                with col_a:
                    st.markdown("**Redesigned Event**")
                    risk_color_a = {"LOW": "green", "MODERATE": "orange", "HIGH": "red", "CRITICAL": "red"}.get(comp.redesigned_risk_level, "gray")
                    st.metric("Peak Density", f"{comp.redesigned_peak_density:.3f} p/m\u00b2",
                              delta=f"{comp.density_reduction_pct:.1f}% reduction" if comp.density_reduction_pct > 0 else None,
                              delta_color="normal")
                    st.markdown(f":{risk_color_a}[**{comp.redesigned_risk_level}**]")

                if comp.risk_improved:
                    st.success(f"Risk reduced from {comp.baseline_risk_level} to {comp.redesigned_risk_level}.")
                elif comp.density_reduction_pct > 0:
                    st.info(f"Peak density reduced by {comp.density_reduction_pct:.1f}%.")
                else:
                    st.warning("No improvement detected. The redesign may not affect this bottleneck.")

                if comp.actions_applied:
                    st.caption("Actions applied: " + ", ".join(comp.actions_applied))

            # Final summary
            st.markdown("---")
            st.markdown("##### Final Summary")
            st.write("**SIMULATE** \u2192 **IDENTIFY RISK** \u2192 **RECOMMEND REDESIGN** \u2192 **APPLY** \u2192 **SIMULATE AGAIN** \u2192 **COMPARE**")
            if comp and comp.risk_improved:
                st.success(
                    f"Recommended action: Apply **{comp.actions_applied[0]}** "
                    f"to reduce peak density from {comp.baseline_peak_density:.3f} to "
                    f"{comp.redesigned_peak_density:.3f} p/m\u00b2."
                )
            elif ra and ra.risk_level in ("high", "critical"):
                if redesign_actions:
                    st.warning("Apply a recommended redesign to reduce risk.")
                else:
                    st.warning("Risk is elevated. Adjust your event configuration.")
            else:
                st.success("Risk levels are acceptable. No immediate action required.")

        elif st.session_state.pre_current_step < 4:
            st.info("Complete the configuration steps on the left to see CrowdSafe analysis here.")
            st.caption("The analysis will update live as you configure your event.")

        # What-if preview (before running)
        if result is None and st.session_state.pre_scenarios and st.session_state.pre_current_step == 3:
            st.markdown("#### What-If Scenarios")
            for i, sc in enumerate(st.session_state.pre_scenarios):
                type_labels = {"additional_crowd": "Extra Crowd", "exit_unavailable": "Exit Blocked", "crowd_movement": "Crowd Movement"}
                st.write(f"**{sc['name']}** \u2014 {type_labels.get(sc['scenario_type'], sc['scenario_type'])}")
            st.caption("Run the simulation to compare these scenarios.")

    # ==================================================================
    # LEFT COLUMN — step-by-step configuration
    # ==================================================================
    with left_col:
        # ----------------------------------------------------------
        # STEP 1 — Event Configuration
        # ----------------------------------------------------------
        if current == 1:
            st.markdown("## Step 1: Event Configuration")
            st.caption("Tell CrowdSafe about your event.")

            st.session_state["pre_attendance"] = st.number_input(
                "Expected Attendance",
                min_value=1,
                value=st.session_state.get("pre_attendance", 500),
                step=50,
                help="How many people are expected to attend the event?",
            )
            dur_min = st.number_input(
                "Event Duration (minutes)",
                min_value=1,
                value=st.session_state.get("pre_duration_min", 60),
                step=5,
                help="How long will the event operate?",
            )
            st.session_state["pre_duration_min"] = dur_min
            st.session_state["pre_duration_s"] = dur_min * 60.0

            pattern_options = {
                "Uniform \u2014 people arrive steadily": ArrivalPattern.UNIFORM,
                "Early Peak \u2014 most arrive near the beginning": ArrivalPattern.EARLY_PEAK,
                "Late Peak \u2014 most arrive near the end": ArrivalPattern.LATE_PEAK,
                "Custom \u2014 define your own pattern": ArrivalPattern.CUSTOM,
            }
            pat_label = st.selectbox(
                "Arrival Pattern",
                options=list(pattern_options.keys()),
                index=list(pattern_options.values()).index(st.session_state.get("pre_arrival_pattern", ArrivalPattern.UNIFORM))
                if st.session_state.get("pre_arrival_pattern", ArrivalPattern.UNIFORM) in pattern_options.values() else 0,
                help="When are most people expected to arrive?",
            )
            st.session_state["pre_arrival_pattern"] = pattern_options[pat_label]

            if st.session_state["pre_arrival_pattern"] == ArrivalPattern.CUSTOM:
                custom_text = st.text_area(
                    "Custom Schedule (one pair per line: time_sec,rate)",
                    value=st.session_state.get("pre_custom_text", "0,2.0\n60,4.0\n120,1.0"),
                )
                st.session_state["pre_custom_text"] = custom_text
                custom_schedule = []
                for line in custom_text.strip().splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split(",")
                    if len(parts) == 2:
                        try:
                            custom_schedule.append((float(parts[0].strip()), float(parts[1].strip())))
                        except ValueError:
                            pass
                st.session_state["pre_custom_schedule"] = custom_schedule if custom_schedule else None
            else:
                st.session_state["pre_custom_schedule"] = None

            st.markdown("---")
            st.markdown("##### Entry Gates")
            st.caption("Where will people enter the venue?")
            for i, gate in enumerate(st.session_state.pre_entry_gates):
                c1, c2, c3 = st.columns([3, 2, 1])
                with c1:
                    st.session_state.pre_entry_gates[i]["name"] = st.text_input(
                        f"Gate {i+1} name", value=gate["name"],
                        key=f"entry_name_{i}", label_visibility="collapsed",
                    )
                with c2:
                    st.session_state.pre_entry_gates[i]["capacity"] = st.number_input(
                        f"Gate {i+1} capacity (p/s)", min_value=0.1,
                        value=gate["capacity"], step=0.5, key=f"entry_cap_{i}",
                        label_visibility="collapsed",
                    )
                with c3:
                    if st.button("\u2715", key=f"entry_rm_{i}", help="Remove gate"):
                        st.session_state.pre_entry_gates.pop(i)
                        st.rerun()
            if st.button("+ Add Entry Gate"):
                n = len(st.session_state.pre_entry_gates)
                st.session_state.pre_entry_gates.append({"name": f"Entry {chr(65 + n)}", "capacity": 3.0})
                st.rerun()

            st.markdown("##### Exit Gates")
            st.caption("Where will people leave the venue?")
            for i, gate in enumerate(st.session_state.pre_exit_gates):
                c1, c2, c3 = st.columns([3, 2, 1])
                with c1:
                    st.session_state.pre_exit_gates[i]["name"] = st.text_input(
                        f"Exit {i+1} name", value=gate["name"],
                        key=f"exit_name_{i}", label_visibility="collapsed",
                    )
                with c2:
                    st.session_state.pre_exit_gates[i]["capacity"] = st.number_input(
                        f"Exit {i+1} capacity (p/s)", min_value=0.1,
                        value=gate["capacity"], step=0.5, key=f"exit_cap_{i}",
                        label_visibility="collapsed",
                    )
                with c3:
                    if st.button("\u2715", key=f"exit_rm_{i}", help="Remove gate"):
                        st.session_state.pre_exit_gates.pop(i)
                        st.rerun()
            if st.button("+ Add Exit Gate"):
                n = len(st.session_state.pre_exit_gates)
                st.session_state.pre_exit_gates.append({"name": f"Exit {n + 1}", "capacity": 4.0})
                st.rerun()

            st.markdown("---")
            if st.button("Done & Continue \u2192", type="primary", use_container_width=True):
                st.session_state.pre_current_step = 2
                st.rerun()

        # ----------------------------------------------------------
        # STEP 2 — Venue Layout
        # ----------------------------------------------------------
        elif current == 2:
            st.markdown("## Step 2: Venue Layout")
            st.caption("Describe the important areas of the venue so CrowdSafe can simulate how people may move through it.")

            def _render_element_list(key, label, fields, defaults_fn, advanced_fields=None):
                with st.expander(label, expanded=False):
                    for i, item in enumerate(st.session_state[key]):
                        c1, c2 = st.columns([4, 1])
                        with c1:
                            st.session_state[key][i]["name"] = st.text_input(
                                f"{label} {i+1} name", value=item["name"], key=f"{key}_name_{i}")
                            basic = [f for f in fields if f[0] not in ("x0", "y0", "x1", "y1", "cx", "cy")]
                            if basic:
                                cols = st.columns(min(len(basic), 3))
                                for ci, (fk, fl) in enumerate(basic):
                                    with cols[ci % len(cols)]:
                                        st.session_state[key][i][fk] = st.number_input(
                                            fl, value=item[fk], key=f"{key}_{fk}_{i}", step=1.0)
                            if advanced_fields:
                                with st.expander("Advanced positioning", expanded=False):
                                    adv_cols = st.columns(4)
                                    for ci, (fk, fl) in enumerate(advanced_fields):
                                        with adv_cols[ci % 4]:
                                            st.session_state[key][i][fk] = st.number_input(
                                                fl, value=item[fk], key=f"{key}_{fk}_{i}", step=1.0)
                        with c2:
                            if st.button("Remove", key=f"{key}_rm_{i}"):
                                st.session_state[key].pop(i)
                                st.rerun()
                    if st.button(f"+ Add {label[:-1] if label.endswith('s') else label}"):
                        st.session_state[key].append(defaults_fn(len(st.session_state[key])))
                        st.rerun()

            _render_element_list(
                "pre_zones", "Zones",
                [("name", "Name"), ("zone_type", "Type")],
                lambda n: {"name": f"Zone {n+1}", "x0": 5.0, "y0": 5.0, "x1": 15.0, "y1": 10.0, "zone_type": "general"},
                advanced_fields=[("x0", "x0"), ("y0", "y0"), ("x1", "x1"), ("y1", "y1")],
            )

            _render_element_list(
                "pre_bottlenecks", "Bottlenecks / Narrow Passages",
                [("name", "Name"), ("capacity", "Capacity (p/s)"), ("density_threshold", "Threshold (p/m\u00b2)")],
                lambda n: {"name": f"Passage {n+1}", "cx": 20.0, "cy": 15.0, "width": 4.0, "height": 4.0, "capacity": 3.0, "density_threshold": 4.0},
                advanced_fields=[("cx", "Center X"), ("cy", "Center Y"), ("width", "Width (m)"), ("height", "Height (m)")],
            )

            _render_element_list(
                "pre_routes", "Pedestrian Routes",
                [("name", "Name"), ("waypoints_text", "Waypoints"), ("route_type", "Type"), ("width", "Width (m)")],
                lambda n: {"name": f"Route {n+1}", "waypoints_text": "5,25 20,15 35,5", "route_type": "primary", "width": 3.0},
            )

            _render_element_list(
                "pre_barricades", "Barricades",
                [("name", "Name"), ("behavior", "Behavior")],
                lambda n: {"name": f"Wall {n+1}", "x0": 10.0, "y0": 10.0, "x1": 12.0, "y1": 12.0, "behavior": "block"},
                advanced_fields=[("x0", "x0"), ("y0", "y0"), ("x1", "x1"), ("y1", "y1")],
            )

            _render_element_list(
                "pre_emergency_corridors", "Emergency Corridors",
                [("name", "Name"), ("waypoints_text", "Waypoints"), ("width", "Width (m)"), ("capacity", "Capacity (p/s)")],
                lambda n: {"name": f"Exit Route {n+1}", "waypoints_text": "20,15 20,3", "width": 3.0, "capacity": 5.0},
            )

            _render_element_list(
                "pre_medical_centers", "Medical Centers",
                [("name", "Name"), ("radius", "Radius (m)")],
                lambda n: {"name": f"First Aid {n+1}", "cx": 5.0, "cy": 5.0, "radius": 3.0},
                advanced_fields=[("cx", "Center X"), ("cy", "Center Y")],
            )

            _render_element_list(
                "pre_restricted_areas", "Restricted Areas",
                [("name", "Name"), ("restriction_type", "Restriction")],
                lambda n: {"name": f"No-Go {n+1}", "x0": 0.0, "y0": 0.1, "x1": 5.0, "y1": 5.0, "restriction_type": "no_entry"},
                advanced_fields=[("x0", "x0"), ("y0", "y0"), ("x1", "x1"), ("y1", "y1")],
            )

            st.markdown("---")
            bc1, bc2 = st.columns(2)
            with bc1:
                if st.button("\u2190 Back"):
                    st.session_state.pre_current_step = 1
                    st.rerun()
            with bc2:
                if st.button("Done & Continue \u2192", type="primary", use_container_width=True):
                    st.session_state.pre_current_step = 3
                    st.rerun()

        # ----------------------------------------------------------
        # STEP 3 — What-If Scenarios
        # ----------------------------------------------------------
        elif current == 3:
            st.markdown("## Step 3: What-If Scenarios")
            st.caption("Test situations that could happen during the event before it actually begins.")

            type_labels = {
                "additional_crowd": "Extra Crowd at a Gate",
                "exit_unavailable": "Exit Becomes Unavailable",
                "crowd_movement": "Sudden Crowd Movement",
            }
            type_descs = {
                "additional_crowd": "What happens if many more people enter through one gate?",
                "exit_unavailable": "What happens if one exit cannot be used?",
                "crowd_movement": "What happens if a large group suddenly moves toward one area?",
            }

            for i, sc in enumerate(st.session_state.pre_scenarios):
                with st.expander(f"Scenario {i+1}: {sc['name']}", expanded=False):
                    entry_names = [g["name"] for g in st.session_state.pre_entry_gates]
                    exit_names = [g["name"] for g in st.session_state.pre_exit_gates]
                    params = sc.get("parameters", {})

                    st.session_state.pre_scenarios[i]["name"] = st.text_input(
                        "Name", value=sc["name"], key=f"sc_name_{i}")

                    chosen_label = type_labels.get(sc["scenario_type"], "Extra Crowd at a Gate")
                    new_label = st.selectbox("Type", list(type_labels.values()),
                                             index=list(type_labels.values()).index(chosen_label),
                                             key=f"sc_type_{i}")
                    rev = {v: k for k, v in type_labels.items()}
                    st.session_state.pre_scenarios[i]["scenario_type"] = rev[new_label]
                    sc_t = st.session_state.pre_scenarios[i]["scenario_type"]
                    st.caption(type_descs.get(sc_t, ""))

                    if sc_t == "additional_crowd":
                        st.session_state.pre_scenarios[i]["parameters"]["gate_id"] = st.selectbox(
                            "Entry Gate", entry_names,
                            index=entry_names.index(params.get("gate_id", entry_names[0])) if params.get("gate_id", entry_names[0]) in entry_names else 0,
                            key=f"sc_gate_{i}")
                        extra = st.number_input("Additional People", min_value=1,
                                                value=int(params.get("extra_count", 100)),
                                                step=50, key=f"sc_extra_{i}")
                        st.session_state.pre_scenarios[i]["parameters"]["extra_count"] = extra
                        if extra > 10000:
                            st.warning("Very large simulation \u2014 execution may be slow.")
                        elif extra > 2000:
                            st.info("Large simulation \u2014 may take longer than usual.")

                    elif sc_t == "exit_unavailable":
                        st.session_state.pre_scenarios[i]["parameters"]["gate_id"] = st.selectbox(
                            "Exit Gate to Block", exit_names,
                            index=exit_names.index(params.get("gate_id", exit_names[0])) if params.get("gate_id", exit_names[0]) in exit_names else 0,
                            key=f"sc_exit_{i}")

                    elif sc_t == "crowd_movement":
                        st.session_state.pre_scenarios[i]["parameters"]["source_gate_id"] = st.selectbox(
                            "Source Entry Gate", entry_names,
                            index=entry_names.index(params.get("source_gate_id", entry_names[0])) if params.get("source_gate_id", entry_names[0]) in entry_names else 0,
                            key=f"sc_src_{i}")
                        st.session_state.pre_scenarios[i]["parameters"]["target_zone_id"] = st.text_input(
                            "Target Zone ID", value=params.get("target_zone_id", "bottleneck"),
                            key=f"sc_tgt_{i}")
                        col_t1, col_t2 = st.columns(2)
                        with col_t1:
                            st.session_state.pre_scenarios[i]["parameters"]["redirect_start"] = st.number_input(
                                "Redirect Start (s)", min_value=0.0,
                                value=float(params.get("redirect_start", 60.0)), step=10.0,
                                key=f"sc_rstart_{i}")
                        with col_t2:
                            st.session_state.pre_scenarios[i]["parameters"]["redirect_end"] = st.number_input(
                                "Redirect End (s)", min_value=0.0,
                                value=float(params.get("redirect_end", 180.0)), step=10.0,
                                key=f"sc_rend_{i}")
                        extra_mov = st.number_input("Additional People", min_value=1,
                                                     value=int(params.get("extra_count", 100)),
                                                     step=50, key=f"sc_mov_extra_{i}")
                        st.session_state.pre_scenarios[i]["parameters"]["extra_count"] = extra_mov
                        if extra_mov > 10000:
                            st.warning("Very large simulation \u2014 execution may be slow.")
                        elif extra_mov > 2000:
                            st.info("Large simulation \u2014 may take longer than usual.")

                    if st.button("Remove Scenario", key=f"sc_rm_{i}"):
                        st.session_state.pre_scenarios.pop(i)
                        st.rerun()

            if st.button("+ Add What-If Scenario"):
                n = len(st.session_state.pre_scenarios)
                st.session_state.pre_scenarios.append({
                    "id": f"scenario_{n+1}",
                    "name": f"Scenario {n+1}",
                    "description": "",
                    "scenario_type": "additional_crowd",
                    "parameters": {
                        "gate_id": st.session_state.pre_entry_gates[0]["name"] if st.session_state.pre_entry_gates else "Entry A",
                        "extra_count": 100,
                    },
                })
                st.rerun()

            if not st.session_state.pre_scenarios:
                st.caption("No scenarios configured. Add one to compare alternative outcomes.")

            st.markdown("---")
            bc1, bc2 = st.columns(2)
            with bc1:
                if st.button("\u2190 Back"):
                    st.session_state.pre_current_step = 2
                    st.rerun()
            with bc2:
                if st.button("Run Simulation \u2192", type="primary", use_container_width=True):
                    with st.spinner("Running simulation\u2026"):
                        errors = _run_simulation()
                    if errors:
                        for err in errors:
                            st.error(err)
                    else:
                        st.session_state.pre_current_step = 4
                        st.rerun()

        # ----------------------------------------------------------
        # STEP 4 — Analysis Complete
        # ----------------------------------------------------------
        elif current == 4:
            st.markdown("## Analysis Complete")
            st.success("Simulation finished. Review the full CrowdSafe analysis on the right.")
            st.markdown("---")
            bc1, bc2 = st.columns(2)
            with bc1:
                if st.button("\u2190 Modify Configuration"):
                    st.session_state.pre_current_step = 1
                    st.rerun()
            with bc2:
                if st.button("Run Again", type="primary", use_container_width=True):
                    with st.spinner("Running simulation\u2026"):
                        errors = _run_simulation()
                    if errors:
                        for err in errors:
                            st.error(err)
                    st.rerun()
