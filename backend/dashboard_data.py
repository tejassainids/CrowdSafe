"""Read-only adapter from the canonical demo to dashboard-friendly data."""
from __future__ import annotations

from backend.demo import DEMO_DECISION_TIME_S, DEMO_SEED, run_canonical_demo, run_demo
from backend.prevention.engine import build_dangerous_snapshot
from backend.simulation.scenario import build_default_scenario

ACTION_LABELS = {
    "REDIRECT_GATE_B_TO_GATE_C": "Redirect Gate B → Gate C",
    "RESTRICT_GATE_A": "Restrict Gate A",
    "NO_ACTION": "No Action",
    "OPEN_ALTERNATE_EXIT": "Open Alternate Exit",
}


def action_label(action: str) -> str:
    return ACTION_LABELS[action]


def _decision_snapshot(initial_attendance: int = 0):
    """Return the selected simulation state shown during the dashboard's Detect stage."""
    _, snapshot = build_dangerous_snapshot(
        build_default_scenario(), decision_time_s=DEMO_DECISION_TIME_S, seed=DEMO_SEED,
        initial_attendance=initial_attendance,
    )
    venue = snapshot.venue
    positions = snapshot.population.positions[snapshot.population.active]
    return snapshot, {
        "bounds": venue.bounds,
        "gates": [{"id": gate.id, "position": gate.position} for gate in venue.gates.values()],
        "zones": [
            {"id": zone.id, "bounds": zone.bounds, "is_bottleneck": zone.is_bottleneck}
            for zone in venue.zones.values()
        ],
        "active_positions": positions.tolist(),
    }


def build_detection_data(initial_attendance: int = 0) -> dict:
    """Return the deterministic decision state without exposing intervention results."""
    snapshot, venue = _decision_snapshot(initial_attendance)
    density = snapshot.venue.zones["bottleneck"].contains(
        snapshot.population.positions[snapshot.population.active]
    ).sum() / snapshot.venue.zones["bottleneck"].area_m2
    return {
        "decision_timestamp_s": snapshot.timestamp,
        "current_bottleneck_density": float(density),
        "current_risk_state": "HIGH" if density >= 2.5 else "LOW",
        "forecast_horizon_s": 40.0,
        "initial_attendance": initial_attendance,
        "venue": venue,
    }


def build_canonical_detection_data() -> dict:
    """Return the fixed zero-attendance canonical decision state."""
    return build_detection_data()


def build_dashboard_data(initial_attendance: int = 0) -> dict:
    """Return display data for a deterministic attendance-configured demo."""
    demo = run_canonical_demo() if initial_attendance == 0 else run_demo(initial_attendance)
    _, venue = _decision_snapshot(initial_attendance)
    comparisons = [
        {
            "action": item["action"],
            "label": action_label(item["action"]),
            "recommended": item["action"] == demo["recommended_intervention"],
            **{key: value for key, value in item.items() if key != "action"},
        }
        for item in demo["interventions"]
    ]
    return {
        "demo": demo,
        "venue": venue,
        "comparisons": comparisons,
        "unavailable_note": None,
    }


def build_canonical_dashboard_data() -> dict:
    """Return deterministic completed-analysis display data for the canonical demo."""
    return build_dashboard_data()
