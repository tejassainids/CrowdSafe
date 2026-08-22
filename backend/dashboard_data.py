"""Read-only adapter from the canonical demo to dashboard-friendly data."""
from __future__ import annotations

from backend.demo import DEMO_DECISION_TIME_S, DEMO_SEED, run_canonical_demo
from backend.prevention.engine import build_dangerous_snapshot
from backend.simulation.scenario import build_default_scenario

ACTION_LABELS = {
    "REDIRECT_GATE_B_TO_GATE_C": "Redirect Gate B → Gate C",
    "RESTRICT_GATE_A": "Restrict Gate A",
    "NO_ACTION": "No Action",
}

UNAVAILABLE_NOTE = (
    "Alternate exit: not currently evaluable because this simulator does not yet model "
    "downstream route choice or exit capacity."
)


def action_label(action: str) -> str:
    return ACTION_LABELS[action]


def build_canonical_dashboard_data() -> dict:
    """Return deterministic display data derived from the existing canonical demo."""
    demo = run_canonical_demo()
    _, snapshot = build_dangerous_snapshot(
        build_default_scenario(), decision_time_s=DEMO_DECISION_TIME_S, seed=DEMO_SEED
    )
    venue = snapshot.venue
    positions = snapshot.population.positions[snapshot.population.active]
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
        "venue": {
            "bounds": venue.bounds,
            "gates": [{"id": gate.id, "position": gate.position} for gate in venue.gates.values()],
            "zones": [
                {"id": zone.id, "bounds": zone.bounds, "is_bottleneck": zone.is_bottleneck}
                for zone in venue.zones.values()
            ],
            "active_positions": positions.tolist(),
        },
        "comparisons": comparisons,
        "unavailable_note": UNAVAILABLE_NOTE,
    }
