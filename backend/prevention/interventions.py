"""Forward-looking changes used by prevention-engine counterfactual branches."""
from .models import Intervention

NO_ACTION = Intervention("NO_ACTION", "Continue the current spawn and routing policy.")
REDIRECT_GATE_B_TO_GATE_C = Intervention(
    "REDIRECT_GATE_B_TO_GATE_C",
    "Route future Gate B arrivals through Gate C's bypass route.",
)
RESTRICT_GATE_A = Intervention(
    "RESTRICT_GATE_A",
    "Stop future arrivals from Gate A.",
)
OPEN_ALTERNATE_EXIT = Intervention(
    "OPEN_ALTERNATE_EXIT",
    "Route future arrivals to the alternate downstream exit.",
)


def candidates() -> list[Intervention]:
    return [NO_ACTION, REDIRECT_GATE_B_TO_GATE_C, RESTRICT_GATE_A, OPEN_ALTERNATE_EXIT]


def _set_future_rate(gate, decision_time: float, rate: float) -> None:
    gate.spawn_rate_schedule = [
        entry for entry in gate.spawn_rate_schedule if entry[0] < decision_time
    ] + [(decision_time, rate)]


def apply(intervention: Intervention, snapshot) -> None:
    """Mutate only a branch snapshot; agents already in transit retain their waypoints."""
    venue = snapshot.venue
    if intervention.action == NO_ACTION.action:
        return
    if intervention.action == RESTRICT_GATE_A.action:
        _set_future_rate(venue.gates["gate_a"], snapshot.timestamp, 0.0)
        return
    if intervention.action == REDIRECT_GATE_B_TO_GATE_C.action:
        gate_c = venue.gates["gate_c"]
        venue.route_templates["gate_b"] = [gate_c.position, venue.alternate_exit_point]
        return
    if intervention.action == OPEN_ALTERNATE_EXIT.action:
        for gate_id in venue.gates:
            venue.route_templates[gate_id] = [
                venue.bottleneck_waypoint,
                venue.alternate_exit_point,
            ]
        return
    raise ValueError(f"Unknown intervention: {intervention.action}")
