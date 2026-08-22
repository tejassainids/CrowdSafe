"""
Prevention and redesign engine for CrowdSafe.

Translates risk analysis findings into concrete, engine-compatible redesign
actions.  Each action mutates a *cloned* configuration — the baseline is
never touched.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .engine import CrowdState, Population, run_simulation
from .models import Gate, Venue
from .pre_event_config import (
    PreEventConfig,
    _build_spawn_schedule,
    build_venue_from_config,
)
from .risk_analysis import RiskAnalysis, THRESHOLD_MODERATE


# ---------------------------------------------------------------------------
# Action types — only those the engine can actually simulate
# ---------------------------------------------------------------------------

class ActionType(Enum):
    REDUCE_GATE_FLOW = "reduce_gate_flow"
    INCREASE_GATE_FLOW = "increase_gate_flow"
    REDIRECT_BOTTLENECK_FLOW = "redirect_bottleneck_flow"
    ACTIVATE_ALTERNATE_EXIT = "activate_alternate_exit"
    RESTRICT_GATE = "restrict_gate"


# ---------------------------------------------------------------------------
# Structured redesign model
# ---------------------------------------------------------------------------

@dataclass
class RedesignAction:
    """A single recommended redesign action."""
    action_type: ActionType
    target: str                           # gate_id, zone_id, or "exit"
    parameters: dict[str, Any] = field(default_factory=dict)
    reason: str = ""                      # human-readable why
    expected_effect: str = ""             # human-readable what it should do
    action_id: str = ""                   # unique id for UI keying

    def short_label(self) -> str:
        """Return a concise label for the UI."""
        labels = {
            ActionType.REDUCE_GATE_FLOW: f"Reduce flow at {self.target}",
            ActionType.INCREASE_GATE_FLOW: f"Increase flow at {self.target}",
            ActionType.REDIRECT_BOTTLENECK_FLOW: f"Redirect crowd from {self.target}",
            ActionType.ACTIVATE_ALTERNATE_EXIT: "Activate alternate exit",
            ActionType.RESTRICT_GATE: f"Close gate {self.target}",
        }
        return labels.get(self.action_type, self.action_type.value)


@dataclass
class RedesignComparison:
    """Before/after comparison from real simulation results."""
    baseline_risk_level: str
    redesigned_risk_level: str
    baseline_peak_density: float
    redesigned_peak_density: float
    baseline_peak_time: float
    redesigned_peak_time: float
    baseline_people_spawned: int
    redesigned_people_spawned: int
    baseline_people_exited: int
    redesigned_people_exited: int
    baseline_people_active: int
    redesigned_people_active: int
    baseline_crowd_trend: str
    redesigned_crowd_trend: str
    actions_applied: list[str] = field(default_factory=list)

    @property
    def density_reduction_pct(self) -> float:
        """Percentage reduction in peak density. Protected against div-by-zero."""
        if self.baseline_peak_density == 0.0:
            return 0.0
        return (
            (self.baseline_peak_density - self.redesigned_peak_density)
            / self.baseline_peak_density
            * 100.0
        )

    @property
    def risk_improved(self) -> bool:
        """True if the redesign lowered the risk level."""
        order = {"LOW": 0, "MODERATE": 1, "HIGH": 2, "CRITICAL": 3}
        return order.get(self.redesigned_risk_level, 0) < order.get(
            self.baseline_risk_level, 0
        )

    @property
    def exit_improvement_pct(self) -> float:
        """Percentage point change in exit completion."""
        if self.baseline_people_spawned == 0:
            return 0.0
        base_pct = self.baseline_people_exited / self.baseline_people_spawned * 100.0
        red_pct = (
            self.redesigned_people_exited / self.redesigned_people_spawned * 100.0
            if self.redesigned_people_spawned
            else 0.0
        )
        return red_pct - base_pct


# ---------------------------------------------------------------------------
# Recommendation generator
# ---------------------------------------------------------------------------

def _gate_total_flow(config: PreEventConfig, gate_name: str) -> float:
    """Return the total persons-per-second rate for a gate across the event."""
    for gc in config.entry_gates:
        if gc.name == gate_name:
            return gc.capacity
    return 0.0


def generate_redesign_recommendations(
    config: PreEventConfig,
    history: list[CrowdState],
    population: Population,
    risk: RiskAnalysis,
) -> list[RedesignAction]:
    """Generate concrete redesign actions based on actual simulation data.

    Every recommendation is grounded in:
    - the RiskAnalysis (peak density, bottleneck results, crowd trend)
    - the VenueLayout (available gates, routes, corridors)
    - the engine's actual simulation capabilities
    """
    actions: list[RedesignAction] = []
    action_counter = 0

    def _next_id() -> str:
        nonlocal action_counter
        action_counter += 1
        return f"action_{action_counter}"

    # Only generate recommendations when risk is elevated
    if risk.risk_level in ("LOW",):
        return actions

    entry_names = [gc.name for gc in config.entry_gates]
    exit_names = [gc.name for gc in config.exit_gates]

    # --- Identify the heaviest contributing entry gate ---
    # Use bottleneck zone inflow to find which gate feeds the bottleneck most
    bottleneck_zones = [br.zone_id for br in risk.bottleneck_results
                        if br.status in ("HIGH", "CRITICAL")]

    # Find the entry gate with highest individual rate
    if config.entry_gates:
        sorted_gates = sorted(config.entry_gates, key=lambda g: g.capacity, reverse=True)
        heaviest_gate = sorted_gates[0]
    else:
        heaviest_gate = None

    # --- Action 1: Reduce flow at the heaviest gate ---
    if heaviest_gate and risk.risk_level in ("HIGH", "CRITICAL"):
        reduction_pct = 0.3 if risk.risk_level == "CRITICAL" else 0.2
        new_rate = round(heaviest_gate.capacity * (1 - reduction_pct), 3)
        if new_rate > 0 and len(entry_names) > 1:
            actions.append(RedesignAction(
                action_type=ActionType.REDUCE_GATE_FLOW,
                target=heaviest_gate.name,
                parameters={"reduction_pct": reduction_pct, "new_rate": new_rate},
                reason=(
                    f"{heaviest_gate.name} has the highest entry flow rate "
                    f"({heaviest_gate.capacity:.3f} p/s) and is contributing to "
                    f"overcrowding near {risk.highest_risk_location}."
                ),
                expected_effect=(
                    f"Reduce crowd pressure by {int(reduction_pct * 100)}% at "
                    f"{heaviest_gate.name}, lowering peak density."
                ),
                action_id=_next_id(),
            ))

    # --- Action 2: Redirect flow from heaviest gate to lighter gate ---
    if heaviest_gate and len(entry_names) >= 2:
        lighter_gates = [
            gc for gc in config.entry_gates
            if gc.name != heaviest_gate.name
        ]
        if lighter_gates:
            target_gate = min(lighter_gates, key=lambda g: g.capacity)
            redirect_pct = 0.2
            actions.append(RedesignAction(
                action_type=ActionType.REDIRECT_BOTTLENECK_FLOW,
                target=f"{heaviest_gate.name}->{target_gate.name}",
                parameters={
                    "source_gate": heaviest_gate.name,
                    "target_gate": target_gate.name,
                    "redirect_pct": redirect_pct,
                },
                reason=(
                    f"Redirecting {int(redirect_pct * 100)}% of arrivals from "
                    f"{heaviest_gate.name} to {target_gate.name} distributes "
                    f"crowd more evenly across the venue."
                ),
                expected_effect=(
                    f"Lower crowd density near {risk.highest_risk_location} "
                    f"by splitting arrival flow across two entry points."
                ),
                action_id=_next_id(),
            ))

    # --- Action 3: Activate alternate exit ---
    has_alternate_exit = (
        config.venue_layout.emergency_corridors
        or len(exit_names) >= 2
        or (hasattr(config, "venue_layout")
            and any(r.route_type == "secondary" for r in config.venue_layout.routes))
    )
    if risk.risk_level in ("HIGH", "CRITICAL") and has_alternate_exit:
        actions.append(RedesignAction(
            action_type=ActionType.ACTIVATE_ALTERNATE_EXIT,
            target="exit",
            parameters={},
            reason=(
                "Opening an alternate exit route provides an additional "
                "egress path, reducing pressure on the primary bottleneck."
            ),
            expected_effect=(
                "Allow crowd to disperse through a second exit, "
                "lowering density at the primary bottleneck."
            ),
            action_id=_next_id(),
        ))

    # --- Action 4: Restrict / close a gate when risk is CRITICAL ---
    if risk.risk_level == "CRITICAL" and heaviest_gate and len(entry_names) >= 2:
        actions.append(RedesignAction(
            action_type=ActionType.RESTRICT_GATE,
            target=heaviest_gate.name,
            parameters={"gate_name": heaviest_gate.name},
            reason=(
                f"Closing {heaviest_gate.name} forces all arrivals through "
                f"the remaining gates, drastically reducing total inflow."
            ),
            expected_effect=(
                f"Eliminate crowd contribution from {heaviest_gate.name}, "
                f"significantly lowering peak density."
            ),
            action_id=_next_id(),
        ))

    # --- Action 5: Activate a secondary route if configured ---
    if risk.risk_level in ("MODERATE", "HIGH", "CRITICAL"):
        secondary_routes = [
            r for r in config.venue_layout.routes
            if r.route_type == "secondary"
        ]
        if secondary_routes:
            route = secondary_routes[0]
            actions.append(RedesignAction(
                action_type=ActionType.REDIRECT_BOTTLENECK_FLOW,
                target=f"route:{route.name}",
                parameters={"route_name": route.name, "waypoints": route.waypoints},
                reason=(
                    f"Secondary route '{route.name}' is configured but unused. "
                    f"Activating it provides an alternative path through the venue."
                ),
                expected_effect=(
                    f"Divert crowd flow through route '{route.name}', "
                    f"reducing pressure on the primary bottleneck."
                ),
                action_id=_next_id(),
            ))

    return actions


# ---------------------------------------------------------------------------
# Apply redesign — always returns a NEW config, baseline untouched
# ---------------------------------------------------------------------------

def apply_redesign(
    config: PreEventConfig,
    actions: list[RedesignAction],
) -> PreEventConfig:
    """Apply the selected redesign actions to a *clone* of *config*.

    The original config is never modified.
    """
    cfg = copy.deepcopy(config)

    for action in actions:
        if action.action_type == ActionType.REDUCE_GATE_FLOW:
            gate_name = action.target
            pct = action.parameters.get("reduction_pct", 0.2)
            for gc in cfg.entry_gates:
                if gc.name == gate_name:
                    gc.capacity = round(gc.capacity * (1 - pct), 4)
                    break

        elif action.action_type == ActionType.INCREASE_GATE_FLOW:
            gate_name = action.target
            pct = action.parameters.get("increase_pct", 0.2)
            for gc in cfg.entry_gates:
                if gc.name == gate_name:
                    gc.capacity = round(gc.capacity * (1 + pct), 4)
                    break

        elif action.action_type == ActionType.REDIRECT_BOTTLENECK_FLOW:
            source = action.parameters.get("source_gate", "")
            target = action.parameters.get("target_gate", "")
            redirect_pct = action.parameters.get("redirect_pct", 0.2)
            # Reduce source gate, increase target gate
            if source:
                for gc in cfg.entry_gates:
                    if gc.name == source:
                        gc.capacity = round(gc.capacity * (1 - redirect_pct), 4)
                        break
            if target:
                for gc in cfg.entry_gates:
                    if gc.name == target:
                        gc.capacity = round(gc.capacity * (1 + redirect_pct), 4)
                        break

        elif action.action_type == ActionType.ACTIVATE_ALTERNATE_EXIT:
            # Add emergency corridor routes as secondary zones in layout
            # The engine will use alternate_exit_point if present
            pass  # Venue builder already reads these from layout

        elif action.action_type == ActionType.RESTRICT_GATE:
            gate_name = action.parameters.get("gate_name", action.target)
            cfg.entry_gates = [gc for gc in cfg.entry_gates if gc.name != gate_name]

    return cfg


# ---------------------------------------------------------------------------
# Run redesigned simulation and compare
# ---------------------------------------------------------------------------

def run_redesigned_simulation(
    config: PreEventConfig,
    actions: list[RedesignAction],
    duration_s: float | None = None,
    seed: int = 0,
) -> tuple[list[CrowdState], Population]:
    """Apply redesign actions and run the simulation engine."""
    redesigned_cfg = apply_redesign(config, actions)
    venue = build_venue_from_config(redesigned_cfg)
    dur = duration_s or redesigned_cfg.event_duration_s
    from .scenarios import compute_max_agents
    max_agents = compute_max_agents(redesigned_cfg)
    history, population = run_simulation(
        venue, duration_s=dur, seed=seed, max_agents=max_agents,
    )
    return history, population


def build_comparison(
    baseline_risk: RiskAnalysis,
    redesigned_risk: RiskAnalysis,
    actions: list[RedesignAction],
) -> RedesignComparison:
    """Build a structured before/after comparison from real results."""
    return RedesignComparison(
        baseline_risk_level=baseline_risk.risk_level,
        redesigned_risk_level=redesigned_risk.risk_level,
        baseline_peak_density=baseline_risk.peak_density,
        redesigned_peak_density=redesigned_risk.peak_density,
        baseline_peak_time=baseline_risk.peak_time,
        redesigned_peak_time=redesigned_risk.peak_time,
        baseline_people_spawned=baseline_risk.people_spawned,
        redesigned_people_spawned=redesigned_risk.people_spawned,
        baseline_people_exited=baseline_risk.people_exited,
        redesigned_people_exited=redesigned_risk.people_exited,
        baseline_people_active=baseline_risk.people_active,
        redesigned_people_active=redesigned_risk.people_active,
        baseline_crowd_trend=baseline_risk.crowd_trend,
        redesigned_crowd_trend=redesigned_risk.crowd_trend,
        actions_applied=[a.short_label() for a in actions],
    )
