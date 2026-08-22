"""
What-if scenario support for the Pre-Event Simulation.

Each scenario mutates a *cloned* PreEventConfig so the baseline is never
affected.  Scenarios run independently from the same baseline config.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from .engine import MAX_AGENTS, CrowdState, Population, run_simulation
from .models import Gate, Venue
from .pre_event_config import (
    GateConfig,
    PreEventConfig,
    _build_spawn_schedule,
    build_venue_from_config,
)


class ScenarioType(Enum):
    ADDITIONAL_CROWD = "additional_crowd"
    EXIT_UNAVAILABLE = "exit_unavailable"
    CROWD_MOVEMENT = "crowd_movement"


AGENTS_BUFFER = 500  # headroom above expected_attendance for max_agents


@dataclass
class Scenario:
    id: str
    name: str
    description: str
    scenario_type: ScenarioType
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass
class ScenarioResult:
    scenario_id: str
    name: str
    history: list[CrowdState]
    final_population: Population
    peak_density: float
    spawned_count: int
    exited_count: int
    final_active: int
    risk_status: str


# ---------------------------------------------------------------------------
# Risk helpers
# ---------------------------------------------------------------------------

def compute_risk_status(peak_density: float) -> str:
    """Map peak density (persons/m^2) to a risk status string."""
    if peak_density >= 0.07:
        return "CRITICAL"
    if peak_density >= 0.05:
        return "HIGH"
    if peak_density >= 0.03:
        return "MEDIUM"
    return "LOW"


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_scenario(scenario: Scenario, baseline_config: PreEventConfig) -> list[str]:
    """Return a list of validation error strings.  Empty list means valid."""
    errors: list[str] = []
    params = scenario.parameters

    if scenario.scenario_type == ScenarioType.ADDITIONAL_CROWD:
        gate_id = params.get("gate_id", "")
        extra = params.get("extra_count", 0)
        if not gate_id:
            errors.append("Gate ID is required.")
        elif gate_id not in [g.name for g in baseline_config.entry_gates]:
            errors.append(f"Entry gate '{gate_id}' not found in baseline config.")
        if not isinstance(extra, (int, float)) or extra <= 0:
            errors.append("Extra count must be a positive number.")

    elif scenario.scenario_type == ScenarioType.EXIT_UNAVAILABLE:
        gate_id = params.get("gate_id", "")
        if not gate_id:
            errors.append("Gate ID is required.")
        elif gate_id not in [g.name for g in baseline_config.exit_gates]:
            errors.append(f"Exit gate '{gate_id}' not found in baseline config.")
        if len(baseline_config.exit_gates) <= 1:
            errors.append("Cannot remove the only exit gate.")

    elif scenario.scenario_type == ScenarioType.CROWD_MOVEMENT:
        source = params.get("source_gate_id", "")
        target = params.get("target_zone_id", "")
        start = params.get("redirect_start")
        end = params.get("redirect_end")
        extra = params.get("extra_count", 0)

        entry_names = [g.name for g in baseline_config.entry_gates]
        if not source:
            errors.append("Source gate ID is required.")
        elif source not in entry_names:
            errors.append(f"Entry gate '{source}' not found in baseline config.")

        if not target:
            errors.append("Target zone ID is required.")

        if start is None or end is None:
            errors.append("Redirect time window (start, end) is required.")
        elif start >= end:
            errors.append("Redirect start must be before end.")

        if not isinstance(extra, (int, float)) or extra <= 0:
            errors.append("Extra count must be a positive number.")

    return errors


# ---------------------------------------------------------------------------
# Scenario application  (always returns a NEW config — baseline untouched)
# ---------------------------------------------------------------------------

def apply_scenario(baseline_config: PreEventConfig, scenario: Scenario) -> PreEventConfig:
    """Apply *scenario* to a **clone** of *baseline_config* and return it.

    The original *baseline_config* is never modified.
    """
    cfg = copy.deepcopy(baseline_config)
    params = scenario.parameters

    if scenario.scenario_type == ScenarioType.ADDITIONAL_CROWD:
        gate_id = params["gate_id"]
        extra = int(params["extra_count"])

        cfg.expected_attendance += extra

        # Increase spawn rate for the target entry gate
        for gc in cfg.entry_gates:
            if gc.name == gate_id:
                gc.capacity += extra / cfg.event_duration_s
                break

    elif scenario.scenario_type == ScenarioType.EXIT_UNAVAILABLE:
        gate_id = params["gate_id"]
        cfg.exit_gates = [g for g in cfg.exit_gates if g.name != gate_id]

    elif scenario.scenario_type == ScenarioType.CROWD_MOVEMENT:
        source_gate_id = params["source_gate_id"]
        target_zone_id = params["target_zone_id"]
        extra = int(params["extra_count"])

        cfg.expected_attendance += extra

        # Increase spawn rate at source gate
        for gc in cfg.entry_gates:
            if gc.name == source_gate_id:
                gc.capacity += extra / cfg.event_duration_s
                break

    return cfg


def compute_max_agents(config: PreEventConfig) -> int:
    """Return a suitable *max_agents* value for the given config."""
    return config.expected_attendance + AGENTS_BUFFER


def build_waypoint_overrides(
    baseline_venue: Venue,
    scenario_venue: Venue,
    scenario: Scenario,
) -> list[tuple[float, float, tuple[float, float]]] | None:
    """Build the ``waypoint_overrides`` list for ``run_simulation``.

    Returns ``None`` when no overrides are needed.
    """
    if scenario.scenario_type != ScenarioType.CROWD_MOVEMENT:
        return None

    params = scenario.parameters
    target_zone_id = params["target_zone_id"]
    start = float(params["redirect_start"])
    end = float(params["redirect_end"])

    # Resolve the target centre from the *scenario* venue's zones.
    # The scenario venue may have an extra temporary gate zone; the target
    # zone itself is always present in the baseline venue.
    zones = scenario_venue.zones
    if target_zone_id in zones:
        z = zones[target_zone_id]
    elif f"zone_{target_zone_id}" in zones:
        z = zones[f"zone_{target_zone_id}"]
    else:
        # Fallback: use the zone centre from the original venue
        z = baseline_venue.zones.get(target_zone_id)
        if z is None:
            z = baseline_venue.zones.get(f"zone_{target_zone_id}")
        if z is None:
            # Last resort: use the venue centre
            xb, yb, xt, yt = baseline_venue.bounds
            return [(start, end, ((xb + xt) / 2, (yb + yt) / 2))]

    centre = ((z.bounds[0] + z.bounds[2]) / 2, (z.bounds[1] + z.bounds[3]) / 2)
    return [(start, end, centre)]


# ---------------------------------------------------------------------------
# Result extraction
# ---------------------------------------------------------------------------

def extract_simulation_result(
    scenario_id: str,
    name: str,
    history: list[CrowdState],
    population: Population,
) -> ScenarioResult:
    """Derive summary metrics from engine output."""
    peak_density = 0.0
    for state in history:
        for d in state.zone_densities.values():
            if d > peak_density:
                peak_density = d

    return ScenarioResult(
        scenario_id=scenario_id,
        name=name,
        history=history,
        final_population=population,
        peak_density=peak_density,
        spawned_count=population.n_spawned,
        exited_count=population.n_exited,
        final_active=int(population.active.sum()),
        risk_status=compute_risk_status(peak_density),
    )


def run_scenario_simulation(
    baseline_config: PreEventConfig,
    scenario: Scenario,
    duration_s: float | None = None,
    seed: int = 0,
) -> ScenarioResult:
    """Apply *scenario*, build venue, and run the engine.

    This is the main entry-point used by the dashboard.
    """
    scenario_config = apply_scenario(baseline_config, scenario)
    venue = build_venue_from_config(scenario_config)
    baseline_venue = build_venue_from_config(baseline_config)
    dur = duration_s or scenario_config.event_duration_s
    max_agents = compute_max_agents(scenario_config)
    overrides = build_waypoint_overrides(baseline_venue, venue, scenario)

    history, population = run_simulation(
        venue, duration_s=dur, seed=seed,
        max_agents=max_agents, waypoint_overrides=overrides,
    )

    return extract_simulation_result(scenario.id, scenario.name, history, population)
