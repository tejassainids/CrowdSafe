"""Deterministic counterfactual evaluation and ranking of prevention actions."""
from __future__ import annotations

import hashlib

import numpy as np

from backend.simulation.engine import (
    SimulationSnapshot,
    compute_crowd_state,
    create_initial_snapshot,
    simulate_from_snapshot,
)
from .interventions import NO_ACTION, OPEN_ALTERNATE_EXIT, UNAVAILABLE_REASON, apply, candidates
from .models import CandidateResult, OutcomeMetrics, Recommendation

BOTTLENECK_ZONE_ID = "bottleneck"
HIGH_DENSITY = 2.5
CRITICAL_DENSITY = 4.0


def snapshot_fingerprint(snapshot: SimulationSnapshot) -> str:
    """Audit identifier for the complete physical state before an intervention is applied."""
    pop = snapshot.population
    digest = hashlib.sha256()
    for values in (pop.positions, pop.velocities, pop.desired_speed, pop.waypoints,
                   pop.route_index, pop.active):
        digest.update(values.tobytes())
    digest.update(repr((snapshot.timestamp, snapshot.spawn_acc, snapshot.rng_state)).encode())
    return digest.hexdigest()


def is_dangerous(state, threshold: float = HIGH_DENSITY) -> bool:
    return state.zone_densities[BOTTLENECK_ZONE_ID] >= threshold


def build_dangerous_snapshot(venue, decision_time_s: float = 100.0,
                             seed: int = 0, dt: float = 0.1):
    """Advance the baseline to a decision point and return its state plus resumable snapshot."""
    _, snapshot = simulate_from_snapshot(
        create_initial_snapshot(venue, seed), decision_time_s, dt
    )
    state = compute_crowd_state(snapshot.population, snapshot.venue, snapshot.timestamp)
    if not is_dangerous(state):
        raise ValueError(
            f"Decision state is not dangerous: bottleneck density "
            f"{state.zone_densities[BOTTLENECK_ZONE_ID]:.3f} < {HIGH_DENSITY:.3f}."
        )
    return state, snapshot


def _outcome_metrics(history, final_snapshot, initial_state, initial_exited: int) -> OutcomeMetrics:
    current_density = initial_state.zone_densities[BOTTLENECK_ZONE_ID]
    future_densities = [
        state.zone_densities[BOTTLENECK_ZONE_ID] for state in history
    ]
    densities = [current_density] + future_densities
    critical_index = next((i for i, density in enumerate(densities) if density >= CRITICAL_DENSITY), None)
    time_to_critical = None
    if critical_index is not None:
        time_to_critical = 0.0 if critical_index == 0 else history[critical_index - 1].timestamp - initial_state.timestamp

    final_state = compute_crowd_state(
        final_snapshot.population, final_snapshot.venue, final_snapshot.timestamp
    )
    sample_times = [initial_state.timestamp] + [state.timestamp for state in history]
    exposure = float(np.trapezoid(densities, sample_times)) if len(densities) > 1 else 0.0
    return OutcomeMetrics(
        current_density=current_density,
        post_decision_peak_density=max(future_densities),
        # Backward-compatible inclusive peak: current density plus future trajectory.
        peak_bottleneck_density=max(densities),
        time_to_critical_s=time_to_critical,
        critical_crossed=critical_index is not None,
        final_bottleneck_occupancy=final_state.zone_counts[BOTTLENECK_ZONE_ID],
        exits_during_horizon=final_snapshot.population.n_exited - initial_exited,
        density_exposure=exposure,
    )


def _ranking_key(metrics: OutcomeMetrics, intervention_action: str) -> tuple:
    """Lexicographic safety rule: avoid criticality, then peak, sustained exposure, occupancy, exits."""
    return (
        int(metrics.critical_crossed),
        metrics.post_decision_peak_density,
        metrics.density_exposure,
        metrics.final_bottleneck_occupancy,
        -metrics.exits_during_horizon,
        # Explicit safe tie-break: preserve the current policy when outcomes match.
        0 if intervention_action == NO_ACTION.action else 1,
    )


def _validate_state_matches_snapshot(current_state, snapshot: SimulationSnapshot) -> None:
    if not np.isclose(current_state.timestamp, snapshot.timestamp):
        raise ValueError(
            f"CrowdState timestamp ({current_state.timestamp}) does not match "
            f"SimulationSnapshot timestamp ({snapshot.timestamp})."
        )
    expected = compute_crowd_state(snapshot.population, snapshot.venue, snapshot.timestamp)
    for zone_id in snapshot.venue.zones:
        if current_state.zone_counts.get(zone_id) != expected.zone_counts[zone_id]:
            raise ValueError(f"CrowdState count for zone '{zone_id}' does not match the snapshot.")
        if not np.isclose(
            current_state.zone_densities.get(zone_id, np.nan),
            expected.zone_densities[zone_id],
        ):
            raise ValueError(f"CrowdState density for zone '{zone_id}' does not match the snapshot.")


def _evaluate(intervention, snapshot: SimulationSnapshot, current_state, horizon_s: float, dt: float):
    branch = snapshot.clone()
    fingerprint = snapshot_fingerprint(branch)
    if intervention.action == OPEN_ALTERNATE_EXIT.action:
        return CandidateResult(
            intervention=intervention,
            metrics=None,
            ranking_key=(float("inf"),),
            start_state_fingerprint=fingerprint,
            status="NOT_EVALUABLE",
            unavailable_reason=UNAVAILABLE_REASON,
        )
    initial_exited = branch.population.n_exited
    apply(intervention, branch)
    history, final_snapshot = simulate_from_snapshot(branch, horizon_s, dt)
    metrics = _outcome_metrics(history, final_snapshot, current_state, initial_exited)
    return CandidateResult(intervention, metrics, _ranking_key(metrics, intervention.action), fingerprint)


def recommend_intervention(current_state, snapshot: SimulationSnapshot,
                           horizon_s: float = 120.0, dt: float = 0.1) -> Recommendation:
    """Evaluate identical future branches and return a deterministic, explainable ranking."""
    _validate_state_matches_snapshot(current_state, snapshot)
    if not is_dangerous(current_state):
        raise ValueError("Prevention evaluation requires a dangerous CrowdState.")

    results = [_evaluate(intervention, snapshot, current_state, horizon_s, dt)
               for intervention in candidates()]
    evaluated = [result for result in results if result.status == "EVALUATED"]
    ranked = sorted(evaluated, key=lambda result: result.ranking_key) + [
        result for result in results if result.status != "EVALUATED"
    ]
    winner = ranked[0]
    baseline = next(result for result in results if result.intervention.action == NO_ACTION.action)
    baseline_exposure = baseline.metrics.density_exposure
    improvement = 0.0 if baseline_exposure == 0 else (
        (baseline_exposure - winner.metrics.density_exposure) / baseline_exposure * 100.0
    )
    reason = (
        "Ranked by: avoid critical density first, then lower peak bottleneck density, "
        "lower density exposure, lower final occupancy, and more exits. "
        f"{winner.intervention.action} has ranking key {winner.ranking_key}."
    )
    return Recommendation(
        recommended_action=winner.intervention.action,
        ranked_alternatives=ranked,
        improvement_pct_vs_no_action=improvement,
        reason=reason,
    )
