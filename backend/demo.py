"""Canonical deterministic CrowdSafe prevention demonstration.

Run with: ``python -m backend.demo``.
"""
from __future__ import annotations

import json

from backend.prevention.engine import HIGH_DENSITY, build_dangerous_snapshot, recommend_intervention
from backend.simulation.scenario import build_default_scenario

DEMO_SEED = 0
DEMO_DECISION_TIME_S = 100.0
DEMO_FORECAST_HORIZON_S = 40.0


def _risk_state(density: float) -> str:
    """Current demo risk label from the existing prevention threshold contract."""
    return "HIGH" if density >= HIGH_DENSITY else "LOW"


def _metrics_dict(metrics) -> dict:
    return {
        "post_decision_peak_density": metrics.post_decision_peak_density,
        "peak_including_current_density": metrics.peak_bottleneck_density,
        "density_exposure": metrics.density_exposure,
        "final_bottleneck_occupancy": metrics.final_bottleneck_occupancy,
        "exits_during_horizon": metrics.exits_during_horizon,
        "critical_density_reached": metrics.critical_crossed,
        "time_to_critical_s": metrics.time_to_critical_s,
    }


def run_demo(initial_attendance: int = 0) -> dict:
    """Run the deterministic demo with an optional t=0 attendance population."""
    state, snapshot = build_dangerous_snapshot(
        build_default_scenario(),
        decision_time_s=DEMO_DECISION_TIME_S,
        seed=DEMO_SEED,
        initial_attendance=initial_attendance,
    )
    recommendation = recommend_intervention(
        state,
        snapshot,
        horizon_s=DEMO_FORECAST_HORIZON_S,
    )
    evaluated = [
        {
            "action": result.intervention.action,
            **_metrics_dict(result.metrics),
        }
        for result in recommendation.ranked_alternatives
        if result.status == "EVALUATED"
    ]
    no_action = next(item for item in evaluated if item["action"] == "NO_ACTION")
    winner = next(item for item in evaluated if item["action"] == recommendation.recommended_action)

    return {
        "decision_timestamp_s": state.timestamp,
        "current_bottleneck_density": state.zone_densities["bottleneck"],
        "current_risk_state": _risk_state(state.zone_densities["bottleneck"]),
        "forecast_horizon_s": DEMO_FORECAST_HORIZON_S,
        "initial_attendance": initial_attendance,
        "interventions": evaluated,
        "recommended_intervention": recommendation.recommended_action,
        "comparison_vs_no_action": {
            "density_exposure_improvement_pct": recommendation.improvement_pct_vs_no_action,
            "winner_density_exposure": winner["density_exposure"],
            "no_action_density_exposure": no_action["density_exposure"],
        },
        "recommendation_reason": recommendation.reason,
    }


def run_canonical_demo() -> dict:
    """Return the unchanged reproducible canonical demo (zero initial attendance)."""
    return run_demo()


def main() -> None:
    print(json.dumps(run_canonical_demo(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
