"""Structured prevention-engine inputs and outputs."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Intervention:
    action: str
    description: str


@dataclass(frozen=True)
class OutcomeMetrics:
    current_density: float
    post_decision_peak_density: float
    peak_bottleneck_density: float
    time_to_critical_s: float | None
    critical_crossed: bool
    final_bottleneck_occupancy: int
    exits_during_horizon: int
    density_exposure: float


@dataclass(frozen=True)
class CandidateResult:
    intervention: Intervention
    metrics: OutcomeMetrics | None
    ranking_key: tuple
    start_state_fingerprint: str
    status: str = "EVALUATED"
    unavailable_reason: str | None = None


@dataclass(frozen=True)
class Recommendation:
    recommended_action: str
    ranked_alternatives: list[CandidateResult]
    improvement_pct_vs_no_action: float
    reason: str
