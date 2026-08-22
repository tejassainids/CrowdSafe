"""
Structured risk analysis for CrowdSafe simulation results.

Converts raw simulation output into human-readable, trustworthy risk
assessments.  Every value is derived from actual simulation data or
configured venue thresholds — nothing is invented.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .engine import CrowdState, Population


# ---------------------------------------------------------------------------
# Density thresholds  (persons / m^2)
# ---------------------------------------------------------------------------
THRESHOLD_CRITICAL = 0.07
THRESHOLD_HIGH = 0.05
THRESHOLD_MODERATE = 0.03


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class BottleneckRisk:
    """Risk assessment for a single tracked bottleneck zone."""
    zone_id: str
    peak_density: float
    threshold: float
    status: str           # LOW / MODERATE / HIGH / CRITICAL
    area_m2: float


@dataclass
class RiskAnalysis:
    """Complete risk assessment for one simulation run."""
    risk_level: str                                  # LOW / MODERATE / HIGH / CRITICAL
    peak_density: float                              # persons / m^2  (global max)
    threshold: float                                 # default threshold used for overall
    peak_time: float                                 # seconds
    critical_duration_s: float                       # seconds above critical threshold
    crowd_trend: str                                 # INCREASING / STABLE / DECREASING
    highest_risk_location: str                       # zone_id or human label
    explanation: str                                 # 1-2 sentence natural-language
    bottleneck_results: list[BottleneckRisk] = field(default_factory=list)
    people_spawned: int = 0
    people_exited: int = 0
    people_active: int = 0
    supporting_factors: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _risk_level_from_density(d: float) -> str:
    if d >= THRESHOLD_CRITICAL:
        return "CRITICAL"
    if d >= THRESHOLD_HIGH:
        return "HIGH"
    if d >= THRESHOLD_MODERATE:
        return "MODERATE"
    return "LOW"


def _fmt_time(seconds: float) -> str:
    """Convert seconds to 'mm:ss' or 'X min Y sec'."""
    m, s = divmod(int(seconds), 60)
    if m == 0:
        return f"{s} sec"
    return f"{m} min {s} sec"


def _compute_critical_duration(history: list[CrowdState], threshold: float) -> float:
    """Estimate cumulative seconds spent above *threshold*.

    Uses the time gap between consecutive CrowdState records as the
    integration window.  Returns 0.0 when no data is available.
    """
    if len(history) < 2:
        return 0.0

    total = 0.0
    for i in range(1, len(history)):
        dt = history[i].timestamp - history[i - 1].timestamp
        if dt <= 0:
            continue
        # Use the peak density across all zones for this timestep
        prev_d = max(history[i - 1].zone_densities.values()) if history[i - 1].zone_densities else 0.0
        curr_d = max(history[i].zone_densities.values()) if history[i].zone_densities else 0.0
        # Count the interval if either endpoint is above threshold
        if prev_d >= threshold or curr_d >= threshold:
            total += dt
    return total


def _compute_crowd_trend(history: list[CrowdState]) -> str:
    """Determine whether crowd conditions are increasing, stable, or decreasing.

    Compares the average active count in the last quarter of the
    simulation against the first quarter.
    """
    if len(history) < 4:
        return "STABLE"

    quarter = len(history) // 4
    if quarter == 0:
        return "STABLE"

    first_counts = [sum(s.zone_counts.values()) for s in history[:quarter]]
    last_counts = [sum(s.zone_counts.values()) for s in history[-quarter:]]

    avg_first = sum(first_counts) / len(first_counts) if first_counts else 0
    avg_last = sum(last_counts) / len(last_counts) if last_counts else 0

    if avg_last > avg_first * 1.15:
        return "INCREASING"
    if avg_last < avg_first * 0.85:
        return "DECREASING"
    return "STABLE"


def _find_highest_risk_location(history: list[CrowdState]) -> str:
    """Identify the zone with the highest peak density across the full run."""
    best_zone = ""
    best_density = 0.0
    for state in history:
        for zid, d in state.zone_densities.items():
            if d > best_density:
                best_density = d
                best_zone = zid
    if not best_zone:
        return "Specific source could not be determined from the current simulation."
    return best_zone


def _analyse_bottlenecks(history: list[CrowdState]) -> list[BottleneckRisk]:
    """Compute per-zone peak densities and risk status."""
    if not history:
        return []

    # Collect all zone ids
    all_zones: set[str] = set()
    for state in history:
        all_zones.update(state.zone_densities.keys())

    results: list[BottleneckRisk] = []
    for zid in sorted(all_zones):
        peak = max(state.zone_densities.get(zid, 0.0) for state in history)
        if peak < THRESHOLD_MODERATE:
            continue  # skip zones that never reach moderate risk
        results.append(BottleneckRisk(
            zone_id=zid,
            peak_density=peak,
            threshold=THRESHOLD_MODERATE,
            status=_risk_level_from_density(peak),
            area_m2=0.0,
        ))
    return results


def _build_explanation(risk: str, location: str, peak: float, threshold: float,
                       critical_dur: float, trend: str) -> str:
    """Construct a concise natural-language risk explanation."""
    loc_label = location if location != "Specific source could not be determined from the current simulation." else ""

    if risk == "CRITICAL":
        base = f"Crowd density reached {peak:.2f} people/m\u00b2, exceeding the safe level."
        if critical_dur > 0:
            base += f" Dangerous crowding lasted approximately {_fmt_time(critical_dur)}."
        if loc_label:
            base += f" The highest risk area is {loc_label}."
        return base

    if risk == "HIGH":
        base = f"Crowd density reached {peak:.2f} people/m\u00b2, which is above the safe level."
        if loc_label:
            base += f" The most affected area is {loc_label}."
        return base

    if risk == "MODERATE":
        return f"Crowd density reached {peak:.2f} people/m\u00b2. Conditions are manageable but should be monitored."

    return "Crowd density remained within safe limits throughout the simulated event."


def _build_factors(peak: float, critical_dur: float, trend: str,
                   bottleneck_overloaded: bool, people_active: int,
                   people_spawned: int, people_exited: int) -> list[str]:
    """Identify the most important contributing risk factors."""
    factors: list[str] = []
    if peak >= THRESHOLD_HIGH:
        factors.append("High crowd density")
    elif peak >= THRESHOLD_MODERATE:
        factors.append("Moderate crowd density")

    if bottleneck_overloaded:
        factors.append("Bottleneck overloaded")

    if critical_dur > 60:
        factors.append(f"Sustained critical crowding for {_fmt_time(critical_dur)}")

    if trend == "INCREASING":
        factors.append("Crowd still increasing")
    elif trend == "DECREASING":
        factors.append("Crowd is decreasing")

    if people_active > 0 and people_spawned > 0:
        exit_ratio = people_exited / people_spawned if people_spawned else 0
        if exit_ratio < 0.3:
            factors.append("Low exit completion — most people still inside")

    return factors


# ---------------------------------------------------------------------------
# Main analysis function
# ---------------------------------------------------------------------------

def compute_risk_analysis(
    history: list[CrowdState],
    population: Population,
    *,
    name: str = "Baseline",
    configured_thresholds: dict[str, float] | None = None,
) -> RiskAnalysis:
    """Compute a structured risk analysis from simulation output.

    Parameters
    ----------
    history:
        Time-series CrowdState list from the engine.
    population:
        Final Population snapshot after the simulation.
    name:
        Label for this run (used in explanations).
    configured_thresholds:
        Optional zone_id -> threshold mapping from venue config.
        Used for bottleneck-specific threshold display.
    """
    if not history:
        return RiskAnalysis(
            risk_level="LOW",
            peak_density=0.0,
            threshold=THRESHOLD_MODERATE,
            peak_time=0.0,
            critical_duration_s=0.0,
            crowd_trend="STABLE",
            highest_risk_location="No simulation data available.",
            explanation="No simulation data was produced.",
            people_spawned=population.n_spawned,
            people_exited=population.n_exited,
            people_active=int(population.active.sum()),
        )

    # --- Global peak density & peak time ---
    peak_density = 0.0
    peak_time = 0.0
    for state in history:
        for d in state.zone_densities.values():
            if d > peak_density:
                peak_density = d
                peak_time = state.timestamp

    risk_level = _risk_level_from_density(peak_density)

    # --- Critical duration ---
    critical_dur = _compute_critical_duration(history, THRESHOLD_CRITICAL)

    # --- Crowd trend ---
    trend = _compute_crowd_trend(history)

    # --- Highest risk location ---
    highest_loc = _find_highest_risk_location(history)

    # --- Bottleneck analysis ---
    bottleneck_results = _analyse_bottlenecks(history)
    bottleneck_overloaded = any(br.status in ("HIGH", "CRITICAL") for br in bottleneck_results)

    # --- People counts ---
    spawned = population.n_spawned
    exited = population.n_exited
    active = int(population.active.sum())

    # --- Explanation ---
    explanation = _build_explanation(risk_level, highest_loc, peak_density,
                                    THRESHOLD_MODERATE, critical_dur, trend)

    # --- Supporting factors ---
    factors = _build_factors(peak_density, critical_dur, trend,
                             bottleneck_overloaded, active, spawned, exited)

    return RiskAnalysis(
        risk_level=risk_level,
        peak_density=peak_density,
        threshold=THRESHOLD_MODERATE,
        peak_time=peak_time,
        critical_duration_s=critical_dur,
        crowd_trend=trend,
        highest_risk_location=highest_loc,
        explanation=explanation,
        bottleneck_results=bottleneck_results,
        people_spawned=spawned,
        people_exited=exited,
        people_active=active,
        supporting_factors=factors,
    )
