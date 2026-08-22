"""Tests for the risk analysis module."""
import unittest

from backend.simulation.engine import CrowdState, Population
from backend.simulation.risk_analysis import (
    THRESHOLD_CRITICAL,
    THRESHOLD_HIGH,
    THRESHOLD_MODERATE,
    BottleneckRisk,
    RiskAnalysis,
    _compute_critical_duration,
    _compute_crowd_trend,
    _find_highest_risk_location,
    _fmt_time,
    _risk_level_from_density,
    compute_risk_analysis,
)


def _make_state(t, densities):
    counts = {zid: 0 for zid in densities}
    return CrowdState(
        timestamp=t,
        zone_densities=densities,
        zone_velocities={zid: 0.0 for zid in densities},
        zone_counts=counts,
        zone_inflow={zid: 0.0 for zid in densities},
        zone_outflow={zid: 0.0 for zid in densities},
    )


def _make_pop(spawned, exited, active):
    pop = Population(max_agents=max(spawned + 1, 10))
    pop.n_spawned = spawned
    pop.n_exited = exited
    pop.active[:] = False
    pop.active[:active] = True
    return pop


class TestRiskLevelClassification(unittest.TestCase):
    def test_low(self):
        self.assertEqual(_risk_level_from_density(0.01), "LOW")

    def test_moderate_boundary(self):
        self.assertEqual(_risk_level_from_density(THRESHOLD_MODERATE), "MODERATE")
        self.assertEqual(_risk_level_from_density(THRESHOLD_MODERATE - 0.001), "LOW")

    def test_high_boundary(self):
        self.assertEqual(_risk_level_from_density(THRESHOLD_HIGH), "HIGH")
        self.assertEqual(_risk_level_from_density(THRESHOLD_HIGH - 0.001), "MODERATE")

    def test_critical_boundary(self):
        self.assertEqual(_risk_level_from_density(THRESHOLD_CRITICAL), "CRITICAL")
        self.assertEqual(_risk_level_from_density(THRESHOLD_CRITICAL - 0.001), "HIGH")

    def test_zero(self):
        self.assertEqual(_risk_level_from_density(0.0), "LOW")


class TestPeakDensity(unittest.TestCase):
    def test_single_zone(self):
        history = [_make_state(10.0, {"bn": 0.04})]
        pop = _make_pop(10, 2, 8)
        ra = compute_risk_analysis(history, pop)
        self.assertAlmostEqual(ra.peak_density, 0.04)

    def test_multiple_zones(self):
        history = [_make_state(10.0, {"bn": 0.04, "main": 0.06})]
        pop = _make_pop(10, 2, 8)
        ra = compute_risk_analysis(history, pop)
        self.assertAlmostEqual(ra.peak_density, 0.06)

    def test_across_timesteps(self):
        history = [
            _make_state(10.0, {"bn": 0.02}),
            _make_state(20.0, {"bn": 0.06}),
            _make_state(30.0, {"bn": 0.03}),
        ]
        pop = _make_pop(10, 2, 8)
        ra = compute_risk_analysis(history, pop)
        self.assertAlmostEqual(ra.peak_density, 0.06)
        self.assertAlmostEqual(ra.peak_time, 20.0)


class TestPeakTime(unittest.TestCase):
    def test_peak_at_start(self):
        history = [_make_state(0.0, {"bn": 0.08}), _make_state(10.0, {"bn": 0.04})]
        pop = _make_pop(10, 2, 8)
        ra = compute_risk_analysis(history, pop)
        self.assertAlmostEqual(ra.peak_time, 0.0)

    def test_peak_at_end(self):
        history = [_make_state(0.0, {"bn": 0.01}), _make_state(50.0, {"bn": 0.09})]
        pop = _make_pop(10, 2, 8)
        ra = compute_risk_analysis(history, pop)
        self.assertAlmostEqual(ra.peak_time, 50.0)


class TestCriticalDuration(unittest.TestCase):
    def test_no_critical(self):
        history = [_make_state(0.0, {"bn": 0.02}), _make_state(10.0, {"bn": 0.03}), _make_state(20.0, {"bn": 0.04})]
        dur = _compute_critical_duration(history, THRESHOLD_CRITICAL)
        self.assertAlmostEqual(dur, 0.0)

    def test_full_critical(self):
        history = [_make_state(0.0, {"bn": 0.08}), _make_state(10.0, {"bn": 0.09}), _make_state(20.0, {"bn": 0.08})]
        dur = _compute_critical_duration(history, THRESHOLD_CRITICAL)
        self.assertAlmostEqual(dur, 20.0)

    def test_partial_critical(self):
        history = [_make_state(0.0, {"bn": 0.02}), _make_state(10.0, {"bn": 0.08}), _make_state(20.0, {"bn": 0.09})]
        dur = _compute_critical_duration(history, THRESHOLD_CRITICAL)
        self.assertAlmostEqual(dur, 20.0)

    def test_empty_history(self):
        dur = _compute_critical_duration([], THRESHOLD_CRITICAL)
        self.assertAlmostEqual(dur, 0.0)

    def test_single_state(self):
        dur = _compute_critical_duration([_make_state(0.0, {"bn": 0.08})], THRESHOLD_CRITICAL)
        self.assertAlmostEqual(dur, 0.0)


class TestCrowdTrend(unittest.TestCase):
    def test_increasing(self):
        history = [_make_state(i * 10.0, {"bn": 0.01 + i * 0.01}) for i in range(8)]
        for s in history:
            s.zone_counts = {"bn": int(s.zone_densities["bn"] * 100)}
        self.assertEqual(_compute_crowd_trend(history), "INCREASING")

    def test_decreasing(self):
        history = [_make_state(i * 10.0, {"bn": 0.08 - i * 0.01}) for i in range(8)]
        for s in history:
            s.zone_counts = {"bn": int(s.zone_densities["bn"] * 100)}
        self.assertEqual(_compute_crowd_trend(history), "DECREASING")

    def test_stable(self):
        history = [_make_state(i * 10.0, {"bn": 0.04}) for i in range(4)]
        for s in history:
            s.zone_counts = {"bn": 40}
        self.assertEqual(_compute_crowd_trend(history), "STABLE")

    def test_insufficient_data(self):
        self.assertEqual(_compute_crowd_trend([]), "STABLE")


class TestHighestRiskLocation(unittest.TestCase):
    def test_identifies_zone(self):
        history = [_make_state(10.0, {"zone_a": 0.02, "zone_b": 0.06})]
        self.assertEqual(_find_highest_risk_location(history), "zone_b")

    def test_empty_history(self):
        self.assertIn("could not be determined", _find_highest_risk_location([]))


class TestBottleneckAnalysis(unittest.TestCase):
    def test_includes_moderate_and_above(self):
        history = [_make_state(10.0, {"bn1": 0.04, "bn2": 0.06})]
        pop = _make_pop(10, 2, 8)
        ra = compute_risk_analysis(history, pop)
        self.assertEqual(len(ra.bottleneck_results), 2)
        ids = {br.zone_id for br in ra.bottleneck_results}
        self.assertIn("bn1", ids)
        self.assertIn("bn2", ids)

    def test_skips_low_zones(self):
        history = [_make_state(10.0, {"safe_zone": 0.01})]
        pop = _make_pop(10, 2, 8)
        ra = compute_risk_analysis(history, pop)
        self.assertEqual(len(ra.bottleneck_results), 0)

    def test_bottleneck_status(self):
        history = [_make_state(10.0, {"bn": THRESHOLD_CRITICAL + 0.01})]
        pop = _make_pop(10, 2, 8)
        ra = compute_risk_analysis(history, pop)
        self.assertEqual(ra.bottleneck_results[0].status, "CRITICAL")


class TestBaselineAnalysis(unittest.TestCase):
    def test_full_baseline(self):
        history = [
            _make_state(0.0, {"bn": 0.01}),
            _make_state(30.0, {"bn": 0.06}),
            _make_state(60.0, {"bn": 0.08}),
            _make_state(90.0, {"bn": 0.05}),
            _make_state(120.0, {"bn": 0.03}),
        ]
        pop = _make_pop(500, 120, 380)
        ra = compute_risk_analysis(history, pop)
        self.assertEqual(ra.risk_level, "CRITICAL")
        self.assertAlmostEqual(ra.peak_density, 0.08)
        self.assertAlmostEqual(ra.peak_time, 60.0)
        self.assertEqual(ra.people_spawned, 500)
        self.assertEqual(ra.people_exited, 120)
        self.assertEqual(ra.people_active, 380)
        self.assertIn("exceeding the safe level", ra.explanation)
        self.assertTrue(len(ra.supporting_factors) > 0)

    def test_low_risk_baseline(self):
        history = [_make_state(0.0, {"bn": 0.005}), _make_state(30.0, {"bn": 0.01}), _make_state(60.0, {"bn": 0.015})]
        pop = _make_pop(100, 80, 20)
        ra = compute_risk_analysis(history, pop)
        self.assertEqual(ra.risk_level, "LOW")
        self.assertIn("safe limits", ra.explanation)


class TestScenarioAnalysis(unittest.TestCase):
    def test_scenario_independent(self):
        history1 = [_make_state(10.0, {"bn": 0.08})]
        history2 = [_make_state(10.0, {"bn": 0.03})]
        pop = _make_pop(500, 100, 400)
        ra1 = compute_risk_analysis(history1, pop, name="Heavy")
        ra2 = compute_risk_analysis(history2, pop, name="Light")
        self.assertEqual(ra1.risk_level, "CRITICAL")
        self.assertEqual(ra2.risk_level, "MODERATE")

    def test_scenario_uses_own_data(self):
        history = [_make_state(10.0, {"bn": 0.06})]
        pop = _make_pop(1000, 200, 800)
        ra = compute_risk_analysis(history, pop)
        self.assertEqual(ra.people_spawned, 1000)
        self.assertEqual(ra.people_active, 800)


class TestEdgeCases(unittest.TestCase):
    def test_empty_history(self):
        pop = _make_pop(0, 0, 0)
        ra = compute_risk_analysis([], pop)
        self.assertEqual(ra.risk_level, "LOW")
        self.assertEqual(ra.peak_density, 0.0)
        self.assertIn("No simulation data", ra.explanation)

    def test_single_state(self):
        history = [_make_state(5.0, {"bn": 0.06})]
        pop = _make_pop(5, 1, 4)
        ra = compute_risk_analysis(history, pop)
        self.assertEqual(ra.risk_level, "HIGH")
        self.assertAlmostEqual(ra.peak_time, 5.0)

    def test_no_fabricated_location(self):
        history = [_make_state(10.0, {})]
        pop = _make_pop(0, 0, 0)
        ra = compute_risk_analysis(history, pop)
        self.assertIn("could not be determined", ra.highest_risk_location)


class TestFmtTime(unittest.TestCase):
    def test_seconds_only(self):
        self.assertEqual(_fmt_time(30), "30 sec")

    def test_minutes_and_seconds(self):
        self.assertEqual(_fmt_time(150), "2 min 30 sec")

    def test_zero(self):
        self.assertEqual(_fmt_time(0), "0 sec")


class TestSupportingFactors(unittest.TestCase):
    def test_high_density_factor(self):
        history = [_make_state(10.0, {"bn": 0.06})]
        pop = _make_pop(10, 2, 8)
        ra = compute_risk_analysis(history, pop)
        self.assertTrue(any("High crowd density" in f for f in ra.supporting_factors))

    def test_moderate_density_factor(self):
        history = [_make_state(10.0, {"bn": 0.035})]
        pop = _make_pop(10, 2, 8)
        ra = compute_risk_analysis(history, pop)
        self.assertTrue(any("Moderate crowd density" in f for f in ra.supporting_factors))

    def test_low_exit_factor(self):
        history = [_make_state(10.0, {"bn": 0.06})]
        pop = _make_pop(100, 10, 90)
        ra = compute_risk_analysis(history, pop)
        self.assertTrue(any("exit" in f.lower() for f in ra.supporting_factors))

    def test_no_factors_for_safe(self):
        history = [_make_state(10.0, {"bn": 0.01})]
        pop = _make_pop(10, 8, 2)
        ra = compute_risk_analysis(history, pop)
        self.assertEqual(len(ra.supporting_factors), 0)


if __name__ == "__main__":
    unittest.main()
