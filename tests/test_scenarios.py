"""Tests for the what-if scenario system."""
import unittest

from backend.simulation.engine import Population, run_simulation
from backend.simulation.models import Venue
from backend.simulation.pre_event_config import (
    ArrivalPattern,
    GateConfig,
    PreEventConfig,
    build_venue_from_config,
)
from backend.simulation.scenarios import (
    Scenario,
    ScenarioType,
    apply_scenario,
    build_waypoint_overrides,
    compute_max_agents,
    compute_risk_status,
    extract_simulation_result,
    run_scenario_simulation,
    validate_scenario,
)


def _base_config(**overrides):
    defaults = dict(
        expected_attendance=500,
        entry_gates=[GateConfig("Entry A", 3.0, "entry")],
        exit_gates=[GateConfig("Exit 1", 4.0, "exit")],
        arrival_pattern=ArrivalPattern.UNIFORM,
        event_duration_s=3600.0,
    )
    defaults.update(overrides)
    return PreEventConfig(**defaults)


def _multi_gate_config():
    return _base_config(
        expected_attendance=1000,
        entry_gates=[
            GateConfig("Entry A", 3.0, "entry"),
            GateConfig("Entry B", 3.0, "entry"),
        ],
        exit_gates=[
            GateConfig("Exit 1", 4.0, "exit"),
            GateConfig("Exit 2", 4.0, "exit"),
        ],
    )


# ── ScenarioType enum ──────────────────────────────────────────────────────

class TestScenarioType(unittest.TestCase):
    def test_all_types_exist(self):
        self.assertEqual(ScenarioType.ADDITIONAL_CROWD.value, "additional_crowd")
        self.assertEqual(ScenarioType.EXIT_UNAVAILABLE.value, "exit_unavailable")
        self.assertEqual(ScenarioType.CROWD_MOVEMENT.value, "crowd_movement")


# ── Scenario creation ──────────────────────────────────────────────────────

class TestScenarioCreation(unittest.TestCase):
    def test_additional_crowd_scenario(self):
        s = Scenario(
            id="s1", name="Surge", description="test",
            scenario_type=ScenarioType.ADDITIONAL_CROWD,
            parameters={"gate_id": "Entry A", "extra_count": 200},
        )
        self.assertEqual(s.scenario_type, ScenarioType.ADDITIONAL_CROWD)
        self.assertEqual(s.parameters["extra_count"], 200)

    def test_exit_unavailable_scenario(self):
        s = Scenario(
            id="s2", name="Exit blocked", description="test",
            scenario_type=ScenarioType.EXIT_UNAVAILABLE,
            parameters={"gate_id": "Exit 1"},
        )
        self.assertEqual(s.scenario_type, ScenarioType.EXIT_UNAVAILABLE)

    def test_crowd_movement_scenario(self):
        s = Scenario(
            id="s3", name="Redirect", description="test",
            scenario_type=ScenarioType.CROWD_MOVEMENT,
            parameters={
                "source_gate_id": "Entry A",
                "target_zone_id": "main_area",
                "redirect_start": 60.0,
                "redirect_end": 180.0,
                "extra_count": 100,
            },
        )
        self.assertEqual(s.scenario_type, ScenarioType.CROWD_MOVEMENT)


# ── Validation ─────────────────────────────────────────────────────────────

class TestValidation(unittest.TestCase):
    def test_additional_crowd_valid(self):
        s = Scenario("s1", "s", "d", ScenarioType.ADDITIONAL_CROWD,
                      {"gate_id": "Entry A", "extra_count": 50})
        self.assertEqual(validate_scenario(s, _base_config()), [])

    def test_additional_crowd_missing_gate(self):
        s = Scenario("s1", "s", "d", ScenarioType.ADDITIONAL_CROWD,
                      {"gate_id": "Nonexistent", "extra_count": 50})
        errs = validate_scenario(s, _base_config())
        self.assertTrue(any("not found" in e.lower() for e in errs))

    def test_additional_crowd_negative_count(self):
        s = Scenario("s1", "s", "d", ScenarioType.ADDITIONAL_CROWD,
                      {"gate_id": "Entry A", "extra_count": -10})
        errs = validate_scenario(s, _base_config())
        self.assertTrue(any("positive" in e.lower() for e in errs))

    def test_additional_crowd_zero_count(self):
        s = Scenario("s1", "s", "d", ScenarioType.ADDITIONAL_CROWD,
                      {"gate_id": "Entry A", "extra_count": 0})
        errs = validate_scenario(s, _base_config())
        self.assertTrue(any("positive" in e.lower() for e in errs))

    def test_exit_unavailable_valid(self):
        cfg = _multi_gate_config()
        s = Scenario("s1", "s", "d", ScenarioType.EXIT_UNAVAILABLE,
                      {"gate_id": "Exit 1"})
        self.assertEqual(validate_scenario(s, cfg), [])

    def test_exit_unavailable_missing_gate(self):
        s = Scenario("s1", "s", "d", ScenarioType.EXIT_UNAVAILABLE,
                      {"gate_id": "Nonexistent"})
        errs = validate_scenario(s, _base_config())
        self.assertTrue(any("not found" in e.lower() for e in errs))

    def test_exit_unavailable_last_exit(self):
        s = Scenario("s1", "s", "d", ScenarioType.EXIT_UNAVAILABLE,
                      {"gate_id": "Exit 1"})
        errs = validate_scenario(s, _base_config())
        self.assertTrue(any("only exit" in e.lower() for e in errs))

    def test_crowd_movement_valid(self):
        s = Scenario("s1", "s", "d", ScenarioType.CROWD_MOVEMENT,
                      {"source_gate_id": "Entry A", "target_zone_id": "bottleneck",
                       "redirect_start": 60.0, "redirect_end": 180.0,
                       "extra_count": 100})
        self.assertEqual(validate_scenario(s, _base_config()), [])

    def test_crowd_movement_missing_source(self):
        s = Scenario("s1", "s", "d", ScenarioType.CROWD_MOVEMENT,
                      {"source_gate_id": "", "target_zone_id": "bottleneck",
                       "redirect_start": 60.0, "redirect_end": 180.0,
                       "extra_count": 100})
        errs = validate_scenario(s, _base_config())
        self.assertTrue(any("source" in e.lower() for e in errs))

    def test_crowd_movement_missing_target(self):
        s = Scenario("s1", "s", "d", ScenarioType.CROWD_MOVEMENT,
                      {"source_gate_id": "Entry A", "target_zone_id": "",
                       "redirect_start": 60.0, "redirect_end": 180.0,
                       "extra_count": 100})
        errs = validate_scenario(s, _base_config())
        self.assertTrue(any("target" in e.lower() for e in errs))

    def test_crowd_movement_bad_time_window(self):
        s = Scenario("s1", "s", "d", ScenarioType.CROWD_MOVEMENT,
                      {"source_gate_id": "Entry A", "target_zone_id": "bottleneck",
                       "redirect_start": 200.0, "redirect_end": 100.0,
                       "extra_count": 100})
        errs = validate_scenario(s, _base_config())
        self.assertTrue(any("before" in e.lower() for e in errs))

    def test_crowd_movement_negative_count(self):
        s = Scenario("s1", "s", "d", ScenarioType.CROWD_MOVEMENT,
                      {"source_gate_id": "Entry A", "target_zone_id": "bottleneck",
                       "redirect_start": 60.0, "redirect_end": 180.0,
                       "extra_count": -5})
        errs = validate_scenario(s, _base_config())
        self.assertTrue(any("positive" in e.lower() for e in errs))


# ── apply_scenario ─────────────────────────────────────────────────────────

class TestApplyScenario(unittest.TestCase):
    def test_additional_crowd_clones_config(self):
        original = _base_config()
        original_attendance = original.expected_attendance
        s = Scenario("s1", "s", "d", ScenarioType.ADDITIONAL_CROWD,
                      {"gate_id": "Entry A", "extra_count": 200})
        new_cfg = apply_scenario(original, s)
        self.assertIsNot(new_cfg, original)
        self.assertEqual(original.expected_attendance, original_attendance)

    def test_additional_crowd_increases_attendance(self):
        cfg = _base_config(expected_attendance=500)
        s = Scenario("s1", "s", "d", ScenarioType.ADDITIONAL_CROWD,
                      {"gate_id": "Entry A", "extra_count": 200})
        new_cfg = apply_scenario(cfg, s)
        self.assertEqual(new_cfg.expected_attendance, 700)

    def test_additional_crowd_increases_gate_rate(self):
        cfg = _base_config()
        s = Scenario("s1", "s", "d", ScenarioType.ADDITIONAL_CROWD,
                      {"gate_id": "Entry A", "extra_count": 360})
        new_cfg = apply_scenario(cfg, s)
        self.assertAlmostEqual(new_cfg.entry_gates[0].capacity, 3.1, places=4)

    def test_exit_unavailable_removes_gate(self):
        cfg = _multi_gate_config()
        s = Scenario("s1", "s", "d", ScenarioType.EXIT_UNAVAILABLE,
                      {"gate_id": "Exit 1"})
        new_cfg = apply_scenario(cfg, s)
        exit_names = [g.name for g in new_cfg.exit_gates]
        self.assertNotIn("Exit 1", exit_names)
        self.assertIn("Exit 2", exit_names)

    def test_exit_unavailable_leaves_unchanged(self):
        cfg = _multi_gate_config()
        orig_exits = [g.name for g in cfg.exit_gates]
        s = Scenario("s1", "s", "d", ScenarioType.EXIT_UNAVAILABLE,
                      {"gate_id": "Exit 1"})
        _ = apply_scenario(cfg, s)
        self.assertEqual([g.name for g in cfg.exit_gates], orig_exits)

    def test_crowd_movement_increases_attendance(self):
        cfg = _base_config(expected_attendance=500)
        s = Scenario("s1", "s", "d", ScenarioType.CROWD_MOVEMENT,
                      {"source_gate_id": "Entry A", "target_zone_id": "bottleneck",
                       "redirect_start": 60.0, "redirect_end": 180.0,
                       "extra_count": 100})
        new_cfg = apply_scenario(cfg, s)
        self.assertEqual(new_cfg.expected_attendance, 600)

    def test_crowd_movement_increases_source_rate(self):
        cfg = _base_config()
        s = Scenario("s1", "s", "d", ScenarioType.CROWD_MOVEMENT,
                      {"source_gate_id": "Entry A", "target_zone_id": "bottleneck",
                       "redirect_start": 60.0, "redirect_end": 180.0,
                       "extra_count": 360})
        new_cfg = apply_scenario(cfg, s)
        self.assertAlmostEqual(new_cfg.entry_gates[0].capacity, 3.1, places=4)


# ── compute_max_agents ─────────────────────────────────────────────────────

class TestMaxAgents(unittest.TestCase):
    def test_default_config(self):
        cfg = _base_config(expected_attendance=500)
        self.assertEqual(compute_max_agents(cfg), 1000)

    def test_large_config(self):
        cfg = _base_config(expected_attendance=50000)
        self.assertEqual(compute_max_agents(cfg), 50500)


# ── compute_risk_status ────────────────────────────────────────────────────

class TestRiskStatus(unittest.TestCase):
    def test_low(self):
        self.assertEqual(compute_risk_status(0.01), "LOW")

    def test_medium_boundary(self):
        self.assertEqual(compute_risk_status(0.03), "MEDIUM")
        self.assertEqual(compute_risk_status(0.029), "LOW")

    def test_high_boundary(self):
        self.assertEqual(compute_risk_status(0.05), "HIGH")
        self.assertEqual(compute_risk_status(0.049), "MEDIUM")

    def test_critical_boundary(self):
        self.assertEqual(compute_risk_status(0.07), "CRITICAL")
        self.assertEqual(compute_risk_status(0.069), "HIGH")


# ── Engine integration ─────────────────────────────────────────────────────

class TestEngineIntegration(unittest.TestCase):
    def test_baseline_simulation_runs(self):
        cfg = _base_config(event_duration_s=10.0)
        venue = build_venue_from_config(cfg)
        hist, pop = run_simulation(venue, duration_s=10.0, seed=0)
        self.assertGreater(len(hist), 0)
        self.assertGreater(pop.n_spawned, 0)

    def test_max_agents_respected(self):
        cfg = _base_config(event_duration_s=60.0, expected_attendance=10)
        venue = build_venue_from_config(cfg)
        hist, pop = run_simulation(venue, duration_s=60.0, seed=0, max_agents=30)
        self.assertLessEqual(pop.n_spawned, 30)

    def test_max_agents_large(self):
        cfg = _base_config(event_duration_s=60.0, expected_attendance=10)
        venue = build_venue_from_config(cfg)
        hist, pop = run_simulation(venue, duration_s=60.0, seed=0, max_agents=200)
        self.assertGreater(len(hist), 0)

    def test_scenario_simulation_produces_result(self):
        cfg = _base_config(event_duration_s=10.0)
        s = Scenario("s1", "Test", "desc", ScenarioType.ADDITIONAL_CROWD,
                      {"gate_id": "Entry A", "extra_count": 50})
        result = run_scenario_simulation(cfg, s, seed=0)
        self.assertEqual(result.scenario_id, "s1")
        self.assertGreater(result.spawned_count, 0)
        self.assertGreater(result.peak_density, 0.0)
        self.assertIn(result.risk_status, ["LOW", "MEDIUM", "HIGH", "CRITICAL"])


# ── Waypoint overrides ─────────────────────────────────────────────────────

class TestWaypointOverrides(unittest.TestCase):
    def test_additional_crowd_no_overrides(self):
        cfg = _base_config()
        venue = build_venue_from_config(cfg)
        s = Scenario("s1", "s", "d", ScenarioType.ADDITIONAL_CROWD,
                      {"gate_id": "Entry A", "extra_count": 50})
        overrides = build_waypoint_overrides(venue, venue, s)
        self.assertIsNone(overrides)

    def test_exit_unavailable_no_overrides(self):
        cfg = _multi_gate_config()
        venue = build_venue_from_config(cfg)
        s = Scenario("s1", "s", "d", ScenarioType.EXIT_UNAVAILABLE,
                      {"gate_id": "Exit 1"})
        overrides = build_waypoint_overrides(venue, venue, s)
        self.assertIsNone(overrides)

    def test_crowd_movement_builds_overrides(self):
        cfg = _base_config()
        venue = build_venue_from_config(cfg)
        s = Scenario("s1", "s", "d", ScenarioType.CROWD_MOVEMENT,
                      {"source_gate_id": "Entry A", "target_zone_id": "bottleneck",
                       "redirect_start": 60.0, "redirect_end": 180.0,
                       "extra_count": 10})
        overrides = build_waypoint_overrides(venue, venue, s)
        self.assertIsNotNone(overrides)
        self.assertEqual(len(overrides), 1)
        start, end, target = overrides[0]
        self.assertAlmostEqual(start, 60.0)
        self.assertAlmostEqual(end, 180.0)
        self.assertEqual(len(target), 2)

    def test_crowd_movement_engine_redirects(self):
        cfg = _base_config(event_duration_s=20.0)
        venue = build_venue_from_config(cfg)
        overrides = [(5.0, 15.0, (5.0, 5.0))]
        hist, pop = run_simulation(
            venue, duration_s=20.0, seed=0,
            max_agents=600, waypoint_overrides=overrides,
        )
        self.assertGreater(len(hist), 0)
        self.assertGreater(pop.n_spawned, 0)

    def test_crowd_movement_engine_restores(self):
        cfg = _base_config(event_duration_s=20.0)
        venue = build_venue_from_config(cfg)
        overrides = [(5.0, 10.0, (1.0, 1.0))]
        hist, pop = run_simulation(
            venue, duration_s=20.0, seed=0,
            max_agents=600, waypoint_overrides=overrides,
        )
        self.assertGreater(len(hist), 0)


# ── Baseline immutability ──────────────────────────────────────────────────

class TestBaselineImmutability(unittest.TestCase):
    def test_additional_crowd_does_not_mutate_baseline(self):
        cfg = _base_config(expected_attendance=500)
        s = Scenario("s1", "s", "d", ScenarioType.ADDITIONAL_CROWD,
                      {"gate_id": "Entry A", "extra_count": 500})
        _ = apply_scenario(cfg, s)
        self.assertEqual(cfg.expected_attendance, 500)
        self.assertAlmostEqual(cfg.entry_gates[0].capacity, 3.0)

    def test_exit_unavailable_does_not_mutate_baseline(self):
        cfg = _multi_gate_config()
        n_exits = len(cfg.exit_gates)
        s = Scenario("s1", "s", "d", ScenarioType.EXIT_UNAVAILABLE,
                      {"gate_id": "Exit 1"})
        _ = apply_scenario(cfg, s)
        self.assertEqual(len(cfg.exit_gates), n_exits)

    def test_crowd_movement_does_not_mutate_baseline(self):
        cfg = _base_config(expected_attendance=500)
        s = Scenario("s1", "s", "d", ScenarioType.CROWD_MOVEMENT,
                      {"source_gate_id": "Entry A", "target_zone_id": "bottleneck",
                       "redirect_start": 60.0, "redirect_end": 180.0,
                       "extra_count": 500})
        _ = apply_scenario(cfg, s)
        self.assertEqual(cfg.expected_attendance, 500)


# ── Scenarios are independent ──────────────────────────────────────────────

class TestScenarioIndependence(unittest.TestCase):
    def test_two_scenarios_from_same_baseline(self):
        cfg = _base_config(event_duration_s=10.0)
        s1 = Scenario("s1", "A", "d", ScenarioType.ADDITIONAL_CROWD,
                       {"gate_id": "Entry A", "extra_count": 20})
        s2 = Scenario("s2", "B", "d", ScenarioType.ADDITIONAL_CROWD,
                       {"gate_id": "Entry A", "extra_count": 40})
        r1 = run_scenario_simulation(cfg, s1, seed=0)
        r2 = run_scenario_simulation(cfg, s2, seed=0)
        self.assertNotEqual(r1.scenario_id, r2.scenario_id)

    def test_baseline_unchanged_after_scenarios(self):
        cfg = _base_config(event_duration_s=10.0)
        orig_attendance = cfg.expected_attendance
        s = Scenario("s1", "s", "d", ScenarioType.ADDITIONAL_CROWD,
                      {"gate_id": "Entry A", "extra_count": 1000})
        _ = run_scenario_simulation(cfg, s, seed=0)
        self.assertEqual(cfg.expected_attendance, orig_attendance)


# ── extract_simulation_result ──────────────────────────────────────────────

class TestExtractResult(unittest.TestCase):
    def test_peak_density(self):
        cfg = _base_config(event_duration_s=10.0)
        venue = build_venue_from_config(cfg)
        hist, pop = run_simulation(venue, duration_s=10.0, seed=0)
        result = extract_simulation_result("x", "X", hist, pop)
        self.assertGreaterEqual(result.peak_density, 0.0)
        self.assertEqual(result.spawned_count, pop.n_spawned)
        self.assertEqual(result.exited_count, pop.n_exited)


if __name__ == "__main__":
    unittest.main()
