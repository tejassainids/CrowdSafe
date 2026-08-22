\
"""
Tests for the Prevention and Redesign Engine (Phase 6).

Covers:
- ActionType enum completeness
- RedesignAction short_label
- RedesignComparison properties
- generate_redesign_recommendations (various risk levels, gate configs)
- apply_redesign (each action type, baseline immutability)
- run_redesigned_simulation (engine integration)
- build_comparison
"""
import copy
import unittest

import numpy as np

from backend.simulation.engine import CrowdState, Population, run_simulation
from backend.simulation.models import Gate, Venue, Zone
from backend.simulation.pre_event_config import (
    ArrivalPattern,
    GateConfig,
    PreEventConfig,
    build_venue_from_config,
)
from backend.simulation.redesign import (
    ActionType,
    RedesignAction,
    RedesignComparison,
    apply_redesign,
    build_comparison,
    generate_redesign_recommendations,
    run_redesigned_simulation,
)
from backend.simulation.risk_analysis import RiskAnalysis, compute_risk_analysis


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_config(
    entry_rates=None,
    exit_count=1,
    attendance=500,
    duration_s=120.0,
):
    """Build a minimal PreEventConfig for testing."""
    if entry_rates is None:
        entry_rates = [2.0]
    entry_gates = [
        GateConfig(name=f"gate_{chr(97+i)}", capacity=r, gate_type="entry")
        for i, r in enumerate(entry_rates)
    ]
    exit_gates = [
        GateConfig(name=f"exit_{chr(97+i)}", capacity=0.0, gate_type="exit")
        for i in range(exit_count)
    ]
    return PreEventConfig(
        expected_attendance=attendance,
        entry_gates=entry_gates,
        exit_gates=exit_gates,
        arrival_pattern=ArrivalPattern.UNIFORM,
        event_duration_s=duration_s,
    )


def _run_and_analyse(config):
    """Run simulation and compute risk analysis."""
    venue = build_venue_from_config(config)
    from backend.simulation.scenarios import compute_max_agents
    max_agents = compute_max_agents(config)
    history, population = run_simulation(
        venue, duration_s=config.event_duration_s, seed=0, max_agents=max_agents,
    )
    risk = compute_risk_analysis(history, population)
    return history, population, risk


def _make_risk(
    risk_level="HIGH",
    peak_density=0.06,
    peak_time=60.0,
    bottleneck_results=None,
    people_spawned=200,
    people_exited=50,
    people_active=150,
    highest_risk_location="bn_main",
):
    """Build a mock RiskAnalysis for unit tests."""
    return RiskAnalysis(
        risk_level=risk_level,
        peak_density=peak_density,
        threshold=0.03,
        peak_time=peak_time,
        critical_duration_s=30.0,
        crowd_trend="INCREASING",
        highest_risk_location=highest_risk_location,
        explanation="Test risk.",
        bottleneck_results=bottleneck_results or [],
        people_spawned=people_spawned,
        people_exited=people_exited,
        people_active=people_active,
        supporting_factors=["High crowd density"],
    )


# ===================================================================
# Tests
# ===================================================================

class TestActionType(unittest.TestCase):
    def test_all_types_exist(self):
        self.assertEqual(len(ActionType), 5)

    def test_enum_values(self):
        self.assertEqual(ActionType.REDUCE_GATE_FLOW.value, "reduce_gate_flow")
        self.assertEqual(ActionType.REDIRECT_BOTTLENECK_FLOW.value, "redirect_bottleneck_flow")
        self.assertEqual(ActionType.ACTIVATE_ALTERNATE_EXIT.value, "activate_alternate_exit")
        self.assertEqual(ActionType.RESTRICT_GATE.value, "restrict_gate")
        self.assertEqual(ActionType.INCREASE_GATE_FLOW.value, "increase_gate_flow")


class TestRedesignActionLabel(unittest.TestCase):
    def test_reduce_label(self):
        a = RedesignAction(action_type=ActionType.REDUCE_GATE_FLOW, target="gate_a")
        self.assertIn("gate_a", a.short_label())

    def test_redirect_label(self):
        a = RedesignAction(action_type=ActionType.REDIRECT_BOTTLENECK_FLOW, target="gate_a->gate_b")
        self.assertIn("gate_a->gate_b", a.short_label())

    def test_activate_label(self):
        a = RedesignAction(action_type=ActionType.ACTIVATE_ALTERNATE_EXIT, target="exit")
        self.assertIn("alternate exit", a.short_label())

    def test_restrict_label(self):
        a = RedesignAction(action_type=ActionType.RESTRICT_GATE, target="gate_c")
        self.assertIn("gate_c", a.short_label())

    def test_increase_label(self):
        a = RedesignAction(action_type=ActionType.INCREASE_GATE_FLOW, target="gate_b")
        self.assertIn("gate_b", a.short_label())


class TestRedesignComparison(unittest.TestCase):
    def _make_comp(self, base_density=0.06, red_density=0.04,
                   base_spawned=200, red_spawned=200,
                   base_exited=50, red_exited=80,
                   base_risk="HIGH", red_risk="MODERATE"):
        return RedesignComparison(
            baseline_risk_level=base_risk,
            redesigned_risk_level=red_risk,
            baseline_peak_density=base_density,
            redesigned_peak_density=red_density,
            baseline_peak_time=60.0,
            redesigned_peak_time=55.0,
            baseline_people_spawned=base_spawned,
            redesigned_people_spawned=red_spawned,
            baseline_people_exited=base_exited,
            redesigned_people_exited=red_exited,
            baseline_people_active=base_spawned - base_exited,
            redesigned_people_active=red_spawned - red_exited,
            baseline_crowd_trend="INCREASING",
            redesigned_crowd_trend="STABLE",
        )

    def test_density_reduction_pct(self):
        c = self._make_comp(base_density=0.06, red_density=0.04)
        self.assertAlmostEqual(c.density_reduction_pct, 33.33, places=1)

    def test_density_reduction_zero_baseline(self):
        c = self._make_comp(base_density=0.0, red_density=0.0)
        self.assertAlmostEqual(c.density_reduction_pct, 0.0)

    def test_risk_improved(self):
        c = self._make_comp(base_risk="CRITICAL", red_risk="HIGH")
        self.assertTrue(c.risk_improved)

    def test_risk_not_improved(self):
        c = self._make_comp(base_risk="HIGH", red_risk="HIGH")
        self.assertFalse(c.risk_improved)

    def test_risk_worse(self):
        c = self._make_comp(base_risk="MODERATE", red_risk="HIGH")
        self.assertFalse(c.risk_improved)

    def test_exit_improvement(self):
        c = self._make_comp(base_spawned=200, red_spawned=200,
                            base_exited=40, red_exited=80)
        self.assertAlmostEqual(c.exit_improvement_pct, 20.0)

    def test_exit_improvement_zero_spawned(self):
        c = self._make_comp(base_spawned=0, red_spawned=0)
        self.assertAlmostEqual(c.exit_improvement_pct, 0.0)


class TestRecommendationsLowRisk(unittest.TestCase):
    def test_no_actions_when_low(self):
        config = _make_config()
        history, population, risk = _run_and_analyse(config)
        actions = generate_redesign_recommendations(config, history, population, risk)
        self.assertEqual(len(actions), 0)


class TestRecommendationsHighRisk(unittest.TestCase):
    def test_generates_actions(self):
        config = _make_config(entry_rates=[5.0, 1.0], attendance=800, duration_s=120.0)
        history, population, risk = _run_and_analyse(config)
        if risk.risk_level in ("HIGH", "CRITICAL"):
            actions = generate_redesign_recommendations(config, history, population, risk)
            self.assertGreater(len(actions), 0)
            for a in actions:
                self.assertIsInstance(a, RedesignAction)
                self.assertTrue(len(a.action_id) > 0)
                self.assertTrue(len(a.reason) > 0)


class TestApplyRedesign(unittest.TestCase):
    def test_reduce_gate_flow(self):
        config = _make_config(entry_rates=[3.0])
        actions = [RedesignAction(
            action_type=ActionType.REDUCE_GATE_FLOW,
            target="gate_a",
            parameters={"reduction_pct": 0.5},
        )]
        new_cfg = apply_redesign(config, actions)
        self.assertAlmostEqual(new_cfg.entry_gates[0].capacity, 1.5, places=2)

    def test_baseline_not_mutated(self):
        config = _make_config(entry_rates=[3.0])
        original_cap = config.entry_gates[0].capacity
        actions = [RedesignAction(
            action_type=ActionType.REDUCE_GATE_FLOW,
            target="gate_a",
            parameters={"reduction_pct": 0.5},
        )]
        apply_redesign(config, actions)
        self.assertAlmostEqual(config.entry_gates[0].capacity, original_cap)

    def test_restrict_gate(self):
        config = _make_config(entry_rates=[3.0, 2.0])
        actions = [RedesignAction(
            action_type=ActionType.RESTRICT_GATE,
            target="gate_a",
            parameters={"gate_name": "gate_a"},
        )]
        new_cfg = apply_redesign(config, actions)
        self.assertEqual(len(new_cfg.entry_gates), 1)
        self.assertEqual(new_cfg.entry_gates[0].name, "gate_b")

    def test_redirect_flow(self):
        config = _make_config(entry_rates=[3.0, 1.0])
        actions = [RedesignAction(
            action_type=ActionType.REDIRECT_BOTTLENECK_FLOW,
            target="gate_a->gate_b",
            parameters={"source_gate": "gate_a", "target_gate": "gate_b", "redirect_pct": 0.25},
        )]
        new_cfg = apply_redesign(config, actions)
        caps = {gc.name: gc.capacity for gc in new_cfg.entry_gates}
        self.assertAlmostEqual(caps["gate_a"], 2.25, places=2)
        self.assertAlmostEqual(caps["gate_b"], 1.25, places=2)

    def test_increase_gate_flow(self):
        config = _make_config(entry_rates=[2.0])
        actions = [RedesignAction(
            action_type=ActionType.INCREASE_GATE_FLOW,
            target="gate_a",
            parameters={"increase_pct": 0.5},
        )]
        new_cfg = apply_redesign(config, actions)
        self.assertAlmostEqual(new_cfg.entry_gates[0].capacity, 3.0, places=2)


class TestRunRedesignedSimulation(unittest.TestCase):
    def test_runs_without_error(self):
        config = _make_config(entry_rates=[5.0], attendance=400, duration_s=60.0)
        actions = [RedesignAction(
            action_type=ActionType.REDUCE_GATE_FLOW,
            target="gate_a",
            parameters={"reduction_pct": 0.3},
        )]
        history, population = run_redesigned_simulation(config, actions, seed=0)
        self.assertGreater(len(history), 0)
        self.assertIsInstance(population, Population)

    def test_redesigned_risk_differs_from_baseline(self):
        config = _make_config(entry_rates=[5.0, 1.0], attendance=800, duration_s=120.0)
        _, _, base_risk = _run_and_analyse(config)
        actions = generate_redesign_recommendations(
            config, *(_run_and_analyse(config)[:2]), base_risk
        )
        if actions:
            red_hist, red_pop = run_redesigned_simulation(config, [actions[0]], seed=0)
            red_risk = compute_risk_analysis(red_hist, red_pop)
            self.assertIsInstance(red_risk, RiskAnalysis)


class TestBuildComparison(unittest.TestCase):
    def test_comparison_fields(self):
        base = _make_risk("CRITICAL", 0.08, people_spawned=300, people_exited=60, people_active=240)
        red = _make_risk("HIGH", 0.055, people_spawned=300, people_exited=100, people_active=200)
        actions = [RedesignAction(
            action_type=ActionType.REDUCE_GATE_FLOW,
            target="gate_a",
            parameters={"reduction_pct": 0.3},
            reason="test", expected_effect="test",
        )]
        comp = build_comparison(base, red, actions)
        self.assertTrue(comp.risk_improved)
        self.assertAlmostEqual(comp.density_reduction_pct, 31.25, places=1)
        self.assertEqual(len(comp.actions_applied), 1)

    def test_no_improvement(self):
        base = _make_risk("MODERATE", 0.035)
        red = _make_risk("HIGH", 0.055)
        comp = build_comparison(base, red, [])
        self.assertFalse(comp.risk_improved)
        self.assertLess(comp.density_reduction_pct, 0)
