import unittest

import numpy as np

from backend.simulation.engine import Population, compute_crowd_state, run_simulation
from backend.simulation.models import Zone
from backend.simulation.scenario import (
    NOMINAL_BOTTLENECK_CAPACITY,
    build_default_scenario,
)


class SimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.venue = build_default_scenario()
        cls.history, cls.population = run_simulation(cls.venue, seed=0)

    def test_population_conservation(self):
        self.assertEqual(
            self.population.n_spawned,
            int(self.population.active.sum()) + self.population.n_exited,
        )

    def test_reproducible_output(self):
        repeat_history, repeat_population = run_simulation(build_default_scenario(), seed=0)
        self.assertEqual(self.population.n_spawned, repeat_population.n_spawned)
        self.assertEqual(self.population.n_exited, repeat_population.n_exited)
        self.assertEqual(len(self.history), len(repeat_history))
        for first, second in zip(self.history, repeat_history):
            self.assertEqual(first.timestamp, second.timestamp)
            self.assertEqual(first.zone_counts, second.zone_counts)
            self.assertEqual(first.zone_densities, second.zone_densities)
            self.assertEqual(first.zone_inflow, second.zone_inflow)
            self.assertEqual(first.zone_outflow, second.zone_outflow)

    def test_density_calculation(self):
        pop = Population(max_agents=2)
        pop.active[:] = True
        pop.positions[:] = ((19.0, 14.0), (21.0, 16.0))
        pop.velocities[:] = ((1.0, 0.0), (0.0, 2.0))
        state = compute_crowd_state(pop, self.venue, t=0.0)
        self.assertEqual(state.zone_counts["bottleneck"], 2)
        self.assertAlmostEqual(state.zone_densities["bottleneck"], 2 / 16)
        self.assertAlmostEqual(state.zone_velocities["bottleneck"], 1.5)
        self.assertEqual(state.zone_inflow["bottleneck"], 0.0)
        self.assertEqual(state.zone_outflow["bottleneck"], 0.0)

    def test_documented_bottleneck_capacity_is_exceeded_by_surge(self):
        surge_rate = sum(gate.current_rate(60.0) for gate in self.venue.gates.values())
        self.assertEqual(NOMINAL_BOTTLENECK_CAPACITY, 3.0)
        self.assertGreater(surge_rate, NOMINAL_BOTTLENECK_CAPACITY)

    def test_threshold_detection(self):
        high = next(state for state in self.history if state.zone_densities["bottleneck"] >= 2.5)
        critical = next(state for state in self.history if state.zone_densities["bottleneck"] >= 4.0)
        self.assertGreaterEqual(high.timestamp, 60.0)
        self.assertLess(high.timestamp, critical.timestamp)
        self.assertGreaterEqual(critical.timestamp, 150.0)
        self.assertLessEqual(critical.timestamp, 180.0)

    def test_agent_moves_toward_waypoint(self):
        pop = Population(max_agents=1)
        pop.spawn((0.0, 0.0), ((10.0, 0.0), (20.0, 0.0)), desired_speed=1.3)
        before_distance = np.linalg.norm(pop.positions[0] - np.array((10.0, 0.0)))
        pop.step()
        after_distance = np.linalg.norm(pop.positions[0] - np.array((10.0, 0.0)))
        self.assertGreater(pop.positions[0, 0], 0.0)
        self.assertLess(after_distance, before_distance)


if __name__ == "__main__":
    unittest.main()
