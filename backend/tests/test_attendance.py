import unittest

import numpy as np

from backend.demo import run_canonical_demo, run_demo
from backend.prevention.engine import build_dangerous_snapshot, recommend_intervention
from backend.simulation.engine import create_initial_snapshot, simulate_from_snapshot
from backend.simulation.scenario import build_default_scenario


class InitialAttendanceTests(unittest.TestCase):
    def test_omitted_attendance_matches_explicit_zero(self):
        omitted = create_initial_snapshot(build_default_scenario(), seed=7)
        explicit_zero = create_initial_snapshot(
            build_default_scenario(), seed=7, initial_attendance=0
        )
        self.assertEqual(len(omitted.population.active), len(explicit_zero.population.active))
        self.assertEqual(omitted.population.n_spawned, 0)
        self.assertTrue(np.array_equal(omitted.population.positions, explicit_zero.population.positions))
        self.assertEqual(omitted.rng_state, explicit_zero.rng_state)

    def test_requested_attendance_creates_existing_agents(self):
        snapshot = create_initial_snapshot(
            build_default_scenario(), seed=2, initial_attendance=17
        )
        self.assertEqual(snapshot.population.n_spawned, 17)
        self.assertEqual(int(snapshot.population.active.sum()), 17)
        self.assertEqual(snapshot.population.n_exited, 0)
        self.assertTrue(np.all(snapshot.population.route_index[:17] == 0))

    def test_zero_attendance_works(self):
        snapshot = create_initial_snapshot(
            build_default_scenario(), seed=2, initial_attendance=0
        )
        self.assertEqual(snapshot.population.n_spawned, 0)
        self.assertFalse(snapshot.population.active.any())

    def test_same_attendance_and_seed_are_reproducible(self):
        first = create_initial_snapshot(build_default_scenario(), seed=4, initial_attendance=24)
        second = create_initial_snapshot(build_default_scenario(), seed=4, initial_attendance=24)
        self.assertTrue(np.array_equal(first.population.positions, second.population.positions))
        self.assertTrue(np.array_equal(first.population.desired_speed, second.population.desired_speed))
        self.assertTrue(np.array_equal(first.population.waypoints, second.population.waypoints))
        self.assertEqual(first.rng_state, second.rng_state)

    def test_attendance_changes_the_simulated_response(self):
        no_attendance_history, _ = simulate_from_snapshot(
            create_initial_snapshot(build_default_scenario(), seed=0), duration_s=20.0
        )
        attendance_history, _ = simulate_from_snapshot(
            create_initial_snapshot(build_default_scenario(), seed=0, initial_attendance=40),
            duration_s=20.0,
        )
        self.assertNotEqual(
            no_attendance_history[-1].zone_counts,
            attendance_history[-1].zone_counts,
        )

    def test_attendance_population_is_conserved(self):
        _, final_snapshot = simulate_from_snapshot(
            create_initial_snapshot(build_default_scenario(), seed=5, initial_attendance=40),
            duration_s=20.0,
        )
        population = final_snapshot.population
        self.assertEqual(population.n_spawned, int(population.active.sum()) + population.n_exited)

    def test_prevention_engine_accepts_attendance_snapshot(self):
        state, snapshot = build_dangerous_snapshot(
            build_default_scenario(), seed=0, initial_attendance=40
        )
        recommendation = recommend_intervention(state, snapshot, horizon_s=1.0)
        self.assertTrue(recommendation.recommended_action)

    def test_canonical_demo_is_unchanged_at_zero_attendance(self):
        self.assertEqual(run_canonical_demo(), run_demo(initial_attendance=0))


if __name__ == "__main__":
    unittest.main()
