import unittest

from backend.prevention.engine import recommend_intervention
from backend.prevention.interventions import NO_ACTION, OPEN_ALTERNATE_EXIT, apply
from backend.simulation.engine import compute_crowd_state, create_initial_snapshot, simulate_from_snapshot
from backend.simulation.scenario import build_default_scenario


class PreventionEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snapshot = create_initial_snapshot(build_default_scenario(), seed=0)
        cls.snapshot.timestamp = 100.0
        for gate in cls.snapshot.venue.gates.values():
            gate.spawn_rate_schedule = [(0.0, 0.0)]

        # A compact, explicitly dangerous state makes the branch-isolation tests fast.
        pop = cls.snapshot.population
        for index in range(40):
            pop.active[index] = True
            pop.positions[index] = (19.0 + (index % 4) * 0.5, 13.0 + (index // 4) * 0.35)
            pop.velocities[index] = (0.0, 0.0)
            pop.desired_speed[index] = 1.3
            pop.waypoints[index] = ((20.0, 15.0), (20.0, 3.0))
        pop.n_spawned = 40
        cls.state = compute_crowd_state(pop, cls.snapshot.venue, cls.snapshot.timestamp)
        cls.recommendation = recommend_intervention(cls.state, cls.snapshot, horizon_s=10.0)

    def test_all_candidates_start_from_same_snapshot(self):
        fingerprints = {
            result.start_state_fingerprint for result in self.recommendation.ranked_alternatives
        }
        self.assertEqual(len(fingerprints), 1)

    def test_no_action_is_evaluated(self):
        actions = [result.intervention.action for result in self.recommendation.ranked_alternatives]
        self.assertIn(NO_ACTION.action, actions)

    def test_outcomes_are_comparable(self):
        for result in self.recommendation.ranked_alternatives:
            if result.status != "EVALUATED":
                continue
            self.assertGreaterEqual(result.metrics.peak_bottleneck_density, 0.0)
            self.assertGreaterEqual(result.metrics.final_bottleneck_occupancy, 0)
            self.assertGreaterEqual(result.metrics.exits_during_horizon, 0)

    def test_ranking_is_deterministic(self):
        repeat = recommend_intervention(self.state, self.snapshot, horizon_s=10.0)
        self.assertEqual(self.recommendation.recommended_action, repeat.recommended_action)
        self.assertEqual(
            [result.ranking_key for result in self.recommendation.ranked_alternatives],
            [result.ranking_key for result in repeat.ranked_alternatives],
        )

    def test_recommendation_follows_stated_scoring_rule(self):
        winner = min(
            (result for result in self.recommendation.ranked_alternatives if result.status == "EVALUATED"),
            key=lambda result: result.ranking_key,
        )
        self.assertEqual(self.recommendation.recommended_action, winner.intervention.action)

    def test_forecast_history_covers_full_requested_horizon(self):
        history, final_snapshot = simulate_from_snapshot(self.snapshot, duration_s=40.0)
        self.assertEqual(history[0].timestamp, self.snapshot.timestamp + 1.0)
        self.assertEqual(history[-1].timestamp, self.snapshot.timestamp + 40.0)
        self.assertEqual(final_snapshot.timestamp, self.snapshot.timestamp + 40.0)

    def test_metrics_distinguish_current_and_future_peak(self):
        result = next(
            result for result in self.recommendation.ranked_alternatives
            if result.intervention.action == NO_ACTION.action
        )
        metrics = result.metrics
        self.assertEqual(metrics.current_density, self.state.zone_densities["bottleneck"])
        self.assertGreaterEqual(metrics.peak_bottleneck_density, metrics.current_density)
        self.assertGreaterEqual(metrics.peak_bottleneck_density, metrics.post_decision_peak_density)

    def test_inconsistent_state_and_snapshot_are_rejected(self):
        inconsistent = compute_crowd_state(
            self.snapshot.population, self.snapshot.venue, self.snapshot.timestamp + 1.0
        )
        with self.assertRaisesRegex(ValueError, "timestamp"):
            recommend_intervention(inconsistent, self.snapshot, horizon_s=1.0)

    def test_no_action_wins_a_genuine_evaluated_tie(self):
        self.assertEqual(self.recommendation.recommended_action, NO_ACTION.action)

    def test_alternate_exit_is_evaluable_and_changes_route_outcome(self):
        alternate = next(
            result for result in self.recommendation.ranked_alternatives
            if result.intervention.action == OPEN_ALTERNATE_EXIT.action
        )
        no_action = next(
            result for result in self.recommendation.ranked_alternatives
            if result.intervention.action == NO_ACTION.action
        )
        self.assertEqual(alternate.status, "EVALUATED")
        self.assertIsNotNone(alternate.metrics)
        self.assertNotEqual(alternate.metrics.exits_during_horizon, no_action.metrics.exits_during_horizon)
        self.assertLessEqual(
            abs(alternate.metrics.post_decision_peak_density - no_action.metrics.post_decision_peak_density),
            0.25,
        )

    def test_alternate_exit_preserves_population_conservation(self):
        branch = self.snapshot.clone()
        apply(OPEN_ALTERNATE_EXIT, branch)
        _, final = simulate_from_snapshot(branch, duration_s=10.0)
        self.assertEqual(
            final.population.n_spawned,
            int(final.population.active.sum()) + final.population.n_exited,
        )

    def test_alternate_exit_is_deterministic(self):
        repeat = recommend_intervention(self.state, self.snapshot, horizon_s=10.0)
        first = next(r for r in self.recommendation.ranked_alternatives if r.intervention.action == OPEN_ALTERNATE_EXIT.action)
        second = next(r for r in repeat.ranked_alternatives if r.intervention.action == OPEN_ALTERNATE_EXIT.action)
        self.assertEqual(first.metrics, second.metrics)


if __name__ == "__main__":
    unittest.main()
