import unittest

from backend.prevention.engine import build_dangerous_snapshot, recommend_intervention
from backend.prevention.interventions import NO_ACTION
from backend.simulation.scenario import build_default_scenario


class PreventionEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state, cls.snapshot = build_dangerous_snapshot(
            build_default_scenario(), decision_time_s=100.0, seed=0
        )
        cls.recommendation = recommend_intervention(cls.state, cls.snapshot, horizon_s=40.0)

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
            self.assertGreaterEqual(result.metrics.peak_bottleneck_density, 0.0)
            self.assertGreaterEqual(result.metrics.final_bottleneck_occupancy, 0)
            self.assertGreaterEqual(result.metrics.exits_during_horizon, 0)

    def test_ranking_is_deterministic(self):
        repeat = recommend_intervention(self.state, self.snapshot, horizon_s=40.0)
        self.assertEqual(self.recommendation.recommended_action, repeat.recommended_action)
        self.assertEqual(
            [result.ranking_key for result in self.recommendation.ranked_alternatives],
            [result.ranking_key for result in repeat.ranked_alternatives],
        )

    def test_recommendation_follows_stated_scoring_rule(self):
        winner = min(self.recommendation.ranked_alternatives, key=lambda result: result.ranking_key)
        self.assertEqual(self.recommendation.recommended_action, winner.intervention.action)


if __name__ == "__main__":
    unittest.main()
