import unittest

from backend.demo import run_canonical_demo


class CanonicalDemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first = run_canonical_demo()
        cls.second = run_canonical_demo()

    def test_demo_is_reproducible(self):
        self.assertEqual(self.first, self.second)

    def test_demo_starts_at_a_meaningful_high_risk_state(self):
        self.assertEqual(self.first["decision_timestamp_s"], 100.0)
        self.assertEqual(self.first["current_risk_state"], "HIGH")
        self.assertGreaterEqual(self.first["current_bottleneck_density"], 2.5)

    def test_demo_contains_only_evaluable_interventions(self):
        actions = [item["action"] for item in self.first["interventions"]]
        self.assertNotIn("OPEN_ALTERNATE_EXIT", actions)
        self.assertIn("NO_ACTION", actions)

    def test_demo_recommendation_is_consistent_with_ranked_results(self):
        actions = [item["action"] for item in self.first["interventions"]]
        self.assertEqual(self.first["recommended_intervention"], actions[0])
        self.assertGreater(self.first["comparison_vs_no_action"]["density_exposure_improvement_pct"], 0.0)


if __name__ == "__main__":
    unittest.main()
