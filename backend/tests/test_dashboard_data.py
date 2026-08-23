import unittest

from backend.dashboard_data import (
    build_detection_data,
    build_canonical_dashboard_data,
    build_canonical_detection_data,
)


class DashboardDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = build_canonical_dashboard_data()

    def test_adapter_uses_canonical_high_risk_demo(self):
        demo = self.data["demo"]
        self.assertEqual(demo["decision_timestamp_s"], 100.0)
        self.assertEqual(demo["current_risk_state"], "HIGH")
        self.assertEqual(demo["current_bottleneck_density"], 3.4375)

    def test_detection_stage_exposes_no_intervention_results(self):
        detection = build_canonical_detection_data()
        self.assertEqual(detection["decision_timestamp_s"], 100.0)
        self.assertEqual(detection["current_risk_state"], "HIGH")
        self.assertNotIn("interventions", detection)
        self.assertEqual(detection["current_bottleneck_density"], 3.4375)

    def test_adapter_includes_evaluable_alternate_exit(self):
        actions = [item["action"] for item in self.data["comparisons"]]
        self.assertIn("OPEN_ALTERNATE_EXIT", actions)
        self.assertIsNone(self.data["unavailable_note"])

    def test_adapter_marks_canonical_recommendation(self):
        winner = next(item for item in self.data["comparisons"] if item["recommended"])
        self.assertEqual(winner["action"], "REDIRECT_GATE_B_TO_GATE_C")
        self.assertGreater(self.data["demo"]["comparison_vs_no_action"]["density_exposure_improvement_pct"], 0.0)

    def test_adapter_accepts_initial_attendance(self):
        detection = build_detection_data(initial_attendance=40)
        self.assertEqual(detection["initial_attendance"], 40)
        self.assertEqual(detection["decision_timestamp_s"], 100.0)


if __name__ == "__main__":
    unittest.main()
