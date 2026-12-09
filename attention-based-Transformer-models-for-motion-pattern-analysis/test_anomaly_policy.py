import argparse
import csv
import tempfile
import unittest
from pathlib import Path

from anomaly_policy import ACTIVITIES, add_policy_argument, anomaly_status, save_predictions


class AnomalyPolicyTests(unittest.TestCase):
    def test_every_supported_class_can_be_anomalous(self):
        for activity in ACTIVITIES:
            self.assertEqual(anomaly_status(activity, [activity]), "Anomaly")

    def test_multiple_categories_and_normal_class(self):
        policy = ["JumpingJack", "JumpRope"]
        self.assertEqual(anomaly_status("JumpRope", policy), "Anomaly")
        self.assertEqual(anomaly_status("TaiChi", policy), "Normal")

    def test_missing_policy_is_not_implicitly_normal(self):
        self.assertEqual(anomaly_status("JumpingJack", []), "Unconfigured")

    def test_unknown_class_is_not_normal(self):
        self.assertEqual(anomaly_status("unseen", ["JumpRope"]), "Unknown")

    def test_invalid_policy_is_rejected(self):
        with self.assertRaises(ValueError):
            anomaly_status("TaiChi", ["Running"])

    def test_cli_accepts_multiple_supported_categories(self):
        parser = argparse.ArgumentParser()
        add_policy_argument(parser)
        args = parser.parse_args(["--anomalies", "JumpingJack", "JumpRope"])
        self.assertEqual(args.anomalies, ["JumpingJack", "JumpRope"])

    def test_saved_flag_uses_prediction_not_truth(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "predictions.csv"
            save_predictions(path, [0, 5], [5, 0], ["JumpingJack"])
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["predicted_status"], "Anomaly")
            self.assertEqual(rows[0]["true_status"], "Normal")
            self.assertEqual(rows[1]["predicted_status"], "Normal")
            self.assertEqual(rows[1]["true_status"], "Anomaly")


if __name__ == "__main__":
    unittest.main()
