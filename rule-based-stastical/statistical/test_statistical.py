"""Run from shared root: python -m unittest discover -s statistical -p test_statistical.py -v"""

import json
import unittest

import numpy as np

from gaussian_model import GaussianNaiveBayes, MODEL_FEATURES
from statistical_detection import ACTIVITIES, StatisticalDecision, anomaly_flag, binary_anomaly_metrics, select_training_rows


def synthetic_model():
    samples = []
    labels = []
    for index, label in enumerate(ACTIVITIES):
        for offset in (-0.02, -0.01, 0, 0.01, 0.02):
            samples.append(np.full(len(MODEL_FEATURES), 1 + index * 2 + offset))
            labels.append(label)
    return GaussianNaiveBayes(ACTIVITIES).fit(np.array(samples), labels)


def feature_row(video, timestamp, value=1):
    return {"video": video, "time_seconds": timestamp, "features_ready": "1", "reason": "features ready",
            **{name: value for name in MODEL_FEATURES}}


class StatisticalTests(unittest.TestCase):
    def test_gaussian_class_likelihoods_discriminate_distributions(self):
        model = synthetic_model()
        for index, label in enumerate(ACTIVITIES):
            scores = model.probabilities(np.full(len(MODEL_FEATURES), 1 + index * 2))
            self.assertEqual(model.classes[np.argmax(scores)], label)
            self.assertAlmostEqual(float(scores.sum()), 1)

    def test_constant_training_features_do_not_produce_zero_variance(self):
        values = np.ones((12, len(MODEL_FEATURES)))
        labels = [label for label in ACTIVITIES for _ in range(3)]
        model = GaussianNaiveBayes(ACTIVITIES).fit(values, labels)
        self.assertTrue((model.variances > 0).all())
        np.testing.assert_allclose(model.probabilities(values[0]), np.full(4, 0.25))

    def test_missing_features_are_marginalized_without_filling_from_test_data(self):
        model = synthetic_model()
        partial = np.full(len(MODEL_FEATURES), 1.0)
        partial[:4] = np.nan
        self.assertIsNotNone(model.probabilities(partial))
        partial[4] = np.nan
        self.assertIsNone(model.probabilities(partial))

    def test_json_roundtrip_preserves_likelihoods(self):
        model = synthetic_model()
        restored = GaussianNaiveBayes.from_dict(json.loads(json.dumps(model.to_dict())))
        vector = np.full(len(MODEL_FEATURES), 3.0)
        np.testing.assert_array_equal(model.probabilities(vector), restored.probabilities(vector))

    def test_validation_originals_cannot_enter_training_selection(self):
        partitions = {"train.mp4": {"split": "development", "source_group": "a"},
                      "test.mp4": {"split": "test", "source_group": "b"}}
        segments = {key: [(0, 10, "inactive")] for key in partitions}
        rows = [feature_row("train.mp4", 3), feature_row("train.mp4", 4), feature_row("test.mp4", 5, 999)]
        values, labels, provenance = select_training_rows(rows, segments, partitions, 3, 0.5)
        self.assertEqual(len(values), 2)
        self.assertEqual(labels, ["inactive", "inactive"])
        self.assertEqual({row["video"] for row in provenance}, {"train.mp4"})
        self.assertFalse((values == 999).any())

    def test_training_context_must_not_cross_manual_action_boundary(self):
        partitions = {"a.mp4": {"split": "development", "source_group": "a"}}
        segments = {"a.mp4": [(0, 5, "inactive"), (5, 10, "active")]}
        rows = [feature_row("a.mp4", time) for time in (2.9, 3, 6, 8)]
        _, labels, provenance = select_training_rows(rows, segments, partitions, 3, 0.5)
        self.assertEqual(labels, ["inactive", "active"])
        self.assertEqual([row["time_seconds"] for row in provenance], [3, 8])

    def test_any_supported_class_can_be_anomalous(self):
        for label in ACTIVITIES:
            self.assertEqual(anomaly_flag(label, [label]), "true")
        self.assertEqual(anomaly_flag("walking", ["running", "inactive"]), "false")
        self.assertEqual(anomaly_flag("unknown", ["running"]), "unknown")
        self.assertEqual(anomaly_flag("running", []), "unconfigured")

    def test_statistical_decision_requires_persistence(self):
        decision = StatisticalDecision(synthetic_model(), 0.55, 0.3)
        first = decision.update(feature_row("misleading-running.mp4", 0, 1))
        second = decision.update(feature_row("misleading-running.mp4", 0.4, 1))
        self.assertEqual(first[0], "unknown")
        self.assertEqual(second[0], "inactive")

    def test_ambiguous_class_distribution_returns_unknown(self):
        values = np.ones((12, len(MODEL_FEATURES)))
        labels = [label for label in ACTIVITIES for _ in range(3)]
        model = GaussianNaiveBayes(ACTIVITIES).fit(values, labels)
        decision = StatisticalDecision(model, 0.55, 0)
        self.assertEqual(decision.update(feature_row("a.mp4", 5, 1))[0], "unknown")

    def test_binary_policy_metrics_include_abstentions_as_errors(self):
        confusion = np.zeros((4, 5))
        confusion[0, 1] = 10
        confusion[2, 3] = 2
        confusion[3, 2] = 3
        confusion[3, 3] = 4
        confusion[3, 4] = 1
        metrics, binary = binary_anomaly_metrics(confusion, ["running"])
        np.testing.assert_array_equal(binary, [[10, 2, 0], [3, 4, 1]])
        self.assertAlmostEqual(metrics["accuracy"], 0.7)
        self.assertAlmostEqual(metrics["precision"], 4 / 6)
        self.assertAlmostEqual(metrics["recall"], 0.5)


if __name__ == "__main__":
    unittest.main()
