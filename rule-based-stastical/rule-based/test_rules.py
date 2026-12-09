"""From the shared root: python -m unittest discover -s rule-based -p test_rules.py -v"""

import unittest
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluate_rules import metrics, score_rows
from rule_based_detection import ActivityRules, Rules, knee_cycle_features, pose_points


class DetectionTests(unittest.TestCase):
    def test_occluded_wrist_does_not_discard_visible_leg(self):
        landmarks = [SimpleNamespace(x=0.5, y=0.5, visibility=0.95, presence=0.95)
                     for _ in range(33)]
        landmarks[15].visibility = 0.1
        points = pose_points(landmarks, 640, 480, 0.65)
        self.assertIsNotNone(points)
        self.assertTrue(np.isnan(points[15]).all())
        self.assertTrue(np.isfinite(points[[23, 25, 27]]).all())

    def test_cropped_feet_are_not_accepted(self):
        landmarks = [SimpleNamespace(x=0.5, y=0.5, visibility=0.95, presence=0.95)
                     for _ in range(33)]
        landmarks[27].y = 1.2
        self.assertIsNone(pose_points(landmarks, 640, 480, 0.65))

    def test_jitter_during_static_knee_hold_is_not_steps(self):
        times = np.arange(0, 3, 1 / 12)
        knee = 80 + 3 * np.sin(times * 20)
        _, _, cadence = knee_cycle_features(knee, times)
        self.assertEqual(cadence, 0)

    def test_repeated_knee_cycles_are_detected(self):
        times = np.arange(0, 3, 1 / 24)
        knee = 140 + 35 * np.cos(2 * np.pi * times)
        _, excursion, cadence = knee_cycle_features(knee, times)
        self.assertGreater(excursion, 40)
        self.assertAlmostEqual(cadence, 2, delta=0.25)

    def test_temporary_pose_gap_preserves_context_but_long_gap_clears(self):
        detector = ActivityRules(Rules())
        detector.samples.append((1.0, None))
        detector.missing(1.2)
        self.assertEqual(len(detector.samples), 1)
        detector.missing(1.5)
        self.assertEqual(len(detector.samples), 0)

    def test_waving_arms_does_not_count_as_running(self):
        features = dict(upper_speed=1, upper_excursion=0.6, leg_speed=0.02,
                        step_cadence=0, knee_angle=170, knee_excursion=3,
                        ankle_excursion=0.02, foot_image_excursion=0.02,
                        recent_upper_speed=1, recent_leg_speed=0.02,
                        arm_angle=90, hip_displacement=0.05)
        label, _ = ActivityRules(Rules()).decide(features)
        self.assertEqual(label, "active")

    def test_planted_support_foot_prevents_running_label_for_knee_exercise(self):
        features = dict(upper_speed=0.4, upper_excursion=0.5, leg_speed=1,
                        step_cadence=2, knee_angle=70, knee_excursion=60,
                        ankle_excursion=0.8, foot_image_excursion=0.03,
                        recent_upper_speed=0.4, recent_leg_speed=1,
                        arm_angle=90, hip_displacement=0.1)
        label, _ = ActivityRules(Rules()).decide(features)
        self.assertEqual(label, "active")

    def test_unknown_predictions_reduce_accuracy_and_recall(self):
        rows = [{"time_seconds": "0", "action": "walking"},
                {"time_seconds": "1", "action": "unknown"}]
        confusion, excluded = score_rows(rows, [(0, 2, "walking")], 1)
        result = metrics(confusion)
        self.assertEqual(excluded, 0)
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["per_class"]["walking"]["recall"], 0.5)


if __name__ == "__main__":
    unittest.main()
