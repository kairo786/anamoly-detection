"""Shared pose validation, movement features and skeleton overlay.

This module contains no handwritten activity-classification decisions.
Both rule-based and statistical approaches can use the same observations.
"""

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

ACTIVITIES = ("inactive", "active", "walking", "running")

REQUIRED_JOINTS = (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)

FEATURE_NAMES = ("upper_speed", "upper_excursion", "leg_speed", "step_cadence",
                 "knee_angle", "knee_excursion", "ankle_excursion", "foot_image_excursion",
                 "recent_upper_speed", "recent_leg_speed", "arm_angle", "hip_displacement")

CONNECTIONS = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
               (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
               (24, 26), (26, 28), (27, 29), (29, 31), (28, 30), (30, 32))


@dataclass
class PoseSettings:
    visibility: float = 0.65
    window_seconds: float = 3.0
    missing_tolerance_seconds: float = 0.4


def knee_angle(hip, knee, ankle):
    first = hip - knee
    second = ankle - knee
    denominator = np.linalg.norm(first) * np.linalg.norm(second)
    if denominator < 1e-8:
        return 180.0
    cosine = np.clip(np.dot(first, second) / denominator, -1.0, 1.0)
    return math.degrees(math.acos(float(cosine)))


def pose_points(landmarks, width, height, visibility):
    """Keep reliable joints; require one visible torso and complete leg chain.

    A hidden far-side wrist need not invalidate the visible leg. Both ankle
    projections must still lie inside the image: a cropped lower body is unknown.
    Low-confidence points stay NaN and never contribute to movement features.
    """
    if len(landmarks) != 33:
        return None
    points = np.full((33, 2), np.nan)
    for index, point in enumerate(landmarks):
        if (point.visibility >= visibility and point.presence >= visibility
                and 0.005 <= point.x <= 0.995 and 0.005 <= point.y <= 0.995):
            points[index] = (point.x * width, point.y * height)
    for index in (27, 28):
        point = landmarks[index]
        if not 0.005 <= point.x <= 0.995 or not 0.005 <= point.y <= 0.995:
            return None
    visible = np.isfinite(points).all(axis=1)
    torso_ok = any(all(visible[list(pair)]) for pair in ((11, 23), (12, 24)))
    leg_ok = any(all(visible[list(chain)]) for chain in ((23, 25, 27), (24, 26, 28)))
    if not torso_ok or not leg_ok:
        return None
    return points


def smoothed_signal(values, times):
    """Fill only brief gaps for feature estimation; missing frames stay unknown."""
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    if valid.mean() < 0.75 or valid.sum() < 5:
        return None
    observed = times[valid]
    if np.max(np.diff(observed), initial=0) > 0.4:
        return None
    filled = np.interp(times, observed, values[valid])
    radius = max(1, round(0.12 / np.median(np.diff(times))))
    return np.array([np.median(filled[max(0, i - radius):i + radius + 1])
                     for i in range(len(filled))])


def joint_motion(poses, times, joints):
    speeds = []
    excursions = []
    for joint in joints:
        x = smoothed_signal(poses[:, joint, 0], times)
        y = smoothed_signal(poses[:, joint, 1], times)
        if x is None or y is None:
            continue
        coordinates = np.column_stack((x, y))
        for index in range(1, len(times)):
            previous = np.searchsorted(times, times[index] - 0.2, side="right") - 1
            if previous >= 0:
                speed = np.linalg.norm(coordinates[index] - coordinates[previous]) / (times[index] - times[previous])
                speeds.append(speed)
        spread = np.percentile(coordinates, 90, axis=0) - np.percentile(coordinates, 10, axis=0)
        excursions.append(np.linalg.norm(spread))
    if not speeds or not excursions:
        return float("nan"), float("nan")
    return float(np.median(speeds)), float(max(excursions))


def knee_cycle_features(values, times):
    """Find repeated knee flexion peaks, allowing a visible single leg."""
    signal = smoothed_signal(values, times)
    if signal is None:
        return None
    low, high = np.percentile(signal, [10, 90])
    flexion = 180.0 - signal
    low_flexion, high_flexion = np.percentile(flexion, [10, 90])
    amplitude = high_flexion - low_flexion
    peaks = []
    raised = False
    if amplitude >= 15:
        for index, value in enumerate(flexion):
            if value <= low_flexion + 0.3 * amplitude:
                raised = False
            elif not raised and value >= low_flexion + 0.7 * amplitude:
                if not peaks or times[index] - times[peaks[-1]] >= 0.4:
                    peaks.append(index)
                raised = True
    cadence = 0.0
    if len(peaks) >= 2:
        # One knee flexion cycle corresponds to two alternating human steps.
        intervals = np.diff(times[peaks])
        cadence = float(2.0 / np.median(intervals))
    return float(low), float(high - low), cadence


class PoseFeatureExtractor:
    """Extract movement features without choosing an activity or anomaly label."""

    def __init__(self, settings=None):
        self.rules = settings if settings is not None else PoseSettings()
        self.samples = deque()

    def reset(self):
        self.samples.clear()

    def missing(self, timestamp):
        if self.samples and timestamp - self.samples[-1][0] > self.rules.missing_tolerance_seconds:
            self.reset()

    def update(self, points, timestamp, world_points=None):
        self.missing(timestamp)
        pairs = [(shoulder, hip) for shoulder, hip in ((11, 23), (12, 24))
                 if np.isfinite(points[[shoulder, hip]]).all()]
        if not pairs:
            return None, "insufficient torso"
        hip = np.mean([points[hip] for _, hip in pairs], axis=0)
        shoulders = np.mean([points[shoulder] for shoulder, _ in pairs], axis=0)
        scale = float(np.linalg.norm(shoulders - hip))
        # A forward bend foreshortens the projected torso. A visible leg's
        # segment lengths provide a less fragile body-size reference there.
        for chain in ((23, 25, 27), (24, 26, 28)):
            if np.isfinite(points[list(chain)]).all():
                thigh = np.linalg.norm(points[chain[0]] - points[chain[1]])
                shin = np.linalg.norm(points[chain[1]] - points[chain[2]])
                scale = max(scale, float(0.55 * (thigh + shin)))
        if scale < 15:
            self.reset()
            return None, "person too small / torso too short"

        # Centering and size normalization reduce translation and zoom effects.
        # They do not compensate for camera rotation or perspective changes.
        relative = (points - hip) / scale
        angles = []
        arm_angles = []
        angle_points = world_points if world_points is not None else points
        for chain in ((23, 25, 27), (24, 26, 28)):
            angles.append(knee_angle(*angle_points[list(chain)]) if np.isfinite(points[list(chain)]).all() else np.nan)
        for chain in ((11, 13, 15), (12, 14, 16)):
            arm_angles.append(knee_angle(*angle_points[list(chain)]) if np.isfinite(points[list(chain)]).all() else np.nan)
        self.samples.append((timestamp, relative, angles, arm_angles, hip, scale))
        while self.samples and timestamp - self.samples[0][0] > self.rules.window_seconds:
            self.samples.popleft()
        if len(self.samples) < 5 or timestamp - self.samples[0][0] < 1.0:
            return None, "collecting temporal window"

        return self.features(), None

    def features(self):
        samples = list(self.samples)
        times = np.array([sample[0] for sample in samples])
        poses = np.array([sample[1] for sample in samples])
        upper_speed, upper_excursion = joint_motion(poses, times, (11, 12, 13, 14, 15, 16))
        leg_speed, _ = joint_motion(poses, times, (25, 26, 27, 28))
        _, ankle_excursion = joint_motion(poses, times, (27, 28))
        recent = times >= times[-1] - 0.8
        recent_upper_speed, _ = joint_motion(poses[recent], times[recent], (13, 14, 15, 16))
        recent_leg_speed, _ = joint_motion(poses[recent], times[recent], (25, 26, 27, 28))
        angles = np.array([sample[2] for sample in samples])
        cycles = [knee_cycle_features(angles[:, side], times) for side in range(2)]
        cycles = [cycle for cycle in cycles if cycle is not None]
        knees = min((cycle[0] for cycle in cycles), default=float("nan"))
        excursion = max((cycle[1] for cycle in cycles), default=0.0)
        cadence = max((cycle[2] for cycle in cycles), default=0.0)
        arm_angles = np.array([sample[3] for sample in samples])
        valid_arms = arm_angles[np.isfinite(arm_angles)]
        hip_positions = np.array([sample[4] for sample in samples])
        hip_spread = np.percentile(hip_positions, 90, axis=0) - np.percentile(hip_positions, 10, axis=0)
        hip_displacement = np.linalg.norm(hip_spread) / np.median([sample[5] for sample in samples])
        # A planted support foot distinguishes a knee hold from repeated steps.
        # Absolute image positions here are normalized by body size, not raw
        # pixel speed. This check is not a camera-motion compensation algorithm.
        absolute_poses = np.array([sample[1] * sample[5] + sample[4] for sample in samples])
        scales = np.median([sample[5] for sample in samples])
        foot_excursions = []
        for ankle in (27, 28):
            x = smoothed_signal(absolute_poses[:, ankle, 0] / scales, times)
            y = smoothed_signal(absolute_poses[:, ankle, 1] / scales, times)
            if x is not None and y is not None:
                spread = np.percentile(np.column_stack((x, y)), 90, axis=0) - np.percentile(np.column_stack((x, y)), 10, axis=0)
                foot_excursions.append(float(np.linalg.norm(spread)))
        return {
            "upper_speed": upper_speed,
            "upper_excursion": upper_excursion,
            "leg_speed": leg_speed,
            "step_cadence": float(cadence),
            "knee_angle": float(knees),
            "knee_excursion": float(excursion),
            "ankle_excursion": ankle_excursion,
            "foot_image_excursion": min(foot_excursions, default=0.0),
            "recent_upper_speed": recent_upper_speed,
            "recent_leg_speed": recent_leg_speed,
            "arm_angle": float(np.median(valid_arms)) if len(valid_arms) else float("nan"),
            "hip_displacement": float(hip_displacement),
        }


def draw_overlay(cv2, frame, landmarks, label, anomaly, features, reason, rules):
    height, width = frame.shape[:2]
    for first, second in CONNECTIONS:
        if landmarks and min(landmarks[first].visibility, landmarks[second].visibility) >= rules.visibility:
            start = (int(landmarks[first].x * width), int(landmarks[first].y * height))
            end = (int(landmarks[second].x * width), int(landmarks[second].y * height))
            cv2.line(frame, start, end, (0, 220, 0), 2)
            cv2.circle(frame, start, 3, (0, 255, 255), -1)
    lines = [f"Prediction: {label} | Anomaly: {anomaly}", reason]
    lines.extend(f"{name}: {features[name]:.2f}" for name in
                 ("upper_speed", "upper_excursion", "step_cadence", "knee_angle") if name in features)
    font_scale = max(0.35, min(0.7, width / 1100))
    spacing = max(17, int(30 * font_scale / 0.7))
    for index, line in enumerate(lines):
        position = (10, 22 + index * spacing)
        cv2.putText(frame, line, position, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 4)
        cv2.putText(frame, line, position, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1)

