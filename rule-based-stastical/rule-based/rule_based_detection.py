"""Single-person pose-based activity rules; run --help for input options.

Decisions use observed movement, never a filename or ground-truth label.
No action classifier is trained. Missing/cropped pose may return unknown.
Run this script from the shared project root; outputs default to rule-based/outputs.
"""

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from common.pose_features import (
    ACTIVITIES, FEATURE_NAMES, PoseFeatureExtractor, draw_overlay,
    knee_cycle_features, pose_points,
)
from common.paths import POSE_CACHE_DIR, has_pose_cache, resolve_pose_cache


ALGORITHM_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@dataclass
class Rules:
    """Speeds use body reference lengths/second; cadence uses steps/second.

    Body reference = max(projected torso length, 0.55 * visible leg length).
    """

    visibility: float = 0.65
    window_seconds: float = 3.0
    persistence_seconds: float = 0.3
    missing_tolerance_seconds: float = 0.4
    upper_still_speed: float = 0.18
    leg_still_speed: float = 0.18
    upper_motion_excursion: float = 0.14
    gait_leg_speed: float = 0.30
    minimum_knee_excursion: float = 15.0
    walking_min_cadence: float = 0.7
    running_knee_angle: float = 115.0


class ActivityRules(PoseFeatureExtractor):
    def __init__(self, rules):
        self.rules = rules
        self.samples = deque()
        self.candidate = "unknown"
        self.candidate_since = 0.0

    def reset(self):
        self.samples.clear()
        self.candidate = "unknown"

    def missing(self, timestamp):
        if self.samples and timestamp - self.samples[-1][0] > self.rules.missing_tolerance_seconds:
            self.reset()

    def update(self, points, timestamp, world_points=None):
        features, reason = super().update(points, timestamp, world_points)
        if features is None:
            return "unknown", {}, reason
        raw_label, reason = self.decide(features)
        if raw_label == "unknown":
            self.candidate = "unknown"
            return raw_label, features, reason
        if raw_label != self.candidate:
            self.candidate = raw_label
            self.candidate_since = timestamp
        if timestamp - self.candidate_since < self.rules.persistence_seconds:
            return "unknown", features, "waiting for stable action"
        return raw_label, features, reason

    def decide(self, features):
        rules = self.rules
        gait = (features["leg_speed"] >= rules.gait_leg_speed
                and features["knee_excursion"] >= rules.minimum_knee_excursion
                and features["ankle_excursion"] >= 0.20
                and features["foot_image_excursion"] >= 0.15
                and (features["step_cadence"] >= rules.walking_min_cadence
                     or features["hip_displacement"] >= 0.5))
        if gait:
            running_posture = (features["knee_angle"] <= rules.running_knee_angle
                               and features["knee_excursion"] >= 40)
            if running_posture:
                return "running", "repeated leg cycles with deep knee flexion"
            if features["knee_angle"] >= 125:
                return "walking", "repeated leg cycles with modest knee flexion"
            return "unknown", "gait visible but walk/run evidence ambiguous"
        upper_motion = (features["upper_speed"] >= rules.upper_still_speed
                        or (features["upper_excursion"] >= rules.upper_motion_excursion
                            and features["upper_speed"] >= 0.04))
        stationary = features["hip_displacement"] < 0.5
        if (stationary and features["recent_upper_speed"] < 0.04
                and features["recent_leg_speed"] < 0.08):
            return "inactive", "recent motion stopped / static hold"
        if stationary and upper_motion:
            return "active", "stationary upper-body movement / slow stretch"
        if (stationary and features["leg_speed"] >= rules.leg_still_speed
                and features["step_cadence"] == 0):
            return "active", "stationary leg exercise without repeated gait"
        if (stationary and np.isfinite(features["upper_speed"])
                and features["upper_speed"] < rules.upper_still_speed
                and features["upper_excursion"] < rules.upper_motion_excursion
                and features["leg_speed"] < rules.leg_still_speed):
            return "inactive", "low upper-body and leg movement"
        return "unknown", "ambiguous movement / insufficient gait evidence"


def replay_cached(folder, output_root):
    """Re-evaluate saved pose observations; never read labels to make decisions."""
    from types import SimpleNamespace

    settings = json.loads((folder / "run_settings.json").read_text(encoding="utf-8"))
    cache = np.load(resolve_pose_cache(folder))
    output = output_root / folder.name
    output.mkdir(parents=True, exist_ok=False)
    rules = Rules()
    detector = ActivityRules(rules)
    saved_points = []
    fields = ["frame", "time_seconds", "action", "anomaly", "reason", *FEATURE_NAMES]
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for timestamp, raw, world in zip(cache["times"], cache["landmarks"], cache["world"]):
            landmarks = [SimpleNamespace(x=p[0], y=p[1], visibility=p[2], presence=p[3]) for p in raw]
            points = pose_points(landmarks, settings["width"], settings["height"], rules.visibility)
            saved_points.append(points if points is not None else np.full((33, 2), np.nan))
            features = {}
            if points is None or settings["camera_marked_moving"]:
                detector.missing(timestamp)
                label, reason = "unknown", "insufficient pose or unsupported camera"
            else:
                label, features, reason = detector.update(points, float(timestamp), world)
            anomalies = settings["anomalies"]
            anomaly = "unconfigured" if not anomalies else "unknown" if label == "unknown" else str(label in anomalies).lower()
            writer.writerow({"frame": round(timestamp * settings["original_fps"]),
                             "time_seconds": round(float(timestamp), 4), "action": label,
                             "anomaly": anomaly, "reason": reason, **features})
    np.savez_compressed(output / "pose_points.npz", times=cache["times"], points=np.array(saved_points))
    settings.update(rules=asdict(rules), algorithm_sha256=ALGORITHM_HASH,
                    observation_cache=str(folder.resolve()),
                    status="development-calibrated rules; provisional evaluation")
    (output / "run_settings.json").write_text(json.dumps(settings, indent=4), encoding="utf-8")
    print(f"Replayed: {folder.name}", flush=True)


def process_video(args, cv2, mp):
    video = args.video.resolve()
    model = args.model.resolve()
    if not video.is_file() or not model.is_file():
        raise ValueError("Video or .task model file does not exist. See module instructions.")
    capture = cv2.VideoCapture(str(video))
    writer = None
    frame_index = 0
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0 or fps > 240:
            raise ValueError("Cannot read video or reliable FPS (supported: 0 < FPS <= 240).")
        stride = max(1, round(fps / args.sample_fps)) if args.sample_fps else 1
        output_fps = fps / stride
        success, frame = capture.read()
        if not success:
            raise ValueError("Video contains no readable frames.")
        original_height, original_width = frame.shape[:2]
        resize_factor = min(1.0, args.max_size / max(original_width, original_height))
        width = max(2, round(original_width * resize_factor) // 2 * 2)
        height = max(2, round(original_height * resize_factor) // 2 * 2)
        output = args.output.resolve() / f"{video.stem}_{datetime.now():%Y%m%d_%H%M%S_%f}"
        output.mkdir(parents=True, exist_ok=False)
        writer = cv2.VideoWriter(str(output / "predictions.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), output_fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError("Cannot create output video with mp4v codec.")
        rules = Rules()
        detector = ActivityRules(rules)
        saved_times = []
        saved_points = []
        saved_raw = []
        saved_world = []
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.6,
            min_pose_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        fields = ["frame", "time_seconds", "action", "anomaly", "reason", *FEATURE_NAMES]
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as pose, (output / "predictions.csv").open("w", newline="", encoding="utf-8") as csv_file:
            csv_writer = csv.DictWriter(csv_file, fieldnames=fields)
            csv_writer.writeheader()
            while success:
                timestamp = frame_index / fps
                frame = cv2.resize(frame, (width, height))
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = pose.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), round(timestamp * 1000))
                landmarks = result.pose_landmarks[0] if len(result.pose_landmarks) == 1 else []
                world = np.array([[p.x, p.y, p.z] for p in result.pose_world_landmarks[0]]) if landmarks else None
                raw = np.array([[p.x, p.y, p.visibility, p.presence] for p in landmarks]) if landmarks else np.full((33, 4), np.nan)
                points = pose_points(landmarks, width, height, rules.visibility)
                saved_times.append(timestamp)
                saved_points.append(points if points is not None else np.full((33, 2), np.nan))
                saved_raw.append(raw)
                saved_world.append(world if world is not None else np.full((33, 3), np.nan))
                features = {}
                if args.camera_moving or points is None:
                    detector.missing(timestamp)
                    label = "unknown"
                    reason = "moving camera: unsupported" if args.camera_moving else "insufficient visible torso/leg or cropped feet"
                else:
                    label, features, reason = detector.update(points, timestamp, world)
                anomaly = "unconfigured" if not args.anomalies else "unknown" if label == "unknown" else str(label in args.anomalies).lower()
                csv_writer.writerow({"frame": frame_index, "time_seconds": round(timestamp, 4),
                                     "action": label, "anomaly": anomaly, "reason": reason, **features})
                draw_overlay(cv2, frame, landmarks, label, anomaly, features, reason, rules)
                writer.write(frame)
                frame_index += stride
                if frame_index % max(stride, round(output_fps * 10) * stride) == 0:
                    print(f"Processed {timestamp:.1f} seconds", flush=True)
                for _ in range(stride - 1):
                    if not capture.grab():
                        break
                success, frame = capture.read()
        np.savez_compressed(output / "pose_points.npz", times=np.array(saved_times), points=np.array(saved_points))
        POSE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        raw_cache_path = POSE_CACHE_DIR / f"{output.name}.npz"
        np.savez_compressed(raw_cache_path, times=np.array(saved_times),
                            landmarks=np.array(saved_raw), world=np.array(saved_world))
        metadata = {"video": str(video), "model": str(model), "original_fps": fps,
                    "analysis_fps": output_fps, "width": width, "height": height,
                    "camera_marked_moving": args.camera_moving, "rules": asdict(rules),
                    "algorithm_sha256": ALGORITHM_HASH, "pose_cache_file": str(raw_cache_path),
                    "anomalies": args.anomalies, "status": "uncalibrated diagnostic run"}
        (output / "run_settings.json").write_text(json.dumps(metadata, indent=4), encoding="utf-8")
        raw_cache_path.with_suffix(".json").write_text(json.dumps(metadata, indent=4), encoding="utf-8")
        print(f"Saved predictions to: {output}")
        print("Prototype thresholds only. Inspect skeleton and predictions before drawing conclusions.")
    finally:
        capture.release()
        if writer is not None:
            writer.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--data", type=Path, help="Process all MP4 videos below this directory")
    source.add_argument("--replay", type=Path, help="Re-evaluate a saved batch with raw_landmarks.npz files")
    parser.add_argument("--model", type=Path, default=PROJECT_DIR / "pose_landmarker_lite.task", help="Downloaded MediaPipe Pose Landmarker .task model")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--anomalies", nargs="+", choices=ACTIVITIES, default=[], help="Activities considered anomalous for this use case")
    parser.add_argument("--camera-moving", action="store_true", help="Mark this clip unsupported and return unknown")
    parser.add_argument("--sample-fps", type=float, default=0, help="Optional analysis FPS; 0 processes every frame")
    parser.add_argument("--max-size", type=int, default=960, help="Maximum output frame dimension (pixels)")
    parser.add_argument("--split", type=Path, help="CSV with video and split columns")
    parser.add_argument("--partition", choices=("development", "test"), help="Process only this predefined partition")
    args = parser.parse_args()
    if not math.isfinite(args.sample_fps) or args.sample_fps < 0 or args.max_size < 128:
        parser.error("sample-fps must be finite and >= 0; max-size must be >= 128")
    if args.partition and not args.split:
        parser.error("--partition requires --split")
    if args.replay:
        folders = [folder for folder in sorted(args.replay.iterdir()) if folder.is_dir() and (folder / "run_settings.json").is_file() and has_pose_cache(folder)]
        if args.partition:
            with args.split.open(encoding="utf-8") as handle:
                selected = {row["video"] for row in csv.DictReader(handle) if row["split"] == args.partition}
            filtered = []
            for folder in folders:
                source = Path(json.loads((folder / "run_settings.json").read_text(encoding="utf-8"))["video"])
                if f"{source.parent.name}/{source.name}" in selected:
                    filtered.append(folder)
            folders = filtered
        if not folders:
            parser.error("No matching raw pose caches found")
        for folder in folders:
            replay_cached(folder, args.output.resolve())
        return 0
    if not args.model:
        parser.error("--model is required when reading videos")
    try:
        import cv2
        import mediapipe as mp
    except ImportError as error:
        parser.exit(1, f"Missing dependency: {error}. Run: python -m pip install -r requirements.txt\n")
    try:
        videos = sorted(args.data.rglob("*.mp4")) if args.data else [args.video]
        if args.partition:
            with args.split.open(encoding="utf-8") as handle:
                selected = {row["video"] for row in csv.DictReader(handle) if row["split"] == args.partition}
            videos = [video for video in videos if f"{video.parent.name}/{video.name}" in selected]
        if not videos:
            raise ValueError("No MP4 videos found.")
        for video in videos:
            args.video = video
            print(f"Processing: {video}", flush=True)
            process_video(args, cv2, mp)
    except (ValueError, RuntimeError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
