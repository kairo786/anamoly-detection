"""Prepare pose features, train Gaussian Naive Bayes, predict and evaluate.

Run from the shared project root. Use --help or a subcommand's --help.
Manual labels are used only for training/evaluation, never for prediction.
"""

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from common.paths import ANNOTATIONS_DIR, resolve_pose_cache
from common.pose_features import ACTIVITIES, FEATURE_NAMES, PoseFeatureExtractor, PoseSettings, pose_points
from common.video_pose import load_pose_observations
from evaluate_rules import read_csv, validate_annotations
from gaussian_model import GaussianNaiveBayes, MODEL_FEATURES


STATISTICAL_DIR = Path(__file__).resolve().parent
DEFAULT_FEATURES = STATISTICAL_DIR / "features" / "features.csv"
DEFAULT_MODEL = STATISTICAL_DIR / "models" / "gaussian_nb_log.json"
EXTRACTOR_HASH = hashlib.sha256((PROJECT_ROOT / "common/pose_features.py").read_bytes()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=4, allow_nan=False), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_partitions(path):
    rows = read_csv(path)
    videos, groups = {}, {}
    for row in rows:
        if row["video"] in videos or row["split"] not in ("development", "test"):
            raise ValueError("Invalid or duplicate video in split CSV")
        videos[row["video"]] = row
        groups.setdefault(row["source_group"], set()).add(row["split"])
    if any(len(partitions) != 1 for partitions in groups.values()):
        raise ValueError("A source group crosses development and test partitions")
    return videos


def features_vector(row):
    return np.array([float(row[name]) if row.get(name) else np.nan for name in MODEL_FEATURES])


def points_from_raw(raw, settings, visibility):
    landmarks = [SimpleNamespace(x=p[0], y=p[1], visibility=p[2], presence=p[3]) for p in raw]
    return pose_points(landmarks, settings["width"], settings["height"], visibility)


def extract_feature_rows(key, settings, pose_settings):
    detector = PoseFeatureExtractor(pose_settings)
    cache = np.load(resolve_pose_cache(settings["pose_cache_file"]))
    times, raw, worlds = cache["times"], cache["landmarks"], cache["world"]
    if raw.shape != (len(times), 33, 4) or worlds.shape != (len(times), 33, 3):
        raise ValueError("Invalid raw landmark array dimensions")
    if not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Invalid pose timestamps")
    rows = []
    for timestamp, landmarks, world in zip(times, raw, worlds):
        points = points_from_raw(landmarks, settings, pose_settings.visibility)
        if points is None:
            detector.missing(float(timestamp))
            features, reason = None, "insufficient visible torso/leg or cropped feet"
        else:
            features, reason = detector.update(points, float(timestamp), world)
        rows.append({"video": key, "frame": round(timestamp * settings["original_fps"]),
                     "time_seconds": round(float(timestamp), 4), "pose_ok": int(points is not None),
                     "features_ready": int(features is not None), "reason": reason or "features ready",
                     **(features or {})})
    return rows


def prepare(args):
    videos = sorted(args.data.resolve().rglob("*.mp4"))
    if not videos:
        raise ValueError("No MP4 videos found")
    output = args.features_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    pose_settings = PoseSettings()
    manifest = {"feature_extractor_sha256": EXTRACTOR_HASH, "pose_settings": asdict(pose_settings),
                "sample_fps_requested": args.sample_fps, "max_size": args.max_size, "videos": {}}
    fields = ["video", "frame", "time_seconds", "pose_ok", "features_ready", "reason", *FEATURE_NAMES]
    temporary = output / "features.csv.partial"
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for video in videos:
            key = video.relative_to(args.data.resolve()).as_posix()
            settings = load_pose_observations(video, args.pose_model, args.sample_fps, args.max_size, args.force_extract)
            rows = extract_feature_rows(key, settings, pose_settings)
            writer.writerows(rows)
            manifest["videos"][key] = {"settings": settings, "rows": len(rows),
                                       "ready_rows": sum(row["features_ready"] for row in rows),
                                       "source_size": video.stat().st_size,
                                       "source_mtime_ns": video.stat().st_mtime_ns,
                                       "pose_cache_sha256": file_hash(settings["pose_cache_file"])}
            print(f"Prepared {key}: {manifest['videos'][key]['ready_rows']}/{len(rows)} feature rows ready", flush=True)
    temporary.rename(output / "features.csv")
    manifest["features_sha256"] = file_hash(output / "features.csv")
    save_json(output / "manifest.json", manifest)
    print(f"Saved label-independent features: {output / 'features.csv'}")


def load_feature_dataset(path):
    manifest = read_json(path.parent / "manifest.json")
    if manifest["feature_extractor_sha256"] != EXTRACTOR_HASH:
        raise ValueError("Shared feature extraction changed; prepare features again")
    if manifest.get("features_sha256") and manifest["features_sha256"] != file_hash(path):
        raise ValueError("Prepared feature table changed; prepare it again")
    return read_csv(path), manifest


def select_training_rows(rows, segments, partitions, context_seconds, sample_interval):
    values, labels, provenance = [], [], []
    last_used = {}
    for row in rows:
        key = row["video"]
        if key not in partitions or partitions[key]["split"] != "development":
            continue
        if str(row["features_ready"]) != "1":
            continue
        timestamp = float(row["time_seconds"])
        if timestamp - last_used.get(key, -math.inf) < sample_interval - 1e-6:
            continue
        segment = next((item for item in segments[key] if item[0] <= timestamp < item[1]), None)
        # Require the whole feature context to stay inside one manual action.
        if segment is None or segment[2] not in ACTIVITIES or timestamp - context_seconds < segment[0]:
            continue
        vector = features_vector(row)
        if np.isfinite(vector).sum() < 4:
            continue
        values.append(vector)
        labels.append(segment[2])
        provenance.append({"video": key, "time_seconds": timestamp, "label": segment[2],
                           "source_group": partitions[key]["source_group"]})
        last_used[key] = timestamp
    if not values:
        raise ValueError("No usable manually labelled development windows")
    return np.array(values), labels, provenance


def train(args):
    if args.model.exists():
        raise FileExistsError("Model already exists; choose a new --model path")
    if not 0 < args.min_confidence <= 1 or not math.isfinite(args.persistence) or args.persistence < 0:
        raise ValueError("Confidence must be in (0, 1] and persistence must be nonnegative")
    rows, manifest = load_feature_dataset(args.features.resolve())
    partitions = read_partitions(args.split)
    annotations = validate_annotations(read_csv(args.annotations))
    values, labels, provenance = select_training_rows(
        rows, annotations, partitions, manifest["pose_settings"]["window_seconds"], args.sample_interval)
    model = GaussianNaiveBayes(ACTIVITIES, transform=args.transform).fit(values, labels)
    payload = model.to_dict()
    payload["metadata"] = {
        "method": "Gaussian Naive Bayes", "training_partition": "development",
        "feature_extractor_sha256": EXTRACTOR_HASH, "features_file": str(args.features.resolve()),
        "features_sha256": file_hash(args.features), "annotations_sha256": file_hash(args.annotations),
        "split_sha256": file_hash(args.split), "pose_settings": manifest["pose_settings"],
        "sample_fps_requested": manifest["sample_fps_requested"], "max_size": manifest["max_size"],
        "min_confidence": args.min_confidence, "persistence_seconds": args.persistence,
        "training_sample_interval_seconds": args.sample_interval,
        "context_must_be_single_manual_label": True,
        "eligible_development_videos": sorted(key for key, row in partitions.items() if row["split"] == "development"),
        "contributing_videos": sorted({row["video"] for row in provenance}),
        "training_samples": provenance,
        "annotation_status": "provisional manual labels from sampled original frames",
        "posterior_status": "relative Gaussian NB scores; not calibrated probabilities",
    }
    args.model.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.model, payload)
    print(f"Saved model: {args.model.resolve()}")
    print(f"Training rows per class: {dict(Counter(labels))}")
    print(f"Contributing originals: {len(payload['metadata']['contributing_videos'])}; validation originals used: 0")


def anomaly_flag(label, anomalies):
    if not anomalies:
        return "unconfigured"
    return "unknown" if label == "unknown" else str(label in anomalies).lower()


class StatisticalDecision:
    def __init__(self, model, min_confidence, persistence):
        self.model = model
        self.min_confidence = min_confidence
        self.persistence = persistence
        self.candidate = "unknown"
        self.since = 0.0

    def update(self, row):
        if str(row["features_ready"]) != "1":
            self.candidate = "unknown"
            return "unknown", None, row["reason"]
        probabilities = self.model.probabilities(features_vector(row))
        if probabilities is None:
            self.candidate = "unknown"
            return "unknown", None, "insufficient statistical features"
        index = int(np.argmax(probabilities))
        score = float(probabilities[index])
        if score < self.min_confidence:
            self.candidate = "unknown"
            return "unknown", probabilities, f"uncertain Gaussian NB prediction: {score:.2f}"
        label = self.model.classes[index]
        timestamp = float(row["time_seconds"])
        if self.candidate != label:
            self.candidate, self.since = label, timestamp
        if timestamp - self.since < self.persistence:
            return "unknown", probabilities, "waiting for stable statistical prediction"
        return label, probabilities, f"Gaussian NB: {label}, score={score:.2f}"


def predict_video(key, source, rows, payload, model, args, output):
    settings = {name: source[name] for name in
                ("video", "original_fps", "analysis_fps", "width", "height", "pose_cache_file", "camera_marked_moving")
                if name in source}
    cache_file = Path(settings["pose_cache_file"])
    cache = np.load(cache_file)
    if len(rows) != len(cache["times"]):
        raise ValueError(f"Feature/cache frame count mismatch: {key}")
    if not np.allclose([float(row["time_seconds"]) for row in rows], cache["times"], rtol=0, atol=0.000051):
        raise ValueError(f"Feature/cache timestamps do not match: {key}")
    folder = output / Path(settings["video"]).stem
    folder.mkdir(exist_ok=False)
    pose_settings = PoseSettings(**payload["metadata"]["pose_settings"])
    decision = StatisticalDecision(model, payload["metadata"]["min_confidence"], payload["metadata"]["persistence_seconds"])
    fields = ["frame", "time_seconds", "action", "anomaly", "reason", "confidence", "anomaly_score",
              *[f"p_{label}" for label in model.classes], *FEATURE_NAMES]
    accepted_points = []
    counts = Counter()
    with (folder / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row, raw in zip(rows, cache["landmarks"]):
            points = points_from_raw(raw, settings, pose_settings.visibility)
            accepted_points.append(points if points is not None else np.full((33, 2), np.nan))
            if args.camera_moving or settings.get("camera_marked_moving", False):
                label, probabilities, reason = "unknown", None, "moving camera marked unsupported"
            else:
                label, probabilities, reason = decision.update(row)
            values = {name: row.get(name, "") for name in FEATURE_NAMES}
            values.update(frame=row["frame"], time_seconds=row["time_seconds"], action=label,
                          anomaly=anomaly_flag(label, args.anomalies), reason=reason)
            if probabilities is not None:
                values["confidence"] = float(np.max(probabilities))
                values.update({f"p_{label}": float(score) for label, score in zip(model.classes, probabilities)})
                if args.anomalies:
                    values["anomaly_score"] = float(sum(score for label, score in zip(model.classes, probabilities) if label in args.anomalies))
            writer.writerow(values)
            counts[label] += 1
    np.savez_compressed(folder / "pose_points.npz", times=cache["times"], points=np.array(accepted_points))
    settings.update(method="gaussian_naive_bayes", model=str(args.model.resolve()),
                    pose_model=source["model"], pose_settings=asdict(pose_settings), anomalies=args.anomalies,
                    statistical_model_sha256=file_hash(args.model), input_video_key=key,
                    confidence_threshold=payload["metadata"]["min_confidence"],
                    persistence_seconds=payload["metadata"]["persistence_seconds"])
    save_json(folder / "run_settings.json", settings)
    if not args.no_video:
        from inspect_videos import render_cached_predictions
        render_cached_predictions(folder)
    print(f"Predicted {key}: {dict(counts)}", flush=True)


def predict(args):
    payload = read_json(args.model)
    if payload["metadata"]["feature_extractor_sha256"] != EXTRACTOR_HASH:
        raise ValueError("Shared features changed; prepare and retrain before prediction")
    model = GaussianNaiveBayes.from_dict(payload)
    if model.classes != ACTIVITIES:
        raise ValueError("Unexpected model classes")
    rows, manifest = load_feature_dataset(args.features.resolve()) if args.features.is_file() else ([], {"videos": {}})
    groups = {}
    for row in rows:
        groups.setdefault(row["video"], []).append(row)
    selected = {}
    if args.video:
        video = args.video.resolve()
        for key, record in manifest["videos"].items():
            if Path(record["settings"]["video"]).resolve() == video:
                if video.stat().st_size == record["source_size"] and video.stat().st_mtime_ns == record["source_mtime_ns"]:
                    selected[key] = record["settings"]
                break
        if not selected:
            settings = load_pose_observations(video, args.pose_model, payload["metadata"]["sample_fps_requested"], payload["metadata"]["max_size"], force=True)
            key = f"external/{video.name}"
            groups[key] = extract_feature_rows(key, settings, PoseSettings(**payload["metadata"]["pose_settings"]))
            selected[key] = settings
    else:
        partitions = read_partitions(args.split)
        for key, row in partitions.items():
            if row["split"] == (args.partition or "test"):
                if key not in groups or key not in manifest["videos"]:
                    raise ValueError(f"Missing prepared features for {key}")
                record = manifest["videos"][key]
                video = Path(record["settings"]["video"])
                if video.stat().st_size != record["source_size"] or video.stat().st_mtime_ns != record["source_mtime_ns"]:
                    raise ValueError(f"Source changed since feature preparation: {video}")
                if file_hash(record["settings"]["pose_cache_file"]) != record["pose_cache_sha256"]:
                    raise ValueError(f"Raw pose cache changed since feature preparation: {key}")
                selected[key] = record["settings"]
    if not selected:
        raise ValueError("No videos selected")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for key, settings in selected.items():
        predict_video(key, settings, groups[key], payload, model, args, output)
    print(f"Saved predictions: {output}")


def binary_anomaly_metrics(confusion, anomalies):
    """Collapse manual action labels through the policy; retain unknown errors."""
    confusion = np.asarray(confusion, dtype=float)
    anomalies = set(anomalies)
    if confusion.shape != (4, 5) or not np.isfinite(confusion).all() or np.any(confusion < 0) or confusion.sum() <= 0:
        raise ValueError("Invalid action confusion matrix")
    if not anomalies or not anomalies.issubset(ACTIVITIES):
        raise ValueError("Choose at least one supported anomalous activity")
    binary = np.zeros((2, 3))
    for index, truth_label in enumerate(ACTIVITIES):
        truth = int(truth_label in anomalies)
        for column, predicted in enumerate(ACTIVITIES):
            binary[truth, int(predicted in anomalies)] += confusion[index, column]
        binary[truth, 2] += confusion[index, 4]
    true_positive, false_positive = binary[1, 1], binary[0, 1]
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / binary[1].sum() if binary[1].sum() else 0.0
    result = {"anomalous_activities": sorted(anomalies), "accuracy": float(np.trace(binary[:, :2]) / binary.sum()),
              "precision": float(precision), "recall": float(recall),
              "f1": float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0,
              "coverage": float(binary[:, :2].sum() / binary.sum()),
              "scored_seconds": float(binary.sum()), "anomaly_support_seconds": float(binary[1].sum()),
              "normal_support_seconds": float(binary[0].sum()),
              "always_normal_accuracy": float(binary[0].sum() / binary.sum()),
              "unknown_counted_as_error": True, "annotation_status": "provisional manual action labels mapped through the configured policy"}
    supported_recalls = [binary[index, index] / binary[index].sum() for index in range(2) if binary[index].sum()]
    result["balanced_accuracy"] = float(np.mean(supported_recalls))
    return result, binary


def evaluate(args):
    subprocess.run([sys.executable, str(PROJECT_ROOT / "evaluate_rules.py"),
                    "--predictions", str(args.predictions), "--partition", args.partition,
                    "--annotations", str(args.annotations), "--split", str(args.split),
                    "--output", str(args.output)], check=True)
    policies = set()
    partitions = read_partitions(args.split)
    for path in args.predictions.glob("*/run_settings.json"):
        settings = read_json(path)
        source = Path(settings["video"])
        key = f"{source.parent.name}/{source.name}"
        if key in partitions and partitions[key]["split"] == args.partition:
            policies.add(tuple(sorted(settings["anomalies"])))
    if len(policies) != 1:
        raise ValueError("Evaluation requires the same anomaly policy for all selected videos")
    anomalies = set(next(iter(policies)))
    if not anomalies:
        print("Activity metrics saved. No anomaly policy selected; binary anomaly metrics skipped.")
        return
    confusion_rows = read_csv(args.output / "confusion_seconds.csv")
    if tuple(row["truth/prediction"] for row in confusion_rows) != ACTIVITIES:
        raise ValueError("Unexpected activity confusion matrix label order")
    confusion = np.array([[float(row[label]) for label in (*ACTIVITIES, "unknown")] for row in confusion_rows])
    result, binary = binary_anomaly_metrics(confusion, anomalies)
    save_json(args.output / "anomaly_metrics.json", result)
    with (args.output / "anomaly_confusion_seconds.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["truth/prediction", "normal", "anomaly", "unknown"])
        writer.writerow(["normal", *binary[0]])
        writer.writerow(["anomaly", *binary[1]])
    print("Anomaly metrics:", json.dumps(result, indent=4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preparation = commands.add_parser("prepare", help="Extract shared pose features without activity labels")
    preparation.add_argument("--data", type=Path, default=PROJECT_ROOT / "data")
    preparation.add_argument("--pose-model", type=Path, default=PROJECT_ROOT / "pose_landmarker_lite.task")
    preparation.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES.parent)
    preparation.add_argument("--sample-fps", type=float, default=12)
    preparation.add_argument("--max-size", type=int, default=960)
    preparation.add_argument("--force-extract", action="store_true")
    preparation.set_defaults(function=prepare)
    training = commands.add_parser("train", help="Fit Gaussian distributions using development labels only")
    training.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    training.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    training.add_argument("--annotations", type=Path, default=ANNOTATIONS_DIR / "annotations.csv")
    training.add_argument("--split", type=Path, default=ANNOTATIONS_DIR / "split.csv")
    training.add_argument("--sample-interval", type=float, default=0.5)
    training.add_argument("--min-confidence", type=float, default=0.55)
    training.add_argument("--persistence", type=float, default=0.3)
    training.add_argument("--transform", choices=("log1p", "log"), default="log")
    training.set_defaults(function=train)
    prediction = commands.add_parser("predict", help="Predict activities and configurable anomaly flags")
    selection = prediction.add_mutually_exclusive_group()
    selection.add_argument("--video", type=Path)
    selection.add_argument("--partition", choices=("development", "test"))
    prediction.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    prediction.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    prediction.add_argument("--pose-model", type=Path, default=PROJECT_ROOT / "pose_landmarker_lite.task")
    prediction.add_argument("--split", type=Path, default=ANNOTATIONS_DIR / "split.csv")
    prediction.add_argument("--output", type=Path, default=STATISTICAL_DIR / "outputs" / f"run_{datetime.now():%Y%m%d_%H%M%S_%f}")
    prediction.add_argument("--anomalies", nargs="+", choices=ACTIVITIES, default=[])
    prediction.add_argument("--no-video", action="store_true", help="Save CSV/pose outputs without rendering a video")
    prediction.add_argument("--camera-moving", action="store_true")
    prediction.set_defaults(function=predict)
    evaluation = commands.add_parser("evaluate", help="Compute activity and selected-policy binary anomaly metrics")
    evaluation.add_argument("--predictions", type=Path, required=True)
    evaluation.add_argument("--partition", choices=("development", "test"), default="test")
    evaluation.add_argument("--output", type=Path, required=True)
    evaluation.add_argument("--annotations", type=Path, default=ANNOTATIONS_DIR / "annotations.csv")
    evaluation.add_argument("--split", type=Path, default=ANNOTATIONS_DIR / "split.csv")
    evaluation.set_defaults(function=evaluate)
    args = parser.parse_args()
    if args.command == "prepare" and (not math.isfinite(args.sample_fps) or not 0 < args.sample_fps <= 240 or args.max_size < 128):
        parser.error("sample-fps must be in (0, 240]; max-size must be at least 128")
    if args.command == "train" and (not math.isfinite(args.sample_interval) or args.sample_interval <= 0):
        parser.error("sample-interval must be positive and finite")
    try:
        args.function(args)
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
