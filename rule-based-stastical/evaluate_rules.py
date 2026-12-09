"""Compare timestamped predictions with provisional manual action segments.

Example:
    python evaluate_rules.py --predictions rule-based/outputs/final_development --partition development --output rule-based/evaluation/development

Unknown predictions count as errors, including during warmup and occlusion.
All confusion values and support are in seconds to avoid FPS-based weighting.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from common.paths import ANNOTATIONS_DIR


LABELS = ("inactive", "active", "walking", "running")


def read_csv(path):
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def validate_annotations(rows):
    by_video = {}
    for row in rows:
        start, end = float(row["start_seconds"]), float(row["end_seconds"])
        if not 0 <= start < end or row["label"] not in (*LABELS, "no_person"):
            raise ValueError(f"Invalid annotation: {row}")
        by_video.setdefault(row["video"], []).append((start, end, row["label"]))
    for video, segments in by_video.items():
        segments.sort()
        for previous, following in zip(segments, segments[1:]):
            if abs(previous[1] - following[0]) > 1e-5:
                raise ValueError(f"Annotation gap or overlap: {video}")
        if segments[0][0] != 0:
            raise ValueError(f"Missing initial annotation: {video}")
    return by_video


def score_rows(rows, segments, analysis_fps):
    confusion = np.zeros((4, 5), dtype=float)
    excluded = 0.0
    for row in rows:
        timestamp = float(row["time_seconds"])
        segment = next((item for item in segments if item[0] <= timestamp < item[1]), None)
        if segment is None:
            raise ValueError(f"Unannotated timestamp: {timestamp}")
        # Weight each prediction by its actual sample duration. Split the
        # interval at manual action boundaries rather than dropping transitions.
        end = min(timestamp + 1 / analysis_fps, segments[-1][1])
        for start, stop, label in segments:
            duration = max(0.0, min(end, stop) - max(timestamp, start))
            if label == "no_person":
                excluded += duration
                continue
            predicted = row["action"]
            column = LABELS.index(predicted) if predicted in LABELS else 4
            confusion[LABELS.index(label), column] += duration
    return confusion, excluded


def metrics(confusion):
    total = float(confusion.sum())
    correct = float(np.trace(confusion[:, :4]))
    per_class = {}
    for index, label in enumerate(LABELS):
        true_positive = confusion[index, index]
        support = float(confusion[index].sum())
        predicted = float(confusion[:, index].sum())
        precision = float(true_positive / predicted) if predicted else 0.0
        recall = float(true_positive / support) if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = dict(precision=precision, recall=recall, f1=f1, support_seconds=support)
    supported = [value for value in per_class.values() if value["support_seconds"] > 0]
    return {"accuracy": correct / total if total else 0.0,
            "macro_f1": float(np.mean([value["f1"] for value in supported])) if supported else 0.0,
            "coverage": float(confusion[:, :4].sum() / total) if total else 0.0,
            "scored_seconds": total, "per_class": per_class}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, default=ANNOTATIONS_DIR / "annotations.csv")
    parser.add_argument("--split", type=Path, default=ANNOTATIONS_DIR / "split.csv")
    parser.add_argument("--partition", choices=("development", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    annotations = validate_annotations(read_csv(args.annotations))
    split_rows = read_csv(args.split)
    group_partitions = {}
    for row in split_rows:
        group_partitions.setdefault(row["source_group"], set()).add(row["split"])
    if any(len(partitions) > 1 for partitions in group_partitions.values()):
        raise ValueError("Related source group crosses development and test partitions")
    selected = {row["video"] for row in split_rows if row["split"] == args.partition}
    total_confusion = np.zeros((4, 5), dtype=float)
    videos = []
    excluded_seconds = 0.0
    found = set()
    for settings_path in sorted(args.predictions.glob("*/run_settings.json")):
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
        source = Path(settings["video"])
        key = f"{source.parent.name}/{source.name}"
        if key not in selected:
            continue
        if key in found:
            raise ValueError(f"Duplicate predictions for {key}; use a single run directory")
        found.add(key)
        rows = read_csv(settings_path.parent / "predictions.csv")
        confusion, excluded = score_rows(rows, annotations[key], settings["analysis_fps"])
        total_confusion += confusion
        excluded_seconds += excluded
        video_metrics = metrics(confusion)
        videos.append({"video": key, "accuracy": video_metrics["accuracy"],
                       "coverage": video_metrics["coverage"], "scored_seconds": video_metrics["scored_seconds"]})
    if found != selected:
        raise ValueError(f"Missing selected videos: {sorted(selected - found)}")
    result = metrics(total_confusion)
    result.update(partition=args.partition, annotation_status="provisional manual sampled-frame labels",
                  warmup_counted=True, unknown_counted_as_error=True,
                  no_person_excluded_seconds=excluded_seconds,
                  mean_video_accuracy=float(np.mean([video["accuracy"] for video in videos])),
                  videos=videos)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(result, indent=4), encoding="utf-8")
    with (args.output / "confusion_seconds.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["truth/prediction", *LABELS, "unknown"])
        for label, values in zip(LABELS, total_confusion):
            writer.writerow([label, *values])
    with (args.output / "per_video.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=videos[0].keys())
        writer.writeheader()
        writer.writerows(videos)
    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    main()
