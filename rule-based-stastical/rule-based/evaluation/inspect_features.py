"""Print development feature ranges for diagnosis, not for making labels."""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluate_rules import read_csv, validate_annotations
from common.pose_features import FEATURE_NAMES
from common.paths import ANNOTATIONS_DIR


root = Path(sys.argv[1])
annotations = validate_annotations(read_csv(ANNOTATIONS_DIR / "annotations.csv"))
development = {row["video"] for row in read_csv(ANNOTATIONS_DIR / "split.csv")
               if row["split"] == "development"}
for path in sorted(root.glob("*/run_settings.json")):
    settings = json.loads(path.read_text(encoding="utf-8"))
    source = Path(settings["video"])
    key = f"{source.parent.name}/{source.name}"
    if key not in development:
        raise ValueError("This diagnostic is restricted to development sources")
    groups = defaultdict(list)
    for row in read_csv(path.parent / "predictions.csv"):
        timestamp = float(row["time_seconds"])
        segment = next(item for item in annotations[key] if item[0] <= timestamp < item[1])
        groups[segment[2]].append(row)
    print(key)
    for label, rows in groups.items():
        print(" ", label, dict(Counter(row["action"] for row in rows)))
        print("  Reasons:", dict(Counter(row["reason"] for row in rows)))
        for feature in FEATURE_NAMES:
            values = [float(row[feature]) for row in rows if row.get(feature) and np.isfinite(float(row[feature]))]
            if values:
                print(" ", feature, np.round(np.percentile(values, [10, 50, 90]), 3).tolist())
