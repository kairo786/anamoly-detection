"""Map supported motion classes to an application-specific anomaly policy."""

import csv


ACTIVITIES = (
    "JumpingJack", "SoccerJuggling", "HammerThrow", "BodyWeightSquats",
    "WallPushups", "TaiChi", "JumpRope", "WritingOnBoard",
    "HandstandPushups", "TennisSwing",
)
LABEL_MAP = dict(enumerate(ACTIVITIES))


def add_policy_argument(parser):
    parser.add_argument(
        "--anomalies", nargs="+", choices=ACTIVITIES, default=[],
        help="Motion categories to flag as anomalous; omit to leave policy unconfigured",
    )


def anomaly_status(activity, anomalies):
    """An unknown label must never silently become a normal prediction."""
    if not set(anomalies).issubset(ACTIVITIES):
        raise ValueError("Anomaly policy contains an unsupported activity")
    if activity not in ACTIVITIES:
        return "Unknown"
    if not anomalies:
        return "Unconfigured"
    return "Anomaly" if activity in anomalies else "Normal"


def save_predictions(path, predicted_ids, true_ids, anomalies):
    """Save sequence decisions; truth is for evaluation, not prediction."""
    if len(predicted_ids) != len(true_ids):
        raise ValueError("Prediction and ground-truth lengths differ")
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_index", "predicted_activity", "predicted_status",
                         "true_activity", "true_status"])
        for index, (predicted, truth) in enumerate(zip(predicted_ids, true_ids)):
            activity = LABEL_MAP.get(int(predicted), "unknown")
            true_activity = LABEL_MAP.get(int(truth), "unknown")
            writer.writerow([index, activity, anomaly_status(activity, anomalies),
                             true_activity, anomaly_status(true_activity, anomalies)])
