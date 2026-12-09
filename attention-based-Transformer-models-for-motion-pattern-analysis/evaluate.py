"""Evaluate motion classes and automatically apply a chosen anomaly policy."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

from anomaly_policy import ACTIVITIES, LABEL_MAP, add_policy_argument, anomaly_status, save_predictions
from model import MotionTransformer


def load_inputs_and_model(data_dir, checkpoint):
    """Keep normalization identical to the original training script."""
    training = np.load(data_dir / "X_train.npy", allow_pickle=False)
    samples = np.load(data_dir / "X_test.npy", allow_pickle=False)
    labels = np.load(data_dir / "y_test.npy", allow_pickle=False)
    if samples.ndim != 3 or samples.shape[1:] != (50, 66) or len(samples) == 0:
        raise ValueError("X_test must contain sequences with shape (N, 50, 66)")
    if labels.shape != (len(samples),) or not np.isin(labels, range(len(ACTIVITIES))).all():
        raise ValueError("y_test must contain one supported integer class ID per sequence")
    if training.size == 0 or not np.isfinite(training).all() or not np.isfinite(samples).all():
        raise ValueError("Training and test coordinates must be finite and nonempty")
    mean, std = training.mean(), training.std()
    if not np.isfinite(std) or std <= 0:
        raise ValueError("Training normalization requires a positive finite standard deviation")
    normalized = ((samples - mean) / std).astype(np.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MotionTransformer(input_dim=66, d_model=128, num_layers=3,
                              heads=4, num_classes=10, seq_len=50).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()
    return samples, normalized, labels.astype(int), model, device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_policy_argument(parser)
    parser.add_argument("--data-dir", type=Path, default=Path.cwd())
    parser.add_argument("--model", type=Path, default=Path("best_model.pth"))
    parser.add_argument("--output", type=Path, default=Path("outputs") / f"evaluation_{datetime.now():%Y%m%d_%H%M%S_%f}")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    try:
        _, samples, labels, model, device = load_inputs_and_model(args.data_dir, args.model)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    predictions = []
    with torch.no_grad():
        for start in range(0, len(samples), 64):
            batch = torch.from_numpy(samples[start:start + 64]).to(device)
            predictions.extend(model(batch).argmax(dim=1).cpu().tolist())
    predictions = np.array(predictions)
    args.output.mkdir(parents=True, exist_ok=False)
    save_predictions(args.output / "predictions.csv", predictions, labels, args.anomalies)
    report = classification_report(labels, predictions, labels=list(LABEL_MAP),
                                   target_names=ACTIVITIES, output_dict=True, zero_division=0)
    metrics = {"activity_accuracy": float(np.mean(predictions == labels)),
               "activity_report": report, "anomalous_activities": args.anomalies,
               "samples": len(labels), "unit": "pose sequence", "anomaly_metrics": None}
    if args.anomalies:
        true_flags = [anomaly_status(LABEL_MAP[label], args.anomalies) for label in labels]
        predicted_flags = [anomaly_status(LABEL_MAP[label], args.anomalies) for label in predictions]
        metrics["anomaly_metrics"] = {
            "accuracy": float(np.mean(np.array(true_flags) == predicted_flags)),
            "report": classification_report(true_flags, predicted_flags, labels=["Normal", "Anomaly"],
                                            output_dict=True, zero_division=0),
            "confusion_labels": ["Normal", "Anomaly"],
            "confusion_matrix": confusion_matrix(true_flags, predicted_flags,
                                                 labels=["Normal", "Anomaly"]).tolist(),
        }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=4), encoding="utf-8")
    settings = {"model": str(args.model.resolve()), "data_dir": str(args.data_dir.resolve()),
                "anomalous_activities": args.anomalies,
                "policy_status": "configured" if args.anomalies else "unconfigured"}
    (args.output / "run_settings.json").write_text(json.dumps(settings, indent=4), encoding="utf-8")
    matrix = confusion_matrix(labels, predictions, labels=list(LABEL_MAP))
    fig, ax = plt.subplots(figsize=(12, 10))
    ConfusionMatrixDisplay(matrix, display_labels=ACTIVITIES).plot(ax=ax, xticks_rotation=45, colorbar=False)
    ax.set_title("Motion classification confusion matrix")
    fig.tight_layout()
    fig.savefig(args.output / "confusion_matrix_labeled.png", dpi=150)
    print(f"Activity accuracy: {metrics['activity_accuracy']:.2%}")
    print(classification_report(labels, predictions, labels=list(LABEL_MAP), target_names=ACTIVITIES, zero_division=0))
    if args.anomalies:
        print("Anomaly categories:", ", ".join(args.anomalies))
        print("Predicted status counts:", {status: predicted_flags.count(status) for status in ("Normal", "Anomaly")})
        print(json.dumps(metrics["anomaly_metrics"], indent=4))
    else:
        print("Anomaly policy unconfigured. Supply --anomalies to enable automatic flags.")
    print("Saved:", args.output.resolve())
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
