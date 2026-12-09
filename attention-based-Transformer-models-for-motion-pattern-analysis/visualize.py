"""Animate a motion sequence with its automatic Normal/Anomaly decision."""

import argparse
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
import torch

from anomaly_policy import LABEL_MAP, add_policy_argument, anomaly_status, save_predictions
from evaluate import load_inputs_and_model


CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    (11, 13), (13, 15), (12, 14), (14, 16), (11, 12),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (27, 31),
    (24, 26), (26, 28), (28, 32), (27, 29), (29, 31), (28, 30), (30, 32),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_policy_argument(parser)
    parser.add_argument("--data-dir", type=Path, default=Path.cwd())
    parser.add_argument("--model", type=Path, default=Path("best_model.pth"))
    parser.add_argument("--index", type=int)
    parser.add_argument("--output", type=Path, default=Path("outputs") / f"visualization_{datetime.now():%Y%m%d_%H%M%S_%f}")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    try:
        raw, normalized, labels, model, device = load_inputs_and_model(args.data_dir, args.model)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    index = args.index if args.index is not None else int(np.random.default_rng().integers(len(raw)))
    if not 0 <= index < len(raw):
        parser.error("index must identify an existing test sequence")
    with torch.no_grad():
        inputs = torch.from_numpy(normalized[index:index + 1]).to(device)
        predicted = int(model(inputs).argmax(dim=1).item())
    activity = LABEL_MAP[predicted]
    status = anomaly_status(activity, args.anomalies)
    print(f"Sample {index}: Predicted={activity}; Status={status}; Ground truth={LABEL_MAP[labels[index]]}")
    args.output.mkdir(parents=True, exist_ok=False)
    save_predictions(args.output / "prediction.csv", [predicted], [labels[index]], args.anomalies)
    # Record the original dataset index, since the CSV contains only this sequence.
    (args.output / "sample_index.txt").write_text(str(index), encoding="utf-8")
    sample = raw[index]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.set_xlim(float(sample[:, 0::2].min()) - 0.05, float(sample[:, 0::2].max()) + 0.05)
    ax.set_ylim(float(sample[:, 1::2].max()) + 0.05, float(sample[:, 1::2].min()) - 0.05)
    color = {"Anomaly": "red", "Normal": "green"}.get(status, "gray")
    scatter = ax.scatter([], [], s=20, color=color)
    lines = [ax.plot([], [], lw=2, color=color)[0] for _ in CONNECTIONS]
    title = ax.set_title("")

    def update(frame):
        points = sample[frame].reshape(33, 2)
        scatter.set_offsets(points)
        for line, (start, end) in zip(lines, CONNECTIONS):
            line.set_data(points[[start, end], 0], points[[start, end], 1])
        title.set_text(f"Predicted: {activity} | {status}\nGround truth: {LABEL_MAP[labels[index]]} | Frame {frame}")
        title.set_color(color)
        return [scatter, title, *lines]

    animation = FuncAnimation(fig, update, frames=len(sample), interval=150)
    # Reserve space for the two-line prediction/status title during animation.
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    destination = args.output / f"sample_{index}.gif"
    animation.save(destination, writer="pillow", fps=7)
    print("Saved:", destination.resolve())
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
