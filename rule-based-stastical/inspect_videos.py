"""Create metadata and evenly spaced contact sheets without changing originals."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from common.paths import resolve_pose_cache


def inspect_video(video, output, make_sheet, interval=0):
    capture = cv2.VideoCapture(str(video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = count / fps if fps > 0 else 0
        info = {"video": str(video), "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)), "fps": fps,
                "frames": count, "duration_seconds": duration}
        if not make_sheet:
            return info
        frame_numbers = np.linspace(0, max(0, count - 2), 16).astype(int)
        if interval:
            frame_numbers = np.arange(0, count - 1, max(1, round(fps * interval)))
        page_size = 24 if interval else 16
        sheet = np.full(((page_size // 4) * 260, 4 * 400, 3), 24, dtype=np.uint8)
        for absolute_index, frame_number in enumerate(frame_numbers):
            index = absolute_index % page_size
            if index == 0:
                sheet.fill(24)
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_number))
            success, frame = capture.read()
            if not success:
                continue
            height, width = frame.shape[:2]
            factor = min(400 / width, 230 / height)
            thumb = cv2.resize(frame, (round(width * factor), round(height * factor)))
            top = index // 4 * 260
            left = index % 4 * 400
            x = left + (400 - thumb.shape[1]) // 2
            sheet[top:top + thumb.shape[0], x:x + thumb.shape[1]] = thumb
            cv2.putText(sheet, f"{video.stem}  {frame_number / fps:.2f}s", (left + 8, top + 251),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            if index == page_size - 1 or absolute_index == len(frame_numbers) - 1:
                suffix = f"_{absolute_index // page_size + 1:02d}" if interval else ""
                cv2.imwrite(str(output / f"{video.parent.name}_{video.stem}_contact{suffix}.jpg"), sheet)
        return info
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "inspection")
    parser.add_argument("--category", default="active", help="Category to render; all renders every category")
    parser.add_argument("--predictions", type=Path, help="Summarize a completed batch prediction directory")
    parser.add_argument("--interval", type=float, default=0, help="Seconds between raw annotation frames; 0 uses 16 frames")
    parser.add_argument("--render", action="store_true", help="Render cached-rule predictions before summarizing")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.predictions:
        if args.render:
            for settings_path in sorted(args.predictions.glob("*/run_settings.json")):
                render_cached_predictions(settings_path.parent)
        summarize_predictions(args.predictions, args.output)
        return
    rows = []
    for video in sorted(args.data.rglob("*.mp4")):
        info = inspect_video(video, args.output, args.category == "all" or video.parent.name == args.category, args.interval)
        rows.append(info)
        print(f"{video.parent.name}/{video.name}: {info['width']}x{info['height']}, "
              f"{info['fps']:.2f} FPS, {info['duration_seconds']:.2f}s", flush=True)
    if rows:
        with (args.output / "metadata.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


def summarize_predictions(root, output):
    """Prediction shares are diagnostics, never ground-truth accuracy."""
    summaries = []
    folders = [folder for folder in sorted(root.iterdir()) if (folder / "run_settings.json").is_file()]
    columns = min(4, max(1, len(folders)))
    overview_rows = max(1, (min(16, len(folders)) + columns - 1) // columns)
    overview = np.full((overview_rows * 290, columns * 400, 3), 24, dtype=np.uint8)
    for index, folder in enumerate(folders):
        settings_path = folder / "run_settings.json"
        if not settings_path.is_file():
            continue
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
        with (folder / "predictions.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        counts = Counter(row["action"] for row in rows)
        poses = np.load(folder / "pose_points.npz")
        pose_valid = np.isfinite(poses["points"]).any(axis=(1, 2))
        capture = cv2.VideoCapture(str(folder / "predictions.mp4"))
        output_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if output_count != len(rows) or len(poses["times"]) != len(rows):
            raise RuntimeError(f"Output frame counts do not match: {folder}")
        source = Path(settings["video"])
        summary = {"video": f"{source.parent.name}/{source.name}", "analyzed_frames": len(rows),
                   "valid_pose_percent": round(100 * pose_valid.mean(), 1)}
        for label in ("inactive", "active", "walking", "running", "unknown"):
            summary[f"{label}_percent"] = round(100 * counts[label] / len(rows), 1)
        summary["prediction_video"] = str(folder / "predictions.mp4")
        summaries.append(summary)
        print(summary, flush=True)
        capture.set(cv2.CAP_PROP_POS_FRAMES, output_count // 2)
        success, frame = capture.read()
        capture.release()
        if success and index < 16:
            height, width = frame.shape[:2]
            factor = min(400 / width, 250 / height)
            thumb = cv2.resize(frame, (round(width * factor), round(height * factor)))
            top, left = index // columns * 290, index % columns * 400
            x = left + (400 - thumb.shape[1]) // 2
            overview[top:top + thumb.shape[0], x:x + thumb.shape[1]] = thumb
            cv2.putText(overview, summary["video"], (left + 8, top + 276),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        inspect_video(folder / "predictions.mp4", output, True)
    if summaries:
        with (output / "diagnostic_summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=summaries[0].keys())
            writer.writeheader()
            writer.writerows(summaries)
        cv2.imwrite(str(output / "skeleton_overview.jpg"), overview)


def render_cached_predictions(folder):
    """Render revised decisions from saved poses without running MediaPipe again."""
    from common.pose_features import FEATURE_NAMES, PoseSettings, draw_overlay

    target = folder / "predictions.mp4"
    if target.exists():
        raise ValueError(f"Refusing to overwrite {target}")
    settings = json.loads((folder / "run_settings.json").read_text(encoding="utf-8"))
    cache = np.load(resolve_pose_cache(folder))
    with (folder / "predictions.csv").open(encoding="utf-8") as handle:
        predictions = list(csv.DictReader(handle))
    if len(predictions) != len(cache["times"]):
        raise ValueError("Cache and prediction lengths differ")
    capture = cv2.VideoCapture(settings["video"])
    size = (settings["width"], settings["height"])
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), settings["analysis_fps"], size)
    if not capture.isOpened() or not writer.isOpened():
        capture.release()
        writer.release()
        raise RuntimeError("Cannot open source or output video")
    pose_settings = settings.get("pose_settings", settings.get("rules", {}))
    rules = PoseSettings(**{name: value for name, value in pose_settings.items()
                            if name in PoseSettings.__dataclass_fields__})
    decoded_index = 0
    try:
        for row, raw in zip(predictions, cache["landmarks"]):
            target_index = int(row["frame"])
            while decoded_index < target_index:
                if not capture.grab():
                    raise RuntimeError("Unexpected source end while rendering")
                decoded_index += 1
            success, frame = capture.read()
            decoded_index += 1
            if not success:
                raise RuntimeError("Cannot read requested source frame")
            frame = cv2.resize(frame, size)
            landmarks = [SimpleNamespace(x=p[0], y=p[1], visibility=p[2], presence=p[3]) for p in raw]
            features = {name: float(row[name]) for name in FEATURE_NAMES if row.get(name)}
            draw_overlay(cv2, frame, landmarks, row["action"], row["anomaly"], features, row["reason"], rules)
            writer.write(frame)
    finally:
        capture.release()
        writer.release()
    print(f"Rendered: {folder.name}", flush=True)


if __name__ == "__main__":
    main()
