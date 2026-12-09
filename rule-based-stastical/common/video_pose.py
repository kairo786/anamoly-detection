"""Find reusable pose observations or extract them for a new original video."""

import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np

from common.paths import POSE_CACHE_DIR


def load_pose_observations(video, model, sample_fps=12, max_size=960, force=False):
    import cv2

    video, model = Path(video).resolve(), Path(model).resolve()
    if not video.is_file() or not model.is_file():
        raise ValueError("Video or MediaPipe pose model file does not exist")
    capture = cv2.VideoCapture(str(video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        width, height = capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if not capture.isOpened() or not math.isfinite(fps) or not 0 < fps <= 240 or min(width, height) <= 0:
            raise ValueError("Cannot read source video metadata")
        factor = min(1, max_size / max(width, height))
        expected_size = (max(2, round(width * factor) // 2 * 2), max(2, round(height * factor) // 2 * 2))
        expected_fps = fps / max(1, round(fps / sample_fps))
    finally:
        capture.release()
    if not force:
        for path in sorted(POSE_CACHE_DIR.glob("*.json"), reverse=True):
            settings = json.loads(path.read_text(encoding="utf-8"))
            if Path(settings["video"]).resolve() != video or Path(settings["model"]).resolve() != model:
                continue
            if (not math.isclose(settings["analysis_fps"], expected_fps)
                    or (settings["width"], settings["height"]) != expected_size):
                continue
            if ("source_mtime_ns" in settings and
                    (settings["source_mtime_ns"] != video.stat().st_mtime_ns or settings["source_size"] != video.stat().st_size)):
                continue
            cache = path.with_suffix(".npz")
            if cache.is_file():
                settings["pose_cache_file"] = str(cache)
                return settings
    return extract_pose(video, model, sample_fps, max_size)


def extract_pose(video, model, sample_fps, max_size):
    import cv2
    import mediapipe as mp

    capture = cv2.VideoCapture(str(video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(fps) or not 0 < fps <= 240:
            raise ValueError("Cannot read the video or reliable source FPS")
        stride = max(1, round(fps / sample_fps))
        success, frame = capture.read()
        if not success:
            raise ValueError("Video has no readable frames")
        height, width = frame.shape[:2]
        factor = min(1, max_size / max(height, width))
        size = (max(2, round(width * factor) // 2 * 2), max(2, round(height * factor) // 2 * 2))
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO, num_poses=1,
            min_pose_detection_confidence=0.6, min_pose_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        times, landmarks, worlds = [], [], []
        frame_index = 0
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as pose:
            while success:
                timestamp = frame_index / fps
                rgb = cv2.cvtColor(cv2.resize(frame, size), cv2.COLOR_BGR2RGB)
                result = pose.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), round(timestamp * 1000))
                times.append(timestamp)
                landmarks.append(np.array([[p.x, p.y, p.visibility, p.presence] for p in result.pose_landmarks[0]])
                                 if result.pose_landmarks else np.full((33, 4), np.nan))
                worlds.append(np.array([[p.x, p.y, p.z] for p in result.pose_world_landmarks[0]])
                              if result.pose_landmarks else np.full((33, 3), np.nan))
                for _ in range(stride - 1):
                    if not capture.grab():
                        break
                frame_index += stride
                success, frame = capture.read()
        POSE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache = POSE_CACHE_DIR / f"{video.stem}_{datetime.now():%Y%m%d_%H%M%S_%f}.npz"
        np.savez_compressed(cache, times=np.array(times), landmarks=np.array(landmarks), world=np.array(worlds))
        settings = {"video": str(video), "model": str(model), "original_fps": fps,
                    "analysis_fps": fps / stride, "width": size[0], "height": size[1],
                    "camera_marked_moving": False, "pose_cache_file": str(cache),
                    "source_size": video.stat().st_size, "source_mtime_ns": video.stat().st_mtime_ns,
                    "pose_cache_sha256": hashlib.sha256(cache.read_bytes()).hexdigest()}
        cache.with_suffix(".json").write_text(json.dumps(settings, indent=4), encoding="utf-8")
        return settings
    finally:
        capture.release()
