"""Shared project locations and lookup of reusable pose observations."""

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ANNOTATIONS_DIR = PROJECT_ROOT / "annotations"
POSE_CACHE_DIR = PROJECT_ROOT / "pose_cache"


def resolve_pose_cache(folder):
    """Find shared, legacy, or referenced pose data without changing it."""
    current = Path(folder).resolve()
    visited = set()
    while current not in visited:
        visited.add(current)
        if current.is_file() and current.suffix == ".npz":
            return current
        settings_path = current / "run_settings.json"
        settings = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.is_file() else {}
        shared_path = settings.get("pose_cache_file")
        if shared_path and Path(shared_path).is_file():
            return Path(shared_path)
        legacy_path = current / "raw_landmarks.npz"
        if legacy_path.is_file():
            return legacy_path
        reference = settings.get("observation_cache")
        if not reference:
            break
        current = Path(reference).resolve()
    raise FileNotFoundError(f"No raw pose cache found for {folder}")


def has_pose_cache(folder):
    try:
        resolve_pose_cache(folder)
        return True
    except (FileNotFoundError, OSError, ValueError):
        return False
