"""Reduce each frame to non-identifying measurements. Tracking state never crosses clips."""

import logging
from contextlib import ExitStack, closing
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scripts.download_models import MODELS, ROOT, valid

from .config import settings
from .media import frames
from .schemas import Media

logger = logging.getLogger(__name__)


@dataclass
class Sample:
    time: float
    dim: bool
    faces: int | None = None
    cropped: bool = False
    angles: np.ndarray | None = None
    centered: bool | None = None
    head_speed: float | None = None
    face_speed: float | None = None
    tilt: float | None = None
    offset: float | None = None
    body_speed: float | None = None
    hands: bool | None = None
    hand_speed: float | None = None


def orientation(matrix: np.ndarray) -> np.ndarray:
    """Canonical +Z facial normal. Image right and downward pitch are positive."""
    rotation = np.asarray(matrix, dtype=float)[:3, :3]
    x, y, z = rotation[:, 2]
    return np.degrees(
        [np.arctan2(x, z), np.arctan2(-y, np.hypot(x, z)), np.arctan2(-rotation[1, 0], rotation[0, 0])]
    )


def pixels(lm, shape: tuple) -> np.ndarray:
    return np.array([lm.x * shape[1], lm.y * shape[0]])


class Tracks:
    def __init__(self):
        self.last = {}

    def smooth(self, key: str, value: np.ndarray, t: float):
        previous = self.last.get(key)
        speed = None
        if previous is not None and 0 < t - previous[0] <= 1.5 / settings.fps:
            value = settings.alpha * value + (1 - settings.alpha) * previous[1]
            speed = float(np.linalg.norm(value - previous[1]) / (t - previous[0]))
        self.last[key] = (t, value)
        return value, speed

    def face(self, s: Sample, result, shape: tuple):
        s.faces = len(result.face_landmarks)
        if s.faces != 1 or s.dim:
            return
        face = result.face_landmarks[0]
        s.cropped = any(
            not (0.01 < face[i].x < 0.99 and 0.01 < face[i].y < 0.99) for i in (10, 152, 234, 454)
        )
        width = np.linalg.norm(pixels(face[234], shape) - pixels(face[454], shape))
        if s.cropped or width < 36 or not result.facial_transformation_matrixes:
            return
        angles = orientation(result.facial_transformation_matrixes[0])
        if not np.isfinite(angles).all() or abs(angles[0]) > 90:
            return
        s.angles, s.head_speed = self.smooth("angles", angles, s.time)
        nose = face[1]
        s.centered = abs(nose.x - 0.5) <= 0.2 and abs(nose.y - 0.5) <= 0.3
        _, speed = self.smooth("nose", pixels(nose, shape), s.time)
        if speed is not None:
            s.face_speed = speed / width

    def pose(self, s: Sample, result, shape: tuple):
        if not result.pose_landmarks or s.dim or (s.faces or 0) > 1:
            return None
        points = result.pose_landmarks[0]

        def visible(p):
            return (
                min(p.visibility or 0, p.presence or 0) >= 0.65
                and 0.02 < p.x < 0.98
                and 0.02 < p.y < 0.98
            )

        if not all(visible(points[i]) for i in [11, 12]):
            return None
        left, right = sorted([pixels(points[i], shape) for i in (11, 12)], key=lambda p: p[0])
        width = np.linalg.norm(right - left)
        if width < 0.12 * shape[1]:
            return None
        delta = right - left
        mid = (left + right) / 2
        s.tilt = abs(np.degrees(np.arctan2(delta[1], delta[0])))
        if visible(points[0]):
            s.offset = (pixels(points[0], shape)[0] - mid[0]) / width
        _, speed = self.smooth("shoulders", mid, s.time)
        if speed is not None:
            s.body_speed = speed / width
        return mid, width

    def hand(self, s: Sample, result, shape: tuple, body):
        s.hands = bool(result.hand_landmarks)
        if body is None or not s.hands:
            return
        mid, width = body
        speeds = []
        labels = [h[0].category_name for h in result.handedness if h]
        if len(set(labels)) != len(result.hand_landmarks):
            return
        for label, hand in zip(labels, result.hand_landmarks):
            center = np.mean([pixels(hand[i], shape) for i in (0, 5, 9, 13, 17)], axis=0)
            _, speed = self.smooth(label, (center - mid) / width, s.time)
            if speed is not None:
                speeds.append(speed)
        if speeds:
            s.hand_speed = max(speeds)


@lru_cache(maxsize=3)
def model_data(kind: str) -> bytes:
    path = ROOT / f"{MODELS[kind]}.task"
    if not valid(path, kind):
        raise ValueError("Missing or damaged model")
    return path.read_bytes()


def measure(path: Path, media: Media, warnings: list[str]) -> tuple[list[Sample], set[str]]:
    import mediapipe as mp

    vision = mp.tasks.vision
    specs = {
        "face": (
            vision.FaceLandmarker,
            vision.FaceLandmarkerOptions,
            {"num_faces": 2, "output_facial_transformation_matrixes": True},
        ),
        "pose": (vision.PoseLandmarker, vision.PoseLandmarkerOptions, {"num_poses": 1}),
        "hand": (vision.HandLandmarker, vision.HandLandmarkerOptions, {"num_hands": 2}),
    }
    tracks = Tracks()
    rows = []
    with ExitStack() as stack:
        detectors = {}
        for kind, (task, options, extra) in specs.items():
            try:
                base = mp.tasks.BaseOptions(model_asset_buffer=model_data(kind))
                opts = options(base_options=base, running_mode=vision.RunningMode.VIDEO, **extra)
                detectors[kind] = stack.enter_context(task.create_from_options(opts))
            except (ValueError, RuntimeError, OSError) as exc:
                logger.warning("Cannot initialize %s (%s)", kind, type(exc).__name__)
                warnings.append(f"Missing or unusable {kind} model. Run scripts/download_models.py.")
        with closing(frames(path, media)) as stream:
            for ms, rgb in stream:
                if ms >= media.duration * 1000:
                    break
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                row = Sample(ms / 1000, cv2.mean(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))[0] < 40)
                body = None
                for kind, detector in list(detectors.items()):
                    try:
                        result = detector.detect_for_video(image, ms)
                        if kind == "face":
                            tracks.face(row, result, rgb.shape)
                        elif kind == "pose":
                            body = tracks.pose(row, result, rgb.shape)
                        else:
                            tracks.hand(row, result, rgb.shape, body)
                    except (RuntimeError, ValueError, IndexError) as exc:
                        logger.warning("%s inference failed (%s)", kind, type(exc).__name__)
                        warnings.append(
                            f"{kind.title()} tracking failed. Related measurements excluded."
                        )
                        del detectors[kind]
                rows.append(row)
    return rows, set(detectors)
