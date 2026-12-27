from collections.abc import Callable

import numpy as np

from .config import settings
from .schemas import Gesture, Interval, Posture, Visual
from .vision import Sample


def periods(
    rows: list[Sample],
    duration: float,
    test: Callable[[Sample], bool],
    minimum: float = 0.5,
    gap: float = 0,
) -> list[Interval]:
    spans = []
    for row in rows:
        if not test(row):
            continue
        end = min(duration, row.time + 1 / settings.fps)
        if spans and row.time - spans[-1].end <= gap + 0.001:
            spans[-1].end = end
        else:
            spans.append(Interval(start=row.time, end=end))
    return [p for p in spans if p.end - p.start >= minimum - 0.001]


def direction(row: Sample) -> str | None:
    if row.angles is None:
        return None
    yaw, pitch, _ = row.angles
    if abs(pitch) > settings.pitch:
        return "down" if pitch > 0 else "up"
    if abs(yaw) > settings.yaw:
        return "right" if yaw > 0 else "left"
    return "forward"


def summarize(rows: list[Sample], duration: float, available: set[str], warnings: list[str]):
    v, p, g = Visual(), Posture(), Gesture()
    if not rows:
        warnings.append("No usable video samples.")
        return v, p, g

    def pct(group, fn):
        return round(100 * sum(bool(fn(s)) for s in group) / len(group), 2)

    def seconds(group, fn):
        return round(sum(min(1 / settings.fps, duration - s.time) for s in group if fn(s)), 3)

    def mean(values):
        known = [value for value in values if value is not None]
        return round(float(np.mean(known)), 3) if known else None

    v.low_light_pct = pct(rows, lambda s: s.dim)
    if v.low_light_pct > 20:
        warnings.append("Low light in part of the video. Try facing a window.")
    if len(rows) / settings.fps < duration * 0.85:
        warnings.append("Video samples cover too little of the recording for reliable visual scores.")
        return v, p, g
    faces = [s for s in rows if s.angles is not None]
    multiple = any((s.faces or 0) > 1 for s in rows)
    if "face" in available:
        v.detection_pct = pct(rows, lambda s: s.faces)
        v.visibility_pct = pct(rows, lambda s: s.angles is not None)
        v.multiple_faces_pct = pct(rows, lambda s: s.faces == 2)
        v.undetected_seconds = seconds(rows, lambda s: s.faces == 0)
        v.out_of_frame_seconds = seconds(rows, lambda s: s.cropped)
        if multiple:
            warnings.append(
                "Multiple faces detected. Individual orientation and body movement are excluded."
            )
            return v, p, g
        if len(faces) / len(rows) >= settings.visibility:
            v.yaw_deg, v.pitch_deg, v.roll_deg = [mean(a) for a in zip(*(s.angles for s in faces))]
            v.camera_facing_pct = pct(faces, lambda s: direction(s) == "forward")
            for side in ["forward", "left", "right", "down", "up"]:
                setattr(v, side + "_seconds", seconds(faces, lambda s, side=side: direction(s) == side))
            v.centered_pct = pct(faces, lambda s: s.centered)
            v.rapid_movement_seconds = seconds(faces, lambda s: (s.head_speed or 0) > 80)
            v.landmark_motion_per_sec = mean(s.face_speed for s in faces)
        else:
            warnings.append("Insufficient single-face visibility. Head orientation is unavailable.")
    elif multiple:
        warnings.append("Multiple faces detected before tracking stopped. Body movement excluded.")
        return v, p, g
    if "pose" in available:
        body = [s for s in rows if s.tilt is not None]
        p.visibility_pct = round(100 * len(body) / len(rows), 2)
        speeds = [s for s in body if s.body_speed is not None]
        if len(body) / len(rows) >= settings.visibility and len(speeds) >= settings.fps:
            p.shoulder_tilt_deg = mean(s.tilt for s in body)
            offsets = [s for s in body if s.offset is not None]
            if len(offsets) / len(rows) >= settings.visibility:
                p.head_offset_widths = mean(abs(s.offset) for s in offsets)
                p.lean_left_seconds = seconds(offsets, lambda s: s.offset < -0.2)
                p.lean_right_seconds = seconds(offsets, lambda s: s.offset > 0.2)
            else:
                warnings.append("Head alignment and leaning require a visible nose and both shoulders.")
            p.movement_per_sec = mean(s.body_speed for s in speeds)
            sways = periods(rows, duration, lambda s: (s.body_speed or 0) > 0.35, minimum=1)
            p.changes = len(sways)
            p.sway_seconds = round(sum(t.end - t.start for t in sways), 3)
            p.stability_pct = round(100 * max(0, 1 - p.sway_seconds / (len(speeds) / settings.fps)), 2)
        else:
            warnings.append("Shoulders are not reliably visible. Posture is unavailable.")
    if "hand" in available:
        g.visibility_pct = pct(rows, lambda s: s.hands)
        motion = [s.hand_speed for s in rows if s.hand_speed is not None]
        if len(motion) >= settings.fps * 2 and "pose" in available:
            g.intensity_per_sec = mean(motion)
            g.periods = periods(rows, duration, lambda s: (s.hand_speed or 0) > 0.55, gap=0.3)
            g.gestures_per_minute = round(60 * len(g.periods) / duration, 2)
            g.repetitive_bouts = sum(c.start - a.start <= 5 for a, c in zip(g.periods, g.periods[2:]))
        else:
            warnings.append("Too little simultaneous hand and shoulder tracking for gesture rates.")
    return v, p, g
