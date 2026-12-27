import itertools

from .schemas import Audio, Event, Gesture, Visual
from .visual_features import Sample, direction, periods


def timeline(
    rows: list[Sample], duration: float, audio: Audio, visual: Visual, gesture: Gesture
) -> list[Event]:
    events = []

    def add(start, end, category, observation, evidence, suggestion, severity="review"):
        if end > start:
            events.append(
                Event(
                    start_time=start,
                    end_time=min(end, duration),
                    category=category,
                    observation=observation,
                    severity=severity,
                    evidence=evidence,
                    suggestion=suggestion,
                )
            )

    if visual.camera_facing_pct is not None:
        for t in periods(rows, duration, lambda r: direction(r) not in (None, "forward"), minimum=1.5):
            add(
                t.start,
                t.end,
                "orientation",
                "Head turned from camera",
                "Head angle outside the forward range.",
                "Bring notes nearer to the lens if you want to face forward.",
            )
    for p in audio.pauses:
        if p.end - p.start >= 2:
            add(
                p.start,
                p.end,
                "pause",
                "Extended silence",
                "No speech detected by Silero.",
                "Check your microphone and try recording again."
                if audio.speech_detection == "none"
                else "Try a shorter pause or use the time to finish a point.",
            )
    clear = [f for f in audio.fillers if f.kind == "clear" and f.start is not None]
    for a, b in itertools.pairwise(clear):
        if b.end - a.start <= 5:
            add(
                a.start,
                b.end,
                "fillers",
                "Cluster of fillers",
                "Two or more timed hesitation sounds within five seconds.",
                "Try a quiet breath while choosing your next phrase.",
            )
    for window in audio.windows:
        if window.wpm is not None and window.wpm > 180:
            add(
                window.start,
                window.end,
                "pace",
                "Fast speaking pace",
                "Word timestamps exceed 180 WPM in this window.",
                "Pause at a clause boundary to separate the ideas.",
            )
    for t in gesture.periods or []:
        add(
            t.start,
            t.end,
            "gesture",
            "Hand movement",
            "Sustained movement relative to shoulder width.",
            "Review how the gesture fits your point.",
            "info",
        )
    merged = []
    for event in sorted(events, key=lambda e: (e.category, e.start_time)):
        if (
            merged
            and merged[-1].category == event.category
            and event.start_time <= merged[-1].end_time + 0.01
        ):
            merged[-1].end_time = max(merged[-1].end_time, event.end_time)
        else:
            merged.append(event)
    return sorted(merged, key=lambda e: e.start_time)
