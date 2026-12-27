"""Heuristic rubric. Evidence availability determines the denominator."""

from statistics import mean

from .config import settings
from .schemas import Audio, Breakdown, Content, Posture, Visual


def score(
    audio: Audio,
    visual: Visual,
    posture: Posture,
    content: Content | None,
    duration: float,
    target: int,
) -> dict:
    categories = {}
    ratings = content.ratings if content else None
    if ratings:
        text = ratings.model_dump(
            exclude={"sentence_clarity", "grammar", "vocabulary"}, exclude_none=True
        )
        categories["content"] = (
            mean(text.values()),
            ", ".join(f"{k.replace('_', ' ')} {v:g}" for k, v in text.items()),
        )
    else:
        categories["content"] = (None, "No validated content review.")
    enough = (audio.word_count or 0) >= 10 and (audio.speaking_duration or 0) >= 3
    if enough and audio.filler_count is not None and audio.repeated_words is not None:
        count = audio.filler_count + len(audio.repeated_words)
        categories["fluency"] = (
            100 - 600 * count / audio.word_count,
            f"{audio.filler_count} clear fillers and {len(audio.repeated_words)} immediate repeats across {audio.word_count} words.",
        )
    else:
        categories["fluency"] = (None, "Needs ten transcribed words and three seconds of speech.")
    if (
        enough
        and audio.wpm is not None
        and audio.loudness_sd_db is not None
        and audio.pitch_sd_hz is not None
    ):
        variety = min(1, max(audio.pitch_sd_hz / 15, audio.loudness_sd_db / 4))
        categories["vocal_delivery"] = (
            80 - max(0, 105 - audio.wpm, audio.wpm - 170) + 20 * variety,
            f"{audio.wpm:g} WPM, pitch SD {audio.pitch_sd_hz:g} Hz, level SD {audio.loudness_sd_db:g} dB.",
        )
    else:
        categories["vocal_delivery"] = (None, "Needs a measurable pace, pitch and level variation.")
    facing = visual.camera_facing_pct
    categories["camera_facing"] = (
        facing,
        f"Facing the camera in {facing:g}% of usable samples. Head direction only."
        if facing is not None
        else "Insufficient single-face orientation evidence.",
    )
    stable = posture.stability_pct
    categories["body_language"] = (
        min(100, stable + 10) if stable is not None else None,
        f"{stable:g}% stable shoulder tracking. Gestures are unscored."
        if stable is not None
        else "Insufficient unambiguous shoulder tracking.",
    )
    categories["clarity"] = (
        (
            mean([ratings.sentence_clarity, ratings.grammar, ratings.vocabulary]),
            f"Sentence clarity {ratings.sentence_clarity:g}, grammar {ratings.grammar:g}, vocabulary {ratings.vocabulary:g}.",
        )
        if ratings
        else (None, "No validated language review.")
    )
    if audio.speech_detection == "detected":
        error = abs(duration - target) / target
        use = audio.speaking_duration / duration
        categories["time_management"] = (
            100 - 100 * max(0, error - 0.05) - 100 * max(0, 0.65 - use),
            f"{audio.speaking_duration:g}s of speech in {duration:.1f}s, target {target}s.",
        )
    else:
        categories["time_management"] = (None, "Less than three seconds of detected speech.")
    weights = dict(zip(categories, settings.weights, strict=True))
    scores = {
        k: round(min(100, max(0, v)), 2) if v is not None else None for k, (v, _) in categories.items()
    }
    coverage = sum(weights[k] for k, v in scores.items() if v is not None)
    breakdown = {
        k: Breakdown(
            score=v,
            weight=weights[k],
            effective_weight=round(weights[k] * 100 / coverage, 2) if coverage and v is not None else 0,
            evidence=categories[k][1],
        )
        for k, v in scores.items()
    }
    overall = None
    if coverage >= 50 and enough:
        overall = round(sum(v * weights[k] for k, v in scores.items() if v is not None) / coverage, 1)
    return {
        "scores": scores,
        "score_breakdown": breakdown,
        "analysis_coverage": coverage,
        "overall_score": overall,
    }
