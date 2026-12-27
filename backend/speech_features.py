import math
from functools import lru_cache

import librosa
from faster_whisper.vad import get_speech_timestamps


@lru_cache(maxsize=1)
def acoustic_extractor():
    import opensmile

    return opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02, feature_level=opensmile.FeatureLevel.Functionals
    )


def speech_intervals(samples, sampling_rate=16000):
    """Shared offline Silero VAD shipped with Faster-Whisper."""
    return get_speech_timestamps(
        samples,
        sampling_rate=sampling_rate,
        min_speech_duration_ms=250,
        min_silence_duration_ms=300,
        speech_pad_ms=30,
    )


def compute_pause_ratio(audio_path, sampling_rate=16000, samples=None):
    wav = samples if samples is not None else librosa.load(audio_path, sr=sampling_rate)[0]
    speech_timestamps = speech_intervals(wav, sampling_rate)

    speech_time = sum((seg["end"] - seg["start"]) / sampling_rate for seg in speech_timestamps)

    total_duration = len(wav) / sampling_rate
    pause_time = max(total_duration - speech_time, 0)

    pause_ratio = pause_time / total_duration if total_duration > 0 else 0
    return round(pause_ratio, 2), round(pause_time, 2)


# ---------------------------
# MAIN FUNCTION
# ---------------------------
def analyze_speech(audio_file, word_segments):
    # Load audio
    y, sr = librosa.load(audio_file, sr=16000)
    duration_sec = librosa.get_duration(y=y, sr=sr)

    # -----------------------
    # Speech Rate (WPM)
    # -----------------------
    total_words = len(word_segments) if isinstance(word_segments, list) else word_segments
    wpm = round((total_words / duration_sec) * 60, 2) if duration_sec > 0 else 0

    # -----------------------
    # Pause Analysis (Silero VAD)
    # -----------------------
    pause_ratio, total_pause_time = compute_pause_ratio(audio_file, samples=y)

    # -----------------------
    # Acoustic Features (openSMILE)
    # -----------------------
    features = acoustic_extractor().process_file(audio_file)

    def get_feature(df, name_candidates, default=0.0):
        for name in name_candidates:
            if name in df.columns:
                value = float(df[name].iloc[0])
                return value if math.isfinite(value) else default
        return default

    loudness = get_feature(features, ["loudness_sma3_amean", "loudness_sma3_mean"])

    pitch_mean = get_feature(features, ["F0semitoneFrom27.5Hz_sma3nz_amean"])

    pitch_variance = get_feature(features, ["F0semitoneFrom27.5Hz_sma3nz_stddevNorm"])

    jitter = get_feature(features, ["jitterLocal_sma3nz_amean"])

    shimmer = get_feature(features, ["shimmerLocaldB_sma3nz_amean"])

    # -----------------------
    # Energy Level Mapping
    # -----------------------
    if loudness >= 0.8:
        energy_level = "high"
    elif loudness >= 0.5:
        energy_level = "medium-high"
    elif loudness >= 0.3:
        energy_level = "medium"
    else:
        energy_level = "low"

    # -----------------------
    # Confidence Score
    # -----------------------
    confidence_score = round((min(wpm, 160) / 160) * 40 + (loudness * 40) + ((1 - pause_ratio) * 20), 2)

    label = (
        "High Confidence"
        if confidence_score >= 75
        else "Moderate Confidence"
        if confidence_score >= 50
        else "Low Confidence"
    )

    # -----------------------
    # RESULTS
    # -----------------------
    results = {
        "speech_rate": round(wpm),
        "pause_ratio": pause_ratio,
        "energy_level": energy_level,
        "Energy (Loudness)": round(loudness, 3),
        "Pitch Mean (semitones)": round(pitch_mean, 2),
        "Pitch Variance": round(pitch_variance, 3),
        "Jitter": round(jitter, 4),
        "Shimmer (dB)": round(shimmer, 4),
        "Speech Duration (sec)": round(duration_sec, 2),
        "Total Pause Time (sec)": total_pause_time,
        "Total Words": total_words,
    }

    return results, confidence_score, label, wpm, total_pause_time
