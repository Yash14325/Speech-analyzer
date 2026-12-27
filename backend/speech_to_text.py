"""One lazy CPU model shared by audio and video. Preserve Whisper's actual word times."""

import os
from functools import lru_cache
from threading import Lock

from faster_whisper import WhisperModel

AUDIO_FILE = "clean_audio.wav"
_lock = Lock()


@lru_cache(maxsize=1)
def _model() -> WhisperModel:
    return WhisperModel(
        os.getenv("WHISPER_MODEL", "small"), device="cpu", compute_type="int8", cpu_threads=4
    )


def transcribe_audio(audio_file: str) -> dict:
    with _lock:
        segments, _ = _model().transcribe(audio_file, language="en", word_timestamps=True)
        data, words = [], []
        for seg in segments:
            data.append({"text": seg.text.strip(), "start": seg.start, "end": seg.end})
            for item in seg.words or []:
                if item.word.strip():
                    words.append({"word": item.word.strip(), "start": item.start, "end": item.end})
    return {
        "transcript": " ".join(s["text"] for s in data).strip(),
        "segments": data,
        "word_segments": words,
    }


# For standalone testing
if __name__ == "__main__":
    data = transcribe_audio(AUDIO_FILE)
    print("Transcribed", len(data["segments"]), "segments")
