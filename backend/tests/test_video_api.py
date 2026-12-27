"""Real FFmpeg/FFprobe, MediaPipe Tasks and Silero unless a test patches the boundary."""

import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event

import api
import pytest
from fastapi.testclient import TestClient
from video_analysis import media, pipeline
from video_analysis.config import settings

client = TestClient(api.app)


def generate(path, audio=True, video=True, duration=6):
    args = ["ffmpeg", "-loglevel", "error", "-y"]
    if video:
        args += ["-f", "lavfi", "-i", "color=black:size=128x224:rate=12"]
    if audio:
        args += ["-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono"]
    subprocess.run([*args, "-t", str(duration), str(path)], check=True, timeout=30)
    return path.read_bytes()


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    return generate(tmp_path_factory.mktemp("media") / "sample.mp4")


def post(data, **fields):
    return client.post(
        "/analyze-video", files={"file": ("../../unsafe.mp4", data, "text/plain")}, data=fields
    )


def test_silent_portrait(clip, tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    response = post(clip)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["topic"] is None and body["target_duration"] == 60
    assert body["media"]["height"] == 224
    assert body["audio_metrics"]["speech_detection"] == "none"
    assert body["audio_metrics"]["silence_duration"] == 6
    assert body["overall_score"] is None and body["analysis_coverage"] == 0
    assert body["visual_metrics"]["detection_pct"] == 0, body["warnings"]
    assert body["visual_metrics"]["low_light_pct"] == 100
    assert body["posture_metrics"]["stability_pct"] is None
    assert body["gesture_metrics"]["visibility_pct"] == 0
    assert body["timeline"][0]["end_time"] == 6
    json.dumps(body, allow_nan=False)
    assert not list(tmp_path.glob("vocal-persona-*"))


def test_no_audio(tmp_path):
    resp = post(generate(tmp_path / "silent.webm", audio=False), topic=" Reading ", target_duration=45)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["audio_metrics"]["wpm"] is None and data["topic"] == "Reading"
    assert any("No audio" in w for w in data["warnings"])


@pytest.mark.parametrize("data,status", [(b"", 400), (b"corrupt", 422)])
def test_invalid_cleanup(data, status, monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    assert post(data).status_code == status
    assert not list(tmp_path.glob("vocal-persona-*"))


def test_limits(clip, tmp_path, monkeypatch):
    assert post(generate(tmp_path / "short.mp4", duration=2)).status_code == 422
    assert post(generate(tmp_path / "sound.mp4", video=False)).status_code == 422
    assert post(clip, target_duration=-2).status_code == 422
    monkeypatch.setattr(media, "settings", replace(settings, max_bytes=100))
    assert post(clip).status_code == 413


def test_rotation_and_timestamps(tmp_path, clip):
    path = tmp_path / "input.mp4"
    path.write_bytes(clip)
    out = tmp_path / "landscape.mov"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-display_rotation", "90", "-i", str(path), "-c", "copy", str(out)],
        check=True,
        timeout=30,
    )
    info = media.probe(out)
    assert info.rotation in (90, 270)
    stamps = []
    for t, frame in media.frames(out, info):
        stamps.append(t)
        assert frame.shape[:2] == (128, 224)
    assert stamps == [round(i * 1000 / settings.fps) for i in range(6 * settings.fps)]


def test_streaming_webm_without_duration(tmp_path):
    path = tmp_path / "live.webm"
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=s=160x90:d=6:r=10",
            "-f",
            "webm",
            "pipe:1",
        ],
        timeout=30,
    )
    path.write_bytes(raw)
    assert media.probe(path).duration == pytest.approx(6, abs=0.11)


def test_delayed_video(tmp_path):
    path = tmp_path / "offset.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-itsoffset",
            "1",
            "-f",
            "lavfi",
            "-i",
            "color=s=96x96:r=8:d=5",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=16000:cl=mono:d=6",
            "-c:a",
            "pcm_s16le",
            str(path),
        ],
        check=True,
        timeout=30,
    )
    info = media.probe(path)
    timestamps = [t for t, _ in media.frames(path, info)]
    assert timestamps[0] == 1000
    assert timestamps[-1] == 6000 - round(1000 / settings.fps)


def test_real_face_matrix(tmp_path):
    """Exercise the Tasks Python matrix conversion with a bundled, public sample."""
    import matplotlib

    sample = Path(matplotlib.get_data_path()) / "sample_data" / "grace_hopper.jpg"
    if not sample.exists():
        pytest.skip("Matplotlib image fixture unavailable")
    path = tmp_path / "fixture.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-loop",
            "1",
            "-i",
            str(sample),
            "-t",
            "5",
            "-r",
            "6",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
        timeout=30,
    )
    response = post(path.read_bytes())
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["visual_metrics"]["detection_pct"] >= 90, body["warnings"]
    assert body["visual_metrics"]["yaw_deg"] is not None, body["warnings"]
    assert body["scores"]["camera_facing"] is not None
    assert body["overall_score"] is None


def test_bounded_concurrent_cleanup(clip, monkeypatch, tmp_path):
    entered, release = Event(), Event()

    def blocked(*args):
        entered.set()
        assert release.wait(15)
        raise subprocess.TimeoutExpired("decoder", 1)

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(pipeline, "slots", __import__("threading").BoundedSemaphore(1))
    monkeypatch.setattr(media, "probe", blocked)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(post, clip)
        assert entered.wait(10)
        try:
            assert post(clip).status_code == 429
        finally:
            release.set()
        assert first.result().status_code == 408
    assert not list(tmp_path.glob("vocal-persona-*"))


def test_audio_contract(tmp_path, monkeypatch):
    expected = {
        "transcript": "",
        "speech_metrics": {},
        "confidence_score": 0,
        "confidence_label": "Low Confidence",
        "agent_results": {},
        "final_report": "",
    }
    seen = []

    def stub(path):
        assert Path(path).read_bytes()[:4] == b"RIFF"
        seen.append(path)
        return expected

    monkeypatch.setattr(api, "run_pipeline", stub)
    data = generate(tmp_path / "audio.wav", video=False)
    response = client.post("/analyze", files={"file": ("voice.wav", data, "audio/wav")})
    assert response.json() == expected
    assert len(seen) == 1 and not Path(seen[0]).exists()


def test_spoken_media(tmp_path, monkeypatch):
    """Opt in for a real cached Whisper run. No external coaching calls."""
    import os

    from agents import jam

    if os.getenv("TEST_WHISPER") != "1":
        pytest.skip("Set TEST_WHISPER=1 with cached model and FFmpeg flite")
    monkeypatch.setattr(jam, "guidance", lambda _: [])
    monkeypatch.setattr(jam.config, "NVIDIA_API_KEY", "")
    monkeypatch.setattr(jam, "ollama", lambda _: (_ for _ in ()).throw(TimeoutError()))
    path = tmp_path / "spoken.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=s=320x180:r=10:d=12",
            "-f",
            "lavfi",
            "-i",
            "flite=text='Reading books helps me learn new ideas. I read a book every evening and share my favorite stories with friends.':voice=slt",
            "-af",
            "apad",
            "-t",
            "12",
            str(path),
        ],
        check=True,
        timeout=30,
    )
    response = post(path.read_bytes())
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["audio_metrics"]["word_count"] >= 10, data["warnings"]
    assert data["audio_metrics"]["pitch_mean_hz"] > 0
    assert data["transcript_segments"] and data["word_timestamps"]
    assert data["provider"] is None and data["scores"]["content"] is None
    assert data["practice_exercises"] and data["scores"]["fluency"] is not None
    # Same generated audio through the original API and real acoustic analysis.
    import link
    import rag.rag_pipeline

    monkeypatch.setattr(link, "run_agents", lambda state: {})
    monkeypatch.setattr(rag.rag_pipeline, "rag_enhanced_report", lambda agents: "")
    wav = tmp_path / "voice.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), str(wav)], check=True, timeout=30)
    legacy = client.post("/analyze", files={"file": ("voice.wav", wav.read_bytes(), "audio/wav")})
    assert legacy.status_code == 200, legacy.text
    assert legacy.json()["speech_metrics"]["Total Words"] >= 10
