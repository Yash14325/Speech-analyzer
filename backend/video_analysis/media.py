"""Bounded local media decoding. Both outputs use the same zero-based presentation clock."""

import json
import math
import subprocess
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
from threading import Timer
from typing import BinaryIO

import cv2
import numpy as np
from fastapi import HTTPException

from .config import settings
from .schemas import Media

INPUT = [
    "-v",
    "error",
    "-protocol_whitelist",
    "file",
    "-format_whitelist",
    "mov,matroska,webm,avi",
    "-max_alloc",
    "134217728",
    "-threads",
    "2",
]


def save_upload(source: BinaryIO, path: Path) -> None:
    with path.open("xb") as out:
        while chunk := source.read(1024**2):
            if out.tell() + len(chunk) > settings.max_bytes:
                raise HTTPException(413, "Video exceeds the configured size limit.")
            out.write(chunk)
        if not out.tell():
            raise HTTPException(400, "Empty recording.")


def run(cmd: list[str]) -> bytes:
    try:
        return subprocess.run(
            cmd,
            shell=False,
            timeout=settings.timeout,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ).stdout
    except subprocess.CalledProcessError:
        raise HTTPException(422, "Corrupt media or unsupported container or codec.") from None


def probe(path: Path) -> Media:
    try:
        return _probe(path)
    except (ValueError, KeyError, TypeError, OverflowError):
        raise HTTPException(422, "Invalid stream metadata.") from None


def _probe(path: Path) -> Media:
    args = ["ffprobe", *INPUT]
    data = json.loads(
        run(
            [
                *args,
                "-show_entries",
                "format=format_name,duration,start_time:stream=index,codec_type,codec_name,width,height,avg_frame_rate,r_frame_rate,duration,start_time:stream_tags=rotate:stream_side_data=rotation:stream_disposition=attached_pic",
                "-of",
                "json",
                str(path),
            ]
        )
    )
    streams = data.get("streams", [])
    v = next(
        (
            s
            for s in streams
            if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")
        ),
        None,
    )
    if not v:
        raise HTTPException(422, "A video stream is required.")
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if v.get("codec_name") not in {
        "h264",
        "hevc",
        "vp8",
        "vp9",
        "av1",
        "mpeg4",
        "mjpeg",
        "mpeg2video",
        "prores",
        "h263",
        "ffv1",
    }:
        raise HTTPException(415, "Unsupported video codec. Export H.264 MP4 or VP9 WebM.")
    w, h = v.get("width", 0), v.get("height", 0)
    rotation = (
        int(
            next(
                (s["rotation"] for s in v.get("side_data_list", []) if "rotation" in s),
                v.get("tags", {}).get("rotate", 0),
            )
        )
        % 360
    )
    rate = v.get("avg_frame_rate")
    if rate in (None, "0/0", "0/1"):
        rate = v.get("r_frame_rate", "0")
    try:
        fps = float(Fraction(rate))
    except (ValueError, ZeroDivisionError):
        fps = 0
    if not (
        0 < fps <= 240
        and min(w, h) >= 32
        and max(w, h) <= 8192
        and w * h <= 17000000
        and rotation % 90 == 0
    ):
        raise HTTPException(422, "Invalid or excessive dimensions, rotation or frame rate.")
    origin = float(data["format"].get("start_time", 0))
    offset = max(0, float(v.get("start_time", origin)) - origin)
    duration = float(data["format"].get("duration", 0))
    if not duration and v.get("duration"):
        duration = offset + float(v["duration"])
    if not duration:
        # Non-seekable MediaRecorder WebM often omits duration. Read packet times only.
        rows = run(
            [
                *args,
                "-select_streams",
                str(v["index"]),
                "-read_intervals",
                f"%+{settings.maximum + 2}",
                "-show_entries",
                "packet=pts_time,duration_time",
                "-of",
                "csv=p=0",
                str(path),
            ]
        )
        for row in rows.splitlines():
            parts = row.split(b",")
            if parts[0] and parts[0] != b"N/A":
                span = float(parts[1]) if len(parts) > 1 and parts[1] not in (b"", b"N/A") else 1 / fps
                duration = max(duration, float(parts[0]) + span - origin)
    if not math.isfinite(duration) or not settings.minimum <= duration <= settings.maximum:
        raise HTTPException(
            422, f"Record between {settings.minimum:g} and {settings.maximum:g} seconds."
        )
    return Media(
        duration=duration,
        width=w,
        height=h,
        fps=fps,
        rotation=rotation,
        video_index=v["index"],
        video_offset=offset,
        audio_index=a["index"] if a else None,
    )


def decode(path: Path, index: int, duration: float) -> list[str]:
    return [
        "ffmpeg",
        "-nostdin",
        "-xerror",
        *INPUT,
        "-i",
        str(path),
        "-map",
        f"0:{index}",
        "-t",
        str(duration),
        "-threads",
        "2",
        "-filter_threads",
        "2",
    ]


def extract_audio(path: Path, media: Media) -> Path | None:
    if media.audio_index is None:
        return None
    wav = path.with_suffix(".wav")
    run(
        [
            *decode(path, media.audio_index, media.duration),
            "-af",
            "aresample=16000:async=1:first_pts=0,apad",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(wav),
        ]
    )
    return wav


def frames(path: Path, media: Media) -> Iterator[tuple[int, np.ndarray]]:
    # FFmpeg autorotates before filtering. fps resamples PTS, never frame indices.
    w, h = media.width, media.height
    if media.rotation in (90, 270):
        w, h = h, w
    scale = min(1, settings.edge / max(w, h))
    w, h = max(1, round(w * scale)), max(1, round(h * scale))
    filters = f"fps={settings.fps}:round=near,scale={w}:{h}:flags=area"
    cmd = [
        *decode(path, media.video_index, media.duration),
        "-vf",
        filters,
        "-fps_mode",
        "passthrough",
        "-pix_fmt",
        "bgr24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    with subprocess.Popen(cmd, shell=False, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        # Include inference time while the decoder waits on the pipe.
        timer = Timer(settings.timeout + media.duration, proc.kill)
        timer.daemon = True
        timer.start()
        count = 0
        try:
            while raw := proc.stdout.read(w * h * 3):
                if len(raw) != w * h * 3:
                    raise HTTPException(422, "Incomplete video frame.")
                bgr = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
                if settings.mirrored:
                    bgr = cv2.flip(bgr, 1)
                pts = (round(media.video_offset * settings.fps) + count) / settings.fps
                yield round(1000 * pts), cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                count += 1
            if not timer.is_alive():
                raise HTTPException(408, "Frame processing exceeded VIDEO_TIMEOUT.")
            if proc.wait(timeout=3) or not count:
                raise HTTPException(422, "Video stream could not be decoded.")
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.kill()
