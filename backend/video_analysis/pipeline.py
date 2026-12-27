"""FastAPI integration and request lifetime."""

import logging
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore
from time import monotonic
from typing import Annotated, BinaryIO, Literal

from agent import run_agents
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from . import audio, media, vision
from .config import settings
from .schemas import Report
from .timeline import timeline
from .visual_features import summarize

logger = logging.getLogger(__name__)

router = APIRouter()
slots = BoundedSemaphore(settings.workers)


class VideoLimit:
    """Limit multipart bodies, including streamed uploads, before spooling to disk."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope["path"].rstrip("/") != "/analyze-video"
            or scope["method"] != "POST"
        ):
            return await self.app(scope, receive, send)
        limit = settings.max_bytes + 65536
        length = dict(scope["headers"]).get(b"content-length", b"0")
        if length.isdigit() and int(length) > limit:
            return await JSONResponse({"detail": "Upload too large."}, 413)(scope, receive, send)
        received = 0

        async def limited():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit:
                raise HTTPException(413, "Upload too large.")
            return message

        await self.app(scope, limited, send)


def process(source: BinaryIO, topic: str | None, target: int) -> Report:
    started = monotonic()
    warnings = []
    with TemporaryDirectory(prefix="vocal-persona-") as folder:
        path = Path(folder) / "recording.bin"
        media.save_upload(source, path)
        info = media.probe(path)
        wav = media.extract_audio(path, info)
        rows, available = vision.measure(path, info, warnings)
        visual, posture, gesture = summarize(rows, info.duration, available, warnings)
        metrics, text, segments, words = audio.analyze(wav, info.duration, warnings)
    result = run_agents(
        {
            "session_type": "jam",
            "topic": topic,
            "target_duration": target,
            "transcript": text,
            "duration": info.duration,
            "audio": metrics,
            "visual": visual,
            "posture": posture,
            "gesture": gesture,
            "warnings": warnings,
        }
    )
    return Report(
        topic=topic,
        duration=info.duration,
        target_duration=target,
        media=info,
        transcript=text,
        transcript_segments=segments,
        word_timestamps=words,
        audio_metrics=metrics,
        visual_metrics=visual,
        posture_metrics=posture,
        gesture_metrics=gesture,
        timeline=timeline(rows, info.duration, metrics, visual, gesture),
        warnings=warnings,
        processing_time=round(monotonic() - started, 3),
        **result,
    )


def bounded(source: BinaryIO, topic: str | None, target: int) -> Report:
    if not slots.acquire(blocking=False):
        raise HTTPException(
            429, "Video analyzer is busy. Retry shortly.", headers={"Retry-After": "10"}
        )
    try:
        return process(source, topic, target)
    except HTTPException:
        raise
    except subprocess.TimeoutExpired:
        raise HTTPException(408, "Media processing timed out.") from None
    except FileNotFoundError:
        raise HTTPException(503, "Check FFmpeg and FFprobe installation.") from None
    except Exception as exc:  # noqa: BLE001 - do not log private inputs from unexpected exceptions
        logger.error("Video analysis failed (%s)", type(exc).__name__)
        raise HTTPException(
            500, "Could not analyze the recording. Check server dependencies."
        ) from None
    finally:
        slots.release()


@router.get("/video-settings")
def video_settings():
    return {
        "max_bytes": settings.max_bytes,
        "minimum": settings.minimum,
        "maximum": settings.maximum,
        "local_only": settings.local_only,
    }


@router.post(
    "/analyze-video",
    response_model=Report,
    responses={
        400: {"description": "Empty file"},
        408: {"description": "Decode timeout"},
        413: {"description": "Upload too large"},
        415: {"description": "Unsupported codec"},
        422: {"description": "Invalid media, duration or fields"},
        429: {"description": "Analyzer busy"},
        503: {"description": "Media tools unavailable"},
    },
)
async def analyze_video(
    file: Annotated[UploadFile, File()],
    topic: str | None = Form(None, max_length=300),
    target_duration: int = Form(60, ge=1, le=3600),
    session_type: Literal["jam"] = Form("jam"),
):
    """Evaluate a speaking video. Times are seconds and scores are coaching heuristics.
    Missing evidence has null scores and zero effective weight. No video is returned or retained.
    """
    return await run_in_threadpool(bounded, file.file, (topic or "").strip() or None, target_duration)
