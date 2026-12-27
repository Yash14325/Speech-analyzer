import os
from dataclasses import dataclass

from llm1 import llm_config as llm


@dataclass(frozen=True)
class Settings:
    max_bytes: int = int(os.getenv("VIDEO_MAX_MB", "200")) * 1024**2
    minimum: float = float(os.getenv("VIDEO_MIN_SECONDS", "5"))
    maximum: float = float(os.getenv("VIDEO_MAX_SECONDS", "300"))
    fps: int = int(os.getenv("VIDEO_SAMPLE_FPS", "4"))
    edge: int = int(os.getenv("VIDEO_MAX_EDGE", "640"))
    timeout: int = int(os.getenv("VIDEO_TIMEOUT", "90"))
    workers: int = int(os.getenv("VIDEO_WORKERS", "1"))
    yaw: float = float(os.getenv("VIDEO_YAW", "22"))
    pitch: float = float(os.getenv("VIDEO_PITCH", "18"))
    mirrored: bool = os.getenv("VIDEO_MIRRORED", "false").lower() in ("1", "true", "yes")
    visibility: float = float(os.getenv("VIDEO_MIN_VISIBILITY", "0.5"))
    alpha: float = float(os.getenv("VIDEO_SMOOTHING", "0.55"))
    weights: tuple[int, ...] = tuple(
        map(int, os.getenv("JAM_WEIGHTS", "25,20,15,10,10,10,10").split(","))
    )
    tokens: int = int(os.getenv("JAM_MAX_TOKENS", "2200"))
    ollama_timeout: float = float(os.getenv("JAM_OLLAMA_TIMEOUT", "240"))
    local_only: bool = llm.LOCAL_ONLY

    def __post_init__(self):
        if not (
            0 < self.minimum <= self.maximum
            and self.max_bytes > 0
            and 1 <= self.fps <= 15
            and 224 <= self.edge <= 1280
            and 0 < self.visibility <= 1
            and 0 < self.alpha <= 1
            and self.timeout > 0
            and self.ollama_timeout > 0
            and self.tokens > 0
            and self.workers > 0
            and min(self.yaw, self.pitch) > 0
            and len(self.weights) == 7
            and min(self.weights) >= 0
            and sum(self.weights) == 100
        ):
            raise ValueError("Check VIDEO_* limits and JAM_WEIGHTS in .env")


settings = Settings()
