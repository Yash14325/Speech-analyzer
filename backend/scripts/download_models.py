"""Install versioned Google MediaPipe bundles atomically. Run from backend/."""

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1] / "models" / "mediapipe"
MODELS = {"face": "face_landmarker", "pose": "pose_landmarker_lite", "hand": "hand_landmarker"}
HASHES = {
    "face": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    "pose": "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
    "hand": "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
}


def valid(path: Path, kind: str) -> bool:
    try:
        with ZipFile(path) as archive:
            return (
                any(kind in n and n.endswith(".tflite") for n in archive.namelist())
                and archive.testzip() is None
                and hashlib.sha256(path.read_bytes()).hexdigest() == HASHES[kind]
            )
    except (OSError, BadZipFile):
        return False


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    for kind, model in MODELS.items():
        dest = ROOT / f"{model}.task"
        if valid(dest, kind):
            print("Verified", dest.name)
            continue
        url = f"https://storage.googleapis.com/mediapipe-models/{kind}_landmarker/{model}/float16/1/{dest.name}"
        with NamedTemporaryFile(dir=ROOT, delete=False) as f:
            tmp = Path(f.name)
        try:
            with urlopen(url, timeout=45) as response, tmp.open("wb") as out:
                out.write(response.read(32 * 1024 * 1024))
            if not valid(tmp, kind):
                raise ValueError(f"Invalid model bundle for {kind}")
            os.replace(tmp, dest)
            print("Installed", dest.name, hashlib.sha256(dest.read_bytes()).hexdigest())
        finally:
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
