"""Download the MediaPipe hand model once and check that it is intact."""

import hashlib
import urllib.request
from pathlib import Path

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"


class ModelError(RuntimeError):
    pass


def ensure_model(path: Path = MODEL_PATH, url: str = MODEL_URL) -> Path:
    """Return the model's path, downloading it first if it is not there yet."""
    if path.exists():
        data = path.read_bytes()
    else:
        print(f"Downloading the hand model (8 MB) to {path}")
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read()
        except OSError as error:
            raise ModelError(
                f"Could not download the hand model: {error}\n"
                f'Download it yourself with:\n  curl --create-dirs -o "{path}" {url}'
            ) from error

    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise ModelError(
            f"The hand model is damaged or not the expected version. "
            f"Delete {path} if it exists, then try again."
        )
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return path
