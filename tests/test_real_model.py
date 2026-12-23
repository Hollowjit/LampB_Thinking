"""Run the real model on a photo of a hand. No camera needed.

The first run downloads the model and one of MediaPipe's own test photos. The
tests are skipped if that is not possible.
"""

import urllib.request

import cv2
import numpy as np
import pytest

from lamp_vision.__main__ import main
from lamp_vision.hand_tracker import HandTracker
from lamp_vision.model import MODEL_PATH, ModelError, ensure_model

PHOTO_URL = "https://storage.googleapis.com/mediapipe-tasks/gesture_recognizer/pointing_up.jpg"
PHOTO_PATH = MODEL_PATH.parent / "test_hand.jpg"
BLANK = np.full((480, 640, 3), 128, np.uint8)


@pytest.fixture(scope="module")
def photo():
    try:
        ensure_model()
        if not PHOTO_PATH.exists():
            with urllib.request.urlopen(PHOTO_URL, timeout=30) as response:
                PHOTO_PATH.write_bytes(response.read())
    except (ModelError, OSError) as error:
        pytest.skip(f"model or photo not available: {error}")
    return cv2.resize(cv2.imread(str(PHOTO_PATH)), (320, 320))


def frame_with_hand(photo, left):
    frame = BLANK.copy()
    frame[80:400, left:left + 320] = photo
    return frame


def test_follows_a_hand_that_moves_leaves_and_returns(photo):
    with HandTracker(MODEL_PATH) as tracker:
        now = 100.0

        def settle(frame):
            nonlocal now
            for _ in range(5):
                now += 0.033
                reading = tracker.track(frame, now)
            return reading

        left = settle(frame_with_hand(photo, 0))
        right = settle(frame_with_hand(photo, 320))
        gone = settle(BLANK)
        back = settle(frame_with_hand(photo, 0))

    assert left.visible and right.visible
    # The photo moved by half the frame, so the reading must as well.
    assert right.x - left.x == pytest.approx(0.5, abs=0.03)
    assert right.y == pytest.approx(left.y, abs=0.03)
    assert gone.position is None
    assert back.x == pytest.approx(left.x, abs=0.03)


def test_command_line_on_a_video_file(photo, tmp_path, capsys):
    path = tmp_path / "hand.avi"
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 480))
    for frame in [frame_with_hand(photo, 100)] * 10 + [BLANK] * 10:
        video.write(frame)
    video.release()

    assert main(["--source", str(path), "--no-preview"]) == 0
    lines = [l for l in capsys.readouterr().out.splitlines() if "fps" in l]
    assert len(lines) == 20
    assert lines[5].startswith("hand x=")
    assert lines[-1].startswith("no hand visible")
