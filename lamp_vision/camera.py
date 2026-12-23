"""Read frames from a webcam, a video file or a network stream."""

from __future__ import annotations

import time


class CameraError(RuntimeError):
    pass


def parse_source(text: str) -> int | str:
    """'0' means webcam number 0. Anything else is a file path or stream URL."""
    return int(text) if text.isdigit() else text


def read_frames(source: int | str, width: int = 640, height: int = 480):
    """Yield (frame, captured_at) until the source ends.

    captured_at is in time.monotonic() seconds. A video file simply ends; a webcam
    or network stream that stops raises CameraError.
    """
    import cv2

    capture = cv2.VideoCapture(source)
    try:
        if not capture.isOpened():
            raise CameraError(
                f"Could not open camera or video {source!r}. Close other apps that use "
                "the camera, check that this terminal has camera permission, or try "
                "another camera number, such as 1."
            )
        is_webcam = isinstance(source, int)
        is_live = is_webcam or "://" in source
        if is_webcam:
            # Requests only: a webcam may pick the nearest size it supports.
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            # Keep only the newest frame, so a slow computer does not fall behind.
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        while True:
            ok, frame = capture.read()
            if not ok:
                if is_live:
                    raise CameraError(f"Camera {source} stopped sending frames.")
                return
            yield frame, time.monotonic()
    finally:
        capture.release()
