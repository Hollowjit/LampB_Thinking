"""Find one hand in a camera frame. No camera, window or lamp code lives here."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# MediaPipe's wrist and four knuckle points. Their average is the palm centre,
# which stays steadier than a fingertip when the fingers move.
PALM_LANDMARKS = (0, 5, 9, 13, 17)


@dataclass(frozen=True)
class HandReading:
    """The result for one frame.

    x and y are the palm centre as the camera sees it: (0, 0) is the top left of
    the frame and (1, 1) the bottom right. They are None when no hand is visible,
    so a missing hand can never be mistaken for a hand at the edge.
    captured_at is when the frame arrived, in time.monotonic() seconds.
    """

    visible: bool
    captured_at: float
    x: float | None = None
    y: float | None = None
    landmarks: tuple[tuple[float, float], ...] = ()

    @property
    def position(self) -> tuple[float, float] | None:
        """(x, y), or None when no hand is visible."""
        return (self.x, self.y) if self.visible else None


def reading_from_landmarks(points, captured_at: float) -> HandReading:
    """Turn one hand's landmark points (objects with x and y) into a reading."""
    landmarks = tuple((float(p.x), float(p.y)) for p in points)
    if not landmarks:
        return HandReading(visible=False, captured_at=captured_at)
    palm = [landmarks[i] for i in PALM_LANDMARKS]
    return HandReading(
        visible=True,
        captured_at=captured_at,
        x=_clamp(sum(x for x, _ in palm) / len(palm)),
        y=_clamp(sum(y for _, y in palm) / len(palm)),
        landmarks=landmarks,
    )


def _clamp(value: float) -> float:
    # MediaPipe can place points slightly outside the frame for a cut-off hand.
    return min(1.0, max(0.0, value))


class HandTracker:
    """Tracks one hand across a sequence of frames.

        with HandTracker(model_path) as tracker:
            reading = tracker.track(frame, captured_at)
    """

    def __init__(self, model_path: Path, min_confidence: float = 0.5):
        # Imported here so that code using only HandReading needs no MediaPipe.
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        self._last_timestamp_ms = -1
        self._landmarker = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=min_confidence,
                min_hand_presence_confidence=min_confidence,
                min_tracking_confidence=min_confidence,
            )
        )

    def track(self, frame_bgr, captured_at: float) -> HandReading:
        """Track the hand in one OpenCV (BGR, 8-bit) frame.

        captured_at is the frame's time in time.monotonic() seconds.
        """
        import cv2

        # MediaPipe rejects a timestamp that does not increase.
        timestamp_ms = max(int(captured_at * 1000), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms

        image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB),
        )
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        points = result.hand_landmarks[0] if result.hand_landmarks else ()
        return reading_from_landmarks(points, captured_at)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *_) -> None:
        self.close()
