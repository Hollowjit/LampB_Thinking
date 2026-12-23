"""Puts the hand a real webcam sees into the simulation.

The webcam stands still, but the lamp's camera rides on the moving head. Webcam positions
therefore cannot go straight to the follow logic: the lamp would turn towards the hand, see
it no nearer the centre, and keep turning. Instead they place a hand in the pretend room,
and the pretend camera on the head looks at that.

The room treats the webcam as standing at the lamp's post and looking level, straight ahead.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

WEBCAM_HEIGHT = 0.3  # GUESS: metres above the desk.
WEBCAM_FOV = 65.0  # GUESS: horizontal, in degrees. Typical for a laptop.
PALM_LENGTH = 0.095  # GUESS: metres from the wrist to the middle knuckle.
# Metres from the webcam. A hand further away counts as being at the far limit, because the
# waiting lamp looks at the desk close to it and would not notice a hand beyond that.
NEAREST, FURTHEST = 0.25, 0.8
LOWEST = 0.03  # Keeps the hand above the desk.
SIZE_SMOOTHING = 0.2  # Time constant in seconds. The hand's size, and so its distance, is noisy.
MAX_AGE = 0.5  # A reading older than this no longer says where the hand is.

WRIST, INDEX_KNUCKLE, MIDDLE_KNUCKLE, LITTLE_KNUCKLE = 0, 5, 9, 17

Point = tuple[float, float, float]


@dataclass(frozen=True)
class Sighting:
    """The newest webcam frame: the hand in the room, or None, and its points in the image."""

    hand: Point | None
    landmarks: tuple[tuple[float, float], ...]
    captured_at: float
    fps: float
    aspect: float


def palm_size(landmarks, aspect: float) -> float:
    """Length of the palm as a fraction of the image width."""

    def between(a: int, b: int) -> float:
        (ax, ay), (bx, by) = landmarks[a], landmarks[b]
        return math.hypot(ax - bx, (ay - by) / aspect)

    # A palm tipped towards the webcam looks short but not narrow, so its width is a second
    # opinion. A palm is about 1.25 times as long as its knuckles are wide.
    return max(between(WRIST, MIDDLE_KNUCKLE), 1.25 * between(INDEX_KNUCKLE, LITTLE_KNUCKLE))


def place(x: float, y: float, size: float, aspect: float) -> Point:
    """Where in the room a palm centred on (x, y) in the raw image is."""
    half_width = math.tan(math.radians(WEBCAM_FOV) / 2)
    away = min(FURTHEST, max(NEAREST, PALM_LENGTH / (2 * half_width * max(size, 1e-6))))
    left = (1 - 2 * x) * half_width * away
    up = (1 - 2 * y) * half_width / aspect * away
    return away, left, max(LOWEST, WEBCAM_HEIGHT + up)


class WebcamHand:
    """Holds the newest sighting. One thread calls update, others call latest."""

    def __init__(self, clock=time.monotonic) -> None:
        self._clock = clock
        self._size: float | None = None
        self._sized_at = 0.0
        self._newest = Sighting(None, (), -math.inf, 0.0, 4 / 3)

    def update(self, frame, reading, fps: float) -> None:
        """Take one frame's reading from lamp_vision."""
        height, width = frame.shape[:2]
        aspect = width / height
        hand = None
        if reading.visible:
            size = palm_size(reading.landmarks, aspect)
            elapsed = reading.captured_at - self._sized_at
            if self._size is not None and elapsed < MAX_AGE:
                size = self._size + (1 - math.exp(-max(0.0, elapsed) / SIZE_SMOOTHING)) * (size - self._size)
            self._size, self._sized_at = size, reading.captured_at
            hand = place(reading.x, reading.y, size, aspect)
        # Replaced in one go, so a reader never sees half of it.
        self._newest = Sighting(hand, reading.landmarks, reading.captured_at, fps, aspect)

    def latest(self) -> Sighting:
        newest = self._newest
        if self._clock() - newest.captured_at > MAX_AGE:
            return Sighting(None, (), newest.captured_at, 0.0, newest.aspect)
        return newest
