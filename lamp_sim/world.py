"""A pretend lamp, camera and hand around the real follow logic.

Distances are metres. x points forward from the lamp, y to its left, z up from the desk.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass

from lamp_follow import FollowController, Hand, JointTargets, LampConfig, head_position

CONTROL_DT = 0.02
HEAD_LENGTH = 0.16  # GUESS: from the pivot to the light, the camera and the distance sensor.
SENSOR_RANGE = 1.2  # Typical for a small time-of-flight sensor, as is the cone's half angle.
SENSOR_CONE = 12.5
MAX_RANGE = 2.0  # GUESS: beyond this the tracker no longer finds the hand.

Point = tuple[float, float, float]


@dataclass
class Realism:
    """How imperfect the pretend hardware is. GUESSES until there is a real camera and motors."""

    frame_rate: float = 4.0  # Estimate for hand tracking on a Pi Zero 2 W: 2 to 5.
    latency: float = 0.3
    noise: float = 0.006  # Standard deviation, as a fraction of the image.
    miss_rate: float = 0.05  # Share of frames in which the tracker misses a visible hand.
    motor_lag: float = 0.05  # Time constant, in seconds, by which the joints trail their targets.


class World:
    def __init__(self, config: LampConfig | None = None, realism: Realism | None = None, seed: int = 1) -> None:
        self.config = config or LampConfig()
        self.realism = realism or Realism()
        self.controller = FollowController(self.config)
        self.time = 0.0
        self.hand: Point | None = None
        self.camera_works = True
        self.has_sensor = True
        self.targets = self.controller.step(0.0)
        self.actual = self.targets
        self.last_frame: Hand | None = None
        self._random = random.Random(seed)
        self._next_frame = 0.0
        self._in_flight: deque[tuple[float, Hand | None]] = deque()

    def advance(self, seconds: float) -> None:
        for _ in range(round(seconds / CONTROL_DT)):
            self._tick()

    def _tick(self) -> None:
        self.time += CONTROL_DT
        r = self.realism
        if self.camera_works and self.time >= self._next_frame:
            self._next_frame = max(self._next_frame + 1 / r.frame_rate, self.time)
            self._in_flight.append((self.time, self._capture()))
        while self._in_flight and self._in_flight[0][0] + r.latency <= self.time:
            captured_at, self.last_frame = self._in_flight.popleft()
            self.controller.see(self.last_frame, captured_at)
        if self.has_sensor:
            self.controller.see_distance(self.measure())
        self.targets = self.controller.step(self.time)
        k = 1 - math.exp(-CONTROL_DT / r.motor_lag) if r.motor_lag > 0 else 1.0
        self.actual = JointTargets(
            **{name: now + k * (getattr(self.targets, name) - now) for name, now in vars(self.actual).items()}
        )

    def _capture(self) -> Hand | None:
        true = self.project(self.hand) if self.hand else None
        if true is None or self._random.random() < self.realism.miss_rate:
            return None
        x = true.x + self._random.gauss(0, self.realism.noise)
        y = true.y + self._random.gauss(0, self.realism.noise)
        return Hand(min(1.0, max(0.0, x)), min(1.0, max(0.0, y)))

    # Geometry of the pretend hardware

    @property
    def head(self) -> Point:
        return head_position(self.config, self.actual)

    def axes(self) -> tuple[Point, Point, Point]:
        """Forward, right and up directions of the head."""
        p, t = math.radians(self.actual.heading), math.radians(self.actual.tilt)
        forward = (math.cos(t) * math.cos(p), math.cos(t) * math.sin(p), math.sin(t))
        right = (math.sin(p), -math.cos(p), 0.0)
        up = (-math.sin(t) * math.cos(p), -math.sin(t) * math.sin(p), math.cos(t))
        return forward, right, up

    def project(self, point: Point) -> Hand | None:
        """Where a point appears in the camera image, or None if it is out of view."""
        offset = tuple(a - b for a, b in zip(point, self.head))
        ahead, right, up = (sum(a * b for a, b in zip(offset, axis)) for axis in self.axes())
        if ahead <= 0.02 or math.dist(point, self.head) > MAX_RANGE:
            return None
        camera = self.config.camera
        x = 0.5 + right / ahead / math.tan(math.radians(camera.horizontal_fov) / 2) / 2
        y = 0.5 - up / ahead / math.tan(math.radians(camera.vertical_fov) / 2) / 2
        seen = Hand(x, y)
        return seen if seen.is_valid() else None

    def measure(self) -> float | None:
        """What the distance sensor at the tip of the head reads: the hand or the desk, whichever is nearer."""
        forward = self.axes()[0]
        tip = tuple(a + HEAD_LENGTH * b for a, b in zip(self.head, forward))
        found = [tip[2] / -forward[2]] if forward[2] < 0 else []
        if self.hand:
            offset = [a - b for a, b in zip(self.hand, tip)]
            away = math.hypot(*offset)
            if sum(a * b for a, b in zip(offset, forward)) >= away * math.cos(math.radians(SENSOR_CONE)):
                found.append(away)
        return min((d for d in found if d <= SENSOR_RANGE), default=None)

    def gap(self) -> float:
        """Shortest distance from the hand to any part of the head."""
        forward = self.axes()[0]
        offset = [a - b for a, b in zip(self.hand, self.head)]
        along = min(HEAD_LENGTH, max(0.0, sum(a * b for a, b in zip(offset, forward))))
        return math.hypot(*(a - along * b for a, b in zip(offset, forward)))

    def aim_error(self) -> float:
        """Angle in degrees between the light's centre line and the hand."""
        offset = [a - b for a, b in zip(self.hand, self.head)]
        ahead = sum(a * b for a, b in zip(offset, self.axes()[0]))
        return math.degrees(math.acos(max(-1.0, min(1.0, ahead / math.hypot(*offset)))))
