"""Smoothing and speed-limited motion."""

from __future__ import annotations

import math

from .config import JointConfig

STEP = 0.01


class OneEuroFilter:
    """Low-pass filter that is steady on slow input and quick on fast input.

    Casiez, Roussel and Vogel, "1 Euro Filter", CHI 2012.
    """

    def __init__(self, cutoff_hz: float, speed_gain: float, speed_cutoff_hz: float = 1.0) -> None:
        self._cutoff = cutoff_hz
        self._gain = speed_gain
        self._speed_cutoff = speed_cutoff_hz
        self.reset()

    def reset(self) -> None:
        self.value: float | None = None
        self.speed = 0.0

    def update(self, value: float, dt: float) -> float:
        if self.value is None:
            self.value = value
        elif dt > 0:
            speed = (value - self.value) / dt
            self.speed += _blend(self._speed_cutoff, dt) * (speed - self.speed)
            cutoff = self._cutoff + self._gain * abs(self.speed)
            self.value += _blend(cutoff, dt) * (value - self.value)
        return self.value


def _blend(cutoff_hz: float, dt: float) -> float:
    r = 2 * math.pi * cutoff_hz * dt
    return r / (r + 1)


class Joint:
    """Moves a position towards a goal without breaking the speed, acceleration or position limits.

    It only ever moves as fast as it can still brake from before the goal, and goals are
    clamped to the limits, so braking at any moment also stops inside the limits.
    """

    def __init__(self, config: JointConfig, position: float) -> None:
        self.config = config
        self.position = config.clamp(position)
        self.velocity = 0.0

    def move_to(self, goal: float, dt: float, speed_scale: float = 1.0) -> None:
        goal = self.config.clamp(goal)
        accel = self.config.max_accel
        top = self.config.max_speed * speed_scale

        def wanted(h: float) -> float:
            gap = goal - self.position
            # Largest v with v*h + v*v/(2*accel) <= gap: one more step, then brake.
            v = accel * (math.sqrt(h * h + 2 * abs(gap) / accel) - h)
            return math.copysign(min(v, top), gap)

        self._run(wanted, dt)

    def brake(self, dt: float) -> None:
        self._run(lambda h: 0.0, dt)

    def _run(self, wanted, dt: float) -> None:
        if dt <= 0:
            return
        steps = max(1, math.ceil(dt / STEP - 1e-6))  # Ignore float dust, so equal dt gives equal steps.
        h = dt / steps
        change = self.config.max_accel * h
        for _ in range(steps):
            v = wanted(h)
            self.velocity += min(change, max(-change, v - self.velocity))
            self.position = self.config.clamp(self.position + self.velocity * h)
