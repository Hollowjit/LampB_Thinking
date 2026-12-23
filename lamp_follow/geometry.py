"""Directions: from a point in the camera image to an angle in the room."""

from __future__ import annotations

import math

from .config import CameraConfig, JointConfig


def bearing(x: float, y: float, pan: float, tilt: float, camera: CameraConfig) -> tuple[float, float]:
    """Pan and tilt that would centre the image point (x, y), seen from a head at (pan, tilt)."""
    right = (2 * x - 1) * math.tan(math.radians(camera.horizontal_fov) / 2)
    up = (1 - 2 * y) * math.tan(math.radians(camera.vertical_fov) / 2)
    p, t = math.radians(pan), math.radians(tilt)
    level = math.cos(t) - up * math.sin(t)
    dx = level * math.cos(p) + right * math.sin(p)
    dy = level * math.sin(p) - right * math.cos(p)
    dz = math.sin(t) + up * math.cos(t)
    return math.degrees(math.atan2(dy, dx)), math.degrees(math.atan2(dz, math.hypot(dx, dy)))


def angle_between(pan_a: float, tilt_a: float, pan_b: float, tilt_b: float) -> float:
    """Angle between two pointing directions."""
    # Haversine form: accurate for the small angles the dead zone works with.
    ta, tb = math.radians(tilt_a), math.radians(tilt_b)
    h = (
        math.sin((tb - ta) / 2) ** 2
        + math.cos(ta) * math.cos(tb) * math.sin(math.radians(pan_b - pan_a) / 2) ** 2
    )
    return math.degrees(2 * math.asin(math.sqrt(min(1.0, h))))


def nearest_turn(angle: float, reference: float) -> float:
    """The same direction as `angle`, expressed within half a turn of `reference`."""
    return reference + (angle - reference + 180) % 360 - 180


def reachable_pan(angle: float, current: float, joint: JointConfig) -> float:
    """The pan position for a direction, going the long way round if a limit blocks the short way."""
    near = nearest_turn(angle, current)
    for candidate in (near, near - 360, near + 360):
        if joint.min <= candidate <= joint.max:
            return candidate
    return joint.clamp(near)
