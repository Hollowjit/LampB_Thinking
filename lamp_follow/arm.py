"""Extension made by a folding arm.

Two equal links with a shoulder and an elbow reach from 0 to twice the link length. When
the shoulder turns by half of what the elbow does, the end of the arm moves in a straight
line away from the shoulder. That is the extension axis the follow logic already uses, so
the arm needs only this conversion.
"""

from __future__ import annotations

import math
from typing import NamedTuple


class ArmAngles(NamedTuple):
    shoulder: float  # Degrees: 0 is straight forward, -90 straight down.
    elbow: float  # Degrees: 0 is folded flat, 180 is straight.


def arm_angles(extend: float, elevation: float, link: float) -> ArmAngles:
    """Joint angles that put the end of the arm `extend` metres out, with the elbow below."""
    half = math.degrees(math.asin(min(1.0, max(0.0, extend / (2 * link)))))
    return ArmAngles(shoulder=elevation - 90 + half, elbow=2 * half)
