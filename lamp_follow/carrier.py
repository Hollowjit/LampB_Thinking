"""What carries the head: a post that slides, or an arm that folds.

Following needs the same things from both: fold, unfold, stop, and move the head so that
the light reaches the hand at a useful angle. Pan and tilt sit on the head and are
handled by the controller.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .config import ArmConfig, LampConfig
from .geometry import nearest_turn
from .motion import Joint


@dataclass(frozen=True)
class JointTargets:
    """Degrees, and metres for `extend`. A sliding post uses `extend`, a folding arm the last three."""

    pan: float  # Relative to the arm, so it is what the pan servo needs.
    tilt: float
    extend: float = 0.0
    turn: float = 0.0  # The whole post, about the vertical.
    shoulder: float = 0.0  # 0 is straight forward, -90 straight down.
    elbow: float = 0.0  # 0 is folded flat, 180 is straight.

    @property
    def heading(self) -> float:
        """The direction in the room that the head points in."""
        return self.turn + self.pan


def head_position(config: LampConfig, targets: JointTargets) -> tuple[float, float, float]:
    """The head pivot: x forward from the post, y to its left, z up from the desk."""
    if config.arm is None:
        e = math.radians(config.extend_elevation)
        return targets.extend * math.cos(e), 0.0, config.retracted_height + targets.extend * math.sin(e)
    upper = math.radians(targets.shoulder)
    fore = math.radians(targets.shoulder + 180 - targets.elbow)
    reach = config.arm.link * (math.cos(upper) + math.cos(fore))
    rise = config.arm.link * (math.sin(upper) + math.sin(fore))
    turn = math.radians(targets.turn)
    return reach * math.cos(turn), reach * math.sin(turn), config.retracted_height + rise


def arm_angles(reach: float, rise: float, link: float) -> tuple[float, float]:
    """Shoulder and elbow angles that put the head `reach` out from and `rise` above the shoulder."""
    half = math.degrees(math.asin(min(1.0, math.hypot(reach, rise) / (2 * link))))
    return math.degrees(math.atan2(rise, reach)) - 90 + half, 2 * half


def beyond(value: float, band: float) -> float:
    """How far a value is outside a band around zero."""
    return math.copysign(max(0.0, abs(value) - band), value)


def may_approach(change: float, towards: float, clear: bool) -> float:
    """A wanted movement, or 0 if it goes closer to something that is not clear."""
    return change if clear or change * towards <= 0 else 0.0


def arrived(joint: Joint, goal: float) -> bool:
    travel = joint.config.max - joint.config.min
    return abs(joint.position - goal) < 1e-3 * travel and abs(joint.velocity) < 0.02 * joint.config.max_speed


class SlidingPost:
    def __init__(self, config: LampConfig) -> None:
        self._config = config
        self._extend = Joint(config.extend, 0.0)
        self.joints = {"extend": self._extend}
        self.turn = 0.0

    def go_folded(self, dt: float) -> bool:
        return self._go(0.0, dt)

    def go_ready(self, dt: float) -> bool:
        return self._go(self._config.ready_extend, dt)

    def _go(self, goal: float, dt: float) -> bool:
        self._extend.move_to(goal, dt, self._config.slow_scale)
        return arrived(self._extend, goal)

    def back_away(self, heading: float, tilt: float, dt: float) -> None:
        """Slowly move away from whatever is in front of the head, if the post goes that way."""
        towards = self._towards(heading, tilt)
        if abs(towards) < 0.2:
            self._extend.brake(dt)
        else:
            limits = self._extend.config
            self._extend.move_to(limits.min if towards > 0 else limits.max, dt, self._config.slow_scale)

    def _towards(self, heading: float, tilt: float) -> float:
        """How directly extending moves the head the way it points, from -1 to 1."""
        e, p, t = (math.radians(a) for a in (self._config.extend_elevation, heading, tilt))
        return math.cos(e) * math.cos(t) * math.cos(p) + math.sin(e) * math.sin(t)

    def follow(self, heading: float, tilt: float, clear: bool, dt: float) -> None:
        """Extend or retract so that the light reaches the hand at the preferred angle."""
        f = self._config.follow
        outside = beyond(tilt - f.preferred_tilt, f.preferred_tilt_band)
        if outside == 0:
            self._extend.brake(dt)
            return
        # How much moving along the extension axis shifts the hand's angle, from -1 to 1.
        # It is what makes the same rule work for a post that does not go straight up.
        e, p, t = (math.radians(a) for a in (self._config.extend_elevation, heading, tilt))
        effect = math.sin(e) * math.cos(t) - math.cos(e) * math.sin(t) * math.cos(p)
        change = may_approach(f.extend_gain * outside * effect, self._towards(heading, tilt), clear)
        self._extend.move_to(self._extend.position + change, dt)


class FoldingArm:
    """Two equal links on a post that turns.

    While following, the head stays the same distance out from the post. The shoulder and
    elbow together raise and lower it, and the post turns to keep the hand in front.
    """

    def __init__(self, config: LampConfig, arm: ArmConfig) -> None:
        self._config = config
        self._arm = arm
        self._turn = Joint(arm.turn, 0.0)
        self._shoulder = Joint(arm.shoulder, -90.0)
        self._elbow = Joint(arm.elbow, 0.0)
        self.joints = {"turn": self._turn, "shoulder": self._shoulder, "elbow": self._elbow}
        self._highest = math.sqrt(arm.max_distance**2 - arm.reach**2)

    @property
    def turn(self) -> float:
        return self._turn.position

    def go_folded(self, dt: float) -> bool:
        return self._go(0.0, -90.0, 0.0, dt)

    def go_ready(self, dt: float) -> bool:
        return self._go(0.0, *arm_angles(self._arm.reach, self._arm.ready_rise, self._arm.link), dt)

    def _go(self, turn: float, shoulder: float, elbow: float, dt: float) -> bool:
        self._turn.move_to(turn, dt, self._config.slow_scale)
        self._bend(shoulder, elbow, dt, self._config.slow_scale)
        return arrived(self._turn, turn) and arrived(self._shoulder, shoulder) and arrived(self._elbow, elbow)

    def _bend(self, shoulder: float, elbow: float, dt: float, speed_scale: float) -> None:
        """Move both joints so that they arrive at about the same time."""
        moves = [(self._shoulder, shoulder), (self._elbow, elbow)]
        times = [abs(goal - joint.position) / joint.config.max_speed for joint, goal in moves]
        longest = max(times)
        for (joint, goal), time in zip(moves, times):
            share = time / longest if longest > 0 else 1.0
            joint.move_to(goal, dt, speed_scale * max(0.05, share))

    def back_away(self, heading: float, tilt: float, dt: float) -> None:
        """Slowly rise away from whatever is below the head. Hold still if it is not below."""
        self._turn.brake(dt)
        if tilt > -15:
            self._shoulder.brake(dt)
            self._elbow.brake(dt)
        else:
            self._raise_to(self._highest, dt, self._config.slow_scale)

    def _raise_to(self, rise: float, dt: float, speed_scale: float) -> None:
        # Below the shoulder's height, the elbow would push through the post.
        rise = min(self._highest, max(0.0, rise))
        self._bend(*arm_angles(self._arm.reach, rise, self._arm.link), dt, speed_scale)

    def follow(self, heading: float, tilt: float, clear: bool, dt: float) -> None:
        f, arm = self._config.follow, self._arm
        aside = nearest_turn(heading - self._turn.position, 0.0)
        outside = beyond(aside, arm.turn_band)
        if outside == 0:
            self._turn.brake(dt)
        else:
            self._turn.move_to(self._turn.position + arm.turn_gain * outside, dt)

        outside = beyond(tilt - f.preferred_tilt, f.preferred_tilt_band)
        if outside == 0:
            self._shoulder.brake(dt)
            self._elbow.brake(dt)
            return
        upper = math.radians(self._shoulder.position)
        fore = math.radians(self._shoulder.position + 180 - self._elbow.position)
        rise = arm.link * (math.sin(upper) + math.sin(fore))
        change = may_approach(f.extend_gain * outside, math.sin(math.radians(tilt)), clear)
        self._raise_to(rise + change, dt, 1.0)


def make_carrier(config: LampConfig) -> SlidingPost | FoldingArm:
    return SlidingPost(config) if config.arm is None else FoldingArm(config, config.arm)
