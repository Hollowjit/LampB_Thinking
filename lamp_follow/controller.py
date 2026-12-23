"""Turns hand sightings into joint targets.

Call ``see`` once per camera frame and ``step`` at a steady rate, for example 50 times a
second. The two are separate because a Raspberry Pi tracks hands more slowly than motors
need new targets.

The camera rides on the head, so the hand's place in the image changes when the lamp
moves. Each sighting is therefore turned into a direction in the room, using where the
head pointed when the frame was captured. That keeps the lamp from chasing its own motion.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import Enum

from .config import LampConfig
from .geometry import angle_between, bearing, nearest_turn, reachable_pan
from .motion import Joint, OneEuroFilter

# After a hiccup longer than this, carry on from where the lamp was instead of catching up.
MAX_STEP = 0.1


class Mode(Enum):
    FOLDED = "folded"
    UNFOLDING = "unfolding"
    READY = "ready"  # At the ready pose, waiting for a hand.
    FOLLOWING = "following"
    HOLDING = "holding"  # The hand has gone. Stay put in case it comes back.
    RETURNING = "returning"
    FOLDING = "folding"
    STOPPED = "stopped"  # Braking or at rest. Only resume() leaves this mode.


@dataclass(frozen=True)
class Hand:
    """Hand centre in the raw, unmirrored image: x is 0 left to 1 right, y is 0 top to 1 bottom."""

    x: float
    y: float

    def is_valid(self) -> bool:
        # Comparisons with NaN are false, so this rejects NaN as well.
        return 0 <= self.x <= 1 and 0 <= self.y <= 1


@dataclass(frozen=True)
class JointTargets:
    pan: float  # degrees
    tilt: float  # degrees
    extend: float  # metres


class FollowController:
    def __init__(self, config: LampConfig | None = None) -> None:
        """Starts folded. The real lamp must be folded too, since nothing here measures it."""
        self.config = c = config or LampConfig()
        self.mode = Mode.FOLDED
        self._pan = Joint(c.pan, 0.0)
        self._tilt = Joint(c.tilt, c.folded_tilt)
        self._extend = Joint(c.extend, 0.0)
        self._mode_to_resume = Mode.FOLDED

        f = c.follow
        self._pan_filter = OneEuroFilter(f.smoothing_cutoff_hz, f.smoothing_speed_gain)
        self._tilt_filter = OneEuroFilter(f.smoothing_cutoff_hz, f.smoothing_speed_gain)
        self._history_seconds = c.camera.timeout + c.joint_delay
        self._history: deque[tuple[float, float, float]] = deque()  # time, pan, tilt
        self._now: float | None = None
        self._frame_time: float | None = None  # Capture time of the newest frame used.
        self._sighting_time: float | None = None  # Capture time of the newest accepted sighting.
        self._seen_at = -math.inf  # Step time of the newest accepted sighting.
        self._streak = 0
        self._jump: tuple[float, float] | None = None
        self._chasing = False
        self._aim = (c.ready_pan, c.ready_tilt)

    # Commands

    def unfold(self) -> bool:
        """Start unfolding. Does nothing, and returns False, unless the lamp is folded or folding."""
        if self.mode not in (Mode.FOLDED, Mode.FOLDING):
            return False
        self.mode = Mode.UNFOLDING
        return True

    def fold(self) -> bool:
        """Start folding. Does nothing, and returns False, if the lamp is folded, folding or stopped."""
        if self.mode in (Mode.FOLDED, Mode.FOLDING, Mode.STOPPED):
            return False
        self.mode = Mode.FOLDING
        return True

    def stop(self) -> None:
        """Brake every joint at its normal acceleration limit, then hold until resume()."""
        if self.mode is not Mode.STOPPED:
            self._mode_to_resume = self.mode
            self.mode = Mode.STOPPED

    def resume(self) -> bool:
        """Leave the stop. A fold or unfold carries on. Otherwise the lamp waits for a hand."""
        if self.mode is not Mode.STOPPED:
            return False
        if self._mode_to_resume in (Mode.FOLDED, Mode.FOLDING, Mode.UNFOLDING):
            self.mode = self._mode_to_resume
        else:
            self._hold()
        return True

    # Input

    def see(self, hand: Hand | None, captured_at: float | None = None) -> None:
        """Report one camera frame, with the hand in it or None.

        `captured_at` uses the same clock as step(). Leave it out to assume the configured latency.
        """
        if self._now is None or self.mode not in (Mode.READY, Mode.FOLLOWING, Mode.HOLDING, Mode.RETURNING):
            return
        if captured_at is None:
            captured_at = self._now - self.config.camera.latency
        if self._frame_time is not None and captured_at <= self._frame_time:
            return
        self._frame_time = captured_at

        # A frame too old to match with a head position says nothing about where the hand is now.
        too_old = self._now - captured_at > self.config.camera.timeout
        if hand is None or not hand.is_valid() or too_old:
            self._streak = 0
            self._jump = None
            return

        pan, tilt = bearing(hand.x, hand.y, *self._head_at(captured_at), self.config.camera)
        if self.mode is not Mode.FOLLOWING and self._streak == 0:
            self._pan_filter.reset()
            self._tilt_filter.reset()
        elif self._is_unconfirmed_jump(pan, tilt):
            return
        if self._pan_filter.value is not None:
            pan = nearest_turn(pan, self._pan_filter.value)
        dt = captured_at - self._sighting_time if self._sighting_time is not None else 0.0
        self._sighting_time = captured_at
        self._pan_filter.update(pan, dt)
        self._tilt_filter.update(tilt, dt)
        self._streak += 1
        self._seen_at = self._now
        if self.mode is not Mode.FOLLOWING and self._streak >= self.config.follow.acquire_frames:
            self.mode = Mode.FOLLOWING
            self._aim = (self._pan.position, self._tilt.position)
            self._chasing = False

    # Output

    def step(self, now: float) -> JointTargets:
        """Advance to time `now`, in seconds, and return where each joint should be."""
        dt = 0.0 if self._now is None else min(MAX_STEP, max(0.0, now - self._now))
        self._now = now if self._now is None else max(self._now, now)

        if self.mode is Mode.FOLLOWING:
            self._follow(dt)
        elif self.mode is Mode.HOLDING:
            self._finish_turn(dt)
            if self._now - self._seen_at >= self.config.follow.return_after:
                self.mode = Mode.RETURNING
        elif self.mode is Mode.RETURNING:
            if self._go_to_ready(dt):
                self.mode = Mode.READY
        elif self.mode is Mode.UNFOLDING:
            # Rise clear first, then swing the head out.
            if self._extend_to(self.config.ready_extend, dt):
                if self._turn_to(self.config.ready_pan, self.config.ready_tilt, dt):
                    self._start_waiting(Mode.READY)
            else:
                self._pan.brake(dt)
                self._tilt.brake(dt)
        elif self.mode is Mode.FOLDING:
            # Line the head up with the post first, then sink.
            if self._turn_to(0.0, self.config.folded_tilt, dt):
                if self._extend_to(0.0, dt):
                    self.mode = Mode.FOLDED
            else:
                self._extend.brake(dt)
        else:
            for joint in (self._pan, self._tilt, self._extend):
                joint.brake(dt)

        fold_after = self.config.follow.fold_after
        if fold_after is not None and self.mode is Mode.READY and self._now - self._seen_at >= fold_after:
            self.fold()

        self._remember()
        return self.targets

    @property
    def targets(self) -> JointTargets:
        return JointTargets(self._pan.position, self._tilt.position, self._extend.position)

    @property
    def is_still(self) -> bool:
        return all(abs(j.velocity) < 1e-3 * j.config.max_speed for j in (self._pan, self._tilt, self._extend))

    # Following

    def _follow(self, dt: float) -> None:
        f = self.config.follow
        if self._now - self._seen_at >= f.lost_after:
            self._hold()
            self._finish_turn(dt)
            return

        pan = reachable_pan(self._pan_filter.value, self._pan.position, self.config.pan)
        tilt = min(f.tilt_max, max(f.tilt_min, self._tilt_filter.value))
        off_by = angle_between(self._pan.position, self._tilt.position, pan, tilt)
        if off_by > f.dead_zone_start:
            self._chasing = True
        elif off_by < f.dead_zone_settle and self._hand_speed() < f.settle_speed:
            self._chasing = False
        if self._chasing:
            self._aim = (pan, tilt)
        self._pan.move_to(self._aim[0], dt)
        self._tilt.move_to(self._aim[1], dt)
        self._adjust_height(pan, tilt, dt)

    def _hand_speed(self) -> float:
        across = self._pan_filter.speed * math.cos(math.radians(self._tilt_filter.value))
        return math.hypot(across, self._tilt_filter.speed)

    def _adjust_height(self, pan: float, tilt: float, dt: float) -> None:
        """Extend or retract so that the light reaches the hand at the preferred angle."""
        f = self.config.follow
        off = tilt - f.preferred_tilt
        outside = math.copysign(max(0.0, abs(off) - f.preferred_tilt_band), off)
        if outside == 0:
            self._extend.brake(dt)
            return
        # How much moving along the extension axis shifts the hand's angle, from -1 to 1.
        # It is what makes the same rule work for a post that does not go straight up.
        e, p, t = (math.radians(a) for a in (self.config.extend_elevation, pan, tilt))
        effect = math.sin(e) * math.cos(t) - math.cos(e) * math.sin(t) * math.cos(p)
        goal = self._extend.position + f.extend_gain * outside * effect
        self._extend.move_to(max(f.extend_min, goal), dt)

    def _finish_turn(self, dt: float) -> None:
        """Keep turning to where the hand was last seen, which also shows what is just past it."""
        self._pan.move_to(self._aim[0], dt)
        self._tilt.move_to(self._aim[1], dt)
        self._extend.brake(dt)

    def _hold(self) -> None:
        if self.mode is Mode.STOPPED:
            self._aim = (self._pan.position, self._tilt.position)
            self._start_waiting(Mode.HOLDING)
        else:
            self.mode = Mode.HOLDING
            self._streak = 0

    def _start_waiting(self, mode: Mode) -> None:
        """Wait for a hand from now on, forgetting anything seen earlier."""
        self.mode = mode
        self._streak = 0
        self._jump = None
        self._seen_at = self._now if self._now is not None else 0.0

    def _is_unconfirmed_jump(self, pan: float, tilt: float) -> bool:
        limit = self.config.follow.jump_angle
        if angle_between(self._pan_filter.value, self._tilt_filter.value, pan, tilt) <= limit:
            self._jump = None
            return False
        confirmed = self._jump is not None and angle_between(*self._jump, pan, tilt) <= limit
        self._jump = None if confirmed else (pan, tilt)
        return not confirmed

    # Set poses

    def _go_to_ready(self, dt: float) -> bool:
        turned = self._turn_to(self.config.ready_pan, self.config.ready_tilt, dt)
        return self._extend_to(self.config.ready_extend, dt) and turned

    def _turn_to(self, pan: float, tilt: float, dt: float) -> bool:
        arrived = [_go(self._pan, pan, dt, self.config.slow_scale), _go(self._tilt, tilt, dt, self.config.slow_scale)]
        return all(arrived)

    def _extend_to(self, extend: float, dt: float) -> bool:
        return _go(self._extend, extend, dt, self.config.slow_scale)

    # Where the head was

    def _remember(self) -> None:
        self._history.append((self._now, self._pan.position, self._tilt.position))
        while self._history[0][0] < self._now - self._history_seconds:
            self._history.popleft()

    def _head_at(self, time: float) -> tuple[float, float]:
        time -= self.config.joint_delay
        after = self._history[-1]
        for entry in reversed(self._history):
            if entry[0] <= time:
                span = after[0] - entry[0]
                k = min(1.0, (time - entry[0]) / span) if span > 0 else 0.0
                return entry[1] + k * (after[1] - entry[1]), entry[2] + k * (after[2] - entry[2])
            after = entry
        return after[1], after[2]


def _go(joint: Joint, goal: float, dt: float, speed_scale: float) -> bool:
    joint.move_to(goal, dt, speed_scale)
    travel = joint.config.max - joint.config.min
    return abs(joint.position - goal) < 1e-3 * travel and abs(joint.velocity) < 0.02 * joint.config.max_speed
