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

from .carrier import JointTargets, arrived, make_carrier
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


class FollowController:
    def __init__(self, config: LampConfig | None = None) -> None:
        """Starts folded. The real lamp must be folded too, since nothing here measures it."""
        self.config = c = config or LampConfig()
        self.mode = Mode.FOLDED
        self._pan = Joint(c.pan, 0.0)
        self._tilt = Joint(c.tilt, c.folded_tilt)
        self._carrier = make_carrier(c)
        self._mode_to_resume = Mode.FOLDED

        f = c.follow
        self._pan_filter = OneEuroFilter(f.smoothing_cutoff_hz, f.smoothing_speed_gain)
        self._tilt_filter = OneEuroFilter(f.smoothing_cutoff_hz, f.smoothing_speed_gain)
        self._history_seconds = c.camera.timeout + c.joint_delay
        self._history: deque[tuple[float, float, float]] = deque()  # time, heading, tilt
        self._now: float | None = None
        self._frame_time: float | None = None  # Capture time of the newest frame used.
        self._sighting_time: float | None = None  # Capture time of the newest accepted sighting.
        self._seen_at = -math.inf  # Step time of the newest accepted sighting.
        self._streak = 0
        self._jump: tuple[float, float] | None = None
        self._distances: deque[tuple[float, float]] = deque()  # Step time, metres.
        self._distance_time: float | None = None  # Step time of the newest report, None without a sensor.
        self._backing_away = False
        self._chasing = False
        self._aim = (c.ready_pan, c.ready_tilt)  # Heading in the room, and tilt.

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
            self._aim = (self._heading, self._tilt.position)
            self._chasing = False

    def see_distance(self, metres: float | None) -> None:
        """Report the nearest thing in front of the head, or None if nothing is in range.

        Optional. A lamp that never calls this follows without knowing how close it is.
        """
        if self._now is None:
            return
        # A broken reading is not proof of a clear path, so it is left to time out.
        if metres is not None and not 0 <= metres < math.inf:
            return
        self._distance_time = self._now
        if metres is not None:
            self._distances.append((self._now, metres))

    # Output

    def step(self, now: float) -> JointTargets:
        """Advance to time `now`, in seconds, and return where each joint should be."""
        dt = 0.0 if self._now is None else min(MAX_STEP, max(0.0, now - self._now))
        self._now = now if self._now is None else max(self._now, now)

        moving_by_itself = self.mode in (Mode.UNFOLDING, Mode.RETURNING, Mode.FOLDING)
        if moving_by_itself and (self._sensor_is_silent() or self._too_close()):
            # Wait for the way to clear.
            self._pan.brake(dt)
            self._tilt.brake(dt)
            self._brake_carrier(dt)
        elif self.mode is Mode.FOLLOWING:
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
            if self._carrier.go_ready(dt):
                if self._turn_to(self.config.ready_pan, self.config.ready_tilt, dt):
                    self._start_waiting(Mode.READY)
            else:
                self._pan.brake(dt)
                self._tilt.brake(dt)
        elif self.mode is Mode.FOLDING:
            # Line the head up with the post first, then sink.
            if self._turn_to(0.0, self.config.folded_tilt, dt):
                if self._carrier.go_folded(dt):
                    self.mode = Mode.FOLDED
            else:
                self._brake_carrier(dt)
        else:
            self._pan.brake(dt)
            self._tilt.brake(dt)
            self._brake_carrier(dt)

        fold_after = self.config.follow.fold_after
        if fold_after is not None and self.mode is Mode.READY and self._now - self._seen_at >= fold_after:
            self.fold()

        self._remember()
        return self.targets

    @property
    def targets(self) -> JointTargets:
        carried = {name: joint.position for name, joint in self._carrier.joints.items()}
        return JointTargets(self._pan.position, self._tilt.position, **carried)

    @property
    def is_still(self) -> bool:
        return all(abs(j.velocity) < 1e-3 * j.config.max_speed for j in (self._pan, self._tilt, *self._carrier.joints.values()))

    # Following

    def _follow(self, dt: float) -> None:
        f = self.config.follow
        if self._now - self._seen_at >= f.lost_after:
            self._hold()
            self._finish_turn(dt)
            return

        tilt = min(f.tilt_max, max(f.tilt_min, self._tilt_filter.value))
        heading = self._carrier.turn + self._pan_for(self._pan_filter.value)
        off_by = angle_between(self._heading, self._tilt.position, heading, tilt)
        if off_by > f.dead_zone_start:
            self._chasing = True
        elif off_by < f.dead_zone_settle and self._hand_speed() < f.settle_speed:
            self._chasing = False
        if self._chasing:
            # Not the reachable heading: the post may turn and bring the rest within reach.
            self._aim = (self._pan_filter.value, tilt)
        if self._sensor_is_silent():
            self._brake_carrier(dt)
        elif self._too_close():
            self._carrier.back_away(self._heading, self._tilt.position, dt)
        else:
            clear = self._nearest() >= f.clear_distance
            self._carrier.follow(self._pan_filter.value, tilt, clear, dt)
        self._turn_to_aim(dt)

    @property
    def _heading(self) -> float:
        return self._carrier.turn + self._pan.position

    def _pan_for(self, heading: float) -> float:
        return reachable_pan(heading - self._carrier.turn, self._pan.position, self.config.pan)

    def _turn_to_aim(self, dt: float) -> None:
        self._pan.move_to(self._pan_for(self._aim[0]), dt)
        self._tilt.move_to(self._aim[1], dt)

    def _sensor_is_silent(self) -> bool:
        return self._distance_time is not None and self._now - self._distance_time > self.config.follow.sensor_timeout

    def _too_close(self) -> bool:
        f = self.config.follow
        # Back off a little further than the limit, so the lamp does not twitch at it.
        limit = (f.min_distance + f.clear_distance) / 2 if self._backing_away else f.min_distance
        self._backing_away = self._nearest() < limit
        return self._backing_away

    def _nearest(self) -> float:
        """The nearest recent reading, or infinity if there is none."""
        while self._distances and self._distances[0][0] < self._now - self.config.follow.sensor_memory:
            self._distances.popleft()
        return min((metres for _, metres in self._distances), default=math.inf)

    def _brake_carrier(self, dt: float) -> None:
        for joint in self._carrier.joints.values():
            joint.brake(dt)

    def _hand_speed(self) -> float:
        across = self._pan_filter.speed * math.cos(math.radians(self._tilt_filter.value))
        return math.hypot(across, self._tilt_filter.speed)

    def _finish_turn(self, dt: float) -> None:
        """Keep turning to where the hand was last seen, which also shows what is just past it."""
        if self._too_close() and not self._sensor_is_silent():
            self._carrier.back_away(self._heading, self._tilt.position, dt)
        else:
            self._brake_carrier(dt)
        self._turn_to_aim(dt)

    def _hold(self) -> None:
        if self.mode is Mode.STOPPED:
            self._aim = (self._heading, self._tilt.position)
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
        return self._carrier.go_ready(dt) and turned

    def _turn_to(self, pan: float, tilt: float, dt: float) -> bool:
        self._pan.move_to(pan, dt, self.config.slow_scale)
        self._tilt.move_to(tilt, dt, self.config.slow_scale)
        return arrived(self._pan, pan) and arrived(self._tilt, tilt)

    # Where the head was

    def _remember(self) -> None:
        self._history.append((self._now, self._heading, self._tilt.position))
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
