"""Every number the follow logic depends on.

The mechanism is not designed yet, so the defaults marked GUESS are placeholders.
Override any of them in a JSON file and read it with ``load_config``.

Units: metres, seconds and degrees. Pan is positive to the lamp's left (counter
clockwise from above). Tilt is 0 at the horizon and positive upwards.
"""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class JointConfig:
    """Hard position limits, top speed and acceleration of one joint."""

    min: float
    max: float
    max_speed: float
    max_accel: float

    def clamp(self, value: float) -> float:
        return min(self.max, max(self.min, value))


@dataclass(frozen=True)
class CameraConfig:
    # Published field of view of the Raspberry Pi Camera Module 2. GUESS: the camera is not chosen.
    horizontal_fov: float = 62.2
    vertical_fov: float = 48.8
    # GUESS: time from the shutter to the result, used for frames without a capture time.
    latency: float = 0.15
    # A frame older than this is ignored.
    timeout: float = 1.5


@dataclass(frozen=True)
class FollowConfig:
    # Dead zone, as an angle between the light's centre and the hand. The lamp starts
    # moving when the hand is outside `start`. It settles once the hand is inside `settle`
    # and slower than `settle_speed`, so a slow steady hand is followed without stuttering.
    dead_zone_start: float = 5.0
    dead_zone_settle: float = 1.0
    settle_speed: float = 4.0

    # One Euro filter: a low cutoff steadies a still hand, `speed_gain` cuts lag on a fast one.
    smoothing_cutoff_hz: float = 1.2
    smoothing_speed_gain: float = 0.04

    # A hand must be seen in this many frames in a row before the lamp reacts to it.
    acquire_frames: int = 2
    # A jump larger than this in one frame needs a second frame to confirm it.
    jump_angle: float = 25.0

    # Hand gone: ride out short gaps, then hold still, then go back to the ready pose.
    # The gap must cover a missed frame or two at the 2 to 5 frames a second that hand
    # tracking is estimated to reach on a small Raspberry Pi.
    lost_after: float = 1.2
    return_after: float = 20.0
    # Fold up after this long without a hand. None means never without being told.
    fold_after: float | None = None

    # The tilt range allowed while following. The joint itself goes further, to fold.
    tilt_min: float = -80.0
    tilt_max: float = 30.0
    # Height rule: the post extends or retracts so that the light shines down at about
    # this angle. It stays still while the angle is within the band.
    preferred_tilt: float = -40.0
    preferred_tilt_band: float = 10.0
    # With a distance sensor: the head backs away from anything nearer than this, in metres.
    # It moves closer again only beyond `clear_distance`.
    min_distance: float = 0.25
    clear_distance: float = 0.32
    # The sensor sees a narrow cone, so a near reading counts for this long after it was made.
    sensor_memory: float = 1.0
    # A sensor that has reported once and is then silent for this long freezes the arm.
    sensor_timeout: float = 0.5
    # Metres of extension or height asked for per degree outside the band.
    extend_gain: float = 0.01


@dataclass(frozen=True)
class ArmConfig:
    """A folding arm in place of the sliding post. Taken from a proposal that is not approved yet."""

    turn: JointConfig = JointConfig(-170.0, 170.0, 36.0, 60.0)
    # Folded, the upper arm hangs straight down (-90) and the elbow is shut (0).
    shoulder: JointConfig = JointConfig(-90.0, 90.0, 15.0, 30.0)
    elbow: JointConfig = JointConfig(0.0, 180.0, 15.0, 30.0)
    link: float = 0.5  # Length of the upper arm and of the forearm.
    # GUESS: the head stays this far out from the post while following. It also keeps
    # the elbow open, so the arm cannot shut on a hand.
    reach: float = 0.3
    ready_rise: float = 0.35  # Head height above the shoulder in the ready pose.
    max_distance: float = 0.6  # Head to shoulder, limited for early tests.
    # The post turns once the hand is this far to one side of the arm. Pan does the rest.
    turn_band: float = 15.0
    turn_gain: float = 0.5  # Degrees of turn asked for per degree outside the band.


@dataclass(frozen=True)
class LampConfig:
    # Joints. GUESS: every speed, acceleration and angle limit.
    pan: JointConfig = JointConfig(-150.0, 150.0, 70.0, 160.0)
    tilt: JointConfig = JointConfig(-85.0, 90.0, 55.0, 130.0)
    # The one metre of travel is from the brief.
    extend: JointConfig = JointConfig(0.0, 1.0, 0.12, 0.25)

    # GUESS: how long the real joints trail the targets sent to them.
    joint_delay: float = 0.05

    # Geometry. GUESS: head pivot height above the desk with the post retracted.
    retracted_height: float = 0.45
    # Direction the extension moves in: 90 is straight up, 0 is straight forward.
    extend_elevation: float = 90.0

    # Set for a folding arm. `retracted_height` is then the shoulder height, and `extend` is unused.
    arm: ArmConfig | None = None

    # GUESS: folded, the head points straight up and continues the line of the post.
    folded_tilt: float = 90.0
    ready_pan: float = 0.0
    ready_tilt: float = -40.0
    ready_extend: float = 0.35
    # Folding, unfolding and returning run at this fraction of full speed.
    slow_scale: float = 0.5

    camera: CameraConfig = field(default_factory=CameraConfig)
    follow: FollowConfig = field(default_factory=FollowConfig)

    def __post_init__(self) -> None:
        for name in ("pan", "tilt", "extend"):
            joint = getattr(self, name)
            _require(joint.min < joint.max, f"{name}: min must be below max")
            _require(joint.max_speed > 0 and joint.max_accel > 0, f"{name}: speed and acceleration must be above 0")
        f, c = self.follow, self.camera
        _require(self.pan.max - self.pan.min <= 360, "pan: the range cannot exceed one turn")
        _require(self.pan.min <= 0 <= self.pan.max, "pan: 0, the folded angle, must be within its limits")
        _require(self.extend.min == 0, "extend: min must be 0, the retracted length")
        _require(self.tilt.min <= f.tilt_min < f.tilt_max <= self.tilt.max, "follow tilt range must fit inside the tilt limits")
        _require(self.tilt.min <= self.folded_tilt <= self.tilt.max, "folded_tilt is outside the tilt limits")
        _require(f.tilt_min <= self.ready_tilt <= f.tilt_max, "ready_tilt is outside the follow tilt range")
        _require(self.pan.min <= self.ready_pan <= self.pan.max, "ready_pan is outside the pan limits")
        _require(self.extend.min <= self.ready_extend <= self.extend.max, "ready_extend is outside the extend limits")
        if self.arm is not None:
            self._check_arm(self.arm)
        _require(0 < f.dead_zone_settle < f.dead_zone_start, "dead_zone_settle must be above 0 and below dead_zone_start")
        _require(0 < f.min_distance < f.clear_distance, "min_distance must be above 0 and below clear_distance")
        _require(f.sensor_timeout > 0 and f.sensor_memory >= 0, "sensor times are out of range")
        _require(f.settle_speed > 0, "settle_speed must be above 0")
        _require(f.smoothing_cutoff_hz > 0 and f.smoothing_speed_gain >= 0, "smoothing values are out of range")
        _require(f.acquire_frames >= 1, "acquire_frames must be at least 1")
        _require(self.joint_delay >= 0, "joint_delay cannot be negative")
        _require(0 < self.slow_scale <= 1, "slow_scale must be above 0 and at most 1")
        _require(0 < c.horizontal_fov < 170 and 0 < c.vertical_fov < 170, "camera field of view must be between 0 and 170")
        _require(c.latency >= 0 and c.timeout > 0, "camera times are out of range")

    @staticmethod
    def _check_arm(a: ArmConfig) -> None:
        for name in ("turn", "shoulder", "elbow"):
            joint = getattr(a, name)
            _require(joint.min < joint.max, f"arm.{name}: min must be below max")
            _require(joint.max_speed > 0 and joint.max_accel > 0, f"arm.{name}: speed and acceleration must be above 0")
        _require(a.turn.min <= 0 <= a.turn.max, "arm.turn: 0, the folded angle, must be within its limits")
        _require(a.shoulder.min <= -90 <= a.shoulder.max, "arm.shoulder: -90, the folded angle, must be within its limits")
        _require(a.elbow.min <= 0 <= a.elbow.max, "arm.elbow: 0, the folded angle, must be within its limits")
        _require(0 < a.reach < a.max_distance <= 2 * a.link, "arm: reach < max_distance <= two links is required")
        _require(0 <= a.ready_rise and math.hypot(a.reach, a.ready_rise) <= a.max_distance, "arm.ready_rise is out of reach")
        _require(0 <= a.turn_band < 90 and 0 < a.turn_gain <= 1, "arm turn settings are out of range")


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def load_config(path: str) -> LampConfig:
    """Read overrides from a JSON file. Unknown names are errors, so a typo cannot pass silently."""
    with open(path, encoding="utf-8") as f:
        return _override(LampConfig(), json.load(f), "")


def _override(base, values, where: str):
    if not isinstance(values, dict):
        raise ValueError(f"{where or 'config'}: expected an object")
    known = {f.name for f in dataclasses.fields(base)}
    changes = {}
    for name, value in values.items():
        label = f"{where}{name}"
        if name not in known:
            raise ValueError(f"unknown setting: {label}")
        current = getattr(base, name)
        if label == "arm" and value is not None:
            current = current or ArmConfig()
        if dataclasses.is_dataclass(current):
            changes[name] = _override(current, value, label + ".")
            continue
        optional = label in ("follow.fold_after", "arm")
        is_number = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        if not is_number and not (optional and value is None):
            raise ValueError(f"{label}: expected a number")
        changes[name] = value
    return dataclasses.replace(base, **changes)
