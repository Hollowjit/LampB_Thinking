"""Follow logic for the smart lamp. Standard library only, so it runs on a Raspberry Pi."""

from .arm import ArmAngles, arm_angles
from .config import CameraConfig, FollowConfig, JointConfig, LampConfig, load_config
from .controller import FollowController, Hand, JointTargets, Mode

__all__ = [
    "ArmAngles",
    "CameraConfig",
    "FollowConfig",
    "FollowController",
    "Hand",
    "JointConfig",
    "JointTargets",
    "LampConfig",
    "Mode",
    "arm_angles",
    "load_config",
]
