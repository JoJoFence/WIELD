"""Deploy stack for the G1 whole-body manipulation policy.

Standalone — no IsaacLab dependency. Designed to run on the deploy machine
that talks to the real robot (or to a MuJoCo simulator standing in for it).

Modules:
  - policy_runner: ONNX reach policy + obs normalizer
  - kinematics:    forward kinematics (palm pose) via MuJoCo
  - obs_builder:   assemble the 130-D reach observation
  - mujoco_sim:    closed-loop physics for sim-only deploy
  - mujoco_viewer: passive mirror of robot state (real-robot mode)
  - robot_bridge:  unitree_sdk2_python wrapper (real-robot mode)

Inputs come from `g1_teleop.QuestController`. Outputs feed either the
MuJoCo physics or the Unitree SDK.
"""

from .policy_runner import ReachPolicyRunner  # noqa: F401
from .robot_bridge import G1RobotBridge, SDK_JOINT_NAMES  # noqa: F401
from .safety import SafetyController, SafetyMode, joint_limits_from_mjcf  # noqa: F401

__all__ = [
    "ReachPolicyRunner",
    "G1RobotBridge",
    "SDK_JOINT_NAMES",
    "SafetyController",
    "SafetyMode",
    "joint_limits_from_mjcf",
]
