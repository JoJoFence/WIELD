"""Real G1 hardware bridge — same API as G1MujocoSim, talks to two services:

  - **unitree_sdk2_python** for the 29 body joints
      sub  rt/lowstate   (LowState_  in the unitree_hg msg pkg)
      pub  rt/lowcmd     (LowCmd_)
      The G1 SDK uses the `unitree_hg` (humanoid) message family, NOT
      `unitree_go` (quadruped) — easy to confuse.

  - **dex1_1_gripper_server** for the parallel-jaw finray grippers
      sub  rt/dex1/{left,right}/state   (MotorStates_, single motor per side)
      pub  rt/dex1/{left,right}/cmd     (MotorCmds_)
      You must launch the daemon separately:
          sudo ./dex1_1_gripper_server --network <iface>

Joint enumeration is the Unitree canonical order (see SDK_JOINT_NAMES below).
We hold a permutation map so the deploy loop can keep working in BFS order
(matching the policy's training).

This module only imports unitree_sdk2_python lazily inside __init__ so the
package can still be imported on machines without the SDK (e.g., for
inspecting demo .npz files).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np

from .mujoco_sim import SimState  # reuse the same state dataclass


# Canonical Unitree G1 LowCmd / LowState joint order. 29 entries.
# Source: Unitree G1 SDK example code + URDF cross-check. Same on standard
# G1 and EDU. Order is fixed by the SDK's per-joint MotorCmd[i] index.
SDK_JOINT_NAMES = [
    "left_hip_pitch_joint",       # 0
    "left_hip_roll_joint",        # 1
    "left_hip_yaw_joint",         # 2
    "left_knee_joint",            # 3
    "left_ankle_pitch_joint",     # 4
    "left_ankle_roll_joint",      # 5
    "right_hip_pitch_joint",      # 6
    "right_hip_roll_joint",       # 7
    "right_hip_yaw_joint",        # 8
    "right_knee_joint",           # 9
    "right_ankle_pitch_joint",    # 10
    "right_ankle_roll_joint",     # 11
    "waist_yaw_joint",            # 12
    "waist_roll_joint",           # 13
    "waist_pitch_joint",          # 14
    "left_shoulder_pitch_joint",  # 15
    "left_shoulder_roll_joint",   # 16
    "left_shoulder_yaw_joint",    # 17
    "left_elbow_joint",           # 18
    "left_wrist_roll_joint",      # 19
    "left_wrist_pitch_joint",     # 20
    "left_wrist_yaw_joint",       # 21
    "right_shoulder_pitch_joint", # 22
    "right_shoulder_roll_joint",  # 23
    "right_shoulder_yaw_joint",   # 24
    "right_elbow_joint",          # 25
    "right_wrist_roll_joint",     # 26
    "right_wrist_pitch_joint",    # 27
    "right_wrist_yaw_joint",      # 28
]
SDK_NUM_MOTORS = 29

# Per-joint PD gains for the SDK LowCmd. We *match BeyondMimic / robot_cfg.py*
# so the real robot's PD response is the same as what the policy was trained
# against. These ARE the gains that get sent every step (the SDK applies its
# PD loop in motor firmware at 1 kHz).
#
# Note on waist: G1-Balance-RL training used kp=200/40/40 (yaw/roll/pitch) in
# IsaacLab's implicit actuator model. Pushing that to the real SDK causes
# motor chatter/grinding — the firmware can't deliver an ideal-PD response at
# that stiffness. Keep waist at the BeyondMimic values; the gap with training
# has to be closed on the *training* side (retrain with deploy-realistic gains)
# rather than the deploy side.
SDK_KP_BY_NAME = {
    "left_hip_pitch_joint": 40.18,  "right_hip_pitch_joint": 40.18,
    "left_hip_roll_joint": 99.10,   "right_hip_roll_joint": 99.10,
    "left_hip_yaw_joint": 40.18,    "right_hip_yaw_joint": 40.18,
    "left_knee_joint": 99.10,       "right_knee_joint": 99.10,
    "left_ankle_pitch_joint": 28.50, "right_ankle_pitch_joint": 28.50,
    "left_ankle_roll_joint": 28.50,  "right_ankle_roll_joint": 28.50,
    "waist_yaw_joint": 40.18,
    "waist_roll_joint": 28.50,
    "waist_pitch_joint": 28.50,
    "left_shoulder_pitch_joint": 14.25, "right_shoulder_pitch_joint": 14.25,
    "left_shoulder_roll_joint": 14.25,  "right_shoulder_roll_joint": 14.25,
    "left_shoulder_yaw_joint": 14.25,   "right_shoulder_yaw_joint": 14.25,
    "left_elbow_joint": 14.25,          "right_elbow_joint": 14.25,
    "left_wrist_roll_joint": 14.25,     "right_wrist_roll_joint": 14.25,
    "left_wrist_pitch_joint": 16.78,    "right_wrist_pitch_joint": 16.78,
    "left_wrist_yaw_joint": 16.78,      "right_wrist_yaw_joint": 16.78,
}
SDK_KD_BY_NAME = {
    "left_hip_pitch_joint": 2.56,   "right_hip_pitch_joint": 2.56,
    "left_hip_roll_joint": 6.31,    "right_hip_roll_joint": 6.31,
    "left_hip_yaw_joint": 2.56,     "right_hip_yaw_joint": 2.56,
    "left_knee_joint": 6.31,        "right_knee_joint": 6.31,
    "left_ankle_pitch_joint": 1.81, "right_ankle_pitch_joint": 1.81,
    "left_ankle_roll_joint": 1.81,  "right_ankle_roll_joint": 1.81,
    "waist_yaw_joint": 2.56,
    "waist_roll_joint": 1.81,
    "waist_pitch_joint": 1.81,
    "left_shoulder_pitch_joint": 0.91, "right_shoulder_pitch_joint": 0.91,
    "left_shoulder_roll_joint": 0.91,  "right_shoulder_roll_joint": 0.91,
    "left_shoulder_yaw_joint": 0.91,   "right_shoulder_yaw_joint": 0.91,
    "left_elbow_joint": 0.91,          "right_elbow_joint": 0.91,
    "left_wrist_roll_joint": 0.91,     "right_wrist_roll_joint": 0.91,
    "left_wrist_pitch_joint": 1.07,    "right_wrist_pitch_joint": 1.07,
    "left_wrist_yaw_joint": 1.07,      "right_wrist_yaw_joint": 1.07,
}

# Damped fallback gains used during shutdown / fault state. High kd, zero kp
# brings the robot to a safe coast — joints don't fight the operator if they
# have to manually reposition the robot.
SDK_DAMPED_KP = 0.0
SDK_DAMPED_KD = 5.0

# Dex1-1 gripper q range. After calibration q ≈ 0 = closed, q ≈ 5.5 = open.
# Confirm with `./test_dex1_1_gripper_server` once the daemon is up; tune
# GRIPPER_Q_OPEN here if your unit's full-open is different.
GRIPPER_Q_OPEN = 5.5
GRIPPER_Q_CLOSED = 0.0
GRIPPER_KP = 5.0
GRIPPER_KD = 0.05


@dataclass
class _GripperLatest:
    """Last published state from one Dex1-1 gripper."""
    q: float = 0.0
    dq: float = 0.0
    received: bool = False


class G1RobotBridge:
    """Real G1 + dex1_1 gripper bridge. Same API as G1MujocoSim.

    Threading model:
      - unitree_sdk2_python and dex1_1's DDS layer both spawn their own
        background threads for receiving messages. We register callbacks
        that just write the latest message into instance attributes under
        a small lock; the main loop reads those attributes.
      - The main loop publishes commands at the policy rate (50 Hz). The
        SDK's onboard controller runs its joint PD at 1 kHz between our
        commands.

    Safety:
      - On close() we publish a damped (kd=5, kp=0) command 10 times so
        the robot is safe-coasting even if the Python process dies. Pair
        with the SafetyController layer in the deploy loop for the full
        safety story.
    """

    BODY_JOINT_COUNT = SDK_NUM_MOTORS
    GRIPPER_JOINTS = ("gripper_prismatic_1_L", "gripper_prismatic_1_R")  # logical names

    def __init__(
        self,
        joint_order_bfs: list[str],
        network_interface: str = "eth0",
        domain_id: int = 0,
        gripper_q_open: float = GRIPPER_Q_OPEN,
        gripper_q_closed: float = GRIPPER_Q_CLOSED,
        gripper_kp: float = GRIPPER_KP,
        gripper_kd: float = GRIPPER_KD,
        enable_left_gripper: bool = True,
        enable_right_gripper: bool = True,
        release_high_level_control: bool = True,
    ):
        # ---- Lazy import — keeps package importable on machines without SDK ----
        try:
            from unitree_sdk2py.core.channel import (  # type: ignore
                ChannelFactoryInitialize,
                ChannelPublisher,
                ChannelSubscriber,
            )
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import (  # type: ignore
                LowCmd_ as HgLowCmd_,
                LowState_ as HgLowState_,
            )
            from unitree_sdk2py.idl.default import (  # type: ignore
                unitree_hg_msg_dds__LowCmd_ as HgLowCmdDefault,
            )
            from unitree_sdk2py.utils.crc import CRC  # type: ignore
        except ImportError as e:
            raise ImportError(
                "unitree_sdk2_python not importable. "
                "On the deploy machine: pip install unitree_sdk2_python."
            ) from e

        # MotorCmds_ / MotorStates_ for grippers — these come from the
        # unitree_go message family (the dex1_1_service was built against
        # the older SDK). They're publishable just the same.
        try:
            from unitree_sdk2py.idl.unitree_go.msg.dds_ import (  # type: ignore
                MotorCmds_ as GoMotorCmds_,
                MotorStates_ as GoMotorStates_,
                MotorCmd_ as GoMotorCmd_,
            )
            # from unitree_sdk2py.idl.default import (  # type: ignore
            #     unitree_go_msg_dds__MotorCmds_ as GoMotorCmdsDefault,
            # )
        except ImportError as e:
            raise ImportError(
                "unitree_sdk2py is missing the unitree_go message bindings used "
                "by dex1_1_service. Reinstall the SDK with the full IDL set."
            ) from e

        self._HgLowCmd_ = HgLowCmd_
        self._HgLowCmdDefault = HgLowCmdDefault
        self._GoMotorCmds_ = GoMotorCmds_
        self._GoMotorCmd_ = GoMotorCmd_
        # self._GoMotorCmdsDefault = GoMotorCmdsDefault
        self._CRC = CRC()

        # Initialize DDS once globally.
        ChannelFactoryInitialize(domain_id, network_interface)

        # Release the onboard high-level controller. Without this, the G1
        # ignores our LowCmd publishes entirely (any high-level mode like
        # "ai_sport" / locomotion / damp owns the joints and our writes
        # are swallowed). We always call this; ReleaseMode is idempotent
        # when no mode is active.
        if release_high_level_control:
            try:
                from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import (  # type: ignore
                    MotionSwitcherClient,
                )
                ms = MotionSwitcherClient()
                ms.SetTimeout(5.0)
                ms.Init()
                _, info = ms.CheckMode()
                active = (info or {}).get("name", "")
                if active:
                    print(f"[G1RobotBridge] high-level mode '{active}' active; "
                          "releasing.", flush=True)
                    ms.ReleaseMode()
                    # Poll until released or timeout. Don't proceed until the
                    # robot really gives us the joints.
                    t0 = time.time()
                    while time.time() - t0 < 3.0:
                        _, info = ms.CheckMode()
                        if not (info or {}).get("name", ""):
                            break
                        time.sleep(0.05)
                    else:
                        print("[G1RobotBridge] WARNING: ReleaseMode did not clear "
                              "the active mode within 3s. LowCmd may still be "
                              "ignored.", flush=True)
                    print("[G1RobotBridge] high-level mode released.", flush=True)
                else:
                    print("[G1RobotBridge] no high-level mode active; LowCmd is "
                          "already accepted.", flush=True)
            except Exception as e:
                print(f"[G1RobotBridge] WARNING: could not release high-level "
                      f"mode ({e!r}). If the robot ignores commands, you may "
                      "need to release via the controller (L2+B).", flush=True)

        # Body joint maps.
        self.joint_order_bfs = list(joint_order_bfs)
        self._bfs_to_sdk = np.array(
            [SDK_JOINT_NAMES.index(n) for n in self.joint_order_bfs],
            dtype=np.int32,
        )
        # Per-joint PD gains in BFS order, taken from the BeyondMimic table above.
        self._kp_bfs = np.array(
            [SDK_KP_BY_NAME[n] for n in self.joint_order_bfs], dtype=np.float64
        )
        self._kd_bfs = np.array(
            [SDK_KD_BY_NAME[n] for n in self.joint_order_bfs], dtype=np.float64
        )

        # Body state cache (fed by callback).
        self._state_lock = threading.Lock()
        self._latest_lowstate = None  # raw msg, may be None until first arrival
        self._first_state_t = None
        # mode_machine is the robot firmware's current "machine mode" — every
        # LowCmd we publish MUST echo back the value reported in LowState or
        # the robot silently drops the command. Captured in _on_lowstate from
        # the first state we see.
        self._mode_machine = 0
        self._mode_machine_captured = False

        # Body sub/pub.
        self._lowstate_sub = ChannelSubscriber("rt/lowstate", HgLowState_)
        self._lowstate_sub.Init(self._on_lowstate, 1)
        self._lowcmd_pub = ChannelPublisher("rt/lowcmd", HgLowCmd_)
        self._lowcmd_pub.Init()

        # Pre-allocated LowCmd we mutate each step (avoids GC pressure).
        self._lowcmd = self._HgLowCmdDefault()
        for i in range(SDK_NUM_MOTORS):
            # mode 1 = motor enabled, FOC torque control with position+velocity loops
            self._lowcmd.motor_cmd[i].mode = 1
            self._lowcmd.motor_cmd[i].q = 0.0
            self._lowcmd.motor_cmd[i].dq = 0.0
            self._lowcmd.motor_cmd[i].kp = SDK_DAMPED_KP  # safe-on-construction
            self._lowcmd.motor_cmd[i].kd = SDK_DAMPED_KD
            self._lowcmd.motor_cmd[i].tau = 0.0

        # Gripper state.
        self._enable_left_grip = enable_left_gripper
        self._enable_right_grip = enable_right_gripper
        self._grip_q_open = gripper_q_open
        self._grip_q_closed = gripper_q_closed
        self._grip_kp = gripper_kp
        self._grip_kd = gripper_kd

        self._left_grip_state = _GripperLatest()
        self._right_grip_state = _GripperLatest()

        if enable_left_gripper:
            self._left_grip_pub = ChannelPublisher("rt/dex1/left/cmd", GoMotorCmds_)
            self._left_grip_pub.Init()
            self._left_grip_sub = ChannelSubscriber("rt/dex1/left/state", GoMotorStates_)
            self._left_grip_sub.Init(self._on_left_grip_state, 1)
            # self._left_grip_cmd = self._GoMotorCmdsDefault()
            # # MotorCmds is a sequence — resize to 1 (single motor per gripper).
            # self._left_grip_cmd.cmds.resize(1)  # type: ignore
            self._left_grip_cmd = self._GoMotorCmds_(
                [self._GoMotorCmd_(0, 0.0, 0.0, 0.0, 0.0, 0.0, [0, 0, 0])]
            )
        else:
            self._left_grip_pub = None
            self._left_grip_sub = None
            self._left_grip_cmd = None

        if enable_right_gripper:
            self._right_grip_pub = ChannelPublisher("rt/dex1/right/cmd", GoMotorCmds_)
            self._right_grip_pub.Init()
            self._right_grip_sub = ChannelSubscriber("rt/dex1/right/state", GoMotorStates_)
            self._right_grip_sub.Init(self._on_right_grip_state, 1)
            # self._right_grip_cmd = self._GoMotorCmdsDefault()
            # self._right_grip_cmd.cmds.resize(1)  # type: ignore
            self._right_grip_cmd = self._GoMotorCmds_(
                [self._GoMotorCmd_(0, 0.0, 0.0, 0.0, 0.0, 0.0, [0, 0, 0])]
            )
        else:
            self._right_grip_pub = None
            self._right_grip_sub = None
            self._right_grip_cmd = None

        self._closed = False

    # ---- Callbacks ----

    def _on_lowstate(self, msg):
        with self._state_lock:
            self._latest_lowstate = msg
            if self._first_state_t is None:
                self._first_state_t = time.time()
            if not self._mode_machine_captured:
                self._mode_machine = int(msg.mode_machine)
                self._mode_machine_captured = True

    def _on_left_grip_state(self, msg):
        if len(msg.states) > 0:
            self._left_grip_state.q = float(msg.states[0].q)
            self._left_grip_state.dq = float(msg.states[0].dq)
            self._left_grip_state.received = True

    def _on_right_grip_state(self, msg):
        if len(msg.states) > 0:
            self._right_grip_state.q = float(msg.states[0].q)
            self._right_grip_state.dq = float(msg.states[0].dq)
            self._right_grip_state.received = True

    # ---- Lifecycle ----

    def wait_until_ready(self, timeout_s: float = 5.0):
        """Block until the first LowState message has been received."""
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            with self._state_lock:
                if self._latest_lowstate is not None:
                    if self._enable_left_grip and not self._left_grip_state.received:
                        pass
                    elif self._enable_right_grip and not self._right_grip_state.received:
                        pass
                    else:
                        return
            time.sleep(0.01)
        raise TimeoutError(
            f"No LowState message in {timeout_s:.1f}s. Check robot is on, "
            "EDU mode is set, network interface is correct, and the "
            "dex1_1_gripper_server daemon is running for grippers."
        )

    def close(self):
        """Send several damped commands so the robot coasts after we exit."""
        if self._closed:
            return
        self._lowcmd.mode_pr = 0
        self._lowcmd.mode_machine = self._mode_machine
        for i in range(SDK_NUM_MOTORS):
            self._lowcmd.motor_cmd[i].q = 0.0
            self._lowcmd.motor_cmd[i].dq = 0.0
            self._lowcmd.motor_cmd[i].kp = SDK_DAMPED_KP
            self._lowcmd.motor_cmd[i].kd = SDK_DAMPED_KD
            self._lowcmd.motor_cmd[i].tau = 0.0
        for _ in range(10):
            self._lowcmd.crc = self._CRC.Crc(self._lowcmd)
            self._lowcmd_pub.Write(self._lowcmd)
            time.sleep(0.005)
        self._closed = True

    # ---- API mirroring G1MujocoSim ----

    @property
    def dt_policy(self) -> float:
        return 1.0 / 50.0  # nominal — actual rate set by the deploy loop's pacing

    def reset(self):
        """No-op for the real robot. Real reset = operator stands the robot
        in damped mode then enters control. Provided for API symmetry."""
        pass

    def get_state(self) -> SimState:
        """Read latest cached state and translate into the BFS-order SimState."""
        with self._state_lock:
            ls = self._latest_lowstate
        if ls is None:
            raise RuntimeError("get_state() called before first LowState arrived. "
                               "Call wait_until_ready() first.")

        joint_pos_sdk = np.array(
            [ls.motor_state[i].q for i in range(SDK_NUM_MOTORS)], dtype=np.float32,
        )
        joint_vel_sdk = np.array(
            [ls.motor_state[i].dq for i in range(SDK_NUM_MOTORS)], dtype=np.float32,
        )
        joint_pos_bfs = joint_pos_sdk[self._bfs_to_sdk]
        joint_vel_bfs = joint_vel_sdk[self._bfs_to_sdk]

        # IMU
        imu = ls.imu_state
        # quaternion fields on the SDK message: (w, x, y, z)
        base_quat_w = np.array(
            [imu.quaternion[0], imu.quaternion[1],
             imu.quaternion[2], imu.quaternion[3]], dtype=np.float32,
        )
        base_ang_vel_b = np.array(
            [imu.gyroscope[0], imu.gyroscope[1], imu.gyroscope[2]], dtype=np.float32,
        )

        return SimState(
            joint_pos_bfs=joint_pos_bfs,
            joint_vel_bfs=joint_vel_bfs,
            base_pos_w=np.zeros(3, dtype=np.float32),       # robot has no world pose sense
            base_quat_w=base_quat_w,
            base_lin_vel_w=np.zeros(3, dtype=np.float32),   # not estimated (per design)
            base_ang_vel_b=base_ang_vel_b,
            grip_left_pos=self._left_grip_state.q,
            grip_right_pos=self._right_grip_state.q,
        )

    def set_body_targets(self, joint_targets_bfs: np.ndarray):
        """Send 29 joint position targets (BFS order) at the BeyondMimic gains."""
        targets = np.asarray(joint_targets_bfs, dtype=np.float64)
        if targets.shape != (SDK_NUM_MOTORS,):
            raise ValueError(f"expected shape ({SDK_NUM_MOTORS},), got {targets.shape}")

        # Permute BFS -> SDK and write into the pre-allocated LowCmd.
        # Also (re)write the BFS gain table — robust against any external
        # process that might mess with the cmd struct.
        for sdk_i in range(SDK_NUM_MOTORS):
            # Find the BFS index whose joint maps to this SDK index.
            # _bfs_to_sdk[bfs_i] = sdk_i, so we need an inverse lookup. Build
            # it once; it's small enough that recomputing each call is fine
            # but caching is cleaner.
            pass  # see _send_lowcmd below — we use a cached inverse map

        self._publish_lowcmd_bfs_targets(targets)

    def _publish_lowcmd_bfs_targets(self, targets_bfs: np.ndarray):
        # Inverse permutation: sdk_i -> bfs_i
        if not hasattr(self, "_sdk_to_bfs"):
            self._sdk_to_bfs = np.empty(SDK_NUM_MOTORS, dtype=np.int32)
            for bfs_i, sdk_i in enumerate(self._bfs_to_sdk):
                self._sdk_to_bfs[sdk_i] = bfs_i

        # Top-level mode fields. mode_pr=0 = pitch/roll (per-axis) joints,
        # which matches our trained policy. mode_machine must echo whatever
        # the firmware reported in LowState or the command is dropped.
        self._lowcmd.mode_pr = 0
        self._lowcmd.mode_machine = self._mode_machine

        for sdk_i in range(SDK_NUM_MOTORS):
            bfs_i = int(self._sdk_to_bfs[sdk_i])
            self._lowcmd.motor_cmd[sdk_i].mode = 1
            self._lowcmd.motor_cmd[sdk_i].q = float(targets_bfs[bfs_i])
            self._lowcmd.motor_cmd[sdk_i].dq = 0.0
            self._lowcmd.motor_cmd[sdk_i].kp = float(self._kp_bfs[bfs_i])
            self._lowcmd.motor_cmd[sdk_i].kd = float(self._kd_bfs[bfs_i])
            self._lowcmd.motor_cmd[sdk_i].tau = 0.0

        self._lowcmd.crc = self._CRC.Crc(self._lowcmd)
        self._lowcmd_pub.Write(self._lowcmd)

    def set_gripper_targets(self, grip_left: float, grip_right: float):
        """Set per-side grip in [0, 1] (1 = closed) and publish to dex1_1 server."""
        if self._enable_left_grip:
            q_l = self._grip_to_q(grip_left)
            self._left_grip_cmd.cmds[0].mode = 1
            self._left_grip_cmd.cmds[0].q = q_l
            self._left_grip_cmd.cmds[0].dq = 0.0
            self._left_grip_cmd.cmds[0].kp = self._grip_kp
            self._left_grip_cmd.cmds[0].kd = self._grip_kd
            self._left_grip_cmd.cmds[0].tau = 0.0
            self._left_grip_pub.Write(self._left_grip_cmd)

        if self._enable_right_grip:
            q_r = self._grip_to_q(grip_right)
            self._right_grip_cmd.cmds[0].mode = 1
            self._right_grip_cmd.cmds[0].q = q_r
            self._right_grip_cmd.cmds[0].dq = 0.0
            self._right_grip_cmd.cmds[0].kp = self._grip_kp
            self._right_grip_cmd.cmds[0].kd = self._grip_kd
            self._right_grip_cmd.cmds[0].tau = 0.0
            self._right_grip_pub.Write(self._right_grip_cmd)

    def _grip_to_q(self, grip: float) -> float:
        g = max(0.0, min(1.0, float(grip)))
        return self._grip_q_open - g * (self._grip_q_open - self._grip_q_closed)

    def step(self):
        """No-op. The real robot runs its motor PD at 1 kHz on its own
        firmware between our LowCmd publishes; we just keep publishing at
        50 Hz from the deploy loop."""
        pass
