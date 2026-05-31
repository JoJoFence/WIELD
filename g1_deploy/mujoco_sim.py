"""Closed-loop MuJoCo simulation for the deploy stack.

Wraps MuJoCo physics for the deploy_sim use case (no real robot).
Same MjModel as the kinematics module — but here we step physics, while
kinematics is FK-only. Two separate `MjData` instances avoid stepping
side-effects from polluting the FK queries that obs_builder makes.

The deploy stack expects to interact with MuJoCo through this class:
  sim.reset()
  state = sim.get_state()                    # joint pos/vel + base pose/vel (BFS order)
  sim.set_body_targets(joint_targets_bfs)    # 29-D body joint targets
  sim.set_gripper_targets(grip_left, grip_right)   # scalars 0..1, 1 = closed
  sim.step()                                 # advances physics by decimation steps
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


# Gripper control: MJCF uses <motor> (force) actuators with damping=5 in the
# joint defs. We layer software PD on top to track a position target.
# kp / kd match the IsaacLab `grippers` actuator group.
_GRIPPER_KP = 1000.0
_GRIPPER_KD = 20.0
# Gripper joint range in meters (matches MJCF: range="0 0.060", upper=open).
_GRIPPER_OPEN_M = 0.060
_GRIPPER_CLOSED_M = 0.0


@dataclass
class SimState:
    """Robot state in BFS order (matches the policy's obs convention)."""
    joint_pos_bfs: np.ndarray   # (29,) body joints, radians
    joint_vel_bfs: np.ndarray   # (29,) rad/s
    base_pos_w: np.ndarray      # (3,)
    base_quat_w: np.ndarray     # (4,) wxyz
    base_lin_vel_w: np.ndarray  # (3,) world frame
    base_ang_vel_b: np.ndarray  # (3,) BASE frame (transformed inside)
    grip_left_pos: float        # current left gripper jaw_1 position
    grip_right_pos: float       # current right gripper jaw_1 position


class G1MujocoSim:
    """MuJoCo physics for the G1 deploy_sim loop."""

    BODY_JOINT_COUNT = 29
    GRIPPER_JOINTS = ("gripper_prismatic_1_L", "gripper_prismatic_1_R")

    # Spawn pose for the robot — matches the BeyondMimic init in robot_cfg.py.
    # The MJCF keyframe puts the robot at z=1.0 with a different arm pose;
    # we override after keyframe load so scene objects stay placed but the
    # robot pose matches what the policy was trained against.
    SPAWN_BASE_POS = (0.0, 0.0, 0.76)
    SPAWN_BASE_QUAT = (1.0, 0.0, 0.0, 0.0)  # wxyz

    def __init__(
        self,
        mjcf_path: str,
        joint_order_bfs: list[str],
        default_joint_pos_bfs: np.ndarray | None = None,
        decimation: int = 4,
        keyframe_name: str = "home",
    ):
        self._model = mujoco.MjModel.from_xml_path(mjcf_path)
        self._data = mujoco.MjData(self._model)
        self._decimation = decimation

        # --- Build name lookups for joints, actuators, bodies ---
        self._joint_name_to_id = {}
        for jid in range(self._model.njnt):
            n = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            if n:
                self._joint_name_to_id[n] = jid

        self._actuator_name_to_id = {}
        for aid in range(self._model.nu):
            n = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid)
            if n:
                self._actuator_name_to_id[n] = aid

        # BFS -> qpos slot, qvel slot, actuator id (body joints).
        self._bfs_to_qpos = np.empty(self.BODY_JOINT_COUNT, dtype=np.int32)
        self._bfs_to_qvel = np.empty(self.BODY_JOINT_COUNT, dtype=np.int32)
        self._bfs_to_act = np.empty(self.BODY_JOINT_COUNT, dtype=np.int32)
        for i, name in enumerate(joint_order_bfs):
            jid = self._joint_name_to_id[name]
            self._bfs_to_qpos[i] = self._model.jnt_qposadr[jid]
            self._bfs_to_qvel[i] = self._model.jnt_dofadr[jid]
            self._bfs_to_act[i] = self._actuator_name_to_id[name]

        # Gripper indices: jaw_1 actuator + jaw_1 qpos slot for each side.
        # (jaw_2 is slaved via <equality> in the MJCF.)
        self._grip_act_ids = np.array([
            self._actuator_name_to_id[g] for g in self.GRIPPER_JOINTS
        ], dtype=np.int32)
        self._grip_qpos_idx = np.array([
            self._model.jnt_qposadr[self._joint_name_to_id[g]]
            for g in self.GRIPPER_JOINTS
        ], dtype=np.int32)
        self._grip_qvel_idx = np.array([
            self._model.jnt_dofadr[self._joint_name_to_id[g]]
            for g in self.GRIPPER_JOINTS
        ], dtype=np.int32)

        # Floating base joint id, qpos / qvel start.
        self._free_jid = next(
            (jid for jid in range(self._model.njnt)
             if self._model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE),
            None,
        )
        if self._free_jid is None:
            raise RuntimeError("MJCF has no free joint — robot must have a floating base.")
        self._base_qpos_adr = self._model.jnt_qposadr[self._free_jid]
        self._base_qvel_adr = self._model.jnt_dofadr[self._free_jid]

        self._keyframe_id = mujoco.mj_name2id(
            self._model, mujoco.mjtObj.mjOBJ_KEY, keyframe_name
        )
        if self._keyframe_id < 0:
            self._keyframe_id = None  # fall back to default qpos

        # Gripper command state (driven by set_gripper_targets).
        self._grip_target_pos = np.full(2, _GRIPPER_OPEN_M, dtype=np.float64)

        # Default pose to overlay after keyframe load (so the robot starts
        # in the policy's expected stance, not whatever the MJCF keyframe
        # picked).
        self._default_joint_pos_bfs = (
            np.asarray(default_joint_pos_bfs, dtype=np.float64).copy()
            if default_joint_pos_bfs is not None else None
        )

    @property
    def model(self) -> mujoco.MjModel:
        return self._model

    @property
    def data(self) -> mujoco.MjData:
        return self._data

    @property
    def dt_policy(self) -> float:
        return float(self._model.opt.timestep) * self._decimation

    def reset(self):
        """Reset to keyframe (so scene objects spawn in place), then overlay
        the robot's policy-default pose on top.

        Base z is computed from forward kinematics — the hardcoded 0.76 used
        to work for shallow crouch (knee=0.3) but breaks for any pose with
        more knee bend (e.g. deep crouch knee=0.669 needs ~0.60). We set the
        joint pose, run mj_forward, find the lowest foot vertex, and raise
        the base so feet just touch the floor.
        """
        if self._keyframe_id is not None:
            mujoco.mj_resetDataKeyframe(self._model, self._data, self._keyframe_id)
        else:
            mujoco.mj_resetData(self._model, self._data)

        a = self._base_qpos_adr
        self._data.qpos[a:a + 3] = self.SPAWN_BASE_POS
        self._data.qpos[a + 3:a + 7] = self.SPAWN_BASE_QUAT
        v = self._base_qvel_adr
        self._data.qvel[v:v + 6] = 0.0

        if self._default_joint_pos_bfs is not None:
            self._data.qpos[self._bfs_to_qpos] = self._default_joint_pos_bfs
            self._data.qvel[self._bfs_to_qvel] = 0.0

        self._data.qpos[self._grip_qpos_idx] = _GRIPPER_OPEN_M
        self._data.qvel[self._grip_qvel_idx] = 0.0

        # Snap the base z so the lowest robot geom (foot) sits at z=0.
        # Without this, deeper crouch poses spawn with the robot above the
        # floor and free-fall into an OOD state the policy hasn't seen.
        # We have to EXCLUDE the floor geom from the min — it sits at z=0
        # and would always dominate when feet are above it.
        mujoco.mj_forward(self._model, self._data)
        floor_gid = mujoco.mj_name2id(
            self._model, mujoco.mjtObj.mjOBJ_GEOM, "floor"
        )
        robot_geom_z = np.delete(self._data.geom_xpos[:, 2], floor_gid) \
            if floor_gid >= 0 else self._data.geom_xpos[:, 2]
        min_z = float(robot_geom_z.min())
        self._data.qpos[a + 2] -= min_z
        mujoco.mj_forward(self._model, self._data)

        self._grip_target_pos[:] = _GRIPPER_OPEN_M

    def get_state(self) -> SimState:
        """Read current robot state in BFS order, with base in pelvis frame."""
        d = self._data
        joint_pos_bfs = d.qpos[self._bfs_to_qpos].astype(np.float32, copy=True)
        joint_vel_bfs = d.qvel[self._bfs_to_qvel].astype(np.float32, copy=True)

        base_qpos = d.qpos[self._base_qpos_adr:self._base_qpos_adr + 7]
        base_qvel = d.qvel[self._base_qvel_adr:self._base_qvel_adr + 6]
        base_pos_w = base_qpos[0:3].astype(np.float32, copy=True)
        base_quat_w = base_qpos[3:7].astype(np.float32, copy=True)  # wxyz
        base_lin_vel_w = base_qvel[0:3].astype(np.float32, copy=True)
        base_ang_vel_w = base_qvel[3:6]

        # Convert world-frame angular velocity to base frame: q^-1 * w_world * q
        # Easier numerically: use mj_objectVelocity in local frame.
        vel_buf = np.zeros(6, dtype=np.float64)
        # Body 1 is the pelvis (index 1, since 0 is "world").
        pelvis_bid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        mujoco.mj_objectVelocity(
            self._model, d, mujoco.mjtObj.mjOBJ_BODY, pelvis_bid, vel_buf, 1,
        )
        # mjObjectVelocity returns [angular(3), linear(3)] in local frame.
        base_ang_vel_b = vel_buf[0:3].astype(np.float32, copy=True)

        grip_l_pos = float(d.qpos[self._grip_qpos_idx[0]])
        grip_r_pos = float(d.qpos[self._grip_qpos_idx[1]])

        return SimState(
            joint_pos_bfs=joint_pos_bfs,
            joint_vel_bfs=joint_vel_bfs,
            base_pos_w=base_pos_w,
            base_quat_w=base_quat_w,
            base_lin_vel_w=base_lin_vel_w,
            base_ang_vel_b=base_ang_vel_b,
            grip_left_pos=grip_l_pos,
            grip_right_pos=grip_r_pos,
        )

    def set_body_targets(self, joint_targets_bfs: np.ndarray):
        """Send joint position targets to the body actuators (BFS order)."""
        targets = np.asarray(joint_targets_bfs, dtype=np.float64)
        if targets.shape != (self.BODY_JOINT_COUNT,):
            raise ValueError(f"expected shape ({self.BODY_JOINT_COUNT},), got {targets.shape}")
        self._data.ctrl[self._bfs_to_act] = targets

    def set_gripper_targets(self, grip_left: float, grip_right: float):
        """Set gripper position targets (scalar 0..1, 1 = closed).

        Maps grip in [0, 1] to slider position in [open, closed] meters,
        applied to jaw_1 (jaw_2 is slaved via MJCF equality constraint).
        Actual force is computed in `step()` via software PD, since the
        MJCF actuator type is <motor> (force).
        """
        gl = max(0.0, min(1.0, float(grip_left)))
        gr = max(0.0, min(1.0, float(grip_right)))
        self._grip_target_pos[0] = _GRIPPER_OPEN_M - gl * (_GRIPPER_OPEN_M - _GRIPPER_CLOSED_M)
        self._grip_target_pos[1] = _GRIPPER_OPEN_M - gr * (_GRIPPER_OPEN_M - _GRIPPER_CLOSED_M)

    def step(self):
        """Advance physics by `decimation` MuJoCo steps.

        The body actuators are <position> with kp/kv set in the MJCF.
        Software PD for the grippers is applied each substep so it tracks
        cleanly even at the higher physics rate.
        """
        for _ in range(self._decimation):
            # Compute gripper force = kp * (target - pos) - kd * vel.
            cur_pos = self._data.qpos[self._grip_qpos_idx]
            cur_vel = self._data.qvel[self._grip_qvel_idx]
            force = _GRIPPER_KP * (self._grip_target_pos - cur_pos) - _GRIPPER_KD * cur_vel
            # Clamp to actuator effort limit (matches MJCF ctrlrange="-120 120").
            self._data.ctrl[self._grip_act_ids] = np.clip(force, -120.0, 120.0)
            mujoco.mj_step(self._model, self._data)
