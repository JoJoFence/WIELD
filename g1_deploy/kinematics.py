"""Forward kinematics for the G1 — wraps MuJoCo's `mj_kinematics`.

We use MuJoCo purely as an FK engine (no physics step). One `MjModel` is
loaded from the project's MJCF, and a dedicated `MjData` instance is reused
for every FK query.

Pelvis frame trick: by clamping the floating base qpos to identity
((0, 0, 0) translation, identity quat) and the floating base qvel to zero
before each `mj_kinematics` / `mj_forward` call, the world-frame body
quantities returned by MuJoCo equal the pelvis-frame quantities we need
for the reach env's observations.

Joint-order assumption: the input `joint_pos_bfs` is in the policy's BFS
order (see scripts/export_reach_policy.py). We hold a permutation that
maps BFS index -> MJCF qpos slot, computed once at construction.
"""

from __future__ import annotations

import os

import mujoco
import numpy as np


# Float buffer length for `mj_objectVelocity` output: 6 = [angular(3), linear(3)].
_OBJ_VEL_DIM = 6


class G1Kinematics:
    """Pelvis-frame FK for the G1 (palm poses + palm velocities).

    Construction:
        kin = G1Kinematics(mjcf_path, joint_order_bfs=runner.joint_order_bfs)

    Per-step:
        kin.set_joints(joint_pos_bfs, joint_vel_bfs=None)
        left_pos, left_quat, left_vel = kin.body_pose_b("left_gripper_mount")
        right_pos, right_quat, right_vel = kin.body_pose_b("right_gripper_mount")

    All outputs are numpy float32. Quaternions are (w, x, y, z).
    """

    def __init__(self, mjcf_path: str, joint_order_bfs: list[str]):
        self._model = mujoco.MjModel.from_xml_path(mjcf_path)
        self._data = mujoco.MjData(self._model)

        # Build BFS-index -> MJCF qpos / qvel slot map.
        # MJCF joint i has qpos slot model.jnt_qposadr[i] (size 1 for hinge/slide,
        # 7 for free, etc.) and qvel slot model.jnt_dofadr[i] (size 1 for
        # hinge/slide, 6 for free).
        joint_name_to_id = {}
        for jid in range(self._model.njnt):
            name = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            if name:
                joint_name_to_id[name] = jid

        self._bfs_to_qpos = np.empty(len(joint_order_bfs), dtype=np.int32)
        self._bfs_to_qvel = np.empty(len(joint_order_bfs), dtype=np.int32)
        for i, name in enumerate(joint_order_bfs):
            if name not in joint_name_to_id:
                raise KeyError(
                    f"BFS joint '{name}' not in MJCF. Available: "
                    f"{sorted(joint_name_to_id)}"
                )
            jid = joint_name_to_id[name]
            self._bfs_to_qpos[i] = self._model.jnt_qposadr[jid]
            self._bfs_to_qvel[i] = self._model.jnt_dofadr[jid]

        # Find the floating-base joint (assumed there's exactly one). Its
        # qpos starts at 0 with 7 entries; qvel starts at 0 with 6 entries.
        self._free_jid = None
        for jid in range(self._model.njnt):
            if self._model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                self._free_jid = jid
                break

        # Body name -> id cache (avoids repeated mj_name2id lookups).
        self._body_ids: dict[str, int] = {}

    @property
    def model(self) -> mujoco.MjModel:
        return self._model

    @property
    def data(self) -> mujoco.MjData:
        return self._data

    def _body_id(self, name: str) -> int:
        if name not in self._body_ids:
            bid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid < 0:
                raise KeyError(f"body '{name}' not found in MJCF")
            self._body_ids[name] = bid
        return self._body_ids[name]

    def set_joints(
        self,
        joint_pos_bfs: np.ndarray,
        joint_vel_bfs: np.ndarray | None = None,
    ):
        """Write joint state to MjData and run kinematics in pelvis frame.

        The floating base is clamped to identity so that body world
        quantities equal pelvis-frame quantities.
        """
        # Clamp floating base.
        if self._free_jid is not None:
            qadr = self._model.jnt_qposadr[self._free_jid]
            self._data.qpos[qadr:qadr + 3] = 0.0
            self._data.qpos[qadr + 3] = 1.0  # w
            self._data.qpos[qadr + 4:qadr + 7] = 0.0
            vadr = self._model.jnt_dofadr[self._free_jid]
            self._data.qvel[vadr:vadr + 6] = 0.0

        # Write controlled joint pos / vel into their MJCF slots.
        self._data.qpos[self._bfs_to_qpos] = np.asarray(joint_pos_bfs, dtype=np.float64)
        if joint_vel_bfs is not None:
            self._data.qvel[self._bfs_to_qvel] = np.asarray(joint_vel_bfs, dtype=np.float64)
        else:
            self._data.qvel[self._bfs_to_qvel] = 0.0

        # mj_forward computes positions, velocities, and accelerations.
        # mj_kinematics alone gives us positions; for cvel we need
        # mj_comPos + mj_comVel after kinematics. mj_forward is simplest.
        mujoco.mj_forward(self._model, self._data)

    def body_pose_b(self, body_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (pos, quat_wxyz, lin_vel) for a body in pelvis frame.

        Requires `set_joints()` to have been called first.
        """
        bid = self._body_id(body_name)
        pos = self._data.xpos[bid].astype(np.float32, copy=True)
        quat = self._data.xquat[bid].astype(np.float32, copy=True)  # already wxyz

        # Linear velocity at the body frame origin in WORLD coordinates.
        # Since pelvis is clamped to identity, world == pelvis frame.
        vel_buf = np.zeros(_OBJ_VEL_DIM, dtype=np.float64)
        mujoco.mj_objectVelocity(
            self._model, self._data,
            mujoco.mjtObj.mjOBJ_BODY, bid,
            vel_buf, 0,  # flg_local=0 -> world frame (== pelvis frame here)
        )
        # mjObjectVelocity returns [angular(3), linear(3)] in world frame.
        lin_vel = vel_buf[3:6].astype(np.float32, copy=False).copy()
        return pos, quat, lin_vel


def find_default_mjcf() -> str:
    """Return absolute path to the in-repo G1 MJCF."""
    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(here, ".."))
    return os.path.join(repo_root, "assets", "g1_custom", "mujoco",
                        "g1_sim2sim_29dof_gripper.xml")
