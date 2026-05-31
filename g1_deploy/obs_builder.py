"""Build the 130-D reach observation from real-robot / sim state.

Obs layout (from training, kept in metadata.yaml):
    [  0: 29]  joint_pos_rel       = joint_pos - default_joint_pos  (BFS order)
    [ 29: 58]  joint_vel           (BFS order)
    [ 58: 61]  base_lin_vel        — set to ZEROS (user accepted; policy was
                                     trained with Unoise ±0.1 so it tolerates)
    [ 61: 64]  base_ang_vel        — from IMU (in base frame)
    [ 64: 67]  projected_gravity   — gravity_w rotated into base frame
    [ 67: 74]  left_target         (pos(3), quat_wxyz(4)) in pelvis frame
    [ 74: 81]  right_target
    [ 81: 84]  left_ee_pos         — pelvis-frame palm pose, from FK
    [ 84: 88]  left_ee_quat
    [ 88: 91]  left_ee_lin_vel     — pelvis-frame palm linear velocity
    [ 91: 94]  right_ee_pos
    [ 94: 98]  right_ee_quat
    [ 98:101]  right_ee_lin_vel
    [101:130]  last_action         (29-D, previous policy output, BFS order)

Caveats:
  - Palm velocity uses FK with the floating base clamped to identity. This
    captures only the joint-velocity contribution, not the body's own world
    motion. Trained policy tolerates this within Unoise; if it misbehaves
    on a real robot doing serious walking we'll need a real estimator.
"""

from __future__ import annotations

import numpy as np

from .kinematics import G1Kinematics


# Indices for the 130-D obs slots.
_OBS = {
    "joint_pos_rel": (0, 29),
    "joint_vel": (29, 58),
    "base_lin_vel": (58, 61),
    "base_ang_vel": (61, 64),
    "projected_gravity": (64, 67),
    "left_target": (67, 74),
    "right_target": (74, 81),
    "left_ee_pos": (81, 84),
    "left_ee_quat": (84, 88),
    "left_ee_lin_vel": (88, 91),
    "right_ee_pos": (91, 94),
    "right_ee_quat": (94, 98),
    "right_ee_lin_vel": (98, 101),
    "last_action": (101, 130),
}
OBS_DIM = 130


def quat_apply_inverse(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Apply the inverse of quaternion q to vector v. Numpy, single sample."""
    w, x, y, z = q_wxyz
    # Conjugate quat (since q is unit, conj == inverse).
    qc_w, qc_x, qc_y, qc_z = w, -x, -y, -z
    # Apply qc to v: v_out = qc * (0, v) * qc^-1
    # Using the standard sandwich product expansion:
    vx, vy, vz = v
    # q * (0, v):
    t_w = -qc_x * vx - qc_y * vy - qc_z * vz
    t_x = qc_w * vx + qc_y * vz - qc_z * vy
    t_y = qc_w * vy + qc_z * vx - qc_x * vz
    t_z = qc_w * vz + qc_x * vy - qc_y * vx
    # ... * qc^-1 (which is q itself):
    rx = t_w * x + t_x * w + t_y * z - t_z * y
    ry = t_w * y - t_x * z + t_y * w + t_z * x
    rz = t_w * z + t_x * y - t_y * x + t_z * w
    return np.array([rx, ry, rz], dtype=v.dtype)


class ReachObsBuilder:
    """Stateless-ish builder for the 130-D reach obs.

    Holds references to the kinematics helper and remembers the last action
    so callers don't have to thread it through. Pass the action you sent to
    the robot last step into `update_last_action()`.
    """

    LEFT_EE_BODY = "left_gripper_mount"
    RIGHT_EE_BODY = "right_gripper_mount"

    def __init__(
        self,
        kinematics: G1Kinematics,
        default_joint_pos_bfs: np.ndarray,
        action_dim: int = 29,
    ):
        self.kin = kinematics
        self.default_joint_pos = np.asarray(default_joint_pos_bfs, dtype=np.float32).copy()
        self._action_dim = int(action_dim)
        self._last_action = np.zeros(action_dim, dtype=np.float32)

    def reset(self):
        """Zero the last_action slot. Call on episode reset so the first
        obs of a new episode doesn't carry the crash-era action from the
        previous one."""
        self._last_action[:] = 0.0

    def update_last_action(self, action: np.ndarray):
        """Record the policy action emitted at step t (becomes obs[101:130] at t+1)."""
        self._last_action[:] = np.asarray(action, dtype=np.float32)

    def build(
        self,
        joint_pos_bfs: np.ndarray,
        joint_vel_bfs: np.ndarray,
        base_quat_w: np.ndarray,
        base_ang_vel_b: np.ndarray,
        left_target_pose_b: np.ndarray,
        right_target_pose_b: np.ndarray,
    ) -> np.ndarray:
        """Assemble the 130-D obs vector.

        Args (all numpy float32 unless noted):
            joint_pos_bfs: (29,) joint positions in BFS order, radians
            joint_vel_bfs: (29,) joint velocities in BFS order, rad/s
            base_quat_w:   (4,)  base orientation in world (wxyz)
            base_ang_vel_b:(3,)  base angular velocity in BASE frame, rad/s
            left_target_pose_b:  (7,) pos(3) + quat_wxyz(4) in pelvis frame
            right_target_pose_b: (7,)
        """
        out = np.empty(OBS_DIM, dtype=np.float32)

        joint_pos_bfs = np.asarray(joint_pos_bfs, dtype=np.float32)
        joint_vel_bfs = np.asarray(joint_vel_bfs, dtype=np.float32)

        # Proprioception
        s, e = _OBS["joint_pos_rel"]
        out[s:e] = joint_pos_bfs - self.default_joint_pos
        s, e = _OBS["joint_vel"]
        out[s:e] = joint_vel_bfs

        # Base velocity (zero per user) + IMU angular velocity + projected gravity
        s, e = _OBS["base_lin_vel"]
        out[s:e] = 0.0
        s, e = _OBS["base_ang_vel"]
        out[s:e] = np.asarray(base_ang_vel_b, dtype=np.float32)
        s, e = _OBS["projected_gravity"]
        # gravity in world frame is (0, 0, -1) (unit). Rotate into base frame.
        g_w = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        out[s:e] = quat_apply_inverse(np.asarray(base_quat_w, dtype=np.float32), g_w)

        # Targets
        s, e = _OBS["left_target"]
        out[s:e] = np.asarray(left_target_pose_b, dtype=np.float32)
        s, e = _OBS["right_target"]
        out[s:e] = np.asarray(right_target_pose_b, dtype=np.float32)

        # FK for current palm poses + velocities (pelvis frame)
        self.kin.set_joints(joint_pos_bfs, joint_vel_bfs)
        l_pos, l_quat, l_vel = self.kin.body_pose_b(self.LEFT_EE_BODY)
        r_pos, r_quat, r_vel = self.kin.body_pose_b(self.RIGHT_EE_BODY)

        s, e = _OBS["left_ee_pos"];     out[s:e] = l_pos
        s, e = _OBS["left_ee_quat"];    out[s:e] = l_quat
        s, e = _OBS["left_ee_lin_vel"]; out[s:e] = l_vel
        s, e = _OBS["right_ee_pos"];     out[s:e] = r_pos
        s, e = _OBS["right_ee_quat"];    out[s:e] = r_quat
        s, e = _OBS["right_ee_lin_vel"]; out[s:e] = r_vel

        # Last action
        s, e = _OBS["last_action"]
        out[s:e] = self._last_action

        return out
