"""Build the 410-D balance observation from real-robot state.

Per-frame layout (82-D), in the order IsaacLab's ObservationManager emits
them for the `policy` group of `G1BalanceEnvCfg`:

    [ 0:  3)   base_ang_vel              scale 0.2
    [ 3:  6)   projected_gravity         no scale
    [ 6:  9)   velocity_commands         no scale  (vx, vy, ω)
    [ 9: 24)   leg_waist_joint_pos_rel   no scale
    [24: 39)   leg_waist_joint_vel_rel   scale 0.05
    [39: 53)   arm_joint_pos_rel         no scale
    [53: 67)   arm_joint_vel_rel         scale 0.05
    [67: 82)   last_action               no scale  (15-D)

The FULL observation passed to the policy is history-stacked with
`history_length=5`. IsaacLab's default ordering is OLDEST → NEWEST along
the time axis, all concatenated to a flat (410,) vector. We mirror that
here. (If a future export ever flips this, the metadata.yaml carries a
`history_order` field — see export_balance_policy.py.)

The obs builder maintains the history buffer internally. Caller does
`obs_builder.append_and_build(...)` each control step.

Caveats:
  * `projected_gravity` is computed from the IMU quaternion, same as
    IsaacLab's mdp.projected_gravity. On the real robot this is the
    gravity vector in pelvis frame from the IMU's quaternion estimate.
  * `velocity_commands` is just the operator's commanded (vx, vy, ω) —
    in WIELD this comes from QuestController.root_vel_cmd. Pass zero
    when there's no command source.
  * `last_action` is the previous 15-D lower-body action commanded (NOT
    the joint targets — the raw policy output). The caller passes it.
"""

from __future__ import annotations

from collections import deque

import numpy as np


# Per-frame slot dimensions and scales (must match training).
PER_FRAME = 82
HISTORY = 5
TOTAL = PER_FRAME * HISTORY  # 410

# (start, end) slices into the per-frame 82-D buffer, one per ObsTerm in
# the IsaacLab policy group. Order must match the class-definition order
# in G1-Balance-RL/balance_env_cfg.py:PolicyCfg.
_TERM_SLICES = (
    (0, 3),    # base_ang_vel
    (3, 6),    # projected_gravity
    (6, 9),    # velocity_commands
    (9, 24),   # leg_waist_joint_pos_rel
    (24, 39),  # leg_waist_joint_vel_rel
    (39, 53),  # arm_joint_pos_rel
    (53, 67),  # arm_joint_vel_rel
    (67, 82),  # last_action
)


def _projected_gravity_b(base_quat_w_wxyz: np.ndarray) -> np.ndarray:
    """World gravity vector rotated into the base (pelvis) frame.

    World gravity = (0, 0, -1). Apply the inverse base orientation to
    bring it into the base frame.
    """
    w, x, y, z = base_quat_w_wxyz
    # R_inv == R^T == apply conjugate quat. With g_w = (0, 0, -1) we can
    # short-circuit the full sandwich:
    #   g_b = R(qc) @ g_w  with qc = (w, -x, -y, -z)
    # Third column of R(qc) is (2(-x*z + w*-y), 2(-y*z - w*-x), 1 - 2(x^2 + y^2))
    # but multiplied by -1 since g_w_z = -1:
    return np.array([
        -2.0 * (x * z - w * y),
        -2.0 * (y * z + w * x),
        -(1.0 - 2.0 * (x * x + y * y)),
    ], dtype=np.float32)


class BalanceObsBuilder:
    """Builds the 410-D lower-body policy observation with history buffering.

    Construct once; call `build()` every control step with the current
    real-robot state. The first `HISTORY - 1` calls pad the history with
    the first frame (cold start).
    """

    def __init__(
        self,
        leg_waist_joint_order_bfs: list[str],
        arm_joint_order_bfs: list[str],
        default_leg_waist_pos_bfs: np.ndarray,
        default_arm_pos_bfs: np.ndarray,
        leg_waist_indices_in_full: np.ndarray,
        arm_indices_in_full: np.ndarray,
    ):
        """
        Args:
            leg_waist_joint_order_bfs: 15 joint names (just for sanity).
            arm_joint_order_bfs: 14 joint names.
            default_leg_waist_pos_bfs: (15,) default positions, matches policy
                                       metadata.default_joint_pos_bfs.
            default_arm_pos_bfs: (14,) default arm positions (for joint_pos_rel).
            leg_waist_indices_in_full: (15,) indices into the FULL 29-DoF
                                       BFS joint vector used by robot_bridge.
            arm_indices_in_full: (14,) indices into the same FULL 29-DoF vector.
        """
        assert len(leg_waist_joint_order_bfs) == 15
        assert len(arm_joint_order_bfs) == 14
        assert default_leg_waist_pos_bfs.shape == (15,)
        assert default_arm_pos_bfs.shape == (14,)
        assert leg_waist_indices_in_full.shape == (15,)
        assert arm_indices_in_full.shape == (14,)

        self.leg_waist_joint_order = leg_waist_joint_order_bfs
        self.arm_joint_order = arm_joint_order_bfs
        self.default_leg_waist_pos = default_leg_waist_pos_bfs.astype(np.float32).copy()
        self.default_arm_pos = default_arm_pos_bfs.astype(np.float32).copy()
        self._lw_idx = leg_waist_indices_in_full.astype(np.int32).copy()
        self._arm_idx = arm_indices_in_full.astype(np.int32).copy()

        # History buffer: deque of per-frame (82,) np.ndarrays, oldest first.
        self._history: deque[np.ndarray] = deque(maxlen=HISTORY)

        # Track previous lower-body action for the last_action slot. Starts
        # at zeros (matches training, where reset() zeroes the action buffer).
        self._last_action = np.zeros(15, dtype=np.float32)

    def reset(self):
        """Drop the history buffer; next build() will cold-start."""
        self._history.clear()
        self._last_action[:] = 0.0

    def update_last_action(self, action: np.ndarray):
        """Caller invokes this once per step AFTER the policy outputs an
        action, so the next build() sees it in the last_action slot."""
        a = np.asarray(action, dtype=np.float32)
        assert a.shape == (15,), f"expected (15,) action, got {a.shape}"
        self._last_action[:] = a

    def build(
        self,
        joint_pos_bfs_full: np.ndarray,    # (29,) — full body state from bridge
        joint_vel_bfs_full: np.ndarray,    # (29,)
        base_quat_w: np.ndarray,           # (4,) wxyz from IMU
        base_ang_vel_b: np.ndarray,        # (3,) IMU gyro
        velocity_command: np.ndarray,      # (3,) vx, vy, ω
    ) -> np.ndarray:
        """Build the next per-frame slot, push to history, return the
        (410,) full history-stacked obs ready for `runner.act()`."""

        # ---- Per-frame slots ----
        base_ang_vel = base_ang_vel_b.astype(np.float32) * 0.2

        proj_grav = _projected_gravity_b(base_quat_w.astype(np.float32))

        vel_cmd = velocity_command.astype(np.float32)

        lw_pos = joint_pos_bfs_full[self._lw_idx].astype(np.float32)
        lw_pos_rel = lw_pos - self.default_leg_waist_pos
        lw_vel = joint_vel_bfs_full[self._lw_idx].astype(np.float32) * 0.05

        arm_pos = joint_pos_bfs_full[self._arm_idx].astype(np.float32)
        arm_pos_rel = arm_pos - self.default_arm_pos
        arm_vel = joint_vel_bfs_full[self._arm_idx].astype(np.float32) * 0.05

        per_frame = np.concatenate([
            base_ang_vel,     # 3
            proj_grav,        # 3
            vel_cmd,          # 3
            lw_pos_rel,       # 15
            lw_vel,           # 15
            arm_pos_rel,      # 14
            arm_vel,          # 14
            self._last_action,  # 15
        ]).astype(np.float32)
        assert per_frame.shape == (PER_FRAME,), \
            f"per-frame obs is {per_frame.shape}, expected ({PER_FRAME},)"

        # ---- Push + history-stack ----
        # Cold-start: replicate the first frame to fill the buffer so the
        # policy never sees an undefined history.
        if len(self._history) == 0:
            for _ in range(HISTORY):
                self._history.append(per_frame.copy())
        else:
            self._history.append(per_frame)

        # IsaacLab ObservationManager layout: each ObsTerm maintains its own
        # CircularBuffer of length HISTORY. When the group is concatenated
        # with flatten_history_dim=True, each term contributes a flat block
        # of [oldest_dim_0..d-1, next_oldest_dim_0..d-1, ..., newest]. Then
        # terms are concatenated in class-definition order.
        #
        # NOT a frame-by-frame concat. Same 410 numbers but completely
        # different positions — a frame-by-frame obs scrambles the inputs
        # the policy was trained against.
        frames = np.stack(list(self._history), axis=0)  # (HISTORY, 82)
        blocks = [frames[:, s:e].reshape(-1) for s, e in _TERM_SLICES]
        obs = np.concatenate(blocks, axis=0).astype(np.float32)
        assert obs.shape == (TOTAL,), f"obs is {obs.shape}, expected ({TOTAL},)"
        return obs
