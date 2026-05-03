"""Custom reward kernels for the whole-body reach task.

IsaacLab ships `position_command_error_tanh` but no orientation analog. For
whole-body reach we want a bounded, always-positive orientation signal with
gradient everywhere — the pure `-L2 * quat_error_magnitude` reward in the
initial scaffold saturates the critic when targets are far and fights
position gains when close. Multi-level tanh (coarse + fine) avoids both.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_error_magnitude, quat_mul

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def orientation_command_error_tanh(
    env: ManagerBasedRLEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Reward orientation tracking with a tanh kernel.

    Mirrors IsaacLab's `position_command_error_tanh`. The reward is
    ``1 - tanh(orientation_error / std)`` where orientation_error is the
    shortest-path rotation angle (radians) between the commanded and current
    body orientations.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    des_quat_b = command[:, 3:7]
    des_quat_w = quat_mul(asset.data.root_quat_w, des_quat_b)
    curr_quat_w = asset.data.body_quat_w[:, asset_cfg.body_ids[0]]  # type: ignore
    err = quat_error_magnitude(curr_quat_w, des_quat_w)
    return 1 - torch.tanh(err / std)


def base_yaw_rate_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize pelvis yaw rate (world-frame rotation about the vertical).

    IsaacLab ships `ang_vel_xy_l2` (roll/pitch rate) but no yaw analog. For a
    stationary reach task all base rotation is unwanted, and joint-deviation
    on hip/waist yaw only anchors segments *relative to each other* — the
    whole body can still pivot on its feet with zero deviation cost. This
    term closes that loophole.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_ang_vel_b[:, 2])


def feet_in_air_count(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize feet leaving the ground (per-step count of feet not in contact).

    IsaacLab's `feet_slide` only penalizes velocity *while in contact*, so a
    foot that lifts, swings, and lands costs zero. For a stationary reach
    task we want both feet planted; this term closes the loophole by
    returning the number of feet (0–N) currently off the ground each step.
    Use a negative weight.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    in_contact = forces.norm(dim=-1).max(dim=1)[0] > 1.0  # (envs, num_feet)
    return (~in_contact).float().sum(dim=1)
