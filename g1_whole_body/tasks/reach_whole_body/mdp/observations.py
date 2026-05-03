"""Custom observation terms for the whole-body reach env.

Express end-effector pose and velocity in the robot's base (pelvis) frame.
Commands are issued in the pelvis frame, so putting observations in the same
frame lets the policy compute error vectors directly instead of learning an
implicit world-to-base transform.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse, quat_mul, quat_conjugate

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def ee_pos_in_base_frame(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """End-effector position expressed in the robot's root (pelvis) frame."""
    asset: Articulation = env.scene[asset_cfg.name]
    body_id = asset_cfg.body_ids[0]  # type: ignore
    ee_pos_w = asset.data.body_pos_w[:, body_id]
    root_pos_w = asset.data.root_pos_w
    root_quat_w = asset.data.root_quat_w
    return quat_apply_inverse(root_quat_w, ee_pos_w - root_pos_w)


def ee_quat_in_base_frame(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """End-effector orientation (quaternion) in the robot's root frame."""
    asset: Articulation = env.scene[asset_cfg.name]
    body_id = asset_cfg.body_ids[0]  # type: ignore
    ee_quat_w = asset.data.body_quat_w[:, body_id]
    root_quat_w = asset.data.root_quat_w
    return quat_mul(quat_conjugate(root_quat_w), ee_quat_w)


def ee_lin_vel_in_base_frame(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """End-effector linear velocity in the robot's root frame.

    Includes both translational and rotational contributions from the root's
    motion — the quantity the policy observes is "how fast is my hand moving
    relative to my pelvis".
    """
    asset: Articulation = env.scene[asset_cfg.name]
    body_id = asset_cfg.body_ids[0]  # type: ignore
    ee_vel_w = asset.data.body_lin_vel_w[:, body_id]
    root_vel_w = asset.data.root_lin_vel_w
    return quat_apply_inverse(asset.data.root_quat_w, ee_vel_w - root_vel_w)
