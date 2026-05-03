"""Observation terms for the grasp env.

Reuses pelvis-frame EE observations from the reach env. Adds object pose /
velocity in the pelvis frame and a palm-to-object delta vector that lets the
policy compute approach error directly without needing to do the world->base
transform itself.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse, quat_mul, quat_conjugate

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def object_pos_in_base_frame(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg,
    robot_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Object position expressed in the robot's pelvis frame."""
    obj: RigidObject = env.scene[object_cfg.name]
    robot: Articulation = env.scene[robot_cfg.name]
    return quat_apply_inverse(
        robot.data.root_quat_w, obj.data.root_pos_w - robot.data.root_pos_w
    )


def object_quat_in_base_frame(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg,
    robot_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Object orientation in the robot's pelvis frame."""
    obj: RigidObject = env.scene[object_cfg.name]
    robot: Articulation = env.scene[robot_cfg.name]
    return quat_mul(quat_conjugate(robot.data.root_quat_w), obj.data.root_quat_w)


def object_lin_vel_in_base_frame(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg,
    robot_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Object linear velocity in the robot's pelvis frame.

    Like the EE velocity term, this is "how fast is the object moving relative
    to my pelvis" — what the policy actually needs for reactive control.
    """
    obj: RigidObject = env.scene[object_cfg.name]
    robot: Articulation = env.scene[robot_cfg.name]
    rel_vel_w = obj.data.root_lin_vel_w - robot.data.root_lin_vel_w
    return quat_apply_inverse(robot.data.root_quat_w, rel_vel_w)


def palm_to_object_in_base_frame(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg,
    robot_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Vector from palm to object centroid in the pelvis frame."""
    obj: RigidObject = env.scene[object_cfg.name]
    robot: Articulation = env.scene[robot_cfg.name]
    body_id = robot_cfg.body_ids[0]  # type: ignore
    palm_pos_w = robot.data.body_pos_w[:, body_id]
    return quat_apply_inverse(
        robot.data.root_quat_w, obj.data.root_pos_w - palm_pos_w
    )
