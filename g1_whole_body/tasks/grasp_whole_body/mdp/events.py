"""Event terms for the grasp env.

`reset_object_in_workspace` randomizes the cylinder's pose (position +
upright orientation) at each episode reset within the right-hand inner
workspace. The position is sampled in the pelvis frame and converted to
world coords via the robot's current root pose, so workspace bounds stay
sensible regardless of where the pelvis happens to be after the reset_base
event.

We also stash the spawn Z (world frame) into `env.extras["object_spawn_z"]`
so the lift / hold reward terms have a per-env reference height.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def reset_object_in_workspace(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    object_cfg: SceneEntityCfg,
    robot_cfg: SceneEntityCfg,
    pos_x_range: tuple[float, float],
    pos_y_range: tuple[float, float],
    pos_z_range: tuple[float, float],
):
    """Place the object at a random pose in the robot's right-hand workspace.

    Position is sampled in the pelvis frame, then transformed to world coords
    using the robot's current root pose (so the cylinder lands in front of /
    to the right of the pelvis no matter how the base reset shoved it).
    Orientation is held upright (cylinder axis = world +z) for the MVP — we
    can add roll/pitch randomization later once pickup works.
    """
    obj: RigidObject = env.scene[object_cfg.name]
    robot: Articulation = env.scene[robot_cfg.name]

    n = len(env_ids)
    device = env.device

    rx = torch.empty(n, device=device).uniform_(*pos_x_range)
    ry = torch.empty(n, device=device).uniform_(*pos_y_range)
    rz = torch.empty(n, device=device).uniform_(*pos_z_range)
    pelvis_offset = torch.stack([rx, ry, rz], dim=-1)

    root_pos_w = robot.data.root_pos_w[env_ids]
    root_quat_w = robot.data.root_quat_w[env_ids]
    object_pos_w = root_pos_w + quat_apply(root_quat_w, pelvis_offset)

    upright_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device).repeat(n, 1)

    pose = torch.cat([object_pos_w, upright_quat], dim=-1)
    obj.write_root_pose_to_sim(pose, env_ids=env_ids)
    obj.write_root_velocity_to_sim(
        torch.zeros(n, 6, device=device), env_ids=env_ids
    )

    # Stash spawn Z for the lift / hold rewards. Allocate the buffer lazily
    # since extras is a vanilla dict.
    spawn_z = env.extras.get("object_spawn_z")
    if spawn_z is None or spawn_z.shape[0] != env.num_envs:
        spawn_z = torch.zeros(env.num_envs, device=device)
        env.extras["object_spawn_z"] = spawn_z
    spawn_z[env_ids] = object_pos_w[:, 2]
