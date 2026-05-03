"""Reward kernels for the grasp env.

Multi-phase reward structure:
  approach    — palm-to-object distance, active everywhere (drives reach)
  align       — palm normal vs cylinder axis, active when within 8 cm (gates
                grip orientation before contact)
  close       — grip command -> 1, active only when within 5 cm (gates closing
                so the policy doesn't fist-pump in mid-air)
  lift        — object Z above its spawn Z, active only when grip is closed
                (gates lifting so it counts only after a real grasp attempt)
  hold        — low object velocity once lifted (rewards a stable hold)

Each kernel is bounded in [0, 1] (or [-1, 0] for penalties) and gated by a
proximity Gaussian on the previous phase's prerequisite. This keeps gradients
present at all times but pulls the policy through the phases in order rather
than letting it short-circuit straight to "lift" by ballistically launching
the object.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _palm_to_object_dist(env, object_cfg, robot_cfg) -> torch.Tensor:
    """Helper: scalar palm-object distance per env (world frame, but the
    distance is frame-invariant)."""
    obj: RigidObject = env.scene[object_cfg.name]
    robot: Articulation = env.scene[robot_cfg.name]
    body_id = robot_cfg.body_ids[0]  # type: ignore
    palm_pos_w = robot.data.body_pos_w[:, body_id]
    return torch.norm(obj.data.root_pos_w - palm_pos_w, dim=-1)


def approach_palm_to_object(
    env: ManagerBasedRLEnv,
    std: float,
    object_cfg: SceneEntityCfg,
    robot_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Tanh kernel on palm-object distance. Active everywhere."""
    dist = _palm_to_object_dist(env, object_cfg, robot_cfg)
    return 1.0 - torch.tanh(dist / std)


def grip_close_when_near(
    env: ManagerBasedRLEnv,
    proximity_std: float,
    object_cfg: SceneEntityCfg,
    robot_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Reward grip command -> 1, gated by palm-object proximity.

    Grip is the last action dim (right-hand grip scalar in [0,1]). The reward
    is `grip * exp(-(dist/std)^2)` — only pays out when the palm is near AND
    the grip is closing. Stops the policy from learning to pre-close mid-air.
    """
    dist = _palm_to_object_dist(env, object_cfg, robot_cfg)
    proximity = torch.exp(-(dist / proximity_std) ** 2)
    grip = env.action_manager.action[:, -1].clamp(0.0, 1.0)
    return grip * proximity


def lift_when_grasped(
    env: ManagerBasedRLEnv,
    proximity_std: float,
    grip_threshold: float,
    object_cfg: SceneEntityCfg,
    robot_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Reward object Z lift, gated by (grip closed AND palm near).

    Lift is `max(0, object_z - spawn_z)` clamped to 0.3 m so a single huge
    upward burst can't overwhelm the rest of the reward. Gating with a
    smooth proximity * smooth grip indicator keeps gradients but prevents
    the "ballistic launch" failure mode (closing in mid-air, then bumping
    object up).
    """
    obj: RigidObject = env.scene[object_cfg.name]
    # spawn z is recorded by the reset event; default to the object's current
    # z on the very first step so this term doesn't NaN before reset.
    spawn_z = env.extras.get("object_spawn_z")
    if spawn_z is None:
        spawn_z = obj.data.root_pos_w[:, 2]
    lift = (obj.data.root_pos_w[:, 2] - spawn_z).clamp(min=0.0, max=0.3)

    dist = _palm_to_object_dist(env, object_cfg, robot_cfg)
    proximity = torch.exp(-(dist / proximity_std) ** 2)
    grip = env.action_manager.action[:, -1].clamp(0.0, 1.0)
    grip_indicator = torch.sigmoid(8.0 * (grip - grip_threshold))
    return lift * proximity * grip_indicator


def hold_when_lifted(
    env: ManagerBasedRLEnv,
    lift_threshold: float,
    grip_threshold: float,
    proximity_std: float,
    object_cfg: SceneEntityCfg,
    robot_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Reward low object velocity once lifted above threshold + actively held.

    Gating mirrors `lift_when_grasped`: `proximity * grip_indicator * lift_ind
    * stillness`. v0 of this term gated only on lift height — combined with
    gravity-disabled cylinder, that let the policy bump the object upward and
    collect free reward forever. With gravity now on, that exploit is mostly
    closed by physics, but adding the same proximity/grip gating as `lift`
    removes any lingering incentive to count "lifted by my body, not my hand"
    as a hold.
    """
    obj: RigidObject = env.scene[object_cfg.name]
    robot: Articulation = env.scene[robot_cfg.name]
    body_id = robot_cfg.body_ids[0]  # type: ignore

    spawn_z = env.extras.get("object_spawn_z")
    if spawn_z is None:
        spawn_z = obj.data.root_pos_w[:, 2]
    lifted = (obj.data.root_pos_w[:, 2] - spawn_z) > lift_threshold

    palm_pos_w = robot.data.body_pos_w[:, body_id]
    dist = torch.norm(obj.data.root_pos_w - palm_pos_w, dim=-1)
    proximity = torch.exp(-(dist / proximity_std) ** 2)
    grip = env.action_manager.action[:, -1].clamp(0.0, 1.0)
    grip_indicator = torch.sigmoid(8.0 * (grip - grip_threshold))

    speed = obj.data.root_lin_vel_w.norm(dim=-1)
    stillness = 1.0 / (1.0 + speed)
    return stillness * lifted.float() * proximity * grip_indicator
