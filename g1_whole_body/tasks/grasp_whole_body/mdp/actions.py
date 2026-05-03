"""Custom action term for grip control.

The G1's right hand has 7 DoFs (index_0/1, middle_0/1, thumb_0/1/2). For
Phase 2 we collapse them to a single grip scalar in [0, 1]:
   0 -> all hand joints at their lower (open) limit
   1 -> all hand joints at their upper (closed) limit

This keeps the policy action space at 30 dims (29 body + 1 grip) instead of
36, which is critical for warm-starting from the 29-D reach policy with one
new output. Real Inspire hands do support per-finger control; that's a
straightforward extension once unilateral grasp trains.
"""

from __future__ import annotations

from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation
from isaaclab.managers.action_manager import ActionTerm, ActionTermCfg
from isaaclab.utils.configclass import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class GripScalarAction(ActionTerm):
    """Maps a single scalar to all hand joints via lower/upper-limit interp."""

    cfg: GripScalarActionCfg
    _asset: Articulation

    def __init__(self, cfg: GripScalarActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._joint_ids, joint_names = self._asset.find_joints(cfg.joint_names)
        if len(self._joint_ids) == 0:
            raise ValueError(f"GripScalarAction: no joints matched {cfg.joint_names}")

        limits = self._asset.data.soft_joint_pos_limits[0, self._joint_ids].clone()
        self._lower = limits[:, 0]
        self._upper = limits[:, 1]
        self._raw = torch.zeros(self.num_envs, 1, device=self.device)
        self._processed = torch.zeros(self.num_envs, 1, device=self.device)
        self._joint_targets = torch.zeros(
            self.num_envs, len(self._joint_ids), device=self.device
        )

    @property
    def action_dim(self) -> int:
        return 1

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed

    def process_actions(self, actions: torch.Tensor):
        self._raw[:] = actions
        # Squash to [0, 1] via sigmoid so the policy can output unbounded
        # values without clipping artifacts. Center at 0 so the warm-started
        # zero-init weights start the hand half-closed; that's a neutral
        # baseline the grip-close reward will quickly push one way or another.
        grip = torch.sigmoid(actions[:, 0:1])
        self._processed[:] = grip
        # Linear interp between open (lower) and closed (upper) limits per joint.
        self._joint_targets[:] = self._lower + grip * (self._upper - self._lower)

    def apply_actions(self):
        self._asset.set_joint_position_target(
            self._joint_targets, joint_ids=self._joint_ids
        )

    def reset(self, env_ids):
        self._raw[env_ids] = 0.0
        self._processed[env_ids] = 0.5  # sigmoid(0) = 0.5
        self._joint_targets[env_ids] = self._lower + 0.5 * (self._upper - self._lower)


@configclass
class GripScalarActionCfg(ActionTermCfg):
    """Config for the grip-scalar action term."""

    class_type: type[ActionTerm] = GripScalarAction
    asset_name: str = "robot"
    joint_names: list[str] = MISSING  # type: ignore
