"""Whole-body pickup env for the G1 — gym registration.

This is the ENV substrate for the hierarchical-pickup architecture (option C
from the redesign discussion):

  - Frozen reach policy = low-level "motor cortex" that tracks commanded
    pelvis-frame palm poses.
  - A scripted high-level controller in `scripts/pickup_play.py` reads the
    cylinder's pose, computes a sequence of pre-grasp / grasp / lift target
    poses, and writes them into this env's command buffer each step. The
    same controller drives the right-hand grip directly (bypassing the action
    manager) by writing hand joint targets to the articulation.
  - This separation matches the OmniH2O / HOVER / HumanPlus architecture
    that the eventual VLA-driven policy needs to slot into.

The env itself is identical to the reach env (130-D obs, 29-D body action)
PLUS a static cuboid table, a rigid cylinder, and a reset event that places
the cylinder on the table at a randomized right-hand-workspace pose.
"""

import gymnasium as gym

from . import agents
from .pickup_env_cfg import G1WholeBodyPickupEnvCfg

gym.register(
    id="Isaac-Pickup-G1-WholeBody-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": G1WholeBodyPickupEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}:G1WholeBodyPickupPPORunnerCfg",
    },
)
