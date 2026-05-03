"""Whole-body grasp env for the G1 — gym registration."""

import gymnasium as gym

from . import agents
from .grasp_env_cfg import G1WholeBodyGraspEnvCfg

gym.register(
    id="Isaac-Grasp-G1-WholeBody-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": G1WholeBodyGraspEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}:G1WholeBodyGraspPPORunnerCfg",
    },
)
