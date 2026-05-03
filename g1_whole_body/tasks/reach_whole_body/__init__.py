"""Whole-body reaching env for the G1 — gym registration."""

import gymnasium as gym

from . import agents
from .reach_env_cfg import G1WholeBodyReachEnvCfg

gym.register(
    id="Isaac-Reach-G1-WholeBody-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": G1WholeBodyReachEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}:G1WholeBodyReachPPORunnerCfg",
    },
)
