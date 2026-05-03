"""Agent configs for the pickup task.

The pickup env never gets trained — the policy is the frozen reach policy
loaded from the Phase 1 checkpoint. The runner config is identical to the
reach env's so the network shapes match the reach checkpoint at load time.
"""

from g1_whole_body.tasks.reach_whole_body.agents import G1WholeBodyReachPPORunnerCfg

# Alias the reach config under a pickup-specific name so gym.register's
# rsl_rl_cfg_entry_point can find it.
G1WholeBodyPickupPPORunnerCfg = G1WholeBodyReachPPORunnerCfg

__all__ = ["G1WholeBodyPickupPPORunnerCfg"]
