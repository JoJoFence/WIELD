"""RSL-RL PPO config for the G1 whole-body reach task.

Starting heuristics, not frozen. Rationale for the non-default knobs:

- `num_steps_per_env=32`: midway between G1 loco (24) and the upper-body
  reach task (64). Whole-body has longer effective horizons (reach + balance)
  than pure loco, but a 10-s episode at 50 Hz = 500 steps already gives
  plenty of per-rollout coverage.
- `init_noise_std=0.8`: lower than loco's 1.0. With an unfixed base and
  stiff arm gains, loco-level noise destabilizes every env on iteration 0
  before any learning happens.
- `actor/critic=[512, 256, 128]`: matches G1 loco; 29D action + 130D obs
  sits squarely in the range this capacity handles.
- `empirical_normalization=True` + `clip_obs=100`: same as the upper-body
  reach task — EE-error terms have wildly different scales than joint
  proprioception, so per-dim z-scoring is basically required.
- `entropy_coef=0.008`: from G1 loco. Task is harder than pure tracking, so
  we want more exploration than the 0.005 used for the fixed-base upper body.
- `learning_rate=1e-3` with `schedule="adaptive"`: loco default. The KL
  controller scales it down automatically once training stabilizes.
"""

from isaaclab.utils.configclass import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class G1WholeBodyReachPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO runner config for Isaac-Reach-G1-WholeBody-v0."""

    num_steps_per_env = 32
    max_iterations = 10000
    save_interval = 200
    experiment_name = "g1_whole_body_reach"
    empirical_normalization = True

    clip_obs = 100.0
    clip_actions = 100.0

    logger = "tensorboard"

    obs_groups = {
        "actor": ["policy"],
        "critic": ["policy"],
    }

    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.8,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        actor_obs_normalization=True,
        critic_obs_normalization=True,
    )

    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.008,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
