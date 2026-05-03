"""RSL-RL PPO config for the G1 whole-body grasp task.

Carbon copy of the reach config — same architecture, same hyperparameters.
The action space is one dim larger (30 vs 29: +1 grip scalar) and the obs
swaps target poses for object pose, but neither change is large enough to
warrant retuning network capacity or the PPO knobs. Only `experiment_name`
differs so logs land in their own directory.
"""

from isaaclab.utils.configclass import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class G1WholeBodyGraspPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO runner config for Isaac-Grasp-G1-WholeBody-v0."""

    num_steps_per_env = 32
    max_iterations = 10000
    save_interval = 200
    experiment_name = "g1_whole_body_grasp"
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
