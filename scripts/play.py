#!/usr/bin/env python3
"""Play a trained G1 whole-body reach policy.

Usage:
    python scripts/play.py --num_envs 16                     # latest checkpoint
    python scripts/play.py --checkpoint path/to/model_500.pt
"""

import argparse
import os
import re
import sys

from isaaclab.app import AppLauncher

sys.stdout.reconfigure(line_buffering=True)

parser = argparse.ArgumentParser(description="Play trained G1 whole-body reach policy.")
parser.add_argument("--task", type=str, default="Isaac-Reach-G1-WholeBody-v0")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--checkpoint", type=str, default=None, help="Explicit checkpoint file.")
parser.add_argument(
    "--run_dir", type=str, default=None,
    help="Specific run subdir under logs/rsl_rl/<experiment>/ (default: latest).",
)
parser.add_argument(
    "--keep_disturbances", action="store_true",
    help="Keep training-time push/wrench events. Default: disable for clean playback.",
)
parser.add_argument(
    "--no_obs_noise", action="store_true",
    help="Disable observation corruption (training-time sensor noise). Use to test whether "
         "visible at-target jitter is a playback artifact of simulated sensor noise vs. "
         "an actual learned policy behavior.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Always run with GUI for play.
args_cli.headless = False

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import g1_whole_body  # noqa: E402, F401


def _find_latest_checkpoint(experiment_name: str, run_dir: str | None) -> str | None:
    base = os.path.join("logs", "rsl_rl", experiment_name)
    if not os.path.isdir(base):
        return None
    if run_dir is None:
        # Pick most-recently-modified run dir, not alphabetical — otherwise
        # `smoke_*` and old `dr_v1_*` shadow the latest experiment by name.
        runs = [d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))]
        if not runs:
            return None
        run_dir = max(runs, key=lambda d: os.path.getmtime(os.path.join(base, d)))
    run_path = os.path.join(base, run_dir)
    models = [f for f in os.listdir(run_path) if f.startswith("model_") and f.endswith(".pt")]
    if not models:
        return None
    models.sort(key=lambda f: int(re.findall(r"\d+", f)[0]))
    return os.path.join(run_path, models[-1])


def main():
    env_cfg = parse_env_cfg(args_cli.task, device="cuda:0", num_envs=args_cli.num_envs)
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")

    if not args_cli.keep_disturbances:
        # Push events + reset wrench impulses are training stressors. Leaving
        # them on during visual playback masks policy quality with externally
        # imposed falls. `disable_disturbances` strips them; pass
        # --keep_disturbances to evaluate robustness instead of behavior.
        env_cfg.events.push_robot = None
        env_cfg.events.reset_base_wrench = None
        print("[play] disturbances disabled (push_robot, reset_base_wrench)", flush=True)

    if args_cli.no_obs_noise:
        # `enable_corruption=True` on the policy obs group applies the Unoise
        # specs during observation computation, including at playback. Real
        # hardware supplies real sensor noise, so training noise is right. In
        # sim playback there's no real noise, so we're injecting artificial
        # jitter the policy then corrects — this flag tests whether visible
        # at-target jitter is that artifact vs. an actual learned behavior.
        env_cfg.observations.policy.enable_corruption = False
        print("[play] observation noise disabled (enable_corruption=False)", flush=True)

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)

    ckpt = args_cli.checkpoint or _find_latest_checkpoint(agent_cfg.experiment_name, args_cli.run_dir)
    if ckpt is None:
        raise SystemExit(
            f"No checkpoint found under logs/rsl_rl/{agent_cfg.experiment_name}/. "
            "Pass --checkpoint explicitly or run training first."
        )
    print(f"[play] loading {ckpt}", flush=True)
    runner.load(ckpt)

    policy = runner.get_inference_policy(device=agent_cfg.device)
    obs, _ = env.reset()
    with torch.no_grad():
        while simulation_app.is_running():
            actions = policy(obs)
            obs, _, _, _ = env.step(actions)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
