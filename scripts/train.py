#!/usr/bin/env python3
"""Train the G1 whole-body reaching policy with RSL-RL PPO.

Usage:
    python scripts/train.py --num_envs 4096 --headless
    python scripts/train.py --resume logs/rsl_rl/g1_whole_body_reach/<run>/model_500.pt
"""

import argparse
import os
import sys
from datetime import datetime

from isaaclab.app import AppLauncher

sys.stdout.reconfigure(line_buffering=True)

parser = argparse.ArgumentParser(description="Train G1 whole-body reach.")
parser.add_argument("--task", type=str, default="Isaac-Reach-G1-WholeBody-v0")
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from.")
parser.add_argument(
    "--no_resume_optimizer", action="store_true",
    help="Skip loading optimizer state when resuming. Required for cross-architecture warm-start "
         "(e.g. reach->grasp), where the optimizer state shapes don't match the new model.",
)
parser.add_argument(
    "--run_name", type=str, default=None,
    help="Override the timestamp-based log subdir name.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import g1_whole_body  # noqa: E402, F401  -- registers gym env


def main():
    env_cfg = parse_env_cfg(
        args_cli.task,
        device="cuda:0",
        num_envs=args_cli.num_envs,
        use_fabric=True,
    )
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")

    agent_cfg.seed = args_cli.seed
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)

    run_dir = args_cli.run_name or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name, run_dir)
    os.makedirs(log_dir, exist_ok=True)
    print(f"[train] logs -> {log_dir}", flush=True)

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)

    if args_cli.resume:
        load_opt = not args_cli.no_resume_optimizer
        print(f"[train] resuming from {args_cli.resume}  (load_optimizer={load_opt})", flush=True)
        runner.load(args_cli.resume, load_optimizer=load_opt)

    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
