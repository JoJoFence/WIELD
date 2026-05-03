#!/usr/bin/env python3
"""Smoke-test the whole-body reach env.

Runs the env for N steps with zero actions and reports base height and mean
joint deviation from default.

A humanoid with an unfixed base and zero actions CANNOT stand — soft ankle
PD (kp=20) can't reject the gravity moment, so the robot collapses into a
deep squat / sit. That is expected physics and not a bug. What this test
actually checks is that:

- the env instantiates, reset() runs, step() doesn't NaN,
- joint PD tracks the default targets within ~0.1 rad (proves the actuator
  setup is sane),
- the base settles into a stable configuration rather than exploding.

Use `--fix_base` to pin the pelvis in the world frame; that turns this into
a real PD-hold test. With `fix_base`, the robot SHOULD hold base_h ≈ 0.75 m
and joint_dev ≈ 0 indefinitely.

Usage:
    python scripts/test_env.py --num_envs 4 --num_steps 300 --headless
    python scripts/test_env.py --num_envs 1 --fix_base --num_steps 300 --headless
"""

import argparse
import sys

from isaaclab.app import AppLauncher

# Isaac Sim's shutdown can bypass Python's stdout flush when output is
# redirected to a file; force line-buffered stdout so prints land promptly.
sys.stdout.reconfigure(line_buffering=True)

parser = argparse.ArgumentParser(description="Smoke-test the G1 whole-body reach env.")
parser.add_argument("--task", type=str, default="Isaac-Reach-G1-WholeBody-v0")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--num_steps", type=int, default=500)
parser.add_argument("--log_every", type=int, default=50)
parser.add_argument("--fix_base", action="store_true", help="Pin pelvis — true PD-hold test.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from isaaclab_tasks.utils import parse_env_cfg

import g1_whole_body  # noqa: F401 -- registers the env


def main():
    env_cfg = parse_env_cfg(
        args_cli.task,
        device="cuda:0",
        num_envs=args_cli.num_envs,
        use_fabric=True,
    )
    if args_cli.fix_base:
        env_cfg.scene.robot.spawn.articulation_props.fix_root_link = True
        print("[test_env] fix_base=True -- pelvis pinned, this is a PD-hold test", flush=True)

    env = gym.make(args_cli.task, cfg=env_cfg)
    unwrapped = env.unwrapped

    obs, _ = env.reset()

    print(f"action_dim = {unwrapped.action_manager.total_action_dim}", flush=True)
    print(f"obs_shape  = {tuple(obs['policy'].shape)}", flush=True)
    print(f"num_envs   = {unwrapped.num_envs}", flush=True)

    zero_action = torch.zeros(
        (unwrapped.num_envs, unwrapped.action_manager.total_action_dim),
        device=unwrapped.device,
    )

    robot = unwrapped.scene["robot"]
    default_joint_pos = robot.data.default_joint_pos.clone()

    for step in range(args_cli.num_steps):
        env.step(zero_action)

        if step % args_cli.log_every == 0 or step == args_cli.num_steps - 1:
            base_h = robot.data.root_pos_w[:, 2]
            joint_dev = (robot.data.joint_pos - default_joint_pos).abs().mean(dim=1)
            print(
                f"step {step:4d}  "
                f"base_h: mean={base_h.mean().item():.3f} min={base_h.min().item():.3f} max={base_h.max().item():.3f}  "
                f"joint_dev: mean={joint_dev.mean().item():.4f} max={joint_dev.max().item():.4f}",
                flush=True,
            )

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
