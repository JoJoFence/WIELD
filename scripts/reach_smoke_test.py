#!/usr/bin/env python3
"""Reach env smoke test — minimal: build, reset, step with random actions.

Confirms the new asset + BeyondMimic gains can survive the kind of noisy
initial actions PPO will produce at iter 0 (this is what tripped up the
from-scratch grasp training earlier — random actions slammed body parts
into the table). Pass = robot doesn't immediately fall over and reward
terms stay finite.
"""

import sys

from isaaclab.app import AppLauncher

sys.stdout.reconfigure(line_buffering=True)

import argparse

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
parser.add_argument("--task", type=str, default="Isaac-Reach-G1-WholeBody-v0")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--num_steps", type=int, default=200)
parser.add_argument("--action_noise", type=float, default=0.5,
                    help="std of N(0, std) sampled actions (matches PPO init_noise_std)")
args_cli = parser.parse_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from isaaclab_tasks.utils import parse_env_cfg

import g1_whole_body  # noqa: F401


def main():
    env_cfg = parse_env_cfg(args_cli.task, device="cuda:0", num_envs=args_cli.num_envs)
    env = gym.make(args_cli.task, cfg=env_cfg)
    unwrapped = env.unwrapped

    print("=" * 72, flush=True)
    print(f"BUILT  action={env.action_space}  obs={env.observation_space}", flush=True)
    print("=" * 72, flush=True)

    obs, _ = env.reset(seed=0)
    robot = unwrapped.scene["robot"]
    pelvis_z0 = float(robot.data.root_pos_w[0, 2])
    print(f"  reset:  pelvis_z={pelvis_z0:.3f}m", flush=True)

    act_dim = env.action_space.shape[1]
    torch.manual_seed(0)
    n_terminated = 0
    for step in range(args_cli.num_steps):
        action = torch.randn(args_cli.num_envs, act_dim, device=unwrapped.device) * args_cli.action_noise
        obs_dict, rew, terminated, truncated, info = env.step(action)
        n_terminated += int(terminated.sum())

        if step % 50 == 0 or step == args_cli.num_steps - 1:
            pelvis_z = robot.data.root_pos_w[:, 2].mean().item()
            tilt_cos = robot.data.projected_gravity_b[:, 2].mean().item()  # -1 = upright
            term_count = int(terminated.sum())
            rew_mean = float(rew.mean())
            print(
                f"  step {step:4d}  pelvis_z={pelvis_z:.3f}m  upright_cos={tilt_cos:.3f}  "
                f"term[step]={term_count}  rew_mean={rew_mean:+.3f}",
                flush=True,
            )

    print(f"\n  total terminated across {args_cli.num_steps} steps: {n_terminated}/{args_cli.num_envs * args_cli.num_steps}", flush=True)
    print(f"  final reward terms (finite check):", flush=True)
    rm = unwrapped.reward_manager
    for name in rm.active_terms:
        idx = rm.active_terms.index(name)
        vals = rm._step_reward[:, idx]
        print(f"    {name:<32}  finite={bool(torch.isfinite(vals).all())}  mean={float(vals.mean()):+.4f}", flush=True)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
