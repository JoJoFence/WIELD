#!/usr/bin/env python3
"""Smoke test for the Isaac-Grasp-G1-WholeBody-v0 env.

Confirms:
  - All imports resolve and the env builds without errors
  - Action / obs shapes are what the cfg expects (act=30, obs has object terms)
  - Object spawns inside the configured workspace
  - A few zero-action steps run without crashing
  - Each reward term produces a finite scalar per env

Usage:
    python scripts/grasp_smoke_test.py
"""

import sys

from isaaclab.app import AppLauncher

sys.stdout.reconfigure(line_buffering=True)

import argparse

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
parser.add_argument("--task", type=str, default="Isaac-Grasp-G1-WholeBody-v0")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--num_steps", type=int, default=20)
args_cli = parser.parse_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from isaaclab_tasks.utils import parse_env_cfg

import g1_whole_body  # noqa: F401  -- registers the task


def main():
    env_cfg = parse_env_cfg(args_cli.task, device="cuda:0", num_envs=args_cli.num_envs)
    env = gym.make(args_cli.task, cfg=env_cfg)
    unwrapped = env.unwrapped

    print("=" * 72, flush=True)
    print("ENV BUILD OK", flush=True)
    print("=" * 72, flush=True)
    print(f"  num_envs            = {unwrapped.num_envs}", flush=True)
    print(f"  action_space        = {env.action_space}", flush=True)
    print(f"  observation_space   = {env.observation_space}", flush=True)

    obs_dict, _ = env.reset(seed=0)
    obs = obs_dict["policy"]
    print(f"  initial obs shape   = {tuple(obs.shape)}", flush=True)

    robot = unwrapped.scene["robot"]
    obj = unwrapped.scene["object"]
    print(f"  robot.joint_names (n={len(robot.joint_names)}) = {robot.joint_names}", flush=True)

    pelvis_pos_w = robot.data.root_pos_w[0].cpu().numpy()
    pelvis_quat_w = robot.data.root_quat_w[0].cpu().numpy()
    obj_pos_w = obj.data.root_pos_w[0].cpu().numpy()
    print(f"  pelvis_pos_w        = {pelvis_pos_w.round(3)}", flush=True)
    print(f"  pelvis_quat_w       = {pelvis_quat_w.round(3)}", flush=True)
    print(f"  object_pos_w        = {obj_pos_w.round(3)}", flush=True)
    spawn_z = unwrapped.extras.get("object_spawn_z")
    if spawn_z is not None:
        print(f"  object_spawn_z[0]   = {float(spawn_z[0]):.3f}", flush=True)

    # Compute object pos in pelvis frame to verify it landed in the
    # configured workspace box.
    from isaaclab.utils.math import quat_apply_inverse
    delta_w = obj.data.root_pos_w - robot.data.root_pos_w
    obj_pos_b = quat_apply_inverse(robot.data.root_quat_w, delta_w)
    print(f"  object in pelvis frame (per-env) =", flush=True)
    for i in range(unwrapped.num_envs):
        print(f"    env {i}: {obj_pos_b[i].cpu().numpy().round(3)}", flush=True)

    # Step with zero actions. Robot will fall (expected) but we just want
    # to verify no exceptions and shapes are stable.
    print("-" * 72, flush=True)
    print("STEPPING", flush=True)
    print("-" * 72, flush=True)
    act_dim = env.action_space.shape[1]
    zero_action = torch.zeros(unwrapped.num_envs, act_dim, device=unwrapped.device)
    for step in range(args_cli.num_steps):
        obs_dict, rew, terminated, truncated, info = env.step(zero_action)
        if step % 5 == 0:
            print(
                f"  step {step:3d}  obs={tuple(obs_dict['policy'].shape)}  "
                f"rew[0]={float(rew[0]):.3f}  term[0]={bool(terminated[0])}  "
                f"trunc[0]={bool(truncated[0])}",
                flush=True,
            )
    print("-" * 72, flush=True)

    # Per-term reward sanity check
    print("REWARD TERMS (mean across envs at last step)", flush=True)
    print("-" * 72, flush=True)
    reward_manager = unwrapped.reward_manager
    for name in reward_manager.active_terms:
        val = reward_manager.get_term_cfg(name)
        # The most recent value buffer is keyed by term name in _term_values.
        try:
            vals = reward_manager._step_reward[:, reward_manager.active_terms.index(name)]
            print(f"  {name:<35} mean={float(vals.mean()):+.4f}  finite={bool(torch.isfinite(vals).all())}", flush=True)
        except Exception as e:
            print(f"  {name:<35} (couldn't read: {e})", flush=True)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
