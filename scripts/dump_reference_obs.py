#!/usr/bin/env python3
"""Dump the 130-D observation from Isaac Lab at a fixed reset state.

Use this as ground-truth to compare against MuJoCo deploy's obs computation.
Whichever obs slice differs identifies the sim-to-sim gap (frame convention,
palm offset, velocity formula, etc.).

Usage:
    python scripts/dump_reference_obs.py
"""

import sys
from isaaclab.app import AppLauncher

sys.stdout.reconfigure(line_buffering=True)

import argparse
parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
parser.add_argument("--task", type=str, default="Isaac-Reach-G1-WholeBody-v0")
args_cli = parser.parse_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch
from isaaclab_tasks.utils import parse_env_cfg

import g1_whole_body  # noqa: F401


def main():
    env_cfg = parse_env_cfg(args_cli.task, device="cuda:0", num_envs=1)

    # Zero all randomization / noise / disturbances so the t=0 obs is
    # deterministic and matches what the policy was trained against.
    env_cfg.events.push_robot = None
    env_cfg.events.reset_base_wrench = None
    env_cfg.events.reset_robot_joints = None
    env_cfg.events.reset_robot_base = None
    env_cfg.events.physics_material = None
    env_cfg.events.pelvis_mass = None
    env_cfg.events.pelvis_com = None
    env_cfg.events.actuator_gains = None
    env_cfg.observations.policy.enable_corruption = False

    env = gym.make(args_cli.task, cfg=env_cfg)
    unwrapped = env.unwrapped

    torch.manual_seed(0)
    np.random.seed(0)

    obs_dict, _ = env.reset(seed=0)
    obs = obs_dict["policy"][0].cpu().numpy()  # (130,)

    robot = unwrapped.scene["robot"]
    pelvis_pos_w = robot.data.root_pos_w[0].cpu().numpy()
    pelvis_quat_w = robot.data.root_quat_w[0].cpu().numpy()

    left_id = robot.body_names.index("left_gripper_mount")
    right_id = robot.body_names.index("right_gripper_mount")
    left_ee_pos_w = robot.data.body_pos_w[0, left_id].cpu().numpy()
    left_ee_quat_w = robot.data.body_quat_w[0, left_id].cpu().numpy()
    right_ee_pos_w = robot.data.body_pos_w[0, right_id].cpu().numpy()
    right_ee_quat_w = robot.data.body_quat_w[0, right_id].cpu().numpy()

    print("=" * 72, flush=True)
    print("REFERENCE STATE  (Isaac Lab, zero randomization, t=0 after reset)", flush=True)
    print("=" * 72, flush=True)
    print(f"pelvis_pos_w   = {pelvis_pos_w.round(4)}", flush=True)
    print(f"pelvis_quat_w  = {pelvis_quat_w.round(4)}   (IsaacLab convention w,x,y,z)", flush=True)
    print(f"left_palm_w    = {left_ee_pos_w.round(4)}   quat={left_ee_quat_w.round(4)}", flush=True)
    print(f"right_palm_w   = {right_ee_pos_w.round(4)}  quat={right_ee_quat_w.round(4)}", flush=True)
    print(f"body_names ordered (first 30): {robot.body_names[:30]}", flush=True)
    print(f"joint_names ordered: {robot.joint_names}", flush=True)

    slices = [
        ("joint_pos_rel", 0, 29),
        ("joint_vel", 29, 58),
        ("base_lin_vel", 58, 61),
        ("base_ang_vel", 61, 64),
        ("projected_g", 64, 67),
        ("left_target", 67, 74),
        ("right_target", 74, 81),
        ("left_ee_pos_b", 81, 84),
        ("left_ee_quat_b", 84, 88),
        ("left_ee_vel_b", 88, 91),
        ("right_ee_pos_b", 91, 94),
        ("right_ee_quat_b", 94, 98),
        ("right_ee_vel_b", 98, 101),
        ("last_action", 101, 130),
    ]
    print("\n" + "-" * 72, flush=True)
    print("OBSERVATION SLICES (raw, no normalization)", flush=True)
    print("-" * 72, flush=True)
    for name, s, e in slices:
        vals = obs[s:e]
        fmt = np.array2string(vals, precision=4, suppress_small=True, max_line_width=120)
        print(f"{name:<18} [{s:3d}:{e:3d}]  {fmt}", flush=True)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
