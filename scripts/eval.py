#!/usr/bin/env python3
"""Quantitative eval of trained G1 whole-body reach policy.

Runs the policy headless across many envs/steps and reports aggregate
per-arm + per-workspace-region metrics. Used to find weak regions of the
workspace before committing to retraining or curriculum changes — the
training-time scalars hide which corners of the target distribution the
policy actually struggles with.

Default mode disables disturbances + obs noise (we want to measure the
policy itself; --keep_disturbances and --keep_obs_noise opt back in).

Usage:
    python scripts/eval.py --num_envs 256 --num_steps 2000
"""

import argparse
import math
import os
import re
import sys

from isaaclab.app import AppLauncher

sys.stdout.reconfigure(line_buffering=True)

parser = argparse.ArgumentParser(description="Quantitative eval for G1 whole-body reach policy.")
parser.add_argument("--task", type=str, default="Isaac-Reach-G1-WholeBody-v0")
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--num_steps", type=int, default=2000)
parser.add_argument("--checkpoint", type=str, default=None)
parser.add_argument("--run_dir", type=str, default=None)
parser.add_argument("--pos_threshold", type=float, default=0.03,
                    help="Position-error success threshold in meters (default 3cm).")
parser.add_argument("--orient_threshold_deg", type=float, default=10.0,
                    help="Orientation-error success threshold in degrees (default 10°).")
parser.add_argument("--keep_disturbances", action="store_true",
                    help="Keep training-time pushes/wrenches (default: off for clean policy eval).")
parser.add_argument("--keep_obs_noise", action="store_true",
                    help="Keep training-time observation noise (default: off — see play.py for rationale).")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Eval is always headless — playback is play.py's job.
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab.utils.math import combine_frame_transforms, quat_error_magnitude  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import g1_whole_body  # noqa: E402, F401


# Workspace bucket boundaries — match the ranges in CommandsCfg. Two bins
# per axis (low/high), giving 8 buckets per arm. Midpoint splits.
_X_MID = 0.30   # x range 0.15–0.45
_Y_MID_ABS = 0.175  # y range |0.05|–|0.30| (sign per arm)
_Z_MID = 0.275  # z range 0.05–0.50


def _find_latest_checkpoint(experiment_name: str, run_dir: str | None) -> str | None:
    base = os.path.join("logs", "rsl_rl", experiment_name)
    if not os.path.isdir(base):
        return None
    if run_dir is None:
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


def _compute_errors(robot, cm, body_id: int, command_name: str):
    """Return (pos_err [m], orient_err [rad], target_pos_b [m]) per env."""
    cmd = cm.get_command(command_name)  # (N, 7) — pos + quat in pelvis frame
    des_pos_b = cmd[:, 0:3]
    des_quat_b = cmd[:, 3:7]

    des_pos_w, des_quat_w = combine_frame_transforms(
        robot.data.root_pos_w, robot.data.root_quat_w, des_pos_b, des_quat_b
    )
    curr_pos_w = robot.data.body_pos_w[:, body_id]
    curr_quat_w = robot.data.body_quat_w[:, body_id]

    pos_err = torch.norm(curr_pos_w - des_pos_w, dim=1)
    orient_err = quat_error_magnitude(curr_quat_w, des_quat_w)
    return pos_err, orient_err, des_pos_b


def _bucket_indices(pos_b: torch.Tensor, side: str) -> torch.Tensor:
    """Return per-env bucket index in [0, 8). Bits: x_far<<2 | y_outer<<1 | z_high."""
    x_far = (pos_b[:, 0] >= _X_MID).long()
    if side == "left":
        y_outer = (pos_b[:, 1] >= _Y_MID_ABS).long()
    else:
        y_outer = (pos_b[:, 1] <= -_Y_MID_ABS).long()
    z_high = (pos_b[:, 2] >= _Z_MID).long()
    return (x_far << 2) | (y_outer << 1) | z_high


def _bucket_name(idx: int) -> str:
    x = "far" if (idx & 4) else "near"
    y = "outer" if (idx & 2) else "midline"
    z = "high" if (idx & 1) else "low"
    return f"{x}_{y}_{z}"


def main():
    env_cfg = parse_env_cfg(args_cli.task, device="cuda:0", num_envs=args_cli.num_envs)
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")

    if not args_cli.keep_disturbances:
        env_cfg.events.push_robot = None
        env_cfg.events.reset_base_wrench = None
        print("[eval] disturbances disabled (push_robot, reset_base_wrench)", flush=True)
    if not args_cli.keep_obs_noise:
        env_cfg.observations.policy.enable_corruption = False
        print("[eval] obs noise disabled (policy.enable_corruption=False)", flush=True)

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)

    ckpt = args_cli.checkpoint or _find_latest_checkpoint(agent_cfg.experiment_name, args_cli.run_dir)
    if ckpt is None:
        raise SystemExit(
            f"No checkpoint found under logs/rsl_rl/{agent_cfg.experiment_name}/. "
            "Pass --checkpoint explicitly."
        )
    print(f"[eval] loading {ckpt}", flush=True)
    runner.load(ckpt)

    policy = runner.get_inference_policy(device=agent_cfg.device)
    unwrapped = env.unwrapped
    robot = unwrapped.scene["robot"]
    cm = unwrapped.command_manager
    tm = unwrapped.termination_manager

    left_id = robot.body_names.index("left_gripper_mount")
    right_id = robot.body_names.index("right_gripper_mount")

    pos_thresh = args_cli.pos_threshold
    orient_thresh = math.radians(args_cli.orient_threshold_deg)
    device = agent_cfg.device

    # Per-bucket accumulator: shape (2 sides, 8 buckets, 5 stats)
    # stats columns: [n_steps, sum_pos_err, sum_orient_err, n_pos_succ, n_orient_succ]
    stats = torch.zeros((2, 8, 5), device=device)
    n_terminated = 0   # non-timeout (falls)
    n_timeouts = 0
    n_resets = 0

    obs, _ = env.reset()

    print(f"[eval] running {args_cli.num_steps} steps × {args_cli.num_envs} envs "
          f"(~{args_cli.num_steps * args_cli.num_envs:,} env-steps)", flush=True)

    with torch.no_grad():
        for step in range(args_cli.num_steps):
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)

            # Accumulate per-arm errors into bucket stats.
            for side_idx, (side, body_id, name) in enumerate([
                ("left", left_id, "left_ee_pose"),
                ("right", right_id, "right_ee_pose"),
            ]):
                pos_err, orient_err, des_pos_b = _compute_errors(robot, cm, body_id, name)
                buckets = _bucket_indices(des_pos_b, side)
                pos_succ = (pos_err < pos_thresh).float()
                orient_succ = (orient_err < orient_thresh).float()

                # One-hot scatter: (N, 8) mask
                onehot = torch.nn.functional.one_hot(buckets, num_classes=8).float()  # (N, 8)
                stats[side_idx, :, 0] += onehot.sum(dim=0)
                stats[side_idx, :, 1] += (onehot * pos_err.unsqueeze(1)).sum(dim=0)
                stats[side_idx, :, 2] += (onehot * orient_err.unsqueeze(1)).sum(dim=0)
                stats[side_idx, :, 3] += (onehot * pos_succ.unsqueeze(1)).sum(dim=0)
                stats[side_idx, :, 4] += (onehot * orient_succ.unsqueeze(1)).sum(dim=0)

            # Termination breakdown — termination_manager exposes the split.
            n_terminated += tm.terminated.sum().item()
            n_timeouts += tm.time_outs.sum().item()
            n_resets += dones.sum().item()

            if step > 0 and step % 200 == 0:
                print(f"[eval] step {step}/{args_cli.num_steps}", flush=True)

    # ----- Summary -----
    print("\n" + "=" * 96, flush=True)
    print(f"  EVAL SUMMARY  (pos_thresh={pos_thresh*100:.1f}cm, "
          f"orient_thresh={args_cli.orient_threshold_deg:.1f}°)", flush=True)
    print("=" * 96, flush=True)

    for side_idx, side in enumerate(["LEFT", "RIGHT"]):
        s = stats[side_idx].cpu()
        n_total = s[:, 0].sum().item()
        if n_total == 0:
            continue
        mean_pos_cm = (s[:, 1].sum() / n_total).item() * 100
        mean_orient_deg = math.degrees((s[:, 2].sum() / n_total).item())
        succ_pos = (s[:, 3].sum() / n_total).item() * 100
        succ_orient = (s[:, 4].sum() / n_total).item() * 100
        succ_both_min = min(succ_pos, succ_orient)
        print(f"\n--- {side} HAND ---  "
              f"pos {mean_pos_cm:.2f}cm ({succ_pos:.1f}% in spec)  |  "
              f"orient {mean_orient_deg:.2f}° ({succ_orient:.1f}% in spec)", flush=True)
        print(f"  {'bucket':<22}  {'n':>8}  {'pos_err':>10}  {'pos_in':>8}  "
              f"{'orient_err':>11}  {'orient_in':>10}", flush=True)
        for b in range(8):
            n_b = s[b, 0].item()
            if n_b == 0:
                print(f"  {_bucket_name(b):<22}  {'-':>8}  {'-':>10}  {'-':>8}  {'-':>11}  {'-':>10}", flush=True)
                continue
            mp = (s[b, 1] / n_b).item() * 100
            mo = math.degrees((s[b, 2] / n_b).item())
            sp = (s[b, 3] / n_b).item() * 100
            so = (s[b, 4] / n_b).item() * 100
            print(f"  {_bucket_name(b):<22}  {int(n_b):>8d}  {mp:>8.2f}cm  {sp:>7.1f}%  "
                  f"{mo:>9.2f}°  {so:>9.1f}%", flush=True)
        # Hint: lowest-success bucket
        worst_pos_b = int(torch.argmin(s[:, 3] / s[:, 0].clamp(min=1)).item())
        worst_orient_b = int(torch.argmin(s[:, 4] / s[:, 0].clamp(min=1)).item())
        print(f"  → weakest pos bucket: {_bucket_name(worst_pos_b)} "
              f"(pos_in {(s[worst_pos_b, 3] / s[worst_pos_b, 0]).item()*100:.1f}%)", flush=True)
        print(f"  → weakest orient bucket: {_bucket_name(worst_orient_b)} "
              f"(orient_in {(s[worst_orient_b, 4] / s[worst_orient_b, 0]).item()*100:.1f}%)", flush=True)

    # ----- Termination -----
    print("\n" + "-" * 96, flush=True)
    total_steps = args_cli.num_steps * args_cli.num_envs
    print(f"  Terminations:  total resets {n_resets}  |  falls {n_terminated}  |  timeouts {n_timeouts}", flush=True)
    if n_resets > 0:
        print(f"  Fall fraction of resets: {100*n_terminated/n_resets:.2f}%", flush=True)
    print(f"  Step rate: {total_steps:,} env-steps", flush=True)
    print("=" * 96, flush=True)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
