#!/usr/bin/env python3
"""Export a trained G1 lower-body balance policy to deploy artifacts.

Produces a directory with:
  actor.onnx         — Sequential MLP (obs_dim → 15)
  normalizer.npz     — mean / std for the obs (history-stacked)
  metadata.yaml      — joint order, default joint pos, action scale,
                       history length, per-frame obs layout, source ckpt

Usage:
    python scripts/export_balance_policy.py
    python scripts/export_balance_policy.py \\
        --checkpoint /home/jonas/g1_env/G1-Balance-RL/logs/rsl_rl/g1_balance/phase1_stand_v1/model_29000.pt \\
        --out_dir deploy_artifacts/lower_body_v1

This script only needs PyTorch + onnx — no IsaacLab. Run it on any
machine that can load the .pt checkpoint.
"""

import argparse
import os
import re
import sys
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import yaml


# Constants from g1_balance_tasks.balance_g1.balance_env_cfg (kept here
# so this script is freestanding):

PER_FRAME_OBS_DIM = 82
HISTORY_LENGTH = 5
OBS_DIM = PER_FRAME_OBS_DIM * HISTORY_LENGTH  # 410
ACTION_DIM = 15  # legs + waist
HIDDEN_DIMS = [512, 256, 128]
ACTION_SCALE = 0.25  # ActionsCfg.joint_pos.scale

# Leg + waist joint names in the SDK BFS order (first 15 of SDK_BODY_JOINT_NAMES).
# Same as `LEG_WAIST_JOINT_REGEX`-resolved order in g1_custom_cfg.py, but
# this script doesn't depend on that module.
LEG_WAIST_JOINT_NAMES_BFS = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
]

# Default joint positions for the 15 leg+waist joints. Matches the
# `init_state.joint_pos` block in g1_custom_cfg.G1_CUSTOM_CFG.
_DEFAULT_LW_PATTERN_MAP = {
    "left_hip_pitch_joint": -0.1,
    "right_hip_pitch_joint": -0.1,
    "left_knee_joint": 0.3,
    "right_knee_joint": 0.3,
    "left_ankle_pitch_joint": -0.2,
    "right_ankle_pitch_joint": -0.2,
}

# Per-frame obs layout — names + slices + per-term scaling factor that was
# applied at training time (so deploy can reproduce it exactly).
OBS_LAYOUT_PER_FRAME = [
    {"name": "base_ang_vel",            "start": 0,  "end": 3,  "scale": 0.2},
    {"name": "projected_gravity",       "start": 3,  "end": 6,  "scale": 1.0},
    {"name": "velocity_commands",       "start": 6,  "end": 9,  "scale": 1.0},
    {"name": "leg_waist_joint_pos_rel", "start": 9,  "end": 24, "scale": 1.0},
    {"name": "leg_waist_joint_vel_rel", "start": 24, "end": 39, "scale": 0.05},
    {"name": "arm_joint_pos_rel",       "start": 39, "end": 53, "scale": 1.0},
    {"name": "arm_joint_vel_rel",       "start": 53, "end": 67, "scale": 0.05},
    {"name": "last_action",             "start": 67, "end": 82, "scale": 1.0},
]


def _build_default_leg_waist_pos() -> np.ndarray:
    out = np.zeros(ACTION_DIM, dtype=np.float32)
    for i, name in enumerate(LEG_WAIST_JOINT_NAMES_BFS):
        if name in _DEFAULT_LW_PATTERN_MAP:
            out[i] = _DEFAULT_LW_PATTERN_MAP[name]
    return out


def _find_latest_checkpoint(experiment_name: str = "g1_balance") -> str | None:
    base = os.path.join("/home/jonas/g1_env/G1-Balance-RL/logs/rsl_rl", experiment_name)
    if not os.path.isdir(base):
        return None
    runs = [d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))
            and not d.startswith("smoke")]
    if not runs:
        return None
    run_dir = max(runs, key=lambda d: os.path.getmtime(os.path.join(base, d)))
    run_path = os.path.join(base, run_dir)
    models = [f for f in os.listdir(run_path) if f.startswith("model_") and f.endswith(".pt")]
    if not models:
        return None
    models.sort(key=lambda f: int(re.findall(r"\d+", f)[0]))
    return os.path.join(run_path, models[-1])


def _build_actor(obs_dim: int) -> nn.Sequential:
    layers = []
    in_dim = obs_dim
    for h in HIDDEN_DIMS:
        layers.append(nn.Linear(in_dim, h))
        layers.append(nn.ELU())
        in_dim = h
    layers.append(nn.Linear(in_dim, ACTION_DIM))
    return nn.Sequential(*layers)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default="deploy_artifacts/lower_body_v1")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    ckpt_path = args.checkpoint or _find_latest_checkpoint()
    if ckpt_path is None:
        sys.exit("No checkpoint found. Pass --checkpoint or finish training first.")

    print(f"[export] loading {ckpt_path}", flush=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    msd = ckpt["model_state_dict"]

    # Determine obs_dim from the first actor layer (so this script works
    # for any history_length / per_frame_dim combo, not just our default).
    first_layer_shape = msd["actor.0.weight"].shape
    obs_dim_actual = first_layer_shape[1]
    if obs_dim_actual != OBS_DIM:
        print(f"[export] WARNING: actor's obs_dim = {obs_dim_actual}, but this "
              f"script's constant OBS_DIM = {OBS_DIM}. Continuing with {obs_dim_actual}.",
              flush=True)

    # Build + load actor MLP.
    actor = _build_actor(obs_dim_actual)
    actor_sd = {k[len("actor."):]: v for k, v in msd.items() if k.startswith("actor.")}
    missing, unexpected = actor.load_state_dict(actor_sd, strict=False)
    if missing or unexpected:
        print(f"[export] WARNING: missing={missing} unexpected={unexpected}", flush=True)
    actor.eval()

    last_layer_shape = msd[f"actor.{2 * len(HIDDEN_DIMS)}.weight"].shape
    assert last_layer_shape == (ACTION_DIM, HIDDEN_DIMS[-1]), \
        f"actor last layer is {last_layer_shape}, expected ({ACTION_DIM}, {HIDDEN_DIMS[-1]}). " \
        "Did the training config change?"

    # Normalizer. The RSL-RL "empirical" obs normalizer only exists if
    # empirical_normalization=True in the PPO config. Our balance training
    # has it OFF (the network learns its own input scaling). Write an
    # identity normalizer (mean=0, std=1) so the runtime applies the same
    # (obs - 0) / 1 = obs that training used.
    if "actor_obs_normalizer._mean" in msd:
        norm_mean = msd["actor_obs_normalizer._mean"].cpu().numpy().astype(np.float32)
        norm_std = msd["actor_obs_normalizer._std"].cpu().numpy().astype(np.float32)
        norm_count = float(msd["actor_obs_normalizer.count"].item())
        print(f"[export] empirical normalizer: shape={norm_mean.shape}  count={norm_count:.0f}",
              flush=True)
    else:
        norm_mean = np.zeros((1, obs_dim_actual), dtype=np.float32)
        norm_std = np.ones((1, obs_dim_actual), dtype=np.float32)
        print(f"[export] empirical_normalization was OFF in training — "
              f"writing identity normalizer of shape {norm_mean.shape}.",
              flush=True)

    # ONNX export.
    os.makedirs(args.out_dir, exist_ok=True)
    actor_onnx = os.path.join(args.out_dir, "actor.onnx")
    dummy = torch.zeros(1, obs_dim_actual, dtype=torch.float32)
    torch.onnx.export(
        actor, dummy, actor_onnx,
        input_names=["obs"], output_names=["action"],
        dynamic_axes={"obs": {0: "B"}, "action": {0: "B"}},
        opset_version=args.opset,
    )
    print(f"[export] wrote {actor_onnx}", flush=True)

    # Normalizer npz.
    norm_path = os.path.join(args.out_dir, "normalizer.npz")
    np.savez(norm_path, mean=norm_mean, std=norm_std)
    print(f"[export] wrote {norm_path}", flush=True)

    # Metadata.
    src_iter = int(re.findall(r"\d+", os.path.basename(ckpt_path))[0])

    # Prefer the training run's actual joint_meta.json over our hardcoded
    # constants — that file records the order IsaacLab actually resolved
    # the regexes against this URDF, which is what the policy is
    # outputting in.
    run_dir = os.path.dirname(os.path.abspath(ckpt_path))
    joint_meta_path = os.path.join(run_dir, "joint_meta.json")
    if os.path.exists(joint_meta_path):
        import json
        with open(joint_meta_path) as f:
            jm = json.load(f)
        lw_names = jm["leg_waist_joint_names"]
        lw_ids = jm["leg_waist_joint_ids"]
        arm_names = jm["arm_joint_names"]
        arm_ids = jm["arm_joint_ids"]
        full_default = np.asarray(jm["default_joint_pos"], dtype=np.float32)
        default_lw = full_default[lw_ids].tolist()
        default_arm = full_default[arm_ids].tolist()
        print(f"[export] using joint_meta.json from {joint_meta_path}", flush=True)
        print(f"[export]   leg+waist order: {lw_names}", flush=True)
        print(f"[export]   arm order:       {arm_names}", flush=True)
    else:
        print(f"[export] WARNING: no joint_meta.json next to checkpoint; "
              f"falling back to hardcoded LEG_WAIST_JOINT_NAMES_BFS.",
              flush=True)
        lw_names = LEG_WAIST_JOINT_NAMES_BFS
        arm_names = None  # not known
        default_lw = _build_default_leg_waist_pos().tolist()
        default_arm = None

    meta = {
        "obs_dim": int(obs_dim_actual),
        "per_frame_obs_dim": PER_FRAME_OBS_DIM,
        "history_length": HISTORY_LENGTH,
        "action_dim": ACTION_DIM,
        "action_scale": ACTION_SCALE,
        "use_default_offset": True,
        "joint_order_bfs": lw_names,
        "default_joint_pos_bfs": default_lw,
        # Arm joints aren't controlled by this policy but knowing their
        # order is essential for the obs builder (which reads arm joint
        # state from the bridge). The deploy code uses these to permute.
        "arm_joint_order_bfs": arm_names,
        "default_arm_joint_pos_bfs": default_arm,
        "obs_layout_per_frame": OBS_LAYOUT_PER_FRAME,
        "history_order": "oldest_to_newest",
        "source_checkpoint": os.path.abspath(ckpt_path),
        "source_iter": src_iter,
        "exported_at": datetime.now().isoformat(timespec="seconds"),
    }
    meta_path = os.path.join(args.out_dir, "metadata.yaml")
    with open(meta_path, "w") as f:
        yaml.safe_dump(meta, f, sort_keys=False)
    print(f"[export] wrote {meta_path}", flush=True)

    # Sanity check: round-trip a sample obs through PyTorch and ONNX and
    # make sure outputs match.
    import onnxruntime as ort
    sess = ort.InferenceSession(actor_onnx, providers=["CPUExecutionProvider"])
    sample = np.random.randn(1, obs_dim_actual).astype(np.float32)
    normed = (sample - norm_mean) / np.maximum(norm_std, 1e-6)
    onnx_out = sess.run(None, {"obs": normed})[0]
    with torch.no_grad():
        torch_out = actor(torch.from_numpy(normed)).cpu().numpy()
    diff = float(np.abs(onnx_out - torch_out).max())
    print(f"[export] ONNX vs PyTorch max abs diff: {diff:.3e}", flush=True)
    if diff > 1e-4:
        print("[export] WARNING: large divergence between ONNX and PyTorch outputs.",
              flush=True)


if __name__ == "__main__":
    main()
