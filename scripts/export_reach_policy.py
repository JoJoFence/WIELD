#!/usr/bin/env python3
"""Export the trained reach policy to portable artifacts.

Produces a directory with:
  actor.onnx           — actor MLP, batched (B, 130) -> (B, 29)
  normalizer.npz       — `mean` (1, 130) and `std` (1, 130) for the obs
                         normalizer used at training time
  metadata.yaml        — joint order, default joint positions, action
                         scale, source checkpoint, obs/action layout
                         (so the deploy machine doesn't need IsaacLab to
                         interpret what each obs index means)

Run this on a machine with PyTorch (NumPy + onnx export are all in stock
torch). It only needs the checkpoint .pt file — no IsaacLab, no env build.

Default checkpoint is the latest under
logs/rsl_rl/g1_whole_body_reach/<latest>/model_*.pt (skipping old runs
prefixed with smoke / short_ / dr_v).

Usage:
    python scripts/export_reach_policy.py
    python scripts/export_reach_policy.py --checkpoint path/to/model.pt --out_dir deploy_artifacts/v1
"""

import argparse
import os
import re
import sys
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: F401  (used by ELU but Sequential bakes it in)


# Reach env constants (must match training-time env). Hardcoded here so this
# script doesn't depend on g1_whole_body / IsaacLab.
OBS_DIM = 130
ACTION_DIM = 29
HIDDEN_DIMS = [512, 256, 128]
ACTION_SCALE = 0.5  # reach_env_cfg.py joint_pos.scale

# 29 controlled body joints, in the BFS order Isaac Lab returns from
# Articulation.joint_names. Determined by running smoke_test_asset.py against
# the custom URDF (g1_29dof_rev_1_0_with_payloads_and_gripper.urdf).
CONTROLLED_JOINT_NAMES_BFS = [
    "left_hip_pitch_joint",      # 0
    "right_hip_pitch_joint",     # 1
    "waist_yaw_joint",           # 2
    "left_hip_roll_joint",       # 3
    "right_hip_roll_joint",      # 4
    "waist_roll_joint",          # 5
    "left_hip_yaw_joint",        # 6
    "right_hip_yaw_joint",       # 7
    "waist_pitch_joint",         # 8
    "left_knee_joint",           # 9
    "right_knee_joint",          # 10
    "left_shoulder_pitch_joint", # 11
    "right_shoulder_pitch_joint",# 12
    "left_ankle_pitch_joint",    # 13
    "right_ankle_pitch_joint",   # 14
    "left_shoulder_roll_joint",  # 15
    "right_shoulder_roll_joint", # 16
    "left_ankle_roll_joint",     # 17
    "right_ankle_roll_joint",    # 18
    "left_shoulder_yaw_joint",   # 19
    "right_shoulder_yaw_joint",  # 20
    "left_elbow_joint",          # 21
    "right_elbow_joint",         # 22
    "left_wrist_roll_joint",     # 23
    "right_wrist_roll_joint",    # 24
    "left_wrist_pitch_joint",    # 25
    "right_wrist_pitch_joint",   # 26
    "left_wrist_yaw_joint",      # 27
    "right_wrist_yaw_joint",     # 28
]

# Default joint positions from the BeyondMimic init pose in robot_cfg.py.
# Anything not listed defaults to 0.
DEFAULT_JOINT_POS_PATTERN_MAP = {
    "_hip_pitch_joint": -0.312,
    "_knee_joint": 0.669,
    "_ankle_pitch_joint": -0.363,
    "_elbow_joint": 0.6,
    "left_shoulder_roll_joint": 0.2,
    "left_shoulder_pitch_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    "right_shoulder_pitch_joint": 0.2,
}

# Reach env's 130-D obs layout (used to populate metadata.yaml so the
# deploy machine knows which indices mean what when building obs from
# real-robot state). Each entry is (slot_name, start, end).
OBS_LAYOUT = [
    ("joint_pos_rel",       0,   29),
    ("joint_vel",           29,  58),
    ("base_lin_vel",        58,  61),
    ("base_ang_vel",        61,  64),
    ("projected_gravity",   64,  67),
    ("left_target",         67,  74),   # pos(3) + quat_wxyz(4) in pelvis frame
    ("right_target",        74,  81),
    ("left_ee_pos",         81,  84),   # pelvis-frame
    ("left_ee_quat",        84,  88),
    ("left_ee_lin_vel",     88,  91),
    ("right_ee_pos",        91,  94),
    ("right_ee_quat",       94,  98),
    ("right_ee_lin_vel",    98, 101),
    ("last_action",        101, 130),
]


def _build_default_joint_pos() -> np.ndarray:
    """Build (29,) default joint position vector matching the BFS order."""
    out = np.zeros(ACTION_DIM, dtype=np.float32)
    for idx, name in enumerate(CONTROLLED_JOINT_NAMES_BFS):
        # Try exact name first, then suffix patterns (e.g., "_hip_pitch_joint").
        if name in DEFAULT_JOINT_POS_PATTERN_MAP:
            out[idx] = DEFAULT_JOINT_POS_PATTERN_MAP[name]
            continue
        for pat, val in DEFAULT_JOINT_POS_PATTERN_MAP.items():
            if pat.startswith("_") and name.endswith(pat):
                out[idx] = val
                break
    return out


def _find_latest_checkpoint() -> str | None:
    base = os.path.join("logs", "rsl_rl", "g1_whole_body_reach")
    if not os.path.isdir(base):
        return None
    runs = [d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))
            and not d.startswith(("smoke", "short_", "dr_v"))]
    if not runs:
        return None
    run_dir = max(runs, key=lambda d: os.path.getmtime(os.path.join(base, d)))
    run_path = os.path.join(base, run_dir)
    models = [f for f in os.listdir(run_path) if f.startswith("model_") and f.endswith(".pt")]
    if not models:
        return None
    models.sort(key=lambda f: int(re.findall(r"\d+", f)[0]))
    return os.path.join(run_path, models[-1])


def _build_actor() -> nn.Sequential:
    """Build the actor MLP with the same shape as rsl_rl trained.

    rsl_rl's ActorCritic stores weights under keys like "actor.0.weight" for
    a Sequential of (Linear, ELU, Linear, ELU, Linear, ELU, Linear) — same
    layout as below, so keys remap by stripping the "actor." prefix.
    """
    layers = []
    in_dim = OBS_DIM
    for h in HIDDEN_DIMS:
        layers.append(nn.Linear(in_dim, h))
        layers.append(nn.ELU())
        in_dim = h
    layers.append(nn.Linear(in_dim, ACTION_DIM))
    return nn.Sequential(*layers)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default="deploy_artifacts/reach_v1")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    ckpt_path = args.checkpoint or _find_latest_checkpoint()
    if ckpt_path is None:
        sys.exit("No checkpoint found. Pass --checkpoint or train a reach policy first.")

    print(f"[export] loading {ckpt_path}", flush=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    msd = ckpt["model_state_dict"]

    # ---- Build + load actor MLP ----
    actor = _build_actor()
    # Strip "actor." prefix from keys; ignore critic / std / normalizer.
    actor_sd = {k[len("actor."):]: v for k, v in msd.items() if k.startswith("actor.")}
    missing, unexpected = actor.load_state_dict(actor_sd, strict=False)
    if missing or unexpected:
        print(f"[export] WARNING: load_state_dict missing={missing} unexpected={unexpected}",
              flush=True)
    actor.eval()

    # ---- Sanity: shape matches expectations ----
    assert msd["actor.0.weight"].shape == (HIDDEN_DIMS[0], OBS_DIM), \
        f"actor first layer is {msd['actor.0.weight'].shape}, expected ({HIDDEN_DIMS[0]}, {OBS_DIM}) — \
        OBS_DIM constant in this script may be stale relative to the trained policy."
    assert msd["actor.6.weight"].shape == (ACTION_DIM, HIDDEN_DIMS[-1]), \
        f"actor last layer is {msd['actor.6.weight'].shape}, expected ({ACTION_DIM}, {HIDDEN_DIMS[-1]})."

    # ---- Extract normalizer ----
    norm_mean = msd["actor_obs_normalizer._mean"].cpu().numpy().astype(np.float32)
    norm_std = msd["actor_obs_normalizer._std"].cpu().numpy().astype(np.float32)
    norm_var = msd["actor_obs_normalizer._var"].cpu().numpy().astype(np.float32)
    norm_count = float(msd["actor_obs_normalizer.count"].item())
    print(f"[export] normalizer: shape={norm_mean.shape}  count={norm_count:.0f}", flush=True)

    # ---- Build output dir ----
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    # ---- ONNX export ----
    onnx_path = os.path.join(out_dir, "actor.onnx")
    dummy = torch.zeros(1, OBS_DIM, dtype=torch.float32)
    # Verify the forward pass works first (catches load errors before ONNX opset issues).
    with torch.no_grad():
        ref_out = actor(dummy)
    assert ref_out.shape == (1, ACTION_DIM), f"ref forward output {ref_out.shape}"
    torch.onnx.export(
        actor,
        dummy,
        onnx_path,
        input_names=["obs"],
        output_names=["action_mean"],
        dynamic_axes={"obs": {0: "batch"}, "action_mean": {0: "batch"}},
        opset_version=args.opset,
    )
    print(f"[export] wrote {onnx_path}", flush=True)

    # ---- Roundtrip verify (load ONNX back, compare to PyTorch output) ----
    try:
        import onnxruntime as ort  # type: ignore
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        sample = np.random.randn(4, OBS_DIM).astype(np.float32)
        onnx_out = sess.run(None, {"obs": sample})[0]
        torch_out = actor(torch.from_numpy(sample)).detach().numpy()
        max_err = float(np.abs(onnx_out - torch_out).max())
        print(f"[export] ONNX roundtrip max abs err vs PyTorch: {max_err:.2e}", flush=True)
        assert max_err < 1e-4, f"ONNX/PyTorch mismatch too large: {max_err}"
    except ImportError:
        print("[export] onnxruntime not installed — skipping roundtrip verification.", flush=True)

    # ---- Normalizer.npz ----
    norm_path = os.path.join(out_dir, "normalizer.npz")
    np.savez(norm_path, mean=norm_mean, std=norm_std, var=norm_var,
             count=np.array([norm_count], dtype=np.float64))
    print(f"[export] wrote {norm_path}", flush=True)

    # ---- Metadata ----
    default_jp = _build_default_joint_pos()
    meta = {
        "obs_dim": OBS_DIM,
        "action_dim": ACTION_DIM,
        "action_scale": ACTION_SCALE,
        "use_default_offset": True,
        "joint_order_bfs": CONTROLLED_JOINT_NAMES_BFS,
        "default_joint_pos_bfs": default_jp.tolist(),
        "obs_layout": [{"name": n, "start": s, "end": e} for n, s, e in OBS_LAYOUT],
        "source_checkpoint": ckpt_path,
        "source_iter": int(ckpt.get("iter", -1)),
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "policy_arch": {
            "obs_dim": OBS_DIM,
            "hidden_dims": HIDDEN_DIMS,
            "action_dim": ACTION_DIM,
            "activation": "elu",
        },
    }
    meta_path = os.path.join(out_dir, "metadata.yaml")
    try:
        import yaml  # type: ignore
        with open(meta_path, "w") as f:
            yaml.safe_dump(meta, f, sort_keys=False)
    except ImportError:
        # Fallback to JSON if PyYAML isn't available.
        import json
        meta_path = meta_path.replace(".yaml", ".json")
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
    print(f"[export] wrote {meta_path}", flush=True)

    print(f"\n[export] done. Artifacts in: {os.path.abspath(out_dir)}", flush=True)


if __name__ == "__main__":
    main()
