"""ONNX reach policy + obs normalizer.

Loads artifacts produced by `scripts/export_reach_policy.py`:
  - actor.onnx       (Sequential MLP, 130 -> 29)
  - normalizer.npz   (mean / std for the 130-D obs)
  - metadata.yaml    (joint order, default joint pos, action_scale)

Usage:
    runner = ReachPolicyRunner.from_dir("deploy_artifacts/reach_v1")
    obs = ...  # shape (130,) — built by obs_builder
    body_action = runner.act(obs)  # (29,) — raw joint position deltas, NOT yet scaled
    joint_targets = runner.action_to_joint_targets(body_action)  # (29,) — absolute rad
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np


@dataclass
class ReachPolicyMetadata:
    obs_dim: int
    action_dim: int
    action_scale: float
    use_default_offset: bool
    joint_order_bfs: list[str]
    default_joint_pos_bfs: np.ndarray  # (action_dim,)
    obs_layout: list[dict]
    source_checkpoint: str
    source_iter: int


def _load_metadata(path: str) -> ReachPolicyMetadata:
    if path.endswith(".yaml"):
        import yaml
        with open(path) as f:
            d = yaml.safe_load(f)
    else:
        import json
        with open(path) as f:
            d = json.load(f)
    return ReachPolicyMetadata(
        obs_dim=int(d["obs_dim"]),
        action_dim=int(d["action_dim"]),
        action_scale=float(d["action_scale"]),
        use_default_offset=bool(d["use_default_offset"]),
        joint_order_bfs=list(d["joint_order_bfs"]),
        default_joint_pos_bfs=np.asarray(d["default_joint_pos_bfs"], dtype=np.float32),
        obs_layout=list(d["obs_layout"]),
        source_checkpoint=str(d["source_checkpoint"]),
        source_iter=int(d["source_iter"]),
    )


class ReachPolicyRunner:
    """Wraps onnxruntime inference on the reach actor + normalization.

    Inputs / outputs are numpy arrays in BFS joint order (matches what the
    policy was trained on). The deploy state machine is responsible for
    permuting between BFS order and the local sim/robot's joint order.
    """

    def __init__(
        self,
        actor_onnx_path: str,
        normalizer_npz_path: str,
        metadata: ReachPolicyMetadata,
        providers: list[str] | None = None,
    ):
        import onnxruntime as ort  # local import so the package can be
        # imported in environments without onnxruntime (e.g. just inspecting
        # metadata).

        self.metadata = metadata

        if providers is None:
            # Prefer CUDA if available, fall back to CPU. The reach actor is
            # ~1 MB / ~250K params; CPU inference at 50 Hz is well within
            # budget but GPU is faster if it's there.
            available = ort.get_available_providers()
            if "CUDAExecutionProvider" in available:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            else:
                providers = ["CPUExecutionProvider"]

        self._sess = ort.InferenceSession(actor_onnx_path, providers=providers)
        self._input_name = self._sess.get_inputs()[0].name

        norm = np.load(normalizer_npz_path)
        self._norm_mean = norm["mean"].astype(np.float32)  # (1, 130)
        self._norm_std = norm["std"].astype(np.float32)    # (1, 130)
        # Guard against zero-std dims (e.g., constant obs). The empirical
        # normalizer adds a small epsilon, but be defensive.
        self._norm_std = np.maximum(self._norm_std, 1e-6)

        self._action_scale = metadata.action_scale
        self._default_joint_pos = metadata.default_joint_pos_bfs.copy()

    @classmethod
    def from_dir(cls, artifact_dir: str, providers: list[str] | None = None) -> "ReachPolicyRunner":
        actor_path = os.path.join(artifact_dir, "actor.onnx")
        norm_path = os.path.join(artifact_dir, "normalizer.npz")
        meta_path = os.path.join(artifact_dir, "metadata.yaml")
        if not os.path.exists(meta_path):
            meta_path = meta_path.replace(".yaml", ".json")
        meta = _load_metadata(meta_path)
        return cls(actor_path, norm_path, meta, providers=providers)

    @property
    def obs_dim(self) -> int:
        return self.metadata.obs_dim

    @property
    def action_dim(self) -> int:
        return self.metadata.action_dim

    @property
    def joint_order_bfs(self) -> list[str]:
        return self.metadata.joint_order_bfs

    @property
    def default_joint_pos(self) -> np.ndarray:
        """(action_dim,) default joint positions in BFS order."""
        return self._default_joint_pos

    def act(self, obs: np.ndarray) -> np.ndarray:
        """Run the policy. Returns the raw mean action (un-scaled) in BFS order.

        `obs` is (130,) or (B, 130). Output has matching batch shape.
        """
        obs = np.asarray(obs, dtype=np.float32)
        squeeze = (obs.ndim == 1)
        if squeeze:
            obs = obs[None, :]
        normed = (obs - self._norm_mean) / self._norm_std
        action = self._sess.run(None, {self._input_name: normed})[0]
        if squeeze:
            action = action[0]
        return action

    def action_to_joint_targets(self, action: np.ndarray) -> np.ndarray:
        """Convert raw policy action to absolute joint position targets.

        Reproduces JointPositionActionCfg(use_default_offset=True, scale=action_scale):
            target = default_joint_pos + action_scale * action
        """
        return self._default_joint_pos + self._action_scale * action
