"""ONNX lower-body balance policy + obs normalizer.

Loads artifacts produced by `scripts/export_balance_policy.py`:
  actor.onnx       — Sequential MLP (410 -> 15)
  normalizer.npz   — mean / std for the 410-D obs
  metadata.yaml    — joint order, default joint pos, action scale,
                     history length, obs layout

Usage:
    runner = LowerBodyPolicyRunner.from_dir("deploy_artifacts/lower_body_v1")
    obs = balance_obs_builder.build(...)  # (410,)
    raw = runner.act(obs)                  # (15,) raw policy action
    targets = runner.action_to_joint_targets(raw)  # (15,) joint targets
                                                   # in leg+waist BFS order

The leg+waist BFS order returned by `joint_order_bfs` matches the first
15 entries of `SDK_BODY_JOINT_NAMES` in `robot_bridge.py`. The deploy
composition splices these into the full 29-DoF target vector at indices
[0:15], with the arm policy filling [15:29].
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np


@dataclass
class LowerBodyPolicyMetadata:
    obs_dim: int             # full history-stacked obs (410 for history=5)
    per_frame_obs_dim: int   # un-stacked (82)
    history_length: int      # 5
    action_dim: int          # 15 (legs + waist)
    action_scale: float      # 0.25 — JointPositionAction scale at training
    use_default_offset: bool
    joint_order_bfs: list[str]                # 15 legs+waist joints
    default_joint_pos_bfs: np.ndarray         # (15,)
    obs_layout_per_frame: list[dict]          # per-term (name, start, end, scale)
    source_checkpoint: str
    source_iter: int


def _load_metadata(path: str) -> LowerBodyPolicyMetadata:
    import yaml
    with open(path) as f:
        d = yaml.safe_load(f)
    return LowerBodyPolicyMetadata(
        obs_dim=int(d["obs_dim"]),
        per_frame_obs_dim=int(d["per_frame_obs_dim"]),
        history_length=int(d["history_length"]),
        action_dim=int(d["action_dim"]),
        action_scale=float(d["action_scale"]),
        use_default_offset=bool(d["use_default_offset"]),
        joint_order_bfs=list(d["joint_order_bfs"]),
        default_joint_pos_bfs=np.asarray(d["default_joint_pos_bfs"], dtype=np.float32),
        obs_layout_per_frame=list(d["obs_layout_per_frame"]),
        source_checkpoint=str(d["source_checkpoint"]),
        source_iter=int(d["source_iter"]),
    )


class LowerBodyPolicyRunner:
    """Wraps ONNX inference on the lower-body actor + obs normalization.

    The obs is the FULL history-stacked vector (e.g., 410-D for history=5).
    Building it is the obs builder's job; this class just normalizes and
    runs forward pass.
    """

    def __init__(
        self,
        actor_onnx_path: str,
        normalizer_npz_path: str,
        metadata: LowerBodyPolicyMetadata,
        providers: list[str] | None = None,
    ):
        import onnxruntime as ort

        self.metadata = metadata

        if providers is None:
            available = ort.get_available_providers()
            if "CUDAExecutionProvider" in available:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            else:
                providers = ["CPUExecutionProvider"]

        self._sess = ort.InferenceSession(actor_onnx_path, providers=providers)
        self._input_name = self._sess.get_inputs()[0].name

        norm = np.load(normalizer_npz_path)
        self._norm_mean = norm["mean"].astype(np.float32)
        self._norm_std = np.maximum(norm["std"].astype(np.float32), 1e-6)

        self._action_scale = metadata.action_scale
        self._default_joint_pos = metadata.default_joint_pos_bfs.copy()

    @classmethod
    def from_dir(cls, artifact_dir: str, providers: list[str] | None = None) -> "LowerBodyPolicyRunner":
        actor = os.path.join(artifact_dir, "actor.onnx")
        norm = os.path.join(artifact_dir, "normalizer.npz")
        meta = os.path.join(artifact_dir, "metadata.yaml")
        if not os.path.exists(meta):
            meta = meta.replace(".yaml", ".json")
        return cls(actor, norm, _load_metadata(meta), providers=providers)

    @property
    def obs_dim(self) -> int:
        return self.metadata.obs_dim

    @property
    def action_dim(self) -> int:
        return self.metadata.action_dim

    @property
    def history_length(self) -> int:
        return self.metadata.history_length

    @property
    def joint_order_bfs(self) -> list[str]:
        return self.metadata.joint_order_bfs

    @property
    def default_joint_pos(self) -> np.ndarray:
        return self._default_joint_pos

    def act(self, obs: np.ndarray) -> np.ndarray:
        """Run the policy. `obs` is (obs_dim,) or (B, obs_dim). Returns the
        raw action (un-scaled) with matching batch shape."""
        obs = np.asarray(obs, dtype=np.float32)
        squeeze = obs.ndim == 1
        if squeeze:
            obs = obs[None, :]
        normed = (obs - self._norm_mean) / self._norm_std
        action = self._sess.run(None, {self._input_name: normed})[0]
        if squeeze:
            action = action[0]
        return action

    def action_to_joint_targets(self, action: np.ndarray) -> np.ndarray:
        """Convert raw policy action to absolute leg+waist joint targets.

        Reproduces unitree_rl_lab's JointPositionActionCfg(scale=0.25,
        use_default_offset=True):  target = default + 0.25 * action.
        """
        return self._default_joint_pos + self._action_scale * action
