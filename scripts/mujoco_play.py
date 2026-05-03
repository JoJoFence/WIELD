#!/usr/bin/env python3
"""Deploy a trained G1 whole-body reach policy in MuJoCo.

Sim-to-real sanity check. Loads the RSL-RL checkpoint, runs the actor against
the full 29-DoF-with-hand MuJoCo model, and renders interactively. Matches the
Isaac Lab observation pipeline (130-D, pelvis-frame EE + targets) and PD
control structure (implicit damping via dof_damping, explicit kp in ctrl).

Differences vs. the upper-body stack's MuJoCo deploy that you should know:
- Floor collision stays ON (legs must stand on it).
- Base is free; obs includes base_lin_vel, base_ang_vel, projected_gravity
  in pelvis frame.
- Arm kp is 3000 (vs. 200-300 for upper body). Explicit-PD stability requires
  dt ≈ 1e-4: kp*dt²/I = 3000 * 1e-8 / 5.48e-5 ≈ 0.55 (<2, stable).
  With dt=0.0005 we'd get 13.7 — divergent oscillation. Hence decimation=200.
- No wrist clamping: whole-body obs includes ee orientation error, so wrists
  don't run to joint limits the way the upper-body policy did.

Usage:
    python scripts/mujoco_play.py                         # latest checkpoint
    python scripts/mujoco_play.py --checkpoint path/to/model_5997.pt
    python scripts/mujoco_play.py --hold_default          # no policy, hold default pose
    python scripts/mujoco_play.py --no_targets            # fixed initial targets, no resample
"""

import argparse
import os
import re
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import torch


# ----------------------------------------------------------------------------
# Constants — mirror the training env
# ----------------------------------------------------------------------------

# Joint order MUST match Isaac Lab's `articulation.joint_names`. That order is
# BFS over the USD tree (joints grouped by tree depth), NOT the SDK/limb order
# you'd write the cfg in. Verified by running scripts/dump_reference_obs.py.
# If this order is off, every obs slice involving joints, and every action
# output, goes to the wrong joint — robot falls within 25 policy steps.
CONTROLLED_JOINT_NAMES = [
    # depth 1: pelvis children
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
    # depth 2
    "left_hip_roll_joint", "right_hip_roll_joint", "waist_roll_joint",
    # depth 3
    "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_pitch_joint",
    # depth 4
    "left_knee_joint", "right_knee_joint",
    "left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
    # depth 5
    "left_ankle_pitch_joint", "right_ankle_pitch_joint",
    "left_shoulder_roll_joint", "right_shoulder_roll_joint",
    # depth 6
    "left_ankle_roll_joint", "right_ankle_roll_joint",
    "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
    # depth 7
    "left_elbow_joint", "right_elbow_joint",
    # depth 8
    "left_wrist_roll_joint", "right_wrist_roll_joint",
    # depth 9
    "left_wrist_pitch_joint", "right_wrist_pitch_joint",
    # depth 10
    "left_wrist_yaw_joint", "right_wrist_yaw_joint",
]
N_DOF = len(CONTROLLED_JOINT_NAMES)  # 29


def _build_default_pose():
    """Match G1_WHOLE_BODY_CFG.init_state.joint_pos (hip_pitch=-0.10, knee=0.30,
    ankle_pitch=-0.20, rest=0)."""
    d = np.zeros(N_DOF)
    for i, name in enumerate(CONTROLLED_JOINT_NAMES):
        if "hip_pitch" in name:
            d[i] = -0.10
        elif "knee" in name:
            d[i] = 0.30
        elif "ankle_pitch" in name:
            d[i] = -0.20
    return d


DEFAULT_POSITIONS = _build_default_pose()


def _build_gains():
    """Match the actuator groups in G1_WHOLE_BODY_CFG. kp is applied explicitly
    in the ctrl loop; kd is set into model.dof_damping (implicit, stable)."""
    kp = np.zeros(N_DOF)
    kd = np.zeros(N_DOF)
    eff = np.zeros(N_DOF)
    for i, name in enumerate(CONTROLLED_JOINT_NAMES):
        # Legs (hip yaw/roll/pitch)
        if any(k in name for k in ("hip_yaw", "hip_roll", "hip_pitch")):
            kp[i], kd[i], eff[i] = 100.0, 2.5, 88.0
        elif "knee" in name:
            kp[i], kd[i], eff[i] = 200.0, 5.0, 139.0
        # Feet
        elif "ankle_pitch" in name:
            kp[i], kd[i], eff[i] = 20.0, 0.2, 50.0
        elif "ankle_roll" in name:
            kp[i], kd[i], eff[i] = 20.0, 0.1, 50.0
        # Waist
        elif "waist_yaw" in name:
            kp[i], kd[i], eff[i] = 5000.0, 5.0, 88.0
        elif "waist_roll" in name or "waist_pitch" in name:
            kp[i], kd[i], eff[i] = 5000.0, 5.0, 50.0
        # Arms — shoulder/elbow both have effort_limit=25
        elif "shoulder" in name or "elbow" in name:
            kp[i], kd[i], eff[i] = 3000.0, 10.0, 25.0
        # Wrists — roll is 25, pitch/yaw are 5 (effort limit from XML)
        elif "wrist_roll" in name:
            kp[i], kd[i], eff[i] = 3000.0, 10.0, 25.0
        elif "wrist_pitch" in name or "wrist_yaw" in name:
            kp[i], kd[i], eff[i] = 3000.0, 10.0, 5.0
        else:
            raise RuntimeError(f"Unassigned joint: {name}")
    return kp, kd, eff


PD_KP, PD_KD, EFFORT_LIMIT = _build_gains()

# Hand DoFs are actuated (held at 0 with light PD) but NOT in the policy
# action space — matches training cfg's `hands` actuator group (kp=20, kd=2).
HAND_KP, HAND_KD, HAND_EFFORT = 20.0, 2.0, 2.0

# Training action scale
ACTION_SCALE = 0.25

# Physics: dt=1e-4 is required by explicit-PD stability under arm kp=3000.
# See module docstring.
SIM_DT = 0.0001
DECIMATION = 200       # 0.0001 × 200 = 0.02s → 50Hz policy rate
POLICY_DT = SIM_DT * DECIMATION

# Frames. The Isaac Lab USD exposes `left_hand_palm_link` as a rigid body
# and the env reads `body_pos_w[palm_id]`. The MuJoCo XML attaches the palm
# as a geom offset from `{side}_wrist_yaw_link` (pos="0.0415 ±0.003 0") —
# not a separate body. We read wrist pose + apply offset to match USD palm.
PELVIS_BODY = "pelvis"
LEFT_WRIST_BODY = "left_wrist_yaw_link"
RIGHT_WRIST_BODY = "right_wrist_yaw_link"
LEFT_PALM_OFFSET = np.array([0.0415, 0.003, 0.0])
RIGHT_PALM_OFFSET = np.array([0.0415, -0.003, 0.0])

# Target sampling ranges — match v6 CommandsCfg.
TARGET_X = (0.15, 0.45)
TARGET_Y_ABS = (0.05, 0.30)
TARGET_Z = (0.05, 0.50)
TARGET_RPY = (-0.5, 0.5)  # each of roll/pitch/yaw
TARGET_RESAMPLE_S = 5.0


# ----------------------------------------------------------------------------
# Quaternion helpers (MuJoCo convention: [w, x, y, z])
# ----------------------------------------------------------------------------

def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])


def quat_rotate(q, v):
    """Rotate 3-vector v by quaternion q."""
    qv = np.array([0.0, v[0], v[1], v[2]])
    return quat_mul(quat_mul(q, qv), quat_conj(q))[1:4]


def quat_rotate_inverse(q, v):
    """Rotate 3-vector v by conjugate(q)."""
    return quat_rotate(quat_conj(q), v)


def euler_to_quat(roll, pitch, yaw):
    """XYZ intrinsic Euler → [w,x,y,z] (matches IsaacLab's UniformPoseCommand)."""
    cr, sr = np.cos(roll/2),  np.sin(roll/2)
    cp, sp = np.cos(pitch/2), np.sin(pitch/2)
    cy, sy = np.cos(yaw/2),   np.sin(yaw/2)
    return np.array([
        cr*cp*cy + sr*sp*sy,
        sr*cp*cy - cr*sp*sy,
        cr*sp*cy + sr*cp*sy,
        cr*cp*sy - sr*sp*cy,
    ])


# ----------------------------------------------------------------------------
# Policy loading — strips the RSL-RL actor out of the checkpoint
# ----------------------------------------------------------------------------

def load_actor(checkpoint_path: str):
    """Return (policy_module, obs_mean, obs_std, input_dim)."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt

    # Discover actor MLP dims from state-dict keys (Linear at indices 0,2,4,6,...)
    actor_keys = sorted(
        int(k.split(".")[1]) for k in state.keys()
        if k.startswith("actor.") and k.endswith(".weight")
    )
    layers = [(state[f"actor.{i}.weight"].shape[1], state[f"actor.{i}.weight"].shape[0])
              for i in actor_keys]
    input_dim = layers[0][0]

    modules = []
    for idx, (in_d, out_d) in enumerate(layers):
        modules.append(torch.nn.Linear(in_d, out_d))
        if idx < len(layers) - 1:
            modules.append(torch.nn.ELU())
    policy = torch.nn.Sequential(*modules)

    new_state = {}
    # seq indices are 0,2,4,6,... (ELU slots in between)
    for seq_idx, actor_idx in enumerate(actor_keys):
        new_state[f"{2*seq_idx}.weight"] = state[f"actor.{actor_idx}.weight"]
        new_state[f"{2*seq_idx}.bias"] = state[f"actor.{actor_idx}.bias"]
    policy.load_state_dict(new_state)
    policy.eval()

    # Observation normalizer — RSL-RL stores empirical mean/std.
    if "actor_obs_normalizer._mean" in state:
        obs_mean = state["actor_obs_normalizer._mean"].numpy().flatten()
        obs_std = state["actor_obs_normalizer._std"].numpy().flatten()
    else:
        print("[deploy] WARNING: no obs normalizer in checkpoint; using identity", flush=True)
        obs_mean = np.zeros(input_dim)
        obs_std = np.ones(input_dim)
    return policy, obs_mean, obs_std, input_dim


# ----------------------------------------------------------------------------
# Deployer
# ----------------------------------------------------------------------------

class Deployer:
    def __init__(self, mjcf_path: str, checkpoint_path: str):
        print(f"[deploy] MuJoCo model: {mjcf_path}", flush=True)
        self.model = mujoco.MjModel.from_xml_path(mjcf_path)
        self.data = mujoco.MjData(self.model)

        # Physics settings — see module docstring for stability analysis.
        self.model.opt.timestep = SIM_DT
        self.model.opt.integrator = 3  # mjINT_IMPLICITFAST

        # Map policy joints → MuJoCo addrs / actuator ids
        self.qpos_addrs = np.zeros(N_DOF, dtype=np.int32)
        self.qvel_addrs = np.zeros(N_DOF, dtype=np.int32)
        self.actuator_ids = np.zeros(N_DOF, dtype=np.int32)
        for i, name in enumerate(CONTROLLED_JOINT_NAMES):
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if jid < 0 or aid < 0:
                raise RuntimeError(f"Missing joint/actuator in model: {name} (jid={jid}, aid={aid})")
            self.qpos_addrs[i] = self.model.jnt_qposadr[jid]
            self.qvel_addrs[i] = self.model.jnt_dofadr[jid]
            self.actuator_ids[i] = aid

        # Hand DoFs: all actuators NOT in the policy set — held at 0 with light PD.
        hand_qpos, hand_qvel, hand_aid = [], [], []
        controlled_set = set(CONTROLLED_JOINT_NAMES)
        for aid in range(self.model.nu):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid)
            if name in controlled_set:
                continue
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                continue
            hand_qpos.append(self.model.jnt_qposadr[jid])
            hand_qvel.append(self.model.jnt_dofadr[jid])
            hand_aid.append(aid)
        self.hand_qpos = np.array(hand_qpos, dtype=np.int32)
        self.hand_qvel = np.array(hand_qvel, dtype=np.int32)
        self.hand_aid = np.array(hand_aid, dtype=np.int32)
        print(f"[deploy] controlled DoFs: {N_DOF}  hand DoFs: {len(self.hand_aid)}", flush=True)

        # Body IDs
        self.pelvis_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, PELVIS_BODY)
        self.left_wrist_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, LEFT_WRIST_BODY)
        self.right_wrist_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, RIGHT_WRIST_BODY)
        if self.pelvis_id < 0 or self.left_wrist_id < 0 or self.right_wrist_id < 0:
            raise RuntimeError("Could not find pelvis / wrist bodies")

        # Install kd as implicit damping (stable at any dt)
        for i, addr in enumerate(self.qvel_addrs):
            self.model.dof_damping[addr] = PD_KD[i]
        for addr in self.hand_qvel:
            self.model.dof_damping[addr] = HAND_KD

        # Load policy
        self.policy, self.obs_mean, self.obs_std, obs_dim = load_actor(checkpoint_path)
        print(f"[deploy] policy input dim: {obs_dim}", flush=True)
        if obs_dim != 130:
            raise RuntimeError(f"Expected 130-D obs, got {obs_dim}. Has the env cfg changed?")

        # State
        self.last_action = np.zeros(N_DOF)
        self.joint_targets = DEFAULT_POSITIONS.copy()
        self.left_target = self._initial_target(+1)
        self.right_target = self._initial_target(-1)
        self.last_resample_sim = -TARGET_RESAMPLE_S  # force immediate first sample
        self.fixed_targets = False
        self.mild = False

    # ----- helpers -----

    def _initial_target(self, y_sign):
        """Mid-workspace pose, identity orientation."""
        return np.array([
            0.30,                 # x mid
            y_sign * 0.175,       # y mid
            0.275,                # z mid
            1.0, 0.0, 0.0, 0.0,   # identity quat in pelvis frame
        ])

    def _sample_target(self, y_sign):
        xr, yr, zr, rr = TARGET_X, TARGET_Y_ABS, TARGET_Z, TARGET_RPY
        if self.mild:
            # Inner half of each range — avoids extreme-corner targets that
            # exercise workspace boundaries. Narrows ranges by 50% on each axis.
            def _shrink(lo, hi, frac=0.5):
                mid = 0.5 * (lo + hi)
                half = 0.5 * (hi - lo) * frac
                return (mid - half, mid + half)
            xr, yr, zr = _shrink(*TARGET_X), _shrink(*TARGET_Y_ABS), _shrink(*TARGET_Z)
            rr = _shrink(*TARGET_RPY)
        pos = np.array([
            np.random.uniform(*xr),
            y_sign * np.random.uniform(*yr),
            np.random.uniform(*zr),
        ])
        rpy = np.random.uniform(rr[0], rr[1], size=3)
        return np.concatenate([pos, euler_to_quat(*rpy)])

    def _body_vel_world(self, body_id):
        """Return (angular_w, linear_w) — vel in world frame."""
        v = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data,
                                 mujoco.mjtObj.mjOBJ_BODY, body_id, v, 0)
        # flg=0 returns local frame (per upper-body script's verified comment).
        rot = self.data.xmat[body_id].reshape(3, 3)
        return rot @ v[0:3], rot @ v[3:6]

    def _palm_pose_world(self, wrist_id: int, offset: np.ndarray):
        """Palm pose in world frame = wrist pose composed with a rigid offset.

        The palm is a geom on the wrist_yaw_link, not its own body — so palm
        orientation == wrist orientation, and palm position is the wrist
        position plus a rotated offset.
        """
        w_pos = self.data.xpos[wrist_id]
        w_rot = self.data.xmat[wrist_id].reshape(3, 3)
        w_quat = self.data.xquat[wrist_id]
        palm_pos = w_pos + w_rot @ offset
        return palm_pos, w_quat  # (palm_pos_w, palm_quat_w)

    def _palm_lin_vel_world(self, wrist_id: int, offset: np.ndarray):
        """Linear velocity of the palm point = v_wrist + ω × (R · offset)."""
        ang_w, lin_w = self._body_vel_world(wrist_id)
        w_rot = self.data.xmat[wrist_id].reshape(3, 3)
        r = w_rot @ offset
        return lin_w + np.cross(ang_w, r)

    def _joint_pos(self):
        return self.data.qpos[self.qpos_addrs]

    def _joint_vel(self):
        return self.data.qvel[self.qvel_addrs]

    # ----- obs / action / control -----

    def build_obs(self):
        """Construct 130-D observation matching reach_env_cfg.ObservationsCfg.PolicyCfg."""
        joint_pos_rel = self._joint_pos() - DEFAULT_POSITIONS         # 29
        joint_vel = self._joint_vel()                                 # 29 (rel == abs: default vel=0)

        pelvis_pos_w = self.data.xpos[self.pelvis_id]
        pelvis_quat_w = self.data.xquat[self.pelvis_id]
        pelvis_ang_w, pelvis_lin_w = self._body_vel_world(self.pelvis_id)
        pelvis_lin_b = quat_rotate_inverse(pelvis_quat_w, pelvis_lin_w)   # 3
        pelvis_ang_b = quat_rotate_inverse(pelvis_quat_w, pelvis_ang_w)   # 3
        gravity_w = np.array([0.0, 0.0, -1.0])
        projected_gravity = quat_rotate_inverse(pelvis_quat_w, gravity_w) # 3

        # Palm pose in pelvis frame (palm = wrist_yaw_link pose + offset)
        l_ee_pos_w, l_ee_quat_w = self._palm_pose_world(self.left_wrist_id, LEFT_PALM_OFFSET)
        l_ee_pos_b = quat_rotate_inverse(pelvis_quat_w, l_ee_pos_w - pelvis_pos_w)    # 3
        l_ee_quat_b = quat_mul(quat_conj(pelvis_quat_w), l_ee_quat_w)                 # 4
        l_ee_lin_w = self._palm_lin_vel_world(self.left_wrist_id, LEFT_PALM_OFFSET)
        l_ee_lin_b = quat_rotate_inverse(pelvis_quat_w, l_ee_lin_w - pelvis_lin_w)    # 3

        r_ee_pos_w, r_ee_quat_w = self._palm_pose_world(self.right_wrist_id, RIGHT_PALM_OFFSET)
        r_ee_pos_b = quat_rotate_inverse(pelvis_quat_w, r_ee_pos_w - pelvis_pos_w)
        r_ee_quat_b = quat_mul(quat_conj(pelvis_quat_w), r_ee_quat_w)
        r_ee_lin_w = self._palm_lin_vel_world(self.right_wrist_id, RIGHT_PALM_OFFSET)
        r_ee_lin_b = quat_rotate_inverse(pelvis_quat_w, r_ee_lin_w - pelvis_lin_w)

        obs = np.concatenate([
            joint_pos_rel,         # 29
            joint_vel,             # 29
            pelvis_lin_b,          # 3
            pelvis_ang_b,          # 3
            projected_gravity,     # 3
            self.left_target,      # 7
            self.right_target,     # 7
            l_ee_pos_b,            # 3
            l_ee_quat_b,           # 4
            l_ee_lin_b,            # 3
            r_ee_pos_b,            # 3
            r_ee_quat_b,           # 4
            r_ee_lin_b,            # 3
            self.last_action,      # 29
        ])
        assert obs.shape[0] == 130, f"obs dim mismatch: {obs.shape[0]}"
        return obs

    def run_policy(self, obs):
        norm = np.clip((obs - self.obs_mean) / (self.obs_std + 1e-8), -5.0, 5.0)
        with torch.no_grad():
            t = torch.from_numpy(norm).float().unsqueeze(0)
            a = self.policy(t).squeeze(0).numpy()
        return np.clip(a, -100.0, 100.0)

    def apply_ctrl(self):
        """Set ctrl torques via explicit kp on controlled DoFs, light PD on hands."""
        qpos = self._joint_pos()
        torque = np.clip(PD_KP * (self.joint_targets - qpos), -EFFORT_LIMIT, EFFORT_LIMIT)
        for i, aid in enumerate(self.actuator_ids):
            self.data.ctrl[aid] = torque[i]
        # Hands held at 0
        hand_qpos = self.data.qpos[self.hand_qpos]
        hand_tq = np.clip(HAND_KP * (0.0 - hand_qpos), -HAND_EFFORT, HAND_EFFORT)
        for i, aid in enumerate(self.hand_aid):
            self.data.ctrl[aid] = hand_tq[i]

    # ----- episode control -----

    def reset(self):
        """Put the robot at the training init state and let PD settle."""
        mujoco.mj_resetData(self.model, self.data)

        # Free joint: [x, y, z, qw, qx, qy, qz]. Match the training spawn
        # quat (0.7071, 0, 0, 0.7071) = +90° Z rotation. In the USD the pelvis
        # local frame has +x = anatomical right, +y = anatomical forward —
        # without this rotation, MuJoCo's native +x-forward pelvis frame gets
        # fed to a policy that expects +y-forward targets and the policy
        # produces wild corrections (waist_pitch > 5, immediate fall).
        self.data.qpos[0:3] = [0.0, 0.0, 0.75]
        self.data.qpos[3:7] = [0.7071, 0.0, 0.0, 0.7071]

        for i, addr in enumerate(self.qpos_addrs):
            self.data.qpos[addr] = DEFAULT_POSITIONS[i]
        self.data.qvel[:] = 0.0

        mujoco.mj_forward(self.model, self.data)

        # No settling. Soft ankle PD (kp=20) droops ~10° over 0.5s — that drives
        # projected_gravity ~3σ OOD of what the policy saw at training reset
        # (pose_range pitch ±0.05 rad = ±3°). Training reset gives joints a
        # small perturbation from default at t=0, then the policy takes over.
        # We match that: joints at default, velocities zero, policy commands
        # from step 0.
        self.joint_targets = DEFAULT_POSITIONS.copy()
        self.last_action = np.zeros(N_DOF)
        self.last_resample_sim = -TARGET_RESAMPLE_S
        print(f"[deploy] init. pelvis_z={self.data.xpos[self.pelvis_id][2]:.3f}", flush=True)

    def step(self, sim_time, hold_default: bool = False):
        # Target resampling
        if not self.fixed_targets and sim_time - self.last_resample_sim >= TARGET_RESAMPLE_S:
            self.left_target = self._sample_target(+1)
            self.right_target = self._sample_target(-1)
            self.last_resample_sim = sim_time
            print(f"[deploy] [{sim_time:5.1f}s] new targets  "
                  f"L={self.left_target[:3].round(3)}  R={self.right_target[:3].round(3)}",
                  flush=True)

        if hold_default:
            self.joint_targets = DEFAULT_POSITIONS.copy()
        else:
            obs = self.build_obs()
            action = self.run_policy(obs)
            self.last_action = action
            self.joint_targets = DEFAULT_POSITIONS + action * ACTION_SCALE

        for _ in range(DECIMATION):
            self.apply_ctrl()
            mujoco.mj_step(self.model, self.data)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def _find_latest_checkpoint(run_dir_arg: str | None):
    base = Path("logs/rsl_rl/g1_whole_body_reach")
    if not base.is_dir():
        return None
    if run_dir_arg:
        run = base / run_dir_arg
    else:
        runs = sorted((d for d in base.iterdir() if d.is_dir()), key=lambda d: d.stat().st_mtime)
        run = runs[-1] if runs else None
    if run is None or not run.is_dir():
        return None
    models = sorted(run.glob("model_*.pt"),
                    key=lambda p: int(re.findall(r"\d+", p.stem)[0]))
    return str(models[-1]) if models else None


def main():
    parser = argparse.ArgumentParser(description="Deploy G1 whole-body reach policy in MuJoCo.")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--run_dir", type=str, default=None,
                        help="Run subdir under logs/rsl_rl/g1_whole_body_reach/ (default: latest).")
    parser.add_argument("--mjcf", type=str,
                        default="/home/jonas/g1_env/unitree_ros/robots/g1_description/g1_29dof_with_hand.xml")
    parser.add_argument("--hold_default", action="store_true",
                        help="Skip policy; PD-hold the default pose. Use to check physics/gains.")
    parser.add_argument("--no_targets", action="store_true",
                        help="Fixed mid-workspace targets, no resampling.")
    parser.add_argument("--mild_targets", action="store_true",
                        help="Sample targets from the inner half of the workspace "
                             "(~50%% of training range in each axis). Use to isolate "
                             "edge-of-workspace fragility vs. mass/contact gap.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--headless", action="store_true",
                        help="Run N steps without the viewer — smoke test for physics/obs.")
    parser.add_argument("--headless_steps", type=int, default=500,
                        help="Control steps to run in headless mode (default 500 = 10s sim).")
    args = parser.parse_args()

    np.random.seed(args.seed)

    ckpt = args.checkpoint or _find_latest_checkpoint(args.run_dir)
    if ckpt is None and not args.hold_default:
        raise SystemExit("No checkpoint found; pass --checkpoint or --hold_default")
    if args.hold_default:
        # Still need a checkpoint to init Deployer's policy loader; use latest, won't be called.
        ckpt = ckpt or _find_latest_checkpoint(None) or ""
        if not os.path.isfile(ckpt):
            raise SystemExit("--hold_default still needs a checkpoint to exist for init")

    if not os.path.isfile(args.mjcf):
        raise SystemExit(f"MJCF not found: {args.mjcf}")

    print(f"[deploy] checkpoint: {ckpt}", flush=True)
    dep = Deployer(args.mjcf, ckpt)
    dep.fixed_targets = args.no_targets
    dep.mild = args.mild_targets
    dep.reset()

    print(f"\n[deploy] running  (sim_dt={SIM_DT}, decimation={DECIMATION}, "
          f"policy_dt={POLICY_DT*1000:.1f}ms)", flush=True)

    sim_time = 0.0
    step_count = 0

    def _status_line():
        pelvis_z = dep.data.xpos[dep.pelvis_id][2]
        pelvis_quat = dep.data.xquat[dep.pelvis_id]
        gvec = quat_rotate_inverse(pelvis_quat, np.array([0, 0, -1.0]))
        tilt_deg = np.degrees(np.arccos(np.clip(-gvec[2], -1.0, 1.0)))
        l_ee_w, _ = dep._palm_pose_world(dep.left_wrist_id, LEFT_PALM_OFFSET)
        r_ee_w, _ = dep._palm_pose_world(dep.right_wrist_id, RIGHT_PALM_OFFSET)
        l_ee_b = quat_rotate_inverse(pelvis_quat, l_ee_w - dep.data.xpos[dep.pelvis_id])
        r_ee_b = quat_rotate_inverse(pelvis_quat, r_ee_w - dep.data.xpos[dep.pelvis_id])
        l_err = np.linalg.norm(l_ee_b - dep.left_target[:3]) * 100
        r_err = np.linalg.norm(r_ee_b - dep.right_target[:3]) * 100
        act_max = np.abs(dep.last_action).max()
        return (f"[{sim_time:5.1f}s]  pelvis_z={pelvis_z:.3f}  tilt={tilt_deg:4.1f}°  "
                f"L_err={l_err:4.1f}cm  R_err={r_err:4.1f}cm  act_max={act_max:4.2f}")

    if args.headless:
        print(f"[deploy] headless smoke test: {args.headless_steps} steps "
              f"({args.headless_steps * POLICY_DT:.1f}s sim)", flush=True)
        # Dump absolute palm geometry so we can verify against Isaac Lab
        pelvis_pos = dep.data.xpos[dep.pelvis_id]
        pelvis_quat = dep.data.xquat[dep.pelvis_id]
        l_palm_w, l_palm_q = dep._palm_pose_world(dep.left_wrist_id, LEFT_PALM_OFFSET)
        r_palm_w, r_palm_q = dep._palm_pose_world(dep.right_wrist_id, RIGHT_PALM_OFFSET)
        l_palm_b = quat_rotate_inverse(pelvis_quat, l_palm_w - pelvis_pos)
        r_palm_b = quat_rotate_inverse(pelvis_quat, r_palm_w - pelvis_pos)
        print("[debug] geometry at t=0:", flush=True)
        print(f"  pelvis_w = {pelvis_pos.round(3)}  pelvis_quat_w = {pelvis_quat.round(3)}", flush=True)
        print(f"  L_palm_w = {l_palm_w.round(3)}  L_palm_b = {l_palm_b.round(3)}", flush=True)
        print(f"  R_palm_w = {r_palm_w.round(3)}  R_palm_b = {r_palm_b.round(3)}", flush=True)
        # Pre-step: dump obs vs normalizer stats so we can see layout mismatches.
        obs0 = dep.build_obs()
        act0 = dep.run_policy(obs0)
        print("\n[debug] first-step policy action per joint (before apply):", flush=True)
        for i, name in enumerate(CONTROLLED_JOINT_NAMES):
            if abs(act0[i]) > 0.5:
                print(f"  [{i:2d}] {name:<30}  a={act0[i]:+.3f}", flush=True)
        norm0 = (obs0 - dep.obs_mean) / (dep.obs_std + 1e-8)
        print("\n[debug] obs vs learned normalizer (per-slice):", flush=True)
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
        for name, s, e in slices:
            o = obs0[s:e]
            m = dep.obs_mean[s:e]
            nrm = norm0[s:e]
            print(f"  {name:<16} obs µ={o.mean():+.2f} σ={o.std():.2f}  "
                  f"learned_µ={m.mean():+.2f} σ={dep.obs_std[s:e].mean():.2f}  "
                  f"|norm|_max={np.abs(nrm).max():.2f}", flush=True)
        print()
        for step_count in range(args.headless_steps):
            dep.step(sim_time, hold_default=args.hold_default)
            sim_time += POLICY_DT
            if step_count % 25 == 0 or step_count == args.headless_steps - 1:
                print(_status_line(), flush=True)
            # Bail out if the robot fell (pelvis below 0.3m)
            if dep.data.xpos[dep.pelvis_id][2] < 0.3:
                print(f"[deploy] ABORT: pelvis fell below 0.3m at t={sim_time:.2f}s", flush=True)
                break
        return

    with mujoco.viewer.launch_passive(dep.model, dep.data) as viewer:
        while viewer.is_running():
            wall_start = time.time()

            dep.step(sim_time, hold_default=args.hold_default)
            sim_time += POLICY_DT
            step_count += 1

            viewer.sync()

            if step_count % 25 == 0:
                print(_status_line(), flush=True)

            # Real-time sync
            elapsed = time.time() - wall_start
            sleep = POLICY_DT - elapsed
            if sleep > 0:
                time.sleep(sleep)


if __name__ == "__main__":
    main()
