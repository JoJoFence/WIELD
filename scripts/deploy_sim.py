#!/usr/bin/env python3
"""Closed-loop MuJoCo deploy of the reach policy + Quest 3 teleop.

This is the dress-rehearsal version of the deploy stack — no real robot,
no IsaacLab. MuJoCo is both the state source and the action sink. Quest
drives the right-hand pose target and grip. The reach policy (loaded as
ONNX) outputs body joint targets each step.

Same demo recording format as scripts/quest_play.py — per-episode .npz
under demos/<run_name>/episode_NNNN.npz.

Episodes:
    Right B  → end + flush demo, recalibrate, start fresh
    Right A  → recalibrate Quest references in place

Usage:
    # Stub Quest, headless, run for 1 episode (sanity check):
    python scripts/deploy_sim.py --stub --no_render --max_episodes 1

    # Real Quest + GUI:
    python scripts/deploy_sim.py
    python scripts/deploy_sim.py --quest_ip 192.168.x.x
"""

import argparse
import os
import sys
import time
from datetime import datetime

import numpy as np

sys.stdout.reconfigure(line_buffering=True)

import mujoco

from g1_deploy import ReachPolicyRunner, SafetyController, SafetyMode, joint_limits_from_mjcf
from g1_deploy.kinematics import G1Kinematics, find_default_mjcf
from g1_deploy.mujoco_sim import G1MujocoSim
from g1_deploy.obs_builder import ReachObsBuilder
from g1_teleop import QuestController, QuestControllerCfg


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--artifacts_dir", type=str, default="deploy_artifacts/reach_v1",
                   help="Dir containing actor.onnx, normalizer.npz, metadata.yaml.")
    p.add_argument("--mjcf", type=str, default=None,
                   help="MJCF path. Default: in-repo G1 model.")
    p.add_argument("--decimation", type=int, default=4,
                   help="Physics steps per policy step (default 4 → 50 Hz policy at 200 Hz sim).")
    p.add_argument("--stub", action="store_true",
                   help="Use stubbed Quest (no device).")
    p.add_argument("--quest_ip", type=str, default=None)
    p.add_argument("--position_scale", type=float, default=1.0,
                   help="Hand motion → robot palm motion scale. 1.0 = 1 m hand → 1 m "
                        "robot palm. Lower for finer control, higher for coarser. The "
                        "workspace clamp inside QuestController prevents large motions "
                        "from overshooting the trained reach envelope, so 1.0 is safe.")
    p.add_argument("--headset_orientation", type=str, default="facing_operator",
                   choices=["on_head", "facing_operator"],
                   help="'on_head' = wearing headset OR headset on desk pointing same "
                        "direction as you. 'facing_operator' = headset on desk pointing "
                        "AT you (proximity-sensor-taped setup). Picking the wrong one "
                        "mirror-flips x and z axes and causes wild arm motion.")
    p.add_argument("--episode_length_s", type=float, default=10.0,
                   help="Auto-end episode after this many seconds.")
    p.add_argument("--max_episodes", type=int, default=0,
                   help="Stop after recording this many episodes (0 = run forever).")
    p.add_argument("--demo_dir", type=str, default="demos")
    p.add_argument("--run_name", type=str, default=None)
    p.add_argument("--no_record", action="store_true")
    p.add_argument("--no_render", action="store_true",
                   help="Skip the MuJoCo viewer (headless).")
    p.add_argument("--policy_provider", type=str, default="auto",
                   choices=["auto", "cpu", "cuda"])
    # Safety knobs
    p.add_argument("--max_delta_per_step", type=float, default=0.15,
                   help="Max joint target change per 20 ms step (rad).")
    p.add_argument("--safe_range_factor", type=float, default=0.95,
                   help="Shrink each joint's safe range to this fraction of MJCF jnt_range.")
    p.add_argument("--estop_ramp_s", type=float, default=3.0,
                   help="Seconds to ramp from current pose to default on hard e-stop.")
    p.add_argument("--watchdog_miss_threshold", type=int, default=10,
                   help="Trigger e-stop after this many consecutive missed step deadlines.")
    # Hierarchical mode — overlay separately-trained lower-body balance policy.
    p.add_argument("--hierarchical", action="store_true",
                   help="Run a lower-body balance policy on legs+waist while "
                        "the arm reach policy drives the arms.")
    p.add_argument("--lower_artifacts_dir", type=str,
                   default="deploy_artifacts/lower_body_v1")
    p.add_argument("--hold_arms", action="store_true",
                   help="Diagnostic for hierarchical mode: hold arm targets at "
                        "the lower-body policy's expected arm default instead "
                        "of running the reach policy. Bypasses Quest tracking "
                        "of the arms but isolates whether the balance policy "
                        "can stand when arms are exactly where it was trained "
                        "to see them.")
    p.add_argument("--scripted_arms", action="store_true",
                   help="Stress-test the lower-body balance policy by driving "
                        "arms with smooth random sinusoids (like the training "
                        "arm_disturbance) instead of running the reach policy. "
                        "Tests balance against arm motion without needing Quest. "
                        "Overrides --hold_arms.")
    p.add_argument("--arm_sweep_amp", type=float, default=0.5,
                   help="Max amplitude (rad) for --scripted_arms sinusoids. "
                        "Training used 0.25; bump for stress testing.")
    p.add_argument("--arm_sweep_seed", type=int, default=0)
    return p.parse_args()


# --- Quaternion helpers (numpy, wxyz) ------------------------------------

def _quat_mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=q1.dtype)


def _quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=q.dtype)


def _world_to_base_pose(pos_w, quat_w, base_pos_w, base_quat_w):
    """Transform pose from world to base frame."""
    qc = _quat_conj(base_quat_w)
    delta = pos_w - base_pos_w
    # Rotate delta by qc: pos_b = qc * (0, delta) * q
    # Easier: use the explicit formula
    w, x, y, z = qc
    dx, dy, dz = delta
    # qc * (0, delta)
    tw = -x * dx - y * dy - z * dz
    tx = w * dx + y * dz - z * dy
    ty = w * dy + z * dx - x * dz
    tz = w * dz + x * dy - y * dx
    # ... * q (which is conj of qc)
    qw, qx, qy, qz = base_quat_w
    rx = tw * qx + tx * qw + ty * qz - tz * qy
    ry = tw * qy - tx * qz + ty * qw + tz * qx
    rz = tw * qz + tx * qy - ty * qx + tz * qw
    pos_b = np.array([rx, ry, rz], dtype=pos_w.dtype)
    quat_b = _quat_mul(qc, quat_w)
    return pos_b, quat_b


# --- Episode recorder (clone of quest_play's, separate so deploy_sim has
# no IsaacLab dep) ---------------------------------------------------------

class EpisodeRecorder:
    def __init__(self, out_dir):
        self.out_dir = out_dir
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        self.buffers = {}
        self.episode_idx = 0

    def start(self):
        self.buffers = {}

    def append(self, **kwargs):
        for k, v in kwargs.items():
            if hasattr(v, "detach"):
                v = v.detach().cpu().numpy()
            self.buffers.setdefault(k, []).append(np.asarray(v))

    def flush(self):
        if not self.out_dir or not self.buffers:
            return None
        steps = len(next(iter(self.buffers.values())))
        if steps < 5:
            return None
        path = os.path.join(self.out_dir, f"episode_{self.episode_idx:04d}.npz")
        arrays = {k: np.stack(v, axis=0) for k, v in self.buffers.items()}
        np.savez_compressed(path, **arrays)
        self.episode_idx += 1
        return f"{path}  ({steps} steps)"


def _resolve_providers(arg):
    import onnxruntime as ort
    available = ort.get_available_providers()
    if arg == "cpu":
        return ["CPUExecutionProvider"]
    if arg == "cuda":
        if "CUDAExecutionProvider" not in available:
            print("[deploy_sim] CUDA EP not available; falling back to CPU.", flush=True)
            return ["CPUExecutionProvider"]
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return None  # let runner pick


def main():
    args = parse_args()
    mjcf = args.mjcf or find_default_mjcf()

    # ---- Load policy + kinematics + sim + obs ----
    runner = ReachPolicyRunner.from_dir(
        args.artifacts_dir, providers=_resolve_providers(args.policy_provider)
    )
    print(f"[deploy_sim] arm policy: {args.artifacts_dir}", flush=True)
    print(f"[deploy_sim] MJCF:       {mjcf}", flush=True)

    # Optional hierarchical lower-body policy.
    lower_runner = None
    lower_to_full_idx = None
    lower_obs_builder = None
    if args.hierarchical:
        import yaml
        from g1_deploy.lower_body_policy import LowerBodyPolicyRunner
        from g1_deploy.balance_obs_builder import BalanceObsBuilder
        lower_runner = LowerBodyPolicyRunner.from_dir(
            args.lower_artifacts_dir,
            providers=_resolve_providers(args.policy_provider),
        )
        lower_to_full_idx = np.array(
            [runner.joint_order_bfs.index(n) for n in lower_runner.joint_order_bfs],
            dtype=np.int32,
        )
        with open(os.path.join(args.lower_artifacts_dir, "metadata.yaml")) as f:
            _lm = yaml.safe_load(f)
        _arm_names = _lm.get("arm_joint_order_bfs") or []
        _default_arm = np.asarray(
            _lm.get("default_arm_joint_pos_bfs") or [0.0] * 14, dtype=np.float32
        )
        arm_to_full_idx = np.array(
            [runner.joint_order_bfs.index(n) for n in _arm_names], dtype=np.int32,
        )
        lower_obs_builder = BalanceObsBuilder(
            leg_waist_joint_order_bfs=lower_runner.joint_order_bfs,
            arm_joint_order_bfs=_arm_names,
            default_leg_waist_pos_bfs=lower_runner.default_joint_pos,
            default_arm_pos_bfs=_default_arm,
            leg_waist_indices_in_full=lower_to_full_idx,
            arm_indices_in_full=arm_to_full_idx,
        )
        print(f"[deploy_sim] lower-body policy: {args.lower_artifacts_dir}", flush=True)

        # Scripted arm sweep params (used when --scripted_arms is on). One
        # sinusoid per arm joint with random amp/freq/phase, regenerated
        # each episode for variety. ~20% chance of zero amp on a joint
        # (some joints idle so the disturbance is varied).
        _arm_rng = np.random.default_rng(args.arm_sweep_seed)
        _arm_amp = np.zeros(len(arm_to_full_idx), dtype=np.float32)
        _arm_freq = np.ones(len(arm_to_full_idx), dtype=np.float32)
        _arm_phase = np.zeros(len(arm_to_full_idx), dtype=np.float32)

        def _resample_arm_sweep():
            n = len(arm_to_full_idx)
            _arm_amp[:] = _arm_rng.uniform(0.0, args.arm_sweep_amp, size=n)
            _arm_amp[_arm_rng.uniform(0.0, 1.0, size=n) < 0.2] = 0.0
            _arm_freq[:] = _arm_rng.uniform(0.1, 1.0, size=n)
            _arm_phase[:] = _arm_rng.uniform(0.0, 2.0 * np.pi, size=n)

        if args.scripted_arms:
            _resample_arm_sweep()
            print(f"[deploy_sim] --scripted_arms ON: arm targets driven by "
                  f"random sinusoids (max amp={args.arm_sweep_amp:.2f} rad, "
                  f"seed={args.arm_sweep_seed}). Reach policy outputs ignored "
                  f"for arms.", flush=True)
        elif args.hold_arms:
            print("[deploy_sim] --hold_arms ON: arm targets pinned to lower-body "
                  "expected default; reach policy outputs ignored for arms.",
                  flush=True)

    # In hierarchical mode, the reach (whole-body) policy and the lower-body
    # policy disagree on the default leg+waist pose (reach trained around a
    # deep crouch hip=-0.31/knee=0.67/ankle=-0.36; lower-body around a
    # shallower hip=-0.10/knee=0.30/ankle=-0.20). Initializing sim at the
    # reach default would put the lower-body policy 0.2-0.4 rad out of its
    # training distribution on EVERY leg joint at step 0 — it then commands
    # its own default in a single step, causing collapse. Build a merged
    # init pose: arms from reach default, legs+waist from lower-body default.
    if lower_runner is not None:
        init_joint_pos_bfs = runner.default_joint_pos.copy()
        init_joint_pos_bfs[lower_to_full_idx] = lower_runner.default_joint_pos
        # Diagnostic: also init arms at lower-body's expected arm default so
        # there's no startup transient from reach-default → lower-body-default
        # arm pose. Without this, --hold_arms is undermined by a ~50 ms
        # arm-pull-in right at step 0 that can still upset balance.
        if args.hold_arms:
            init_joint_pos_bfs[arm_to_full_idx] = _default_arm
    else:
        init_joint_pos_bfs = runner.default_joint_pos

    sim = G1MujocoSim(
        mjcf_path=mjcf,
        joint_order_bfs=runner.joint_order_bfs,
        default_joint_pos_bfs=init_joint_pos_bfs,
        decimation=args.decimation,
    )
    kin = G1Kinematics(mjcf, joint_order_bfs=runner.joint_order_bfs)
    obs_builder = ReachObsBuilder(
        kinematics=kin,
        default_joint_pos_bfs=runner.default_joint_pos,
        action_dim=runner.action_dim,
    )

    # ---- Quest controller ----
    # Stub mode emits zero analog inputs, which would mean the deadman is
    # never engaged and the robot stays in HOLD. Bypass deadman for stub
    # testing so the pipeline runs end-to-end.
    deadman_threshold = 0.0 if args.stub else 0.5
    quest_cfg = QuestControllerCfg(
        stub=args.stub,
        ip_address=args.quest_ip,
        position_scale=args.position_scale,
        use_right=True,
        use_left=False,
        deadman_threshold=deadman_threshold,
        headset_orientation=args.headset_orientation,
    )
    ctrl = QuestController(quest_cfg, num_envs=1, device="cpu")
    if args.stub:
        print("[deploy_sim] WARNING: --stub is set; Quest input is no-op. "
              "Robot will hold its calibration pose and not respond to motion.",
              flush=True)
    else:
        print(f"[deploy_sim] Quest mode: live (ip={args.quest_ip or 'USB'}). "
              "If pose targets don't change below, check `quest_test.py` first.",
              flush=True)

    # ---- Safety filter ----
    # ESTOP ramp target must match where the policies actually want the
    # robot to be — in hierarchical mode that's the merged pose (otherwise
    # an estop would ramp the legs into the wrong stance).
    lo, hi = joint_limits_from_mjcf(sim.model, runner.joint_order_bfs)
    safety = SafetyController(
        default_joint_pos_bfs=init_joint_pos_bfs,
        joint_lower_limits_bfs=lo,
        joint_upper_limits_bfs=hi,
        max_delta_per_step=args.max_delta_per_step,
        safe_range_factor=args.safe_range_factor,
        estop_ramp_seconds=args.estop_ramp_s,
        control_dt=sim.dt_policy,
    )

    # ---- Demo recording ----
    run_name = args.run_name or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    demo_dir = None if args.no_record else os.path.join(args.demo_dir, run_name)
    rec = EpisodeRecorder(demo_dir)
    if demo_dir:
        print(f"[deploy_sim] recording -> {demo_dir}", flush=True)

    # ---- Optional MuJoCo viewer ----
    viewer = None
    if not args.no_render:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(sim.model, sim.data)
        print("[deploy_sim] viewer launched.", flush=True)

    # Compute "safe neutral" palm poses FIRST — what the palms naturally
    # rest at when the policy holds the default joint pose. These are
    # used as the calibration anchor (so each recalibrate snaps the robot
    # back to home pose) AND as the ESTOP ramp target.
    kin.set_joints(runner.default_joint_pos, np.zeros(runner.action_dim, dtype=np.float32))
    sn_lp_pos, sn_lp_quat, _ = kin.body_pose_b("left_gripper_mount")
    sn_rp_pos, sn_rp_quat, _ = kin.body_pose_b("right_gripper_mount")
    safe_left_pose = np.concatenate([sn_lp_pos, sn_lp_quat]).astype(np.float32)
    safe_right_pose = np.concatenate([sn_rp_pos, sn_rp_quat]).astype(np.float32)
    # Left palm is also held at safe-neutral (no separate left teleop yet).
    left_target_pose_held = safe_left_pose.copy()

    # ---- Reset + initial calibration ----
    sim.reset()
    state = sim.get_state()
    safety.seed(state.joint_pos_bfs)
    import torch
    # Initial calibration uses safe-neutral as the palm reference, same as
    # any subsequent recalibrate (right A). This means the robot's first
    # commanded target IS safe-neutral, identical to its FK-of-default
    # pose — no startup transient.
    ctrl.calibrate(
        right_palm_pos_b=torch.from_numpy(safe_right_pose[:3]).unsqueeze(0),
        right_palm_quat_b=torch.from_numpy(safe_right_pose[3:]).unsqueeze(0),
    )
    if not args.stub and not ctrl._right.is_calibrated():
        print("[deploy_sim] WARNING: right Quest controller was NOT tracked "
              "at calibration time. Wave the controller and press right A.",
              flush=True)
    print(f"[deploy_sim] calibrated. safe-neutral right palm = {sn_rp_pos.round(3)}",
          flush=True)

    rec.start()
    print("[deploy_sim] running. R-A=recalibrate, R-B=hold, L-Y=ESTOP, R-stick=resume.",
          flush=True)

    episodes_done = 0
    step_idx = 0
    ep_step = 0
    t_loop_target = sim.dt_policy  # 0.02 s
    miss_streak = 0
    last_logged_mode = None
    # ESTOP target-pose ramping (handled at deploy-loop level since the
    # SafetyController no longer overrides joint targets).
    estop_active_prev = False
    estop_t = 0.0
    estop_start_target_right = None
    DIAG_LOG_EVERY = 50  # 50 steps * 20 ms = 1 s

    try:
        while True:
            t_loop_start = time.time()

            # 1. Read sim state
            state = sim.get_state()

            # 2. Quest -> command
            cmd = ctrl.step()
            if cmd["recalibrate_requested"]:
                # Recalibrate = recenter to safe-neutral pose. Anchor the
                # *robot palm reference* to safe-neutral (NOT to the
                # current robot palm), so the next step the policy is
                # commanded back to the arms-at-sides home pose. The
                # *Quest reference* is captured at the operator's current
                # hand pose, so future deltas start from zero.
                ctrl.calibrate(
                    right_palm_pos_b=torch.from_numpy(safe_right_pose[:3]).unsqueeze(0),
                    right_palm_quat_b=torch.from_numpy(safe_right_pose[3:]).unsqueeze(0),
                )
                if ctrl._right.is_calibrated():
                    print("[deploy_sim] recalibrated. robot snapping to safe-neutral.",
                          flush=True)
                else:
                    print("[deploy_sim] WARNING: recalibrate ignored — Quest right "
                          "controller wasn't tracked. Wave it to wake the trackers, "
                          "then press A again.", flush=True)

            right_target = np.concatenate([
                cmd["right_target_pos_b"][0].numpy(),
                cmd["right_target_quat_b"][0].numpy(),
            ]).astype(np.float32)
            grip_right = float(cmd["right_grip"][0])

            # ESTOP target-pose override: when SafetyController is in
            # ESTOP_RAMPING / HELD, drive right_target toward safe_neutral
            # so the policy actively stabilizes there. Force gripper open.
            estop_active = safety.mode in (SafetyMode.ESTOP_RAMPING, SafetyMode.ESTOP_HELD)
            if estop_active and not estop_active_prev:
                estop_start_target_right = right_target.copy()
                estop_t = 0.0
            elif estop_active:
                estop_t += sim.dt_policy

            if safety.mode == SafetyMode.ESTOP_RAMPING:
                alpha = min(1.0, estop_t / args.estop_ramp_s)
                right_target = (1.0 - alpha) * estop_start_target_right + alpha * safe_right_pose
                grip_right = 0.0
                # Also use safe-left during ESTOP (in case left was held off-default).
                left_pose_for_obs = (1.0 - alpha) * left_target_pose_held + alpha * safe_left_pose
            elif safety.mode == SafetyMode.ESTOP_HELD:
                right_target = safe_right_pose
                grip_right = 0.0
                left_pose_for_obs = safe_left_pose
            else:
                left_pose_for_obs = left_target_pose_held

            estop_active_prev = estop_active

            # Diagnostic: shows whether Quest motion is reaching the policy.
            if step_idx % DIAG_LOG_EVERY == 0:
                cur_palm_pos_b, _, _ = kin.body_pose_b("right_gripper_mount")
                err = np.linalg.norm(right_target[:3] - cur_palm_pos_b)
                eng = "ENG" if cmd["engaged"] else "---"
                print(f"[diag] t={step_idx*0.02:5.1f}s  [{eng}]  "
                      f"right_target_b={right_target[:3].round(3)}  "
                      f"current_palm_b={cur_palm_pos_b.round(3)}  "
                      f"|err|={err:.3f}m  grip={grip_right:.2f}",
                      flush=True)

            # 3. Build obs
            obs = obs_builder.build(
                joint_pos_bfs=state.joint_pos_bfs,
                joint_vel_bfs=state.joint_vel_bfs,
                base_quat_w=state.base_quat_w,
                base_ang_vel_b=state.base_ang_vel_b,
                left_target_pose_b=left_pose_for_obs,
                right_target_pose_b=right_target,
            )

            # 4. Run policy -> body action -> raw joint targets
            action = runner.act(obs)
            policy_targets = runner.action_to_joint_targets(action)

            # Hierarchical: overlay lower-body balance policy on leg+waist slots.
            if lower_runner is not None:
                vel_cmd = cmd["root_vel_cmd"][0].numpy().astype(np.float32)
                lower_obs = lower_obs_builder.build(
                    joint_pos_bfs_full=state.joint_pos_bfs,
                    joint_vel_bfs_full=state.joint_vel_bfs,
                    base_quat_w=state.base_quat_w,
                    base_ang_vel_b=state.base_ang_vel_b,
                    velocity_command=vel_cmd,
                )
                lower_raw = lower_runner.act(lower_obs)
                lower_targets = lower_runner.action_to_joint_targets(lower_raw)
                policy_targets[lower_to_full_idx] = lower_targets

                # Arm-target override: --scripted_arms drives arms with
                # smooth sinusoids for balance stress testing; --hold_arms
                # pins arms at the lower-body policy's expected default.
                # Either bypasses the reach policy for arm joints.
                if args.scripted_arms:
                    t_sweep = step_idx * sim.dt_policy
                    arm_targets = _default_arm + _arm_amp * np.sin(
                        2.0 * np.pi * _arm_freq * t_sweep + _arm_phase
                    )
                    policy_targets[arm_to_full_idx] = arm_targets.astype(np.float32)
                elif args.hold_arms:
                    policy_targets[arm_to_full_idx] = _default_arm
                lower_obs_builder.update_last_action(lower_raw)

            # 5. Safety filter (clip + rate limit + ESTOP). We do NOT use
            # SafetyController's HOLD path — that would freeze joint targets
            # and the soft-gain humanoid would collapse without active
            # policy compensation. Instead, "hold" is implemented upstream
            # in QuestController (deadman release / B button freezes the
            # *target pose* but the policy still runs every step).
            res = safety.filter(
                policy_targets_bfs=policy_targets,
                current_joint_pos_bfs=state.joint_pos_bfs,
                estop_button=cmd["estop_requested"],
                hold_button=False,
                resume_button=cmd["resume_requested"],
            )
            joint_targets = res.targets
            if res.mode != last_logged_mode:
                print(f"[safety] {res.info}", flush=True)
                last_logged_mode = res.mode

            # 6. Send to sim
            sim.set_body_targets(joint_targets)
            sim.set_gripper_targets(grip_left=0.0, grip_right=grip_right)

            # 7. Record demo step (only when in NORMAL — paused / e-stop
            # frames aren't useful imitation data).
            recordable = (res.mode == SafetyMode.NORMAL) and (not cmd["paused"]) and cmd["engaged"]
            if not args.no_record and recordable:
                rec.append(
                    obs=obs,
                    action=action,
                    joint_targets=joint_targets,
                    right_target_pos_b=cmd["right_target_pos_b"][0].numpy(),
                    right_target_quat_b=cmd["right_target_quat_b"][0].numpy(),
                    right_grip=np.float32(grip_right),
                    root_vel_cmd=cmd["root_vel_cmd"][0].numpy(),
                    pelvis_pos_w=state.base_pos_w,
                    pelvis_quat_w=state.base_quat_w,
                    joint_pos_bfs=state.joint_pos_bfs,
                    joint_vel_bfs=state.joint_vel_bfs,
                    grip_left_pos=np.float32(state.grip_left_pos),
                    grip_right_pos=np.float32(state.grip_right_pos),
                    step_idx=np.int32(step_idx),
                )

            # 7. Step physics
            sim.step()

            # 8. Update last action for next obs
            obs_builder.update_last_action(action)

            # 9. Viewer
            if viewer is not None:
                viewer.sync()

            # 10. Episode end check
            ep_step += 1
            ep_t = ep_step * sim.dt_policy
            end_episode = (
                cmd["paused"]  # B button held
                or ep_t >= args.episode_length_s
                or state.base_pos_w[2] < 0.4  # robot fell
            )
            if end_episode:
                flushed = rec.flush()
                episodes_done += 1
                why = "B" if cmd["paused"] else ("fell" if state.base_pos_w[2] < 0.4 else "timeout")
                if flushed:
                    print(f"[deploy_sim] episode {episodes_done} done ({why}) -> {flushed}", flush=True)
                else:
                    print(f"[deploy_sim] episode {episodes_done} done ({why}, skipped)", flush=True)

                sim.reset()
                if args.scripted_arms:
                    _resample_arm_sweep()
                state = sim.get_state()
                # Stale state from the prior episode otherwise leaks into the
                # next one: the obs builders' history + last_action would
                # carry crumpled-state frames and the safety rate-limiter's
                # _last_safe would anchor near a crashed pose. Reset all
                # three to the fresh sim state.
                obs_builder.reset()
                if lower_obs_builder is not None:
                    lower_obs_builder.reset()
                safety.seed(state.joint_pos_bfs)
                kin.set_joints(state.joint_pos_bfs, state.joint_vel_bfs)
                rp_pos, rp_quat, _ = kin.body_pose_b("right_gripper_mount")
                lp_pos, lp_quat, _ = kin.body_pose_b("left_gripper_mount")
                ctrl.calibrate(
                    right_palm_pos_b=torch.from_numpy(rp_pos).unsqueeze(0),
                    right_palm_quat_b=torch.from_numpy(rp_quat).unsqueeze(0),
                )
                left_target_pose_held = np.concatenate([lp_pos, lp_quat])
                rec.start()
                ep_step = 0

                if args.max_episodes and episodes_done >= args.max_episodes:
                    print(f"[deploy_sim] reached --max_episodes={args.max_episodes}", flush=True)
                    break

            step_idx += 1

            # Pacing — only sleep if we're ahead. If we're behind, count it
            # as a missed deadline; after N consecutive misses, watchdog
            # triggers e-stop.
            elapsed = time.time() - t_loop_start
            if elapsed < t_loop_target:
                time.sleep(t_loop_target - elapsed)
                miss_streak = 0
            elif elapsed > 2.0 * t_loop_target:
                miss_streak += 1
                if miss_streak == args.watchdog_miss_threshold:
                    print(f"[watchdog] {miss_streak} consecutive missed deadlines "
                          f"(target {t_loop_target*1000:.1f}ms, last {elapsed*1000:.1f}ms) "
                          f"-> requesting e-stop", flush=True)
                    safety.request_estop("watchdog")
            else:
                miss_streak = 0
    finally:
        ctrl.close()
        if viewer is not None:
            viewer.close()


if __name__ == "__main__":
    main()
