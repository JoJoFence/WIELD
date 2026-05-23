#!/usr/bin/env python3
"""Real-robot deploy of the reach policy + Quest 3 teleop + MuJoCo mirror viz.

Differences from deploy_sim.py:
  - Source/sink is G1RobotBridge (unitree_sdk2_python + dex1_1_service)
    instead of G1MujocoSim. Same dataclass, same API.
  - MuJoCo is loaded as a passive viewer that mirrors the real robot's
    joint state. Physics is NOT stepped. Used only for visualization +
    sanity-checking commands.
  - Watchdog default is more aggressive (any hiccup → e-stop).

PRE-FLIGHT (do these once):
  1. Robot in EDU mode, on the right network, motors enabled but DAMPED.
  2. dex1_1_gripper_server daemon running on the Jetson:
         sudo ./dex1_1_gripper_server --network <iface>
     Confirm with `./test_dex1_1_gripper_server -l -r` (qs near 0 means
     fresh calibration).
  3. Operator wearing/holding Quest 3, ready to slap the L-Y E-STOP.
  4. Robot mounted on a stand or with a spotter — first run WILL surprise
     you when the policy snaps the arm to the calibrated pose.

Usage:
    sudo python scripts/deploy_real.py --network eth0
    # (sudo because unitree_sdk2 typically needs raw socket access)
"""

import argparse
import os
import sys
import time
from datetime import datetime

import numpy as np

sys.stdout.reconfigure(line_buffering=True)

from g1_deploy import (
    ReachPolicyRunner,
    G1RobotBridge,
    SafetyController,
    SafetyMode,
    joint_limits_from_mjcf,
)
from g1_deploy.kinematics import G1Kinematics, find_default_mjcf
from g1_deploy.obs_builder import ReachObsBuilder
from g1_teleop import QuestController, QuestControllerCfg


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--artifacts_dir", type=str, default="deploy_artifacts/reach_v1")
    p.add_argument("--mjcf", type=str, default=None)
    # Robot network
    p.add_argument("--network", type=str, default="eth0",
                   help="Network interface for the unitree_sdk2 + dex1_1 DDS bus.")
    p.add_argument("--no_left_gripper", action="store_true")
    p.add_argument("--no_right_gripper", action="store_true")
    p.add_argument("--gripper_q_open", type=float, default=5.5,
                   help="Motor q value (rad) corresponding to fully-open gripper.")
    # Quest
    p.add_argument("--stub", action="store_true",
                   help="Use stubbed Quest. Combined with the real robot, this means the robot "
                        "just holds its calibration pose — useful as the very first integration test.")
    p.add_argument("--quest_ip", type=str, default=None)
    p.add_argument("--position_scale", type=float, default=1.0,
                   help="Hand motion → robot palm motion scale (default 1:1).")
    p.add_argument("--headset_orientation", type=str, default="facing_operator",
                   choices=["on_head", "facing_operator"])
    p.add_argument("--enable_left", action="store_true",
                   help="Bimanual: drive the left arm from the left Quest "
                        "controller. Each side has its own deadman.")
    p.add_argument("--workspace_xmin", type=float, default=0.10)
    p.add_argument("--workspace_xmax", type=float, default=0.35)
    p.add_argument("--workspace_ymin", type=float, default=-0.30)
    p.add_argument("--workspace_ymax", type=float, default=0.30)
    p.add_argument("--workspace_zmin", type=float, default=-0.05)
    p.add_argument("--workspace_zmax", type=float, default=0.30)
    # Safety
    p.add_argument("--max_delta_per_step", type=float, default=0.10,
                   help="More conservative than sim's 0.15 — real motors hit stops harder.")
    p.add_argument("--safe_range_factor", type=float, default=0.85,
                   help="Tighter than sim's 0.95 — leave physical hard-stop margin.")
    p.add_argument("--estop_ramp_s", type=float, default=2.5)
    p.add_argument("--watchdog_miss_threshold", type=int, default=5,
                   help="Aggressive on real robot — any sustained jitter triggers e-stop.")
    # NOTE: startup ramp is now always-on — robot smoothly ramps from
    # current pose to safe-neutral, then HOLDS until R-stick is pressed.
    # No CLI flag for this since there's no good reason to disable it.
    # Recording / output
    p.add_argument("--demo_dir", type=str, default="demos_real")
    p.add_argument("--run_name", type=str, default=None)
    p.add_argument("--no_record", action="store_true")
    p.add_argument("--no_camera", action="store_true",
                   help="Skip ZED-M camera init/capture. Use when ZED isn't "
                        "plugged in or for a state-only smoke test.")
    p.add_argument("--camera_resolution", type=str, default="HD720",
                   choices=["HD2K", "HD1080", "HD720", "VGA"])
    p.add_argument("--camera_fps", type=int, default=30)
    # Visualization
    p.add_argument("--no_render", action="store_true",
                   help="Skip the MuJoCo mirror viewer (e.g., headless deploy).")
    p.add_argument("--policy_provider", type=str, default="auto",
                   choices=["auto", "cpu", "cuda"])
    # Hierarchical mode — overlay a separately-trained lower-body balance
    # policy on top of the reach policy. The arm policy's arm joint
    # targets are kept; the lower-body policy's leg+waist joint targets
    # override the arm policy's. See `g1_deploy/lower_body_policy.py` for
    # the format expected at `--lower_artifacts_dir`.
    p.add_argument("--hierarchical", action="store_true",
                   help="Run a separately-trained lower-body balance policy "
                        "on legs+waist while the arm reach policy drives the "
                        "arms. RECOMMENDED on real robot.")
    p.add_argument("--lower_artifacts_dir", type=str,
                   default="deploy_artifacts/lower_body_v1")
    return p.parse_args()


def _resolve_providers(arg):
    import onnxruntime as ort
    available = ort.get_available_providers()
    if arg == "cpu":
        return ["CPUExecutionProvider"]
    if arg == "cuda":
        if "CUDAExecutionProvider" not in available:
            print("[deploy_real] CUDA EP not available; CPU.", flush=True)
            return ["CPUExecutionProvider"]
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return None


# ---- Episode recorder (clone of deploy_sim's; trivial dep avoidance) ----

class EpisodeRecorder:
    """Per-episode buffers + mp4 writer.

    State/action/timing fields go into a single .npz; video frames go into
    a sibling .mp4 with the same stem. The npz stores a `frame_idx` array
    so each (state, action) tuple can be linked back to its video frame.

    A frame_idx of -1 means "no frame yet from the camera" (very first
    steps before the ZED thread had produced anything).
    """

    def __init__(self, out_dir, video_fps: int = 50, video_size: tuple[int, int] | None = None):
        self.out_dir = out_dir
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        self.buffers = {}
        self.episode_idx = 0
        # mp4 settings — fps matches the policy loop, NOT the ZED native
        # rate, because each appended frame corresponds to one policy step.
        # When the camera is slower than the loop, frames repeat, which is
        # the correct behavior for IL training.
        self._video_fps = video_fps
        self._video_size = video_size  # (W, H) or None until first frame
        self._frames: list[np.ndarray] = []

    def start(self):
        self.buffers = {}
        self._frames = []

    def discard(self):
        """Drop the current in-progress episode without saving."""
        self.buffers = {}
        self._frames = []

    def append(self, frame_bgr=None, **kwargs):
        for k, v in kwargs.items():
            self.buffers.setdefault(k, []).append(np.asarray(v))
        # Frame buffer tracks one frame per step; -1 frame_idx means
        # the camera had nothing yet.
        if frame_bgr is not None:
            self._frames.append(frame_bgr)
            self.buffers.setdefault("frame_idx", []).append(
                np.int32(len(self._frames) - 1)
            )
        else:
            self.buffers.setdefault("frame_idx", []).append(np.int32(-1))

    def flush(self):
        if not self.out_dir or not self.buffers:
            return None
        steps = len(next(iter(self.buffers.values())))
        if steps < 5:
            return None
        stem = os.path.join(self.out_dir, f"episode_{self.episode_idx:04d}")
        npz_path = stem + ".npz"
        arrays = {k: np.stack(v, axis=0) for k, v in self.buffers.items()}
        np.savez_compressed(npz_path, **arrays)

        msg = f"{npz_path}  ({steps} steps)"
        if self._frames:
            mp4_path = stem + ".mp4"
            try:
                self._write_mp4(mp4_path)
                msg += f"  +mp4 ({len(self._frames)} frames)"
            except Exception as e:
                msg += f"  (mp4 write failed: {e!r})"

        self.episode_idx += 1
        return msg

    def _write_mp4(self, path):
        import cv2
        h, w = self._frames[0].shape[:2]
        # mp4v fourcc is the most portable across OpenCV builds. If you
        # have ffmpeg-backed cv2, 'avc1' or 'h264' give better compression.
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(path, fourcc, self._video_fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError("cv2.VideoWriter failed to open " + path)
        for f in self._frames:
            writer.write(f)
        writer.release()


def _world_to_base_pose(pos_w, quat_w, base_pos_w, base_quat_w):
    """Quat-conjugate transform; same as in deploy_sim."""
    from g1_deploy.obs_builder import quat_apply_inverse
    qc = np.array([base_quat_w[0], -base_quat_w[1], -base_quat_w[2], -base_quat_w[3]],
                  dtype=base_quat_w.dtype)
    delta = pos_w - base_pos_w
    pos_b = quat_apply_inverse(base_quat_w, delta)
    # Quat: q_b = qc * q_w
    w1, x1, y1, z1 = qc; w2, x2, y2, z2 = quat_w
    quat_b = np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=quat_w.dtype)
    return pos_b, quat_b


def _print_startup_banner(args, demo_dir, camera_active=False):
    bimanual = args.enable_left
    bar = "=" * 72
    mode_line = (
        "  Mode: HIERARCHICAL (arm reach policy + lower-body balance policy)"
        if args.hierarchical else
        "  Mode: SINGLE-POLICY (whole-body reach)"
    )
    lines = [
        "",
        bar,
        "  WIELD — Quest teleop demo collection",
        mode_line,
        bar,
        "",
        "  Controls",
        "    R-grip (side)   hold to engage RIGHT arm teleop (deadman)",
    ]
    if bimanual:
        lines.append("    L-grip (side)   hold to engage LEFT arm teleop (deadman)")
    lines += [
        "    R-trigger       right gripper (analog, 1.0 = closed)",
    ]
    if bimanual:
        lines.append("    L-trigger       left gripper (analog, 1.0 = closed)")
    lines += [
        "    R-A             recalibrate (snap arms back to safe-neutral pose)",
        "    R-B             soft hold (target latched at last value)",
        "    R-stick press   resume from soft hold / clear ESTOP_HELD",
        "    L-Y             HARD E-STOP (arms ramp to safe-neutral, hold)",
        "    L-X             SAVE current episode as success -> start new",
        "    L-stick press   DISCARD current episode -> start fresh",
        "",
        "  Demo collection workflow",
        "    1. After startup ramp, press R-stick to enter NORMAL mode.",
        "    2. Recenter (R-A), grip(s) engaged, perform ONE demo of the task.",
        "    3. Release grip(s) at end of demo. If it went well: Left-X to save",
        "       and start the next. If it went badly: Left-stick to discard.",
        "    4. Reset the scene (move bottle to new start position) and repeat.",
        "    5. Ctrl+C anytime — the in-progress episode is flushed on exit.",
        "",
        "  Recording",
    ]
    if args.no_record:
        lines.append("    DISABLED (--no_record). Use this for warm-up runs.")
    else:
        lines.append(f"    -> {demo_dir}")
        lines.append("    Only steps where mode=NORMAL, deadman engaged, and not paused")
        lines.append("    are appended. ESTOP / paused / disengaged frames are skipped.")
        lines.append(f"    Camera: {'ZED-M left RGB @ ~30 Hz -> .mp4' if camera_active else 'DISABLED (state-only npz)'}")
        lines.append("")
        lines.append("  Pilot task — water bottle -> red plate")
        lines.append("    Plate fixed at ~(0.40, +0.12, 0.78) body frame (right of center).")
        lines.append("    Bottle start: vary within ~(x=0.30-0.40, y=-0.15 to -0.05).")
        lines.append("    Target ~30 demos, light/empty bottle for the first pass.")
        lines.append("    Success = bottle ends roughly upright on the plate.")
    lines += [
        "",
        "  Tips",
        "    * Slow, deliberate motions reproduce better than fast ones.",
        "    * If a demo goes wrong, release deadman, press R-A, try again.",
        "    * Keep within the trained workspace (~0.4 m from each shoulder).",
        bar,
        "",
    ]
    print("\n".join(lines), flush=True)


def main():
    args = parse_args()
    mjcf = args.mjcf or find_default_mjcf()

    # ---- Policy ----
    runner = ReachPolicyRunner.from_dir(
        args.artifacts_dir, providers=_resolve_providers(args.policy_provider)
    )
    print(f"[deploy_real] arm policy: {args.artifacts_dir}", flush=True)

    # ---- Optional hierarchical lower-body policy ----
    # When --hierarchical: load the balance policy and an index map that
    # tells us which leg+waist slots in the arm policy's 29-DoF output to
    # OVERRIDE with the balance policy's 15-DoF output. Built lazily so the
    # default (non-hierarchical) path stays unchanged.
    lower_runner = None
    lower_to_full_idx = None
    if args.hierarchical:
        from g1_deploy.lower_body_policy import LowerBodyPolicyRunner
        lower_runner = LowerBodyPolicyRunner.from_dir(
            args.lower_artifacts_dir,
            providers=_resolve_providers(args.policy_provider),
        )
        # Cross-policy joint-name mapping. The reach policy and the balance
        # policy were trained independently and IsaacLab may resolve joint
        # regexes in slightly different orders. We match by NAME, not index.
        try:
            lower_to_full_idx = np.array(
                [runner.joint_order_bfs.index(n) for n in lower_runner.joint_order_bfs],
                dtype=np.int32,
            )
        except ValueError as e:
            raise RuntimeError(
                "Hierarchical: every joint in lower_policy.joint_order_bfs must "
                "also appear in arm_policy.joint_order_bfs. Missing: "
                f"{[n for n in lower_runner.joint_order_bfs if n not in runner.joint_order_bfs]}"
            ) from e
        print(f"[deploy_real] lower-body policy: {args.lower_artifacts_dir}", flush=True)
        print(f"[deploy_real] hierarchical: lower→arm-BFS index map = {lower_to_full_idx.tolist()}",
              flush=True)

    # ---- Robot bridge (will block on import if SDK missing) ----
    bridge = G1RobotBridge(
        joint_order_bfs=runner.joint_order_bfs,
        network_interface=args.network,
        enable_left_gripper=not args.no_left_gripper,
        enable_right_gripper=not args.no_right_gripper,
        gripper_q_open=args.gripper_q_open,
    )
    print(f"[deploy_real] waiting for first LowState on {args.network}...", flush=True)
    bridge.wait_until_ready(timeout_s=10.0)
    print("[deploy_real] robot bridge ready.", flush=True)

    # ---- Kinematics + obs builder ----
    kin = G1Kinematics(mjcf, joint_order_bfs=runner.joint_order_bfs)
    obs_builder = ReachObsBuilder(
        kinematics=kin,
        default_joint_pos_bfs=runner.default_joint_pos,
        action_dim=runner.action_dim,
    )

    # Optional balance obs builder for hierarchical mode. Reads the arm
    # joint order from the lower-body policy's metadata.yaml (the export
    # script wrote `arm_joint_order_bfs` + `default_arm_joint_pos_bfs`
    # as top-level fields specifically for this consumer).
    lower_obs_builder = None
    arm_to_full_idx = None
    if args.hierarchical:
        import yaml
        from g1_deploy.balance_obs_builder import BalanceObsBuilder
        with open(os.path.join(args.lower_artifacts_dir, "metadata.yaml")) as f:
            _lower_meta_raw = yaml.safe_load(f)
        _arm_names = _lower_meta_raw.get("arm_joint_order_bfs") or []
        _default_arm = np.asarray(
            _lower_meta_raw.get("default_arm_joint_pos_bfs") or [0.0] * 14,
            dtype=np.float32,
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
        print(f"[deploy_real] balance obs builder ready "
              f"(leg+waist={len(lower_runner.joint_order_bfs)}, "
              f"arm={len(_arm_names)})", flush=True)

    # ---- Quest ----
    deadman_threshold = 0.0 if args.stub else 0.5
    quest_cfg = QuestControllerCfg(
        stub=args.stub,
        ip_address=args.quest_ip,
        position_scale=args.position_scale,
        use_right=True,
        use_left=args.enable_left,
        deadman_threshold=deadman_threshold,
        headset_orientation=args.headset_orientation,
        workspace_pos_min=(args.workspace_xmin, args.workspace_ymin, args.workspace_zmin),
        workspace_pos_max=(args.workspace_xmax, args.workspace_ymax, args.workspace_zmax),
    )
    ctrl = QuestController(quest_cfg, num_envs=1, device="cpu")

    # ---- Safety ----
    # Joint limits sourced from the MJCF (we trust the MJCF's jnt_range
    # since it tracks the real robot's URDF).
    #
    # In hierarchical mode the reach (whole-body) policy and the lower-body
    # policy disagree on the default leg+waist pose. The safety ramp target
    # must be the merged pose (legs/waist from lower-body default, arms from
    # reach default) — otherwise an ESTOP would ramp the legs into a stance
    # the running policies wouldn't keep them in.
    import mujoco
    tmp_model = mujoco.MjModel.from_xml_path(mjcf)
    lo, hi = joint_limits_from_mjcf(tmp_model, runner.joint_order_bfs)
    if lower_runner is not None:
        init_joint_pos_bfs = runner.default_joint_pos.copy()
        init_joint_pos_bfs[lower_to_full_idx] = lower_runner.default_joint_pos
    else:
        init_joint_pos_bfs = runner.default_joint_pos
    safety = SafetyController(
        default_joint_pos_bfs=init_joint_pos_bfs,
        joint_lower_limits_bfs=lo,
        joint_upper_limits_bfs=hi,
        max_delta_per_step=args.max_delta_per_step,
        safe_range_factor=args.safe_range_factor,
        estop_ramp_seconds=args.estop_ramp_s,
        control_dt=bridge.dt_policy,
    )

    # Seed safety with the robot's CURRENT joint pose so the first command
    # doesn't try to jump from default to wherever the robot actually is.
    state = bridge.get_state()
    safety.seed(state.joint_pos_bfs)

    # ALWAYS start with a smooth ramp from the robot's current EE pose to
    # safe-neutral. Without this, the first policy step commands joint
    # targets to reach safe-neutral immediately — even with the rate
    # limiter, the robot snaps (5 rad/s peak under default settings).
    # We compute current EE poses now via FK and feed them as the ESTOP
    # ramp's start pose so the existing ESTOP_RAMPING machinery does the
    # smooth interpolation for us. The operator must press R-stick to
    # leave the post-ramp ESTOP_HELD state and begin teleop.
    safety.request_estop("startup")
    kin.set_joints(state.joint_pos_bfs, state.joint_vel_bfs)
    _cur_rp_pos, _cur_rp_quat, _ = kin.body_pose_b("right_gripper_mount")
    _cur_lp_pos, _cur_lp_quat, _ = kin.body_pose_b("left_gripper_mount")
    startup_start_right = np.concatenate([_cur_rp_pos, _cur_rp_quat]).astype(np.float32)
    startup_start_left  = np.concatenate([_cur_lp_pos, _cur_lp_quat]).astype(np.float32)
    print(f"[deploy_real] startup ramp: arms will smoothly move from current "
          f"pose to safe-neutral over {args.estop_ramp_s:.1f}s, then HOLD. "
          "Press R-stick when ready to begin teleop.", flush=True)

    # ---- Demo recorder ----
    run_name = args.run_name or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    demo_dir = None if args.no_record else os.path.join(args.demo_dir, run_name)
    # Video fps matches the policy loop (50 Hz): each appended frame
    # corresponds to one (state, action) tuple. Repeats are expected when
    # the camera (30 Hz) is slower than the loop.
    rec = EpisodeRecorder(demo_dir, video_fps=int(round(1.0 / bridge.dt_policy)))
    if demo_dir:
        print(f"[deploy_real] recording -> {demo_dir}", flush=True)

    # ---- ZED-M camera ----
    camera = None
    if not args.no_camera:
        try:
            from g1_deploy.zed_camera import ZEDCamera
            camera = ZEDCamera(resolution=args.camera_resolution, fps=args.camera_fps)
            print(f"[deploy_real] ZED-M ready: {camera.width}x{camera.height}"
                  f" @ {camera.fps_target} fps", flush=True)
        except Exception as e:
            print(f"[deploy_real] WARNING: camera init failed ({e!r}). "
                  "Continuing without video — recorder will save state-only "
                  "npz. Re-launch with --no_camera to silence this.",
                  flush=True)
            camera = None

    # ---- MuJoCo passive viewer (mirror only, no physics step) ----
    viewer = None
    mirror_data = None
    # if not args.no_render:
    #     import mujoco.viewer
    #     # Reuse the kinematics module's MjModel/MjData. The viewer reads
    #     # data.qpos every sync(); we just write into it from the real
    #     # robot's state. Never call mj_step.
    #     viewer = mujoco.viewer.launch_passive(kin.model, kin.data)
    #     mirror_data = kin.data
    #     print("[deploy_real] mirror viewer launched.", flush=True)

    if not args.no_render:
        import mujoco.viewer
        # Load a fresh full-robot model purely for visualization.
        # Do NOT reuse kin.model (reduced kinematics) or kin.data (written
        # by obs_builder every step from a different thread).
        _mirror_model = mujoco.MjModel.from_xml_path(mjcf)
        _mirror_data  = mujoco.MjData(_mirror_model)

        # Build BFS→qpos/qvel index arrays for the MIRROR model by joint name,
        # so we're immune to G1Kinematics using a different joint numbering.
        _mirror_bfs_to_qpos = np.array(
            [_mirror_model.joint(n).qposadr[0] for n in runner.joint_order_bfs],
            dtype=np.int32,
        )
        _mirror_bfs_to_qvel = np.array(
            [_mirror_model.joint(n).dofadr[0]  for n in runner.joint_order_bfs],
            dtype=np.int32,
        )

        viewer      = mujoco.viewer.launch_passive(_mirror_model, _mirror_data)
        mirror_data = _mirror_data
        print("[deploy_real] mirror viewer launched.", flush=True)
    else:
        _mirror_model = _mirror_bfs_to_qpos = _mirror_bfs_to_qvel = None


    # ---- Safe-neutral palm poses (palms at default arm pose) ----
    # These anchor BOTH the Quest reference (so each recalibrate snaps the
    # robot to home) and the ESTOP ramp target. Without this anchoring,
    # orientation drift accumulates across recalibrates.
    kin.set_joints(runner.default_joint_pos, np.zeros(runner.action_dim, dtype=np.float32))
    sn_lp_pos, sn_lp_quat, _ = kin.body_pose_b("left_gripper_mount")
    sn_rp_pos, sn_rp_quat, _ = kin.body_pose_b("right_gripper_mount")
    safe_left_pose = np.concatenate([sn_lp_pos, sn_lp_quat]).astype(np.float32)
    safe_right_pose = np.concatenate([sn_rp_pos, sn_rp_quat]).astype(np.float32)

    import torch
    calib_kwargs = dict(
        right_palm_pos_b=torch.from_numpy(safe_right_pose[:3]).unsqueeze(0),
        right_palm_quat_b=torch.from_numpy(safe_right_pose[3:]).unsqueeze(0),
    )
    if args.enable_left:
        calib_kwargs["left_palm_pos_b"] = torch.from_numpy(safe_left_pose[:3]).unsqueeze(0)
        calib_kwargs["left_palm_quat_b"] = torch.from_numpy(safe_left_pose[3:]).unsqueeze(0)
    ctrl.calibrate(**calib_kwargs)
    print(f"[deploy_real] calibrated. safe-neutral right palm = {sn_rp_pos.round(3)}"
          + (f"  left palm = {sn_lp_pos.round(3)}" if args.enable_left else ""),
          flush=True)

    rec.start()
    _print_startup_banner(args, demo_dir, camera_active=camera is not None)

    step_idx = 0
    miss_streak = 0
    last_logged_mode = None
    t_loop_target = bridge.dt_policy
    # Pre-populate ESTOP transition state with our FK-based start poses so
    # the first loop iteration ramps from CURRENT EE pose (not whatever
    # QuestController initially emits, which is safe-neutral and would
    # produce a zero-length ramp = the jolt we're trying to avoid).
    estop_active_prev = True
    estop_t = 0.0
    estop_start_target_right = startup_start_right.copy()
    estop_start_target_left = startup_start_left.copy()
    startup_ramp_cleared = False
    save_btn_prev = False
    discard_btn_prev = False

    try:
        while True:
            t_loop_start = time.time()

            # 1. Read robot state
            state = bridge.get_state()

            # 2. Mirror viewer — write robot state into MuJoCo qpos for display
            # if mirror_data is not None:
            #     # Body joints (BFS -> MJCF qpos)
            #     mirror_data.qpos[kin._bfs_to_qpos] = state.joint_pos_bfs
            #     mirror_data.qvel[kin._bfs_to_qvel] = state.joint_vel_bfs
            #     # Floating base — robot doesn't know world pos, so just
            #     # show a fixed identity pose (kinematics already clamps it).
            #     mujoco.mj_kinematics(kin.model, mirror_data)
            #     viewer.sync()
            if mirror_data is not None:
                mirror_data.qpos[_mirror_bfs_to_qpos] = state.joint_pos_bfs   # was kin._bfs_to_qpos
                mirror_data.qvel[_mirror_bfs_to_qvel] = state.joint_vel_bfs   # was kin._bfs_to_qvel
                mujoco.mj_kinematics(_mirror_model, mirror_data)               # was kin.model
                viewer.sync()

            # 3. Quest
            cmd = ctrl.step()
            if cmd["recalibrate_requested"]:
                # Recenter both arms to safe-neutral.
                ctrl.calibrate(**calib_kwargs)
                if ctrl._right.is_calibrated():
                    print("[deploy_real] recalibrated. robot snapping to safe-neutral.",
                          flush=True)
                else:
                    print("[deploy_real] WARNING: recalibrate ignored — Quest "
                          "controllers weren't tracked.", flush=True)

            right_target = np.concatenate([
                cmd["right_target_pos_b"][0].numpy(),
                cmd["right_target_quat_b"][0].numpy(),
            ]).astype(np.float32)
            grip_right = float(cmd["right_grip"][0])
            if args.enable_left:
                left_target = np.concatenate([
                    cmd["left_target_pos_b"][0].numpy(),
                    cmd["left_target_quat_b"][0].numpy(),
                ]).astype(np.float32)
                grip_left = float(cmd["left_grip"][0])
            else:
                left_target = safe_left_pose.copy()
                grip_left = 0.0

            # ESTOP target-pose override. Same logic as deploy_sim — we keep
            # the policy in the loop and just steer its target toward the
            # safe-neutral arms-at-sides pose, so the robot stays upright
            # instead of collapsing under static default joint targets.
            estop_active = safety.mode in (SafetyMode.ESTOP_RAMPING, SafetyMode.ESTOP_HELD)
            if estop_active and not estop_active_prev:
                estop_start_target_right = right_target.copy()
                estop_start_target_left = left_target.copy()
                estop_t = 0.0
            elif estop_active:
                estop_t += bridge.dt_policy

            if safety.mode == SafetyMode.ESTOP_RAMPING:
                alpha = min(1.0, estop_t / args.estop_ramp_s)
                right_target = (1.0 - alpha) * estop_start_target_right + alpha * safe_right_pose
                left_target  = (1.0 - alpha) * estop_start_target_left  + alpha * safe_left_pose
                grip_right = 0.0
                grip_left  = 0.0
            elif safety.mode == SafetyMode.ESTOP_HELD:
                right_target = safe_right_pose
                left_target  = safe_left_pose
                grip_right = 0.0
                grip_left  = 0.0

            estop_active_prev = estop_active

            # First time we enter ESTOP_HELD after the startup ramp finishes,
            # clear the programmatic ESTOP flag so the operator's R-stick
            # press is what actually moves us to NORMAL. Without this clear,
            # `estop_active = button OR programmatic` stays True forever and
            # R-stick never releases.
            if (not startup_ramp_cleared
                    and safety.mode == SafetyMode.ESTOP_HELD):
                safety.clear_programmatic_estop()
                startup_ramp_cleared = True
                print("[deploy_real] startup ramp complete. Press R-stick to "
                      "begin teleop.", flush=True)

            # 4. Build obs (pelvis frame). For real robot we have IMU but no
            # world position — base_quat from IMU is enough for the obs we need.
            obs = obs_builder.build(
                joint_pos_bfs=state.joint_pos_bfs,
                joint_vel_bfs=state.joint_vel_bfs,
                base_quat_w=state.base_quat_w,
                base_ang_vel_b=state.base_ang_vel_b,
                left_target_pose_b=left_target,
                right_target_pose_b=right_target,
            )

            # 5. Run policy → raw joint targets
            action = runner.act(obs)
            policy_targets = runner.action_to_joint_targets(action)

            # 5b. Hierarchical: run lower-body balance policy and override
            # the leg+waist slots in `policy_targets`. The arm policy keeps
            # control of its arm slots. Velocity command for the balance
            # policy comes from the Quest joystick (root_vel_cmd), already
            # populated in `cmd`. Disabled when --hierarchical is off.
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
                lower_obs_builder.update_last_action(lower_raw)

            # 6. Safety filter (clip + rate limit + ESTOP). Deadman/HOLD
            # logic is upstream in QuestController — it freezes the target
            # pose, not the joint targets, so the policy keeps actively
            # balancing. Don't use SafetyController.HOLD here for the same
            # reason as deploy_sim.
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

            # 7. Send to robot
            bridge.set_body_targets(joint_targets)
            bridge.set_gripper_targets(grip_left=grip_left, grip_right=grip_right)

            # 8. Record demo (only NORMAL mode)
            recordable = (res.mode == SafetyMode.NORMAL) and not cmd["paused"] and cmd["engaged"]
            if not args.no_record and recordable:
                frame_bgr = None
                if camera is not None:
                    grabbed = camera.get_latest_frame()
                    if grabbed is not None:
                        frame_bgr, _, _ = grabbed
                rec.append(
                    frame_bgr=frame_bgr,
                    obs=obs,
                    action=action,
                    joint_targets=joint_targets,
                    right_target_pos_b=cmd["right_target_pos_b"][0].numpy(),
                    right_target_quat_b=cmd["right_target_quat_b"][0].numpy(),
                    right_grip=np.float32(grip_right),
                    left_target_pos_b=cmd["left_target_pos_b"][0].numpy(),
                    left_target_quat_b=cmd["left_target_quat_b"][0].numpy(),
                    left_grip=np.float32(grip_left),
                    root_vel_cmd=cmd["root_vel_cmd"][0].numpy(),
                    pelvis_quat_w=state.base_quat_w,
                    base_ang_vel_b=state.base_ang_vel_b,
                    joint_pos_bfs=state.joint_pos_bfs,
                    joint_vel_bfs=state.joint_vel_bfs,
                    grip_left_pos=np.float32(state.grip_left_pos),
                    grip_right_pos=np.float32(state.grip_right_pos),
                    step_idx=np.int32(step_idx),
                    timestamp=np.float64(time.time()),
                )

            # 9. Update last_action for next obs
            obs_builder.update_last_action(action)

            # 9c. Demo collection: save/discard on edge-trigger.
            # Press Left-X to save the current episode as success + start a
            # new one. Press Left-stick to discard a bad take and start
            # fresh. Edge-detect so a held button doesn't fire repeatedly.
            save_req = cmd["save_episode_requested"]
            discard_req = cmd["discard_episode_requested"]
            if save_req and not save_btn_prev:
                flushed = rec.flush()
                if flushed:
                    print(f"[demo] SAVED  -> {flushed}", flush=True)
                else:
                    print("[demo] save requested but episode was too short "
                          "(<5 steps) — discarded instead.", flush=True)
                rec.start()
            elif discard_req and not discard_btn_prev:
                n_steps = len(next(iter(rec.buffers.values()), []))
                rec.discard()
                print(f"[demo] DISCARDED  ({n_steps} steps thrown away). "
                      "Reset the scene and try again.", flush=True)
                rec.start()
            save_btn_prev = save_req
            discard_btn_prev = discard_req

            # 9b. Per-step diagnostics — commented out for normal operation.
            # Re-enable when debugging teleop chain (engaged state, target
            # tracking, etc).
            # if step_idx % 50 == 0:
            #     kin.set_joints(state.joint_pos_bfs, state.joint_vel_bfs)
            #     rt = right_target[:3]
            #     cur_r, _, _ = kin.body_pose_b("right_gripper_mount")
            #     err_r = float(np.linalg.norm(cur_r - rt))
            #     eng_r = "R" if cmd["engaged_right"] else "-"
            #     msg = (f"[step {step_idx:5d}] mode={res.mode.name} "
            #            f"R[{eng_r}] tgt=({rt[0]:+.3f},{rt[1]:+.3f},{rt[2]:+.3f}) "
            #            f"|err|={err_r:.3f} grip={grip_right:.2f}")
            #     if args.enable_left:
            #         lt = left_target[:3]
            #         cur_l, _, _ = kin.body_pose_b("left_gripper_mount")
            #         err_l = float(np.linalg.norm(cur_l - lt))
            #         eng_l = "L" if cmd["engaged_left"] else "-"
            #         msg += (f"  L[{eng_l}] tgt=({lt[0]:+.3f},{lt[1]:+.3f},{lt[2]:+.3f}) "
            #                 f"|err|={err_l:.3f} grip={grip_left:.2f}")
            #     print(msg, flush=True)

            step_idx += 1

            # 10. Pacing + watchdog
            elapsed = time.time() - t_loop_start
            if elapsed < t_loop_target:
                time.sleep(t_loop_target - elapsed)
                miss_streak = 0
            elif elapsed > 2.0 * t_loop_target:
                miss_streak += 1
                if miss_streak == args.watchdog_miss_threshold:
                    print(f"[watchdog] {miss_streak} consecutive missed "
                          f"deadlines (target {t_loop_target*1000:.1f}ms, "
                          f"last {elapsed*1000:.1f}ms) -> requesting e-stop",
                          flush=True)
                    safety.request_estop("watchdog")
            else:
                miss_streak = 0

    except KeyboardInterrupt:
        print("\n[deploy_real] Ctrl+C — flushing demo + safe-coast.", flush=True)
    finally:
        flushed = rec.flush()
        if flushed:
            print(f"[deploy_real] last episode -> {flushed}", flush=True)
        try:
            ctrl.close()
        except Exception:
            pass
        bridge.close()  # publishes damped commands so robot coasts
        if viewer is not None:
            viewer.close()
        if camera is not None:
            try:
                camera.close()
            except Exception:
                pass
        print("[deploy_real] done.", flush=True)


if __name__ == "__main__":
    main()
