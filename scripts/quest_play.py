#!/usr/bin/env python3
"""Quest 3 teleop of the G1 in the reach env, with demo recording.

Architecture (mirrors pickup_play.py's hierarchical pattern):
  - LOW LEVEL: frozen reach policy (latest checkpoint). Tracks pelvis-frame
    palm pose targets from its 130-D observation.
  - HIGH LEVEL: QuestController. Reads Quest 3 controller poses and the
    right trigger; emits (target_pose, grip) at each step.
  - GLUE: same as pickup_play — write target into the env's right_ee_pose
    command buffer; write gripper joint targets directly to the articulation.
    The 29-D body action goes through the action manager unchanged.

Demo recording:
  Each episode writes one .npz under `demos/<run_name>/episode_NNNN.npz`
  containing per-step: (obs, target_pose, grip, low_level_action,
  palm_world_pose, root_world_pose, t). This is the dataset for the
  eventual behavioral-cloning policy that replaces the human at the high
  level (and then the VLA replaces the BC policy).

Buttons:
  Right A      — recalibrate (recapture neutral references at current pose)
  Right B      — pause (target latched at last value; demo recording paused)
  Right J-press — resume from pause

Usage:
  # Stub mode (no Quest required) — sanity check the pipeline:
  python scripts/quest_play.py --num_envs 1 --stub --max_episodes 1

  # Real device, USB:
  python scripts/quest_play.py --num_envs 1 --render

  # WiFi:
  python scripts/quest_play.py --num_envs 1 --render --quest_ip 192.168.x.x
"""

import argparse
import os
import re
import sys
from datetime import datetime

from isaaclab.app import AppLauncher

sys.stdout.reconfigure(line_buffering=True)

parser = argparse.ArgumentParser(description="Quest 3 teleop of G1 reach env + demo recording.")
parser.add_argument("--task", type=str, default="Isaac-Reach-G1-WholeBody-v0")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--checkpoint", type=str, default=None,
                    help="Reach policy checkpoint. Default: latest under "
                         "logs/rsl_rl/g1_whole_body_reach/.")
parser.add_argument("--render", action="store_true", help="Show GUI (default headless).")
parser.add_argument("--stub", action="store_true",
                    help="Use stubbed Quest interface (no device required, useful for "
                         "validating the pipeline end-to-end).")
parser.add_argument("--quest_ip", type=str, default=None,
                    help="Quest IP for WiFi ADB. Omit for USB.")
parser.add_argument("--max_episodes", type=int, default=0,
                    help="Stop after recording this many episodes (0 = run forever).")
parser.add_argument("--demo_dir", type=str, default="demos",
                    help="Root directory under which per-episode .npz files are written.")
parser.add_argument("--run_name", type=str, default=None,
                    help="Subdir name for this teleop session (default: timestamp).")
parser.add_argument("--no_obs_noise", action="store_true",
                    help="Disable obs corruption — cleaner playback.")
parser.add_argument("--position_scale", type=float, default=1.0,
                    help="Quest hand position delta * this = robot palm delta.")
parser.add_argument("--no_record", action="store_true",
                    help="Skip writing demo files (just teleop).")
parser.add_argument("--no_camera", action="store_true",
                    help="Skip adding the ZED-M head camera. Faster startup; no images "
                         "in saved demos. Use for quick teleop iteration.")
parser.add_argument("--cam_width", type=int, default=320)
parser.add_argument("--cam_height", type=int, default=240)
parser.add_argument("--with_depth", action="store_true",
                    help="Also render & save the head camera's depth (distance-to-image-plane). "
                         "Adds a render pass + ~3× the per-step bytes vs RGB only. ZED-Mini "
                         "is a stereo camera and gives depth natively in real-world deploy, so "
                         "enabling sim depth keeps the input distribution consistent for "
                         "perception modules. NOT used by the trained reach policy.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

args_cli.headless = not args_cli.render
# Cameras only render if AppLauncher is told to enable them — true even
# in non-headless mode if we want sensor.data.output["rgb"] to populate.
if not args_cli.no_camera:
    args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.utils.math import quat_apply_inverse, quat_mul, quat_conjugate  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import g1_whole_body  # noqa: E402, F401  -- registers gym envs
from g1_whole_body.assets.camera_cfg import make_head_camera_cfg  # noqa: E402
from g1_teleop import QuestController, QuestControllerCfg  # noqa: E402


# Right finray gripper joint names (in the URDF).
GRIPPER_JOINT_NAMES = ["gripper_prismatic_1_R", "gripper_prismatic_2_R"]
GRIPPER_OPEN_M = 0.060   # fully open
GRIPPER_CLOSED_M = 0.0   # fully closed


def _find_latest_checkpoint(experiment_name: str) -> str | None:
    base = os.path.join("logs", "rsl_rl", experiment_name)
    if not os.path.isdir(base):
        return None
    runs = [d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))]
    if not runs:
        return None
    # Skip old runs from before the asset/gain swap.
    runs = [d for d in runs if not d.startswith(("smoke", "short_", "dr_v"))]
    if not runs:
        return None
    run_dir = max(runs, key=lambda d: os.path.getmtime(os.path.join(base, d)))
    run_path = os.path.join(base, run_dir)
    models = [f for f in os.listdir(run_path) if f.startswith("model_") and f.endswith(".pt")]
    if not models:
        return None
    models.sort(key=lambda f: int(re.findall(r"\d+", f)[0]))
    return os.path.join(run_path, models[-1])


def world_to_base(pos_w, quat_w, pelvis_pos_w, pelvis_quat_w):
    pos_b = quat_apply_inverse(pelvis_quat_w, pos_w - pelvis_pos_w)
    quat_b = quat_mul(quat_conjugate(pelvis_quat_w), quat_w)
    return pos_b, quat_b


class EpisodeRecorder:
    """Per-episode rolling buffer for teleop demo data.

    flush() writes one .npz per episode. Calling start() clears the buffers.
    All buffers are appended each step via append(). Values that are tensors
    are pulled to numpy at append time so flush is fast.
    """

    def __init__(self, out_dir: str | None):
        self.out_dir = out_dir
        if out_dir is not None:
            os.makedirs(out_dir, exist_ok=True)
        self.buffers: dict[str, list] = {}
        self.episode_idx = 0
        self.t0 = 0.0

    def start(self, t0_wall: float):
        self.buffers = {}
        self.t0 = t0_wall

    def append(self, **kwargs):
        for k, v in kwargs.items():
            if torch.is_tensor(v):
                v = v.detach().cpu().numpy()
            self.buffers.setdefault(k, []).append(v)

    def flush(self) -> str | None:
        if self.out_dir is None or not self.buffers:
            return None
        # Skip flushing degenerate "episodes" of <5 steps — these come from
        # the first reset detection at startup or from env-reset glitches.
        steps = len(next(iter(self.buffers.values())))
        if steps < 5:
            return None
        path = os.path.join(self.out_dir, f"episode_{self.episode_idx:04d}.npz")
        arrays = {}
        for k, v in self.buffers.items():
            try:
                arrays[k] = np.stack(v, axis=0)
            except Exception as e:
                print(f"[recorder] could not stack buffer '{k}': {e}; skipping", flush=True)
        np.savez_compressed(path, **arrays)
        self.episode_idx += 1
        return f"{path}  ({steps} steps)"


def main():
    env_cfg = parse_env_cfg(args_cli.task, device="cuda:0", num_envs=args_cli.num_envs)
    if args_cli.no_obs_noise:
        env_cfg.observations.policy.enable_corruption = False

    # Add the head ZED-M camera to the scene. It's NOT in the policy's obs
    # (would change the input dim and break the trained reach policy).
    # The camera is queried directly in the play loop and written into the
    # demo .npz so future BC/VLA training has visual data.
    if not args_cli.no_camera:
        cam_data_types = ("rgb", "distance_to_image_plane") if args_cli.with_depth else ("rgb",)
        env_cfg.scene.head_camera = make_head_camera_cfg(
            prim_path="{ENV_REGEX_NS}/Robot/torso_link/HeadCamera",
            width=args_cli.cam_width,
            height=args_cli.cam_height,
            data_types=cam_data_types,
        )

    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)
    unwrapped = env.unwrapped

    # Load reach policy
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    ckpt = args_cli.checkpoint or _find_latest_checkpoint(agent_cfg.experiment_name)
    if ckpt is None:
        raise SystemExit(
            "No reach checkpoint found. Pass --checkpoint or train one first."
        )
    print(f"[quest_play] reach policy: {ckpt}", flush=True)
    runner.load(ckpt)
    policy = runner.get_inference_policy(device=agent_cfg.device)

    robot = unwrapped.scene["robot"]
    right_palm_id = robot.body_names.index("right_gripper_mount")
    left_palm_id = robot.body_names.index("left_gripper_mount")
    gripper_ids = [robot.joint_names.index(n) for n in GRIPPER_JOINT_NAMES]

    head_cam = None if args_cli.no_camera else unwrapped.scene["head_camera"]
    if head_cam is not None:
        depth_str = " + depth" if args_cli.with_depth else ""
        print(f"[quest_play] head camera: {args_cli.cam_width}×{args_cli.cam_height} RGB{depth_str}", flush=True)

    right_cmd_term = unwrapped.command_manager._terms["right_ee_pose"]
    left_cmd_term = unwrapped.command_manager._terms["left_ee_pose"]

    # QuestController
    quest_cfg = QuestControllerCfg(
        stub=args_cli.stub,
        ip_address=args_cli.quest_ip,
        position_scale=args_cli.position_scale,
        use_right=True,
        use_left=False,
    )
    ctrl = QuestController(quest_cfg, num_envs=unwrapped.num_envs, device=str(unwrapped.device))

    # Demo recorder
    run_name = args_cli.run_name or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    demo_dir = None if args_cli.no_record else os.path.join(args_cli.demo_dir, run_name)
    recorder = EpisodeRecorder(demo_dir)
    if demo_dir is not None:
        print(f"[quest_play] recording demos -> {demo_dir}", flush=True)
    else:
        print("[quest_play] demo recording disabled (--no_record)", flush=True)

    # ---- Reset + initial calibration ----
    obs, _ = env.reset()

    def _calibrate():
        pelvis_pos_w = robot.data.root_pos_w
        pelvis_quat_w = robot.data.root_quat_w
        rp_w = robot.data.body_pos_w[:, right_palm_id]
        rq_w = robot.data.body_quat_w[:, right_palm_id]
        rp_b, rq_b = world_to_base(rp_w, rq_w, pelvis_pos_w, pelvis_quat_w)
        ctrl.calibrate(right_palm_pos_b=rp_b, right_palm_quat_b=rq_b)
        print("[quest_play] calibrated.", flush=True)

    _calibrate()

    # Hold left palm at its reset pose (reach env expects both commands).
    pelvis_pos_w = robot.data.root_pos_w
    pelvis_quat_w = robot.data.root_quat_w
    lp_w = robot.data.body_pos_w[:, left_palm_id]
    lq_w = robot.data.body_quat_w[:, left_palm_id]
    lp_b, lq_b = world_to_base(lp_w, lq_w, pelvis_pos_w, pelvis_quat_w)
    left_pose_b_held = torch.cat([lp_b, lq_b], dim=-1)

    print("[quest_play] running. press right A=recalibrate, B=pause, R-stick=resume.", flush=True)
    recorder.start(t0_wall=0.0)
    step = 0
    episodes_completed = 0

    with torch.no_grad():
        while simulation_app.is_running():
            # 1. Quest -> command
            cmd = ctrl.step()
            if cmd["recalibrate_requested"]:
                _calibrate()

            right_pose_b = torch.cat([cmd["right_target_pos_b"], cmd["right_target_quat_b"]], dim=-1)
            right_cmd_term.pose_command_b[:] = right_pose_b
            left_cmd_term.pose_command_b[:] = left_pose_b_held

            # 2. Gripper joint targets (write each step; persist through physics).
            grip = cmd["right_grip"]  # (N,)
            grip_clamped = grip.clamp(0.0, 1.0).unsqueeze(-1)
            # closed = lower limit (0); open = upper limit (0.060). grip=1 means closed.
            grip_target = GRIPPER_OPEN_M - grip_clamped * (GRIPPER_OPEN_M - GRIPPER_CLOSED_M)
            grip_target = grip_target.expand(-1, len(gripper_ids))
            robot.set_joint_position_target(grip_target, joint_ids=gripper_ids)

            # 3. Run reach policy
            action = policy(obs)

            # 4. Demo append (before stepping, so obs matches what policy saw).
            # rsl_rl wraps obs as a TensorDict; the policy obs is at ["policy"].
            if not args_cli.no_record and not cmd["paused"]:
                step_data = dict(
                    obs=obs["policy"][0],
                    action=action[0],
                    right_target_pos_b=cmd["right_target_pos_b"][0],
                    right_target_quat_b=cmd["right_target_quat_b"][0],
                    right_grip=cmd["right_grip"][0],
                    root_vel_cmd=cmd["root_vel_cmd"][0],
                    pelvis_pos_w=robot.data.root_pos_w[0],
                    pelvis_quat_w=robot.data.root_quat_w[0],
                    right_palm_pos_w=robot.data.body_pos_w[0, right_palm_id],
                    right_palm_quat_w=robot.data.body_quat_w[0, right_palm_id],
                    step_idx=np.int32(step),
                )
                if head_cam is not None:
                    # CameraData.output is a dict keyed by data_type. RGB
                    # comes back as (N, H, W, 4) uint8 (RGBA — alpha is just
                    # constant 255). Drop alpha to save space.
                    rgb = head_cam.data.output["rgb"][0]  # (H, W, 4) uint8
                    step_data["image_rgb"] = rgb[..., :3].contiguous().to(torch.uint8)
                    if args_cli.with_depth:
                        # (N, H, W) float32 in meters along the camera ray.
                        # +inf where the ray hits nothing (sky / clipping).
                        step_data["image_depth"] = head_cam.data.output[
                            "distance_to_image_plane"
                        ][0]
                recorder.append(**step_data)

            # 5. Step env
            obs, _, dones, _ = env.step(action)

            # 6. On episode end (terminated OR timed out), flush demo + recalibrate.
            # rsl_rl wrapper merges terminated|truncated into `dones`.
            if dones.any():
                flushed = recorder.flush()
                episodes_completed += 1
                if flushed:
                    print(f"[quest_play] episode {episodes_completed} done -> {flushed}", flush=True)
                else:
                    print(f"[quest_play] episode {episodes_completed} done (skipped — too short)", flush=True)
                recorder.start(t0_wall=0.0)
                _calibrate()
                if args_cli.max_episodes and episodes_completed >= args_cli.max_episodes:
                    print(f"[quest_play] reached --max_episodes={args_cli.max_episodes}, stopping.", flush=True)
                    break

            step += 1

    ctrl.close()
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
