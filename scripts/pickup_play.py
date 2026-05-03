#!/usr/bin/env python3
"""Hierarchical pickup demo: frozen reach policy + scripted high-level controller.

Architecture (option C from the redesign):
  - LOW LEVEL: the Phase 1 reach policy (dr_v6_expanded/model_5997.pt). It
    takes the env's 130-D obs and outputs 29-D body joint actions. We freeze
    its weights and call it inference-only.
  - HIGH LEVEL: a 5-phase state machine in this script. Reads the cylinder
    pose, emits a `(palm target pose, grip)` command at each step. The palm
    target gets written into the env's right_ee_pose command buffer, where
    the reach policy's obs sees it and the body actions track toward it.
    The grip value gets written directly to the right-hand joint targets via
    the articulation API — the action manager only handles the 29 body
    joints, so hand targets persist across step calls without conflict.

Phases:
  0 APPROACH — palm at cylinder + (0,0,+0.10) world, grip open
  1 DESCEND  — palm at cylinder world pos, grip open
  2 CLOSE    — palm held at grasp pose, grip ramping 0->1 over ~1 s
  3 LIFT     — palm at cylinder_init + (0,0,+0.20), grip closed
  4 HOLD     — palm held at lift pose, grip closed

Transitions are distance-based on palm-target separation (with a phase 2
timer for the grip-ramp).

Usage:
  python scripts/pickup_play.py --num_envs 4
  python scripts/pickup_play.py --num_envs 1 --render  (for visual debugging)
"""

import argparse
import sys

from isaaclab.app import AppLauncher

sys.stdout.reconfigure(line_buffering=True)

parser = argparse.ArgumentParser(description="Hierarchical pickup demo: frozen reach + scripted controller.")
parser.add_argument("--task", type=str, default="Isaac-Pickup-G1-WholeBody-v0")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument(
    "--checkpoint", type=str,
    default="/home/jonas/g1_env/g1_whole_body_rl/logs/rsl_rl/g1_whole_body_reach/dr_v6_expanded/model_5997.pt",
    help="Reach policy checkpoint to use as the frozen low-level controller.",
)
parser.add_argument("--render", action="store_true", help="Show GUI (default: headless).")
parser.add_argument("--max_steps", type=int, default=2000, help="0 = run forever.")
parser.add_argument("--print_every", type=int, default=20, help="Phase/state print cadence in steps.")
parser.add_argument(
    "--fixed_target", action="store_true",
    help="Bypass state machine. Hold right_ee_pose at a fixed pelvis-frame pose (well within "
         "trained workspace) for the whole episode. Diagnostic: confirms reach policy + env + "
         "command override are wired correctly without the cylinder dynamics in the loop.",
)
parser.add_argument(
    "--no_obs_noise", action="store_true",
    help="Disable obs corruption for cleaner playback (matches the reach env's --no_obs_noise).",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

args_cli.headless = not args_cli.render

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_mul, quat_conjugate  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import g1_whole_body  # noqa: E402, F401


# --- Phase constants ---
P_APPROACH = 0
P_DESCEND = 1
P_CLOSE = 2
P_LIFT = 3
P_HOLD = 4
PHASE_NAMES = ["APPROACH", "DESCEND", "CLOSE", "LIFT", "HOLD"]

# Palm pose offsets (world frame, applied to the cylinder's spawn position).
#
# All offsets keep the palm AT LEAST 10 cm above the cylinder. We're not
# actually trying to pick the cylinder up here — the v0 demo proves the
# hierarchical architecture (reach policy + scripted controller) tracks
# pose targets cleanly. Real grasping requires:
#   1. Correct palm-down orientation (currently identity quat = default
#      orientation, where the wrist sits above the palm — descending the
#      "palm" actually drives the wrist into the cylinder top)
#   2. Higher hand actuator stiffness in robot_cfg.py (kp=20 -> ~150)
#   3. Finger geometry sized to the cylinder
PRE_GRASP_OFFSET = (0.0, 0.0, 0.20)   # 20 cm above cylinder
GRASP_OFFSET = (0.0, 0.0, 0.10)       # 10 cm above cylinder (no contact)
LIFT_OFFSET = (0.0, 0.0, 0.30)        # 30 cm above cylinder

# Phase durations (seconds). Targets are linearly interpolated from the
# palm's pose at phase entry to the phase's goal pose over this duration —
# avoids the step-response throw that happens when you jump the reach
# policy's command target by 50+ cm. Tuned so the arm moves at ~human-like
# speeds (≈30 cm/s peak), comfortably within the policy's bandwidth.
APPROACH_DURATION_S = 2.5  # palm rises and traverses to pre-grasp
DESCEND_DURATION_S = 1.2   # palm lowers from pre-grasp to grasp
CLOSE_DURATION_S = 1.5     # grip ramp 0->1, palm held at grasp
LIFT_DURATION_S = 1.5      # palm rises from grasp to lift pose

GRIP_RAMP_S = 1.0
POLICY_DT = 1.0 / 50.0

# A constant pelvis-frame quaternion target for the palm. The reach policy
# was trained on roll/pitch/yaw in ±0.5 rad. We use identity (matching the
# robot's default palm orientation when standing) — top-down vs. side-grasp
# orientation tuning is a follow-up once position tracking is validated.
DEFAULT_PALM_QUAT_B = (1.0, 0.0, 0.0, 0.0)  # (w, x, y, z)


def world_to_base(pos_w, quat_w, pelvis_pos_w, pelvis_quat_w):
    """Transform a (pos, quat) pair from world frame to pelvis frame."""
    pos_b = quat_apply_inverse(pelvis_quat_w, pos_w - pelvis_pos_w)
    quat_b = quat_mul(quat_conjugate(pelvis_quat_w), quat_w)
    return pos_b, quat_b


class ScriptedGraspController:
    """Per-env state machine for a single pickup.

    All buffers are (num_envs, ...) tensors so we can drive many parallel
    envs at once. Each env independently advances through phases.

    Targets are linearly interpolated from the palm's pose at phase entry
    to the phase's goal pose over the phase duration. Phase transitions are
    time-based (when phase duration elapses), not distance-based — this is
    more predictable for a visual demo than waiting for the policy to hit a
    tolerance. A future learned high-level can replace this with adaptive
    timing.
    """

    def __init__(self, num_envs: int, device: str):
        self.num_envs = num_envs
        self.device = device
        self.phase = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.t_in_phase = torch.zeros(num_envs, device=device)
        # Cylinder spawn pos (world frame) — captured on first update so LIFT
        # has a stable reference even if the cylinder slips during CLOSE.
        self.cylinder_init_w = torch.zeros(num_envs, 3, device=device)
        self.has_init = torch.zeros(num_envs, dtype=torch.bool, device=device)
        # Palm pose (pelvis frame) at phase entry — used as the start of the
        # linear-interp trajectory toward each phase's goal pose.
        self.phase_start_pos_b = torch.zeros(num_envs, 3, device=device)
        self.phase_start_quat_b = torch.zeros(num_envs, 4, device=device)
        self.phase_start_quat_b[:, 0] = 1.0  # identity init

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self.phase[env_ids] = 0
        self.t_in_phase[env_ids] = 0.0
        if isinstance(env_ids, slice):
            self.has_init[:] = False
        else:
            self.has_init[env_ids] = False

    def update(
        self,
        cylinder_pos_w: torch.Tensor,
        palm_pos_w: torch.Tensor,
        palm_quat_w: torch.Tensor,
        pelvis_pos_w: torch.Tensor,
        pelvis_quat_w: torch.Tensor,
    ):
        """Advance state machine, return (target_pos_b, target_quat_b, grip).

        Targets are linearly interpolated from `phase_start_pos_b/quat_b`
        (palm pose at phase entry) to the phase's goal pose, over the phase
        duration. This produces a smooth ~30 cm/s arm motion instead of the
        "throw" you get when the reach policy sees a 50 cm step in target.
        """
        N = self.num_envs

        # Current palm pose in pelvis frame (used as phase_start at transitions)
        palm_pos_b = quat_apply_inverse(pelvis_quat_w, palm_pos_w - pelvis_pos_w)
        palm_quat_b = quat_mul(quat_conjugate(pelvis_quat_w), palm_quat_w)

        # Lazy init: capture cylinder spawn AND palm pose as initial phase_start.
        new_init = ~self.has_init
        if new_init.any():
            self.cylinder_init_w[new_init] = cylinder_pos_w[new_init]
            self.phase_start_pos_b[new_init] = palm_pos_b[new_init]
            self.phase_start_quat_b[new_init] = palm_quat_b[new_init]
            self.has_init[new_init] = True

        # Cylinder anchor in pelvis frame (for phase goal positions)
        cyl_init_b = quat_apply_inverse(pelvis_quat_w, self.cylinder_init_w - pelvis_pos_w)

        # --- Per-phase goal pose (pelvis frame) ---
        goal_pos_b = torch.zeros_like(palm_pos_b)
        offsets = {
            P_APPROACH: PRE_GRASP_OFFSET,
            P_DESCEND: GRASP_OFFSET,
            P_CLOSE: GRASP_OFFSET,
            P_LIFT: LIFT_OFFSET,
            P_HOLD: LIFT_OFFSET,
        }
        for phase, off in offsets.items():
            mask = (self.phase == phase)
            if mask.any():
                off_t = torch.tensor(off, device=self.device)
                # Offsets are world-frame Z displacements; with pelvis +90° z
                # rotation the world Z is the same as pelvis Z, so this works
                # even though we're adding to a pelvis-frame anchor. (For
                # non-Z offsets we would need to apply the rotation.)
                goal_pos_b[mask] = cyl_init_b[mask] + off_t

        goal_quat_b = torch.tensor(
            [DEFAULT_PALM_QUAT_B], device=self.device
        ).expand(N, 4)

        # --- Time-based progress + smooth interpolation ---
        duration = torch.tensor(
            [APPROACH_DURATION_S, DESCEND_DURATION_S, CLOSE_DURATION_S,
             LIFT_DURATION_S, 1000.0],  # HOLD = effectively forever
            device=self.device,
        )
        progress = (self.t_in_phase / duration[self.phase]).clamp(0.0, 1.0)
        progress_3 = progress.unsqueeze(-1)

        target_pos_b = self.phase_start_pos_b + progress_3 * (goal_pos_b - self.phase_start_pos_b)
        # All phase goal quats are identity, so the lerp endpoint is fixed.
        # For small rotations linear quat interp is fine; we'd want slerp if
        # a phase used a non-trivial goal orientation.
        target_quat_b = self.phase_start_quat_b + progress_3 * (goal_quat_b - self.phase_start_quat_b)
        target_quat_b = target_quat_b / (target_quat_b.norm(dim=-1, keepdim=True).clamp(min=1e-6))

        # --- Time-based transitions ---
        # Each phase transitions when its duration elapses. Capture palm
        # pose as the new phase_start for envs that just transitioned, so
        # the next phase begins its lerp from the actual current palm.
        transitioned = torch.zeros(N, dtype=torch.bool, device=self.device)

        moved = (self.phase == P_APPROACH) & (self.t_in_phase >= APPROACH_DURATION_S)
        if moved.any():
            self.phase[moved] = P_DESCEND
            self.t_in_phase[moved] = 0.0
            transitioned |= moved

        moved = (self.phase == P_DESCEND) & (self.t_in_phase >= DESCEND_DURATION_S)
        if moved.any():
            self.phase[moved] = P_CLOSE
            self.t_in_phase[moved] = 0.0
            transitioned |= moved

        moved = (self.phase == P_CLOSE) & (self.t_in_phase >= CLOSE_DURATION_S)
        if moved.any():
            self.phase[moved] = P_LIFT
            self.t_in_phase[moved] = 0.0
            transitioned |= moved

        moved = (self.phase == P_LIFT) & (self.t_in_phase >= LIFT_DURATION_S)
        if moved.any():
            self.phase[moved] = P_HOLD
            self.t_in_phase[moved] = 0.0
            transitioned |= moved

        if transitioned.any():
            self.phase_start_pos_b[transitioned] = palm_pos_b[transitioned]
            self.phase_start_quat_b[transitioned] = palm_quat_b[transitioned]

        # --- Grip ---
        grip = torch.zeros(N, device=self.device)
        is_close = (self.phase == P_CLOSE)
        is_lift_or_hold = (self.phase == P_LIFT) | (self.phase == P_HOLD)
        ramp_frac = (self.t_in_phase / GRIP_RAMP_S).clamp(0.0, 1.0)
        grip[is_close] = ramp_frac[is_close]
        grip[is_lift_or_hold] = 1.0

        # Tick timer
        self.t_in_phase += POLICY_DT

        return target_pos_b, target_quat_b, grip


def find_hand_joint_ids(robot, hand_joint_names):
    """Return tensor of dof indices for the given joint names (in articulation order)."""
    ids = []
    for name in hand_joint_names:
        ids.append(robot.joint_names.index(name))
    return torch.tensor(ids, dtype=torch.long, device=robot.device)


def main():
    env_cfg = parse_env_cfg(args_cli.task, device="cuda:0", num_envs=args_cli.num_envs)
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")

    if args_cli.no_obs_noise:
        env_cfg.observations.policy.enable_corruption = False
        print("[pickup] obs corruption disabled", flush=True)

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)
    unwrapped = env.unwrapped

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    print(f"[pickup] loading reach policy: {args_cli.checkpoint}", flush=True)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=agent_cfg.device)

    # Hand joint setup (right hand only, 7 DoFs)
    RIGHT_HAND_JOINT_NAMES = [
        "right_hand_index_0_joint", "right_hand_index_1_joint",
        "right_hand_middle_0_joint", "right_hand_middle_1_joint",
        "right_hand_thumb_0_joint", "right_hand_thumb_1_joint",
        "right_hand_thumb_2_joint",
    ]
    robot = unwrapped.scene["robot"]
    obj = unwrapped.scene["object"]
    hand_ids = find_hand_joint_ids(robot, RIGHT_HAND_JOINT_NAMES)
    hand_limits = robot.data.soft_joint_pos_limits[0, hand_ids].clone()
    hand_lower = hand_limits[:, 0]
    hand_upper = hand_limits[:, 1]

    # Body link ids — gripper mount is the fixed wrist body the finray
    # hardware attaches to. Same role as the old Inspire palm link for
    # pose tracking purposes.
    right_palm_id = robot.body_names.index("right_gripper_mount")
    left_palm_id = robot.body_names.index("left_gripper_mount")

    # Command term references (we'll write directly to their internal buffers)
    right_cmd_term = unwrapped.command_manager._terms["right_ee_pose"]
    left_cmd_term = unwrapped.command_manager._terms["left_ee_pose"]

    # Controller (one per env)
    ctrl = ScriptedGraspController(unwrapped.num_envs, unwrapped.device)

    # ---- Reset env ----
    obs, _ = env.reset()
    ctrl.reset()

    # Capture left palm pose at reset and hold it as the left target
    # (so the policy keeps the left arm neutral instead of tracking a random
    # resampled goal).
    pelvis_pos_w = robot.data.root_pos_w
    pelvis_quat_w = robot.data.root_quat_w
    left_palm_w = robot.data.body_pos_w[:, left_palm_id]
    left_palm_quat_w = robot.data.body_quat_w[:, left_palm_id]
    left_pos_b, left_quat_b = world_to_base(left_palm_w, left_palm_quat_w, pelvis_pos_w, pelvis_quat_w)
    left_pose_b = torch.cat([left_pos_b, left_quat_b], dim=-1)

    print("[pickup] starting rollout. phases per env, palm-target dist (mean):", flush=True)
    step = 0
    with torch.no_grad():
        while simulation_app.is_running():
            # --- Read current state ---
            pelvis_pos_w = robot.data.root_pos_w
            pelvis_quat_w = robot.data.root_quat_w
            cylinder_pos_w = obj.data.root_pos_w
            palm_pos_w = robot.data.body_pos_w[:, right_palm_id]
            palm_quat_w = robot.data.body_quat_w[:, right_palm_id]

            # --- High-level scripted controller ---
            if args_cli.fixed_target:
                tgt_pos_b = torch.tensor([[0.30, -0.10, 0.30]], device=unwrapped.device).expand(unwrapped.num_envs, 3)
                tgt_quat_b = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=unwrapped.device).expand(unwrapped.num_envs, 4)
                grip = torch.zeros(unwrapped.num_envs, device=unwrapped.device)
            else:
                tgt_pos_b, tgt_quat_b, grip = ctrl.update(
                    cylinder_pos_w, palm_pos_w, palm_quat_w, pelvis_pos_w, pelvis_quat_w
                )

            # --- Write commands ---
            # right_ee_pose: scripted target
            right_pose_b = torch.cat([tgt_pos_b, tgt_quat_b], dim=-1)
            right_cmd_term.pose_command_b[:] = right_pose_b
            # left_ee_pose: held at left palm's reset pose
            left_cmd_term.pose_command_b[:] = left_pose_b

            # --- Write hand joint targets (linear interp lower/upper by grip) ---
            grip_expanded = grip.unsqueeze(-1).expand(-1, hand_ids.shape[0])
            hand_targets = hand_lower + grip_expanded * (hand_upper - hand_lower)
            robot.set_joint_position_target(hand_targets, joint_ids=hand_ids.tolist())

            # --- Run reach policy (29-D body action) ---
            actions = policy(obs)

            # --- Step env ---
            obs, _, _, _ = env.step(actions)

            # --- Logging ---
            if step % args_cli.print_every == 0:
                phase_counts = torch.bincount(ctrl.phase, minlength=5).cpu().tolist()
                tgt_pos_w = pelvis_pos_w + quat_apply(pelvis_quat_w, tgt_pos_b)
                dist_world = torch.norm(palm_pos_w - tgt_pos_w, dim=-1).mean().item()
                cyl_z_lift = (cylinder_pos_w[:, 2] - ctrl.cylinder_init_w[:, 2]).mean().item()
                grip_mean = grip.mean().item()
                print(
                    f"  step {step:4d}  phases={phase_counts}  "
                    f"|palm-tgt|={dist_world:.3f}m  cyl_lift={cyl_z_lift:+.3f}m  "
                    f"grip={grip_mean:.2f}",
                    flush=True,
                )

            # --- Reset detection ---
            # (env auto-resets per-env at terminations; rsl_rl wrapper handles
            # this internally — we just need to reset our state machine for
            # those envs. Simplest: reset all when most envs reset.)
            if hasattr(unwrapped, 'episode_length_buf'):
                fresh = unwrapped.episode_length_buf < 2
                if fresh.any():
                    ids = fresh.nonzero(as_tuple=False).squeeze(-1)
                    ctrl.reset(ids)

            step += 1
            if args_cli.max_steps and step >= args_cli.max_steps:
                break

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
