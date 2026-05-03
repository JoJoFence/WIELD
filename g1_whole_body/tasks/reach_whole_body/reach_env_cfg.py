"""Whole-body reaching env — skeleton.

Minimum-viable config: scene, actions, base observations, target command,
basic resets, and episode time-out. No task rewards, no curriculum, no fall
termination yet — those land in subsequent increments once we've verified
the robot spawns and holds its standing pose under PD.

Frame conventions:
- Targets are sampled in the articulation's root frame (`pelvis`) and
  delivered to the policy via `generated_commands`. Upper-body env used
  `waist_yaw_link` as the base; we switch to `pelvis` because the base is
  unfixed.
- Base linear/angular velocity and projected gravity are expressed in the
  robot's base frame (Isaac Lab default for `mdp.base_*_vel` / `mdp.projected_gravity`).

Joint ordering in the action space matches the Unitree SDK ordering used by
the existing hardware deployment stack (legs 0–11, waist 12–14, arms 15–28),
so joint reordering on deploy stays minimal. Hand DoFs are held at neutral
by the `hands` actuator group in the robot cfg and are excluded from the
policy action space for Phase 1.
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp.actions import JointPositionActionCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from . import mdp

from g1_whole_body.assets import G1_WHOLE_BODY_CFG

# Frame / link names (custom URDF with finray grippers + Jetson payload).
# `*_gripper_mount` is a fixed body on the wrist where the finray hardware
# attaches — it's our "hand position" for pose tracking. The Inspire-hand
# `*_hand_palm_link` from the previous USD is gone.
PELVIS_FRAME = "pelvis"
LEFT_EE_FRAME = "left_gripper_mount"
RIGHT_EE_FRAME = "right_gripper_mount"
LEFT_FOOT_FRAME = "left_ankle_roll_link"
RIGHT_FOOT_FRAME = "right_ankle_roll_link"

# Control rate: 50 Hz. Physics at 200 Hz — same as before. With the new
# BeyondMimic gains the waist is no longer kp=5000 (it's ~28-40 now), so
# the previous "100 Hz collapses through stance" concern is gone, but we
# keep 200 Hz for consistency with the BeyondMimic training setup.
DECIMATION = 4
SIM_DT = 1.0 / 200.0
EPISODE_LENGTH_S = 10.0

# 29 body joints. Order is interpreted as a *filter* by IsaacLab — the
# action manager actually emits the joints in the articulation's BFS order
# (see feedback_isaaclab_joint_order.md), regardless of the order here.
# The 4 finray prismatic joints are NOT included; they are held at default
# (open) by the "grippers" actuator group in the robot cfg, and any gripper
# control is added as a separate action term per task.
CONTROLLED_JOINT_NAMES = [
    # Left leg
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    # Right leg
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    # Waist
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    # Left arm
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    # Right arm
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]


##
# Scene
##

@configclass
class G1WholeBodyReachSceneCfg(InteractiveSceneCfg):
    """Scene: ground, lights, and the 29-DoF G1 with an unfixed base."""

    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )

    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)),
    )

    distant_light = AssetBaseCfg(
        prim_path="/World/DistantLight",
        spawn=sim_utils.DistantLightCfg(intensity=3000.0, color=(1.0, 1.0, 1.0)),
        init_state=AssetBaseCfg.InitialStateCfg(rot=(0.738, 0.477, 0.477, 0.0)),
    )

    robot: ArticulationCfg = G1_WHOLE_BODY_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # Contact sensor across all robot bodies; we filter by body_names when
    # consuming it (feet for slide/air-time, pelvis/torso/arms for illegal
    # contact / fall detection).
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,
        track_air_time=True,
    )


##
# Actions
##

@configclass
class ActionsCfg:
    """Joint position control over all 29 locomanipulation DoFs."""

    joint_pos = JointPositionActionCfg(
        asset_name="robot",
        joint_names=CONTROLLED_JOINT_NAMES,
        # action_scale=0.5 sized to the new (much softer) BeyondMimic gains.
        # Per BeyondMimic: target action_scale ~= 0.25 * effort_limit / kp.
        # For shoulder (kp=14, effort=25 N·m): ~0.44. For knee (kp=99,
        # effort=139): ~0.35. 0.5 is a safe shared value that lets the
        # policy span the full effort range without saturating, and stays
        # under joint position limits at all but the most extreme joints.
        scale=0.5,
        use_default_offset=True,
    )


##
# Commands
##

@configclass
class CommandsCfg:
    """Target poses in the robot's base (pelvis) frame.

    Stage-0 workspace only for now — roughly at standing-hand height, within
    arm reach of the default stance. Curriculum expansion comes in a later
    increment.
    """

    left_ee_pose = mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name=LEFT_EE_FRAME,
        resampling_time_range=(4.0, 6.0),
        debug_vis=True,
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(0.15, 0.45),
            pos_y=(0.05, 0.30),
            pos_z=(0.05, 0.50),
            roll=(-0.5, 0.5),
            pitch=(-0.5, 0.5),
            yaw=(-0.5, 0.5),
        ),
    )

    right_ee_pose = mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name=RIGHT_EE_FRAME,
        resampling_time_range=(4.0, 6.0),
        debug_vis=True,
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(0.15, 0.45),
            pos_y=(-0.30, -0.05),
            pos_z=(0.05, 0.50),
            roll=(-0.5, 0.5),
            pitch=(-0.5, 0.5),
            yaw=(-0.5, 0.5),
        ),
    )


##
# Observations
##

@configclass
class ObservationsCfg:
    """Policy observations.

    Proprioception on the 29 controlled DoFs + base state + target commands +
    action history. EE error / velocity terms will be added alongside the
    reward terms that consume them.
    """

    @configclass
    class PolicyCfg(ObsGroup):
        # Proprioception (29 DoFs — excludes hand joints). Noise magnitudes
        # match IsaacLab's G1 locomotion env: ±0.01 rad encoder jitter, ±1.5
        # rad/s velocity estimate noise.
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            noise=Unoise(n_min=-0.01, n_max=0.01),
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=CONTROLLED_JOINT_NAMES)},
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            noise=Unoise(n_min=-1.5, n_max=1.5),
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=CONTROLLED_JOINT_NAMES)},
        )

        # Base state (robot base frame). Noise approximates IMU errors —
        # larger on linear velocity since that's the noisier estimate on
        # real hardware.
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))

        # Task — targets in pelvis frame (7D each: 3 pos + 4 quat)
        left_target = ObsTerm(func=mdp.generated_commands, params={"command_name": "left_ee_pose"})
        right_target = ObsTerm(func=mdp.generated_commands, params={"command_name": "right_ee_pose"})

        # Current EE state in pelvis frame (3+4+3 per hand) — lets the policy
        # compute task error directly instead of learning the world→base map.
        left_ee_pos = ObsTerm(
            func=mdp.ee_pos_in_base_frame,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=LEFT_EE_FRAME)},
        )
        left_ee_quat = ObsTerm(
            func=mdp.ee_quat_in_base_frame,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=LEFT_EE_FRAME)},
        )
        left_ee_lin_vel = ObsTerm(
            func=mdp.ee_lin_vel_in_base_frame,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=LEFT_EE_FRAME)},
        )
        right_ee_pos = ObsTerm(
            func=mdp.ee_pos_in_base_frame,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=RIGHT_EE_FRAME)},
        )
        right_ee_quat = ObsTerm(
            func=mdp.ee_quat_in_base_frame,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=RIGHT_EE_FRAME)},
        )
        right_ee_lin_vel = ObsTerm(
            func=mdp.ee_lin_vel_in_base_frame,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=RIGHT_EE_FRAME)},
        )

        # Action history
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


##
# Events
##

@configclass
class EventCfg:
    """Resets + domain randomization.

    - Startup: one-shot physics randomization (material friction, body mass,
      CoM offset, actuator gains) — samples a different physics per env at
      init. IsaacLab's implicit-actuator path requires these at startup.
    - Reset: per-episode joint/base perturbation + a small external wrench
      impulse so the policy learns to reject transient disturbances.
    - Interval: periodic base-velocity push every 8–12 s, simulating shoves
      or uneven ground. Keeps the balance policy robust past steady state.
    """

    # ---------- startup DR ----------
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.4, 1.2),
            "dynamic_friction_range": (0.4, 1.2),
            "restitution_range": (0.0, 0.1),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )

    # Mass scaling on the pelvis accounts for payload / battery weight
    # variation; keeps limb masses fixed so EE dynamics stay consistent.
    pelvis_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="pelvis"),
            "mass_distribution_params": (0.85, 1.15),
            "operation": "scale",
        },
    )

    pelvis_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="pelvis"),
            "com_range": {"x": (-0.03, 0.03), "y": (-0.03, 0.03), "z": (-0.02, 0.02)},
        },
    )

    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.85, 1.15),
            "damping_distribution_params": (0.85, 1.15),
            "operation": "scale",
            "distribution": "log_uniform",
        },
    )

    # ---------- reset DR ----------
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "position_range": (-0.10, 0.10),
            "velocity_range": (-0.05, 0.05),
        },
    )

    reset_robot_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.05, 0.05),
                "y": (-0.05, 0.05),
                "z": (0.0, 0.0),
                "roll": (-0.05, 0.05),
                "pitch": (-0.05, 0.05),
                "yaw": (-0.20, 0.20),
            },
            "velocity_range": {
                "x": (-0.1, 0.1),
                "y": (-0.1, 0.1),
                "z": (0.0, 0.0),
                "roll": (-0.1, 0.1),
                "pitch": (-0.1, 0.1),
                "yaw": (-0.1, 0.1),
            },
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    # Small per-episode impulse on the pelvis (persists until the next reset
    # because external forces are latched) — models a held payload or
    # persistent external push.
    reset_base_wrench = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="pelvis"),
            "force_range": (-5.0, 5.0),
            "torque_range": (-1.0, 1.0),
        },
    )

    # ---------- interval DR ----------
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(8.0, 12.0),
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "yaw": (-0.3, 0.3),
            },
        },
    )


##
# Rewards
##

# Joint-group regex lists used by regularization / energy penalties.
_LEG_JOINTS = [".*_hip_.*_joint", ".*_knee_joint", ".*_ankle_.*_joint"]
_LEG_STANCE_JOINTS = [".*_hip_yaw_joint", ".*_hip_roll_joint", ".*_ankle_.*_joint"]
# Hip-pitch + knee — left out of `_LEG_STANCE_JOINTS` originally to allow
# squatting for low targets, but the v3 policy abused that freedom into a
# wide-base squat. A modest L1 deviation penalty here pulls the legs back
# to default unless reaching genuinely demands a crouch.
_LEG_PITCH_KNEE_JOINTS = [".*_hip_pitch_joint", ".*_knee_joint"]
_WAIST_JOINTS = ["waist_.*_joint"]
_ARM_JOINTS = [
    ".*_shoulder_.*_joint",
    ".*_elbow_joint",
    ".*_wrist_.*_joint",
]


@configclass
class RewardsCfg:
    """Reward layout — three groups:

    1. Task tracking (per hand): multi-level tanh kernels for both position
       and orientation — coarse for gradient at any distance, fine for
       precision near-target. Weights tuned to dominate regularization once
       close.
    2. Balance / stance: alive bonus, termination penalty, upright penalty,
       feet-slide penalty. Together they build an "stay on your feet" basin.
    3. Regularization: action smoothness, dof acceleration / torque, and
       joint-deviation penalties on leg-stance / waist joints — biases the
       policy toward minimal-motion solutions unless the task demands more.
    """

    # ---------- task tracking (per hand) ----------
    left_pos_coarse = RewTerm(
        func=mdp.position_command_error_tanh,
        weight=1.5,
        params={
            "std": 0.2,
            "command_name": "left_ee_pose",
            "asset_cfg": SceneEntityCfg("robot", body_names=LEFT_EE_FRAME),
        },
    )
    left_pos_fine = RewTerm(
        func=mdp.position_command_error_tanh,
        weight=1.0,
        params={
            "std": 0.05,
            "command_name": "left_ee_pose",
            "asset_cfg": SceneEntityCfg("robot", body_names=LEFT_EE_FRAME),
        },
    )
    # Orientation: multi-level tanh (coarse + fine). A bare L2 term saturates
    # when targets are far and fights the position gains once close; coarse
    # (std=1.5) keeps gradient across ~π rad and fine (std=0.3) tightens the
    # basin near-target. Same structure as upper-body env that trained cleanly.
    left_orient_coarse = RewTerm(
        func=mdp.orientation_command_error_tanh,
        weight=1.0,
        params={
            "std": 1.5,
            "command_name": "left_ee_pose",
            "asset_cfg": SceneEntityCfg("robot", body_names=LEFT_EE_FRAME),
        },
    )
    left_orient_fine = RewTerm(
        func=mdp.orientation_command_error_tanh,
        weight=0.5,
        params={
            # 0.3 → 0.5 → 0.7. v5 orient_fine saturated at ~0.39/0.5 max,
            # meaning the policy was riding the peak of the tanh gradient and
            # paying for it with wrist twitch. Widening further softens that
            # peak; we trade a fraction of orient accuracy for smoother hands.
            "std": 0.7,
            "command_name": "left_ee_pose",
            "asset_cfg": SceneEntityCfg("robot", body_names=LEFT_EE_FRAME),
        },
    )
    right_pos_coarse = RewTerm(
        func=mdp.position_command_error_tanh,
        weight=1.5,
        params={
            "std": 0.2,
            "command_name": "right_ee_pose",
            "asset_cfg": SceneEntityCfg("robot", body_names=RIGHT_EE_FRAME),
        },
    )
    right_pos_fine = RewTerm(
        func=mdp.position_command_error_tanh,
        weight=1.0,
        params={
            "std": 0.05,
            "command_name": "right_ee_pose",
            "asset_cfg": SceneEntityCfg("robot", body_names=RIGHT_EE_FRAME),
        },
    )
    right_orient_coarse = RewTerm(
        func=mdp.orientation_command_error_tanh,
        weight=1.0,
        params={
            "std": 1.5,
            "command_name": "right_ee_pose",
            "asset_cfg": SceneEntityCfg("robot", body_names=RIGHT_EE_FRAME),
        },
    )
    right_orient_fine = RewTerm(
        func=mdp.orientation_command_error_tanh,
        weight=0.5,
        params={
            "std": 0.7,
            "command_name": "right_ee_pose",
            "asset_cfg": SceneEntityCfg("robot", body_names=RIGHT_EE_FRAME),
        },
    )

    # ---------- balance / stance ----------
    alive = RewTerm(func=mdp.is_alive, weight=0.5)
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)
    flat_orientation = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)
    # flat_orientation penalizes pose, not rate. Small roll/pitch rate damper
    # keeps the upright recovery from oscillating when rejecting pushes.
    base_rp_rate = RewTerm(
        func=mdp.ang_vel_xy_l2,
        weight=-0.05,
    )
    # Direct yaw-rate penalty — joint_dev terms only constrain segments
    # relative to each other, so a uniform body pivot is otherwise free.
    base_yaw_rate = RewTerm(
        func=mdp.base_yaw_rate_l2,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    # 10× stronger than the initial -0.1 — at -0.1 the policy was happy to
    # skate under tracking pressure (raw slide ~0.5/episode). -1.0 makes
    # planted-foot stance the dominant low-cost solution.
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[LEFT_FOOT_FRAME, RIGHT_FOOT_FRAME]),
            "asset_cfg": SceneEntityCfg("robot", body_names=[LEFT_FOOT_FRAME, RIGHT_FOOT_FRAME]),
        },
    )
    # `feet_slide` only fires while a foot is in contact, so the v2 policy
    # learned to lift+swing+land for free. This term penalizes the count of
    # feet currently off the ground each step — closes the loophole and
    # forces a planted dual-stance unless the policy genuinely needs to step
    # (which it doesn't, for stationary reach).
    feet_in_air = RewTerm(
        func=mdp.feet_in_air_count,
        weight=-2.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[LEFT_FOOT_FRAME, RIGHT_FOOT_FRAME]),
        },
    )

    # ---------- regularization ----------
    # 5× stronger to suppress the high-frequency arm jitter the v1 policy
    # learned. Combined with action_scale=0.25 this caps usable bandwidth.
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    # Penalize raw action magnitude — pulls the policy toward small,
    # near-default outputs when not actively reaching. Complements
    # action_rate (which only constrains *changes*).
    action_mag = RewTerm(func=mdp.action_l2, weight=-0.005)
    # Direct velocity brake on every controlled joint — hits jitter before
    # it integrates into a large position move. Weight is small because the
    # term is L2 over 29 DoFs and includes natural reaching velocities.
    dof_vel_all = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-5.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=CONTROLLED_JOINT_NAMES)},
    )
    dof_acc_legs = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-1.0e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=_LEG_JOINTS)},
    )
    # 30× stronger than legs (v4 -5e-7 → v5 -1e-6 → v6 -3e-6). v5 still
    # showed visible hand jitter despite the 2× bump; plenty of headroom in
    # the term cost (-0.14/ep) to lean harder before it dominates.
    dof_acc_arms = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-3.0e-6,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=_ARM_JOINTS)},
    )
    # Arm-specific velocity brake, on top of the whole-body dof_vel_all term.
    # Bumped v5 -1e-3 → v6 -3e-3 along with dof_acc_arms; the two together
    # damp arm motion at both velocity and acceleration levels.
    dof_vel_arms = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-3.0e-3,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=_ARM_JOINTS)},
    )
    dof_torques_legs = RewTerm(
        func=mdp.joint_torques_l2,
        weight=-1.5e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=_LEG_JOINTS)},
    )
    # Penalize hip-yaw/roll + ankle deviation from default — keeps feet flat
    # and toes forward. Hip-pitch/knee are unconstrained since squatting is a
    # valid reaching strategy.
    joint_dev_leg_stance = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.2,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=_LEG_STANCE_JOINTS)},
    )
    # Closes the squat/split loophole that v3 found.
    joint_dev_leg_pitch_knee = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.15,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=_LEG_PITCH_KNEE_JOINTS)},
    )
    # Bumped from -0.1 → -0.25 — the v3 torso jittered while balancing on a
    # wide stance. Stronger anchor to default kills the active-balance motion
    # by removing the policy's incentive to twist.
    joint_dev_waist = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.25,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=_WAIST_JOINTS)},
    )
    # Light bias toward neutral arm pose when not actively reaching — keeps
    # the policy from leaving arms in extreme configurations between targets.
    # Small enough not to fight active tracking.
    joint_dev_arm = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=_ARM_JOINTS)},
    )


##
# Terminations
##

@configclass
class TerminationsCfg:
    """Time-out + fall detection (root-too-low or tilted-too-far)."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    root_too_low = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": 0.4},
    )

    base_tilted = DoneTerm(
        func=mdp.bad_orientation,
        params={"limit_angle": 0.7},
    )


##
# Env cfg
##

@configclass
class G1WholeBodyReachEnvCfg(ManagerBasedRLEnvCfg):
    """Whole-body G1 reaching environment (skeleton)."""

    scene: G1WholeBodyReachSceneCfg = G1WholeBodyReachSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self):
        self.decimation = DECIMATION
        self.episode_length_s = EPISODE_LENGTH_S

        self.sim.dt = SIM_DT
        self.sim.render_interval = self.decimation
        self.sim.physics_material = sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        )
