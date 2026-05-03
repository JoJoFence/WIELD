"""Whole-body grasp env — Phase 2 MVP.

Right-hand-only grasp of a floating cylinder. Borrows the reach env's whole
balance/regularization/DR machinery and only swaps the task-specific layers:

  scene       — adds a cylinder rigid object (gravity disabled)
  actions     — adds a 1-D grip scalar (action dim = 30)
  observations— drops EE-pose targets, adds object pose / velocity / palm-to-
                 object delta. Keeps right-hand EE obs since the policy still
                 needs to know where its hand is. Drops left-hand EE obs
                 (the left hand is unused for this MVP).
  events      — adds a per-reset object-pose randomization event in the
                 robot's right-hand inner workspace
  rewards     — replaces the per-hand pos/orient tanh tracking with a
                 multi-phase grasp reward (approach -> close -> lift -> hold)

Joint ordering matches the reach env (BFS by USD tree depth — see
feedback_isaaclab_joint_order.md). The grip is the last action dim.
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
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

# Frame / link names (match the 29-DoF-with-hand USD)
PELVIS_FRAME = "pelvis"
LEFT_EE_FRAME = "left_gripper_mount"
RIGHT_EE_FRAME = "right_gripper_mount"
LEFT_FOOT_FRAME = "left_ankle_roll_link"
RIGHT_FOOT_FRAME = "right_ankle_roll_link"

DECIMATION = 4
SIM_DT = 1.0 / 200.0
EPISODE_LENGTH_S = 10.0

# Body joints — same BFS order as reach env (Articulation.joint_names order;
# see feedback_isaaclab_joint_order.md). Hand DoFs are driven by the
# GripScalarAction, not by this term.
CONTROLLED_JOINT_NAMES = [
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
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

# Right-hand finray gripper: 2 prismatic joints driven symmetrically by a
# single grip scalar (handled by GripScalarAction). Replaces the 7-DoF
# Inspire hand from the previous USD.
RIGHT_HAND_JOINT_NAMES = [
    "gripper_prismatic_1_R",
    "gripper_prismatic_2_R",
]

# Table geometry (env-local world frame). Robot faces +y world due to its
# +90° Z spawn rotation, so "in front of the robot" is +y. Table is shifted
# slightly into +x to favor the right hand. Top surface at z=0.85 — close to
# pelvis height, which puts grasp targets in the deployable inner workspace.
#
# v3 placed the table front edge at y=0.20 (only ~10 cm in front of the
# chest), which let the policy slam an arm into the table edge during early
# random PPO actions and fall in 3 steps every episode. v4 pushes the table
# front edge to y=0.35 — gives the arm clearance during the noisy explore
# phase. Workspace shifts forward to keep the cylinder centered on the table.
TABLE_SIZE = (0.40, 0.40, 0.85)  # (W, D, H) — world-axis aligned
TABLE_CENTER = (0.15, 0.55, TABLE_SIZE[2] / 2.0)
TABLE_TOP_Z = TABLE_SIZE[2]  # 0.85 m

# Object spawn (pelvis frame, right side). Z is fixed so the cylinder lands
# on top of the table: pelvis_z=0.75, table_top=0.85, cylinder half-height=
# 0.06, so pelvis-frame z = 0.85 + 0.06 - 0.75 = 0.16.
# X/Y are tightened to the right half of the table top, leaving margin from
# the table edges so a perturbed spawn doesn't drop the cylinder off. The
# far x corner sits ~0.5 m from the right shoulder which is right at G1's
# max arm reach — expect the policy to fail on that corner. We accept that;
# Phase 1 had the same edge fragility and we'll tighten if needed.
OBJECT_X_RANGE = (0.40, 0.55)   # forward distance from pelvis (= world +y)
OBJECT_Y_RANGE = (-0.18, -0.02)  # right offset (= world +x for right side)
OBJECT_Z_RANGE = (0.16, 0.16)   # fixed — cylinder rests on table top


##
# Scene
##

@configclass
class G1WholeBodyGraspSceneCfg(InteractiveSceneCfg):
    """Scene: ground, lights, the 29-DoF G1, and the floating target cylinder."""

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

    # Static table. Just a cuboid collider — no rigid body, no gravity, no
    # mass. Lives in env-local world coordinates so it's the same per env.
    # Procedural cuboid (vs. the Nucleus SeattleLabTable USD that the lift
    # env reference uses) — keeps the asset deps local and there's no need
    # for a textured visual on a training-only fixture.
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=TABLE_SIZE,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.5, 0.35, 0.25),
                metallic=0.0,
            ),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=TABLE_CENTER),
    )

    # Cylinder target. Gravity ENABLED — rests on the table; the policy must
    # actually grip and lift to move it upward. (v0 of this env had gravity
    # disabled, which let the policy bump-and-let-float for free reward.)
    object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=sim_utils.CylinderCfg(
            radius=0.04,
            height=0.12,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=1,
                max_linear_velocity=10.0,
                max_angular_velocity=10.0,
                max_depenetration_velocity=5.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.4),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.85, 0.4, 0.2),
                metallic=0.1,
            ),
        ),
        # Init pose is overwritten each reset by the reset_object event;
        # this just needs to be somewhere reasonable so the asset spawns OK.
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.10, 0.40, 0.91)),
    )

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
    """Body joint position control + 1-D grip scalar.

    Order matters: the grip term must come last so the action vector is
    [body_actions(29), grip(1)] — the warm-start loader assumes the new
    output dim is appended at the end.
    """

    joint_pos = JointPositionActionCfg(
        asset_name="robot",
        joint_names=CONTROLLED_JOINT_NAMES,
        scale=0.25,
        use_default_offset=True,
    )
    grip = mdp.GripScalarActionCfg(
        asset_name="robot",
        joint_names=RIGHT_HAND_JOINT_NAMES,
    )


##
# Observations
##

@configclass
class ObservationsCfg:
    """Policy observations for grasp.

    Drops left-hand EE obs (unused for this MVP). Drops EE-pose target obs
    (no commanded pose — the object is the target). Adds object pose /
    velocity in the pelvis frame plus a palm-to-object delta vector.
    """

    @configclass
    class PolicyCfg(ObsGroup):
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

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))

        # Right palm in pelvis frame — the policy still needs to know where
        # its grasping hand is.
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

        # Object state in pelvis frame. Object pose is small (3+4+3) and the
        # palm-to-object vector is technically redundant (= object_pos -
        # right_ee_pos) but giving it explicitly accelerates learning of the
        # approach error.
        object_pos = ObsTerm(
            func=mdp.object_pos_in_base_frame,
            params={
                "object_cfg": SceneEntityCfg("object"),
                "robot_cfg": SceneEntityCfg("robot"),
            },
        )
        object_quat = ObsTerm(
            func=mdp.object_quat_in_base_frame,
            params={
                "object_cfg": SceneEntityCfg("object"),
                "robot_cfg": SceneEntityCfg("robot"),
            },
        )
        object_lin_vel = ObsTerm(
            func=mdp.object_lin_vel_in_base_frame,
            params={
                "object_cfg": SceneEntityCfg("object"),
                "robot_cfg": SceneEntityCfg("robot"),
            },
        )
        palm_to_object = ObsTerm(
            func=mdp.palm_to_object_in_base_frame,
            params={
                "object_cfg": SceneEntityCfg("object"),
                "robot_cfg": SceneEntityCfg("robot", body_names=RIGHT_EE_FRAME),
            },
        )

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
    """Same DR machinery as the reach env, plus the object reset event."""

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
                # Tightened from ±0.20 → ±0.05 since the table is fixed in
                # world frame: too much yaw and the robot ends up facing
                # away from the table, with the policy unable to rely on
                # right-hand workspace overlapping the cylinder workspace.
                "yaw": (-0.05, 0.05),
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
    reset_base_wrench = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="pelvis"),
            "force_range": (-5.0, 5.0),
            "torque_range": (-1.0, 1.0),
        },
    )
    # Place the object — must come AFTER reset_robot_base so the pelvis pose
    # used to compute the world-frame object position is the post-reset one.
    reset_object = EventTerm(
        func=mdp.reset_object_in_workspace,
        mode="reset",
        params={
            "object_cfg": SceneEntityCfg("object"),
            "robot_cfg": SceneEntityCfg("robot"),
            "pos_x_range": OBJECT_X_RANGE,
            "pos_y_range": OBJECT_Y_RANGE,
            "pos_z_range": OBJECT_Z_RANGE,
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

_LEG_JOINTS = [".*_hip_.*_joint", ".*_knee_joint", ".*_ankle_.*_joint"]
_LEG_STANCE_JOINTS = [".*_hip_yaw_joint", ".*_hip_roll_joint", ".*_ankle_.*_joint"]
_LEG_PITCH_KNEE_JOINTS = [".*_hip_pitch_joint", ".*_knee_joint"]
_WAIST_JOINTS = ["waist_.*_joint"]
_ARM_JOINTS = [
    ".*_shoulder_.*_joint",
    ".*_elbow_joint",
    ".*_wrist_.*_joint",
]


@configclass
class RewardsCfg:
    """Three groups: grasp task, balance/stance, regularization.

    Task weights are deliberately set so that `approach` dominates early
    learning (active everywhere), `lift` only kicks in once the policy has
    closed the hand near the object, and `hold` only kicks in once the
    object is meaningfully off its spawn z. Phase gating (proximity *
    grip indicator) keeps the gradient from each phase active without
    letting the policy short-circuit to "lift" via a ballistic punch.
    """

    # ---------- grasp task ----------
    approach = RewTerm(
        func=mdp.approach_palm_to_object,
        weight=1.5,
        params={
            "std": 0.20,
            "object_cfg": SceneEntityCfg("object"),
            "robot_cfg": SceneEntityCfg("robot", body_names=RIGHT_EE_FRAME),
        },
    )
    approach_fine = RewTerm(
        func=mdp.approach_palm_to_object,
        weight=1.0,
        params={
            "std": 0.05,
            "object_cfg": SceneEntityCfg("object"),
            "robot_cfg": SceneEntityCfg("robot", body_names=RIGHT_EE_FRAME),
        },
    )
    grip_close = RewTerm(
        func=mdp.grip_close_when_near,
        weight=2.0,
        params={
            "proximity_std": 0.06,
            "object_cfg": SceneEntityCfg("object"),
            "robot_cfg": SceneEntityCfg("robot", body_names=RIGHT_EE_FRAME),
        },
    )
    lift = RewTerm(
        func=mdp.lift_when_grasped,
        weight=10.0,
        params={
            "proximity_std": 0.08,
            "grip_threshold": 0.6,
            "object_cfg": SceneEntityCfg("object"),
            "robot_cfg": SceneEntityCfg("robot", body_names=RIGHT_EE_FRAME),
        },
    )
    hold = RewTerm(
        func=mdp.hold_when_lifted,
        weight=2.0,
        params={
            "lift_threshold": 0.10,
            "grip_threshold": 0.6,
            "proximity_std": 0.08,
            "object_cfg": SceneEntityCfg("object"),
            "robot_cfg": SceneEntityCfg("robot", body_names=RIGHT_EE_FRAME),
        },
    )

    # ---------- balance / stance (carried over from reach env) ----------
    alive = RewTerm(func=mdp.is_alive, weight=0.5)
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)
    flat_orientation = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)
    base_rp_rate = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    base_yaw_rate = RewTerm(
        func=mdp.base_yaw_rate_l2,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[LEFT_FOOT_FRAME, RIGHT_FOOT_FRAME]),
            "asset_cfg": SceneEntityCfg("robot", body_names=[LEFT_FOOT_FRAME, RIGHT_FOOT_FRAME]),
        },
    )
    feet_in_air = RewTerm(
        func=mdp.feet_in_air_count,
        weight=-2.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[LEFT_FOOT_FRAME, RIGHT_FOOT_FRAME]),
        },
    )

    # ---------- regularization (carried over from reach env) ----------
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    action_mag = RewTerm(func=mdp.action_l2, weight=-0.005)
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
    dof_acc_arms = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-3.0e-6,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=_ARM_JOINTS)},
    )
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
    joint_dev_leg_stance = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.2,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=_LEG_STANCE_JOINTS)},
    )
    joint_dev_leg_pitch_knee = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.15,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=_LEG_PITCH_KNEE_JOINTS)},
    )
    joint_dev_waist = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.25,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=_WAIST_JOINTS)},
    )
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
    """Time-out + fall detection."""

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
class G1WholeBodyGraspEnvCfg(ManagerBasedRLEnvCfg):
    """Whole-body G1 grasp environment — Phase 2 MVP."""

    scene: G1WholeBodyGraspSceneCfg = G1WholeBodyGraspSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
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

        # NOTE: don't carry over the lift-env PhysX tuning here. That ref
        # config sets `bounce_threshold_velocity = 0.01` (vs default ~0.5),
        # which is fine for a fixed-base Franka but causes a free-base
        # humanoid's foot-ground contacts to ring at >1 cm/s, destabilizing
        # balance immediately. v2 of this env had episode_length=3 steps
        # because of that line. If PhysX later complains about contact-pair
        # capacity at scale, re-add the gpu_*_aggregate_pairs_capacity lines
        # only — leave bounce/friction at defaults.
