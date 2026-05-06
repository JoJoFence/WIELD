"""Unitree G1 articulation config — custom URDF + BeyondMimic gains.

Asset: user-supplied URDF at `assets/g1_custom/` (in-repo, relative to the
WIELD root). This
URDF includes:
  - Stock 29 G1 DoFs (legs 12 + waist 3 + arms 14)
  - `jetson_payload` link fixed to the torso (back-mounted compute + battery)
  - Finray grippers on both wrists, each with two prismatic finger joints
    (`gripper_prismatic_1_{L,R}`, `gripper_prismatic_2_{L,R}`) — 0..60 mm
    travel, 120 N effort, 1 m/s velocity. Total open jaw gap = 12 cm.
  - Inspire hand joints replaced with finray hardware

PD gains adopted from the BeyondMimic project
(https://github.com/HybridRobotics/whole_body_tracking, file
`source/whole_body_tracking/whole_body_tracking/robots/g1.py`). They use a
natural-frequency parameterization: stiffness = armature * ω_n²,
damping = 2 * ζ * armature * ω_n, with ω_n = 10 Hz and ζ = 2.0
(overdamped). These gains are validated for sim-to-real on the G1.

Any policy trained against the previous USD asset + old gains
(dr_v6_expanded/model_5997.pt and similar) is invalidated by this change —
both the kinematics (new payload + grippers) and the dynamics (new gains)
differ. Plan: retrain everything from scratch against this asset.
"""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg


# --- Motor parameterization (BeyondMimic) -----------------------------------
ARMATURE_5020 = 0.003609725   # shoulder_*, elbow, wrist_roll
ARMATURE_7520_14 = 0.010177520  # hip_yaw, hip_pitch, waist_yaw
ARMATURE_7520_22 = 0.025101925  # hip_roll, knee
ARMATURE_4010 = 0.00425       # wrist_pitch, wrist_yaw

NATURAL_FREQ = 10 * 2.0 * 3.1415926535  # 10 Hz
DAMPING_RATIO = 2.0  # overdamped — smooth, sim-to-real friendly

STIFFNESS_5020 = ARMATURE_5020 * NATURAL_FREQ**2
STIFFNESS_7520_14 = ARMATURE_7520_14 * NATURAL_FREQ**2
STIFFNESS_7520_22 = ARMATURE_7520_22 * NATURAL_FREQ**2
STIFFNESS_4010 = ARMATURE_4010 * NATURAL_FREQ**2

DAMPING_5020 = 2.0 * DAMPING_RATIO * ARMATURE_5020 * NATURAL_FREQ
DAMPING_7520_14 = 2.0 * DAMPING_RATIO * ARMATURE_7520_14 * NATURAL_FREQ
DAMPING_7520_22 = 2.0 * DAMPING_RATIO * ARMATURE_7520_22 * NATURAL_FREQ
DAMPING_4010 = 2.0 * DAMPING_RATIO * ARMATURE_4010 * NATURAL_FREQ


# --- Asset path -------------------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
G1_URDF_PATH = os.path.join(
    _REPO_ROOT, "assets", "g1_custom",
    "g1_29dof_rev_1_0_with_payloads_and_gripper.urdf",
)


G1_WHOLE_BODY_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=G1_URDF_PATH,
        fix_base=False,
        # Capsules collide much more cleanly than thin cylinder primitives in
        # PhysX — same approach BeyondMimic uses on this URDF.
        replace_cylinders_with_capsules=True,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            fix_root_link=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
        # Zero out URDF-defined PD gains so the actuator groups below are the
        # single source of truth for stiffness/damping.
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # BeyondMimic init pose. URDFs use the standard ROS convention
        # (+x forward, +z up) so no Z-axis spawn rotation is needed
        # (unlike the old USD asset which required +90° Z to face +y world).
        pos=(0.0, 0.0, 0.76),
        joint_pos={
            ".*_hip_pitch_joint": -0.312,
            ".*_knee_joint": 0.669,
            ".*_ankle_pitch_joint": -0.363,
            ".*_elbow_joint": 0.6,
            "left_shoulder_roll_joint": 0.2,
            "left_shoulder_pitch_joint": 0.2,
            "right_shoulder_roll_joint": -0.2,
            "right_shoulder_pitch_joint": 0.2,
            # Finray grippers default to fully open (60 mm = upper limit).
            "gripper_prismatic_._.": 0.060,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_hip_yaw_joint",
                ".*_hip_roll_joint",
                ".*_hip_pitch_joint",
                ".*_knee_joint",
            ],
            effort_limit_sim={
                ".*_hip_yaw_joint": 88.0,
                ".*_hip_roll_joint": 139.0,
                ".*_hip_pitch_joint": 88.0,
                ".*_knee_joint": 139.0,
            },
            velocity_limit_sim={
                ".*_hip_yaw_joint": 32.0,
                ".*_hip_roll_joint": 20.0,
                ".*_hip_pitch_joint": 32.0,
                ".*_knee_joint": 20.0,
            },
            stiffness={
                ".*_hip_pitch_joint": STIFFNESS_7520_14,
                ".*_hip_roll_joint": STIFFNESS_7520_22,
                ".*_hip_yaw_joint": STIFFNESS_7520_14,
                ".*_knee_joint": STIFFNESS_7520_22,
            },
            damping={
                ".*_hip_pitch_joint": DAMPING_7520_14,
                ".*_hip_roll_joint": DAMPING_7520_22,
                ".*_hip_yaw_joint": DAMPING_7520_14,
                ".*_knee_joint": DAMPING_7520_22,
            },
            armature={
                ".*_hip_pitch_joint": ARMATURE_7520_14,
                ".*_hip_roll_joint": ARMATURE_7520_22,
                ".*_hip_yaw_joint": ARMATURE_7520_14,
                ".*_knee_joint": ARMATURE_7520_22,
            },
        ),
        "feet": ImplicitActuatorCfg(
            joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            effort_limit_sim=50.0,
            velocity_limit_sim=37.0,
            stiffness=2.0 * STIFFNESS_5020,
            damping=2.0 * DAMPING_5020,
            armature=2.0 * ARMATURE_5020,
        ),
        "waist": ImplicitActuatorCfg(
            joint_names_expr=["waist_roll_joint", "waist_pitch_joint"],
            effort_limit_sim=50.0,
            velocity_limit_sim=37.0,
            stiffness=2.0 * STIFFNESS_5020,
            damping=2.0 * DAMPING_5020,
            armature=2.0 * ARMATURE_5020,
        ),
        "waist_yaw": ImplicitActuatorCfg(
            joint_names_expr=["waist_yaw_joint"],
            effort_limit_sim=88.0,
            velocity_limit_sim=32.0,
            stiffness=STIFFNESS_7520_14,
            damping=DAMPING_7520_14,
            armature=ARMATURE_7520_14,
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint",
                ".*_elbow_joint",
                ".*_wrist_roll_joint",
                ".*_wrist_pitch_joint",
                ".*_wrist_yaw_joint",
            ],
            effort_limit_sim={
                ".*_shoulder_pitch_joint": 25.0,
                ".*_shoulder_roll_joint": 25.0,
                ".*_shoulder_yaw_joint": 25.0,
                ".*_elbow_joint": 25.0,
                ".*_wrist_roll_joint": 25.0,
                ".*_wrist_pitch_joint": 5.0,
                ".*_wrist_yaw_joint": 5.0,
            },
            velocity_limit_sim={
                ".*_shoulder_pitch_joint": 37.0,
                ".*_shoulder_roll_joint": 37.0,
                ".*_shoulder_yaw_joint": 37.0,
                ".*_elbow_joint": 37.0,
                ".*_wrist_roll_joint": 37.0,
                ".*_wrist_pitch_joint": 22.0,
                ".*_wrist_yaw_joint": 22.0,
            },
            stiffness={
                ".*_shoulder_pitch_joint": STIFFNESS_5020,
                ".*_shoulder_roll_joint": STIFFNESS_5020,
                ".*_shoulder_yaw_joint": STIFFNESS_5020,
                ".*_elbow_joint": STIFFNESS_5020,
                ".*_wrist_roll_joint": STIFFNESS_5020,
                ".*_wrist_pitch_joint": STIFFNESS_4010,
                ".*_wrist_yaw_joint": STIFFNESS_4010,
            },
            damping={
                ".*_shoulder_pitch_joint": DAMPING_5020,
                ".*_shoulder_roll_joint": DAMPING_5020,
                ".*_shoulder_yaw_joint": DAMPING_5020,
                ".*_elbow_joint": DAMPING_5020,
                ".*_wrist_roll_joint": DAMPING_5020,
                ".*_wrist_pitch_joint": DAMPING_4010,
                ".*_wrist_yaw_joint": DAMPING_4010,
            },
            armature={
                ".*_shoulder_pitch_joint": ARMATURE_5020,
                ".*_shoulder_roll_joint": ARMATURE_5020,
                ".*_shoulder_yaw_joint": ARMATURE_5020,
                ".*_elbow_joint": ARMATURE_5020,
                ".*_wrist_roll_joint": ARMATURE_5020,
                ".*_wrist_pitch_joint": ARMATURE_4010,
                ".*_wrist_yaw_joint": ARMATURE_4010,
            },
        ),
        # Finray grippers — single open/close action commands all four
        # prismatic joints symmetrically (handled at the action-term level).
        # Stiffness chosen so the closed gripper produces ~10 N at 1 cm
        # error (1000 N/m × 0.01 m), enough to hold a 0.4 kg payload with
        # finray's compliant friction.
        "grippers": ImplicitActuatorCfg(
            joint_names_expr=["gripper_prismatic_._."],
            effort_limit_sim=120.0,
            velocity_limit_sim=1.0,
            stiffness=1000.0,
            damping=20.0,
            armature=0.001,
        ),
    },
)
"""Unitree G1 whole-body articulation config (custom URDF + BeyondMimic gains).

Includes back-mounted compute payload (jetson_payload link), finray grippers
on both wrists, and ZED head camera mount points (camera itself is added
separately as a Camera sensor in the env scene cfg).
"""
