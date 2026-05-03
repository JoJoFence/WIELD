"""Pickup env — reach env scene + table + cylinder, no extra observations.

Action space and observation layout exactly match the reach env (29-D body
action, 130-D obs with both EE pose targets), so the frozen reach policy
runs against this env unmodified. The hand DoFs are NOT exposed through the
action manager — they are driven externally by the scripted high-level
controller in `scripts/pickup_play.py`, which writes hand joint targets to
the articulation before each `env.step()` call.

Why no grip action term:
- Adding a grip action would force the policy to output 30 dims, and the
  reach policy only outputs 29. We'd then need warm-start surgery to load
  reach weights, which complicates the play loop. By keeping the action
  space at 29-D and writing hand targets externally, the reach policy plugs
  in without modification.

Why no extra object observation:
- The reach policy was trained on a fixed 130-D obs layout. Adding object
  pose to the obs would change the input dim and break the load. The
  scripted high-level handles object awareness; the low-level only needs
  pose targets.

Command resampling is set to (1000, 1000) so the env never resamples on its
own — the play script overwrites the command buffer at each step.
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass

from g1_whole_body.tasks.reach_whole_body.reach_env_cfg import (
    G1WholeBodyReachEnvCfg,
    G1WholeBodyReachSceneCfg,
)
from g1_whole_body.tasks.grasp_whole_body.mdp.events import reset_object_in_workspace


# Table + cylinder geometry. Same as the grasp env's v4 layout (table center
# pushed forward to y=0.55 so the arm has clearance during initial movement).
TABLE_SIZE = (0.40, 0.40, 0.85)
# Table moved back to world y=0.45 (front edge at y=0.25) so the cylinder
# can sit at pelvis-frame x ∈ [0.30, 0.40] — comfortably in the *interior*
# of the reach policy's trained right-hand workspace. With the reach policy
# (smooth, learned motion) instead of random PPO, the closer table doesn't
# cause the arm-collision issue we saw with from-scratch grasp training.
TABLE_CENTER = (0.15, 0.45, TABLE_SIZE[2] / 2.0)
TABLE_TOP_Z = TABLE_SIZE[2]

OBJECT_X_RANGE = (0.28, 0.36)    # pelvis frame x = world y; closer to robot for balance margin
OBJECT_Y_RANGE = (-0.18, -0.08)  # pelvis frame y; right-hand side, tightened to avoid centerline
# 0.18 in pelvis frame -> world z = 0.93, cylinder bottom 1 cm above table
# top (0.85). Spawning AT the surface (z=0.16) hit the PhysX no-overlap-
# no-contact case and the cylinder fell through.
OBJECT_Z_RANGE = (0.18, 0.18)


@configclass
class G1WholeBodyPickupSceneCfg(G1WholeBodyReachSceneCfg):
    """Reach scene + table + cylinder."""

    # Kinematic rigid body — locked in place but provides solid collision.
    # `AssetBaseCfg` + `CuboidCfg` was the natural choice but the resulting
    # static collider didn't actually catch the falling cylinder in PhysX,
    # so we use a kinematic rigid body instead (locked in space via
    # `kinematic_enabled=True`, but PhysX treats it as a real collider).
    table = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=TABLE_SIZE,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
                disable_gravity=True,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=1000.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.5, 0.35, 0.25),
                metallic=0.0,
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=TABLE_CENTER),
    )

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
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.10, 0.55, 0.91)),
    )


@configclass
class G1WholeBodyPickupEnvCfg(G1WholeBodyReachEnvCfg):
    """Reach env + table + cylinder + object reset.

    Inherits the full reach env layout (scene, observations, actions,
    rewards, terminations, events) and adds:
      - Table + cylinder via the scene override.
      - `reset_object` event — places the cylinder on the table within the
        right-hand workspace each reset.
      - Long command resampling so the play script can override commands.
    """

    scene: G1WholeBodyPickupSceneCfg = G1WholeBodyPickupSceneCfg(num_envs=4096, env_spacing=2.5)

    def __post_init__(self):
        super().__post_init__()

        # Resample less often than the episode length so the env never picks
        # a new target on its own — the play script writes commands.
        self.commands.left_ee_pose.resampling_time_range = (1000.0, 1000.0)
        self.commands.right_ee_pose.resampling_time_range = (1000.0, 1000.0)

        # Add the reset_object event. Stash spawn z for any future reward use.
        self.events.reset_object = EventTerm(
            func=reset_object_in_workspace,
            mode="reset",
            params={
                "object_cfg": SceneEntityCfg("object"),
                "robot_cfg": SceneEntityCfg("robot"),
                "pos_x_range": OBJECT_X_RANGE,
                "pos_y_range": OBJECT_Y_RANGE,
                "pos_z_range": OBJECT_Z_RANGE,
            },
        )

        # Small cylinder + light hand stiffness means the hand can't always
        # hold during disturbances. Drop the push events for play stability.
        self.events.push_robot = None
        self.events.reset_base_wrench = None
