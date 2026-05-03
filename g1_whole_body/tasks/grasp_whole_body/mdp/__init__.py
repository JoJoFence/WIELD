"""MDP term namespace for the grasp env.

Re-exports the same Isaac Lab built-ins as the reach env, plus our
grasp-specific terms (object obs, grip action, multi-phase rewards) and the
reach env's reusable bits (frame-aware EE obs, balance kernels).
"""

from isaaclab.envs.mdp import *  # noqa: F401, F403

from isaaclab_tasks.manager_based.locomotion.velocity.mdp.rewards import (  # noqa: F401
    feet_slide,
)

# Reuse the reach env's pelvis-frame EE obs (grasp policy still needs to
# know where its own hand is) and balance kernels (yaw rate, feet-in-air).
from g1_whole_body.tasks.reach_whole_body.mdp.observations import (  # noqa: F401
    ee_lin_vel_in_base_frame,
    ee_pos_in_base_frame,
    ee_quat_in_base_frame,
)
from g1_whole_body.tasks.reach_whole_body.mdp.rewards import (  # noqa: F401
    base_yaw_rate_l2,
    feet_in_air_count,
)

from .actions import GripScalarActionCfg  # noqa: F401
from .events import reset_object_in_workspace  # noqa: F401
from .observations import (  # noqa: F401
    object_lin_vel_in_base_frame,
    object_pos_in_base_frame,
    object_quat_in_base_frame,
    palm_to_object_in_base_frame,
)
from .rewards import (  # noqa: F401
    approach_palm_to_object,
    grip_close_when_near,
    hold_when_lifted,
    lift_when_grasped,
)
