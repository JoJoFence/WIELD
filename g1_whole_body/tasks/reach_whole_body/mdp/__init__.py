"""MDP term namespace for the whole-body reach env.

Re-exports Isaac Lab's built-in MDP terms so the env cfg can reference them
as `mdp.joint_pos_rel`, `mdp.time_out`, etc. Also pulls in IsaacLab's reach
reward kernels (pos/orient command error) and our frame-aware EE observations.
"""

from isaaclab.envs.mdp import *  # noqa: F401, F403

# IsaacLab's reach manipulation rewards — EE tracking kernels.
from isaaclab_tasks.manager_based.manipulation.reach.mdp.rewards import (  # noqa: F401
    orientation_command_error,
    position_command_error,
    position_command_error_tanh,
)

# IsaacLab's velocity-task locomotion rewards — feet-slide penalty for stance.
from isaaclab_tasks.manager_based.locomotion.velocity.mdp.rewards import (  # noqa: F401
    feet_slide,
)

from .observations import (  # noqa: F401
    ee_lin_vel_in_base_frame,
    ee_pos_in_base_frame,
    ee_quat_in_base_frame,
)

from .rewards import (  # noqa: F401
    base_yaw_rate_l2,
    feet_in_air_count,
    orientation_command_error_tanh,
)
