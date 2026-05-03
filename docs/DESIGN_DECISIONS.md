# Design Decisions

Running log of choices made while building the whole-body reaching env, with
short justifications. Update as design evolves.

## Scope

Phase 1: single policy that reaches 3D targets in an expanded workspace
(arm-reach → squat → torso-rotate → step) while staying balanced. No human
motion data. Pure RL in sim, sim-to-real intent.

## Robot asset

**Choice:** Unitree G1 29-DoF-with-hand USD from NVIDIA's Omniverse Nucleus
(Isaac 5.1 release), mirrored to `/home/jonas/g1_env/assets/g1/`.

**Why:** NVIDIA ships a validated physics/collision setup for this variant
(`G1_29DOF_CFG` in `isaaclab_assets`). The alternative — converting
`unitree_ros/robots/g1_description/g1_29dof_rev_1_0.urdf` via Isaac Lab's
URDF importer — is a clean fallback but requires re-authoring actuator blocks
and retuning PD gains. We can revisit if the hand DoFs or joint ordering
become a problem on hardware.

**Tradeoff:** The USD includes dex-hand DoFs. For Phase 1 we drive those
passively to neutral via the `hands` actuator group and exclude them from
the action space.

## Base

**Choice:** `fix_root_link=False` (unfixed base). **Why:** the policy needs
to learn to balance and step. This is the fundamental departure from the
existing upper-body reaching env, which uses a fixed base.

## Self-collisions

**Choice:** `enabled_self_collisions=False` (matches IsaacLab default).
**Revisit:** may need to turn on for whole-body contortion cases (arms hitting
legs during squats). Deferred until we see empirical contortions in training.

## Control convention (locked to match existing upper-body env)

- Action space: joint position targets under implicit PD, scaled by
  `action_scale * tanh(action)` or `action_scale * action` (same as upper-body).
- Control rate: 50 Hz (`decimation=2`, `sim.dt=0.01`).
- Action layout for Phase 1: 29 DoFs minus hand DoFs (TBD final joint list
  once the env cfg is written).

**Why:** the existing deployment stack (`deploy_g1_joint_space.py`) already
implements the 50 Hz PD loop with rate limiting, EMA smoothing, and E-stop —
we want to reuse that wrapper layer for a whole-body policy when hardware
deployment comes.

## Observation convention

Carried over from upper-body:
- `joint_pos_rel`, `joint_vel`, `last_action` on the controlled DoFs.
- EE error vectors and EE velocity (same kernels as before).
- Observations corrupted with noise during training (`enable_corruption=True`).
- Empirical obs normalization in PPO runner (`±5σ` clip on deploy).

Added for whole-body:
- Base linear velocity (base frame).
- Base angular velocity (base frame).
- Projected gravity (base frame).
- 3D target position (already in base frame — no change).

## Target frame

**Choice:** pelvis / base frame (`waist_yaw_link` or root link — TBD depending
on what the 29-DoF USD exposes). **Why:** targets "move with the robot",
matching the existing upper-body convention. World-frame targets would change
task semantics when the robot steps.

## Curriculum

Four stages, thresholded on rolling-window success rate (>70% at 5 cm
over ~2000 episodes, tunable):

- Stage 0: arm-only reachable workspace.
- Stage 1: extend vertically downward (squat-required targets).
- Stage 2: extend laterally / behind (torso rotation, weight shift).
- Stage 3: extend beyond stance-only reach (step-required targets).

Synchronous advance across all envs initially; per-env advance is a later
refinement.

## Rewards

Layered:
- **Task:** shaped negative distance (tanh kernels, coarse/medium/fine) +
  success bonus inside small threshold. Ported from upper-body.
- **Alive / upright:** base above height threshold, base tilt below limit.
- **Stance regularization:** small penalty on foot motion that doesn't help
  (soft, does not prohibit stepping).
- **Smoothness:** action rate L2, joint velocity L2 (carried over).
- **Energy:** torque L2 (small weight).
- **Default-pose regularization:** small penalty on joints not needed for
  the task to suppress contortion.

Explicitly absent: no direct reward/penalty for squatting or leaning — those
must emerge from target distribution.

## Terminations

- Time out.
- Fall: base height below threshold OR projected gravity z > tilt limit.
- Optional success early-reset — configurable, off by default (pursue robust
  holding rather than resetting as soon as distance < threshold).

## Domain randomization

- Link masses (±10%), COM offsets (a few cm).
- Joint friction and damping (±20%).
- PD gain scaling (±20%).
- Actuation latency / action delay (configurable jitter).
- Proprioception noise (carried over, extended to base velocity).
- Initial base pose and joint jitter (extended from existing env).
- Ground friction (±20%).
- External base pushes: 50–150 N impulse for 0.1 s, random time each episode.

## Algorithm

RSL-RL PPO, same as upper-body. Networks sized up for the larger obs/action
space (likely `[512, 256, 256]` with ELU — may need wider). Tensorboard.

## Sim-to-real

Deferred but designed for:
- Deterministic replay script (`scripts/replay_fixed_targets.py`) runs a
  trained checkpoint against a canonical target sequence in sim, dumps
  obs/action traces that the hardware runtime can diff against.
- Export: obs ordering, action scaling, and control rate must match the
  hardware wrapper. Hardware wrapper for whole-body deployment does not yet
  exist — current `deploy_g1_joint_space.py` assumes fixed base. Phase 1
  deliverable is documentation of the gap, not a working hardware deploy.
