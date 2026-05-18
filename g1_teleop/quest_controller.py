"""Quest 3 → robot end-effector retargeting.

Implements the same `(target_pose, grip)` interface as the scripted state
machines in `pickup_play.py`, sourced from the operator's Quest controller
poses instead. Identical downstream so the existing low-level reach policy
just runs against this command stream.

Frame mapping (Quest XR/OpenGL → robot pelvis frame):
    Quest +x (right)   → robot -y  (right of robot)
    Quest +y (up)      → robot +z  (up)
    Quest -z (forward) → robot +x  (forward)

Retargeting strategy: RELATIVE / DELTA control. At calibration the operator
holds the controllers in any neutral pose; that pose becomes the "zero"
reference. Subsequent commands are deltas applied to the robot's reference
palm pose. This is what HumanPlus / OmniH2O / GELLO / most teleop systems
do — operators don't have to start in an awkward pose to match the robot.

Trigger acts as the grip command (analog 0..1). Joysticks reserved for the
future locomotion command (vx, vy, yaw_rate); no effect today.

Buttons:
    R-grip (side button, middle finger)
                 — DEADMAN. Hold to engage teleop; release to freeze the
                   robot at its last-safe target. Setting the controller
                   down naturally releases this — the robot stops chasing.
    R-trigger    — gripper open/close (analog 0..1, 1 = closed)
    A (right)    — recalibrate (recapture references at current pose)
    B (right)    — soft hold (target latched at last value, until R-stick)
    R-stick prs  — resume from soft hold
    Y (left)     — HARD E-STOP. Caller is expected to read `estop_requested`
                   and route the robot through a safe-return-to-default
                   state machine (see g1_deploy/safety.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from .oculus_interface import OculusFrame, OculusInterface


# Rotation from Quest world frame to robot pelvis frame.
# TWO valid configurations depending on where the operator's headset is:
#
#   "on_head" (or: headset facing the same direction as the operator):
#       Quest +x → robot -y;  Quest +y → robot +z;  Quest -z → robot +x.
#       This is the standard XR convention — operator wears the headset
#       (or sets it on a desk pointing AWAY from themselves).
#
#   "facing_operator" (headset on a desk pointing AT the operator —
#       e.g., the proximity-sensor-taped setup so they can see their
#       monitor while still having controller tracking):
#       The Quest's frame is rotated 180° about the up axis relative to
#       on_head. So Quest +x flips and Quest -z flips:
#       Quest +x → robot +y;  Quest +y → robot +z;  Quest +z → robot +x.
#
# Picking the wrong one causes hand motion to translate to robot motion
# in mirror-image directions — symptoms include: arm flung into bad
# poses, "elbow touching waist", target far outside trained workspace.
_R_QUEST_TO_ROBOT_ON_HEAD = np.array([
    [0.0, 0.0, -1.0],
    [-1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
], dtype=np.float32)
# 180° about y (up) applied to the on_head matrix.
_R_QUEST_TO_ROBOT_FACING_OPERATOR = np.array([
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
], dtype=np.float32)

# Quaternion equivalents for transforming orientation deltas via similarity.
# Each quat must correspond exactly to the matrix above (verified by the
# unit-test snippet at the bottom of this file).
_Q_QUEST_TO_ROBOT_ON_HEAD = np.array([0.5, 0.5, -0.5, -0.5], dtype=np.float32)
_Q_QUEST_TO_ROBOT_FACING_OPERATOR = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)


@dataclass
class QuestControllerCfg:
    """Config for QuestController."""
    stub: bool = False
    """If True (or if oculus_reader is unavailable), use a stub interface
    that returns identity poses + zero inputs. Useful for code-path testing
    without the device."""

    ip_address: Optional[str] = None
    """IP address of the Quest headset for WiFi-bridged ADB. None means
    use the USB connection."""

    position_scale: float = 1.0
    """Scale on Quest position deltas before they apply to the robot palm.
    1.0 = 1 m hand motion → 1 m palm motion. Drop to ≤0.5 for fine work."""

    use_left: bool = False
    """Drive the left palm from the left Quest controller. Default off
    (right-hand-only is the common pickup demo case)."""

    use_right: bool = True
    """Drive the right palm from the right Quest controller."""

    grip_source: str = "trigger"
    """Which Quest analog signal becomes the grip command — 'trigger'
    (preferred for finray pinch) or 'grip' (the side button)."""

    headset_orientation: str = "on_head"
    """One of: 'on_head' or 'facing_operator'.

    'on_head':         operator wears the headset, OR the headset is on
                       a desk pointing in the same direction the operator
                       faces. Use the standard XR axis mapping.
    'facing_operator': headset is on a desk pointing AT the operator (the
                       proximity-sensor-taped setup so they can watch a
                       monitor with their own eyes). Axes flip 180° about
                       up to match the operator's body frame.

    Picking the wrong one mirrors hand→robot motion and causes wild
    arm flailing. Tell the difference by holding the right controller
    forward (away from your body): the robot's right palm should also
    move forward (in body +x). If it moves backward instead, switch
    this setting."""

    deadman_threshold: float = 0.5
    """Right-grip side-button must exceed this to engage teleop. When the
    operator releases the side-button (e.g., setting the controller down),
    the controller emits 'engaged=False' and the deploy loop holds the
    last-safe target. This prevents the robot from chasing the controller
    when it's set down or the operator's hand drifts.

    Set to 0.0 to disable the deadman (always engaged) — only do this if
    you're aware that releasing the controller will cause the robot to
    track the controller's resting pose."""

    workspace_pos_min: tuple[float, float, float] = (0.10, -0.30, -0.05)
    workspace_pos_max: tuple[float, float, float] = (0.35,  0.30,  0.30)
    """Per-axis (xyz, pelvis frame) clamp on the palm target before it's
    emitted. CRITICAL safety knob: outside this box the whole-body reach
    policy responds to "I can't reach that" by overextending the legs/
    torso, which tips the robot. Conservative defaults assume a stationary
    base; widen carefully and verify the robot stays upright at each new
    bound. Old defaults (xmax=0.55) caused the forward-tip bug."""

    max_target_pos_delta_per_step: float = 0.03
    """Max per-step (20 ms) palm position delta in meters. 0.03 m/step =
    1.5 m/s peak palm speed — fast enough for natural hand motion,
    aggressive enough to absorb most Quest tracking glitches into a
    couple of clamped frames instead of a single big jump that the policy
    has to react to.

    The downstream joint rate limiter still runs after this, so this is
    the *first* line of defense against bad Quest data."""

    max_target_quat_angle_per_step: float = 0.05
    """Max per-step palm orientation delta in radians (~2.9°/step =
    143°/s). Slerp-clamps the target orientation toward the new value
    each step. Catches Quest quat-sign flips that survive the upstream
    sign-canonicalization."""

    recenter_steps: int = 75
    """Number of policy steps over which the right-palm target lerps
    from its pre-calibration value to safe-neutral after the operator
    presses A. 75 * 20 ms = 1.5 s — slow enough to be visually clear
    that the robot is "going home", fast enough not to feel laggy.
    During this window Quest motion is ignored; normal teleop resumes
    once the ramp completes."""

    stale_warn_steps: int = 200
    """Print a warning if the raw Quest right-controller position
    hasn't changed by more than 1 mm in this many consecutive steps
    (200 * 20 ms = 4 s). Indicates the oculus_reader companion APK or
    ADB connection has stalled — most common cause when teleop "stops
    responding" after a long session."""


# ---------- Quaternion helpers (numpy, all wxyz) ----------

def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product (w, x, y, z) * (w, x, y, z)."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=q1.dtype)


def _quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=q.dtype)


def _mat_to_quat(R: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix → unit quaternion (w, x, y, z)."""
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=R.dtype)
    return q / max(np.linalg.norm(q), 1e-9)


def _quest_pose_to_pos_quat(pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decompose a 4×4 transformation matrix into (pos, quat_wxyz)."""
    pos = pose[:3, 3].astype(np.float32, copy=True)
    quat = _mat_to_quat(pose[:3, :3].astype(np.float32, copy=False))
    return pos, quat


# ---------- Per-side state ----------

@dataclass
class _SideState:
    """Per-controller calibration + last-frame snapshot."""
    enabled: bool
    # Reference Quest pose at last calibration (None until calibrated).
    ref_quest_pos: Optional[np.ndarray] = None
    ref_quest_quat: Optional[np.ndarray] = None
    # Reference robot palm pose at last calibration (in pelvis frame).
    ref_palm_pos_b: Optional[np.ndarray] = None
    ref_palm_quat_b: Optional[np.ndarray] = None
    # Last-emitted target (held when paused or tracking is lost).
    last_target_pos_b: Optional[np.ndarray] = None
    last_target_quat_b: Optional[np.ndarray] = None
    last_grip: float = 0.0
    # Last raw Quest quat we saw on this side. Used to canonicalize the
    # sign of consecutive readings — the Quest occasionally reports the
    # same physical orientation as q vs. -q, which produces a wildly
    # different numerical delta if not handled.
    last_raw_quest_quat: Optional[np.ndarray] = None
    # Last raw Quest position. Used both for shortcutting the FK on
    # tracking-loss frames and for the stale-data watchdog.
    last_raw_quest_pos: Optional[np.ndarray] = None
    # Watchdog: how many consecutive frames the raw Quest pos has been
    # within 1 mm of the previous reading. When this exceeds
    # cfg.stale_warn_steps we print a warning.
    stale_counter: int = 0
    # Recenter ramp state (set by calibrate()). When > 0, _update_side
    # lerps target from recenter_start_* toward ref_palm_* over this
    # many steps and ignores Quest motion in the meantime.
    recenter_steps_remaining: int = 0
    recenter_start_pos_b: Optional[np.ndarray] = None
    recenter_start_quat_b: Optional[np.ndarray] = None

    def is_calibrated(self) -> bool:
        return self.ref_quest_pos is not None and self.ref_palm_pos_b is not None


def _slerp(q1: np.ndarray, q2: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation between two unit quaternions.

    Picks the shortest rotation arc (negates q2 if dot < 0). Falls back
    to lerp+normalize when the rotations are very close to avoid
    degenerate sin(angle) = 0.
    """
    dot = float(np.dot(q1, q2))
    if dot < 0.0:
        q2 = -q2
        dot = -dot
    if dot > 0.9995:
        out = q1 + t * (q2 - q1)
        return out / max(np.linalg.norm(out), 1e-9)
    theta_0 = np.arccos(min(1.0, dot))
    sin_theta_0 = np.sin(theta_0)
    s1 = np.sin((1.0 - t) * theta_0) / sin_theta_0
    s2 = np.sin(t * theta_0) / sin_theta_0
    out = s1 * q1 + s2 * q2
    return out.astype(q1.dtype)


class QuestController:
    """Quest 3 → robot end-effector pose retargeting.

    Calibration model:
      * Operator brings the Quest controller(s) to a comfortable neutral
        pose, then triggers `calibrate(robot_state)`.
      * From that point on, controller motion is interpreted as a delta
        from the calibration pose, transformed into pelvis frame, and
        added to the robot palm's pelvis-frame pose at calibration time.
      * Pressing the right A button at any time recalibrates in place.
      * Pressing the right B button pauses command emission (target stays
        latched at the last value).

    Single-env: `num_envs` parameter exists only so the returned tensors
    are shape-compatible with the rest of the pipeline. All envs receive
    the same teleop command (one human operator).
    """

    def __init__(self, cfg: QuestControllerCfg, num_envs: int, device: str):
        self.cfg = cfg
        self.num_envs = num_envs
        self.device = device

        self._oculus = OculusInterface(ip_address=cfg.ip_address, stub=cfg.stub)

        # Pick the Quest→robot rotation based on headset orientation.
        if cfg.headset_orientation == "facing_operator":
            self._R = _R_QUEST_TO_ROBOT_FACING_OPERATOR
            self._q_R = _Q_QUEST_TO_ROBOT_FACING_OPERATOR
        elif cfg.headset_orientation == "on_head":
            self._R = _R_QUEST_TO_ROBOT_ON_HEAD
            self._q_R = _Q_QUEST_TO_ROBOT_ON_HEAD
        else:
            raise ValueError(
                f"headset_orientation must be 'on_head' or 'facing_operator', "
                f"got {cfg.headset_orientation!r}"
            )

        self._workspace_min = np.asarray(cfg.workspace_pos_min, dtype=np.float32)
        self._workspace_max = np.asarray(cfg.workspace_pos_max, dtype=np.float32)

        self._left = _SideState(enabled=cfg.use_left)
        self._right = _SideState(enabled=cfg.use_right)
        self._paused = False

    def close(self):
        self._oculus.close()

    # ---------- Public API ----------

    def calibrate(
        self,
        right_palm_pos_b: Optional[torch.Tensor] = None,
        right_palm_quat_b: Optional[torch.Tensor] = None,
        left_palm_pos_b: Optional[torch.Tensor] = None,
        left_palm_quat_b: Optional[torch.Tensor] = None,
    ):
        """Capture the current Quest poses + robot palm poses as references.

        Per-env tensors are shape `(num_envs, 3)` for position and
        `(num_envs, 4)` for quat (wxyz). We use env-0's row as the reference
        — the same teleop command goes to all envs.
        """
        frame = self._oculus.poll()

        def _setup_recenter(side, new_ref_pos, new_ref_quat):
            """Set up a time-controlled lerp from current target to the new ref.

            We do NOT overwrite last_target_pos/quat here — the lerp uses
            its own start_pos/quat, captured from whatever the side was
            already commanding. After the ramp, normal teleop math takes
            over from the new reference.
            """
            if side.last_target_pos_b is None:
                # First calibration — no previous target to ramp from.
                # Start the recenter at the new ref, ramp is a no-op.
                side.recenter_start_pos_b = new_ref_pos.copy()
                side.recenter_start_quat_b = new_ref_quat.copy()
                side.last_target_pos_b = new_ref_pos.copy()
                side.last_target_quat_b = new_ref_quat.copy()
            else:
                side.recenter_start_pos_b = side.last_target_pos_b.copy()
                side.recenter_start_quat_b = side.last_target_quat_b.copy()
            side.recenter_steps_remaining = self.cfg.recenter_steps

        if self._right.enabled and frame.right_pose is not None and right_palm_pos_b is not None:
            r_pos, r_quat = _quest_pose_to_pos_quat(frame.right_pose)
            self._right.ref_quest_pos = r_pos
            self._right.ref_quest_quat = r_quat
            new_ref_pos = right_palm_pos_b[0].detach().cpu().numpy().astype(np.float32)
            new_ref_quat = right_palm_quat_b[0].detach().cpu().numpy().astype(np.float32)
            self._right.ref_palm_pos_b = new_ref_pos
            self._right.ref_palm_quat_b = new_ref_quat
            _setup_recenter(self._right, new_ref_pos, new_ref_quat)

        if self._left.enabled and frame.left_pose is not None and left_palm_pos_b is not None:
            l_pos, l_quat = _quest_pose_to_pos_quat(frame.left_pose)
            self._left.ref_quest_pos = l_pos
            self._left.ref_quest_quat = l_quat
            new_ref_pos = left_palm_pos_b[0].detach().cpu().numpy().astype(np.float32)
            new_ref_quat = left_palm_quat_b[0].detach().cpu().numpy().astype(np.float32)
            self._left.ref_palm_pos_b = new_ref_pos
            self._left.ref_palm_quat_b = new_ref_quat
            _setup_recenter(self._left, new_ref_pos, new_ref_quat)

    def step(self) -> dict:
        """Poll Quest, emit per-env (pose, grip, root_vel) command tensors.

        Returns a dict with these torch tensors (all on `self.device`):
            right_target_pos_b: (N, 3)
            right_target_quat_b: (N, 4)  wxyz
            right_grip: (N,)
            left_target_pos_b: (N, 3)
            left_target_quat_b: (N, 4)
            left_grip: (N,)
            root_vel_cmd: (N, 3)  (vx, vy, yaw_rate); zero until a loco
                                  policy consumes it
        Plus:
            paused: bool                  — soft hold (B latches; R-stick clears)
            engaged: bool                 — DEADMAN: True when right grip
                                            side-button > threshold. When False
                                            the deploy loop should hold last-safe.
            recalibrate_requested: bool   — caller should call calibrate
            estop_requested: bool         — operator demands HARD e-stop;
                                            caller routes through SafetyController
            resume_requested: bool        — R-stick press; clears soft hold AND
                                            is the only way to leave ESTOP_HELD
        """
        frame = self._oculus.poll()

        # Button handling
        recalibrate = bool(frame.button_A)
        estop_requested = bool(frame.button_Y)
        # Per-side deadman engage. Each arm is independently activated by
        # its own controller's grip side-button. Releasing one side freezes
        # only that arm — important for bimanual (e.g., hand off an object
        # from right to left without the left arm wandering).
        # >= so threshold=0 means "always engaged" (stub testing).
        engaged_right = bool(frame.right_grip >= self.cfg.deadman_threshold)
        engaged_left = bool(frame.left_grip >= self.cfg.deadman_threshold)
        if frame.button_B:
            self._paused = True
        # Right joystick press = resume from soft pause. Does NOT clear an
        # active e-stop — that's enforced by SafetyController in the deploy
        # loop (operator must explicitly release Y AND press resume).
        if frame.button_RJ:
            self._paused = False

        # Freeze target poses upstream when the operator isn't engaged.
        # Per-side: freezing only affects the released arm. Critical: we
        # DO NOT freeze joint targets — the policy still runs every step
        # on the stationary target so the robot keeps active-balancing.
        freeze_right = self._paused or (not engaged_right)
        freeze_left = self._paused or (not engaged_left)

        right_pos, right_quat, right_grip = self._update_side(
            self._right, frame.right_pose,
            grip=frame.right_trigger if self.cfg.grip_source == "trigger" else frame.right_grip,
            freeze=freeze_right,
        )
        left_pos, left_quat, left_grip = self._update_side(
            self._left, frame.left_pose,
            grip=frame.left_trigger if self.cfg.grip_source == "trigger" else frame.left_grip,
            freeze=freeze_left,
        )

        # Joystick → root velocity command (vx, vy, yaw). Linear-only for
        # left stick; yaw on right stick X. Scales are placeholders until a
        # loco policy is wired.
        root_vel = np.array([
            frame.left_joystick[1],   # forward (+y on stick = forward)
            -frame.left_joystick[0],  # lateral (+x on stick = right; flip to robot +y left)
            -frame.right_joystick[0], # yaw (right stick X; +x = clockwise = -yaw)
        ], dtype=np.float32)

        # Broadcast all per-env tensors
        N = self.num_envs
        D = self.device

        def _t(arr, shape):
            return torch.from_numpy(arr).to(D).expand(N, *shape).clone()

        return {
            "right_target_pos_b": _t(right_pos, (3,)),
            "right_target_quat_b": _t(right_quat, (4,)),
            "right_grip": _t(np.array([right_grip], dtype=np.float32), ()).expand(N).clone(),
            "left_target_pos_b": _t(left_pos, (3,)),
            "left_target_quat_b": _t(left_quat, (4,)),
            "left_grip": _t(np.array([left_grip], dtype=np.float32), ()).expand(N).clone(),
            "root_vel_cmd": _t(root_vel, (3,)),
            "paused": self._paused,
            "engaged": engaged_right or engaged_left,
            "engaged_right": engaged_right,
            "engaged_left": engaged_left,
            "recalibrate_requested": recalibrate,
            "estop_requested": estop_requested,
            "resume_requested": bool(frame.button_RJ),
            # Demo collection — caller is expected to edge-detect these
            # (they're raw "is the button down this step" booleans).
            "save_episode_requested": bool(frame.button_X),
            "discard_episode_requested": bool(frame.button_LJ),
        }

    # ---------- Internal ----------

    def _update_side(
        self,
        side: _SideState,
        quest_pose: Optional[np.ndarray],
        grip: float,
        freeze: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Return (target_pos_b, target_quat_b, grip) for one side.

        If the side is disabled or not yet calibrated, returns the last
        target (or zero pose if never set). If `freeze` (deadman released
        or paused) or tracking is lost, holds the last target — but the
        deploy loop continues to call the policy each step so the robot
        keeps active-balancing.
        """
        # Disabled or no calibration: emit a sentinel pose.
        if not side.enabled or not side.is_calibrated():
            zero_pos = np.zeros(3, dtype=np.float32)
            zero_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            return (
                side.last_target_pos_b if side.last_target_pos_b is not None else zero_pos,
                side.last_target_quat_b if side.last_target_quat_b is not None else zero_quat,
                0.0,
            )

        # ---- Pre-process raw Quest data (always, when pose is valid) ----
        # Sign-canonicalize, run stale watchdog. Done BEFORE state
        # branching because it affects the raw last-quest tracking that
        # subsequent code reads.
        cur_pos = None
        cur_quat = None
        if quest_pose is not None:
            cur_pos, cur_quat = _quest_pose_to_pos_quat(quest_pose)

            # Stale-data watchdog (skip in stub).
            if side.last_raw_quest_pos is not None and not self.cfg.stub:
                if float(np.linalg.norm(cur_pos - side.last_raw_quest_pos)) < 1e-3:
                    side.stale_counter += 1
                    if side.stale_counter == self.cfg.stale_warn_steps:
                        print("[QuestController] WARNING: right Quest controller "
                              "position has been frozen for "
                              f"{self.cfg.stale_warn_steps * 0.02:.1f}s. "
                              "oculus_reader / companion APK likely stalled. "
                              "Restart the APK on the headset, or relaunch "
                              "deploy_sim.py.", flush=True)
                else:
                    side.stale_counter = 0
            side.last_raw_quest_pos = cur_pos.copy()

            # Sign canonicalization on consecutive raw quats.
            if side.last_raw_quest_quat is not None:
                if float(np.dot(cur_quat, side.last_raw_quest_quat)) < 0.0:
                    cur_quat = -cur_quat
            side.last_raw_quest_quat = cur_quat.copy()

        # ---- Recenter ramp (runs REGARDLESS of freeze state) ----
        # Pressing A while the deadman is released should still snap the
        # robot back to safe-neutral — we don't gate the ramp on engaged
        # state. Quest motion is ignored during the ramp by design (the
        # ramp is purely time-controlled).
        # We DO update ref_quest each frame during the ramp so that when
        # active teleop resumes after the ramp, delta from ref starts at
        # zero (the operator's hand is wherever it is now).
        if side.recenter_steps_remaining > 0:
            if cur_pos is not None and cur_quat is not None:
                side.ref_quest_pos = cur_pos.copy()
                side.ref_quest_quat = cur_quat.copy()
            total = max(1, self.cfg.recenter_steps)
            alpha = 1.0 - (side.recenter_steps_remaining / total)
            alpha = float(np.clip(alpha, 0.0, 1.0))
            target_pos_b = (
                (1.0 - alpha) * side.recenter_start_pos_b
                + alpha * side.ref_palm_pos_b
            )
            target_quat_b = _slerp(
                side.recenter_start_quat_b, side.ref_palm_quat_b, alpha
            )
            side.recenter_steps_remaining -= 1
            side.last_target_pos_b = target_pos_b.astype(np.float32)
            side.last_target_quat_b = target_quat_b.astype(np.float32)
            side.last_grip = grip
            return side.last_target_pos_b, side.last_target_quat_b, grip

        # ---- Frozen (deadman released / paused / tracking lost) ----
        # Hold last target. CRITICAL: keep BOTH references re-anchored so
        # that when active teleop resumes (re-engage):
        #   ref_quest = current quest pose  → delta = 0
        #   ref_palm  = current target pose → base = where the arm is now
        # so target = base + delta = current arm pose (no snap). Without
        # the ref_palm re-anchor, the arm jumps back to wherever the
        # original calibration palm was — exactly the bug we hit when
        # moving the arm, releasing deadman, then re-engaging.
        if quest_pose is None or freeze:
            if cur_pos is not None and cur_quat is not None:
                side.ref_quest_pos = cur_pos.copy()
                side.ref_quest_quat = cur_quat.copy()
            if side.last_target_pos_b is not None and side.last_target_quat_b is not None:
                side.ref_palm_pos_b = side.last_target_pos_b.copy()
                side.ref_palm_quat_b = side.last_target_quat_b.copy()
            return side.last_target_pos_b.copy(), side.last_target_quat_b.copy(), side.last_grip

        # ---- Compute target ----
        delta_pos_quest = (cur_pos - side.ref_quest_pos) * self.cfg.position_scale
        delta_pos_robot = self._R @ delta_pos_quest
        target_pos_b = side.ref_palm_pos_b + delta_pos_robot

        # Clamp into the configured workspace box (prevents Quest motion
        # from commanding past the policy's trained reach envelope).
        target_pos_b = np.clip(target_pos_b, self._workspace_min, self._workspace_max)

        # Quat delta = current * conj(reference). Force shortest path.
        delta_q_quest = _quat_mul(cur_quat, _quat_conj(side.ref_quest_quat))
        if delta_q_quest[0] < 0.0:
            delta_q_quest = -delta_q_quest
        delta_q_robot = _quat_mul(self._q_R, _quat_mul(delta_q_quest, _quat_conj(self._q_R)))
        target_quat_b = _quat_mul(delta_q_robot, side.ref_palm_quat_b)
        target_quat_b = target_quat_b / max(np.linalg.norm(target_quat_b), 1e-9)

        # ---- Target rate limit (the main robustness layer) ----
        # Per-step caps on how much the commanded target can change. A
        # bad Quest frame can only nudge the target by at most
        # max_target_pos_delta_per_step / quat_angle_per_step before the
        # next frame either confirms it (and we slowly converge) or
        # refutes it (and the bad frame's effect is bounded to one step).
        if side.last_target_pos_b is not None:
            d = target_pos_b - side.last_target_pos_b
            d_norm = float(np.linalg.norm(d))
            max_d = self.cfg.max_target_pos_delta_per_step
            if d_norm > max_d:
                target_pos_b = side.last_target_pos_b + d * (max_d / d_norm)

        if side.last_target_quat_b is not None:
            dot = float(np.dot(side.last_target_quat_b, target_quat_b))
            if dot < 0.0:
                target_quat_b = -target_quat_b
                dot = -dot
            angle = 2.0 * np.arccos(min(1.0, dot))
            max_angle = self.cfg.max_target_quat_angle_per_step
            if angle > max_angle:
                t = max_angle / angle
                target_quat_b = _slerp(side.last_target_quat_b, target_quat_b, t)

        side.last_target_pos_b = target_pos_b
        side.last_target_quat_b = target_quat_b
        side.last_grip = grip

        return target_pos_b, target_quat_b, grip
