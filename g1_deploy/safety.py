"""Safety filter for robot joint commands.

Sits between the reach policy's raw output and whatever sink (real robot
or MuJoCo) consumes joint targets. Implements:

  1. **Per-joint clip**       — clamp targets to a safe sub-range of joint
                                limits (default 95% of MJCF jnt_range).
  2. **Per-step rate limit**  — bound how far a target can move in one
                                control step. Prevents the controller from
                                jumping when policy outputs change abruptly
                                (e.g., recalibration).
  3. **Soft HOLD**            — operator's B button latches the target
                                at last-safe value.
  4. **Hard E-STOP**          — operator's Y button overrides everything,
                                interpolates from current measured pose to
                                a known-safe default pose over `ramp_s`
                                seconds, then holds. Only clears when the
                                operator releases Y AND presses resume.

The state machine intentionally favors the safe state — once in ESTOP the
operator must take an explicit action to return control to the policy.

Watchdog (missed-deadline detection) is the deploy loop's responsibility,
not this class. The loop calls `request_estop("watchdog")` to trigger an
e-stop programmatically.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

import numpy as np


class SafetyMode(enum.Enum):
    NORMAL = "normal"
    HOLD = "hold"
    ESTOP_RAMPING = "estop_ramping"
    ESTOP_HELD = "estop_held"


@dataclass
class SafetyResult:
    """Output of one SafetyController.filter() call."""
    targets: np.ndarray   # (29,) — final joint targets to send to the sink
    mode: SafetyMode
    info: str             # short human-readable status (logged each step)


class SafetyController:
    """State-machine safety wrapper for joint position targets.

    All targets / poses are in the policy's BFS joint order (matches what
    g1_deploy.ReachPolicyRunner emits).
    """

    def __init__(
        self,
        default_joint_pos_bfs: np.ndarray,
        joint_lower_limits_bfs: np.ndarray,
        joint_upper_limits_bfs: np.ndarray,
        max_delta_per_step: float = 0.15,
        safe_range_factor: float = 0.95,
        estop_ramp_seconds: float = 3.0,
        control_dt: float = 0.02,
    ):
        n = len(default_joint_pos_bfs)
        assert joint_lower_limits_bfs.shape == (n,), \
            f"limits shape {joint_lower_limits_bfs.shape} != ({n},)"
        assert joint_upper_limits_bfs.shape == (n,)

        self._default = np.asarray(default_joint_pos_bfs, dtype=np.float64).copy()
        self._n = n

        # Apply safe-range factor: shrink the [lower, upper] band toward
        # the midpoint by (1 - factor)/2 on each side.
        mid = 0.5 * (joint_lower_limits_bfs + joint_upper_limits_bfs)
        half = 0.5 * (joint_upper_limits_bfs - joint_lower_limits_bfs) * safe_range_factor
        self._safe_lo = (mid - half).astype(np.float64)
        self._safe_hi = (mid + half).astype(np.float64)
        # Clamp the default itself into the safe range to stay self-consistent.
        self._default = np.clip(self._default, self._safe_lo, self._safe_hi)

        self._max_delta = float(max_delta_per_step)
        self._estop_ramp_s = float(estop_ramp_seconds)
        self._dt = float(control_dt)

        # Initial last_safe = default. Caller should call seed() with the
        # actual current joint positions before the first filter() to avoid
        # a startup transient.
        self._last_safe = self._default.copy()

        self._mode = SafetyMode.NORMAL
        self._estop_t = 0.0
        self._estop_start_pose: np.ndarray | None = None
        self._estop_reason = ""
        self._programmatic_estop = False  # set by request_estop()

    @property
    def mode(self) -> SafetyMode:
        return self._mode

    def seed(self, current_joint_pos_bfs: np.ndarray):
        """Initialize last_safe to the actual current pose. Call after reset."""
        self._last_safe = np.clip(
            np.asarray(current_joint_pos_bfs, dtype=np.float64),
            self._safe_lo, self._safe_hi,
        )

    def request_estop(self, reason: str = "external"):
        """Programmatically trigger an e-stop (e.g., from a watchdog).

        Has the same effect as the operator pressing Y. Cleared the same way
        (release Y / programmatic flag AND press resume).
        """
        self._programmatic_estop = True
        self._estop_reason = reason

    def clear_programmatic_estop(self):
        self._programmatic_estop = False

    def filter(
        self,
        policy_targets_bfs: np.ndarray,
        current_joint_pos_bfs: np.ndarray,
        estop_button: bool,
        hold_button: bool,
        resume_button: bool,
    ) -> SafetyResult:
        """Compute the safe target to send this step.

        Args:
            policy_targets_bfs: (n,) raw policy joint targets, BFS order.
            current_joint_pos_bfs: (n,) measured joint positions, BFS order.
                Only used for the e-stop ramp's start pose.
            estop_button:  Y button held this step
            hold_button:   B button held this step
            resume_button: R-stick press this step
        """
        policy = np.asarray(policy_targets_bfs, dtype=np.float64)
        cur = np.asarray(current_joint_pos_bfs, dtype=np.float64)

        estop_active = estop_button or self._programmatic_estop

        # ---- State transitions ----
        # E-STOP enters from any state.
        if estop_active and self._mode in (SafetyMode.NORMAL, SafetyMode.HOLD):
            self._mode = SafetyMode.ESTOP_RAMPING
            self._estop_t = 0.0
            self._estop_start_pose = cur.copy()
            if not self._estop_reason:
                self._estop_reason = "operator_y_button"
        elif self._mode == SafetyMode.NORMAL:
            if hold_button:
                self._mode = SafetyMode.HOLD
        elif self._mode == SafetyMode.HOLD:
            # Resume from hold requires explicit press.
            if resume_button and not hold_button:
                self._mode = SafetyMode.NORMAL
        elif self._mode == SafetyMode.ESTOP_RAMPING:
            self._estop_t += self._dt
            if self._estop_t >= self._estop_ramp_s:
                self._mode = SafetyMode.ESTOP_HELD
        elif self._mode == SafetyMode.ESTOP_HELD:
            # Only the operator's explicit release+resume returns to NORMAL.
            if not estop_active and resume_button:
                self._mode = SafetyMode.NORMAL
                self._estop_reason = ""
                self._estop_start_pose = None
                # Re-seed last_safe to current pose so the policy doesn't
                # see a phantom rate-limit jump on resume.
                self.seed(cur)

        # ---- Pre-clip target by mode ----
        if self._mode == SafetyMode.NORMAL:
            target = policy
        elif self._mode == SafetyMode.HOLD:
            target = self._last_safe.copy()
        elif self._mode == SafetyMode.ESTOP_RAMPING:
            alpha = min(1.0, self._estop_t / self._estop_ramp_s)
            assert self._estop_start_pose is not None
            target = (1.0 - alpha) * self._estop_start_pose + alpha * self._default
        else:  # ESTOP_HELD
            target = self._default.copy()

        # ---- Per-joint range clip ----
        target = np.clip(target, self._safe_lo, self._safe_hi)

        # ---- Per-step rate limit (skipped during ESTOP ramp; the ramp is
        # already a smooth interpolation, additional limiting would just slow
        # the safe return).
        if self._mode != SafetyMode.ESTOP_RAMPING:
            delta = target - self._last_safe
            delta = np.clip(delta, -self._max_delta, self._max_delta)
            target = self._last_safe + delta

        self._last_safe = target.copy()

        info = self._mode.value
        if self._mode in (SafetyMode.ESTOP_RAMPING, SafetyMode.ESTOP_HELD):
            info += f" ({self._estop_reason}, t={self._estop_t:.2f}s)"

        return SafetyResult(
            targets=target.astype(np.float32),
            mode=self._mode,
            info=info,
        )


def joint_limits_from_mjcf(mjcf_model, joint_order_bfs: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Read joint limits from a loaded MjModel, returning (lower, upper) in BFS order.

    Joints with no explicit range fall back to a wide default ±π.
    """
    import mujoco
    lo = np.zeros(len(joint_order_bfs), dtype=np.float64)
    hi = np.zeros(len(joint_order_bfs), dtype=np.float64)
    for i, name in enumerate(joint_order_bfs):
        jid = mujoco.mj_name2id(mjcf_model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise KeyError(f"joint '{name}' not in MJCF model")
        if mjcf_model.jnt_limited[jid]:
            lo[i], hi[i] = mjcf_model.jnt_range[jid]
        else:
            lo[i], hi[i] = -np.pi, np.pi
    return lo, hi
