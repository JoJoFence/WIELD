#!/usr/bin/env python3
"""Pre-flight verification for the WIELD deploy stack on a real G1 EDU.

Runs four READ-ONLY checks and prompts the operator to confirm each. No
joint position commands are sent — the robot can be in damped/idle mode
the entire time. Intended to catch where this codebase's assumptions
disagree with the actual robot BEFORE the first commanded motion.

Checks:
  1. SDK joint enumeration: live LowState's motor count and rough q
     range should match this repo's `SDK_JOINT_NAMES`. Mismatch ->
     do NOT run deploy_real.py until fixed.
  2. IMU sanity: at rest the base quaternion should be ~identity and
     gyro near zero. Operator tilts torso ~30° forward; quaternion
     should change consistently.
  3. Gripper q probe: connect to dex1_1_gripper_server's state
     topics, read the q value while the operator manually closes
     and opens the grippers. Confirms `GRIPPER_Q_OPEN` is right.
  4. FK match: compute pelvis-frame palm pose from live joint state
     using the in-repo MJCF; operator visually compares to where
     the real palm is in physical space.

Usage:
    sudo python tools/preflight.py --network eth0
    # If gripper daemon isn't running yet, skip with --no_gripper.
    sudo python tools/preflight.py --network eth0 --no_gripper
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass


# --- Tracker for PASS/FAIL summary ---
@dataclass
class CheckResult:
    name: str
    status: str   # "PASS", "FAIL", "WARN", "SKIP"
    note: str = ""


_RESULTS: list[CheckResult] = []


def _record(name: str, status: str, note: str = ""):
    _RESULTS.append(CheckResult(name, status, note))
    color = {"PASS": "\033[32m", "FAIL": "\033[31m", "WARN": "\033[33m", "SKIP": "\033[2m"}.get(status, "")
    reset = "\033[0m"
    print(f"  {color}{status}{reset}  {name}{('  — ' + note) if note else ''}", flush=True)


def _ask(prompt: str) -> bool:
    print(f"\n  {prompt} [y/n] ", end="", flush=True)
    ans = input().strip().lower()
    return ans in ("y", "yes")


def _section(title: str):
    print(f"\n{'=' * 72}\n  {title}\n{'=' * 72}", flush=True)


# ---------------------------------------------------------------- Check 1
def check_joint_enumeration(low_state) -> tuple[int, list[float]]:
    """Compare live LowState to repo's SDK_JOINT_NAMES."""
    _section("CHECK 1 / 4 — SDK joint enumeration")

    # Import lazily so this script works without g1_deploy installed
    # (e.g., a hand-edited copy on the Jetson).
    try:
        from g1_deploy.robot_bridge import SDK_JOINT_NAMES, SDK_NUM_MOTORS
    except ImportError:
        _record("import g1_deploy.robot_bridge", "FAIL", "package not installed on this machine")
        return -1, []

    motor_state = list(low_state.motor_state)
    found_count = sum(1 for ms in motor_state if hasattr(ms, "q"))
    print(f"  LowState reports motor_state with {found_count} entries (expected {SDK_NUM_MOTORS}+)", flush=True)

    if found_count < SDK_NUM_MOTORS:
        _record(f"motor count >= {SDK_NUM_MOTORS}", "FAIL",
                f"got {found_count}; cannot run deploy_real.py")
        return found_count, []
    _record(f"motor count >= {SDK_NUM_MOTORS}", "PASS",
            f"got {found_count} (extras beyond {SDK_NUM_MOTORS} are tolerated; we only command [0:{SDK_NUM_MOTORS}])")

    qs = [float(motor_state[i].q) for i in range(SDK_NUM_MOTORS)]
    print(f"\n  Live joint q values (SDK order, first {SDK_NUM_MOTORS}):", flush=True)
    print(f"  {'idx':>3}  {'name':<32}  {'q (rad)':>10}  {'temp (C)':>10}", flush=True)
    print(f"  {'-' * 3}  {'-' * 32}  {'-' * 10}  {'-' * 10}", flush=True)
    for i in range(SDK_NUM_MOTORS):
        ms = motor_state[i]
        name = SDK_JOINT_NAMES[i] if i < len(SDK_JOINT_NAMES) else "(unmapped)"
        temp = float(ms.temperature[0]) if hasattr(ms, "temperature") else float("nan")
        print(f"  {i:>3}  {name:<32}  {qs[i]:>+10.3f}  {temp:>10.1f}", flush=True)

    print(
        "\n  SANITY:\n"
        "    - Each joint should be near 0 rad if the robot is in a roughly upright,\n"
        "      arms-at-sides pose. Hip pitches near -0.3, knees near 0.7, ankle\n"
        "      pitches near -0.4 if it's already in BeyondMimic default crouch.\n"
        "    - Any q with magnitude > π or value 0.0 across the board (frozen state)\n"
        "      is a red flag.\n"
        "    - Any temperature > 80°C means a joint is overheating — power down\n"
        "      and let it cool before continuing.",
        flush=True,
    )

    if _ask("Do the q values + names match the robot's actual pose?"):
        _record("joint enumeration matches", "PASS")
    else:
        _record("joint enumeration matches", "FAIL",
                "edit SDK_JOINT_NAMES in g1_deploy/robot_bridge.py before deploying")

    return found_count, qs


# ---------------------------------------------------------------- Check 2
def check_imu_sanity(get_state):
    """Verify IMU axes by asking the operator to tilt the torso."""
    _section("CHECK 2 / 4 — IMU sanity")

    s = get_state()
    q = list(s.imu_state.quaternion)
    g = list(s.imu_state.gyroscope)
    print(f"  At rest:  base_quat (w,x,y,z) = ({q[0]:+.3f}, {q[1]:+.3f}, {q[2]:+.3f}, {q[3]:+.3f})", flush=True)
    print(f"            gyro (x,y,z) rad/s   = ({g[0]:+.3f}, {g[1]:+.3f}, {g[2]:+.3f})", flush=True)

    # Quat ≈ identity test (allow ±0.1 on each component for crouch tilt).
    quat_ok = abs(q[0] - 1.0) < 0.15 and all(abs(c) < 0.20 for c in q[1:])
    if quat_ok:
        _record("base_quat ~= identity at rest", "PASS")
    else:
        _record("base_quat ~= identity at rest", "WARN",
                f"got {q}; either the robot isn't upright OR the SDK quat convention "
                "differs from what obs_builder assumes (wxyz)")

    gyro_ok = all(abs(c) < 0.10 for c in g)
    if gyro_ok:
        _record("gyro near zero at rest", "PASS")
    else:
        _record("gyro near zero at rest", "WARN",
                f"got {g}; check robot is fully still")

    print("\n  Now MANUALLY tilt the torso ~30° FORWARD (operator's chest moves "
          "down toward the floor). Hold it there.", flush=True)
    if not _ask("Ready? (Press y once you have the torso tilted forward)"):
        _record("forward tilt -> body-frame gravity changes", "SKIP", "operator declined")
        return

    s = get_state()
    q2 = list(s.imu_state.quaternion)
    print(f"  Tilted:   base_quat (w,x,y,z) = ({q2[0]:+.3f}, {q2[1]:+.3f}, {q2[2]:+.3f}, {q2[3]:+.3f})", flush=True)

    # A 30° pitch forward = rotation about world y by ~-0.5 rad → quat
    # (cos(-0.25), 0, sin(-0.25), 0) = (0.969, 0, -0.247, 0). The y-component
    # should become noticeably negative.
    delta_y = q2[2] - q[2]
    if delta_y < -0.10:
        _record("forward tilt -> y-component decreases", "PASS",
                f"delta_y = {delta_y:+.3f} (expected negative)")
    elif abs(delta_y) < 0.05:
        _record("forward tilt -> y-component decreases", "FAIL",
                "no detectable change — IMU axes may be wrong, or quat order is "
                "(x,y,z,w) instead of (w,x,y,z); check obs_builder.")
    else:
        _record("forward tilt -> y-component decreases", "WARN",
                f"delta_y = {delta_y:+.3f}; sign is wrong, axis swap likely")

    print("\n  Return torso to upright before continuing.", flush=True)
    _ask("Ready? (Press y when the torso is back upright)")


# ---------------------------------------------------------------- Check 3
def check_gripper_q_range(args, get_grippers):
    """Probe the dex1_1 server's q values at full open / closed."""
    _section("CHECK 3 / 4 — Gripper q range")

    if args.no_gripper:
        _record("gripper q range probe", "SKIP", "--no_gripper")
        return

    qL, qR = get_grippers(timeout_s=3.0)
    if qL is None and qR is None:
        _record("dex1_1 state topic alive", "FAIL",
                "no rt/dex1/{left,right}/state messages — is the daemon running?")
        return
    _record("dex1_1 state topic alive", "PASS",
            f"q_L={qL if qL is not None else 'N/A'}, q_R={qR if qR is not None else 'N/A'}")

    if not _ask("MANUALLY hold both gripper jaws fully OPEN, then press y."):
        _record("gripper open q range probe", "SKIP", "operator declined")
        return
    qL_open, qR_open = get_grippers(timeout_s=2.0)

    print(f"  q at full-open:  L={qL_open}  R={qR_open}", flush=True)
    if qR_open is None:
        _record("right gripper q at open", "FAIL", "no state")
    else:
        from g1_deploy.robot_bridge import GRIPPER_Q_OPEN
        diff = abs(qR_open - GRIPPER_Q_OPEN)
        if diff < 0.5:
            _record("right gripper q_open matches GRIPPER_Q_OPEN", "PASS",
                    f"measured {qR_open:.2f}, expected {GRIPPER_Q_OPEN:.2f}")
        else:
            _record("right gripper q_open matches GRIPPER_Q_OPEN", "WARN",
                    f"measured {qR_open:.2f}, expected {GRIPPER_Q_OPEN:.2f}; "
                    "edit GRIPPER_Q_OPEN in g1_deploy/robot_bridge.py to match")

    if not _ask("Now manually hold both gripper jaws fully CLOSED, then press y."):
        _record("gripper closed q probe", "SKIP", "operator declined")
        return
    qL_closed, qR_closed = get_grippers(timeout_s=2.0)
    print(f"  q at full-closed: L={qL_closed}  R={qR_closed}", flush=True)
    if qR_closed is not None and abs(qR_closed) < 0.3:
        _record("right gripper q_closed near 0", "PASS", f"measured {qR_closed:.3f}")
    else:
        _record("right gripper q_closed near 0", "WARN",
                f"measured {qR_closed}; daemon may not be calibrated")


# ---------------------------------------------------------------- Check 4
def check_fk_match(get_state):
    """Compute palm pose via in-repo MJCF FK; operator confirms it visually."""
    _section("CHECK 4 / 4 — FK / kinematic match")

    try:
        import numpy as np
        from g1_deploy.kinematics import G1Kinematics, find_default_mjcf
        from g1_deploy.robot_bridge import SDK_JOINT_NAMES, SDK_NUM_MOTORS
    except ImportError as e:
        _record("import kinematics", "FAIL", str(e))
        return

    s = get_state()
    motor_state = list(s.motor_state)
    joint_pos_sdk = np.array([motor_state[i].q for i in range(SDK_NUM_MOTORS)], dtype=np.float32)

    # Load the same joint order the deploy stack uses.
    try:
        from g1_deploy import ReachPolicyRunner
        runner = ReachPolicyRunner.from_dir("deploy_artifacts/reach_v1",
                                            providers=["CPUExecutionProvider"])
        joint_order_bfs = runner.joint_order_bfs
    except Exception as e:
        _record("load policy artifacts", "FAIL", str(e))
        return

    # Permute SDK -> BFS.
    bfs_to_sdk = np.array([SDK_JOINT_NAMES.index(n) for n in joint_order_bfs], dtype=np.int32)
    joint_pos_bfs = joint_pos_sdk[bfs_to_sdk]

    kin = G1Kinematics(find_default_mjcf(), joint_order_bfs=joint_order_bfs)
    kin.set_joints(joint_pos_bfs, joint_vel_bfs=np.zeros_like(joint_pos_bfs))
    rp_pos, rp_quat, _ = kin.body_pose_b("right_gripper_mount")
    lp_pos, lp_quat, _ = kin.body_pose_b("left_gripper_mount")

    print(f"  Right palm in PELVIS frame:  pos=({rp_pos[0]:+.3f}, {rp_pos[1]:+.3f}, {rp_pos[2]:+.3f})  "
          f"quat=({rp_quat[0]:+.2f}, {rp_quat[1]:+.2f}, {rp_quat[2]:+.2f}, {rp_quat[3]:+.2f})", flush=True)
    print(f"  Left  palm in PELVIS frame:  pos=({lp_pos[0]:+.3f}, {lp_pos[1]:+.3f}, {lp_pos[2]:+.3f})", flush=True)
    print(
        "\n  Pelvis frame: +x = robot forward, +y = robot left, +z = up.\n"
        "  Right palm should be on the right side (negative y) and slightly\n"
        "  forward (positive x). With BeyondMimic default arm pose, expect:\n"
        "    Right: pos ~ (+0.13, -0.22, -0.05)  (the safe-neutral target)",
        flush=True,
    )
    if _ask("Does the printed right-palm position match where the robot's right palm actually is?"):
        _record("FK matches physical palm pose", "PASS")
    else:
        _record("FK matches physical palm pose", "FAIL",
                "MJCF link offsets don't match real robot — the obs_builder will "
                "feed wrong palm pose to the policy. Update assets/g1_custom/mujoco/")


# ---------------------------------------------------------------- Main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--network", type=str, default="eth0",
                   help="Network interface for unitree_sdk2 + dex1_1 DDS bus.")
    p.add_argument("--domain", type=int, default=0)
    p.add_argument("--no_gripper", action="store_true",
                   help="Skip gripper checks (e.g., dex1_1_gripper_server isn't running yet).")
    p.add_argument("--state_timeout_s", type=float, default=5.0)
    args = p.parse_args()

    try:
        from unitree_sdk2py.core.channel import (
            ChannelFactoryInitialize, ChannelSubscriber,
        )
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
        if not args.no_gripper:
            from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorStates_
    except ImportError as e:
        print(f"FATAL: unitree_sdk2py not importable ({e}). Install on this machine first.",
              file=sys.stderr)
        sys.exit(1)

    print(f"\nWIELD pre-flight (network={args.network}, domain={args.domain})", flush=True)

    ChannelFactoryInitialize(args.domain, args.network)
    state_holder = {"low": None, "left": None, "right": None}

    sub_low = ChannelSubscriber("rt/lowstate", LowState_)
    sub_low.Init(lambda m: state_holder.update(low=m), 10)
    if not args.no_gripper:
        sub_left = ChannelSubscriber("rt/dex1/left/state", MotorStates_)
        sub_left.Init(lambda m: state_holder.update(left=m), 10)
        sub_right = ChannelSubscriber("rt/dex1/right/state", MotorStates_)
        sub_right.Init(lambda m: state_holder.update(right=m), 10)

    print(f"Waiting up to {args.state_timeout_s:.1f}s for first LowState...", flush=True)
    t0 = time.time()
    while state_holder["low"] is None:
        if time.time() - t0 > args.state_timeout_s:
            print("FATAL: no LowState message received. Check network, robot power, EDU mode.",
                  file=sys.stderr)
            sys.exit(2)
        time.sleep(0.1)

    def get_state():
        return state_holder["low"]

    def get_grippers(timeout_s=2.0):
        end = time.time() + timeout_s
        while time.time() < end:
            ml = state_holder.get("left")
            mr = state_holder.get("right")
            qL = float(ml.states[0].q) if (ml is not None and len(ml.states) > 0) else None
            qR = float(mr.states[0].q) if (mr is not None and len(mr.states) > 0) else None
            if qL is not None or qR is not None:
                return qL, qR
            time.sleep(0.05)
        return None, None

    # --- Run checks in order ---
    n_motors, qs = check_joint_enumeration(get_state())
    check_imu_sanity(get_state)
    check_gripper_q_range(args, get_grippers)
    check_fk_match(get_state)

    # --- Summary ---
    _section("PRE-FLIGHT SUMMARY")
    n_pass = sum(1 for r in _RESULTS if r.status == "PASS")
    n_fail = sum(1 for r in _RESULTS if r.status == "FAIL")
    n_warn = sum(1 for r in _RESULTS if r.status == "WARN")
    n_skip = sum(1 for r in _RESULTS if r.status == "SKIP")
    print(f"  {n_pass} PASS  /  {n_fail} FAIL  /  {n_warn} WARN  /  {n_skip} SKIP", flush=True)
    if n_fail > 0:
        print("\n  ❌ At least one check FAILED. Do NOT run deploy_real.py until "
              "every FAIL is resolved.", flush=True)
        sys.exit(3)
    elif n_warn > 0:
        print("\n  ⚠️  Some checks produced WARNINGS. Review above and decide.", flush=True)
    else:
        print("\n  ✅ All checks PASSED. Safe to proceed to deploy_real.py — "
              "but still keep a hardware E-stop in hand.", flush=True)


if __name__ == "__main__":
    main()
