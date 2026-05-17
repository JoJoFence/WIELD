#!/usr/bin/env python3
"""Minimal Quest+Bridge isolation test.

Goal: figure out whether DDS/SDK init is what breaks oculus_reader in
deploy_real.py. No policy, no kinematics, no viewer — just bridge init,
then real Quest, then a poll loop that prints the raw right-controller
position each step.

Expected good behavior: position changes when you move the right
controller.

Bad behavior (the bug we're chasing): position frozen at one value
forever; "stale" warning eventually fires.

Usage:
    python tools/diag_quest_with_bridge.py --network eth0
    python tools/diag_quest_with_bridge.py --network eth0 --no_bridge   # control
"""
import argparse
import time
import numpy as np

import torch  # noqa: F401  imported early to match deploy_real.py ordering

from g1_teleop import QuestController, QuestControllerCfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--network", type=str, default="eth0")
    p.add_argument("--no_bridge", action="store_true",
                   help="Skip G1RobotBridge init. If Quest works with this flag "
                        "but stalls without it, the SDK init is the culprit.")
    p.add_argument("--wait_state", action="store_true",
                   help="If bridge is enabled, also call wait_until_ready().")
    p.add_argument("--quest_first", action="store_true",
                   help="Init Quest BEFORE the bridge. If Quest works with this "
                        "flag and stalls without it, the breakage is in DDS init "
                        "rather than persistent runtime contention.")
    p.add_argument("--steps", type=int, default=2000)
    args = p.parse_args()

    bridge = None
    if args.quest_first:
        print("[diag] init Quest FIRST", flush=True)
        ctrl = QuestController(
            QuestControllerCfg(use_right=True, use_left=False,
                               deadman_threshold=0.0),
            num_envs=1, device="cpu",
        )
        if not args.no_bridge:
            print(f"[diag] init G1RobotBridge on {args.network}...", flush=True)
            from g1_deploy import G1RobotBridge
            bridge = G1RobotBridge(
                joint_order_bfs=["pelvis"],  # dummy; we won't use targets
                network_interface=args.network,
                enable_left_gripper=False,
                enable_right_gripper=False,
            )
            if args.wait_state:
                bridge.wait_until_ready(timeout_s=10.0)
    else:
        if not args.no_bridge:
            print(f"[diag] init G1RobotBridge on {args.network}...", flush=True)
            from g1_deploy import G1RobotBridge
            bridge = G1RobotBridge(
                joint_order_bfs=["pelvis"],  # dummy
                network_interface=args.network,
                enable_left_gripper=False,
                enable_right_gripper=False,
            )
            if args.wait_state:
                bridge.wait_until_ready(timeout_s=10.0)
        print("[diag] init Quest", flush=True)
        ctrl = QuestController(
            QuestControllerCfg(use_right=True, use_left=False,
                               deadman_threshold=0.0),
            num_envs=1, device="cpu",
        )

    # Calibrate against arbitrary identity so step() works
    ctrl.calibrate(
        right_palm_pos_b=torch.zeros(1, 3),
        right_palm_quat_b=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
    )

    print("[diag] polling Quest. Move the RIGHT controller.", flush=True)
    last_pos = None
    n_changed = 0
    n_same = 0
    t0 = time.time()
    for i in range(args.steps):
        ctrl.step()
        # Reach into the internal side-state to see the truly raw Quest pos
        raw = getattr(ctrl._right, "last_raw_quest_pos", None)
        if raw is None:
            pos_str = "<no raw yet>"
        else:
            r = raw.cpu().numpy() if hasattr(raw, "cpu") else np.asarray(raw)
            pos_str = f"({r[0]:+.3f}, {r[1]:+.3f}, {r[2]:+.3f})"
            if last_pos is None or not np.allclose(r, last_pos):
                n_changed += 1
                last_pos = r.copy()
            else:
                n_same += 1
        if i % 50 == 0:
            elapsed = time.time() - t0
            print(f"  step {i:4d}  raw_pos={pos_str}  "
                  f"changed={n_changed}  same={n_same}  "
                  f"({elapsed:.1f}s)", flush=True)
        time.sleep(0.02)  # 50 Hz

    print(f"[diag] done. changed={n_changed}/{args.steps}  "
          f"same={n_same}/{args.steps}", flush=True)
    ctrl.close()
    if bridge is not None:
        bridge.close()


if __name__ == "__main__":
    main()
