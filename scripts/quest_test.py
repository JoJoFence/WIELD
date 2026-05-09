#!/usr/bin/env python3
"""Standalone Quest 3 controller probe — no Isaac Sim required.

Polls the Quest at ~50 Hz and prints controller poses, trigger / grip
analog values, joysticks, and button state. Run this first to confirm:
  1. `oculus_reader` is installed
  2. ADB sees the Quest (in developer mode + authorized)
  3. The companion APK is installed and running on the headset
  4. The controllers are tracked (poses non-None)

Usage:
    python scripts/quest_test.py                # USB
    python scripts/quest_test.py --ip 192.168.1.20  # WiFi
    python scripts/quest_test.py --stub         # no device, dump zeros
"""

import sys
import os
import argparse
import time

import numpy as np

#sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from g1_teleop import OculusInterface


def fmt_pose(pose):
    if pose is None:
        return "[no track]"
    pos = pose[:3, 3]
    return f"pos=({pos[0]:+.3f}, {pos[1]:+.3f}, {pos[2]:+.3f})"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ip", type=str, default=None,
                        help="Quest IP for WiFi ADB; omit for USB connection.")
    parser.add_argument("--stub", action="store_true",
                        help="Use the stub interface (no device required).")
    parser.add_argument("--rate", type=float, default=50.0,
                        help="Polling rate in Hz.")
    parser.add_argument("--print_every", type=int, default=10,
                        help="Print one line every N polls (default 10 -> 5 Hz).")
    parser.add_argument("--duration", type=float, default=0.0,
                        help="Stop after this many seconds. 0 = run forever.")
    args = parser.parse_args()

    print(f"[quest_test] connecting (stub={args.stub}, ip={args.ip})...", flush=True)
    iface = OculusInterface(ip_address=args.ip, stub=args.stub, print_buttons_first_frame=True)
    print("[quest_test] connected. Press Ctrl+C to stop.", flush=True)

    period = 1.0 / args.rate
    n = 0
    t_start = time.time()
    try:
        while True:
            t0 = time.time()
            f = iface.poll()
            if n % args.print_every == 0:
                lp = fmt_pose(f.left_pose)
                rp = fmt_pose(f.right_pose)
                btns = "".join([
                    "A" if f.button_A else "-",
                    "B" if f.button_B else "-",
                    "X" if f.button_X else "-",
                    "Y" if f.button_Y else "-",
                    "L" if f.button_LJ else "-",
                    "R" if f.button_RJ else "-",
                ])
                print(
                    f"t={f.t:6.2f}s  L={lp}  R={rp}  "
                    f"trig L/R=({f.left_trigger:.2f}/{f.right_trigger:.2f})  "
                    f"grip L/R=({f.left_grip:.2f}/{f.right_grip:.2f})  "
                    f"JS L=({f.left_joystick[0]:+.2f},{f.left_joystick[1]:+.2f}) "
                    f"R=({f.right_joystick[0]:+.2f},{f.right_joystick[1]:+.2f})  "
                    f"btn={btns}",
                    flush=True,
                )
            n += 1
            if args.duration > 0 and (time.time() - t_start) > args.duration:
                break
            sleep = period - (time.time() - t0)
            if sleep > 0:
                time.sleep(sleep)
    except KeyboardInterrupt:
        print("\n[quest_test] stopped by user", flush=True)
    finally:
        iface.close()


if __name__ == "__main__":
    main()
