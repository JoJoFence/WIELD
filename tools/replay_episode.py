#!/usr/bin/env python3
"""Scrub through a recorded demo (mp4 + npz) with synced state overlay.

Usage:
    python tools/replay_episode.py demos_real/<run>/episode_0000.npz
    python tools/replay_episode.py demos_real/<run>/episode_0000   # no extension

Controls (focus the video window):
    space         play / pause
    ← / →         step -1 / +1
    , / .         step -10 / +10
    home / end    jump to first / last frame
    q / esc       quit

Use this BEFORE committing to a long collection run, to confirm:
  - The ZED frame actually shows your workspace and the object you care about.
  - EE targets in the overlay track what you remember teleoping.
  - Episode length is reasonable (not 5 frames of garbage from a
    misclick, not 10 minutes because you forgot to Ctrl+C).
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np


def _resolve_paths(arg: str) -> tuple[str, str | None]:
    """Accept .npz, .mp4, or stem; return (npz_path, mp4_path_or_None)."""
    base, ext = os.path.splitext(arg)
    if ext in (".npz", ".mp4", ""):
        stem = base if ext else arg
    else:
        stem = arg  # weird ext — assume the user knows what they're doing
    npz = stem + ".npz"
    mp4 = stem + ".mp4"
    if not os.path.exists(npz):
        print(f"[replay] npz not found: {npz}", file=sys.stderr)
        sys.exit(1)
    if not os.path.exists(mp4):
        print(f"[replay] mp4 not found at {mp4} — state-only replay.")
        mp4 = None
    return npz, mp4


def _format_overlay(data: dict, step: int) -> list[str]:
    """Build the per-frame overlay text lines from the npz arrays."""
    n = len(data["action"])
    lines = [f"step {step:4d} / {n - 1}"]

    if "timestamp" in data:
        t0 = float(data["timestamp"][0])
        ts = float(data["timestamp"][step])
        lines.append(f"t = {ts - t0:6.2f} s")

    if "right_target_pos_b" in data:
        rt = data["right_target_pos_b"][step]
        lines.append(f"R tgt ({rt[0]:+.3f}, {rt[1]:+.3f}, {rt[2]:+.3f}) m")
    if "right_grip" in data:
        lines.append(f"R grip {float(data['right_grip'][step]):.2f}")

    if "left_target_pos_b" in data:
        lt = data["left_target_pos_b"][step]
        # Detect "left not enabled" — these get filled with safe-neutral
        # repeats so all-zero variance is a giveaway.
        if data["left_target_pos_b"].std() > 1e-6:
            lines.append(f"L tgt ({lt[0]:+.3f}, {lt[1]:+.3f}, {lt[2]:+.3f}) m")
            lines.append(f"L grip {float(data['left_grip'][step]):.2f}")

    if "frame_idx" in data:
        fi = int(data["frame_idx"][step])
        lines.append(f"frame_idx {fi}")
    return lines


def _draw_overlay(frame_bgr: np.ndarray, lines: list[str]) -> np.ndarray:
    import cv2
    out = frame_bgr.copy()
    x, y = 12, 24
    pad = 6
    line_h = 22
    box_w = 320
    box_h = pad * 2 + line_h * len(lines)
    # Semi-transparent background for legibility on any scene.
    overlay = out.copy()
    cv2.rectangle(overlay, (x - pad, y - line_h),
                  (x - pad + box_w, y - line_h + box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, out, 0.55, 0, out)
    for i, line in enumerate(lines):
        cv2.putText(out, line, (x, y + i * line_h),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                    cv2.LINE_AA)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("episode", help=".npz/.mp4 path, or stem")
    p.add_argument("--fps", type=int, default=50,
                   help="Playback fps when 'play' is active (default 50).")
    args = p.parse_args()

    npz_path, mp4_path = _resolve_paths(args.episode)

    with np.load(npz_path) as npz:
        data = {k: npz[k] for k in npz.files}
    n_steps = len(data["action"])
    print(f"[replay] {npz_path}: {n_steps} steps, fields: {sorted(data.keys())}")

    if mp4_path is None:
        # State-only: just dump some scalars and exit.
        for s in range(0, n_steps, max(1, n_steps // 20)):
            print("  | ".join(_format_overlay(data, s)))
        return

    import cv2

    cap = cv2.VideoCapture(mp4_path)
    if not cap.isOpened():
        print(f"[replay] cv2 failed to open {mp4_path}", file=sys.stderr)
        sys.exit(1)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[replay] mp4: {n_frames} frames")

    # We index the .npz by step. The aligned video frame is npz['frame_idx'][step]
    # — that's why we recorded it. If no frame_idx field, fall back to step==frame.
    has_frame_idx = "frame_idx" in data
    win = "replay"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    def _step_to_frame(step: int) -> int:
        if has_frame_idx:
            fi = int(data["frame_idx"][step])
            if fi < 0:  # no frame for this step (camera lagged behind start)
                fi = 0
            return min(fi, n_frames - 1)
        return min(step, n_frames - 1)

    def _on_trackbar(s):
        nonlocal step, dirty
        step = int(s)
        dirty = True

    cv2.createTrackbar("step", win, 0, n_steps - 1, _on_trackbar)

    step = 0
    dirty = True
    playing = False
    last_loaded_frame = -1
    cached_bgr = None
    play_dt_ms = max(1, int(round(1000.0 / args.fps)))

    while True:
        if dirty:
            target_frame = _step_to_frame(step)
            if target_frame != last_loaded_frame:
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
                ok, bgr = cap.read()
                if ok:
                    cached_bgr = bgr
                    last_loaded_frame = target_frame
            if cached_bgr is not None:
                shown = _draw_overlay(cached_bgr, _format_overlay(data, step))
                cv2.imshow(win, shown)
            cv2.setTrackbarPos("step", win, step)
            dirty = False

        wait = play_dt_ms if playing else 30
        key = cv2.waitKey(wait) & 0xFFFF

        if key in (ord("q"), 27):  # esc
            break
        elif key == ord(" "):
            playing = not playing
        elif key in (81, ord("a")):  # left arrow / 'a'
            step = max(0, step - 1); dirty = True; playing = False
        elif key in (83, ord("d")):  # right arrow / 'd'
            step = min(n_steps - 1, step + 1); dirty = True; playing = False
        elif key == ord(","):
            step = max(0, step - 10); dirty = True; playing = False
        elif key == ord("."):
            step = min(n_steps - 1, step + 10); dirty = True; playing = False
        elif key in (80, ord("h")):  # home / 'h'
            step = 0; dirty = True
        elif key in (87, ord("e")):  # end / 'e'
            step = n_steps - 1; dirty = True
        elif playing:
            if step >= n_steps - 1:
                playing = False
            else:
                step += 1; dirty = True

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
