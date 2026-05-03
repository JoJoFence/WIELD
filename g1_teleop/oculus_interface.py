"""Thin wrapper around `oculus_reader` for Quest 3 controller / button data.

`oculus_reader` (https://github.com/rail-berkeley/oculus_reader) talks to
a Quest headset over ADB and exposes per-frame controller poses + button
state. We wrap it with:

  - A normalized `OculusFrame` dataclass (predictable field names + types)
  - A `stub` mode that returns identity poses + zero inputs, so the rest
    of the pipeline can be developed and unit-tested without the device

Install on the host machine:
    pip install git+https://github.com/rail-berkeley/oculus_reader.git
    # plus: ADB installed, Quest in developer mode + USB-C cable (or WiFi
    # bridge); see the oculus_reader README for setup.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# Names of the boolean buttons we surface from oculus_reader. The library
# returns more than these; we expose only the ones we use as commands.
_BOOLEAN_BUTTONS = ("A", "B", "X", "Y", "LJ", "RJ", "LG", "RG", "LTr", "RTr")


@dataclass
class OculusFrame:
    """Single snapshot of Quest 3 controller state in the headset frame.

    Pose convention (matches `oculus_reader`'s output):
      - 4×4 row-major homogeneous transformation matrix (numpy float32).
      - Translation in METERS.
      - Frame: standard XR / OpenGL (camera-style) — +x right, +y up,
        -z forward (toward what the user is looking at).
      - Origin: the headset's tracking origin (typically the floor below
        where the user stood when the Quest finished setting up the room).

    Trigger / grip values are analog 0.0–1.0. Joysticks are (x, y) tuples
    with each axis in [-1, +1].
    """

    # Controller poses in the headset frame. None when tracking is lost.
    left_pose: np.ndarray | None
    right_pose: np.ndarray | None

    # Analog inputs.
    left_trigger: float
    right_trigger: float
    left_grip: float
    right_grip: float

    # Joysticks (x, y) each in [-1, +1].
    left_joystick: tuple[float, float]
    right_joystick: tuple[float, float]

    # Booleans. Field names mirror oculus_reader's keys.
    button_A: bool   # right hand A
    button_B: bool   # right hand B
    button_X: bool   # left hand X
    button_Y: bool   # left hand Y
    button_LJ: bool  # left joystick press
    button_RJ: bool  # right joystick press

    # Timestamp at which the frame was polled (host clock seconds).
    t: float


class OculusInterface:
    """Polling wrapper around `oculus_reader.OculusReader`.

    Polling rather than callbacks: the teleop loop runs at a fixed rate
    matching the policy step rate (50 Hz default). Each `poll()` call
    returns the latest cached frame from the device — we never block on
    new data.

    Stub mode (`stub=True` or oculus_reader not importable) returns frames
    with identity poses, zero analog inputs, and all buttons False. Use
    for offline development.
    """

    def __init__(
        self,
        ip_address: str | None = None,
        stub: bool = False,
        print_buttons_first_frame: bool = False,
    ):
        import time
        self._stub = stub
        self._reader = None
        self._t0 = time.time()
        self._print_buttons = print_buttons_first_frame
        self._first_frame = True

        if not stub:
            try:
                from oculus_reader.reader import OculusReader  # type: ignore
                self._reader = OculusReader(ip_address=ip_address, print_FPS=False)
                # Allow the reader thread a beat to start receiving frames.
                import time
                time.sleep(0.5)
                self._t0 = time.time()
            except ImportError:
                # Fall back to stub silently — clearer than crashing on
                # systems where oculus_reader isn't installed (CI, dev).
                self._stub = True
                self._reader = None
            except Exception as e:
                # Device not connected, ADB not running, etc. Surface the
                # error rather than silently stubbing — these are usually
                # things the user wants to fix.
                raise RuntimeError(
                    f"Failed to start OculusReader: {e}. Confirm ADB is running, "
                    "Quest is in developer mode and authorized, and the headset "
                    "app (`oculus_reader`'s sidequest companion) is launched."
                ) from e

    def poll(self) -> OculusFrame:
        import time
        if self._stub:
            return self._stub_frame()

        # OculusReader returns (poses, buttons), where:
        #   poses: dict {'l': 4x4 ndarray, 'r': 4x4 ndarray} or empty
        #   buttons: dict of mixed types (see _BOOLEAN_BUTTONS + analog keys)
        poses, buttons = self._reader.get_transformations_and_buttons()

        if self._print_buttons and self._first_frame:
            print(f"[OculusInterface] first-frame buttons keys: {list(buttons.keys())}", flush=True)
            self._first_frame = False

        left_pose = poses.get("l", None)
        right_pose = poses.get("r", None)

        return OculusFrame(
            left_pose=left_pose if left_pose is not None else None,
            right_pose=right_pose if right_pose is not None else None,
            left_trigger=float(buttons.get("leftTrig", [0.0])[0]) if isinstance(buttons.get("leftTrig"), (list, tuple)) else float(buttons.get("leftTrig", 0.0)),
            right_trigger=float(buttons.get("rightTrig", [0.0])[0]) if isinstance(buttons.get("rightTrig"), (list, tuple)) else float(buttons.get("rightTrig", 0.0)),
            left_grip=float(buttons.get("leftGrip", [0.0])[0]) if isinstance(buttons.get("leftGrip"), (list, tuple)) else float(buttons.get("leftGrip", 0.0)),
            right_grip=float(buttons.get("rightGrip", [0.0])[0]) if isinstance(buttons.get("rightGrip"), (list, tuple)) else float(buttons.get("rightGrip", 0.0)),
            left_joystick=tuple(buttons.get("leftJS", (0.0, 0.0))),
            right_joystick=tuple(buttons.get("rightJS", (0.0, 0.0))),
            button_A=bool(buttons.get("A", False)),
            button_B=bool(buttons.get("B", False)),
            button_X=bool(buttons.get("X", False)),
            button_Y=bool(buttons.get("Y", False)),
            button_LJ=bool(buttons.get("LJ", False)),
            button_RJ=bool(buttons.get("RJ", False)),
            t=time.time() - self._t0,
        )

    def _stub_frame(self) -> OculusFrame:
        import time
        return OculusFrame(
            left_pose=np.eye(4, dtype=np.float32),
            right_pose=np.eye(4, dtype=np.float32),
            left_trigger=0.0,
            right_trigger=0.0,
            left_grip=0.0,
            right_grip=0.0,
            left_joystick=(0.0, 0.0),
            right_joystick=(0.0, 0.0),
            button_A=False, button_B=False, button_X=False, button_Y=False,
            button_LJ=False, button_RJ=False,
            t=time.time() - self._t0,
        )

    def close(self):
        if self._reader is not None:
            try:
                self._reader.stop()
            except Exception:
                pass
            self._reader = None
