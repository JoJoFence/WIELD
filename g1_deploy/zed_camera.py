"""Thin background-thread wrapper around the StereoLabs ZED-M camera.

Grabs the left RGB stream at the camera's native rate (typically 30 fps at
HD720) and exposes the latest frame via `get_latest_frame()`. The deploy
loop polls this each policy step (50 Hz); when the camera's slower the
same frame is returned twice in a row, which is fine for IL training.

We deliberately do NOT init depth or stereo here. Adding either inflates
compute substantially and isn't useful for RGB-only IL recipes (ACT,
Diffusion Policy). If/when we add a depth-conditioned policy, the
constructor grows a `depth=True` flag.

The camera runs in its own thread because zed.grab() blocks until the
next frame is ready (so calling it inline would hard-couple the deploy
loop's 50 Hz cadence to the camera's 30 Hz cadence).
"""

from __future__ import annotations

import threading
import time
from typing import Optional

import numpy as np


class ZEDCamera:
    """Background-thread ZED-M wrapper, left RGB only."""

    def __init__(
        self,
        resolution: str = "HD720",
        fps: int = 30,
        serial_number: Optional[int] = None,
    ):
        try:
            import pyzed.sl as sl  # type: ignore
        except ImportError as e:
            raise ImportError(
                "pyzed not importable. Install the ZED SDK and run "
                "`python -m pip install pyzed/python -e .` from the SDK's "
                "Python wrapper directory."
            ) from e
        self._sl = sl

        init = sl.InitParameters()
        init.camera_resolution = getattr(sl.RESOLUTION, resolution)
        init.camera_fps = fps
        init.depth_mode = sl.DEPTH_MODE.NONE
        init.coordinate_units = sl.UNIT.METER
        if serial_number is not None:
            init.set_from_serial_number(int(serial_number))

        self._cam = sl.Camera()
        status = self._cam.open(init)
        if status != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"ZED open failed: {status}")

        # Cache frame shape from the runtime resolution. The advertised
        # HD720 is 1280x720; we trust the SDK on this so other resolutions
        # work too.
        info = self._cam.get_camera_information()
        self.width = info.camera_configuration.resolution.width
        self.height = info.camera_configuration.resolution.height
        self.fps_target = fps

        self._runtime = sl.RuntimeParameters()
        self._mat = sl.Mat()

        # Latest frame state — guarded by a lock. Single-producer
        # (grab thread), multi-reader (deploy loop).
        self._lock = threading.Lock()
        self._latest_bgr: Optional[np.ndarray] = None
        self._latest_seq = 0
        self._latest_stamp = 0.0

        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._grab_loop, name="ZEDGrab", daemon=True,
        )
        self._thread.start()

    def _grab_loop(self):
        sl = self._sl
        while not self._stop.is_set():
            if self._cam.grab(self._runtime) != sl.ERROR_CODE.SUCCESS:
                # Brief sleep on miss so we don't pin a CPU.
                time.sleep(0.005)
                continue
            self._cam.retrieve_image(self._mat, sl.VIEW.LEFT)
            # get_data() returns H×W×4 BGRA uint8. Strip alpha and copy
            # so the SDK's internal buffer can be safely reused next iter.
            bgra = self._mat.get_data()
            bgr = np.ascontiguousarray(bgra[..., :3])
            stamp = time.time()
            with self._lock:
                self._latest_bgr = bgr
                self._latest_seq += 1
                self._latest_stamp = stamp

    def get_latest_frame(self) -> Optional[tuple[np.ndarray, int, float]]:
        """Return (BGR uint8 H×W×3, sequence_num, timestamp_s) or None.

        Sequence number lets the caller detect frame repeats (camera
        slower than caller). Timestamp is wall-clock seconds at grab.
        """
        with self._lock:
            if self._latest_bgr is None:
                return None
            return self._latest_bgr, self._latest_seq, self._latest_stamp

    def close(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        try:
            self._cam.close()
        except Exception:
            pass
