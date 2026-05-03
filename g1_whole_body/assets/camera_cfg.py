"""ZED-Mini head camera config — mounted on the G1's torso_link.

Mount offset + orientation from the user's MuJoCo XML spec:

    <body name="head_camera_mount" pos="0.105927 0.0315 0.339">
      <camera name="head_camera" mode="fixed" pos="0 0 0"
              xyaxes="0 -1 0  0.3420201 0 0.9396926" fovy="57"/>
    </body>

The MuJoCo `xyaxes` directly specifies the camera's local x and y axes in
the parent body frame. Combined with the OpenGL convention (camera looks
along -z), the camera ends up forward-facing (body +x) with a 20° pitch
down — typical head-camera framing for tabletop manipulation.

Conversion to quaternion (w, x, y, z):
    x_cam = (0, -1, 0)            # camera right = body -y
    y_cam = (0.342, 0, 0.940)     # camera up
    z_cam = x_cam × y_cam = (-0.940, 0, 0.342)

    R = [x_cam | y_cam | z_cam] columns
    -> quat ≈ (0.579, 0.406, -0.406, -0.579)

Not added to any env by default — cameras carry real rendering cost. Wire
this in when training visual policies (Quest demos, BC, VLA).

Usage:
    from g1_whole_body.assets.camera_cfg import make_head_camera_cfg

    # In your scene config:
    head_camera = make_head_camera_cfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link/HeadCamera",
    )
"""

import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg


HEAD_CAMERA_OFFSET_POS = (0.105927, 0.0315, 0.339)
HEAD_CAMERA_OFFSET_ROT = (0.579, 0.406, -0.406, -0.579)
HEAD_CAMERA_FOV_Y_DEG = 57.0
HEAD_CAMERA_DEFAULT_WIDTH = 320
HEAD_CAMERA_DEFAULT_HEIGHT = 240


def make_head_camera_cfg(
    prim_path: str,
    update_period: float = 1.0 / 50.0,
    width: int = HEAD_CAMERA_DEFAULT_WIDTH,
    height: int = HEAD_CAMERA_DEFAULT_HEIGHT,
    data_types: tuple[str, ...] = ("rgb",),
) -> CameraCfg:
    """Construct a head-mounted camera attached to torso_link.

    Args:
        prim_path: target prim path. Typically
            "{ENV_REGEX_NS}/Robot/torso_link/HeadCamera".
        update_period: seconds between camera frames. Matches policy rate
            by default (50 Hz).
        width / height: image resolution. ZED-Mini native is 1920×1080;
            we downsample to 320×240 (4:3) for training affordability.
        data_types: any of ("rgb", "depth", "distance_to_image_plane",
            "normals", "semantic_segmentation"). Each adds a render pass.
    """
    # Vertical aperture for fovy=57° at focal_length=24 mm:
    #   v_aperture = 2 * focal * tan(fovy/2)
    #              = 2 * 24 * tan(28.5°)  ≈ 26.07 mm
    # IsaacLab derives vertical FOV from horizontal_aperture / focal_length
    # and aspect ratio, so set horizontal_aperture for the desired FOV.
    horizontal_aperture = 26.07 * (width / height)

    return CameraCfg(
        prim_path=prim_path,
        update_period=update_period,
        height=height,
        width=width,
        data_types=list(data_types),
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=400.0,
            horizontal_aperture=horizontal_aperture,
            clipping_range=(0.05, 10.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=HEAD_CAMERA_OFFSET_POS,
            rot=HEAD_CAMERA_OFFSET_ROT,
            convention="opengl",
        ),
    )
