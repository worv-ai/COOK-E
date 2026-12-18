"""GR1 tool grasp geometry shared by the Viser wrist views and the episode cameras (no viewer dependency)."""

import mujoco
import numpy as np

GR1_GRIPPER_FINGER_JOINTS = ("{side}_gripper_finger_a", "{side}_gripper_finger_b")
GR1_GRIPPER_PAD_INNER_OFFSET = 0.001
GR1_GRIPPER_PAD_Z = (-0.137, -0.037)
GR1_GRIPPER_PAD_HALF_Y = 0.02
GR1_GRIPPER_TOOL_POINT_Z = -0.087
GR1_DEX_PALM_BODY = "{prefix}_palm"
GR1_DEX_GRASP_CENTER = (-0.02, 0.045, -0.14)
GR1_DEX_GRASP_RADIUS = 0.03
GR1_DEFAULT_GRASP_POINT = (0.0, 0.0, -0.10)
DEFAULT_WRIST_CAMERA_OFFSET = (0.06, 0.07, 0.12)
DEFAULT_WRIST_CAMERA_FOV = 85.0


def gr1_grasp_point(model: mujoco.MjModel, side: str) -> np.ndarray:
    """Wrist-frame point where the GR1 tool on ``side`` grasps: the gripper's tool point, the Shadow hand's
    fingertip meeting ball, or a default 10 cm down the tool axis for an unrecognised tool."""
    palm_side = 1.0 if side == "left" else -1.0
    joints = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n.format(side=side)) for n in GR1_GRIPPER_FINGER_JOINTS
    ]
    if all(j >= 0 for j in joints):
        return np.array([0.0, 0.0, GR1_GRIPPER_TOOL_POINT_Z])
    palm = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, GR1_DEX_PALM_BODY.format(prefix=side[0] + "h"))
    if palm >= 0:
        x, y, z = GR1_DEX_GRASP_CENTER
        return np.array([x, palm_side * y, z])
    return np.array(GR1_DEFAULT_GRASP_POINT)


def gr1_wrist_camera(model, data, body_id: int, side: str, offset, fov: float):
    """(eye, forward, up, fov) of a GR1 wrist camera, exactly as the Viser wrist panel places it.

    GR1 tools extend along wrist -z. The mirrored wrist frames have opposite local y axes: -y is above the left
    hand, +y above the right; +x is the little-finger side of both. The camera sits back along the forearm and off
    to that side, looking at the tool's grasp point, so the fingers and what is between them stay in view.
    """
    rotation = data.xmat[body_id].reshape(3, 3)
    up = -1.0 if side == "left" else 1.0
    side_m, above_m, back_m = offset
    local_eye = np.array([side_m, up * above_m, back_m], dtype=float)
    eye = data.xpos[body_id] + rotation @ local_eye
    forward = rotation @ (gr1_grasp_point(model, side) - local_eye)
    return eye, forward, rotation @ np.array([0.0, up, 0.0]), float(fov)
