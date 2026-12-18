"""World and support-relative poses from the compiled GR1 scene."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from cooke.robot.panda_handover import body_descendants


def matrix_pose(matrix: np.ndarray) -> list[float]:
    """Convert SE(3) to xyz, quaternion wxyz."""
    q = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    return np.r_[matrix[:3, 3], q[3], q[:3]].tolist()


def pose_matrix(pose) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, 3] = pose[:3]
    matrix[:3, :3] = Rotation.from_quat(np.asarray(pose)[[4, 5, 6, 3]]).as_matrix()
    return matrix


def body_matrix(data: mujoco.MjData, body: int) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = data.xmat[body].reshape(3, 3)
    matrix[:3, 3] = data.xpos[body]
    return matrix


class SupportRelativePose:
    """Measure a goal in its support frame; never move objects or inject success."""
    def __init__(self, model, data, geom_name, world_pose, *, body_name=None, support_bodies=None):
        if bool(geom_name) == bool(body_name):
            raise ValueError("Exactly one support reference is required")
        self.geom = model.geom(geom_name).id if geom_name else None
        self.body = model.body(body_name).id if body_name else None
        if self.geom is not None:
            self.geoms = {self.geom}
        else:
            bodies = set()
            for name in support_bodies or [body_name]:
                bodies.update(body_descendants(model, model.body(name).id))
            self.geoms = {g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in bodies}
            if not self.geoms:
                raise ValueError("Empty support surface set")
        self.local = np.linalg.inv(self.frame(data)) @ pose_matrix(world_pose)

    def frame(self, data):
        T = np.eye(4)
        if self.geom is not None:
            T[:3, :3] = data.geom_xmat[self.geom].reshape(3, 3)
            T[:3, 3] = data.geom_xpos[self.geom]
        else:
            T[:3, :3] = data.xmat[self.body].reshape(3, 3)
            T[:3, 3] = data.xpos[self.body]
        return T

    def pose(self, data):
        return np.asarray(matrix_pose(self.frame(data) @ self.local))
