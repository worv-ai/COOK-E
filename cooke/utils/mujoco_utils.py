from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco
import numpy as np

if TYPE_CHECKING:
    pass


def set_mujoco_joint_pos_by_name(
    mujoco_model: mujoco.MjModel,
    qpos: np.ndarray,
    joint_name: str,
    joint_pos: float,
) -> None:
    """
    Set the position of a MuJoCo joint by its name.

    Args:
        mujoco_model: The MuJoCo model.
        mujoco_data: The MuJoCo data.
        joint_name: The name of the joint to set.
        joint_pos: The desired position for the joint.
    """
    joint_id = mujoco.mj_name2id(mujoco_model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if joint_id == -1:
        return False

    qpos_addr = mujoco_model.jnt_qposadr[joint_id]
    qpos[qpos_addr] = joint_pos
    return True


def calc_mujoco_ctrl_from_qpos(mujoco_model: mujoco.MjModel, mujoco_qpos: np.ndarray) -> np.ndarray:
    """
    Convert MuJoCo qpos to control signals.

    Args:
        mujoco_model: The MuJoCo model.
        mujoco_qpos: The joint configuration in MuJoCo format.

    Returns:
        np.ndarray: The corresponding control signals.
    """
    addresses = mujoco_model.jnt_qposadr[mujoco_model.actuator_trnid[:, 0]]
    return np.asarray(mujoco_qpos[addresses], dtype=float)


