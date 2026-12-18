"""Plan recipe-relative shrimp and lemon poses."""
import mujoco
import numpy as np
from . import flat_recipe_pose
from .stack_alignment import plan
from .flat_recipe_pose import LEMON_OFFSET, LEMON_YAW_DEG


def planner(model, data, **kwargs):
    names = [*kwargs['chain'][1:], kwargs['item']]
    base = model.body('prop_' + kwargs['chain'][0]).id
    rotation = data.xmat[base].reshape(3, 3)
    baseq = np.empty(4)
    mujoco.mju_mat2Quat(baseq, rotation.reshape(-1))
    refs, offsets = {}, {}
    for name in names:
        refs[name] = baseq.copy()
        if name.startswith('shrimp_'):
            half = np.deg2rad(flat_recipe_pose.SHRIMP_ROLL_DEG / 2)
            roll = np.array([np.cos(half), np.sin(half), 0., 0.])
            mujoco.mju_mulQuat(refs[name], baseq, roll)
            offsets[name] = (rotation @ np.array(flat_recipe_pose.SHRIMP_OFFSET))[:2]
        elif name.startswith('lemon_'):
            half = np.deg2rad(LEMON_YAW_DEG / 2)
            yaw = np.array([np.cos(half), 0., 0., np.sin(half)])
            mujoco.mju_mulQuat(refs[name], baseq, yaw)
            offsets[name] = (rotation @ np.array(LEMON_OFFSET))[:2]
    candidate = plan(model, data, **kwargs, reference_quaternions=refs,
                     reference_offsets=offsets, root_radius_m=.004,
                     avoid_neighbor_contacts=True, preserve_supported_foreign=True)
    candidate.audit['lemon_pose_candidate'] = dict(
        offset_m=LEMON_OFFSET, yaw_deg=LEMON_YAW_DEG,
        evidence='candidate 16; reduced synthetic hold only')
    return candidate
