"""Compile compact container support contacts without changing food-facing surfaces."""
import math

import mujoco
import numpy as np

_MARKER = 'container_proxy_bodies'


def update_support_contacts(model, data):
    """Restore ordinary exterior wall contacts if a supported container moves or tips."""
    marker = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, _MARKER)
    if marker < 0:
        return
    def values(index):
        start, size = int(model.numeric_adr[index]), int(model.numeric_size[index])
        return model.numeric_data[start:start+size].astype(int)
    bodies = values(marker)
    added = values(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, 'container_proxy_added'))
    original = values(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, 'container_proxy_original'))
    if len(original) == 1 and original[0] == 0:
        original = original[:0]
    ref_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, 'container_proxy_reference')
    moved = False
    if ref_id >= 0:
        start, size = int(model.numeric_adr[ref_id]), int(model.numeric_size[ref_id])
        reference = model.numeric_data[start:start+size]
        if reference[0] == 0:
            reference[1:] = data.xpos[bodies].ravel()
            reference[0] = 1
        moved = bool(np.any(np.linalg.norm(data.xpos[bodies]-reference[1:].reshape(-1, 3), axis=1) > .005))
    tilted = moved or bool(np.any(data.xmat[bodies, 8] < math.cos(math.radians(5))))
    desired = np.sort(np.r_[original, np.zeros_like(added) if tilted else added])
    if len(desired) != model.nexclude:
        raise ValueError('Container support exclusion metadata mismatch')
    if not np.array_equal(model.exclude_signature, desired):
        model.exclude_signature[:] = desired


def step(model, data, *args, **kwargs):
    update_support_contacts(model, data)
    return mujoco.mj_step(model, data, *args, **kwargs)
