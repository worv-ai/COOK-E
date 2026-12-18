"""Feed forward bias forces for the human cracker controller."""

import mujoco
import numpy as np


def task_enabled(task, profile_name, requested):
    """Only the diagnosed cracker controller uses this optional compensation."""
    return bool(requested and profile_name == "canape"
                and task.partition("_")[0] == "PlaceCracker")


def position_axes(model, names):
    """Unit-gear scalar position drives only; exclude fingers and other actuators."""
    axes = []
    for name in names:
        if not any(part in name for part in ("torso_waist_", "_shoulder_", "_elbow_", "_wrist_")):
            continue
        joint = model.joint(name).id
        if model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        actuators = np.flatnonzero(model.actuator_trnid[:, 0] == joint)
        if len(actuators) != 1:
            continue
        actuator = int(actuators[0])
        kp = float(model.actuator_gainprm[actuator, 0])
        if (model.actuator_trntype[actuator] != mujoco.mjtTrn.mjTRN_JOINT
                or kp <= 0 or not np.isclose(model.actuator_biasprm[actuator, 1], -kp)
                or not np.allclose(model.actuator_gear[actuator], [1, 0, 0, 0, 0, 0])):
            continue
        axes.append((name, int(model.jnt_dofadr[joint]), kp))
    return axes


def offsets(data, axes, max_radians=.05):
    """Convert the measured native bias force to a bounded position-command offset."""
    return {name: float(np.clip(data.qfrc_bias[dof] / kp, -max_radians, max_radians))
            for name, dof, kp in axes}
