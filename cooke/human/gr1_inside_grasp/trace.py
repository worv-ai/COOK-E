"""Run bookkeeping for the GR1 inside-grasp runner: JSON saving, model-state snapshots, motion traces, trace scoring."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path


def clean(value):
    import numpy as np

    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def physics_record(model, *, backend=None, release_timestep=None):
    """Record effective solver options without changing the model."""
    return dict(
        timestep_s=float(model.opt.timestep),
        integrator=int(model.opt.integrator),
        solver=int(model.opt.solver),
        iterations=int(model.opt.iterations),
        tolerance=float(model.opt.tolerance),
        enableflags=int(model.opt.enableflags),
        disableflags=int(model.opt.disableflags),
        backend=backend,
        release_timestep_s=release_timestep,
    )


def snapshot(model, data):
    return {
        **{
            k: getattr(model, k).copy()
            for k in ("eq_solref", "eq_solimp", "eq_data", "geom_contype", "geom_conaffinity")
        },
        "disableflags": int(model.opt.disableflags),
        "timestep": float(model.opt.timestep),
        "eq_active": data.eq_active.copy(),
    }


def restored(before, model, data):
    import numpy as np

    after = snapshot(model, data)
    return {k: bool(np.array_equal(v, after[k])) for k, v in before.items()}


def make_trace(model, data):
    import numpy as np
    from cooke.human.gr1_mobile_base import pelvis_lock

    frames = [data.qpos.copy()]
    times = [float(data.time)]
    phases = ["initial"]
    velocities = [data.qvel.copy()]
    events = []
    last_masks = [None]
    lock = pelvis_lock(model)
    last_lock = [None if lock is None else bool(data.eq_active[lock])]
    if lock is not None:
        events.append(
            dict(
                time=float(data.time),
                phase="initial",
                actor_lock=dict(name=model.equality(lock).name, active=last_lock[0]),
            )
        )

    def callback(event):
        event = dict(event)
        masks = np.column_stack((model.geom_contype, model.geom_conaffinity))
        if last_masks[0] is None or not np.array_equal(masks, last_masks[0]):
            event["contact_masks"] = masks.tolist()
            last_masks[0] = masks.copy()
        if lock is not None and bool(data.eq_active[lock]) != last_lock[0]:
            last_lock[0] = bool(data.eq_active[lock])
            event["actor_lock"] = dict(name=model.equality(lock).name, active=last_lock[0])
        frames.append(data.qpos.copy())
        times.append(float(data.time))
        phases.append(event.get("phase", "unknown"))
        velocities.append(data.qvel.copy())
        events.append(clean(event))

    callback.velocities = velocities
    return frames, times, phases, events, callback


_SCORE_CONTEXT = None


def load_state(model, data, state):
    """Restore a frozen manifest initial state (same as scripts/tools/benchmark_pick_place._load_state)."""
    import mujoco
    import numpy as np

    mujoco.mj_resetData(model, data)
    if "integration" in state:
        flags = int(state["integration_flags"])
        values = np.asarray(state["integration"], dtype=float)
        if values.shape != (mujoco.mj_stateSize(model, flags),) or not np.isfinite(values).all():
            raise ValueError("Invalid integration state for this model")
        mujoco.mj_setState(model, data, values, flags)
        mujoco.mj_forward(model, data)
        return
    for name in ("qpos", "qvel", "ctrl", "eq_active", "qacc_warmstart", "mocap_pos", "mocap_quat"):
        dest = getattr(data, name)
        values = np.asarray(state[name], dtype=dest.dtype)
        if values.size == 0 and dest.size == 0:
            values = values.reshape(dest.shape)
        if values.shape != dest.shape:
            raise ValueError(f"Manifest state {name} shape {values.shape} does not match scene {dest.shape}")
        dest[:] = values
    data.time = float(state["time"])
    mujoco.mj_forward(model, data)
