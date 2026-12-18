"""Scene preparation helpers for GR1 pick-and-place inputs (settle, idle check, clutter relocation).

Ported from checkout A's scripts/tools/assisted_all_prepare.py (same logic and thresholds); the guard reads
this package's STOP file and the protected supports are a module setting (v8: the fixed task board).
"""

from __future__ import annotations

from cooke.human.container_collision_geometry import step as container_step

import math
from pathlib import Path

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
STOP = ROOT / "logs/gr1_pnp/control/STOP"
SETTLE_SECONDS = 20.0
IDLE_SECONDS = 20.0
MIN_PROP_GAP = 0.01
PROTECTED = {"cutting_board"}


def guard():
    if STOP.exists():
        raise RuntimeError("gr1_pnp_stop_requested")


def state(data, model=None):
    saved = {
        "qpos": data.qpos.tolist(),
        "qvel": data.qvel.tolist(),
        "ctrl": data.ctrl.tolist(),
        "eq_active": data.eq_active.tolist(),
        "qacc_warmstart": data.qacc_warmstart.tolist(),
        "mocap_pos": data.mocap_pos.tolist(),
        "mocap_quat": data.mocap_quat.tolist(),
        "time": float(data.time),
    }
    if model is not None:
        flags = mujoco.mjtState.mjSTATE_INTEGRATION
        values = np.empty(mujoco.mj_stateSize(model, flags))
        mujoco.mj_getState(model, data, values, flags)
        saved["integration"] = values.tolist()
        saved["integration_flags"] = int(flags)
    return saved


class PreparationError(ValueError):
    def __init__(self, reason, evidence=None):
        super().__init__(reason)
        self.evidence = evidence or {}


def settle(model, data, seconds=SETTLE_SECONDS):
    hold = data.ctrl.copy()
    for index in range(int(math.ceil(seconds / model.opt.timestep))):
        if index % 100 == 0:
            guard()
        data.ctrl[:] = hold
        previous_time = float(data.time)
        container_step(model, data)
        if float(data.time) < previous_time:
            raise PreparationError(
                "physics_reset_during_settle", {"time_before": previous_time, "time_after": float(data.time)}
            )
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            raise PreparationError("settle_nonfinite")
    mujoco.mj_forward(model, data)
