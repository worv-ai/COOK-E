"""When a robot gripper holds an item: one rule for every task's state engine (all tasks).

A robot hand holds an item only when two of its fingers press it from opposite sides: the mean contact normals of two
fingers on the item (item -> finger) point against each other (cosine below PINCH_OPPOSITION). Two closed fingertips
resting on its top also touch it with two fingers (a private s5 run: the closed jaws sat on salmon_r_1 in its dish for
86 s and the person was told the robot held it). configs/benchmark/settings.yaml state_engine.robot_pinch_hold (false:
the older rule, any two fingers touching). Users: tasks/state_base.py (Sandwich, Canape), cleanup_collab.RobotHands
(Cleanup), fruit_skewer.skills.FruitScene.robot_pinched (Fruit). Only the robot's hands; the person's grips are
unchanged.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from cooke.runtime.run_spec import state_engine_setting

ROBOT_PINCH_HOLD = bool(state_engine_setting("robot_pinch_hold"))
PINCH_OPPOSITION = -0.3
TOUCH_M = 0.001


def pinched(pushes: Mapping) -> bool:
    """``pushes``: {finger: item -> finger contact normals (one vector, a sum of vectors or a list of them)} of one
    hand on one item. True when two of the fingers' mean normals oppose (cosine < PINCH_OPPOSITION)."""
    means = []
    for value in pushes.values():
        v = np.asarray(value, dtype=float)
        if v.ndim == 2:
            v = v.mean(axis=0) if len(v) else np.zeros(3)
        norm = float(np.linalg.norm(v))
        if norm > 1e-9:
            means.append(v / norm)
    return any(float(a @ b) < PINCH_OPPOSITION for k, a in enumerate(means) for b in means[k + 1 :])
