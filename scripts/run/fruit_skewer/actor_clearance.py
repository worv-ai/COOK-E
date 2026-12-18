"""Read-only human/YAM clearance audit for scripted fruit diagnostics."""

import mujoco
import numpy as np

from cooke.evaluation.native_distance import native_distance_queries


def actor_geoms(model, root):
    bodies = {model.body(root).id}
    for body in range(model.nbody):
        if int(model.body_parentid[body]) in bodies:
            bodies.add(body)
    return np.array([g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in bodies
                     and (model.geom_contype[g] or model.geom_conaffinity[g])], dtype=int)


def internal_wrist_contact(model, a, b):
    """Recognize only the GR1 end-effector housing against its own wrist.

    The fixed eef body sits below hand_pitch -> hand_roll -> hand_yaw.
    Check that exact ancestry instead of exempting more self-collision pairs.
    """
    ba, bb = int(model.geom_bodyid[a]), int(model.geom_bodyid[b])
    for eef, wrist in ((ba, bb), (bb, ba)):
        for side, name in (("l", "left_eef"), ("r", "right_eef")):
            if model.body(eef).name != name:
                continue
            parent = eef
            for expected in (f"{side}_hand_pitch", f"{side}_hand_roll", f"{side}_hand_yaw"):
                parent = int(model.body_parentid[parent])
                if model.body(parent).name != expected:
                    break
            else:
                if parent == wrist:
                    return True
    return False


class ActorClearance:
    """Measure every control tick, even when actor contact masks exclude a pair.

    Distances outside the 30 mm query window are reported as a lower bound.
    This checks the compiled collision shapes, not the avatar's visual mesh.
    """

    def __init__(self, model, human_root="base", robot_root="robot_rig", margin=.03):
        self.model = model
        self.human = actor_geoms(model, human_root)
        self.robot = actor_geoms(model, robot_root)
        if not len(self.human) or not len(self.robot):
            raise ValueError("human and robot collision geometry are required")
        self.margin = margin
        self.rows = {}
        self.ticks = 0
        self.min_gap = margin
        self.action_min_gap = margin

    def update(self, data, phase):
        m, aa, bb = self.model, self.human, self.robot
        ids = np.r_[aa, bb]
        rotation = data.geom_xmat[ids].reshape(-1, 3, 3)
        centre = data.geom_xpos[ids] + np.einsum("nij,nj->ni", rotation, m.geom_aabb[ids, :3])
        extent = np.einsum("nij,nj->ni", np.abs(rotation), m.geom_aabb[ids, 3:])
        split = len(aa)
        near = np.all(np.abs(centre[:split, None] - centre[None, split:]) <=
                      extent[:split, None] + extent[None, split:] + self.margin, axis=2)
        self.ticks += 1
        with native_distance_queries(m):
            for i, j in np.argwhere(near):
                a, b = int(aa[i]), int(bb[j])
                gap = float(mujoco.mj_geomDistance(m, data, a, b, self.margin, None))
                self.min_gap = min(self.min_gap, gap)
                self.action_min_gap = min(self.action_min_gap, gap)
                if gap >= self.margin:
                    continue
                key = (a, b, phase)
                row = self.rows.setdefault(key, dict(
                    human=m.geom(a).name or m.body(int(m.geom_bodyid[a])).name,
                    robot=m.geom(b).name or m.body(int(m.geom_bodyid[b])).name,
                    phase=phase, first_s=float(data.time), last_s=float(data.time),
                    min_gap_mm=self.margin * 1000, penetration_ticks=0))
                row["last_s"] = float(data.time)
                row["min_gap_mm"] = min(row["min_gap_mm"], gap * 1000)
                row["penetration_ticks"] += int(gap < 0.)

    def result(self):
        return dict(control_ticks=self.ticks, min_gap_mm=self.min_gap * 1000,
                    query_limit_mm=self.margin * 1000, collision_free=self.min_gap >= 0.,
                    near_pairs=list(self.rows.values()))
