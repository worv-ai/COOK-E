"""Live bowl pinch selection.

All points are metres in world coordinates unless named ``local``. Rotations are
3x3 matrices. Candidate thumb and index pinches are ranked by geometric clearance.
"""

from dataclasses import dataclass
import time

import numpy as np

from cooke.human.human_retarget import PinchHand, _frame


class IndexPinch(PinchHand):
    """Thumb/index opposition; the other three digits stay tucked out of the bowl."""

    def __init__(self, model, side, compact=False):
        self.compact = compact
        super().__init__(model, side)
        opened = dict(
            FFJ3=0.0325, FFJ2=0.2145, FFJ1=0.1776, THJ5=0.1260, THJ4=0.6142, THJ3=0.0982, THJ2=-0.1197, THJ1=0.1057
        )
        for name, value in opened.items():
            bounds = model.jnt_range[model.joint(self.prefix + name).id]
            self.open[self.names.index(name)] = np.clip(value, *bounds)
        rows = [self._geometry(c) for c in self.c]
        self.gap, self.center, self.opposition, self.reach = (np.array(x) for x in zip(*rows))

    def joints(self, closure: float) -> np.ndarray:
        q = super().joints(closure)
        for finger in ("MF", "RF", "LF"):
            if not self.compact:
                for joint, value in ((3, 1.0), (2, 1.2), (1, 0.6)):
                    q[self.names.index(f"{finger}J{joint}")] = value
                continue
            for joint, value in ((3, 1.3), (2, 1.5), (1, 1.0)):
                name = f"{finger}J{joint}"
                bounds = self.m.jnt_range[self.m.joint(self.prefix + name).id]
                q[self.names.index(name)] = np.clip(value, *bounds)
        return q

    def _tips(self, q):
        super()._tips(q)
        return self._tip("thdistal"), self._tip("ffdistal")

    def samples(self, closure: float) -> np.ndarray:
        """Finger capsule centres and palm corners in the wrist frame, for ranking."""
        self._tips(self.joints(closure))
        wrist_r = self.d.xmat[self.wrist].reshape(3, 3)
        wrist_p = self.d.xpos[self.wrist]
        points = []
        for finger in ("th", "ff", "mf", "rf", "lf"):
            for segment in ("proximal", "middle", "distal"):
                b = self.m.body(self.prefix + finger + segment).id
                points.append((self.d.xpos[b] - wrist_p) @ wrist_r)
            points.append((self._tip(finger + "distal") - wrist_p) @ wrist_r)
        for y in (-0.035, 0.035):
            for z in (-0.025, -0.10):
                points.append([-0.012, y, z])
        return np.asarray(points)


@dataclass
class BowlGrasp:
    point: np.ndarray
    rotation: np.ndarray
    closure: float
    clearance_m: float
    selection_s: float = 0.0
    reach_error_m: float | None = None
    lean_deg: float | None = None
    approach: np.ndarray | None = None
    joints: np.ndarray | None = None


def signed_box_clearance(points, lows, highs) -> float:
    """Minimum sampled clearance to collision-geom boxes (6 mm pad margin)."""
    if len(lows) == 0:
        return 1.0
    centre = (lows + highs) / 2
    half = (highs - lows) / 2
    delta = np.abs(np.asarray(points)[:, None, :] - centre) - half
    sdf = np.linalg.norm(np.maximum(delta, 0), axis=2) + np.minimum(delta.max(axis=2), 0)
    return float(sdf.min() - 0.006)


def rank_grasps(points, heading, hand, lows, highs) -> list[BowlGrasp]:
    """Rank 27 fingers-forward candidates against the current neighbours and rim.

    Boxes are per collision geom, not one solid box around a hollow bowl. The
    score is a conservative shortlist heuristic, not a contact-free guarantee.
    """
    points = np.asarray(points)
    lo, hi = points.min(0), points.max(0)
    centre = (lo + hi) / 2
    forward = np.asarray(heading, float).copy()
    forward[2] = 0
    forward /= max(np.linalg.norm(forward), 1e-9)
    candidates = []
    for yaw in (-30, 0, 30):
        a = np.radians(yaw)
        f = np.array(
            [np.cos(a) * forward[0] - np.sin(a) * forward[1], np.sin(a) * forward[0] + np.cos(a) * forward[1], 0.0]
        )
        span = float(np.ptp(points @ f))
        closure = hand.closure_for(span + 0.003)
        offset, opposition, _ = hand.at(closure)
        preshape = max(0.0, closure - 0.08)
        samples = np.concatenate([hand.samples(c) - hand.at(c)[0] for c in (closure, preshape)])
        for tilt in (20, 35, 50):
            t = np.radians(tilt)
            palm_down = np.cos(t) * np.array([0, 0, -1.0]) - np.sin(t) * f
            rotation = _frame(f, palm_down) @ _frame(opposition, np.array([-1.0, 0, 0])).T
            for shift in (-0.006, 0.0, 0.006):
                point = centre + shift * f
                point[2] = hi[2] + 0.003
                cloud = samples @ rotation.T + point
                clearance = signed_box_clearance(
                    np.concatenate([cloud + [0, 0, dz] for dz in (0, 0.04, 0.10, 0.20)]), lows, highs
                )
                candidates.append(BowlGrasp(point, rotation, closure, clearance))
    return sorted(candidates, key=lambda c: -c.clearance_m)


def rank_edges(points, heading, hand, lows, highs) -> list[BowlGrasp]:
    """Oppose the pads across a flat support's thickness at an exposed edge.

    A board's full width is not a finger aperture. Its edge supplies two actual
    surfaces the pads can oppose, using the same measured hand and IK ranking.
    """
    points = np.asarray(points)
    centre = (points.min(0) + points.max(0)) / 2
    thickness = float(np.ptp(points[:, 2]))
    if thickness > 0.07:
        raise ValueError("support edge is too thick or tilted for the finger pinch")
    _, axes = np.linalg.eigh(np.cov(points[:, :2].T))
    closure = hand.closure_for(thickness + 0.003)
    _, opposition, _ = hand.at(closure)
    samples = np.concatenate([hand.samples(c) - hand.at(c)[0] for c in (closure, max(0.0, closure - 0.08))])
    candidates = []
    for horizontal in axes.T:
        for sign in (-1, 1):
            outward = np.r_[sign * horizontal, 0.0]
            edge = float(np.max((points - centre) @ outward))
            point = centre + outward * (edge - 0.012)
            for normal_sign in (-1, 1):
                normal = np.array([0.0, 0.0, normal_sign])
                rotation = _frame(normal, -outward) @ _frame(opposition, np.array([-1.0, 0, 0])).T
                cloud = samples @ rotation.T + point
                clearance = signed_box_clearance(
                    np.concatenate([cloud + [0, 0, dz] for dz in (0, 0.04, 0.10, 0.20)]), lows, highs
                )
                candidates.append(BowlGrasp(point, rotation, closure, clearance, approach=point + outward * 0.08))
    return sorted(candidates, key=lambda c: (-c.clearance_m, float((c.point - centre) @ heading)))


def select_grasp(scene, item: str, human, side: str, destination=None, target=None) -> BowlGrasp:
    """Select from live geometry; no search rollouts, live state writes or snaps."""
    from cooke.kitchen.props import geom_points

    started = time.perf_counter()
    target = geom_points(scene.model, scene.data, scene.geoms(item)) if target is None else np.asarray(target, float)
    c = target.mean(0)
    mine = set(scene.geoms(item))
    lows, highs = [], []
    for g in range(scene.model.ngeom):
        name = scene.model.body(int(scene.model.geom_bodyid[g])).name or ""
        if g in mine or not name.startswith("prop_"):
            continue
        if not (scene.model.geom_contype[g] or scene.model.geom_conaffinity[g]):
            continue
        if np.linalg.norm(scene.data.geom_xpos[g] - c) - scene.model.geom_rbound[g] > 0.25:
            continue
        p = geom_points(scene.model, scene.data, [g])
        if len(p):
            lows.append(p.min(0))
            highs.append(p.max(0))
    heading = human.frame.world_rotation(np.eye(3)) @ human.natural.reach_dir(side, human.frame.point(c))
    support = (scene.items.get(item) or {}).get("kind") == "support"
    rank = rank_edges if support else rank_grasps
    ranked = rank(target, heading, human.natural.index_pinches[side], np.asarray(lows), np.asarray(highs))
    selected = ranked[0]
    body, natural = human.body, human.natural
    saved, old_speed = body.save(), body.ik.max_step
    old_lean = getattr(body.ik, "skill_lean_limit", None)
    old_wrist = getattr(body.ik, "wrist_free", False)
    old_grasps = dict(natural.bowl_grasps)
    from cooke.human import human_retarget as hr

    old_orientation, old_position = hr.IK_ORIENTATION, hr.IK_POSITION
    best = None
    try:
        body.ik.max_step = 10.0
        lean_limit = getattr(human, "motion_lean_deg", 26.0)
        body.ik.skill_lean_limit = lean_limit
        body.ik.wrist_free = getattr(human, "motion_wrist_free", False)
        hr.IK_ORIENTATION = 1.0
        hr.IK_POSITION = 10.0
        for candidate in ranked[: 8 if support else 3]:
            body.restore(saved)
            natural.bowl_grasps[side] = (human.frame.rotation(candidate.rotation), candidate.closure)
            body.closure[side] = max(0.0, candidate.closure - 0.08)
            point_h = human.frame.point(candidate.point)
            body.solve({side: point_h})
            miss = float(np.linalg.norm(body.pinch(side) - point_h))
            rotation = human.frame.world_rotation(body.hand_rotation(side))
            pinch = natural.index_pinches[side]
            cloud = (pinch.samples(candidate.closure) - pinch.at(candidate.closure)[0]) @ rotation.T + candidate.point
            clearance = signed_box_clearance(cloud, np.asarray(lows), np.asarray(highs))
            lean = float(body.lean_deg())
            grasp_joints = body.joints().copy()
            placement_miss = 0.0
            if destination is not None:
                goal = np.asarray(destination) + candidate.point - (target.min(0) + target.max(0)) / 2
                goal[2] += float(np.max(np.linalg.norm(target - candidate.point, axis=1)))
                body.solve({side: human.frame.point(goal)})
                placement_miss = float(np.linalg.norm(body.pinch(side) - human.frame.point(goal)))
            refined = BowlGrasp(
                candidate.point,
                rotation,
                candidate.closure,
                clearance,
                reach_error_m=miss,
                lean_deg=lean,
                approach=candidate.approach,
                joints=grasp_joints,
            )
            score = (miss > 0.025 or lean > lean_limit + 0.001, placement_miss, -clearance, miss)
            if best is None or score < best:
                best, selected = score, refined
    finally:
        natural.bowl_grasps = old_grasps
        body.ik.wrist_free = old_wrist
        hr.IK_ORIENTATION = old_orientation
        hr.IK_POSITION = old_position
        body.ik.max_step = old_speed
        if old_lean is None:
            del body.ik.skill_lean_limit
        else:
            body.ik.skill_lean_limit = old_lean
        body.restore(saved)
    selected.selection_s = time.perf_counter() - started
    return selected
