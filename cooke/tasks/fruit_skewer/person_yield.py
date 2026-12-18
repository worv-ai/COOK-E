"""Opt-in yield for the fruit person (``FRUIT_PERSON_YIELD=1``; off by default), after the SharedSpaceYield.

Goal (the person should not get stuck but recover from this situation, for example by moving back),
after person + Astra comm on seed 8: the robot's left arm stayed pressed against the skewer he held at the station from
494 s to the end (1000 s); the robot kept asking him to move his hand, his serves found no clear lane, and neither
moved. the SharedSpaceYield (shared_plate_guard) backs a blocked person away along his own poses, keeping what he
holds, until he is clear; with a robot partner his hybrid_run only pauses the person (allow_yield=False). Here the person
also gives way to the robot:

1. Trigger: robot geometry touches his body or an item he holds for :data:`AFTER_S` while he holds still, i.e. between
   skills or in a skill's wait hold (the serve's "the robot is in the way of the plate"). A wait hold is then ended
   as failed ("the robot is pressing on ..."), so the yield can run.
2. Move: each touched hand goes back toward him and a little up in :data:`STEP_M` steps, at most :data:`MAX_M`, and
   stops once it is :data:`CLEAR_M` from the robot; a step that would bring it nearer than :data:`NEAR_M` in front of him
   goes straight up instead (away-from-contact steps swung the stick into the holder; back steps did not). What he holds stays in his hand; nothing is moved for him and the
   robot is not touched by the rule; the next skill plans from the measured pose (FRUIT_PERSON_SYNC_POSE).
3. Bounded: at most :data:`MAX_PER_MIN` yields in any 60 s; a yield that cannot clear ends as failed.

It runs as the automatic task ``Yield`` (a reflex like the, not a choice offered to the Qwen person); its result row
reaches him like any skill result. Every hook is guarded by :data:`ENABLED`; with the flag unset nothing changes.
"""

from __future__ import annotations

import os

import numpy as np

ENABLED = os.environ.get("FRUIT_PERSON_YIELD") == "1"
AFTER_S = 3.0
CHECK_S = 0.25
STEP_M = 0.04
MAX_M = 0.16
UP_M = 0.25
CLEAR_M = 0.03
NEAR_M = 0.30
MAX_PER_MIN = 3
TASK = "Yield"


def _side_of(name: str) -> str | None:
    n = name.lower()
    if n.startswith(("lh_", "l_", "left")):
        return "l"
    if n.startswith(("rh_", "r_", "right")):
        return "r"
    return None


class Watch:
    """Robot contact on the person's body and held items, sampled every CHECK_S (FruitSkills owns one)."""

    def __init__(self, skills):
        self.skills = skills
        m = skills.model
        h = skills.human
        root = h.model.body("base").id
        bodies = {root}
        for b in range(root + 1, m.nbody):
            if int(m.body_parentid[b]) in bodies:
                bodies.add(b)
        self.person_geom_side = {g: _side_of(m.body(int(m.geom_bodyid[g])).name or "") for g in range(m.ngeom)
                              if int(m.geom_bodyid[g]) in bodies}  # fmt: skip
        self.robot_geoms = np.array([g for g in range(m.ngeom)
                                     if (m.body(int(m.geom_bodyid[g])).name or "").startswith("yam")], dtype=int)  # fmt: skip
        self.since: float | None = None
        self.last_check = -1e9
        self.sides: set = set()
        self.parts: set = set()
        self.points: dict = {}
        self.yields: list[float] = []

    def _touched(self) -> tuple[set, set]:
        m, d, h = self.skills.model, self.skills.data, self.skills.human
        held = {}
        for label, (side, _, _) in h.attached.items():
            for g in h.item_geoms.get(label, ()):
                held[int(g)] = (label, side)
        sides, parts = set(), set()
        self.points = {}
        n = int(d.ncon)
        if not n or not len(self.robot_geoms):
            return sides, parts
        g = d.contact.geom[:n]
        robot = np.isin(g, self.robot_geoms)
        for c in np.nonzero(robot[:, 0] ^ robot[:, 1])[0]:
            other = int(g[c, 1] if robot[c, 0] else g[c, 0])
            if other in held:
                label, side = held[other]
                sides.add(side)
                parts.add(label.removeprefix("prop_"))
            elif other in self.person_geom_side:
                side = self.person_geom_side[other]
                if side:
                    sides.add(side)
                parts.add({"l": "left hand", "r": "right hand"}.get(side, "body"))
            else:
                continue
            if side:
                self.points.setdefault(side, []).append(np.array(d.contact[c].pos, float))
        return sides, parts

    def update(self, now: float) -> None:
        if now - self.last_check < CHECK_S:
            return
        self.last_check = now
        self.sides, self.parts = self._touched()
        if self.sides or self.parts:
            self.since = now if self.since is None else self.since
        else:
            self.since = None

    def jammed(self, now: float) -> bool:
        """Robot contact for AFTER_S on a hand or held item, and the yield budget not used up."""
        if self.since is None or now - self.since < AFTER_S or not self.sides:
            return False
        return sum(1 for t in self.yields if now - t < 60.0) < MAX_PER_MIN

    def reason(self) -> str:
        what = ", ".join(sorted(self.parts)) or "you"
        return f"the robot is pressing on {what}"

    def clearance(self, sides) -> float:
        """Smallest distance (m, capped at 0.1) between the robot and the given hands and what they hold."""
        import mujoco

        m, d, h = self.skills.model, self.skills.data, self.skills.human
        mine = [g for g, s in self.person_geom_side.items() if s in sides]
        for label, (side, _, _) in h.attached.items():
            if side in sides:
                mine += [int(g) for g in h.item_geoms.get(label, ())]
        best = 0.1
        ft = np.zeros(6)
        for a in mine:
            for b in self.robot_geoms:
                best = min(best, float(mujoco.mj_geomDistance(m, d, int(a), int(b), best, ft)))
                if best <= 0.0:
                    return best
        return best


def plan(skills, now: float) -> tuple[list[dict], dict]:
    """The yield's phases: every touched hand back toward him (and a little up) until CLEAR_M from the robot."""
    from cooke.tasks.fruit_skewer import skills as fs
    from scipy.spatial.transform import Rotation

    h, watch = skills.human, skills.yield_watch
    sides = sorted(watch.sides)
    home_yaw = float(h.natural.home[2])
    fwd = h.frame.world_rotation(Rotation.from_euler("z", home_yaw).as_matrix())[:, 0]
    fwd = np.r_[fwd[:2], 0.0] / max(float(np.linalg.norm(fwd[:2])), 1e-9)
    start = {s: h.frame.world_point(h.body.pinch(s)).copy() for s in sides}
    base = h.data.xpos[h.model.body("base").id].copy()
    back = -fwd + np.array([0.0, 0.0, UP_M])

    def point(s, k):
        p = start[s] + back * STEP_M * k
        if float(np.dot(p - base, fwd)) < NEAR_M:
            p = start[s] + np.array([0.0, 0.0, STEP_M * k])
        return p

    steps = []
    for k in range(1, int(round(MAX_M / STEP_M)) + 1):
        for s in sides:
            steps.append(fs.goto(lambda hh, s=s, k=k: point(s, k), lambda hh, s=s: s))

    def clear(hh):
        return watch.clearance(sides) >= CLEAR_M

    phases = [dict(kind="steps", name="move back from the robot", steps=steps, until=clear),
              *[fs.settle(s, name="let the hand settle") for s in sides]]
    info = dict(item=None, sides=sides, touched=sorted(watch.parts), moving=list(h.attached),
                start={s: np.round(p, 3).tolist() for s, p in start.items()})  # fmt: skip
    watch.yields.append(now)
    return phases, info


def check(skills) -> tuple[bool, str]:
    """A yield ends ok once the touched hands are CLEAR_M from the robot, with everything he held still in hand."""
    watch, cur = skills.yield_watch, skills.current
    sides = cur["info"].get("sides", [])
    held = cur["info"].get("moving", [])
    lost = [n for n in held if n not in skills.human.attached]
    gap = watch.clearance(sides)
    hands = " and ".join({"l": "left", "r": "right"}[s] for s in sides) + (" hands" if len(sides) > 1 else " hand")
    what = f"the {hands}" + (f" with {', '.join(n.removeprefix('prop_') for n in held)}" if held else "")
    if lost:
        return False, f"moved {what} back but dropped {', '.join(lost)}"
    if gap < CLEAR_M:
        return False, f"moved {what} back but the robot still presses on it ({gap * 1000:.0f} mm)"
    return True, f"moved {what} back from the robot's arm ({gap * 1000:.0f} mm clear)"


def end_wait_hold(skills, now: float) -> bool:
    """In a skill's wait hold (he holds still): the robot pressing on him ends the skill as failed. True: ended."""
    h = skills.human
    if not h.queue or h.queue[0].get("kind") != "hold" or h.queue[0].get("activity") != "wait":
        return False
    h._fail(skills.human_now() if hasattr(skills, "human_now") else now, skills.yield_watch.reason())
    return True
