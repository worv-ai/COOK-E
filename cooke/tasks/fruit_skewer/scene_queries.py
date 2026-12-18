from __future__ import annotations

import math
import os
import re
import mujoco
import numpy as np

from cooke.tasks.fruit_skewer import motion_settings
from cooke.tasks.fruit_skewer.motion_settings import (
    BOARD, PERSON_HANDLE_AT, HANDLE_PAD_ABOVE_M, HOLDERS, PREFIX, SAUCER,
)


def kind_of(name: str) -> str:
    m = re.match(r"(.+)_\d+$", name)
    return m.group(1) if m else name


class FruitScene:
    """What the skills read: pieces, skewers, bowls, the plate and the boards (world metres), and the pierce rule."""

    def __init__(self, model, data, rule):
        self.model, self.data, self.rule = model, data, rule
        self.pieces = {p.name[len(PREFIX) :]: kind_of(p.name[len(PREFIX) :]) for p in rule.pieces}
        self.skewers = [s.name[len(PREFIX) :] for s in rule.skewers]
        self._geoms: dict[str, list[int]] = {}
        self.items = {n: dict(kind="piece", ingredient=k) for n, k in self.pieces.items()}
        self.items.update({n: dict(kind="skewer", ingredient="skewer") for n in self.skewers})
        self._offers: dict = {}

    def body(self, name: str) -> int:
        return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, PREFIX + name)

    def geoms(self, name: str) -> list[int]:
        if name not in self._geoms:
            root = self.body(name)
            m = self.model
            self._geoms[name] = [g for g in range(m.ngeom) if int(m.body_rootid[m.geom_bodyid[g]]) == root
                                 and (m.geom_contype[g] or m.geom_conaffinity[g])]  # fmt: skip
        return self._geoms[name]

    def box(self, name: str):
        from cooke.kitchen.props import geom_points

        p = geom_points(self.model, self.data, self.geoms(name))
        return p.min(0), p.max(0)

    def centre(self, name: str) -> np.ndarray:
        lo, hi = self.box(name)
        return (lo + hi) / 2

    def top(self, name: str) -> float:
        return float(self.box(name)[1][2])

    def in_play(self, name: str) -> bool:
        return self.body(name) >= 0 and bool(self.geoms(name)) and float(self.data.xpos[self.body(name)][2]) > -0.3

    def inside_xy(self, name: str, container: str, margin: float = 0.0) -> bool:
        c = self.centre(name)
        lo, hi = self.box(container)
        return bool(lo[0] - margin < c[0] < hi[0] + margin and lo[1] - margin < c[1] < hi[1] + margin)

    def bowl(self, kind: str) -> str:
        return f"bowl_{kind}"

    def k_of(self, skewer: str) -> int:
        return self.skewers.index(skewer)

    def piece_index(self, name: str) -> int:
        return list(self.pieces).index(name)

    def stick(self, skewer: str):
        """(centre, unit axis toward the tip, tip-end coordinate, handle-end coordinate) of the stick (world)."""
        return self.rule.stick_frame(self.k_of(skewer))

    def on(self, skewer: str) -> list[str]:
        """Pieces on ``skewer`` from the handle end to the tip (the pierce rule's order)."""
        return [n[len(PREFIX) :] for n in self.rule.order()[PREFIX + skewer]]

    def pierced_by(self, piece: str) -> str | None:
        k = self.rule.pieces[self.piece_index(piece)].pierced_by
        return None if k is None else self.skewers[k]

    def plug_pose(self, piece: str):
        """(channel centre, channel axis) of a piece (world)."""
        g = self.rule.pieces[self.piece_index(piece)].plug
        return self.data.geom_xpos[g].copy(), self.data.geom_xmat[g].reshape(3, 3)[:, 0].copy()

    def half_len(self, piece: str) -> float:
        return float(self.rule.pieces[self.piece_index(piece)].half_len)

    def handle(self, skewer: str):
        """(paddle centre, its axis toward the tip, half length, half width, half thickness) (world)."""
        s = self.rule.skewers[self.k_of(skewer)]
        g = s.handle
        _, axis, _, _ = self.stick(skewer)
        return self.data.geom_xpos[g].copy(), axis, *map(float, self.model.geom_size[g])

    def handle_point(self, skewer: str, part: str = "inner") -> np.ndarray:
        """The middle of the paddle's inner (stick side) or outer half, at its centre height (world)."""
        c, axis, half, _, _ = self.handle(skewer)
        return c + axis * (0.5 * half if part == "inner" else -0.5 * half)

    def level_deg(self, skewer: str) -> float:
        _, axis, _, _ = self.stick(skewer)
        return math.degrees(math.asin(min(1.0, abs(float(axis[2])))))

    def in_bowl(self, piece: str) -> bool:
        return self.pierced_by(piece) is None and self.inside_xy(piece, self.bowl(self.pieces[piece]))

    def bowl_pieces(self, kind: str) -> list[str]:
        return [n for n, k in self.pieces.items() if k == kind and self.in_bowl(n)]

    def has_saucer(self) -> bool:
        return self.body(SAUCER) >= 0

    def on_saucer(self, piece: str) -> bool:
        """The piece lies on the saucer: not on a stick, its centre over the saucer's floor and its underside within
        2 cm of the floor (a piece carried over it is higher)."""
        if not self.has_saucer() or self.pierced_by(piece) is not None:
            return False
        lo, hi = self.box(SAUCER)
        c = self.centre(piece)
        centre = (lo + hi) / 2
        return bool(np.linalg.norm(c[:2] - centre[:2]) < 0.5 * (hi[0] - lo[0]) - 0.004
                    and self.box(piece)[0][2] < hi[2] + 0.02)  # fmt: skip

    def saucer_pieces(self) -> list[str]:
        return [n for n in self.pieces if self.on_saucer(n)]

    def saucer_spot(self) -> np.ndarray:
        """The middle of the saucer's floor (world; z = the floor's top, 1.2 mm under the rim)."""
        lo, hi = self.box(SAUCER)
        return np.r_[(lo[:2] + hi[:2]) / 2, hi[2] - 0.0012]

    def finger_touch(self, name: str) -> bool:
        """A robot jaw touches the item (kitchen_robots.finger_owner); one contact scan per tick for all items."""
        return name in self.robot_touched()

    def robot_touched(self) -> set:
        now = float(self.data.time)
        if getattr(self, "_touch_t", None) == now:
            return self._touch
        from cooke.robot.kitchen_robots import finger_owner

        m, d = self.model, self.data
        if not hasattr(self, "_finger_geoms"):
            self._finger_geoms = np.array([g for g in range(m.ngeom)
                                           if finger_owner((m.body(int(m.geom_bodyid[g])).name or "").lower())
                                           is not None], dtype=int)  # fmt: skip
            self._root_name = {}
            for n in self.items:
                for g in self.geoms(n):
                    self._root_name[g] = n
        touched = set()
        n = int(d.ncon)
        if n:
            g = d.contact.geom[:n]
            hit = np.isin(g, self._finger_geoms)
            for c in np.nonzero(hit[:, 0] | hit[:, 1])[0]:
                for other in (int(g[c, 0]), int(g[c, 1])):
                    if other in self._root_name:
                        touched.add(self._root_name[other])
        self._touch, self._touch_t = touched, now
        return touched

    def robot_pinched(self) -> set:
        """Items a robot hand grips now: two finger bodies of one hand on it, pressing from opposite sides
        (robot_grip.pinched, the rule of every task; with state_engine.robot_pinch_hold false: any two fingers of one
        hand touching). What fruit_skewer.state's ``held_robot`` reads; :meth:`robot_touched` (any finger contact)
        stays the touch for the space guard and the knock rule."""
        from cooke.robot.kitchen_robots import finger_owner
        from cooke.tasks import robot_grip

        now = float(self.data.time)
        if getattr(self, "_pinch_t", None) == now:
            return self._pinch
        self.robot_touched()
        m, d = self.model, self.data
        if not hasattr(self, "_finger_hand"):
            self._finger_hand = {}
            for g in self._finger_geoms.tolist():
                body = int(m.geom_bodyid[g])
                self._finger_hand[g] = (finger_owner((m.body(body).name or "").lower()), body)
        pushes: dict = {}
        n = int(d.ncon)
        for c in range(n):
            if float(d.contact.dist[c]) > robot_grip.TOUCH_M:
                continue
            g0, g1 = int(d.contact.geom[c, 0]), int(d.contact.geom[c, 1])
            normal = np.asarray(d.contact.frame[c, :3], float)
            for finger, other, v in ((g0, g1, -normal), (g1, g0, normal)):
                if finger in self._finger_hand and other in self._root_name:
                    hand, body = self._finger_hand[finger]
                    fingers = pushes.setdefault((self._root_name[other], hand), {})
                    fingers[body] = fingers.get(body, 0.0) + v
        held = set()
        for (item, _), fingers in pushes.items():
            if len(fingers) >= 2 and (not robot_grip.ROBOT_PINCH_HOLD or robot_grip.pinched(fingers)):
                held.add(item)
        self._pinch, self._pinch_t = held, now
        return held

    def worktop_z(self) -> float:
        return float(self.box(BOARD)[0][2])


def station_bowl_gap_m() -> float:
    """Predicted fingertip gap (m) the station planner requires to bowl geoms (default 3 mm = unchanged)."""
    try:
        return float(np.clip(float(os.environ.get("FRUIT_PERSON_STATION_BOWL_GAP_MM", "3")), -1., 3.)) / 1000.
    except ValueError:
        return .003


_BOWL_GEOMS = {}


def graze_allowed_body(scene, body_name) -> bool:
    """Bodies whose fingertip grazes the practical rule ignores below 3 mm: bowls and loose fruit pieces (never
    skewers, the holder, the plate or the robot)."""
    name = body_name or ""
    if not name.startswith(PREFIX):
        return False
    short = name[len(PREFIX):]
    return short.startswith("bowl_") or short in scene.pieces


def station_bowl_relaxation(scene, cap: float = .003) -> dict:
    """PinchClearance.gap keyword arguments for the station bowl-rim allowance (empty when it is off).

    The allowance is .003 - FRUIT_PERSON_STATION_BOWL_GAP_MM, capped at ``cap`` (execution's re-check uses a smaller
    cap than the cold planner so the reached-pose descent never accepts a predicted rim penetration)."""
    relax = min(cap, max(0., .003 - station_bowl_gap_m())) if motion_settings.THREAD_STATION and motion_settings.NATURAL_PLAN else 0.
    if relax <= 0:
        return {}
    key = id(scene.model)
    if key not in _BOWL_GEOMS:
        m = scene.model
        _BOWL_GEOMS[key] = {g for g in range(m.ngeom) if graze_allowed_body(scene, m.body(int(m.geom_bodyid[g])).name)}
    return dict(relaxed=(_BOWL_GEOMS[key], relax))


def held_skewer(scene: FruitScene, h) -> tuple[str, str] | None:
    """(skewer, hand) the person holds now, or None."""
    for label, (side, _, _) in h.attached.items():
        if label in scene.skewers:
            return label, side
    return None


def other(side: str) -> str:
    return "r" if side == "l" else "l"


def in_holder(scene: FruitScene, skewer: str) -> str | None:
    """The holder (HOLDERS) a skewer stands in: its tip inside the cup's footprint, below the rim; else None (also for
    a skewer the scene does not have, e.g. skewer_person_4 outside the 4 x 4 scene)."""
    if skewer not in scene.skewers:
        return None
    centre, axis, tip_end, _ = scene.stick(skewer)
    tip = centre + axis * tip_end
    for holder in HOLDERS.values():
        if scene.body(holder) < 0:
            continue
        lo, hi = scene.box(holder)
        if lo[0] < tip[0] < hi[0] and lo[1] < tip[1] < hi[1] and tip[2] < hi[2]:
            return holder
    return None


def stick_coord(scene: FruitScene, skewer: str, point) -> tuple[float, float]:
    """(axial coordinate toward the tip, lateral distance) of a world point relative to the stick's centre line."""
    centre, axis, _, _ = scene.stick(skewer)
    rel = np.asarray(point, float) - centre
    s = float(rel @ axis)
    return s, float(np.linalg.norm(rel - s * axis))


def stick_of(scene: "FruitScene", k: str) -> str:
    """The stick a task id's number names: skewer_person_<k>, or on v4 (shared holder) skewer_<k>."""
    k = str(k)
    if not k.isdigit():
        return k
    if f"skewer_person_{k}" not in scene.skewers and f"skewer_{k}" in scene.skewers:
        return f"skewer_{k}"
    return f"skewer_person_{k}"


def handle_grab_local(scene: FruitScene, skewer: str):
    """The person's pinch on the paddle in the skewer's body frame: toward its inner end (PERSON_HANDLE_AT of its half
    length from the middle), the pads at its top edges. The outer half stays free for the robot's jaw."""
    c, axis, half, _, _ = scene.handle(skewer)
    p = c + axis * (PERSON_HANDLE_AT * half)
    p[2] = c[2] + float(scene.model.geom_size[scene.rule.skewers[scene.k_of(skewer)].handle, 2]) + HANDLE_PAD_ABOVE_M
    b = scene.body(skewer)
    return scene.data.xmat[b].reshape(3, 3).T @ (p - scene.data.xpos[b])
