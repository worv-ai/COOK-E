"""Whole-hand grip shapes for the human partner's Shadow hands, beyond human_retarget.PinchHand's fingertip pinch.

Each shape is a family of finger poses over a closure in [0, 1] (0: the open hand of that grip, 1: the fingers shut
round the object) plus where the held object sits in the wrist (``<side>_hand_pitch``) frame:

- ``power``: a handle (a cylinder across the knuckles) in the fist, the fingers wrapped round it and the thumb over
  them, as a knife or pan handle is held. Reference point: the handle axis.
- ``cup``: a round item resting on the palm, the fingers and thumb curled up round it, as a person carries or offers
  a fruit palm up. Reference point: the item centre, ``width / 2`` off the palm. Closure 0 is a flat, slightly
  hollowed hand to set an item on or take it off.
- ``claw``: fingertips curled under, knuckles forward, thumb tucked behind the fingers. Reference point: the
  index/middle/ring fingertips.
- ``drape``: the palm resting on a vegetable, the fingers curled over its far side, the thumb in along the index
  finger, as a cook holds it down well clear of the knife. Reference point: the centre of what lies under the palm.

Finger joints come from a least-squares fit of the phalanges to the object's surface (contact without penetration,
the thumb opposing), done once per shape and size with MuJoCo kinematics of the GR1 + Shadow model. Geometry per
closure: (centre, opposition, reach) in the wrist frame like PinchHand.at(): ``opposition`` is the axis the planner
aligns (``power``: along the handle from index to little finger; ``cup`` and ``claw``: out of the palm), ``reach``
the wrist -> reference point direction.
"""

import mujoco
import numpy as np
from scipy.optimize import least_squares

FINGERS = ("ff", "mf", "rf", "lf")
FLEX = ("J3", "J2", "J1")
THUMB = ("THJ5", "THJ4", "THJ3", "THJ2", "THJ1")
PHALANX_RADIUS = 0.009
TIP = 0.024
PALM_SKIN = 0.012
PALM_CENTRE = np.array([-PALM_SKIN, 0.0, -0.075])
OPEN = {f"{f.upper()}{j}": v for f in FINGERS for j, v in (("J3", 0.12), ("J2", 0.18), ("J1", 0.12))}
OPEN.update({"LFJ5": 0.05, "THJ5": 0.0, "THJ4": 0.05, "THJ3": 0.0, "THJ2": 0.0, "THJ1": 0.05})
POWER_OBLIQUE_DEG = 40.0
SAMPLES = 6


class HandShapes:
    """Fitted grip shapes for one hand; ``joints(kind, closure, width)`` and ``at(kind, closure, width)``."""

    def __init__(self, model: mujoco.MjModel, side: str):
        self.m, self.side = model, side
        self.prefix = "lh_" if side == "l" else "rh_"
        self.d = mujoco.MjData(model)
        self.names = [f"{f.upper()}{j}" for f in FINGERS for j in ("J4", *FLEX)] + ["LFJ5", *THUMB]
        self.qadr = np.array([model.jnt_qposadr[model.joint(self.prefix + j).id] for j in self.names])
        ids = [model.joint(self.prefix + j).id for j in self.names]
        self.lo, self.hi = model.jnt_range[ids, 0].copy(), model.jnt_range[ids, 1].copy()
        self.wrist = model.body(("l" if side == "l" else "r") + "_hand_pitch").id
        self.mirror = 1.0 if side == "l" else -1.0
        self.open = np.array([OPEN.get(j, 0.0) for j in self.names])
        self._cache = {}

    def _pose(self, q: np.ndarray) -> None:
        self.d.qpos[:] = 0.0
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)

    def _local(self, body: str, offset=(0.0, 0.0, 0.0)) -> np.ndarray:
        R, p = self.d.xmat[self.wrist].reshape(3, 3), self.d.xpos[self.wrist]
        b = self.m.body(self.prefix + body).id
        world = self.d.xpos[b] + self.d.xmat[b].reshape(3, 3) @ np.asarray(offset, float)
        return R.T @ (world - p)

    def _segments(self, finger: str) -> list[np.ndarray]:
        """Points along a finger's phalanges (wrist frame): proximal, middle, distal, then the pad."""
        if finger == "th":
            bodies = ["thproximal", "thmiddle", "thdistal"]
        else:
            bodies = [f"{finger}proximal", f"{finger}middle", f"{finger}distal"]
        joints = [self._local(b) for b in bodies] + [self._local(bodies[-1], (0.0, 0.0, TIP))]
        points = []
        for a, b in zip(joints[:-1], joints[1:]):
            points += [a + (b - a) * t for t in (0.35, 0.7, 1.0)]
        return points

    def tips(self, q: np.ndarray, fingers=("ff", "mf", "rf")) -> np.ndarray:
        self._pose(q)
        return np.array([self._local(f"{f}distal", (0.0, 0.0, TIP)) for f in fingers])

    def _fit(self, x0: np.ndarray, residual) -> np.ndarray:
        fit = least_squares(residual, np.clip(x0, self.lo, self.hi), bounds=(self.lo, self.hi), max_nfev=200)
        return fit.x

    def _wrap(self, distance, radius: float, weight_tip: float = 1.0, thumb_target=None) -> np.ndarray:
        """Fingers (and thumb) curled onto a surface given by ``distance(point) -> signed distance`` (outside > 0)."""
        gap = PHALANX_RADIUS

        def residual(q):
            self._pose(q)
            rows = []
            for f in (*FINGERS, "th"):
                pts = self._segments(f)
                dist = np.array([distance(p) for p in pts]) - gap
                rows.append(np.where(dist < 0, 6.0 * dist, 0.0))
                rows.append([weight_tip * dist[-1], 0.5 * dist[-4], 0.3 * dist[-7]])
            if thumb_target is not None:
                rows.append(2.0 * (self._local("thdistal", (0.0, 0.0, TIP)) - thumb_target))
            rows.append(0.02 * (q - self.open))
            return np.concatenate([np.ravel(r) for r in rows])

        return self._fit(self.open + 0.4, residual)

    def _shape(self, kind: str, width: float) -> np.ndarray:
        """Fully closed finger joints of a shape for an object ``width`` wide (cached per mm)."""
        key = (kind, round(float(width), 3))
        if key in self._cache:
            return self._cache[key]
        r = max(width / 2, 0.006)
        y_thumb = -self.mirror
        if kind == "power":
            centre, along = self.handle_centre(width), self.axes("power")[0]

            def distance(p):
                v = p - centre
                return float(np.linalg.norm(v - (v @ along) * along) - r)

            target = centre + np.array([-(r + PHALANX_RADIUS), y_thumb * 0.012, 0.004])
            q = self._wrap(distance, r, thumb_target=target)
        elif kind == "cup":
            centre = self.cup_centre(width)

            def distance(p):
                return float(np.linalg.norm(p - centre) - r)

            target = centre + np.array([0.0, y_thumb * (r + PHALANX_RADIUS), 0.01])
            q = self._wrap(distance, r, thumb_target=target)
        elif kind == "drape":
            q = self.open.copy()
            for f in FINGERS:
                for j, v in (("J3", 0.25), ("J2", 0.6), ("J1", 0.4)):
                    q[self.names.index(f"{f.upper()}{j}")] = v
            q[self.names.index("LFJ5")] = 0.1
            for j, v in zip(THUMB, (0.0, 0.3, 0.0, 0.2, 0.2)):
                q[self.names.index(j)] = v
        elif kind == "claw":
            q = self.open.copy()
            for f in FINGERS:
                for j, v in (("J3", 0.55), ("J2", 1.45), ("J1", 0.95)):
                    q[self.names.index(f"{f.upper()}{j}")] = v
            q[self.names.index("LFJ5")] = 0.25
            for j, v in zip(THUMB, (0.55, 1.0, 0.0, 0.35, 0.6)):
                q[self.names.index(j)] = v
        else:
            raise ValueError(kind)
        self._cache[key] = q
        return q

    def handle_centre(self, width: float) -> np.ndarray:
        """A handle's axis in the fist: against the palm, under the proximal phalanges."""
        return np.array([-PALM_SKIN - width / 2, 0.0, -0.095])

    def cup_centre(self, width: float) -> np.ndarray:
        return PALM_CENTRE + np.array([-width / 2, 0.0, -0.005])

    def axes(self, kind: str) -> tuple[np.ndarray, np.ndarray]:
        """The wrist-frame axes a plan's ``shape_axes`` (primary, secondary) give in the world: ``power`` the handle
        (index -> little finger) and the palm normal; ``cup`` and ``claw`` the fingers' direction and the palm normal.
        """
        palm = np.array([-1.0, 0.0, 0.0])
        if kind == "power":
            t = np.radians(POWER_OBLIQUE_DEG)
            return np.array([0.0, self.mirror * np.cos(t), np.sin(t)]), palm
        return np.array([0.0, 0.0, -1.0]), palm

    def from_pinch(self, names: list[str], values: np.ndarray) -> np.ndarray:
        """A PinchHand pose (its joint names) as a vector in this order, the spread joints straight."""
        q = np.zeros(len(self.names))
        for name, value in zip(names, values):
            q[self.names.index(name)] = value
        return q

    def joints(self, kind: str, closure: float, width: float) -> np.ndarray:
        closed = self._shape(kind, width)
        return self.open + float(np.clip(closure, 0.0, 1.0)) * (closed - self.open)

    def at(self, kind: str, closure: float, width: float):
        """(centre, opposition, reach) in the wrist frame, as PinchHand.at()."""
        if kind == "power":
            centre = self.handle_centre(width)
            opposition = np.array([0.0, self.mirror, 0.0])
        elif kind == "cup":
            centre = self.cup_centre(width)
            opposition = np.array([-1.0, 0.0, 0.0])
        elif kind == "drape":
            centre = self.cup_centre(width)
            opposition = np.array([-1.0, 0.0, 0.0])
        elif kind == "claw":
            centre = self.tips(self.joints(kind, closure, width)).mean(axis=0)
            opposition = np.array([-1.0, 0.0, 0.0])
        else:
            raise ValueError(kind)
        return centre, opposition, centre / max(np.linalg.norm(centre), 1e-9)
