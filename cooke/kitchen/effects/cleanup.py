"""Kitchen Cleanup effects: sweeping crumbs with the small broom and wiping sauce stains with the dish towel.

Both are **proxies driven by the tool's actual motion** (stepped once per control tick after the physics, like the
fixtures of fixture_functions.FixtureFunctions). Nothing changes unless the tool really moves over the dirt:

- **SweepEffect.** Physics alone does not sweep here: the broom is carried kinematically (a weld rewritten every
  10 ms, its velocity zeroed) and the crumbs weigh 0.5 g, so contact pushes are erratic (a scripted test moved 1-2 of
  8 crumbs into the pan). Instead the lowered bristles **plow**: each tick the bristle line (through the tips' middle,
  across the motion) moves by the tips' horizontal displacement, and a loose crumb it reaches (from just ahead of it
  to ``PLOW_BEHIND`` under it, within the half-width the row presents across the motion) is set just ahead of it,
  kept on its surface, its velocity zeroed: crumbs gather in front of the moving brush and travel with it, as they do.
  A crumb pushed across the dustpan's open edge into its scoop is set on the scoop floor; from then on it is an
  ordinary body resting in the pan, which the bristles no longer push (emptying it is real physics: tipping the pan
  over the bin). (A box carried with the broom, in earlier runs, lost the crumbs whenever the hand strayed 2 cm off the
  stroke: 0-3 of 4-7 crumbs reached the pan.) The broom's contacts with the crumbs and with the dustpan are replaced
  by this effect (``excluded_contacts``: the runner's contact filter drops them): the kinematic broom would kick the
  crumbs about, and shove the 0.15 kg pan off its place as the bristles went over its lip (r11: the pan turned 45 deg
  and the strokes swept beside it), where a person holds the pan with the other hand.
- **WipeEffect.** The stains are fixed decals. Each stain carries a grid of sample points; a point counts as wiped
  once the towel, pressed on it (its bottom from ``PRESS_INTO`` below to ``PRESS`` above the stain's top, the point
  under its footprint), has
  rubbed over it for ``RUB_M`` metres of its own travel. The stain's wiped fraction is the share of wiped points; its
  colour fades with it and it disappears (no collision, invisible) once the fraction reaches the spec's ``coverage``.

``CleanupEffects`` holds both and offers the fixture interface (``update``, ``reset``, ``state``, ``summary``). The
state engine reads the stain fractions (``wiped_fraction``); crumb positions it measures itself.
"""

from __future__ import annotations

import itertools
import json
import math
import os

import mujoco
import numpy as np

PREFIX = "prop_"
WORKTOP_Z = -0.015
BRISTLE_TIP = np.array([0.0, -0.044, 0.072])
ROW_HALF = 0.053
ROW_THICK_HALF = 0.019
PLOW_MARGIN = 0.01
PLOW_AHEAD = 0.008
PAN_IN = 0.05
PAN_FRICTION = 0.3
BIN_RIM_TOL = 0.04
PLOW_BEHIND = 0.03
REVERSE_S = 1.0
BLOCK_MIN_SPEED = 0.03
BIG_CRUMB_R = 0.006
PAN_WALL_M = 0.003
PAN_WALLS = os.environ.get("CLEANUP_PAN_WALLS", "0") == "1"
SWEEP_OBSTACLES = os.environ.get("CLEANUP_SWEEP_OBSTACLES", "0") == "1"
OBSTACLE_EPS = 1e-4
def real_sweep(spec: dict | None = None) -> bool:
    """Is the real-contact sweep on (the environment, else the task's crumbs.real_contact)?"""
    env = os.environ.get("CLEANUP_REAL_SWEEP")
    if env is not None:
        return env == "1"
    return bool(((spec or {}).get("crumbs") or {}).get("real_contact"))


TRACE = os.environ.get("CLEANUP_SWEEP_TRACE")
TIP_ABOVE_MAX = 0.02
SCOOP = (-0.14, 0.02, -0.085, 0.082, -0.0165, 0.03)
SCOOP_FLOOR_Z = -0.013
SCOOP_OPEN_X = -0.14
BROOMS = {
    "robodojo/broom/broom_0": dict(tip=BRISTLE_TIP, row_axis=2, row_half=ROW_HALF, thick_half=ROW_THICK_HALF,
                                   down=(0.0, -1.0, 0.0), grab=None, push_yaw=45.0, block=False),
    "custom/broom/compact_brush": dict(tip=np.array([-0.055, 0.0, -0.022]), row_axis=1, row_half=0.045,
                                       thick_half=0.025, down=(0.0, 0.0, -1.0), grab=None, push_yaw=45.0, block=False),
    "custom/broom/iron_brush": dict(tip=np.array([0.0, 0.0, -0.0425]), row_axis=0, row_half=0.0725, thick_half=0.030,
                                    down=(0.0, 0.0, -1.0), grab=(0.0, 0.0, 0.0325), push_yaw=0.0, block=True),
}  # fmt: skip


def broom_geometry(asset: str) -> dict:
    """The BROOMS entry of a broom's asset (RoboDojo's broom's for one not listed)."""
    return BROOMS.get(str(asset or "")) or BROOMS["robodojo/broom/broom_0"]


def lead_of(geo: dict, row, motion) -> float:
    """How far a block brush's leading face lies ahead of its tips' middle, moving along ``motion`` (horizontal unit)
    with its bristle row along ``row`` (0 for a brush that pushes with the line through its tips)."""
    if not geo.get("block"):
        return 0.0
    cos = abs(float(np.asarray(row, float)[:2] @ np.asarray(motion, float)[:2]))
    return float(geo["row_half"]) * cos + float(geo["thick_half"]) * math.sqrt(max(0.0, 1.0 - cos * cos))


PANS = {
    "robodojo/broom_shovel/broom_shovel_0": dict(scoop=SCOOP, floor_z=SCOOP_FLOOR_Z, open_x=SCOOP_OPEN_X, grab=None,
                                                 edge=(-0.13, 0.0, -0.013)),
    "custom/dustpan/compact": dict(scoop=(-0.09, 0.017, -0.062, 0.062, -0.017, 0.03), floor_z=-0.016, open_x=-0.09,
                                   grab=(0.035, 0.0, 0.018), edge=(-0.085, 0.0, -0.016)),
}  # fmt: skip
PANS["custom/dustpan/compact_yellow"] = PANS["custom/dustpan/compact"]


def pan_geometry(asset: str) -> dict:
    """The PANS entry of a dustpan's asset (RoboDojo's dustpan's for one not listed)."""
    return PANS.get(str(asset or "")) or PANS["robodojo/broom_shovel/broom_shovel_0"]
SWEEP_SETS = ({"broom": "hand_brush", "pan": "dustpan"},)
TOWEL_HALF = (0.075, 0.0375)
TOWEL_BOTTOM = -0.0083
PRESS = 0.015
PRESS_INTO = 0.006
RUB_M = 0.05
MIN_SPEED = 0.01
GRID = 7


def _subtree(model, root: int) -> list[int]:
    out = [root]
    for b in range(root + 1, model.nbody):
        if int(model.body_parentid[b]) in out:
            out.append(b)
    return out


def _body(model, name: str) -> int:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, PREFIX + name)


def _inner(model, name: str) -> int:
    """The body whose frame the asset's geometry is authored in (``<prefix><name>`` or its single child)."""
    b = _body(model, name)
    kids = [k for k in range(model.nbody) if int(model.body_parentid[k]) == b]
    return kids[0] if len(kids) == 1 and model.body(kids[0]).name.endswith("object") else b


class SweepEffect:
    name, category = "sweep", "cleanup"

    def __init__(self, model, data, broom: str, pan: str, crumbs: list[str], broom_geo=None, pan_geo=None, bins=(),
                 walls: bool | None = None, obstacles: bool | None = None, real: bool = False):
        """``broom_geo`` / ``pan_geo``: BROOMS / PANS entries (default RoboDojo's broom and dustpan). A broom shared by
        several dustpans (one broom, a dustpan on each side: task.yaml ``sweep_sets`` naming it twice) is one effect
        with more pans (``add_pan``): two effects on one broom would each move the crumbs, and only the first one's pan
        would ever take them in. ``bins``: the bins' bodies; a crumb in one is collected and no longer pushed, as one
        in a pan (an H+R run at 645 s: a push begun over the bin's rim dragged two collected crumbs back onto
        the worktop, and the board they came from had to be swept again)."""
        self.model, self.data = model, data
        self.real = bool(real)
        self.walls = PAN_WALLS if walls is None else bool(walls)
        self.bins = [self._bin_box(model, data, b) for b in bins if _body(model, b) >= 0]
        self.broom = _inner(model, broom)
        self.broom_name = broom
        geo = broom_geo or BROOMS["robodojo/broom/broom_0"]
        self.tip_local = np.asarray(geo["tip"], float)
        self.row_axis, self.row_half, self.thick_half = int(geo["row_axis"]), geo["row_half"], geo["thick_half"]
        self.geo = geo
        broom_tree = set(_subtree(model, _body(model, broom)))
        self.broom_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] in broom_tree]
        self.pans: list[dict] = []
        self.pan_geoms: list[int] = []
        self.add_pan(pan, pan_geo)
        self.pan, self.pan_name = self.pans[0]["body"], pan
        self.scoop, self.floor_z, self.open_x = self.pans[0]["scoop"], self.pans[0]["floor_z"], self.pans[0]["open_x"]
        self.crumb_geoms: list[int] = []
        self.crumbs = []
        for c in crumbs:
            b = _body(model, c)
            j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{PREFIX}{c}_free")
            if b < 0 or j < 0:
                continue
            geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] in set(_subtree(model, b))]
            self.crumb_geoms += geoms
            half_h = max(float(model.geom_aabb[g, 5]) for g in geoms) if geoms else 0.0025
            radius = max(float(max(model.geom_aabb[g, 3], model.geom_aabb[g, 4])) for g in geoms) if geoms else 0.004
            self.crumbs.append(dict(name=c, body=b, qadr=int(model.jnt_qposadr[j]), vadr=int(model.jnt_dofadr[j]),
                                    half_h=half_h, radius=radius))  # fmt: skip
        self.stop_obstacles = SWEEP_OBSTACLES if obstacles is None else bool(obstacles)
        self.obstacles = None
        self.numeric_keys = ("moved", "into_pan")
        self.reset()

    def add_pan(self, pan: str, pan_geo=None) -> None:
        """Another dustpan this broom sweeps into (``pan_geo``: its PANS entry, default RoboDojo's dustpan)."""
        geo = pan_geo or PANS["robodojo/broom_shovel/broom_shovel_0"]
        pan_tree = set(_subtree(self.model, _body(self.model, pan)))
        self.pans.append(dict(name=pan, body=_inner(self.model, pan), scoop=tuple(geo["scoop"]),
                              floor_z=float(geo["floor_z"]), open_x=float(geo["open_x"])))  # fmt: skip
        self.pan_geoms += [g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] in pan_tree]

    def pan_body(self, pan: str | None = None) -> int:
        """The inner body of the named dustpan (the first one by default)."""
        return next((p["body"] for p in self.pans if p["name"] == pan), self.pan)

    @staticmethod
    def _bin_box(model, data, name: str) -> dict:
        """A bin's body and the box of its collision geoms in that body's frame (its mouth: the box's top)."""
        body = _inner(model, name)
        R, p = data.xmat[body].reshape(3, 3), data.xpos[body]
        corners = []
        signs = [np.array(s, float) for s in itertools.product((-1.0, 1.0), repeat=3)]
        for g in range(model.ngeom):
            if model.geom_bodyid[g] in _subtree(model, _body(model, name)) and (
                model.geom_contype[g] or model.geom_conaffinity[g]
            ):
                Rg = data.geom_xmat[g].reshape(3, 3)
                c, h = data.geom_xpos[g] + Rg @ model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
                corners += [R.T @ (c + Rg @ (h * s) - p) for s in signs]
        lo = np.min(corners, axis=0) if corners else np.zeros(3)
        hi = np.max(corners, axis=0) if corners else np.zeros(3)
        return dict(name=name, body=body, lo=lo, hi=hi)

    def in_bin(self, point) -> bool:
        """Is a world point (a crumb's centre) inside a bin: over its footprint, below its rim plus BIN_RIM_TOL (one
        lying on what fills it, cleanup.state's ``rim_tol``)?"""
        d = self.data
        for b in self.bins:
            q = (np.asarray(point, float) - d.xpos[b["body"]]) @ d.xmat[b["body"]].reshape(3, 3)
            lo, hi = b["lo"], b["hi"]
            if lo[0] <= q[0] <= hi[0] and lo[1] <= q[1] <= hi[1] and lo[2] - 0.01 <= q[2] <= hi[2] + BIN_RIM_TOL:
                return True
        return False

    def reset(self) -> None:
        self._tip = None
        self._pushed: dict[str, tuple[float, np.ndarray]] = {}
        self.moved = 0
        self.into_pan: list[str] = []
        self.wall_stops: list[dict] = []
        self.obstacle_hits: list[dict] = []
        self.carried_m = 0.0
        self.low_moving_s = 0.0
        self.lowest_tip = math.inf

    def _tip_world(self) -> np.ndarray:
        d = self.data
        return d.xpos[self.broom] + d.xmat[self.broom].reshape(3, 3) @ self.tip_local

    def in_pan(self, point, pan: str | None = None) -> bool:
        """Is a world point (a crumb's centre) inside a dustpan's scoop (``pan``: that one only, else any of them)?"""
        d = self.data
        for p in self.pans:
            if pan is not None and p["name"] != pan:
                continue
            q = (np.asarray(point, float) - d.xpos[p["body"]]) @ d.xmat[p["body"]].reshape(3, 3)
            x0, x1, y0, y1, z0, z1 = p["scoop"]
            if x0 <= q[0] <= x1 and y0 <= q[1] <= y1 and z0 <= q[2] <= z1:
                return True
        return False

    def update(self, dt: float) -> None:
        d = self.data
        if self.real:
            for c in self.crumbs:
                if c["name"] in self.into_pan:
                    continue
                q = d.qpos[c["qadr"] : c["qadr"] + 3]
                if self.in_pan(q) and float(np.linalg.norm(d.qvel[c["vadr"] : c["vadr"] + 3])) < 0.05:
                    self.into_pan.append(c["name"])
            return
        if TRACE:
            self._trace()
        tip = self._tip_world()
        last, self._tip = self._tip, tip
        if last is None or dt <= 0:
            return
        delta = tip - last
        rise = abs(float(delta[2]))
        delta[2] = 0.0
        dist = float(np.linalg.norm(delta))
        if dist / dt < MIN_SPEED:
            return
        if self.geo.get("block") and (rise > dist or dist / dt < BLOCK_MIN_SPEED):
            return
        self.lowest_tip = min(self.lowest_tip, float(tip[2]) - WORKTOP_Z)
        if tip[2] - WORKTOP_Z <= TIP_ABOVE_MAX:
            self.low_moving_s += dt
        ahead = delta[:2] / dist
        across = np.array([-ahead[1], ahead[0]])
        row = d.xmat[self.broom].reshape(3, 3)[:2, self.row_axis]
        row = row / max(float(np.linalg.norm(row)), 1e-9)
        cos = abs(float(row @ ahead))
        half = self.row_half * math.sqrt(max(0.0, 1.0 - cos * cos)) + self.thick_half * cos + PLOW_MARGIN
        lead = lead_of(self.geo, row, ahead)
        block = bool(self.geo.get("block"))
        behind = 0.0 if block else PLOW_BEHIND
        now = float(d.time)
        moved_any = False
        for c in self.crumbs:
            q = d.qpos[c["qadr"] : c["qadr"] + 3]
            if tip[2] - (q[2] - c["half_h"]) > TIP_ABOVE_MAX or self.in_pan(q) or self.in_bin(q):
                continue
            r = q[:2] - tip[:2]
            along, side = float(r @ ahead), float(r @ across)
            if abs(side) > half or not -behind <= along <= lead + PLOW_AHEAD:
                continue
            last = self._pushed.get(c["name"]) if block else None
            if last is not None and now - last[0] < REVERSE_S and float(last[1] @ ahead) < 0.0 and along < 0.0:
                continue
            new = q.copy()
            new[:2] = q[:2] + ahead * (lead + PLOW_AHEAD - along)
            if c["radius"] >= BIG_CRUMB_R:
                new = self._queued_ahead(c, new, ahead)
            new = self._obstacle_stop(c, q, new, now)
            for p in self.pans:
                Rp, pp = d.xmat[p["body"]].reshape(3, 3), d.xpos[p["body"]]
                before_pan, after_pan = (q - pp) @ Rp, (new - pp) @ Rp
                sx0, sx1, sy0, sy1, sz0, sz1 = p["scoop"]
                entering = (before_pan[0] < p["open_x"] <= after_pan[0] and sy0 <= after_pan[1] <= sy1
                            and sz0 - 0.03 <= after_pan[2] <= sz1)  # fmt: skip
                if not entering:
                    hit = self._wall_hit(before_pan, after_pan, p, c["radius"])
                    if hit is not None:
                        if not self.wall_stops or self.wall_stops[-1]["crumb"] != c["name"]:
                            self.wall_stops.append(dict(t=round(now, 2), crumb=c["name"], pan=p["name"],
                                                        stopped=self.walls))  # fmt: skip
                        if self.walls:
                            new = pp + Rp @ hit
                            break
                    continue
                inside = np.array([min(max(after_pan[0], sx0 + PAN_IN), max(sx0 + PAN_IN, sx1 - 0.05)),
                                   min(max(after_pan[1], sy0 + 0.012), sy1 - 0.012),
                                   p["floor_z"] + c["half_h"] + 0.002])  # fmt: skip
                if c["radius"] >= BIG_CRUMB_R:
                    inside = self._free_floor_spot(p, c, inside)
                new = pp + Rp @ inside
                self.into_pan.append(c["name"])
                break
            d.qpos[c["qadr"] : c["qadr"] + 3] = new
            d.qvel[c["vadr"] : c["vadr"] + 6] = 0.0
            self._pushed[c["name"]] = (now, ahead.copy())
            self.moved += 1
            moved_any = True
        if moved_any:
            self.carried_m += dist
            mujoco.mj_kinematics(self.model, d)

    def _trace(self) -> None:
        d = self.data
        rows = []
        for c in self.crumbs:
            q = d.qpos[c["qadr"] : c["qadr"] + 3]
            for p in self.pans:
                loc = (q - d.xpos[p["body"]]) @ d.xmat[p["body"]].reshape(3, 3)
                if abs(loc[0]) < 0.2 and abs(loc[1]) < 0.15:
                    rows.append(dict(t=round(float(d.time), 3), c=c["name"], pan=p["name"],
                                     loc=[round(float(v), 4) for v in loc], v=round(float(np.linalg.norm(d.qvel[c["vadr"]:c["vadr"] + 3])), 3),
                                     moved=self.moved))  # fmt: skip
        if rows:
            with open(TRACE, "a") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")

    def _build_obstacles(self) -> list[dict]:
        """Every free body of the scene but the crumbs, this broom and its pans: its inner body and the box of its
        collision geoms in that body's frame."""
        m, d = self.model, self.data
        mujoco.mj_kinematics(m, d)
        skip = {c["body"] for c in self.crumbs} | {_body(m, self.broom_name)} | {_body(m, p["name"]) for p in self.pans}
        out = []
        for j in range(m.njnt):
            if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
                continue
            root = int(m.jnt_bodyid[j])
            name = m.body(root).name
            if root in skip or not name.startswith(PREFIX):
                continue
            body = _inner(m, name[len(PREFIX):])
            tree = set(_subtree(m, root))
            R, p = d.xmat[body].reshape(3, 3), d.xpos[body]
            corners = []
            signs = [np.array(s, float) for s in itertools.product((-1.0, 1.0), repeat=3)]
            for g in range(m.ngeom):
                if m.geom_bodyid[g] in tree and (m.geom_contype[g] or m.geom_conaffinity[g]):
                    Rg = d.geom_xmat[g].reshape(3, 3)
                    c, h = d.geom_xpos[g] + Rg @ m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
                    corners += [R.T @ (c + Rg @ (h * s) - p) for s in signs]
            if corners:
                out.append(dict(name=name[len(PREFIX):], body=body, lo=np.min(corners, axis=0),
                                hi=np.max(corners, axis=0)))  # fmt: skip
        return out

    @staticmethod
    def _box_entry(a, b, lo, hi):
        """Where the segment ``a`` -> ``b`` (a box's frame) first enters the box ``lo``..``hi`` across one of its four
        upright faces from outside: (fraction along it, axis 0/1), or None (no entry, or ``a`` already inside it)."""
        if all(lo[k] <= a[k] <= hi[k] for k in range(3)):
            return None
        if not lo[2] <= b[2] <= hi[2]:
            return None
        t0, t1, axis = 0.0, 1.0, None
        dvec = b - a
        for k in (0, 1):
            if abs(dvec[k]) < 1e-12:
                if not lo[k] <= a[k] <= hi[k]:
                    return None
                continue
            ta, tb = (lo[k] - a[k]) / dvec[k], (hi[k] - a[k]) / dvec[k]
            tn, tf = min(ta, tb), max(ta, tb)
            if tn > t0:
                t0, axis = tn, k
            t1 = min(t1, tf)
            if t0 > t1:
                return None
        if axis is None:
            return None
        return t0, axis

    def _obstacle_stop(self, c: dict, q, new, now: float):
        """``new`` for a crumb pushed from ``q``: unchanged, or (stop_obstacles) set on the face of the item it would
        enter, its motion along that face kept (each crossing recorded in ``obstacle_hits``)."""
        if self.obstacles is None:
            self.obstacles = self._build_obstacles()
        d = self.data
        grow = np.array([c["radius"], c["radius"], c["half_h"]])
        a_w, b_w = np.array(q, float), np.array(new, float)
        for _ in range(3):
            hit = None
            for ob in self.obstacles:
                R, p = d.xmat[ob["body"]].reshape(3, 3), d.xpos[ob["body"]]
                a, b = (a_w - p) @ R, (b_w - p) @ R
                lo, hi = ob["lo"] - grow, ob["hi"] + grow
                e = self._box_entry(a, b, lo, hi)
                if e is not None and (hit is None or e[0] < hit[0]):
                    hit = (e[0], e[1], ob, a, b, lo, hi, R, p)
            if hit is None:
                return b_w
            t, k, ob, a, b, lo, hi, R, p = hit
            if not self.obstacle_hits or self.obstacle_hits[-1]["crumb"] != c["name"] or (
                    self.obstacle_hits[-1]["item"] != ob["name"]):  # fmt: skip
                self.obstacle_hits.append(dict(t=round(now, 2), crumb=c["name"], item=ob["name"],
                                               at=[round(float(v), 3) for v in a_w], stopped=self.stop_obstacles))  # fmt: skip
            if not self.stop_obstacles:
                return b_w
            face = (lo[k] - OBSTACLE_EPS) if b[k] > a[k] else (hi[k] + OBSTACLE_EPS)
            entry, out = a + t * (b - a), np.array(b, float)
            entry[k] = out[k] = face
            a_w, b_w = p + R @ entry, p + R @ out
        return b_w

    @staticmethod
    def _wall_hit(before, after, p: dict, radius: float):
        """None, or where (the pan's frame) a crumb moved from ``before`` to ``after`` stops against a side or the back
        wall of the pan: its centre crossing a wall's outer face (grown by ``radius``) behind the open edge, at the
        scoop's heights; it is then set on that face, its motion along the wall kept."""
        sx0, sx1, sy0, sy1, sz0, sz1 = p["scoop"]
        grow = PAN_WALL_M + radius
        if not (sz0 - 0.03 <= after[2] <= sz1):
            return None
        out = np.array(after, float)
        eps = 1e-4
        for edge, sign in ((sy1 + grow, 1.0), (sy0 - grow, -1.0)):
            if sign * before[1] >= sign * edge - eps and sign * edge > sign * after[1] and p["open_x"] < after[0] <= sx1 + grow:
                out[1] = edge
                return out
        back = sx1 + grow
        if before[0] >= back - eps and back > after[0] and sy0 - grow <= after[1] <= sy1 + grow:
            out[0] = back
            return out
        return None

    def _queued_ahead(self, crumb: dict, new: np.ndarray, ahead: np.ndarray) -> np.ndarray:
        """``new`` moved on along ``ahead`` until it lies clear of every other crumb at its height."""
        d = self.data
        gap = 2.0 * crumb["radius"] + 0.001
        others = [d.qpos[o["qadr"] : o["qadr"] + 3] for o in self.crumbs if o is not crumb]
        for _ in range(8):
            hit = [o for o in others if float(np.hypot(*(o[:2] - new[:2]))) < gap and abs(o[2] - new[2]) < gap]
            if not hit:
                break
            new = new.copy()
            new[:2] += ahead * gap
        return new

    def _free_floor_spot(self, p: dict, crumb: dict, want: np.ndarray) -> np.ndarray:
        """A spot on the pan's scoop floor (its frame) nearest ``want`` clear of the crumbs already in it: a big crumb
        (v11's 1.7 cm stones) set where another lies was popped out over the pan's side wall."""
        d = self.data
        Rp, pp = d.xmat[p["body"]].reshape(3, 3), d.xpos[p["body"]]
        sx0, sx1, sy0, sy1, _, _ = p["scoop"]
        r = crumb["radius"]
        others = [(d.qpos[o["qadr"] : o["qadr"] + 3] - pp) @ Rp for o in self.crumbs
                  if o is not crumb and self.in_pan(d.qpos[o["qadr"] : o["qadr"] + 3], p["name"])]  # fmt: skip
        xs = np.arange(sx0 + r + 0.012, sx1 - r - 0.004 + 1e-9, r)
        ys = np.arange(sy0 + r + 0.004, sy1 - r - 0.004 + 1e-9, r)
        best = None
        for x in xs:
            for y in ys:
                if all(float(np.hypot(x - o[0], y - o[1])) >= 2.0 * r + 0.002 for o in others):
                    dist = float(np.hypot(x - want[0], y - want[1]))
                    if best is None or dist < best[0]:
                        best = (dist, x, y)
        if best is None:
            return np.r_[want[:2], want[2] + 2.0 * crumb["half_h"]]
        return np.array([best[1], best[2], want[2]])

    def state(self) -> dict:
        return dict(moved=self.moved, into_pan=list(self.into_pan), wall_stops=list(self.wall_stops),
                    obstacle_hits=list(self.obstacle_hits),
                    carried_m=round(self.carried_m, 3),
                    low_moving_s=round(self.low_moving_s, 2),
                    lowest_tip_mm=None if not math.isfinite(self.lowest_tip) else round(1000 * self.lowest_tip, 1))  # fmt: skip

    def numeric(self) -> list[float]:
        return [float(self.moved), float(len(self.into_pan))]

    def summary(self) -> str:
        return f"sweep: {len(self.into_pan)} crumbs into the pan"


class WipeEffect:
    name, category = "wipe", "cleanup"

    def __init__(self, model, data, towel, stains: list[str], coverage: float = 0.9):
        """``towel``: a towel's name or several (each actor's: any of them wipes the same stains)."""
        self.model, self.data = model, data
        names = [towel] if isinstance(towel, str) else list(towel)
        self.towels = [_inner(model, t) for t in names if _body(model, t) >= 0]
        self.towel = self.towels[0]
        self.coverage = float(coverage)
        self.stains = []
        for s in stains:
            b = _body(model, s)
            if b < 0:
                continue
            tree = set(_subtree(model, b))
            geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] in tree]
            visual = [g for g in geoms if not (model.geom_contype[g] or model.geom_conaffinity[g])]
            colliding = [g for g in geoms if model.geom_contype[g] or model.geom_conaffinity[g]]
            self.stains.append(dict(name=s, body=b, geoms=geoms, visual=visual, colliding=colliding,
                                    rgba=model.geom_rgba[visual].copy(),
                                    mat=[int(model.geom_matid[g]) for g in visual],
                                    mat_rgba={int(model.geom_matid[g]): model.mat_rgba[model.geom_matid[g]].copy()
                                              for g in visual if model.geom_matid[g] >= 0}))  # fmt: skip
        self.numeric_keys = tuple(f"{s['name']}_wiped" for s in self.stains)
        self.reset()

    def _points(self, s) -> np.ndarray:
        """World sample points over the stain's footprint (inside its bounding ellipse), at its top."""
        from cooke.kitchen.props import geom_points

        p = geom_points(self.model, self.data, s["geoms"])
        lo, hi = p.min(axis=0), p.max(axis=0)
        c, r = (lo + hi) / 2, (hi - lo) / 2
        pts = []
        for u in np.linspace(-1, 1, GRID):
            for v in np.linspace(-1, 1, GRID):
                if u * u + v * v <= 1.0:
                    pts.append([c[0] + 0.9 * u * r[0], c[1] + 0.9 * v * r[1], hi[2]])
        return np.array(pts)

    def reset(self) -> None:
        self._last = {}
        for s in self.stains:
            s["points"] = self._points(s)
            s["rub"] = np.zeros(len(s["points"]))
            s["fraction"] = 0.0
            s["clean"] = False
            s["over_s"] = 0.0
            s["pressed_s"] = 0.0
            s["closest"] = math.inf
            self._apply(s)

    def _apply(self, s) -> None:
        """Fade the stain with its wiped fraction; once clean it is invisible and collides with nothing."""
        alpha = 0.0 if s["clean"] else max(0.15, 1.0 - s["fraction"])
        m = self.model
        for k, g in enumerate(s["visual"]):
            m.geom_rgba[g] = s["rgba"][k]
            m.geom_rgba[g][3] = s["rgba"][k][3] * alpha
        for mat, rgba in s["mat_rgba"].items():
            m.mat_rgba[mat] = rgba
            m.mat_rgba[mat][3] = rgba[3] * alpha
        for g in s["colliding"]:
            if s["clean"]:
                m.geom_contype[g] = 0
                m.geom_conaffinity[g] = 0

    def update(self, dt: float) -> None:
        for towel in self.towels:
            self._update_one(towel, dt)

    def _update_one(self, towel: int, dt: float) -> None:
        d = self.data
        R = d.xmat[towel].reshape(3, 3)
        p = d.xpos[towel]
        last, self._last[towel] = self._last.get(towel), p.copy()
        if last is None or dt <= 0:
            return
        step = p - last
        step[2] = 0.0
        travel = float(np.linalg.norm(step))
        if travel / dt < MIN_SPEED:
            return
        for s in self.stains:
            if s["clean"]:
                continue
            local = (s["points"] - p) @ R
            under = (np.abs(local[:, 0]) <= TOWEL_HALF[0]) & (np.abs(local[:, 1]) <= TOWEL_HALF[1])
            gap = TOWEL_BOTTOM + np.abs(local[:, 2])
            if under.any():
                s["over_s"] += dt
                s["closest"] = min(s["closest"], float(np.min(np.abs(gap[under]))))
            pressed = under & (gap >= -PRESS_INTO) & (gap <= PRESS)
            if pressed.any() and getattr(self, "real", False) and not self._touching(towel, s):
                pressed = np.zeros_like(pressed)
            if not pressed.any():
                continue
            s["pressed_s"] += dt
            s["rub"][pressed] += travel
            fraction = float(np.mean(s["rub"] >= RUB_M))
            if fraction != s["fraction"]:
                s["fraction"] = fraction
                s["clean"] = fraction >= self.coverage
                self._apply(s)

    def _touching(self, towel: int, stain: dict) -> bool:
        """Does the towel (its body tree) touch the stain's geoms or the worktop now (a contact with a normal force)?"""
        m, d = self.model, self.data
        root = int(m.body_rootid[towel])
        f6 = np.zeros(6)
        for k in range(d.ncon):
            c = d.contact[k]
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            r1, r2 = int(m.body_rootid[b1]), int(m.body_rootid[b2])
            if (r1 == root) == (r2 == root):
                continue
            other_geom = c.geom2 if r1 == root else c.geom1
            other = r2 if r1 == root else r1
            if other_geom in stain["geoms"] or (m.body(other).name or "").startswith("hri_kitchen"):
                mujoco.mj_contactForce(m, d, k, f6)
                if f6[0] > 1e-4:
                    return True
        return False

    def wiped_fraction(self, stain: str) -> float:
        for s in self.stains:
            if s["name"] == stain:
                return 1.0 if s["clean"] else float(s["fraction"])
        return 0.0

    def pressed_s(self, stain: str) -> float:
        """How long the moving towel has been pressed on the stain so far (the wiping hand's feel of contact)."""
        return next((float(s["pressed_s"]) for s in self.stains if s["name"] == stain), 0.0)

    def state(self) -> dict:
        return {s["name"]: dict(fraction=round(s["fraction"], 3), clean=s["clean"], over_s=round(s["over_s"], 2),
                                pressed_s=round(s["pressed_s"], 2),
                                closest_mm=None if not math.isfinite(s["closest"]) else round(1000 * s["closest"], 1))
                for s in self.stains}  # fmt: skip

    def numeric(self) -> list[float]:
        return [float(s["fraction"]) for s in self.stains]

    def summary(self) -> str:
        return "wipe: " + ", ".join(f"{s['name']} {s['fraction']:.0%}" for s in self.stains)


class Aligner:
    """Fixed things turned about the vertical through their middle, kinematically, as a person's hands push them square
    (task.yaml ``align``; a proxy: the cutting board is a fixed body, which nothing pushes): ``set_yaw`` puts a thing
    and those lying on it (its ``with``) at a heading. The things' initial poses are kept, so any heading is reached
    from them. ``pivot_near: <object>``: turned about its footprint's corner nearest that object instead, so that its
    edge there stays put (turned about its middle, the board's near edge came 1.4 cm toward the broom lying beside it,
    which then lay on the board's corner)."""

    def __init__(self, model, data, spec: dict):
        self.model, self.data = model, data
        self.things = {}
        for name, cfg in (spec.get("align") or {}).items():
            b = _body(model, name)
            if b < 0:
                continue
            bodies = [b] + [x for x in (_body(model, w) for w in cfg.get("with", ())) if x >= 0]
            R0 = data.xmat[b].reshape(3, 3)
            corners = []
            signs = [np.array(s, float) for s in itertools.product((-1.0, 1.0), repeat=3)]
            for g in range(model.ngeom):
                if model.geom_bodyid[g] in _subtree(model, b) and (model.geom_contype[g] or model.geom_conaffinity[g]):
                    Rg = data.geom_xmat[g].reshape(3, 3)
                    c, h = data.geom_xpos[g] + Rg @ model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
                    corners += [R0.T @ (c + Rg @ (h * s) - data.xpos[b]) for s in signs]
            if corners:
                lo, hi = np.min(corners, axis=0), np.max(corners, axis=0)
                centre = data.xpos[b] + R0 @ ((lo + hi) / 2)
                foot = [data.xpos[b] + R0 @ np.array([x, y, (lo[2] + hi[2]) / 2])
                        for x in (lo[0], hi[0]) for y in (lo[1], hi[1])]  # fmt: skip
            else:
                centre, foot = data.xpos[b].copy(), []
            pivot = centre.copy()
            near = _body(model, cfg["pivot_near"]) if cfg.get("pivot_near") else -1
            if near >= 0 and foot:
                pivot = min(foot, key=lambda p: float(np.linalg.norm((p - data.xpos[near])[:2])))
            geoms = [g for g in range(model.ngeom) if any(model.geom_bodyid[g] in _subtree(model, x) for x in bodies)]
            self.things[name] = dict(bodies=bodies, centre=centre.copy(), pivot=np.asarray(pivot, float).copy(),
                                     yaw0=math.atan2(R0[1, 0], R0[0, 0]), yaw=math.atan2(R0[1, 0], R0[0, 0]),
                                     geoms=geoms, gpos0={g: model.geom_pos[g].copy() for g in geoms},
                                     gquat0={g: model.geom_quat[g].copy() for g in geoms},
                                     bpos={g: data.xpos[model.geom_bodyid[g]].copy() for g in geoms},
                                     bmat={g: data.xmat[model.geom_bodyid[g]].reshape(3, 3).copy() for g in geoms},
                                     bquat={g: data.xquat[model.geom_bodyid[g]].copy() for g in geoms},
                                     pos0=data.xpos[b].copy(), mat0=R0.copy())  # fmt: skip

    def yaw(self, name: str) -> float:
        return float(self.things[name]["yaw"])

    def frame(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """(position, 3x3 rotation) of ``name``'s first body as turned (its body stays at the start pose)."""
        t = self.things[name]
        d = t["yaw"] - t["yaw0"]
        c, s_ = math.cos(d), math.sin(d)
        Rz = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
        p = np.r_[t["pivot"][:2], 0.0]
        return p + Rz @ (t["pos0"] - p), Rz @ t["mat0"]

    def set_yaw(self, name: str, yaw: float) -> None:
        """``name`` (and what lies on it) turned to heading ``yaw`` (rad) about its pivot's vertical: each geom's
        pose in its (unmoved) body's frame rewritten to the turned world pose."""
        t = self.things[name]
        d = yaw - t["yaw0"]
        c, s_ = math.cos(d), math.sin(d)
        Rz = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
        qz = np.array([math.cos(d / 2), 0.0, 0.0, math.sin(d / 2)])
        p = np.r_[t["pivot"][:2], 0.0]
        for g in t["geoms"]:
            pb, Rb, qb = t["bpos"][g], t["bmat"][g], t["bquat"][g]
            world0 = pb + Rb @ t["gpos0"][g]
            self.model.geom_pos[g] = Rb.T @ (p + Rz @ (world0 - p) - pb)
            qb_inv, tmp, q = np.zeros(4), np.zeros(4), np.zeros(4)
            mujoco.mju_negQuat(qb_inv, qb)
            mujoco.mju_mulQuat(tmp, qz, qb)
            mujoco.mju_mulQuat(q, qb_inv, tmp)
            out = np.zeros(4)
            mujoco.mju_mulQuat(out, q, t["gquat0"][g])
            self.model.geom_quat[g] = out
            self.model.geom_sameframe[g] = 0
        t["yaw"] = float(yaw)
        mujoco.mj_kinematics(self.model, self.data)


REAL_CRUMB_FRICTION = 0.4
REAL_CRUMB_HALF = (0.0065, 0.0065, 0.006)


def real_crumb_hulls(model, crumbs: list[str]) -> list[str]:
    """(real sweep) each crumb's collision box reshaped to the stone it stands for, a 1.7 cm rounded tetrahedron lying
    on a face (about 1.4 cm tall, its weight low): 1.3 x 1.3 x 1.2 cm, its bottom where the old box's was, instead of
    the upright 0.94 x 1.02 x 1.54 cm box built for the plough. Pushed by the brush the tall box toppled at once and the
    brush slid over it; the stone's own convex mesh worked in the robot check but fell through the worktop
    in the person's scene (its contact policy). Its mass stays (4.5 g; a real plastic gonggi stone weighs 4-6 g);
    its friction is REAL_CRUMB_FRICTION. Returns what it changed."""
    done = []
    for c in crumbs:
        b = _body(model, c)
        if b < 0:
            continue
        tree = set(_subtree(model, b))
        boxes = [g for g in range(model.ngeom) if model.geom_bodyid[g] in tree
                 and (model.geom_contype[g] or model.geom_conaffinity[g])
                 and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]  # fmt: skip
        if not boxes:
            continue
        g = boxes[0]
        bottom = float(model.geom_pos[g, 2] - model.geom_size[g, 2])
        model.geom_size[g] = REAL_CRUMB_HALF
        model.geom_pos[g, 2] = bottom + REAL_CRUMB_HALF[2]
        model.geom_aabb[g, :3] = 0.0
        model.geom_aabb[g, 3:] = REAL_CRUMB_HALF
        model.geom_rbound[g] = float(np.linalg.norm(REAL_CRUMB_HALF))
        model.geom_friction[g, 0] = REAL_CRUMB_FRICTION
        done.append(c)
    return done


REAL_PAN_LIP = 0.001


def real_pan_lip(model, pan_geoms: list[int]) -> int:
    """(real sweep) each dustpan's floor plate made REAL_PAN_LIP thick, its underside kept on the worktop: a real
    plastic dustpan's open edge is a thin lip lying flat, which a pushed stone rides over; the 2 mm slab built for the
    plough stopped a pushed stone at its edge (or shoved the pan), rr-t8 far_right. Returns how many floors changed."""
    n = 0
    for g in pan_geoms:
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
            continue
        sx, sy, sz = model.geom_size[g]
        if sz > 0.0015 or sx < 0.03 or sy < 0.03:
            continue
        bottom = float(model.geom_pos[g, 2] - sz)
        model.geom_size[g, 2] = REAL_PAN_LIP / 2
        model.geom_pos[g, 2] = bottom + REAL_PAN_LIP / 2
        model.geom_aabb[g, 5] = REAL_PAN_LIP / 2
        model.geom_rbound[g] = float(np.linalg.norm(model.geom_size[g]))
        n += 1
    return n


class CleanupEffects:
    """Both effects for one scene (from the task spec); stepped by the runner after each control tick's physics."""

    name, category = "cleanup", "cleanup"

    def __init__(self, model, data, spec: dict, crumbs: list[str], objects: dict | None = None):
        """``objects``: the layout's objects (each broom's and pan's asset picks its geometry; RoboDojo's without)."""
        assets = {n: str((o or {}).get("asset", "")) for n, o in (objects or {}).items() if isinstance(o, dict)}
        bins = [(cfg or {}).get("body", p) for p, cfg in spec["places"].items()
                if (cfg or {}).get("group", p) == "dustbin"]  # fmt: skip
        self.sweeps = []
        by_broom = {}
        for pair in spec.get("sweep_sets") or SWEEP_SETS:
            if _body(model, pair["broom"]) < 0 or _body(model, pair["pan"]) < 0:
                continue
            if pair["broom"] in by_broom:
                by_broom[pair["broom"]].add_pan(pair["pan"], PANS.get(assets.get(pair["pan"], "")))
                continue
            by_broom[pair["broom"]] = SweepEffect(model, data, pair["broom"], pair["pan"], crumbs,
                                                  BROOMS.get(assets.get(pair["broom"], "")),
                                                  PANS.get(assets.get(pair["pan"], "")), bins=bins,
                                                  walls=bool(spec["crumbs"].get("pan_walls")) or PAN_WALLS,
                                                  obstacles=bool(spec["crumbs"].get("obstacles")) or SWEEP_OBSTACLES,
                                                  real=real_sweep(spec))  # fmt: skip
            self.sweeps.append(by_broom[pair["broom"]])
        self.sweep = self.sweeps[0] if self.sweeps else None
        for sw in self.sweeps:
            for g in sw.pan_geoms:
                model.geom_friction[g, 0] = PAN_FRICTION
                model.geom_priority[g] = 1
        if any(sw.real for sw in self.sweeps):
            self.crumb_hulls = real_crumb_hulls(model, crumbs)
            self.pan_lips = [real_pan_lip(model, sw.pan_geoms) for sw in self.sweeps]
        self.align = Aligner(model, data, spec)
        towels = [t for t, cfg in spec["tools"].items() if (cfg or {}).get("use") == "wipe"] or ["dish_towel"]
        self.wipe = WipeEffect(model, data, towels, list(spec["stains"]), spec["wipe"]["coverage"])
        self.wipe.real = real_sweep(spec)
        self.numeric_keys = (self.sweep.numeric_keys if self.sweep else ()) + self.wipe.numeric_keys

    def update(self, dt: float) -> None:
        for sweep in self.sweeps:
            sweep.update(dt)
        self.wipe.update(dt)

    step = update

    def reset(self) -> None:
        for sweep in self.sweeps:
            sweep.reset()
        self.wipe.reset()

    def wiped_fraction(self, stain: str) -> float:
        return self.wipe.wiped_fraction(stain)

    def in_pan(self, point) -> bool:
        return any(sweep.in_pan(point) for sweep in self.sweeps)

    def sweep_of(self, pan: str) -> SweepEffect:
        """The effect of the broom that sweeps into ``pan`` (the last one when no broom does)."""
        return next((sw for sw in self.sweeps if any(p["name"] == pan for p in sw.pans)), self.sweeps[-1])

    def pressed_s(self, stain: str) -> float:
        return self.wipe.pressed_s(stain)

    def excluded_contacts(self) -> list[tuple[list[int], list[int]]]:
        """Geom pairs whose contacts this effect replaces (the runner's contact filter drops them): the broom with the
        crumbs and with the dustpan."""
        return [(sw.broom_geoms, sw.crumb_geoms + sw.pan_geoms) for sw in self.sweeps if not sw.real]

    def state(self) -> dict:
        return dict(sweep=self.sweep.state() if self.sweep else None, wipe=self.wipe.state(),
                    **{f"sweep_{sw.broom_name}": sw.state() for sw in self.sweeps[1:]})  # fmt: skip

    def summary(self) -> str:
        return f"{self.sweep.summary()}; {self.wipe.summary()}" if self.sweep else self.wipe.summary()


def tilt_deg(R: np.ndarray, rest: np.ndarray) -> float:
    """Angle (deg) between a body's current up axis and its rest up axis."""
    return math.degrees(math.acos(float(np.clip(R[:, 2] @ rest[:, 2], -1, 1))))
