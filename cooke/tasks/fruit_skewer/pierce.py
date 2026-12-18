"""Pierce rule for fruit skewers: an environment physics rule, the same for the person and the robot.

MuJoCo cannot cut through a body, so piercing is modelled (scripts/tools/make_fruit_skewer_props.py builds the props):

- a fruit piece's collision body is a ring of four boxes around a channel along its local x axis, plus a ``plug`` box
  that fills the channel (the unpierced flesh), so a skewer tip cannot enter it;
- a piece is PIERCED when a skewer's ``tip`` or ``stick`` geom pushes on its plug with at least ``min_force`` newtons,
  the stick axis within ``max_tilt_deg`` of the channel axis and the stick's centre line within ``radius`` of the
  piece's centre line (``radius`` defaults to the plug's half-width, 3.2 mm); the plug's collision is then switched
  off. Nothing else changes: the ring now sits around the stick, so plain contact physics keeps the piece on the stick,
  lets it slide along it and stack on the piece below (the handle paddle is wider than the channel and stops it);
- an off-centre or weak push just meets the plug or the ring like any solid, so the piece is bumped, not pierced.
  "Off-centre" is judged when the tip FIRST touches the piece in a contact episode, so a piece that slides sideways
  under a missed push does not get pierced late; the tip has to come away and approach again;
- a pierced piece pulled off past the tip is FREED: its plug collides again once no stick passes through it.
- opt-in, per piece model (a site named ``*pierce_any`` in the piece; the v5 fruit) or for every
  piece of any scene with ``FRUIT_PIERCE_ANY=1`` (teleop tests on v4n / v4o): real flesh can
  be pierced from any side, so the channel axis is not required. A push of the tip or stick on ANY of the piece's
  collision geoms counts (same force and centre-line rules, no tilt rule), and at the pierce the ring and plug are
  rebuilt around the stick's actual line through the piece: the channel along the stick, the ring's length and outer
  walls the piece's collision box measured along and across that line (``_open_along``). Freeing restores the model's
  ring. Pieces without the site behave exactly as above.

This is not grasp help: nothing is attached to a hand and no contact is filtered for holding; the piece has to be
held, aligned and pushed by real contacts. The rule only samples contacts and poses, once per control tick
(``update``), vectorised over the contact list.

``order()`` gives each skewer's pieces from the handle end to the tip (the order they went on).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import os

import mujoco
import numpy as np

MIN_FORCE = 0.3
MAX_TILT_DEG = 20.0
FREE_MARGIN = 0.002


@dataclass
class Skewer:
    name: str
    root: int
    stick: int
    tip: int
    handle: int | None
    radius: float


@dataclass
class Piece:
    name: str
    root: int
    plug: int
    half_len: float
    channel: float
    contype: int
    conaffinity: int
    pierced_by: int | None = None
    pierced_at: float | None = None
    history: list = field(default_factory=list)
    any_direction: bool = False
    ring: dict = field(default_factory=dict)
    home: dict = field(default_factory=dict)


def _root_name(model, geom: int) -> str:
    return model.body(int(model.body_rootid[model.geom_bodyid[geom]])).name


def _part_names(model, root: int) -> set[str]:
    return {(model.geom(g).name or "").rsplit("_", 2)[-2] + "_" + (model.geom(g).name or "").rsplit("_", 1)[-1]
            for g in range(model.ngeom) if int(model.body_rootid[model.geom_bodyid[g]]) == root}


RING_PARTS = ("ring_py", "ring_ny", "ring_pz", "ring_nz", "ring_d0", "ring_d1", "ring_d2", "ring_d3", "plug")


def _mark_any_direction(model, p: Piece) -> None:
    """Record piece p's ring parts and their compiled geometry, and its collision box (ring-local half extents)."""
    p.any_direction = True
    for g in range(model.ngeom):
        if int(model.body_rootid[model.geom_bodyid[g]]) != p.root:
            continue
        name = model.geom(g).name or ""
        part = next((r for r in RING_PARTS if name.endswith(r)), None)
        if part:
            p.ring[g] = part
            p.home[g] = (model.geom_pos[g].copy(), model.geom_quat[g].copy(), model.geom_size[g].copy(),
                         int(model.geom_sameframe[g]))
    by = {part: g for g, part in p.ring.items()}
    c = p.channel
    p.box = (float(model.geom_size[p.plug, 0]), c + 2 * float(model.geom_size[by["ring_py"], 1]),
             c + 2 * float(model.geom_size[by["ring_pz"], 2]))  # fmt: skip
    p.plug_half = float(model.geom_size[p.plug, 1])
    p.home_half_len = p.half_len


def _quat_mat(q) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def _ring_part(part: str, ax: float, ay: float, az: float, c: float, plug: float):
    """(pos, quat, half size) of one ring part in ring-local axes (channel along x), as the fruit_v3 builder makes it
    (scripts/tools/make_fruit_skewer_props_v3.py: four walls, four diagonal walls, the plug)."""
    wy, wz = (ay - c) / 2, (az - c) / 2
    if part == "plug":
        return np.zeros(3), (1.0, 0.0, 0.0, 0.0), np.array([ax, plug, plug])
    if part in ("ring_py", "ring_ny"):
        return np.array([0.0, (c + wy) * (1 if part == "ring_py" else -1), 0.0]), (1.0, 0.0, 0.0, 0.0), np.array([ax, wy, az])
    if part in ("ring_pz", "ring_nz"):
        return np.array([0.0, 0.0, (c + wz) * (1 if part == "ring_pz" else -1)]), (1.0, 0.0, 0.0, 0.0), np.array([ax, c, wz])
    a = np.radians(45.0 + 90.0 * int(part[-1]))
    wd = min(wy, wz)
    pos = np.array([0.0, -(c + wd) * np.sin(a), (c + wd) * np.cos(a)])
    return pos, (np.cos(a / 2), np.sin(a / 2), 0.0, 0.0), np.array([ax, c, wd])


def _refresh_bvh(model, body: int) -> None:
    """Recompute ``body``'s geom bounding-volume tree after its geoms moved (MuJoCo builds it at compile time, in the
    body's inertial frame, and the mid/broad phase skip pairs whose boxes do not overlap). Leaves: each geom's box in
    that frame; inner nodes: the union of their two children (child indices relative to the body's first node)."""
    adr, num = int(model.body_bvhadr[body]), int(model.body_bvhnum[body])
    if adr < 0 or num == 0:
        return
    ri = _quat_mat(model.body_iquat[body])
    ipos = model.body_ipos[body]

    def node(n: int):
        g = int(model.bvh_nodeid[n])
        if g >= 0:
            rg = ri.T @ _quat_mat(model.geom_quat[g])
            centre = ri.T @ (model.geom_pos[g] - ipos) + rg @ model.geom_aabb[g, :3]
            half = np.abs(rg) @ model.geom_aabb[g, 3:]
        else:
            (c1, h1), (c2, h2) = (node(adr + int(ch)) for ch in model.bvh_child[n])
            lo, hi = np.minimum(c1 - h1, c2 - h2), np.maximum(c1 + h1, c2 + h2)
            centre, half = (lo + hi) / 2, (hi - lo) / 2
        model.bvh_aabb[n] = [*centre, *half]
        return centre, half

    node(adr)


def _set_geom(model, g: int, pos, quat, size, sameframe: int = 0) -> None:
    """Move / turn / resize a box geom in the compiled model, with its bounding sphere and box for the broad phase.
    ``sameframe`` 0: kinematics uses geom_pos / geom_quat (a geom compiled in its body's frame or rotation is
    flagged so, and then its own pos / quat are ignored); the compiled value when restoring."""
    model.geom_pos[g], model.geom_quat[g], model.geom_size[g] = pos, quat, size
    model.geom_sameframe[g] = sameframe
    model.geom_rbound[g] = float(np.linalg.norm(size))
    model.geom_aabb[g] = [0.0, 0.0, 0.0, *size]


class PierceRule:
    def __init__(self, model, data, skewers: list[Skewer], pieces: list[Piece], *, min_force=MIN_FORCE,
                 max_tilt_deg=MAX_TILT_DEG, radius: float | None = None):  # fmt: skip
        self.model, self.data = model, data
        self.skewers, self.pieces = skewers, pieces
        self.min_force = float(min_force)
        self.cos_tilt = float(np.cos(np.radians(max_tilt_deg)))
        self.radius = radius
        self.plug_geoms = np.array([p.plug for p in pieces], dtype=int)
        self.piece_of_plug = {p.plug: i for i, p in enumerate(pieces)}
        self.skewer_of_geom = {}
        for k, s in enumerate(skewers):
            self.skewer_of_geom[s.stick] = k
            self.skewer_of_geom[s.tip] = k
        self.skewer_geoms = np.array(sorted(self.skewer_of_geom), dtype=int)
        self.piece_of_geom = {}
        for i, p in enumerate(pieces):
            for g in range(model.ngeom):
                if int(model.body_rootid[model.geom_bodyid[g]]) == p.root and (
                    model.geom_contype[g] or model.geom_conaffinity[g]
                ):
                    self.piece_of_geom[g] = i
        self.piece_geoms = np.array(sorted(self.piece_of_geom), dtype=int)
        self.any_geoms = np.array(sorted(g for g, i in self.piece_of_geom.items() if pieces[i].any_direction), dtype=int)
        self.touch: dict[tuple[int, int], float] = {}
        self.events: list[dict] = []
        self._force = np.zeros(6)

    @classmethod
    def from_model(cls, model, data, **kwargs) -> "PierceRule | None":
        """Find skewers (geoms named ``*stick`` + ``*tip`` under one root body) and pieces (``*plug``); None if the
        scene has neither."""
        by_root: dict[int, dict[str, int]] = {}
        for g in range(model.ngeom):
            name = model.geom(g).name or ""
            for part in ("stick", "tip", "handle", "plug", "ring_pz"):
                if name.endswith(part) and (len(name) == len(part) or not name[-len(part) - 1].isalnum()):
                    by_root.setdefault(int(model.body_rootid[model.geom_bodyid[g]]), {})[part] = g
        any_roots = {int(model.body_rootid[model.site_bodyid[k]]) for k in range(model.nsite)
                     if (model.site(k).name or "").endswith("pierce_any")}  # fmt: skip
        every = os.environ.get("FRUIT_PIERCE_ANY") == "1"
        skewers, pieces = [], []
        for root, parts in sorted(by_root.items()):
            if "stick" in parts and "tip" in parts:
                skewers.append(Skewer(model.body(root).name, root, parts["stick"], parts["tip"], parts.get("handle"),
                                      float(model.geom_size[parts["stick"], 0])))  # fmt: skip
            elif "plug" in parts:
                plug = parts["plug"]
                channel = float(model.geom_size[parts["ring_pz"], 1]) if "ring_pz" in parts else float(
                    model.geom_size[plug, 1])  # fmt: skip
                pieces.append(Piece(model.body(root).name, root, plug, float(model.geom_size[plug, 0]), channel,
                                    int(model.geom_contype[plug]), int(model.geom_conaffinity[plug])))  # fmt: skip
                if root in any_roots or (every and "ring_py" in _part_names(model, root)):
                    _mark_any_direction(model, pieces[-1])
        if not skewers or not pieces:
            return None
        return cls(model, data, skewers, pieces, **kwargs)

    def stick_frame(self, k: int):
        """(centre, unit axis toward the tip, axial coordinate of the tip end, of the handle end) of skewer k."""
        m, d, s = self.model, self.data, self.skewers[k]
        centre = d.geom_xpos[s.stick]
        axis = d.geom_xmat[s.stick].reshape(3, 3)[:, 2].copy()
        tip_c = d.geom_xpos[s.tip]
        if (tip_c - centre) @ axis < 0:
            axis = -axis
        tip_end = float((tip_c - centre) @ axis + m.geom_size[s.tip, 1])
        back = -float(m.geom_size[s.stick, 1])
        if s.handle is not None:
            back = float((d.geom_xpos[s.handle] - centre) @ axis - m.geom_size[s.handle, 0])
        return centre, axis, tip_end, back

    def _piece_frame(self, i: int):
        d, p = self.data, self.pieces[i]
        return d.geom_xpos[p.plug].copy(), d.geom_xmat[p.plug].reshape(3, 3)[:, 0].copy()

    def _set_plug(self, i: int, on: bool) -> None:
        p = self.pieces[i]
        self.model.geom_contype[p.plug] = p.contype if on else 0
        self.model.geom_conaffinity[p.plug] = p.conaffinity if on else 0

    def update(self, dt=None) -> None:
        m, d = self.model, self.data
        n = int(d.ncon)
        touching = set()
        if n:
            g = d.contact.geom[:n]
            stick_hit = np.isin(g, self.skewer_geoms)
            piece_hit = np.isin(g, self.piece_geoms)
            for c in np.nonzero((piece_hit[:, 0] & stick_hit[:, 1]) | (piece_hit[:, 1] & stick_hit[:, 0]))[0]:
                a, b = int(g[c, 0]), int(g[c, 1])
                pg, sg = (a, b) if a in self.piece_of_geom else (b, a)
                touching.add((self.piece_of_geom[pg], self.skewer_of_geom[sg]))
            for key in touching - set(self.touch):
                self.touch[key] = self._lateral(*key)
            plug_hit = np.isin(g, self.plug_geoms) | np.isin(g, self.any_geoms)
            rows = np.nonzero((plug_hit[:, 0] & stick_hit[:, 1]) | (plug_hit[:, 1] & stick_hit[:, 0]))[0]
            for c in rows:
                a, b = int(g[c, 0]), int(g[c, 1])
                pg, stick = (a, b) if a in self.piece_of_geom else (b, a)
                i, k = self.piece_of_geom[pg], self.skewer_of_geom[stick]
                if self.pieces[i].pierced_by is not None:
                    continue
                mujoco.mj_contactForce(m, d, int(c), self._force)
                if abs(self._force[0]) < self.min_force:
                    continue
                self._try_pierce(i, k, float(abs(self._force[0])))
        for key in set(self.touch) - touching:
            del self.touch[key]
        for i, p in enumerate(self.pieces):
            if p.pierced_by is not None:
                self._check_free(i)

    def _lateral(self, i: int, k: int) -> float:
        """Distance from piece i's centre line point to skewer k's centre line (m)."""
        centre, axis, _, _ = self.stick_frame(k)
        rel = self._piece_frame(i)[0] - centre
        return float(np.linalg.norm(rel - (rel @ axis) * axis))

    def _try_pierce(self, i: int, k: int, force: float) -> None:
        p = self.pieces[i]
        _, axis, _, _ = self.stick_frame(k)
        _, px = self._piece_frame(i)
        if not p.any_direction and abs(float(axis @ px)) < self.cos_tilt:
            return
        limit = self.radius if self.radius is not None else float(self.model.geom_size[p.plug, 1])
        first = self.touch.get((i, k), self._lateral(i, k))
        lateral = self._lateral(i, k)
        if first > limit or lateral > limit:
            return
        if p.any_direction:
            self._open_along(i, k)
        self._set_plug(i, False)
        p.pierced_by, p.pierced_at = k, float(self.data.time)
        self.events.append(dict(t=round(float(self.data.time), 3), event="pierced", piece=p.name,
                                skewer=self.skewers[k].name, lateral_mm=round(lateral * 1000, 2),
                                first_touch_mm=round(first * 1000, 2),
                                force_n=round(force, 3)))  # fmt: skip

    def _open_along(self, i: int, k: int) -> None:
        """Rebuild piece i's ring and plug around skewer k's line: the channel along the stick through the point of the
        line nearest the piece's centre, the ring's half length and outer half extents the piece's collision box
        (as compiled) measured along and across that line, each across extent at most the box's largest."""
        m, d, p = self.model, self.data, self.pieces[i]
        centre, axis, _, _ = self.stick_frame(k)
        rb = d.xmat[p.root].reshape(3, 3)
        dirn = rb.T @ axis
        near = centre + ((d.xpos[p.root] - centre) @ axis) * axis
        offset = rb.T @ (near - d.xpos[p.root])
        offset -= (offset @ dirn) * dirn
        e1 = np.cross(dirn, [1.0, 0.0, 0.0] if abs(dirn[0]) < 0.9 else [0.0, 1.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(dirn, e1)
        box = np.asarray(p.box)
        span = lambda u: float(np.abs(u) @ box)  # noqa: E731  (the box's half extent along u)
        ax, a1, a2 = span(dirn), min(span(e1), box.max()), min(span(e2), box.max())
        c = p.channel
        a1, a2 = max(a1, c + 0.0005), max(a2, c + 0.0005)
        frame = np.stack([dirn, e1, e2], 1)
        for g, part in p.ring.items():
            pos, quat, size = _ring_part(part, ax, a1, a2, c, p.plug_half)
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, (frame @ _quat_mat(quat)).reshape(9))
            _set_geom(m, g, frame @ pos + offset, q, size)
        _refresh_bvh(m, int(m.geom_bodyid[p.plug]))
        p.half_len = ax

    def _close(self, i: int) -> None:
        """Piece i's ring and plug back as compiled."""
        p = self.pieces[i]
        for g, (pos, quat, size, sameframe) in p.home.items():
            _set_geom(self.model, g, pos, quat, size, sameframe)
        _refresh_bvh(self.model, int(self.model.geom_bodyid[p.plug]))
        p.half_len = p.home_half_len

    def _check_free(self, i: int) -> None:
        p = self.pieces[i]
        k = p.pierced_by
        centre, axis, tip_end, back = self.stick_frame(k)
        pc, _ = self._piece_frame(i)
        rel = pc - centre
        s = float(rel @ axis)
        lateral = float(np.linalg.norm(rel - s * axis))
        off = s > tip_end + p.half_len + FREE_MARGIN or s < back - p.half_len - FREE_MARGIN
        off = off or lateral > p.channel + self.skewers[k].radius + 0.004
        if off and self._clear_of_sticks(i):
            if p.any_direction:
                self._close(i)
            self._set_plug(i, True)
            self.events.append(dict(t=round(float(self.data.time), 3), event="freed", piece=p.name,
                                    skewer=self.skewers[k].name))  # fmt: skip
            p.pierced_by, p.pierced_at = None, None

    def _clear_of_sticks(self, i: int) -> bool:
        """True when no stick segment passes within the plug's reach of this piece (safe to re-enable its plug)."""
        p = self.pieces[i]
        pc, _ = self._piece_frame(i)
        reach = float(np.linalg.norm(self.model.geom_size[p.plug])) + 0.002
        for k, s in enumerate(self.skewers):
            centre, axis, tip_end, back = self.stick_frame(k)
            t = float(np.clip((pc - centre) @ axis, back, tip_end))
            if np.linalg.norm(pc - (centre + t * axis)) < reach + s.radius:
                return False
        return True

    def order(self) -> dict[str, list[str]]:
        """{skewer name: [piece names from the handle end to the tip]}."""
        out = {}
        for k, s in enumerate(self.skewers):
            centre, axis, _, _ = self.stick_frame(k)
            on = [(float((self._piece_frame(i)[0] - centre) @ axis), p.name)
                  for i, p in enumerate(self.pieces) if p.pierced_by == k]  # fmt: skip
            out[s.name] = [name for _, name in sorted(on)]
        return out

    def state(self) -> dict:
        return dict(order=self.order(), events=list(self.events[-20:]))

    def reset(self) -> None:
        for i, p in enumerate(self.pieces):
            if p.any_direction:
                self._close(i)
            self._set_plug(i, True)
            p.pierced_by, p.pierced_at = None, None
        self.events.clear()
        self.touch.clear()
