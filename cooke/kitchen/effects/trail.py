"""Sauce bead trail: the line a squeeze bottle leaves where its stream lands (HRI-77..81, ported).

No fluid. Each pouring bottle owns a budget of bead geoms authored in the scene (world geoms: flat ellipsoids,
contype/conaffinity 0, group 1, alpha 0, in the bottle's colour). :class:`SauceTrail` lays them in time order where
the stream lands on a traced target (the hot-dog bun and sausage), each bead holding a volume ``v`` (fill fraction x
``bottle_volume``); its half width ``a`` follows from it (half height ``c = flatness * a``), so the drawn sauce is
what was poured::

    new bead      when the landing point is ``spacing(n)`` or more from the head bead, horizontally (the bottle moved;
                  the ups and downs of the surface under a straight hand do not count); a jump of up to ``join`` is
                  bridged with evenly spaced beads, a longer one (or landing on another body) starts a new segment
    cap           the first bead of a segment, or the bead past a cliff: an ellipsoid on its own, v = 4/3 pi f a^3
    chain         the beads after it, each a slice of the line: v = pi f a^2 pitch; on a slope
                  pitch = hypot(dh, dz / f), since a line draped over a curve is longer than its shadow
    still bottle  the head bead grows up to the widest bead (``r_max * radius``, 5.5 mm; its half height is the height
                  cap), then the sauce spreads in rings around it (``ring`` apart, each ring turned by the golden
                  angle and filled in a stride so it fills evenly); a ring slot whose surface is off the target
                  (``surface``: a ray under it) is skipped. A ring bead holds ``RING_SHARE`` of a lone widest bead.
    spacing(n)    ``spacing`` for the first half of the budget, then widening linearly to 2 x ``spacing`` at the last
                  bead (the chain law keeps the volume: the beads get the same width)
    budget spent  the line stops; what lands afterwards is tallied in ``overflow`` (not drawn)

Conservation: ``drawn`` (the fill the beads hold by their sizes, the laws above run backwards) equals what landed but
for the tip beads drawn ``r_min`` wide. Local change from HRI-78: a ring bead's share is the fixed
``RING_SHARE`` instead of the voxel union of what it adds (``_added`` on a 0.25 mm grid, the dominant rule cost), so a
puddle's drawn volume is only approximately what was poured there (about 10-20 % over on a flat puddle).

A bead is anchored to the root body it landed on (its landing point in that body's frame), so the line rides with
the bun or the sausage when it is carried; its centre is ``lift * c`` above the landing point. Only ``model.geom_pos``,
``geom_size`` and ``geom_rgba`` of the beads are written, and only when a bead was laid or grew or its body moved.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import numpy as np

GOLDEN = float(np.pi * (3.0 - np.sqrt(5.0)))
RING_SHARE = 0.6
MAX_RINGS = 40
SURFACE_PROBE = 0.02
MOVED = 1e-6
BOTTLE_VOLUME = float(np.pi * 0.026**2 * 0.090)


@dataclass
class TrailParams:
    """The sauce line a squeeze bottle leaves (HRI-81 values; assumed, not measured). The line holds what the
    bottle pours (``bottle_volume`` per unit of fill); a hand at 0.02 m/s draws a line ``2 * radius`` wide at the
    HRI-79 flow, and the sauce never piles higher than the widest bead's half height."""

    visual_scale_xy: float = 1.0
    radius: float = 0.0044
    flatness: float = 0.5
    lift: float = 0.3
    spacing: float = 0.001
    r_min: float = 0.14
    r_max: float = 1.25
    ring: float = 0.0025
    join: float = 0.012
    grace: float = 0.1
    bottle_volume: float = BOTTLE_VOLUME

    @property
    def widest(self) -> float:
        """Half width of the widest bead (m); ``flatness`` times it is the height cap."""
        return self.r_max * self.radius


class SauceTrail:
    """Chains of sauce beads, one budget per pouring bottle, laid where its stream lands on a traced target.

    ``beads``: bottle -> bead geom ids (the budget, in laying order). Per bead: the root body it landed on, the
    landing point in that body's frame, its volume (fill fraction), its kind (``CAP``, ``CHAIN``, ``RING``), its pitch
    (a chain bead: the step from the bead before; a ring bead: its ring radius) and its segment. ``surface(name, xy, z,
    root)`` gives where a puddle bead at world ``xy`` sits, as (world point, root) or None if it would be off the
    target; without it puddle beads sit at the height of the bead they spread from.
    """

    CAP, CHAIN, RING = 0, 1, 2

    def __init__(self, model, data, beads: dict[str, list[int]], colors: dict[str, np.ndarray], params, surface=None):
        self.model, self.data, self.p, self.surface = model, data, params, surface
        self.beads = {n: np.asarray(g, dtype=int) for n, g in beads.items() if len(g)}
        self.geom = np.concatenate(list(self.beads.values())) if self.beads else np.zeros(0, dtype=int)
        self.rgb = {n: np.asarray(colors[n], float)[:3] for n in self.beads}
        for g in self.geom:
            if model.geom_contype[g] or model.geom_conaffinity[g] or model.geom_bodyid[g] != 0:
                raise ValueError(f"Sauce bead {model.geom(g).name} must be a collision-free world geom")
        model.geom_rbound[self.geom] = self.p.widest * max(1.0, self.p.visual_scale_xy)
        self._authored = (model.geom_pos[self.geom].copy(), model.geom_size[self.geom].copy())
        self.reset()

    def reset(self) -> None:
        """Every bead back to its authored pose and size, invisible; nothing laid."""
        self.used = {n: 0 for n in self.beads}
        self.body = {n: np.full(len(g), -1, dtype=int) for n, g in self.beads.items()}
        self.anchor = {n: np.zeros((len(g), 3)) for n, g in self.beads.items()}
        self.volume = {n: np.zeros(len(g)) for n, g in self.beads.items()}
        self.kind = {n: np.zeros(len(g), dtype=int) for n, g in self.beads.items()}
        self.pitch = {n: np.zeros(len(g)) for n, g in self.beads.items()}
        self.quota = {n: np.zeros(len(g)) for n, g in self.beads.items()}
        self.segment = {n: np.zeros(len(g), dtype=int) for n, g in self.beads.items()}
        self.segments = {n: 0 for n in self.beads}
        self.open = {n: False for n in self.beads}
        self.head = {n: -1 for n in self.beads}
        self.pool: dict[str, dict | None] = {n: None for n in self.beads}
        self.overflow = {n: 0.0 for n in self.beads}
        self._dirty: set[str] = set()
        self._bodies = {n: set() for n in self.beads}
        self._pose: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._hidden = False
        m = self.model
        m.geom_pos[self.geom], m.geom_size[self.geom] = self._authored
        m.geom_rgba[self.geom, 3] = 0.0


    def spacing(self, name: str, n: int) -> float:
        """Distance to the next bead once ``n`` beads are used: ``spacing`` up to half the budget, then up to 2x."""
        half = max(len(self.beads[name]) // 2, 1)
        return self.p.spacing * (1.0 + max(n - half, 0) / half)

    def ring_quota(self) -> float:
        """Fill fraction a full puddle bead holds: ``RING_SHARE`` of a lone widest bead."""
        p = self.p
        return RING_SHARE * 4.0 / 3.0 * np.pi * p.flatness * p.widest**3 / p.bottle_volume

    def full(self, name: str, i: int) -> float:
        """Fill fraction bead ``i`` holds at the widest (``r_max * radius``, the height cap)."""
        p = self.p
        a, f, kind = p.widest, p.flatness, self.kind[name][i]
        if kind == self.CAP:
            return 4.0 / 3.0 * np.pi * f * a**3 / p.bottle_volume
        if kind == self.CHAIN:
            return np.pi * f * a**2 * float(self.pitch[name][i]) / p.bottle_volume
        return float(self.quota[name][i])

    def radius(self, name: str, i=None) -> np.ndarray:
        """Half width (m) of the used beads (or of beads ``i``), from the volume each holds:

        a cap (an ellipsoid on its own):      v = 4/3 pi f a^3
        a chain bead (a slice of the line):  v = pi f a^2 pitch
        a ring bead (part of a puddle):      a = widest * (v / quota)^(1/3)
        """
        p = self.p
        i = np.arange(self.used[name]) if i is None else np.asarray(i)
        v = self.volume[name][i] * p.bottle_volume
        kind, pitch, f = self.kind[name][i], np.maximum(self.pitch[name][i], 1e-9), p.flatness
        cap = np.cbrt(v / (4.0 / 3.0 * np.pi * f))
        chain = np.sqrt(v / (np.pi * f * pitch))
        ring = p.widest * np.cbrt(self.volume[name][i] / np.maximum(self.quota[name][i], 1e-15))
        a = np.where(kind == self.CAP, cap, np.where(kind == self.CHAIN, chain, ring))
        return np.clip(a, p.r_min * p.radius, p.widest)

    def drawn(self, name: str) -> float:
        """Fill fraction the drawn beads hold, from their sizes (the volume laws above run backwards)."""
        n = self.used[name]
        if not n:
            return 0.0
        p, a = self.p, self.radius(name)
        kind, f = self.kind[name][:n], p.flatness
        cap = 4.0 / 3.0 * np.pi * f * a**3 / p.bottle_volume
        chain = np.pi * f * a**2 * self.pitch[name][:n] / p.bottle_volume
        ring = self.quota[name][:n] * (a / p.widest) ** 3
        return float(np.where(kind == self.CAP, cap, np.where(kind == self.CHAIN, chain, ring)).sum())

    def _world(self, name: str, i) -> np.ndarray:
        body, local = self.body[name][i], self.anchor[name][i]
        rot = self.data.xmat[body].reshape(-1, 3, 3)
        return self.data.xpos[body] + np.einsum("kij,kj->ki", rot, local)

    def landing(self, name: str) -> np.ndarray:
        """World landing points of the used beads (the anchors carried by their bodies)."""
        return self._world(name, np.arange(self.used[name]))

    def centres(self, name: str) -> np.ndarray:
        """World centres of the used beads: ``lift * c`` above the landing point."""
        out = self.landing(name)
        out[:, 2] += self.p.lift * self.p.flatness * self.radius(name)
        return out

    def puddle(self, name: str) -> dict:
        """Ring beads of the trail: how many, and the widest ring radius (m)."""
        n = self.used[name]
        ring = self.kind[name][:n] == self.RING
        return {"beads": int(ring.sum()), "radius": float(self.pitch[name][:n][ring].max()) if ring.any() else 0.0}


    def lift_off(self, name: str) -> None:
        """The stream left the target (or stopped): the next landing starts a new segment."""
        if name in self.open:
            self.open[name] = False

    def deposit(self, name: str, point: np.ndarray, body: int, amount: float) -> int:
        """``amount`` (fill fraction) landed at world ``point`` on root ``body``; returns the beads laid this call."""
        if name not in self.beads or amount <= 0.0:
            return 0
        n0 = self.used[name]
        point = np.asarray(point, float)
        targets, pitch, cliff = [point], 0.0, False
        if self.open[name] and self.body[name][self.head[name]] != body:
            self.open[name] = False
        if self.open[name]:
            h = self.head[name]
            head = self._world(name, [h])[0]
            d = float(
                np.linalg.norm(point[:2] - head[:2])
            )
            s = self.spacing(name, n0)
            if d < s:
                self._pour(name, h, amount)
                return self.used[name] - n0
            if d <= self.p.join:
                k = int(d // s)
                targets = [head + (point - head) * (j + 1) / k for j in range(k)]
                dz = abs(float(point[2] - head[2])) / k
                pitch = float(np.hypot(d / k, dz / self.p.flatness))
                cliff = dz > 2.0 * self.p.flatness * self.p.widest
            else:
                self.open[name] = False
        fresh = not self.open[name]
        for j, target in enumerate(targets):
            kind = self.CAP if (fresh or cliff) and j == 0 else self.CHAIN
            i = self._lay(name, target, body, kind, pitch)
            if i < 0:
                self.overflow[name] += amount * (len(targets) - j) / len(targets)
                self.open[name] = False
                return self.used[name] - n0
            if fresh and j == 0:
                self.segments[name] += 1
            self.segment[name][i] = self.segments[name]
            self.head[name], self.pool[name] = i, None
            self._pour(name, i, amount / len(targets))
        self.open[name] = True
        return self.used[name] - n0

    def _lay(self, name: str, point, body: int, kind: int, pitch: float) -> int:
        """Next bead of the budget at world ``point`` on ``body`` (empty); -1 if the budget is spent."""
        i = self.used[name]
        if i >= len(self.beads[name]):
            return -1
        rot = self.data.xmat[body].reshape(3, 3)
        self.body[name][i] = body
        self._bodies[name].add(int(body))
        self.anchor[name][i] = rot.T @ (np.asarray(point, float) - self.data.xpos[body])
        self.volume[name][i] = 0.0
        self.kind[name][i], self.pitch[name][i], self.quota[name][i] = kind, pitch, 0.0
        self.segment[name][i] = self.segments[name]
        self.used[name] = i + 1
        return i

    def _pour(self, name: str, i: int, amount: float) -> None:
        """``amount`` into bead ``i`` up to its full volume; the rest spreads around it as a puddle."""
        take = min(amount, max(self.full(name, i) - float(self.volume[name][i]), 0.0))
        self.volume[name][i] += take
        self._write(name, [i])
        if amount - take > 0.0:
            self._spread(name, amount - take)

    def _spread(self, name: str, amount: float) -> None:
        """The head bead is full: fill puddle beads ring by ring around it, each up to its quota. A slot off the
        target is skipped; with no room left the rest is overflow."""
        pool = self.pool[name]
        if pool is None:
            pool = self.pool[name] = {"k": 0, "slots": [], "bead": -1}
        while amount > 0.0:
            b = pool["bead"]
            if b >= 0:
                take = min(amount, max(float(self.quota[name][b] - self.volume[name][b]), 0.0))
                self.volume[name][b] += take
                amount -= take
                self._write(name, [b])
                if self.volume[name][b] >= self.quota[name][b] * (1.0 - 1e-12):
                    pool["bead"] = -1
                continue
            if self.used[name] >= len(self.beads[name]):
                break
            slot = self._next_slot(name, pool)
            if slot is None:
                break
            point, body, radius = slot
            i = self._lay(name, point, body, self.RING, radius)
            self.quota[name][i] = self.ring_quota()
            pool["bead"] = i
        if amount > 0.0:
            self.overflow[name] += amount

    def _next_slot(self, name: str, pool: dict):
        """(world point, body, ring radius) of the next puddle bead around the head, or None."""
        p = self.p
        h = self.head[name]
        centre = self._world(name, [h])[0]
        while True:
            if not pool["slots"]:
                pool["k"] += 1
                k = pool["k"]
                if k > MAX_RINGS:
                    return None
                r = k * p.ring
                n = max(6, int(round(2.0 * np.pi * r / p.ring)))
                stride = max(int(round(n * 0.382)), 1)
                while np.gcd(stride, n) != 1:
                    stride += 1
                phase = k * GOLDEN
                pool["slots"] = [(r, phase + 2.0 * np.pi * ((j * stride) % n) / n) for j in range(n)][::-1]
            r, angle = pool["slots"].pop()
            xy = centre[:2] + r * np.array([np.cos(angle), np.sin(angle)])
            if self.surface is None:
                return np.array([xy[0], xy[1], centre[2]]), int(self.body[name][h]), r
            hit = self.surface(name, xy, float(centre[2]), int(self.body[name][h]))
            if hit is not None:
                return hit[0], hit[1], r

    def _write(self, name: str, idx) -> None:
        """Size and colour of beads ``idx``; their position and alpha follow in :meth:`update`."""
        m = self.model
        geoms = self.beads[name][idx]
        r = self.radius(name, idx)
        m.geom_size[geoms] = np.column_stack(
            [r * self.p.visual_scale_xy, r * self.p.visual_scale_xy, self.p.flatness * r]
        )
        m.geom_rgba[geoms, :3] = self.rgb[name]
        self._dirty.add(name)


    def hide(self) -> None:
        """Make every bead invisible so ``mj_ray`` skips them (the landing ray and the puddle probe); :meth:`update`
        shows the used ones again."""
        if len(self.geom):
            self.model.geom_rgba[self.geom, 3] = 0.0
            self._hidden = True

    def update(self) -> None:
        """Used beads onto their anchors, visible. Only a bottle whose beads were laid or grew, or whose anchor bodies
        moved, is rewritten."""
        d = self.data
        moved = set()
        for body, (xpos, xmat) in self._pose.items():
            if np.abs(d.xpos[body] - xpos).max() > MOVED or np.abs(d.xmat[body] - xmat).max() > MOVED:
                moved.add(body)
        for name, geoms in self.beads.items():
            n = self.used[name]
            if not n:
                continue
            bodies = self._bodies[name]
            if name in self._dirty or bodies & moved:
                self.model.geom_pos[geoms[:n]] = self.centres(name)
                for body in bodies:
                    self._pose[body] = (d.xpos[body].copy(), d.xmat[body].copy())
            if name in self._dirty or self._hidden:
                self.model.geom_rgba[geoms[:n], 3] = 1.0
        self._dirty.clear()
        self._hidden = False


    def record(self, name: str, body_index: dict[int, int], budget: int) -> np.ndarray:
        """``(budget, 5)`` float32 rows ``[body_index + 1, anchor x, y, z, a]`` of a bottle's beads (0 = unused)."""
        out = np.zeros((budget, 5), dtype=np.float32)
        n = self.used.get(name, 0)
        if n:
            out[:n, 0] = [body_index[int(b)] + 1 for b in self.body[name][:n]]
            out[:n, 1:4] = self.anchor[name][:n]
            out[:n, 4] = self.radius(name)
        return out

    def snapshot(self) -> dict:
        """Laid beads and laying state (deep-copyable); :meth:`restore` rewrites the geoms from it."""
        per = ("body", "anchor", "volume", "kind", "pitch", "quota", "segment")
        return {
            "arrays": {k: {n: getattr(self, k)[n][: self.used[n]].copy() for n in self.beads} for k in per},
            "used": dict(self.used),
            "segments": dict(self.segments),
            "open": dict(self.open),
            "head": dict(self.head),
            "pool": deepcopy(self.pool),
            "overflow": dict(self.overflow),
        }

    def restore(self, state: dict) -> None:
        self.reset()
        for key, per in state["arrays"].items():
            for n, values in per.items():
                getattr(self, key)[n][: len(values)] = values
        for key in ("used", "segments", "open", "head", "overflow"):
            getattr(self, key).update(state[key])
        self.pool = deepcopy(state["pool"])
        for name in self.beads:
            self._bodies[name] = set(self.body[name][: self.used[name]].tolist())
            if self.used[name]:
                self._write(name, np.arange(self.used[name]))
        self.update()


    def visible(self, name: str) -> int:
        return self.used.get(name, 0)

    def summary(self, name: str) -> dict:
        n = self.used[name]
        r = self.radius(name)
        puddle = self.puddle(name)
        return {
            "beads": n,
            "budget": len(self.beads[name]),
            "segments": self.segments[name],
            "volume": round(float(self.volume[name][:n].sum()), 6),
            "volume_ml": round(float(self.volume[name][:n].sum()) * self.p.bottle_volume * 1e6, 4),
            "drawn": round(self.drawn(name), 6),
            "overflow": round(self.overflow[name], 6),
            "radius_mm_max": round(float(r.max()) * 1e3, 3) if n else 0.0,
            "height_mm_max": round(float(r.max()) * self.p.flatness * 1e3, 3) if n else 0.0,
            "puddle_beads": puddle["beads"],
            "puddle_radius_mm": round(puddle["radius"] * 1e3, 2),
        }


def apply_pour_visuals(model, data, row: dict, meta: dict | None, cache: dict | None = None) -> None:
    """Redraw the recorded pour (rope stream and sauce beads) on ``model`` from one episode row (replay rendering).

    ``row`` holds ``pour_stream`` ``(bottles, 3)`` = [pouring, fall, elapsed] and ``pour_beads`` ``(bottles, beads,
    5)`` = [body index + 1 (0 unused), anchor x, y, z, half width a]; ``meta`` is the episode's
    ``metadata["pour_visual"]``. Geoms, sites and bodies are resolved by name (a render model with extra avatar geoms
    has other geom ids), once per ``cache`` dict. ``data`` must already hold the row's kinematics (``mj_forward``);
    ``mj_kinematics`` runs afterwards so ``geom_xpos`` follows. A row without the keys (older episodes) is a no-op.
    """
    import mujoco

    from cooke.kitchen.effects.pouring import rope_column

    if not meta or "pour_stream" not in row or "pour_beads" not in row:
        return
    cache = {} if cache is None else cache
    ids = cache.get("pour_visual_ids")
    if ids is None or ids[0] is not model:

        def lookup(kind, names):
            return np.array([mujoco.mj_name2id(model, kind, n) for n in names], dtype=int)

        geom, site, body = mujoco.mjtObj.mjOBJ_GEOM, mujoco.mjtObj.mjOBJ_SITE, mujoco.mjtObj.mjOBJ_BODY
        drops = [lookup(geom, names) for names in meta["drops"]]
        beads = [lookup(geom, names) for names in meta["beads"]]
        ids = cache["pour_visual_ids"] = (
            model,
            drops,
            beads,
            lookup(site, meta["spouts"]),
            lookup(body, meta["bodies"]),
        )
    _, drops, beads, spouts, bodies = ids
    f, lift = float(meta["flatness"]), float(meta["lift"])
    visual_scale = float(meta.get("visual_scale_xy", 1.0))
    stream, laid = np.asarray(row["pour_stream"], float), np.asarray(row["pour_beads"], float)
    for i, rgb in enumerate(meta["colors"]):
        g = drops[i][drops[i] >= 0]
        if len(g) and spouts[i] >= 0:
            pouring, fall, elapsed = stream[i]
            pos, radius, shown = rope_column(
                data.site_xpos[spouts[i]], len(g), fall, elapsed, meta["stream_speed"], meta["lifetime"], meta["radius"]
            )
            model.geom_pos[g] = pos
            model.geom_size[g, 0] = radius
            model.geom_rgba[g, :3] = rgb
            model.geom_rgba[g, 3] = np.where(shown & (pouring > 0), float(meta["alpha"]), 0.0)
        g = beads[i]
        rows = laid[i][: len(g)] if i < len(laid) else np.zeros((0, 5))
        used = np.flatnonzero((rows[:, 0] > 0) & (g[: len(rows)] >= 0))
        model.geom_rgba[g[g >= 0], 3] = 0.0
        if len(used):
            b = bodies[rows[used, 0].astype(int) - 1]
            a = rows[used, 4]
            centre = data.xpos[b] + np.einsum("kij,kj->ki", data.xmat[b].reshape(-1, 3, 3), rows[used, 1:4])
            centre[:, 2] += lift * f * a
            model.geom_pos[g[used]] = centre
            model.geom_size[g[used]] = np.column_stack([a * visual_scale, a * visual_scale, f * a])
            model.geom_rbound[g[used]] = np.maximum(model.geom_rbound[g[used]], a * max(1.0, visual_scale))
            model.geom_rgba[g[used], :3] = rgb
            model.geom_rgba[g[used], 3] = 1.0
    mujoco.mj_kinematics(model, data)
