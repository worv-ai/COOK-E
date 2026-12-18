"""Rule-based pouring from squeeze bottles (HRI-71 onto the pork ribs; HRI-76..81 onto the hot dog; ported).

No fluid. A bottle with a ``pour`` entry in the scenario YAML (pork-ribs: the yellow ``oil`` and the red ``seasoning``
bottle; hotdog: the ``ketchup`` and the ``mustard`` bottle) is three scalars and a ray::

    tilt        angle between the bottle axis (body +z, base -> spout) and world up: 0 upright, 180 upside down
    remaining   contents in [0, fill], fill from the YAML (1 = full)
    landing     where a vertical ray from the spout site first hits a surface (``mj_ray``)

States per bottle
-----------------
    UPRIGHT -> POURING    tilt >= tilt_on (100 deg: the spout 10 deg below horizontal) and remaining > 0
    POURING -> UPRIGHT    tilt <  tilt_on - hysteresis (2 deg); nothing more leaves the bottle that update
    POURING -> EMPTY      remaining reached 0 (EMPTY never pours again; ``reset`` refills)

It is a pure tilt rule: whatever tips the bottle (a GR1 hand, the Panda gripper, a test teleporting it) triggers it,
and nothing about the grip is read. While POURING, every update of ``dt`` seconds::

    poured   = min(flow * dt, remaining)          remaining -= poured
    landing  = first surface under the spout      (the bottle itself, visual world geoms and this rule's own stream
                                                   drops and sauce beads skipped)
    target   = targets.classify(landing)          a :class:`Landing`: label, kind ("trace", "container", "other")

The rule is scenario-agnostic; a targets object (:class:`RibTargets`, :class:`HotdogTargets`) says what the stream
landed on, and a binder classmethod wires the scene's bottles, drops and beads.

Pork ribs (HRI-71, ``for_scene`` -> :class:`RibPourRuleBase`)
--------------------------------------------------------------
flow = 0.08 / s (12.5 s when full). The rib patch under the stream takes the bottle's colour through the sauce rule
base's painting path (``SauceRuleBase.deposit``, ``level_i += level_rate * poured / flow``, level_rate = 0.6 / s): a
rib patch geom -> that patch; another geom of a rack -> the nearest rib if the point is over its meat. A container
prop (``POUR_CONTAINER_KINDS``) only tallies the amount in ``landed``; anything else changes nothing. The stream is
:class:`PourStream`, the smoke puff column (``effects/smoke.py``) falling from the spout::

    position = spout + jitter - (0, 0, fall * u^2)     fall = spout height - landing height (max_fall on a miss)
    radius   = r0 + (r1 - r0) * u                      alpha = alpha_max * s * min(u / 0.05, 1), s = 1 while POURING

Hot dog (HRI-76..81, ``for_hotdog``)
-----------------------------------
The final look (HRI-81): a thick, slow rope out of the spout and a plump, volume-conserving bead line where it
lands (``trail.py``). flow = 0.0033 / s (0.63 mL/s of the 191 mL condiment bottle, a full bottle in 303 s). Landing
on the bun or the sausage (any geom of their root bodies) lays sauce beads anchored to that body; the plate and the
pan tally ``landed``; anything else (the worktop, a hand, the other bottle) draws nothing. The line breaks when the
pour stops, the bottle empties, the stream lands on another body, or it lands off the bun and sausage for more than
``trail.grace`` (0.1 s). The stream is :class:`RopeStream`, a closed-form column::

    v     = max(stream_speed, fall / lifetime)          0.15 m/s: a thick sauce sags, it does not drop
    drop k of n sits k * pitch below the spout          pitch = v * lifetime / n (1.4 mm for 64 drops)
    shown while depth <= min(fall, v * elapsed)         the column grows down from the spout, then reaches the landing
    radius = r0 + (r1 - r0) * depth / (v * lifetime)    alpha = alpha_max (opaque) while POURING, 0 the tick it stops

Drops and beads are world geoms authored by the scene (contype/conaffinity 0, massless, alpha 0); only
``model.geom_pos/size/rgba`` are written, so the physics is identical with or without them. Episode rows carry
``record_visual()`` (rope and bead state) so an offline renderer redraws them with ``trail.apply_pour_visuals``.

Local port notes: the controller calls :meth:`PourRuleBase.update` once per control tick after the sauce rule base,
with the tick's simulated time as ``dt`` (0.01 s in the Viser loop); one ray per pouring bottle per tick, the own
drops and beads hidden from it by alpha for the tick instead of per cast.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import NamedTuple, Protocol

import mujoco
import numpy as np

from cooke.kitchen.effects.smoke import SmokeEffect, SmokeParams
from cooke.kitchen.effects.trail import SURFACE_PROBE, SauceTrail, TrailParams

POUR_KINDS = ("bottle",)
POUR_CONTAINER_KINDS = ("bowl", "pan", "pot", "platter")
HOTDOG_POUR_KINDS = ("condiment",)
HOTDOG_TRACE_KINDS = ("hotdog_bun", "sausage")
HOTDOG_CONTAINER_KINDS = ("skillet", "hotdog_plate")
SANDWICH_TRACE_KINDS = ("bread", "turkey_slice", "pickle_slice", "tomato_slice")
SANDWICH_CONTAINER_KINDS = ("plate",)
SANDWICH_TRACE_ASSETS = ("custom/bread/*", "custom/cheese/*", "custom/ham/*", "custom/pickle/*", "custom/lettuce/*",
                         "custom/jalapeno/*", "custom/egg_slice/*", "lightwheel/turkey_slice/*",
                         "lightwheel/pickle_slice/*", "lightwheel/tomato_slice/*")  # fmt: skip
SANDWICH_CONTAINER_ASSETS = ("plate/*",)
DOWN = np.array([0.0, 0.0, -1.0])
MAX_RECASTS = 64


def stream_drop_params() -> SmokeParams:
    """Drop column for a pork-ribs pour: short-lived, thin drops that fall from the spout (colour per bottle)."""
    return SmokeParams(
        lifetime=0.25,
        rise=0.0,
        drift=(0.0, 0.0),
        radius=(0.0055, 0.0035),
        alpha_max=0.95,
        spread=0.0015,
        base_offset=0.0,
        seed=13,
    )


def rope_drop_params() -> SmokeParams:
    """The hot dog's rope (HRI-81): a thick, opaque, straight column of 3.0 -> 2.8 mm drops."""
    return SmokeParams(
        lifetime=0.6,
        rise=0.0,
        drift=(0.0, 0.0),
        radius=(0.0030, 0.0028),
        alpha_max=1.0,
        spread=0.0,
        base_offset=0.0,
        seed=13,
    )


class PourStage(str, Enum):
    UPRIGHT = "UPRIGHT"
    POURING = "POURING"
    EMPTY = "EMPTY"


@dataclass
class PourParams:
    tilt_on_deg: float = 100.0
    hysteresis_deg: float = 2.0
    flow: float = 0.08
    level_rate: float = 0.6
    max_fall: float = 1.5
    stream: SmokeParams = field(default_factory=stream_drop_params)
    stream_speed: float | None = None
    trail: TrailParams | None = None


def hotdog_pour_params() -> PourParams:
    """The HRI-81 numbers on the hot dog's condiment bottles."""
    from cooke.kitchen.condiment_props import condiment_volume

    return PourParams(
        flow=0.0033,
        stream=rope_drop_params(),
        stream_speed=0.15,
        trail=TrailParams(bottle_volume=condiment_volume()),
    )


@dataclass
class Bottle:
    body: int
    spout: int
    rgb: np.ndarray
    fill: float
    remaining: float
    stage: PourStage = PourStage.UPRIGHT
    tilt: float = 0.0
    landing: np.ndarray | None = None
    target: str = ""
    poured: float = 0.0
    off_target: float = 0.0


@dataclass
class PourEvent:
    t: float
    bottle: str
    stage_from: PourStage
    stage_to: PourStage
    remaining: float


class Landing(NamedTuple):
    label: str
    kind: str
    root: int = -1
    patch: tuple | None = None


class PourTargets(Protocol):
    def classify(self, point: np.ndarray, geom: int) -> Landing: ...

    def watched_geoms(self) -> list[int]: ...

    def trace_roots(self) -> list[int]: ...


class RibTargets:
    """Pork ribs: rib patches of a :class:`SauceRuleBase`, the racks around them, and the container props."""

    def __init__(self, model, data, sauce, containers: dict[str, str] | None = None):
        self.model, self.data, self.sauce = model, data, sauce
        self.containers = {int(model.body(n).id): n for n in (containers or {})}
        self.patch_of_geom: dict[int, tuple[str, int]] = {}
        self.racks: dict[int, tuple[str, np.ndarray, float]] = {}
        for rack, patches in sauce.patches.items():
            xs, half_y = [], 0.0
            for i, geoms in patches.items():
                for g in geoms:
                    self.patch_of_geom[int(g)] = (rack, i)
                meat = [g for g in geoms if model.geom(g).name.startswith(rack + "_meat_")] or list(geoms)
                xs.append(float(model.geom_pos[meat[0], 0]))
                half_y = max(half_y, float(model.geom_size[meat[0], 1]))
            self.racks[int(model.body(rack).id)] = (rack, np.array(xs), half_y)

    def classify(self, point: np.ndarray, geom: int) -> Landing:
        if geom in self.patch_of_geom:
            rack, i = self.patch_of_geom[geom]
            return Landing(f"{rack}[{i}]", "trace", int(self.model.body(rack).id), (rack, i))
        root = int(self.model.body_rootid[self.model.geom_bodyid[geom]])
        if root in self.racks:
            rack, xs, half_y = self.racks[root]
            local = self.data.xmat[root].reshape(3, 3).T @ (point - self.data.xpos[root])
            i = int(np.argmin(np.abs(xs - local[0])))
            pitch = float(np.min(np.diff(xs))) if len(xs) > 1 else 2 * half_y
            if abs(local[1]) <= half_y and abs(local[0] - xs[i]) <= pitch / 2:
                return Landing(f"{rack}[{i}]", "trace", root, (rack, i))
            return Landing("other", "other")
        if root in self.containers:
            return Landing(self.containers[root], "container")
        return Landing("other", "other")

    def watched_geoms(self) -> list[int]:
        return self.sauce.watched_geoms()

    def trace_roots(self) -> list[int]:
        return list(self.racks)


class HotdogTargets:
    """Hot dog: the bun and the sausage take the bead line (by root body), the plate and the pan tally the amount.

    The sandwich passes its own kinds: the bread and the fillings take the line, the plate tallies.
    """

    def __init__(
        self,
        model,
        data,
        config: dict,
        trace_kinds: tuple[str, ...] = HOTDOG_TRACE_KINDS,
        container_kinds: tuple[str, ...] = HOTDOG_CONTAINER_KINDS,
    ):
        from cooke.kitchen.kitchen_scene import PREFIX

        self.model, self.data = model, data
        self.trace: dict[int, str] = {}
        self.containers: dict[int, str] = {}
        for name, spec in config["objects"].items():
            if spec["kind"] in trace_kinds + container_kinds:
                root = int(model.body_rootid[model.body(PREFIX + name).id])
                label = "bun" if spec["kind"] == "hotdog_bun" else name
                (self.trace if spec["kind"] in trace_kinds else self.containers)[root] = label

    def classify(self, point: np.ndarray, geom: int) -> Landing:
        root = int(self.model.body_rootid[self.model.geom_bodyid[geom]])
        if root in self.trace:
            return Landing(self.trace[root], "trace", root)
        if root in self.containers:
            return Landing(self.containers[root], "container")
        return Landing("other", "other")

    def watched_geoms(self) -> list[int]:
        return []

    def trace_roots(self) -> list[int]:
        return list(self.trace)


class SandwichTargets(HotdogTargets):
    """The sandwich: the proxies by kind (:class:`HotdogTargets`), the props built from models by asset
    (``SANDWICH_TRACE_ASSETS``, ``SANDWICH_CONTAINER_ASSETS``) and the cut slices of a whole tomato."""

    def __init__(self, model, data, config: dict):
        from fnmatch import fnmatch

        from cooke.kitchen.effects.cut import slice_names
        from cooke.kitchen.kitchen_scene import PREFIX

        super().__init__(model, data, config, SANDWICH_TRACE_KINDS, SANDWICH_CONTAINER_KINDS)
        for name, spec in config["objects"].items():
            if (
                spec.get("removed")
                or spec.get("parked")
                or spec["kind"] in SANDWICH_TRACE_KINDS + SANDWICH_CONTAINER_KINDS
            ):
                continue
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, PREFIX + name)
            if body < 0:
                continue
            asset = str(spec.get("asset") or "")
            root = int(model.body_rootid[body])
            if any(fnmatch(asset, p) for p in SANDWICH_TRACE_ASSETS):
                self.trace[root] = name
            elif any(fnmatch(asset, p) for p in SANDWICH_CONTAINER_ASSETS):
                self.containers[root] = name
            for piece in slice_names(PREFIX + name):
                cut = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, piece)
                if cut >= 0:
                    self.trace[int(model.body_rootid[cut])] = piece.removeprefix(PREFIX)


class PourStream(SmokeEffect):
    """Smoke-puff column reused as a falling stream: anchored at each bottle's spout site, falling to the landing."""

    def __init__(self, model, data, drops: dict[str, list[int]], bodies, spouts, colors, params: SmokeParams):
        names = [n for n in drops if drops[n]]
        self._spout_of = np.array([spouts[n] for n in names for _ in drops[n]], dtype=int)
        self._rgb_of = np.array([colors[n][:3] for n in names for _ in drops[n]], dtype=float).reshape(-1, 3)
        self._fall_of = np.zeros(len(self._spout_of))
        super().__init__(model, data, drops, bodies, None, params)

    def set_fall(self, name: str, fall: float) -> None:
        self._fall_of[self._slot[name]] = fall

    def advance(self, pouring: dict[str, bool], falls: dict[str, float], dt: float) -> None:
        """One update: each bottle's fall, then the column at density 1 while it pours."""
        for name, fall in falls.items():
            if name in self._slot:
                self.set_fall(name, fall)
        self.update_density({n: 1.0 if pouring[n] else 0.0 for n in self.sources}, dt)

    def _write(self, u: np.ndarray) -> None:
        if not len(self.geom):
            return
        p, m = self.p, self.model
        spout = self.data.site_xpos[self._spout_of]
        pos = spout.copy()
        pos[:, :2] += self.jitter
        pos[:, 2] -= self._fall_of * u * u
        m.geom_pos[self.geom] = np.where(self.active[:, None], pos, spout)
        m.geom_size[self.geom, 0] = p.radius[0] + (p.radius[1] - p.radius[0]) * u
        rgba = np.empty((len(self.geom), 4))
        rgba[:, :3] = self._rgb_of
        rgba[:, 3] = np.where(self.active, p.alpha_max * self.strength * np.minimum(u / 0.05, 1.0), 0.0)
        m.geom_rgba[self.geom] = rgba


def rope_column(spout, n: int, fall: float, elapsed: float, speed: float, lifetime: float, radius):
    """Closed-form rope of ``n`` drops under ``spout``: (positions, radii, shown). Shared by :class:`RopeStream` and
    the replay (``trail.apply_pour_visuals``), so a recorded ``(fall, elapsed)`` redraws the same column."""
    fall, lifetime = float(fall), float(lifetime)
    v = max(float(speed), fall / lifetime)
    depth = np.arange(n) * (v * lifetime / n)
    pos = np.repeat(np.asarray(spout, float).reshape(1, 3), n, axis=0)
    pos[:, 2] -= depth
    r = radius[0] + (radius[1] - radius[0]) * depth / (v * lifetime)
    return pos, r, depth <= min(fall, v * float(elapsed))


class RopeStream:
    """Hot dog stream (HRI-81): per bottle a column that grows down from the current spout at ``speed`` and hangs to
    the landing while the bottle pours (:func:`rope_column`); all drops hidden the update it stops."""

    def __init__(self, model, data, drops: dict[str, list[int]], spouts, colors, params: SmokeParams, speed: float):
        self.model, self.data, self.p, self.speed = model, data, params, float(speed)
        self.puffs = {n: np.asarray(g, dtype=int) for n, g in drops.items() if len(g)}
        self.sources = list(self.puffs)
        self._slot = self.puffs
        self.geom = np.concatenate(list(self.puffs.values())) if self.puffs else np.zeros(0, dtype=int)
        self.spout = {n: int(spouts[n]) for n in self.sources}
        self.rgb = {n: np.asarray(colors[n], float)[:3] for n in self.sources}
        for g in self.geom:
            if model.geom_contype[g] or model.geom_conaffinity[g]:
                raise ValueError(f"Stream drop {model.geom(g).name} must not collide (contype/conaffinity 0)")
        model.geom_rbound[self.geom] = max(self.p.radius)
        self.reset()

    def reset(self) -> None:
        self.on = {n: False for n in self.sources}
        self.elapsed = {n: 0.0 for n in self.sources}
        self.fall = {n: 0.0 for n in self.sources}
        m = self.model
        for name, g in self.puffs.items():
            m.geom_pos[g] = self.data.site_xpos[self.spout[name]]
            m.geom_size[g, 0] = self.p.radius[0]
            m.geom_rgba[g, :3] = self.rgb[name]
            m.geom_rgba[g, 3] = 0.0

    def advance(self, pouring: dict[str, bool], falls: dict[str, float], dt: float) -> None:
        m, p = self.model, self.p
        for name, g in self.puffs.items():
            if pouring[name]:
                self.elapsed[name] = (self.elapsed[name] if self.on[name] else 0.0) + dt
                self.on[name], self.fall[name] = True, float(falls[name])
                pos, r, shown = rope_column(
                    self.data.site_xpos[self.spout[name]],
                    len(g),
                    self.fall[name],
                    self.elapsed[name],
                    self.speed,
                    p.lifetime,
                    p.radius,
                )
                m.geom_pos[g] = pos
                m.geom_size[g, 0] = r
                m.geom_rgba[g, 3] = np.where(shown, p.alpha_max, 0.0)
            elif self.on[name]:
                self.on[name], self.elapsed[name], self.fall[name] = False, 0.0, 0.0
                m.geom_rgba[g, 3] = 0.0

    def state(self, name: str) -> tuple[float, float, float]:
        """[pouring, fall, elapsed] of a bottle's column, the recorded row."""
        return (1.0 if self.on[name] else 0.0), self.fall[name], self.elapsed[name]

    def visible(self, name: str) -> int:
        return int(np.count_nonzero(self.model.geom_rgba[self.puffs[name], 3] > 0.0))


class PourRuleBase:
    """Tilt-triggered pouring, scenario-agnostic: ``targets`` classifies where the stream lands (a :class:`PourTargets`).

    ``bottles``: body name -> (spout site name, stream rgb, fill); ``drops``: body name -> stream geom ids; ``beads``:
    body name -> sauce bead geom ids (used with ``params.trail``). Either may be empty: the rule still runs.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        targets: PourTargets,
        bottles: dict[str, tuple[str, tuple, float]],
        drops: dict[str, list[int]] | None = None,
        beads: dict[str, list[int]] | None = None,
        params: PourParams | None = None,
    ):
        self.model, self.data, self.targets = model, data, targets
        self.p = params or PourParams()
        if self.p.flow <= 0.0:
            raise ValueError("PourParams.flow must be positive")
        self.bottles: dict[str, Bottle] = {}
        for name, (spout, rgb, fill) in bottles.items():
            fill = float(fill)
            self.bottles[name] = Bottle(
                int(model.body(name).id), int(model.site(spout).id), np.asarray(rgb, float)[:3], fill, fill
            )
        self._bottle_geoms = {}
        for name, bottle in self.bottles.items():
            bodies = {bottle.body}
            for body in range(bottle.body + 1, model.nbody):
                if int(model.body_parentid[body]) in bodies:
                    bodies.add(body)
            self._bottle_geoms[name] = set(np.flatnonzero(np.isin(model.geom_bodyid, list(bodies))).tolist())
        world_visual = (model.geom_bodyid == 0) & (model.geom_contype == 0) & (model.geom_conaffinity == 0)
        self._pass = set(np.flatnonzero(world_visual).tolist())
        spouts = {n: b.spout for n, b in self.bottles.items()}
        colors = {n: b.rgb for n, b in self.bottles.items()}
        drops = {n: list((drops or {}).get(n, [])) for n in self.bottles}
        self.stream = None
        if any(drops.values()):
            if self.p.stream_speed is None:
                bodies = {n: b.body for n, b in self.bottles.items()}
                self.stream = PourStream(model, data, drops, bodies, spouts, colors, self.p.stream)
            else:
                self.stream = RopeStream(model, data, drops, spouts, colors, self.p.stream, self.p.stream_speed)
        beads = {n: list((beads or {}).get(n, [])) for n in self.bottles}
        self.trail = None
        if self.p.trail is not None and any(beads.values()):
            self.trail = SauceTrail(model, data, beads, colors, self.p.trail, self._surface)
        self._body_index = {int(b): i for i, b in enumerate(targets.trace_roots())}
        self.landed: dict[str, float] = {}
        self.on_target: dict[str, float] = {}
        self.painted: dict[str, float] = {}
        self.events: list[PourEvent] = []
        self._geomid = np.zeros(1, dtype=np.int32)
        self._gui = None
        self._gui_time = -1.0

    @classmethod
    def for_scene(cls, model, data, sauce, params: PourParams | None = None, stream: bool = True):
        """Bind the bottles with a ``pour`` entry in the scene file, their spout sites and stream drops, and the
        container props; the rib patches come from ``sauce``. Returns a :class:`RibPourRuleBase`."""
        from cooke.kitchen.kitchen_scene import (
            PREFIX,
            load_config,
            pour_geom_names,
            spout_site_name,
        )

        objects = load_config()["objects"]
        bottles, drops = {}, {}
        for n, spec in objects.items():
            if spec["kind"] in POUR_KINDS and "pour" in spec:
                name = PREFIX + n
                bottles[name] = (spout_site_name(name), tuple(spec["pour"]["color"]), float(spec["pour"]["fill"]))
                ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g) for g in pour_geom_names(name)]
                drops[name] = [g for g in ids if g >= 0] if stream else []
        if not bottles:
            raise ValueError("No bottle with a pour entry in the scene file")
        containers = {PREFIX + n: s["kind"] for n, s in objects.items() if s["kind"] in POUR_CONTAINER_KINDS}
        return RibPourRuleBase(model, data, sauce, bottles, drops, containers, params)

    @classmethod
    def for_sandwich(cls, model, data, config: dict | None = None, params: PourParams | None = None, stream=True):
        """The sandwich's mayonnaise: the hot dog's condiment rope and bead line, landing on the bread and the
        fillings (beads anchored to each, so they ride along when the sandwich is carried); the plate tallies."""
        from cooke.kitchen.kitchen_scene import load_config

        from cooke.kitchen.kitchen_scene import PREFIX
        from cooke.kitchen.props import bottle_rgb

        config = config or load_config("sandwich")
        bottles, drops, beads = cls._condiments(model, config, stream)
        for n, spec in config["objects"].items():
            rgb = bottle_rgb(spec)
            name = PREFIX + n
            if rgb is None or mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name + "_spout") < 0:
                continue
            fill = float(spec["pour"].get("fill", 1.0)) if isinstance(spec.get("pour"), dict) else 1.0
            bottles[name] = (name + "_spout", rgb, fill)
            drops[name], beads[name] = cls._geom_ids(model, name, stream)
        if not bottles:
            raise ValueError(f"No sauce bottle that pours in {config.get('name', 'sandwich')}.yaml")
        params = params or hotdog_pour_params()
        scale = float(config.get("sauce_visual_scale", 1.0))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("sauce_visual_scale must be finite and positive")
        params = replace(params, stream=replace(params.stream, radius=tuple(r * scale for r in params.stream.radius)))
        if params.trail is not None:
            params = replace(params, trail=replace(params.trail, visual_scale_xy=scale))
        return cls(model, data, SandwichTargets(model, data, config), bottles, drops, beads, params)

    @staticmethod
    def _geom_ids(model, name: str, stream: bool) -> tuple[list[int], list[int]]:
        """(rope drop ids, sauce bead ids) built for bottle body ``name`` (none with ``stream=False``)."""
        from cooke.kitchen.condiment_props import pour_bead_names, pour_drop_names

        def ids(names):
            found = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g) for g in names]
            return [g for g in found if g >= 0] if stream else []

        return ids(pour_drop_names(name)), ids(pour_bead_names(name))

    @classmethod
    def _condiments(cls, model, config: dict, stream: bool) -> tuple[dict, dict, dict]:
        """The condiment proxies in play with a ``pour`` entry: (bottles, drops, beads) by body name."""
        from cooke.kitchen.kitchen_scene import PREFIX

        bottles, drops, beads = {}, {}, {}
        for n, spec in config["objects"].items():
            if spec["kind"] in HOTDOG_POUR_KINDS and "pour" in spec and not spec.get("removed"):
                name = PREFIX + n
                bottles[name] = (name + "_spout", tuple(spec["pour"]["color"]), float(spec["pour"]["fill"]))
                drops[name], beads[name] = cls._geom_ids(model, name, stream)
        return bottles, drops, beads

    @classmethod
    def for_hotdog(
        cls, model, data, config: dict | None = None, params: PourParams | None = None, stream=True, targets=None
    ):
        """Bind the condiment bottles with a ``pour`` entry in hotdog.yaml, their spout sites, rope drops and sauce
        beads; the bun and sausage take the line, the plate and pan tally. ``stream=False`` leaves the drop and bead
        geoms untouched (invisible), e.g. to compare physics. ``targets`` replaces the hot-dog landing classes."""
        from cooke.kitchen.kitchen_scene import load_config

        config = config or load_config("hotdog")
        bottles, drops, beads = cls._condiments(model, config, stream)
        if not bottles:
            raise ValueError(f"No condiment with a pour entry in {config.get('name', 'hotdog')}.yaml")
        targets = targets or HotdogTargets(model, data, config)
        return cls(model, data, targets, bottles, drops, beads, params or hotdog_pour_params())

    def tilt(self, name: str) -> float:
        """Degrees between the bottle axis (body +z, base -> spout) and world up."""
        z = self.data.xmat[self.bottles[name].body].reshape(3, 3)[2, 2]
        return float(np.degrees(np.arccos(np.clip(z, -1.0, 1.0))))

    def spout(self, name: str) -> np.ndarray:
        return self.data.site_xpos[self.bottles[name].spout].copy()

    def _own(self) -> np.ndarray:
        parts = [e.geom for e in (self.stream, self.trail) if e is not None]
        return np.concatenate(parts) if parts else np.zeros(0, dtype=int)

    def cast(self, name: str) -> tuple[np.ndarray | None, int]:
        """First surface straight below the spout: (point, geom) or (None, -1). All geom groups and static geoms
        count, the bottle's own body is excluded, this rule's drops and beads are hidden for the cast (``mj_ray``
        skips alpha-0 geoms) and other visual world geoms are passed through."""
        own = self._own()
        alpha = self.model.geom_rgba[own, 3].copy()
        self.model.geom_rgba[own, 3] = 0.0
        try:
            return self._ray(name, self.data.site_xpos[self.bottles[name].spout].copy())
        finally:
            self.model.geom_rgba[own, 3] = alpha

    def _ray(self, name: str, pnt: np.ndarray) -> tuple[np.ndarray | None, int]:
        b = self.bottles[name]
        for _ in range(MAX_RECASTS):
            dist = mujoco.mj_ray(self.model, self.data, pnt, DOWN, None, 1, b.body, self._geomid)
            if dist < 0:
                return None, -1
            g = int(self._geomid[0])
            hit = pnt + DOWN * dist
            if g not in self._pass and g not in self._bottle_geoms[name]:
                return hit, g
            pnt = hit + DOWN * 1e-4
        return None, -1

    def _surface(self, name: str, xy, z: float, root: int) -> tuple[np.ndarray, int] | None:
        """Where a puddle bead of ``name`` at world ``xy`` sits: the first surface under it, cast from
        ``SURFACE_PROBE`` above ``z``, if that is on the traced body ``root``; else None. Runs inside :meth:`update`,
        with the beads hidden."""
        point, geom = self._ray(name, np.array([xy[0], xy[1], z + SURFACE_PROBE]))
        if point is None:
            return None
        landing = self.targets.classify(point, geom)
        return (point, root) if landing.kind == "trace" and landing.root == root else None

    def classify(self, point: np.ndarray, geom: int) -> Landing:
        return self.targets.classify(point, geom)

    def update(self, dt: float | None = None) -> None:
        """Advance every bottle by ``dt`` seconds of simulated time (default: one physics step)."""
        p = self.p
        dt = self.model.opt.timestep if dt is None else dt
        for name, b in self.bottles.items():
            b.tilt = self.tilt(name)
            threshold = p.tilt_on_deg - (p.hysteresis_deg if b.stage is PourStage.POURING else 0.0)
            if b.remaining <= 0.0:
                self._go(name, PourStage.EMPTY)
            elif b.tilt >= threshold:
                self._go(name, PourStage.POURING)
            else:
                self._go(name, PourStage.UPRIGHT)
        pouring = {name: b.stage is PourStage.POURING for name, b in self.bottles.items()}
        hidden = None
        if any(pouring.values()):
            if self.stream is not None:
                hidden = self.model.geom_rgba[self.stream.geom, 3].copy()
                self.model.geom_rgba[self.stream.geom, 3] = 0.0
            if self.trail is not None:
                self.trail.hide()
        self._begin_landings()
        falls = {}
        for name, b in self.bottles.items():
            b.landing, b.target = None, ""
            fall, traced = 0.0, False
            if pouring[name] and dt > 0.0:
                poured = min(p.flow * dt, b.remaining)
                b.remaining = b.remaining - poured if b.remaining - poured > 1e-12 else 0.0
                b.poured += poured
                point, geom = self._ray(name, self.data.site_xpos[b.spout].copy())
                if point is None:
                    fall = p.max_fall
                else:
                    b.landing = point
                    fall = max(float(self.data.site_xpos[b.spout][2]) - float(point[2]), 0.0)
                    landing = self.targets.classify(point, geom)
                    b.target = landing.label
                    traced = self._land(name, b, landing, point, poured)
            b.off_target = 0.0 if traced else b.off_target + dt
            if self.trail is not None and (not pouring[name] or b.off_target > self.trail.p.grace):
                self.trail.lift_off(name)
            falls[name] = fall
        if hidden is not None:
            self.model.geom_rgba[self.stream.geom, 3] = hidden
        if self.stream is not None:
            self.stream.advance(pouring, falls, dt)
        if self.trail is not None:
            self.trail.update()
        self._after_landings()
        if self._gui is not None and self.data.time - self._gui_time >= 0.5:
            self._gui_time = self.data.time
            self._gui.content = self.status_text()

    def _begin_landings(self) -> None:
        """Hook: before the tick's landings (pork ribs resets its painted set)."""

    def _land(self, name: str, b: Bottle, landing: Landing, point: np.ndarray, poured: float) -> bool:
        """``poured`` landed at ``point``: a traced target takes it as sauce beads, a container tallies it. Returns
        whether the stream is on a traced target (the line's grace timer)."""
        if landing.kind == "trace":
            self.on_target[landing.label] = self.on_target.get(landing.label, 0.0) + poured
            if self.trail is not None:
                self.trail.deposit(name, point, landing.root, poured)
            return True
        if landing.kind == "container":
            self.landed[landing.label] = self.landed.get(landing.label, 0.0) + poured
        return False

    def _after_landings(self) -> None:
        """Hook: after the stream and the trail were drawn (pork ribs repaints the patches it painted)."""

    def _go(self, name: str, new: PourStage) -> None:
        b = self.bottles[name]
        if new is b.stage:
            return
        self.events.append(PourEvent(float(self.data.time), name, b.stage, new, b.remaining))
        b.stage = new

    def reset(self) -> None:
        """Refill every bottle and clear the tallies (scene reset); the stream and the bead line disappear."""
        for b in self.bottles.values():
            b.remaining, b.stage, b.tilt, b.landing, b.target, b.poured = b.fill, PourStage.UPRIGHT, 0.0, None, "", 0.0
            b.off_target = 0.0
        self.landed.clear()
        self.on_target.clear()
        self.painted.clear()
        self.events.clear()
        if self.stream is not None:
            self.stream.reset()
        if self.trail is not None:
            self.trail.reset()

    def record(self) -> np.ndarray:
        """Compact per-step row for episode logs: [stage, tilt_deg, remaining] per bottle, in YAML order."""
        row = []
        for b in self.bottles.values():
            row += [list(PourStage).index(b.stage), b.tilt, b.remaining]
        return np.array(row, dtype=float)

    def _redrawable(self) -> bool:
        """Only the rope and the bead line are closed-form enough to redraw from a row (the pork-ribs column is a
        jittered puff simulation)."""
        return isinstance(self.stream, RopeStream) or self.trail is not None

    def record_visual(self) -> dict[str, np.ndarray]:
        """Per-row visual state for replay rendering (``trail.apply_pour_visuals``), empty for the pork ribs:
        ``pour_stream`` (bottles, 3) [pouring, fall, elapsed] and ``pour_beads`` (bottles, budget, 5) [body index + 1
        (0 unused), anchor xyz in the body frame, half width a], float32."""
        if not self._redrawable():
            return {}
        names = list(self.bottles)
        stream = np.zeros((len(names), 3), dtype=np.float32)
        budget = max((len(g) for g in self.trail.beads.values()), default=0) if self.trail is not None else 0
        beads = np.zeros((len(names), budget, 5), dtype=np.float32)
        for i, name in enumerate(names):
            if isinstance(self.stream, RopeStream) and name in self.stream.puffs:
                stream[i] = self.stream.state(name)
            if self.trail is not None and name in self.trail.beads:
                beads[i] = self.trail.record(name, self._body_index, budget)
        return {"pour_stream": stream, "pour_beads": beads}

    def visual_metadata(self) -> dict | None:
        """``metadata["pour_visual"]`` of an episode: names and constants :func:`trail.apply_pour_visuals` needs, and
        the ``initial`` rows (beads trimmed to the ones laid) for the first frame. None for the pork ribs."""
        if not self._redrawable():
            return None
        m = self.model
        names = list(self.bottles)
        rope = self.stream if isinstance(self.stream, RopeStream) else None
        trail = self.trail
        rows = self.record_visual()
        laid = max((trail.used[n] for n in trail.beads), default=0) if trail is not None else 0
        return {
            "bottles": names,
            "drops": [[m.geom(int(g)).name for g in rope.puffs.get(n, [])] if rope else [] for n in names],
            "beads": [[m.geom(int(g)).name for g in trail.beads.get(n, [])] if trail else [] for n in names],
            "spouts": [m.site(self.bottles[n].spout).name for n in names],
            "bodies": [m.body(int(b)).name for b in self._body_index],
            "flatness": trail.p.flatness if trail else 0.5,
            "visual_scale_xy": trail.p.visual_scale_xy if trail else 1.0,
            "lift": trail.p.lift if trail else 0.0,
            "stream_speed": float(self.p.stream_speed or 0.0),
            "lifetime": float(self.p.stream.lifetime),
            "radius": [float(r) for r in self.p.stream.radius],
            "alpha": float(self.p.stream.alpha_max),
            "colors": [[float(v) for v in self.bottles[n].rgb] for n in names],
            "initial": {
                "pour_stream": rows["pour_stream"].tolist(),
                "pour_beads": rows["pour_beads"][:, :laid].tolist(),
            },
        }

    def snapshot(self) -> dict:
        """Bottle contents and stages, tallies and the laid beads (deep-copyable), for an episode retry checkpoint."""
        return {
            "bottles": {n: (b.remaining, b.stage.value, b.poured, b.off_target) for n, b in self.bottles.items()},
            "landed": dict(self.landed),
            "on_target": dict(self.on_target),
            "painted": dict(self.painted),
            "events": len(self.events),
            "trail": self.trail.snapshot() if self.trail is not None else None,
        }

    def restore(self, state: dict) -> None:
        """Back to a :meth:`snapshot`; the stream restarts from the spout on the next pouring update."""
        for name, (remaining, stage, poured, off_target) in state["bottles"].items():
            b = self.bottles[name]
            b.remaining, b.stage, b.poured, b.off_target = remaining, PourStage(stage), poured, off_target
            b.landing, b.target = None, ""
        self.landed, self.on_target, self.painted = (dict(state[k]) for k in ("landed", "on_target", "painted"))
        del self.events[state["events"] :]
        if self.stream is not None:
            self.stream.reset()
        if self.trail is not None and state.get("trail") is not None:
            self.trail.restore(state["trail"])

    def visible(self, name: str) -> int:
        """Number of stream drops of this bottle currently visible (alpha > 0)."""
        if self.stream is None or name not in self.stream._slot:
            return 0
        return self.stream.visible(name)

    def summary(self) -> dict:
        out = {
            name: {
                "stage": b.stage.value,
                "tilt_deg": round(b.tilt, 1),
                "remaining": round(b.remaining, 4),
                "poured": round(b.poured, 4),
                "target": b.target,
                "landing": None if b.landing is None else [round(float(v), 4) for v in b.landing],
                "drops_visible": self.visible(name),
            }
            for name, b in self.bottles.items()
        }
        out["painted"] = {k: round(v, 3) for k, v in self.painted.items()}
        out["landed"] = {k: round(v, 4) for k, v in self.landed.items()}
        if self.trail is not None:
            out["on_target"] = {k: round(v, 6) for k, v in self.on_target.items()}
            out["trail"] = {n: self.trail.summary(n) for n in self.trail.beads}
        out["n_events"] = len(self.events)
        return out

    def status_text(self) -> str:
        lines = []
        for name, b in self.bottles.items():
            where = f" -> {b.target}" if b.target else ""
            beads = f", {self.trail.used[name]} beads" if self.trail is not None and name in self.trail.used else ""
            lines.append(
                f"{name.removeprefix('prop_')}: **{b.stage.value}**, remaining {b.remaining / max(b.fill, 1e-9):.0%}, "
                f"tilt {b.tilt:.0f} deg{where}{beads}"
            )
        return "\n\n".join(lines)

    def attach_viewer(self, viewer) -> None:
        """Viser: republish the target colours (pork ribs), the stream drops and the sauce beads, and show a readout.

        The pork-ribs puff column goes through ``watch_geom_puffs`` (per-drop alpha); the hot dog's opaque rope and bead
        line each go as one batched mesh node (``watch_geom_batch``), so a moving rope costs one array per sync."""
        watched = self.targets.watched_geoms()
        if watched:
            viewer.watch_geom_colors(watched)
        if isinstance(self.stream, RopeStream):
            viewer.watch_geom_batch(self.stream.geom, "pour_drops")
        elif self.stream is not None:
            viewer.watch_geom_puffs(self.stream.geom)
        if self.trail is not None:
            viewer.watch_geom_batch(self.trail.geom, "sauce_beads")
        with viewer.server.gui.add_folder("Pouring (rule-based)", expand_by_default=True):
            self._gui = viewer.server.gui.add_markdown(self.status_text())
        self._gui_time = float(self.data.time)


class RibPourRuleBase(PourRuleBase):
    """Pork ribs (HRI-71): the rib patch under the stream takes the bottle's colour through ``sauce.deposit``."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        sauce,
        bottles: dict[str, tuple[str, tuple, float]],
        drops: dict[str, list[int]] | None = None,
        containers: dict[str, str] | None = None,
        params: PourParams | None = None,
    ):
        """``bottles``: body name -> (spout site name, stream rgb, fill); ``drops``: body name -> stream geom ids;
        ``containers``: body name -> kind of the props a pour is tallied into."""
        self.sauce = sauce
        targets = RibTargets(model, data, sauce, containers)
        self.patch_of_geom, self.racks, self.containers = targets.patch_of_geom, targets.racks, targets.containers
        super().__init__(model, data, targets, bottles, drops, None, params)
        self._painted_now: set[tuple[str, int]] = set()
        self._was_current = None

    def _begin_landings(self) -> None:
        self._painted_now, self._was_current = set(), None

    def _land(self, name: str, b: Bottle, landing: Landing, point: np.ndarray, poured: float) -> bool:
        if landing.patch is None:
            return super()._land(name, b, landing, point, poured)
        if self._was_current is None:
            self._was_current = self.sauce.colors_current()
        added = self.sauce.deposit(*landing.patch, self.p.level_rate * poured / self.p.flow, b.rgb)
        self.painted[landing.label] = self.painted.get(landing.label, 0.0) + added
        if added > 0.0:
            self._painted_now.add(landing.patch)
        return False

    def _after_landings(self) -> None:
        if self._painted_now:
            self.sauce.apply_patch_colors(sorted(self._painted_now), bool(self._was_current))
