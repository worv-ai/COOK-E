"""Scoop a spread (peanut butter, jam, cream cheese) with a spoon or a butter knife and spread it on bread (visual).

Build time (:func:`add_spread`, called by the prop builders for every Objaverse/custom prop):

- a **container**: a prop whose meta.json gives its ``interior`` (custom/sauce_bowl/*, custom/spread_jar/*) and that has
  a spread, from the layout entry ``spread: {kind: peanut_butter, fill: 0.7}`` or, for a jar, its meta.json default.
  It gets a visual cylinder ``<body>_spread_fill`` (the spread's surface; a thin disc in a flared bowl, the whole
  column in a straight jar) and its numbers in ``<body>_spread_container`` (custom numeric: floor and top height and
  radius, fill, kind);
- a **tool**: a prop whose meta.json has ``spread_tool`` (custom/spoon/teaspoon, custom/spreader/butter_knife) gets the
  site ``<body>_spread_tip`` (the scooping / spreading point, its size the reach) and a hidden dollop
  ``<body>_spread_load`` there; a ``preload`` kind (the canape piping bag) starts it loaded with that spread, and it
  never runs out;
- a **bread slice** (custom/bread/*), or a prop whose meta.json has ``spread_target`` (the canape bases: cracker,
  cucumber slice), gets ``DABS`` hidden flat dabs ``<body>_spread_dab<k>`` and its half size in
  ``<body>_spread_bread``.

Run time (:class:`SpreadEffect`, stepped by fixture_functions.FixtureFunctions like a fixture, name ``spread``):

- a tool tip inside a container's spread (below its surface, inside its wall) loads the tool with that spread
  (``LOAD_RATE`` per second, up to a full load) and lowers the container's level (``LEVEL_PER_LOAD`` of the fill per
  full load); a loaded tool shows a dollop at its tip, sized by its load. A tool keeps one kind until it is empty.
- a loaded tip moving over the face of a bread slice that faces up (within ``DAB_SPACING`` of no earlier dab) leaves a
  dab of its spread there and spends ``LOAD_PER_DAB``; the dabs ride on the slice. When a slice has used its dabs, more
  passes add nothing.
- the levels, loads and dabs are part of the recorded ``fixtures`` row (:func:`apply_spread` redraws them on a render
  model), and a scene reset restores the starting fills.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

KINDS = {
    "peanut_butter": (0.60, 0.38, 0.17, 1.0),
    "strawberry_jam": (0.60, 0.05, 0.10, 1.0),
    "blueberry_jam": (0.22, 0.10, 0.32, 1.0),
    "cream_cheese": (0.97, 0.95, 0.90, 1.0),
    "butter": (0.98, 0.88, 0.50, 1.0),
    "chocolate": (0.30, 0.16, 0.08, 1.0),
}
KIND_NAMES = tuple(KINDS)
DABS = 40
DAB_SIZE = (0.0125, 0.0125, 0.0011)
DAB_SPACING = 0.009
LOAD_RATE = 1.5
LEVEL_PER_LOAD = 0.06
LOAD_PER_DAB = 0.07
DISC = 0.0006
FILL_SHOWN_STEP = 0.01
_CONTAINER = re.compile(r"^(?P<body>.+)_spread_container$")
_BREAD = re.compile(r"^(?P<body>.+)_spread_bread$")
_TIP = re.compile(r"^(?P<body>.+)_spread_tip$")
_PRELOAD = re.compile(r"^(?P<body>.+)_spread_preload$")


def _meta(asset: str) -> dict:
    from cooke.kitchen.objaverse_objects import objaverse_model_path

    try:
        return json.loads((objaverse_model_path(asset).parent / "meta.json").read_text())
    except (OSError, ValueError, FileNotFoundError):
        return {}


def _numeric(scene: ET.Element, name: str, values) -> None:
    custom = scene.find("custom")
    if custom is None:
        custom = ET.SubElement(scene, "custom")
    ET.SubElement(custom, "numeric", name=name, data=" ".join(f"{float(v):.6g}" for v in values))


def _fmt(values) -> str:
    return " ".join(f"{float(v):.6g}" for v in values)


def fill_geometry(interior, level: float) -> tuple[list, list]:
    """(size, pos) of a container's fill cylinder at ``level`` (0..1 of the inside's depth)."""
    floor_z, top_z, floor_r, top_r = interior
    surface = floor_z + max(level, 0.0) * (top_z - floor_z)
    if abs(top_r - floor_r) < 1e-6:
        half = max((surface - floor_z) / 2, 1e-4)
        return [floor_r, half, 0.0], [0.0, 0.0, floor_z + half]
    below = max(surface - 2 * DISC, floor_z)
    radius = floor_r + (top_r - floor_r) * (below - floor_z) / max(top_z - floor_z, 1e-6)
    return [max(radius, 1e-3), DISC, 0.0], [0.0, 0.0, max(surface - DISC, floor_z + DISC)]


def add_spread(scene: ET.Element, body: ET.Element, spec: dict, asset: str) -> None:
    """Give a built prop its spread parts (a container's fill, a tool's tip and dollop, a bread slice's dabs)."""
    meta = _meta(asset)
    if not meta:
        return
    name, scale = body.get("name"), float(spec.get("scale", 1.0))
    spread = spec.get("spread", meta.get("spread"))
    if spread and meta.get("interior"):
        kind = spread["kind"] if isinstance(spread, dict) else str(spread)
        fill = float(spread.get("fill", 0.7)) if isinstance(spread, dict) else 0.7
        if kind not in KINDS:
            raise ValueError(f"{name}: spread kind {kind!r} is not one of {', '.join(KINDS)}")
        inside = meta["interior"]
        interior = [scale * float(inside[k]) for k in ("floor_z", "top_z", "floor_r", "top_r")]
        size, pos = fill_geometry(interior, fill)
        ET.SubElement(
            body, "geom", name=f"{name}_spread_fill", type="cylinder", size=_fmt(size[:2]), pos=_fmt(pos),
            rgba=_fmt(KINDS[kind]), contype="0", conaffinity="0", group="1", density="0",
        )  # fmt: skip
        _numeric(scene, f"{name}_spread_container", [*interior, fill, KIND_NAMES.index(kind)])
    tool = meta.get("spread_tool")
    if tool:
        tip = [scale * float(v) for v in tool["tip"]]
        reach = scale * float(tool.get("radius", 0.015))
        ET.SubElement(
            body, "site", name=f"{name}_spread_tip", pos=_fmt(tip), size=f"{reach:.4g}", rgba="0 0 0 0", group="5"
        )
        ET.SubElement(
            body, "geom", name=f"{name}_spread_load", type="ellipsoid", size=_fmt([0.009, 0.007, 0.004]),
            pos=_fmt([tip[0], tip[1], tip[2] + 0.002]), rgba="1 1 1 0", contype="0", conaffinity="0", group="1",
            density="0",
        )  # fmt: skip
    if tool and tool.get("preload"):
        kind = str(tool["preload"])
        if kind not in KINDS:
            raise ValueError(f"{name}: preload {kind!r} is not one of {', '.join(KINDS)}")
        _numeric(scene, f"{name}_spread_preload", [KIND_NAMES.index(kind)])
    if spec.get("cream_extrusion"):
        from .cream_extrusion import add_cream

        if tool:
            add_cream(scene, body, tool=True)
            return
        bbox = next(g for g in body.iter("geom") if (g.get("name") or "").endswith("reg_bbox"))
        add_cream(scene, body, [float(v) for v in bbox.get("size").split()],
                  disc=asset.startswith("custom/cucumber/"))
        return
    if asset.startswith("custom/bread/") or meta.get("spread_target"):
        bbox = next((g for g in body.iter("geom") if (g.get("name") or "").endswith("reg_bbox")), None)
        if bbox is None:
            return
        half = [float(v) for v in bbox.get("size").split()]
        _numeric(scene, f"{name}_spread_bread", half)
        for k in range(DABS):
            ET.SubElement(
                body, "geom", name=f"{name}_spread_dab{k}", type="ellipsoid", size=_fmt(DAB_SIZE), pos="0 0 0",
                rgba="1 1 1 0", contype="0", conaffinity="0", group="1", density="0",
            )  # fmt: skip


def present(model) -> bool:
    return any(
        _CONTAINER.match(model.numeric(i).name or "") or _BREAD.match(model.numeric(i).name or "")
        for i in range(model.nnumeric)
    ) or any(_TIP.match(model.site(i).name or "") for i in range(model.nsite))


def _id(model, kind, name) -> int:
    return mujoco.mj_name2id(model, kind, name)


class SpreadEffect:
    """Scooping and spreading, stepped by FixtureFunctions like one of its fixtures (see the module docstring)."""

    name, category = "spread", "spread"

    def __init__(self, model, data, containers, tools, breads):
        from .cream_extrusion import CreamExtrusion

        self.model, self.data = model, data
        self.containers, self.tools, self.breads = containers, tools, breads
        self.cream = CreamExtrusion(model, data)
        keys = [f"{c['name']}_level" for c in containers]
        keys += [f"{t['name']}_{k}" for t in tools for k in ("load", "kind")]
        keys += [
            f"{b['name']}_dab{k}_{v}" for b in breads for k in range(len(b["geoms"])) for v in ("kind", "x", "y", "z")
        ]
        self.numeric_keys = tuple(keys) + self.cream.numeric_keys
        self.viewer = None
        self.reset()

    @classmethod
    def from_model(cls, model, data) -> "SpreadEffect | None":
        O = mujoco.mjtObj
        containers, tools, breads = [], [], []
        for i in range(model.nnumeric):
            name = model.numeric(i).name or ""
            values = model.numeric(i).data
            if (m := _CONTAINER.match(name)) is not None:
                body = _id(model, O.mjOBJ_BODY, m["body"])
                geom = _id(model, O.mjOBJ_GEOM, f"{m['body']}_spread_fill")
                if body >= 0 and geom >= 0:
                    containers.append(
                        dict(name=m["body"], body=body, geom=geom, interior=[float(v) for v in values[:4]],
                             fill=float(values[4]), kind=int(values[5]))
                    )  # fmt: skip
            elif (m := _BREAD.match(name)) is not None:
                body = _id(model, O.mjOBJ_BODY, m["body"])
                geoms = [_id(model, O.mjOBJ_GEOM, f"{m['body']}_spread_dab{k}") for k in range(DABS)]
                if body >= 0 and min(geoms) >= 0:
                    breads.append(dict(name=m["body"], body=body, half=[float(v) for v in values[:3]], geoms=geoms))
        for s in range(model.nsite):
            if (m := _TIP.match(model.site(s).name or "")) is not None:
                geom = _id(model, O.mjOBJ_GEOM, f"{m['body']}_spread_load")
                if geom >= 0:
                    tools.append(
                        dict(name=m["body"], site=s, geom=geom, reach=float(model.site_size[s, 0]),
                             size=model.geom_size[geom].copy(), body=int(model.site_bodyid[s]))
                    )  # fmt: skip
        preload = {}
        for i in range(model.nnumeric):
            if (m := _PRELOAD.match(model.numeric(i).name or "")) is not None:
                preload[m["body"]] = int(model.numeric(i).data[0])
        for t in tools:
            t["preload"] = preload.get(t["name"], -1)
        volumetric = any((model.numeric(i).name or "").endswith("_cream_tool") for i in range(model.nnumeric))
        if not tools or not (volumetric or containers or (breads and any(t["preload"] >= 0 for t in tools))):
            return None
        moving = [c["geom"] for c in containers] + [t["geom"] for t in tools] + [g for b in breads for g in b["geoms"]]
        model.geom_sameframe[moving] = 0
        return cls(model, data, containers, tools, breads)

    def reset(self) -> None:
        self.cream.reset()
        for c in self.containers:
            c["level"], c["shown"] = c["fill"], None
        for t in self.tools:
            t["load"], t["kind"] = (1.0, t["preload"]) if t.get("preload", -1) >= 0 else (0.0, -1)
        for b in self.breads:
            b["dabs"] = np.zeros((len(b["geoms"]), 4))
            b["dabs"][:, 0] = -1
            b["used"] = 0
        self._apply(all_dabs=True)

    def update(self, dt: float) -> None:
        self.cream.update(dt)
        data = self.data
        changed = []
        for tool in self.tools:
            if any(t["name"] == tool["name"] for t in self.cream.tools):
                continue
            tip = data.site_xpos[tool["site"]]
            if tool["load"] < 1.0:
                for c in self.containers:
                    if c["level"] <= 0 or (tool["load"] > 0 and tool["kind"] != c["kind"]):
                        continue
                    local = data.xmat[c["body"]].reshape(3, 3).T @ (tip - data.xpos[c["body"]])
                    floor_z, top_z, floor_r, top_r = c["interior"]
                    surface = floor_z + c["level"] * (top_z - floor_z)
                    if not floor_z - 0.01 <= local[2] <= surface + 0.003:
                        continue
                    wall = floor_r + (top_r - floor_r) * np.clip(
                        (local[2] - floor_z) / max(top_z - floor_z, 1e-6), 0, 1
                    )
                    if math.hypot(local[0], local[1]) > wall + 0.003:
                        continue
                    take = min(LOAD_RATE * dt, 1.0 - tool["load"])
                    tool["load"] += take
                    tool["kind"] = c["kind"]
                    c["level"] = max(0.0, c["level"] - take * LEVEL_PER_LOAD)
                    break
            if tool["load"] <= 0:
                continue
            for b in self.breads:
                if b["used"] >= len(b["geoms"]):
                    continue
                rotation = data.xmat[b["body"]].reshape(3, 3)
                local = rotation.T @ (tip - data.xpos[b["body"]])
                hx, hy, hz = b["half"]
                if abs(local[0]) > 0.95 * hx or abs(local[1]) > 0.95 * hy:
                    continue
                side = 1.0 if rotation[2, 2] >= 0 else -1.0
                height = side * local[2]
                if not hz - 0.004 <= height <= hz + max(tool["reach"], 0.008):
                    continue
                dabs = b["dabs"][: b["used"]]
                same_face = dabs[np.sign(dabs[:, 3]) == side] if len(dabs) else dabs
                if (
                    len(same_face)
                    and np.min(np.hypot(same_face[:, 1] - local[0], same_face[:, 2] - local[1])) < DAB_SPACING
                ):
                    continue
                b["dabs"][b["used"]] = (tool["kind"], local[0], local[1], side * (hz + 0.0006))
                changed.append((b, b["used"]))
                b["used"] += 1
                if tool.get("preload", -1) < 0:
                    tool["load"] = max(0.0, tool["load"] - LOAD_PER_DAB)
                if tool["load"] <= 0:
                    tool["kind"] = -1
                break
        self._apply(changed)

    def state(self) -> dict:
        return dict(
            containers={
                c["name"]: dict(kind=KIND_NAMES[c["kind"]], level=round(c["level"], 3)) for c in self.containers
            },
            tools={t["name"]: dict(kind=KIND_NAMES[t["kind"]] if t["kind"] >= 0 else None, load=round(t["load"], 2))
                   for t in self.tools},  # fmt: skip
            breads={b["name"]: int(b["used"]) for b in self.breads},
            cream=self.cream.state(),
        )

    def numeric(self) -> list[float]:
        out = [c["level"] for c in self.containers]
        out += [v for t in self.tools for v in (t["load"], float(t["kind"]))]
        out += [float(v) for b in self.breads for v in b["dabs"].ravel()]
        return out + self.cream.numeric()

    def summary(self) -> str:
        parts = [f"{c['name'].removeprefix('prop_')} {KIND_NAMES[c['kind']].replace('_', ' ')} {c['level']:.0%}"
                 for c in self.containers]  # fmt: skip
        parts += [f"{t['name'].removeprefix('prop_')} {KIND_NAMES[t['kind']].replace('_', ' ')} {t['load']:.0%}"
                  for t in self.tools if t["load"] > 0]  # fmt: skip
        parts += [f"{b['name'].removeprefix('prop_')} {b['used']} dabs" for b in self.breads if b["used"]]
        return ", ".join(parts)

    def attach_viewer(self, viewer) -> None:
        self.viewer = viewer
        geoms = [t["geom"] for t in self.tools] + [g for b in self.breads for g in b["geoms"]]
        if geoms and hasattr(viewer, "watch_geom_puffs"):
            viewer.watch_geom_puffs(geoms)
        for c in self.containers:
            c["shown"] = None
        self._apply()

    def _apply(self, changed=(), all_dabs: bool = False) -> None:
        model = self.model
        for t in self.tools:
            g = t["geom"]
            if any(ct["name"] == t["name"] for ct in self.cream.tools):
                model.geom_rgba[g, 3] = 0.0
                continue
            if t["load"] > 0:
                model.geom_size[g] = t["size"] * (0.4 + 0.6 * math.sqrt(t["load"]))
                model.geom_rgba[g] = KINDS[KIND_NAMES[t["kind"]]]
            else:
                model.geom_rgba[g, 3] = 0.0
        dabs = [(b, k) for b in self.breads for k in range(len(b["geoms"]))] if all_dabs else changed
        for b, k in dabs:
            kind, x, y, z = b["dabs"][k]
            g = b["geoms"][k]
            if kind < 0:
                model.geom_rgba[g, 3] = 0.0
            else:
                model.geom_pos[g] = (x, y, z)
                model.geom_rgba[g] = KINDS[KIND_NAMES[int(kind)]]
        resend = []
        for c in self.containers:
            size, pos = fill_geometry(c["interior"], c["level"])
            model.geom_size[c["geom"], :2] = size[:2]
            model.geom_pos[c["geom"]] = pos
            model.geom_rgba[c["geom"], 3] = 1.0 if c["level"] > 0.002 else 0.0
            if c["shown"] is None or abs(c["shown"] - c["level"]) >= FILL_SHOWN_STEP:
                c["shown"] = c["level"]
                resend.append(c["geom"])
        if resend and self.viewer is not None:
            from cooke.kitchen.effects.toast import _send

            _send(self.viewer, resend)


def apply_spread(model, meta: dict, values: dict, cache: dict) -> None:
    """Put recorded spread state (``{state key: value}``) back on a render model (fixture_functions)."""
    entries = cache.get("spread")
    if entries is None:
        effect = SpreadEffect.from_model(model, mujoco.MjData(model))
        entries = cache["spread"] = effect
    effect = entries
    if effect is None:
        return
    prefix = meta.get("spread_prefix", "spread.")
    for c in effect.containers:
        c["level"] = float(values.get(f"{prefix}{c['name']}_level", c["fill"]))
    for t in effect.tools:
        t["load"] = float(values.get(f"{prefix}{t['name']}_load", 0.0))
        t["kind"] = int(values.get(f"{prefix}{t['name']}_kind", -1))
    for b in effect.breads:
        for k in range(len(b["geoms"])):
            b["dabs"][k] = [float(values.get(f"{prefix}{b['name']}_dab{k}_{v}", -1.0 if v == "kind" else 0.0))
                            for v in ("kind", "x", "y", "z")]  # fmt: skip
    effect._apply(all_dabs=True)
    effect.cream.restore(values, prefix)
