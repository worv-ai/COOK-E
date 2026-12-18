"""Cut a whole Objaverse tomato (or cucumber) into slices with a knife on a cutting board (a pose swap like sandwich's
TomatoCut). What a whole cuts into comes from :data:`WHOLES` (cooke_sandwich_v9-2 added the cucumber; tomatoes unchanged).

Build time (:func:`add_cut` and :func:`mark`, called by kitchen.props for the layout's Objaverse props):

- a **whole** (an Objaverse ``tomato/*`` prop, unless its layout entry says ``cut: false``) gets ``CUT_SLICES`` slice
  bodies ``<body>_cut<k>`` built from RoboCasa's lightwheel tomato slices, scaled to ``SLICE_WIDTH`` of the tomato's
  width and parked under the floor like the proxy slice (kitchen.props.park: gravity-compensated, no contacts), and
  ``<body>_cut_whole`` (custom numeric: the number of slices);
- a **knife** (Objaverse ``knife/*``) gets ``<body>_cut_tool``; its thin collision hulls are the blade (the rule of
  kitchen.props.name_blade, applied to the compiled model);
- a **board** (``cutting_board/*`` and the scenario's own cutting board) gets ``<body>_cut_board``.

Run time (:class:`CutEffect`, stepped by fixture_functions.FixtureFunctions like a fixture, name ``cut``): while a
blade touches a whole tomato that rests on a board and the knife moves (``MIN_SPEED``, a saw stroke, not a knife lying
against it), the contact time adds up; at ``CUT_SECONDS`` the tomato is cut: the slices lie in a row on the board where
it stood and the whole goes under the floor. Only qpos, qvel and contact / gravity flags change, so a recording replays
the swap from qpos alone; :meth:`CutEffect.reset` (a scene reset) puts the whole back in play and parks the slices.
"""

from __future__ import annotations

from fnmatch import fnmatch
import math
import re
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

CUT_SLICES = 3
SLICE_ASSETS = ("lightwheel/tomato_slice/TomatoSlice001", "lightwheel/tomato_slice/TomatoSlice002",
                "lightwheel/tomato_slice/TomatoSlice006")  # fmt: skip
SLICE_WIDTH = 0.9
SLICE_MASS = 0.015
SLICE_SOLREF, SLICE_SOLIMP = "0.004 1", "0.95 0.99 0.001"
CUCUMBER = dict(slices=("custom/cucumber/slice",), count=5, width=0.9, mass=0.006, rolling=0.02)
WHOLES = {
    "tomato/*": dict(slices=SLICE_ASSETS, count=CUT_SLICES, width=SLICE_WIDTH, mass=SLICE_MASS),
    "cucumber/*": CUCUMBER,
    "aigen/cucumber/*": CUCUMBER,
}
WHOLE_ASSETS = tuple(WHOLES)
TOOL_ASSETS = ("knife/*",)
BOARD_ASSETS = ("cutting_board/*",)
CUT_SECONDS = 2.0
MIN_SPEED = 0.005
SLICE_GAP = 0.004
_WHOLE = re.compile(r"^(?P<body>.+)_cut_whole$")
_TOOL = re.compile(r"^(?P<body>.+)_cut_tool$")
_BOARD = re.compile(r"^(?P<body>.+)_cut_board$")


def _numeric(scene: ET.Element, name: str, values) -> None:
    custom = scene.find("custom")
    if custom is None:
        custom = ET.SubElement(scene, "custom")
    ET.SubElement(custom, "numeric", name=name, data=" ".join(f"{float(v):.6g}" for v in values))


def mark(scene: ET.Element, body: ET.Element, asset: str) -> None:
    """Mark a built knife or board body for the cut (nothing for other assets)."""
    if any(fnmatch(asset, p) for p in TOOL_ASSETS):
        _numeric(scene, f"{body.get('name')}_cut_tool", [1])
    elif any(fnmatch(asset, p) for p in BOARD_ASSETS):
        _numeric(scene, f"{body.get('name')}_cut_board", [1])


def mark_board(scene: ET.Element, body: ET.Element) -> None:
    _numeric(scene, f"{body.get('name')}_cut_board", [1])


def cuttable(spec: dict) -> bool:
    asset = str(spec.get("asset") or "")
    return (
        any(fnmatch(asset, p) for p in WHOLE_ASSETS)
        and spec.get("cut", True) is not False
        and not spec.get("fixed")
        and not spec.get("removed")
        and not spec.get("parked")
    )


def slice_names(body_name: str, n: int = CUT_SLICES) -> list[str]:
    return [f"{body_name}_cut{k}" for k in range(n)]


def whole_rule(asset: str) -> dict | None:
    """The :data:`WHOLES` entry of a whole's asset, or None."""
    return next((rule for pattern, rule in WHOLES.items() if fnmatch(asset, pattern)), None)


def slice_count(model, body_name: str) -> int:
    """How many slices the built whole ``body_name`` cuts into (its ``<body>_cut_whole`` numeric); 0 if none."""
    i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, f"{body_name}_cut_whole")
    return int(model.numeric_data[model.numeric_adr[i]]) if i >= 0 else 0


def add_cut(scene: ET.Element, body: ET.Element, spec: dict, low, high, surface_height: float) -> list[ET.Element]:
    """Give a whole (``cuttable(spec)``: a tomato, a cucumber) its parked slices and its marker; returns the slice
    bodies."""
    if not cuttable(spec):
        return []
    from cooke.kitchen.objaverse_objects import insert_objaverse_body, prepare_objaverse_object
    from cooke.kitchen.props import PARK_DEPTH, park

    name = body.get("name")
    rule = whole_rule(str(spec.get("asset") or ""))
    if rule.get("rolling"):
        for geom in body.iter("geom"):
            if geom.get("group") == "3":
                friction = (geom.get("friction") or "1 .005 .0001").split()
                geom.set("condim", "6")
                geom.set("friction", f"{friction[0]} {friction[1]} {rule['rolling']:g}")
    width = float(min(np.asarray(high[:2]) - np.asarray(low[:2])))
    xy = [float(v) for v in spec["xy"]]
    out = []
    for k, slice_name in enumerate(slice_names(name, rule["count"])):
        asset = rule["slices"][k % len(rule["slices"])]
        _, lo1, hi1 = prepare_objaverse_object(asset, scale=1.0, mass=rule["mass"], prefix=f"{slice_name}_")
        scale = rule["width"] * width / float(max(np.asarray(hi1[:2]) - np.asarray(lo1[:2])))
        source, lo, _ = prepare_objaverse_object(asset, scale=scale, mass=rule["mass"], prefix=f"{slice_name}_")
        pos = [xy[0], xy[1] + 0.1 * k, surface_height - PARK_DEPTH - 0.004 - float(lo[2])]
        sl = insert_objaverse_body(scene, source, slice_name, pos)
        for geom in sl.iter("geom"):
            if geom.get("group") == "3":
                geom.set("solref", SLICE_SOLREF)
                geom.set("solimp", SLICE_SOLIMP)
        park(sl)
        out.append(sl)
    _numeric(scene, f"{name}_cut_whole", [rule["count"]])
    return out


def present(model) -> bool:
    return any(_WHOLE.match(model.numeric(i).name or "") for i in range(model.nnumeric))


def _tree(model, root: int) -> np.ndarray:
    return np.flatnonzero(model.body_rootid == root)


def _collision(model, root: int) -> np.ndarray:
    """The geoms of ``root``'s tree that collide now (as authored, for a prop in play)."""
    geoms = np.flatnonzero(model.body_rootid[model.geom_bodyid] == root)
    return geoms[(model.geom_contype[geoms] != 0) | (model.geom_conaffinity[geoms] != 0)]


def _parked_collision(model, root: int) -> np.ndarray:
    """A parked Objaverse prop's collision hulls (group 3; kitchen.props.park zeroed their bits)."""
    geoms = np.flatnonzero(model.body_rootid[model.geom_bodyid] == root)
    return geoms[model.geom_group[geoms] == 3]


def _blade(model, root: int) -> np.ndarray:
    """A knife's blade: its collision hulls at most BLADE_THICKNESS_RATIO as thick as the thickest (kitchen.props)."""
    from cooke.kitchen.props import BLADE_THICKNESS_RATIO

    geoms = [g for g in np.flatnonzero(model.body_rootid[model.geom_bodyid] == root) if model.geom_contype[g]]
    thickness = {}
    for g in geoms:
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[g]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            v = model.mesh_vert[start : start + count]
            thickness[g] = float((v.max(axis=0) - v.min(axis=0)).min())
        else:
            thickness[g] = 2.0 * float(model.geom_size[g][model.geom_size[g] > 0].min())
    if not thickness:
        return np.zeros(0, dtype=int)
    thickest = max(thickness.values())
    return np.array([g for g, t in thickness.items() if t <= BLADE_THICKNESS_RATIO * thickest] or geoms, dtype=int)


def _freebody(model, body: int) -> dict:
    """A free prop's body id, its body tree and its free joint's qpos / dof addresses."""
    joint = int(model.body_jntadr[body])
    return dict(
        body=body, tree=_tree(model, body), qadr=int(model.jnt_qposadr[joint]), vadr=int(model.jnt_dofadr[joint])
    )


class CutEffect:
    """Cutting whole tomatoes and cucumbers, stepped by FixtureFunctions like one of its fixtures (see the module
    docstring)."""

    name, category = "cut", "cut"

    def __init__(self, model, data, wholes, tools, boards):
        self.model, self.data = model, data
        self.wholes, self.tools, self.boards = wholes, tools, boards
        n = model.ngeom
        self.geom_whole = np.full(n, -1, dtype=int)
        for i, w in enumerate(wholes):
            self.geom_whole[w["geoms"]] = i
        self.geom_blade = np.full(n, -1, dtype=int)
        for i, t in enumerate(tools):
            self.geom_blade[t["blade"]] = i
        self.numeric_keys = tuple(f"{w['name']}_{k}" for w in wholes for k in ("cut", "contact_s"))
        self.reset()

    @classmethod
    def from_model(cls, model, data) -> "CutEffect | None":
        O = mujoco.mjtObj
        wholes, tools, boards = [], [], []
        for i in range(model.nnumeric):
            name = model.numeric(i).name or ""
            if (m := _WHOLE.match(name)) is not None:
                body = mujoco.mj_name2id(model, O.mjOBJ_BODY, m["body"])
                names = slice_names(m["body"], int(model.numeric(i).data[0]))
                slices = [mujoco.mj_name2id(model, O.mjOBJ_BODY, s) for s in names]
                if body < 0 or min(slices, default=-1) < 0:
                    continue
                geoms = _collision(model, body)
                whole = dict(name=m["body"], geoms=geoms, contype=model.geom_contype[geoms].copy())
                whole.update(conaffinity=model.geom_conaffinity[geoms].copy(), **_freebody(model, body))
                whole["slices"] = [dict(geoms=_parked_collision(model, s), **_freebody(model, s)) for s in slices]
                wholes.append(whole)
            elif (m := _TOOL.match(name)) is not None:
                body = mujoco.mj_name2id(model, O.mjOBJ_BODY, m["body"])
                if body >= 0:
                    tools.append(dict(name=m["body"], body=body, blade=_blade(model, body)))
            elif (m := _BOARD.match(name)) is not None:
                body = mujoco.mj_name2id(model, O.mjOBJ_BODY, m["body"])
                if body >= 0:
                    boards.append(body)
        if not wholes:
            return None
        return cls(model, data, wholes, tools, boards)

    def _activate(self, tree, geoms, active: bool, contype=1, conaffinity=1) -> None:
        flag = 1 if active else 0
        self.model.body_gravcomp[tree] = 0.0 if active else 1.0
        self.model.geom_contype[geoms] = contype if active else 0
        self.model.geom_conaffinity[geoms] = conaffinity if active else 0
        self.model.body_contype[tree] = flag
        self.model.body_conaffinity[tree] = flag

    def apply(self, i: int, cut: bool) -> None:
        """Set whole ``i``'s and its slices' flags for a cut state (no poses written)."""
        w = self.wholes[i]
        self._activate(w["tree"], w["geoms"], not cut, w["contype"], w["conaffinity"])
        for s in w["slices"]:
            self._activate(s["tree"], s["geoms"], cut)

    def swap(self, i: int) -> None:
        """Cut whole ``i``: its slices in a row on the board where it stands, the whole under the floor."""
        from cooke.kitchen.props import geom_points

        m, d, w = self.model, self.data, self.wholes[i]
        pts = geom_points(m, d, w["geoms"])
        centre, bottom = pts.mean(axis=0), float(pts[:, 2].min())
        board = self._board_under(i)
        axis = d.xmat[board].reshape(3, 3)[:, 0] if board is not None else np.array([1.0, 0.0, 0.0])
        axis = np.array([axis[0], axis[1], 0.0]) / max(math.hypot(axis[0], axis[1]), 1e-9)
        yaw = math.atan2(axis[1], axis[0])
        quat = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        n = len(w["slices"])
        for k, s in enumerate(w["slices"]):
            sp = geom_points(m, d, s["geoms"]) - d.xpos[s["body"]]
            width = float(max(sp[:, 0].max() - sp[:, 0].min(), sp[:, 1].max() - sp[:, 1].min()))
            offset = (k - (n - 1) / 2) * (width + SLICE_GAP)
            pos = centre + axis * offset
            pos[2] = bottom + 0.0005 - float(sp[:, 2].min())
            d.qpos[s["qadr"] : s["qadr"] + 7] = [*pos, *quat]
            d.qvel[s["vadr"] : s["vadr"] + 6] = 0.0
        q0 = m.qpos0[w["qadr"] : w["qadr"] + 7].copy()
        q0[2] -= 1.6
        d.qpos[w["qadr"] : w["qadr"] + 7] = q0
        d.qvel[w["vadr"] : w["vadr"] + 6] = 0.0
        self.apply(i, True)
        mujoco.mj_forward(m, d)

    def _board_under(self, i: int):
        """The board whole ``i`` lies on (its centre over the board's footprint, its bottom near the board's top), or
        None. Geometry, not contact: a tomato resting on a board need not report a contact every tick."""
        from cooke.kitchen.props import geom_points

        m, d = self.model, self.data
        pts = geom_points(m, d, self.wholes[i]["geoms"])
        centre, bottom = pts.mean(axis=0), float(pts[:, 2].min())
        for board in self.boards:
            bp = geom_points(m, d, _collision(m, board))
            if not len(bp):
                continue
            lo, hi = bp.min(axis=0), bp.max(axis=0)
            if (
                np.all(centre[:2] >= lo[:2] - 0.005)
                and np.all(centre[:2] <= hi[:2] + 0.005)
                and (hi[2] - 0.01 <= bottom <= hi[2] + 0.02)
            ):
                return board
        return None

    def reset(self) -> None:
        """Every whole in play and uncut, its slices parked (a scene reset restores the poses)."""
        self.cut = [False] * len(self.wholes)
        self.contact_s = [0.0] * len(self.wholes)
        self.cut_at: list[float | None] = [None] * len(self.wholes)
        self._knife_pos = [None] * len(self.tools)
        for i in range(len(self.wholes)):
            self.apply(i, False)

    def update(self, dt: float) -> None:
        data = self.data
        speeds = []
        for k, t in enumerate(self.tools):
            pos = data.xpos[t["body"]].copy()
            last = self._knife_pos[k]
            speeds.append(0.0 if last is None or dt <= 0 else float(np.linalg.norm(pos - last)) / dt)
            self._knife_pos[k] = pos
        ncon = int(data.ncon)
        if not ncon or all(self.cut) or not self.tools:
            return
        pairs = np.asarray(data.contact.geom[:ncon], dtype=int)
        a, b = np.concatenate([pairs[:, 0], pairs[:, 1]]), np.concatenate([pairs[:, 1], pairs[:, 0]])
        whole = self.geom_whole[a]
        blade = self.geom_blade[b]
        sawing = (whole >= 0) & (blade >= 0)
        if not sawing.any():
            return
        for i in set(whole[sawing].tolist()):
            if self.cut[i] or self._board_under(i) is None:
                continue
            knives = set(blade[sawing & (whole == i)].tolist())
            if not any(speeds[k] >= MIN_SPEED for k in knives):
                continue
            self.contact_s[i] += dt
            if self.contact_s[i] >= CUT_SECONDS:
                self.swap(i)
                self.cut[i], self.cut_at[i] = True, float(data.time)

    def state(self) -> dict:
        return {w["name"]: dict(cut=self.cut[i], contact_s=round(self.contact_s[i], 2), cut_at=self.cut_at[i])
                for i, w in enumerate(self.wholes)}  # fmt: skip

    def numeric(self) -> list[float]:
        return [v for i in range(len(self.wholes)) for v in (float(self.cut[i]), self.contact_s[i])]

    def summary(self) -> str:
        parts = []
        for i, w in enumerate(self.wholes):
            label = w["name"].removeprefix("prop_")
            status = "cut" if self.cut[i] else f"whole ({self.contact_s[i]:.1f}/{CUT_SECONDS:.0f} s sawn)"
            parts.append(f"{label} {status}")
        return ", ".join(parts)

    def attach_viewer(self, viewer) -> None:
        """Nothing to republish: the swap moves bodies, which every viewer already follows."""
