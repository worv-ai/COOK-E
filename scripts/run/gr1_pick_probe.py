"""Free scripted feasibility probe of the automated human (the GR1 human proxy) in a sandwich scenario.

Can the benchmark's automated human (``--gr1-control scripted``: human/scripted_human.py, RoboDojo's scripted
stand-in on the GR1, in the natural style of human/natural_human.py: small stance steps, the hand on the item's
side, a top pinch or a side power grasp, never thumb-down) do each manipulation of the scene? No API is called.

Each task starts from a fresh reset (the ``home`` keyframe), the dual-arm robot holds its start pose, and the human is
driven exactly as in the launcher (tests/test_scripted_human.py's loop: ``ScriptedPickPlaceHuman.update`` writes the
GR1's position targets, ``calc_mujoco_ctrl_from_qpos`` turns them into controls, 10 ms ticks, the waist stiffened 8x as
with ``--gr1-control scripted``; the fixtures and the spread effect step once per tick).

Tasks:

- ``place``: the stand-in's own pick-and-place (``natural.standin_targets``): above the item, down, close, up, to the
  destination's drop spot, open, back to rest. Its grasp is RoboDojo's: closing the hand takes the nearest item whose
  origin is within 4.5 cm of the pinch point and attaches it **kinematically** (a weld, not a frictional grasp); hand-item
  contacts are off from the reach down until the hand withdraws. Destinations: the plate, the cutting board, or a
  toaster slot (the stand-in's drop spots replaced by the slot centre; its interface has no wrist turn, so the slice
  keeps the yaw it had in the hand).
- ``lever``: not expressible by the stand-in (it only picks and places). Closest honest attempt: the same body solver
  (``ScriptedPickPlaceHuman._move``, natural style) moves the open hand's pinch point above the lever handle, down onto
  it, then 4.5 cm further down (pushing it through physics: hand-lever contacts stay on), holds, and lifts.
- ``dip``: the stand-in's pick of a tool, then the same solver moves the hand so that the tool's spread tip (the
  ``<tool>_spread_tip`` site, effects/spread.py) goes into the bowl's spread, holds, and lifts; the tool's load is read.

Measured per task: the decisions and refusals, whether the item was attached (the stand-in's grasp), whether it rose
>= 3 cm with the hand while attached, whether it ended at the destination (resting, not held), the hand's penetration of
the worktop and fixed fixtures (naturalness: no hand through the table), MuJoCo warnings, sim and wall time.

Writes ``<out>/<task>.mp4`` (overview + the GR1's eye view, 1280x480, 12 fps, collision groups hidden as in the
recorder), ``summary.json`` and ``summary.md``.

    PYTHONPATH=. MUJOCO_GL=egl ~/miniconda3/envs/xr-robotics/bin/python scripts/run/gr1_pick_probe.py \
        --scenario configs/tasks/sandwich/scene.yaml
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

GR1_SCENE = ROOT / "assets/fourier/gr1_robosuite/scene_gr1.xml"
LAYOUT_DIR = ROOT / "configs/kitchens"
PREFIX = "prop_"
TICK = 0.01
FPS = 12
LIFT_M = 0.03
WAIST_STIFFNESS = 8.0

TASKS = {
    "bread_to_plate": dict(kind="place", item=["bread_2", "bread_3", "bread_4", "bread_5"], to="plate"),
    "pickle_to_plate": dict(kind="place", item=["pickle_5", "pickle_6", "pickle_bowl1_*"], to="plate"),
    "cheese_to_plate": dict(kind="place", item=["cheese_bowl2_*"], to="plate"),
    "lettuce_to_plate": dict(kind="place", item=["lettuce_bowl3_*"], to="plate"),
    "jalapeno_to_plate": dict(kind="place", item=["jalapeno_bowl4_*"], to="plate"),
    "turkey_to_plate": dict(kind="place", item=["turkey_bowl5_*"], to="plate"),
    "ketchup_lift": dict(kind="place", item=["ketchup_3"], to="cutting_board"),
    "mustard_lift": dict(kind="place", item=["mustard_2"], to="cutting_board"),
    "mayonnaise_lift": dict(kind="place", item=["mayonnaise_2"], to="cutting_board"),
    "strawberry_jar_lift": dict(kind="place", item=["strawberry_jam_jar"], to="cutting_board"),
    "blueberry_jar_lift": dict(kind="place", item=["blueberry_jam_jar"], to="cutting_board"),
    "peanut_butter_jar_lift": dict(kind="place", item=["peanut_butter_jar"], to="cutting_board"),
    "knife_to_board": dict(kind="place", item=["knife"], to="cutting_board"),
    "tomato_to_board": dict(kind="place", item=["tomato_4"], to="cutting_board"),
    "teaspoon_dip_peanut_butter": dict(kind="dip", item=["teaspoon"], bowl="sauce_bowl_7"),
    "toaster_lever_press": dict(kind="lever", toaster="toaster_4"),
    "toaster_lever_press_jars_moved": dict(kind="lever", toaster="toaster_4", clear=["*_jam_jar", "peanut_butter_jar",
                                                                                   "*_jam_lid", "peanut_butter_lid"]),
    "bread_to_toaster": dict(kind="place", item=["bread_2", "bread_3", "bread_4", "bread_5"], to="toaster_slot",
                             toaster="toaster_4"),  # fmt: skip
}


def build_model(scenario: Path, out: Path, avatar: bool = True) -> Path:
    """Compile the scenario's scene once (the launcher's: GR1 with Shadow hands, mobile base, the file's robot);
    ``avatar`` also saves its render copy wearing the textured human (``scene_avatar.mjb``, avatar_video)."""
    from cooke.human.gr1_end_effectors import gr1_scene_with_tools
    from cooke.kitchen.scene_layout import read_layout, use_layout

    config = read_layout(scenario)
    name = config.get("name", "sandwich")
    layout = LAYOUT_DIR / config["layout"]
    robot = (config.get("kitchen") or {}).get("arm")
    use_layout(name, scenario)
    with gr1_scene_with_tools(
        str(GR1_SCENE), "dex", scenario=name, kitchen_layout=layout, kitchen_robot=robot, gr1_base="mobile"
    ) as (path, _):
        model = mujoco.MjModel.from_xml_path(path)
        if avatar:
            from cooke.human.avatar_video import avatar_render_model

            mujoco.mj_saveModel(avatar_render_model(model, path), str(out / "scene_avatar.mjb"), None)
    compiled = out / "scene.mjb"
    mujoco.mj_saveModel(model, str(compiled), None)
    return compiled


def fresh(compiled: Path):
    from cooke.human.gr1_mobile_base import stiffen_waist

    model = mujoco.MjModel.from_binary_path(str(compiled))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    stiffen_waist(model, WAIST_STIFFNESS)
    return model, data


def body(model, name) -> int:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, PREFIX + name)


def pick_item(model, data, candidates) -> str | None:
    """The highest-placed existing body among ``candidates`` (``name_*`` matches a numbered pile)."""
    names = []
    for c in candidates:
        if c.endswith("_*"):
            stem = PREFIX + c[:-1]
            names += [
                model.body(b).name[len(PREFIX) :]
                for b in range(model.nbody)
                if (model.body(b).name or "").startswith(stem)
            ]
        elif body(model, c) >= 0:
            names.append(c)
    names = [n for n in names if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{PREFIX}{n}_free") >= 0]
    if not names:
        return None
    return max(names, key=lambda n: float(data.xpos[body(model, n)][2]))


def subtree_geoms(model, root: int, collision=True) -> np.ndarray:
    inside = np.zeros(model.nbody, bool)
    inside[root] = True
    for b in range(root + 1, model.nbody):
        inside[b] = inside[model.body_parentid[b]]
    geoms = np.flatnonzero(inside[model.geom_bodyid])
    if collision:
        geoms = geoms[(model.geom_contype[geoms] != 0) | (model.geom_conaffinity[geoms] != 0)]
    return geoms


def aabb(model, data, geoms):
    from cooke.kitchen.props import geom_points as _geom_points

    p = _geom_points(model, data, list(geoms))
    return p.min(0), p.max(0)


def toaster_slots(model, data, toaster: str) -> list[dict]:
    """World slot centres and long-axis directions of a toaster: its floor boxes (``slotfloor_<k>``, when the slot
    collision has been rebuilt) or its carriages (vertical slides whose parts sit in the slots), else []."""
    root = body(model, toaster)
    slots = []
    for g in subtree_geoms(model, root):
        if "slotfloor" in (model.geom(g).name or ""):
            R = data.geom_xmat[g].reshape(3, 3)
            half = model.geom_size[g]
            axis = R[:, 0] if half[0] >= half[1] else R[:, 1]
            slots.append(dict(centre=data.geom_xpos[g].copy(), axis=axis, width=2 * float(min(half[:2]))))
    if slots:
        return slots
    for j in range(model.njnt):
        b = model.jnt_bodyid[j]
        if model.body_rootid[b] != root or b == root or model.jnt_type[j] != mujoco.mjtJoint.mjJNT_SLIDE:
            continue
        if abs(data.xaxis[j][2]) < 0.9 or model.jnt_range[j][1] < 0.08:
            continue
        lo, hi = aabb(model, data, [g for g in range(model.ngeom) if model.geom_bodyid[g] == b])
        ext = hi - lo
        axis = np.array([1.0, 0, 0]) if ext[0] >= ext[1] else np.array([0, 1.0, 0])
        slots.append(dict(centre=(lo + hi) / 2, axis=axis, width=float(min(ext[:2]))))
    return slots


def lever_handle(model, data, toaster: str):
    """(lever joint id, the handle's top centre in the world) of a RoboDojo toaster: its vertical slide with the
    shortest travel (toaster_3_wide_30mm_easy: joint_0)."""
    root = body(model, toaster)
    best = None
    for j in range(model.njnt):
        b = model.jnt_bodyid[j]
        if (
            model.body_rootid[b] != root
            or model.jnt_type[j] != mujoco.mjtJoint.mjJNT_SLIDE
            or abs(data.xaxis[j][2]) < 0.9
        ):
            continue
        travel = float(model.jnt_range[j][1] - model.jnt_range[j][0])
        if best is None or travel < best[1]:
            best = (j, travel)
    if best is None:
        return None, None
    j = best[0]
    housing = [b for b in range(model.nbody) if model.body_rootid[b] == root and model.body_jntnum[b] == 0]
    hlo, hhi = aabb(
        model, data, [g for g in range(model.ngeom) if model.geom_bodyid[g] in housing and model.geom_group[g] == 1]
    )
    parts = []
    for g in subtree_geoms(model, model.jnt_bodyid[j]):
        glo, ghi = aabb(model, data, [g])
        centre = (glo + ghi) / 2
        if not (hlo[0] <= centre[0] <= hhi[0] and hlo[1] <= centre[1] <= hhi[1]):
            parts.append((glo, ghi))
    if parts:
        lo, hi = np.min([p[0] for p in parts], axis=0), np.max([p[1] for p in parts], axis=0)
    else:
        lo, hi = aabb(model, data, subtree_geoms(model, model.jnt_bodyid[j]))
    return j, np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2]])


def make_human(model, data, items, container, drops=None, script=None):
    """The launcher's scripted human (natural style) for ``items`` into ``container``; ``drops`` (world points)
    replaces its drop spots; ``script`` (a list of callables human -> by_hand targets in H, or None to end) replaces
    the stand-in's decisions with fixed moves through the same solver."""
    from cooke.human import scripted_human as sh
    from cooke.kitchen.kitchen_scene import load_config

    class ProbeHuman(sh.ScriptedPickPlaceHuman):
        def drops(self):
            if drops is None:
                return super().drops()
            return [self.frame.point(np.asarray(p, float)) for p in drops]

        def _decide(self, now):
            if script is None:
                return super()._decide(now)
            t = round(now - self.t0, 3)
            if not self.script:
                self.gave_up, self.finished_at = True, t
                if any(e is not None for e in self.body.engaged.values()):
                    self._play(now, self._retract_frames(), [], "returning")
                else:
                    self.state = "done"
                return
            step = self.script.pop(0)
            by_hand = step(self) if callable(step) else step
            tries = getattr(self, "step_tries", 0)
            if tries:
                by_hand = {side: dict(axes, **({"z": axes["z"] + 0.015 * tries} if "z" in axes else {}))
                           for side, axes in by_hand.items()}  # fmt: skip
            frames, events, result = self._move(by_hand, self.objects_h())
            self.decisions.append(dict(kind="decision", k=len(self.decisions), t_issue=t, scripted=True,
                                       args=dict(tool="move_eef", move_eef=dict(targets=by_hand))))  # fmt: skip
            if frames is None:
                self._result(t, "scripted move", result)
                if tries < 3:
                    self.script.insert(0, step)
                    self.step_tries = tries + 1
                else:
                    self.step_tries = 0
                self.next_ask = now
                return
            self.step_tries = 0
            self.refusals = 0
            self._result(t, f"scripted move {json.dumps({s: {k: round(float(v), 3) for k, v in a.items()} for s, a in by_hand.items()})}", result)  # fmt: skip
            state = "gripping" if any("gripper" in a for a in by_hand.values()) else "moving"
            self._play(now, frames, events, state)

    config = load_config("sandwich")
    objects = config.get("objects") or {}
    controller = SimpleNamespace(mj_model=model, mj_data=data, episodes=None)
    human = ProbeHuman(
        model,
        data,
        items,
        container,
        offsets=sh.object_offsets({n: objects.get(n) for n in [*items, container]}),
        controller=controller,
        require_recording=False,
    )
    human.specs = {n: objects.get(n) or {} for n in [*items, container]}
    human.style = "natural"
    human.script = list(script or [])
    return human


def hand_side(human, world_point) -> str:
    """The natural style's arm choice for a point (the hand on its side of the body)."""
    p = human.frame.point(world_point)
    lateral = float(p[0])
    from cooke.human.natural_human import choose_side

    return choose_side(lateral)


def target(side, p_h, gripper=None) -> dict:
    axes = dict(x=float(p_h[0]), y=float(p_h[1]), z=float(p_h[2]))
    if gripper is not None:
        axes["gripper"] = float(gripper)
    return {side: axes}


def run_task(compiled: str, name: str, out: str, sim_s: float = 45.0) -> dict:
    from cooke.kitchen.fixture_functions import FixtureFunctions
    from cooke.human.scripted_human import COLLISION_GROUPS, human_eye_pose
    from cooke.utils.mujoco_utils import calc_mujoco_ctrl_from_qpos, set_mujoco_joint_pos_by_name

    spec = TASKS[name]
    model, data = fresh(Path(compiled))
    cleared = []
    for pattern in spec.get("clear", ()):
        stem = pattern.lstrip("*")
        for b in range(model.nbody):
            n = (model.body(b).name or "")[len(PREFIX) :]
            if model.body(b).name.startswith(PREFIX) and (
                n.endswith(stem) if pattern.startswith("*") else n == pattern
            ):
                j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{PREFIX}{n}_free")
                if j >= 0:
                    data.qpos[model.jnt_qposadr[j] : model.jnt_qposadr[j] + 3] += [3.0, 0.0, 0.0]
                    cleared.append(n)
    mujoco.mj_forward(model, data)
    started = time.time()
    result = dict(task=name, kind=spec["kind"], **({"moved_away": cleared} if cleared else {}))
    ff = FixtureFunctions.from_model(model, data)
    plate, board = body(model, "plate"), body(model, "cutting_board")
    item = pick_item(model, data, spec["item"]) if "item" in spec else None
    result["item"] = item
    if "item" in spec and item is None:
        return dict(result, error="no such item in the scene")
    drops, container, script = None, None, None
    lever_j, handle = None, None
    if spec["kind"] == "place":
        if spec["to"] == "toaster_slot":
            slots = toaster_slots(model, data, spec["toaster"])
            result["slots"] = [
                dict(centre=np.round(s["centre"], 4).tolist(), width_mm=round(s["width"] * 1000, 1)) for s in slots
            ]
            if not slots:
                return dict(result, error="toaster has no slots found")
            top = aabb(model, data, subtree_geoms(model, body(model, spec["toaster"])))[1][2]
            ib = body(model, item)
            lo, hi = aabb(model, data, subtree_geoms(model, ib))
            half_h = (hi[2] - lo[2]) / 2
            slot = min(slots, key=lambda s: float(np.linalg.norm(s["centre"][:2] - data.xpos[ib][:2])))
            drops = [np.array([slot["centre"][0], slot["centre"][1], top + half_h + 0.01])] * 3
            container = spec["toaster"]
            result["slot_axis"] = np.round(slot["axis"], 3).tolist()
        else:
            container = spec["to"]
    elif spec["kind"] == "dip":
        container = spec["bowl"]
        tip_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{PREFIX}{item}_spread_tip")
        bowl_b = body(model, spec["bowl"])
        fill = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{PREFIX}{spec['bowl']}_spread_fill")
        if tip_site < 0 or fill < 0:
            return dict(result, error="no spread tip on the tool or no spread in the bowl")
        state = {}

        def grasp_steps():
            def above(h):
                p = h.objects_h()[item]
                state["side"] = side = hand_side(h, h.origin(item))
                return target(side, p + [0, 0, 0.10], gripper=1.0)

            def down(h):
                return target(state["side"], h.objects_h()[item])

            def close(h):
                return {state["side"]: dict(gripper=0.0)}

            def lift(h):
                return target(state["side"], h.body.pinch(state["side"]) + [0, 0, 0.12])

            def over_bowl(h):
                tip = data.site_xpos[tip_site]
                hand = h.frame.world_point(h.body.pinch(state["side"]))
                offset = tip - hand
                state["offset"] = offset
                surface = data.geom_xpos[fill][2] + model.geom_size[fill][1]
                goal = np.array([data.xpos[bowl_b][0], data.xpos[bowl_b][1], surface + 0.06]) - offset
                return target(state["side"], h.frame.point(goal))

            def into(h):
                surface = data.geom_xpos[fill][2] - model.geom_size[fill][1]
                goal = np.array([data.xpos[bowl_b][0], data.xpos[bowl_b][1], surface + 0.002]) - state["offset"]
                return target(state["side"], h.frame.point(goal))

            def hold(h):
                return target(state["side"], h.body.pinch(state["side"]) + [0, 0, 0.0005])

            def up(h):
                return target(state["side"], h.body.pinch(state["side"]) + [0, 0, 0.10])

            return [above, down, close, lift, over_bowl, into, hold, hold, up]

        script = grasp_steps()
    elif spec["kind"] == "lever":
        lever_j, handle = lever_handle(model, data, spec["toaster"])
        if lever_j is None:
            return dict(result, error="no lever found")
        container = "plate"
        state = {}

        def above(h):
            state["side"] = side = hand_side(h, handle)
            return target(side, h.frame.point(handle + [0, 0, 0.07]), gripper=1.0)

        def onto(h):
            return target(state["side"], h.frame.point(handle + [0, 0, 0.005]))

        def press(h):
            return target(state["side"], h.frame.point(handle - [0, 0, 0.045]))

        def hold(h):
            return target(state["side"], h.frame.point(handle - [0, 0, 0.0455]))

        def up(h):
            return target(state["side"], h.frame.point(handle + [0, 0, 0.10]))

        script = [above, onto, press, hold, hold, up]
        q0 = data.qpos[model.jnt_qposadr[lever_j]]
        result["lever_range_mm"] = np.round(model.jnt_range[lever_j] * 1000, 1).tolist()
    items = [item] if item else [pick_item(model, data, ["teaspoon", "bread_2", "tomato_4"])]
    human = make_human(model, data, items, container, drops=drops, script=script)
    hold, home = {}, data.qpos.copy()
    substeps = round(TICK / model.opt.timestep)
    view = None
    if (Path(compiled).parent / "scene_avatar.mjb").is_file():
        from cooke.human.avatar_video import AvatarView

        view = AvatarView(model, mujoco.MjModel.from_binary_path(str(Path(compiled).parent / "scene_avatar.mjb")))
    renderer = mujoco.Renderer(view.model if view else model, 480, 640)
    option = mujoco.MjvOption()
    for g in COLLISION_GROUPS:
        option.geomgroup[g] = 0
    ib = body(model, item) if item else -1
    start_z = float(data.xpos[ib][2]) if ib >= 0 else 0.0
    attached_ever, max_rise, grasp_t = False, 0.0, None
    counter_geoms = [g for g in range(model.ngeom) if "preparation_counter" in (model.body(int(model.geom_bodyid[g])).name or "")
                     and (model.geom_contype[g] or model.geom_conaffinity[g])]  # fmt: skip
    hand_geoms = set(np.concatenate([human.hand_geoms["l"], human.hand_geoms["r"]]).tolist())
    counter = set(counter_geoms)
    worst_table, min_lever, load_max = 0.0, None, 0.0
    gr1_root = model.body("base").id
    touched = {}
    lever_geoms = set(subtree_geoms(model, model.jnt_bodyid[lever_j]).tolist()) if lever_j is not None else set()
    nearest_lever = math.inf
    toasting = False
    _frames, next_frame = [], 0.0
    pipe = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x480", "-r", str(FPS),
         "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", str(Path(out) / f"{name}.mp4")],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    focus = data.xpos[ib].copy() if ib >= 0 else (handle if handle is not None else data.xpos[plate].copy())
    gr1 = model.body("base").id
    done_at = None
    while data.time < sim_s:
        human.update(hold)
        q = home.copy()
        for jn, value in hold.items():
            set_mujoco_joint_pos_by_name(model, q, jn, value)
        data.ctrl[:] = calc_mujoco_ctrl_from_qpos(model, q)
        mujoco.mj_step(model, data, nstep=substeps)
        if ff is not None:
            ff.step(TICK)
        if item and item in human.attached:
            if not attached_ever:
                grasp_t = round(float(data.time), 2)
            attached_ever = True
            max_rise = max(max_rise, float(data.xpos[ib][2]) - start_z)
        for c in data.contact[: data.ncon]:
            pair = (c.geom1, c.geom2)
            if (pair[0] in hand_geoms and pair[1] in counter) or (pair[1] in hand_geoms and pair[0] in counter):
                worst_table = max(worst_table, -float(c.dist))
            for a, b in (pair, pair[::-1]):
                if a in hand_geoms and model.body_rootid[model.geom_bodyid[b]] != gr1_root:
                    other = model.body(int(model.body_rootid[model.geom_bodyid[b]])).name or "world"
                    if other == "world":
                        other = model.body(int(model.geom_bodyid[b])).name or "world"
                    touched[other] = touched.get(other, 0) + 1
        if lever_geoms:
            hg = np.array(sorted(hand_geoms))
            lg = np.array(sorted(lever_geoms))
            gap = np.linalg.norm(data.geom_xpos[hg][:, None] - data.geom_xpos[lg][None], axis=2)
            gap -= model.geom_rbound[hg][:, None] + model.geom_rbound[lg][None]
            nearest_lever = min(nearest_lever, float(gap.min()))
        if lever_j is not None:
            v = float(data.qpos[model.jnt_qposadr[lever_j]])
            min_lever = (
                v if min_lever is None else min(min_lever, v) if model.jnt_range[lever_j][0] < 0 else max(min_lever, v)
            )
            for f in ff.fixtures if ff is not None else ():
                if getattr(f, "any_toasting", False):
                    toasting = True
        if ff is not None and ff.spread is not None and item:
            for t in ff.spread.tools:
                if t["name"] == PREFIX + item:
                    load_max = max(load_max, float(t["load"]))
        if data.time >= next_frame:
            next_frame += 1.0 / FPS
            follow = data.xpos[ib] if ib >= 0 and item in human.attached else focus
            cam = mujoco.MjvCamera()
            cam.lookat[:] = 0.5 * (np.asarray(follow) + data.xpos[gr1]) + [0, 0, 0.15]
            cam.distance, cam.azimuth, cam.elevation = 1.6, 215.0, -32.0
            shown = view.sync(data) if view else data
            renderer.update_scene(shown, cam, option)
            left = renderer.render()
            eye = human_eye_pose(model, data).get("cam_human")
            if eye is not None:
                e, fwd, up, fovy = eye
                hc = mujoco.MjvCamera()
                hc.lookat[:] = e + fwd * 0.5
                hc.distance = 0.5
                hc.azimuth = math.degrees(math.atan2(fwd[1], fwd[0]))
                hc.elevation = math.degrees(math.asin(np.clip(fwd[2], -1, 1)))
                renderer.update_scene(shown, hc, option)
                right = renderer.render()
            else:
                right = np.zeros_like(left)
            pipe.stdin.write(np.concatenate([left, right], axis=1).tobytes())
        if human.state == "done" or (human.gave_up and human.state == "idle"):
            if done_at is None:
                done_at = float(data.time)
            if data.time - done_at > 1.5:
                break
    pipe.stdin.close()
    pipe.wait()
    refusals = [h["result"] for h in human.history if "unreachable" in h["result"] or "refus" in h["result"]]
    result.update(
        decisions=len(human.decisions),
        refusals=refusals,
        gave_up=bool(human.gave_up and item not in human.released) if spec["kind"] == "place" else None,
        reached=attached_ever if spec["kind"] in ("place", "dip") else None,
        attached=attached_ever,
        attach_time_s=grasp_t,
        rose_m=round(max_rise, 3),
        lifted=max_rise >= LIFT_M,
        hand_table_penetration_mm=round(worst_table * 1000, 1),
        hand_touched={k.removeprefix(PREFIX): v for k, v in sorted(touched.items(), key=lambda kv: -kv[1])[:8]},
        warnings=int(data.warning.number.sum()),
        sim_s=round(float(data.time), 1),
        wall_s=round(time.time() - started, 1),
        history=human.history[-12:],
    )
    if spec["kind"] == "place" and ib >= 0:
        held = item in human.attached
        speed = float(np.linalg.norm(data.cvel[ib]))
        p = data.xpos[ib]
        if spec["to"] == "toaster_slot":
            slot = min(slots, key=lambda s: float(np.linalg.norm(s["centre"][:2] - p[:2])))
            lateral = p[:2] - slot["centre"][:2]
            across = abs(float(lateral @ np.array([-slot["axis"][1], slot["axis"][0]])))
            top = aabb(model, data, subtree_geoms(model, body(model, spec["toaster"])))[1][2]
            ilo, ihi = aabb(model, data, subtree_geoms(model, ib))
            inside = across < max(slot["width"], 0.02) / 2 + 0.005 and ilo[2] < top - 0.02
            R = data.xmat[ib].reshape(3, 3)
            normal = R[:, int(np.argmin(ihi - ilo))]
            result.update(in_slot=bool(inside), bread_bottom_below_top_mm=round((top - ilo[2]) * 1000, 1),
                          slice_vs_slot_deg=round(math.degrees(math.acos(min(1, abs(float(normal[:2] @ slot["axis"][:2])
                          / max(np.linalg.norm(normal[:2]), 1e-9))))), 1))  # fmt: skip
            result["placed"] = bool(inside and not held)
        else:
            dest = plate if spec["to"] == "plate" else board
            lo, hi = aabb(model, data, subtree_geoms(model, dest))
            on = bool(
                lo[0] - 0.01 <= p[0] <= hi[0] + 0.01 and lo[1] - 0.01 <= p[1] <= hi[1] + 0.01 and p[2] >= lo[2] - 0.005
            )
            result["placed"] = bool(on and not held)
            result["resting"] = bool(speed < 0.2)
        result.update(held_at_end=held, item_end=np.round(p, 3).tolist())
    if spec["kind"] == "dip":
        result.update(tool_load_max=round(load_max, 2), loaded=load_max > 0.05)
    if spec["kind"] == "lever":
        travel = abs((min_lever if min_lever is not None else q0) - q0)
        span = float(model.jnt_range[lever_j][1] - model.jnt_range[lever_j][0])
        result.update(nearest_hand_lever_bound_mm=round(nearest_lever * 1000, 1), lever_travel_mm=round(travel * 1000, 1), lever_fraction=round(travel / span, 2), toasting=toasting,
                      handle_world=np.round(handle, 3).tolist())  # fmt: skip
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", default="configs/tasks/sandwich/scene.yaml")
    parser.add_argument("--out", default=None, help="default logs/<scenario stem>/gr1_pick_probe/<time>")
    parser.add_argument("--tasks", default="", help="comma list (default: all)")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--sim-s", type=float, default=45.0)
    parser.add_argument("--no-avatar", dest="avatar", action="store_false", help="show the bare GR1 in the videos")
    args = parser.parse_args()
    scenario = Path(args.scenario)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out = Path(args.out) if args.out else ROOT / "logs" / scenario.stem / "gr1_pick_probe" / stamp
    out.mkdir(parents=True, exist_ok=True)
    names = [t for t in args.tasks.split(",") if t] or list(TASKS)
    scratch = tempfile.TemporaryDirectory()
    compiled = build_model(scenario, Path(scratch.name), avatar=args.avatar)
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_task, str(compiled), n, str(out), args.sim_s): n for n in names}
        for future in as_completed(futures):
            n = futures[future]
            try:
                results[n] = future.result()
            except Exception as exc:  # noqa: BLE001
                import traceback

                results[n] = dict(task=n, error=f"{type(exc).__name__}: {exc}", trace=traceback.format_exc()[-1500:])
            print(n, json.dumps({k: v for k, v in results[n].items() if k not in ("history", "trace")}), flush=True)
    ordered = {n: results[n] for n in names}
    (out / "summary.json").write_text(json.dumps(dict(scenario=str(scenario), tasks=ordered), indent=1))
    lines = [
        f"# GR1 human pick probe: {scenario.name}",
        "",
        "Scripted human (scripted_human.py, natural style), free. 'attached' = the stand-in's kinematic grasp (pinch "
        "point within 4.5 cm when the hand closes), not a frictional grasp.",
        "",
        "| task | item | attached | lifted (rise) | placed / result | refusals | hand into table | warnings | time |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for n, r in ordered.items():
        if "error" in r:
            lines.append(f"| {n} | {r.get('item', '')} | - | - | error: {r['error']} | - | - | - | - |")
            continue
        if r["kind"] == "lever":
            res = f"lever {r['lever_travel_mm']} mm ({r['lever_fraction']:.0%}), toasting {r['toasting']}"
        elif r["kind"] == "dip":
            res = f"tool load {r['tool_load_max']}"
        else:
            res = "yes" if r.get("placed") else "no"
            if "in_slot" in r:
                res += f" (in slot {r['in_slot']}, slice vs slot {r['slice_vs_slot_deg']} deg)"
        lines.append(
            f"| {n} | {r.get('item') or ''} | {r['attached']} | {r['lifted']} ({r['rose_m']} m) | {res} | "
            f"{len(r['refusals'])} | {r['hand_table_penetration_mm']} mm | {r['warnings']} | {r['sim_s']} s sim / {r['wall_s']} s |"
        )
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    scratch.cleanup()
    print("wrote", out)


if __name__ == "__main__":
    main()
