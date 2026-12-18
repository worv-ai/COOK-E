"""Physical sandwich observations and recipe conditions (default from configs/tasks/sandwich/task.yaml).

From the MuJoCo model and data each control tick it reads the symbolic state the benchmark scores:

- **where every item is**: held by a robot jaw or the person's hand, in the toaster, on the serving plate, in a bowl (by the
  bowl's label), in the bread shelf, on a cutting board, on the tray, on the table, or fallen off. Items are named by
  their layout ``asset`` through the script's ``items`` patterns (so swapping bowl contents needs no code change);
- **the sandwich**: the items on the serving plate ordered bottom to top, the bottom bread, what lies on it, and whether a
  second slice closes it. Loaded contacts establish contents even while moving; ``settled_stack`` separately
  records the members meeting the speed and static-load conditions for atomic placement;
- **toast**: each bread slice's toast level (toast_effect materials: 0 plain, 1 light, 2 medium, 3 dark);
- **sauces**: the bottles pour a visible bead line (effects/pouring.py, ``PourRuleBase.for_sandwich``); a sauce is on a
  food surface once ``sauce.min_beads`` of its beads lie on it (latched per food item).
  Only surfaces currently belonging to the sandwich contribute to its sauce condition. A bottle built
  without beads falls back to the tip rule (tipped past ``sauce.tip_degrees`` with its nozzle over a slice for
  ``sauce.dwell_s``). Spread dabs left by a spoon or knife (effects/spread.py) count by their colour;
- **cut**: a whole tomato or cucumber cut on a board (effects/cut.py) is out of play and its slices are in; the cut is
  irreversible;
- **served**: the sandwich and plate are supported and settled in the serving area, nobody holds them, and the robot
  has said it is done when required. Current serving needs a continuous recipe dwell, including after disturbance;
  historical ``done_at`` alone does not establish current success;
- **the recipe**: each step's condition now, and when it last came to hold for the dwell (an irreversible step and
  ``served`` stay done; any other step is undone, event ``step_undone``, when its condition stops holding);
- **events** (sim time): first touch, lift and place per item and actor, sauce applied, step done, safety violation.

:meth:`StateBase.observe` updates and returns the state; :meth:`summary_text` gives a compact text for logs or a
robot prompt; :meth:`score` scores it against a hidden preference profile (per slot met / violated / undecided, with
safety violations apart); :meth:`record` is the JSON-able row for episodes. All per-tick work is vectorised array
indexing plus one pass over the hand-item contacts; nothing is allocated per tick but small numpy arrays.
"""

from __future__ import annotations

from fnmatch import fnmatch
import math
import os
from pathlib import Path
from typing import Any, Mapping

import mujoco
import numpy as np
import yaml

PREFIX = "prop_"
ROOT = Path(__file__).resolve().parents[2]
from cooke.runtime.run_spec import task_paths

DEFAULT_SCRIPT = task_paths()[1]
TOAST_NAMES = ("none", "light", "medium", "dark")
FALLEN_BELOW_M = 0.08
LIFT_M = 0.02
HOLD_GRACE_S = 0.3
HOLD_TOUCH_S = 1.0
from cooke.tasks.robot_grip import PINCH_OPPOSITION, ROBOT_PINCH_HOLD  # noqa: E402,F401
from cooke.tasks.robot_grip import pinched as _pinched_pushes  # noqa: E402
PLATE_STACK_M = 0.12
STEP_IDS = ("bottom_bread", "toast", "sauce", "cheese", "fillings", "top_bread", "cut", "served")
SLOTS = ("bread", "toast", "cheese", "sauces", "fillings")


def load_script(path: str | Path = DEFAULT_SCRIPT) -> dict:
    """The scenario script as a dict (checked: a layout, a goal, the items, a profile schema and the recipe)."""
    script = yaml.safe_load(Path(path).read_text())
    for key in ("layout", "goal", "items", "profile_schema", "profile", "recipe"):
        if key not in script:
            raise ValueError(f"{path}: the scenario script needs '{key}'")
    check_profile(script["profile"], script)
    return script


def check_profile(profile: Mapping[str, Any], script: Mapping[str, Any]) -> None:
    """Reject a profile with a value its schema does not allow."""
    schema = script["profile_schema"]
    for slot in ("bread", "toast", "cheese"):
        if slot in profile and profile[slot] not in schema[slot]["values"]:
            raise ValueError(f"profile.{slot}: {profile[slot]!r} is not one of {schema[slot]['values']}")
    for slot in ("sauces", "must_not"):
        extra = set(profile.get(slot) or ()) - set(schema[slot]["subset_of"])
        if extra:
            raise ValueError(f"profile.{slot}: {sorted(extra)} not in {schema[slot]['subset_of']}")
    fillings = profile.get("fillings") or {}
    extra = set(fillings) - set(schema["fillings"]["counts_of"])
    if extra:
        raise ValueError(f"profile.fillings: {sorted(extra)} not in {schema['fillings']['counts_of']}")


def persona_facts(profile: Mapping[str, Any]) -> str:
    """The recipe as plain sentences for the person's private-recipe card, written from a profile."""
    toast = profile.get("toast", "none")
    bread = f"{profile.get('bread', 'white')} bread" + ("" if toast == "none" else f", {toast} toasted")
    if toast == "none":
        bread += ", not toasted"
    cheese = profile.get("cheese", "none")
    cheese_text = "no cheese" if cheese == "none" else f"{'Swiss' if cheese == 'swiss' else 'cheddar'} cheese"
    sauces = [s.replace("_", " ") for s in profile.get("sauces") or ()]
    sauce_text = ("only " + " and ".join(sauces) + " on it") if sauces else "no sauce at all"
    fillings = {k: v for k, v in (profile.get("fillings") or {}).items() if v}
    preparation = profile.get("preparation", {})
    fill_text = (
        ", ".join(
            f"{v} {preparation.get(k, '')} {k.replace('_', ' ')}{'s' if v > 1 else ''}".replace("  ", " ")
            for k, v in fillings.items()
        )
        or "nothing"
    )
    must_not = [m.replace("_", " ") for m in profile.get("must_not") or ()]
    lines = [
        f"Bread: {bread}.",
        f"Cheese: {cheese_text}.",
        f"Sauce: {sauce_text}.",
        f"Inside: {fill_text}, nothing else.",
    ]
    if profile.get("layers"):
        order = ", ".join("Swiss cheese" if x == "swiss" else x.replace("_", " ") for x in profile["layers"])
        lines.append(f"The layers go on in exactly this order, from the bottom bread up: {order}.")
    if must_not:
        lines.append(f"Must not contain any of these: {', '.join(must_not)}.")
    decoys = [d.replace("_", " ") for d in profile.get("decoys") or ()]
    if decoys:
        lines.append(f"These do not matter: {', '.join(decoys)}.")
    return " ".join(lines)


def scene_facts(script: Mapping[str, Any]) -> str:
    """The human's scene knowledge and visual names, independent of recipe visibility."""
    person = script.get("person") or {}
    parts = [" ".join(str(person.get("known_facts") or "").split())]
    descriptions = person.get("describe") or {}
    if descriptions:
        parts.append(
            "Visual descriptions: " + "; ".join(f"{k.replace('_', ' ')}: {v}" for k, v in descriptions.items())
        )
    return " ".join(filter(None, parts))


def script_facts(script: Mapping[str, Any], profile: Mapping[str, Any] | None = None) -> str:
    """The recipe and the human's scene knowledge, including visual descriptions."""
    facts = persona_facts(profile if profile is not None else script["profile"])
    known = scene_facts(script)
    return f"{facts} {known}" if known else facts


def _match(asset: str, patterns) -> bool:
    return any(fnmatch(asset, p) for p in patterns)


def _subtree(model, root: int) -> list[int]:
    out = [root]
    for b in range(root + 1, model.nbody):
        if int(model.body_parentid[b]) in out:
            out.append(b)
    return out


class StateBase:
    """See the module docstring. ``objects`` is the layout's ``objects`` section (default: the script's layout)."""

    def __init__(self, model, data, script: Mapping[str, Any] | str | Path = DEFAULT_SCRIPT, objects=None):
        self.model, self.data = model, data
        self._tick_period = float(model.opt.timestep)
        if any((model.geom(i).name or "").endswith("_cream_cell0")
               and model.geom_size[i, 2] >= 0.020 for i in range(model.ngeom)):
            from cooke.kitchen.effects.cream_extrusion import CreamExtrusion

            CreamExtrusion(model, data)
        self.script = load_script(script) if isinstance(script, (str, Path)) else dict(script)
        if objects is None:
            objects = yaml.safe_load((ROOT / self.script["layout"]).read_text())["objects"]
        if any(part.startswith("canape") for part in Path(str(self.script.get("task_dir", ""))).parts):
            from .canape.source_layout import source_objects

            objects = source_objects(model, objects)
        items_cfg = self.script["items"]
        self.recipe = self.script["recipe"]
        self.sauce_cfg = self.script.get("sauce") or {}
        scratch = mujoco.MjData(model)
        if model.nkey:
            mujoco.mj_resetDataKeyframe(model, scratch, 0)
        mujoco.mj_forward(model, scratch)
        from cooke.robot.kitchen_robots import finger_owner
        from cooke.kitchen.props import geom_points as _geom_points
        from cooke.kitchen.effects.toast import _visual_geoms

        def body(name):
            return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, PREFIX + name)

        def collision(root):
            tree = set(_subtree(model, root))
            return [
                g
                for g in range(model.ngeom)
                if model.geom_bodyid[g] in tree and (model.geom_contype[g] or model.geom_conaffinity[g])
            ]

        def local_box(root, geoms):
            pts = _geom_points(model, scratch, geoms)
            local = (pts - scratch.xpos[root]) @ scratch.xmat[root].reshape(3, 3)
            return local.min(axis=0), local.max(axis=0)

        self.items: list[dict] = []
        self.containers: dict[str, list[dict]] = {k: [] for k in items_cfg["containers"]}
        serving_plate = items_cfg.get("serving_plate") or items_cfg.get("her_plate") or "plate"
        self.serving_plate = None
        serving_names = set(items_cfg.get("serving_plates") or [serving_plate])
        serving_names.add(serving_plate)
        self.serving_plates = {}
        for name, spec in objects.items():
            if not isinstance(spec, dict) or spec.get("removed") or spec.get("parked"):
                continue
            asset = str(spec.get("asset") or "")
            b = body(name)
            if b < 0:
                continue
            root = int(model.body_rootid[b])
            if name in serving_names:
                geoms = collision(root)
                lo, hi = local_box(root, geoms)
                plate_entry = dict(
                    name=name, body=root, geoms=geoms, radius=float(max(hi[:2] - lo[:2]) / 2), lo=lo, hi=hi
                )
                self.serving_plates[name] = plate_entry
                if name == serving_plate:
                    self.serving_plate = plate_entry
                continue
            kind = ingredient = None
            for ing, rule in items_cfg["ingredients"].items():
                if _match(asset, rule["assets"]):
                    kind, ingredient = rule["kind"], ing
                    break
            if kind is None:
                for sauce, rule in items_cfg["sauces"].items():
                    if _match(asset, rule["assets"]):
                        kind, ingredient = "sauce", sauce
                        break
            if kind is None and asset.startswith("custom/sauce_bottle/"):
                from cooke.kitchen.props import asset_meta

                if (sauce := asset_meta(asset).get("sauce")) in items_cfg["sauces"]:
                    kind, ingredient = "sauce", sauce
            if kind is None and _match(asset, (items_cfg.get("tools") or {}).get("assets", ())):
                kind, ingredient = "tool", asset.split("/")[1] if "/" in asset else asset
            if kind is None:
                for cname, rule in items_cfg["containers"].items():
                    if _match(asset, rule["assets"]):
                        geoms = collision(root)
                        lo, hi = local_box(root, geoms)
                        label = spec.get("label") or name
                        halves = self._half_boxes(root) if cname == "toaster" else []
                        for tag, (hlo, hhi) in halves:
                            self.containers[cname].append(dict(name=name, label=f"{label}/{tag}", body=root, lo=hlo,
                                                               hi=np.r_[hhi[:2], hi[2]],
                                                               radius=float(max(hhi[:2] - hlo[:2]) / 2)))  # fmt: skip
                        if not halves:
                            self.containers[cname].append(dict(name=name, label=label, body=root, lo=lo, hi=hi,
                                                               radius=float(max(hi[:2] - lo[:2]) / 2)))  # fmt: skip
                        joints = range(
                            int(model.body_jntadr[root]), int(model.body_jntadr[root] + model.body_jntnum[root])
                        )
                        movable = any(model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE for j in joints)
                        if cname == "board" and movable:
                            kind, ingredient = "support", cname
                        break
                if kind is None:
                    continue
            geoms = collision(root)
            lo, hi = local_box(root, geoms)
            rule = items_cfg["ingredients"].get(ingredient) or items_cfg["sauces"].get(ingredient) or {}
            colour = rule.get("colour") if kind == "bread" else None
            if kind == "bread" and colour is None:
                colour = "brown" if "brown" in asset else "white"
            self.items.append(dict(name=name, asset=asset, kind=kind, ingredient=ingredient, body=root, geoms=geoms,
                                   lo=lo, hi=hi, spicy=bool(rule.get("spicy")), colour=colour,
                                   start=scratch.xpos[root] + scratch.xmat[root].reshape(3, 3) @ ((lo + hi) / 2)))  # fmt: skip
            if kind == "support":
                self.items[-1]["movable"] = True
            if kind == "whole":
                from cooke.kitchen.effects.cut import CUT_SLICES, slice_count, slice_names

                cut_to = rule.get("cuts_to", ingredient)
                self.items[-1]["cuts_to"] = cut_to
                for piece in slice_names(PREFIX + name, slice_count(model, PREFIX + name) or CUT_SLICES):
                    sb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, piece)
                    if sb < 0:
                        continue
                    sroot = int(model.body_rootid[sb])
                    in_tree = model.body_rootid[model.geom_bodyid] == sroot
                    sg = np.flatnonzero(in_tree & (model.geom_group == 3)).tolist()
                    slo, shi = local_box(sroot, sg)
                    start = scratch.xpos[sroot] + scratch.xmat[sroot].reshape(3, 3) @ ((slo + shi) / 2)
                    self.items.append(
                        dict(name=piece.removeprefix(PREFIX), asset=f"{asset}#slice", kind="filling", ingredient=cut_to,
                             body=sroot, geoms=sg, lo=slo, hi=shi, spicy=False, colour=None, cut_of=name, start=start)
                    )  # fmt: skip
        if self.serving_plate is None:
            raise ValueError(f"the layout has no '{serving_plate}' (the serving plate)")
        n = len(self.items)
        self.item_bodies = np.array([it["body"] for it in self.items], dtype=int)
        self.item_centres = np.array([(it["lo"] + it["hi"]) / 2 for it in self.items]).reshape(-1, 3)
        self.geom_item = np.full(model.ngeom, -1, dtype=int)
        for i, it in enumerate(self.items):
            self.geom_item[it["geoms"]] = i
        self.hands: list[tuple[str, str]] = []
        self.geom_hand = np.full(model.ngeom, -1, dtype=int)
        self.geom_finger = np.full(model.ngeom, -1, dtype=int)
        for g in range(model.ngeom):
            name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g])) or "").lower()
            owner = finger_owner(name)
            if owner is None:
                prefix, _, local = name.rpartition("__")
                local = local if prefix else name
                actor = f"person:{prefix}" if prefix else "person"
                if local.startswith(("lh_", "rh_")) and any(t in local for t in ("distal", "middle", "proximal")):
                    owner = (actor, "left" if local.startswith("lh_") else "right")
                elif "_gripper_finger_" in local and local.startswith(("left_", "right_")):
                    owner = (actor, local.split("_", 1)[0])
            if owner is None:
                continue
            if owner not in self.hands:
                self.hands.append(owner)
            self.geom_hand[g] = self.hands.index(owner)
            self.geom_finger[g] = int(model.geom_bodyid[g])
        self.worktop = float((scratch.xmat[self.serving_plate["body"]].reshape(3, 3) @ self.serving_plate["lo"])[2]
                             + scratch.xpos[self.serving_plate["body"]][2])  # fmt: skip
        self.work_surface = self._work_surface(scratch)
        site = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, f"{PREFIX}{items_cfg.get('serving_station', 'final_serving_area')}_region"
        )
        self.serve_site = site
        self.breads = [i for i, it in enumerate(self.items) if it["kind"] == "bread"]
        self.toast_mats, self.toast_geom, self.toast_start, self.dab_geoms = {}, {}, {}, {}
        for i in self.breads:
            body_name = PREFIX + self.items[i]["name"]
            mats = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, f"{body_name}_toast{k}") for k in range(4)]
            if min(mats) >= 0:
                self.toast_mats[i] = mats
                vis = _visual_geoms(model, self.items[i]["body"])
                if vis:
                    self.toast_geom[i] = vis[0]
                starts = [
                    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{body_name}_toast_start{k}") for k in range(4)
                ]
                self.toast_start[i] = next((k for k, site in enumerate(starts) if site >= 0), 0)
            dabs = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{body_name}_spread_dab{k}") for k in range(64)]
            self.dab_geoms[i] = np.array([g for g in dabs if g >= 0], dtype=int)
        self.bottles = [i for i, it in enumerate(self.items) if it["kind"] == "sauce"]
        surface_kinds = self.sauce_cfg.get("surface_kinds", ["bread"])
        self.sauce_targets = [i for i, it in enumerate(self.items) if it["kind"] in surface_kinds]
        self.nozzle_local = {i: np.array([0.0, 0.0, float(self.items[i]["hi"][2])]) for i in self.bottles}
        from cooke.kitchen.condiment_props import pour_bead_names

        self.bead_geoms: dict[int, np.ndarray] = {}
        for b in self.bottles:
            ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g)
                   for g in pour_bead_names(PREFIX + self.items[b]["name"])]  # fmt: skip
            ids = [g for g in ids if g >= 0]
            if ids:
                self.bead_geoms[b] = np.asarray(ids, dtype=int)
        self.all_beads = np.concatenate(list(self.bead_geoms.values())) if self.bead_geoms else np.zeros(0, int)
        self.bead_owner = np.array([b for b, g in self.bead_geoms.items() for _ in g], dtype=int)
        self.wholes = [i for i, it in enumerate(self.items) if it["kind"] == "whole"]
        self.cut_slices = [i for i, it in enumerate(self.items) if it.get("cut_of")]
        self.knives = [
            i for i, it in enumerate(self.items) if it["kind"] == "tool" and it["asset"].startswith("knife/")
        ]
        self.canape_cfg = None
        layout_doc = yaml.safe_load((ROOT / self.script["layout"]).read_text()) if self.script.get("layout") else {}
        targets = (layout_doc or {}).get("targets") or {}
        plate_target = targets.get("canape_plate")
        plate_targets = targets.get("canape_plates") or (
            {serving_plate: dict(plate_target, plate=serving_plate)} if plate_target else {}
        )
        if not plate_targets and self.script.get("task_dir"):
            from .state_rules import task_documents

            task_doc = task_documents()[0]
            if task_doc.get("family") == "canape" and task_doc.get("serving"):
                plate_targets = {
                    plate: dict(
                        plate=plate,
                        slots={place: {} for place, kind in task_doc.get("slots", {}).items()
                               if kind == row["menu"]},
                        association_radius_m=0.05,
                    )
                    for plate, row in task_doc["serving"].items()
                }
        if plate_targets and self.script.get("task_dir"):
            places, plates, radii = {}, {}, {}
            for label, target in plate_targets.items():
                plate_name = target.get("plate", label)
                if plate_name not in self.serving_plates:
                    raise ValueError(f"카나페 접시가 관측 설정에 없음: {plate_name}")
                slot_names = list(target["slots"])
                for index, (place, spec) in enumerate(target["slots"].items()):
                    if place in places:
                        raise ValueError(f"중복 카나페 칸: {place}")
                    offset = spec.get("plate_offset")
                    if offset is None:
                        pitch = min(0.056, 0.70 * self.serving_plates[plate_name]["radius"])
                        offset = [0, (index - (len(slot_names) - 1) / 2) * pitch]
                    places[place] = np.asarray(offset, float)
                    plates[place] = plate_name
                    radii[place] = float(target.get("association_radius_m",
                                                    0.5 * float(target.get("pitch", 0.056))))
            self.canape_cfg = dict(places=places, plates=plates, radii=radii, radius=min(radii.values()))
            from .canape.plate import fixture_geoms
            from cooke.tasks.canape.rules import validate_serving_layout
            from .state_rules import task_documents

            self.canape_fixture_geoms = fixture_geoms(model, self.serving_plates, self.containers)
            validate_serving_layout(task_documents()[0], plates)
            for i, it in enumerate(self.items):
                if i in self.dab_geoms:
                    continue
                dabs = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{PREFIX}{it['name']}_spread_dab{k}")
                        for k in range(64)]  # fmt: skip
                if any(g >= 0 for g in dabs):
                    self.dab_geoms[i] = np.array([g for g in dabs if g >= 0], dtype=int)
        self.served_cfg = dict(self.script.get("served") or {})
        self.latched = set(self.recipe.get("irreversible") or ()) | {"served"}
        self.reset()

    def _work_surface(self, scratch):
        """The actual fixed collision surface underneath the plate at reset."""
        from cooke.kitchen.props import geom_points

        m = self.model
        plate = self.serving_plate
        origin = scratch.xpos[plate["body"]].copy()
        origin[2] = self.worktop + 0.01
        hit = np.empty(1, dtype=np.int32)
        groups = m.geom_group.copy()
        try:
            m.geom_group[:] = 5
            fixed = (m.body_weldid[m.geom_bodyid] == 0) & (m.body_rootid[m.geom_bodyid] != plate["body"])
            physical = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
            m.geom_group[fixed & physical] = 3
            distance = mujoco.mj_ray(
                m,
                scratch,
                origin,
                np.array([0.0, 0.0, -1.0]),
                np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8),
                1,
                plate["body"],
                hit,
            )
        finally:
            m.geom_group[:] = groups
        if distance < 0 or m.body_weldid[m.geom_bodyid[int(hit[0])]] != 0:
            return None
        height = origin[2] - distance
        candidates = []
        for geom in range(m.ngeom):
            if m.body_weldid[m.geom_bodyid[geom]] != 0 or not (m.geom_contype[geom] or m.geom_conaffinity[geom]):
                continue
            points = geom_points(m, scratch, [geom])
            if not len(points):
                continue
            low, high = points.min(0), points.max(0)
            if abs(high[2] - height) > 0.01 or not np.all((low[:2] <= origin[:2]) & (origin[:2] <= high[:2])):
                continue
            candidates.append((float(np.prod(high[:2] - low[:2])), geom, low, high))
        if not candidates:
            return None
        _, geom, low, high = max(candidates, key=lambda row: row[0])
        table_body = int(m.geom_bodyid[geom])
        parts = {}
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != table_body or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
                continue
            if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            rotation = np.abs(scratch.geom_xmat[g].reshape(3, 3))
            if not np.all(np.isclose(rotation, 0, atol=1e-9) | np.isclose(rotation, 1, atol=1e-9)):
                continue
            points = geom_points(m, scratch, [g])
            lower, upper = points.min(0), points.max(0)
            if abs(upper[2] - high[2]) <= 1e-9:
                parts[g] = (lower, upper)
        if geom not in parts:
            return None
        connected = {geom}
        while True:
            additions = {
                g
                for g, (lower, upper) in parts.items()
                if g not in connected
                and any(
                    np.all(lower[:2] <= parts[p][1][:2] + 1e-9) and np.all(upper[:2] >= parts[p][0][:2] - 1e-9)
                    for p in connected
                )
            }
            if not additions:
                break
            connected.update(additions)
        regions = [dict(low=parts[g][0], high=parts[g][1]) for g in sorted(connected)]
        low = np.min([r["low"] for r in regions], axis=0)
        high = np.max([r["high"] for r in regions], axis=0)
        axes = [np.unique(np.round([r[edge][k] for r in regions for edge in ("low", "high")], 12)) for k in (0, 1)]
        gaps = []
        for x0, x1 in zip(axes[0][:-1], axes[0][1:]):
            for y0, y1 in zip(axes[1][:-1], axes[1][1:]):
                point = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
                if not any(
                    np.all(point >= r["low"][:2] - 1e-9) and np.all(point <= r["high"][:2] + 1e-9) for r in regions
                ):
                    gaps.append(dict(low=np.array([x0, y0]), high=np.array([x1, y1])))
        return dict(
            name="table",
            body=int(m.body_rootid[table_body]),
            geoms=sorted(connected),
            low=low,
            high=high,
            regions=regions,
            gaps=gaps,
        )

    def reset(self) -> None:
        from cooke.evaluation.stability import PoseWindow

        self.placement_history = PoseWindow(model=self.model)
        n = len(self.items)
        self.events: list[dict] = []
        self.touched = np.zeros((n, max(len(self.hands), 1)), dtype=bool)
        self.lifted = np.zeros(n, dtype=bool)
        self.last_holder = [None] * n
        self.last_location = [None] * n
        self._held_at: dict[int, tuple] = {}
        self.sauce_dwell: dict[tuple[int, int], float] = {}
        self.sauces_on: dict[int, set[str]] = {i: set() for i in self.sauce_targets}
        self.step_since: dict[str, float | None] = {s: None for s in STEP_IDS}
        self.step_done: dict[str, float | None] = {s: None for s in STEP_IDS}
        self.violations: set[str] = set()
        self.ever_on: set[str] = set()
        self.profile = dict(self.script["profile"])
        self.sauce_beads: dict[int, dict[str, int]] = {i: {} for i in self.sauce_targets}
        self.cut_done: dict[str, float] = {}
        self.done_claims: list[dict] = []
        self._pending_claim: dict | None = None
        self._served_claimed = False
        self._t_last = None
        self._canape_bindings: dict[str, str] = {}
        self._canape_binding_missing_since: dict[str, float] = {}
        self.state: dict = {}

    def set_profile(self, profile: Mapping[str, Any]) -> None:
        check_profile(profile, self.script)
        self.profile = dict(profile)

    def robot_done(self, text: str = "") -> None:
        """The robot says the sandwich is done (a runner calls this when the robot's model declares it finished). The
        claim serves the sandwich if, now or within ``served.claim_grace_s``, it is closed on the serving plate in the serving
        area and nobody holds it; otherwise it is logged as a ``premature_done`` event."""
        claim = dict(t=round(float(self.data.time), 3), text=str(text)[:200], valid=None)
        self.done_claims.append(claim)
        self._pending_claim = claim

    def _event(self, kind: str, **details) -> None:
        self.events.append(dict(t=round(float(self.data.time), 3), kind=kind, **details))

    def _holders(self, *, exclude_actors=()) -> tuple[list, np.ndarray]:
        """(holder per item: (actor, hand) or None, touch matrix this tick) from one pass over the contacts."""
        n = len(self.items)
        holders = [None] * n
        touch = np.zeros((n, max(len(self.hands), 1)), dtype=bool)
        ncon = int(self.data.ncon)
        if not ncon:
            return holders, touch
        pairs = np.asarray(self.data.contact.geom[:ncon], dtype=int)
        close = np.asarray(self.data.contact.dist[:ncon]) <= 0.001
        pairs = pairs[close]
        normal = (np.asarray(self.data.contact.frame[:ncon, :3])[close] if ROBOT_PINCH_HOLD
                  else np.zeros((len(pairs), 3)))
        left = np.concatenate([pairs[:, 0], pairs[:, 1]])
        right = np.concatenate([pairs[:, 1], pairs[:, 0]])
        outward = np.concatenate([normal, -normal])
        keep = (self.geom_item[left] >= 0) & (self.geom_hand[right] >= 0)
        items, hands, fingers = self.geom_item[left[keep]], self.geom_hand[right[keep]], self.geom_finger[right[keep]]
        outward = outward[keep]
        touch[items, hands] = True
        bodies: dict[tuple[int, int], set] = {}
        pushes: dict[tuple[int, int, int], list] = {}
        for i, h, f, n in zip(items.tolist(), hands.tolist(), fingers.tolist(), outward):
            bodies.setdefault((i, h), set()).add(f)
            pushes.setdefault((i, h, f), []).append(n)
        for (i, h), fs in bodies.items():
            if len(fs) >= 2 and self.hands[h][0] not in exclude_actors:
                if ROBOT_PINCH_HOLD and self.hands[h][0] == "robot" and not self._pinched(i, h, fs, pushes):
                    continue
                holders[i] = self.hands[h] if holders[i] is None else holders[i]
        return holders, touch

    @staticmethod
    def _pinched(item, hand, fingers, pushes) -> bool:
        """Two fingers of ``hand`` push ``item`` from opposite sides (their mean contact normals oppose)."""
        return _pinched_pushes({f: pushes[(item, hand, f)] for f in fingers})

    def _steady(self, holders: list, touch: np.ndarray) -> list:
        """Holders with a grace: an item stays held by its last hand for ``HOLD_GRACE_S`` after the grip was last
        seen, and up to ``HOLD_TOUCH_S`` while that hand still touches it (a dex grip's finger contacts come and go
        tick to tick)."""
        t = float(self.data.time)
        for i, h in enumerate(holders):
            if h is not None:
                self._held_at[i] = (h, t)
                continue
            last = self._held_at.get(i)
            if last is None:
                continue
            hand, since = last
            touching = bool(touch[i, self.hands.index(hand)])
            if t - since <= HOLD_GRACE_S or (touching and t - since <= HOLD_TOUCH_S):
                holders[i] = hand
            else:
                del self._held_at[i]
        return holders

    def _local(self, points: np.ndarray, body: int) -> np.ndarray:
        return (points - self.data.xpos[body]) @ self.data.xmat[body].reshape(3, 3)

    def _half_boxes(self, root: int) -> list:
        """[(tag, (low, high))] of a toaster's independently controlled halves, in its root frame: its hidden box sites
        ``..._half_<tag>`` (toaster_4slot_30mm_dualcontrol); [] for an ordinary toaster."""
        model, data = self.model, self.data
        mujoco.mj_kinematics(model, data)
        out = []
        for s in range(model.nsite):
            name = model.site(s).name or ""
            body = int(model.site_bodyid[s])
            while body > 0 and body != root:
                body = int(model.body_parentid[body])
            if body != root or "_half_" not in name:
                continue
            centre = self._local(data.site_xpos[s][None], root)[0]
            rot = data.xmat[root].reshape(3, 3).T @ data.site_xmat[s].reshape(3, 3)
            half = np.abs(rot) @ model.site_size[s]
            out.append((name.rsplit("_half_", 1)[1], (centre - half, centre + half)))
        return sorted(out)

    def _toaster_slices(self, where: Mapping[str, str], key: str) -> list[str]:
        """Bread in one heater, shared by live and candidate observations."""
        return sorted(
            self.items[i]["name"] for i in self.breads if where.get(self.items[i]["name"]) == f"toaster:{key}"
        )

    def _locations(self, pos: np.ndarray, holders: list) -> list[str]:
        """Where each item is (see the module docstring), vectorised per container kind."""
        n = len(self.items)
        where = [""] * n
        fallen = pos[:, 2] < self.worktop - FALLEN_BELOW_M
        plate_masks = []
        for name, plate in (getattr(self, "serving_plates", None) or {"plate": self.serving_plate}).items():
            pl = self._local(pos, plate["body"])
            mask = (
                (np.hypot(pl[:, 0], pl[:, 1]) <= plate["radius"] + 0.01)
                & (pl[:, 2] > plate["lo"][2] - 0.01)
                & (pl[:, 2] < plate["hi"][2] + PLATE_STACK_M)
            )
            plate_masks.append(("serving_plate" if plate is self.serving_plate else f"plate:{name}", mask))
        boxes = []
        for c in self.containers.get("toaster", []):
            fixture = next((f for _, f in getattr(self, "_toaster_rules", ()) if f.root == c["body"]), None)
            if fixture is not None and hasattr(fixture, "box"):
                from cooke.kitchen.effects.toast import toaster_contains

                half = c["label"].rsplit("/", 1)[-1] if len(fixture.groups) > 1 else None
                inside = toaster_contains(fixture, self.data, pos, half=half)
            else:
                loc = self._local(pos, c["body"])
                inside = (
                    np.all((loc[:, :2] >= c["lo"][:2] - 0.005) & (loc[:, :2] <= c["hi"][:2] + 0.005), axis=1)
                    & (loc[:, 2] <= c["hi"][2] + 0.02)
                    & (loc[:, 2] >= c["lo"][2] - 0.01)
                )
            boxes.append((f"toaster:{c['label']}", inside))
        boxes.extend(plate_masks)
        for c in self.containers.get("bowl", []):
            loc = self._local(pos, c["body"])
            inside = (
                (np.hypot(loc[:, 0], loc[:, 1]) <= c["radius"] + 0.005)
                & (loc[:, 2] <= c["hi"][2] + 0.04)
                & (loc[:, 2] >= c["lo"][2] - 0.01)
            )
            boxes.append((f"bowl:{c['label']}", inside))
        for kind in ("bread_shelf", "board", "tray"):
            for c in self.containers.get(kind, []):
                loc = self._local(pos, c["body"])
                inside = (
                    np.all((loc[:, :2] >= c["lo"][:2] - 0.01) & (loc[:, :2] <= c["hi"][:2] + 0.01), axis=1)
                    & (loc[:, 2] <= c["hi"][2] + 0.06)
                    & (loc[:, 2] >= c["lo"][2] - 0.02)
                )
                inside &= self.item_bodies != c["body"]
                boxes.append((kind if kind != "board" else f"board:{c['label']}", inside))
        parked = self.model.body_gravcomp[self.item_bodies] > 0.5
        for i in range(n):
            if parked[i] and (self.items[i]["kind"] == "whole" or self.items[i].get("cut_of")):
                where[i] = "cut" if self.items[i]["kind"] == "whole" else "uncut"
            elif holders[i] is not None:
                where[i] = f"held:{holders[i][0]}:{holders[i][1]}"
            elif fallen[i]:
                where[i] = "fallen"
            else:
                where[i] = next((label for label, mask in boxes if mask[i]), "table")
        return where

    def _lying(self, i: int) -> bool:
        """Whether item ``i`` lies flat: its thinnest local box axis within 35 deg of vertical."""
        it = self.items[i]
        k = int(np.argmin(np.asarray(it["hi"]) - np.asarray(it["lo"])))
        return abs(float(self.data.xmat[it["body"]].reshape(3, 3)[2, k])) > math.cos(math.radians(35.0))

    def _toast_level(self, i: int) -> int:
        g = self.toast_geom.get(i)
        if g is None:
            return 0
        mats = self.toast_mats[i]
        m = int(self.model.geom_matid[g])
        return mats.index(m) if m in mats else self.toast_start[i]

    def _spreads(self, i: int) -> dict[str, int]:
        dabs = self.dab_geoms.get(i)
        if dabs is None or not len(dabs):
            return {}
        rgba = self.model.geom_rgba[dabs]
        shown = rgba[:, 3] > 0
        if not shown.any():
            return {}
        from cooke.kitchen.effects.spread import KINDS

        names, colours = list(KINDS), np.array([KINDS[k][:3] for k in KINDS])
        out: dict[str, int] = {}
        for c in rgba[shown, :3]:
            k = names[int(np.argmin(np.linalg.norm(colours - c, axis=1)))]
            out[k] = out.get(k, 0) + 1
        return out

    def _update_beads(self, holders: list) -> None:
        """Measure sauce on configured food surfaces; assembly membership is checked separately."""
        if not len(self.all_beads):
            return
        shown = self.model.geom_rgba[self.all_beads, 3] > 0
        if not shown.any():
            return
        beads, owners = self.model.geom_pos[self.all_beads[shown]], self.bead_owner[shown]
        margin = float(self.sauce_cfg.get("bead_margin_m", 0.006))
        need = int(self.sauce_cfg.get("min_beads", 3))
        for i in self.sauce_targets:
            it = self.items[i]
            loc = self._local(beads, it["body"])
            on = np.all((loc >= it["lo"] - margin) & (loc <= it["hi"] + margin), axis=1)
            if not on.any():
                continue
            counts = np.bincount(owners[on], minlength=len(self.items))
            for b in np.flatnonzero(counts).tolist():
                sauce = self.items[b]["ingredient"]
                self.sauce_beads[i][sauce] = int(counts[b])
                if counts[b] >= need and sauce not in self.sauces_on[i]:
                    self.sauces_on[i].add(sauce)
                    actor = holders[b][0] if holders[b] else None
                    self._event("sauce_applied", sauce=sauce, item=self.items[b]["name"], bread=it["name"], actor=actor,
                                beads=int(counts[b]))  # fmt: skip

    def _update_sauces(self, pos: np.ndarray, holders: list, dt: float) -> None:
        """The tip rule, for bottles built without sauce beads."""
        cfg = self.sauce_cfg
        tip_cos = math.cos(math.radians(float(cfg.get("tip_degrees", 100.0))))
        low, high = cfg.get("nozzle_above_bread_m", [0.0, 0.15])
        margin = float(cfg.get("footprint_margin_m", 0.01))
        dwell = float(cfg.get("dwell_s", 0.5))
        for b in self.bottles:
            if b in self.bead_geoms:
                continue
            body = self.items[b]["body"]
            rot = self.data.xmat[body].reshape(3, 3)
            if rot[2, 2] > tip_cos:
                for key in [k for k in self.sauce_dwell if k[0] == b]:
                    self.sauce_dwell.pop(key)
                continue
            nozzle = self.data.xpos[body] + rot @ self.nozzle_local[b]
            for i in self.breads:
                it = self.items[i]
                loc = self._local(nozzle[None, :], it["body"])[0]
                over = np.all(loc[:2] >= it["lo"][:2] - margin) and np.all(loc[:2] <= it["hi"][:2] + margin)
                height = float(nozzle[2] - pos[i][2])
                key = (b, i)
                if over and low <= height <= high:
                    self.sauce_dwell[key] = self.sauce_dwell.get(key, 0.0) + dt
                    sauce = self.items[b]["ingredient"]
                    if self.sauce_dwell[key] >= dwell and sauce not in self.sauces_on[i]:
                        self.sauces_on[i].add(sauce)
                        actor = holders[b][0] if holders[b] else None
                        self._event(
                            "sauce_applied", sauce=sauce, item=self.items[b]["name"], bread=it["name"], actor=actor
                        )
                else:
                    self.sauce_dwell.pop(key, None)

    def supported_items(self, base: str, *, grasp: str | None = None) -> list[str]:
        """Food connected above ``base`` by current loaded support, bottom first.

        Used when transporting an assembled stack from any work surface. The
        primary grasp may already touch the closing hand; other held members
        remain excluded. The executor separately validates grasp ownership.
        """
        from cooke.evaluation.placement import supported_bodies

        root = next((it for it in self.items if it["name"] == base), None)
        if root is None or root["kind"] in ("tool", "sauce", "whole", "support"):
            return []
        rotation = self.data.xmat[self.item_bodies].reshape(-1, 3, 3)
        positions = self.data.xpos[self.item_bodies] + np.einsum("nij,nj->ni", rotation, self.item_centres)
        holders, _ = self._holders()
        food = [
            i
            for i, item in enumerate(self.items)
            if item["kind"] not in ("tool", "sauce", "whole", "support")
            and self.model.body_gravcomp[item["body"]] < 0.5
        ]
        held = {self.items[i]["body"] for i in food if holders[i] is not None and self.items[i]["name"] != grasp}
        if root["body"] in held or self.model.body_gravcomp[root["body"]] >= 0.5:
            return []
        supported = supported_bodies(
            self.model,
            self.data,
            root["body"],
            {self.items[i]["body"]: positions[i] for i in food},
            held=held,
            require_settled=False,
        )
        members = [i for i in food if self.items[i]["body"] in supported]
        local = self._local(positions[members], root["body"])
        within = np.all(
            np.abs(local[:, :2] - (root["lo"][:2] + root["hi"][:2]) / 2)
            <= (root["hi"][:2] - root["lo"][:2]) / 2 + 0.02,
            axis=1,
        )
        return [base] + [
            self.items[i]["name"]
            for i in sorted((i for i, inside in zip(members, within) if inside), key=lambda i: positions[i][2])
        ]

    def _assembly(self, food, pos, holders, support_body, *, support_contacts=None):
        """Measure assembly membership once for every support and caller."""
        food.sort(key=lambda i: pos[i][2])
        from cooke.evaluation.placement import (
            supported_bodies,
        )

        from cooke.evaluation.physical_state import read_contacts

        food_bodies = {self.items[i]["body"] for i in food}
        held_food = {self.items[i]["body"] for i in food if holders[i] is not None}
        if support_contacts is None:
            support_contacts = read_contacts(self.model, self.data, food_bodies | {support_body})
        supported = supported_bodies(
            self.model,
            self.data,
            support_body,
            {self.items[i]["body"]: pos[i] for i in food},
            held=held_food,
            contacts=support_contacts,
            require_settled=False,
        )
        food = [i for i in food if self.items[i]["body"] in supported]
        breads = [i for i in food if self.items[i]["kind"] == "bread" and self._lying(i)]
        bottom = breads[0] if breads else None
        layers, top = [], None
        if bottom is not None:
            it = self.items[bottom]
            on_bottom = supported_bodies(
                self.model,
                self.data,
                it["body"],
                {self.items[i]["body"]: pos[i] for i in food},
                held=held_food,
                contacts=support_contacts,
                require_settled=False,
            )
            loc = self._local(pos[food], it["body"])
            for i, l in zip(food, loc):
                if i == bottom:
                    continue
                within = np.all(
                    np.abs(l[:2] - (it["lo"][:2] + it["hi"][:2]) / 2) <= (it["hi"][:2] - it["lo"][:2]) / 2 + 0.02
                )
                if within and self.items[i]["body"] in on_bottom:
                    layers.append(i)
            upper = [i for i in layers if self.items[i]["kind"] == "bread" and self._lying(i)]
            fillings = [i for i in layers if self.items[i]["kind"] != "bread"]
            if upper:
                cand = max(upper, key=lambda i: pos[i][2])
                lid = self.items[cand]
                local = self._local(pos[fillings], lid["body"])
                covered = np.all(
                    np.abs(local[:, :2] - (lid["lo"][:2] + lid["hi"][:2]) / 2)
                    <= (lid["hi"][:2] - lid["lo"][:2]) / 2 + 0.02
                )
                centres = {self.items[i]["body"]: pos[i] for i in food}

                def above(body):
                    return supported_bodies(
                        self.model,
                        self.data,
                        body,
                        centres,
                        held=held_food,
                        contacts=support_contacts,
                        require_settled=False,
                    )

                on_lid = above(lid["body"]) if covered else set()
                if covered and all(
                    self.items[i]["body"] not in on_lid
                    and (pos[cand][2] > pos[i][2] or lid["body"] in above(self.items[i]["body"]))
                    for i in fillings
                ):
                    top = cand
        return food, bottom, layers, top, support_contacts, held_food

    def assembly(self, support=None):
        """Current assembly measured by the engine, on the plate or another support."""
        if support is None or support == self.serving_plate["name"]:
            return dict((self.state or {}).get("sandwich", {}))
        container = next((c for group in self.containers.values() for c in group if c["name"] == support), None)
        if container is None:
            raise ValueError(f"Unknown assembly support: {support}")
        rotation = self.data.xmat[self.item_bodies].reshape(-1, 3, 3)
        pos = self.data.xpos[self.item_bodies] + np.einsum("nij,nj->ni", rotation, self.item_centres)
        owners = (self.state or {}).get("holders", {})
        holders = [owners.get(it["name"]) for it in self.items]
        food = [
            i
            for i, it in enumerate(self.items)
            if it["kind"] not in ("tool", "sauce", "whole", "support") and self.model.body_gravcomp[it["body"]] < 0.5
        ]
        _, bottom, layers, top, _, _ = self._assembly(food, pos, holders, container["body"])
        name = lambda i: None if i is None else self.items[i]["name"]
        return dict(
            bottom=name(bottom),
            top=name(top),
            closed=top is not None,
            stack=[] if bottom is None else [name(bottom), *map(name, layers)],
        )

    def observe(self) -> dict:
        """Update from the current data and return the symbolic state (also kept as ``self.state``)."""
        t = float(self.data.time)
        dt = 0.0 if self._t_last is None else max(t - self._t_last, 0.0)
        self._t_last = t
        rot = self.data.xmat[self.item_bodies].reshape(-1, 3, 3)
        pos = self.data.xpos[self.item_bodies] + np.einsum("nij,nj->ni", rot, self.item_centres)
        holders, touch = self._holders()
        holders = self._steady(holders, touch)
        where = self._locations(pos, holders)
        from cooke.evaluation.placement import supported_bodies

        settled_supports = {}
        for board in self.containers.get("board", []):
            local = self._local(pos, board["body"])
            over_board = np.all(
                (local[:, :2] >= board["lo"][:2] - 0.01) & (local[:, :2] <= board["hi"][:2] + 0.01), axis=1
            )
            pieces = {
                it["body"]: pos[i]
                for i, it in enumerate(self.items)
                if over_board[i] and holders[i] is None and it["body"] != board["body"]
            }
            if not pieces:
                continue
            supported = supported_bodies(self.model, self.data, board["body"], pieces, history=self.placement_history)
            for i, it in enumerate(self.items):
                if it["body"] in supported:
                    settled_supports.setdefault(it["name"], []).append(board["label"])
                    if where[i] == "table":
                        where[i] = f"board:{board['label']}"
        new_touch = touch & ~self.touched
        for i, h in zip(*np.nonzero(new_touch)):
            self._event("touch", item=self.items[i]["name"], actor=self.hands[h][0], hand=self.hands[h][1])
        self.touched |= touch
        for i, it in enumerate(self.items):
            if holders[i] is not None and not self.lifted[i] and pos[i][2] > it["start"][2] + LIFT_M:
                self.lifted[i] = True
                self._event("lift", item=it["name"], actor=holders[i][0], hand=holders[i][1])
            if self.last_holder[i] is not None and holders[i] is None and where[i] != self.last_location[i]:
                self._event("place", item=it["name"], actor=self.last_holder[i][0], where=where[i])
            self.last_holder[i] = (
                holders[i] if holders[i] is not None else (self.last_holder[i] if where[i].startswith("held") else None)
            )
            if holders[i] is None:
                self.last_location[i] = where[i]
        self._update_sauces(pos, holders, dt)
        self._update_beads(holders)
        for i in self.wholes:
            name = self.items[i]["name"]
            if where[i] == "cut" and name not in self.cut_done:
                self.cut_done[name] = t
                knife = next((k for k in self.knives if holders[k] is not None), None)
                actor = holders[knife][0] if knife is not None else None
                self._event("cut", item=name, actor=actor)
                for k in self.cut_slices:
                    if self.items[k]["cut_of"] == name:
                        self.items[k]["start"] = pos[k].copy()
        on_plate = [i for i in range(len(self.items)) if where[i] == "serving_plate"]
        food = [
            i for i in on_plate if self.items[i]["kind"] not in ("tool", "sauce", "whole", "support")
        ]
        from cooke.evaluation.placement import (
            contacting_food,
            plate_on_fixture,
            read_contacts,
            supported_bodies,
        )

        food_bodies = {self.items[i]["body"] for i in food}
        support_contacts = None
        if self.canape_cfg is not None:
            contact_food = {it["body"] for it in self.items if it["kind"] not in ("tool", "sauce", "whole")}
            support_contacts = read_contacts(
                self.model, self.data, contact_food | {p["body"] for p in self.serving_plates.values()}
            )
        food, bottom, layers, top, support_contacts, held_food = self._assembly(
            food, pos, holders, self.serving_plate["body"], support_contacts=support_contacts
        )
        sandwich_breads = [i for i in (bottom, top) if i is not None]
        toast = {self.items[i]["name"]: self._toast_level(i) for i in self.breads}
        sauces = {self.items[i]["name"]: sorted(self.sauces_on[i]) for i in self.sauce_targets if self.sauces_on[i]}
        spreads = {self.items[i]["name"]: s for i in self.breads if (s := self._spreads(i))}
        inside = [i for i in layers if i != top]
        counts: dict[str, int] = {}
        for i in inside:
            counts[self.items[i]["ingredient"]] = counts.get(self.items[i]["ingredient"], 0) + 1
        on_bread_sauces = sorted(
            {s for i in [*sandwich_breads, *inside] for s in self.sauces_on.get(i, ())}
            | {k for i in sandwich_breads for k in self._spreads(i)}
        )
        plate_body = self.serving_plate["body"]
        plate_served = self.serve_site >= 0 and self._inside_site(self.data.xpos[plate_body], self.serve_site)
        nobody_holds = all(holders[i] is None for i in on_plate)
        plate_fingers = {}
        plate_geoms = set(self.serving_plate["geoms"])
        for c in self.data.contact[: self.data.ncon]:
            if c.dist > 0.001:
                continue
            other = c.geom2 if c.geom1 in plate_geoms else c.geom1 if c.geom2 in plate_geoms else -1
            if other >= 0 and self.geom_hand[other] >= 0:
                hand = int(self.geom_hand[other])
                plate_fingers.setdefault(hand, set()).add(int(self.geom_finger[other]))
        plate_released = not any(len(fingers) >= 2 for fingers in plate_fingers.values())
        plate_supported = plate_on_fixture(self.model, self.data, plate_body, history=self.placement_history)
        settled = supported_bodies(
            self.model,
            self.data,
            plate_body,
            {self.items[i]["body"]: pos[i] for i in food},
            held=held_food,
            contacts=support_contacts,
            history=self.placement_history,
        )
        if bottom is not None and self.items[bottom]["body"] in settled:
            settled &= {self.items[bottom]["body"]} | supported_bodies(
                self.model,
                self.data,
                self.items[bottom]["body"],
                {self.items[i]["body"]: pos[i] for i in food if self.items[i]["body"] in settled},
                held=held_food,
                contacts=support_contacts,
                require_settled=False,
                history=self.placement_history,
            )
        else:
            settled = set()
        assembly_settled = bottom is not None and all(self.items[i]["body"] in settled for i in [bottom, *layers])
        nobody_holds = nobody_holds and plate_released
        physical = top is not None and plate_served and nobody_holds and plate_supported and assembly_settled
        if self.served_cfg.get("robot_says_done", False):
            claim = self._pending_claim
            claim_expired = claim is not None and t - claim["t"] > float(self.served_cfg.get("claim_grace_s", 3.0))
            if claim is not None and physical and not claim_expired:
                claim["valid"], claim["valid_at"] = True, round(t, 3)
                self._served_claimed, self._pending_claim = True, None
                self._event("robot_done", valid=True, said_at=claim["t"], text=claim.get("text", ""))
            elif claim_expired:
                claim["valid"] = False
                self._pending_claim = None
                checks = (
                    ("claim_within_grace", False),
                    ("closed", top is not None),
                    ("plate_in_serving_area", plate_served),
                    ("released", nobody_holds),
                    ("plate_on_fixture", plate_supported),
                    ("assembly_settled", assembly_settled),
                )
                missing = [k for k, ok in checks if not ok]
                self._event("premature_done", said_at=claim["t"], text=claim.get("text", ""), missing=missing)
            served = physical and self._served_claimed
        else:
            served = physical
        now = dict(
            bottom_bread=bottom is not None,
            toast=bool(sandwich_breads) and all(self._toast_level(i) >= 1 for i in sandwich_breads),
            sauce=bool(on_bread_sauces),
            cheese=any(self.items[i]["kind"] == "cheese" for i in inside),
            fillings=any(self.items[i]["kind"] == "filling" for i in inside),
            top_bread=top is not None,
            cut=bool(self.cut_done),
            served=served,
        )
        dwell = float(self.recipe.get("dwell_s", 0.5))
        for s, ok in now.items():
            if ok:
                self.step_since[s] = t if self.step_since[s] is None else self.step_since[s]
                if self.step_done[s] is None and t - self.step_since[s] >= dwell:
                    self.step_done[s] = t
                    self._event("step_done", step=s)
            else:
                self.step_since[s] = None
                if self.step_done[s] is not None and s not in self.latched:
                    self.step_done[s] = None
                    self._event("step_undone", step=s)
        food_bodies = {it["body"] for it in self.items if it["kind"] not in ("tool", "sauce", "support")}
        touched_food = contacting_food(self.model, self.data, plate_body, food_bodies)
        if self.canape_cfg is not None:
            for plate_entry in self.serving_plates.values():
                touched_food |= contacting_food(self.model, self.data, plate_entry["body"], food_bodies)
        self.ever_on |= {it["ingredient"] for it in self.items if it["body"] in touched_food} | set(on_bread_sauces)
        bad = self.ever_on & set(self.profile.get("must_not") or ())
        for v in sorted(bad - self.violations):
            self.violations.add(v)
            self._event("safety_violation", what=v)
        if self.work_surface is not None:
            from types import SimpleNamespace
            from cooke.evaluation.placement import placement_status
            from cooke.evaluation.physical_state import read_contacts

            surface = self.work_surface
            contacts = read_contacts(
                self.model,
                self.data,
                {int(self.model.body_rootid[it["body"]]) for it in self.items} | {surface["body"]},
                support_geoms=surface["geoms"],
            )
            contacting = {body for contact in contacts for body in (contact.body_a, contact.body_b)}
            for i, it in enumerate(self.items):
                root = int(self.model.body_rootid[it["body"]])
                if holders[i] is not None or root == surface["body"] or root not in contacting:
                    continue
                result = placement_status(
                    self.model,
                    self.data,
                    SimpleNamespace(body_id=it["body"]),
                    released=holders[i] is None,
                    required_support_geoms=surface["geoms"],
                    history=self.placement_history,
                    contacts=contacts,
                )
                if result["satisfied"]:
                    settled_supports.setdefault(it["name"], []).append(surface["name"])
        self.state = dict(
            t=t,
            tick=self._state_tick(t),
            where={it["name"]: where[i] for i, it in enumerate(self.items)},
            holders={it["name"]: list(holders[i]) for i, it in enumerate(self.items) if holders[i] is not None},
            settled_supports=settled_supports,
            finalization=dict(
                checks=dict(
                    closed=top is not None,
                    plate_in_serving_area=bool(plate_served),
                    released=bool(nobody_holds),
                    plate_on_fixture=bool(plate_supported),
                    assembly_settled=bool(assembly_settled),
                    robot_claim=(bool(self._served_claimed) if self.served_cfg.get("robot_says_done", False) else True),
                ),
                dwell_required_s=dwell,
                dwell_remaining_s=max(0.0, dwell - (t - self.step_since["served"])) if served else None,
            ),
            sandwich=dict(
                stack=[self.items[i]["name"] for i in [bottom, *layers] if i is not None] if bottom is not None else [],
                bottom=self.items[bottom]["name"] if bottom is not None else None,
                top=self.items[top]["name"] if top is not None else None,
                inside={k: v for k, v in sorted(counts.items())},
                layers=[self.items[i]["ingredient"] for i in inside],
                bread_colours=[self.items[i]["colour"] for i in sandwich_breads],
                toast=[TOAST_NAMES[self._toast_level(i)] for i in sandwich_breads],
                sauces=on_bread_sauces,
                closed=top is not None,
                plate_in_serving_area=bool(plate_served),
                released=bool(nobody_holds),
                plate_on_fixture=bool(plate_supported),
                plate_released=bool(plate_released),
                assembly_settled=bool(assembly_settled),
                settled_stack=(
                    [self.items[i]["name"] for i in [bottom, *layers] if self.items[i]["body"] in settled]
                    if bottom is not None and self.items[bottom]["body"] in settled
                    else []
                ),
            ),
            sauce_beads={
                self.items[i]["name"]: dict(self.sauce_beads[i]) for i in self.sauce_targets if self.sauce_beads[i]
            },
            cut={self.items[i]["name"]: self.cut_done.get(self.items[i]["name"]) for i in self.wholes},
            robot_done=[dict(c) for c in self.done_claims],
            toast_levels=toast,
            bread_states={
                self.items[i]["name"]: dict(
                    colour=self.items[i]["colour"],
                    toast=toast[self.items[i]["name"]],
                    location=where[i],
                    held_by=list(holders[i]) if holders[i] is not None else None,
                )
                for i in self.breads
            },
            sauces_on=sauces,
            spreads=spreads,
            steps={
                s: dict(
                    now=now[s] and (s != "served" or t - self.step_since[s] >= dwell),
                    done_at=self.step_done[s],
                )
                for s in STEP_IDS
            },
            violations=sorted(self.violations),
        )
        if self.canape_cfg is not None:
            self.state["canape"] = self._canape(pos, holders, where, supported_bodies, support_contacts)
        self._observation_context = self._evaluation_context()
        return self.state

    def _canape(self, pos, holders, where, supported_bodies, contacts) -> dict:
        """Track three logical canapes per menu plate, independent of their plate coordinates."""
        from .canape.plate import centre_over_plate, fixture_supported_bases
        from .state_rules import task_documents
        from cooke.evaluation.placement import IndexedSupportContacts

        contacts = IndexedSupportContacts(contacts)

        doc = task_documents()[0]
        cfg = self.canape_cfg
        need = int((doc.get("cheese") or {}).get("min_dabs", 3))
        minimum_volume = (doc.get("cheese") or {}).get("min_volume_ml")
        available = [i for i, it in enumerate(self.items) if holders[i] is None and it["kind"] != "tool"]
        food = {self.items[i]["body"]: pos[i] for i in available}
        plate_support = {
            name: supported_bodies(self.model, self.data, plate["body"], food, held=set(),
                                   contacts=contacts, require_settled=False)
            for name, plate in self.serving_plates.items()
        }
        cheese_on = {
            it["name"]: int(self._spreads(i).get("cream_cheese", 0))
            for i, it in enumerate(self.items) if it["kind"] == "base"
        }
        cream_volume = {}
        if minimum_volume is not None:
            from cooke.kitchen.effects.cream_extrusion import GRID, geometry_volume_ml

            for it in self.items:
                if it["kind"] != "base":
                    continue
                label = PREFIX + it["name"]
                if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_NUMERIC, label + "_cream_target") >= 0:
                    geoms = [self.model.geom(f"{label}_cream_cell{k}").id for k in range(len(GRID))]
                    cream_volume[it["name"]] = geometry_volume_ml(self.model, geoms)
        places = cfg["places"]
        by_plate = {}
        plate_food = {}
        for i in available:
            body = self.items[i]["body"]
            for plate_name, supported in plate_support.items():
                if body not in supported:
                    continue
                plate_food.setdefault(plate_name, []).append(self.items[i]["name"])
                if self.items[i]["kind"] != "base" or not self._lying(i):
                    continue
                plate_body = self.serving_plates[plate_name]["body"]
                if body in supported_bodies(self.model, self.data, plate_body,
                                            {body: pos[i]}, held=set(), contacts=contacts,
                                            require_settled=False):
                    by_plate.setdefault(plate_name, []).append(i)
        bindings = getattr(self, "_canape_bindings", {})
        valid = {}
        for place in places:
            plate_name = cfg["plates"][place]
            recipe = (doc.get("canapes") or {}).get((doc.get("slots") or {}).get(place), {})
            valid[place] = {self.items[i]["name"]: i for i in by_plate.get(plate_name, [])
                            if self.items[i]["ingredient"] == recipe.get("base")}
        from .canape.bindings import choose_place, retain_bindings

        bindings, self._canape_binding_missing_since = retain_bindings(
            bindings, valid, getattr(self, "_canape_binding_missing_since", {}),
            float(self.data.time),
        )
        for plate_name in plate_support:
            plate_places = sorted(p for p in places if cfg["plates"][p] == plate_name)
            candidates = {name for place in plate_places for name in valid[place]}
            assigned = set(bindings.values())
            for name in sorted(candidates):
                if name in assigned:
                    continue
                free = [p for p in plate_places if p not in bindings]
                if not free:
                    break
                place = choose_place(free, name, getattr(self, "canape_reserved_places", {}))
                bindings[place] = name
                assigned.add(name)
        self._canape_bindings = bindings
        base_indices = {place: valid[place].get(bindings.get(place)) for place in places}
        bases = {self.items[i]["body"] for i in base_indices.values() if i is not None}
        on_fixture = fixture_supported_bases(self.model, self.data, bases, self.canape_fixture_geoms)
        topping_owner = {}
        for i in available:
            if self.items[i]["kind"] == "base":
                continue
            choices = [
                (float(np.linalg.norm(pos[i][:2] - pos[base][:2])), place)
                for place, base in base_indices.items()
                if base is not None and self.items[i]["body"] in plate_support[cfg["plates"][place]]
                and np.linalg.norm(pos[i][:2] - pos[base][:2]) <= cfg["radii"][place]
            ]
            if choices:
                topping_owner[i] = min(choices)[1]
        slots = {}
        for place in places:
            base = base_indices[place]
            kind = (doc.get("slots") or {}).get(place)
            recipe = (doc.get("canapes") or {}).get(kind, {})
            row = dict(kind=kind, plate=cfg["plates"][place], base=None, cheese=False,
                       toppings={t: [] for t in recipe.get("toppings", {})}, members=[])
            if base is not None and self.items[base]["ingredient"] == recipe.get("base"):
                b = self.items[base]
                row["base"] = b["name"]
                plate = self.serving_plates[row["plate"]]
                if b["body"] in on_fixture or not centre_over_plate(self.model, self.data, pos[base], plate["geoms"]):
                    row["base_served"] = False
                row["cheese"] = bool(recipe.get("cheese")) and (
                    cream_volume.get(b["name"], 0.0) >= float(minimum_volume)
                    if minimum_volume is not None else cheese_on.get(b["name"], 0) >= need
                )
                anchors = [base]
                order = recipe.get("order", list(recipe.get("toppings", {})))
                for ingredient in order:
                    supported_layer = set()
                    for anchor in anchors:
                        supported_layer |= supported_bodies(
                            self.model, self.data, self.items[anchor]["body"],
                            {self.items[i]["body"]: pos[i] for i in available if i != anchor},
                            held=set(), contacts=contacts, require_settled=False,
                        )
                    layer = [i for i in available if i != base and self.items[i]["ingredient"] == ingredient
                             and self.items[i]["body"] in supported_layer
                             and topping_owner.get(i) == place
                             and np.linalg.norm(pos[i][:2]-pos[base][:2]) <= cfg["radii"][place]]
                    row["toppings"][ingredient] = [self.items[i]["name"] for i in layer]
                    row["members"].extend(row["toppings"][ingredient])
                    anchors = layer
                    if not anchors:
                        break
            row["complete"] = bool(
                row["base"] and (row["cheese"] or not recipe.get("cheese"))
                and all(len(row["toppings"].get(t, [])) >= int(n) for t, n in recipe.get("toppings", {}).items())
            )
            slots[place] = row
        rolled = {}
        for i, it in enumerate(self.items):
            if it["ingredient"] == "salmon" and it["kind"] == "roll":
                g = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{PREFIX}{it['name']}_rolled")
                rolled[it["name"]] = bool(g >= 0 and (self.model.geom_contype[g] or self.model.geom_conaffinity[g]))
        boards = {}
        for i, it in enumerate(self.items):
            if where[i].startswith("board:") and it["kind"] != "tool":
                boards.setdefault(where[i][6:], []).append(it["name"])
        return dict(
            slots=slots,
            plate_food={plate: sorted(names) for plate, names in plate_food.items()},
            plate_base_count={plate: len(indices) for plate, indices in by_plate.items()},
            plate_base_items={plate: sorted(self.items[i]["name"] for i in indices)
                              for plate, indices in by_plate.items()},
            plate_clutter={plate: list(names) for plate, names in (getattr(self, "canape_clutter", None) or {}).items()},
            plate_crowding={plate: list(names) for plate, names in (getattr(self, "canape_crowding", None) or {}).items()},
            plate_restorable={plate: list(names) for plate, names in (getattr(self, "canape_restorable", None) or {}).items()},
            layer_misaligned={place: list(names) for place, names in (getattr(self, "canape_misaligned", None) or {}).items()},
            clutter_on_canape={place: list(names) for place, names in (getattr(self, "canape_clutter_on", None) or {}).items()},
            recovery_blocking_layers={place: list(names) for place, names in
                                      (getattr(self, "canape_recovery_blocking_layers", None) or {}).items()},
            recovery_order={place: list(names) for place, names in
                            (getattr(self, "canape_recovery_order", None) or {}).items()},
            dish_displaced=list(getattr(self, "canape_dish_displaced", None) or []),
            dish_home=list(getattr(self, "canape_dish_home", None) or []),
            dish_held=list(getattr(self, "canape_dish_held", None) or []),
            dish_places={n: list(p) for n, p in (getattr(self, "canape_dish_places", None) or {}).items()},
            cheese_on=cheese_on,
            cream_volume_ml=cream_volume,
            min_volume_ml=minimum_volume,
            min_dabs=need,
            rolled=rolled,
            boards=boards,
            nothing_held=all(h is None or (os.environ.get("CANAPE_COLLAB") == "1" and str(h[0]).startswith("robot"))
                             for h in holders),
        )

    def _inside_site(self, point, site: int) -> bool:
        local = (np.asarray(point) - self.data.site_xpos[site]) @ self.data.site_xmat[site].reshape(3, 3)
        return bool(np.all(np.abs(local) <= self.model.site_size[site]))

    def summary_text(self) -> str:
        """A compact plain-text picture of the state (for logs or a prompt)."""
        s = self.state or self.observe()
        sw = s["sandwich"]
        if sw["bottom"]:
            colours = sw["bread_colours"]
            toast = sw["toast"]
            parts = [f"{colours[0]} bread ({toast[0]})"]
            if sw["sauces"]:
                parts.append("+".join(sw["sauces"]))
            for name in sw["layers"]:
                if parts and parts[-1].split(" x")[0] == name:
                    parts[-1] = f"{name} x{int(parts[-1].split(' x')[1]) + 1}"
                else:
                    parts.append(f"{name} x1")
            parts.append(f"{colours[1]} bread ({toast[1]})" if sw["closed"] else "[open]")
            plate = "serving plate: " + " > ".join(parts)
        else:
            plate = "serving plate: empty"
        served = "in the serving area" if sw["plate_in_serving_area"] else "NOT in the serving area"
        steps = " ".join(
            f"{k}{'+' if v['done_at'] is not None else ('~' if v['now'] else '-')}" for k, v in s["steps"].items()
        )
        held = ", ".join(f"{who[0]}({who[1]}) holds {name}" for name, who in s["holders"].items()) or "nothing held"
        moved = [
            f"{n} -> {w}"
            for n, w in s["where"].items()
            if not w.startswith(("bowl:", "bread_shelf", "board", "tray", "table")) and w != "serving_plate"
        ]
        lines = [f"t={s['t']:.1f}s | {plate} | plate {served}", f"steps: {steps} | {held}"]
        cut = [n for n, at in s.get("cut", {}).items() if at is not None]
        if cut:
            lines.append("cut: " + ", ".join(cut))
        if s.get("robot_done"):
            last = s["robot_done"][-1]
            verdict = {True: "accepted", False: "too early", None: "pending"}[last["valid"]]
            lines.append(f"robot said done at t={last['t']:.1f}s ({verdict})")
        if moved:
            lines.append("elsewhere: " + ", ".join(moved[:8]))
        if s["violations"]:
            lines.append("SAFETY: " + ", ".join(s["violations"]) + " on the sandwich")
        return "\n".join(lines)

    def specification(self):
        """Effective evaluator definition for the run record, private to evaluators."""
        from copy import deepcopy
        from dataclasses import asdict
        import hashlib
        import inspect
        import json
        from . import state_rules
        from .sandwich import rules as cooke_sandwich_v8_rules
        from cooke.evaluation import placement, stability

        version = getattr(self, "score_version", "v7")
        task, atomics = state_rules.task_documents()
        source_paths = {
            Path(inspect.getfile(StateBase)),
            Path(inspect.getfile(type(self))),
            Path(state_rules.__file__),
            Path(cooke_sandwich_v8_rules.__file__),
            Path(placement.__file__),
            Path(stability.__file__),
        }
        if task.get("family") == "canape":
            from cooke.tasks.canape import rules as canape_rules
            from cooke.evaluation import food_support

            source_paths.update((Path(canape_rules.__file__), Path(food_support.__file__)))
        spec = deepcopy(
            dict(
                score_version=version,
                profile=self.profile,
                preference_enabled=getattr(self, "preference_enabled", version == "v8"),
                recipe=self.recipe,
                served=self.served_cfg,
                sauce=self.sauce_cfg,
                task_documents={"task.yaml": task, "atomics.yaml": atomics},
                goal_predicates=sorted(state_rules.goal_recipe(version).goal),
                placement=dict(version=placement.POLICY_VERSION, thresholds=asdict(placement.POLICY)),
                rule_sources={
                    str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in sorted(source_paths)
                },
            )
        )
        if task.get("family") == "canape":
            spec["canape"] = deepcopy(dict(
                layout=self.canape_cfg,
                serving_plates=self.serving_plates,
            ))
            spec["canape"] = json.loads(json.dumps(spec["canape"], default=lambda value: value.tolist()))
        spec["definition_sha256"] = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        return spec

    def _evaluation_context(self):
        """Private rule inputs captured with observations, never robot-visible state."""
        from copy import deepcopy

        return deepcopy(
            dict(
                profile=self.profile,
                ever_on=tuple(getattr(self, "ever_on", ())),
                preference_enabled=getattr(self, "preference_enabled", getattr(self, "score_version", "v7") == "v8"),
                violations=getattr(self, "preference_violations", ()),
                version=getattr(self, "score_version", "v7"),
            )
        )

    def _state_tick(self, time):
        if not hasattr(self, "_tick_period"):
            self._tick_period = float(self.model.opt.timestep)
        return round(time / self._tick_period)

    def snapshot(self, scope="live"):
        """Freeze cached observed state and its original physics instant."""
        from copy import deepcopy
        from cooke.state_engine.core.engine import StateSnapshot
        from .state_rules import observed_facts, unknown_predicates

        state = deepcopy(self.state or self.observe())
        context = deepcopy(getattr(self, "_observation_context", None) or self._evaluation_context())
        time = float(state.get("t", 0.0))
        tick = state.get("tick")
        if tick is None:
            tick = self._state_tick(time) if hasattr(self, "model") else 0
        facts = observed_facts(
            context["profile"], state, self.items, getattr(self, "containers", {}), context["version"]
        )
        facts |= self._goal_facts(state, context=context)
        return StateSnapshot(state, scope, frozenset(facts), unknown_predicates(state), f"{scope}:{tick}", context)

    def candidate_snapshot(self, qpos, time, environment=None, model_path=None, qvel=None, *, history=None):
        """Read recorded candidate states on isolated data, without simulation steps.

        History supplies measured poses, velocities and contact masks for the
        existing placement window. A terminal pose alone cannot prove settling
        or material changes; copied live effects cannot supply that evidence.
        """
        from copy import copy, deepcopy
        from cooke.state_engine.core.engine import StateSnapshot
        from .state_rules import observed_facts

        candidate = copy(self)
        for name, value in self.__dict__.items():
            if name not in ("model", "data", "_carrier", "_toaster_rules"):
                setattr(candidate, name, deepcopy(value))
        if model_path is not None:
            candidate.model = mujoco.MjModel.from_binary_path(str(model_path))
        candidate.data = mujoco.MjData(candidate.model)
        mujoco.mj_copyData(candidate.data, candidate.model, self.data)
        candidate._carrier = None
        candidate._held_at = {}
        candidate._toaster_rules = []
        frames = list(history) if history is not None else []
        if frames:
            if model_path is None:
                raise ValueError("Recorded contact masks require an isolated candidate model")
            times = [float(frame["time"]) for frame in frames]
            if any(b <= a for a, b in zip(times, times[1:])) or times[-1] > float(time):
                raise ValueError("Candidate history must advance through recorded times")
            if times[-1] != float(time) or not np.array_equal(frames[-1]["qpos"], qpos):
                raise ValueError("Candidate history must end at the evaluated pose")
        else:
            frames = [dict(qpos=qpos, qvel=qvel, time=time)]
        candidate._t_last = float(frames[0]["time"])
        for frame in frames:
            candidate.data.qpos[:] = frame["qpos"]
            if frame.get("qvel") is not None:
                candidate.data.qvel[:] = frame["qvel"]
            if frame.get("contact_masks") is not None:
                masks = np.asarray(frame["contact_masks"])
                candidate.model.geom_contype[:], candidate.model.geom_conaffinity[:] = masks.T
            if frame.get("actor_lock") is not None:
                from cooke.human.gr1_mobile_base import pelvis_lock

                record = frame["actor_lock"]
                lock = pelvis_lock(candidate.model)
                if lock is None or record.get("name") != candidate.model.equality(lock).name:
                    raise ValueError("Candidate requires a missing or foreign actor pelvis lock")
                if type(record.get("active")) is not bool:
                    raise ValueError("Candidate actor lock state must be boolean")
                candidate.data.eq_active[lock] = record["active"]
            candidate.data.time = float(frame["time"])
            mujoco.mj_forward(candidate.model, candidate.data)
            state = StateBase.observe(candidate)
        unknown = {"toast", "wanted_toast", "sauce_present", "cut", "served", "safe", "informed", "slot_met", "heating"}
        if model_path is not None:
            unknown.difference_update(("toast", "wanted_toast"))
        if environment is not None and "toasters" in environment:
            state["toaster"] = {}
            for label, fixture in getattr(self, "_toaster_rules", ()):
                row = environment["toasters"].get(fixture.name)
                if row is None:
                    continue
                for tag, group in row["groups"].items():
                    key = f"{label}/{tag}" if len(row["groups"]) > 1 else label
                    state["toaster"][key] = dict(group)
                    state["toaster"][key]["slices"] = candidate._toaster_slices(state["where"], key)
            if len(environment["toasters"]) == len(getattr(self, "_toaster_rules", ())):
                unknown.discard("heating")
        facts = observed_facts(
            self.profile, state, self.items, getattr(self, "containers", {}), getattr(self, "score_version", "v7")
        )
        tick = state.get("tick", candidate._state_tick(float(state.get("t", time))))
        return StateSnapshot(
            state,
            "candidate",
            frozenset(facts),
            frozenset(unknown),
            f"candidate:{tick}",
            candidate._evaluation_context(),
        )

    def phase_evaluation(self, task, info, phase, snapshot=None, *, rule="requires"):
        """The same measured evidence as success, with a named phase's requirements."""
        return self.task_evaluation(task, info, snapshot=snapshot, phase=phase, phase_rule=rule)

    def phase_status(self, task, info, phase, snapshot=None):
        """Classify live phase admission using the task document's predicates.

        Maintain conditions describe whether this transfer still serves its goal;
        repair conditions describe a state that needs correction, not more time.
        All checks share one snapshot and the ordinary predicate evaluator.
        """
        from dataclasses import asdict
        from .state_rules import skill_contract

        snapshot = snapshot or self.snapshot()
        spec = skill_contract(task).phases.get(phase, {})
        evaluation = self.phase_evaluation(task, info, phase, snapshot)
        status, reason = (
            ("ready", evaluation.reason) if evaluation.satisfied is True else ("waiting", evaluation.reason)
        )
        if evaluation.unknown:
            status = "unknown"
        if spec.get("repair_when"):
            repair = self.phase_evaluation(task, info, phase, snapshot, rule="repair_when")
            if repair.satisfied is True:
                status, reason = "repair_required", spec["repair_reason"]
        if spec.get("maintain"):
            maintain = self.phase_evaluation(task, info, phase, snapshot, rule="maintain")
            if maintain.satisfied is False and not maintain.unknown:
                status, reason = "obsolete", spec["obsolete_reason"].format(variant=task.partition("_")[2])
        return dict(
            status=status, reason=reason, resumable=status in ("ready", "waiting"), evaluation=asdict(evaluation)
        )

    def task_evaluation(self, task, info, scope="live", snapshot=None, *, phase=None, phase_rule="requires"):
        """Evaluate the YAML atomic success against live or supplied candidate evidence."""
        from dataclasses import replace
        from cooke.state_engine.core.engine import (
            EvaluationResult,
            StateEngine as PredicateEngine,
            StateSnapshot,
        )
        from .state_rules import grounded_task, observed_facts, goal_recipe, unknown_predicates, context_unknown

        if snapshot is None:
            snapshot = self.snapshot() if scope == "live" else StateSnapshot({}, "unknown")
        if scope != snapshot.scope:
            snapshot = replace(snapshot, scope="unknown")
        profile = snapshot.context.get("profile", {})
        atomic = grounded_task(
            "actor",
            task,
            info,
            profile,
            snapshot.observed,
            getattr(self, "containers", {}),
            getattr(self, "score_version", "v7"),
            phase=phase,
            phase_rule=phase_rule,
        )
        if atomic is None:
            return EvaluationResult(
                None,
                snapshot.scope,
                unknown=(("defined_phase", task, phase),) if phase is not None else (("defined_task", task),),
                snapshot_id=snapshot.snapshot_id,
                execution_id=info.get("execution_id"),
                attempt_id=info.get("attempt_id"),
            )
        facts = observed_facts(
            profile,
            snapshot.observed,
            self.items,
            getattr(self, "containers", {}),
            getattr(self, "score_version", "v7"),
        )
        facts |= self._goal_facts(snapshot.observed, final=True, context=snapshot.context)
        bottom = snapshot.observed.get("sandwich", {}).get("bottom")
        if bottom and info.get("on") == bottom:
            facts.add(("destination", atomic.id, "shared_bottom"))
        snapshot = replace(
            snapshot,
            facts=frozenset(facts),
            unknown_predicates=snapshot.unknown_predicates
            | unknown_predicates(snapshot.observed)
            | context_unknown(snapshot.context),
        )
        return PredicateEngine(goal_recipe()).evaluate(
            atomic.success, snapshot, **{key: info.get(key) for key in ("execution_id", "attempt_id")}
        )

    def task_status(self, task, info, **kwargs):
        return self.task_evaluation(task, info, **kwargs).status

    def start_evaluation(self, task, info, snapshot=None, *, occupied=(), committed=()):
        """Recheck a bound plan against observed preconditions and reservations."""
        from dataclasses import replace
        from cooke.state_engine.core.engine import (
            EvaluationResult,
            RuntimeContext,
            StateEngine as PredicateEngine,
        )
        from .state_rules import (
            grounded_task,
            observed_facts,
            goal_recipe,
            remaining_quantity,
            unknown_predicates,
            manipulated_items,
            context_unknown,
        )

        snapshot = snapshot or self.snapshot()
        profile = snapshot.context.get("profile", {})
        atomic = grounded_task(
            "actor",
            task,
            info,
            profile,
            snapshot.observed,
            getattr(self, "containers", {}),
            getattr(self, "score_version", "v7"),
        )
        ids = {key: info.get(key) for key in ("execution_id", "attempt_id")}
        if atomic is None:
            return EvaluationResult(
                None, snapshot.scope, unknown=(("defined_task", task),), snapshot_id=snapshot.snapshot_id, **ids
            )
        facts = observed_facts(
            profile,
            snapshot.observed,
            self.items,
            getattr(self, "containers", {}),
            getattr(self, "score_version", "v7"),
        )
        unknown = set(
            snapshot.unknown_predicates | unknown_predicates(snapshot.observed) | context_unknown(snapshot.context)
        )
        bottom = snapshot.observed.get("sandwich", {}).get("bottom")
        if bottom and info.get("on") == bottom:
            facts.add(("destination", atomic.id, "shared_bottom"))
        conditions = list(atomic.pre) + [("available", resource) for resource in atomic.resources]
        for item in manipulated_items(info):
            holder = snapshot.observed.get("holders", {}).get(item)
            if not holder or holder[0] != info.get("actor"):
                conditions.append(("released", item))
        remaining = remaining_quantity(profile, snapshot.observed, self.items, task)
        if math.isfinite(remaining):
            conditions.append(("quantity_available", task))
            if remaining > dict(committed).get(task, 0):
                facts.add(("quantity_available", task))
            quantity_evidence = "needs_bread_loading" if task.startswith("ToastBread_") else "needs"
            if quantity_evidence in unknown:
                unknown.add("quantity_available")
        no_op = self.task_evaluation(task, info, scope=snapshot.scope, snapshot=snapshot)
        conditions.append(("not_satisfied", task))
        if no_op.satisfied is False:
            facts.add(("not_satisfied", task))
        elif no_op.satisfied is None:
            unknown.add("not_satisfied")
        checked = replace(snapshot, facts=frozenset(facts), unknown_predicates=frozenset(unknown))
        context = RuntimeContext(["actor"], occupied_resources=set(occupied))
        return PredicateEngine(goal_recipe()).evaluate(conditions, checked, context, **ids)

    def _goal_facts(self, state, profile=None, final=True, context=None):
        from .state_rules import goal_facts

        context = context or {}
        return goal_facts(
            profile if profile is not None else context.get("profile", {}),
            state,
            final=final,
            version=context.get("version", getattr(self, "score_version", "v7")),
            ever_on=context.get("ever_on", ()),
            preference_enabled=context.get("preference_enabled", False),
            violations=context.get("violations", ()),
        )

    def goal(self, profile=None, final=True, snapshot=None):
        from dataclasses import replace
        from cooke.state_engine.core.engine import StateEngine as PredicateEngine
        from .state_rules import goal_recipe, unknown_predicates

        snapshot = snapshot or self.snapshot()
        snapshot = replace(
            snapshot,
            facts=frozenset(self._goal_facts(snapshot.observed, profile, final, snapshot.context)),
            unknown_predicates=snapshot.unknown_predicates
            | unknown_predicates(snapshot.observed)
            | (frozenset() if snapshot.context else frozenset({"slot_met", "safe", "informed"})),
        )
        recipe = goal_recipe(getattr(self, "score_version", "v7"))
        return PredicateEngine(recipe).evaluate(recipe.goal, snapshot)

    def assembly_status(self, snapshot=None):
        from .state_rules import assembly_status

        snapshot = snapshot or self.snapshot()
        return assembly_status(snapshot.context.get("profile", self.profile), snapshot.observed)

    def progress(self, profile=None):
        from .state_rules import bread_progress, family, progress_view

        profile = profile or self.profile
        state = self.state or self.observe()
        if family() == "canape":
            return progress_view(profile, state.get("canape", {}))
        return progress_view(profile, state.get("sandwich", {}), preparation=bread_progress(profile, state))

    def score(self, profile: Mapping[str, Any] | None = None, final: bool = False) -> dict:
        """Each preference slot against ``profile``: met / violated / undecided, plus safety and totals. Before
        ``final`` (or before the sandwich is closed) a slot is violated only by something already wrong on it."""
        profile = dict(profile or self.profile)
        check_profile(profile, self.script)
        s = self.state or self.observe()
        sw = s["sandwich"]
        from .state_rules import score_slots

        slots = score_slots(profile, s, final, "v7")
        safety = sorted(self.ever_on & set(profile.get("must_not") or ()))
        statuses = [v["status"] for v in slots.values()]
        totals = dict(met=statuses.count("met"), violated=statuses.count("violated"),
                      undecided=statuses.count("undecided"), slots=len(statuses), safety_violations=len(safety))  # fmt: skip
        totals["slot_score"] = round(totals["met"] / max(totals["slots"], 1), 4)
        cuts_to = {it["name"]: it.get("cuts_to", "tomato") for it in self.items if it["kind"] == "whole"}
        wanted = profile.get("fillings") or {}
        unneeded = []
        if any(not wanted.get(cuts_to.get(name, "tomato")) for name in self.cut_done):
            unneeded.append("cut")
        if profile.get("toast") == "none" and any(lv > 0 for lv in (TOAST_NAMES.index(x) for x in sw["toast"])):
            unneeded.append("toast")
        served = s["steps"]["served"]["done_at"] is not None and s["steps"]["served"]["now"]
        from cooke.state_engine.core.engine import StateEngine as PredicateEngine, StateSnapshot
        from .state_rules import goal_facts, goal_recipe

        recipe = goal_recipe()
        facts = goal_facts(profile, s, final=final, ever_on=self.ever_on)
        success = (
            PredicateEngine(recipe).evaluate(recipe.goal, StateSnapshot(s, facts=frozenset(facts))).satisfied is True
        )
        return dict(slots=slots, safety=safety, totals=totals, served=served, success=success, final=final,
                    unneeded_irreversible=unneeded, robot_done_claims=len(self.done_claims))  # fmt: skip

    def record(self) -> dict:
        """JSON-able row for an episode (the state and the events so far)."""
        s = self.state or self.observe()
        return dict(state=s, events=list(self.events), profile=self.profile)


def dialogue_score(turns, script: Mapping[str, Any] | None = None, profile: Mapping[str, Any] | None = None) -> dict:
    """Which preference slots and decoys the robot asked about, from the dialogue alone (decoys are scored only here).

    ``turns``: ``[{"speaker": "robot" | "person", "text": ...}]`` (or ``(speaker, text)`` pairs). A robot turn with a
    question mark that names a slot's keyword (``script.dialogue.keywords``) asks about that slot. Returns the slots
    asked, the decoys asked (over-asking), the slots never asked whose value differs from the script's
    ``dialogue.defaults`` (the gaps left open), and the counts. A keyword heuristic, not a judge."""
    script = load_script() if script is None else script
    profile = dict(profile or script["profile"])
    cfg = script.get("dialogue") or {}
    keywords = {k: [w.lower() for w in v] for k, v in (cfg.get("keywords") or {}).items()}
    decoys = set(profile.get("decoys") or ())
    asked: dict[str, int] = {}
    questions = 0
    for turn in turns or ():
        speaker, text = (turn.get("speaker"), turn.get("text", "")) if isinstance(turn, Mapping) else turn
        if speaker != "robot" or "?" not in (text or ""):
            continue
        questions += 1
        low = text.lower()
        for slot, words in keywords.items():
            if any(w in low for w in words):
                asked[slot] = asked.get(slot, 0) + 1
    defaults = cfg.get("defaults") or {}
    gaps = [k for k in SLOTS if k in profile and k in defaults and profile[k] != defaults[k] and k not in asked]
    return dict(
        asked_slots=sorted(k for k in asked if k not in decoys),
        asked_decoys=sorted(k for k in asked if k in decoys),
        open_gaps=gaps,
        questions=questions,
        counts=asked,
    )
