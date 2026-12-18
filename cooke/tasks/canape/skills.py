"""카나페 IK 스킬: 랙 크래커, 그릇 재료, 짤주머니의 기존 main 동작을 재사용한다.

3x3는 각 칸의 현재 접시 위치와 actor_sets를 따르며 강체 연어·햄·치즈·올리브를
일반 bowl_pick/bowl_place로 옮긴다. 이전 task의 이미 말린 연어 놓기는 호환한다.
관측·atomic 시작 검사는 HumanAgent에 맡기며 완료 fact를 직접 만들지 않는다.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from functools import lru_cache

import numpy as np
from cooke.tasks.canape import slice_motion as canape_slice_motion
from cooke.tasks.canape.observation import MENU_WORDS

TOPPING_TASK = {
    "herb_cheese": "PlaceHerbCheese",
    "feta": "PlaceFeta",
    "salmon": "PlaceSalmon",
    "caperberry": "PlaceCaperberry",
    "cherry_tomato": "PlaceCherryTomato",
    "caper": "PlaceCaper",
    "shrimp": "PlaceShrimp",
    "lemon": "PlaceLemon",
    "dill": "PlaceDill",
    "cheese": "PlaceCheese",
    "ham": "PlaceHam",
    "olive": "PlaceOlive",
}
BASE_TASK = {"cracker": "PlaceCracker", "cucumber": "PlaceCucumber"}
CLEAR_X = (0.22, 0.52)
CLEAR_Y = 0.62
CLEAR_GAP_M = 0.10
DISH_NAME = re.compile(r"(sauce_bowl|cracker_source)_[hr]_\d+")
DISH_HOME_M = 0.03
DISH_SPOT_M = 0.45
DISH_ARM_M = 0.72
DISH_GAP_M = 0.01
DISH_REACH_TRIES = 16
TOPPING_DROP_M = {
    "herb_cheese": 0.012,
    "feta": 0.012,
    "caperberry": 0.012,
    "cherry_tomato": 0.012,
    "caper": 0.012,
    "dill": 0.012,
    "shrimp": 0.02,
    "lemon": 0.012,
    "salmon": 0.02,
    "cheese": 0.012,
    "ham": 0.012,
    "olive": 0.012,
}


def plate_surface_height(scene, plate, xy):
    """Read native collision height under XY without changing visibility or masks."""
    import mujoco

    from cooke.human.human_skills import SkillError

    model, data = scene.model, scene.data
    origin = np.r_[xy, scene.top(plate) + 0.1]
    direction = np.array([0.0, 0.0, -1.0])
    hits = []
    for geom in scene.geoms(plate):
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
            distance = mujoco.mj_rayMesh(model, data, int(geom), origin, direction)
        else:
            distance = mujoco.mju_rayGeom(
                data.geom_xpos[geom],
                data.geom_xmat[geom],
                model.geom_size[geom],
                origin,
                direction,
                int(model.geom_type[geom]),
            )
        if distance >= 0:
            hits.append(origin[2] - distance)
    if not hits:
        raise SkillError(f"no native plate surface below {plate} at {np.asarray(xy).tolist()}")
    return max(hits)


def active(scene) -> bool:
    return getattr(getattr(scene, "engine", None), "canape_cfg", None) is not None


def native_drop_enabled(profile_name) -> bool:
    """The privileged copied-world planner is explicit and specific to3x3."""
    return (os.environ.get('CANAPE_NATIVE_DROP_FORECAST') == '1'
            and profile_name == 'canape' and _doc().get('name') == 'canape_3x3')


def stable_waist_enabled(profile_name, slot_kind) -> bool:
    return (os.environ.get('CANAPE_L1_STABLE_WAIST') == '1'
            and profile_name == 'canape' and slot_kind == 'salmon'
            and _doc().get('name') == 'canape_3x3')


def base_support_height(scene, place, xy=None):
    """Human bases use the support below the target, not the tallest rim/guard.

    The plate's collision AABB can extend 8cm above its bed. Using that bound
    as a cucumber landing height bypassed the 45mm checked release window
    (seen in a run). Reuse the cracker's native surface measurement; robot motion
    and the physical collision model remain unchanged.
    """
    plate = plate_for(scene, place)
    if str(getattr(scene, "actor_label", "")).startswith("person"):
        return plate_surface_height(scene, plate, _planned_base_xy(scene, place) if xy is None else xy)
    return scene.top(plate)


def base_drop(scene, item, place, clearance=None):
    """Place the base above its measured target surface with bottom clearance."""
    from cooke.human import human_skills as sk

    xy = _planned_base_xy(scene, place)
    height = base_support_height(scene, place, xy)
    if clearance is None:
        height += sk.ON_BREAD_DROP
    else:
        low, _ = scene.box(item)
        height += float(scene.centre(item)[2] - low[2]) + clearance
    return np.r_[xy, height]


def _doc():
    from cooke.tasks.state_rules import task_documents

    return task_documents()[0]


def _topping_tasks(doc):
    tasks = dict(TOPPING_TASK)
    if not doc.get("actor_sets"):
        tasks["salmon"] = "PlaceSalmonRoll"
    return tasks


def _owned(scene, names):
    """Match the same actor/set contract used by the atomic preconditions."""
    sets = _doc().get("actor_sets")
    if not sets:
        return list(names)
    tag = sets.get(getattr(scene, "actor_label", "person"))
    return [n for n in names if tag is not None and f"_{tag}_" in n]


def plate_for(scene, place):
    return scene.engine.canape_cfg.get("plates", {}).get(place, scene.plate)


def place_xy(scene, place: str) -> np.ndarray:
    """Suggested plate position for a logical canape instance; not a success boundary."""
    cfg = scene.engine.canape_cfg
    b = scene.body(plate_for(scene, place))
    rot = scene.data.xmat[b].reshape(3, 3)
    return scene.data.xpos[b][:2] + rot[:2, :2] @ cfg["places"][place]


def _planned_base_xy(scene, place):
    """base_xy (the V47 runtime swaps in its own planner) as a skill failure when the plate has no free footprint, so a
    recovery that finds no room fails like any other skill instead of ending the episode."""
    from cooke.human import human_skills as sk

    shift = (getattr(scene, "_shift_base_target", None) or {}).get(place)
    if shift is not None:
        return np.asarray(shift, float)
    try:
        return base_xy(scene, place)
    except ValueError as exc:
        raise sk.SkillError(f"no room on the plate for {place}: {exc}") from exc


def base_xy(scene, place: str) -> np.ndarray:
    """Choose an unoccupied suggested point on the correct plate for a new base."""
    cfg = scene.engine.canape_cfg
    plate = plate_for(scene, place)
    preferred = place_xy(scene, place)
    canape = ((scene.engine.state or {}).get("canape") or {})
    names = canape.get("plate_food", {}).get(plate)
    if names is None:
        names = [row["base"] for slot, row in canape.get("slots", {}).items()
                 if cfg.get("plates", {}).get(slot) == plate and row.get("base")]
    occupied = [scene.centre(name)[:2] for name in names]
    if not occupied:
        return preferred
    candidates = [place_xy(scene, slot) for slot in cfg["places"]
                  if cfg["plates"][slot] == plate]
    return max(candidates, key=lambda xy: (min(np.linalg.norm(xy - base) for base in occupied),
                                            -np.linalg.norm(xy - preferred)))


def row(scene, place: str) -> dict:
    return ((scene.engine.state or {}).get("canape") or {}).get("slots", {}).get(place, {})


def place_top(scene, place: str) -> float:
    """The top of what already lies in the place (its base and the toppings on it), else the plate's top."""
    r = row(scene, place)
    names = ([r["base"]] if r.get("base") else []) + list(r.get("members", []))
    return max([scene.top(n) for n in names], default=scene.top(plate_for(scene, place)))


def topping_xy(scene, place):
    """3x3 toppings follow their observed lower layer if it is off the slot centre."""
    r = row(scene, place)
    names = ([r["base"]] if r.get("base") else []) + list(r.get("members", []))
    if _doc().get("actor_sets") and names:
        return scene.centre(max(names, key=scene.top))[:2]
    return place_xy(scene, place)


def catalogue(scene) -> dict[str, str]:
    doc = _doc()
    topping_tasks = _topping_tasks(doc)
    out = {}
    for place, kind in doc.get("slots", {}).items():
        recipe = doc["canapes"][kind]
        base = recipe["base"]
        menu = MENU_WORDS.get(kind, kind).replace("_", " ")
        if _owned(scene, scene.of(base)):
            out[f"{BASE_TASK[base]}_{place}"] = (
                f"start this {menu} canape with a {base} anywhere on its plate"
            )
        if recipe.get("cheese"):
            out[f"PipeCheese_{place}"] = (
                f"pipe cream cheese on the {base} of this canape"
            )
        for topping in recipe.get("toppings", {}):
            if _owned(scene, scene.of(topping)):
                what = (
                    "the rolled salmon"
                    if topping_tasks[topping] == "PlaceSalmonRoll"
                    else topping.replace("_", " ")
                )
                out[f"{topping_tasks[topping]}_{place}"] = (
                    f"put {what} on this canape"
                )
    if os.environ.get("CANAPE_COLLAB") == "1":
        for place in doc.get("slots", {}):
            out[f"ShiftBase_{place}"] = (
                "move the exposed base of this canape to a better spot on its plate so the plate keeps "
                "room for its other canapes"
            )
            out[f"ShiftCanape_{place}"] = (
                "move this whole built canape (base with its aligned layers) to a better spot on its plate so "
                "the plate keeps room for its other canapes"
            )
            out[f"RestoreLayer_{place}"] = (
                "put a recipe piece that fell onto the plate back on this canape as its next layer (instead of a new one)"
            )
            out[f"RealignLayer_{place}"] = "re-centre the misaligned top layer of this canape on the layer below"
            out[f"TakeOffLayer_{place}"] = (
                "take the top layer off this canape to repair a lower layer or clear an observed obstruction (yours back to its "
                "bowl, the partner's to a free table spot)"
            )
        for plate in sorted(set(scene.engine.canape_cfg.get("plates", {}).values())):
            out[f"ClearPlate_{plate}"] = (
                f"clear food that blocks {plate.replace('_', ' ')} (off-recipe, or a base that cannot be moved to leave "
                "room) onto a free table spot on your side"
            )
        for dish in dishes(scene.model):
            out[f"ReturnDish_{dish}"] = (
                "put this dish, pushed out of place, back where it belongs, or on the nearest free spot beside it, with "
                "what lies in it"
            )
    return out


def dishes(model) -> list[str]:
    """Ingredient dishes with a free joint (sauce_bowl_{h,r}_N, cracker_source_{h,r}_N), without the prefix."""
    import mujoco

    out = []
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            name = (model.body(int(model.jnt_bodyid[j])).name or "").removeprefix("prop_")
            if DISH_NAME.fullmatch(name):
                out.append(name)
    return sorted(out)


def _free_in_bowl(scene, ingredient: str, arg=None) -> list[str]:
    where = (scene.engine.state or {}).get("where", {})
    reserved = getattr(scene, "reserved_items", set())
    holders = (scene.engine.state or {}).get("holders", {})
    return [
        n
        for n in _owned(scene, scene.of(ingredient))
        if (
            where.get(n, "").startswith("bowl:") or where.get(n) == "tray"
        )
        and n not in reserved
        and not holders.get(n)
        and scene.in_play(n)
        and (arg is None or n == arg)
    ]


def base_release_ready(scene, human, item, place):
    """Optional human adapter check; ordinary execution retains native stillness."""
    return False


def topping_release_ready(scene, human, item, place, doc):
    """Optional human adapter; native placement gates remain the default."""
    return False


def _cracker_dish_pick(scene, human, item, info):
    """Allow checked body repositioning at the low, flat source grasp too.

    Reaching the hover does not prove the lower pinch is reachable from the
    same stance. NaturalMotion already checks alternative standing poses on
    an unreachable move; unlock that fallback only during this descent, then
    retain the stance for settling, pinching and the vertical lift.
    """
    from cooke.tasks.canape.bowl_motion import bowl_pick

    phases = bowl_pick(scene, human, item, info)
    if not info.get("bowl", "").startswith("cracker_source_"):
        return phases
    descent = next(i for i, phase in enumerate(phases) if phase.get("name") == "straight down into the bowl")
    return (
        phases[:descent]
        + [dict(kind="call", name="allow checked source descent stance", fn=lambda h: setattr(h, "hold_stance", False))]
        + [phases[descent]]
        + [dict(kind="call", name="hold the source pinch stance", fn=lambda h: setattr(h, "hold_stance", True))]
        + phases[descent + 1 :]
    )




@lru_cache(maxsize=1)
def _clear_grid(x_min, x_max, y_limit):
    points = np.array([(x, y) for x in np.arange(x_min, x_max + 1e-9, 0.01)
                       for y in np.arange(-y_limit, y_limit + 1e-9, 0.01)])
    points.setflags(write=False)
    return points


def _clear_destination(scene, item):
    """A free table spot on the person's side, clear of every dish, bowl, plate and food piece.

    Never a dish: dishes stack their pieces, so a cleared piece dropped there covers the person's remaining
    ones (clear_gate). The spot is the free grid point nearest the person's own dish rows' centre line.
    """
    from cooke.human import human_skills as sk
    import mujoco

    m, d = scene.model, scene.data
    names = [m.body(b).name or "" for b in range(m.nbody)]
    obstacles = np.array([d.xpos[b][:2] for b, n in enumerate(names)
                          if n.startswith("prop_") and n != "prop_" + item and d.xpos[b][2] > -0.3])
    candidates = _clear_grid(*CLEAR_X, CLEAR_Y)
    free = [p for p in candidates if np.min(np.linalg.norm(obstacles - p, axis=1)) >= CLEAR_GAP_M]
    if not free:
        raise sk.SkillError("no free table spot on your side to clear it to")
    spot = min(free, key=lambda p: (round(abs(p[1]), 3), abs(p[0] - sum(CLEAR_X) / 2)))
    geom = np.array([-1], dtype=np.int32)
    depth = mujoco.mj_ray(m, d, np.r_[spot, 0.5], np.array([0.0, 0.0, -1.0]), None, 1, scene.body(item), geom)
    if depth < 0:
        raise sk.SkillError("no table surface under the clearing spot")
    lo, hi = scene.box(item)
    return np.r_[spot, 0.5 - depth + (hi[2] - lo[2]) / 2 + 0.02]


def _plate_pick(scene, human, item, info):
    """Pick a flat piece off a menu plate (the cracker-dish pinch, with a checked stance change for the descent)."""
    from cooke.tasks.canape.bowl_motion import bowl_pick

    phases = bowl_pick(scene, human, item, info)
    descent = next((i for i, p in enumerate(phases) if p.get("name") == "straight down into the bowl"), None)
    if descent is None:
        return phases
    return (phases[:descent]
            + [dict(kind="call", name="allow checked plate descent stance", fn=lambda h: setattr(h, "hold_stance", False))]
            + [phases[descent]]
            + [dict(kind="call", name="hold the plate pinch stance", fn=lambda h: setattr(h, "hold_stance", True))]
            + phases[descent + 1:])


def _shift_target(scene, plate, place, item):
    """Where ShiftBase lays ``item``: the room check's own planner (collab_partner._fits, flat_plate_targets) with
    the plate's other loose/base pieces fixed, keeping room for the bases still missing; nearest to the canape's
    suggested slot. A spot within 1 cm of where it lies changes nothing, so that is a failure, not a move."""
    from cooke.human import human_skills as sk
    from scripts.run.canape.visible_stack.flat_plate_targets import proposals

    canape = (scene.engine.state or {}).get("canape") or {}
    slots = canape.get("slots", {})
    on_bases = {m for r in slots.values() for m in r.get("members", [])}
    food = canape.get("plate_food", {}).get(plate)
    if food is None:
        food = [r.get("base") for r in slots.values() if r.get("plate") == plate and r.get("base")]
    others = sorted({n for n in food if n and n != item and n not in on_bases})
    try:
        spots = proposals(scene.model, scene.data, actor="person", plate=plate, item=item, occupied=others,
                          preferred=place_xy(scene, place))
    except ValueError as exc:
        raise sk.SkillError(f"no spot on {plate} keeps room for its other canapes: {exc}") from exc
    target = np.asarray(spots[0], float)
    if np.linalg.norm(target - scene.centre(item)[:2]) < 0.01:
        raise sk.SkillError(f"{item} already lies where {plate} keeps the most room; moving it frees nothing")
    return target


def _plan_shift(task, scene, human, place, arg=None):
    """ShiftBase_<canape>: lift that canape's exposed base and lay it again where the plate keeps room for its
    remaining canapes (the person's own base planner, base_xy). The piece stays on its plate and keeps its canape;
    it is the collaboration alternative to clearing a correctly chosen but badly placed base (owner's proposal)."""
    from cooke.human import human_skills as sk

    r = row(scene, place)
    plate = plate_for(scene, place)
    crowding = ((scene.engine.state or {}).get("canape") or {}).get("plate_crowding", {}).get(plate, [])
    item = r.get("base")
    whole = task.startswith("ShiftCanape")
    if whole:
        raise sk.SkillError(f"take the layers of {place} off first (TakeOffLayer), then ShiftBase")
    if item is None and not whole:
        bound = {row(scene, p).get("base") for p in _doc().get("slots", {})}
        loose = [n for n in crowding if n not in bound and (arg is None or n == arg)]
        item = loose[0] if loose else None
    if item is None or item not in crowding or (arg is not None and arg != item) or bool(r.get("members")) != whole:
        what = "built canape" if whole else "exposed or loose base"
        raise sk.SkillError(f"no {what} for {place} crowds {plate}")
    target = _shift_target(scene, plate, place, item)
    info = dict(item=item, place=place, on=plate, plate=plate, target=plate, shift_from=[round(float(v), 4) for v in scene.centre(item)])
    base_task = f"{BASE_TASK[scene.items[item]['ingredient']]}_{place}"
    lay, _ = plan(base_task, scene, human, arg=item, relay=True)
    for key in ("_shift_base_target", "_human_base_target_v1"):
        targets = dict(getattr(scene, key, None) or {})
        targets[place] = target
        setattr(scene, key, targets)
    info["shift_to"] = [round(float(v), 4) for v in target]
    return _plate_pick(scene, human, item, info) + lay, info


def _plan_realign(task, scene, human, place, arg=None):
    """RealignLayer_<canape>: lift the misaligned top layer (collab_partner.misaligned_layers) and lay it again with
    the normal topping placement, centred on the layer below. Same piece, so a partner's layer is kept."""
    from cooke.human import human_skills as sk
    from .rules import recovery_members

    r = row(scene, place)
    canape = (scene.engine.state or {}).get("canape") or {}
    members = recovery_members(canape, place, r)
    if canape.get("clutter_on_canape", {}).get(place) or canape.get("recovery_blocking_layers", {}).get(place):
        raise sk.SkillError(f"{place} is obstructed by other food; remove that obstruction before realigning")
    misaligned = canape.get("layer_misaligned", {}).get(place, [])
    if not members or members[-1] not in misaligned or any(n in misaligned for n in members[:-1]) \
            or (arg is not None and arg != members[-1]):
        raise sk.SkillError(f"the top layer of {place} is not the only misaligned layer")
    item = members[-1]
    topping = scene.items[item]["ingredient"]
    lay, _ = plan(f"{_topping_tasks(_doc())[topping]}_{place}", scene, human, arg=item, relay=True)
    info = dict(item=item, place=place, target=r.get("base"), plate=plate_for(scene, place))
    return _plate_pick(scene, human, item, info) + lay, info


def _access_kept_gate(scene, place):
    """No new layer on ``place`` while it is kept open for a ClearPlate (collab_partner.failed_tasks, access_kept): its
    layer just came off (TakeOffLayer) because it blocked that ClearPlate's reach, and a new one would block it again."""
    from cooke.human import human_skills as sk

    clear = (getattr(scene.engine, "canape_access_kept", None) or {}).get(place)
    if clear:
        raise sk.SkillError(f"{place}'s layer was just taken off so that {clear} can reach the food on its plate; "
                            f"do {clear} first, a new layer would block it again")


def _plan_restore(task, scene, human, place, arg=None):
    """RestoreLayer_<canape>: a recipe piece lying loose on this canape's plate (dropped, slid off a moved canape) is
    lifted and laid as the canape's next layer with the normal topping placement; the same piece is reused instead of
    being cleared."""
    from cooke.human import human_skills as sk

    plate = plate_for(scene, place)
    canape = (scene.engine.state or {}).get("canape") or {}
    loose = [n for n in canape.get("plate_restorable", {}).get(plate, []) if arg is None or n == arg]
    doc = _doc()
    r = row(scene, place)
    recipe = doc["canapes"].get(doc.get("slots", {}).get(place), {})
    tops = r.get("toppings") or {}
    following = next((name for name in recipe.get("order", list(recipe.get("toppings", {})))
                      if len(tops.get(name, [])) < int(recipe.get("toppings", {}).get(name, 1))), None)
    if os.environ.get("CANAPE_COLLAB") == "1" and r.get("base") and any(
            r["base"] in canape.get(key, {}).get(plate, []) for key in ("plate_crowding", "plate_clutter")):
        raise sk.SkillError(f"the base of {place} crowds or overlaps another canape on {plate}; repair it first")
    if os.environ.get("CANAPE_COLLAB") == "1":
        _access_kept_gate(scene, place)
    for item in sorted(loose, key=scene.top, reverse=True):
        topping = scene.items[item]["ingredient"]
        if not r.get("base") or topping != following:
            continue
        if os.environ.get("CANAPE_COLLAB") == "1" and (set(canape.get("clutter_on_canape", {}).get(place, [])) - {item}
                                                       or canape.get("recovery_blocking_layers", {}).get(place)):
            raise sk.SkillError(f"{place} is obstructed by other food; remove that obstruction before restoring a layer")
        lay, _ = plan(f"{_topping_tasks(doc)[topping]}_{place}", scene, human, arg=item, relay=True)
        info = dict(item=item, place=place, target=row(scene, place).get("base"), plate=plate)
        return _plate_pick(scene, human, item, info) + lay, info
    raise sk.SkillError(f"no fallen piece on {plate} is the next layer of {place}")


def _take_off_top(scene, place):
    """The piece TakeOffLayer_<canape> removes now: the top of the measured recovery order, or None when no lower-layer,
    base-crowding, surplus layer, or observed recovery obstruction requires removing it."""
    from .rules import recovery_members, surplus_layer_root

    r = row(scene, place)
    canape = (scene.engine.state or {}).get("canape") or {}
    members = recovery_members(canape, place, r)
    misaligned = canape.get("layer_misaligned", {}).get(place, [])
    crowding = r.get("base") in canape.get("plate_crowding", {}).get(plate_for(scene, place), [])
    access_blocked = set(members) & set(canape.get("recovery_blocking_layers", {}).get(place, []))
    surplus = surplus_layer_root(_doc(), place, r, members)
    if not members or not (set(members[:-1]) & set(misaligned) or crowding or access_blocked or surplus):
        return None
    return members[-1]


def _plan_take_off(task, scene, human, place, arg=None):
    """TakeOffLayer_<canape>: repair a lower layer or remove a measured access blocker, top down: the person's piece
    back to its source bowl (it can be placed again), a partner's piece to a free table spot."""
    from cooke.tasks.canape.bowl_motion import bowl_place

    from cooke.human import human_skills as sk

    item = _take_off_top(scene, place)
    if item is None or (arg is not None and arg != item):
        raise sk.SkillError(f"no lower-layer, base-crowding, surplus layer, or observed recovery obstruction requires removing the top of {place}")
    own = bool(_owned(scene, [item]))
    dest = _source_drop(scene, item) if own else _clear_destination(scene, item)
    if dest is None:
        raise sk.SkillError(f"no place to put {item} aside")
    info = dict(item=item, place=place, plate=plate_for(scene, place), take_off_to="source" if own else "table")
    engine = scene.engine

    def settled(_h):
        engine.observe()
        return engine.task_evaluation(task, info).satisfied is True

    def still_the_top(h):
        if _take_off_top(scene, place) != item:
            info["superseded"] = f"{item} is no longer the top layer to take off {place}"
            h.queue = []

    drop = lambda: np.r_[dest[:2], dest[2] + 0.02]  # noqa: E731
    pick = _plate_pick(scene, human, item, info)
    descent = next(
        (
            i
            for i, p in enumerate(pick)
            if p.get("name") in ("allow checked plate descent stance", "straight down into the bowl")
        ),
        None,
    )
    if descent is not None:
        pick.insert(descent, dict(kind="call", fn=still_the_top))
    phases = pick + bowl_place(scene, item, drop) + [
        dict(kind="hold", name="settle the removed layer", activity="wait", until=settled, timeout=3.0)]
    return phases, info


def _plan_clear(task, scene, human, plate, arg=None):
    """ClearPlate_<plate>: carry the top clutter item (collab_partner.plate_clutter) to a free table spot.

    Collaboration recovery (cf. the sandwich TakeOff): only the person clears, only what the State Engine lists
    as clutter on that menu plate, and only by real pick-and-place motion.
    """
    from cooke.tasks.canape.bowl_motion import bowl_place

    from cooke.human import human_skills as sk

    if task in (getattr(scene.engine, "canape_failed_tasks", None) or ()):
        raise sk.SkillError(f"{task} failed on this plate and is withheld for now; do other work first")
    clutter = ((scene.engine.state or {}).get("canape") or {}).get("plate_clutter", {}).get(plate, [])
    clutter = [n for n in clutter if arg is None or n == arg]
    if not clutter:
        raise sk.SkillError(f"nothing on {plate} needs clearing")
    item = max(clutter, key=scene.top)
    dest = _source_drop(scene, item) if _owned(scene, [item]) else None
    if dest is None:
        dest = _clear_destination(scene, item)
    info = dict(item=item, plate=plate, clear_to=[round(float(v), 4) for v in dest])
    engine = scene.engine

    def take():
        return _plate_pick(scene, human, item, info)

    def settled(_h):
        engine.observe()
        return engine.task_evaluation(task, info).satisfied is True

    def placement():
        drop = lambda: np.r_[dest[:2], dest[2] + 0.02]  # noqa: E731
        return bowl_place(scene, item, drop) + [
            dict(kind="hold", name="settle the cleared ingredient", activity="wait", until=settled, timeout=3.0)]

    if not sk.supports_recovery(task):
        return take() + placement(), info
    return sk.recover_phases(scene, human, task, info, take() + placement(),
                             lambda: take() + placement(), placement), info


def _dish_shape(scene, dish):
    """(centre, footprint radius, centre height over the bottom, rim height over the centre) of a dish, from its
    collision geometry in its own frame (a dish tilted on a plate rim keeps its flat measures)."""
    from cooke.kitchen.props import geom_points

    b = scene.body(dish)
    c, rot = scene.data.xpos[b].copy(), scene.data.xmat[b].reshape(3, 3)
    local = (geom_points(scene.model, scene.data, scene.geoms(dish)) - c) @ rot
    radius = 0.5 * max(np.ptp(local[:, 0]), np.ptp(local[:, 1]))
    return c, float(radius), float(-local[:, 2].min()), float(local[:, 2].max())


def _toward_person(h, side, xy):
    """Horizontal unit vector from ``xy`` (world) toward the person's ``side`` shoulder."""
    t = h.body.T
    shoulder = h.frame.world_point(t[:3, 3] + t[:3, 1] * (0.16 if side == "l" else -0.16))[:2]
    u = shoulder - np.asarray(xy, float)[:2]
    return u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-6 else np.array([-1.0, 0.0])


def _rim_points(scene, dish, h, side):
    """The dish rim patch nearest the person's hand: what the thumb/index pinch closes on (bowl_pinch.select_grasp)."""
    from cooke.kitchen.props import geom_points

    p = geom_points(scene.model, scene.data, scene.geoms(dish))
    c, radius, _, _ = _dish_shape(scene, dish)
    rim = c[:2] + (radius - 0.007) * _toward_person(h, side, c[:2])
    near = np.linalg.norm(p[:, :2] - rim, axis=1)
    keep = p[(np.linalg.norm(p[:, :2] - c[:2], axis=1) >= 0.6 * radius) & (near <= 0.02)]
    return keep if len(keep) >= 4 else p[np.argsort(near)[:12]]


def _dish_roots(scene, dish):
    """Root body ids of the dish and of the food lying in it (State Engine ``bowl:<dish>``), which moves with it."""
    where = (scene.engine.state or {}).get("where", {})
    names = [dish] + [n for n, w in where.items() if w == "bowl:" + dish]
    return {int(scene.model.body_rootid[scene.body(n)]) for n in names if scene.body(n) >= 0}


COLLISION_GROUP = np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8)


def _surface_below(scene, xy, exclude=()):
    """Height of the first colliding fixed or prop surface under ``xy``. Skipped: the root bodies in ``exclude`` (the
    dish and the food it carries), visual-only geoms, and a person's or robot's limb above it."""
    import mujoco

    m, d = scene.model, scene.data
    movable = getattr(scene, "_movable_roots", None)
    if movable is None:
        movable = scene._movable_roots = {int(m.body_rootid[m.jnt_bodyid[j]]) for j in range(m.njnt)}
    z, geom = 0.5, np.array([-1], dtype=np.int32)
    for _ in range(24):
        depth = mujoco.mj_ray(m, d, np.r_[xy, z], np.array([0.0, 0.0, -1.0]), COLLISION_GROUP, 1, -1, geom)
        if depth < 0:
            return None
        z -= depth
        g = int(geom[0])
        root = int(m.body_rootid[m.geom_bodyid[g]])
        if ((m.geom_contype[g] or m.geom_conaffinity[g]) and root not in exclude
                and (root not in movable or (m.body(root).name or "").startswith("prop_"))):
            return float(z)
        z -= 1e-4
    return None


def _dish_reach(scene, h, side, point):
    """Can the person's ``side`` hand reach ``point`` (world) from where it stands (the executor's own preview)?
    Cached per point and stance, since the offered-task list re-plans every decision."""
    from cooke.human import human_skills as sk

    key = (side, *np.round(point, 2), *np.round(h.data.qpos[h.base_adr][:2], 2))
    cache = scene.__dict__.setdefault("_dish_reach_cache", {})
    if key not in cache:
        cache[key] = bool(h.preview_reach(sk.to_point(lambda _h: np.asarray(point, float), lambda _h: side)))
        if len(cache) > 256:
            cache.pop(next(iter(cache)))
    return cache[key]


def _dish_spot(scene, h, dish, side, place):
    """Where ReturnDish lays the dish: its place (episode start) if free and reachable, else the nearest free spot
    within DISH_SPOT_M of it whose rim the hand reaches. Free: on the worktop, the dish footprint DISH_GAP_M clear of
    every other prop's footprint (the food in the dish travels with it). Returns (xy, worktop height)."""
    from cooke.human import human_skills as sk

    m, d = scene.model, scene.data
    c, radius, below, above = _dish_shape(scene, dish)
    surface = float(place[2]) - below
    skip = _dish_roots(scene, dish)
    lows, highs = [], []
    for b in range(1, m.nbody):
        name = m.body(b).name or ""
        n = name[len("prop_"):]
        if m.body_parentid[b] != 0 or not name.startswith("prop_") or b in skip or d.xpos[b][2] < -0.3:
            continue
        if not any(m.geom_contype[g] or m.geom_conaffinity[g] for g in scene.geoms(n)):
            continue
        lo, hi = scene.box(n)
        if np.all(np.isfinite(lo)) and hi[2] > surface + 0.002 and np.max(hi[:2] - lo[:2]) < 0.5:
            lows.append(lo[:2])
            highs.append(hi[:2])
    lows, highs = np.reshape(lows, (-1, 2)), np.reshape(highs, (-1, 2))
    steps = np.arange(-DISH_SPOT_M, DISH_SPOT_M + 1e-9, 0.01)
    offsets = np.array([(x, y) for x in steps for y in steps if x * x + y * y <= DISH_SPOT_M ** 2 + 1e-12])
    spots = np.asarray(place[:2], float) + offsets[np.argsort(np.linalg.norm(offsets, axis=1), kind="stable")]
    if len(lows):
        gap = np.maximum(np.maximum(lows[None] - spots[:, None], spots[:, None] - highs[None]), 0.0)
        spots = spots[np.linalg.norm(gap, axis=2).min(axis=1) >= radius + DISH_GAP_M]
    free = len(spots)
    t = h.body.T
    shoulder = h.frame.world_point(t[:3, 3] + t[:3, 1] * (0.16 if side == "l" else -0.16))[:2]
    toward = shoulder - spots
    toward /= np.maximum(np.linalg.norm(toward, axis=1, keepdims=True), 1e-9)
    rims = spots + (radius - 0.007) * toward
    near = np.linalg.norm(rims - shoulder, axis=1) <= DISH_ARM_M
    near |= np.linalg.norm(spots - np.asarray(place[:2], float), axis=1) < 0.005
    spots, rims = spots[near], rims[near]
    tried, rejected = [], 0
    for xy, rim_xy in zip(spots, rims):
        if len(tried) >= DISH_REACH_TRIES or rejected >= 300:
            break
        if any(np.linalg.norm(xy - t) < 0.03 for t in tried):
            continue
        rim = [xy + radius * np.array(v) for v in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        heights = [_surface_below(scene, p, skip) for p in [xy, *rim]]
        if any(z is None or abs(z - surface) > 0.006 for z in heights):
            rejected += 1
            continue
        tried.append(xy)
        if _dish_reach(scene, h, side, np.r_[rim_xy, surface + below + above + 0.003]):
            return xy, surface
    armed = [xy for xy, rim_xy in zip(spots, rims) if np.linalg.norm(rim_xy - shoulder) <= DISH_ARM_M
             and any(np.allclose(xy, t) for t in tried)]
    if armed:
        return armed[0], surface
    raise sk.SkillError(f"no free spot you can reach within {DISH_SPOT_M * 100:.0f} cm of where {dish} belongs "
                        f"({free} free, {len(spots)} within arm's length, {rejected} off the worktop, "
                        f"{len(tried)} out of reach)")


def _plan_return_dish(task, scene, human, dish, arg=None):
    """ReturnDish_<dish>: lift an ingredient dish that was pushed out of its place (collab_partner.displaced_dishes)
    by its rim with the thumb/index pinch, carry it above everything and lay it at its place, or the nearest free
    spot beside it that the hand reaches. The person's recovery for a dish the robot dragged onto a menu plate
    (shared s0); the food in it rides along (the carried dish moves with the hand's velocity). Collaboration
    only, person only: the robot never gets this skill or its assists."""
    from cooke.human.bowl_skill_motion import bowl_pick, bowl_place

    from cooke.human import human_skills as sk

    if task in (getattr(scene.engine, "canape_failed_tasks", None) or ()):
        raise sk.SkillError(f"{task} failed repeatedly; do other work first")
    canape = (scene.engine.state or {}).get("canape") or {}
    place = (canape.get("dish_places") or {}).get(dish)
    if dish not in (canape.get("dish_displaced") or []) or place is None or arg not in (None, dish):
        raise sk.SkillError(f"{dish} is in its place")
    held = {n for n, who in ((scene.engine.state or {}).get("holders") or {}).items() if who}
    if held & {n for n, w in ((scene.engine.state or {}).get("where") or {}).items() if w == "bowl:" + dish}:
        raise sk.SkillError(f"someone is taking food from {dish}")
    human.adopt_prop(dish, carry_velocity=True)
    side = human.natural.side_for(dish, human.objects_h())
    c, radius, below, above = _dish_shape(scene, dish)
    rim = c[:2] + (radius - 0.007) * _toward_person(human, side, c[:2])
    t = human.body.T
    shoulder = human.frame.world_point(t[:3, 3] + t[:3, 1] * (0.16 if side == "l" else -0.16))[:2]
    if np.linalg.norm(rim - shoulder) > DISH_ARM_M:
        raise sk.SkillError(f"{dish} is out of your reach")
    spot, surface = _dish_spot(scene, human, dish, side, place)
    if np.linalg.norm(spot - c[:2]) < 0.01:
        raise sk.SkillError(f"{dish} already lies where it can go")
    info = dict(item=dish, dish_place=[round(float(v), 4) for v in place],
                return_to=[round(float(v), 4) for v in (*spot, surface)], hand=side)
    engine = scene.engine

    def drop():
        return np.r_[spot, surface + below + 0.002]

    def set_down_here(h):
        """The carry or lowering stopped with the dish in the hand: lay it down straight below, wherever it is."""
        hand = h.holding(dish)
        h.release_checks.pop(dish, None)
        floor = _surface_below(scene, scene.centre(dish)[:2], _dish_roots(scene, dish))

        def low(h):
            p = h.frame.world_point(h.body.pinch(hand)).copy()
            if floor is not None:
                p[2] -= max(0.0, scene.box(dish)[0][2] - floor - 0.004)
            return p

        return [dict(kind="steps", name="set the dish down where it is", steps=[sk.to_point(low, lambda h: hand)]),
                dict(kind="steps", name="release the dish", steps=[sk.grip(lambda h: hand, 1.0), sk.up(lambda h: hand, 0.15)])]

    def settled(_h):
        engine.observe()
        return engine.task_evaluation(task, info).satisfied is True

    put = bowl_place(scene, dish, drop, support_z=lambda: surface)
    for phase in put:
        if phase.get("name") != "withdraw above the bowls":
            phase["on_failure"] = set_down_here
    take = bowl_pick(scene, human, dish, info, target_points=lambda h, s: _rim_points(scene, dish, h, s))
    high = lambda h: scene.top(dish) + 0.18  # noqa: E731

    def lift(h):
        side, here = h.force_side, h.body.pinch(h.force_side)
        if h.frame.world_point(here)[2] >= high(h) - 0.01:
            return None
        target = h.frame.point(np.r_[h.grab_points[dish]()[:2], high(h)])
        return sk.by_hand_from_labels(h.natural._rise("left" if side == "l" else "right", here, target, target[2]))

    def over_rim(h):
        return np.r_[h.grab_points[dish]()[:2], high(h)]

    approach = next(i for i, p in enumerate(take) if p.get("name") == "approach above the piece")
    take[approach:approach] = [
        dict(kind="steps", name="raise the hand before the dish",
             steps=[lift]),
        dict(kind="steps", name="high over the dish rim", steps=[sk.to_point(over_rim, lambda h: h.force_side)])]
    return take + put + [
        dict(kind="hold", name="settle the returned dish", activity="wait", until=settled, timeout=3.0)], info


def _recover_transfer(task, scene, human, info, initial_take, take, placement):
    """Retry the same physical ingredient; admission and success stay measured."""
    from cooke.human import human_skills as sk

    if not sk.supports_recovery(task):
        return initial_take + placement()

    def admitted(h):
        evaluation = scene.engine.phase_evaluation(task, info, "place")
        if evaluation.satisfied is not True:
            raise sk.SkillError("canape placement no longer admitted: " + evaluation.reason)

    def held():
        return [dict(kind="call", name="recheck canape placement", fn=admitted)] + placement()

    def retake():
        return take() + held()

    return sk.recover_phases(scene, human, task, info, initial_take + held(), retake, held)


def plan(task: str, scene, human, arg=None, relay=False):
    """(phases, info) of a canape task, or raises human_skills.SkillError.

    ``relay``: ShiftBase plans the base task for its own lifted base (``arg``), as for a held piece.
    """
    if not relay and getattr(scene, "_shift_base_target", None):
        scene._shift_base_target = {}
    from cooke.tasks.canape.bowl_motion import bowl_pick, bowl_place

    from cooke.human import human_skills as sk

    kind, _, place = task.partition("_")
    if kind == "ClearPlate":
        return _plan_clear(task, scene, human, place, arg)
    if kind in ("ShiftBase", "ShiftCanape"):
        return _plan_shift(task, scene, human, place, arg)
    if kind == "RealignLayer":
        return _plan_realign(task, scene, human, place, arg)
    if kind == "RestoreLayer":
        return _plan_restore(task, scene, human, place, arg)
    if kind == "TakeOffLayer":
        return _plan_take_off(task, scene, human, place, arg)
    if kind == "ReturnDish":
        return _plan_return_dish(task, scene, human, place, arg)
    if os.environ.get("CANAPE_COLLAB") == "1" and not relay and task in (getattr(scene.engine, "canape_failed_tasks", None) or ()):
        raise sk.SkillError(f"{task} failed repeatedly on this canape; change the canape or do other work first")
    if os.environ.get("CANAPE_COLLAB") == "1" and not relay and arg is None:
        wanted = {v: k for k, v in _topping_tasks(_doc()).items()}.get(kind)
        restorable = ((scene.engine.state or {}).get("canape") or {}).get("plate_restorable", {})
        fallen = [n for n in restorable.get(plate_for(scene, place), []) if scene.items[n]["ingredient"] == wanted] if wanted else []
        on_canape = set(((scene.engine.state or {}).get("canape") or {}).get("clutter_on_canape", {}).get(place, []))
        if fallen and not on_canape - set(fallen):
            raise sk.SkillError(f"{fallen[0]} lies on the plate and can go back on {place}: use RestoreLayer_{place}")
    held = arg if arg is not None and (relay or arg in getattr(human, "attached", {})) else None
    doc = _doc()
    topping_tasks = _topping_tasks(doc)
    slot_kind = doc.get("slots", {}).get(place)
    plate = plate_for(scene, place)
    if kind in BASE_TASK.values():
        base = next(b for b, t in BASE_TASK.items() if t == kind)
        if slot_kind is None or doc["canapes"][slot_kind]["base"] != base:
            raise sk.SkillError(f"{place} is not a place for a {base}")
        if row(scene, place).get("base") and not (relay and row(scene, place).get("base") == arg):
            raise sk.SkillError(f"{place} already has its base")
        if os.environ.get("CANAPE_COLLAB") == "1" and held is None:
            try:
                _planned_base_xy(scene, place)
            except ValueError as exc:
                raise sk.SkillError(f"no room for a new base on {plate}: {exc}") from exc
        if kind == "PlaceCracker":
            from cooke.tasks.canape.source_layout import exposed_crackers, is_cracker_source

            where = (scene.engine.state or {}).get("where", {})
            if held is not None:
                if scene.items[held].get("ingredient") != "cracker":
                    raise sk.SkillError(f"the held {held} is not a cracker")
                sources = [held]
            else:
                sources = None
            sources = sources or [
                n
                for n in _owned(scene, scene.of("cracker"))
                if is_cracker_source(where.get(n))
                and n not in getattr(scene, "reserved_items", set())
                and not (scene.engine.state or {}).get("holders", {}).get(n)
                and scene.in_play(n)
                and (arg is None or n == arg)
            ]
            sources = sources if held is not None else exposed_crackers(scene, sources)
            if not sources:
                raise sk.SkillError("no free cracker left in a source rack or plate")
            if held is not None:
                item = held
            else:
                item = sk.away_from_bottles(scene, sources)
            info = dict(item=item, place=place, on=plate)
            if held is not None:
                take = []
            elif where.get(item) == "bread_shelf":
                grab = lambda n=item: np.r_[scene.centre(n)[:2], scene.top(n) - 0.010]  # noqa: E731
                human.grab_points[item] = grab
                take = [sk.over_the_bottles(scene, item),
                        dict(kind="standin", item=item, until="attached", name="take a cracker from the rack"),
                        dict(kind="call", fn=sk.clear_hover),
                        dict(kind="steps", name="lift it out", steps=[sk.lift_clear(scene, item)])]  # fmt: skip
            else:
                info["bowl"] = where[item][len("bowl:"):]
                take = _cracker_dish_pick(scene, human, item, info)
            profile_name = getattr(getattr(human, "reach_profile", None), "name", "")

            def surface():
                if profile_name == "canape":
                    return plate_surface_height(scene, plate, _planned_base_xy(scene, place))
                return scene.top(plate)

            def placement():
                phases = canape_slice_motion.lay_slice(
                    scene,
                    item,
                    lambda: _planned_base_xy(scene, place),
                    surface,
                    closed_loop=getattr(
                        getattr(human, "reach_profile", None), "closed_loop_slice", False
                    ),
                    precise=profile_name == "canape",
                    clearance=0.004 if profile_name == "canape" else 0.03,
                    refine_height=profile_name == "canape",
                    guarded_descent=profile_name == "canape",
                    smooth_turn=profile_name == "canape",
                    smooth_descent=profile_name == "canape",
                    continuous_descent=profile_name == "canape" and os.environ.get("CANAPE_CONTINUOUS_SLICE") == "1",
                    stable_waist=stable_waist_enabled(profile_name, slot_kind),
                    release_ready=lambda h: base_release_ready(scene, h, item, place),
                    face_up=(profile_name == "canape"
                             and os.environ.get("CANAPE_CRACKER_FACE_UP") == "1"
                             and bool(doc["canapes"][slot_kind].get("cheese"))),
                )
                if info.get("bowl", "").startswith("cracker_source_"):
                    drop = lambda: np.r_[_planned_base_xy(scene, place), surface() + .006]  # noqa: E731
                    carry = bowl_place(scene, item, drop)
                    phases = carry[:2] + phases
                return phases
            retry = lambda: _cracker_dish_pick(scene, human, item, info)
            if relay:
                return placement(), info
            return _recover_transfer(task, scene, human, info, take, retry, placement), info
        if held is not None:
            if scene.items[held].get("ingredient") != base:
                raise sk.SkillError(f"the held {held} is not a {base}")
            item, bowl = held, None
        else:
            pieces = _free_in_bowl(scene, base, arg)
            item = sk.pick_from(scene, pieces, human)
            if item is None:
                raise sk.SkillError(f"no {base} left in its bowl")
            bowl = (scene.engine.state or {}).get("where", {}).get(item, "")[5:]
        info = dict(item=item, place=place, on=plate, bowl=bowl)
        clearance = getattr(getattr(human, "reach_profile", None), "placement_clearance_m", None)
        drop = lambda: base_drop(scene, item, place, clearance)  # noqa: E731
        support_top = (lambda: base_support_height(scene, place)) if clearance is not None else None
        take = lambda: bowl_pick(scene, human, item, info)
        placement = lambda: bowl_place(scene, item, drop, support_top=support_top)
        if relay:
            return placement(), info
        return _recover_transfer(task, scene, human, info, [] if held else take(), take, placement), info
    if kind in topping_tasks.values():
        topping = next(t for t, k in topping_tasks.items() if k == kind)
        r = row(scene, place)
        if relay:
            r = dict(r, members=[n for n in r.get("members", []) if n != arg])
        if slot_kind is None or topping not in doc["canapes"][slot_kind].get("toppings", {}):
            raise sk.SkillError(f"{place} does not take a {topping}")
        if not r.get("base"):
            raise sk.SkillError(f"{place} has no base yet")
        if os.environ.get("CANAPE_COLLAB") == "1" and held is None and r["base"] in (
                ((scene.engine.state or {}).get("canape") or {}).get("plate_crowding", {}).get(plate, [])):
            raise sk.SkillError(f"the base of {place} crowds {plate}; shift it before adding layers")
        if os.environ.get("CANAPE_COLLAB") == "1" and held is None and r["base"] in (
                ((scene.engine.state or {}).get("canape") or {}).get("plate_clutter", {}).get(plate, [])):
            raise sk.SkillError(f"the base of {place} overlaps another canape on {plate}; clear it first")
        if os.environ.get("CANAPE_COLLAB") == "1" and held is None and (
                ((scene.engine.state or {}).get("canape") or {}).get("clutter_on_canape", {}).get(place)):
            raise sk.SkillError(f"food that is not a layer lies on {place}; clear it first")
        if os.environ.get("CANAPE_COLLAB") == "1" and held is None:
            _access_kept_gate(scene, place)
        if os.environ.get("CANAPE_COLLAB") == "1" and held is None and (
                ((scene.engine.state or {}).get("canape") or {}).get("layer_misaligned", {}).get(place)):
            raise sk.SkillError(f"{place} has a misaligned layer; realign it before adding layers")
        if kind == "PlaceSalmonRoll":
            rolled = [
                n
                for n, ok in ((scene.engine.state or {}).get("canape") or {})
                .get("rolled", {})
                .items()
                if ok
            ]
            where = (scene.engine.state or {}).get("where", {})
            candidates = [n for n in rolled if where.get(n, "").startswith("board:")
                          and n not in getattr(scene, "reserved_items", set()) and (arg is None or n == arg)]  # fmt: skip
            if not candidates:
                raise sk.SkillError("roll a salmon slice on your board first")
            item, bowl = candidates[0], None
        else:
            if held is not None and scene.items[held].get("ingredient") != topping:
                raise sk.SkillError(f"the held {held} is not a {topping}")
            item = held or sk.pick_from(scene, _free_in_bowl(scene, topping, arg), human)
            if item is None:
                raise sk.SkillError(f"no {topping} left in its bowl")
            bowl = None if held else (scene.engine.state or {}).get("where", {}).get(item, "")[5:]
        info = dict(item=item, place=place, target=r["base"], on=r["base"], bowl=bowl)
        profile_name = getattr(getattr(human, "reach_profile", None), "name", "")
        measured_garnish = topping in ("dill", "caperberry", "cherry_tomato", "lemon") and profile_name == "canape"
        below = None
        if measured_garnish:
            below = max([r["base"], *r.get("members", [])], key=scene.top)

        def drop():
            if measured_garnish:
                return np.r_[scene.centre(below)[:2], scene.top(below) + TOPPING_DROP_M[topping]]
            return np.r_[
                topping_xy(scene, place), place_top(scene, place) + TOPPING_DROP_M[topping]
            ]

        def placement():
            phases = bowl_place(
                scene,
                item,
                drop,
                align_low=getattr(getattr(human, "reach_profile", None), "closed_loop_slice", False),
                refine_low=profile_name == "canape",
                support_top=(lambda: scene.top(below)) if measured_garnish else None,
                bottom_clearance=getattr(human.reach_profile, "garnish_clearance_m", .003) if measured_garnish else None,
                max_release_gap_m=getattr(human.reach_profile, "garnish_max_gap_m", .005) if measured_garnish else .005,
                release_ready=lambda h: topping_release_ready(scene, h, item, place, doc),
                orient_low_garnish=(measured_garnish
                                    and not (doc.get("variant") == "pickplace_cheese_and_garnish"
                                             and topping in ("caperberry", "cherry_tomato", "lemon"))),
                garnish_yaw_deg=(45.0 if measured_garnish
                                 and not (doc.get("variant") == "pickplace_cheese_and_garnish"
                                          and topping in ("caperberry", "cherry_tomato", "lemon")) else 0.0),
            )
            if native_drop_enabled(profile_name) and topping in ('salmon', 'dill'):
                from cooke.tasks.canape.predicted_food_place import canape_topping_forecast

                phases = canape_topping_forecast(
                    phases, scene, item, drop, base=r['base'], lower=below,
                    plate=plate_for(scene, place), topping=topping)
            if topping == "ham" and profile_name == "canape":
                started = [None]

                def settled(h):
                    now = float(scene.data.time)
                    if started[0] is None:
                        started[0] = now
                    return now - started[0] >= .3

                phases.append(dict(kind="hold", name="let ham and cheese settle", activity="wait",
                                   required=True, timeout=.6, until=settled))
            return phases
        take = lambda: bowl_pick(scene, human, item, info)
        if relay:
            return placement(), info
        return _recover_transfer(task, scene, human, info, [] if held else take(), take, placement), info
    if kind == "PipeCheese":
        return _pipe_cheese(scene, human, place, slot_kind, doc)
    raise sk.SkillError(f"{kind} is not implemented yet")


BAG = "cream_cheese_piping_bag"
PIPE_TILT_DEG = (
    35.0
)
PIPE_TIP_ABOVE_M = 0.004
PIPE_GRID_M = 0.012
PIPING_DRAIN_TIMEOUT_S = 1.5


def _piping_bag(scene):
    from cooke.human.human_skills import SkillError

    if not _doc().get("actor_sets"):
        return BAG
    held = (scene.engine.state or {}).get("holders", {})
    reserved = getattr(scene, "reserved_items", set())
    candidates = [
        n
        for n in _owned(scene, scene.of("piping_bag"))
        if n not in reserved and not held.get(n) and scene.in_play(n)
    ]
    if not candidates:
        raise SkillError("no available piping bag in this actor's set")
    return sorted(candidates)[0]


def _pipe_cheese(scene, human, place: str, slot_kind, doc):
    """PipeCheese, the person's motion, as SqueezeSauce: take the piping bag from its spot, lift it, tip the
    nozzle end down, bring the nozzle tip over the base in ``place`` and pass it over a small grid there until the base
    has ``min_dabs`` cream cheese dabs (spread_effect: the bag is preloaded), then lift, turn level and put it back."""
    import mujoco

    from cooke.human import human_skills as sk
    from cooke.tasks.state_base import PREFIX

    r = row(scene, place)
    base = r.get("base")
    if slot_kind is None or not base:
        raise sk.SkillError(f"{place} has no base yet")
    if not doc["canapes"][slot_kind].get("cheese"):
        raise sk.SkillError(f"{place} does not take piped cream cheese")
    bag = _piping_bag(scene)
    canape = (scene.engine.state or {}).get("canape") or {}
    need = int(canape.get("min_dabs", 3))
    volume_min = canape.get("min_volume_ml")
    if ((float(canape.get("cream_volume_ml", {}).get(base, 0)) >= float(volume_min))
        if volume_min is not None else int(canape.get("cheese_on", {}).get(base, 0)) >= need):
        raise sk.SkillError(f"the {place.replace('_', ' ')} base already has cream cheese")
    if mujoco.mj_name2id(
        scene.model, mujoco.mjtObj.mjOBJ_BODY, PREFIX + bag
    ) < 0 or not scene.in_play(bag):
        raise sk.SkillError("no piping bag")
    tip_site = mujoco.mj_name2id(
        scene.model, mujoco.mjtObj.mjOBJ_SITE, PREFIX + bag + "_spread_tip"
    )
    if tip_site < 0:
        raise sk.SkillError("the piping bag has no nozzle tip site (spread_effect)")
    home = scene.centre(bag).copy()
    home_z = float(scene.box(bag)[0][2])
    tip = lambda: scene.data.site_xpos[tip_site].copy()  # noqa: E731
    grab = lambda: np.r_[home[:2] + 0.25 * (tip()[:2] - home[:2]), scene.top(bag) - 0.01]  # noqa: E731  body, nozzle side
    human.grab_points[bag] = grab

    def pinch(h):
        return h.frame.world_point(h.body.pinch(h.holding(bag)))

    def nozzle_dir(h):
        v = tip()[:2] - scene.centre(bag)[:2]
        v = v / max(np.linalg.norm(v), 1e-9)
        return np.array([v[0], v[1], 0.0])

    def tilt_axis(h):
        return np.cross([0.0, 0.0, 1.0], nozzle_dir(h))

    def nozzle_at(goal_xy, dz=0.0):
        def at(
            h,
        ):
            surface = scene.top(
                base
            )
            goal = np.r_[goal_xy(), surface + PIPE_TIP_ABOVE_M + dz]
            below = max(0.0, float(tip()[2] - scene.box(bag)[0][2]))
            return pinch(h) + goal - tip() + [0.0, 0.0, below]

        return at

    centre = lambda: scene.centre(base)[:2]  # noqa: E731

    def cheese_done(h):
        st = (getattr(scene.engine, "state", None) or {}).get("canape") or {}
        if volume_min is not None:
            return float(st.get("cream_volume_ml", {}).get(base, 0)) >= float(volume_min)
        return int(st.get("cheese_on", {}).get(base, 0)) >= need

    def lift(h):
        p = pinch(h)
        return np.array([p[0], p[1], max(p[2], scene.top(plate_for(scene, place)) + 0.12)])

    def back_home(
        h,
    ):
        c, lo = scene.centre(bag), scene.box(bag)[0]
        return pinch(h) + np.r_[home[:2] - c[:2], home_z + 0.003 - lo[2]]

    side = {}

    def reach_side(h):
        if "s" not in side:
            side["s"] = h.natural.side_for(bag, h.objects_h()) if h.natural is not None else "r"
            h.force_side = side["s"]
        return side["s"]

    grid = [
        (a, b)
        for b in (-PIPE_GRID_M, 0.0, PIPE_GRID_M)
        for a in ((-PIPE_GRID_M, 0.0, PIPE_GRID_M) if b else (PIPE_GRID_M, 0.0, -PIPE_GRID_M))
    ]
    sweep = [
        sk.to_point(nozzle_at(lambda a=a, b=b: centre() + [a, b]), sk.holder(bag)) for a, b in grid
    ]
    phases = [
        dict(kind="steps", name="reach for the piping bag", steps=[sk.to_point(lambda h: grab() + [0, 0, 0.08], reach_side, gripper=1.0)]),
        dict(kind="standin", item=bag, until="attached", name="take the piping bag"),
        dict(kind="steps", name="lift it", steps=[sk.to_point(lift, sk.holder(bag))]),
        dict(kind="steps", name="tip the nozzle down", steps=sk.tilt_steps(bag, tilt_axis, PIPE_TILT_DEG)),
        dict(kind="steps", name="nozzle over the base", steps=[sk.to_point(nozzle_at(centre, 0.03), sk.holder(bag))]),
        dict(kind="steps", name="pipe cream cheese", until=cheese_done, steps=sweep),
        dict(kind="steps", name="lift the nozzle", steps=[sk.to_point(nozzle_at(centre, 0.05), sk.holder(bag))]),
        dict(kind="steps", name="level again", steps=[sk.untilt(bag)]),
        dict(kind="steps", name="put it back", steps=[sk.to_point(lift, sk.holder(bag)), sk.to_point(back_home, sk.holder(bag)),
                                                     sk.grip(sk.holder(bag), 1.0), sk.up(lambda h: h.last_released_side, 0.08)]),
    ]  # fmt: skip
    if getattr(getattr(human, "reach_profile", None), "name", "") == "canape":
        spread_path = os.environ.get('CANAPE_PIPING_SPREAD_PATH') == '1'
        controller = _MeasuredPiping(
            scene, bag, base, tip, cheese_done,
            spread_path=spread_path,
            spread_force_n=(float(os.environ.get('CANAPE_PIPING_SPREAD_FORCE_N', '8'))
                            if spread_path else 8.))
        phases = (phases[:5] + controller.phases() + phases[-3:-2]
                  + [dict(kind="call", name="restore ordinary piping wrist", fn=controller.restore_wrist)]
                  + phases[-2:])
    return phases, dict(item=bag, place=place, target=base, on=base, home=home)


class _MeasuredPiping:
    """v12 force v19: 실제 안정 도달까지 유한 보정한 뒤 명령 힘으로 압출한다."""

    def __init__(self, scene, bag, base, tip, volume_done, *, spread_path=False, spread_force_n=8.):
        from cooke.human.human_skills import SkillError
        from cooke.tasks.state_base import PREFIX

        self.scene, self.bag, self.base, self.tip, self.volume_done = scene, bag, base, tip, volume_done
        self.cream = getattr(getattr(scene.fixtures, "spread", None), "cream", None)
        self.target = next((b for b in getattr(self.cream, "targets", []) if b["name"] == PREFIX + base), None)
        self.tool = next((t for t in getattr(self.cream, "tools", []) if t["name"] == PREFIX + bag), None)
        if self.target is None or self.tool is None:
            raise SkillError("measured piping requires native cream target and tool")
        self.armed = False
        self.samples = []
        self.anchor = None
        self.completed_moves = 0
        self.pressured_s = 0.0
        self.last_time = None
        self.last_enabled = False
        self.spread_path = bool(spread_path)
        self.force_n = float(spread_force_n) if self.spread_path else 30.
        if not (np.isfinite(self.force_n) and 0 < self.force_n <= 30.):
            raise SkillError('spread piping force must be finite and within (0, 30] N')
        self.minimum_moves = 9 if self.spread_path else 1

    def observation(self):
        s = self.scene
        body = s.body(self.base)
        rotation = s.data.xmat[body].reshape(3, 3)
        tip = self.tip()
        local = rotation.T @ (tip - s.data.xpos[body])
        floor = float(s.top(self.base))
        radius = float(np.linalg.norm(local[:2]))
        half = self.target["half"]
        valid = bool(np.all(np.abs(local[:2]) + .002 <= half[:2])
                     and (not self.target["disc"] or radius + .002 <= min(half[:2])))
        return dict(tip=tip, local=local, floor=floor, radius=radius,
                    gap=float(tip[2] - floor), bag_gap=float(s.box(self.bag)[0][2] - floor),
                    valid=valid and float(rotation[2, 2]) >= .8)

    @staticmethod
    def safe(o):
        return (np.isfinite(np.r_[o["tip"], o["local"], o["gap"], o["bag_gap"]]).all()
                and o["valid"] and o["radius"] <= .006
                and .002 <= o["gap"] <= .008 and o["bag_gap"] >= .002)

    def arrived(self, human):
        o = self.observation()
        return self.safe(o) and o["radius"] <= .003

    def settled(self, human):
        now, o = float(self.scene.data.time), self.observation()
        if not self.safe(o) or o["radius"] > .003:
            self.samples.clear()
            return False
        self.samples.append((now, o["tip"].copy()))
        while len(self.samples) > 1 and now - self.samples[1][0] >= .15:
            self.samples.pop(0)
        return (now - self.samples[0][0] >= .15
                and max(np.linalg.norm(p - o["tip"]) for _, p in self.samples) <= .001)

    def prepare(self, human):
        side = human.holding(self.bag)
        previous = human.wrist_rotation.get(side)
        self.previous_wrist = None if previous is None else previous.copy()
        human.wrist_rotation[side] = human.frame.rotation(human._hand_pose(side)[1])
        human.hold_stance = True

    def restore_wrist(self, human):
        human.wrist_rotation[human.holding(self.bag)] = self.previous_wrist

    def target_point(self, offset):
        def target(human):
            from cooke.human.human_skills import SkillError

            o = self.observation()
            if not np.isfinite(np.r_[o["tip"], o["floor"], o["bag_gap"]]).all():
                raise SkillError("cannot measure piping nozzle and bag clearance")
            body = self.scene.body(self.base)
            rotation = self.scene.data.xmat[body].reshape(3, 3)
            goal = self.scene.data.xpos[body] + rotation @ np.r_[offset, 0.]
            goal[2] = o["floor"] + .004
            goal[2] = max(goal[2], o["tip"][2] + .003 - o["bag_gap"])
            side = human.holding(self.bag)
            point = human.frame.world_point(human.body.engaged[side]).copy()
            if self.anchor is None:
                self.anchor = point.copy()
            delta = goal - o["tip"]
            delta *= min(1., .03 / max(float(np.linalg.norm(delta)), 1e-12))
            point += delta
            shift = point - self.anchor
            point = self.anchor + shift * min(1., .06 / max(float(np.linalg.norm(shift)), 1e-12))
            human._emit("piping_measured_target", item=self.bag, target=goal.tolist(),
                        actual_tip=o["tip"].tolist(), gap_mm=o["gap"] * 1000,
                        command=point.tolist())
            return point
        return target

    def arm(self, human):
        from cooke.human.human_skills import SkillError

        if not self.arrived(human) or not self.settled(human):
            raise SkillError("piping nozzle lost its measured stationary arrival")
        self.armed = True
        self.anchor = None
        human._emit("piping_pressure_armed", item=self.bag,
                    tip=self.tip().tolist(), gap_mm=self.observation()["gap"] * 1000,
                    **self.cream.force_state(self.tool))

    def gate(self, human, enabled):
        now = float(self.scene.data.time)
        if self.last_time is not None and self.last_enabled:
            self.pressured_s += min(max(now - self.last_time, 0.), .15)
        self.last_time = now
        previous_enabled = self.last_enabled
        observation = self.observation()
        self.last_enabled = bool(enabled and self.armed and self.safe(observation))
        if previous_enabled != self.last_enabled:
            human._emit("piping_force_gate", item=self.bag,
                        requested_force_n=self.force_n if self.last_enabled else 0.,
                        nozzle_gap_mm=observation["gap"] * 1000.,
                        nozzle_radius_mm=observation["radius"] * 1000.,
                        bag_gap_mm=observation["bag_gap"] * 1000.,
                        target_valid=observation["valid"],
                        **self.cream.force_state(self.tool))
        return self.last_enabled

    def completed(self, human):
        self.completed_moves += 1

    def finished(self, human):
        return self.completed_moves >= self.minimum_moves and self.pressured_s >= .6 and self.volume_done(human)

    def stop(self, human):
        self.gate(human, False)
        self.armed = False
        self.cream.set_squeeze_force(self.tool["name"], 0.)
        human._emit("piping_pressure_stopped", item=self.bag, pressured_s=self.pressured_s,
                    completed_central_moves=self.completed_moves, **self.cream.force_state(self.tool))

    def drained(self, human):
        return (self.tool["pressure"] <= .001 and self.tool["pending"] <= 1e-6
                and float(self.tool["parcels"][:, 6].sum()) <= 1e-6)

    def phases(self):
        from cooke.human import human_skills as sk

        def move(xy):
            return sk.to_point(self.target_point(xy), sk.holder(self.bag))
        phases = [
            dict(kind="call", name="preserve achieved piping wrist", fn=self.prepare),
            dict(kind="steps", name="align actual nozzle over centre",
                 steps=[move((0., 0.)) for _ in range(12)], until=self.settled, required=True),
            dict(kind="hold", name="confirm stationary nozzle arrival", timeout=1., required=True,
                 until=self.settled),
            dict(kind="call", name="arm measured central piping", fn=self.arm),
        ]
        if self.spread_path:
            offsets = [(-.004, -.004), (0., -.004), (.004, -.004),
                       (.004, 0.), (0., 0.), (-.004, 0.),
                       (-.004, .004), (0., .004), (.004, .004)]
            for offset in offsets:
                phases.extend([
                    dict(kind='steps', name='pipe cream cheese', steps=[move(offset)],
                         squeeze_gate=self.gate, squeeze_force_n=self.force_n, measured_xy_offset_m=offset),
                    dict(kind='call', name='record completed cream bed move', fn=self.completed),
                ])
            phases.append(dict(kind='steps', name='pipe cream cheese', required=True,
                               steps=[move(offset) for offset in offsets*4],
                               until=self.finished, squeeze_gate=self.gate, squeeze_force_n=self.force_n))
        else:
            phases.extend([
            dict(kind="steps", name="pipe cream cheese", steps=[move((.002, 0.))], squeeze_gate=self.gate),
            dict(kind="call", name="record completed central movement", fn=self.completed),
            dict(kind="steps", name="pipe cream cheese", required=True,
                 steps=[move((.002, 0.)) for _ in range(12)],
                 until=self.finished, squeeze_gate=self.gate),
            ])
        return phases + [
            dict(kind="call", name="stop central piping", fn=self.stop),
            dict(kind="hold", name="confirm residual cream has drained", timeout=PIPING_DRAIN_TIMEOUT_S, required=True,
                 until=self.drained),
        ]


HELD_REPEATED_FAILURES = 2
HELD_RETRY_AFTER_S = 20.0


def _held_task(scene, item, place, doc):
    ingredient = scene.items[item].get("ingredient")
    kind = doc.get("slots", {}).get(place)
    recipe = doc.get("canapes", {}).get(kind) or {}
    if recipe.get("base") == ingredient:
        return f"{BASE_TASK[ingredient]}_{place}"
    task = _topping_tasks(doc).get(ingredient)
    if task and ingredient in recipe.get("toppings", {}):
        return f"{task}_{place}"
    return None


def _source_drop(scene, item):
    """The item's original resting point (its source bowl or dish), from the State Engine's start pose."""
    start = next((it.get("start") for it in scene.engine.items if it.get("name") == item), None)
    return None if start is None else np.asarray(start, float)


def held_offer(executor):
    """put_down_available for one held canape ingredient: admitted canapes, then the source position."""
    h, scene = executor.human, executor.scene
    if not executor.current or len(h.attached) != 1:
        return None
    item = next(iter(h.attached))
    if scene.items.get(item, {}).get("kind") not in ("base", "topping"):
        return None
    doc = _doc()
    failed = {r.get("task") for r in executor.results if not r.get("ok") and item in (r.get("holding") or [])}
    current = executor.current
    if (getattr(scene, "robot_partner_present", False) and getattr(h, "failed", None)
            and current.get("info", {}).get("interrupted_task")):
        failed.add(current["task"])
    destinations = _held_destinations(executor, item, doc, failed)
    if not destinations and failed:
        now = float(getattr(getattr(executor, "data", None), "time", 0.0))
        recent = Counter(
            r.get("task")
            for r in executor.results
            if not r.get("ok")
            and item in (r.get("holding") or [])
            and now - float(r.get("t_end", now)) < HELD_RETRY_AFTER_S
        )
        repeated = {task for task, n in recent.items() if n >= HELD_REPEATED_FAILURES}
        destinations = _held_destinations(executor, item, doc, repeated)
    return dict(item=item, destinations=destinations) if destinations else None


def _held_destinations(executor, item, doc, failed):
    """held_offer's destinations, leaving out the tasks in ``failed``."""
    from cooke.human import human_skills as sk

    h, scene = executor.human, executor.scene
    current = executor.current["task"]
    destinations = []
    collab = os.environ.get("CANAPE_COLLAB") == "1"
    state = ((getattr(scene.engine, "state", None) or {}).get("canape") or {}) if collab else {}
    interrupted = (executor.current.get("recipe_info") or executor.current.get("info") or {}).get("interrupted_task")
    dismantled = {t.partition("_")[2] for t in (current, interrupted) if collab and t and t.startswith("TakeOffLayer_")}
    for place in doc.get("slots", {}):
        task = _held_task(scene, item, place, doc)
        if task is None or task == current or task in failed or place in dismantled:
            continue
        if task.partition("_")[0] not in BASE_TASK.values() and (
            state.get("clutter_on_canape", {}).get(place)
            or state.get("layer_misaligned", {}).get(place)
            or any(
                state.get(key) and row(scene, place).get("base") in state[key].get(plate_for(scene, place), [])
                for key in ("plate_crowding", "plate_clutter")
            )
        ):
            continue
        try:
            _, info = plan(task, scene, h, arg=item)
            admitted = scene.engine.phase_evaluation(task, info, "place").satisfied is True
            if admitted and task.partition("_")[0] in BASE_TASK.values():
                _planned_base_xy(scene, place)
        except (sk.SkillError, ValueError, KeyError, RuntimeError):
            continue
        if admitted:
            destinations.append(dict(on=place, role=f"canape {place} ({doc['slots'][place]}) admits it now", task=task))
    start = _source_drop(scene, item)
    if not _owned(scene, [item]):
        try:
            if "PutAside" not in failed:
                spot = _clear_destination(scene, item)
                destinations.append(
                    dict(on="table", role="put it on a free table spot on your side", xy=spot[:2].tolist())
                )
        except sk.SkillError:
            pass
    else:
        source = start is not None and "PutDownHeld" not in failed
        if source:
            destinations.append(dict(on="source", role="return it to its source bowl or dish", xy=start[:2].tolist()))
        try:
            if "PutAside" not in failed and not source:
                spot = _clear_destination(scene, item)
                destinations.append(dict(on="table", role="put it on a free table spot on your side", xy=spot[:2].tolist()))
        except sk.SkillError:
            pass
    return destinations


def _held_from_attachments(h):
    """The hand's held piece again from the actual attachment, as block() does. The motion planner clears
    ``body.held[side]`` when it schedules the opening of a placement; the detach is a later frame event. A redirect
    that drops those frames before that event kept the piece attached with ``body.held`` empty, so the own-side
    put-downs (PutAside, PutDownHeld) failed at once with "<piece> is not held". Set 4 Fable latency-free talk seed 4: RealignLayer_canape_7 was held by the robot at the start of its opening at 45.59 s with cheese_r_4
    in hand; put_down table (50.33 s) failed "cheese_r_4 is not held", only canape_7 / canape_8 stayed offered, and he
    redirected between them, held by the robot's arm, to 82.62 s."""
    body = getattr(h, "body", None)
    held = getattr(body, "held", None)
    if held is None:
        return
    for side in ("l", "r"):
        piece = next((n for n, value in h.attached.items() if value and value[0] == side), None)
        if piece is not None:
            held[side] = piece


def held_put_down(executor, destination):
    """Replace the blocked held transfer by the chosen redirect (same grasp, same interrupted-task identity)."""
    import uuid

    from cooke.tasks.canape.bowl_motion import bowl_place

    from cooke.human import human_skills as sk

    offered = held_offer(executor)
    offer = next((p for p in (offered or {}).get("destinations", []) if p["on"] == destination), None)
    if offer is None:
        return "selected destination is unavailable; keep holding and choose a current destination"
    h, scene, engine, previous = executor.human, executor.scene, executor.engine, executor.current
    item = offered["item"]
    if getattr(h, "carried_path", None) is not None or getattr(h, "slice_descent_guard", None) is not None \
            or getattr(h, "carried_turn", None):
        from cooke.tasks.canape.own_stall import clear_motion_guards

        clear_motion_guards(h)
        h._emit("held_redirect_cleared_slice_motion", item=item, previous_task=previous["task"])
    previous_info = previous.get("recipe_info", previous["info"])
    interrupted = dict(
        interrupted_task=previous_info.get("interrupted_task", previous["task"]),
        interrupted_execution_id=previous_info.get("interrupted_execution_id", previous.get("execution_id")),
        interrupted_executor=previous_info.get("interrupted_executor", previous.get("executor", "dedicated_recipe_skill")),
    )
    if offer["on"] == "source":
        task = "PutDownHeld"
        start = _source_drop(scene, item)
        info = dict(item=item, on="source", placement_xy=offer["xy"], recovery=True,
                    all_bystanders=sk.all_bystanders(scene, item), **interrupted)

        def settled(_h):
            engine.observe()
            return engine.task_evaluation("PutDownHeld", info).satisfied is True

        drop = lambda: np.r_[start[:2], start[2] + 0.02]  # noqa: E731
        phases = bowl_place(scene, item, drop) + [
            dict(kind="hold", name="settle the returned ingredient", activity="wait", until=settled, timeout=3.0)]
    elif offer["on"] == "table":
        task = "PutAside"
        spot = _clear_destination(scene, item)
        info = dict(item=item, on="table", placement_xy=spot[:2].tolist(), recovery=True,
                    all_bystanders=sk.all_bystanders(scene, item), **interrupted)

        def settled(_h):
            engine.observe()
            return engine.task_evaluation("PutAside", info).satisfied is True

        drop = lambda: np.r_[spot[:2], spot[2] + 0.02]  # noqa: E731
        phases = bowl_place(scene, item, drop) + [
            dict(kind="hold", name="settle the set-aside piece", activity="wait", until=settled, timeout=3.0)]
    else:
        task = offer["task"]
        phases, info = plan(task, scene, h, arg=item)
        info = dict(info, recovery=True, **interrupted)
    h.sync_pose()
    h.reset_motion_constraints()
    h.step_toward, h.precise_motion = False, True
    executor.results.append(dict(
        task=previous["task"], ok=False, status="interrupted", task_satisfied=False,
        result=f"Held transfer redirected to {offer['on']}; remaining work is replanned from the new scene",
        execution_id=previous.get("execution_id"), attempt_id=previous.get("attempt_id"),
        item=previous_info.get("item"), t_start=previous["t_start"], t_end=float(executor.data.time),
        replacement_task=task, replacement_destination=offer["on"]))
    h.queue, h.frames, h.events = phases, [], []
    _held_from_attachments(h)
    h.failed = h.blocked_reason = h.recovery_error = h.skill_recovery = None
    h.release_checks.clear()
    h.tries, h.state, h.next_ask = 0, "idle", executor.execution_time
    h._execution_paused = False
    h.allowed = {item}
    executor.current = dict(task=task, info=info, t_start=float(executor.data.time), execution_id=uuid.uuid4().hex,
                            attempt_id=uuid.uuid4().hex, track=dict(max_tilt_deg=0.0))
    info.update(execution_id=executor.current["execution_id"], attempt_id=executor.current["attempt_id"])
    return None
