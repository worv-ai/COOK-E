"""Kitchen Cleanup: the task spec and its predicates (pure Python, no MuJoCo; the observer is tasks/cleanup/state.py).

The spec lives in ``configs/tasks/cleanup/engine/{task.yaml, atomics.yaml}``. This module turns an
observed state (``CleanupState.state``) into facts for the core State Engine, grounds the atomic templates into
``AtomicTask`` objects with real bindings, and lists the goal. Nothing here simulates an effect: a fact holds only when
the observer measured it.

Observed state fields (all keyed by layout object names):

- ``holders``: object -> [actor, side] while a hand holds it.
- ``where``: object -> the place it rests in/on (a key of ``places``), "table", "board" or None (moving or held). A
  place may belong to a ``group`` (each side's condiment caddy, utensil cup, dish tray, dustpan): an object in it is
  at the place and at its group, and a destination may name the group (any of its places will do).
- ``bowl_contents``: bowl or plate -> leftover pieces in / on it (a leftover in none, lying on the table or the board
  or in a place another destination's, is ``spilled``: ``astray``).
- ``crumbs``: crumb -> "loose", "floor", or the dustpan or bin it is in (a place of the ``dustpan`` or ``dustbin``
  group); ``crumb_zone``: crumb -> its zone (from the start).
- ``zone_blockers`` / ``stain_blockers``: zone or stain -> objects of a blocking class lying over it.
- ``stains``: stain -> fraction of its area wiped (0..1), from the wipe effect; missing while no effect runs.
- ``tools_home``: tool -> True while it rests within ``home_tol`` of its start pose.
"""

from __future__ import annotations

import functools
from pathlib import Path

import yaml

from cooke.state_engine.core.predicates import parse_pred
from cooke.state_engine.core.schema import AtomicTask

ROOT = Path(__file__).resolve().parents[3]
TASK_DIR = ROOT / "configs/tasks/cleanup/engine"
KINDS = ("PutAway", "DumpBowl", "PickUp", "StackDish", "Sweep", "PickCrumb", "EmptyDustpan", "Wipe", "ReturnTool",
         "AlignBoard",
         "PassTool", "TakeFromRobot")  # fmt: skip


def load_spec(task_dir: str | Path = TASK_DIR, preference: str | None = None) -> dict:
    """``task.yaml`` with ``atomics.yaml`` under ``spec["atomics"]``, the household's sorting profile applied
    (``preference``, else CLEANUP_PREFERENCE, else the spec's default: the ``dest: preference`` objects get their
    colour's group, ``spec["preference"]`` names the profile). ``task_dir``: the task's folder, or a variant task
    file in it (``task_shared.yaml``, the shared-resources layout's), read with the folder's ``atomics.yaml``. Cached
    per file and profile."""
    return _load_spec(str(Path(task_dir)), preference or None)


@functools.lru_cache(maxsize=8)
def _load_spec(task_dir: str, preference: str | None) -> dict:
    task_file = Path(task_dir) if Path(task_dir).suffix == ".yaml" else Path(task_dir) / "task.yaml"
    task_dir = task_file.parent
    spec = yaml.safe_load(task_file.read_text())
    atomics = yaml.safe_load((task_dir / "atomics.yaml").read_text())
    spec["atomics"] = atomics["atomics"]
    spec["atomics_version"] = int(atomics.get("version", 1))
    spec["recovery_profiles"] = atomics.get("recovery_profiles") or {}
    spec["task_dir"] = str(task_dir)
    if spec.get("family") != "cleanup":
        raise ValueError(f"{task_dir}: not a cleanup task spec (family: {spec.get('family')!r})")
    prefs = spec.get("preferences")
    if prefs:
        name = preference or prefs["default"]
        if name not in prefs["profiles"]:
            raise ValueError(f"no sorting profile {name!r} (have {sorted(prefs['profiles'])})")
        for obj, dest in prefs["profiles"][name].items():
            if spec["objects"][obj]["dest"] != "preference":
                raise ValueError(f"{obj}: sorted by the profile, its dest must be 'preference'")
            spec["objects"][obj]["dest"] = dest
        spec["preference"] = name
    groups = {group_of(spec, p) for p in spec["places"]}
    for name, obj in spec["objects"].items():
        if obj["dest"] not in spec["places"] and obj["dest"] not in groups:
            raise ValueError(f"{name}: destination {obj['dest']!r} is neither a place nor a group of places")
    _check_pair_roles(spec)
    return spec


def _check_pair_roles(spec: dict) -> None:
    """task.yaml ``pair_roles`` (pair_role): each role names one of the dustpans and its zones; every crumb zone is
    swept by exactly one of the two; a role's ``via`` overrides the lane only of its own zones."""
    roles = spec.get("pair_roles")
    if not roles:
        return
    zones, owner = spec["crumbs"]["zones"], {}
    for actor, role in roles.items():
        if actor not in ("person", "partner"):
            raise ValueError(f"pair_roles: {actor!r} is neither the person nor the partner")
        if role.get("pan") not in pans(spec):
            raise ValueError(f"pair_roles.{actor}: pan {role.get('pan')!r} is not one of the dustpans {pans(spec)}")
        for zone in role.get("sweep") or ():
            if zone not in zones:
                raise ValueError(f"pair_roles.{actor}: no crumb zone {zone!r}")
            if zone in owner and not spec.get("pair_sweep_shared"):
                raise ValueError(f"pair_roles: {zone} is swept by both the {owner[zone]} and the {actor}")
            owner[zone] = actor
        for zone, lane in (role.get("via") or {}).items():
            if zone not in (role.get("sweep") or ()):
                raise ValueError(f"pair_roles.{actor}.via: {zone} is not one of its zones")
            if lane is not None and lane not in zones:
                raise ValueError(f"pair_roles.{actor}.via: no crumb zone {lane!r}")
    if set(owner) != set(zones):
        raise ValueError(f"pair_roles: nobody sweeps {sorted(set(zones) - set(owner))}")


def pair_role(spec: dict, actor: str) -> dict | None:
    """The share of the sweeping ``actor`` ("person" or "partner") takes when two people clean up together (task.yaml
    ``pair_roles``: ``pan``, his own dustpan; ``sweep``, the crumb zones on his side; ``via``, the lane of a zone of
    his where it is not the zone's own), or None (no split: every zone is anyone's). Only the two-person runner gives
    the actors their roles (cleanup_run.py --people 2); the person alone and the Human-Robot runs never do."""
    return (spec.get("pair_roles") or {}).get(actor)


def role_offers(role: dict | None, task: str) -> bool:
    """Whether an actor with the two-person ``role`` (pair_role) is offered ``task``: of the sweeps, only his own
    zones', and only his own dustpan's emptying; every other job (the put-aways, the wipes, the tools, the board) goes
    to whoever is free and reaches it. No role: everything."""
    if role is None:
        return True
    kind, _, variant = task.partition("_")
    if kind == "Sweep":
        return variant in (role.get("sweep") or ())
    if kind == "EmptyDustpan":
        return variant == role.get("pan")
    return True


def zone_lane(spec: dict, zone: str, role: dict | None = None) -> str | None:
    """The zone the pushes from ``zone`` into the actor's dustpan cross (the Sweep template's ``lane``): the role's
    ``via`` for it (pair_role; None there: straight into his own dustpan), else the zone's own ``via``."""
    via = (role or {}).get("via") or {}
    return via[zone] if zone in via else spec["crumbs"]["zones"][zone].get("via")


def with_role_lanes(spec: dict, roles: dict | None) -> dict:
    """The spec of a two-person episode that ran with ``roles`` (condition.json ``pair_roles``): each zone's ``via``
    the lane of the one who sweeps it (zone_lane), for a reader that grounds a sweep without its actor (the offline
    scorer's preconditions). ``spec`` itself when no role changes a lane."""
    lanes = {zone: zone_lane(spec, zone, role) for role in (roles or {}).values() for zone in role.get("sweep") or ()}
    zones = spec["crumbs"]["zones"]
    if all(lanes[z] == zones[z].get("via") for z in lanes if z in zones):
        return spec
    changed = {z: {**cfg, "via": lanes[z]} if z in lanes else cfg for z, cfg in zones.items()}
    return {**spec, "crumbs": {**spec["crumbs"], "zones": changed}}


def preference_text(spec: dict) -> str | None:
    """The household's sauce sorting as a sentence (``preferences.text`` filled with each colour's bottles)."""
    prefs, name = spec.get("preferences"), spec.get("preference")
    if not prefs or not name:
        return None
    labels: dict[str, list[str]] = {}
    for obj, dest in prefs["profiles"][name].items():
        labels.setdefault(dest, []).append(spec["objects"][obj]["label"].removesuffix(" bottle"))
    return prefs["text"].format(**{dest: " and ".join(names) + (" bottles" if len(names) > 1 else " bottle")
                                   for dest, names in labels.items()})  # fmt: skip


def instructions(spec: dict, role: str, language: bool = True) -> list[str]:
    """What an actor is told about the task (README "Information boundary"): a person, the rules and the household's
    sauce sorting; the robot nothing with the language channel on (it learns the task from the person), the same
    text as its recipe with the channel off."""
    if role not in ("person", "robot"):
        raise ValueError(f"role {role!r}: person or robot")
    if role == "robot" and language:
        return []
    rules = spec["rules_text"]
    rules = list(rules) if isinstance(rules, (list, tuple)) else [str(rules).strip()]
    sorting = preference_text(spec)
    return rules + ([sorting] if sorting else [])


def name_of(spec: dict, key: str) -> str:
    """What the person calls an object, a tool or a place: its ``label``, else its key in words. (In one run
    a job handed to the robot was spoken as "put the mayonnaise bottle into the sauce bin", the place's key, where the
    person says "the white sauce basket", and the robot took up "sauce bin".)"""
    for table in ("objects", "tools", "places"):
        cfg = (spec.get(table) or {}).get(key)
        if cfg and cfg.get("label"):
            return str(cfg["label"])
    return key.replace("_", " ")


def group_of(spec: dict, place: str) -> str:
    """The group a place belongs to (itself when it names none)."""
    return (spec["places"].get(place) or {}).get("group", place)


def members(spec: dict, dest: str) -> list[str]:
    """The places a destination stands for: a group's places, or the place itself."""
    return [p for p in spec["places"] if group_of(spec, p) == dest] or [dest]


def bodied_places(spec: dict) -> list[str]:
    """The places that are bodies of the layout (not an ``area``: a patch of worktop, a tool's hand-off spot)."""
    return [p for p, cfg in spec["places"].items() if (cfg or {}).get("mode") != "area"]


def handoff_of(spec: dict, tool: str) -> str | None:
    """The area place where ``tool`` is laid down for the other actor to take (task.yaml ``tools.<tool>.handoff``)."""
    return (spec["tools"].get(tool) or {}).get("handoff")


def area_zone(spec: dict, place: str) -> str | None:
    """The crumb zone an area place's middle lies in (its hand-off waits until that zone is swept)."""
    x0, x1, y0, y1 = spec["places"][place]["box"]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    for zone, cfg in spec["crumbs"]["zones"].items():
        zx0, zx1, zy0, zy1 = cfg["box"]
        if zx0 <= cx <= zx1 and zy0 <= cy <= zy1:
            return zone
    return None


def fit_layout(spec: dict, objects: dict) -> dict:
    """The spec for a layout that keeps only some of a group's places (one shared put-away set where task.yaml names
    one on each side, ``make_cleanup_layouts.py shared``): the group's places the layout lacks are dropped. A group
    keeps the places the layout has; a group the layout has none of, and a place in no group, stay (the observer
    reports them missing). ``objects``: the layout's objects section. Returns ``spec`` itself when nothing is
    dropped, else a copy with its own ``places``."""
    present = {n for n, s in objects.items() if isinstance(s, dict) and not s.get("removed")}
    groups: dict[str, list[str]] = {}
    for place, cfg in spec["places"].items():
        if (cfg or {}).get("group"):
            groups.setdefault(cfg["group"], []).append(place)

    def there(place):
        return (spec["places"][place] or {}).get("body", place) in present

    drop = {p for places in groups.values() if any(map(there, places)) for p in places if not there(p)}
    if not drop:
        return spec
    return {**spec, "places": {p: cfg for p, cfg in spec["places"].items() if p not in drop}}


def pans(spec: dict) -> list[str]:
    """The dustpans crumbs are swept into (the ``dustpan`` group; none on a table that is not swept, task_real.yaml)."""
    return [p for p in members(spec, "dustpan") if p in spec["places"]]


def bins(spec: dict) -> list[str]:
    """The bins (the ``dustbin`` group's places; none on a table without one, v13)."""
    return [p for p in members(spec, "dustbin") if p in spec["places"]]


def pans_emptied(spec: dict) -> bool:
    """Whether the dustpans are emptied into a bin (task.yaml ``crumbs.pans_emptied``, default true): v13 has no bin, a crumb swept into either dustpan is done, and nobody empties a pan (no EmptyDustpan, no
    ``empty`` pan goal, the brush done once every zone is swept)."""
    return bool(spec["crumbs"].get("pans_emptied", True))


def normal_reach_only(spec: dict) -> set[str] | str:
    """What the person reaches only with his standing reach wherever it lies (task.yaml ``reach.normal_only``: a list of
    names, or ``all``; v13: all, "the person stays on his side of the middle line"): the H-R runner's far
    reach for things the robot moved (cleanup.agent.REACH_FAR_M) does not apply, so the robot must hand them over or
    put them back within his reach."""
    names = (spec.get("reach") or {}).get("normal_only") or ()
    return "all" if names == "all" else set(names)


def far_reach_allowed(spec: dict, name: str) -> bool:
    """Whether the H-R person may reach REACH_FAR_M ahead for ``name`` once it was moved (normal_reach_only)."""
    only = normal_reach_only(spec)
    return only != "all" and name not in only


def wiping_tools(spec: dict) -> list[str]:
    """Tools whose work is the wiping (``use: wipe``; the dish towel when no tool says so)."""
    named = [t for t, cfg in spec["tools"].items() if (cfg or {}).get("use") == "wipe"]
    return named or [t for t in spec["tools"] if t == "dish_towel"]


def objects_of(spec: dict, *classes: str) -> list[str]:
    return [n for n, o in spec["objects"].items() if o["class"] in classes]


def leftover_bowls(spec: dict) -> list[str]:
    """Bowls that start with leftovers (each leftover names its bowl)."""
    return sorted({o["bowl"] for o in spec["objects"].values() if o["class"] == "leftover"})


def astray(spec: dict, piece: str, place) -> bool:
    """Whether a leftover out of every dish, resting at ``place`` (observed ``where``), lies astray, to be picked up:
    on the table or the board, or in a place of another destination than its own. (In one run the
    robot's turkey bowl, dropped into the sauce basket, tipped its slices out there; in the basket they were never
    "spilled", PickUp was never offered and three stayed among the bottles, 36/39.)"""
    if place in ("table", "board"):
        return True
    return place in spec["places"] and group_of(spec, place) != spec["objects"][piece]["dest"]


def observed_facts(state: dict, spec: dict) -> set[tuple]:
    """Facts measured in ``state``; a predicate whose evidence is absent produces no fact (see unknown_predicates)."""
    facts: set[tuple] = set()
    holders = state.get("holders") or {}
    where = state.get("where") or {}
    tracked = set(where) | set(spec["objects"]) | set(spec["tools"])
    for name in tracked:
        holder = holders.get(name)
        if holder:
            facts.add(("held", name, str(holder[0])))
        else:
            facts.add(("released", name))
            place = where.get(name)
            if place:
                facts.add(("at", name, place))
                if place in spec["places"]:
                    facts.add(("at", name, group_of(spec, place)))
    contents = state.get("bowl_contents") or {}
    for dish in objects_of(spec, "bowl", "plate"):
        if dish in contents:
            facts.add(("has_leftovers", dish) if contents[dish] else ("empty", dish))
    if "bowl_contents" in state:
        in_dish = {p for pieces in contents.values() for p in pieces}
        for piece in objects_of(spec, "leftover"):
            if piece not in in_dish and astray(spec, piece, where.get(piece)) and not holders.get(piece):
                facts.add(("spilled", piece))
    crumbs = state.get("crumbs") or {}
    collected = set(pans(spec)) | set(bins(spec))
    if "crumbs" in state:
        for pan in pans(spec):
            facts.add(("loaded", pan) if any(loc == pan for loc in crumbs.values()) else ("empty", pan))
    if "crumbs" in state:
        for c, loc in crumbs.items():
            facts.add(("collected", c) if loc in collected else ("loose", c) if loc == "loose" else ("off_table", c))
    zone_of = state.get("crumb_zone") or {}
    max_left = int(spec["crumbs"].get("max_left", 0))
    swept_all = "crumbs" in state
    for zone in spec["crumbs"]["zones"]:
        if not (state.get("zone_blockers") or {}).get(zone):
            if "zone_blockers" in state:
                facts.add(("cleared", zone))
        left = [c for c, z in zone_of.items() if z == zone and crumbs.get(c) not in collected]
        if "crumbs" in state and len(left) <= max_left:
            facts.add(("swept", zone))
        else:
            swept_all = False
    stains = state.get("stains")
    coverage = float(spec["wipe"]["coverage"])
    clean_all = stains is not None
    for stain in spec["stains"]:
        if "stain_blockers" in state and not state["stain_blockers"].get(stain):
            facts.add(("spot_clear", stain))
        if stains is not None and float(stains.get(stain, 0.0)) >= coverage:
            facts.add(("clean", stain))
        else:
            clean_all = False
    for name, ok in (state.get("aligned") or {}).items():
        if ok:
            facts.add(("aligned", name))
    home = state.get("tools_home") or {}
    for tool in spec["tools"]:
        if home.get(tool) and not holders.get(tool):
            facts.add(("tool_returned", tool))
    pans_empty = all(("empty", pan) in facts for pan in pans(spec)) or not pans_emptied(spec)
    wipers = wiping_tools(spec)
    for tool in spec["tools"]:
        done = clean_all if tool in wipers else (swept_all and pans_empty)
        if done:
            facts.add(("tool_done", tool))
    return facts


def unknown_predicates(state: dict) -> frozenset[str]:
    """Predicates whose evidence is missing from ``state`` (they evaluate to unknown, never to True)."""
    unknown = set()
    if "where" not in state:
        unknown |= {"at", "released", "held"}
    if "bowl_contents" not in state:
        unknown |= {"empty", "has_leftovers", "spilled"}
    if "crumbs" not in state:
        unknown |= {"swept", "loaded", "empty", "tool_done", "loose", "collected", "off_table"}
    if "zone_blockers" not in state:
        unknown.add("cleared")
    if "stain_blockers" not in state:
        unknown.add("spot_clear")
    if state.get("stains") is None:
        unknown |= {"clean", "tool_done"}
    if "tools_home" not in state:
        unknown.add("tool_returned")
    if "aligned" not in state:
        unknown.add("aligned")
    return frozenset(unknown)


def goal_facts(spec: dict) -> list[tuple]:
    """The task's final goal, grounded (each fact one subgoal of the progress metric)."""
    goal = [("at", name, obj["dest"]) for name, obj in spec["objects"].items()]
    goal += [("empty", bowl) for bowl in leftover_bowls(spec)]
    goal += [("swept", zone) for zone in spec["crumbs"]["zones"]]
    goal += [("empty", pan) for pan in pans(spec) if pans_emptied(spec)]
    goal += [("clean", stain) for stain in spec["stains"]]
    goal += [("tool_returned", tool) for tool in spec["tools"]]
    goal += [("aligned", name) for name in spec.get("align", {})]
    return goal


def goal_groups(spec: dict) -> dict[str, list[tuple]]:
    """The goal by subtask category (T1 sorting .. T5 restoration), for the progress breakdown."""
    sorting = [("at", n, o["dest"]) for n, o in spec["objects"].items() if o["class"] not in ("bowl", "plate")]
    dishes = [("at", n, o["dest"]) for n, o in spec["objects"].items() if o["class"] in ("bowl", "plate")]
    dishes += [("empty", bowl) for bowl in leftover_bowls(spec)]
    return dict(
        T1_sorting=sorting,
        T2_dishes=dishes,
        T3_sweeping=[("swept", z) for z in spec["crumbs"]["zones"]]
        + [("empty", pan) for pan in pans(spec) if pans_emptied(spec)],
        T4_wiping=[("clean", s) for s in spec["stains"]],
        T5_restoration=[("tool_returned", t) for t in spec["tools"]] + [("aligned", n) for n in spec.get("align", {})],
    )


def bindings(actor: str, task: str, info: dict) -> dict:
    kind, _, variant = task.partition("_")
    item = info.get("item") or ""
    return dict(actor=actor, task_id=f"{actor}:{task}", kind=kind, variant=variant, item=item,
                dest=info.get("dest") or "", zone=info.get("zone") or "", lane=info.get("lane") or "",
                stain=info.get("stain") or "", after=info.get("after") or "",
                tool=info.get("tool") or item, in_hand=info.get("in_hand") or "")  # fmt: skip


def _conditions(rows, b: dict) -> list[tuple]:
    out = []
    for row in rows or ():
        if isinstance(row, dict):
            if b.get(row["when"]):
                out += _conditions(row.get("then"), b)
            else:
                out += _conditions(row.get("else"), b)
            continue
        out.append(parse_pred(row.format_map(b)))
    return out


def manipulated_items(info: dict) -> set[str]:
    """Objects a task moves or holds (reserved; the start check requires them released by everyone else)."""
    names = {info.get("item"), info.get("grasp"), *info.get("tools", ())}
    return {n for n in names if n}


def resources(task: str, info: dict) -> list[str]:
    """What two actors must not use at once: the objects (not in a hand-over, ``take_from``: both hold it then, by
    design), the destination, the zone or stain, the tools."""
    out = set() if info.get("take_from") else {f"item/{n}" for n in manipulated_items(info)}
    if info.get("place") or info.get("dest"):
        out.add(f"place/{info.get('place') or info['dest']}")
    for key in ("zone", "lane"):
        if info.get(key):
            out.add(f"zone/{info[key]}")
    if info.get("stain"):
        out.add(f"stain/{info['stain']}")
    return sorted(out)


def _absent(fact: tuple, spec: dict) -> bool:
    """A precondition about a crumb zone or a stain the task does not have: nothing to wait for (task_real.yaml has no
    zones, and AlignBoard's template waits for the board's two zones to be swept)."""
    if fact[0] == "swept" and len(fact) > 1:
        return fact[1] not in spec["crumbs"]["zones"]
    if fact[0] == "clean" and len(fact) > 1:
        return fact[1] not in spec["stains"]
    return False


def grounded_task(actor: str, task: str, info: dict, spec: dict) -> AtomicTask | None:
    """The atomic template of ``task``'s kind with ``info``'s bindings, or None if the kind has no template."""
    kind = task.partition("_")[0]
    template = spec["atomics"].get(kind)
    if template is None:
        return None
    b = bindings(actor, task, info)
    return AtomicTask(
        id=b["task_id"],
        skill=task,
        possible_agents=[actor],
        pre=[p for p in _conditions(template.get("pre"), b) if not _absent(p, spec)],
        success=_conditions(template.get("success"), b),
        duration=float(template.get("duration", 1.0)),
        resources=resources(task, info),
        params=dict(kind=kind, item=b["item"], dest=b["dest"], zone=b["zone"], stain=b["stain"]),
    )


def task_rank(task: str, spec: dict) -> int:
    """The task's place in the spec's ``schedule_order``: an entry is a kind (``PutAway``) or a kind for one class of
    object (``StackDish/plate``) or for one named zone, stain or object (``Sweep/middle``); the first entry that
    matches counts."""
    kind, _, variant = task.partition("_")
    cls = (spec["objects"].get(variant) or {}).get("class")
    order = spec.get("schedule_order") or list(KINDS)
    for k, entry in enumerate(order):
        entry_kind, _, entry_cls = entry.partition("/")
        if entry_kind == kind and (not entry_cls or entry_cls in (cls, variant)):
            return k
    return len(order)
