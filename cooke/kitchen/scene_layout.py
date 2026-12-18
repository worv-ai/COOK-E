"""Scenario layout files: start placements of a scenario's props, cutting board and regions, plus added Objaverse props.

A layout file overrides placement only; everything else (sizes, masses, task parameters) stays in the scenario YAML.
The Viser layout editor (``--layout-edit``, :mod:`layout_editor`) writes it; ``--scenario <file>`` loads it, and
from then on :func:`kitchen_scene.load_config` returns the merged configuration everywhere (scene build, scene rules,
episode metadata). XY in metres in the GR1/world frame, like the scenario YAML; yaw in radians about +z::

    scenario: sandwich
    skip_tasks: [SetPlate]                        # done from the start; the plate must then start on the dining counter
    objects:
      bread: {xy: [0.84, -0.62], yaw: 0.0}
      knife: {xy: [0.36, -0.62], yaw: 0.0}        # the block with the knife standing in it
      apple: {kind: objaverse, asset: apple/apple_0, xy: [0.70, 0.10], yaw: 0.0, scale: 1.0, mass: 0.15}
      pickle: {xy: [0.84, -0.10], yaw: 0.0, removed: true}   # out of play (see below)
    cutting_board: {xy: [0.58, -0.30], yaw: 0.0}
    stations:
      dining_counter: {xy: [0.72, 0.35], yaw: 0.0}  # the task checks use the region's turned frame
      counter_robot: {removed: true}              # region left out (station_removal_refusal: not the required ones)

An ``objaverse`` object is a RoboCasa Objaverse asset (``category/instance`` under the kitchen setup's ``objaverse``
directory) added as a free prop; its ``xy`` is the centre of its collision footprint. ``removed: true`` on a scenario
prop, the knife (with its block) or the cutting board takes it out of play: the body stays in the model (the task
runtime looks every prop up by name) but is parked under the floor, without gravity or contacts, like the uncut tomato
slice. An added Objaverse prop is removed by leaving it out of the file. ``removed: true`` on a region leaves it out of
the merged scenario altogether (a region is only a marker and a check box), except the guest serving area, the dining
counter while SetPlate is not skipped and the last counter region (:func:`station_removal_refusal`). ``asset:`` (and ``scale:``) on the task
``knife`` or ``plate`` builds that task prop from an Objaverse model instead of the proxy (``xy`` is then its footprint
centre; the knife lies on the worktop, no block): the task checks keep working because the body keeps its name, and the
builder names the knife's blade hulls and gives the plate its region site. ``skip_tasks`` drops setup tasks
(``sandwich_runtime.SKIPPABLE_TASKS``: SetPlate, PlaceBreadOnBoard, PlaceTomatoOnBoard): the runtime counts them done
from the start and the state engine never assigns them, so the layout must start with their effect in place.
The serving region may be named ``guest_serving_area`` or ``final_serving_area`` (:data:`SERVING_STATIONS`, one
role; :func:`serving_station`). A sandwich scenario file's top-level ``assembly: plate`` (default ``board``,
:data:`ASSEMBLIES`) switches the task list to the plate-assembly variant (the sandwich built on the plate in the
serving region; ``sandwich_runtime``); a layout file cannot change it, the layout editor's Save keeps it.
``kitchen: {island_depth: D, fixtures: {sink: {xy: [x, y], yaw: r}, cooktop: {...}}}`` rebuilds layout061's island at
launch at depth D with the sink / the stovetop (``cooktop``, alias ``stove``) centred at xy and turned to yaw (180 degree
steps), their counters and cabinets moved with them (``hri_kitchen.plan_fixture_moves`` checks the fit).
``kitchen: {layout_patch: {refrigerator: {pos: [x, y, z]}, island_storage: {panel_config: {handle_vpos: top}}}}``
merges settings into named layout061 fixtures or whole group sections before the compile
(``hri_kitchen.apply_layout_patch``; layout-YAML kitchen frame, not GR1's).
``kitchen: {counter_tops: {preparation_counter_island: {rgb: [0.42, 0.25, 0.16], texture: false}}}`` colours a counter
top (any kitchen layout; the table kitchen's table is ``preparation_counter_island``): rgb 0-1, ``texture: true`` (the default)
tints the layout's texture, ``false`` paints it plain (:func:`kitchen_counter_tops`, ``hri_kitchen.apply_counter_colors``;
the layout editor's *Table colour* folder writes it). The same entry's ``size: [x, y]`` (metres along the layout's x
and y) and ``top: h`` (the top's height above the floor) rebuild a free-standing table (a counter built hollow, no base:
the table kitchen's, layout069's) at that size: the edge facing the robot stays, so the rig on it and the human stay where they
are, and the props, regions and the rig follow the top's height (``hri_kitchen.apply_counter_sizes``; the editor's
*Table size* folder writes them).
A ``fixture`` object (``{kind: fixture, asset: microwaves/Microwave011, xy, yaw, scale, mount: counter|floor}``) is a
RoboCasa fixture added as a fixed, articulated body (``robocasa_fixtures.py``); the task checks ignore it.
A scene-only scenario (``name: scene``, :data:`SCENE_ONLY`, ``kitchen/scene_only.py``) holds only the kitchen layout,
the robots' start and such added objects: no regions, board, task director or checks.
An object's ``z`` (metres, 0-0.3) starts it that far above the worktop, on another support (the ingredient board, a
tray, the stovetop); gravity settles it (``kitchen.props.add_sandwich_scene``).
``kitchen: {arm: arx5, base: fixed, rig: {xy: [x, y], yaw: r}}`` names the kitchen robot a scenario is laid out for
(``kitchen_robots.py``: ``panda``, or the fixed dual-arm ``arx5`` / ``yam``, always ``base: fixed``) and moves the
dual-arm rig (world pose of the midpoint of its arm bases; default the kitchen file's hri ``robot_rig_pose``);
``kitchen: {rig_mount: <name>}`` picks how the rig's two arm bases stand (``robodojo``, the default: RoboDojo's, flat on
the worktop; or a mount the kitchen file's hri offers under ``robot_rig_mounts``, e.g. layout067's ``layout``:
pedestals and toe-in, ``kitchen_robots.RigMount``); a layout file may change only ``rig`` and ``rig_mount``. The
top-level ``layout:`` names the kitchen layout (``configs/kitchens``, default layout061,
:func:`scenario_kitchen_layout`); ``island_depth`` and ``fixtures`` rebuild layout061's island only.
"""

from copy import deepcopy
from datetime import date
import math
from pathlib import Path
import re

import numpy as np
import yaml

LAYOUT_SCENARIOS = ("sandwich", "scene")
SCENE_ONLY = "scene"
OBJAVERSE_DEFAULTS = {"yaw": 0.0, "scale": 1.0, "mass": 0.15}
FIXTURE_KEYS = {"kind", "asset", "xy", "yaw", "scale", "mount", "z", "label", "pose"}
OBJAVERSE_KEYS = {"kind", "asset", "xy", "yaw", "scale", "mass", "z", "surface_z", "fixed", "label", "pose", "spread",
                  "rolling", "friction"}  # fmt: skip
Z_RANGE = (0.0, 0.3)
POSE_HEIGHT_RANGE = (-1.0, 3.0)
ADDED_KINDS = ("objaverse", "fixture")
MODEL_KINDS = ("knife", "plate", "tomato", "tomato_slice", "bread", "turkey_slice", "pickle_slice", "condiment")
_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
AUTHORED_ISLAND_DEPTH = 0.9
ROBOT_KEYS = ("gr1", "panda", "arx5", "yam")
KITCHEN_KEYS = {"island_depth", "fixtures", "layout_patch", "arm", "base", "rig", "rig_mount", "counter_tops"}
LAYOUT_KITCHEN_KEYS = KITCHEN_KEYS - {"arm", "base"}
KITCHEN_BASES = ("fixed", "mobile")
LAYOUT_DIR = Path(__file__).resolve().parents[2] / "configs/kitchens"
ISLAND_KITCHEN_KEYS = ("island_depth", "fixtures")
_ACTIVE: dict[str, Path] = {}
_BASE: dict[str, Path] = {}


def scenario_file_name(data: dict) -> str | None:
    """The --scenario name of a complete scenario file, else None. A complete file is the shipped scenario YAML's
    whole configuration saved elsewhere (``name:`` equal to a shipped scenario's name, ``objects:``, no ``scenario:``
    line), so it does not change when the shipped file does; a layout file only lists placements over it."""
    from cooke.kitchen.kitchen_scene import SCENARIOS

    if not isinstance(data, dict) or "scenario" in data or "objects" not in data or not data.get("name"):
        return None
    return data["name"] if data["name"] in SCENARIOS else None


def use_layout(scenario: str, path: Path | None) -> None:
    """Make :func:`kitchen_scene.load_config` merge ``path`` into ``scenario``'s configuration (None: stop). A complete
    scenario file (:func:`scenario_file_name`) replaces the shipped YAML instead of being merged over it."""
    if path is None:
        _ACTIVE.pop(scenario, None)
        _BASE.pop(scenario, None)
        return
    if scenario not in LAYOUT_SCENARIOS:
        raise ValueError(f"Layout files support --scenario {', '.join(LAYOUT_SCENARIOS)}, not {scenario}")
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Scenario layout not found: {path}")
    if scenario_file_name(read_layout(path)) == scenario:
        _BASE[scenario] = path.resolve()
        _ACTIVE.pop(scenario, None)
        return
    _BASE.pop(scenario, None)
    _ACTIVE[scenario] = path.resolve()


def active_base(scenario: str) -> Path | None:
    """The complete scenario file load_config reads for ``scenario`` instead of the shipped one, if any."""
    return _BASE.get(scenario)


def scenario_island_depth(config: dict) -> float:
    """The island depth a scenario (or merged) configuration is laid out at: its ``kitchen.island_depth``, else 0.9."""
    from cooke.kitchen.hri_kitchen import ISLAND_DEPTH_RANGE

    kitchen = config.get("kitchen") or {}
    if set(kitchen) - KITCHEN_KEYS:
        raise ValueError(f"kitchen: only {', '.join(sorted(KITCHEN_KEYS))} can be set")
    depth = float(kitchen.get("island_depth", AUTHORED_ISLAND_DEPTH))
    if not math.isfinite(depth) or not ISLAND_DEPTH_RANGE[0] <= depth <= ISLAND_DEPTH_RANGE[1]:
        raise ValueError(f"kitchen: island_depth must be within {ISLAND_DEPTH_RANGE} metres")
    return depth


def _kitchen_robots() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(every kitchen robot, the fixed dual-arm ones), from kitchen_robots.py."""
    from cooke.robot.kitchen_robots import DUAL_ARM_ROBOTS, KITCHEN_ROBOTS

    return tuple(KITCHEN_ROBOTS), tuple(DUAL_ARM_ROBOTS)


def kitchen_rig(value, where: str = "kitchen") -> dict:
    """Check a ``kitchen.rig`` entry: ``{xy: [x, y], yaw: r}``, the dual-arm rig origin's world pose (yaw optional)."""
    if not isinstance(value, dict) or "xy" not in value or set(value) - {"xy", "yaw"}:
        raise ValueError(f"{where} rig: {{xy: [x, y], yaw: r}} (yaw optional), the rig origin's world pose")
    rig = {"xy": _xy(value["xy"], f"{where} rig")}
    if "yaw" in value:
        rig["yaw"] = _number(value, "yaw", f"{where} rig")
    return rig


def kitchen_rig_mount(value, where: str = "kitchen") -> str:
    """Check a ``kitchen.rig_mount`` entry: a mount name (``robodojo`` or one of the layout's ``robot_rig_mounts``)."""
    if not isinstance(value, str) or not value.isidentifier():
        raise ValueError(f"{where} rig_mount: a mount name (robodojo, or one the layout's robot_rig_mounts offers)")
    return value


def scenario_kitchen(config: dict) -> dict:
    """The kitchen robot a configuration is laid out for, from its ``kitchen`` section, validated:
    ``{"arm": name | None, "base": "fixed" | "mobile" | None, "rig": {"xy": [x, y], "yaw": r, "mount": m} | None}``.

    ``arm`` is a kitchen_robots name (None: the launch flags choose, as before). A dual-arm robot (arx5, yam) stands
    fixed on its rig, so its ``base`` is ``fixed`` (also when left out); ``base`` needs the ``arm`` it belongs to.
    ``rig`` places the dual-arm rig (world frame: the midpoint of the two arm bases, ``yaw`` the rig's heading; a
    missing yaw keeps the layout's); None: the kitchen file's hri ``robot_rig_pose``. The rig's height is the layout's. A
    ``rig_mount`` other than ``robodojo`` rides along as ``rig["mount"]`` (the rig build reads it there; xy and yaw
    then only when the file moves the rig too); ``robodojo`` (the default) adds nothing."""
    kitchen = config.get("kitchen") or {}
    if not isinstance(kitchen, dict) or set(kitchen) - KITCHEN_KEYS:
        raise ValueError(f"kitchen: only {', '.join(sorted(KITCHEN_KEYS))} can be set")
    robots, dual = _kitchen_robots()
    arm, base = kitchen.get("arm"), kitchen.get("base")
    if arm is not None and arm not in robots:
        raise ValueError(f"kitchen: arm is one of {', '.join(robots)}, not {arm!r}")
    if base is not None:
        if base not in KITCHEN_BASES:
            raise ValueError(f"kitchen: base is {' or '.join(KITCHEN_BASES)}, not {base!r}")
        if arm is None:
            raise ValueError("kitchen: base belongs to a robot; give its arm too (arm: panda, base: mobile)")
    if arm in dual:
        if base == "mobile":
            raise ValueError(f"kitchen: {arm} is two fixed arms on the RoboDojo rig; its base is fixed")
        base = "fixed"
    rig = None
    if kitchen.get("rig") is not None:
        if arm is not None and arm not in dual:
            raise ValueError(f"kitchen: rig places a dual-arm robot ({', '.join(dual)}), not the {arm}")
        rig = kitchen_rig(kitchen["rig"])
    if kitchen.get("rig_mount") is not None:
        from cooke.robot.kitchen_robots import ROBODOJO_MOUNT

        if arm is not None and arm not in dual:
            raise ValueError(f"kitchen: rig_mount mounts a dual-arm robot ({', '.join(dual)}), not the {arm}")
        mount = kitchen_rig_mount(kitchen["rig_mount"])
        if mount != ROBODOJO_MOUNT:
            rig = {**(rig or {}), "mount": mount}
    return {"arm": arm, "base": base, "rig": rig}


def scenario_kitchen_layout(config: dict) -> str:
    """The kitchen a configuration is laid out on: its top-level ``layout:``, a kitchen file (``.yaml``: compiler
    geometry and its ``hri`` metadata) name under configs/kitchens (:data:`LAYOUT_DIR`) or a path from the repository
    root (:func:`kitchen_file`)."""
    name = config.get("layout")
    if not isinstance(name, str) or not name.endswith(".yaml"):
        raise ValueError(f"layout: {name!r}; a kitchen file such as table.yaml")
    return name


def kitchen_file(name) -> Path:
    """The kitchen file ``name`` names: a bare file name under configs/kitchens, else a path from the repository root."""
    path = Path(str(name))
    if path.is_absolute():
        return path
    return LAYOUT_DIR / path if len(path.parts) == 1 else LAYOUT_DIR.parents[1] / path


def _check_kitchen(config: dict, where: str = "kitchen") -> None:
    """A configuration's kitchen section is valid for its layout: robot keys (scenario_kitchen), a ``rig_mount`` the
    layout offers, and no island rebuild keys (no shipped kitchen has a resizable island)."""
    rig = scenario_kitchen(config)["rig"]
    layout = scenario_kitchen_layout(config)
    if rig and rig.get("mount"):
        from cooke.kitchen.hri_kitchen import kitchen_metadata
        from cooke.robot.kitchen_robots import rig_mount

        path = kitchen_file(layout)
        if path.is_file():
            rig_mount(kitchen_metadata(path), rig["mount"], f"{where}: {layout}")
    kitchen_counter_tops((config.get("kitchen") or {}).get("counter_tops"), where)
    rebuild = [key for key in ISLAND_KITCHEN_KEYS if key in (config.get("kitchen") or {})]
    if rebuild:
        raise ValueError(f"{where}: {' and '.join(rebuild)} need a resizable island; {layout} has none")


KITCHEN_FIXTURES = ("sink", "cooktop")
KITCHEN_FIXTURE_ALIASES = {"stove": "cooktop", "stovetop": "cooktop"}


def kitchen_fixtures(value, where: str = "kitchen") -> dict:
    """Check a ``kitchen.fixtures`` mapping (``sink: {xy: [x, y], yaw: r}``, ``cooktop`` / ``stove``: the stovetop)
    and return it with canonical names. xy is the fixture's centre and yaw its heading, GR1/world frame at the file's
    island depth; the kitchen compile checks that the placement fits (hri_kitchen.plan_fixture_moves)."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{where} fixtures: a mapping such as {{sink: {{xy: [x, y], yaw: r}}}}")
    fixtures = {}
    for key, spec in value.items():
        name = KITCHEN_FIXTURE_ALIASES.get(key, key)
        spec, at = spec or {}, f"{where} fixtures.{key}"
        if name not in KITCHEN_FIXTURES:
            raise ValueError(f"{at}: movable kitchen fixtures are {', '.join(KITCHEN_FIXTURES)} (stove = cooktop)")
        if name in fixtures:
            raise ValueError(f"{at}: the {name} is given twice")
        if not isinstance(spec, dict) or set(spec) - {"xy", "yaw"}:
            raise ValueError(f"{at}: only xy and yaw can be set")
        fixtures[name] = {}
        if "xy" in spec:
            fixtures[name]["xy"] = _xy(spec["xy"], at)
        if "yaw" in spec:
            fixtures[name]["yaw"] = _number(spec, "yaw", at)
    return fixtures


def kitchen_layout_patch(value, where: str = "kitchen") -> dict:
    """Check a ``kitchen.layout_patch`` mapping (fixture or group-section name -> settings to merge); the kitchen
    compile checks the names against the layout (hri_kitchen.apply_layout_patch)."""
    if value is None:
        return {}
    if not isinstance(value, dict) or not all(isinstance(spec, dict) for spec in value.values()):
        raise ValueError(f"{where} layout_patch: a mapping such as {{refrigerator: {{pos: [x, y, z]}}}}")
    return deepcopy(value)


COUNTER_TOP_COLOR_KEYS = {"rgb", "texture"}
COUNTER_TOP_SIZE_KEYS = {"size", "top"}
COUNTER_SIZE_RANGE = (0.3, 3.0)
COUNTER_TOP_RANGE = (0.5, 1.3)


def _counter_size(spec: dict, at: str) -> dict:
    """The ``size`` / ``top`` of a counter_tops entry, checked (only the keys it gives)."""
    out = {}
    if "size" in spec:
        size = spec["size"]
        low, high = COUNTER_SIZE_RANGE
        numbers = isinstance(size, (list, tuple)) and len(size) == 2
        if not numbers or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in size):
            raise ValueError(f"{at}: size is [x, y] in metres (the layout's x and y), e.g. [1.4, 1.1]")
        if not all(math.isfinite(float(v)) and low <= float(v) <= high for v in size):
            raise ValueError(f"{at}: size values are from {low:g} to {high:g} metres, got {list(size)}")
        out["size"] = [float(v) for v in size]
    if "top" in spec:
        top, (low, high) = spec["top"], COUNTER_TOP_RANGE
        if isinstance(top, bool) or not isinstance(top, (int, float)) or not math.isfinite(float(top)):
            raise ValueError(f"{at}: top is the top's height above the floor in metres, e.g. 0.95")
        if not low <= float(top) <= high:
            raise ValueError(f"{at}: top is from {low:g} to {high:g} metres above the floor, got {top}")
        out["top"] = float(top)
    return out


def kitchen_counter_tops(value, where: str = "kitchen") -> dict:
    """Check a ``kitchen.counter_tops`` mapping and return it normalised: compiled counter name (the table kitchen's table:
    ``preparation_counter_island``) -> ``{"rgb": [r, g, b], "texture": bool}`` and/or ``{"size": [x, y], "top": h}``.
    ``rgb`` is three numbers from 0 to 1; ``texture`` (optional, default true) keeps the layout's texture under the
    colour (MuJoCo multiplies them: a tint, white leaves the texture as it is), false paints the top plain. ``size``
    (metres along the layout's x and y; the table kitchen's table: [1.4, 1.1]) and ``top`` (the top's height above the floor,
    0.95 there) rebuild a free-standing table (hri_kitchen.apply_counter_sizes: the edge facing the robot stays). The
    kitchen build checks the counter names (hri_kitchen.apply_counter_colors / apply_counter_sizes name the kitchen's
    counters)."""
    if value is None:
        return {}
    example = "{preparation_counter_island: {rgb: [0.42, 0.25, 0.16], texture: false, size: [1.4, 1.1], top: 0.95}}"
    if not isinstance(value, dict):
        raise ValueError(
            f"{where} counter_tops: a mapping of counter name -> {{rgb, texture, size, top}}, e.g. {example}"
        )
    tops = {}
    for counter, spec in value.items():
        at = f"{where} counter_tops.{counter}"
        if not isinstance(counter, str) or not _NAME.match(counter):
            raise ValueError(f"{at}: a counter name such as preparation_counter_island")
        keys = COUNTER_TOP_COLOR_KEYS | COUNTER_TOP_SIZE_KEYS
        sized = isinstance(spec, dict) and bool(set(spec) & COUNTER_TOP_SIZE_KEYS)
        if (
            not isinstance(spec, dict)
            or set(spec) - keys
            or ("rgb" not in spec and not sized)
            or ("texture" in spec and "rgb" not in spec)
        ):
            raise ValueError(
                f"{at}: {{rgb: [r, g, b], texture: true|false}} and/or {{size: [x, y], top: h}} (rgb 0-1; texture "
                "optional, true keeps the layout's texture tinted; size and top in metres)"
            )
        size = _counter_size(spec, at)
        if "rgb" not in spec:
            tops[counter] = size
            continue
        rgb = spec["rgb"]
        numbers = isinstance(rgb, (list, tuple)) and len(rgb) == 3
        if not numbers or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in rgb):
            raise ValueError(f"{at}: rgb is three numbers from 0 to 1, e.g. [0.42, 0.25, 0.16]")
        rgb = [float(v) for v in rgb]
        if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in rgb):
            raise ValueError(f"{at}: rgb values are from 0 to 1 (not 0-255), got {spec['rgb']}")
        texture = spec.get("texture", True)
        if not isinstance(texture, bool):
            raise ValueError(f"{at}: texture is true (the layout's texture, tinted) or false (a plain colour)")
        tops[counter] = {"rgb": rgb, "texture": texture, **size}
    return tops


def scenario_kitchen_counter_tops(config: dict | None) -> dict | None:
    """The counter-top colours a (merged) scenario configuration builds its kitchen with (``kitchen.counter_tops``,
    checked); None when it sets none."""
    if not config:
        return None
    return kitchen_counter_tops((config.get("kitchen") or {}).get("counter_tops")) or None


def scenario_kitchen_counter_sizes(config: dict | None) -> dict | None:
    """The table sizes of a (merged) scenario configuration: counter -> ``{"size": [x, y], "top": h}`` (the keys its
    ``kitchen.counter_tops`` entry gives); None when it resizes none."""
    tops = scenario_kitchen_counter_tops(config) or {}
    sizes = {name: {k: v for k, v in spec.items() if k in COUNTER_TOP_SIZE_KEYS} for name, spec in tops.items()}
    return {name: spec for name, spec in sizes.items() if spec} or None


def station_kind(name: str, spec: dict | None = None) -> str:
    """A region's role: its ``kind``, else ``counter`` for ``counter`` / ``counter_<anything>``, else its name. Every
    counter-kind region counts for "on the counter" (a scene may have several, e.g. one per robot)."""
    kind = (spec or {}).get("kind")
    if kind:
        return str(kind)
    return "counter" if name == "counter" or name.startswith("counter_") else name


def counter_stations(config: dict) -> list[str]:
    """Names of the scenario's counter regions (``station_kind`` counter), in file order."""
    return [name for name, spec in (config.get("stations") or {}).items() if station_kind(name, spec) == "counter"]


STATION_KEYS = {"label", "xy", "size", "color", "yaw", "kind"}
REQUIRED_STATIONS = {"sandwich": ("guest_serving_area",)}
OPTIONAL_WHEN_SKIPPED = {"sandwich": {"dining_counter": "SetPlate"}}
SERVING_STATIONS = ("guest_serving_area", "final_serving_area")
ASSEMBLIES = ("board", "plate")


def assembly_of(config) -> str:
    """The configuration's sandwich assembly variant: ``board`` (absent, the default) or ``plate``."""
    value = config.get("assembly") if hasattr(config, "get") else None
    value = "board" if value is None else value
    if value not in ASSEMBLIES:
        raise ValueError(f"assembly: {value!r}; choose from {', '.join(ASSEMBLIES)} (default board)")
    return value


def serving_station(config) -> str | None:
    """The serving region's name in ``config`` (``guest_serving_area`` or ``final_serving_area``, the first present in
    file order), or None."""
    stations = (config.get("stations") if hasattr(config, "get") else None) or {}
    return next((name for name in stations if name in SERVING_STATIONS), None)


def _required_missing(config: dict, stations, scenario: str | None) -> list[str]:
    """Required regions of ``scenario`` absent from ``stations`` (a serving region under either name counts)."""
    missing = []
    for name in REQUIRED_STATIONS.get(scenario, ()):
        names = SERVING_STATIONS if name in SERVING_STATIONS else (name,)
        if not any(n in stations for n in names):
            missing.append(" or ".join(names))
    return missing


def _optional_when_skipped(config: dict) -> dict:
    """Regions required unless their task is skipped; none in the plate-assembly variant (no SetPlate)."""
    if assembly_of(config) != "board":
        return {}
    return OPTIONAL_WHEN_SKIPPED.get(config.get("name"), {})


REQUIRES_COUNTER = ("sandwich",)


def station_removal_refusal(config: dict, name: str, gone=()) -> str | None:
    """Why the region ``name`` cannot be removed from ``config`` (merged: its ``name``, ``stations``, ``skip_tasks``),
    ``gone`` being regions already removed; None when it can. The layout editor and layout files share these rules."""
    scenario = config.get("name")
    if name in REQUIRED_STATIONS.get(scenario, ()) or (
        name in SERVING_STATIONS and SERVING_STATIONS[0] in REQUIRED_STATIONS.get(scenario, ())
    ):
        others = [n for n in SERVING_STATIONS if n != name and n in (config.get("stations") or {}) and n not in gone]
        if not others:
            tasks = (
                "PlaceBreadOnPlate and the success check"
                if assembly_of(config) == "plate"
                else "SandwichOntoPlate, ServeSandwich"
            )
            return f"{name} stays: the plate tasks ({tasks}) check it by name"
    task = _optional_when_skipped(config).get(name)
    if task and task not in (config.get("skip_tasks") or ()):
        return f"{name} stays while {task} is not skipped ({task} ends with the plate on it); skip {task} first"
    spec = (config.get("stations") or {}).get(name)
    if scenario in REQUIRES_COUNTER and station_kind(name, spec) == "counter":
        if not [other for other in counter_stations(config) if other != name and other not in gone]:
            return (
                f"{name} is the last counter region: the on-the-counter checks (knife put back, mayonnaise stood "
                "back) need one"
            )
    return None


def _check_stations(config: dict) -> None:
    stations = config.get("stations") or {}
    for name, spec in stations.items():
        extra = sorted(set(spec or {}) - STATION_KEYS)
        if extra:
            nested = [k for k in extra if isinstance(spec[k], dict)]
            hint = f" ({', '.join(nested)} look like regions indented under {name}: dedent them)" if nested else ""
            raise ValueError(f"stations.{name}: unknown keys {', '.join(extra)}{hint}")
    name = config.get("name")
    missing = _required_missing(config, stations, name)
    if missing:
        raise ValueError(
            f"stations: {name} needs the regions {', '.join(missing)} (the plate tasks check them by name)"
        )
    skipped = set(config.get("skip_tasks") or ())
    for region, task in _optional_when_skipped(config).items():
        if region not in stations and task not in skipped:
            raise ValueError(
                f"stations: {name} needs {region} for {task} (the plate must end on it); add the region or skip the "
                f"task (skip_tasks: [{task}])"
            )
    if name in REQUIRES_COUNTER and not counter_stations(config):
        raise ValueError(
            f"stations: {name} needs a counter region (counter, counter_<name> or kind: counter) for its "
            "on-the-counter checks"
        )


def robot_start_pose(robots, where: str) -> dict:
    """A validated ``robots`` section: ``{gr1: {<joint>: value, ..., base: {xy: [x, y], yaw: r}}, panda: {...}}``.
    ``base`` is the robot's start base as a world pose (robot_bases.py; ``yaw`` optional: its default heading). The
    fixed dual-arm robots (``arx5``, ``yam``) take joint values only; their rig moves with ``kitchen.rig``."""
    if not isinstance(robots, dict) or set(robots) - set(ROBOT_KEYS):
        raise ValueError(f"{where}: only {', '.join(ROBOT_KEYS)}")
    dual = _kitchen_robots()[1]
    pose = {}
    for robot, joints in robots.items():
        joints = joints or {}
        if not isinstance(joints, dict):
            raise ValueError(f"{where}.{robot}: joint values and an optional base: {{xy: [x, y], yaw: r}}")
        entry = {}
        for joint, value in joints.items():
            if joint == "base" and robot in dual:
                raise ValueError(f"{where}.{robot}: the {robot} arms are fixed; kitchen: {{rig: ...}} moves them")
            if joint == "base":
                base = value or {}
                if not isinstance(base, dict) or "xy" not in base or set(base) - {"xy", "yaw"}:
                    raise ValueError(f"{where}.{robot}.base: {{xy: [x, y], yaw: r}} (yaw optional)")
                entry["base"] = {"xy": _xy(base["xy"], f"{where}.{robot}.base")}
                if "yaw" in base:
                    entry["base"]["yaw"] = _number(base, "yaw", f"{where}.{robot}.base")
            else:
                entry[str(joint)] = _number(joints, joint, f"{where}.{robot}")
        pose[robot] = entry
    return pose


def normalize_scenario(config: dict) -> dict:
    """Accept the cutting board as an ``objects`` entry (``cutting_board: {xy, size, thickness}``, optionally
    ``kind: cutting_board``) as well as a top-level section, and return the config with it top-level, where the scene
    builder, the runtime and the editor read it. A fixed fixture, not a free prop: it never joins the prop lists.
    Rejects station entries with unknown keys and a sandwich scenario without its plate regions. A file's ``robots``
    section (start joints and bases, as in a layout) becomes ``start_pose``. Validates ``assembly`` (sandwich only)."""
    if assembly_of(config) != "board" and config.get("name") != "sandwich":
        raise ValueError(f"assembly: {config['assembly']} is a sandwich variant; {config.get('name')!r} has none")
    _check_stations(config)
    _check_kitchen(config)
    if "robots" in config:
        if "start_pose" in config:
            raise ValueError("Give the robots' start once: robots (or the older start_pose), not both")
        config = {**config, "start_pose": robot_start_pose(config["robots"], "robots")}
        config.pop("robots")
    elif config.get("start_pose"):
        config = {**config, "start_pose": robot_start_pose(config["start_pose"], "start_pose")}
    if "cameras" in config:
        from cooke.kitchen.scene_cameras import validate as validate_cameras

        config = {**config, "cameras": validate_cameras(config["cameras"])}
    objects = config.get("objects") or {}
    if config.get("name") == SCENE_ONLY:
        extra = sorted(set(config) & {"stations", "cutting_board", "skip_tasks", "assembly", "oven", "stove"})
        if extra:
            raise ValueError(
                f"A scene-only scenario (name: {SCENE_ONLY}) holds the layout, the robots and added objects; it has no "
                f"{', '.join(extra)}"
            )
        config = {
            **config,
            "objects": {name: added_object(name, spec, f"objects.{name}") for name, spec in objects.items()},
        }
        objects = {}
    for name, spec in objects.items():
        if "fixed" in (spec or {}) and not isinstance(spec["fixed"], bool):
            raise ValueError(f"objects.{name}: fixed must be true or false")
        if (spec or {}).get("kind") == "fixture":
            added_object(name, spec, f"objects.{name}")
        elif (spec or {}).get("kind") == "robodojo":
            raise ValueError(f"objects.{name}: kind robodojo is not supported (RoboDojo's objects are not shipped)")
        else:
            if "z" in (spec or {}):
                _z(spec, f"objects.{name}")
            if "pose" in (spec or {}):
                _pose(spec["pose"], f"objects.{name}")
    boards = [
        name for name, spec in objects.items() if name == "cutting_board" or (spec or {}).get("kind") == "cutting_board"
    ]
    if not boards:
        return config
    if len(boards) > 1 or "cutting_board" in config:
        raise ValueError("Give the cutting board once: under objects (cutting_board: ...) or as a top-level section")
    config = deepcopy(config)
    board = dict(config["objects"].pop(boards[0]))
    if board.pop("kind", "cutting_board") != "cutting_board":
        raise ValueError(f"objects.{boards[0]}: the cutting board's kind is cutting_board")
    config["cutting_board"] = board
    return config


def resolve_scenario(scenario: str | None) -> tuple[str | None, Path | None]:
    """``--scenario`` -> (scenario name, layout file or None).

    Takes a scenario name (``sandwich``), a task's scene file (``configs/tasks/<task>/scene.yaml``, whose ``name:`` is
    its scenario, :func:`scenario_file_name`) or a layout file saved by the layout editor, whose ``scenario:`` line names
    its scenario (returned like a scene file, use_layout tells them apart).
    """
    from cooke.kitchen.kitchen_scene import SCENARIOS

    if scenario is None or scenario in SCENARIOS:
        return scenario, None
    path = Path(scenario).expanduser()
    if path.suffix not in (".yaml", ".yml"):
        raise ValueError(f"--scenario takes one of {', '.join(SCENARIOS)} or a .yaml file, not {scenario!r}")
    if not path.is_file():
        raise FileNotFoundError(f"--scenario file not found: {path}")
    data = read_layout(path)
    named = data.get("scenario") or scenario_file_name(data)
    if named not in SCENARIOS:
        raise ValueError(
            f"{path}: not a scene file whose name: or scenario: line is one of {', '.join(SCENARIOS)} (found {named!r})"
        )
    return named, path


def active_layout(scenario: str) -> Path | None:
    return _ACTIVE.get(scenario)


def read_layout(path: Path) -> dict:
    layout = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(layout, dict):
        raise ValueError(f"{path}: a layout is a mapping with scenario/objects/cutting_board/stations")
    if "base_scene" in layout:
        if layout.pop("base_scene") != "scene.yaml" or Path(path).name == "scene.yaml":
            raise ValueError(f"{path}: a scene variant must use its sibling scene.yaml")
        base = yaml.safe_load(Path(path).with_name("scene.yaml").read_text())
        if not isinstance(base, dict) or "base_scene" in base:
            raise ValueError(f"{path}: scene.yaml must be a complete scene")
        return {**base, **layout}
    return layout


def _xy(value, where: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{where}: xy must be two numbers")
    xy = [float(v) for v in value]
    if not all(math.isfinite(v) for v in xy):
        raise ValueError(f"{where}: xy must be finite")
    return xy


def _number(spec: dict, key: str, where: str, positive=False) -> float:
    value = float(spec[key])
    if not math.isfinite(value) or (positive and value <= 0):
        raise ValueError(f"{where}: {key} must be {'positive' if positive else 'finite'}")
    return value


def _z(spec: dict, where: str) -> float:
    """An object's start height above the worktop (``z``, metres): finite, within :data:`Z_RANGE`."""
    z = _number(spec, "z", where)
    if not Z_RANGE[0] <= z <= Z_RANGE[1]:
        raise ValueError(f"{where}: z must be between {Z_RANGE[0]:g} and {Z_RANGE[1]:g} metres above the worktop")
    return z


def _pose(value, where: str) -> dict:
    """A start ``pose``: ``{pos: [x, y, z], quat: [w, x, y, z]}`` (world frame; the quaternion is normalised)."""
    if not isinstance(value, dict) or set(value) != {"pos", "quat"}:
        raise ValueError(f"{where}: pose is {{pos: [x, y, z], quat: [w, x, y, z]}}")
    pos, quat = value["pos"], value["quat"]
    if not isinstance(pos, (list, tuple)) or len(pos) != 3 or not isinstance(quat, (list, tuple)) or len(quat) != 4:
        raise ValueError(f"{where}: pose pos has 3 numbers and quat 4 (w, x, y, z)")
    pos, quat = [float(v) for v in pos], [float(v) for v in quat]
    norm = math.sqrt(sum(v * v for v in quat))
    if not all(math.isfinite(v) for v in pos + quat) or norm < 1e-6:
        raise ValueError(f"{where}: pose must be finite with a non-zero quaternion")
    if not POSE_HEIGHT_RANGE[0] <= pos[2] <= POSE_HEIGHT_RANGE[1]:
        raise ValueError(f"{where}: pose height must be within {POSE_HEIGHT_RANGE} metres")
    return {"pos": [round(v, 6) for v in pos], "quat": [round(v / norm, 6) for v in quat]}


def _size(value, where: str) -> list[float]:
    """A region's or the board's [x, y] size in metres: two positive numbers up to 3 m."""
    size = _xy(value, where)
    if not all(0.02 <= v <= 3.0 for v in size):
        raise ValueError(f"{where}: size must be two numbers between 0.02 and 3 metres")
    return size


def _flag(spec: dict, where: str) -> bool:
    if not isinstance(spec["removed"], bool):
        raise ValueError(f"{where}: removed must be true or false")
    return spec["removed"]


def added_object(name: str, spec: dict, where: str) -> dict:
    """Validate an added object (``kind: objaverse`` prop or ``kind: fixture``) and return it with its defaults. A
    fixture's asset must exist under the RoboCasa fixtures (robocasa_fixtures.fixture_model_path)."""
    spec = dict(spec or {})
    if not _NAME.match(name):
        raise ValueError(f"{where}: names are lower-case letters, digits and underscores")
    kind = spec.get("kind")
    if kind not in ADDED_KINDS or not isinstance(spec.get("asset"), str):
        raise ValueError(
            f"{where}: an added object needs kind: objaverse or fixture, and asset: <category>/<instance>"
        )
    keys = {"fixture": FIXTURE_KEYS}.get(kind, OBJAVERSE_KEYS)
    if set(spec) - keys:
        raise ValueError(f"{where}: unknown keys {sorted(set(spec) - keys)}")
    if "z" in spec:
        spec["z"] = _z(spec, where)
    if "pose" in spec:
        spec["pose"] = _pose(spec["pose"], where)
    if "label" in spec and not isinstance(spec["label"], str):
        raise ValueError(f"{where}: label is text")
    if kind == "objaverse":
        added = {**OBJAVERSE_DEFAULTS, **spec, "xy": _xy(spec.get("xy"), where)}
        for key in ("yaw", "scale", "mass"):
            added[key] = _number(added, key, where, positive=key != "yaw")
        if "surface_z" in added:
            added["surface_z"] = _number(added, "surface_z", where)
        if "rolling" in added:
            added["rolling"] = _number(added, "rolling", where, positive=True)
        if "fixed" in added and not isinstance(added["fixed"], bool):
            raise ValueError(f"{where}: fixed must be true or false")
        if "friction" in added:
            added["friction"] = _number(added, "friction", where, positive=True)
        return added
    from cooke.kitchen.robocasa_fixtures import FIXTURE_DEFAULTS, MOUNTS, fixture_model_path

    try:
        fixture_model_path(spec["asset"])
    except (ValueError, FileNotFoundError) as exc:
        raise ValueError(f"{where}: {exc}") from None
    added = {**FIXTURE_DEFAULTS, **spec, "xy": _xy(spec.get("xy"), where)}
    for key in ("yaw", "scale"):
        added[key] = _number(added, key, where, positive=key == "scale")
    if "mount" in added and added["mount"] not in MOUNTS:
        raise ValueError(f"{where}: mount is {' or '.join(MOUNTS)}")
    return added


def apply_layout(config: dict, layout: dict) -> dict:
    """Return ``config`` with ``layout``'s placements merged in; the inputs are left unchanged. Either may give the
    cutting board under ``objects`` or as a top-level section (``normalize_scenario``)."""
    merged = normalize_scenario(deepcopy(config))
    layout_objects = dict(layout.get("objects") or {})
    if "cutting_board" in layout_objects:
        if "cutting_board" in layout:
            raise ValueError("layout: give the cutting board once, under objects or as a top-level section")
        layout = {**layout, "objects": layout_objects, "cutting_board": layout_objects.pop("cutting_board") or {}}
    scenario = layout.get("scenario")
    if scenario is not None and scenario != config.get("name"):
        raise ValueError(f"Layout is for scenario {scenario!r}, not {config.get('name')!r}")
    unknown = set(layout) - {
        "scenario",
        "objects",
        "cutting_board",
        "stations",
        "skip_tasks",
        "kitchen",
        "robots",
        "cameras",
    }
    if unknown:
        raise ValueError(f"Unknown layout sections: {', '.join(sorted(unknown))}")
    kitchen = layout.get("kitchen") or {}
    if set(kitchen) - LAYOUT_KITCHEN_KEYS:
        raise ValueError(
            f"layout kitchen: only {', '.join(sorted(LAYOUT_KITCHEN_KEYS))} can change (the robot, arm and base, is "
            "the scenario's)"
        )
    base_depth = scenario_island_depth(merged)
    if "island_depth" in kitchen:
        from cooke.kitchen.hri_kitchen import ISLAND_DEPTH_RANGE

        depth = _number(kitchen, "island_depth", "layout kitchen", positive=True)
        if not ISLAND_DEPTH_RANGE[0] <= depth <= ISLAND_DEPTH_RANGE[1]:
            raise ValueError(f"layout kitchen: island_depth must be within {ISLAND_DEPTH_RANGE} metres")
        authored = scenario_island_depth(merged)
        merged["kitchen"] = {**(merged.get("kitchen") or {}), "island_depth": depth}
        for name in counter_stations(merged):
            counter = merged["stations"][name]
            counter["size"] = [float(counter["size"][0]) + depth - authored, float(counter["size"][1])]
    if "fixtures" in (merged.get("kitchen") or {}) or "fixtures" in kitchen:
        shift = (scenario_island_depth(merged) - base_depth) / 2
        fixtures = {
            name: {**spec, "xy": [spec["xy"][0] + shift, spec["xy"][1]]} if "xy" in spec else spec
            for name, spec in kitchen_fixtures((merged.get("kitchen") or {}).get("fixtures"), "kitchen").items()
        }
        fixtures.update(kitchen_fixtures(kitchen.get("fixtures"), "layout kitchen"))
        merged["kitchen"] = {**(merged.get("kitchen") or {}), "fixtures": fixtures}
    if "layout_patch" in kitchen:
        patch = dict(kitchen_layout_patch((merged.get("kitchen") or {}).get("layout_patch"), "kitchen"))
        patch.update(kitchen_layout_patch(kitchen["layout_patch"], "layout kitchen"))
        merged["kitchen"] = {**(merged.get("kitchen") or {}), "layout_patch": patch}
    if "counter_tops" in kitchen:
        tops = kitchen_counter_tops((merged.get("kitchen") or {}).get("counter_tops"), "kitchen")
        tops.update(kitchen_counter_tops(kitchen["counter_tops"], "layout kitchen"))
        merged["kitchen"] = {**(merged.get("kitchen") or {}), "counter_tops": tops}
    if "rig" in kitchen:
        merged["kitchen"] = {**(merged.get("kitchen") or {}), "rig": kitchen_rig(kitchen["rig"], "layout kitchen")}
    if "rig_mount" in kitchen:
        mount = kitchen_rig_mount(kitchen["rig_mount"], "layout kitchen")
        merged["kitchen"] = {**(merged.get("kitchen") or {}), "rig_mount": mount}
    if kitchen:
        _check_kitchen(merged, "layout kitchen")
    if "cameras" in layout:
        from cooke.kitchen.scene_cameras import validate as validate_cameras

        merged["cameras"] = validate_cameras(layout["cameras"], "layout cameras")
    robots = layout.get("robots") or {}
    if robots:
        merged["start_pose"] = robot_start_pose(robots, "layout robots")
    if "skip_tasks" in layout:
        skip = layout["skip_tasks"] or []
        if not isinstance(skip, list) or not all(isinstance(task, str) for task in skip):
            raise ValueError("layout skip_tasks: a list of task names, e.g. [SetPlate]")
        merged["skip_tasks"] = list(dict.fromkeys(skip))
    objects = merged["objects"]
    for name, spec in (layout.get("objects") or {}).items():
        where = f"layout objects.{name}"
        spec = dict(spec or {})
        if name in objects and objects[name].get("kind") in ADDED_KINDS:
            objects[name] = added_object(name, {**objects[name], **spec}, where)
            continue
        if name in objects:
            if spec.get("kind", objects[name]["kind"]) != objects[name]["kind"]:
                raise ValueError(f"{where}: a scenario prop keeps its kind")
            if objects[name].get("parked") and set(spec) - {"asset", "scale", "kind"}:
                raise ValueError(f"{where}: a parked cut variant follows the prop it replaces (only its model changes)")
            allowed = {"xy", "yaw", "kind", "removed", "pose"}
            if objects[name]["kind"] in MODEL_KINDS:
                allowed |= {"asset", "scale"}
            if set(spec) - allowed:
                raise ValueError(f"{where}: only {', '.join(sorted(allowed - {'kind'}))} can change")
            if "asset" in spec:
                if not isinstance(spec["asset"], str) or "/" not in spec["asset"]:
                    raise ValueError(f"{where}: asset is <category>/<instance>, e.g. knife/knife_6")
                objects[name]["asset"] = spec["asset"]
            if "scale" in spec:
                objects[name]["scale"] = _number(spec, "scale", where, positive=True)
            if "xy" in spec:
                objects[name]["xy"] = _xy(spec["xy"], where)
            if "yaw" in spec:
                objects[name]["yaw"] = _number(spec, "yaw", where)
            if "removed" in spec:
                objects[name]["removed"] = _flag(spec, where)
            if "pose" in spec:
                if objects[name]["kind"] == "knife" and not objects[name].get("asset") and not spec.get("asset"):
                    raise ValueError(f"{where}: the knife in its block takes xy and yaw only (no pose)")
                objects[name]["pose"] = _pose(spec["pose"], where)
            continue
        objects[name] = added_object(name, spec, where)
    board = layout.get("cutting_board") or {}
    if set(board) - {"xy", "yaw", "removed", "size", "asset", "scale"}:
        raise ValueError("layout cutting_board: only xy, yaw, size, asset, scale and removed can change")
    if "asset" in board:
        if not isinstance(board["asset"], str) or "/" not in board["asset"]:
            raise ValueError(
                "layout cutting_board: asset is <category>/<instance>, e.g. chopping_board/chopping_board_0"
            )
        merged["cutting_board"]["asset"] = board["asset"]
    if "scale" in board:
        merged["cutting_board"]["scale"] = _number(board, "scale", "layout cutting_board", positive=True)
    if "size" in board:
        merged["cutting_board"]["size"] = _size(board["size"], "layout cutting_board")
    if "xy" in board:
        merged["cutting_board"]["xy"] = _xy(board["xy"], "layout cutting_board")
    if "yaw" in board:
        merged["cutting_board"]["yaw"] = _number(board, "yaw", "layout cutting_board")
    if "removed" in board:
        merged["cutting_board"]["removed"] = _flag(board, "layout cutting_board")
    removed_stations = []
    for name, spec in (layout.get("stations") or {}).items():
        target = name
        if name not in merged.get("stations", {}):
            counters = counter_stations(merged)
            if name != "counter" or not counters:
                raise ValueError(f"layout stations.{name}: no such region in {config.get('name')}")
            target = counters[0]
        spec, where = spec or {}, f"layout stations.{name}"
        if set(spec) - {"xy", "yaw", "size", "removed", "label"}:
            raise ValueError(f"{where}: only xy, yaw, size, label and removed can change")
        if "label" in spec:
            if not isinstance(spec["label"], str):
                raise ValueError(f"{where}: label is text")
            merged["stations"][target]["label"] = spec["label"]
        if "removed" in spec and _flag(spec, where):
            removed_stations.append(target)
            continue
        if "size" in spec:
            merged["stations"][target]["size"] = _size(spec["size"], where)
        if "xy" in spec:
            merged["stations"][target]["xy"] = _xy(spec["xy"], where)
        if "yaw" in spec:
            merged["stations"][target]["yaw"] = _number(spec, "yaw", where)
    for index, name in enumerate(removed_stations):
        refusal = station_removal_refusal(merged, name, gone=removed_stations[:index])
        if refusal:
            raise ValueError(f"layout stations.{name}: cannot be removed: {refusal}")
    for name in removed_stations:
        merged["stations"].pop(name, None)
    if removed_stations:
        _check_stations(merged)
    for spec in objects.values():
        variant = spec.get("cut_variant")
        if variant in objects:
            objects[variant]["xy"] = list(spec["xy"])
    return merged


def merge_active(scenario: str, config: dict) -> dict:
    path = _ACTIVE.get(scenario)
    return config if path is None else apply_layout(config, read_layout(path))


def _number_text(value: float) -> str:
    text = f"{float(value):.4f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def format_layout(
    scenario: str,
    objects: dict,
    cutting_board: dict | None,
    stations: dict,
    note: str = "",
    skip_tasks=(),
    kitchen: dict | None = None,
    robots: dict | None = None,
    cameras: dict | None = None,
) -> str:
    """Layout YAML with one flow mapping per entry (``name: {xy: [x, y], yaw: r}``), easy to read and diff."""

    def mapping(spec):
        parts = []
        for key, value in spec.items():
            if isinstance(value, dict):
                parts.append(f"{key}: {mapping(value)}")
            elif isinstance(value, (list, tuple)):
                parts.append(f"{key}: [{', '.join(_number_text(v) for v in value)}]")
            elif isinstance(value, str):
                parts.append(f"{key}: {yaml.safe_dump([value], default_flow_style=True, width=10**6).strip()[1:-1]}")
            elif isinstance(value, bool):
                parts.append(f"{key}: {'true' if value else 'false'}")
            else:
                parts.append(f"{key}: {_number_text(value)}")
        return "{" + ", ".join(parts) + "}"

    lines = [
        f"# Scenario layout for --scenario {scenario}, written by the Viser layout editor on {date.today()}.",
        "# Load with: ./run_demo.sh ... --scenario <this file>  (it names its scenario below)",
        "# xy: metres in the GR1/world frame; yaw: radians about +z (see scenarios/scene_layout.py).",
    ]
    if note:
        lines += [f"# {line}" for line in note.splitlines()]
    lines.append(f"scenario: {scenario}")
    if skip_tasks:
        lines.append(f"skip_tasks: [{', '.join(skip_tasks)}]  # setup tasks done from the start (no one performs them)")
    if kitchen:
        lines.append(f"kitchen: {mapping(kitchen)}  # rebuilt at launch; all xy are GR1-frame at this depth")
    if robots:
        lines.append("robots:  # start joint angles (rad / m), captured in the layout editor")
        lines += [f"  {robot}: {mapping(joints)}" for robot, joints in robots.items() if joints]
    if cameras:
        lines.append(
            "cameras:  # Viser views and recorded cameras (scenarios/scene_cameras.py); pos/target: kitchen frame"
        )
        lines += [f"  {name}: {mapping(spec)}" for name, spec in cameras.items()]
    lines.append("objects:")
    lines += [f"  {name}: {mapping(spec)}" for name, spec in objects.items()]
    if cutting_board:
        lines.append(f"cutting_board: {mapping(cutting_board)}")
    if stations:
        lines.append("stations:")
        lines += [f"  {name}: {mapping(spec)}" for name, spec in stations.items()]
    return "\n".join(lines) + "\n"


EDITOR_SCENARIO_HEADER = "# Complete scenario file written by the Viser layout editor"


def _plain(value):
    """numpy scalars / tuples -> plain YAML-safe Python values."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def format_scenario(config: dict, source: Path | None = None, note: str = "") -> str:
    """A complete scenario file (scenario_file_name) for ``config``: the whole configuration, the board back under
    ``objects``, one flow mapping per object / station; loads with ``--scenario <file>`` in place of the shipped YAML.
    Comments of the file it was edited from are not carried over."""
    config = _plain(config)

    def flow(value) -> str:
        return yaml.safe_dump(value, default_flow_style=True, sort_keys=False, allow_unicode=True, width=10**6).strip()

    lines = [
        f"{EDITOR_SCENARIO_HEADER} on {date.today()}" + (f", from {source.name}." if source else "."),
        f"# --scenario {config['name']} as a complete file: load with ./run_demo.sh ... --scenario <this file> (read in",
        "# place of the task scene file). xy: metres in the GR1/world frame; yaw: radians about +z.",
    ]
    lines += [f"# {line}" for line in note.splitlines()]
    for key, value in config.items():
        if key == "cutting_board":
            continue
        if key in ("objects", "stations", "start_pose", "cameras"):
            entries = dict(value)
            if key == "objects" and "cutting_board" in config:
                entries["cutting_board"] = config["cutting_board"]
            lines.append(f"{'robots' if key == 'start_pose' else key}:")
            lines += [f"  {name}: {flow(spec)}" for name, spec in entries.items()]
        elif isinstance(value, (dict, list)):
            lines.append(f"{key}: {flow(value)}")
        else:
            lines.append(yaml.safe_dump({key: value}, sort_keys=False, allow_unicode=True, width=120).rstrip())
    return "\n".join(lines) + "\n"
