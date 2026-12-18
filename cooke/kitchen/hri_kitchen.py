"""Compile benchmark HRI layouts and attach their fixtures in GR1's local frame."""

from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from cooke.kitchen.kitchen_dependencies import ROOT, kitchen_python, robocasa_root

DEFAULT_ROBOCASA_ROOT = robocasa_root()
DEFAULT_COUNTER_APPROACH = 0.25
ISLAND_DEPTH_RANGE = (0.85, 1.5)


def _numbers(values):
    return " ".join(str(float(value)) for value in values)


def compact_island_layout(layout: Path, depth: float) -> tuple[dict, dict]:
    """Island resizing was written for a kitchen that is no longer shipped; no shipped kitchen supports it."""
    raise ValueError(f"--kitchen-island-depth: {Path(layout).name} has no resizable island")


FIXTURE_ALIASES = {"stove": "stovetop", "stovetop": "stovetop", "cooktop": "stovetop", "sink": "sink"}
MIN_COUNTER_SEGMENT = 0.15
CABINET_GAP = 0.03
MIN_CABINET_WIDTH = 0.2
_OPENING_GAP = 0.02


def layout_config(layout: Path, island_depth: float | None = None) -> tuple[dict, dict]:
    """The kitchen file's compiler geometry (its top-level keys) and HRI metadata (its ``hri`` mapping) the compiler
    builds from (resized to ``island_depth`` if given)."""
    import yaml

    layout = Path(layout)
    if island_depth is not None:
        return compact_island_layout(layout, island_depth)
    config = yaml.safe_load(layout.read_text())
    return config, config.pop("hri")


def kitchen_metadata(layout: Path) -> dict:
    """The HRI metadata of a kitchen file (its ``hri`` mapping: id, name, robot and human poses, zones, counter tops)."""
    return layout_config(layout)[1]


def default_robot_pose(metadata: dict) -> tuple[float, float, float, float]:
    """GR1's default kitchen floor pose: the benchmark's human anchor advanced toward the counter."""
    x, y, z, yaw = metadata["human_pose"]
    yaw += math.pi / 2
    return (x + DEFAULT_COUNTER_APPROACH * math.cos(yaw), y + DEFAULT_COUNTER_APPROACH * math.sin(yaw), z, yaw)


def island_fixtures(config: dict) -> dict[str, tuple[dict, dict]]:
    """name -> (fixture config, counter config) for each island counter with a cut-out fixture."""
    worktops = (config.get("island") or {}).get("worktops") or []
    by_name = {f["name"]: f for f in worktops}
    return {
        f["interior_obj"]: (by_name[f["interior_obj"]], f)
        for f in worktops
        if f["type"] == "counter" and f.get("interior_obj") in by_name
    }


def fixture_name(key: str, config: dict) -> str:
    """A file key (the layout's fixture name, or an alias such as ``stove``) -> the island fixture's name."""
    fixtures = island_fixtures(config)
    if key in fixtures:
        return key
    kind = FIXTURE_ALIASES.get(key)
    matches = [name for name, (fixture, _) in fixtures.items() if fixture["type"] == kind]
    if len(matches) != 1:
        known = ", ".join(sorted(fixtures)) or "none"
        raise ValueError(f"kitchen fixtures: no single island fixture called {key!r} (this layout's: {known})")
    return matches[0]


def _opening_limits(counter: dict, fixture: dict) -> tuple[float, float, float, float, float]:
    """RoboCasa's cut-out placement terms: (top depth, front pad, x-percent limit, y-percent limit, width)."""
    width, depth = float(counter["size"][0]), float(counter["size"][1])
    pad = float(counter.get("overhang", 0.0)) + 0.015
    top = depth - pad
    fw, fd = float(fixture["size"][0]), float(fixture["size"][1])
    if quarter_turned(fixture):
        fw, fd = fd, fw
    return top, pad, (width - _OPENING_GAP - fw / 2) / width, (top - _OPENING_GAP - fd / 2) / top, width


def quarter_turned(fixture: dict) -> bool:
    """Whether a cut-out fixture's ``z_rot`` is an odd multiple of 90 degrees (its footprint's width and depth swap)."""
    return round(float(fixture.get("z_rot", 0.0)) / (math.pi / 2)) % 2 == 1


def _interior_xy(counter: dict, fixture: dict) -> np.ndarray:
    """Where Counter._place_interior_obj puts the fixture (kitchen frame, x/y)."""
    top, pad, max_x, max_y, width = _opening_limits(counter, fixture)
    x_percent = np.clip(float(counter.get("obj_x_percent", 0.5)), 1 - max_x, max_x)
    y_percent = np.clip(float(counter.get("obj_y_percent", 0.5)), 1 - max_y, max_y)
    return np.array(
        [counter["pos"][0] + (x_percent - 0.5) * width, counter["pos"][1] + pad / 2 + (y_percent - 0.5) * top]
    )


def _to_world(pose, xy) -> np.ndarray:
    c, s = math.cos(pose[3]), math.sin(pose[3])
    d = np.asarray(xy, float) - np.asarray(pose[:2], float)
    return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])


def _to_kitchen(pose, xy) -> np.ndarray:
    c, s = math.cos(pose[3]), math.sin(pose[3])
    x, y = (float(v) for v in xy)
    return np.array([pose[0] + c * x - s * y, pose[1] + s * x + c * y])


def plan_fixture_moves(config: dict, metadata: dict, moves: dict | None, robot_pose=None) -> dict:
    """Return a copy of the layout YAML with island cut-out fixtures moved; raise ValueError for bad placements.

    ``moves`` maps a fixture (name or alias, see FIXTURE_ALIASES) to ``{xy: [x, y], yaw: r}`` in the GR1/world frame
    (``xy``: the fixture's centre, ``yaw``: its heading, in 90 degree steps). The fixture's counter
    keeps its width and moves along the island with it, the fixture moving across the island inside that counter;
    the cabinet under it follows, and the plain counters and cabinets are laid out again in the gaps. The fixture's
    counter must stay on the island, clear of the other fixtures' counters and of the robots' shared work area
    (the layout's ``shared`` zone), and the fixture must keep RoboCasa's rim inside its counter.
    """
    if not moves:
        return config
    pose = robot_pose or default_robot_pose(metadata)
    config = deepcopy(config)
    island = config.get("island") or {}
    worktops = island.get("worktops") or []
    fixtures = island_fixtures(config)
    counters = [f for f in worktops if f["type"] == "counter"]
    if not fixtures or not counters:
        raise ValueError("kitchen fixtures: this layout's island has no counter with a sink or stovetop")
    for key in ("pos", "size"):
        for axis in (1, 2):
            if len({round(float(c[key][axis]), 6) for c in counters}) != 1:
                raise ValueError("kitchen fixtures: the island counters are not one straight run; cannot move fixtures")
    if any(c.get("z_rot") for c in counters) or "group_z_rot" in island:
        raise ValueError("kitchen fixtures: a turned island cannot move its fixtures")
    spans = sorted((c["pos"][0] - c["size"][0] / 2, c["pos"][0] + c["size"][0] / 2) for c in counters)
    if any(abs(a[1] - b[0]) > 1e-6 for a, b in zip(spans, spans[1:])):
        raise ValueError("kitchen fixtures: the island counters leave gaps; cannot move fixtures")
    start, end = spans[0][0], spans[-1][1]

    def along(x):
        return _to_world(pose, [x, 0.0])

    hosts = {}
    for name, (fixture, counter) in fixtures.items():
        centre = [float(v) for v in _interior_xy(counter, fixture)]
        hosts[name] = dict(fixture=fixture, counter=counter, x=centre[0], y=centre[1], width=float(counter["size"][0]))
        hosts[name]["offset"] = centre[0] - counter["pos"][0]
        hosts[name]["turn"] = float(fixture.get("z_rot", 0.0))
    changed = False
    for key, spec in moves.items():
        name = fixture_name(key, config)
        host = hosts[name]
        spec = spec or {}
        if set(spec) - {"xy", "yaw"}:
            raise ValueError(f"kitchen fixtures.{key}: only xy and yaw can be set")
        if "xy" in spec:
            xy = np.asarray(spec["xy"], float)
            if xy.shape != (2,) or not np.isfinite(xy).all():
                raise ValueError(f"kitchen fixtures.{key}: xy must be two finite numbers")
            kitchen_xy = _to_kitchen(pose, xy)
            changed |= bool(np.abs(kitchen_xy - [host["x"], host["y"]]).max() > 1e-6)
            host["x"], host["y"] = (float(v) for v in kitchen_xy)
        if "yaw" in spec:
            yaw = float(spec["yaw"])
            built = float(host["fixture"].get("z_rot", 0.0))
            turn = math.remainder(yaw + pose[3] - built, 2 * math.pi)
            steps = round(turn / (math.pi / 2)) if math.isfinite(turn) else 0
            if not math.isfinite(yaw) or abs(turn - steps * math.pi / 2) > 1e-3:
                authored = math.remainder(built - pose[3], 2 * math.pi)
                options = ", ".join(f"{math.remainder(authored + k * math.pi / 2, 2 * math.pi):.4f}" for k in range(4))
                raise ValueError(
                    f"kitchen fixtures.{key}: the {name} turns in 90 degree steps: yaw {options}, not {yaw:g}"
                )
            host["turn"] = built + steps * math.pi / 2
            if abs(host["turn"]) > 1e-9:
                host["fixture"]["z_rot"] = host["turn"]
            else:
                host["fixture"].pop("z_rot", None)
            changed |= steps % 4 != 0
    if not changed:
        return config
    for name, host in hosts.items():
        top, pad, _, max_y, _ = _opening_limits(host["counter"], host["fixture"])
        low, high = [host["counter"]["pos"][1] + pad / 2 + (p - 0.5) * top for p in (1 - max_y, max_y)]
        if not low - 1e-6 <= host["y"] <= high + 1e-6:
            ends = [_to_world(pose, [host["x"], v]) for v in (low, high)]
            raise ValueError(
                f"kitchen fixtures: the {name} would stick out of the island's worktop across the island; its centre "
                f"may range from ({ends[0][0]:.3f}, {ends[0][1]:.3f}) to ({ends[1][0]:.3f}, {ends[1][1]:.3f})"
            )
        host["y_percent"] = (host["y"] - host["counter"]["pos"][1] - pad / 2) / top + 0.5
        host["low"] = host["x"] - host["offset"] - host["width"] / 2
        host["high"] = host["low"] + host["width"]
    for name, host in hosts.items():
        if host["low"] < start - 1e-6 or host["high"] > end + 1e-6:
            first = along(start + host["width"] / 2 + host["offset"])
            last = along(end - host["width"] / 2 + host["offset"])
            raise ValueError(
                f"kitchen fixtures: the {name}'s {host['width']:g} m counter would reach past the island's end; along "
                f"the island its centre may range from ({first[0]:.3f}, {first[1]:.3f}) to ({last[0]:.3f}, "
                f"{last[1]:.3f})"
            )
    ordered = sorted(hosts, key=lambda n: hosts[n]["low"])
    for a, b in zip(ordered, ordered[1:]):
        if hosts[a]["high"] > hosts[b]["low"] + 1e-6:
            raise ValueError(
                f"kitchen fixtures: the {a} and the {b} would overlap; their counters ({hosts[a]['width']:g} m and "
                f"{hosts[b]['width']:g} m wide) need their centres {(hosts[a]['width'] + hosts[b]['width']) / 2:.2f} "
                "m apart along the island"
            )
    for zone in metadata.get("zones", []):
        if zone.get("role") != "shared":
            continue
        low, high = zone["center"][0] - zone["size"][0] / 2, zone["center"][0] + zone["size"][0] / 2
        for name, host in hosts.items():
            if host["high"] > low + 1e-6 and host["low"] < high - 1e-6:
                ends = [
                    along(low - host["width"] / 2 + host["offset"]),
                    along(high + host["width"] / 2 + host["offset"]),
                ]
                raise ValueError(
                    f"kitchen fixtures: the {name}'s counter would cut into the robots' shared work area "
                    f"({zone.get('name', 'shared zone')}, in front of both robot stations); keep its centre at or "
                    f"beyond ({ends[0][0]:.3f}, {ends[0][1]:.3f}) or ({ends[1][0]:.3f}, {ends[1][1]:.3f})"
                )
    segments, cursor = [], start
    for index, name in enumerate(ordered):
        host = hosts[name]
        if host["low"] - cursor < MIN_COUNTER_SEGMENT:
            host["low"] = cursor
        else:
            segments.append((cursor, host["low"]))
        cursor = host["high"]
        if index == len(ordered) - 1:
            if end - cursor < MIN_COUNTER_SEGMENT:
                host["high"] = end
            else:
                segments.append((cursor, end))
    plain = [c for c in counters if not c.get("interior_obj")]
    if not plain and segments:
        raise ValueError("kitchen fixtures: the island has no plain counter to fill the gaps with")
    anchor = next((z["center"][0] for z in metadata.get("zones", []) if z.get("role") == "shared"), None)
    anchor = metadata["robot_base_pose"][0] if anchor is None else anchor
    template = next((c for c in plain if abs(c["pos"][0] - anchor) <= c["size"][0] / 2), plain[0] if plain else None)
    names = [c["name"] for c in sorted(plain, key=lambda c: c["pos"][0]) if c is not template]
    primary = next((s for s in segments if s[0] - 1e-6 <= anchor <= s[1] + 1e-6), segments[0] if segments else None)
    storage = island.get("storage") or []
    host_cabinets = {}
    for name, (fixture, counter) in fixtures.items():
        for cabinet in storage:
            if abs(cabinet["pos"][0] - counter["pos"][0]) < 0.01 and cabinet["size"][0] < counter["size"][0]:
                host_cabinets[name] = (cabinet, counter["size"][0] - cabinet["size"][0])
    moving = {id(c) for c, _ in host_cabinets.values()}
    plain_cabinets = sorted((c for c in storage if id(c) not in moving), key=lambda c: c["pos"][0])
    cabinet_names = [c["name"] for c in plain_cabinets]
    new_worktops, new_storage, extra = [], [], 1
    for low, high in segments:
        counter = deepcopy(template)
        if (low, high) == primary:
            counter["name"] = template["name"]
        elif names:
            counter["name"] = names.pop(0)
        else:
            extra += 1
            counter["name"] = f"{template['name']}_{extra}"
        counter["pos"][0], counter["size"][0] = (low + high) / 2, high - low
        usable = high - low - CABINET_GAP
        count = max(1, round(usable / 0.99))
        width = usable / count - CABINET_GAP
        if width < MIN_CABINET_WIDTH or not plain_cabinets:
            counter["hollow"] = [False, False]
        else:
            for k in range(count):
                cabinet = deepcopy(plain_cabinets[0])
                cabinet["name"] = cabinet_names.pop(0) if cabinet_names else f"island_cabinet_{len(new_storage) + 1}"
                cabinet["pos"][0] = low + CABINET_GAP + width / 2 + k * (width + CABINET_GAP)
                cabinet["size"][0] = width
                new_storage.append(cabinet)
        new_worktops.append(counter)
    for name in ordered:
        host = hosts[name]
        counter, fixture = host["counter"], host["fixture"]
        width = host["high"] - host["low"]
        counter["pos"][0], counter["size"][0] = (host["low"] + host["high"]) / 2, width
        counter["obj_x_percent"] = (host["x"] - counter["pos"][0]) / width + 0.5
        counter["obj_y_percent"] = host["y_percent"]
        if abs(host["turn"]) > 1e-9:
            fixture["z_rot"] = host["turn"]
        else:
            fixture.pop("z_rot", None)
        new_worktops += [fixture, counter]
        if name in host_cabinets:
            cabinet, margin = host_cabinets[name]
            cabinet["pos"][0], cabinet["size"][0] = counter["pos"][0], width - margin
            new_storage.append(cabinet)
    others = [f for f in worktops if f["type"] != "counter" and f["name"] not in fixtures]
    island["worktops"] = others + new_worktops
    island["storage"] = sorted(new_storage, key=lambda c: c["pos"][0])
    return config


def _merge(base: dict, patch: dict) -> dict:
    out = dict(base)
    for key, value in patch.items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def apply_layout_patch(config: dict, patch: dict | None) -> dict:
    """Return a copy of the layout YAML with ``patch`` (a scenario's ``kitchen.layout_patch``) merged in.

    Each key names one fixture (``refrigerator``) or one group section (``island_storage``: every entry of
    ``island: storage:``); its mapping is merged into those entries' RoboCasa configs (nested mappings merge, other
    values replace), e.g. ``island_storage: {panel_config: {handle_vpos: top}}`` or ``refrigerator: {pos: [...]}``.
    """
    config = deepcopy(config)
    if not patch:
        return config
    sections = {
        f"{group}_{section}": entries
        for group, body in config.items()
        if isinstance(body, dict)
        for section, entries in body.items()
        if isinstance(entries, list)
    }
    named = {entry["name"]: entry for entries in sections.values() for entry in entries if "name" in entry}
    for key, spec in patch.items():
        if not isinstance(spec, dict) or "name" in spec:
            raise ValueError(f"kitchen layout_patch.{key}: a mapping of fixture settings (the name cannot change)")
        if key in named:
            targets = [named[key]]
        elif key in sections:
            targets = sections[key]
        else:
            known = ", ".join(sorted(named) + sorted(sections))
            raise ValueError(f"kitchen layout_patch.{key}: no such fixture or group section (this layout's: {known})")
        for entry in targets:
            entry.update(_merge(entry, spec))
    return config


SIZED_POSES = ("robot_rig_pose", "robot_base_pose")
RIG_ON_TOP = 0.01


def layout_counter(config: dict, counter: str) -> tuple[str, dict, dict] | None:
    """(group name, group section, entry) of the layout YAML counter that compiles as ``counter``: RoboCasa names a
    fixture ``<name>_<group>`` (the table kitchen's ``preparation_counter`` in ``island`` is ``preparation_counter_island``)."""
    for group, body in config.items():
        if not isinstance(body, dict):
            continue
        for entries in body.values():
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if isinstance(entry, dict) and entry.get("type") == "counter":
                    if f"{entry.get('name')}_{group}" == counter:
                        return group, body, entry
    return None


def layout_counters(config: dict) -> list[str]:
    """The compiled names of the layout YAML's counters."""
    return [
        f"{entry.get('name')}_{group}"
        for group, body in config.items()
        if isinstance(body, dict)
        for entries in body.values()
        if isinstance(entries, list)
        for entry in entries
        if isinstance(entry, dict) and entry.get("type") == "counter"
    ]


def _three_numbers(value) -> bool:
    return isinstance(value, (list, tuple)) and len(value) == 3 and all(isinstance(v, (int, float)) for v in value)


def counter_size_refusal(config: dict, counter: str) -> str | None:
    """Why ``counter`` (compiled name) cannot be resized, or None: only an unturned free-standing table can."""
    found = layout_counter(config, counter)
    if found is None:
        known = ", ".join(layout_counters(config)) or "none"
        return f"this kitchen has no counter {counter!r} (its counters: {known})"
    _, group, entry = found
    if list(entry.get("hollow") or []) != [True, True]:
        return (
            f"{counter} is part of a kitchen run (built with a base); only a free-standing table (a counter built "
            "hollow, as the table kitchen's) can be resized"
        )
    if any(key in group for key in ("group_origin", "group_pos", "group_z_rot")) or entry.get("z_rot"):
        return f"{counter} is turned or moved with its group; only an unturned free-standing table can be resized"
    if entry.get("interior_obj") or not (_three_numbers(entry.get("pos")) and _three_numbers(entry.get("size"))):
        return f"{counter} holds a fixture or has no plain pos / size in the layout"
    return None


def counter_box(entry: dict) -> tuple[np.ndarray, np.ndarray]:
    """(centre, size) of a layout counter entry (kitchen frame; size z is its full height, centre z half of it)."""
    return np.asarray(entry["pos"], float), np.asarray(entry["size"], float)


def size_anchors(entry: dict, metadata: dict) -> list[float | None]:
    """Per layout axis (x, y): the coordinate of the edge that stays when the table is resized (the edge facing the
    robot), or None where the table stays centred (the robot stands on its middle line, or the layout has no robot)."""
    centre, size = counter_box(entry)
    pose = metadata.get("robot_rig_pose") or metadata.get("robot_base_pose")
    anchors = [None, None]
    for axis in (0, 1):
        offset = float(pose[axis]) - centre[axis] if pose is not None else 0.0
        if abs(offset) > size[axis] / 4:
            anchors[axis] = float(centre[axis] + math.copysign(size[axis] / 2, offset))
    return anchors


def resized_counter(entry: dict, metadata: dict, size=None, top=None) -> tuple[list[float], list[float]]:
    """(pos, size) of a layout counter entry rebuilt at ``size`` [x, y] and ``top`` (None: as it is): the edges facing
    the robot stay (:func:`size_anchors`), the bottom stays on the floor."""
    centre, dims = counter_box(entry)
    new_centre, new_dims = centre.copy(), dims.copy()
    if size is not None:
        for axis, anchor in enumerate(size_anchors(entry, metadata)):
            new_dims[axis] = float(size[axis])
            if anchor is not None:
                new_centre[axis] = anchor - math.copysign(new_dims[axis] / 2, anchor - centre[axis])
    if top is not None:
        bottom = centre[2] - dims[2] / 2
        thickness = float(entry.get("top_thickness", 0.0) or 0.0)
        if float(top) <= bottom + thickness:
            raise ValueError(f"a top at {float(top):g} m would be below the table's own thickness")
        new_dims[2] = float(top) - bottom
        new_centre[2] = bottom + new_dims[2] / 2
    return [float(v) for v in new_centre], [float(v) for v in new_dims]


def apply_counter_sizes(config: dict, metadata: dict, sizes: dict | None) -> tuple[dict, dict]:
    """Copies of the layout YAML and HRI metadata with each named table at its size: ``{<compiled counter>: {size:
    [x, y], top: h}}`` (a scenario's ``kitchen.counter_tops`` size keys, scene_layout.kitchen_counter_tops). The robot
    poses standing on a resized top rise or sink with it (see the comment above)."""
    config, metadata = deepcopy(config), deepcopy(metadata)
    for counter, spec in (sizes or {}).items():
        refusal = counter_size_refusal(config, counter)
        if refusal:
            raise ValueError(f"kitchen counter_tops.{counter}: {refusal}")
        entry = layout_counter(config, counter)[2]
        centre, dims = counter_box(entry)
        try:
            pos, size = resized_counter(entry, metadata, spec.get("size"), spec.get("top"))
        except ValueError as exc:
            raise ValueError(f"kitchen counter_tops.{counter}: {exc}") from None
        rise = (pos[2] + size[2] / 2) - (centre[2] + dims[2] / 2)
        for key in SIZED_POSES if abs(rise) > 1e-9 else ():
            pose = metadata.get(key)
            if pose is None or abs(float(pose[2]) - (centre[2] + dims[2] / 2)) > RIG_ON_TOP:
                continue
            if np.all(np.abs(np.asarray(pose[:2], float) - centre[:2]) <= dims[:2] / 2 + 1e-6):
                metadata[key] = [float(pose[0]), float(pose[1]), float(pose[2]) + rise, *pose[3:]]
        entry["pos"], entry["size"] = pos, size
    return config, metadata


def resized_layout(layout: Path, sizes: dict | None, island_depth: float | None = None) -> tuple[dict, dict]:
    """:func:`layout_config` with the scenario's table sizes applied (what the kitchen compile builds)."""
    config, metadata = layout_config(layout, island_depth)
    return apply_counter_sizes(config, metadata, sizes)


COUNTER_TOP_KEYS = {"texture", "texrepeat", "texuniform"}


def apply_counter_tops(scene: ET.Element, metadata: dict) -> list[str]:
    """Texture counter tops as the kitchen file's hri ``counter_tops`` says, replacing the style's finish: ``{<compiled
    counter name, e.g. preparation_counter_island>: {texture: <PNG, repo-relative or absolute>, texrepeat: [u, v],
    texuniform: bool}}``. The table kitchen draws RoboDojo's mahogany table texture once over its whole top (texuniform false,
    texrepeat 1 1), as Isaac maps it on its cube; the style's counter material repeats 3 times per metre. Every other
    material setting (reflectance, shininess) stays the style's. Returns the visual geoms changed."""
    tops = metadata.get("counter_tops") or {}
    if not isinstance(tops, dict):
        raise ValueError("counter_tops: a mapping of counter name -> {texture, texrepeat, texuniform}")
    asset = scene.find("asset")
    materials = {m.get("name"): m for m in asset.iter("material")} if asset is not None else {}
    changed = []
    for counter, spec in tops.items():
        if not isinstance(spec, dict) or not isinstance(spec.get("texture"), str) or set(spec) - COUNTER_TOP_KEYS:
            raise ValueError(f"counter_tops.{counter}: {{texture: <png>, texrepeat: [u, v], texuniform: bool}}")
        texture = Path(spec["texture"]).expanduser()
        texture = texture if texture.is_absolute() else ROOT / texture
        if not texture.is_file():
            raise FileNotFoundError(f"counter_tops.{counter}: texture not found: {texture}")
        prefix = f"kitchen_{counter}_top"
        geoms = [g for g in scene.iter("geom") if (g.get("name") or "").startswith(prefix)]
        geoms = [g for g in geoms if g.get("name").endswith("_visual")]
        if not geoms:
            raise ValueError(f"counter_tops.{counter}: the kitchen has no counter top {prefix}*_visual")
        name = f"{prefix}_look"
        old = materials.get(geoms[0].get("material"))
        keep = {k: v for k, v in (old.attrib if old is not None else {}).items() if k in ("reflectance", "shininess")}
        ET.SubElement(asset, "texture", name=name, type="2d", file=str(texture))
        ET.SubElement(
            asset,
            "material",
            name=name,
            texture=name,
            texrepeat=_numbers(spec.get("texrepeat", (1, 1))),
            texuniform="true" if spec.get("texuniform", False) else "false",
            **keep,
        )
        for geom in geoms:
            geom.set("material", name)
            changed.append(geom.get("name"))
    return changed


COUNTER_COLOR_SUFFIX = "_scenario_color"


def scenario_colored(material_name: str | None) -> bool:
    """Whether a (compiled, ``kitchen_``-prefixed) material is a scenario's counter-top colour (apply_counter_colors)."""
    return bool(material_name) and material_name.endswith(COUNTER_COLOR_SUFFIX)


def apply_counter_colors(scene: ET.Element, colors: dict | None, counters=None) -> list[str]:
    """Colour counter tops as a scenario's ``kitchen.counter_tops`` says, over the layout's own look (run after
    apply_counter_tops): ``{<compiled counter name, e.g. preparation_counter_island>: {rgb: [r, g, b], texture: bool}}``
    (scene_layout.kitchen_counter_tops checks the values). Each named counter's top visual geoms get a material of their
    own, the one they had plus COUNTER_COLOR_SUFFIX: a copy of it with ``rgba`` r g b, which MuJoCo multiplies with the
    texture, so ``texture: true`` (the default) tints the layout's texture (white leaves it as it is) and ``texture:
    false`` drops the texture for a plain colour. Reflectance, shininess and the other settings stay. ``counters``: the
    compiled kitchen's counter names (its Counter fixtures), named when a counter is unknown. Returns the geoms changed.
    """
    if not colors:
        return []
    asset = scene.find("asset")
    materials = {m.get("name"): m for m in asset.iter("material")}
    known = ", ".join(sorted(counters)) if counters else "none"
    changed = []
    for counter, spec in colors.items():
        if "rgb" not in spec:
            continue
        prefix = f"kitchen_{counter}_top"
        geoms = [g for g in scene.iter("geom") if (g.get("name") or "").startswith(prefix)]
        geoms = [g for g in geoms if g.get("name").endswith("_visual")]
        if not geoms or (counters is not None and counter not in counters):
            raise ValueError(
                f"kitchen counter_tops.{counter}: this kitchen has no counter {counter!r} (its counters: {known})"
            )
        old = materials.get(geoms[0].get("material"))
        attrib = {k: v for k, v in (old.attrib if old is not None else {}).items() if k != "name"}
        texture = bool(spec.get("texture", True))
        if not texture:
            for key in ("texture", "texrepeat", "texuniform"):
                attrib.pop(key, None)
        alpha = float(attrib.get("rgba", "1 1 1 1").split()[3])
        attrib["rgba"] = _numbers([*(float(v) for v in spec["rgb"]), alpha])
        name = (old.get("name") if old is not None else f"{prefix}_material") + COUNTER_COLOR_SUFFIX
        material = ET.SubElement(asset, "material", name=name, **attrib)
        if old is not None and texture:
            material.extend(deepcopy(child) for child in old)
        for geom in geoms:
            geom.set("material", name)
            changed.append(geom.get("name"))
    return changed


def compiler_env(environ=None) -> dict:
    """The kitchen compiler's environment: EGL, without a MUJOCO_EGL_DEVICE_ID that is not one of CUDA_VISIBLE_DEVICES.
    robosuite, which the compiler imports, asserts that it is; on a GPU node the caller may have chosen Mesa's software
    EGL device for its own rendering (cleanup_common: the last EGL device, not a CUDA one), and the compiler renders
    nothing. (Every seed of a GPU campaign died in the compile; the cached single runs never compiled.)"""
    env = dict(os.environ if environ is None else environ, MUJOCO_GL="egl")
    visible = [d.strip() for d in env.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
    if visible and env.get("MUJOCO_EGL_DEVICE_ID") not in visible:
        env.pop("MUJOCO_EGL_DEVICE_ID", None)
    return env


def _compile_layout(
    layout: Path,
    style: int,
    output: Path,
    python: Path | None,
    robocasa_root: Path,
    island_depth: float | None = None,
    fixture_moves: dict | None = None,
    robot_pose=None,
    layout_patch: dict | None = None,
    counter_sizes: dict | None = None,
) -> tuple[Path, dict]:
    """Run the bundled fixture compiler in an isolated environment."""
    if layout.suffix != ".yaml" or not layout.is_file():
        raise ValueError("Kitchen layout must be a kitchen file <name>.yaml (compiler geometry and its hri metadata)")
    kitchen_id = int(kitchen_metadata(layout).get("id", 0))
    if not 1 <= style <= 60:
        raise ValueError("Kitchen style must be between 1 and 60")
    compiler = ROOT / "scripts/run/compile_kitchen.py"
    python = kitchen_python(python)
    if not python.is_file():
        raise FileNotFoundError(f"Kitchen compilation needs Python at {python} (COOKE_KITCHEN_PYTHON)")
    if not (robocasa_root / "robocasa/environments").is_dir():
        raise FileNotFoundError(f"RoboCasa source missing at {robocasa_root}; run scripts/tools/setup_kitchen.sh")
    compile_yaml = layout
    if island_depth is not None or fixture_moves or layout_patch or counter_sizes:
        import yaml

        config, metadata = layout_config(layout, island_depth)
        config = plan_fixture_moves(config, metadata, fixture_moves, robot_pose)
        config = apply_layout_patch(config, layout_patch)
        config, metadata = apply_counter_sizes(config, metadata, counter_sizes)
        compile_yaml = output / layout.name
        compile_yaml.write_text(yaml.safe_dump(dict(config, hri=json.loads(json.dumps(metadata))), sort_keys=False))
    path = output / f"layout{kitchen_id:03d}_style{style:03d}.xml"
    env = compiler_env()
    print(f"Compiling custom kitchen {layout.name}, style {style}...", flush=True)
    result = subprocess.run(
        [
            str(python),
            str(compiler),
            "--layout",
            str(compile_yaml),
            "--style",
            str(style),
            "--output",
            str(path),
            "--robocasa-root",
            str(Path(robocasa_root).resolve()),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode:
        raise RuntimeError(
            f"Kitchen compiler failed (install requirements/benchmark.txt as in the README):\n{result.stdout}\n{result.stderr}"
        )
    info = json.loads(path.with_suffix(".json").read_text())
    if Path(info["layout_yaml"]).resolve() != compile_yaml.resolve():
        raise ValueError("The fixture compiler selected a different layout YAML")
    if info.get("missing_assets") or info.get("skipped"):
        raise ValueError(
            f"Kitchen export is incomplete: missing={info.get('missing_assets')}, skipped={info.get('skipped')}"
        )
    return path, info


def gr1_standing_height(model: mujoco.MjModel) -> float:
    """Pelvis height with the existing foot collision boxes just above the floor."""
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    bottoms = []
    for i in range(model.ngeom):
        if "foot" not in model.body(model.geom_bodyid[i]).name or not model.geom_contype[i]:
            continue
        if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX:
            bottom = data.geom_xpos[i, 2] - np.abs(data.geom_xmat[i].reshape(3, 3)[2]) @ model.geom_size[i]
            bottoms.append(bottom)
    if not bottoms:
        raise ValueError("GR1 scene has no foot collision boxes for floor alignment")
    return float(-min(bottoms) + 0.002)


def add_hri_kitchen(
    scene: ET.Element,
    robot_model: mujoco.MjModel,
    layout: Path,
    style: int = 1,
    python: Path | None = None,
    robocasa_root: Path = DEFAULT_ROBOCASA_ROOT,
    robot_pose: tuple[float, float, float, float] | None = None,
    counter: str = "preparation_counter_island",
    require_surface: bool = True,
    object_count: int = 0,
    panda_object_count: int = 0,
    appliances: bool = False,
    fixture_root: Path | None = None,
    island_depth: float | None = None,
    fixture_moves: dict | None = None,
    layout_patch: dict | None = None,
    counter_colors: dict | None = None,
    counter_sizes: dict | None = None,
) -> tuple[list[tuple[float, float]], float]:
    """Attach fixed kitchen fixtures; return object XY positions and surface height.

    Robot pose is a floor-level kitchen-world (x, y, z, yaw) with local +x forward.
    Default advances from the benchmark's GR1 receiver/human display anchor toward
    the counter. Transform the kitchen instead of the robot so arm IK remains in its
    original frame. Cabinet/appliance joints are frozen at their reference poses. ``fixture_moves`` moves the
    island's sink / stovetop (``plan_fixture_moves``; GR1/world frame of the resulting robot pose); ``layout_patch``
    then changes fixture settings in the layout YAML (``apply_layout_patch``). ``counter_colors`` (a scenario's
    ``kitchen.counter_tops``) colours counter tops over the layout's look (``apply_counter_colors``); ``counter_sizes``
    (its size / top keys) rebuilds free-standing tables at another size (``apply_counter_sizes``).
    """
    layout = Path(layout).expanduser().resolve()
    approach = 0.0
    if robot_pose is None:
        metadata = (
            layout_config(layout, island_depth)[1] if island_depth is not None else kitchen_metadata(layout)
        )
        approach = DEFAULT_COUNTER_APPROACH
        robot_pose = default_robot_pose(metadata)
    with TemporaryDirectory(prefix="gr1_kitchen_") as temp:
        path, info = _compile_layout(
            layout,
            style,
            Path(temp),
            python,
            Path(robocasa_root),
            island_depth,
            fixture_moves,
            robot_pose,
            layout_patch,
            counter_sizes,
        )
        metadata = info.get("hri") or kitchen_metadata(layout)
        pose = np.asarray(robot_pose, dtype=float)
        if pose.shape != (4,) or not np.all(np.isfinite(pose)):
            raise ValueError("Kitchen robot pose must be finite x y floor_z yaw")
        yaw = pose[3]
        rotation = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
        base = pose[:3] + [0, 0, gr1_standing_height(robot_model)]
        model = mujoco.MjModel.from_xml_path(str(path))
        canonical = Path(temp) / "canonical.xml"
        mujoco.mj_saveLastXML(str(canonical), model)
        kitchen = ET.parse(canonical).getroot()
        for node in kitchen.iter():
            for attr in ("name", "class", "childclass", "material", "mesh", "texture", "hfield"):
                if node.get(attr):
                    node.set(attr, "kitchen_" + node.get(attr))
        defaults = kitchen.find("default")
        default_class = "kitchen_defaults"
        if defaults is not None:
            defaults.set("class", default_class)
            scene.find("default").append(deepcopy(defaults))
        for asset in kitchen.find("asset"):
            if asset.tag == "texture" and asset.get("type") == "skybox":
                continue
            scene.find("asset").append(deepcopy(asset))
        world = scene.find("worldbody")
        for section in scene.findall("worldbody"):
            for geom in list(section.findall("geom")):
                if geom.get("name") == "floor":
                    section.remove(geom)
        wrapper = ET.SubElement(
            world,
            "body",
            name="hri_kitchen",
            pos=_numbers(-rotation.T @ base),
            quat=_numbers([math.cos(-yaw / 2), 0, 0, math.sin(-yaw / 2)]),
        )
        if defaults is not None:
            wrapper.set("childclass", default_class)
        for node in list(kitchen.find("worldbody")):
            if node.tag not in ("body", "geom", "site"):
                continue
            node = deepcopy(node)
            for parent in node.iter():
                for child in list(parent):
                    if child.tag in ("joint", "freejoint", "inertial"):
                        parent.remove(child)
            for geom in node.iter("geom"):
                if geom.get("group", "0") == "0":
                    geom.set("group", "3")
            wrapper.append(node)
        apply_counter_tops(scene, metadata)
        counters = [f["name"] for f in info["fixtures"] if f["type"] == "Counter"]
        apply_counter_colors(scene, counter_colors, counters)
        fixture = next((f for f in info["fixtures"] if f["name"] == counter and f["type"] == "Counter"), None)
        if fixture is None:
            if not require_surface and not appliances:
                return [], 0.0
            raise ValueError(f"Kitchen counter not found: {counter}")
        positions = [(distance - approach, side) for distance in (0.60, 0.80) for side in (-0.18, 0.18)]
        if object_count > 4:
            positions = [(distance - approach, side) for distance in (0.58, 0.72) for side in (-0.30, 0.30, 0.0)]
        center, size = np.array(fixture["pos"]), np.array(fixture["size"])
        fixture_rotation = np.empty(9)
        mujoco.mju_quat2Mat(fixture_rotation, np.array(fixture["quat_wxyz"]) / np.linalg.norm(fixture["quat_wxyz"]))
        valid = []
        for x, y in positions:
            world_point = rotation @ [x, y, 0] + base
            local = fixture_rotation.reshape(3, 3).T @ (world_point - center)
            if np.all(np.abs(local[:2]) + 0.14 < size[:2] / 2):
                valid.append((x, y))
        if not valid and object_count:
            raise ValueError(
                "The selected counter is out of reach of the kitchen robot pose; adjust --kitchen-robot-pose"
            )
        if panda_object_count:
            if len(valid) < object_count:
                raise ValueError("Not enough object positions on the GR1 side of the selected counter")
            panda_pose = np.asarray(metadata.get("robot_base_pose", []), dtype=float)
            if panda_pose.shape != (4,) or not np.isfinite(panda_pose).all():
                raise ValueError("Panda objects require a finite robot_base_pose [x, y, z, yaw]")
            yaw = panda_pose[3]
            panda_rotation = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
            panda_slots = []
            for distance in (0.48, 0.66):
                for side in (-0.26, 0.26, 0.0):
                    world_xy = panda_pose[:2] + panda_rotation @ [distance, side]
                    world_point = np.r_[world_xy, center[2]]
                    local = fixture_rotation.reshape(3, 3).T @ (world_point - center)
                    if np.all(np.abs(local[:2]) + 0.14 < size[:2] / 2):
                        xy = (rotation.T @ (world_point - base))[:2]
                        panda_slots.append(tuple(xy))
            if len(panda_slots) < panda_object_count:
                raise ValueError(
                    "Not enough Panda-side counter space; select another counter or use --no-panda-objects"
                )
            valid = valid[:object_count] + panda_slots[:panda_object_count]
        if appliances:
            from cooke.kitchen.kitchen_appliances import add_counter_appliances
            from cooke.kitchen.objaverse_objects import DEFAULT_FIXTURE_ROOT

            reserved = [rotation @ [x, y, 0] + base for x, y in valid]
            add_counter_appliances(scene, wrapper, fixture, fixture_root or DEFAULT_FIXTURE_ROOT, reserved)
        height = float(center[2] + size[2] / 2 - base[2])
        print(
            f"Kitchen: {metadata.get('name', layout.stem)}, {len(info['fixtures'])} fixtures; fixed cabinets/appliances"
        )
        print(f"GR1 floor pose in kitchen: {pose.tolist()}; object surface: {counter}")
        return valid, height
