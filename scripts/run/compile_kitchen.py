"""Compile a custom kitchen using pinned RoboCasa sources in an isolated process.

Adapted from the project's HRI benchmark fixture compiler. Only kitchen fixtures
and non-colliding zone markers are exported; controllable robots are added by
our teleoperation scene builder. No modules or caches of that fixture are used.
"""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import types
import xml.etree.ElementTree as ET

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--layout", type=Path, required=True)
parser.add_argument("--style", type=int, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--robocasa-root", type=Path, required=True)
args = parser.parse_args()
ROBOCASA_SRC = str(args.robocasa_root.resolve() / "robocasa")
ASSETS = os.path.join(ROBOCASA_SRC, "models", "assets")
pkg = types.ModuleType("robocasa")
pkg.__path__ = [ROBOCASA_SRC]
pkg.__file__ = os.path.join(ROBOCASA_SRC, "__init__.py")
sys.modules["robocasa"] = pkg

import mujoco
import yaml
from robosuite.models.tasks import ManipulationTask
import robosuite.utils.transform_utils as T

from robocasa.environments.kitchen.kitchen import Kitchen
import robocasa.utils.env_utils as EnvUtils
from robocasa.models.fixtures import Fixture
from robocasa.models.scenes.kitchen_arena import KitchenArena
from robocasa.utils.errors import PlacementError


class _QuarterTurned:
    """A counter's cut-out fixture turned by an odd multiple of 90 degrees (hri_kitchen.plan_fixture_moves): RoboCasa's
    Counter sizes the opening from the fixture's unturned width and depth, so it sees them swapped. Everything else
    (set_origin, height, ...) goes to the fixture itself."""

    def __init__(self, fixture):
        object.__setattr__(self, "_fixture", fixture)

    width = property(lambda self: self._fixture.depth)
    depth = property(lambda self: self._fixture.width)

    def __getattr__(self, name):
        return getattr(self._fixture, name)

    def __setattr__(self, name, value):
        setattr(self._fixture, name, value)


def quarter_turned_fixtures(layout: dict) -> set[str]:
    """Names of layout fixtures whose own ``z_rot`` is an odd multiple of 90 degrees."""
    names = set()

    def walk(node):
        if isinstance(node, dict):
            if "name" in node and "z_rot" in node and round(float(node["z_rot"]) / (np.pi / 2)) % 2 == 1:
                names.add(node["name"])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(layout)
    return names


def turn_counter_openings(quarter: set[str]) -> list:
    """Make Counter cut the opening of a quarter-turned interior fixture to its turned footprint; returns the counters
    so their fixtures can be placed again once RoboCasa has applied the turn (set_origin reads the fixture's rot)."""
    from robocasa.models.fixtures.counter import Counter

    counters, original = [], Counter.__init__

    def init(self, *args, interior_obj=None, **kwargs):
        name = getattr(interior_obj, "name", "") or ""
        if interior_obj is not None and any(name == n or name.startswith(n + "_") for n in quarter):
            interior_obj = _QuarterTurned(interior_obj)
            counters.append(self)
        original(self, *args, interior_obj=interior_obj, **kwargs)

    Counter.__init__ = init
    return counters


class _FakeEnv:
    """The five attributes robocasa's fixture placement code reads off `env`.

    EnvUtils.get_single_fixture_sampler(env, cfg) and Counter.get_reset_regions
    use env.fixtures, env.objects, env.object_cfgs, env.rng and
    env.get_fixture(). get_fixture is Kitchen's own method, borrowed unbound
    so the "which counter is next to the sink" logic is byte-identical.
    """

    def __init__(self, fixtures, rng):
        self.fixtures = fixtures
        self.objects = {}
        self.object_cfgs = []
        self.rng = rng

    get_fixture = Kitchen.get_fixture
    register_fixture_ref = Kitchen.register_fixture_ref


def place_fixtures(arena, rng, attempts=3):
    """Replay Kitchen._load_model steps 1 and 2 (aux pairs, then the rest).

    Returns (placements, skipped): placements maps name -> (pos, quat_wxyz),
    skipped maps name -> reason for fixtures that could not be placed after
    `attempts` tries (Kitchen would rebuild the whole scene; we drop the
    fixture and say so, because a deterministic file is worth more here than
    one more knife block).
    """
    env = _FakeEnv(arena.fixtures, rng)
    fixture_cfgs = arena.get_fixture_cfgs()
    fixtures = arena.fixtures

    paired = defaultdict(dict)

    def strip_group_suffix(name):
        if "_auxiliary_" in name:
            return name.partition("_auxiliary_")[0]
        return name

    for name in fixtures:
        matched = False
        for base in Fixture.BASE_TO_AUXILIARY_FIXTURES:
            if name.startswith(base) and "_auxiliary" not in name:
                paired[name]["base"] = name
                matched = True
            elif name.startswith(base) and "_auxiliary" in name:
                paired[strip_group_suffix(name)]["aux"] = name
                matched = True
        if not matched:
            for aux in Fixture.BASE_TO_AUXILIARY_FIXTURES.values():
                if name.startswith(aux):
                    paired[strip_group_suffix(name)]["aux"] = name
    paired = {k: v for k, v in paired.items() if "base" in v and "aux" in v}
    paired_names = {v for pair in paired.values() for v in pair.values() if v in fixtures}

    placements = {}
    skipped = {}

    def cfg_of(name):
        return next(c for c in fixture_cfgs if c["name"] == name)

    for pair in paired.values():
        cfgs = [cfg_of(pair["base"]), cfg_of(pair["aux"])]
        sampler = EnvUtils.get_single_fixture_sampler(env, cfgs)
        ok = False
        for _ in range(attempts * 2):
            try:
                placements.update(sampler.sample(placed_objects=placements))
                ok = True
                break
            except PlacementError as e:
                for n in (pair["base"], pair["aux"]):
                    placements.pop(n, None)
                last = str(e)
        if not ok:
            for n in (pair["base"], pair["aux"]):
                skipped[n] = f"aux-pair placement failed: {last}"

    for fxtr in list(fixtures.values()):
        name = fxtr.name
        if name in paired_names:
            continue
        cfg = cfg_of(name)
        if cfg.get("placement") is None:
            continue
        try:
            sampler = EnvUtils.get_single_fixture_sampler(env, cfg)
        except Exception as e:
            skipped[name] = f"sampler build failed: {type(e).__name__}: {e}"
            continue
        ok = False
        for _ in range(attempts):
            try:
                placements.update(sampler.sample(placed_objects=placements))
                ok = True
                break
            except PlacementError as e:
                last = str(e)
        if not ok:
            skipped[name] = f"placement failed after {attempts} tries: {last}"

    for pos, quat, obj in placements.values():
        assert isinstance(obj, Fixture)
        obj.set_pos(pos)
        obj.set_euler(T.mat2euler(T.quat2mat(T.convert_quat(quat, "xyzw"))))

    out = {n: (np.asarray(p, float), np.asarray(q, float)) for n, (p, q, _) in placements.items()}
    return out, skipped


def fix_asset_paths(xml_root):
    """Make every mesh/texture/hfield `file=` absolute and existing.

    robosuite already absolutises paths relative to each fixture's folder;
    the two things that still go wrong are (a) RoboCasa xmls that carry the
    author's absolute path (".../robocasa/models/assets/...") and (b) style
    textures referenced relative to the assets root. Repair both by re-rooting
    at our ASSETS directory; report what could not be found.
    """
    missing = []
    fixed = 0
    for node in xml_root.iter():
        f = node.get("file")
        if f is None:
            continue
        if os.path.isabs(f) and os.path.exists(f):
            continue
        cands = []
        for anchor in ("models/assets/", "assets/"):
            if anchor in f:
                cands.append(os.path.join(ASSETS, f.split(anchor, 1)[1]))
        cands.append(os.path.join(ASSETS, f))
        cands.append(os.path.join(ASSETS, "textures", f))
        for c in cands:
            if os.path.exists(c):
                node.set("file", os.path.abspath(c))
                fixed += 1
                break
        else:
            missing.append((node.tag, node.get("name"), f))
    return fixed, missing


def compile_kitchen():
    layout = args.layout.resolve()
    layout_config = yaml.safe_load(layout.read_text())
    metadata = layout_config.pop("hri")
    rng = np.random.default_rng(0)
    turned_counters = turn_counter_openings(quarter_turned_fixtures(layout_config))
    arena = KitchenArena(layout_id=layout_config, style_id=args.style, rng=rng, clutter_mode=0)
    arena.set_origin([0, 0, 0])
    _, skipped = place_fixtures(arena, rng)
    if skipped:
        raise RuntimeError(f"Kitchen fixture placement failed: {skipped}")
    for counter in turned_counters:
        counter._place_interior_obj()
    world = ManipulationTask(mujoco_arena=arena, mujoco_robots=[], mujoco_objects=list(arena.fixtures.values()))
    root = world.root
    wb = root.find("worldbody")
    for body in list(wb.findall("body")):
        if body.get("name") in ("left_eef_target", "right_eef_target"):
            wb.remove(body)
    compiler = root.find("compiler")
    if compiler is not None:
        compiler.attrib.pop("meshdir", None)
        compiler.attrib.pop("texturedir", None)
    for index, zone in enumerate(metadata.get("zones", [])):
        ET.SubElement(
            wb,
            "geom",
            name="hri_zone_" + zone.get("name", str(index)),
            type="box",
            pos=" ".join(map(str, zone["center"])),
            size=" ".join(str(v / 2) for v in zone["size"]),
            rgba=" ".join(map(str, zone["rgba"])),
            group="1",
            contype="0",
            conaffinity="0",
        )
    robot, human = metadata["robot_base_pose"], metadata["human_pose"]
    handover = next(
        (z["center"] for z in metadata.get("zones", []) if z.get("role") == "shared"),
        [(robot[0] + human[0]) / 2, (robot[1] + human[1]) / 2, 0.95],
    )
    for name, pos in {"hri_robot_base": robot[:3], "hri_human_start": human[:3], "hri_handover": handover}.items():
        ET.SubElement(wb, "site", name=name, pos=" ".join(map(str, pos)), size="0.025", rgba="0.6 0.1 0.8 0", group="1")
    _, missing = fix_asset_paths(root)
    if missing:
        raise FileNotFoundError(
            f"Missing kitchen assets: {missing[:10]}. Run scripts/tools/setup_kitchen.sh --download-assets"
        )
    table = []
    for name, fx in arena.fixtures.items():
        el = fx._obj
        pos = np.fromstring(el.get("pos", "0 0 0"), sep=" ")
        if el.get("euler") is not None:
            quat = T.convert_quat(T.mat2quat(T.euler2mat(np.fromstring(el.get("euler"), sep=" "))), "wxyz")
        else:
            quat = np.fromstring(el.get("quat", "1 0 0 0"), sep=" ")
        size = np.asarray(fx.size).tolist() if getattr(fx, "size", None) is not None else None
        table.append(dict(name=name, type=type(fx).__name__, pos=pos.tolist(), quat_wxyz=quat.tolist(), size=size))
    path = args.output
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(path, encoding="unicode")
    mujoco.MjModel.from_xml_path(str(path))
    path.with_suffix(".json").write_text(
        json.dumps(dict(layout_yaml=str(layout), hri=metadata, fixtures=table, missing_assets=[], skipped={}), indent=2)
    )


if __name__ == "__main__":
    compile_kitchen()
