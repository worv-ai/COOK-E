"""Which clip library a build tool works on, and the MuJoCo scene of its scenario file. xr-robotics env, no cuRobo.

A library build is named by ``LIB`` (environment ``GR1_LIB``, the shell scripts' ``LIB``; default
``sandwich_gr1auto_v1``). Everything layout-specific lives in its spec ``scripts/tools/specs/<LIB>.yaml``:

  layout.path        the complete scenario file the clips are built for (``--scenario`` of the launch); environment
                     ``GR1_LAYOUT`` points at another copy with the same bytes (the old sandwich_v1
                     scenario file is not in this repository)
  motions_module     the module whose ``build_motions(scene, ids, live[, params])`` writes motions.json
                     (default ``motions_sandwich_v1``)
  out_dir            the build tree (default ``scripts/tools/out/<LIB>``)
  layout_params      the per-layout numbers the motions module reads (motions_sandwich.py)

:func:`build_scene_model` builds the scene exactly as ``./run_demo.sh --embod gr1 --end_effector dex --kitchen-layout
configs/kitchens/<the file's layout> --scenario <file> --gr1-base mobile`` with the file's kitchen robot does: the kitchen
layout (``layout:``, default layout061), the robot (``kitchen: {arm, base}``; default the Panda on its mobile base, as
``--kitchen-panda --panda-base mobile``) and, on layout061, the island depth and the kitchen fixture moves come from the
scenario file (not a hard-coded 0.9 m), appliances on. ``robot=`` overrides the file's robot (``--kitchen-robot``).
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_LIB = "sandwich_gr1auto_v1"
_MODELS: dict = {}


def lib_name(lib: str | None = None) -> str:
    return lib or os.environ.get("GR1_LIB") or DEFAULT_LIB


def spec_path(lib: str | None = None) -> Path:
    return HERE / "specs" / f"{lib_name(lib)}.yaml"


def load_spec(lib: str | None = None, path: Path | str | None = None) -> dict:
    """The spec, with ``layout_params.assembly`` set from its scenario file's ``assembly:`` key (board when absent).
    A spec whose layout_params name the other variant is refused."""
    import yaml

    with open(path or spec_path(lib)) as f:
        spec = yaml.safe_load(f)
    params = spec.get("layout_params")
    if params is not None:
        try:
            file_assembly = scenario_assembly(layout_path(spec=spec))
        except FileNotFoundError:
            file_assembly = None
        want = params.get("assembly")
        if file_assembly is not None and want is not None and want != file_assembly:
            raise ValueError(
                f"spec layout_params.assembly {want!r} but {spec['layout']['path']} is the {file_assembly!r} assembly"
            )
        params["assembly"] = want or file_assembly or "board"
    return spec


def scenario_assembly(layout: Path | str) -> str:
    """The sandwich assembly variant a scenario file names (``assembly:``; board when absent)."""
    from cooke.kitchen.scene_layout import assembly_of, read_layout

    return assembly_of(read_layout(Path(layout)))


def out_dir(lib: str | None = None, spec: dict | None = None) -> Path:
    spec = spec if spec is not None else load_spec(lib)
    return ROOT / spec["out_dir"] if spec.get("out_dir") else HERE / "out" / lib_name(lib)


def layout_path(lib: str | None = None, spec: dict | None = None) -> Path:
    """The scenario file of the library (``GR1_LAYOUT`` overrides it; it must exist)."""
    if os.environ.get("GR1_LAYOUT"):
        return Path(os.environ["GR1_LAYOUT"]).resolve()
    spec = spec if spec is not None else load_spec(lib)
    path = ROOT / spec["layout"]["path"]
    if not path.is_file():
        raise FileNotFoundError(f"Missing layout for {lib_name(lib)} at {path}. Set GR1_LAYOUT to its YAML file.")
    return path


def motions_module(spec: dict | None = None, lib: str | None = None):
    """The spec's motions module (imported from scripts/tools)."""
    spec = spec if spec is not None else load_spec(lib)
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    return importlib.import_module(spec.get("motions_module") or "motions_sandwich_v1")


def build_motions(spec: dict, scene: dict, ids=None, live=None):
    """``motions_module(spec).build_motions`` with the spec's ``layout_params`` (modules without params: v1)."""
    mod = motions_module(spec)
    if spec.get("layout_params") is not None:
        return mod.build_motions(scene, ids, live, params=spec["layout_params"])
    return mod.build_motions(scene, ids, live)


def scenario_name(layout: Path | str | None) -> str:
    """The scenario a complete scenario file names (its ``scenario:`` key), else ``sandwich`` (a partial layout)."""
    if layout is None:
        return "sandwich"
    from cooke.kitchen.scene_layout import read_layout, scenario_file_name

    return scenario_file_name(read_layout(Path(layout))) or "sandwich"


def scene_build_kwargs(layout: Path | str | None, robot: str | None = None) -> dict:
    """gr1_scene_with_tools kitchen keywords of the launch for ``layout`` (it must be the active layout of its
    scenario, :func:`scenario_name`): its kitchen layout and robot (``robot`` overrides the file's ``kitchen.arm``;
    neither: the Panda, as before)."""
    from cooke.robot.kitchen_robots import DUAL_ARM_ROBOTS, resolve_kitchen_robot
    from cooke.kitchen.kitchen_scene import load_config
    from cooke.kitchen.scene_layout import (
        kitchen_file,
        scenario_kitchen,
        scenario_kitchen_layout,
    )

    name = scenario_name(layout)
    config = load_config(name)
    kitchen = scenario_kitchen(config)
    robot = resolve_kitchen_robot(robot, False, kitchen["arm"]) or "panda"
    kitchen_layout = scenario_kitchen_layout(config)
    kw = dict(kitchen_layout=kitchen_file(kitchen_layout), kitchen_island_depth=None, kitchen_fixtures=None)
    if robot in DUAL_ARM_ROBOTS:
        kw["kitchen_robot"] = robot
    else:
        base = kitchen["base"] if kitchen["arm"] == "panda" and kitchen["base"] else "mobile"
        kw.update(kitchen_panda=True, panda_base=base)
    kw.update(kitchen_appliances=True, scenario=name, gr1_base="mobile")
    return kw


def build_scene_model(
    layout: Path | str | None = None,
    appliances: bool = True,
    robot: str | None = None,
    robot_arm=None,
    robot_finger=None,
):
    """The live scene of the user's command for the scenario file ``layout`` (default: the library's), cached;
    ``robot`` overrides the file's kitchen robot (scene_build_kwargs); ``robot_arm`` / ``robot_finger`` are a dual-arm
    robot's drives (``kitchen_robots.ArmDrive`` / ``FingerDrive``; default the ``real`` presets)."""
    import mujoco

    from cooke.human.gr1_end_effectors import gr1_scene_with_tools
    from cooke.kitchen.scene_layout import active_base, active_layout, use_layout

    layout = Path(layout) if layout is not None else layout_path()
    key = (str(layout.resolve()), bool(appliances), robot, robot_arm, robot_finger)
    if key in _MODELS:
        return _MODELS[key]
    name = scenario_name(layout)
    previous = active_base(name) or active_layout(name)
    use_layout(name, layout)
    try:
        kw = scene_build_kwargs(layout, robot)
        kw["kitchen_appliances"] = appliances
        if robot_arm is not None:
            kw["robot_arm"] = robot_arm
        if robot_finger is not None:
            kw["robot_finger"] = robot_finger
        with gr1_scene_with_tools(str(ROOT / "assets/fourier/gr1_robosuite/scene_gr1.xml"), "dex", **kw) as (path, _):
            model = mujoco.MjModel.from_xml_path(path)
    finally:
        use_layout(name, previous)
    _MODELS[key] = model
    return model


def scene_avatar_view(
    layout: Path | str | None = None,
    appliances: bool = True,
    robot: str | None = None,
    robot_arm=None,
    robot_finger=None,
    skinned: bool = False,
):
    """avatar_video.AvatarView for :func:`build_scene_model`'s model with the same arguments: the scene compiled once
    more (the avatar's render copy needs the scene file) so videos show the person as the textured human.
    ``skinned``: the skinned avatar (presentation renders of recorded states only, skinned_replay; runs keep the
    default rigid parts, which their model camera inputs see)."""
    from cooke.human.avatar_video import AvatarView
    from cooke.human.gr1_end_effectors import gr1_scene_with_tools
    from cooke.kitchen.scene_layout import active_base, active_layout, use_layout

    model = build_scene_model(layout, appliances, robot, robot_arm, robot_finger)
    layout = Path(layout) if layout is not None else layout_path()
    name = scenario_name(layout)
    previous = active_base(name) or active_layout(name)
    use_layout(name, layout)
    try:
        kw = scene_build_kwargs(layout, robot)
        kw["kitchen_appliances"] = appliances
        if robot_arm is not None:
            kw["robot_arm"] = robot_arm
        if robot_finger is not None:
            kw["robot_finger"] = robot_finger
        with gr1_scene_with_tools(str(ROOT / "assets/fourier/gr1_robosuite/scene_gr1.xml"), "dex", **kw) as (path, _):
            return AvatarView.for_scene(model, path, skinned=skinned)
    finally:
        use_layout(name, previous)


def board_geoms(model) -> list[int]:
    """Collision geoms of the task cutting board: the proxy's ``cutting_board_top`` or a model-built board's hulls
    (the runtime observer's rule, sandwich_runtime ``board_geoms``)."""
    import numpy as np

    board = model.body("prop_cutting_board").id
    mask = (model.body_rootid[model.geom_bodyid] == board) & ((model.geom_contype != 0) | (model.geom_conaffinity != 0))
    return [int(g) for g in np.flatnonzero(mask)]
