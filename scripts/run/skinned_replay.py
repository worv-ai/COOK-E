"""The skinned avatar for replays of recorded episodes: presentation only.

A recording keeps its compiled models only (``states/physics.mjb``, ``states/render.mjb``) and MuJoCo cannot make an
MjSpec from a compiled model, so the skinned render copy (gr1_human_avatar.skinned_render_model) is rebuilt from the
scene the run used: the scene XML the run left next to its states (two_human pair_run and Cleanup's pair cache), or the
run's own scene builder with the scenario or layout its metadata names (Sandwich H+R, Fruit, Cleanup solo and H+R).
The rebuilt scene must match the recorded physics model (state sizes, geom count, body and joint names), else
:func:`presentation_model` raises: a replay never falls back to the rigid avatar silently. The recorded models and
states are only read; nothing here feeds a run, a controller or a model's camera input.

    render = presentation_model(folder, physics_model, recorded_render_model)              # skinned
    rigid = presentation_model(folder, physics_model, recorded_render_model, skinned=False)  # same source, rigid parts
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

import mujoco
import yaml

ROOT = Path(__file__).resolve().parents[2]
CODE_PREFIX = re.compile(r"/tmp/[^/\"'\s]+/(?:code|runs/[^/\"'\s]+/source)/")
ARM_CACHE = re.compile(r"/tmp/[^/\"'\s]+/cache/(?:cooke|xrobotoolkit)/robodojo_arms/([^/\"'\s]+)/[^/\"'\s]+/")


def structure(model: mujoco.MjModel) -> tuple:
    """What a rebuilt scene must share with the recording: state sizes, geom count, body and joint names."""
    return (
        model.nq,
        model.nv,
        model.nbody,
        model.nmocap,
        model.ngeom,
        tuple(model.body(i).name for i in range(model.nbody)),
        tuple(model.joint(i).name for i in range(model.njnt)),
    )


def check_structure(built: mujoco.MjModel, recorded: mujoco.MjModel, source: str) -> None:
    if structure(built) != structure(recorded):
        sizes = lambda m: dict(nq=m.nq, nv=m.nv, nbody=m.nbody, nmocap=m.nmocap, ngeom=m.ngeom)
        raise ValueError(f"{source}: rebuilt scene {sizes(built)} does not match the recording {sizes(recorded)}")


def remap_code_paths(text: str, root: Path = ROOT) -> str:
    """The recorded scene XML with the recording job's checkout replaced by ``root`` (same asset tree)."""
    return CODE_PREFIX.sub(str(root).rstrip("/") + "/", text)


def remap_arm_cache(text: str) -> str:
    """The recorded scene XML with the recording job's generated robot-arm meshes (robodojo_arms' cache under that
    job's XDG cache) replaced by this process's build of the same robot (robodojo_arms.build_dir)."""
    from cooke.robot import robodojo_arms

    built = {}

    def swap(match):
        robot = match.group(1)
        if robot not in built:
            built[robot] = str(robodojo_arms.build_dir(robot)).rstrip("/") + "/"
        return built[robot]

    return ARM_CACHE.sub(swap, text)


def avatar_texture_size(render: mujoco.MjModel, default: int = 1024) -> int:
    """The texture side the recorded avatar was built with (its largest ``avatar_*`` texture)."""
    sizes = [
        max(int(render.tex_width[t]), int(render.tex_height[t]))
        for t in range(render.ntex)
        if (render.texture(t).name or "").startswith("avatar_")
    ]
    return max(256, min(max(sizes), 4096)) if sizes else default


def dressed_second_person(render: mujoco.MjModel) -> bool:
    """Whether the recorded render model dressed a second person (avatar parts on ``other__*`` bodies)."""
    return any(
        (render.geom(g).name or "").startswith("avatar_")
        and render.body(int(render.geom_bodyid[g])).name.startswith("other__")
        for g in range(render.ngeom)
    )


def _ancestors(folder: Path, levels: int = 5) -> list[Path]:
    folder = Path(folder).resolve()
    return [folder, *list(folder.parents)[:levels]]


def run_metadata(folder: Path) -> dict:
    """task, condition, the run root and the seed folder of a recorded episode (campaign_run's campaign.json)."""
    meta = {"task": None, "condition": None, "root": None, "seed_dir": None}
    for parent in _ancestors(folder):
        if meta["seed_dir"] is None and re.fullmatch(r"seed-\d+", parent.name):
            meta["seed_dir"] = parent
        if (parent / "campaign.json").is_file():
            meta["root"] = parent
            rows = json.loads((parent / "campaign.json").read_text())
            rows = rows if isinstance(rows, list) else [rows]
            seed = meta["seed_dir"].name.split("-")[1] if meta["seed_dir"] is not None else None
            row = next((r for r in rows if seed is not None and str(r.get("seed")) == seed), rows[0] if rows else {})
            meta["task"], meta["condition"] = row.get("task"), row.get("condition")
            break
    case = meta["seed_dir"] / "case.json" if meta["seed_dir"] is not None else None
    if meta["task"] is None and case is not None and case.is_file():
        row = json.loads(case.read_text())
        meta["task"], meta["condition"] = row.get("task"), row.get("condition")
    return meta


def _find_key(value, key):
    if isinstance(value, dict):
        if key in value:
            return value[key]
        value = list(value.values())
    if isinstance(value, list):
        for item in value:
            found = _find_key(item, key)
            if found is not None:
                return found
    return None


def fruit_scenario(meta: dict) -> Path:
    """The Fruit scene a run used: FRUIT_SCENARIO of its process, else its experiment's task.scene, else the benchmark's."""
    seed = meta["seed_dir"]
    if seed is not None and (seed / "process.json").is_file():
        found = _find_key(json.loads((seed / "process.json").read_text()), "FRUIT_SCENARIO")
        if found and (ROOT / found).is_file():
            return ROOT / found
    for name in ("experiment.yaml", "resolved.yaml"):
        path = seed / name if seed is not None else None
        if path is not None and path.is_file():
            scene = ((yaml.safe_load(path.read_text()) or {}).get("task") or {}).get("scene")
            if scene:
                return ROOT / scene
    return ROOT / "configs/tasks/fruit-skewer/scene.yaml"


def recorded_scene_xml(folder: Path, meta: dict) -> list[tuple[Path, Path | None]]:
    """(pair_a.xml, pair_b.xml) candidates the run left: ``<episode>/scene/`` (pair_run) or Cleanup's pair cache."""
    found = []
    for parent in _ancestors(folder, 2):
        if (parent / "scene/pair_a.xml").is_file():
            found.append(parent / "scene/pair_a.xml")
        if meta["task"] == "smores":
            found += [parent / name for name in ("pair/pair_a.xml", "scene/scene.xml") if (parent / name).is_file()]
    if meta["root"] is not None:
        found += sorted(meta["root"].glob("scene_cache/*/pair/build-*/pair_a.xml"))
    return [(a, a.with_name("pair_b.xml") if a.with_name("pair_b.xml").is_file() else None) for a in found]


def _from_recorded_xml(a_xml: Path, b_xml: Path | None, physics, recorded, skinned: bool, dress_b: bool = False):
    from cooke.human.avatar_video import VIDEO_AVATAR
    from cooke.human.gr1_human_avatar import Gr1HumanAvatar, skinned_render_model

    size = avatar_texture_size(recorded)
    with tempfile.TemporaryDirectory() as folder:
        a_path = Path(folder) / "pair_a.xml"
        a_path.write_text(remap_arm_cache(remap_code_paths(a_xml.read_text())))
        a = mujoco.MjModel.from_xml_path(str(a_path))
        check_structure(a, physics, str(a_xml))
        b = None
        if dressed_second_person(recorded) or (dress_b and b_xml is not None):
            if b_xml is None:
                raise ValueError(f"{a_xml}: two people are dressed but pair_b.xml is missing")
            b_path = Path(folder) / "pair_b.xml"
            b_path.write_text(remap_arm_cache(remap_code_paths(b_xml.read_text())))
            b = mujoco.MjModel.from_xml_path(str(b_path))
        if skinned:
            return skinned_render_model(a, a_path, VIDEO_AVATAR, size, second=b)
        ava = Gr1HumanAvatar(a, assets=VIDEO_AVATAR, hands="human", texture_size=size)
        if b is not None:
            avb = Gr1HumanAvatar(b, assets=VIDEO_AVATAR, hands="human", texture_size=size)
            ava.parts.update(avb.parts)
            ava._robot_body_ids = set(ava.hidden_body_ids) | set(avb.hidden_body_ids)
        return ava.render_model(a_path, texture_size=size)


def _sandwich_hr(physics, skinned: bool):
    """hybrid_run.Episode.__init__: the scenario's scene and human.avatar_render_model.avatar_render_model."""
    from scripts.tools.scene_model import build_scene_model
    from cooke.robot.kitchen_robots import arm_drive, finger_drive
    from cooke.runtime.run_spec import task_paths
    from cooke.human.avatar_render_model import avatar_render_model, scenario_scene_kw
    from cooke.kitchen.scene_layout import use_layout

    arm, finger = arm_drive("yam", "real"), finger_drive("yam", "real")
    scenario, _ = task_paths("sandwich")
    model = build_scene_model(scenario, robot="yam", robot_arm=arm, robot_finger=finger)
    check_structure(model, physics, f"sandwich H+R scene {scenario.name}")
    use_layout("sandwich", scenario)
    return avatar_render_model(model, 1024, skinned=skinned, **scenario_scene_kw(scenario, "yam", arm, finger))


def _fruit_probe(physics, scenario: Path, skinned: bool):
    """yam_pick_probe.Probe (Fruit solo, stand-in and H+R): build_scene_model + scene_avatar_view."""
    from scripts.tools.scene_model import build_scene_model, scene_avatar_view
    from cooke.robot.kitchen_robots import arm_drive, finger_drive

    arm, finger = arm_drive("yam", "real"), finger_drive("yam", "real")
    model = build_scene_model(scenario, robot="yam", robot_arm=arm, robot_finger=finger)
    check_structure(model, physics, f"fruit scene {scenario.name}")
    return scene_avatar_view(scenario, robot="yam", robot_arm=arm, robot_finger=finger, skinned=skinned).model


def _fruit_pair(physics, recorded, scenario: Path, skinned: bool):
    """fruit_skewer/pair_scene.build's scene and render_model (both people dressed)."""
    from scripts.run.fruit_skewer.pair_scene import transform

    from scripts.tools.scene_model import scenario_name, scene_build_kwargs
    from cooke.human.avatar_video import VIDEO_AVATAR
    from cooke.human.gr1_end_effectors import gr1_scene_with_tools
    from cooke.human.gr1_human_avatar import Gr1HumanAvatar, skinned_render_model
    from cooke.robot.kitchen_robots import arm_drive, finger_drive
    from cooke.kitchen.scene_layout import active_base, active_layout, use_layout

    size = avatar_texture_size(recorded, 512)
    name = scenario_name(scenario)
    previous = active_base(name) or active_layout(name)
    use_layout(name, scenario)
    try:
        kw = scene_build_kwargs(scenario, "yam")
        kw["kitchen_appliances"] = True
        kw["robot_arm"], kw["robot_finger"] = arm_drive("yam", "real"), finger_drive("yam", "real")
        with (
            tempfile.TemporaryDirectory() as out,
            gr1_scene_with_tools(str(ROOT / "assets/fourier/gr1_robosuite/scene_gr1.xml"), "dex", **kw) as (path, _),
        ):
            a_path, b_path, _ = transform(Path(path), Path(out))
            a = mujoco.MjModel.from_xml_path(str(a_path))
            b = mujoco.MjModel.from_xml_path(str(b_path))
            check_structure(a, physics, f"fruit pair scene {scenario.name}")
            if skinned:
                return skinned_render_model(a, a_path, VIDEO_AVATAR, size, second=b)
            ava = Gr1HumanAvatar(a, assets=VIDEO_AVATAR, hands="human", texture_size=size)
            avb = Gr1HumanAvatar(b, assets=VIDEO_AVATAR, hands="human", texture_size=size)
            ava.parts.update(avb.parts)
            ava._robot_body_ids = set(ava.hidden_body_ids) | set(avb.hidden_body_ids)
            return ava.render_model(a_path, texture_size=size)
    finally:
        use_layout(name, previous)


def _cleanup_layouts(meta: dict) -> list[Path]:
    """The layout(s) a Cleanup run compiled: its scene cache's copy, else the layout of the ``--cleanup-config`` its
    process ran (configs/tasks/cleanup/runner_defaults.json, e.g. cleanup_v11 for the H+R runs), else cleanup_common's default."""
    cached = sorted(meta["root"].glob("scene_cache/*/layout.yaml")) if meta["root"] is not None else []
    if cached:
        return cached
    seed = meta["seed_dir"]
    if seed is not None and (seed / "process.json").is_file():
        argv = _find_key(json.loads((seed / "process.json").read_text()), "argv") or []
        if "--cleanup-config" in argv[:-1]:
            config = ROOT / "configs/tasks/cleanup/solo.yaml"
            layout = yaml.safe_load(config.read_text())["task"]["scene"]
            if layout:
                return [ROOT / layout]
    sys.path.insert(0, str(ROOT / "scripts/run/cleanup"))
    import cleanup_common as cc

    return [Path(cc.DEFAULT_LAYOUT)]


def _cleanup_solo(physics, layout: Path, skinned: bool):
    """gr1_pick_probe.build_model's scene and avatar render copy (Cleanup solo and H+R: scene_avatar.mjb)."""
    sys.path.insert(0, str(ROOT / "scripts/run"))
    import gr1_pick_probe as gp

    from cooke.human.avatar_video import avatar_render_model
    from cooke.human.gr1_end_effectors import gr1_scene_with_tools
    from cooke.kitchen.scene_layout import read_layout, use_layout

    config = read_layout(layout)
    name = config.get("name", "sandwich")
    use_layout(name, layout)
    with gr1_scene_with_tools(
        str(gp.GR1_SCENE),
        "dex",
        scenario=name,
        kitchen_layout=gp.LAYOUT_DIR / config["layout"],
        kitchen_robot=(config.get("kitchen") or {}).get("arm"),
        gr1_base="mobile",
    ) as (path, _):
        model = mujoco.MjModel.from_xml_path(path)
        check_structure(model, physics, f"cleanup scene {layout}")
        return avatar_render_model(model, path, skinned=skinned)


def presentation_model(
    folder: Path, physics: mujoco.MjModel, recorded: mujoco.MjModel, *, skinned: bool = True
) -> mujoco.MjModel:
    """The avatar render copy of the recorded episode ``folder`` rebuilt from its scene: skinned (default) or, with
    ``skinned=False``, the rigid parts the run itself recorded (to check the rebuild against ``render.mjb``).
    Raises ValueError when the run's scene cannot be rebuilt to match the recording."""
    meta = run_metadata(Path(folder))
    errors = []
    for a_xml, b_xml in recorded_scene_xml(Path(folder), meta):
        try:
            dress_b = meta["task"] == "smores" and a_xml.parent.name == "pair"
            return _from_recorded_xml(a_xml, b_xml, physics, recorded, skinned, dress_b)
        except ValueError as error:
            errors.append(str(error))
    task, condition = meta["task"] or "sandwich", meta["condition"]
    try:
        if task == "cleanup":
            for layout in _cleanup_layouts(meta):
                try:
                    return _cleanup_solo(physics, layout, skinned)
                except ValueError as error:
                    errors.append(str(error))
        elif task == "fruit-skewer" and condition == "pair":
            return _fruit_pair(physics, recorded, fruit_scenario(meta), skinned)
        elif task == "fruit-skewer":
            return _fruit_probe(physics, fruit_scenario(meta), skinned)
        elif task == "sandwich" and condition == "collab":
            return _sandwich_hr(physics, skinned)
        else:
            errors.append(f"no scene builder for task {task!r}, condition {condition!r}")
    except ValueError as error:
        errors.append(str(error))
    raise ValueError(f"no skinned avatar for {folder}: " + "; ".join(errors))
