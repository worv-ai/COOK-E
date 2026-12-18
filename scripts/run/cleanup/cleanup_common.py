"""Shared pieces of the Kitchen Cleanup runners: compile the scene, load it at its home keyframe, settle it.

The scene is compiled from the layout (``configs/tasks/cleanup/scene.yaml``) the way the kitchen
compiler builds it (gr1_pick_probe.build_model: the GR1 with dexterous hands on its mobile base, the dual YAM rig
of the layout, every prop), from this checkout's assets only (no frozen scene XML, no personal paths). The compiled
model is cached per layout content in ``<cache>/<sha>/scene.mjb``.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for p in (REPO, REPO / "scripts/run"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

if os.environ.get("LIBGL_ALWAYS_SOFTWARE") and "MUJOCO_EGL_DEVICE_ID" not in os.environ:
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    try:
        from mujoco.egl import egl_ext as _EGL  # noqa: E402

        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(len(_EGL.eglQueryDevicesEXT()) - 1)
    except Exception:  # noqa: BLE001  no EGL at all: rendering stays unavailable, the rest works
        pass

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from cooke.kitchen.scene_layout import read_layout
from cooke.runtime import shared_physics  # noqa: E402  one physics setting for every task
from cooke.runtime.physics_guard import PhysicsFailure, PhysicsGuard  # noqa: E402,F401

DEFAULT_LAYOUT = REPO / "configs/tasks/cleanup/scene.yaml"
TICK = shared_physics.CONTROL_DT


def cache_root() -> Path:
    return Path(os.environ.get("CLEANUP_SCENE_CACHE", REPO / "logs/cleanup/scene_cache"))


def _custom_assets_digest() -> str:
    """A digest of the procedural props' models (assets/custom_objects/*/*/model.xml): a prop rebuilt (a dustpan's
    friction, a cup's size) makes a new compiled scene, as an edited layout does."""
    h = hashlib.sha256()
    for f in sorted((REPO / "assets/custom_objects").glob("*/*/model.xml")):
        h.update(f.read_bytes())
    return h.hexdigest()


def compile_scene(layout: Path = DEFAULT_LAYOUT, cache: Path | None = None, avatar: bool = True) -> Path:
    """The compiled scene (.mjb) for ``layout``, built once per layout content; with ``avatar`` also its render copy
    wearing the textured human (``scene_avatar.mjb``: the rule for every video showing the GR1 human)."""
    import gr1_pick_probe as gp

    layout = Path(layout).resolve()
    text = yaml.safe_dump(read_layout(layout), sort_keys=False)
    stamp = text + str(gp.GR1_SCENE) + str(gp.LAYOUT_DIR) + _custom_assets_digest()
    key = hashlib.sha256(stamp.encode()).hexdigest()[:16]
    out = (cache or cache_root()) / key
    mjb = out / "scene.mjb"
    if mjb.exists() and (not avatar or (out / "scene_avatar.mjb").exists()):
        return mjb
    tmp = out / f"build-{os.getpid()}"
    tmp.mkdir(parents=True, exist_ok=True)
    gp.build_model(layout, tmp, avatar=avatar)
    for name in ("scene_avatar.mjb", "scene.mjb"):
        if (tmp / name).exists():
            os.replace(tmp / name, out / name)
    tmp.rmdir()
    (out / "layout.yaml").write_text(text)
    return mjb


def compile_pair_scene(layout: Path = DEFAULT_LAYOUT, cache: Path | None = None) -> Path:
    """The two-person scene for ``layout`` (Phase 5), built once per layout content into ``<cache>/<sha>/pair/``:
    two_human/pair_scene.build on the same compiled scene (the robot rig taken out, the table's far end trimmed at
    PAIR_TABLE_EDGE, a second GR1 ``other__base`` standing across the table, mirrored about its middle and facing the
    first). ``pair_a.mjb`` is that world, ``pair_b.mjb`` the same model with the two people's names swapped (each
    executor sees itself as ``base``), ``pair_avatar.mjb`` its render copy with both people wearing the textured
    human. Physics: the shared setting (shared_physics), applied by load_pair_scene. Returns the directory."""
    import xml.etree.ElementTree as ET

    import gr1_pick_probe as gp

    sys.path.insert(0, str(REPO / "scripts/run/two_human"))
    from pair_scene import build

    from cooke.human.avatar_video import VIDEO_AVATAR
    from cooke.human.gr1_end_effectors import gr1_scene_with_tools
    from cooke.human.gr1_human_avatar import Gr1HumanAvatar
    from cooke.kitchen.scene_layout import use_layout

    layout = Path(layout).resolve()
    solo = compile_scene(layout, cache)
    out = solo.parent / "pair"
    names = ("pair_a.mjb", "pair_b.mjb", "pair_avatar.mjb")
    if all((out / n).exists() for n in names):
        return out
    tmp = out / f"build-{os.getpid()}"
    tmp.mkdir(parents=True, exist_ok=True)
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
        _, _, d = build(Path(path), tmp, people=2, scene_config=config)
    models = []
    for suffix in ("a", "b"):
        xml = tmp / f"pair_{suffix}.xml"
        tree = ET.parse(xml)
        keys = ET.SubElement(tree.getroot(), "keyframe")
        ET.SubElement(
            keys,
            "key",
            name="home",
            qpos=" ".join(f"{x:.12g}" for x in d.qpos),
            ctrl=" ".join(f"{x:.12g}" for x in d.ctrl),
        )
        tree.write(xml)
        models.append(mujoco.MjModel.from_xml_path(str(xml)))
    a, b = models
    ava = Gr1HumanAvatar(a, assets=VIDEO_AVATAR, hands="human")
    avb = Gr1HumanAvatar(b, assets=VIDEO_AVATAR, hands="human")
    ava.parts.update(avb.parts)
    ava._robot_body_ids = set(ava.hidden_body_ids) | set(avb.hidden_body_ids)
    mujoco.mj_saveModel(ava.render_model(tmp / "pair_a.xml", texture_size=1024), str(tmp / "pair_avatar.mjb"), None)
    mujoco.mj_saveModel(a, str(tmp / "pair_a.mjb"), None)
    mujoco.mj_saveModel(b, str(tmp / "pair_b.mjb"), None)
    for n in (*names, "stance.json"):
        os.replace(tmp / n, out / n)
    return out


def load_pair_scene(pair_dir: Path, layout: Path = DEFAULT_LAYOUT, waist_stiffness: float = 8.0):
    """(model_a, model_b, data, objects): the two-person scene at its home keyframe; one MjData shared by both views
    (same ids, same physics; the actuator gains made equal as pair_run does)."""
    from cooke.human.gr1_mobile_base import stiffen_waist
    from cooke.kitchen.scene_layout import use_layout

    use_layout("sandwich", Path(layout))
    a = mujoco.MjModel.from_binary_path(str(Path(pair_dir) / "pair_a.mjb"))
    b = mujoco.MjModel.from_binary_path(str(Path(pair_dir) / "pair_b.mjb"))
    shared_physics.apply(b, shared_physics.apply(a))
    for m in (a, b):
        stiffen_waist(m, waist_stiffness)
    for u in range(a.nu):
        if a.actuator(u).name.startswith("other__"):
            a.actuator_gainprm[u] = b.actuator_gainprm[u]
            a.actuator_biasprm[u] = b.actuator_biasprm[u]
    b.actuator_gainprm[:] = a.actuator_gainprm
    b.actuator_biasprm[:] = a.actuator_biasprm
    data = mujoco.MjData(a)
    mujoco.mj_resetDataKeyframe(a, data, a.key("home").id)
    mujoco.mj_forward(a, data)
    objects = read_layout(layout)["objects"]
    return a, b, data, objects


def load_scene(compiled: Path, layout: Path = DEFAULT_LAYOUT, waist_stiffness: float = 8.0):
    """(model, data, objects): the compiled scene at its home keyframe, the layout's objects section active."""
    from cooke.human.gr1_mobile_base import stiffen_waist
    from cooke.kitchen.scene_layout import use_layout

    use_layout("sandwich", Path(layout))
    model = mujoco.MjModel.from_binary_path(str(compiled))
    shared_physics.apply(model)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    stiffen_waist(model, waist_stiffness)
    objects = read_layout(layout)["objects"]
    return model, data, objects


CRUMB_JITTER_M = 0.0
CRUMB_GAP_M = 0.022


TEST_CRUMB_JITTER_M = float(os.environ.get("CLEANUP_TEST_CRUMB_JITTER_M", "0") or 0)
TEST_TOOL_JITTER = [float(v) for v in os.environ.get("CLEANUP_TEST_TOOL_JITTER", "").split(",") if v.strip()]


def jitter_tools(model, data, engine, seed) -> dict:
    """(tests only, CLEANUP_TEST_TOOL_JITTER) each tool of the spec moved and turned from its layout pose."""
    if len(TEST_TOOL_JITTER) < 2 or seed is None:
        return {}
    radius, deg = TEST_TOOL_JITTER[0], TEST_TOOL_JITTER[1]
    rng = np.random.default_rng([int(seed), 0x70])
    moved = {}
    for t in sorted(engine.spec["tools"]):
        body = engine.records[t]["body"]
        root = int(model.body_rootid[body])
        if model.body_jntnum[root] < 1:
            continue
        adr = model.jnt_qposadr[model.body_jntadr[root]]
        r, a = radius * np.sqrt(rng.random()), 2 * np.pi * rng.random()
        dx, dy = r * np.cos(a), r * np.sin(a)
        dx = -abs(dx)
        yaw = np.radians(deg) * (2 * rng.random() - 1)
        data.qpos[adr:adr + 2] += (dx, dy)
        qz = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, qz, data.qpos[adr + 3:adr + 7].copy())
        data.qpos[adr + 3:adr + 7] = q
        moved[t] = [round(float(dx), 4), round(float(dy), 4), round(float(np.degrees(yaw)), 2)]
    mujoco.mj_forward(model, data)
    print(json.dumps(dict(test_tool_jitter=TEST_TOOL_JITTER, seed=int(seed), moved=moved)), flush=True)
    return moved


def jitter_crumbs(model, data, engine, seed, radius: float = CRUMB_JITTER_M) -> dict:
    """Move each crumb's free joint by a uniform draw in a disc of ``radius`` around its layout place, keeping it in its
    zone and CRUMB_GAP_M from the others (a draw that fails either is drawn again, at most 20 times, else the crumb
    stays). Call before ``settle`` and ``engine.capture_start``. Returns {crumb: [dx, dy]} for the run's record.
    (Tests only: CLEANUP_TEST_CRUMB_JITTER_M sets the radius, CLEANUP_TEST_TOOL_JITTER also moves the tools.)"""
    jitter_tools(model, data, engine, seed)
    radius = TEST_CRUMB_JITTER_M or radius
    if not radius or seed is None:
        return {}
    rng = np.random.default_rng([int(seed), 0xC1])
    names = engine.crumb_names
    pos = {c: data.xpos[engine.records[c]["body"]].copy() for c in names}
    moved = {}
    for c in names:
        zone = engine._zone_of(pos[c])
        for _ in range(20):
            r, a = radius * np.sqrt(rng.random()), 2 * np.pi * rng.random()
            p = pos[c] + np.array([r * np.cos(a), r * np.sin(a), 0.0])
            if engine._zone_of(p) == zone and all(
                    np.linalg.norm((p - pos[o])[:2]) >= CRUMB_GAP_M for o in names if o != c):  # fmt: skip
                break
        else:
            continue
        body = engine.records[c]["body"]
        adr = model.jnt_qposadr[model.body_jntadr[body]]
        data.qpos[adr:adr + 2] += (p - pos[c])[:2]
        moved[c] = [round(float(p[0] - pos[c][0]), 4), round(float(p[1] - pos[c][1]), 4)]
        pos[c] = p
    mujoco.mj_forward(model, data)
    print(json.dumps(dict(crumb_jitter_m=radius, seed=int(seed), moved=moved)), flush=True)
    return moved


def settle(model, data, seconds: float = 1.0, observers=()):
    """Hold every actuator at the home pose for ``seconds``, stepping the observers each control tick."""
    from cooke.utils.mujoco_utils import calc_mujoco_ctrl_from_qpos

    home = data.qpos.copy()
    sub = max(1, round(TICK / model.opt.timestep))
    guard = PhysicsGuard(model, data, label="settle")
    for _ in range(int(round(seconds / TICK))):
        data.ctrl[:] = calc_mujoco_ctrl_from_qpos(model, home)
        guard.step(sub)
        for obs in observers:
            obs(TICK)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(obj), indent=1, sort_keys=False))


class FactLog:
    """``facts.jsonl``: every change of the full observed fact set (cleanup.rules.observed_facts, all predicates, not
    only the goal's) as diffs, one line ``{"t": episode s, "add": [...], "del": [...]}`` per control tick that changed
    anything; the first line carries the whole start set. Cheap: the runners compute the facts every tick anyway for
    the goal check, and most ticks change nothing. The offline scorer (cleanup_score.py) reads it for the exact
    precondition predicates the other logs lack (cleared(zone), spot_clear(stain), has_leftovers, loaded, ...)."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = path.open("w", buffering=1)
        self.prev: frozenset | None = None
        self.lines = 0

    @staticmethod
    def text(fact) -> str:
        return " ".join(str(x) for x in fact)

    def update(self, t: float, facts) -> bool:
        """Write the diff from the last call (the whole set the first time); True when a line was written."""
        now = frozenset(facts)
        if self.prev is None:
            add, remove = now, frozenset()
        else:
            add, remove = now - self.prev, self.prev - now
        self.prev = now
        if not add and not remove and self.lines:
            return False
        row = {"t": round(float(t), 3), "add": sorted(map(self.text, add)), "del": sorted(map(self.text, remove))}
        self.handle.write(json.dumps(row) + "\n")
        self.lines += 1
        return True

    def close(self) -> None:
        try:
            self.handle.close()
        except OSError:
            pass


def stance_of(skills):
    """``cleanup.agent.reach_check``'s ``stance``: (home, now) of the person's base in world xy, as his home stance
    and his stance now put it (natural_human NaturalMotion.base_q: the stances are kept in the person's own frame,
    whose axes are not the world's; subtracted as they were, a 0.2 m side step read as 0.2 m forward and every task
    was "out of reach" in a campaign's first run), or (None, None) without the natural motion layer."""

    def stance():
        natural = getattr(skills.human, "natural", None)
        if natural is None:
            return None, None
        return natural.base_q(natural.home)[:2], natural.base_q(natural.stance())[:2]

    return stance


def passing_items(spec: dict) -> list[str]:
    """What passes through movable objects while a person holds it (install_contact_policy's ``tools``): the cleaning
    tools, the cutlery he carries to the cup, the knives and the plates he lays on the tray (a proxy for his care: held
    by the kinematic weld, a utensil or the spreader that grazed the cup or the utensils in it pushed them with any
    force, 4-18 cm; the side plate taken off its stack threw the hot sauce beside it 23 cm, in a solo
    run). Safe because he lets go of them clear of everything (cutlery_steps' clear_release; let go
    overlapping the cup's wall, a fork was thrown out with what was around it). The robot's are never
    let through. Bowls and the leftovers carried in them too: a bowl tipped over the far bin bumped it 1.5 cm every
    solo run, and one carried to the robot's tray tipped the 3 kg utensil cup over, its fork onto the
    floor (in a two-person run)."""
    flat = [n for n, o in spec["objects"].items()
            if o["class"] in ("utensil", "kitchen_tool", "plate", "bowl", "leftover")]  # fmt: skip
    from cooke.kitchen.effects.cleanup import real_sweep

    if real_sweep(spec):
        return flat
    return [*spec["tools"], *flat]


def install_contact_policy(model, executors, exclude=(), tools=(), robot_root=None) -> dict:
    """two_human/pair_run.py's solo/pair policy: an actor collides only with the objects it holds (and a skill's
    declared ``contact_targets``); object-object support and actor-actor contacts are unchanged. ``exclude``: (geoms,
    geoms) pairs whose contacts an effect replaces (cleanup_effects.CleanupEffects.excluded_contacts: broom-crumb).
    ``tools``: cleaning tools that, while held, pass through every movable object (a proxy: the sweep and wipe
    effects do their work; solo r14, the broom turned for a push into the dustpan swept the dish tray beside it 36 cm
    and threw its bowls and the knife off the table). ``robot_root`` (the Human-Robot runner: "robot_rig"): that body's
    subtree is an actor too, with an index past the people's, so the person's body and the robot's collide (an
    actor-actor contact) while the robot's contacts with everything else stay unchanged; None (default): the robot's
    geoms are ordinary non-actor geometry, which the person's body passes through, as before. One global MuJoCo
    contact filter per process."""
    side_a = np.zeros(model.ngeom, dtype=np.int64)
    side_b = np.zeros(model.ngeom, dtype=np.int64)
    for k, (a, b) in enumerate(exclude):
        side_a[list(a)] |= 1 << k
        side_b[list(b)] |= 1 << k
    actor_for_geom = np.full(model.ngeom, -1, dtype=int)
    roots = {"base": 0, "other__base": 1}
    robot_actor = None
    if robot_root is not None:
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, robot_root) < 0:
            raise ValueError(f"robot_root {robot_root!r}: no such body in the scene")
        robot_actor = max(len(executors), len(roots))
        roots[robot_root] = robot_actor
    for g in range(model.ngeom):
        body = int(model.geom_bodyid[g])
        while body:
            name = model.body(body).name
            if name in roots:
                actor_for_geom[g] = roots[name]
                break
            body = int(model.body_parentid[body])
    movable = np.zeros(model.ngeom, dtype=bool)
    for g in range(model.ngeom):
        body = int(model.geom_bodyid[g])
        crumb = False
        while body and not movable[g]:
            crumb = crumb or "crumb_" in model.body(body).name
            adr, num = model.body_jntadr[body], model.body_jntnum[body]
            movable[g] = any(model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE for j in range(adr, adr + num))
            body = int(model.body_parentid[body])
        movable[g] = movable[g] and not crumb
    tools = set(tools)
    item_for_geom: list = [None] * model.ngeom
    for skills in executors:
        for label, geoms in skills.human.item_geoms.items():
            for g in geoms:
                item_for_geom[int(g)] = label

    def contact_filter(m, d, g1, g2):
        if m is not model:
            return 0
        if (side_a[g1] & side_b[g2]) or (side_a[g2] & side_b[g1]):
            return 1
        a1, a2 = actor_for_geom[g1], actor_for_geom[g2]
        if a1 < 0 and a2 < 0 and tools:
            for tool_g, other in ((g1, g2), (g2, g1)):
                label = item_for_geom[tool_g]
                if label in tools and movable[other] and any(label in e.human.attached for e in executors):
                    return 1
        if (a1 < 0) == (a2 < 0):
            return 0
        actor, obj = (a1, g2) if a1 >= 0 else (a2, g1)
        if actor >= len(executors):
            return 0
        return int(item_for_geom[obj] not in executors[actor].human.attached)

    mujoco.set_mjcb_contactfilter(contact_filter)
    info = dict(mode="human_unheld_contacts_off", held_source="skill executor attached map",
                actor_geoms=[int((actor_for_geom == i).sum()) for i in range(len(executors))],
                preserved=["object-object support", "actor-actor", "held item contacts"],
                disabled="each actor versus all non-actor geometry except its attached objects",
                replaced_by_effects=[[len(a), len(b)] for a, b in exclude],
                held_tools_pass_movable=sorted(tools))  # fmt: skip
    if robot_actor is not None:
        info.update(robot_root=robot_root, robot_actor=robot_actor,
                    robot_geoms=int((actor_for_geom == robot_actor).sum()),
                    person_robot="physical: kept (actor-actor); the robot's other contacts unchanged")  # fmt: skip
    return info


def ffmpeg() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return os.environ.get("FFMPEG", "ffmpeg")


def video_writer(model, path: Path, width: int = 960, height: int = 540, fps: int = 12, camera=None, avatar=None,
                 top_inset: bool = True):  # fmt: skip
    """(renderer, frames(data, caption)): an overview video with a small top view in its corner; ``frames(None,
    None)`` closes it. Frames are taken at ``fps`` of simulation time (calls in between are skipped). ``avatar``: the
    compiled scene's ``scene_avatar.mjb``; when it exists the GR1 is rendered as the textured human (avatar_video)."""
    import subprocess

    from PIL import Image, ImageDraw

    view = None
    render_model = model
    if avatar is not None and Path(avatar).exists():
        from cooke.human.avatar_video import AvatarView

        render_model = mujoco.MjModel.from_binary_path(str(avatar))
        view = AvatarView(model, render_model)
    render_model.vis.global_.offwidth = max(render_model.vis.global_.offwidth, width)
    render_model.vis.global_.offheight = max(render_model.vis.global_.offheight, height)
    renderer = mujoco.Renderer(render_model, height, width)
    small = mujoco.Renderer(render_model, 216, 288) if top_inset else None
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [0, 1, 1, 0, 0, 0]
    cam = mujoco.MjvCamera()
    lookat, dist, az, el = camera or ((0.58, 0.0, 0.0), 1.45, 200.0, -48.0)
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = dist, az, el
    top = mujoco.MjvCamera()
    top.lookat[:] = (0.55, 0.0, 0.0)
    top.distance, top.azimuth, top.elevation = 1.25, 180.0, -89.0
    path.parent.mkdir(parents=True, exist_ok=True)
    pipe = subprocess.Popen(
        [ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
         "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24",
         "-movflags", "frag_keyframe+empty_moov", str(path)],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    state = dict(next=None)

    def frames(data, caption):
        if data is None:
            pipe.stdin.close()
            pipe.wait()
            renderer.close()
            if small is not None:
                small.close()
            return
        t = float(data.time)
        if state["next"] is not None and t < state["next"]:
            return
        state["next"] = t + 1.0 / fps
        shown = view.sync(data) if view is not None else data
        renderer.update_scene(shown, cam, opt)
        img = Image.fromarray(renderer.render())
        if small is not None:
            small.update_scene(shown, top, opt)
            img.paste(Image.fromarray(small.render()), (width - 288 - 6, height - 216 - 6))
        if caption:
            draw = ImageDraw.Draw(img)
            draw.rectangle([0, 0, width, 22], fill=(0, 0, 0))
            draw.text((6, 4), caption[:150], fill=(255, 255, 255))
        pipe.stdin.write(np.asarray(img).tobytes())

    return renderer, frames
