"""The one- and two-person runner: one or two simulated people choosing State Engine candidates (or Qwen choices) in
a measured physical rollout. It runs the Sandwich and Canapé solo and pair references, and with ``CANAPE_COLLAB=1``
the Canapé collaboration episode (scripts/run/canape). Its own sources and the person modules it runs are copied into
the run folder; a missing one stops the run."""

from pathlib import Path
import math
import json, os, time, subprocess, random
import mujoco, numpy as np, yaml
from PIL import Image, ImageDraw, ImageFont
from pair_scene import build
from cooke.human import human_skills as sk
from cooke.human import bowl_skill_motion
from cooke.human import bowl_pinch
from cooke.tasks.sandwich.state import StateEngine
from cooke.kitchen.fixture_functions import FixtureFunctions
from cooke.runtime import wall_clock
from cooke.kitchen.effects.pouring import PourRuleBase
from cooke.kitchen.scene_layout import read_layout, use_layout
from cooke.human.human_agent import HumanAgent
from cooke.runtime.episode_runtime import Recorder
from cooke.runtime.run_spec import task_paths
from cooke.runtime.physics_threads import configure as configure_physics_threads
from cooke.runtime.run_env import ffmpeg_exe, runtime_root
from cooke.runtime.physics_guard import PhysicsFailure, PhysicsGuard

SEED = int(os.environ.get("BENCHMARK_SEED", "0"))
random.seed(SEED)
np.random.seed(SEED)

PEOPLE = int(os.environ.get("PEOPLE", "2"))
assert PEOPLE in (1, 2)
SHARED_PNP = os.environ.get("COOKE_PNP_SHARED") == "1"
CHOICE_MODE = os.environ.get("HUMAN_CHOICE_MODE", "exceptions")
assert CHOICE_MODE in ("engine", "exceptions", "all")
ENGINE_ONLY = CHOICE_MODE == "engine"
IDLE_CAP_S = float(os.environ.get("PAIR_IDLE_CAP_S", "0"))
if not np.isfinite(IDLE_CAP_S) or IDLE_CAP_S < 0:
    raise ValueError("PAIR_IDLE_CAP_S must be finite and nonnegative")
from cooke.human import contact_rules

QWEN_ALL = CHOICE_MODE == "all"
SKILL_PRIORITY = tuple(filter(None, os.environ.get("PAIR_SKILL_PRIORITY", "").split(",")))
TASK_TIMES = None
TIME_SOURCE = None
if os.environ.get("PAIR_TASK_TIMES"):
    TIME_SOURCE = yaml.safe_load(Path(os.environ["PAIR_TASK_TIMES"]).read_text())
    if TIME_SOURCE.get("version") != 1 or not TIME_SOURCE.get("durations_s"):
        raise ValueError("task_times requires version 1 and nonempty durations_s")
    TASK_TIMES = TIME_SOURCE["durations_s"]
    if any(
        isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0
        for v in TASK_TIMES.values()
    ):
        raise ValueError("task durations must be positive finite seconds")
if QWEN_ALL and (SKILL_PRIORITY or TASK_TIMES):
    raise ValueError("Skill priority compares StateEngine schedules, not Qwen all-choice runs")
PLAN_SOURCE = None
DISPATCH = None
if os.environ.get("PAIR_PLAN"):
    if not ENGINE_ONLY:
        raise ValueError("Temporal plans require engine-only selection")
    from cooke.state_engine.execution.plan_dispatch import PlanDispatch

    PLAN_SOURCE = yaml.safe_load(Path(os.environ["PAIR_PLAN"]).read_text())
    DISPATCH = PlanDispatch(PLAN_SOURCE)
    if any(row["actor"] not in {None, *map(str, range(PEOPLE))} for row in DISPATCH.rows.values()):
        raise ValueError("Plan refers to an actor absent from this episode")
HERE = Path(__file__).parent
SCENE_XML = os.environ.get("PAIR_SCENE_XML")
FONT = os.environ.get("PAIR_FONT") or str(runtime_root() / "assets/Pretendard-Regular.otf")
OUT = Path(os.environ.get("PAIR_OUTPUT_ROOT", str(HERE))) / ("run-" + os.environ.get("SLURM_JOB_ID", "local"))
OUT.mkdir(parents=True, exist_ok=True)
if DISPATCH is not None:
    (OUT / "execution_plan.json").write_text(json.dumps(dict(source=PLAN_SOURCE, solution=DISPATCH.solution), indent=2))
profiler = None
if os.environ.get("PAIR_PROFILE") == "1":
    import atexit
    import cProfile

    profiler = cProfile.Profile()
    profiler.enable()

    def save_profile():
        profiler.dump_stats(str(OUT / "runtime.pstats"))
        profiler.enable()

    atexit.register(save_profile)
profile_next = time.monotonic() + 60
import shutil

from cooke.human.gr1_pick_place import rest_pose
from cooke.human import human_retarget

CODE = Path(sk.__file__).resolve().parents[1]
CANAPE_MODULES = ("skills", "rules", "schedule", "reaching", "held_slice_path", "continuous_slice", "gravity_ff",
                  "native_food_drop", "predicted_food_place")
SOURCE_COPIES = {
    "pair_run.py": HERE / "pair_run.py",
    "pair_scene.py": HERE / "pair_scene.py",
    "clearance_audit.py": HERE / "clearance_audit.py",
    "human_skills.py": Path(sk.__file__),
    "skill_geometry.py": CODE / "human/skill_geometry.py",
    "skill_phases.py": CODE / "human/skill_phases.py",
    "sandwich_skills.py": CODE / "tasks/sandwich/skills.py",
    "human_schedule.py": CODE / "human/human_schedule.py",
    "rest_pose.py": Path(rest_pose.__file__),
    "bowl_skill_motion.py": Path(bowl_skill_motion.__file__),
    "bowl_pinch.py": Path(bowl_pinch.__file__),
    "scripted_human.py": Path(sk.sh.__file__),
    "natural_human.py": CODE / "human/natural_human.py",
    "human_retarget.py": Path(human_retarget.__file__),
    "food_support.py": CODE / "evaluation/food_support.py",
    "layer_anchor.py": HERE.parent / "canape/layer_anchor.py",
    **{f"canape_{name}.py": CODE / f"tasks/canape/{name}.py" for name in CANAPE_MODULES},
}
missing = sorted(str(path) for path in SOURCE_COPIES.values() if not path.is_file())
if missing:
    raise FileNotFoundError("source files copied into the run folder are missing: " + ", ".join(missing))
for name, path in SOURCE_COPIES.items():
    shutil.copy2(path, OUT / name)
scene_path, recipe_path = task_paths()
if SCENE_XML:
    scene_path, recipe_path = Path(os.environ["PAIR_SCENARIO"]), Path(os.environ["PAIR_SCRIPT"])
SCENARIO, SCRIPT = scene_path, recipe_path
scene_config = read_layout(scene_path)
use_layout("sandwich", scene_path)
COLLAB = os.environ.get("CANAPE_COLLAB") == "1"
PAIR_QWEN = COLLAB and os.environ.get("CANAPE_COLLAB_PARTNER") == "person"
if COLLAB and (PEOPLE != (2 if PAIR_QWEN else 1) or not QWEN_ALL):
    raise ValueError("Canape collaboration requires one Qwen-all human and the scene's robot, or two Qwen-all humans")
if SCENE_XML:
    base_xml = Path(SCENE_XML)
else:
    from scripts.tools.scene_model import build_scene_model

    base_model = build_scene_model(scene_path, robot="yam")
    base_xml = OUT / "scene/base.xml"
    base_xml.parent.mkdir(parents=True, exist_ok=True)
    mujoco.mj_saveLastXML(str(base_xml), base_model)
a, b, d = build(base_xml, OUT / "scene", people=PEOPLE, keep_robot=COLLAB and not PAIR_QWEN, scene_config=scene_config)
from cooke.evaluation import metric_checks as mc

physics_threading = configure_physics_threads(d, int(os.environ.get("PAIR_PHYSICS_THREADS", "0")))
if os.environ.get("COOKE_ORIGINAL_PNP_OUTPUT"):
    if PEOPLE > 1 and not SHARED_PNP:
        raise ValueError("Two-human PnP requires the shared actor executor")
    if SHARED_PNP and os.environ.get("COOKE_ORIGINAL_PNP_DIRECT") == "1":
        raise ValueError("Whole-world PnP transitions cannot run concurrently")
    import xml.etree.ElementTree as ET

    models = []
    for suffix in ("a", "b"):
        scene_xml = OUT / f"scene/pair_{suffix}.xml"
        xml = ET.parse(scene_xml)
        keys = ET.SubElement(xml.getroot(), "keyframe")
        ET.SubElement(keys, "key", name="home", qpos=" ".join(map(str, d.qpos)))
        xml.write(scene_xml)
        models.append(mujoco.MjModel.from_xml_path(str(scene_xml)))
    a, b = models
    new_data = mujoco.MjData(a)
    mujoco.mj_copyData(new_data, a, d)
    d = new_data
    os.environ["COOKE_ORIGINAL_PNP_OUTPUT"] = str(OUT / "original_pnp")
a.vis.global_.offwidth = 1280
a.vis.global_.offheight = 720
from cooke.runtime import shared_physics  # noqa: E402  one physics setting for every task

PHYSICS = shared_physics.apply(a)
shared_physics.apply(b, PHYSICS)
PHYSICS_SUBSTEPS = shared_physics.substeps(0.01, PHYSICS)
physics_threading = configure_physics_threads(d, int(os.environ.get("PAIR_PHYSICS_THREADS", "0")))
for m in (a, b):
    from cooke.human.gr1_mobile_base import stiffen_waist

    stiffen_waist(m, 8)
for u in range(a.nu):
    if a.actuator(u).name.startswith("other__"):
        a.actuator_gainprm[u] = b.actuator_gainprm[u]
        a.actuator_biasprm[u] = b.actuator_biasprm[u]
b.actuator_gainprm[:] = a.actuator_gainprm
b.actuator_biasprm[:] = a.actuator_biasprm
spec = scene_config["objects"]
script = yaml.safe_load(recipe_path.read_text())
if SCENE_XML and script.get("task_dir"):
    os.environ["COOKE_TASK_DIR"] = str(script["task_dir"])
SCHEDULE_ORDER = tuple(filter(None, os.environ.get("PAIR_SCHEDULE_ORDER", "").split(",")))
if SCHEDULE_ORDER:
    from cooke.tasks.state_rules import family, task_documents

    task_doc = task_documents()[0]
    if family() != "sandwich" or not ENGINE_ONLY or DISPATCH is not None:
        raise ValueError("PAIR_SCHEDULE_ORDER applies to the Sandwich State Engine solo reference only")
    if sorted(SCHEDULE_ORDER) != sorted(task_doc["schedule_order"]):
        raise ValueError(f"PAIR_SCHEDULE_ORDER must reorder {task_doc['schedule_order']}, not change it")
    task_doc["schedule_order"] = list(SCHEDULE_ORDER)
e = StateEngine(a, d, recipe_path, objects=spec)
e.preference_enabled = False
e.set_profile(script["profile"])
e.served_cfg = {**e.served_cfg, "robot_says_done": False}
ff = FixtureFunctions.from_model(a, d)
e.set_fixtures(ff)
pickplace_anchor = None
if os.environ.get("CANAPE_PICKPLACE_LAYER_ANCHOR") in ("1", "2", "3", "4", "5", "6", "7"):
    raise ValueError("CANAPE_PICKPLACE_LAYER_ANCHOR must be 8")
if os.environ.get("CANAPE_PICKPLACE_LAYER_ANCHOR") == "8":
    task_doc = yaml.safe_load((Path(script["task_dir"]) / "task.yaml").read_text())
    if task_doc.get("variant") != "pickplace_cheese_and_garnish":
        raise ValueError("Pick-place layer anchor is only for the new canape recipe")
    pickplace_anchor = globals()["canape_anchor_factory"](a, d, task_doc)
if os.environ.get("PAIR_CANAPE_ATOMIC"):
    raise ValueError("PAIR_CANAPE_ATOMIC: the single-skill atomic harness is not part of this release")
pour = None if e.canape_cfg is not None else PourRuleBase.for_sandwich(a, d)
dt = 0.01


def physics_steps_for_tick(tick, physics_dt, control_dt=0.01):
    """Distribute whole physics steps without rounding away control time."""
    return math.ceil((tick + 1) * control_dt / physics_dt - 1e-9) - math.ceil(tick * control_dt / physics_dt - 1e-9)


physics_guard = PhysicsGuard(a, d, out=OUT, label="settle")
for control_tick in range(50):
    sub = physics_steps_for_tick(control_tick, a.opt.timestep, dt)
    physics_guard.step(sub)
    ff.step(sub * a.opt.timestep)
    if pour is not None:
        pour.update(sub * a.opt.timestep)
    e.observe()
    if pickplace_anchor is not None:
        pickplace_anchor.observe(e.state)
control_tick = 50
tick_dt = dt
physics_time_by_dt = {}
t0 = float(d.time)
physics_guard.time_origin_s, physics_guard.label = t0, "episode"
humans = []
contact_policy = contact_rules.ContactPolicy(a, (b,))
for actor, m in enumerate((a, b)[:PEOPLE]):
    s = sk.HumanTaskExecutor(m, d, e, spec, fixtures=ff, contact_policy=contact_policy, actor_id=actor)
    controlled = sk.sh._subtree(m, m.body("base").id)
    for physical in (a, b):
        physical.body_gravcomp[controlled] = m.body_gravcomp[controlled]
    s.scene.actor_label = "person" if actor == 0 else "person:other"
    h = s.human
    if e.canape_cfg is None:
        h.bowl_approach_lift = sk.BOWL_APPROACH_LIFT_M
        h.lowered_placement = True
    h.leg_names = [n for n in h.leg_names if not n.startswith("other__")]
    h.leg_adr = np.array([m.joint(n).qposadr[0] for n in h.leg_names], int)
    h.hold_legs = d.qpos[h.leg_adr].copy()
    s.scene.sauce_clearance = True
    hold = {}
    h.update(hold)
    base = d.xpos[m.body("base").id].copy()
    rot = d.xmat[m.body("base").id].reshape(3, 3)
    s.rest_pinch = {side: base + rot @ np.array([0.30, y, 0]) for side, y in [("l", 0.16), ("r", -0.16)]}
    for p in s.rest_pinch.values():
        p[2] = s.scene.top(s.scene.plate) + 0.15
    humans.append((m, s, hold))
agents = [HumanAgent(s, script["profile"], scheduler="greedy") for _, s, _ in humans]
collab = None
if COLLAB:
    from scripts.run.canape.collab_partner import CollabPartner

    collab = CollabPartner(OUT, a, d, script, SCENARIO, SCRIPT, SEED, people=PEOPLE,
                           partner="person" if PAIR_QWEN else "robot")  # fmt: skip
    for _, collab_skills, _ in humans:
        collab_skills.scene.robot_partner_present = True
cream = getattr(getattr(ff, "spread", None), "cream", None)
cream_recording = (
    dict(extra_model_indices=cream.recording_fields(),
         numeric_providers={"cream": (cream.numeric_keys, cream.numeric)})
    if cream is not None and cream.targets else {}
)
if e.canape_cfg is not None:
    fields = cream_recording.setdefault("extra_model_indices", {})
    fields.update(geom_contype=np.arange(a.ngeom), geom_conaffinity=np.arange(a.ngeom))
recorder = Recorder(OUT, a, state_hz=float(os.environ.get("PAIR_STATE_HZ", "10")),
                    evaluation=e.specification(), **cream_recording)
actor_actuators = [
    [u for u in range(m.nu) if not (m.actuator(u).name or "").startswith("other__")] for m, _, _ in humans
]
e.set_carrier(
    lambda: {n: (s.scene.actor_label, side[0]) for _, s, _ in humans for n, side in s.human.attached.items()},
    actors={s.scene.actor_label for _, s, _ in humans},
)
if os.environ.get("PAIR_ENGINE_SMOKE"):
    commands, blocked, trace = HumanAgent.schedule(
        humans, script["profile"], sk, skill_priority=SKILL_PRIORITY, task_times=TASK_TIMES
    )
    (OUT / "engine_smoke.json").write_text(json.dumps(dict(commands=commands, blocked=blocked, trace=trace), indent=2))
    assert commands, "initial physical scene has no executable assignment"
    if os.environ.get("PAIR_ENGINE_SMOKE_RENDER", "1") != "0":
        renderer = mujoco.Renderer(a, 480, 640)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.65, 0, 0.05]
        cam.distance, cam.azimuth, cam.elevation = 2.2, 90, -60
        renderer.update_scene(d, camera=cam)
        Image.fromarray(renderer.render()).save(OUT / "scene.jpg")
        renderer.close()
    (OUT / "validation.json").write_text(
        json.dumps(
            dict(
                status="scene_and_initial_schedule_pass",
                people=PEOPLE,
                choice_mode=CHOICE_MODE,
                seed=SEED,
                model_calls=0,
                scenario=str(scene_path),
                recipe=str(recipe_path),
                profile=script["profile"],
                catalogue=sk.catalogue(humans[0][1].scene),
                physical_episode_verified=False,
                rendered=os.environ.get("PAIR_ENGINE_SMOKE_RENDER", "1") != "0",
                stance=json.loads((OUT / "scene/stance.json").read_text()),
                commands=commands,
            ),
            indent=2,
        )
    )
    if PEOPLE == 2:
        assert len(commands) == 2, f"Expected two initial assignments: {commands}"
    recorder.close(d.time)
    print("ENGINE_SMOKE_OK", json.dumps(commands), flush=True)
    raise SystemExit(0)

original_attach = sk.HumanMotionController._attach


def measured_attach(h, side, label, **kwargs):
    offset = h.body.grasp_offset(side) if h.body.grasp_offset else h.body.ik.hands[side].at(h.body.closure[side])[0]
    p, R = h._hand_pose(side)
    actual = p + R @ offset
    target = h.frame.world_point(h.objects_h()[label])
    row = dict(
        t=float(d.time) - t0,
        item=label,
        side=side,
        actual_pinch=actual.tolist(),
        target=target.tolist(),
        ik_pinch=h.frame.world_point(h.body.pinch(side)).tolist(),
        gap_m=float(np.linalg.norm(actual - target)),
    )
    row["joints"] = [
        dict(name=n, actual=float(d.qpos[h.model.joint(n).qposadr[0]]), target=float(v))
        for n, v in zip(h.body.names, h.target)
        if abs(float(d.qpos[h.model.joint(n).qposadr[0]]) - v) > 0.04
    ]
    row["base"] = d.qpos[h.base_adr].tolist()
    row["hold_base"] = h.hold_base.tolist()
    row["contacts"] = [
        dict(
            g1=a.geom(int(c.geom1)).name or a.body(int(a.geom_bodyid[c.geom1])).name,
            g2=a.geom(int(c.geom2)).name or a.body(int(a.geom_bodyid[c.geom2])).name,
            dist=float(c.dist),
        )
        for c in d.contact
        if c.dist < 0
        and (
            "other__" in a.body(int(a.geom_bodyid[c.geom1])).name
            or "other__" in a.body(int(a.geom_bodyid[c.geom2])).name
        )
    ]

    with (OUT / "grasp_measurements.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    return original_attach(h, side, label, **kwargs)


sk.HumanMotionController._attach = measured_attach
original_detach = sk.HumanMotionController._detach
release_assist_version = os.environ.get("CANAPE_PICKPLACE_RELEASE_ASSIST")
if release_assist_version in ("1", "2", "3"):
    raise ValueError("CANAPE_PICKPLACE_RELEASE_ASSIST must be 4")
release_assist_enabled = e.canape_cfg is not None and release_assist_version == "4"
if release_assist_enabled:
    from scripts.run.canape.visible_stack.runtime import assist_pickplace_release

    release_assist_doc = yaml.safe_load((Path(script["task_dir"]) / "task.yaml").read_text())


def measured_detach(h, label):
    active_task = None
    for _, ss, _ in humans:
        if ss.human is h:
            active_task = (ss.current or {}).get("task")
            scene = ss.scene
            row = dict(
                t=float(d.time) - t0,
                item=label,
                item_box=[v.tolist() for v in scene.box(label)],
                plate_box=[v.tolist() for v in scene.box(scene.plate)],
                item_masks=[
                    (int(h.model.geom_contype[g]), int(h.model.geom_conaffinity[g])) for g in scene.geoms(label)
                ],
            )
            with (OUT / "release_measurements.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
    result = original_detach(h, label)
    if release_assist_enabled and active_task:
        try:
            aid_args = (a, d, e.state or {}, release_assist_doc, active_task, label)
            aid_context = ({"actor": str(getattr(scene, "actor_label", ""))}
                           if getattr(assist_pickplace_release, "requires_actor_context", False) else {})
            event = assist_pickplace_release(*aid_args, pickplace_anchor, **aid_context)
        except Exception as exc:
            event = dict(task=active_task, item=label, applied=False,
                         reason=f"assist error: {exc}")
        event["t"] = float(d.time) - t0
        with (OUT / "pickplace_release_assist.jsonl").open("a") as stream:
            stream.write(json.dumps(event, default=str) + "\n")
    return result


sk.HumanMotionController._detach = measured_detach
log = (OUT / "events.jsonl").open("w", buffering=1)
elog = (OUT / "engine.jsonl").open("w", buffering=1)
rack_contact_audit = os.environ.get("PAIR_RACK_CONTACT_AUDIT", "1") == "1"
rack_log = (OUT / "rack_contacts.jsonl").open("w", buffering=1) if rack_contact_audit else None
rack_names = (
    [n for n, it in humans[0][1].scene.items.items() if it.get("ingredient") == "cracker"]
    if e.canape_cfg is not None else ["bread_4", "bread_5"]
)
rack_bodies = {name: body for name in rack_names if (body := humans[0][1].scene.body(name)) >= 0}
rack_roots = np.array(list(rack_bodies.values()), dtype=int)
root_by_geom = a.body_rootid[a.geom_bodyid]


def log_rack_contacts():
    if rack_log is None or not rack_bodies or float(d.time) - t0 > 8.0:
        return
    contacts = []
    contact_roots = a.body_rootid[a.geom_bodyid[d.contact.geom]]
    selected = np.flatnonzero(np.isin(contact_roots, list(rack_bodies.values())).any(axis=1))
    for index in selected:
        contact = d.contact[int(index)]
        geoms = [int(contact.geom1), int(contact.geom2)]
        roots = contact_roots[index]
        contacts.append(
            dict(
                bodies=[a.body(int(body)).name for body in roots],
                contact_body_ids=[int(a.geom_bodyid[g]) for g in geoms],
                contact_bodies=[a.body(int(a.geom_bodyid[g])).name for g in geoms],
                geom_ids=geoms,
                geoms=[a.geom(g).name for g in geoms],
                distance_m=float(contact.dist),
            )
        )
    rack_log.write(
        json.dumps(
            dict(
                t=float(d.time) - t0,
                actors=[dict(phase=s.human.phase_name, held=list(s.human.attached)) for _, s, _ in humans],
                poses={
                    name: dict(position=d.xpos[body].tolist(), quaternion_wxyz=d.xquat[body].tolist())
                    for name, body in rack_bodies.items()
                },
                contacts=contacts,
            )
        )
        + "\n"
    )


def event(**kw):
    log.write(json.dumps({"t": round(float(d.time) - t0, 3), **kw}) + "\n")
    actor = kw.get("actor")
    current = humans[actor][1].current if isinstance(actor, int) else None
    recorder.event(
        "runtime",
        d.time,
        actor_id=None if actor is None else str(actor),
        execution_id=(current or {}).get("execution_id"),
        **kw,
    )
    print(kw, flush=True)


def record_engine(*, final=False):
    state = e.observe()
    elog.write(
        json.dumps(
            {
                "t": float(d.time) - t0,
                "final": final,
                "actors": [{"phase": s.human.phase_name, "held": list(s.human.attached)} for _, s, _ in humans],
                "state": state,
                "recipe_progress": e.slot_steps(),
                "item_progress": e.item_progress(),
            },
            default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x),
        )
        + "\n"
    )


RETRY_BLOCK_S = 30.0


def note_retry_block(i, row):
    s = humans[i][1]
    if row.get("ok"):
        if getattr(s, "retry_blocked_until", None):
            s.retry_blocked_until = {}
        retry_when_clear[i].held.clear()
        return
    if (row.get("recovery_status") or {}).get("status") == "exhausted" and row.get("task"):
        if not hasattr(s, "retry_blocked_until"):
            s.retry_blocked_until = {}
        s.retry_blocked_until[row["task"]] = float(d.time) + RETRY_BLOCK_S
        event(actor=i, retry_blocked=row["task"], until_s=round(float(d.time) + RETRY_BLOCK_S - t0, 2))


def tick_actor(i, *, paused=False):
    m, s, hold = humans[i]
    external = getattr(s.pnp_replay, "external_physics", False)
    row = s.update(hold, tick_dt, execution_time=actor_clocks[i], paused=paused)
    if external:
        if row:
            event(actor=i, result=row)
        return row
    actor_ctrl(i)
    if row:
        event(actor=i, result=row)
    return row


def record_activity(i, pause_reason=None):
    context = humans[i][1].activity()
    yielding = space_yield.active if space_yield is not None else None
    if yielding is not None and yielding["actor"] == i:
        moving = yielding["phase"] in ("retreat", "return") and "commanded_waypoint" in yielding
        context.update(
            category="active_work" if moving else "wait",
            phase="motion_connection" if yielding.get("connection") else "shared_space_" + yielding["phase"],
            wait_reason=None if moving else pause_reason or "partner_passage",
        )
        if yielding.get("connection"):
            context["recovery"] = True
    elif pause_reason:
        context.update(category="wait", wait_reason=pause_reason)
    recorder.activity(str(i), d.time, **context)


actor_control_maps = {}


def actor_ctrl(i):
    m, _, hold = humans[i]
    names = tuple(name for name in hold if not name.startswith("other__"))
    cached = actor_control_maps.get(i)
    if cached is None or cached[0] != names:
        joints = np.asarray([m.joint(name).id for name in names], dtype=int)
        active = np.flatnonzero(np.isin(m.actuator_trnid[:, 0], joints))
        cached = (names, m.jnt_qposadr[joints], active, m.jnt_qposadr[m.actuator_trnid[active, 0]])
        actor_control_maps[i] = cached
    _, addresses, active, control_addresses = cached
    q = d.qpos.copy()
    q[addresses] = [hold[name] for name in names]
    d.ctrl[active] = q[control_addresses]


(OUT / "collision_policy.json").write_text(json.dumps(contact_rules.describe(), indent=2))


from cooke.human.shared_plate_guard import SharedSpaceGuard, SharedSpaceYield

space_guard = SharedSpaceGuard(a, d, [s.human for _, s, _ in humans],
                               **({"other_geoms": collab.robot_geoms} if collab is not None else {}))
space_yield = SharedSpaceYield(space_guard)
contact_policy.record_to(recorder, d)
actor_clocks = [float(d.time)] * PEOPLE
blocked_since = [None] * PEOPLE
from cooke.evaluation.blocked_rule import (
    GIVE_UP_AFTER_S,
    RETRY_CLEAR_M,
    BlockClock,
    RetryWhenClear,
)

HOLD_GIVE_UP_S = float(os.environ.get("PAIR_HOLD_GIVE_UP_S", str(GIVE_UP_AFTER_S)))
block_clocks = [
    BlockClock(give_up_after_s=HOLD_GIVE_UP_S if HOLD_GIVE_UP_S > 0 else float("inf")) for _ in range(PEOPLE)
]
retry_when_clear = [RetryWhenClear() for _ in range(PEOPLE)]
seats = []
mutual_stall = None
if PAIR_QWEN:
    from cooke.evaluation.deadlock import MutualStall, actor_stalled

    mutual_stall = MutualStall(actors=("person_0", "person_1"))


def release_clear_retries():
    """Each tick (H-H): given-up jobs whose way has cleared are offered again (their retry_blocked_until entry goes)."""
    for i, (_, skills, _) in enumerate(humans):
        rc = retry_when_clear[i]
        if not rc.held:
            continue
        partner_idle = all(not s.running() for k, (_, s, _) in enumerate(humans) if k != i)
        released = rc.update(
            float(d.time) - t0,
            lambda path, i=i: space_guard.clear_of_partners(i, path, RETRY_CLEAR_M),
            partner_idle,
        )
        for task in released:
            (getattr(skills, "retry_blocked_until", None) or {}).pop(task, None)
            event(actor=i, retry_released=task, why=rc.events[-1]["why"])
engine_put_down = [False] * PEOPLE
engine_put_down_at = [0.0] * PEOPLE
engine_put_down_tries = [0] * PEOPLE
jam_events = set()



def frozen_after_failure(runner) -> bool:
    """Canapé H+R: an empty-hand skill that failed without a retreat (block() keeps the measured pose when no reach
    failure is set) stands frozen where it failed. Set 4 Fable latency-free talk seed 3: RealignLayer_canape_4
    failed at 156.82 s in its pinch with the hand touching the robot's right gripper ("shared space: ... clearance
    -0.0000 m"); with no retreat the blocked rule had no job, every stop was refused as "no running task to stop", and he
    stood there to the cap (70.2 s). abandon_task (a stop, or the blocked rule's give-up) retreats him."""
    return getattr(runner, "state", None) == "blocked" and not getattr(runner, "frames", None)


def abandon_task(i, why):
    """End the person's running skill (a stop command, or the long-hold fallback): empty hands retreat and the task
    fails; a held piece takes the blocked-skill route (put_down offers). None, or why it could not.

    The runner runs on the person's execution clock, which stands still while the guard holds them. Passing the
    world time instead (a shared run, seed 2, held 60 s) scheduled the empty-hand retreat 60 s ahead of that clock,
    so the person stood frozen until the stall stop."""
    now = actor_clocks[i]
    skills = humans[i][1]
    runner = skills.human
    if not skills.current:
        return "no running task to stop"
    if runner.failed is not None and not (
            globals().get("collab") is not None and not runner.attached and frozen_after_failure(runner)):
        return None if runner.attached else "no running task to stop"
    runner.skill_recovery = None
    if not runner.attached:
        runner.reach_failure = dict(kind="given_up", phase=runner.phase_name, reason=why)
    runner.block(why, now)
    return None


ffmpeg = os.environ.get("PAIR_FFMPEG") or ffmpeg_exe()
RECORD_VIDEO = os.environ.get("PAIR_RECORD_VIDEO", "1") != "0"
preview_hz = float(os.environ.get("PAIR_PREVIEW_HZ", "2"))
if not np.isfinite(preview_hz) or not 0 < preview_hz <= 1 / dt:
    raise ValueError("PAIR_PREVIEW_HZ must be positive and no greater than the control frequency")
video = subprocess.Popen(
    [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x800",
        "-r",
        str(preview_hz),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-pix_fmt",
        "yuv420p",
        str(OUT / "pair_full_1x.mp4"),
    ],
    stdin=subprocess.PIPE,
) if RECORD_VIDEO else None
from cooke.human.gr1_human_avatar import Gr1HumanAvatar
from cooke.human.avatar_video import AvatarView

assets = Path("assets/fourier/rocketbox/Male_Adult_02")
ava = Gr1HumanAvatar(a, assets=assets, hands="human")
if PEOPLE == 2:
    avb = Gr1HumanAvatar(b, assets=assets, hands="human")
    ava.parts.update(avb.parts)
    ava._robot_body_ids = set(ava.hidden_body_ids) | set(avb.hidden_body_ids)
rm = ava.render_model(OUT / "scene/pair_a.xml", texture_size=512)
rm.vis.global_.offwidth = 640
rm.vis.global_.offheight = 480
preview_walls = [rm.geom(a.geom(g).name).id for g in range(a.ngeom) if "wall" in (a.geom(g).name or "")]
view = AvatarView(a, rm)
if collab is not None and not PAIR_QWEN:
    collab.make_robot(rm, ff)
    collab.attach_robot_seat(e, humans[0][1], script["profile"])
recorder.save_model(rm)
recorder.state(d)
from clearance_audit import ClearanceAudit

audit = ClearanceAudit(a, d, view, OUT / "scene/stance.json", OUT)
r = mujoco.Renderer(rm, 240, 320) if (not ENGINE_ONLY or RECORD_VIDEO or os.environ.get("PAIR_SCENE_ONLY")) else None
for agent in agents:
    agent.enable_inspection(rm)
opt = mujoco.MjvOption()
opt.geomgroup[:] = [0, 1, 1, 0, 0, 0]


def preview_scene(renderer, render_data, cam):
    """The pair_full preview's scene without the room walls (its overview camera stands outside the room): the walls
    are left out of THIS scene only; the render copy's groups are put back before anything else draws or reads them."""
    groups = rm.geom_group[preview_walls].copy()
    rm.geom_group[preview_walls] = 5
    try:
        renderer.update_scene(render_data, cam, opt)
    finally:
        rm.geom_group[preview_walls] = groups


try:
    font = ImageFont.truetype(FONT, 24)
except OSError:
    font = ImageFont.load_default(size=24)
from cooke.human import human_policy as hp

(OUT / "condition.json").write_text(
    json.dumps(
        dict(
            people=PEOPLE,
            choice_mode=CHOICE_MODE,
            skill_priority=list(SKILL_PRIORITY),
            **({"schedule_order": list(SCHEDULE_ORDER)} if SCHEDULE_ORDER else {}),
            task_times=TIME_SOURCE,
            pnp_selection_success_limit=1,
            support_aware_goals=False,
            original_pnp=bool(os.environ.get("COOKE_ORIGINAL_PNP_OUTPUT")),
            original_controller_direct=os.environ.get("COOKE_ORIGINAL_PNP_DIRECT") == "1",
            timing="freeze",
            dt=float(a.opt.timestep),
            stability_check_required_s=float(os.environ.get("PAIR_SUCCESS_HOLD_S", "0")),
            physics_threading=physics_threading,
        ),
        indent=2,
    )
)
models = []
messages = []
model = os.environ.get("QWEN_MODEL", "Qwen/Qwen3.5-9B")
for i, (_, ss, _) in enumerate(humans):
    if ENGINE_ONLY:
        continue
    from cooke.tasks.state_rules import human_catalogue

    catalogue = human_catalogue(ss.tasks)
    if collab is not None:
        q = collab.make_human(catalogue, i)
        models.append(q)
        agents[i].policy = q
        if i == PEOPLE - 1:
            collab.save_condition(__import__("sys").argv)
        continue
    local_url = os.environ.get("QWEN_URL")
    if not local_url:
        raise RuntimeError("QWEN_URL is required: use the local model server, not paid API fallback")
    client = None
    q = hp.QwenHuman(
        OUT / f"human_{i}",
        "candidates",
        catalogue,
        hp.public_recipe(script["profile"]),
        url=local_url,
        model=model,
        client=client,
    )
    from cooke.human.human_schedule import exception_prompt

    q.prompt = exception_prompt(i, PEOPLE, script["profile"], all_choices=QWEN_ALL)
    (q.out / "static_prompt.txt").write_text(q.prompt)
    models.append(q)
    agents[i].policy = q
pending_exceptions = [[] for _ in humans]
exception_wait_until = [0.0] * PEOPLE
decision = dict(t=0.0, offers={}, scheduling={}, paused=set(), started=[])


def decision_observation(i, t, available, assigned, scheduling):
    """Person ``i``'s observation for a model decision (and pair_run's own top-view snapshot of that moment)."""
    s = humans[i][1]
    exception_reasons = pending_exceptions[i][:]
    pending_exceptions[i].clear()
    partner = [
        dict(actor=j, task=ss.current["task"], item=ss.current["info"].get("item"))
        for j, (_, ss, _) in enumerate(humans)
        if j != i and ss.running()
    ]
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.65, 0, 0.01]
    cam.distance = 1.4
    cam.azimuth = 180
    cam.elevation = -89
    r.update_scene(view.sync(d), cam, opt)
    frame = OUT / f"human_{i}" / f"input-{len(models[i].turns):03d}.jpg"
    rgb = r.render().copy()
    marks = agents[i].begin_inspection()
    if marks is not None:
        rgb = marks.annotate(r, rgb, "top")
    Image.fromarray(rgb).save(frame)
    obs = dict(
        sim_time_s=t,
        decision_snapshot_id=scheduling["snapshot_ids"][str(i)],
        exception_reasons=exception_reasons,
        assigned_command=assigned,
        available_skill_definitions={
            k: dict(description=models[i].catalogue[k], **scheduling["candidate_details"][str(i)].get(k, {}))
            for k, v in available.items()
            if not v
        },
        recent_executor_results=s.results[-3:],
        scheduling=dict(chosen=scheduling["chosen"]),
        running_skill=s.current["task"] if s.current else None,
        current_execution=s.execution_observation(),
        partner_messages=messages[-8:],
        partner_activity=partner,
        human_engine=dict(
            available_tasks=[k for k, v in available.items() if not v],
            blocked_tasks={k: v for k, v in available.items() if v},
            slot_options=scheduling.get("slot_options", {}).get(str(i), {}),
            equally_ranked_tasks=[
                task for task in scheduling.get("equally_ranked_tasks", {}).get(str(i), []) if available.get(task) == ""
            ],
            state=e.state,
        ),
        last_executor_result=s.results[-1] if s.results else None,
    )
    if QWEN_ALL:
        obs.pop("assigned_command")
        obs.pop("scheduling")
        obs["decision_trigger"] = "choose_next_skill_or_wait"
    agents[i].finish_inspection(obs)
    return obs, frame


def start_command(i, cmd, available):
    """Start the task of a model person's start_task command. None, or why the executor refused it."""
    s = humans[i][1]
    source = "qwen_all" if QWEN_ALL else "qwen_exception"
    task = cmd["task_id"]
    err = agents[i].start(cmd, available)
    recorder.event(
        "task_command",
        d.time,
        actor_id=str(i),
        command=cmd,
        decision_snapshot_id=cmd["decision_snapshot_id"],
        start_snapshot_id=cmd.get("start_snapshot_id"),
        error=err,
    )
    event(
        actor=i,
        start=task,
        error=err,
        command_source=source,
        executor=(s.current or {}).get("executor", "dedicated_recipe_skill"),
    )
    blocked = agents[i].start_result is not None and agents[i].start_result.satisfied is not True
    if err and not blocked:
        pending_exceptions[i].append("executor rejected intervention: " + err)
    return err


class SeatRunner:
    """What pair_run does for model person ``i`` when his seat asks (canape/collab_person.CanapeSeatHooks): the
    observation of the decision tick, his command, the give-up, the event log and the recorder."""

    def __init__(self, i):
        self.i = i

    def observation(self):
        i = self.i
        obs, _ = decision_observation(i, decision["t"], decision["offers"].get(str(i), {}), None, decision["scheduling"])
        return obs

    def images(self):
        return collab.persons[self.i].human_images(rm, view)

    def decided(self, answer):
        event(actor=self.i, decision=answer, command_source="qwen_all")
        if answer.get("partner_message"):
            messages.append(dict(actor=self.i, t=decision["t"], text=answer["partner_message"]))

    def start(self, cmd):
        i = self.i
        if decision["started"]:
            _, decision["offers"], decision["scheduling"] = decision["schedule"](decision["paused"])
        err = start_command(i, cmd, decision["offers"].get(str(i), {}))
        if not err:
            decision["started"].append(i)
        return err

    def put_down(self, cmd):
        err = humans[self.i][1].put_down(cmd.get("destination"))
        event(actor=self.i, put_down=cmd.get("destination"), error=err)
        return err

    def stop(self, cmd, answer):
        err = abandon_task(self.i, "stopped by the person: " + str(answer.get("intent") or "")[:160])
        event(actor=self.i, stop_task=(humans[self.i][1].current or {}).get("task"), error=err)
        return err

    def wait(self, cmd):
        exception_wait_until[self.i] = decision["t"] + hp.wait_seconds(cmd)

    def inspect(self, cmd):
        reason = agents[self.i].request_inspection(cmd.get("task_id"))
        pending_exceptions[self.i].append(reason or "numbered observation requested")

    def give_up(self, task, held_s, held, why):
        event(actor=self.i, hold_give_up=task, held_s=held_s, reason=held)
        abandon_task(self.i, why)

    def event(self, **kw):
        event(actor=self.i, **kw)

    def record(self, name, **row):
        recorder.event(name, d.time, actor_id=str(self.i), **row)

    def partner_only(self):
        """No third actor is among the blockers of his motion."""
        return not (getattr(space_guard, "blockers", None) or [set()] * PEOPLE)[self.i]

    def gap_shrinks(self, path, geoms=None):
        """The retract path brings him closer to the robot, or (pair-qwen) to the other person's body ``geoms``."""
        if geoms is None:
            return space_guard.robot_gap_shrinks(path, actor=self.i)
        return space_guard.robot_gap_shrinks(path, actor=self.i, geoms=geoms)


if collab is not None:
    from cooke.human import person_seat

    for i, collab_person in enumerate(collab.persons):
        collab_person.executor = humans[i][1]
    for i, collab_person in enumerate(collab.persons):
        if PAIR_QWEN:
            from scripts.run.canape.collab_person import person_partner

            seat_partner = person_partner(collab.persons[1 - i], space_guard)
        else:
            seat_partner = person_seat.RobotPartner(
                lambda: collab.robot_observed(e.state), geoms=collab.robot_geoms,
                stopped=lambda: collab.robot_retired is not None, blocker="the robot's arm",
            )  # fmt: skip
        seats.append(collab_person.make_seat(agents[i], humans[i][1], seat_partner, SeatRunner(i),
                                             block_clock=block_clocks[i], t0=t0))  # fmt: skip


def wake_offers(i, t, paused, schedule):
    """A robot line wakes person ``i`` (collab_partner.message_wake). A person still waiting after a wait command is
    busy for the scheduler, so the offers were built without them: end that wait and schedule again, or None when
    the person was not waiting (seed 0 of one run, 140-150 s: woken every 2 s with available_tasks=[], so only wait was
    left)."""
    if str(i) not in paused:
        return None
    exception_wait_until[i] = t
    return schedule(paused - {str(i)})


previous_steps = set()
scheduling = dict(facts=[])
seen_anomalies = set()
anomaly_since = {}
next_decide = 0
next_frame = 0
next_log = 0
wall = time.time()
runtime_cost_s = {}
runtime_bucket, runtime_since = "selection", time.perf_counter()


def runtime_mark(bucket):
    global runtime_bucket, runtime_since
    now = time.perf_counter()
    runtime_cost_s[runtime_bucket] = runtime_cost_s.get(runtime_bucket, 0.0) + now - runtime_since
    runtime_bucket, runtime_since = bucket, now


stop = "sim_cap"
physics_failure = None
success = False
success_hold_s = float(os.environ.get("PAIR_SUCCESS_HOLD_S", "0"))
if not np.isfinite(success_hold_s) or success_hold_s < 0:
    raise ValueError("PAIR_SUCCESS_HOLD_S must be finite and nonnegative")
success_since = None
idle_since = None
completion_time = None
FIXED_PLATES = [i for i in range(a.neq) if (a.eq(i).name or "").endswith("_fixed")]
FIX_PLATES_AFTER_S = 0.3


def fix_menu_plates():
    """Weld each menu plate to the world at its settled pose (relpose = world pose in the plate frame)."""
    for i in FIXED_PLATES:
        body = int(a.eq_obj1id[i])
        rot = d.xmat[body].reshape(3, 3)
        q = d.xquat[body]
        for model in (a, b):
            model.eq_data[i, 0:3] = 0.0
            model.eq_data[i, 3:6] = -rot.T @ d.xpos[body]
            model.eq_data[i, 6:10] = [q[0], -q[1], -q[2], -q[3]]
        d.eq_active[i] = 1
    event(menu_plates_fixed=[a.body(int(a.eq_obj1id[i])).name for i in FIXED_PLATES])


plates_fixed = not FIXED_PLATES
for i in range(PEOPLE):
    record_activity(i)
try:
    while float(d.time) - t0 < float(os.environ.get("PAIR_CAP", "300")) and not wall_clock.expired(
        "episode_wall_cap", time.time() - wall, float(os.environ.get("PAIR_WALL_CAP", "2200"))
    ):
        runtime_mark("selection")
        t = float(d.time) - t0
        if not plates_fixed and t >= FIX_PLATES_AFTER_S:
            fix_menu_plates()
            plates_fixed = True
        if collab is not None and collab.stop_reason():
            stop = collab.stop_reason()
            event(collab_stop=stop)
            break
        if DISPATCH is not None and DISPATCH.failed:
            event(plan_failure=DISPATCH.failed)
            stop = "planned_task_failed"
            break
        if time.monotonic() >= profile_next:
            runtime_mark("record")
            event(runtime_cost_s=dict(runtime_cost_s))
            if profiler is not None:
                save_profile()
            profile_next = time.monotonic() + 60
            runtime_mark("selection")
        for i, (_, s, _) in enumerate(humans):
            if s.pending_pnp_fallback is not None:
                task, info = s.pending_pnp_fallback
                fallback_wall = time.perf_counter()
                event(actor=i, fallback_start=task, item=info.get("item"), executor="canapeteam_original_pnp")
                err = agents[i].retry()
                event(
                    actor=i,
                    fallback_ready=task,
                    error=err,
                    wall_s=time.perf_counter() - fallback_wall,
                    command=agents[i].retry_command,
                )
                blocked = agents[i].start_result is not None and agents[i].start_result.satisfied is not True
                if err and not blocked and s.pending_pnp_fallback is None:
                    pending_exceptions[i].append("PnP fallback rejected: " + err)
        if (t >= next_decide and success_since is None
                and not os.environ.get("PAIR_SCENE_ONLY")):
            next_decide = t + 0.25
            from cooke.human.human_schedule import state_exceptions

            paused = {str(i) for i in range(PEOPLE) if t < exception_wait_until[i]}

            def schedule_now(paused):
                return HumanAgent.schedule(
                    humans,
                    script["profile"],
                    sk,
                    paused,
                    select=not QWEN_ALL,
                    skill_priority=SKILL_PRIORITY,
                    task_times=TASK_TIMES,
                    dispatch=DISPATCH,
                    now=t,
                )

            assignments, offers, scheduling = schedule_now(paused)
            reasons, observed_steps = state_exceptions(
                e.state,
                previous_steps,
                set(map(tuple, scheduling["facts"])),
                (
                    {"feasible": True}
                    if QWEN_ALL and any(not v for options in offers.values() for v in options.values())
                    else assignments
                ),
                scheduling["busy"],
            )
            signature = json.dumps(
                [reasons, e.state.get("sandwich"), e.state.get("where"), e.state.get("toast_levels")], sort_keys=True
            )
            idle = [
                i
                for i, (_, ss, _) in enumerate(humans)
                if not ss.running() and ss.pending_pnp_fallback is None and str(i) not in paused
                and not (getattr(ss, "clearing", None) and ss.clearing() and blocked_since[i] is None)
            ]
            anomaly_since = {reason: anomaly_since.get(reason, t) for reason in reasons} if idle else {}
            confirmed_reasons = [
                reason for reason in reasons if t - anomaly_since.get(reason, t) >= float(e.recipe.get("dwell_s", 0.5))
            ]
            if reasons and not confirmed_reasons and not any(pending_exceptions[i] for i in idle):
                idle = []
            else:
                previous_steps = observed_steps
            reasons = confirmed_reasons
            if reasons and signature not in seen_anomalies and idle:
                pending_exceptions[idle[0]].extend(reasons)
                seen_anomalies.add(signature)
            if seats:
                due = {}
                for i, collab_person in enumerate(collab.persons):
                    in_idle, options = i in idle, offers.get(str(i)) or {}
                    watch = getattr(collab_person, "job_watch", None)
                    if watch is not None and watch.armed and str(i) in paused and not collab_person.capped():
                        skills = humans[i][1]
                        clearing = getattr(skills, "clearing", None)
                        ready = (not skills.running() and skills.pending_pnp_fallback is None
                                 and not (clearing and clearing() and blocked_since[i] is None))
                    else:
                        ready = False
                    if ready and watch.check(t, lambda: any(
                            not why for why in schedule_now(paused - {str(i)})[1].get(str(i), {}).values())):
                        assignments, offers, scheduling = wake_offers(i, t, paused, schedule_now)
                        paused = paused - {str(i)}
                        collab_person.seat.next_ask, collab_person.seat.next_reason = t, "job_available"
                        in_idle, options = True, offers.get(str(i)) or {}
                    why_asked = collab_person.due(t, in_idle, offered=any(not why for why in options.values()))
                    if why_asked is None:
                        continue
                    due[i] = why_asked
                    if i not in idle:
                        woken = wake_offers(i, t, paused, schedule_now)
                        if woken is not None:
                            assignments, offers, scheduling = woken
                            paused = paused - {str(i)}
                asked = sorted(due)
                if assignments or asked:
                    event(scheduling=scheduling, intervention_actor=(asked[0] if len(asked) == 1 else asked) if asked else None)
                if asked:
                    decision.update(t=t, offers=offers, scheduling=scheduling, started=[], schedule=schedule_now,
                                    paused={str(k) for k in range(PEOPLE) if t < exception_wait_until[k]})  # fmt: skip
                    for seat, _, refused in person_seat.decide_together([seats[i] for i in asked], float(d.time), due):
                        collab.persons[seat.index].applied(t, refused)
            intervene = (
                None
                if ENGINE_ONLY or seats
                else (next(iter(idle), None) if QWEN_ALL else next((i for i in idle if pending_exceptions[i]), None))
            )
            if not seats and (assignments or intervene is not None):
                event(scheduling=scheduling, intervention_actor=intervene)
            for i, (m, s, hold) in enumerate(() if seats else humans):
                if i not in idle or (intervene is not None and i != intervene):
                    continue
                available = offers.get(str(i), {})
                assigned = assignments.get(str(i), dict(type="wait", task_id=None, duration_s=5))
                if intervene is None:
                    if assigned["type"] == "start_task":
                        err = agents[i].start(assigned, available)
                        if DISPATCH is not None and not err:
                            event(actor=i, plan_start=DISPATCH.start(str(i), t))
                        recorder.event(
                            "task_command",
                            d.time,
                            actor_id=str(i),
                            command=assigned,
                            decision_snapshot_id=assigned["decision_snapshot_id"],
                            start_snapshot_id=assigned.get("start_snapshot_id"),
                            error=err,
                        )
                        event(
                            actor=i,
                            start=assigned["task_id"],
                            error=err,
                            command_source="state_engine",
                            executor=(s.current or {}).get("executor", "dedicated_recipe_skill"),
                        )
                        blocked = agents[i].start_result is not None and agents[i].start_result.satisfied is not True
                        if err and not blocked:
                            pending_exceptions[i].append("executor rejected assignment: " + err)
                    continue
                obs, frame = decision_observation(i, t, available, assigned, scheduling)
                images = [str(frame)]
                answer = agents[i].decide(obs, images)
                cmd = answer.get("command") or {}
                event(actor=i, decision=answer, command_source="qwen_all" if QWEN_ALL else "qwen_exception")
                if answer.get("partner_message"):
                    messages.append(dict(actor=i, t=t, text=answer["partner_message"]))
                if cmd.get("type") == "start_task":
                    start_command(i, cmd, available)
                elif cmd.get("type") == "inspect":
                    reason = agents[i].request_inspection(cmd.get("task_id"))
                    pending_exceptions[i].append(reason or "numbered observation requested")
                elif cmd.get("type") == "wait":
                    exception_wait_until[i] = t + hp.wait_seconds(cmd)
                if not s.running() and getattr(s, "stand_clear", None) is not None:
                    s.stand_clear()
        runtime_mark("prepare")
        external_step = any(getattr(s.pnp_replay, "external_physics", False) for _, s, _ in humans)
        for i, (_, skills, _) in enumerate(humans):
            skills.prepare(actor_clocks[i])
        contact_policy.refresh()
        sub = PHYSICS_SUBSTEPS if not external_step else physics_steps_for_tick(control_tick, a.opt.timestep, dt)
        tick_dt = dt if external_step else sub * float(a.opt.timestep)
        if not external_step:
            step_key = str(float(a.opt.timestep))
            physics_time_by_dt[step_key] = physics_time_by_dt.get(step_key, 0.0) + tick_dt
        control_tick += 1
        runtime_mark("guard")
        proposals = (
            [skills.reservation_preview(actor_clocks[i], tick_dt) for i, (_, skills, _) in enumerate(humans)]
            if space_guard is not None
            else []
        )
        job_paths = list(proposals)
        if space_yield is not None and space_yield.active is not None:
            actor = space_yield.active["actor"]
            proposals[actor] = [space_yield._actual(actor)]
        pause_reasons = space_guard.reasons(proposals) if space_guard is not None else [None] * PEOPLE
        for i, (_, ended, _) in enumerate(humans):
            drawing_back = collab is not None or ended.human.failed is not None
            if PAIR_QWEN:
                drawing_back = bool((getattr(space_guard, "blockers", None) or [set()] * PEOPLE)[i])
            if drawing_back and pause_reasons[i] and str(pause_reasons[i]).startswith("shared space:"):
                if not space_guard.deepens(proposals[i], actor=i):
                    pause_reasons[i] = None
            if seats:
                pause_reasons[i] = seats[i].retract_step(float(d.time), pause_reasons[i], proposals[i])
        yield_targets = {}
        if space_yield is not None:
            from cooke.human.human_schedule import pending_dependencies

            observed_facts = set(map(tuple, scheduling["facts"]))
            yield_targets, yield_event = space_yield.update(
                proposals,
                pause_reasons,
                [
                    not getattr(skills.pnp_replay, "external_physics", False) and not skills.human.blocked_reason
                    for _, skills, _ in humans
                ],
                controls=[dict(hold) for _, _, hold in humans],
                movable=[skills.pnp_replay.names if skills.pnp_replay is not None else None for _, skills, _ in humans],
                kinematic=[skills.pnp_replay is not None for _, skills, _ in humans],
                resume_targets=[skills.resume_target(actor_clocks[i]) for i, (_, skills, _) in enumerate(humans)],
                tasks=[
                    ((skills.current["task"], skills.current["t_start"]) if skills.current else None)
                    for _, skills, _ in humans
                ],
                waiting=[
                    not skills.running()
                    or bool(pending_dependencies((skills.current or {}).get("info", {}), observed_facts))
                    for _, skills, _ in humans
                ],
                allow_yield=collab is None,
            )
            if yield_event:
                if yield_event.get("yielding") != "recovery_required" or "recovery_required" not in jam_events:
                    event(**yield_event)
                if yield_event.get("yielding") == "recovery_required":
                    jam_events.add("recovery_required")
        if collab is None:
            release_clear_retries()
        for i, reason in enumerate(pause_reasons):
            if reason:
                if blocked_since[i] is None:
                    blocked_since[i] = float(d.time)
                    event(actor=i, safety_hold=reason, execution_time=actor_clocks[i])
            elif blocked_since[i] is not None:
                event(actor=i, safety_resume=True, waited_s=float(d.time) - blocked_since[i])
                blocked_since[i] = None
            if seats:
                seats[i].block_step(float(d.time), reason)
                seats[i].stall_step(float(d.time), reason)
                continue
            hold_skills = humans[i][1]
            hold_key = (hold_skills.current["task"], hold_skills.current["t_start"]) if hold_skills.current else None
            held = reason or hold_skills.human.blocked_reason
            if (hold_skills.human.failed is not None and not hold_skills.human.attached) or (
                hold_key and hold_key[0] == "PutDownHeld"
            ):
                hold_key = None
            if block_clocks[i].update(float(d.time) - t0, bool(held), hold_key, held) == "give_up":
                who = "the robot's arm" if collab is not None else "his partner"
                hold_why = f"gave up after {block_clocks[i].job_s:.0f} s held: {who} kept the shared space occupied"
                event(actor=i, hold_give_up=hold_key[0], held_s=round(block_clocks[i].job_s, 1), reason=held)
                abandon_task(i, hold_why)
                if collab is None:
                    if not hasattr(hold_skills, "retry_blocked_until"):
                        hold_skills.retry_blocked_until = {}
                    if reason and str(reason).startswith("shared space:"):
                        hold_skills.retry_blocked_until[hold_key[0]] = math.inf
                        retry_when_clear[i].hold(hold_key[0], job_paths[i], float(d.time) - t0)
                        event(actor=i, retry_held=hold_key[0], until="the way is clear")
                    else:
                        hold_skills.retry_blocked_until[hold_key[0]] = float(d.time) + RETRY_BLOCK_S

        if (
            PEOPLE > 1
            and not yield_targets
            and all(pause_reasons)
            and all(since is not None and float(d.time) - since >= 30.0 for since in blocked_since)
            and "mutual" not in jam_events
        ):
            event(scheduler_blocked="mutual spatial obstruction", reasons=pause_reasons)
            jam_events.add("mutual")
        runtime_mark("prepare")
        for i in range(PEOPLE):
            if external_step:
                record_activity(i, pause_reasons[i])
            result = tick_actor(i, paused=bool(pause_reasons[i]))
            if result:
                note_retry_block(i, result)
            if DISPATCH is not None and result and not result.get("fallback_pending"):
                DISPATCH.finish(str(i), result, float(d.time) - t0)
            if i in yield_targets:
                humans[i][2].update(yield_targets[i])
            record_activity(i, pause_reasons[i])
            if collab is not None and result:
                collab.persons[i].human_result(t, result)
            if result and not result["ok"] and not result.get("fallback_pending"):
                reason = (
                    result.get("result")
                    or result.get("motion_error")
                    or (result.get("assistance") or {}).get("reason")
                    or "unknown"
                )
                pending_exceptions[i].append(f"skill failed: {result['task']}: {reason}")
            if result and result.get("needs_recovery"):
                if collab is not None:
                    collab.persons[i].human_blocked(t, result)
                    event(actor=i, collab_blocked=result.get("task"), holding=result.get("holding"))
                    continue
                if result.get("holding"):
                    engine_put_down[i] = True
                    event(actor=i, engine_blocked=result.get("task"), holding=result.get("holding"))
                    continue
                stop = "blocked"
                break
        if stop == "blocked":
            break
        for i, (_, put_skills, _) in enumerate(humans):
            if engine_put_down[i] and collab is None and float(d.time) >= engine_put_down_at[i]:
                if not put_skills.human.attached:
                    engine_put_down[i] = False
                    continue
                if (
                    put_skills.current
                    and put_skills.current["task"] == "PutDownHeld"
                    and put_skills.human.failed is None
                ):
                    continue
                offer = put_skills.put_down_offer()
                places = [p["on"] for p in (offer or {}).get("destinations", [])]
                place = places[engine_put_down_tries[i] % len(places)] if places else None
                engine_put_down_tries[i] += 1
                err = put_skills.put_down(place) if place else "no free place offered"
                event(actor=i, put_down=place, source="state_engine", error=err)
                if err:
                    engine_put_down_at[i] = float(d.time) + 1.0
                else:
                    engine_put_down[i] = False
        if collab is not None:
            runtime_mark("robot")
            collab.guard_state(list(zip(blocked_since, pause_reasons)),
                               [getattr(skills, "current", None) is not None for _, skills, _ in humans])  # fmt: skip
            collab.reserve_human_places(e, humans[0][1], [skills for _, skills, _ in humans[1:]])
            collab.robot_tick(recorder)
            if mutual_stall is not None:
                stall_rows = []
                for i, (_, skills, _) in enumerate(humans):
                    runner = skills.human
                    stall_rows.append(dict(
                        seat=i, task=(skills.current or {}).get("task"), moving=bool(runner.frames),
                        paused=bool(pause_reasons[i]) or bool(runner.blocked_reason) or runner.failed is not None,
                        waiting=t < exception_wait_until[i], finished=collab.persons[i].finished()))  # fmt: skip
                mutual_stall.update(
                    float(d.time) - t0,
                    [actor_stalled(moving=row["moving"], running=row["task"] is not None, paused=row["paused"],
                                   waiting=row["waiting"], finished=row["finished"]) for row in stall_rows],
                    success_since is None, stall_rows)  # fmt: skip
        runtime_mark("physics")
        contact_policy.refresh()
        for physics_index in range(0 if external_step else sub):
            for i, (_, skills, hold) in enumerate(humans):
                paused = bool(pause_reasons[i]) or bool(skills.human.blocked_reason)
                if not paused:
                    actor_clocks[i] += float(a.opt.timestep)
                skills.before_physics(hold, actor_clocks[i], paused=paused, pause_target=yield_targets.get(i))
                actor_ctrl(i)
            contact_policy.refresh()
            runtime_mark("record")
            for i, (model, skills, _) in enumerate(humans):
                indices = actor_actuators[i]
                current = skills.current or {}
                recorder.control(
                    str(i),
                    d.time,
                    indices,
                    d.ctrl[indices],
                    execution_id=current.get("execution_id"),
                    attempt_id=current.get("attempt_id"),
                )
            runtime_mark("physics")
            physics_guard.step()
            runtime_mark("record")
            log_rack_contacts()
            if os.environ.get("PAIR_PLATE_CONTACT_AUDIT") == "1" and float(d.time) >= 48.0:
                plate_body = a.body("prop_plate").id
                contacts = []
                for ci in range(d.ncon):
                    c = d.contact[ci]
                    bodies = [int(a.geom_bodyid[g]) for g in (c.geom1, c.geom2)]
                    if plate_body in bodies:
                        force = np.zeros(6)
                        mujoco.mj_contactForce(a, d, ci, force)
                        contacts.append(
                            dict(
                                geoms=[a.geom(g).name for g in (c.geom1, c.geom2)],
                                distance=float(c.dist),
                                normal_force=float(force[0]),
                            )
                        )
                if contacts or physics_index == 0:
                    with (OUT / "plate_contact_audit.jsonl").open("a") as audit_file:
                        audit_file.write(
                            json.dumps(
                                dict(
                                    t=float(d.time),
                                    plate=d.xpos[plate_body].tolist(),
                                    contacts=contacts,
                                    held=[list(skills.human.attached) for _, skills, _ in humans],
                                )
                            )
                            + "\n"
                        )

            runtime_mark("physics")
            for _, skills, _ in humans:
                skills.after_physics()
        if not external_step:
            ff.step(tick_dt)
            if pour is not None:
                pour.update(tick_dt)
        if pickplace_anchor is not None:
            pickplace_anchor.apply()
        runtime_mark("observe")
        e.observe()
        if pickplace_anchor is not None:
            pickplace_anchor.observe(e.state)
        runtime_mark("record")
        recorder.state(d)
        if collab is not None:
            collab.record_views(rm, view)
        runtime_mark("observe")
        intruded = audit.check(t)
        if intruded:
            next_frame = t
        runtime_mark("record")
        if t >= next_log:
            next_log = t + 0.25
            record_engine()
        runtime_mark("render")
        if (RECORD_VIDEO or os.environ.get("PAIR_SCENE_ONLY")) and t >= next_frame:
            next_frame += 1 / preview_hz
            views = []
            for look, dist, az, el in [([0.65, 0, -0.18], 2.8, 90, -22), ([0.65, 0, 0.01], 1.4, 180, -89)]:
                cam = mujoco.MjvCamera()
                cam.lookat[:] = look
                cam.distance = dist
                cam.azimuth = az
                cam.elevation = el
                preview_scene(r, view.sync(d), cam)
                views.append(r.render().copy())
            im = Image.new("RGB", (1280, 800), "#f5f6f8")
            im.paste(Image.fromarray(views[0]).resize((1280, 720)), (0, 80))
            im.paste(Image.fromarray(views[1]).resize((426, 240)), (854, 560))
            dr = ImageDraw.Draw(im)
            policy_label = "State Engine" if ENGINE_ONLY else ("Qwen" if QWEN_ALL else "State Engine + Qwen")
            dr.text((20, 8), f"{policy_label} 사람 {PEOPLE}명 | {t:.1f}s | 로봇 없음", font=font, fill="#172031")
            for i, (_, s, _) in enumerate(humans):
                dr.text(
                    (20 + i * 640, 43),
                    f'{"A" if i==0 else "B"}: ' + str(s.current["task"] if s.current else "대기"),
                    font=font,
                    fill="#172031",
                )
            if video is not None:
                video.stdin.write(np.asarray(im).tobytes())
            if int(t) % 10 == 0:
                im.save(OUT / "latest.jpg")
            if os.environ.get("PAIR_SCENE_ONLY"):
                stop = "scene_preview_only"
                break
        if intruded:
            stop = "body_table_intrusion"
            break
        runtime_mark("observe")
        goal_satisfied = e.goal(final=True).satisfied is True
        if goal_satisfied:
            if success_since is None:
                success_since = float(d.time) - t0
                event(stability_check="started", required_s=success_hold_s)
            success = float(d.time) - t0 - success_since >= success_hold_s - 1e-9
        else:
            if success_since is not None:
                event(stability_check="lost", held_s=float(d.time) - t0 - success_since)
            success_since = None
            success = False
        if success:
            completion_time = success_since
            stop = "served"
            break
        if IDLE_CAP_S > 0 and not any(s.running() for _, s, _ in humans):
            idle_since = t if idle_since is None else idle_since
            if t - idle_since >= IDLE_CAP_S:
                stop = "idle_without_completion"
                event(idle_timeout_s=IDLE_CAP_S, goal_satisfied=goal_satisfied)
                break
        else:
            idle_since = None
    else:
        stop = (
            "wall_cap"
            if wall_clock.expired(
                "episode_wall_cap_stop", time.time() - wall, float(os.environ.get("PAIR_WALL_CAP", "2200"))
            )
            else "sim_cap"
        )
except PhysicsFailure as failure:
    stop, physics_failure = failure.stop, failure.record
except BaseException:
    stop = "interrupted_or_error"
    raise
finally:
    runtime_mark("finalize")
    collab_summary = collab.finish(stop, success) if collab is not None else None
    record_engine(final=True)
    recorder.state(d, force=True)
    recorder.close(d.time)
    if contact_policy is not None:
        contact_policy.close()
    (OUT / "clearance_summary.json").write_text(json.dumps(audit.summary(), indent=2))
    if video is not None:
        video.stdin.close()
        video.wait()
    log.close()
    elog.close()
    if rack_log is not None:
        rack_log.close()
    diagnostics = []
    for _, ss, _ in humans:
        scene = ss.scene
        for result in ss.results:
            item = result.get("item")
            if not item:
                continue
            body = scene.body(item)
            vel = np.zeros(6)
            mujoco.mj_objectVelocity(a, d, mujoco.mjtObj.mjOBJ_BODY, body, vel, 0)
            from cooke.human.adaptive_placement import plane_correction
            from cooke.kitchen.props import geom_points

            R = d.xmat[body].reshape(3, 3)
            pts = (geom_points(a, d, scene.geoms(item)) - d.xpos[body]) @ R
            _, angle = plane_correction(R, np.ptp(pts, axis=0))
            contacts = []
            for c in d.contact:
                roots = a.body_rootid[a.geom_bodyid[[c.geom1, c.geom2]]]
                if body in roots:
                    contacts.append(
                        dict(
                            bodies=[a.body(int(v)).name for v in roots],
                            distance=float(c.dist),
                            normal_z=float(c.frame[2]),
                        )
                    )
            diagnostics.append(
                dict(
                    item=item,
                    centre=scene.centre(item).tolist(),
                    velocity=vel.tolist(),
                    tilt_deg=float(np.degrees(angle)),
                    contacts=contacts,
                )
            )
    (OUT / "placement_diagnostics.json").write_text(json.dumps(diagnostics, indent=2))
    report = e.report(final=True)
    if pickplace_anchor is not None:
        (OUT / "pickplace_layer_anchor_events.json").write_text(
            json.dumps(pickplace_anchor.events, indent=2) + "\n")
    np.savez_compressed(OUT / "final_state.npz", qpos=d.qpos, qvel=d.qvel, ctrl=d.ctrl, time=d.time)
    for i, (_, s, _) in enumerate(humans):
        (OUT / f"human_{i}_motion.json").write_text(json.dumps(s.human.history, default=str, indent=2))
        (OUT / f"human_{i}_events.json").write_text(json.dumps(s.human.log, default=str, indent=2))
        (OUT / f"human_{i}_decisions.json").write_text(json.dumps(s.human.decisions, default=str, indent=2))
    native_forecasts = [event for _, skills, _ in humans for event in skills.human.log
                        if event.get('kind') in ('protein_drop_forecast', 'garnish_drop_forecast')]
    native_drop_summary = None
    if native_forecasts or os.environ.get('CANAPE_NATIVE_DROP_FORECAST') == '1':
        evaluation_wall_s = sum(float(result.get('wall_s', 0.))
                                for event in native_forecasts for result in event.get('results', []))
        native_drop_summary = dict(
            requested_main_option=os.environ.get('CANAPE_NATIVE_DROP_FORECAST') == '1',
            forecast_events=len(native_forecasts),
            evaluated_candidates=sum(len(event.get('results', [])) for event in native_forecasts),
            candidate_evaluation_wall_s=evaluation_wall_s,
            planning_wall_s=sum(float(event.get('planning_wall_s', sum(
                float(result.get('wall_s', 0.)) for result in event.get('results', []))))
                               for event in native_forecasts),
            complete_planning_wall_s_available=all('planning_wall_s' in event for event in native_forecasts),
            copied_virtual_physics_s=sum(float(result.get('forecast_s', 0.))
                                         for event in native_forecasts for result in event.get('results', [])),
            actual_physics_frozen_during_planning=True,
        )
    runtime_mark("report")
    (OUT / "episode.json").write_text(
        json.dumps(
            {
                "seed": SEED,
                "scenario": str(scene_path),
                "recipe": str(recipe_path),
                "physics_timestep_s": float(a.opt.timestep),
                "physics_threading": physics_threading,
                "physics_max_timestep_s": PHYSICS["timestep_s"],
                "physics_contact_timestep_s": PHYSICS["timestep_s"],
                "physics": shared_physics.record(a),
                "physics_sim_seconds_by_timestep": physics_time_by_dt,
                "control_period_s": dt,
                "stop": stop,
                **({"physics_failure": physics_failure} if physics_failure is not None else {}),
                "success": success,
                "sim_s": float(d.time) - t0,
                "wall_s": time.time() - wall,
                "runtime_profile": "runtime.pstats" if profiler is not None else None,
                "runtime_cost_s": runtime_cost_s,
                "live_preview_hz": preview_hz,
                "people": [s.results for _, s, _ in humans],
                "native_drop_forecast": native_drop_summary,
                "engine": report,
                "human_model": None if ENGINE_ONLY else os.environ.get("QWEN_MODEL", "Qwen/Qwen3.5-9B"),
                "task_information": (collab_summary or {}).get("task_information"),
                "transport": None if ENGINE_ONLY else ("openrouter" if collab is not None else "local /generate"),
                "collab": collab_summary,
                "motion_source": (
                    "original controller execution + dedicated recipe skills"
                    if os.environ.get("COOKE_ORIGINAL_PNP_DIRECT") == "1"
                    else (
                        "original PnP joint replay + dedicated recipe skills"
                        if os.environ.get("COOKE_ORIGINAL_PNP_OUTPUT")
                        else "dedicated recipe skills"
                    )
                ),
                "n_people": PEOPLE,
                "collision_policy": contact_rules.describe(),
                "policy": (
                    "greedy StateEngine only; zero model calls"
                    if ENGINE_ONLY
                    else "greedy StateEngine; Qwen selects feasible actions only on exceptions"
                ),
                "timing": "free: physics frozen for model calls",
                "human_activity": recorder.activity_summary(),
                "human_blocked": [
                    c.record(float(d.time) - t0, by="robot" if collab is not None and not PAIR_QWEN else "partner")
                    for c in block_clocks
                ],
                "retry_when_clear": [rc.events[-200:] for rc in retry_when_clear],
                **({"human_forced_retracts": [seat.retract.record() for seat in seats]} if seats else {}),
                **({"human_own_stall": collab.person.hold_exit.record()} if seats and not PAIR_QWEN else {}),
                **({"human_own_stall": [person.hold_exit.record() for person in collab.persons]} if PAIR_QWEN else {}),
                **({"seats": [dict(seat=seat.index, label=seat.label, partner=seat.partner.label, decisions=seat.asked,
                                   seed=collab.persons[seat.index].seed) for seat in seats],
                    "seat_rules": collab.seat_rules(),
                    "mutual_stall": mutual_stall.record(float(d.time) - t0)} if mutual_stall is not None else {}),
                "human_active_s": [recorder.activity_summary()["actors"][str(i)]["active_s"] for i in range(PEOPLE)],
                "completion_time_s": completion_time,
                "stability_check_required_s": success_hold_s,
                "idle_cap_s": IDLE_CAP_S,
                "stability_check_elapsed_s": (float(d.time) - t0 - success_since if success_since is not None else 0.0),
                "limitations": [
                    "not an optimal schedule",
                    "kinematic human grasps; common executor collision masks",
                    "shared physical world; identical top view and public state access",
                ],
                **({"standin_ladder": _ladder} if (_ladder := mc.ladder_record()) is not None else {}),
            },
            default=str,
            indent=2,
        )
    )
    from cooke.evaluation.run_metrics import write_metrics

    write_metrics(OUT)
    print("FINAL", stop, float(d.time) - t0, json.dumps(report, default=str), flush=True)
if physics_failure is not None:
    raise SystemExit(1)
