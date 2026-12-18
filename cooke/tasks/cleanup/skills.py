"""The person's Kitchen Cleanup skills (the GR1 human proxy), on the skill library's machinery (human_skills.py).

A skill is a queue of the library's phases (``standin``, ``steps``, ``call``, ``hold``) played by its ``HumanMotionController``:
pick with the stand-in's grasp or a top pinch at a grab point (a kinematic weld within 4.5 cm of the grab point, which
is registered in ``grab_points`` so that the grasp check measures the hand against it), carry, place by lowering the
object's bottom onto what supports it at the destination, open, withdraw. Nothing is teleported by a skill; whether a
task succeeded is decided afterwards by the State Engine from the measured scene (``check``), separate from whether
the motion finished (``motion_ok``).

The hand: by default the one on the object's side (natural_human.side_for); where the work is on the other side of the
body, the hand on the work's side (``side_toward``): the bread rack and the sauce basket on his right, the bin on his
left, a crumb zone or a stain. Carrying across the body to the far end of the table ran out of reach.

Kinds (``catalogue``), each ``<Kind>_<variant>``:

- ``PutAway_<object>``: a sauce bottle into the sauce basket (a lying one is stood up first, in front of the
  shoulder, or put in lying: ``LYING_BOTTLE``), a utensil into the utensil holder, the knife flat onto the dish tray, the clean slice into a bread-rack
  slot (stood on edge), the sauced slice into the bin.
- ``DumpBowl_<bowl>``: the bowl with its leftovers carried over the bin (the leftovers carried with it), tipped
  120 deg so they fall in, then set on the dish tray.
- ``PickUp_<leftover>``: a leftover that missed the bin (lying on the table or the board) picked up and dropped in.
- ``StackDish_<dish>``: an empty bowl onto the bowls' stack on the dish tray, an empty plate into the drying rack.
- ``Sweep_<zone>``: the small broom, held by the back of its head with the bristles down, gathers the zone's loose
  crumbs in a few long strokes along y into the lane in front of the dustpan and pushes them over its lip (strokes
  recomputed from the crumbs' positions, a few rounds); the broom goes back home, turned as it lay. The crumbs move by the sweep effect (effects/cleanup.py: a
  proxy driven by the bristles' motion). That is with CLEANUP_KEEP_BROOM=0; by default (KEEP_BROOM) the broom stays in
  his hand for the next sweep and goes back once he is done sweeping (ReturnTool) or before any other job.
- ``EmptyDustpan_dustpan``: the pan carried by its handle with its crumbs, its open edge over the bin, tipped forward
  until it is empty (at most PAN_TIP_DEG), put back home.
- ``Wipe_<stain>``: the dish towel pressed on the stain and rubbed in circles (firmer after a point that did not
  touch it) until the wipe effect reports it clean; the towel goes back home.
- ``ReturnTool_<tool>``: a cleaning tool left elsewhere, or still in his hand, back to its home.
"""

from __future__ import annotations

import os
import numpy as np
from cooke.human.skill_contract import RecoveryProgress
from . import rules as cr
from cooke.human import human_skills as sk
from cooke.human.human_recovery import SkillRecovery
from cooke.human.human_skills import SkillError, grip, up

from cooke.tasks.cleanup import motion_settings
from cooke.tasks.cleanup.motion_settings import (
    BACK_LEAN_DEG, BASKET_AIM_TRIES, DEPTH_STEPS, DISH_RIGHT_OK_DEG, DISH_RIGHT_TRIES, FLOOR_REACH_M,
    FLOOR_TASKS, KEEP_WAIT_S, MAKE_WAY_AT_REST_M, MAKE_WAY_LIFT_M, MAKE_WAY_M, OVER_REACH_LEAN_DEG,
    OWN_SPOT_OVER_R, PAN_AWAY_M, PLATE_SPOT_TOL, RELEASE_GAP, SPOT_STEP_M, STAND_EASY,
    TAKE_STILL_MPS, TOOL_OFF_M, UPRIGHT_OK_DEG, WAIST_CAPS,
)
from cooke.tasks.cleanup import tool_plans
from cooke.tasks.cleanup.tool_plans import (
    hand_point_at, kept_broom, kept_towel, more_sweeps_for_him, more_wipes_for_him, plan_align,
    plan_dump, plan_empty_dustpan, plan_pass, plan_pick_crumb, plan_return, plan_sweep, plan_take,
    plan_wipe, righted, stand_easy_phase, stray_crumbs, tool_grab, tool_needed, uses_broom,
    uses_towel,
)
from cooke.tasks.cleanup import support_geometry
from cooke.tasks.cleanup.support_geometry import (
    kit_of, lean_over_radius, pinch_world, place_point, set_down_spot, side_toward, spec_of,
    surface_below,
)
from cooke.tasks.cleanup import placement_plans
from cooke.tasks.cleanup.placement_plans import (
    aimed_into, lift_steps, pick_at, plan_pick_up, plan_put_away, plan_stack, precise, reach_step,
    spot_step,
)
from cooke.tasks.cleanup.grip_diagnostics import install_real_sweep, install_same_grip
from cooke.tasks.cleanup import floor_plans
from cooke.tasks.cleanup.floor_plans import floor_pickable, floor_plan, on_floor
from cooke.tasks.cleanup.motion_settings import FLOOR_WALK_M, TOOL_GRABS
from cooke.tasks.cleanup.support_geometry import broom_geo, grab_local, local_point


def catalogue(scene, pass_tools: bool = False, take_from_robot: bool = False) -> dict[str, str]:
    """task id -> what it does, for every object, zone, stain and tool of the task present in the scene; with
    ``pass_tools`` (a person working with the robot, who can be asked), also handing each tool that has a hand-off
    spot to the robot; with ``take_from_robot`` (a person working with the robot), taking any of them out of the robot's
    hand."""
    spec = spec_of(scene)
    name = lambda key: cr.name_of(spec, key)  # noqa: E731  what the person calls it (a job he hands over is said so)
    out = {}
    for item, obj in spec["objects"].items():
        if item not in scene.items:
            continue
        if obj["class"] in ("sauce_bottle", "utensil", "kitchen_tool", "bread"):
            onto = (spec["places"].get(obj["dest"]) or {}).get("mode") == "on"
            out[f"PutAway_{item}"] = f"put the {obj['label']} {'onto' if onto else 'into'} the {name(obj['dest'])}"
        elif obj["class"] in ("bowl", "plate"):
            out[f"StackDish_{item}"] = f"put the empty {obj['label']} onto the {name(obj['dest'])}"
    for item, obj in spec["objects"].items():
        if obj["class"] == "leftover" and item in scene.items:
            out[f"PickUp_{item}"] = f"pick up the spilled {obj['label']} and drop it into the bin"
    for bowl in sorted({o["bowl"] for o in spec["objects"].values() if o["class"] == "leftover"}):
        out[f"DumpBowl_{bowl}"] = (
            f"tip the {spec['objects'][bowl]['label']}'s leftovers into the bin, then put it on the "
            f"{name(spec['objects'][bowl]['dest'])}"
        )
    sets = spec.get("sweep_sets") or ()
    broom = name(sets[0]["broom"]) if sets else "scrub brush"
    towel = next((name(t) for t, c in spec["tools"].items() if (c or {}).get("use") == "wipe"), "grey towel")
    for zone, cfg in spec["crumbs"]["zones"].items():
        out[f"Sweep_{zone}"] = f"sweep the crumbs {cfg['label']} into the dustpan with the {broom}"
    if getattr(scene, "engine", None) is not None and getattr(scene.engine, "state", None):
        for crumb in stray_crumbs(scene):
            into = "the bin" if cr.pans_emptied(spec) else "your dustpan"
            out[f"PickCrumb_{crumb}"] = f"pick up the stray crumb by hand and drop it into {into}"
    for pan in [p for p, cfg in spec["places"].items() if cfg.get("group", p) == "dustpan" and cr.pans_emptied(spec)]:
        label = (spec["tools"].get(pan) or {}).get("label") or (
            "dustpan on the robot's side" if pan.endswith("_r") else "dustpan")  # fmt: skip
        out[f"EmptyDustpan_{pan}"] = f"empty the {label} into the bin and put it back"
    for stain, cfg in spec["stains"].items():
        out[f"Wipe_{stain}"] = f"wipe the {cfg['label']} with the {towel}"
    for tool in spec["tools"]:
        out[f"ReturnTool_{tool}"] = f"put the {name(tool)} back in its place"
    for tool in spec["tools"] if pass_tools else ():
        place = cr.handoff_of(spec, tool)
        if place:
            out[f"PassTool_{tool}"] = f"hand the {name(tool)} to the robot: lay it at {name(place)}"
    for board in spec.get("align", {}):
        out[f"AlignBoard_{board}"] = f"push the {name(board)} square with the table"
    for item in [*spec["objects"], *spec["tools"]] if take_from_robot else ():
        if item in scene.items:
            tool = item in spec["tools"]
            out[f"TakeFromRobot_{item}"] = (f"take the {name(item)} the robot holds out to you"
                                            + (" and put it back in its place" if tool else
                                               " and set it down in front of you"))  # fmt: skip
    return out


def plan(task: str, scene, human, arg: str | None = None) -> tuple[list[dict], dict]:
    """The phases of ``task`` and its bindings; raises SkillError when it cannot be planned now. While the broom stays
    in his hand between sweeps (KEEP_BROOM), a job that does not use it (``uses_broom``) puts it back home first; one
    of his tools lying against or over the object he takes is put back home before (tools_off). The task's own object
    lying on the floor is picked up from there first (floor_plan)."""
    kind, _, variant = task.partition("_")
    if kind in FLOOR_TASKS and variant in scene.items and on_floor(scene, variant):
        phases, info = floor_plan(task, scene, human, arg)
    else:
        phases, info = plan_kind(task, scene, human, arg)
    if kind in ("PutAway", "StackDish", "DumpBowl", "PickUp"):
        off, tools = tools_off(scene, human, variant)
        if tools:
            phases, info = off + phases, dict(info, tools=[*info.get("tools", ()), *tools])
    held = kept_broom(scene, human)
    if held is not None and not uses_broom(scene, task) and more_sweeps_for_him(scene, human):
        raise SkillError("the brush in your hand first: a sweep within your reach is left")
    if held is not None and not uses_broom(scene, task):
        phases = tool_plans.home_steps(scene, held[0]) + phases
    towel = kept_towel(scene, human)
    if towel is not None and not uses_towel(scene, task) and more_wipes_for_him(scene, human, ""):
        raise SkillError("the towel in your hand first: a wipe within your reach is left")
    if towel is not None and not uses_towel(scene, task):
        phases = tool_plans.home_steps(scene, towel[0]) + phases
    return phases, info


def tools_off(scene, human, item: str) -> tuple[list[dict], list[str]]:
    """(phases, tools): each of his cleaning tools (kit_of: the broom, the dustpan, the towel) lying away from its home
    (more than PAN_AWAY_M) against or over ``item`` (their footprints TOOL_OFF_M apart at most) is taken back home
    before he takes ``item``, as a person lifts his dustpan off the bread before he takes the bread. (In one run
    the robot had set the dustpan down on the board's far half, its lip over the sauced bread; taking
    the bread from under it, he tipped the pan upside down, put it home so before sweeping, and every stroke after
    pushed the crumbs at its back: sweeps of 179 and 240 s, 28/39 at the sim cap; other runs the same.)"""
    kit = support_geometry.kit_of(scene)
    lo, hi = scene.box(item)
    tools = []
    for tool in dict.fromkeys((kit["broom"], kit["pan"], kit["towel"])):
        if tool == item or not scene.in_play(tool) or human.held_side(tool) is not None:
            continue
        if float(np.linalg.norm(scene.centre(tool)[:2] - np.asarray(scene.engine.home[tool][:2], float))) <= PAN_AWAY_M:
            continue
        tlo, thi = scene.box(tool)
        if max(lo[0] - thi[0], tlo[0] - hi[0], lo[1] - thi[1], tlo[1] - hi[1]) <= TOOL_OFF_M:
            tools.append(tool)
    phases = []
    for tool in tools:

        def allow(h, t=tool):
            h.allowed = set(h.allowed or ()) | {t}

        phases += [dict(kind="call", fn=allow)]
        phases += pick_at(human, tool, tool_grab(scene, tool), f"the {tool} off the {item} first",
                          side=side_toward(scene, lambda t=tool: scene.centre(t)), top=True)  # fmt: skip
        phases += [lift_steps(tool, 0.06, f"lift the {tool}")] + tool_plans.home_steps(scene, tool)
        phases += [dict(kind="call", fn=lambda h, t=tool: h.allowed.discard(t))]
    return phases, tools


def plan_kind(task: str, scene, human, arg: str | None = None) -> tuple[list[dict], dict]:
    kind, _, variant = task.partition("_")
    if kind == "PutAway":
        return plan_put_away(scene, human, variant)
    if kind == "StackDish":
        return plan_stack(scene, human, variant)
    if kind == "DumpBowl":
        return plan_dump(scene, human, variant)
    if kind == "PickUp":
        return plan_pick_up(scene, human, variant)
    if kind == "Sweep":
        return plan_sweep(scene, human, variant)
    if kind == "PickCrumb":
        return plan_pick_crumb(scene, human, variant)
    if kind == "EmptyDustpan":
        return plan_empty_dustpan(scene, human, variant or None)
    if kind == "Wipe":
        return plan_wipe(scene, human, variant)
    if kind == "ReturnTool":
        return plan_return(scene, human, variant)
    if kind == "PassTool":
        return plan_pass(scene, human, variant)
    if kind == "TakeFromRobot":
        return plan_take(scene, human, variant)
    if kind == "AlignBoard":
        return plan_align(scene, human, variant)
    raise SkillError(f"unknown clean-up task {task}")


class _RunnerContacts:
    """The shared-executor contact hook for the clean-up runners: their own contact policy
    (cleanup_common.install_contact_policy) already owns the pairs, so refresh/bind do nothing here. A caller with the
    shared contact_rules.ContactPolicy passes it to CleanupSkills instead (``contact_policy=``)."""

    def refresh(self) -> None:
        pass

    def bind(self, owner, human) -> None:
        pass


class _ProxyGroups:
    """The engine HumanMotionController consults before it carries a group (``supported_items``: the shared library's
    check that an assembled sandwich stack is still together). The clean-up's groups are proxies its skills declare (a
    bowl's leftovers, the dustpan's crumbs: ``human.group``), carried with the grasped item as in the shared
    execution audit; every other attribute is the clean-up state's own."""

    def __init__(self, engine, human):
        self._engine, self._human = engine, human

    def supported_items(self, base, *, grasp=None):
        group = self._human.group.get(grasp, ()) if grasp is not None else ()
        return [x for x in (grasp, base, *group) if x is not None]

    def __getattr__(self, name):
        if name.startswith("__") or name in ("_engine", "_human"):
            raise AttributeError(name)
        return getattr(self._engine, name)


def cleanup_contract(spec: dict, task: str):
    """The clean-up task's executor contract (skill_contract.SkillContract, as sandwich_v10's from state_rules): its
    description and its `recovery` profile from the clean-up's atomics.yaml (version 2, `recovery_profiles`)."""
    from cooke.human.skill_contract import SkillContract

    document = dict(version=spec.get("atomics_version", 1), atomics=spec["atomics"],
                    recovery_profiles=spec.get("recovery_profiles") or {})  # fmt: skip
    return SkillContract.from_document(task, document)


class CleanupRecovery(SkillRecovery):
    """The human executor's bounded recovery (human_recovery.SkillRecovery, the scripted "person"
    person's) on a clean-up skill: a grasp, reach or arrival that failed, or a motion that ended with only its
    profile's ``effect_predicates`` missing, is planned again from the measured state (the same object re-observed and
    re-grasped: ``make_phases`` is this module's planner for the same task), within the clean-up contract's limits
    (atomics.yaml ``recovery_profiles``: retries, active recovery seconds). Its policy is the clean-up contract's, not
    the sandwich documents' that SkillRecovery reads. No blocker is moved aside: SkillRecovery's clearing knows the
    sandwich scene's kinds (bread, cheese, sauce) and boards; here a blocked task fails as before and is offered again."""

    def __init__(self, scene, human, task, info, make_phases):
        held = make_phases if motion_settings.KEEP_BROOM and task.startswith("Sweep_") else None
        super().__init__(scene, human, task, info, make_phases, held)
        self.policy = cleanup_contract(spec_of(scene), task).recovery
        self.progress = RecoveryProgress(self.policy) if self.policy else None

    def obstructions(self, h):
        return []

    def available(self, item):
        """SkillRecovery.available, except that the task's own object on the floor near him is his to pick up (the
        library admits only a sandwich's bread, cheese and filling from the floor: floor_plan)."""
        reason = super().available(item)
        if (reason is not None and item == self.item and "support height" in reason and item in self.scene.items
                and on_floor(self.scene, item) and floor_pickable(self.scene, self.human, item) is None):  # fmt: skip
            return None
        return reason


def install_hand_trace(scene, human, path: str) -> None:
    """(debugging) one JSON line every 10 carry ticks while a hand holds a tool: per hand the hand body's pose, the
    pinch, closure, the natural grasp state, wrist / extra turns; per held tool its body pose (world)."""
    import json

    carry0, tick = human._carry, {"n": 0}
    fh = open(path, "a")

    def r(x):
        return [round(float(v), 4) for v in np.ravel(x)]

    def carry():
        carry0()
        tick["n"] += 1
        if tick["n"] % 10 or not human.attached:
            return
        d, nat = scene.data, human.natural
        row = dict(t=round(float(d.time), 2), actor=getattr(scene, "actor_label", None), hands={}, tools={})
        for s_ in "lr":
            p, R = human._hand_pose(s_)
            ext = (getattr(human, "extra_rot", {}) or {}).get(s_)
            wr = (getattr(human, "wrist_rotation", {}) or {}).get(s_)
            row["hands"][s_] = dict(p=r(p), R=r(R), pinch=r(pinch_world(human, s_)), closure=round(float(human.body.closure[s_]), 3),
                                    held=human.body.held[s_], kind=None if nat is None else nat.kind.get(s_),
                                    item=None if nat is None else nat.item.get(s_),
                                    carried=nat is not None and s_ in nat.carried_grasps,
                                    wrist=None if wr is None else r(wr), extra=None if ext is None else r(ext))  # fmt: skip
        for name, (s_, rel_p, rel_R) in human.attached.items():
            b = human.body_id[name]
            row["tools"][name] = dict(hand=s_, p=r(d.xpos[b]), R=r(d.xmat[b]), rel_p=r(rel_p), rel_R=r(rel_R),
                                      mpinch=r(human.measured_pinch(s_)),
                                      carry=(getattr(human, "_carry_dbg", {}) or {}).get(name))  # fmt: skip
        fh.write(json.dumps(row) + "\n")
        fh.flush()

    human._carry = carry


class CleanupAdapter:
    """Kitchen Cleanup's human adapter (human_skills.SandwichAdapter is the reference): its scene, skills, planner and
    the exceptions it keeps from the shared human. Each exception below says what failed without it."""

    def __init__(self, effects=None, pass_tools: bool = False, take_from_robot: bool = False):
        self.effects, self.pass_tools, self.take_from_robot = effects, pass_tools, take_from_robot

    def build_scene(self, model, data, engine, fixtures):
        self.engine = engine
        self.scene = sk.SkillScene.from_engine(model, data, engine, fixtures=fixtures, toaster="toaster_4")
        self.scene.recipe_engine = engine
        self.scene.plate = engine.board or "cutting_board"
        self.scene.cleanup_effects = self.effects
        return self.scene

    def configure_human(self, human):
        human.step_retries = sk.MAX_TRIES
        human.withdraw_low = True
        human.empty_reach_scale = 1.0
        human.loaded_reach_legacy = True
        human.proactive_steps = True
        human.soft_wrist_turns = True
        human.stance_holds = True
        human.loaded_motion_rate = 1.0
        human.motion_rate = float(human.motion_rate)
        human.floor_stance_aheads = (0.4, 0.5, 0.6, 0.7)
        human.floor_stance_laterals = (2.1, 1.7, 2.5, 3.0)
        human.floor_stance_step_m = 0.45
        human.floor_walk_from_m = FLOOR_REACH_M
        human.engine = _ProxyGroups(self.engine, human)
        human.depth_steps = dict(DEPTH_STEPS)
        human.back_lean_limit = BACK_LEAN_DEG
        human.waist_caps = dict(WAIST_CAPS) or None
        install_real_sweep(self.scene, human)
        install_same_grip(self.scene, human)
        if os.environ.get("CLEANUP_HAND_TRACE"):
            install_hand_trace(self.scene, human, os.environ["CLEANUP_HAND_TRACE"])

    def catalogue(self, scene):
        return catalogue(scene, pass_tools=self.pass_tools, take_from_robot=self.take_from_robot)

    def plan(self, *request):
        return plan(*request)

    def details(self, scene, info, task, phases):
        return {}


class CleanupSkills(sk.HumanTaskExecutor):
    """The skill executor for the clean-up: the shared HumanTaskExecutor with CleanupAdapter."""

    def __init__(self, model, data, engine, specs: dict, effects=None, fixtures=None, controller=None,
                 slowdown: float = 1.0, pass_tools: bool = False, take_from_robot: bool = False, *,
                 contact_policy=None, actor_id: str = "human"):  # fmt: skip
        self.pass_tools = bool(pass_tools)
        self.take_from_robot = take_from_robot
        self.recovery = True
        super().__init__(
            model,
            data,
            engine,
            specs,
            fixtures,
            controller,
            slowdown,
            contact_policy=_RunnerContacts() if contact_policy is None else contact_policy,
            actor_id=actor_id,
            adapter=CleanupAdapter(effects, self.pass_tools, take_from_robot),
        )
        self.human.shield_others = lambda keep, items: None
        self.human.shield = set()

    def start(self, task: str, arg: str | None = None, *, start_check=None) -> str | None:
        """HumanTaskExecutor.start, its 'hands up, ready' transit before each next skill aimed in front of where he stands now
        (the library fixes those points once; after he had stepped they were out of reach and failed every task after
        it, in one episode: 8.5 cm, six tasks in a row; without the transit, the arm left over the basket's far corner
        found no way to the next bottle: 30.9 cm). An empty hand starts unturned: a skill that failed part way through a
        tilt left its wrist turned (only _finish clears it), and every later transit was 4.6-4.9 cm out of reach
        (solo r9)."""
        if not self.human.attached:
            self.human.extra_rot = {"l": None, "r": None}
        natural = getattr(self.human, "natural", None)
        if natural is not None:
            natural.side_last, natural.side_done = {}, {}
        base = self.data.xpos[self.model.body("base").id]
        R = self.data.xmat[self.model.body("base").id].reshape(3, 3)
        top = self.scene.top(self.scene.plate) + 0.15
        self.rest_pinch = {
            s: np.r_[(base + R @ np.array([0.30, y, 0.0]))[:2], top] for s, y in (("l", 0.16), ("r", -0.16))
        }
        error = super().start(task, arg, start_check=start_check)
        if error is None and self.human.queue and STAND_EASY and self.pnp_replay is None:
            self.human.queue.extend(stand_easy_phase())
        if (error is None and self.human.queue and self.pnp_replay is None and self.recovery
                and cleanup_contract(spec_of(self.scene), task).recovery is not None):  # fmt: skip
            recovery = CleanupRecovery(self.scene, self.human, task, self.current["info"],
                                       lambda: self.adapter.plan(task, self.scene, self.human, arg)[0])  # fmt: skip
            self.human.queue = recovery.wrap(self.human.queue)
        if (
            error is None
            and self.human.queue
            and self.pnp_replay is None
            and not self.current["info"].get("from_floor")
        ):
            rest = self.rest_pinch

            def ready(hh):
                return {s: dict(zip(("x", "y", "z"), map(float, hh.frame.point(rest[s]))))
                        for s in ("l", "r") if hh.body.held[s] is None}  # fmt: skip

            self.human.queue.insert(0, dict(kind="steps", name="hands up, ready", steps=[ready], optional=True))
        kind, _, item = task.partition("_")
        if (kind == "PutAway" and (spec_of(self.scene)["objects"].get(item) or {}).get("class") == "utensil"
                and False):  # the cutlery step: off (refactor stage 5: was CLEANUP_CUTLERY_STEP)  # fmt: skip
            self.human.step_toward = True
        return error

    def relax(self) -> None:
        """After a skill failed with nothing in hand: the waist, arms, head and fingers go back to rest and the wrists
        unturned, as after a skill that succeeded (the library's _finish retract; its block skips it). Reported as a
        ``Recover_posture`` row. (Solo r9: a regrasp failed half way through a tilt; with the wrist still turned and
        the waist bent, every later task's first move was 4.6-4.9 cm out of reach.)"""
        h = self.human
        if h.attached:
            return
        h.blocked_reason, h.failed = None, None
        h.begin(floor_plans.stand_up_phases(h) + [dict(kind="call", fn=lambda hh: None)], self.execution_time)
        self.current = dict(task="Recover_posture", info=dict(recovery=True), t_start=float(self.data.time),
                            track=dict(max_tilt_deg=0.0, nozzle_over_bread_s=0.0, blade_contact_s=0.0, lever_mm=0.0,
                                       toasting=False, robot_touched=False, cut=False))  # fmt: skip

    def make_way(self, robot_xy) -> bool:
        """While he waits for the robot working where he works: a hand of his still out over the table within MAKE_WAY_M
        (xy) of where the robot works (``robot_xy``: world points) goes up and back to its rest point in front of him,
        keeping what it holds, as a person draws his hands back from under an arm. Reported as a
        ``Recover_make_way`` row. Returns whether it started. (In a perturbation run the robot parked its
        gripper 10 cm over the brush he swept with; his sweep done, he stood holding the brush there waiting for it to
        leave, and its way home ran into his arm: re-sent home every 6 s, it stayed for the rest of the episode.)"""
        h = self.human
        if self.current is not None or robot_xy is None or not len(robot_xy):
            return False
        pts = np.asarray(robot_xy, float).reshape(-1, 2)
        base = self.data.xpos[self.model.body("base").id]
        R = self.data.xmat[self.model.body("base").id].reshape(3, 3)
        top = self.scene.top(self.scene.plate) + 0.15
        rest = {s: np.r_[(base + R @ np.array([0.30, y, 0.0]))[:2], top] for s, y in (("l", 0.16), ("r", -0.16))}
        sides = []
        for s in ("l", "r"):
            if h.body.engaged[s] is None:
                continue
            p = h.frame.world_point(h.body.pinch(s))
            near = float(np.min(np.linalg.norm(pts - p[:2], axis=1))) <= MAKE_WAY_M
            if near and float(np.linalg.norm(p - rest[s])) > MAKE_WAY_AT_REST_M:
                sides.append(s)
        if not sides:
            return False

        def at(hh, world):
            return {s: dict(zip("xyz", map(float, hh.frame.point(world(hh, s))))) for s in sides}

        def lift(hh):
            return at(hh, lambda h2, s: h2.frame.world_point(h2.body.pinch(s)) + np.array([0.0, 0.0, MAKE_WAY_LIFT_M]))

        def back(hh):
            return at(hh, lambda h2, s: rest[s])

        h.blocked_reason, h.failed = None, None
        h.begin([dict(kind="steps", name="make way for the robot", steps=[lift, back])], self.execution_time)
        self.current = dict(task="Recover_make_way", info=dict(recovery=True), t_start=float(self.data.time),
                            track=dict(max_tilt_deg=0.0, nozzle_over_bread_s=0.0, blade_contact_s=0.0, lever_mm=0.0,
                                       toasting=False, robot_touched=False, cut=False))  # fmt: skip
        return True

    def recover(self, *, alternate=False) -> str | None:
        """After a skill stopped with an object in hand (its row says ``needs_recovery``): a tool goes back home, any
        other object is put down on the free worktop nearest the hand within his easy reach (set_down_spot; else
        straight below it, kept over the table), and the hand opens. The library leaves such
        a person blocked (the pair runner stops the episode); a person cleaning up alone carries on. The recovery is
        reported as a ``Recover_<object>`` row (no template: the State Engine judges it 'unknown', never a subgoal).
        Returns None when started, else why not."""
        h = self.human
        carried = {m for members in h.group.values() for m in members}
        held = [n for n in h.attached if n not in carried] or list(h.attached)
        targets = getattr(self, "recovery_spots", None)
        if alternate:
            if not held or not targets or held[0] not in targets:
                return "no previous parking destination for the held item"
            item = held[0]
            try:
                xy, bottom = support_geometry.free_spot(self.scene, item, support_geometry.near_him(self.scene, self.scene.centre(item)[:2]),
                                       avoid=targets[item])
            except SkillError as exc:
                return str(exc)
        if targets is not None:
            targets.clear()
        h.blocked_reason, h.failed = None, None
        self.current = None
        steadying, h.steady_side = getattr(h, "steady_side", None), None
        if not held:
            h.state = "done"
            return None
        item = held[0]
        let_go = ([dict(kind="steps", name="let go of the dustpan",
                        steps=[grip(lambda hh: steadying, 1.0), up(lambda hh: steadying, 0.06)])]
                  if steadying else [])  # fmt: skip (plan_sweep's steady hold: that hand opens first)
        tools = [n for n in held if n in self.engine.spec["tools"]]
        if item in tools and not alternate:
            if targets is not None:
                targets.update((t, self.engine.home[t][:2].copy()) for t in tools)
            phases = [dict(kind="call", fn=precise)] + let_go + [p for t in tools for p in tool_plans.home_steps(self.scene, t)]
        else:
            if not alternate:
                xy, bottom = set_down_spot(self.scene, item)
                if targets is not None:
                    targets[item] = xy.copy()
            phases = [dict(kind="call", fn=precise)] + let_go + placement_plans.place_steps(
                self.scene,
                item,
                lambda: xy,
                lambda: bottom if bottom is not None else surface_below(self.scene, item, xy),
                f"put the {item} down",
                over_m=RELEASE_GAP,
            )
            if alternate:
                phases.extend(p for tool in tools if tool != item for p in tool_plans.home_steps(self.scene, tool))
        h.begin(floor_plans.stand_up_phases(h, item) + phases, self.execution_time)
        self.current = dict(task=f"Recover_{item}", info=dict(item=item, grasp=item, recovery=True),
                            t_start=float(self.data.time), track=dict(max_tilt_deg=0.0, nozzle_over_bread_s=0.0,
                            blade_contact_s=0.0, lever_mm=0.0, toasting=False, robot_touched=False, cut=False))  # fmt: skip
        return None

    def drop(self) -> str | None:
        """After the recovery's put-down failed too: the hand opens where it is and the object drops the few cm onto
        what is under it, so the person can carry on. (In one run the robot knocked the hot sauce beside the
        side plate the person was carrying; the carry over it and the put-down beside it were both out of reach, and
        the episode ended at 4.6 s.) Reported as a ``Recover_drop_<object>`` row. Returns None when started, else
        why not."""
        h = self.human
        held = [n for n in h.attached if h.held_side(n) is not None]
        h.blocked_reason, h.failed = None, None
        self.current = None
        if not held:
            return "nothing in a hand to let go of"
        item = held[0]
        side = h.held_side(item)
        h.begin([dict(kind="steps", name=f"let the {item} go where it is", steps=[grip(lambda hh: side, 1.0)])],
                self.execution_time)  # fmt: skip
        self.current = dict(task=f"Recover_drop_{item}", info=dict(item=item, grasp=item, recovery=True),
                            t_start=float(self.data.time), track=dict(max_tilt_deg=0.0, nozzle_over_bread_s=0.0,
                            blade_contact_s=0.0, lever_mm=0.0, toasting=False, robot_touched=False, cut=False))  # fmt: skip
        return None
