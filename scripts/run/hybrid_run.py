"""Human State Engine + model and robot model collaboration.

Speech is delivered at the tick its action is applied. --experiment selects task,
agent prompt profiles, first-turn order, recurring triggers and recording settings.
Existing skill, PnP and physics execution paths remain in use. See docs/run_config.md.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/run"))

import mujoco  # noqa: E402
from OpenGL import GL  # noqa: E402  bind GL before scene builders load optional dependencies
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from cooke.runtime.run_spec import task_paths
from cooke.runtime.sync_worker import SyncWorker

SCENARIO, SCRIPT = task_paths()
PREFIX = "prop_"
START_SETTLE_S = 0.25
PERSON_ERROR_RATE = 0.10
STALL_S = 120.0
GRID_CELL = (320, 240)
ROBOT_GOAL_SUFFIX = (
    " When you believe the sandwich is finished and served, say 'the sandwich is ready' to the person "
    "and set all move_eef targets to null. The task evaluator determines completion."
)
DONE_WORDS = re.compile(r"\b(sandwich|it)('s| is) (ready|done|finished|served)\b|\b(all done|enjoy)\b", re.I)
from cooke.robot.model_robot import ROBOT_LIMITS  # noqa: E402
from cooke.human.repeat_mask import RepeatMask  # noqa: E402
from cooke.runtime import shared_physics  # noqa: E402
from cooke.runtime import wall_clock  # noqa: E402
from cooke.runtime.physics_guard import PhysicsFailure, PhysicsGuard  # noqa: E402
from cooke.human.person_seat import (  # noqa: E402
    JobWatch,
    PeriodicAsk,
    PersonSeat,
    RobotPartner,
    SeatHooks,
    SinceDecisionAsk,
    decide_together,
)


from scripts.run.hybrid_cli import parse_args
from scripts.run.hybrid_output import EpisodeOutput, attribute_failures, coordinate_metrics, slot_actors
from scripts.run.hybrid_video import FPS, Video, _jpeg


class Protocol:
    """Applied model speech is immediately available to the partner."""

    def __init__(self):
        self.name = "immediate-v1"
        self.robot_seen = 0
        self.sent = []
        self.violations = []
        self.clearance_since = None
        self.clearance_blocked = False
        self.clearance_free_since = None
        self.clearance_message = None
        self.clearance_replies = []
        self.clearance_events = []

    def update_clearance(self, blocked, now):
        """Record a physical obstruction; the human policy chooses whether to speak."""
        self.clearance_blocked = blocked
        if blocked:
            self.clearance_free_since = None
            if self.clearance_since is None:
                self.clearance_since = now
                self.clearance_message = None
                self.clearance_replies = []
                row = dict(kind="clearance_blocked", t=now, source="shared_space_guard")
                self.clearance_events.append(row)
                return row
        elif self.clearance_since is not None:
            if self.clearance_free_since is None:
                self.clearance_free_since = now
            if now - self.clearance_free_since >= 0.5:
                row = dict(
                    kind="clearance_resolved",
                    t=now,
                    wait_s=now - self.clearance_since,
                    criterion="physical_space_clear",
                )
                self.clearance_events.append(row)
                self.clearance_since = self.clearance_free_since = None
                return row
        return None

    def clearance_observation(self, now, t0):
        if self.clearance_since is None:
            return None
        return dict(
            blocked=self.clearance_blocked,
            since_s=round(self.clearance_since - t0, 2),
            wait_s=round(now - self.clearance_since, 2),
            last_own_utterance=(
                dict(
                    text=self.clearance_message["text"],
                    said_s=round(self.clearance_message["said"] - t0, 2),
                    delivered_s=round(self.clearance_message["due"] - t0, 2),
                    delivered=self.clearance_message["due"] <= now,
                )
                if self.clearance_message
                else None
            ),
            partner_replies=self.to_person(self.clearance_replies, t0),
        )

    def person_says(self, talk, text: str, now: float) -> None:
        talk.say("person", text, now)
        self.said(text, now)

    def said(self, text: str, now: float, label: str = "person") -> None:
        """His line went onto the channel (the seat says it: PersonSeat.say)."""
        self.sent.append(dict(speaker=label, said_t=now, delivered_t=now, words=len(text.split())))
        if self.clearance_blocked:
            self.clearance_message = dict(text=text, said=now, due=now)

    def robot_lines(self, talk, now: float) -> list:
        out, self.robot_seen = talk.since(self.robot_seen, "robot")
        self.heard(out)
        return out

    def heard(self, out: list) -> None:
        """New lines of his partner (the seat's talk cursor reads them: PersonSeat.hear)."""
        self.sent.extend(dict(speaker=x.who, said_t=x.t, delivered_t=x.t, words=len(x.text.split())) for x in out)
        if self.clearance_since is not None:
            self.clearance_replies = (self.clearance_replies + out)[-4:]

    @staticmethod
    def to_person(lines, t0: float) -> list[dict]:
        return [dict(t=round(line.t - t0, 1), text=line.text) for line in lines]

    @staticmethod
    def ask_person(
        new_robot_lines, idle_due: bool, busy: bool, blocked: bool = False, wake_message: bool = True
    ) -> bool:
        """New replies, or a sim-time deadline while idle or physically blocked."""
        return (wake_message and bool(new_robot_lines)) or (idle_due and (not busy or blocked))


class IdleRobot:
    """The solo baseline keeps the robot at its reset pose without policy calls."""

    run = None
    runs = ()
    finished = True
    instructions = notes = ""

    def update(self, targets):
        pass

    def finish(self, *args):
        return {"llm_calls": 0, "decisions": 0}


def robot_call_limit_reached(robot, limit, human_only=False):
    """Stop the whole collaborative episode at the robot's decision budget."""
    run = getattr(robot, "run", None)
    return not human_only and run is not None and run.calls >= limit


def call_cap_action(robot, limit, policy="stop", human_only=False, frozen=False):
    """What the robot's spent call budget does now: None (budget left, or already frozen), "stop" or "freeze".

    ``--at-robot-call-cap stop`` (default) ends the episode, as before. ``freeze`` (opt-in) makes no
    more robot model calls and holds the arms where they are while the person carries on.
    """
    if not robot_call_limit_reached(robot, limit, human_only):
        return None
    if policy == "freeze":
        return None if frozen else "freeze"
    return "stop"


def robot_motion_blocks_served(robot, frozen):
    """A robot motion still playing defers "served"; a frozen robot's unfinished motion never plays again."""
    return not frozen and getattr(getattr(robot, "executor", None), "motion", None) is not None


def robot_block(space_reason: str | None, stopped: bool) -> tuple[bool, str | None]:
    """What the blocked rule's clock (BlockClock: decide at 1 s, give up at 15 s, episode.json human_blocked by the
    robot) counts: only a pause the robot's body causes (the shared-space guard's reason), as on the other tasks. The
    person's own executor holds (skills.human.blocked_reason, e.g. an unreachable hand pose) still pause him but are
    not the robot's blocking (counting them made the person give up with "the robot kept your way blocked")."""
    held = bool(space_reason) and not stopped
    return held, space_reason if held else None


def frozen_by_robot(seat) -> str | None:
    """Sandwich H+R: an empty-hand skill that failed against the robot ("shared space: ...") without a retreat stands
    frozen where it failed. The executor keeps such a task running (HumanTaskExecutor: a shared-space result is no
    terminal empty-hand motion), block() keeps the measured pose when no reach failure is set, the guard sees no motion
    to pause (so robot_block counts nothing and the blocked rule never gives the job up), give_up_job took the failure
    for one that had retreated already, and his stop only pauses. In a final run (Astra, latency-free, silent),
    PlaceFilling_pickle failed at 81.67 s in its pinch against the robot's left gripper and he stood there to the sim
    cap (77.5 s), stopping and waiting. The same class as a Canape stuck hold, here as Sandwich's adapter.
    Returns the hold's reason, or None. Only the H+R model person with the robot (his seat has the retract
    relief): the references and the Qwen H-H seats are unchanged."""
    if seat.partner.kind != "robot" or seat.retract is None:
        return None
    skills = seat.host.skills
    runner = skills.human
    if skills.current is None or runner.attached or skills.pnp_replay is not None:
        return None
    if getattr(runner, "state", None) != "blocked" or getattr(runner, "frames", None):
        return None
    failed = str(runner.failed or "")
    return (runner.blocked_reason or failed) if failed.startswith("shared space:") else None


class Person:
    """One model person of an episode, beside his seat (simulation/person_seat.PersonSeat): his executor and what the
    host keeps per person. The H-R episode has one; the Qwen H-H episode (pair_qwen_run.py) two. What a person owns as
    a rule state (talk cursor, ask time and reason, own stop, block clock, retract relief, own-stall clock, hold
    ladder) is on ``seat``; this object holds the rest that was a singleton on the Episode."""

    def __init__(self, index: int, model, skills, hold: dict, actor: str = "human", folder: str = "human"):
        self.index, self.model, self.skills, self.hold = index, model, skills, hold
        self.actor, self.folder = actor, folder
        self.seat = self.agent = self.qwen = self.catalogue = self.card = self.gr1_act = None
        self.top_azimuth = 180.0
        self.camera_prefix = ""
        self.protocol = Protocol()
        self.clock = 0.0
        self.paused, self.pause_reason, self.pause_target = False, None, None
        self.space_reason = None
        self.settle_until = -math.inf
        self.k = 0
        self.last_grid = None
        self.last_result = None
        self.history: list[dict] = []
        self.latencies: list = []
        self.timeline_rows: list = []
        self.metrics = dict(rejected=0, stalled=0, hallucinated=0, invalid_outputs=0, repairs=0)
        self.robot_seen = 0
        self.dependency_key = self.recovery_notice = self.retract_memo = None
        self.recipe_blocked = None
        self.avail = self.greedy_scheduling = None
        self.inbox_lines: list = []
        self.pending: dict = {}
        self.ladder_tried: list = []
        self.repeat_mask = RepeatMask()


class SeatPolicy:
    """The seat's ``policy`` (PersonSeat.decide calls ``policy.decide(obs, images)``): the host's own call of the
    person's model through his HumanAgent (or the recipe engine), with the host's bookkeeping around it."""

    def __init__(self, episode, person):
        self.episode, self.person = episode, person

    def decide(self, obs, images):
        return self.episode.ask_model(self.person, obs, images)


class SandwichHooks(SeatHooks):
    """Sandwich's part of a model person (hybrid_run.Episode), per seat: ``seat.host`` is his Person. Every method
    is the host's code of before the seat, moved here unchanged; the partner (the robot, or the other person in
    pair_qwen_run) enters only through ``seat.partner``."""

    def __init__(self, episode):
        self.ep = episode

    def busy(self, seat):
        return seat.host.skills.running()

    def blocked(self, seat):
        p = seat.host
        return bool(
            p.protocol.clearance_blocked
            or p.skills.dependency_wait() is not None
            or bool(getattr(getattr(p.skills, "human", None), "blocked_reason", None))
        )

    def task_observation(self, seat, obs):
        return self.ep.observation(seat.host, obs["partner_messages"], obs["recent_dialogue"])

    def images(self, seat):
        return self.ep.decision_images(seat.host)

    def start(self, seat, command):
        return self.ep.start_command(seat.host)

    def put_down(self, seat, command):
        p = seat.host
        cmd = p.pending["cmd"]
        why = p.skills.put_down(cmd.get("destination"))
        p.pending["result"] = (
            f"placing held ingredient temporarily on {cmd.get('destination')}" if why is None else f"rejected: {why}"
        )
        return why

    def stop(self, seat, command):
        seat.host.pending["result"] = "Motion paused with grasp preserved; next decision scheduled"
        return None

    def wait_seconds(self, seat, command):
        return self.ep.hp.wait_seconds(seat.host.pending["cmd"])

    def wait(self, seat, seconds):
        seat.host.pending["result"] = f"wait {seconds:g} s"
        return None

    def continue_(self, seat, command):
        seat.host.pending["result"] = "continue"
        return None

    def inspect(self, seat, command):
        p = seat.host
        reason = p.agent.request_inspection(p.pending["cmd"].get("task_id"))
        p.pending["result"] = f"rejected: {reason}" if reason else "numbered observation requested"
        return reason

    def speech(self, seat, answer, accepted):
        return self.ep.command_applied(seat.host, answer, accepted)

    def said(self, seat, text, t):
        self.ep.person_said(seat.host, text, t)

    def job(self, seat):
        cur = seat.host.skills.current
        return (cur["task"], cur["t_start"]) if cur else None

    def held_by_partner(self, seat, pause_reason):
        frozen = None if pause_reason else frozen_by_robot(seat)
        if frozen:
            return True, frozen
        return robot_block(pause_reason, seat.own_stop)

    def give_up(self, seat, why):
        return self.ep.give_up_job(seat.host, why)

    def retract_case(self, seat):
        return self.ep.retract_case(seat.host)

    def retract_key(self, seat):
        return seat.host.skills.current.get("execution_id")

    def partner_only(self, seat):
        blockers = getattr(self.ep.space_guard, "blockers", None) or [set()] * (seat.index + 1)
        others = set(blockers[seat.index])
        if seat.partner.kind == "person":
            others -= {q.index for q in self.ep.people if q is not seat.host}
        return not others

    def gap_shrinks(self, seat, path):
        if seat.partner.kind == "person":
            return self.ep.space_guard.robot_gap_shrinks(path, actor=seat.index, geoms=seat.partner.geoms())
        return self.ep.space_guard.robot_gap_shrinks(path)

    def stall_state(self, seat, pause_reason):
        return self.ep.own_stall_state(seat.host, pause_reason)

    def stall_text(self, seat, why):
        held = ", ".join(self.held(seat))
        task = seat.host.skills.current["task"]
        return f"held {held} for {seat.own_stall.stall_s:g} s in {task} with no executable job ({why})"

    def stall_exit(self, seat, text, why):
        return self.ep.own_stall_exit(seat.host)

    def held(self, seat):
        return sorted(seat.host.skills.human.attached)

    def ladder_stalled(self, seat, pause_reason):
        return self.ep.ladder_stalled(seat.host, pause_reason)

    def rungs(self, seat):
        return self.ep.ladder_rungs(seat.host)

    def progress(self, seat):
        return sum(1 for r in seat.host.skills.results if r.get("ok"))

    def event(self, seat, event):
        self.ep.seat_event(seat.host, event)



class Episode(EpisodeOutput):
    partner_kind = "robot"

    @property
    def no_robot(self) -> bool:
        """No robot model, arms or prompt: the solo person, or two persons."""
        return bool(self.args.human_only) or self.partner_kind != "robot"

    def __init__(self, args, mode: str, out: Path, reach: dict):

        from cooke.runtime import talk_channel
        from cooke.kitchen.fixture_functions import FixtureFunctions
        from cooke.kitchen.effects.pouring import PourRuleBase
        from cooke.human import human_policy as hp
        from cooke.human import human_skills as sk
        from cooke.tasks.state_base import (
            load_script,
        )

        self.args, self.mode, self.out, self.reach = args, mode, out, reach
        self.hp, self.sk = hp, sk
        out.mkdir(parents=True, exist_ok=True)
        if args.score_calibration:
            calibration = json.loads(Path(args.score_calibration).read_text())
            if not math.isclose(float(calibration["horizon_s"]), args.sim_cap_s, abs_tol=1e-6):
                raise ValueError("score horizon must equal the episode simulation timeout")
            (out / "calibration.json").write_text(json.dumps(calibration, indent=2))
        self.build_world()
        probe, m, d = self.probe, self.model, self.data
        self.fixtures = FixtureFunctions.from_model(m, d)
        self.pouring = PourRuleBase.for_sandwich(m, d)
        self.script = load_script(SCRIPT)
        self.profile = dict(self.script["profile"])
        self.public_task = args.task_information == "public-recipe"
        self.legacy_preference = args.task_information == "legacy-preference"
        self.shared_recipe = hp.public_recipe(self.profile)
        from cooke.tasks.sandwich.state import StateEngine

        self.engine = StateEngine(m, d, SCRIPT, objects=yaml.safe_load(SCENARIO.read_text())["objects"])
        if args.human_only or not self.legacy_preference:
            self.engine.served_cfg = {**self.engine.served_cfg, "robot_says_done": False}
        self.v8 = hasattr(self.engine, "report")
        if hasattr(self.engine, "set_fixtures"):
            self.engine.set_fixtures(self.fixtures)
        self.reveal_rows: list[dict] = []
        self.engine.set_profile(self.profile)
        self.engine.preference_enabled = self.legacy_preference
        self.specs = yaml.safe_load(SCENARIO.read_text())["objects"]
        self.home_q = d.qpos.copy()
        self.home_ctrl = d.ctrl.copy()
        for _ in range(int(0.5 / probe.dt)):
            self._physics()
        self.contact_policy = self.make_contact_policy()
        self.people = self.make_people()
        self.person = self.people[0]
        self.skills = self.person.skills
        self.start_settle_s = 0.0 if args.human_recipe_engine else START_SETTLE_S
        for p in self.people:
            self.model_person_switches(p.skills)
        if self.v8:
            self.set_carriers()
            if hasattr(self.engine, "set_fixtures") and self.fixtures is not None:
                self.engine.set_fixtures(self.fixtures)
            note = str((self.script.get("goal") or {}).get("scene_note") or "")
            if note and note in str(args.robot_goal or ""):
                self.engine.reveal("bottle_set", ["ketchup", "hot_sauce"], t=0.0, source="prompt")
        for p in self.people:
            p.skills.human.update(p.hold)
            p.gr1_act = self._gr1_actuators(p)
        self.robot_ctrl: dict[int, float] = {}
        talk_channel.channel().reset()
        self.talk = talk_channel.channel()
        self.talk.active = args.dialogue_enabled
        self.usage = None
        for p in self.people:
            self.make_human(p)
        from cooke.runtime.run_schedule import DecisionSchedule
        from cooke.runtime.run_spec import prompt_profile, save_resolved

        self.schedule = DecisionSchedule(args.initial_order, args.initial_gap_s)
        from cooke.tasks.sandwich.state import places_for

        self.places = places_for(SCENARIO, self.script)
        self.robot_claims_said: list[dict] = []
        self.lock_conflicts: list[dict] = []
        self._conflict_seen: set = set()
        from cooke.robot import model_robot as mr

        graspable = mr.robot_graspable_bodies(m, PREFIX)
        controller = SimpleNamespace(mj_model=m, mj_data=d, episodes=None, pouring=self.pouring, fixtures=self.fixtures)
        os.environ[mr.RUN_ID_ENV] = "robot"
        from cooke.robot import model_robot_vla as mrv

        if self.no_robot:
            self.robot = IdleRobot()
        else:
            self.robot = mrv.control_factory(args.robot_model, "sandwich")(
                controller, "yam", args.robot_model, finger=probe.finger_drive, arm=probe.arm_drive,
                graspable_bodies=graspable, root=out, scenario=str(SCENARIO), kitchen_layout=probe.layout,
                render_model=self.render_model, human_camera=bool(args.robot_camera3),
                image_max_bytes=args.robot_image_max_bytes,
                replan_s=args.robot_replan_s, timing=(args.timing, None), max_cost_usd=args.robot_max_cost_usd, max_calls=args.robot_calls, infra_retries=getattr(args, "robot_infra_retries", 0),
                provider_history=mr.history_settings(args), api_model=args.robot_api_model,
                goal=(self.shared_recipe + "\n" + (args.robot_goal or "") if self.public_task
                      else args.robot_goal or hp.GOAL + ROBOT_GOAL_SUFFIX),
                require_recording=False, worker=SyncWorker(),
                standin=dict(item="bread_5", destination="plate") if args.robot_model == "scripted" else None,
                settings=dict(experiment="sandwich", mode=mode,
                              robot_shared_execution_guard=False, human_shared_space_guard=True,
                              mujoco_contacts="unchanged", fixture_penetration_guard="unchanged"),
            )  # fmt: skip
            if args.robot_camera3:
                self.robot.render.fixed[mr.me.HUMAN_CAMERA] = mr.me.layout_camera_pose(m, d, SCENARIO, "camera_3")
            if mrv.seat_planner(args.robot_model):
                from cooke.robot import vla_robot_seat

                mrv.attach_seat(self.robot, vla_robot_seat.SandwichSummary(self.engine, self.profile))
        prompts = {p.folder: p.qwen.prompt for p in self.people}
        sources = {p.folder: p.human_sources for p in self.people}
        if not self.no_robot:
            self.robot.policy_instructions, self.robot.goal_override, sources["robot"] = prompt_profile(
                args.robot_prompt, self.robot.policy_instructions, self.robot.goal_override
            )
            if self.public_task:
                self.robot.goal_override = self.shared_recipe
            if not args.dialogue_enabled and "Communication is disabled" not in self.robot.policy_instructions:
                self.robot.policy_instructions += "\n" + talk_channel.ROBOT_NO_DIALOGUE
            if getattr(self.robot, "vla_goal", None):
                self.robot.goal_override = self.robot.vla_goal
            self.robot.usage_log = self.usage
            self.robot.on_applied = self.robot_applied
            prompts.update(robot=self.robot.instructions, robot_goal=self.robot.goal_override)
        save_resolved(out, args, prompts, sources)
        for p in self.people:
            p.skills.scene.robot_partner_present = not args.human_only
        self.plate_guard = None
        if args.shared_plate_guard and not self.no_robot:
            from cooke.human.shared_plate_guard import SharedPlateGuard

            self.plate_guard = SharedPlateGuard(self.skills, self.robot.executor)
            self.robot.executor.shared_workspace_guard = self.plate_guard.robot_reason
        from cooke.human.shared_plate_guard import SharedSpaceGuard, SharedSpaceYield

        executor = getattr(self.robot, "executor", None)
        robot_geoms = (
            []
            if executor is None
            else [
                g
                for g in range(m.ngeom)
                if executor.tracker.body_arm[int(m.geom_bodyid[g])] >= 0 and int(m.geom_group[g]) in (0, 3)
            ]
        )
        self.robot_geoms = robot_geoms
        self.space_guard = SharedSpaceGuard(m, d, [p.skills.human for p in self.people], other_geoms=robot_geoms)
        self.resume_motion = SharedSpaceYield(self.space_guard)
        if executor is not None:
            executor.shared_execution_guard = None
        from cooke.human.human_agent import HumanAgent
        from cooke.runtime.episode_runtime import Recorder

        for p in self.people:
            p.agent = HumanAgent(
                p.skills,
                self.profile,
                catalogue=p.catalogue,
                reach=self.reach,
                policy=p.qwen,
                mode=self.mode,
                scheduler=args.human_scheduler,
                plate_guard=self.plate_guard,
                task_times=json.loads(Path(args.human_task_times).read_text()) if args.human_task_times else None,
            )
        self.recorder = Recorder(out, m, state_hz=args.state_hz, evaluation=self.engine.specification())
        self.contact_policy.record_to(self.recorder, d)
        for p in self.people:
            p.clock = float(d.time)
        if args.pnp_fallback:
            os.environ["COOKE_PNP_ROUTE"] = "fallback"
            os.environ["COOKE_ORIGINAL_PNP_OUTPUT"] = str(out / "pnp")
            os.environ["COOKE_ORIGINAL_PNP_DIRECT"] = "0"

        rm = self.render_model if self.render_model is not None else m
        self.view = self.make_view(rm) if self.render_model is not None else None
        self.rmodel, self.rdata = rm, (self.view.rd if self.view is not None else d)
        for p in self.people:
            p.agent.enable_inspection(rm)
        self.recorder.save_model(rm)
        self.renderer = mujoco.Renderer(rm, GRID_CELL[1], GRID_CELL[0])
        self.big = mujoco.Renderer(rm, 480, 640)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = [0, 1, 1, 0, 0, 0]
        views = out / "views"
        views.mkdir(exist_ok=True)
        self.videos = {}
        if not args.decision_images_only:
            self.videos = dict(human_grid=Video(views / ("human_head.mp4" if args.person_views == "head" else "human_grid.mp4"), (640, 480)),
                               robot_head=Video(views / "robot_head.mp4", GRID_CELL),
                               overview=Video(views / "overview.mp4", (640, 480)))  # fmt: skip
        self.timeline = (out / "timeline.jsonl").open("w")
        self.engine_log = (out / "engine.jsonl").open("w", buffering=1)
        for p in self.people:
            (out / p.folder / "frames").mkdir(parents=True, exist_ok=True)
        self.t0 = float(d.time)
        self.recorder.state(d)
        for p in self.people:
            self.recorder.activity(p.actor, d.time, **p.skills.activity())
        self.done_claimed = False
        self.hooks = SandwichHooks(self)
        self.make_seats()
        self.seat = self.person.seat
        self.person_infra = None
        self.in_call = False

    def make_human(self, p):
        """The person's card, catalogue, model client and policy with its final prompt: the H-R person, built the same
        way for every seat (pair_qwen_run changes only who the partner is: policy_options, partner_text)."""
        from cooke.tasks.state_base import scene_facts, script_facts

        args, mode, out, hp = self.args, self.mode, self.out, self.hp
        facts = script_facts(self.script, self.profile)
        style = args.person_style or self.script.get("person", {}).get("style") or hp.DEFAULT_STYLE
        p.card = (
            self.shared_recipe
            + "\nPrivate scene knowledge (human only): "
            + scene_facts(self.script)
            + " Speak briefly, in at most one short sentence per utterance."
            if self.public_task
            else hp.card(self.profile, facts, style)
        )
        from cooke.tasks.state_rules import human_catalogue

        p.catalogue = human_catalogue(p.skills.tasks)
        p.catalogue = {k: v for k, v in p.catalogue.items() if k != "TakeFromRobot"}
        client = getattr(args, "qwen_client", None)
        if getattr(args, "human_rehearsal", False):
            client = hp.RehearsalClient(args.dialogue_enabled)
        elif args.qwen_endpoint == "openrouter" and not args.human_recipe_engine:
            client = hp.OpenRouterClient(
                args.qwen_model,
                mode,
                list(p.catalogue),
                args.qwen_max_cost_usd,
                reasoning=args.qwen_reasoning,
                reasoning_tokens=args.qwen_reasoning_tokens,
                sampling=args.qwen_sampling,
                provider=args.qwen_provider,
                send_seed=args.qwen_send_seed,
            )
        from cooke.evaluation import job_order

        p.qwen = hp.QwenHuman(out / p.folder, mode, p.catalogue, p.card, args.qwen_url, args.qwen_model,
                                 client=client, views=args.person_views, seed=self.seat_seed(p), max_new_tokens=args.human_max_tokens,
                                 sampling=args.qwen_sampling,
                                 workspace=self.workspace_text(p), robot_timing=args.timing,
                                 job_order=job_order.for_run("sandwich", args.seed), task_family="sandwich",
                                 **self.policy_options(p))  # fmt: skip
        if self.public_task:
            facts = self.shared_recipe
            p.qwen.prompt = hp.system_prompt(
                mode,
                p.catalogue,
                p.card,
                args.person_views,
                self.workspace_text(p),
                public_task=True,
                task_family="sandwich",
                robot_timing=args.timing,
            )
            (out / p.folder / "static_prompt.txt").write_text(p.qwen.prompt)
        if args.human_only:
            p.qwen.prompt = hp.solo_system_prompt(
                p.qwen.catalogue,
                facts,
                self.workspace_text(p) or hp.WORKSPACE,
                args.person_views,
            )
            if args.human_recipe_engine:
                p.qwen.prompt = (
                    "NO MODEL CALLS: goal-directed recipe State Engine selects all commands.\n" + p.qwen.prompt
                )
            (out / p.folder / "static_prompt.txt").write_text(p.qwen.prompt)
        if args.review_completion:
            p.qwen.prompt += (
                "\nReview the action history and current image when checking whether a task is complete."
            )
        if args.obstruction_mode == "quiet":
            p.qwen.prompt += "\nWhen your movement is obstructed, keep your task and grasp, wait quietly, and reassess when space is clear."
        (out / p.folder / "static_prompt.txt").write_text(p.qwen.prompt)
        from cooke.runtime.run_usage import RunUsage
        from cooke.runtime.run_spec import prompt_profile

        if getattr(self, "usage", None) is None:
            self.usage = RunUsage(out)
        p.qwen.usage_log = self.usage
        human_prompt, human_goal, human_sources = prompt_profile(args.human_prompt, p.qwen.prompt)
        from cooke.evaluation.human_rules import with_no_assign

        human_prompt = with_no_assign(human_prompt, args.dialogue_enabled, human_sources)
        if not args.dialogue_enabled:
            human_prompt += "\nCommunication is disabled. Both partners know the full recipe. Choose physical actions from available_tasks and set partner_message to null. Coordinate using visible partner activity."
        if human_goal is not None:
            raise ValueError("Human target comes from task.recipe; use extra_files for human instructions")
        p.qwen.dialogue_enabled = args.dialogue_enabled
        human_prompt = self.partner_text(p, human_prompt)
        p.qwen.prompt = human_prompt
        p.human_sources = human_sources
        (out / p.folder / "static_prompt.txt").write_text(human_prompt)

    def robot_applied(self, now, record):
        self.schedule.mark("robot", now)
        self.recorder.event("decision_applied", now, actor_id="robot", call_id=record["k"])

    def build_world(self) -> None:
        """The scene with one person and the robot rig, at its home keyframe, and the avatar render model."""
        from yam_pick_probe import Probe

        from cooke.human.gr1_mobile_base import stiffen_waist
        from cooke.kitchen.scene_layout import use_layout

        args = self.args
        self.probe = probe = Probe(SCENARIO)
        m = self.model = probe.model
        d = self.data = probe.data
        stiffen_waist(m, 8.0)
        mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
        d.ctrl[:] = m.key("home").ctrl
        mujoco.mj_forward(m, d)
        use_layout("sandwich", SCENARIO)
        self.render_model = None
        if getattr(args, "avatar", True):
            from cooke.human.avatar_render_model import (
                avatar_render_model,
                scenario_scene_kw,
            )

            kw = scenario_scene_kw(SCENARIO, "yam", probe.arm_drive, probe.finger_drive)
            self.render_model = avatar_render_model(m, 1024, **kw)

    def make_contact_policy(self):
        from cooke.human.contact_rules import ContactPolicy

        return ContactPolicy(self.model)

    def make_people(self) -> list:
        """The episode's model persons with their executors: one here, at the scene's human."""
        skills = self.sk.HumanTaskExecutor(
            self.model, self.data, self.engine, self.specs, fixtures=self.fixtures, contact_policy=self.contact_policy
        )
        skills.scene.sauce_clearance = self.args.sauce_clearance
        return [Person(0, self.model, skills, {})]

    def model_person_switches(self, skills) -> None:
        """What only the model person (and his free stand-ins) has, never the recipe-engine person; the same for every
        seat. The far toaster slot's slice is taken from the reference person's stance (human_skills.rack_side_goal);
        he is not asked for his next job until START_SETTLE_S after the last one ended (start_settle_s); a piece he
        takes off the plate goes to a free spot of his board; a lever press from far beyond the lever starts from the
        reference stance; the sauce job prepares its standing poses; the lifted bowl approach and the lowered
        placement (human_skills.HumanMotionController)."""
        args, sk = self.args, self.sk
        skills.human.rack_side_stance = not args.human_recipe_engine
        skills.human.board_spot = not args.human_recipe_engine
        skills.human.lever_stance = not args.human_recipe_engine
        skills.human.sauce_approach = not args.human_recipe_engine
        skills.human.bowl_approach_lift = 0.0 if args.human_recipe_engine else sk.BOWL_APPROACH_LIFT_M
        skills.human.lowered_placement = not args.human_recipe_engine

    def set_carriers(self) -> None:
        self.engine.set_carrier(
            lambda: {n: ("person", v[0]) for n, v in self.skills.human.attached.items()}, actors=("person",)
        )

    def actor_view(self, p, engine_fields: dict) -> dict:
        """The engine's actor names as this person reads them: with the robot they are the engine's own ("person",
        "robot"); pair_qwen_run names the reader "person" and the other one "other_person" at both seats."""
        return engine_fields

    def seat_seed(self, p) -> int:
        """The sampling seed his model calls send (pair_qwen_run: seed + seat)."""
        return self.args.seed

    def no_deeper_applies(self, p) -> bool:
        """Whether the no-deeper rule lifts his pause this tick (blocked_rule: a motion that comes no
        closer to the robot goes on, so he can always draw back from it). Toward the robot: always. pair_qwen_run:
        between two persons as in the scripted pair references, only for one who is drawing back."""
        return True

    def pause_text(self, p, reason):
        """The reason of his pause as his observation shows it: the guard's own text (pair_qwen_run names the two
        bodies from the reader's side)."""
        return reason

    def workspace_text(self, p):
        """What the person's prompt says about the table and where his partner is: the script's person.workspace
        (pair_qwen_run: its H-H card, per seat)."""
        return (self.script.get("person") or {}).get("workspace")

    def policy_options(self, p) -> dict:
        """Extra QwenHuman arguments of a seat (pair_qwen_run: partner_noun and his talk label)."""
        return {}

    def partner_text(self, p, text: str) -> str:
        """The person's final prompt for his partner: the robot's wording is the text itself."""
        return text

    def make_view(self, render_model):
        from cooke.human.avatar_render_model import AvatarView

        return AvatarView(self.model, self.data, render_model)

    def make_partner(self, p):
        """What the person sees of his partner: the robot, through this host's own robot_observed and robot geoms."""
        return RobotPartner(self.robot_observed, self.robot_geoms, lambda: self.robot_frozen_at is not None)

    def seat_options(self) -> dict:
        args = self.args
        return dict(
            talk=self.talk,
            t0=self.t0,
            schedule=(PeriodicAsk if getattr(args, "human_recipe_engine", False) else SinceDecisionAsk)(
                args.idle_ask_s, args.wake_skill_end
            ),
            wake_message=args.human_wake_message,
            wake_obstruction=args.human_wake_obstruction,
            max_decisions=args.human_decisions,
        )

    def make_seats(self) -> None:
        """One seat per person. The block clock is the shared rule for a person his partner blocks (evaluation/
        blocked_rule.py). The own-stall exit and the hold ladder (evaluation/own_stall.py) are the model
        person's only, never the recipe-engine person's: separate clocks that never feed the
        block clock nor episode.json human_blocked. The retract after a block give-up (evaluation/retract_rule.py) is the model person's with a robot partner only; its held seconds stay in the block clock."""
        from cooke.evaluation.blocked_rule import BlockClock

        for p in self.people:
            own_stall = ladder = retract = None
            if not self.args.human_recipe_engine:
                from cooke.evaluation.own_stall import HoldLadder, OwnStallClock

                own_stall, ladder = OwnStallClock(), HoldLadder()
            if not self.args.human_recipe_engine and not self.args.human_only:
                from cooke.evaluation.retract_rule import RetractRelief

                retract = RetractRelief(held_time_only=True)
            p.seat = PersonSeat(
                p.index, SeatPolicy(self, p), p.skills, self.make_partner(p), self.hooks, block_clock=BlockClock(),
                retract=retract, own_stall=own_stall, ladder=ladder, **self.seat_options()
            )  # fmt: skip
            p.seat.host = p
            p.job_watch = None if self.args.human_recipe_engine else JobWatch()

    def partner_lines(self, p, now) -> None:
        """His partner's new lines, every tick: the seat's talk cursor reads them into his inbox; the host records
        their delivery."""
        lines = p.seat.hear()
        p.protocol.heard(lines)
        self.note_robot_claims(lines)
        for line in lines:
            self.recorder.event(
                "dialogue_delivered",
                line.t,
                actor_id=line.who,
                sender=line.who,
                recipient=p.actor,
                text=line.text,
                available_at_tick=self.recorder.tick(line.t),
            )

    def person_due(self, p, now):
        """Why this person is asked now (PersonSeat.due), or None."""
        self.partner_lines(p, now)
        if not self.no_robot and not self.schedule.allows("human", now):
            return None
        if now < p.settle_until and not p.skills.running():
            return None
        watch = getattr(p, "job_watch", None)
        if (watch is not None and watch.armed and p.seat.asked and not p.skills.running() and now < p.seat.next_ask
                and watch.check(now, lambda: self.job_startable(p))):  # fmt: skip
            p.seat.next_ask, p.seat.next_reason = now, "job_available"
        return p.seat.due(now)

    def job_startable(self, p) -> bool:
        """Whether the person could start a job now: the offers his next observation would show (HumanAgent.candidates
        and the repeat mask, as in :meth:`observation`). JobWatch's check while his last answer had none."""
        avail = p.agent.candidates(peers=[(q.model, q.skills, q.hold) for q in self.people])
        avail = p.repeat_mask.apply(avail, float(self.data.time))
        return any(why == "" for why in avail.values())

    def person_decision(self, now):
        """Ask every person who is due on the same frozen state, then apply the answers in seat order
        (person_seat.decide_together; with the robot there is one seat)."""
        due = {}
        for p in self.people:
            reason = self.person_due(p, now)
            if reason is not None:
                due[p.index] = reason
                p.inbox_lines = list(p.seat.inbox)
        if not due:
            return
        seats = [p.seat for p in self.people if p.index in due]
        if len(seats) == 1:
            seat = seats[0]
            seat.human_reason = due[seat.index]
            obs, images = seat.observe(now)
            answer = seat.decide(obs, images)
            self.decision_row(seat.host, answer, seat.apply(float(self.data.time), answer))
            return
        for seat, answer, why in decide_together(seats, now, due=due):
            self.decision_row(seat.host, answer, why)

    def robot_decision(self, now, targets, defer=False):
        if self.no_robot or self.robot_frozen_at is not None:
            return
        self.robot.request_enabled = self.schedule.allows("robot", now)
        self.robot.defer_application = defer
        self.in_call = True
        started = time.time()
        try:
            self.robot.update(targets)
        finally:
            self.progress_wall += time.time() - started
            self.in_call = False
        run = getattr(self.robot, "run", None)
        if run is not None and (getattr(run, "pending", None) is not None or getattr(run, "decisions", None)):
            self.schedule.issue("robot", now)

    def decisions(self, now):
        targets = {}
        if self.no_robot or self.robot_frozen_at is not None:
            self.person_decision(now)
        elif self.schedule.simultaneous:
            self.robot_decision(now, targets, defer=True)
            self.person_decision(now)
            self.robot.defer_application = False
            self.robot.apply_pending(now)
        elif self.schedule.order == "robot_first" and len(self.schedule.applied) < 2:
            self.robot_decision(now, targets)
            self.person_decision(now)
        else:
            self.person_decision(now)
            self.robot_decision(now, targets)
        return targets

    def _gr1_actuators(self, p):
        """The person's own actuators, by the joint names of his model view."""
        h, model = p.skills.human, p.model
        names = set(h.body.names) | set(self.sk.sh.BASE_JOINTS) | set(h.leg_names)
        names.update(
            model.joint(j).name
            for j in range(model.njnt)
            if (model.joint(j).name or "").startswith(("rh_", "lh_")) and "J" in model.joint(j).name
        )
        acts = []
        for u in range(model.nu):
            if model.actuator_trntype[u] == mujoco.mjtTrn.mjTRN_JOINT:
                if model.joint(int(model.actuator_trnid[u, 0])).name in names:
                    acts.append(u)
        return np.array(acts, dtype=int)

    def _physics(self):
        m, d, p = self.model, self.data, self.probe
        if not hasattr(self, "physics_max_timestep"):
            self.physics_max_timestep = float(m.opt.timestep)
        people = getattr(self, "people", ())
        if getattr(self, "contact_policy", None) is not None:
            connecting = self.resume_motion.active
            for i, person in enumerate(people):
                context = person.skills.activity()
                if connecting is not None and connecting.get("actor", 0) == i and "commanded_waypoint" in connecting:
                    context.update(category="active_work", recovery=True, phase="motion_connection", wait_reason=None)
                elif person.paused:
                    context.update(category="wait", wait_reason=person.pause_reason)
                self.recorder.activity(person.actor, d.time, **context)
        guard = self._physics_guard(m, d)
        for _ in range(p.substeps):
            shared_ready = getattr(self, "contact_policy", None) is not None
            if shared_ready:
                for person in people:
                    if not person.paused:
                        person.clock += float(m.opt.timestep)
                    person.skills.before_physics(
                        person.hold, person.clock, paused=person.paused, pause_target=person.pause_target
                    )
                    if person.skills.pnp_replay is not None:
                        self._ctrl()
                self.contact_policy.refresh()
            if shared_ready:
                for person in people:
                    current = person.skills.current or {}
                    self.recorder.control(
                        person.actor,
                        d.time,
                        person.gr1_act,
                        d.ctrl[person.gr1_act],
                        execution_id=current.get("execution_id"),
                        attempt_id=current.get("attempt_id"),
                    )
                if self.partner_kind == "robot":
                    indices = sorted(self.robot_ctrl)
                    self.recorder.control("robot", d.time, indices, d.ctrl[indices])
            guard.step()
            if shared_ready:
                for person in people:
                    person.skills.after_physics()
        if self.fixtures is not None:
            self.fixtures.step(p.dt)
        self.pouring.update(p.dt)
        self.engine.observe()
        if hasattr(self, "recorder"):
            self.recorder.state(d)

    def _physics_guard(self, m, d):
        """The guard every physics step of this episode goes through (physics_guard): the first bad-state warning or
        clock rewind restores the last valid state and raises PhysicsFailure (stop infra_error_physics)."""
        guard = self.__dict__.get("physics_guard")
        if guard is None or guard.data is not d:
            guard = self.physics_guard = PhysicsGuard(m, d, out=getattr(self, "out", None))
        guard.time_origin_s = getattr(self, "t0", None)
        return guard

    def _ctrl(self):
        from cooke.utils.mujoco_utils import calc_mujoco_ctrl_from_qpos, set_mujoco_joint_pos_by_name

        for p in self.people:
            q = self.home_q.copy()
            for jn, value in p.hold.items():
                set_mujoco_joint_pos_by_name(p.model, q, jn, value)
            full = calc_mujoco_ctrl_from_qpos(p.model, q)
            self.data.ctrl[p.gr1_act] = full[p.gr1_act]
        for u, v in self.robot_ctrl.items():
            self.data.ctrl[u] = v

    def _cam(self, renderer, lookat, distance, azimuth, elevation, marks=None, label="head"):
        cam = mujoco.MjvCamera()
        cam.lookat[:] = lookat
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
        renderer.update_scene(self.rdata, cam, self.opt)
        rgb = renderer.render().copy()
        return marks.annotate(renderer, rgb, label) if marks else rgb

    def _named(self, renderer, name, marks=None):
        renderer.update_scene(self.rdata, camera=self.rmodel.camera(name).id, scene_option=self.opt)
        rgb = renderer.render().copy()
        return marks.annotate(renderer, rgb, name.removeprefix("other__")) if marks else rgb

    def human_views(self, marks=None, p=None):
        """The person's decision grid: his head eye view, his two wrist cameras and the top view from his side."""
        from cooke.human.scripted_human import human_eye_pose

        p = p or self.person
        r = self.renderer
        eye = human_eye_pose(p.model, self.data).get("cam_human")
        if eye is not None:
            e, fwd, _, _ = eye
            head = self._cam(r, e + fwd * 0.5, 0.5, math.degrees(math.atan2(fwd[1], fwd[0])),
                             math.degrees(math.asin(float(np.clip(fwd[2], -1, 1)))), marks=marks)  # fmt: skip
        else:
            head = np.zeros((GRID_CELL[1], GRID_CELL[0], 3), np.uint8)
        left = self._named(r, p.camera_prefix + "eye_in_left_hand", marks)
        right = self._named(r, p.camera_prefix + "eye_in_right_hand", marks)
        top = self._cam(r, self.top_lookat(), 1.55, p.top_azimuth, -89.0, marks=marks, label="top")
        return np.concatenate([np.concatenate([head, left], 1), np.concatenate([right, top], 1)], 0)

    def top_lookat(self):
        return np.array([0.62, 0.0, 0.0])

    def head_view(self, marks=None, p=None):
        """The person's own head camera at 640 x 480 (his only input with --person-views head)."""
        from cooke.human.scripted_human import human_eye_pose

        p = p or self.person
        eye = human_eye_pose(p.model, self.data).get("cam_human")
        if eye is None:
            return np.zeros((480, 640, 3), np.uint8)
        e, fwd, _, _ = eye
        return self._cam(self.big, e + fwd * 0.5, 0.5, math.degrees(math.atan2(fwd[1], fwd[0])),
                         math.degrees(math.asin(float(np.clip(fwd[2], -1, 1)))), marks=marks)  # fmt: skip

    def record_frame(self):
        if self.view is not None:
            self.view.sync()
        grid = self.head_view() if self.args.person_views == "head" else self.human_views()
        self.videos["human_grid"].write(grid)
        self.videos["robot_head"].write(self._named(self.renderer, "cam_head"))
        self.data.xpos[self.model.body("base").id]
        self.videos["overview"].write(self._cam(self.big, np.array([0.55, 0.0, 0.05]), 1.9, 235.0, -38.0))
        return grid

    def human_control_observation(self, p) -> dict:
        """Read the controller driving the human pose, separately from its suspended task."""
        paused = bool(p.paused)
        connection = getattr(p.skills.human, "motion_connection_status", None) if paused else None
        running = p.skills.current is not None
        controller = "motion_connection" if connection else "hold" if paused else "task_executor" if running else "idle"
        return dict(
            active_controller=controller,
            status=(
                connection["status"]
                if connection
                else "paused" if paused else p.skills.human.state if running else "idle"
            ),
            reason=self.pause_text(p, p.pause_reason),
            task_clock_s=round(float(p.clock), 3),
            task_clock_advancing=not paused,
            task_phase=p.skills.phase(),
            motion_connection=dict(connection) if connection else None,
        )

    def observation(self, p, partner_messages, recent_dialogue) -> dict:
        """The person's observation. ``partner_messages`` and ``recent_dialogue`` are the seat's (PersonSeat.observe:
        his partner's new lines and the channel's last 16); ``robot_observed`` is the seat's partner, read here after
        the engine observed this tick (the seat reads it before this hook, a tick's release too early)."""
        if self.view is not None:
            self.view.sync()
        p.pending = dict(grid=self.head_view(p=p) if self.args.person_views == "head" else self.human_views(p=p))
        h, eng, _sk = p.skills.human, self.engine, self.sk
        eng.observe()
        snapshot = eng.snapshot()
        st = snapshot.observed
        avail = p.agent.candidates(peers=[(q.model, q.skills, q.hold) for q in self.people])
        avail = p.repeat_mask.apply(avail, float(self.data.time))
        if p.repeat_mask.masked:
            p.agent.candidate_details = {t: d for t, d in p.agent.candidate_details.items() if not avail.get(t)}
        p.greedy_scheduling = p.agent.scheduling
        p.avail = avail
        hands = {}
        for s, label in (("l", "left"), ("r", "right")):
            pinch = h.frame.world_point(h.body.pinch(s)) if h.frame is not None else np.zeros(3)
            hands[label] = dict(pinch_xyz=np.round(pinch, 3).tolist(), holding=h.body.held[s])
        base = self.data.qpos[h.base_adr]
        occupancy = {n: w for n, w in st["where"].items() if not w.startswith(("bowl:", "bread_shelf", "table"))}
        running = p.skills.current["task"] if p.skills.current else None
        engine_fields = dict(
            sandwich=dict(st["sandwich"]),
            assembly_status=eng.assembly_status(snapshot),
            holders=st["holders"],
            object_occupancy=occupancy,
            sauce_beads=st.get("sauce_beads"),
            last_executor_result=p.last_result,
            toaster_state=self.toaster_seen(st),
            bread_states={
                n: dict(
                    location=st["where"].get(n), toast=st.get("toast_levels", {}).get(n), held_by=st["holders"].get(n)
                )
                for n, item in p.skills.scene.items.items()
                if item.get("kind") == "bread"
            },
            running_action_description=p.catalogue.get(running),
        )
        engine_fields["available_tasks"] = [t for t, why in avail.items() if why == ""]
        engine_fields["available_skill_definitions"] = p.agent.candidate_details
        engine_fields["blocked_tasks"] = {t: why for t, why in avail.items() if why}
        detail = eng.item_progress(self.profile, snapshot=snapshot)
        engine_fields.update(
            currently_valid={key: row["done"] for key, row in detail["steps"].items()},
            completed_steps=[key for key, row in detail["steps"].items() if row["done"]],
            remaining_steps=[key for key, row in detail["steps"].items() if not row["done"]],
            ingredient_quantities=detail["quantities"],
            bread_preparation=detail.get("preparation", {}),
            finalization=detail["finalization"],
            unit_semantics=detail["unit_semantics"],
        )
        running = p.skills.current["task"] if p.skills.current else None
        if self.args.human_recipe_engine:
            cmd, why, blocked = p.agent.recipe_choice(avail)
            engine_fields.update(selected_command=cmd, selection_reason=why, recipe_blocked=blocked)
        if engine_fields.get("selected_command") is not None:
            engine_fields["selected_command"]["decision_snapshot_id"] = snapshot.snapshot_id
        engine_fields = self.actor_view(p, engine_fields)
        control = self.human_control_observation(p)
        motion_phase = p.skills.phase()
        if control["active_controller"] == "motion_connection":
            motion_phase = "MOTION_CONNECTION: " + control["status"]
        elif p.paused:
            motion_phase = "PAUSED: " + str(self.pause_text(p, p.pause_reason))
        obs = dict(
            observation_id=p.k,
            decision_snapshot_id=snapshot.snapshot_id,
            sim_time_s=round(float(self.data.time) - self.t0, 2),
            own_action_running=running is not None,
            running_skill=running,
            current_execution=p.skills.execution_observation(),
            human_paused=p.paused,
            human_control=control,
            dependency_wait=p.skills.dependency_wait(),
            put_down_available=p.skills.put_down_offer(),
            safety_hold=self.pause_text(p, p.pause_reason),
            obstruction=p.protocol.clearance_observation(float(self.data.time), self.t0),
            robot_observed=p.seat.partner.observed(float(self.data.time)),
            motion_phase=motion_phase,
            own_state=dict(base_xy_yaw=np.round(base, 3).tolist(), hands=hands),
            camera_calibration="grid: head eye camera (fov 60), left/right wrist cameras on the hands, top view from 1.55 m above the table centre",
            human_engine=engine_fields,
            partner_messages=partner_messages,
            recent_dialogue=recent_dialogue,
            last_delivered_own_message=next((m.text for m in reversed(self.talk.lines) if m.who == p.seat.label), None),
            command_history=p.history[-8:],
        )
        p.pending["obs"] = obs
        return obs

    def dialogue_reveals(self, person_text: str, said_t: float | None = None) -> None:
        """The facts a person line reveals (v8 engine), at its delivery: engine.reveal per fact, logged with whether it
        matches the profile (a wrong answer is a human-proxy failure). The question context is the robot's last line
        said before the person spoke."""
        if not self.v8:
            return
        if self.public_task:
            return
        from cooke.tasks.sandwich.dialogue import reveals_from_line
        from cooke.tasks.sandwich.rules import matches_truth

        said_t = float(self.data.time) if said_t is None else said_t
        last_robot = next((x.text for x in reversed(self.talk.lines) if x.who == "robot" and x.t <= said_t), None)
        for r in reveals_from_line(person_text, last_robot, self.places):
            try:
                self.engine.reveal(r["slot"], r["value"], source="dialogue")
            except ValueError as exc:
                self.reveal_rows.append(dict(t=round(float(self.data.time) - self.t0, 2), slot=r["slot"],
                                             value=r["value"], rejected=str(exc), text=person_text[:200]))  # fmt: skip
                continue
            ok = matches_truth(r, self.profile, self.engine._ambiguous())
            self.reveal_rows.append(dict(t=round(float(self.data.time) - self.t0, 2), slot=r["slot"], value=r["value"],
                                         evidence=r.get("evidence"), matches_truth=bool(ok), text=person_text[:200]))  # fmt: skip

    def _robot_held(self) -> list[tuple[str, dict]]:
        items = {it["name"]: it for it in self.engine.items}
        return [(who[1], items[n]) for n, who in self.engine.state["holders"].items()
                if who and who[0] == "robot" and n in items]  # fmt: skip

    def robot_visible(self) -> str:
        """The robot's visible activity (ace-talk-v1: replaces its private action note): what each gripper holds and
        whether it is above the serving plate."""
        from cooke.runtime.talk_protocol import visible_robot_text

        plate = self.data.xpos[self.engine.serving_plate["body"]]
        rows = []
        for hand, it in self._robot_held():
            gap = float(np.linalg.norm(self.data.xpos[it["body"]][:2] - plate[:2]))
            rows.append((hand, it, "above the serving plate" if gap < 0.15 else "over the table"))
        return visible_robot_text(rows)

    def robot_observed(self) -> dict:
        """Measured visible grippers and held props; no selected targets or private notes."""
        executor = getattr(self.robot, "executor", None)
        hands = {}
        if executor is not None:
            for arm in executor.tracker.arms:
                velocity = np.zeros(6)
                mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, arm.site, velocity, 0)
                hands[arm.spec.side] = dict(
                    position_xyz=np.round(self.data.site_xpos[arm.site], 3).tolist(),
                    velocity_xyz=np.round(velocity[3:], 3).tolist(),
                )
        from cooke.evaluation.blocked_rule import robot_stopped

        return robot_stopped(
            dict(visible_activity=self.robot_visible() if executor is not None else "No robot partner", hands=hands),
            self.robot_frozen_at is not None,
        )

    def note_robot_claims(self, lines) -> None:
        """Robot announcements / offers naming an ingredient become claims; a robot placement on it ends them."""
        from cooke.runtime import talk_protocol as at

        for line in lines:
            acts = at.dialogue_acts(line.text)
            what = at.ingredients_named(line.text)
            if what and ({"announce", "propose"} & set(acts)):
                self.robot_claims_said.append(dict(t=float(line.t), text=line.text, what=what))

    @staticmethod
    def _variant_names(item: dict) -> set:
        """Names used only to annotate measured partner/object conflicts."""
        ing = str(item.get("ingredient") or "")
        return {str(item.get("name")), ing, ing.removeprefix("bread_"), str(item.get("colour") or "")} - {"", "None"}

    def note_lock_conflicts(self, now: float) -> None:
        """A Coordinate event when the robot holds an item the person's running skill is working on."""
        cur = self.skills.current
        if cur is None:
            return
        task = cur["task"]
        kind, _, variant = task.partition("_")
        ing = self.hp.task_ingredient(task)
        for _, it in self._robot_held():
            names = self._variant_names(it) | ({"bread"} if it["kind"] == "bread" else set())
            if variant in names or ing in names:
                key = (task, cur.get("t_start"), it["name"])
                if key not in self._conflict_seen:
                    self._conflict_seen.add(key)
                    self.lock_conflicts.append(dict(t=round(now - self.t0, 2), person_task=task, robot_item=it["name"],
                                                    kind="lock_conflict"))  # fmt: skip

    @staticmethod
    def toaster_seen(st: dict) -> dict | None:
        """The toaster halves he can see: with a multi-half toaster in the scene, only its halves (a parked single-lever
        toaster, like v10's toaster_0 at x = 10 m, is not on the table)."""
        toaster = st.get("toaster") or {}
        halves = {k: v for k, v in toaster.items() if "/" in k}
        return halves or toaster or None

    def bread_left(self) -> dict:
        """Per colour, where the bread slices are (2 per colour at the start; the sandwich needs two of the recipe's colour)."""
        out: dict = {}
        where = self.engine.state["where"]
        for it in self.engine.items:
            if it["kind"] != "bread":
                continue
            w = str(where.get(it["name"], ""))
            key = ("on the serving plate" if w == "serving_plate" else "in the rack" if w.startswith("bread_shelf")
                   else "in a toaster" if w.startswith("toaster") else "held" if w.startswith("held") else "elsewhere")  # fmt: skip
            out.setdefault(str(it.get("colour")), {}).setdefault(key, 0)
            out[str(it.get("colour"))][key] += 1
        return out

    def decision_images(self, p) -> list:
        """The images of this decision (the seat's images hook): his grid, with the numbered marks of an inspection he
        asked for, saved as his frame; the previous frame goes with it."""
        obs, grid = p.pending["obs"], p.pending["grid"]
        marks = p.agent.begin_inspection()
        if marks is not None:
            if self.view is not None:
                self.view.sync()
            grid = self.head_view(marks, p) if self.args.person_views == "head" else self.human_views(marks, p)
        p.agent.finish_inspection(obs)
        path = self.out / p.folder / "frames" / f"{p.k:03d}.jpg"
        _jpeg(grid, path)
        task_views = [grid] if self.args.person_views == "head" else [grid[:240, :320], grid[240:, 320:]]
        if any(float(np.mean(np.max(view, axis=2) > 8)) < 0.05 for view in task_views):
            raise RuntimeError(f"invalid camera readback at {path}: task view is almost entirely black")
        gl_error = int(GL.glGetError())
        if gl_error:
            raise RuntimeError(f"OpenGL error {gl_error} at decision {p.k}; no model call sent")
        p.pending["path"] = path
        return ([str(p.last_grid)] if p.last_grid else []) + [str(path)]

    def ask_model(self, p, obs, images) -> dict:
        """One call of the person's model (the seat's policy.decide), with the host's records of it."""
        new_lines = p.inbox_lines
        p.qwen.call_context = dict(
            sim_s=float(self.data.time) - self.t0,
            reason=p.seat.human_reason or "scheduled",
            message_ids=[i for i, x in enumerate(self.talk.lines) if any(x is y for y in new_lines)],
        )
        engine_cmd = obs["human_engine"].get("selected_command")
        p.recipe_blocked = obs["human_engine"].get("recipe_blocked")
        started = time.monotonic()
        self.in_call = True
        try:
            if self.args.human_recipe_engine:
                resp = dict(
                    command=engine_cmd,
                    command_source="recipe_state_engine",
                    assessment=obs["human_engine"]["selection_reason"],
                    intent=obs["human_engine"]["selection_reason"],
                    choice=engine_cmd.get("task_id") or engine_cmd["type"],
                    partner_message=None,
                    latency_s=0.0,
                )
                folder = self.out / p.folder / f"decision-{p.k:03d}"
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "input.json").write_text(json.dumps(obs, indent=2))
                (folder / "response.json").write_text(json.dumps(resp, indent=2))
                (folder / "images.json").write_text(json.dumps(images))
                p.qwen.turns.append(dict(observation=obs, response=resp))
            else:
                resp = p.agent.decide(obs, images, engine_command=engine_cmd)
        finally:
            self.progress_wall, self.in_call = time.time(), False
        p.latencies.append(resp.get("latency_s"))
        calls, failed = getattr(p.qwen, "calls", 0), getattr(p.qwen, "failed_calls", 0)
        if calls >= 5 and failed / calls > PERSON_ERROR_RATE:
            self.person_infra = f"{failed} of {calls} person-model calls failed (server errors)"
            print(f"infra_error_person: {self.person_infra}", flush=True)
        wall = time.monotonic() - started
        if resp["command_source"].startswith("invalid") or "invalid" in resp["command_source"]:
            p.metrics["invalid_outputs"] += 1
        if "repair" in resp["command_source"]:
            p.metrics["repairs"] += 1
        cmd = dict(resp.get("command") or {})
        cmd["decision_snapshot_id"] = obs["decision_snapshot_id"]
        now = float(self.data.time)
        self.schedule.mark("human", now)
        self.recorder.event("decision_applied", now, actor_id=p.actor, call_id=p.k)
        p.pending.update(cmd=cmd, now=now, wall=wall, engine_cmd=engine_cmd, result=None)
        return resp

    def start_command(self, p):
        """start_task (the seat's start hook): None when the job started, else why not."""
        cmd = p.pending["cmd"]
        task = cmd["task_id"]
        in_call = self.in_call
        self.in_call = True
        try:
            why = p.agent.start(cmd)
        finally:
            self.progress_wall = time.time()
            self.in_call = in_call
        if why is None:
            p.pending["result"] = f"started {task}"
            return None
        p.metrics["rejected"] += 1
        p.last_result = dict(task=task, ok=False, result=f"rejected: {why}")
        p.pending["result"] = f"rejected: {why}"
        return why

    def command_applied(self, p, resp, accepted):
        """After his command ran and before he speaks (the seat's speech hook): the command's record, then the line he
        says with it. Returns (the line or None, None): he speaks only with an accepted command."""
        pending = p.pending
        cmd, now = pending["cmd"], pending["now"]
        if resp.get("command") is None:
            pending["result"] = "Command rejected: " + str(resp.get("error") or "invalid response")
        pending["accepted"] = accepted
        pending["execution"] = p.skills.execution_observation()
        self.recorder.event(
            "task_command",
            now,
            actor_id=p.actor,
            command=cmd,
            decision_snapshot_id=cmd["decision_snapshot_id"],
            start_snapshot_id=cmd.get("start_snapshot_id"),
            accepted=accepted,
            result=pending["result"],
        )
        proposed_msg = resp.get("partner_message")
        msg = proposed_msg if accepted and self.talk.active else None
        pending.update(msg=msg, proposed_msg=proposed_msg)
        if msg and not " ".join(str(msg).split()):
            self.person_said(p, msg, now)
            return None, None
        return msg, None

    def person_said(self, p, msg, now):
        """His line is on the channel under his own label (the seat's said hook)."""
        p.protocol.said(msg, now, p.seat.label)
        self.dialogue_reveals(msg, now)
        if self.args.robot_wake_message and not self.no_robot:
            self.robot.request_decision("partner_message")
        self.recorder.event(
            "dialogue",
            now,
            actor_id=p.actor,
            sender=p.actor,
            recipient=p.seat.partner.label,
            text=msg,
            available_at_tick=self.recorder.tick(now),
        )

    def decision_row(self, p, resp, why):
        """The decision's rows (timeline, his command history) once the seat applied it."""
        pending = p.pending
        obs, cmd, now, path = pending["obs"], pending["cmd"], pending["now"], pending["path"]
        if getattr(p, "job_watch", None) is not None:
            p.job_watch.arm(float(self.data.time), bool(obs["human_engine"].get("available_tasks")), p.skills.running())
        result, accepted, execution = pending["result"], pending["accepted"], pending["execution"]
        msg, proposed_msg = pending["msg"], pending["proposed_msg"]
        engine_cmd, wall = pending["engine_cmd"], pending["wall"]
        if (obs.get("obstruction") or {}).get("blocked"):
            self.recorder.event(
                "clearance_decision",
                now,
                actor_id=p.actor,
                command=cmd,
                message=msg,
                obstruction=obs["obstruction"],
                robot_observed=obs["robot_observed"],
            )
        steps_now = {k: bool(v["now"]) for k, v in self.engine.state["steps"].items()}
        halluc = self.hp.hallucinated_claims(resp.get("assessment", ""), steps_now)
        p.metrics["hallucinated"] += int(bool(halluc))
        if resp.get("goal_complete") and not self.engine.state["sandwich"]["closed"]:
            p.metrics["hallucinated"] += 1
            halluc = halluc + ["goal_complete"]
        row = dict(
            k=p.k, t=round(now - self.t0, 2), wall_s=round(wall, 2), latency_s=resp.get("latency_s"),
            motion_phase=obs["motion_phase"], running_skill=obs["running_skill"],
            obstruction=obs.get("obstruction"), robot_observed=obs.get("robot_observed"),
            se_command=engine_cmd, se_reason=obs["human_engine"].get("selection_reason"),
            available=obs["human_engine"].get("available_tasks"), currently_valid=steps_now,
            holders=obs["human_engine"].get("holders"), assessment=resp.get("assessment"), intent=resp.get("intent"),
            partner_work=resp.get("partner_work"),
            answer=resp.get("answer"), request_to_robot=resp.get("request_to_robot"), announce_own=resp.get("announce_own"),
            list_seed=obs["human_engine"].get("list_seed"), robot_visible=obs["human_engine"].get("robot_visible"),
            command=cmd, command_source=resp.get("command_source"), result=result, accepted=accepted,
            requested_command=resp.get("requested_command"), current_execution=execution,
            defaulted_command_fields=resp.get("defaulted_command_fields", []),
            partner_message=msg,
            rejected_partner_message=(resp.get("rejected_partner_message") or proposed_msg) if not accepted else None,
            robot_lines=obs["partner_messages"], goal_complete=resp.get("goal_complete"),
            hallucinated=halluc, error=resp.get("error"), image=str(path.relative_to(self.out)),
            robot_log=self.robot_log_since(p), seed=self.args.seed, choice=resp.get("choice"),
        )  # fmt: skip
        if len(self.people) > 1:
            row["seat"] = p.index
        p.timeline_rows.append(row)
        self.timeline.write(json.dumps(row, default=float) + "\n")
        self.timeline.flush()
        p.history.append(
            dict(
                t=row["t"],
                command=resp.get("command"),
                requested_command=resp.get("requested_command"),
                accepted=accepted,
                result=result,
                error=resp.get("error"),
                current_execution=(
                    {key: execution[key] for key in ("task_id", "bindings", "destination", "holding")}
                    if execution
                    else None
                ),
            )
        )
        p.last_grid = path
        p.k += 1
        return cmd

    def robot_log_since(self, p):
        run = self.robot.run
        if run is None:
            return []
        rows = run.history[p.robot_seen :]
        p.robot_seen = len(run.history)
        return [
            dict(t=round(float(r.get("t", 0)), 1), action=str(r.get("action"))[:80], result=str(r.get("result"))[:120])
            for r in rows
        ][-6:]

    def robot_busy_wall(self, now) -> bool:
        """True when the sim time moved since the last check (the watchdog's progress mark)."""
        moved = now - self.progress_sim >= 0.05
        if moved:
            self.progress_sim = now
        return moved

    def watchdog(self):
        """A thread: when sim time has not advanced for STALL_S outside model calls and bounded planning, the run is
        stopped as 'stalled' and what it has is written (the physics spun at 100% CPU for hours in one skill check)."""
        import threading

        def watch():
            while not self.done:
                time.sleep(5.0)
                if not self.in_call and time.time() - self.progress_wall > STALL_S and not self.done:
                    print(
                        f"watchdog: no sim progress for {STALL_S:.0f} s of wall time; stopping as stalled", flush=True
                    )
                    self.stalled = True
                    try:
                        self.finish("stalled", time.time() - self.started)
                    finally:
                        os._exit(3)

        threading.Thread(target=watch, daemon=True).start()

    robot_frozen_at = None
    served_since = None

    def served_held(self, now):
        """The goal is met and has stayed met for limits.success_hold_s (0: at once)."""
        if self.engine.goal(self.profile, final=True).satisfied is not True:
            self.served_since = None
            return False
        if self.served_since is None:
            self.served_since = now
        return now - self.served_since >= getattr(self.args, "success_hold_s", 0.0) - 1e-9

    def freeze_robot(self, now):
        """--at-robot-call-cap freeze: log the moment once; the loop then skips every robot update."""
        self.robot_frozen_at = now
        text = "robot call cap reached: robot frozen"
        row = dict(t=round(now - self.t0, 2), event="robot_frozen", note=text, robot_calls=self.args.robot_calls)
        self.timeline.write(json.dumps(row) + "\n")
        self.timeline.flush()
        self.recorder.event("robot_frozen", now, actor_id="robot", note=text, robot_calls=self.args.robot_calls)
        print(f"t={now - self.t0:.2f}s {text} ({self.args.robot_calls} calls)", flush=True)

    def give_up_job(self, p, why):
        """blocked_rule: end the running job as pair_run.abandon_task does. Empty hands draw back and the job fails;
        a held piece takes the blocked-skill route, where the person chooses where to put it down (put_down offers).
        Timed on the person's execution clock, which stands still while he is paused. Returns False when nothing was
        given up to the partner's blocking (no job, or his own move had already failed)."""
        runner = p.skills.human
        if not p.skills.current:
            return False
        frozen = frozen_by_robot(p.seat) if p.seat is not None else None
        if runner.failed is not None and not frozen:
            if runner.attached:
                p.seat.schedule.woken(p.seat, self.data.time, "obstruction")
                self.recorder.event("blocked_give_up", self.data.time, actor_id=p.actor, task=p.skills.current["task"],
                                    reason=why, held=sorted(runner.attached), put_down=bool(p.skills.put_down_offer()))  # fmt: skip
            return False
        runner.skill_recovery = None
        if not runner.attached:
            runner.reach_failure = dict(kind="given_up", phase=runner.phase_name, reason=why)
        if frozen:
            p.seat.own_stop = False
        runner.block(why, p.clock)
        self.recorder.event("blocked_give_up", self.data.time, actor_id=p.actor, task=p.skills.current["task"],
                            reason=why, **({"frozen_after_failure": True} if frozen else {}))  # fmt: skip
        return True

    def retract_case(self, p):
        """retract_rule (the seat's retract_case hook): the empty-hand retract of a job the blocked rule gave up
        ("give_up") or whose task is already satisfied ("task_satisfied") goes on while the overall distance to his
        partner does not shrink, and is forced after FORCE_RETRACT_S more (PersonSeat.retract_step); None otherwise."""
        runner, cur, now = p.skills.human, p.skills.current, float(self.data.time)
        if cur is None or runner.attached or p.skills.pnp_replay is not None:
            return None
        job = (cur["task"], cur["t_start"])
        clock = p.seat.block_clock
        if clock.job == job and clock.job_given_up:
            return "give_up"
        memo = p.retract_memo
        if memo is not None and memo[0] == cur.get("execution_id") and now - memo[1] < 0.25:
            satisfied = memo[2]
        else:
            try:
                info = cur.get("recipe_info", cur["info"])
                satisfied = self.engine.task_evaluation(cur["task"], info, scope="live").satisfied is True
            except Exception:  # noqa: BLE001 - an evaluation error keeps the ordinary hold
                satisfied = False
            p.retract_memo = (cur.get("execution_id"), now, satisfied)
        return "task_satisfied" if satisfied else None

    def own_stall_state(self, p, space_reason):
        """(stalled, key, why) for the own-stall clock: he holds an item in a job that makes no motion progress (blocked
        by his own executor, waiting for a placement, or paused by his own stop), nothing else can start while he holds
        it (begin() refuses), and his partner's body is not what pauses him (that is the blocked rule's)."""
        runner, cur = p.skills.human, p.skills.current
        if cur is None or not runner.attached or space_reason or p.protocol.clearance_blocked:
            return False, None, None
        if p.skills.pnp_replay is not None or p.skills.pending_pnp_fallback is not None:
            return False, None, None
        if runner.frames and not p.paused:
            return False, None, None
        dependency = p.skills.dependency_wait()
        why = (
            runner.blocked_reason
            or runner.failed
            or (dependency or {}).get("reason")
            or ("paused by your own stop" if p.seat.own_stop else None)
            or f"no motion in {p.skills.phase()}"
        )
        return True, (cur.get("execution_id"), tuple(sorted(runner.attached))), str(why)

    def own_stall_exit(self, p):
        """The own-stall exit (the seat's stall_exit hook, PersonSeat.stall_step): a put-down at a reachable free
        spot, a walk back to his place allowed. Returns (action, detail)."""
        offer = p.skills.put_down_offer(walk=True)
        action, detail = "none", "no reachable free spot to put it down, even after a walk back to your place"
        if offer:
            rank = {"your board": 0}
            dests = sorted(
                offer["destinations"],
                key=lambda d: (rank.get(d.get("role"), 1), bool(d.get("walk_home")), bool(d.get("stance_step"))),
            )
            dest = dests[0]
            refused = p.skills.put_down(dest["on"], walk=True)
            if refused is None:
                action = "put_down"
                detail = dict(on=dest["on"], xy=dest.get("xy"), walk_home=bool(dest.get("walk_home")),
                              stance_step=bool(dest.get("stance_step")))  # fmt: skip
            else:
                detail = refused
        return action, detail

    def ladder_stalled(self, p, space_reason):
        """The hold ladder's stalled test (evaluation/own_stall.HoldLadder): the exit's own test; holding with no job
        at all counts too; a give-up his partner caused never does."""
        runner = p.skills.human
        stalled = self.own_stall_state(p, space_reason)[0]
        if not stalled and runner.attached and p.skills.current is None and not runner.frames and not space_reason:
            stalled = True
        if f"{p.seat.partner.blocker_text()} kept your way blocked" in str(runner.failed or ""):
            stalled = False
        return stalled

    def ladder_rungs(self, p):
        """The hold ladder's rungs: when the own-stall exit cannot free his hand (stalled again FAILED_EXIT_S after it,
        or RELEASE_AFTER_S stalled seconds holding the same items), another put-down, then the hand opens where it is
        (HumanTaskExecutor.release_held)."""
        tried = p.ladder_tried = []

        def retry_put_down(_text):
            offer = p.skills.put_down_offer(walk=True)
            if not offer:
                return "no reachable free spot to put it down, even after a walk back to your place"
            rank = {"your board": 0}
            dests = sorted(
                offer["destinations"],
                key=lambda d: (rank.get(d.get("role"), 1), bool(d.get("walk_home")), bool(d.get("stance_step"))),
            )
            dest = dests[1] if len(dests) > 1 else dests[0]
            force = None if len(dests) > 1 else dict(free_wrist=True, walk_home=True)
            why = p.skills.put_down(dest["on"], walk=True, force=force)
            if why is None:
                tried.append(dict(on=dest["on"], forced=bool(force)))
            return why

        return [("put_down_retry", retry_put_down), ("release", p.skills.release_held)]

    def seat_event(self, p, event):
        """A rule event of his seat, in the host's records. The seat's blocked_decide and blocked_give_up are not
        written: the decide was never an event here and give_up_job writes the give-up itself."""
        kind, now = event.get("event"), float(self.data.time)
        seat = {"seat": p.index} if len(self.people) > 1 else {}
        if kind == "forced_retract":
            row = {k: event[k] for k in ("t", "event", "reason", "held_s", "guard")}
            row.update(task=event["task"], after=event["after"], **seat)
            self.recorder.event("forced_retract", now, actor_id=p.actor, **{k: v for k, v in row.items() if k != "t"})
            self.timeline.write(json.dumps(row) + "\n")
            self.timeline.flush()
            print(f"t={now - self.t0:.2f}s {row['reason']} ({row['task']}): {p.space_reason}", flush=True)
        elif kind in ("own_stall_exit", "own_stall_release"):
            if kind == "own_stall_release" and p.ladder_tried:
                event["detail"] = p.ladder_tried[0]
                p.seat.ladder.events[-1]["detail"] = p.ladder_tried[0]
            row = {k: v for k, v in event.items() if k not in ("event", "seat")}
            self.recorder.event(kind, now, actor_id=p.actor, **row)
            self.timeline.write(json.dumps(dict(event=kind, **row, **seat), default=float) + "\n")
            self.timeline.flush()
            text = row["reason"]
            print(f"t={now - self.t0:.2f}s {text}: {row['action']}", flush=True)

    def retry_recovery(self, p, now):
        """Poll admission without turning persistent contention into model wakeups.

        A retained pending request is waiting; a consumed request has either
        started, been retired by recipe validation, or failed to start.
        """
        pending = p.skills.pending_pnp_fallback
        if pending is None:
            p.recovery_notice = None
            return
        task, info = pending
        planning_started = time.perf_counter()
        self.in_call = True
        try:
            reason = p.agent.retry()
        finally:
            self.progress_wall = time.time()
            self.in_call = False
        command = p.agent.retry_command or {}
        if p.skills.pending_pnp_fallback is not None:
            status = "waiting"
        elif reason is None:
            status = "started"
        elif command.get("admission") == "retired":
            status = "retired"
        else:
            status = "failed"
        notice = (task, info.get("item"), info.get("execution_id"), status)
        if notice == p.recovery_notice:
            return
        p.recovery_notice = notice
        error = reason if status == "failed" else None
        event = dict(
            t=now - self.t0,
            recovery_task=task,
            recovery_status=status,
            reason=reason,
            error=error,
            command=command,
            planning_wall_s=time.perf_counter() - planning_started,
        )
        if status == "started":
            event["fallback_start"] = task
        self.recorder.event("retry_command", now, actor_id=p.actor, **{k: v for k, v in event.items() if k != "t"})
        self.timeline.write(json.dumps(event) + "\n")
        self.timeline.flush()
        if status != "started":
            p.last_result = dict(task=task, ok=False if status == "failed" else None, status=status, result=reason)
            if self.args.wake_skill_end:
                p.seat.schedule.woken(p.seat, now, "recovery_" + status)

    def person_tick(self, p, now, space_reason, pause_reason, pause_target):
        """One person's part of a control tick after the shared-space guard: his pause, the rules of his seat
        (blocked rule, own stall, hold ladder), his executor's update and what its result wakes."""
        args, i = self.args, p.index
        p.pause_target = pause_target
        p.paused = bool(pause_reason)
        clearance_event = p.protocol.update_clearance(
            bool(pause_reason and pause_reason.startswith("shared space:")), now
        )
        if clearance_event:
            if len(self.people) > 1:
                clearance_event = dict(clearance_event, seat=i)
            self.timeline.write(json.dumps(clearance_event, ensure_ascii=False) + "\n")
            self.timeline.flush()
        p.seat.block_step(now, space_reason)
        p.seat.stall_step(now, space_reason)
        if p.paused:
            self.space_guard._latest[i] = []
        if pause_reason != p.pause_reason:
            row = dict(t=now - self.t0, human_execution_time=p.clock, safety_hold=pause_reason)
            if len(self.people) > 1:
                row["seat"] = i
            self.timeline.write(json.dumps(row) + "\n")
            self.timeline.flush()
        p.pause_reason = pause_reason
        row = p.skills.update(p.hold, self.probe.dt, execution_time=p.clock, paused=p.paused)
        if p.pause_target is not None:
            p.hold.update(p.pause_target)
        if row is not None:
            self.recorder.event(
                "execution_result",
                self.data.time,
                actor_id=p.actor,
                execution_id=row.get("execution_id"),
                result=row,
            )
            if not row["ok"]:
                p.metrics["stalled"] += 1
            p.last_result = row
            p.history.append(dict(t=round(now - self.t0, 2), skill_end=row["task"], ok=row["ok"], result=row["result"]))
            mask = p.repeat_mask.note(row, talk=bool(self.talk.active))
            if mask is not None:
                mask = dict(mask, t=round(now - self.t0, 2), until_s=round(mask["until_s"] - self.t0, 2))
                if len(self.people) > 1:
                    mask["seat"] = p.index
                payload = {k: v for k, v in mask.items() if k != "event"}
                self.recorder.event("repeat_mask", now, actor_id=p.actor, **payload)
                self.timeline.write(json.dumps(mask) + "\n")
                self.timeline.flush()
                print(f"t={now - self.t0:.2f}s repeat mask: {mask['task']} ({mask['result'][:80]})", flush=True)
            p.seat.schedule.skill_ended(p.seat, now)
            p.settle_until = now + self.start_settle_s
        dependency = p.skills.dependency_wait()
        dependency_key = (p.skills.current["execution_id"], dependency["reason"]) if dependency else None
        if dependency_key != p.dependency_key:
            p.dependency_key = dependency_key
            self.recorder.event("dependency_wait", now, actor_id=p.actor, waiting=dependency)
            if dependency and not p.seat.own_stop:
                if args.human_wake_dependency:
                    p.seat.schedule.woken(p.seat, now, "dependency_wait")
                else:
                    p.seat.next_ask, p.seat.next_reason = p.seat.schedule.periodic(p.seat, now), "idle"

    def run(self):
        args, d = self.args, self.data
        started = self.started = time.time()
        self.progress_wall, self.progress_sim, self.done, self.in_call, self.stalled = (
            time.time(),
            float(d.time),
            False,
            False,
            False,
        )
        self.watchdog()
        next_frame, next_log = self.t0, self.t0
        reason, _grid = None, None
        robot_done_seen = 0
        while reason is None:
            now = float(d.time)
            robot_stop = getattr(self.robot.run, "stopped", None)
            if getattr(args, "at_robot_call_cap", "stop") == "freeze" and robot_stop in ROBOT_LIMITS and not self.no_robot:
                if self.robot_frozen_at is None:
                    self.freeze_robot(now)
                robot_stop = None
            if robot_stop == "spend_cap":
                reason = "spend_control_reached"
                break
            if getattr(self.robot, "fatal_error", None) or robot_stop in (
                "harness_error",
                "provider_error",
                "spend_cap",
                "render_failed",
            ):
                reason = "infra_error_robot_" + (robot_stop or "harness_error")
                break
            if robot_stop == "policy_output_error":
                reason = "robot_invalid_outputs"
                break
            cap = call_cap_action(self.robot, args.robot_calls, args.at_robot_call_cap, self.no_robot,
                                  self.robot_frozen_at is not None)
            if cap == "stop":
                reason = "robot call cap"
                break
            if cap == "freeze":
                self.freeze_robot(now)
            if now >= next_frame:
                next_frame += 1.0 / FPS
                if not args.decision_images_only:
                    self.record_frame()
            people = self.people
            for p in people:
                self.retry_recovery(p, now)
            for p in people:
                p.skills.prepare(p.clock)
            self.contact_policy.refresh()
            proposals = [p.skills.reservation_preview(p.clock, self.probe.dt) for p in people]
            connecting = self.resume_motion.active
            if connecting is not None:
                actor = connecting.get("actor", 0)
                proposals[actor] = [self.resume_motion._actual(actor)]
            space_reasons = self.space_guard.reasons(proposals)
            reasons = []
            for i, p in enumerate(people):
                space_reason = space_reasons[i]
                if space_reason and self.no_deeper_applies(p) and not self.space_guard.deepens(proposals[i], actor=i):
                    space_reason = None
                p.space_reason = space_reason
                if space_reason and p.seat.retract is not None:
                    space_reason = p.seat.retract_step(now, space_reason, proposals[i])
                space_reasons[i] = space_reason
                reasons.append(
                    space_reason or p.skills.human.blocked_reason or ("policy stop" if p.seat.own_stop else None)
                )
            replays = [p.skills.pnp_replay for p in people]
            targets, connection_event = self.resume_motion.update(
                proposals,
                reasons,
                [
                    not p.seat.own_stop
                    and not p.skills.human.blocked_reason
                    and not getattr(replay, "external_physics", False)
                    for p, replay in zip(people, replays)
                ],
                controls=[dict(p.hold) for p in people],
                movable=[replay.names if replay is not None else None for replay in replays],
                kinematic=[replay is not None for replay in replays],
                resume_targets=[p.skills.resume_target(p.clock) for p in people],
                tasks=[
                    (p.skills.current["task"], p.skills.current["t_start"]) if p.skills.current else None
                    for p in people
                ],
                allow_yield=False,
            )
            if connection_event:
                self.recorder.event("motion_connection", self.data.time, **connection_event)
            for i, p in enumerate(people):
                self.person_tick(p, now, space_reasons[i], reasons[i], targets.get(i))
            targets = self.decisions(now)
            if self.args.human_recipe_engine and self.person.recipe_blocked:
                reason = "recipe blocked: " + self.person.recipe_blocked
                break
            cap = call_cap_action(self.robot, args.robot_calls, args.at_robot_call_cap, self.no_robot,
                                  self.robot_frozen_at is not None)
            if cap == "stop":
                reason = "robot call cap"
                break
            if cap == "freeze":
                self.freeze_robot(now)
            if self.robot_busy_wall(now):
                self.progress_wall = time.time()
            for joint, q in targets.items():
                for u in self.probe.joint_actuators.get(joint, ()):
                    self.robot_ctrl[u] = q
            self._ctrl()
            self._physics()
            self.after_tick(now)
            for line in self.talk.lines[robot_done_seen:]:
                if line.who == "robot" and DONE_WORDS.search(line.text):
                    self.engine.robot_done(line.text)
            robot_done_seen = len(self.talk.lines)
            run = self.robot.run
            if run is not None and run.gave_up and not self.done_claimed:
                self.done_claimed = True
                self.engine.robot_done("give_up: " + str((run.history[-1] if run.history else {}).get("result", "")))
            if now >= next_log:
                next_log += 0.5
                self.note_lock_conflicts(now)
                self.record_engine()
            if reason is None and getattr(self, "person_infra", None):
                reason = "infra_error_person"
            if reason is not None:
                pass
            elif now - self.t0 >= args.sim_cap_s:
                reason = "sim cap"
            elif self.served_held(now):
                reason = "served"
            elif (self.robot.finished or self.robot_frozen_at is not None) and all(
                not p.skills.running() and (p.seat.own_stop or len(p.qwen.turns) >= args.human_decisions)
                for p in people
            ):
                reason = "person stopped" if args.human_only else "both stopped"
            if wall_clock.expired("episode_wall_cap", time.time() - started, args.wall_cap_min * 60, strict=True):
                reason = "wall cap"
        return reason, time.time() - started

    def after_tick(self, now) -> None:
        """After the tick's physics (pair_qwen_run: the mutual-stall record). Nothing with the robot."""

    def record_engine(self, *, final=False):
        state = self.engine.observe()
        self.engine_log.write(
            json.dumps(
                dict(
                    t=float(self.data.time) - self.t0,
                    final=final,
                    steps={k: v["done_at"] for k, v in state["steps"].items()},
                    recipe_progress=self.engine.slot_steps(self.profile),
                    item_progress=self.engine.item_progress(self.profile),
                    sandwich=state["sandwich"],
                    holders=state["holders"],
                    state=dict(where=state["where"], toast_levels=state.get("toast_levels", {})),
                ),
                default=float,
            )
            + "\n"
        )
        return state

def reach_table(path: Path | None) -> dict:
    """task -> successes in the skill check (logs/cooke_sandwich_v7/human_skills/<ts>/summary.json); {} without one."""
    if path is None or not Path(path).exists():
        return {}
    data = json.loads(Path(path).read_text())
    return {t: sum(r["ok"] for r in rows) for t, rows in data["skills"].items() if not rows[0].get("motion_only")}


def main():
    global SCENARIO, SCRIPT
    args = parse_args(__doc__, ROOT, SCENARIO, SCRIPT)
    SCENARIO, SCRIPT = Path(args.scenario).resolve(), Path(args.script).resolve()
    if not args.human_only and not args.validate_only:
        from cooke.robot.model_robot_vla import check_route

        check_route(args.robot_model)
    from cooke.human.human_policy import server_healthy

    problem = server_healthy(args.qwen_url) if args.qwen_endpoint == "local" and not args.validate_only else None
    if problem:
        raise SystemExit(f"the person model at {args.qwen_url} is not healthy: {problem}")
    out = Path(args.out).resolve()
    mode = "candidates"
    requested_robot = args.robot_model
    if args.validate_only:
        args.robot_model = "scripted"
        args.decision_images_only = True
    ep = Episode(args, mode, out, reach_table(args.skill_check))
    if args.validate_only:
        obs = ep.observation(ep.person, [], ep.talk.log(ep.t0)[-16:])
        if ep.view is not None:
            ep.view.sync()
        _jpeg(ep.human_views(), out / "scene.jpg")
        bounds = []
        for g in range(ep.model.ngeom):
            name = ep.model.geom(g).name or ""
            if name.startswith("kitchen_preparation_counter_island_top_"):
                R = ep.data.geom_xmat[g].reshape(3, 3)
                c = ep.data.geom_xpos[g]
                ext = abs(R) @ ep.model.geom_size[g]
                bounds.append((c - ext, c + ext))
        lo = np.min([x[0] for x in bounds], axis=0)
        hi = np.max([x[1] for x in bounds], axis=0)
        result = dict(
            status="scene_and_candidates_pass",
            requested_robot=requested_robot,
            validation_robot="scripted; no policy calls",
            human_scheduler=args.human_scheduler,
            table_dimensions_xyz=(hi - lo).tolist(),
            model_calls=0,
            physical_episode_verified=False,
            observation=obs,
        )
        (out / "validation.json").write_text(json.dumps(result, indent=2, default=float))
        print("COLLAB_VALIDATION_OK", flush=True)
        ep.recorder.close(ep.data.time)
        ep.contact_policy.close()
        ep.renderer.close()
        ep.big.close()
        return
    from cooke.agents.openrouter_provider import SpendCapReached

    episode_started = time.time()
    try:
        reason, wall = ep.run()
    except SpendCapReached:
        reason, wall = "spend_control_reached", time.time() - episode_started
    except PhysicsFailure as failure:
        ep.physics_failure = failure.record
        ep.recorder.event("physics_failure", ep.data.time, **failure.record)
        reason, wall = failure.stop, time.time() - episode_started
    except BaseException as error:
        try:
            ep.recorder.event("execution_error", ep.data.time, error_type=type(error).__name__, detail=str(error))
            ep.finish("infra_error_harness", time.time() - episode_started)
        except Exception as close_error:
            print(f"Episode finalization failed: {close_error}", file=sys.stderr, flush=True)
            ep.recorder.close(ep.data.time)
        raise
    result = ep.finish(reason, wall)
    if result is None:
        return
    print(json.dumps({k: result[k] for k in ("mode", "stop", "sim_s", "wall_s")}), flush=True)
    print(ep.engine.summary_text())
    if reason.startswith("infra_error_"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
