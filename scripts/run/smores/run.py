"""Campaign-owned s'mores process; shared Human, robot, timing and evaluation settings.

The scene, skills, human decisions (timing admission, retry guard, typed speech, partner requests) and recovery
modules are the S'mores branch's ingredient-mat S'mores. H-R runs on the release's shared core: our OpenRouter
providers and clients (no transport of his), ModelRobotControl with the settings' history rule, hp.QwenHuman, and for
the model person the shared human rules of every task, wired as the release's earlier S'mores runner and hybrid_run
wire them:

- the person is ONE PersonSeat with the robot as its RobotPartner (cooke/human/person_seat.py,
  adapter scripts/run/smores/seat.py): the seat owns his talk label and cursor, his own stop, the block clock,
  the retract relief, the own-stall clock and the hold ladder; pair_qwen.py seats two such persons with no robot;
- the shared motion guard (SharedSpaceGuard with the YAM arms' geoms) pauses the person where he is, grasp kept;
- paused DECIDE_AFTER_S the person's model is asked; a job paused GIVE_UP_AFTER_S in all is given up
  (blocked_rule.BlockClock) and is offered again once its way is clear of the robot (blocked_rule.RetryWhenClear);
- the empty-hand retract after a give-up is relaxed, then forced (retract_rule.RetractRelief);
- an own stall with a piece in hand takes S'mores' put-down (ParkHeldSkewer / ParkHeldMaterial) after STALL_S; the
  hold ladder tries it again, then opens the hand where the piece can be picked up again (evaluation/own_stall.py,
  SmoresTaskExecutor.release_in_place);
- the idle-wait limit is hp.QwenHuman's own; the robot stops for good at the shared limits (robot_limit) and the
  person is told (robot_stopped);
- no early stops in H-R: only the goal held success_hold_s or the time limit ends a run (plus the wall-clock cap);
- episode.json ``human_blocked`` / ``human_own_stall`` record the pauses.

One human and two humans keep the S'mores branch's State Engine people and stop rules unchanged (the references).
"""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

from scripts.run.smores.launch import experiment_spec
from scripts.run.smores.cli import parse_args
from scripts.run.smores.episode_output import EpisodeOutput
from cooke.runtime.physics_guard import PhysicsFailure
from cooke.runtime.sync_worker import SyncWorker

TICK = 0.01
ROBOT_INFRA = ("session_store", "harness_error", "render_failed", "cost_unknown")
LEASE_FAILURES_BEFORE_RELEASE = 2
PARK_TASKS = ("ParkHeldSkewer", "ParkHeldMaterial")
RETRY_HELD = "given up while the robot kept the way blocked; offered again once the way is clear"


class GoalHold:
    def __init__(self, seconds):
        self.seconds, self.since = float(seconds), None

    def update(self, now, satisfied):
        if not satisfied:
            self.since = None
            return False
        if self.since is None:
            self.since = float(now)
        return float(now) - self.since >= self.seconds - 1e-9


class OperatorStop:
    """Scoped signals request a drain boundary; they never interrupt HTTP/close."""
    def __init__(self):
        self.signals, self.previous, self.finishing = [], {}, False

    def __call__(self):
        return bool(self.signals)

    def _receive(self, signum, frame):
        self.signals.append(dict(signal=signal.Signals(signum).name, wall_time=time.time(),
                                 during_finish=self.finishing))

    def __enter__(self):
        for name in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1):
            self.previous[name] = signal.signal(name, self._receive)
        return self

    def __exit__(self, *exc):
        for name, handler in self.previous.items():
            signal.signal(name, handler)

    def metadata(self):
        return dict(reason="operator_stop", signals=list(self.signals),
                    policy="account in-flight response; suppress action, repair and subsequent sends")


class RehearsalHuman:
    """The free stand-in for the person's model on S'mores (HRC_REHEARSAL=1): the first offered task that is not a
    put-down while idle, continue while a skill runs, else wait; no speech. hp.RehearsalClient reads the shared
    measured-facts line, which S'mores' grounded wire replaces by its own observation view, so this one reads the
    CURRENT OBSERVATION line. It exercises the request, the response contract and the command path; it decides
    nothing a model would."""

    def __init__(self, language):
        self.language, self.turn, self.requests = language, 0, []

    def __call__(self, body):
        self.turn += 1
        self.requests.append(dict(images=list(body.get("images", [])), max_new_tokens=body.get("max_new_tokens")))
        line = next(x for x in body["user_text"].splitlines() if x.startswith("CURRENT OBSERVATION "))
        observation = json.loads(line.removeprefix("CURRENT OBSERVATION "))
        available = (observation.get("human_engine") or {}).get("available_tasks") or []
        work = [task for task in available if "ParkHeld" not in task] or available
        running = observation.get("running_skill")
        kind = "continue" if running else "start_task" if work else "wait"
        if os.environ.get("HRC_STANDIN_IDLE") == "1":
            kind = "wait"
        answer = dict(assessment="rehearsal", partner_work=[], intent="rehearsal", goal_complete=False,
                      partner_message=None,
                      command=dict(type=kind, task_id=work[0] if kind == "start_task" else None,
                                   duration_s=None, destination=None, target_mark=None))
        text = json.dumps(answer)
        return dict(text=text, answer_text=text, prompt_tokens=0, new_tokens=0, usage={})


def physical_command(command):
    """Compare actual motion choices while retaining harness annotations separately."""
    return {key: deepcopy(command[key]) for key in ("type", "task_id", "binding", "duration_s", "target_mark")
            if command.get(key) is not None}


class Episode(EpisodeOutput):
    def __init__(self, args, spec, *, operator_stop=None):
        from scripts.run.smores.native import setup, task_goal
        from cooke.runtime.episode_runtime import Recorder
        from cooke.runtime.run_schedule import DecisionSchedule
        from cooke.runtime.run_usage import RunUsage
        from cooke.runtime import talk_channel
        from cooke.evaluation import metric_checks

        self.args, self.spec = args, spec
        self.operator_stop = operator_stop
        self.collab = args.condition == "collab"
        self.rehearsal = os.environ.get("HRC_REHEARSAL") == "1"
        self.idle_robot = metric_checks.idle_robot() and not self.rehearsal
        self.c = setup(args.out, spec, args.condition)
        self.goal = task_goal(self.c.runtime)
        self.started = time.monotonic()
        self.hold = GoalHold(spec.get("success_hold_s", 2))
        heat_keys = tuple(self.c.runtime.items)
        self.recorder = Recorder(
            args.out, self.c.model, state_hz=spec.get("state_hz", 10), chunk_frames=100,
            numeric_providers=dict(
                smores_dose=(heat_keys, lambda: [self.c.runtime.item_dose(key) for key in heat_keys]),
                smores_fallen=(heat_keys, lambda: [float(self.c.runtime.item_fallen(key)) for key in heat_keys])))
        render_model = None
        if args.condition in ("solo", "pair") and not args.native_check:
            from cooke.human.avatar_video import AvatarView
            from scripts.run.smores.replay import verify_render_model
            if args.condition == "pair":
                from scripts.run.smores.pair import avatar_view
                view = self.pair_view = avatar_view(self.c)
            else:
                view = AvatarView.for_scene(self.c.model, self.c.scene)
            render_model = view.model
            for field in ("nq", "nv", "nu", "nmocap", "neq"):
                if getattr(render_model, field) != getattr(self.c.model, field):
                    raise RuntimeError("Human texture changed native state layout: " + field)
            compatibility = verify_render_model(self.c.model, render_model)
            (args.out / "render-compatibility.json").write_text(json.dumps(compatibility, indent=2))
            import mujoco
            from PIL import Image
            with mujoco.Renderer(render_model, 480, 640) as renderer:
                camera = mujoco.MjvCamera()
                camera.lookat[:] = [.6, 0, self.c.runtime.surface + .18]
                camera.distance, camera.azimuth, camera.elevation = 1.75, 235, -35
                option = mujoco.MjvOption()
                option.geomgroup[:] = [0, 1, 1, 0, 0, 0]
                option.sitegroup[:] = 0
                render_data = view.sync(self.c.data)
                if args.condition == "pair":
                    from scripts.run.smores.replay import show_task_geoms
                    show_task_geoms(render_model)
                renderer.update_scene(render_data, camera=camera, scene_option=option)
                Image.fromarray(renderer.render()).save(args.out / "initial-texture.png")
        self.usage = RunUsage(args.out)
        self.schedule = DecisionSchedule(spec.get("initial_order", "human_first"), spec.get("initial_gap_s", 0))
        self.talk = talk_channel.channel()
        self.talk.reset()
        self.talk.active = bool(spec.get("dialogue_enabled", False))
        self.episode_start_cursor = len(self.talk.lines)
        self.heard, self.next_human, self.human_decisions = 0, 0., 0
        self.human_paused, self.robot_frozen, self.robot_controls = False, False, {}
        self.robot, self.qwen, self.views, self.observer = None, None, None, None
        self.seat = None
        self.pause_reason = None
        self.robot_frozen_at, self.robot_stop = None, None
        self.space_guard, self.protocol, self.retry_clear, self.guard_path = None, None, None, None
        self.last_available, self.runtime_shortfall = {}, []
        self.human_coordinator, self.human_speech = None, None
        self.human_decision_context = None
        self.atomic_results, self.command_results = [], []
        self.goal_progress = []
        self.next_control, self.event_cursor = 0., 0
        self.events = (args.out / "events.jsonl").open("w")
        self.raw = (args.out / "actor-diagnostics.jsonl").open("w")
        self.raw_previous, self.raw_next = None, 0.
        self.joint_budget = None
        self.stop, self.error = "sim_cap", None
        self.api_failure = None
        self.actuators = {}
        for actuator in range(self.c.model.nu):
            joint = int(self.c.model.actuator_trnid[actuator, 0])
            if joint >= 0:
                self.actuators.setdefault(self.c.model.joint(joint).name, []).append(actuator)
        if args.condition == "collab" and (not args.native_check or args.native_models):
            self.configure_models()
            self.build_shared_rules()
        self.retry_guard = self.geom_motion = self.conditional_wait = self.last_wake_reason = None
        if self.qwen is not None:
            self.setup_retry_guard()
        if self.views:
            from scripts.run.smores.replay import verify_render_model
            render_model = self.views.view.model
            compatibility = verify_render_model(self.c.model, render_model)
            (args.out / "render-compatibility.json").write_text(json.dumps(compatibility, indent=2))
        self.recorder.save_model(render_model)
        self.recorder.state(self.c.data, force=True)
        self.live = None
        if getattr(args, "live_control", False):
            from scripts.run.smores.live_control import LiveControl
            self.live = LiveControl(
                self, args.live_control_dir or args.out / "control", pause_on_failure=args.live_pause_on_failure,
                reload_patterns=args.live_reload_modules, reload_excludes=args.live_reload_exclude)

    @property
    def stopped(self):
        seat = getattr(self, "seat", None)
        return seat.own_stop if seat is not None else getattr(self, "_stopped", False)

    @stopped.setter
    def stopped(self, value):
        seat = getattr(self, "seat", None)
        if seat is not None:
            seat.own_stop = bool(value)
        else:
            self._stopped = bool(value)

    @property
    def two_bodies(self):
        """Two persons on the pair scene: the scripted pair ("pair") and the two model persons ("pair-qwen")."""
        return self.args.condition in ("pair", "pair-qwen")

    @property
    def person_label(self):
        """His talk label: the seat's ("person" in H-R, "person_<seat>" with two persons)."""
        seat = getattr(self, "seat", None)
        return seat.label if seat is not None else "person"

    @property
    def partner_label(self):
        seat = getattr(self, "seat", None)
        return seat.partner.label if seat is not None else "robot"

    @property
    def actor_label(self):
        """His actor id in the recorder's events ("human" alone; "human_<seat>" with two persons)."""
        seat = getattr(self, "seat", None)
        return "human" if seat is None or seat.seats == 1 else f"human_{seat.index}"

    def exclude_paused_wall(self, seconds):
        """Live-control pauses do not consume the episode wall limit or model deadlines."""
        self.started += seconds

    def agent_start(self, command, available=None, source="human"):
        """Common Human start; with live control, remember the command or its rejection."""
        reason = self.c.agent.start(command, available) if available is not None else self.c.agent.start(command)
        live = getattr(self, "live", None)
        if live is not None:
            if reason is None:
                live.note_started(command, source)
            else:
                live.note_start_rejection(command, reason, source)
        return reason

    def live_start(self, command, source):
        """Start a Human command from the live channel at an idle boundary, without the Human model."""
        c = self.c
        if self.qwen is None:
            reason = self.agent_start(command, source=source)
        else:
            self.retry_guard_bypass = "live-control:" + str(source)
            try:
                self.human_candidates()
                if command.get("binding") is None:
                    command["binding"] = c.agent.candidate_details.get(command["task_id"], {}).get("item")
                if getattr(self, "human_coordinator", None) is not None:
                    self.coordination_snapshot = self.grounded_snapshot(c.agent.candidate_details)
                    decision_id = f"live-control:{source}:{command['live_control']['attempt']}"
                    self.human_decision_context = dict(
                        decision_id=decision_id, attempt_id=decision_id + ":attempt",
                        decision_scene_token=self.coordination_snapshot.scene_token,
                        decision_snapshot_id=self.coordination_snapshot.snapshot_id)
                reason = self.start_human_choice(command, deepcopy(c.agent.candidate_details), source=source)
            finally:
                self.retry_guard_bypass = None
        self.command_results.append(dict(t=float(c.data.time), command=deepcopy(command), reason=reason,
                                         executed=reason is None, source=source))
        return reason

    def configure_models(self):
        from cooke.robot import model_robot
        from cooke.robot.kitchen_robots import arm_drive, finger_drive
        from cooke.runtime.run_spec import prompt_profile, save_resolved
        from cooke.human import human_policy as hp
        from scripts.run.smores.views import HumanViews, SmoresRobotCameras
        from scripts.run.smores.robot_observation import RobotGrip
        from cooke.tasks.smores.robot_observer import GrillHRObserver

        s, c = self.spec, self.c
        self.views = HumanViews(c.model, c.data, c.scene, self.args.out / "human/frames", s["person_views"])
        controller = SimpleNamespace(mj_model=c.model, mj_data=c.data, episodes=None, dt=.01)
        graspable = tuple(c.model.body(c.runtime.body(n)).name for n in c.runtime.manipulable_items())
        from cooke.robot.model_robot_providers import make_provider
        rehearsal = getattr(self, "rehearsal", False)
        scripted = rehearsal or getattr(self, "idle_robot", False)
        fake_robot = fake_human = None
        if self.args.native_models:
            from scripts.run.smores.test_clients import Robot, Human
            fake_robot, fake_human = Robot(s["dialogue_enabled"]), Human(s["dialogue_enabled"])
        else:
            fake_robot = make_provider("scripted", self.args.out / "robot-inputs") if scripted else None
            if rehearsal or os.environ.get("HRC_HUMAN_STANDIN") == "1":
                fake_human = RehearsalHuman(s["dialogue_enabled"])
            else:
                fake_human = hp.OpenRouterClient(
                    s["qwen_model"], "candidates", list(c.executor.tasks), s["qwen_max_cost_usd"],
                    reasoning=s["qwen_reasoning"], reasoning_tokens=s.get("qwen_reasoning_tokens"),
                    sampling=s["qwen_sampling"], provider=s["qwen_provider"], send_seed=s["qwen_send_seed"])
        from cooke.robot.model_robot_vla import control_factory

        route = "scripted" if scripted and not self.args.native_models else s["robot_model"]
        self.robot = control_factory(route, "smores")(
            controller, "yam", route,
            finger=finger_drive("yam", "real"), arm=arm_drive("yam", "real"),
            graspable_bodies=graspable, root=self.args.out, scenario=s["scenario"],
            kitchen_layout=ROOT / "configs/tasks/smores/kitchen.yaml", require_recording=False,
            timing=(s["timing"], None), worker=SyncWorker(), replan_s=s["robot_replan_s"],
            max_calls=s["robot_calls"], max_cost_usd=s["robot_max_cost_usd"],
            image_max_bytes=s["robot_image_max_bytes"], infra_retries=s["robot_infra_retries"],
            goal=self.goal, render_model=self.views.view.model, provider=fake_robot,
            provider_history=model_robot.history_settings(s), api_model=s.get("robot_api_model"))
        if self.args.native_models:
            self.robot.max_calls = 1
        self.robot.policy_instructions, _, robot_sources = prompt_profile(s["robot_prompt"], self.robot.policy_instructions)
        self.robot.render = SmoresRobotCameras(
            controller, self.views.view.model, "yam", self.robot.frame, physical_model=c.model)
        self.robot.goal_override = getattr(self.robot, "vla_goal", None) or self.goal
        if getattr(self.robot, "vla_goal", None):
            import hashlib

            profile = ROOT / "configs/benchmark/vla.yaml"
            robot_sources[str(profile)] = hashlib.sha256(profile.read_bytes()).hexdigest()
        self.robot.usage_log = self.usage
        self.robot.executor.shared_execution_guard = None
        human_sources = self.configure_person(fake_human)
        grip = RobotGrip(c.model, c.data, self.robot.executor,
                         [c.runtime.body(n) for n in c.runtime.manipulable_items()])
        self.observer = GrillHRObserver(c.runtime, grip)
        from cooke.robot import model_robot_vla as mrv

        if mrv.seat_planner(route):
            from cooke.robot import vla_robot_seat

            mrv.attach_seat(self.robot, vla_robot_seat.SmoresSummary(c, self.observer))
        namespace = argparse.Namespace(**s)
        save_resolved(self.args.out, namespace, dict(human=self.qwen.prompt, robot=self.robot.instructions,
                                                   robot_goal=self.robot.goal_override, public_card=self.goal),
                      dict(robot=robot_sources, human=human_sources))
        if self.args.native_models and s.get("evaluation_mode") == "latency-free-comm-on":
            self.native_visual_proof()

    def configure_person(self, client, *, folder=None, seed=None, partner_noun=None, actor_label=None):
        """The model person: the S'mores branch's prompt profile, response contract and speech review around the
        shared hp.QwenHuman. H-R: the one person. Two persons (pair_qwen.py): once per seat, with his own folder and
        seed, and ``partner_noun`` / ``actor_label`` for the wording of a partner who is a person (hp.partner_wording,
        applied last; the H-R text is untouched). Returns the prompt's recorded sources."""
        from cooke.evaluation import job_order
        from cooke.runtime.run_spec import prompt_profile
        from cooke.human import human_policy as hp

        s, c = self.spec, self.c
        folder = self.args.out / "human" if folder is None else folder
        seed = self.args.seed if seed is None else seed
        partner_noun = hp.PARTNER_NOUN if partner_noun is None else partner_noun
        actor_label = hp.ACTOR_LABEL if actor_label is None else actor_label

        person_partner = partner_noun != hp.PARTNER_NOUN
        self.seat_names = None
        if person_partner:
            from scripts.run.smores.seat import SeatNames

            self.seat_names = SeatNames(str(c.actor.get("side", "human")))
        names = self.seat_names

        def worded(text):
            from scripts.run.smores.seat import person_wording

            return person_wording(text, partner_noun, actor_label)

        from scripts.run.smores.human_prompt import interface, limit_schema, validate_command, measured_facts
        shared_speech = not self.args.native_models and bool(s.get("human_prompt"))
        from scripts.run.smores.human_requests import PartnerRequestTracker, world_continues
        requests_on = bool(s["dialogue_enabled"])
        self.partner_requests = PartnerRequestTracker(
            dialogue_enabled=requests_on, world_continues=world_continues(s),
            evaluation_mode=s.get("evaluation_mode"), emit=c.runtime.events.append)
        if shared_speech:
            from scripts.run.smores.human_coordination import HumanCoordinator
            from scripts.run.smores.human_speech import HumanResponseContract
            from scripts.run.smores.human_prompt import shared_speech_interface, model_observation

            self.human_coordinator = HumanCoordinator()
            human_interface = shared_speech_interface(requests_on, dialogue=requests_on)
            grounded_check = HumanResponseContract().validate_command
        else:
            human_interface = interface(requests_on, dialogue=requests_on)
        human_interface = {key: value for key, value in human_interface.items() if key != "obstruction_guidance"}
        context = self.goal
        if hasattr(client, "schema"):
            client.schema = limit_schema(client.schema)
        self.qwen = hp.QwenHuman(
            folder, "candidates", c.executor.tasks, context, None, s["qwen_model"],
            client=client, views=s["person_views"], seed=seed, max_new_tokens=s["human_max_tokens"],
            sampling=s["qwen_sampling"], robot_timing=s["timing"],
            partner_noun=partner_noun, actor_label=actor_label,
            job_order=job_order.for_run("smores", self.args.seed))
        self.qwen.command_validator = validate_command
        if shared_speech:
            def checked(command, observation):
                validate_command(command, observation)
                grounded_check(command, observation)

            self.qwen.command_validator = checked
        self.qwen.observation_context = measured_facts
        if shared_speech:
            self.qwen.model_observation = model_observation
        if person_partner:
            from scripts.run.smores.seat import worded_values

            self.qwen.observation_context = lambda observation: worded_values(measured_facts(observation), worded)
            if shared_speech:
                self.qwen.model_observation = lambda observation: worded_values(model_observation(observation), worded)
        execution_guidance = human_interface["execution_guidance"]
        if s["dialogue_enabled"]:  # the quiet rule's wording of each turn's execution guidance (talk only)
            from scripts.run.smores.human_prompt import quiet_execution_guidance

            execution_guidance = quiet_execution_guidance(execution_guidance)
        self.qwen.execution_context = worded(execution_guidance)
        self.qwen.prompt = hp.system_prompt("candidates", c.executor.tasks, context, s["person_views"],
                                           public_task=True, task_family="smores", robot_timing=s["timing"],
                                           interface=human_interface)
        self.qwen.prompt, _, human_sources = prompt_profile(
            s.get("human_prompt") or ROOT / "configs/tasks/smores/prompts/human.yaml", self.qwen.prompt,
            dialogue=s["dialogue_enabled"])
        from cooke.evaluation.human_rules import with_no_assign
        self.qwen.prompt = with_no_assign(self.qwen.prompt, s["dialogue_enabled"], human_sources)
        if s["dialogue_enabled"]:
            from scripts.run.smores.human_prompt import quiet_system_prompt

            self.qwen.prompt = quiet_system_prompt(self.qwen.prompt)
        self.partner_wording = worded
        if not s["dialogue_enabled"]:
            self.qwen.prompt += "\nCommunication is disabled. Both partners know the public recipe. Set partner_message to null."
            from scripts.run.smores.human_prompt import SHARED_MOVE_PERMISSION, silent_actor_contract
            self.qwen.prompt = silent_actor_contract(self.qwen.prompt)
            base_user_text = self.qwen.user_text
            if partner_noun == hp.PARTNER_NOUN:
                self.qwen.user_text = lambda observation: silent_actor_contract(base_user_text(observation))
            else:
                permission = worded(SHARED_MOVE_PERMISSION)
                silent = worded(silent_actor_contract(SHARED_MOVE_PERMISSION))

                def silent_text(observation):
                    text = base_user_text(observation)
                    if permission not in text:
                        raise RuntimeError("shared Human actor contract wording changed; update silent_actor_contract")
                    return text.replace(permission, silent)

                self.qwen.user_text = silent_text
        self.qwen.prompt = worded(self.qwen.prompt)
        static_schema = json.dumps(limit_schema(hp.schema("candidates", self.qwen.tasks, partner_noun)), indent=2)
        if names is not None:
            from scripts.run.smores.seat import SeatClient

            self.qwen.prompt, static_schema = names.shown(self.qwen.prompt), names.shown(static_schema)
            named_user_text = self.qwen.user_text
            self.qwen.user_text = lambda observation: names.shown(named_user_text(observation))
            self.qwen.client = SeatClient(self.qwen.client, names, worded)
        (self.qwen.out / "static_prompt.txt").write_text(self.qwen.prompt)
        (self.qwen.out / "response.schema.json").write_text(static_schema)
        self.qwen.dialogue_enabled = s["dialogue_enabled"]
        self.qwen.usage_log = self.usage
        c.agent.policy = self.qwen
        return human_sources

    def build_shared_rules(self):
        """H-R with the model person: the shared motion guard against the YAM arms' geoms, and his PersonSeat with
        the robot as its partner."""
        from cooke.evaluation.retract_rule import RetractRelief
        from cooke.human.person_seat import RobotPartner
        from cooke.human.shared_plate_guard import SharedSpaceGuard

        if self.qwen is None or self.robot is None:
            return
        m, executor = self.c.model, self.robot.executor
        robot_geoms = [g for g in range(m.ngeom)
                       if executor.tracker.body_arm[int(m.geom_bodyid[g])] >= 0 and int(m.geom_group[g]) in (0, 3)]
        self.space_guard = SharedSpaceGuard(m, self.c.data, [self.c.executor.human], other_geoms=robot_geoms,
                                            bind_interactions=False)
        self.c.executor.human.shared_space_guard = self.space_guard
        partner = RobotPartner(self.robot_observed, robot_geoms, lambda: self.robot_frozen_at is not None,
                               blocker="the robot")
        self.seat_person(partner, retract=RetractRelief(held_time_only=True))

    def seat_person(self, partner, *, index=0, seats=1, **options):
        """His PersonSeat (one per model person) and S'mores' own state of the shared rules beside it: the
        obstruction view (hybrid_run.Protocol) and the given-up jobs waiting for a clear way (RetryWhenClear)."""
        from scripts.run.hybrid_run import Protocol
        from scripts.run.smores.seat import SmoresAsk, SmoresSeatHooks
        from cooke.evaluation.blocked_rule import RetryWhenClear
        from cooke.evaluation.own_stall import HoldLadder, OwnStallClock
        from cooke.human.person_seat import PersonSeat

        s = self.spec
        stopped = getattr(self, "_stopped", False)
        self.seat = PersonSeat(
            index, self.c.agent, self.c.executor, partner, SmoresSeatHooks(self), seats=seats, talk=self.talk,
            schedule=SmoresAsk(self), own_stall=OwnStallClock(), ladder=HoldLadder(),
            wake_message=bool(s.get("human_wake_message", True)),
            wake_obstruction=bool(s.get("human_wake_obstruction", True)), max_decisions=s["human_decisions"], **options)
        self.seat.own_stop = stopped
        self.protocol = Protocol()
        self.retry_clear = RetryWhenClear()
        self.c.runtime.robot_nearness_refusals = False
        return self.seat

    def robot_observed(self):
        """Measured visible grippers: position, motion and what each holds; no selected targets or private notes."""
        import mujoco
        import numpy as np

        from cooke.evaluation.blocked_rule import robot_stopped

        c, executor = self.c, self.robot.executor
        held = {}
        for item, side in (self.observer.robot_held if self.observer else {}).items():
            held.setdefault(side, []).append(item)
        hands = {}
        for arm in executor.tracker.arms:
            velocity = np.zeros(6)
            mujoco.mj_objectVelocity(c.model, c.data, mujoco.mjtObj.mjOBJ_SITE, arm.site, velocity, 0)
            hands[arm.spec.side] = dict(
                position_xyz=np.round(c.data.site_xpos[arm.site], 3).tolist(),
                velocity_xyz=np.round(velocity[3:], 3).tolist(),
                holding=sorted(held.get(arm.spec.side, [])) or None,
            )
        return robot_stopped(dict(hands=hands, moving=bool(executor.busy)), self.robot_frozen_at is not None)

    def person_said(self, text, now):
        """blocked_rule's obstruction view (hybrid_run.Protocol.person_says): the person's own line while the robot's
        body blocks him is shown back to him as last_own_utterance. Nothing without the shared rules. Called as
        Episode.person_said(self, ...): the speech paths also run on fixtures that are not Episode instances."""
        protocol = getattr(self, "protocol", None)
        if protocol is not None and protocol.clearance_blocked:
            protocol.clearance_message = dict(text=text, said=now, due=now)

    def wake_person(self, now, reason):
        """Ask the person's model at this tick (the blocked rule's decision, a give-up, an own-stall exit)."""
        self.next_human = min(self.next_human, now)
        self.last_wake_reason = reason

    def arm_unchanged_recheck(self, now, command, wake):
        """After the timing guard rejected his wait / continue / stop while NO task was offered to him: the offers are
        still checked at the authored cadence, but his model is asked again only when they change, a rule wakes him,
        a partner line or his own skill end arrives, or idle_ask_s has passed. Rejecting the only thing he can do
        and asking again every 0.25 s changed nothing in the world and, latency-free, let the sim clock crawl at
        0.25 s per model call (three pair-qwen runs froze near 85 s for hours)."""
        available = getattr(self, "last_available", None) or {}
        if (command or {}).get("type") == "start_task" or not available or any(not why for why in available.values()):
            self.unchanged_recheck = None
            return
        self.unchanged_recheck = dict(t=float(now), until=float(now) + float(self.spec["idle_ask_s"]),
                                      available=dict(available), held=tuple(sorted(self.c.executor.human.attached)),
                                      skipped=0)
        wake["model_recheck"] = ("no task offered: the model is asked again when the offers change, a rule wakes "
                                 "the person, a partner line or the person's skill end arrives, or after idle_ask_s")

    def unchanged_recheck_holds(self, now, *, woken=False, by_message=False, skill_ended=False):
        """True: skip this decision (no model call) and look again after the authored cadence; see
        arm_unchanged_recheck. Ends (False) on the first change, wake or the idle_ask_s bound."""
        recheck = getattr(self, "unchanged_recheck", None)
        if recheck is None:
            return False
        why = None
        if woken or by_message or skill_ended or getattr(self, "last_wake_reason", None):
            why = "a rule, a partner line or a skill end woke the person"
        elif now >= recheck["until"] - 1e-9:
            why = "idle_ask_s passed with the offers unchanged"
        elif tuple(sorted(self.c.executor.human.attached)) != recheck["held"]:
            why = "the person's held items changed"
        elif self.human_candidates() != recheck["available"]:
            why = "the offered tasks changed"
        if why is None:
            recheck["skipped"] += 1
            self.next_human = float(now) + float(self.c.runtime.package["runtime"]["decision_interval_s"])
            return True
        self.unchanged_recheck = None
        self.c.runtime.events.append(dict(kind="human_unchanged_recheck", phase="woken", t=float(now),
                                          started_t=recheck["t"], skipped=recheck["skipped"], reason=why))
        return False

    def accept_wait_nothing_admissible(self, command, reason, now):
        """A wait the timing guard rejects ("command delays required retrieval") while his hands are full, no job
        runs and NO task is admissible is accepted: rejecting the only thing he can do changes nothing in the world
        (in one H-R run, 32 rejected waits / stops in 8 s, a model call every 0.25 s while he held the robot's R02 and
        only PlaceOnRack was offered, refused by its timing witness). The ask after it keeps the normal cadence: the
        wait's own duration (or idle_ask_s), and sooner when the offers or his held items change, a rule wakes him,
        a partner line or his skill end arrives (the unchanged-offer watch, arm_unchanged_recheck). Only then: a
        wait with a free hand, a running job, or any task he could start instead is still rejected as before."""
        c = self.c
        if (command or {}).get("type") != "wait" or c.executor.current is not None or not c.executor.human.attached:
            return False
        available = self.human_candidates()
        if not available or any(not why for why in available.values()):
            return False
        self.wait_nothing_admissible = True
        c.runtime.events.append(dict(
            kind="human_wait_accepted", t=float(now), rejected_by=str(reason), held=sorted(c.executor.human.attached),
            available=dict(available), reason="hands full, no job running and no task admissible: the wait is the only "
                                              "choice; asked again when the offers change or the wait ends"))
        return True

    def guard_reason(self, now):
        """(path, hold reason) of his next motion against the robot's body: the shared motion guard's reason, lifted
        when the motion comes no closer (he can draw back). With two persons the host's guard over both gives it
        (pair_qwen.py)."""
        ex = self.c.executor
        path = ex.reservation_preview(ex.adapter.motion.execution_now(now), TICK)
        reason = self.space_guard.reasons([path])[0]
        if reason and not self.space_guard.deepens(path):
            reason = None
        return path, reason

    def guard_step(self, now, guarded=None):
        """One control tick of the shared rules through his seat, in hybrid_run's order: the motion guard's pause,
        the retract relief, the retry-when-clear release, the block clock (the 1 s decision, the 15 s give-up), the
        own-stall exit and the hold ladder. ``guarded``: (path, reason) when the host ran the guard (two persons)."""
        seat, ex = self.seat, self.c.executor
        if ex.current is None:
            seat.own_stop = False
        path, space_reason = None, None
        if ex.current is not None:
            path, space_reason = guarded if guarded is not None else self.guard_reason(now)
        self.guard_path = path
        space_reason = seat.retract_step(now, space_reason, path)
        self.release_clear_retries(now)
        pause_reason = space_reason or ("policy stop" if seat.own_stop else None)
        self.human_paused = bool(pause_reason)
        event = self.protocol.update_clearance(bool(space_reason), now)
        if event:
            self.recorder.event(event["kind"], now, actor_id=self.actor_label,
                                **{k: v for k, v in event.items() if k != "kind"})
        seat.block_step(now, space_reason)
        seat.stall_step(now, space_reason)
        if self.human_paused and guarded is None:
            self.space_guard._latest = [[]]
        if pause_reason != self.pause_reason:
            self.recorder.event("safety_hold", now, actor_id=self.actor_label, reason=pause_reason)
        self.pause_reason = pause_reason

    def give_up_job(self, why):
        """blocked_rule: end the running job (hybrid_run.give_up_job; the seat's give_up hook). Its result reaches
        the person, who chooses what to do next (S'mores' executor ends a blocked job with the measured grasp kept: a
        held piece is then parked or used by his next choice). The job waits until its path is clear of the partner
        (RetryWhenClear). False: nothing was given up to the partner's blocking (his own move had failed already)."""
        from scripts.run.smores.seat import GIVE_UP_WAKE

        ex, now = self.c.executor, float(self.c.data.time)
        human = ex.human
        if not ex.current:
            return False
        task = ex.current["task"]
        wake = GIVE_UP_WAKE.format(partner=self.seat.partner.blocker_text())
        if human.failed is not None:
            if human.attached:
                self.wake_person(now, wake)
            return False
        human.skill_recovery = None
        if not human.attached:
            human.reach_failure = dict(kind="given_up", phase=human.phase_name, reason=why)
        human.block(why, ex.adapter.motion.execution_now(now))
        self.retry_clear.hold(task, self.guard_path, now)
        self.wake_person(now, wake)
        return True

    def release_clear_retries(self, now):
        """blocked_rule.RetryWhenClear: a job given up because the partner's body held it is offered again once its
        held path is RETRY_CLEAR_M clear of the partner for RETRY_CLEAR_S, or once the partner has stopped for good."""
        from cooke.evaluation.blocked_rule import RETRY_CLEAR_M

        if not self.retry_clear.held:
            return
        seat = self.seat
        released = self.retry_clear.update(
            now, lambda path: self.space_guard.clear_of_partners(seat.index, path, RETRY_CLEAR_M),
            seat.partner.stopped())
        for task in released:
            self.recorder.event("retry_released", now, actor_id=self.actor_label, task=task,
                                why=self.retry_clear.events[-1]["why"])
            self.wake_person(now, f"the way of {task} is clear again")

    def own_stall_state(self, space_reason):
        """(stalled, key, why) for the own-stall clock (evaluation/own_stall.py): he holds a piece, no motion plays,
        the robot's body is not what pauses him, and nothing but a put-down could start: a job blocked or stopped
        by himself, or no job at all with no offered work at his last decision. Attribute reads only."""
        ex = self.c.executor
        human, cur = ex.human, ex.current
        if not human.attached or space_reason or self.protocol.clearance_blocked:
            return False, None, None
        held = tuple(sorted(human.attached))
        if cur is not None:
            if not self.seat.own_stop:
                return False, None, None
            return True, (cur.get("execution_id"), held), "paused by your own stop"
        if self.retry_clear.held:
            return False, None, None
        work = [task for task, reason in self.last_available.items() if not reason and task not in PARK_TASKS]
        if work:
            return False, None, None
        return True, (None, held), "no job running and no work offered while you hold it"

    def park_held(self, source):
        """S'mores' put-down of the held piece: the offered ParkHeldSkewer / ParkHeldMaterial, started by the route
        of a start the model did not choose (live_start): its own decision identity for the adapter's plan and the
        coordination events, the current timing admission, never withheld by the retry guard. None when started,
        else why not."""
        c = self.c
        if c.executor.current is not None:
            return "a job is still running"
        if str(source).startswith("own_stall"):
            from cooke.tasks.smores.repair import mark_own_stall_putdown
            mark_own_stall_putdown(c.runtime, c.actor["id"], c.executor.human.attached)
        if getattr(self, "qwen", None) is None:
            available = c.agent.candidates()
            details = c.agent.candidate_details

            def start(command):
                return self.agent_start(command, available, source)
        else:
            self.retry_guard_bypass = "own-stall:" + str(source)
            try:
                available = self.human_candidates()
            finally:
                self.retry_guard_bypass = None
            details = deepcopy(c.agent.candidate_details)

            def start(command):
                if getattr(self, "human_coordinator", None) is not None:
                    self.coordination_snapshot = self.grounded_snapshot(c.agent.candidate_details)
                    self.own_stall_starts = getattr(self, "own_stall_starts", 0) + 1
                    decision_id = f"{source}:{self.own_stall_starts}"
                    self.human_decision_context = dict(
                        decision_id=decision_id, attempt_id=decision_id + ":attempt",
                        decision_scene_token=self.coordination_snapshot.scene_token,
                        decision_snapshot_id=self.coordination_snapshot.snapshot_id)
                self.retry_guard_bypass = "own-stall:" + str(source)
                try:
                    return self.start_human_choice(command, details, source=source)
                finally:
                    self.retry_guard_bypass = None
        refused = []
        for task in PARK_TASKS:
            if available.get(task) == "":
                command = dict(type="start_task", task_id=task, binding=(details.get(task) or {}).get("item"))
                reason = start(command)
                self.command_results.append(dict(t=float(c.data.time), command=command, reason=reason,
                                                 executed=reason is None, source=source))
                if reason is None:
                    return None
                refused.append(f"{task}: {reason}")
            else:
                refused.append(f"{task}: {available.get(task) or 'not offered'}")
        return "; ".join(refused)

    def lease_release_step(self, previous, result, now):
        """S4 (an H-R run, 93-222 s): the person held the robot's top cracker taken off its stack; every
        PlaceBottomCracker / ParkHeldMaterial then failed at once with "Human recovery contact lease expired before
        separation" (57 times) and the hold ladder refused to let it go over the shared board. After
        LEASE_FAILURES_BEFORE_RELEASE such failures with the same piece in hand and no job running, the hand opens
        where it is (SmoresTaskExecutor.release_in_place, any support below: it was picked there) and he is asked
        what to do next. Model persons only (H-R and pair-qwen seats)."""
        c = self.c
        human = c.executor.human
        why = str((result or {}).get("result") or "")
        held = tuple(sorted(human.attached))
        if not held or c.executor.current is not None or "contact lease expired" not in why:
            if not held:
                self.lease_failures = None
            return None
        count = getattr(self, "lease_failures", None)
        count = dict(held=held, n=0) if not count or count["held"] != held else count
        count["n"] += 1
        self.lease_failures = count
        if count["n"] < LEASE_FAILURES_BEFORE_RELEASE:
            return None
        text = (f"{', '.join(held)}: {count['n']} jobs failed with a contact lease that expired before separation; "
                "the hand opens where it is")
        refused = c.executor.release_in_place(text, any_support=True)
        c.runtime.events.append(dict(kind="human_lease_release", t=float(now), held=list(held), failures=count["n"],
                                     task=(previous or {}).get("task"), refused=refused))
        if refused is None:
            self.lease_failures = None
            poses = c.runtime.__dict__.setdefault("lift_refused_poses", {})
            for name in held:
                if name in getattr(c.runtime, "materials", {}):
                    poses[name] = c.runtime.pos(name).tolist()
            self.wake_person(float(now), text)
        return refused

    def own_stall_exit(self, text):
        """The own-stall exit (the seat's stall_exit hook; evaluation/own_stall.py): a running job his own stop has
        held STALL_S with a piece in hand goes on; a held piece with no job and no offered work takes S'mores'
        put-down, the park. Returns (action, detail)."""
        if self.c.executor.current is not None:
            return "resume", "your own stop is lifted; the running job continues"
        refused = self.park_held("own_stall")
        return ("put_down", "parked") if refused is None else ("none", refused)

    def robot_step(self, now):
        from cooke.robot.model_robot import robot_limit

        if getattr(self, "robot_frozen_at", None) is None and self.schedule.allows("robot", now):
            targets = {}
            self.robot.update(targets)
            self.schedule.mark("robot", now)
            for joint, value in targets.items():
                self.robot_controls.update({a: value for a in self.actuators.get(joint, ())})
        run = self.robot.run
        stopped = getattr(run, "stopped", None)
        if getattr(self.robot, "fatal_error", None) or stopped in ROBOT_INFRA:
            raise RuntimeError("robot infrastructure failure: " + str(stopped or self.robot.fatal_error))
        if self.robot_call_cap_boundary(now):
            return
        why = robot_limit(run, self.robot.max_calls)
        if why is not None and getattr(self, "robot_frozen_at", None) is None:
            self.freeze_robot(now, why)

    def freeze_robot(self, now, why):
        """The shared robot stop rule: no more model calls; the arms hold where they are; the person carries on."""
        self.robot_frozen_at, self.robot_stop, self.robot_frozen = now, why, True
        self.robot.request_enabled = False
        for joint, actuators in self.actuators.items():
            body = int(self.c.model.jnt_bodyid[self.c.model.joint(joint).id])
            if self.robot.executor.tracker.body_arm[body] >= 0:
                value = float(self.c.data.qpos[self.c.model.joint(joint).qposadr[0]])
                self.robot_controls.update({a: value for a in actuators})
        self.recorder.event(
            "robot_frozen",
            now,
            actor_id="robot",
            reason=why,
            robot_calls=self.robot.run.calls,
            configured_calls=self.spec["robot_calls"],
        )

    def setup_retry_guard(self):
        """Model-deciding Human only. Read-only evidence; motion and Robot checks are unchanged."""
        from scripts.run.smores.human_coordination import (
            RETRY_POLICY_PATH, GeomCatalog, GeomMotion, HumanRetryGuard, load_retry_policy)

        policy, sha = load_retry_policy(ROOT / RETRY_POLICY_PATH)
        rt = self.c.runtime
        self.geom_catalog = GeomCatalog(self.c.model, {name: rt.body(name) for name in rt.manipulable_items()})
        self.geom_motion = GeomMotion(policy.motion_window_s, policy.motion_sample_s)
        self.retry_guard = HumanRetryGuard(policy, dict(path=RETRY_POLICY_PATH, sha256=sha),
                                           path_probe=self.retry_path_probe, emit=self.emit_path_check)
        self.robot_hand_geoms = [g for g in self.geom_catalog.robot_geoms if self.geom_catalog.identity(g).get("part") == "hand"]
        if self.args.condition == "collab":
            self.c.rules.candidate_order = self.robot_near_material_last

    def robot_busy(self):
        executor = getattr(getattr(self, "robot", None), "executor", None)
        return None if executor is None else bool(getattr(executor, "busy", False))

    def retry_point(self, key):
        """Current measured position for a witness key; None when unavailable."""
        import numpy as np

        c = self.c
        try:
            if key == "robot":
                geoms = getattr(getattr(self, "geom_catalog", None), "robot_geoms", None)
                return np.asarray(c.data.geom_xpos, float)[geoms].copy() if geoms else None
            kind, _, name = key.partition(":")
            if kind == "g":
                return np.asarray(c.data.geom_xpos[int(name)], float).copy()
            if kind == "item":
                return np.asarray(c.runtime.pos(name), float).copy()
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            return None
        return None

    def retry_holding(self):
        return tuple(sorted(self.c.executor.human.attached))

    PATH_PROBE_TASKS = ("PlaceBottomCracker", "PlaceChocolate", "PlaceTopCracker")
    PATH_PROBE_BINDING = ("actor", "item", "material", "plate", "support_expectation")

    def retry_path_probe(self, record):
        """Dry run of the failed binding's nominal obstruction check (no motion, no state writes).

        Same SmoresObstructionAdapter.blockers(stage) that refused the command, on a
        copied binding against the current pose. Clear when no Robot geom remains
        among its blockers; other blockers are reported but are not the recorded
        cause. Re-checked at most every motion_sample_s of simulation time.
        None = cannot check (task without a material corridor, recovery disabled).
        """
        from scripts.run.smores.human_coordination import GEOM_REF

        task, witness = record["key"][0], record["witness"]
        binding = witness.get("binding")
        rt = self.c.runtime
        cfg = (getattr(rt, "package", None) or {}).get("runtime", {}).get("human_obstruction_recovery", {})
        if task not in self.PATH_PROBE_TASKS or not binding or not binding.get("material") or not cfg.get("enabled"):
            return None
        now = float(self.c.data.time)
        cached = record.get("_path_probe")
        if cached is not None and abs(now - cached["t"]) < self.retry_guard.policy.motion_sample_s - 1e-9:
            return cached["verdict"]
        from cooke.tasks.smores.obstruction_adapter import SmoresObstructionAdapter

        skills = getattr(getattr(self.c.executor, "adapter", None), "skills", None)
        if skills is None:
            return None
        material = binding["material"]
        stage = witness.get("obstruction_stage") or ("carry" if material in self.c.executor.human.attached
                                                     else "pickup")
        if stage != "pickup" and material not in self.c.executor.human.attached:
            stage = "pickup"
        started = time.monotonic()
        owners = SmoresObstructionAdapter(skills, task, deepcopy(binding), cfg).blockers(stage)
        catalog = self.geom_catalog
        robot, other = [], []
        for owner in owners:
            refs = [int(x) for x in GEOM_REF.findall(str(owner))]
            (robot if refs and catalog.identity(refs[0])["family"] == "robot" else other).append(str(owner))
        verdict = dict(clear=not robot, robot_blockers=robot, other_blockers=other, stage=stage,
                       method="SmoresObstructionAdapter.blockers dry run (same binding, current pose)",
                       checked_t=round(now, 4), probe_wall_ms=round(1000. * (time.monotonic() - started), 1))
        record["_path_probe"] = dict(t=now, verdict=verdict)
        return verdict

    def emit_path_check(self, row):
        self.c.runtime.events.append(dict(kind="human_path_check", t=float(self.c.data.time), **row))

    def retry_witness(self, failure, now, info=None, result=None):
        keys = ([f"g:{g}" for g in failure["blocker_geoms"]] if failure["blocker_geoms"] else
                [f"item:{name}" for name in failure["blocker_names"]])
        item = failure.get("item")
        stage = None
        for event in reversed((result or {}).get("recovery_events") or ()):
            if isinstance(event, dict) and event.get("stage") in ("pickup", "carry", "descent", "release"):
                stage = event["stage"]
                break
        return dict(t=float(now), holding=self.retry_holding(), plate=failure.get("plate"),
                    binding=deepcopy({k: info[k] for k in self.PATH_PROBE_BINDING if k in info}) if info else None,
                    obstruction_stage=stage,
                    blocker_points={key: self.retry_point(key) for key in keys},
                    item_point={f"item:{item}": self.retry_point(f"item:{item}")} if item else {},
                    robot_points=({"robot": self.retry_point("robot")}
                                  if failure["family"] in ("non_geometric", "other", "own_body") else {}),
                    robot_busy=self.robot_busy())

    def note_human_result(self, previous, result, now):
        """Record one finished Human atomic for the retry guard and the next observation."""
        from scripts.run.smores.human_coordination import classify_failure

        c, guard = self.c, self.retry_guard
        info, task = previous.get("info") or {}, previous.get("task")
        raw = info.get("material") or info.get("item")
        item = self.reference(raw) if raw is not None else None
        if result.get("status") == "superseded":
            return None
        if result.get("ok") and result.get("motion_ok") and result.get("task_satisfied") is True:
            guard.record_success(task, item)
            guard.last = None
            return None
        plate, destination, xy = info.get("plate"), None, None
        if plate is not None:
            try:
                location = getattr(c.executor.adapter, "location", None)
                destination = location(int(plate)) if location else None
                xy = c.runtime.assembly_slots[int(plate)]["mount_xyz_m"]
            except (AttributeError, KeyError, TypeError, ValueError, IndexError):
                pass
        known = getattr(c.runtime, "manipulable_items", None)
        reported = next((event["stage"] for event in reversed(result.get("recovery_events") or ())
                         if isinstance(event, dict) and event.get("stage") in ("pickup", "carry", "descent", "release")),
                        None)
        failure = classify_failure(
            result, task=task, item=item, catalog=getattr(self, "geom_catalog", None), plate=plate,
            destination=destination, destination_xy=xy, geom_xpos=getattr(c.data, "geom_xpos", None),
            near_destination_m=guard.policy.near_destination_m, known_items=set(known()) if known else (),
            reported_stage=reported, **self.failure_source(info, raw))
        record = guard.record_failure(failure, self.retry_witness(failure, now, info=info, result=result))
        c.runtime.events.append(dict(
            kind="human_failure_feedback", t=float(now), task=task, item=item, cause=failure["cause"],
            family=failure["family"], blocker_label=failure.get("blocker_label"),
            blocker_geoms=failure["blocker_geoms"], blocker_role=failure.get("blocker_role"),
            evidence_source=failure["evidence_source"], robot_at_destination=failure.get("robot_at_destination"),
            consecutive_same_cause=record["count"], text=failure["text"], robot_busy=record["witness"]["robot_busy"]))
        return record

    def apply_retry_guard(self, available, details):
        """Withhold an identical command whose failure witness is unchanged; never adds an action."""
        guard = getattr(self, "retry_guard", None)
        if guard is None or not guard.records:
            self.retry_admission = None
            return None
        holding, verdicts = self.retry_holding(), {}
        admission = self.human_timing_admission.setdefault("task_admission", {})
        for task, why in list(available.items()):
            row = details.get(task) or {}
            raw = row.get("material") or row.get("item")
            if why or raw is None:
                continue
            verdict = guard.check(task, self.reference(raw), holding=holding, plate=row.get("plate"),
                                  point=self.retry_point)
            if verdict is None:
                continue
            verdicts[task] = verdict
            if verdict["blocked"]:
                available[task] = verdict["reason"]
                details.pop(task, None)
                admission.setdefault(task, {}).update(admitted=False, reason=verdict["reason"])
        active = guard.active(holding, available)
        self.retry_admission = dict(verdicts=verdicts, active_failure=list(active["key"]) if active else None,
                                    blocked=[task for task, row in verdicts.items() if row["blocked"]])
        self.human_timing_admission["retry_guard"] = deepcopy(self.retry_admission)
        return self.retry_admission

    def failure_feedback_view(self, available):
        from scripts.run.smores.human_coordination import failure_feedback

        guard, holding = self.retry_guard, self.retry_holding()
        record = guard.active(holding, available)
        if record is None:
            return None
        task = record["key"][0]
        plate = (self.c.agent.candidate_details.get(task) or {}).get("plate", record["witness"].get("plate"))
        changes = guard.changes(record, holding=holding, plate=plate, point=self.retry_point)
        verdict = ((getattr(self, "retry_admission", None) or {}).get("verdicts") or {}).get(task) or {}
        moving, motion = None, getattr(self, "geom_motion", None)
        if record["failure"]["blocker_geoms"] and motion is not None:
            shift = motion.displacement(record["failure"]["blocker_geoms"], getattr(self.c.data, "geom_xpos", None))
            moving = None if shift is None else shift >= guard.policy.moving_displacement_m
        return failure_feedback(
            record, now=float(self.c.data.time), changes=changes,
            obstacle_shift_m=guard.blocker_shift(record, self.retry_point),
            offered_now=self.offered_same(task, record["key"][1], available),
            offered_items=self.offered_items(available),
            blocked_reason=available.get(task) if verdict.get("blocked") else None,
            robot_moving_now=self.robot_busy(), blocker_moving_recently=moving, available=available,
            dialogue_enabled=bool(self.spec.get("dialogue_enabled")), policy=guard.policy,
            conditional_wait=getattr(self, "conditional_wait", None),
            woken_by=getattr(self, "last_wake_reason", None), wait_bound=self.conditional_wait_limit(),
            still_blocked=self.current_still_blocked(record))

    def conditional_wait_limit(self):
        """Observation-based wait bound: Robot replan interval + measured latency when charged (latency-aware)."""
        from scripts.run.smores.human_coordination import conditional_wait_limit
        from scripts.run.smores.human_requests import world_continues

        run = getattr(getattr(self, "robot", None), "run", None)
        latencies = [row.get("latency_s") for row in (getattr(run, "decisions", None) or []) if isinstance(row, dict)]
        admission = getattr(self, "human_timing_admission", None) or {}
        alternatives = bool((admission.get("parking_last_resort") or {}).get("alternative_actions"))
        return conditional_wait_limit(self.retry_guard.policy, replan_s=self.spec.get("robot_replan_s", 2.),
                                      latencies=latencies, latency_charged=world_continues(self.spec),
                                      alternatives=alternatives)

    def failure_source(self, info, raw):
        """Where the failed motion started: the picked item's measured spot and owner side (no ids in text)."""
        c = self.c
        material = info.get("material") or raw
        holding = material is not None and (material in c.executor.human.attached
                                            or raw in c.executor.human.attached)
        xy, label = None, None
        if material is not None:
            try:
                xy = list(c.runtime.pos(material))[:2]
            except (AttributeError, KeyError, TypeError, ValueError, IndexError):
                xy = list(info["initial_position"])[:2] if info.get("initial_position") else None
            name = str(material)
            noun = next((n for n in ("cracker", "chocolate", "skewer", "marshmallow") if n in name), None)
            source = ("ingredient mat" if (getattr(c.runtime, "resolved", None) or {}).get("ingredient_mats")
                      else "ingredient dish")
            place = source if noun in ("cracker", "chocolate") else "skewer supply" if noun else "side"
            label = ("on the robot's " if name.startswith("robot_") else "on your own ") + place
        return dict(source_xy=xy, source_label=label, holding_item=bool(holding))

    def robot_hand_points(self):
        import numpy as np

        geoms = getattr(self, "robot_hand_geoms", None)
        if not geoms:
            return []
        try:
            return [np.asarray(self.c.data.geom_xpos[g][:2], float) for g in geoms]
        except (AttributeError, IndexError, TypeError):
            return []

    def robot_near_material_last(self, aid, task, candidates):
        """Binding order only: Robot-side ingredients with a Robot hand next to them are offered last."""
        import numpy as np

        hands = self.robot_hand_points()
        limit = self.retry_guard.policy.robot_hand_near_material_m
        if not hands:
            return candidates
        first, last = [], []
        for info in candidates:
            material = info.get("material")
            near = False
            if isinstance(material, str) and material.startswith("robot_"):
                try:
                    xy = np.asarray(self.c.runtime.pos(material), float)[:2]
                    near = min(float(np.linalg.norm(xy - hand)) for hand in hands) <= limit
                except (AttributeError, KeyError, TypeError, ValueError, IndexError):
                    near = False
            (last if near else first).append(info)
        if last and first:
            self.c.runtime.events.append(dict(kind="human_binding_order", t=float(self.c.data.time), task=task,
                                              demoted=[info.get("material") for info in last],
                                              reason="the robot's hand is next to this ingredient on the robot's side",
                                              threshold_m=limit))
        return first + last

    def move_request_evidence(self):
        """Measured Robot blocker of the latest unresolved Human failure (communication ON), else None."""
        guard = getattr(self, "retry_guard", None)
        if guard is None or not self.spec.get("dialogue_enabled"):
            return None
        record = guard.last
        if record is None or guard.records.get(record["key"]) is not record or record["failure"]["family"] != "robot":
            return None
        failure = record["failure"]
        task = record["key"][0]
        plate = (self.c.agent.candidate_details.get(task) or {}).get("plate", record["witness"].get("plate"))
        if guard.changes(record, holding=self.retry_holding(), plate=plate, point=self.retry_point):
            return None
        from scripts.run.smores.human_requests import move_request_text
        still = self.current_still_blocked(record)
        return dict(key=list(record["key"]), count=record["count"], stage=failure.get("stage"),
                    still_blocked_round=still["round"] if still else 0,
                    text=move_request_text(failure, task, still=bool(still)))

    def deliver_move_request(self, delivered_text, now):
        """Template move request once per (failure, consecutive count) if the Human did not ask itself."""
        from scripts.run.smores.human_requests import MOVE_REQUEST

        evidence = self.move_request_evidence()
        if evidence is None:
            return None
        sent = self.__dict__.setdefault("move_requests_sent", set())
        token = (tuple(evidence["key"]), evidence["count"], evidence["still_blocked_round"])
        if token in sent:
            return None
        sent.add(token)
        source = "human_speech" if delivered_text and MOVE_REQUEST.search(delivered_text) else "template"
        if source == "template":
            self.talk.say(getattr(self, "person_label", "person"), evidence["text"], now)
            Episode.person_said(self, evidence["text"], now)
            tracker = getattr(self, "partner_requests", None)
            if tracker is not None:
                tracker.note_speech(evidence["text"], now)
        self.c.runtime.events.append(dict(kind="human_move_request", t=float(now), source=source,
                                          text=evidence["text"] if source == "template" else delivered_text,
                                          task=evidence["key"][0], item=evidence["key"][1],
                                          consecutive_failures=evidence["count"], stage=evidence["stage"],
                                          still_blocked_round=evidence["still_blocked_round"]))
        return source

    def cannot_view(self):
        """{blocked task: measured reason codes} for typed 'cannot' speech claims of this decision."""
        from scripts.run.smores.human_requests import cannot_codes

        blocked = getattr(self, "decision_blocked", None) or {}
        holding = list(self.c.executor.human.attached)
        running = self.c.executor.current is not None
        return {task: cannot_codes(task, why, holding=holding, running=running) for task, why in blocked.items()}

    def offered_items(self, available):
        items = {}
        for task, why in available.items():
            row = self.c.agent.candidate_details.get(task) or {}
            raw = row.get("material") or row.get("item")
            if not why and raw is not None:
                items[task] = self.reference(raw)
        return items

    def offered_same(self, task, item, available):
        """The identical (task, item) command, not the same task bound to another item."""
        return not available.get(task, "unavailable") and self.offered_items(available).get(task) == item

    def conditional_wait_bound(self, command):
        """A wait chosen while a Robot hand/arm blocks the identical command waits on that condition."""
        guard = getattr(self, "retry_guard", None)
        if guard is None or command.get("type") != "wait":
            return None
        record = guard.last
        if record is None or guard.records.get(record["key"]) is not record or record["failure"]["family"] != "robot":
            return None
        task = record["key"][0]
        plate = (self.c.agent.candidate_details.get(task) or {}).get("plate", record["witness"].get("plate"))
        if guard.changes(record, holding=self.retry_holding(), plate=plate, point=self.retry_point):
            return None
        cap = self.conditional_wait_limit()["max_s"]
        try:
            requested = float(command.get("duration_s") or cap)
        except (TypeError, ValueError):
            requested = cap
        return record, min(requested, cap)

    def conditional_wait_wake(self, now):
        """Wake early only for a stated condition; the upper bound is next_human."""
        wait = getattr(self, "conditional_wait", None)
        if wait is None:
            return None
        guard, busy = self.retry_guard, self.robot_busy()
        wait["robot_motion_seen"] = wait["robot_motion_seen"] or bool(busy)
        record, reason = wait["record"], None
        if guard.records.get(record["key"]) is not record:
            reason = "the failed command's situation was resolved"
        else:
            changes = guard.changes(record, holding=self.retry_holding(), plate=record["witness"].get("plate"),
                                    point=self.retry_point)
            if changes:
                reason = "; ".join(changes)
            elif wait["robot_motion_seen"] and busy is False:
                reason = "the robot's current motion ended"
                if record["failure"]["family"] == "robot" and guard.still_blocked(record):
                    reason += ", but its hand/arm is still in this command's path"
                    self.still_blocked = dict(key=record["key"], count=record["count"], t=float(now),
                                              round=int((getattr(self, "still_blocked", None) or {}).get("round", 0)) + 1)
        if reason is None:
            return None
        self.conditional_wait, self.last_wake_reason = None, reason
        self.c.runtime.events.append(dict(kind="human_conditional_wait", phase="woken", t=float(now), reason=reason,
                                          task=record["key"][0], item=record["key"][1], started_t=wait["t"],
                                          path_check=deepcopy(record.get("path_check"))))
        return reason

    def current_still_blocked(self, record):
        """The still-blocked notice for this exact failure record, else None."""
        notice = getattr(self, "still_blocked", None)
        if not notice or record is None or tuple(notice["key"]) != tuple(record["key"]) or notice["count"] != record["count"]:
            return None
        return notice if self.retry_guard.still_blocked(record) else None

    def native_visual_proof(self):
        """Declared visual fixture: dose appearance changes while physics/heat state stays fixed."""
        import numpy as np
        from PIL import Image

        camera, heat = self.robot.render, self.c.runtime.heat_marsh
        fields = {name: getattr(self.c.model, name).copy() for name in camera.fields}
        before = camera.render(camera.snapshot())
        try:
            heat.visuals.apply({name: 55. for name in heat.items}, 55., {name: False for name in heat.items}, force=True)
            snapshot = camera.snapshot()
            after = camera.render(snapshot)
            changed = {name: int(np.count_nonzero(np.any(before[name] != after[name], axis=2))) for name in before}
            if not any(changed.values()):
                raise RuntimeError("Robot cameras did not show the changed native thermal appearance")
            for name in before:
                Image.fromarray(before[name]).save(self.args.out / f"robot-{name}-raw.png")
                Image.fromarray(after[name]).save(self.args.out / f"robot-{name}-brown.png")
            (self.args.out / "visual-proof.json").write_text(json.dumps(dict(
                fixture="visual-only dose0 versus55; unchanged physics/thermal state", changed_pixels=changed,
                geoms=len(camera.src), native_dose={name: heat.dose(name) for name in heat.items}), indent=2))
        finally:
            for name, value in fields.items():
                getattr(self.c.model, name)[:] = value

    def human_observation(self, available, messages):
        from scripts.run.smores.human_prompt import plain_support_names

        c = self.c
        self.decision_blocked = {t: why for t, why in available.items() if why}
        observation = dict(sim_time_s=float(c.data.time), task_goal=self.goal,
                    human_engine=dict(available_tasks=[t for t, why in available.items() if not why],
                                      blocked_tasks=self.decision_blocked.copy(),
                                      last_executor_result=self.atomic_results[-1] if self.atomic_results else None,
                                      binding_diagnostics=plain_support_names(
                                          {task: detail for (aid, task), detail in c.rules.binding_diagnostics.items()
                                           if aid == str(c.actor["id"])}),
                                      available_skill_definitions=c.agent.candidate_details),
                    available_skill_definitions=c.agent.candidate_details,
                    running_skill=c.executor.current["task"] if c.executor.current else None,
                    current_execution=c.executor.execution_observation(), human_paused=self.human_paused,
                    partner_messages=[dict(t=row.t, speaker=getattr(self, "partner_label", "robot"), text=row.text)
                                      for row in messages],
                    recent_dialogue=self.talk.log()[-16:], command_history=self.command_results[-8:],
                    own_message_history=[row for row in self.talk.log()
                                         if row["who"] == getattr(self, "person_label", "person")],
                    own_state=dict(holding=list(c.executor.human.attached)))
        goal = c.runtime.goal()
        observation["task_state"] = dict(completed=goal["completed"], target=c.runtime.N, goal_complete=goal["satisfied"])
        if getattr(self, "seat", None) is not None:
            observation.update(robot_observed=self.seat.partner.observed(float(c.data.time)),
                               safety_hold=self.pause_reason,
                               obstruction=self.protocol.clearance_observation(float(c.data.time), 0.0))
        timing = getattr(self, "human_timing", None)
        if timing is not None:
            observation["human_thermal"] = timing.facts()
            observation["human_engine"]["timing_admission"] = self.human_timing_admission
            observation["human_engine"]["last_command_guard"] = getattr(self, "last_human_command_guard", None)
        if getattr(self, "human_coordinator", None) is not None:
            self.coordination_snapshot = self.grounded_snapshot(observation["available_skill_definitions"])
            observation["human_coordination"] = self.coordination_snapshot.to_dict()
        if getattr(self, "retry_guard", None) is not None:
            feedback = self.failure_feedback_view(available)
            if feedback is not None:
                observation["failure_feedback"] = feedback
        requests = self.partner_request_view(observation) if getattr(self, "partner_requests", None) else None
        if requests is not None:
            observation["partner_requests"] = requests
        return observation

    def partner_request_view(self, observation):
        """Re-check open Robot requests against the scene of THIS decision; None when communication is OFF."""
        tracker = getattr(self, "partner_requests", None)
        if tracker is None or not tracker.enabled:
            return None
        c = self.c
        current = c.executor.current
        coordination = observation.get("human_coordination") or {}
        view = tracker.evaluate(
            now=float(c.data.time), available={task: why for task, why in
                                               ((t, "") for t in observation["human_engine"]["available_tasks"])}
            | observation["human_engine"]["blocked_tasks"],
            details=c.agent.candidate_details, holding=list(c.executor.human.attached),
            running_task=current["task"] if current is not None else None,
            thermal=(observation.get("human_thermal") or {}).get("items") or {},
            reference=self.reference, aliases=coordination.get("aliases") or {})
        return view if view and (view["open"] or view["recently_closed"]) else None

    def reference(self, item):
        """One public-grounding identity: native object names, including rods."""
        return self.c.runtime.items[item]["skewer"] if item in self.c.runtime.items else item

    def pose_snapshot(self):
        from cooke.tasks.smores.pose_contract import build_pose_snapshot

        query = getattr(self.c.executor.adapter, "recovery_route_context", None)
        return build_pose_snapshot(self.c.runtime, self.c.runtime.attached(), route_context=query() if query else None)

    def cancel_held_recovery_plan(self, reason):
        """Clean only the idle optional controller, before a normal start."""
        if self.c.executor.current is not None:
            return False
        human = self.c.executor.human
        prepared = getattr(human, "prepared_recovery_motion", None)
        if prepared is None:
            return False
        controller = prepared.service.controller
        controller.cancel(reason)
        if getattr(human, "recovery_motion_service", None) is controller:
            human.recovery_motion_service = None
        human.prepared_recovery_motion = None
        self.held_planning_pending = False
        return True

    def chain_options(self, pose):
        adapter = self.c.executor.adapter
        query = getattr(adapter, "held_chain_options", None)
        return query(str(self.c.actor["id"]), pose["scene_token"]) if query else []

    def prospective_estimates(self, pose):
        query = getattr(self.c.executor.adapter, "prospective_chain_estimates", None)
        return query(str(self.c.actor["id"]), pose["scene_token"]) if query else None

    def execution_events(self, pose):
        """Keep original lifecycle evidence; refresh only explicit native witnesses."""
        adapter, events = self.c.executor.adapter, []
        for original in self.c.runtime.events:
            if original.get("kind") not in ("human_recovery_motion", "human_native_execution"):
                continue
            event = deepcopy(original)
            if event.get("phase") == "effect_verified" and event.get("scene_token") != pose["scene_token"]:
                verify = getattr(adapter, "reverify_effect", None)
                proof = (self.reverify_execution(original, pose) if event["kind"] == "human_native_execution" else
                         verify(original, pose["scene_token"], pose["generation"]) if verify else None)
                if proof:
                    event["fresh_verification"] = deepcopy(proof)
                    event["fresh_verification"]["item"] = self.reference(proof.get("item"))
            event["item"] = self.reference(event.get("item"))
            events.append(event)
        active = self.c.executor.current
        healthy = bool(active and not self.human_paused and not self.c.executor.human.failed
                       and not self.c.executor.human.blocked_reason)
        if healthy and active.get("info", {}).get("attempt_id"):
            info = active["info"]
            for phase in ("plan_admitted", "started"):
                matching = [event for event in events if event.get("phase") == phase
                            and event.get("attempt_id") == info["attempt_id"]]
                if not matching:
                    continue
                original = matching[-1]
                if original.get("scene_token") == pose["scene_token"]:
                    continue
                events.append(dict(original, event_id=f"{info['attempt_id']}:{phase}:observed:{pose['generation']}",
                                   source_event_id=original["event_id"], scene_token=pose["scene_token"],
                                   captured_sim_time_s=pose["captured_sim_time_s"],
                                   observation_basis="fresh matching currently running execution; original start retained"))
        return events

    def history_preserved(self, item, before):
        """Earlier native thermal evidence must remain; new world heating is allowed."""
        if before is None or item not in self.c.runtime.items:
            return True
        after = self.c.runtime.sessions.state[item]
        for field in ("entry_t", "exit_t", "exit_dose", "terminal"):
            if before.get(field) is not None and after.get(field) != before[field]:
                return False
        completed = [row for row in before.get("intervals", ()) if row.get("exit_t") is not None]
        return after.get("intervals", [])[:len(completed)] == completed

    def reverify_execution(self, event, pose):
        binding = event.get("binding") or {}
        if event.get("phase") != "effect_verified" or not event.get("attempt_id"):
            return None
        try:
            satisfied, _ = self.c.runtime.satisfied(
                event["task"], event["runtime_item"], self.c.runtime.attached(), binding)
        except (KeyError, ValueError):
            return None
        preserved = self.history_preserved(event["runtime_item"], event.get("thermal_history_before"))
        if not satisfied or not preserved:
            return None
        return dict(current_scene_token=pose["scene_token"], current_generation=pose["generation"],
                    source_event_id=event["event_id"], actor=event["actor"], item=event["item"],
                    attempt_id=event["attempt_id"], task_satisfied=True, history_preserved=True,
                    support_valid=True)

    def native_execution_event(self, task, info, phase, verification=None):
        from cooke.tasks.smores.repair import RECOVERY_TASKS

        if task in RECOVERY_TASKS or task == "DiscardSkewer":
            return
        context = {key: info.get(key) for key in ("decision_id", "decision_scene_token", "decision_snapshot_id", "attempt_id")}
        if not context["attempt_id"]:
            return
        row = dict(kind="human_native_execution", phase=phase, task=task, original_task=task,
                   actor=str(self.c.actor["id"]), item=info.get("material") or info["item"],
                   runtime_item=info["item"], attempt_id=context["attempt_id"],
                   event_id=f"{context['attempt_id']}:{phase}", scene_token=context["decision_scene_token"],
                   captured_sim_time_s=float(self.c.data.time), binding=deepcopy(info),
                   thermal_history_before=deepcopy(info.get("thermal_history_before")),
                   verification=verification or {}, **{key: value for key, value in context.items() if key != "attempt_id"})
        self.c.runtime.events.append(row)

    def grounded_snapshot(self, offers=None):
        from scripts.run.smores.human_timing import HumanTiming

        c, pose = self.c, self.pose_snapshot()
        options = self.chain_options(pose)
        timing = HumanTiming(c, self.human_paused, held_chain_options=options, scene_token=pose["scene_token"],
                             prospective_chain_estimates=self.prospective_estimates(pose))
        thermal = deepcopy(timing.facts())
        thermal["items"] = {self.reference(key): value for key, value in thermal.get("items", {}).items()}
        wire_options = []
        for option in options:
            row = deepcopy(option)
            row.setdefault("binding", row.get("item"))
            row["item"] = self.reference(row.get("item"))
            wire_options.append(row)
        context = dict(actor_id=str(c.actor["id"]), human_thermal=thermal,
                       ready_bases=c.rules.ready_bases(), remaining_commitment=timing.remaining,
                       deadlines=thermal.get("estimated_timing"),
                       current_execution=c.executor.execution_observation(),
                       claims={lid: dict(owner=lease.owner, keys=list(lease.keys))
                               for lid, lease in c.runtime.claims.leases.items()})
        if getattr(self.human_speech, "rule_based", False):
            context["item_keys"] = {str(key): self.reference(key) for key in getattr(c.runtime, "items", {})}
            context["slot_phrases"] = self.slot_phrases()
        recovery = getattr(c.executor.adapter, "recovery_observation", None)
        if recovery:
            context["current_execution"] = dict(execution=context["current_execution"], recovery=recovery())
        return self.human_coordinator.snapshot(
            context, offers if offers is not None else c.agent.candidate_details,
            pose, wire_options, self.execution_events(pose))

    def timing_view(self, *, paused=None):
        from scripts.run.smores.human_timing import HumanTiming

        pause = self.human_paused if paused is None else paused
        if getattr(self, "human_coordinator", None) is None:
            return HumanTiming(self.c, pause)
        pose = self.pose_snapshot()
        return HumanTiming(self.c, pause, held_chain_options=self.chain_options(pose), scene_token=pose["scene_token"],
                           prospective_chain_estimates=self.prospective_estimates(pose))

    def commit_human_speech(self, response, requested, command, reason, source):
        """Review only after actual command admission, and deliver once."""
        c, active = self.c, self.c.executor.current
        context = self.human_decision_context
        snapshot = self.grounded_snapshot()
        task = command.get("task_id") if reason is None else requested.get("task_id")
        if task is None and active and command.get("type") in ("continue", "wait", "stop"):
            task = active["task"]
        binding = command.get("binding") if reason is None else requested.get("binding")
        if binding is None and active:
            binding = active["info"].get("material") or active["info"].get("item")
        if task and task.startswith("Place"):
            offered = (getattr(self, "decision_offers", {}) or {}).get(task, {})
            binding = offered.get("material") or binding
        receipt = dict(
            decision_id=context["decision_id"], requested_command=physical_command(requested),
            actual_command=physical_command(command) if reason is None else None, accepted=reason is None,
            raw_requested_command=deepcopy(requested), raw_actual_command=deepcopy(command) if reason is None else None,
            rejection_reason=reason, source=source, item=self.reference(binding), task=task,
            attempt_id=(active["info"].get("attempt_id") if active else None) or context["attempt_id"],
            execution_id=active.get("execution_id") if active else None,
            scene_token=snapshot.scene_token, generation=snapshot.generation,
            accepted_sim_time=float(c.data.time) if reason is None else None,
            currently_running=bool(active and not self.human_paused and not c.executor.human.failed
                                   and not c.executor.human.blocked_reason),
            running_item=self.reference(active["info"].get("material") or active["info"].get("item")) if active else None)
        tracker = getattr(self, "partner_requests", None)
        if tracker is not None and tracker.enabled:
            receipt["partner_requests"] = tracker.speech_view()
        if self.spec.get("dialogue_enabled") and getattr(self, "retry_guard", None) is not None:
            receipt["move_request"] = self.move_request_evidence()
        if self.spec.get("dialogue_enabled") and getattr(self, "decision_blocked", None) is not None:
            receipt["cannot"] = self.cannot_view()
        if getattr(self.human_speech, "rule_based", False):
            receipt["speech_context"] = self.speech_context()
        if active is None and reason is None:
            draft = response.get("speech_draft")
            claims = draft.get("claims", []) if isinstance(draft, dict) else []
            outcomes = {claim.get("event_id") for claim in claims if claim.get("kind") == "outcome"}
            evidence = [event for event in snapshot.recovery_events if event.get("event_id") in outcomes
                        and event.get("phase") == "effect_verified" and str(event.get("actor")) == str(c.actor["id"])]
            if len(evidence) == 1:
                event = evidence[0]
                receipt.update(item=event["item"], attempt_id=event["attempt_id"], task=event.get("task", event.get("original_task")),
                               reference_scope="named completed execution; current native witness still required")
        verdict = self.human_speech.review(response.get("speech_draft"), snapshot, receipt, snapshot.recovery_events)
        if (self.spec["dialogue_enabled"] and verdict.reasons and response.get("speech_draft") is not None
                and not getattr(self.human_speech, "rule_based", False)):
            from scripts.run.smores.human_prompt import model_speech_repair

            client = self.qwen.client
            call_id = context["decision_id"] + ":speech-repair"

            def repair(request):
                self.usage.write("request", "human", call_id, phase="speech_repair")
                repair_folder = self.qwen.out / f"speech-repair-{self.human_decisions:04d}"
                repair_folder.mkdir(exist_ok=False)
                (repair_folder / "request.json").write_text(json.dumps(request, indent=2))
                repair_text = json.dumps(model_speech_repair(request))
                names = getattr(self, "seat_names", None)
                if names is not None:
                    from scripts.run.smores.seat import worded_values

                    repair_text = names.shown(json.dumps(worded_values(model_speech_repair(request), self.partner_wording)))
                    (repair_folder / "user_text.txt").write_text(repair_text)
                try:
                    result = client(dict(system="Repair only the typed speech draft. The physical command is fixed.",
                                         user_text=repair_text, images=[], seed=self.args.seed,
                                         response_schema=request["response_schema"], max_new_tokens=self.spec["human_max_tokens"]))
                except Exception as error:
                    self.usage.response("human", call_id, {}, phase="speech_repair", error=type(error).__name__)
                    (repair_folder / "failure.json").write_text(json.dumps(
                        dict(error=type(error).__name__, details=str(error)), indent=2))
                    raise
                (repair_folder / "raw-response.json").write_text(json.dumps(result, indent=2))
                self.usage.response("human", call_id, result, phase="speech_repair")
                try:
                    return json.loads(result["text"])
                except (ValueError, TypeError):
                    (repair_folder / "parse-error.json").write_text(json.dumps(dict(reason="invalid repair JSON; raw preserved")))
                    return {"speech": None}

            verdict = self.human_speech.repair_speech(verdict, verdict.command_digest, repair)
            refreshed = self.grounded_snapshot()
            if (refreshed.scene_token, refreshed.generation) != (snapshot.scene_token, snapshot.generation):
                receipt = dict(receipt, scene_token=refreshed.scene_token, generation=refreshed.generation,
                               currently_running=c.executor.current is not None,
                               admission_scene_token=context["decision_scene_token"])
                verdict = self.human_speech.review(verdict.draft, refreshed, receipt, refreshed.recovery_events)
        repeated = tracker is not None and tracker.is_repeat_question(verdict.delivered_candidate)
        if repeated:
            verdict.delivered_candidate = None
            verdict.reasons.append("repeated question suppressed: no partner reply since the same question")
        delivered = self.human_speech.commit(verdict, self.spec["dialogue_enabled"])
        event = delivered["speech_event"]
        event.update(kind="human_speech_commit", t=float(c.data.time),
                     delivered_sim_time=float(c.data.time) if delivered["delivered_text"] else None,
                     delivery_result="sent" if delivered["delivered_text"] else
                     ("suppressed_repeat" if repeated else "withheld"))
        c.runtime.events.append(event)
        if delivered["delivered_text"]:
            self.talk.say(getattr(self, "person_label", "person"), delivered["delivered_text"], float(c.data.time))
            Episode.person_said(self, delivered["delivered_text"], float(c.data.time))
            if tracker is not None:
                draft = verdict.draft if isinstance(verdict.draft, dict) else {}
                used = set(verdict.claim_ids)
                for claim in draft.get("claims", []):
                    if claim.get("kind") == "request" and claim.get("id") in used:
                        tracker.decline(claim.get("ref"), claim.get("value"), float(c.data.time))
                reply = getattr(verdict, "reply", None) or {}
                if reply.get("stance") == "decline" and reply.get("request_id") and reply.get("code"):
                    tracker.decline(reply["request_id"], reply["code"], float(c.data.time))
                tracker.note_speech(delivered["delivered_text"], float(c.data.time), act=draft.get("act"))
        if getattr(self, "retry_guard", None) is not None:
            self.deliver_move_request(delivered["delivered_text"], float(c.data.time))
        return receipt

    def slot_phrases(self):
        """{'s03': 'the third spot from the heater on the shared board'} from the adapter's heater ordering."""
        import re

        location = getattr(self.c.executor.adapter, "location", None)
        names = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth")
        result = {}
        for plate in (getattr(self.c.runtime, "assembly_slots", None) or {}):
            try:
                found = re.search(r"position (\d+) counting from the overhead heater", location(plate))
            except (TypeError, KeyError, ValueError, AttributeError):
                found = None
            if found and 0 < int(found.group(1)) <= len(names):
                result[f"s{int(plate):02d}"] = f"the {names[int(found.group(1)) - 1]} spot from the heater on the shared board"
        return result

    def speech_context(self):
        """Measured facts the natural speech review checks claims against (no ids leave this dict)."""
        c, now = self.c, float(self.c.data.time)
        tracker = getattr(self, "partner_requests", None)
        view = (tracker.last_view or {}) if tracker is not None and tracker.enabled else {}
        goal = c.runtime.goal()
        recent = [row for row in self.atomic_results[-4:]
                  if row.get("task_satisfied") is True and now - float(row.get("t_end") or now) <= 20.]
        return dict(holding=[self.reference(item) for item in c.executor.human.attached],
                    completed=goal.get("completed"), target=c.runtime.N, goal_complete=bool(goal.get("satisfied")),
                    recent_successes=[row.get("task") for row in recent],
                    open_requests=deepcopy(view.get("open") or []))

    def physical_candidates(self):
        """The shared engine's offers for this person (with two persons: against both bodies, his own index)."""
        c = self.c
        peers = getattr(self, "peers", None)
        if peers is None:
            return c.agent.candidates(paused=("0",) if self.human_paused else ())
        index = str(next(i for i, (_, executor, _) in enumerate(peers) if executor is c.executor))
        return c.agent.candidates(peers=peers, paused=(index,) if self.human_paused else ())

    def human_candidates(self):
        """The H+R model chooses among all physically and temporally safe offers."""

        c = self.c
        physical = self.physical_candidates()
        self.human_timing = self.timing_view()
        available, details, self.human_timing_admission = self.human_timing.filter(
            physical, c.agent.candidate_details)
        bypass = getattr(self, "retry_guard_bypass", None)
        if bypass and getattr(self, "retry_guard", None) is not None:
            self.retry_admission = dict(verdicts={}, active_failure=None, blocked=[], bypassed_for=bypass)
            self.human_timing_admission["retry_guard"] = deepcopy(self.retry_admission)
            retry = None
        else:
            retry = self.apply_retry_guard(available, details) if getattr(self, "retry_guard", None) else None
        failure_active = bool(retry and retry["active_failure"])
        alternatives = [task for task, why in available.items() if not why and task not in (
            "ParkHeldSkewer", "ParkHeldMaterial", "wait", "continue", "inspect", "Wait", "Continue", "Inspect")]
        blocked_parking = []
        if alternatives and not failure_active:
            for task in ("ParkHeldSkewer", "ParkHeldMaterial"):
                if task in available and not available[task]:
                    why = "parking is a last resort; feasible alternatives: " + ", ".join(alternatives)
                    available[task] = why
                    details.pop(task, None)
                    self.human_timing_admission["task_admission"][task].update(
                        admitted=False, reason=why, alternative_actions=list(alternatives))
                    blocked_parking.append(task)
        self.human_timing_admission["parking_last_resort"] = dict(
            alternative_actions=alternatives, blocked_parking=blocked_parking)
        if failure_active:
            self.human_timing_admission["parking_last_resort"]["kept_during_failure"] = retry["active_failure"]
        retry_clear = getattr(self, "retry_clear", None)
        if retry_clear is not None:
            for task, why in list(available.items()):
                if not why and retry_clear.waiting(task):
                    available[task] = RETRY_HELD
                    details.pop(task, None)
                    self.human_timing_admission["task_admission"].setdefault(task, {}).update(
                        admitted=False, reason=RETRY_HELD)
        c.agent.candidate_details = details
        self.last_available = dict(available)
        return available

    def start_human_choice(self, command, offered, source="human"):
        """Recheck the chosen binding and deadline at start; never silently replace it."""
        c, task = self.c, command["task_id"]
        previous = dict(offered.get(task, {}))
        available = self.human_candidates()
        current = c.agent.candidate_details.get(task, {})
        reason = available.get(task, "not in current candidates") or None
        if reason is None and any(previous.get(k) != current.get(k) for k in ("item", "plate", "rack", "material")):
            reason = "physical binding changed after decision; query current candidates"
        if reason is None and command.get("binding") != current.get("item"):
            reason = "chosen binding differs from the current offered item"
        c.runtime.events.append(dict(kind="human_start_revalidation", t=float(c.data.time), task=task,
                                     requested=dict(command), reason=reason,
                                     retry_recheck=((getattr(self, "retry_admission", None) or {}).get("verdicts") or {}).get(task),
                                     timing=self.human_timing_admission["task_admission"].get(task)))
        if reason is not None:
            return reason
        if getattr(self, "human_decision_context", None):
            c.actor["decision_context"] = deepcopy(self.human_decision_context)
        reason = self.agent_start(command, available, source)
        if reason is None and c.executor.current is not None:
            c.executor.current["timing_start_clock_s"] = c.executor.adapter.motion.execution_now(float(c.data.time))
            if getattr(self, "human_decision_context", None):
                for info in (c.executor.current["info"], (c.actor.get("current") or {}).get("binding", {})):
                    info.update({key: value for key, value in self.human_decision_context.items() if key != "attempt_id"})
                info = c.executor.current["info"]
                info["thermal_history_before"] = deepcopy(c.runtime.sessions.state.get(info["item"]))
                self.native_execution_event(task, info, "plan_admitted")
                self.native_execution_event(task, info, "started")
        return reason

    def execute_human_choice(self, response, offered):
        """Reject unsafe delay; explicitly execute a unique timely normal retrieval.

        Policy: after one returned unsafe choice, at most one deterministic
        fallback, zero extra model calls. Never fallback while occupied or when
        choices are ambiguous. Suppress rejected action speech in either case.
        """

        c, now = self.c, float(self.c.data.time)
        requested = deepcopy(response)
        command = deepcopy(response.get("command") or {})
        kind, reason = command.get("type"), None
        projection = None
        if kind == "start_task":
            reason = self.start_human_choice(command, offered)
        else:
            timing = self.timing_view(paused=self.human_paused and kind != "continue")
            projection = timing.command_admission(command, self.spec["idle_ask_s"])
            reason = None if projection.ok else projection.reason
            if reason is not None and self.accept_wait_nothing_admissible(command, reason, now):
                reason = None
            if reason is None and kind in ("continue", "stop"):
                self.stopped = kind == "stop"
                if getattr(self, "seat", None) is None:
                    self.human_paused = self.stopped
        if reason is None:
            return command, None, response.get("partner_message"), "qwen"

        self.command_results.append(dict(t=now, command=deepcopy(command), reason=reason, executed=False,
                                         source="qwen", requested_response=requested))
        available = self.human_candidates()
        safe = [task for task, why in available.items() if not why]
        guard_facts, guard_admission = self.human_timing.facts(), deepcopy(self.human_timing_admission)
        fallback, fallback_reason = None, None
        if (safe == ["RemoveFromRack"] and c.executor.current is None and not c.executor.human.attached
                and not self.human_paused and not (kind == "start_task" and command.get("task_id") == "RemoveFromRack")):
            fallback = dict(type="start_task", task_id="RemoveFromRack",
                            binding=c.agent.candidate_details["RemoveFromRack"]["item"])
            fallback_reason = self.start_human_choice(fallback, deepcopy(c.agent.candidate_details))
        audit = dict(kind="human_command_guard", t=now, source="human_timing_guard",
                     policy="one unsafe returned choice; unique normal retrieval only; zero extra model calls",
                     requested_response=requested, rejection_reason=reason,
                     rejected_command_projection=projection.rows if projection is not None else None,
                     executed_command=deepcopy(fallback) if fallback is not None and fallback_reason is None else None,
                     fallback_rejection=fallback_reason, speech_source="suppressed_rejected_model_response",
                     timing=guard_facts, admission=guard_admission)
        c.runtime.events.append(audit)
        self.last_human_command_guard = audit
        if fallback is not None and fallback_reason is None:
            return fallback, None, None, "human_timing_guard"
        return command, reason if fallback_reason is None else fallback_reason, None, "human_timing_rejection"

    def progress_state(self, native):
        """The measured state the score reads (evaluation/smores_metrics.py), recorded in goal_progress on change:
        each slot's bottom / chocolate / marshmallow / top checks and each rod's phase (its roast once it is out of
        the heat, and whether it fell). Reads only: the roast is the heat sessions' own exit judgement, without
        runtime.roast_ok's terminal marking."""
        rt = self.c.runtime
        slots = {str(s): [bool(v["checks"].get(k)) for k in ("bottom", "chocolate", "marsh", "top")]
                 for s, v in (native.get("slots") or {}).items()}
        rods = {}
        for key, it in (getattr(rt, "items", None) or {}).items():
            fallen = bool(rt.item_fallen(key))
            done = it["phase"] in ("held_removed", "assembled", "parked")
            rods[key] = [it["phase"], bool(rt.sessions.roast_ok_at_exit(key, fallen)) if done else None, fallen]
        return dict(slots=slots, rods=rods)

    def record_human_candidates(self, actor, command=None, available=None):
        """Persist actual native binding exclusions and current resource claims."""
        c, aid = self.c, str(actor["id"])
        c.runtime.events.append(dict(
            kind="human_candidate_decision", t=float(c.data.time), actor=aid,
            available=available, command=command,
            bindings=deepcopy(c.rules.binding_trace.get(aid, {})),
            selection=deepcopy(c.rules.selection_trace.get(aid)),
            claims={lid: dict(owner=lease.owner, keys=list(lease.keys))
                    for lid, lease in c.runtime.claims.leases.items()}))

    def human_control(self, now, skill_ended=False):
        """One person's decision: asked (human_decide), then his answer applied (human_apply)."""
        decided = self.human_decide(now, skill_ended)
        if decided is not None:
            self.human_apply(now, decided)

    def human_decide(self, now, skill_ended=False):
        """The first half: whether he is asked now, his observation and his model's answer. Returns (response,
        observation), or None when he is not asked (or is the State Engine person, who starts his job here)."""
        c, s = self.c, self.spec
        seat = getattr(self, "seat", None)
        gap = seat is not None and seat.message_wake_gap_s > 0
        if seat is not None:
            messages = seat.hear()
            if not gap:
                seat.inbox.clear()
            self.heard = seat.heard
        else:
            messages, self.heard = self.talk.since(self.heard, "robot")
        protocol = getattr(self, "protocol", None)
        if protocol is not None and messages and protocol.clearance_since is not None:
            protocol.clearance_replies = (protocol.clearance_replies + list(messages))[-4:]
        tracker = getattr(self, "partner_requests", None)
        if tracker is not None and messages:
            tracker.ingest(messages, now)
        speech_review = getattr(self, "human_speech", None)
        if messages and getattr(speech_review, "rule_based", False):
            speech_review.note_partner_lines(messages, now)
        if self.qwen is None:
            if c.executor.running() or now < self.next_human:
                return
            from scripts.run.smores.native import solo_command
            self.next_human = now + float(c.runtime.package["runtime"]["decision_interval_s"])
            if self.args.native_check:
                available = c.agent.candidates()
                self.recorder.event("native_candidate_probe", now, available=available)
                command = (dict(type="start_task", task_id="TakeLoadedSkewer")
                           if available.get("TakeLoadedSkewer") == "" else None)
            else:
                command = solo_command(c)
            self.record_human_candidates(c.actor, command, available if self.args.native_check else None)
            if command:
                reason = self.agent_start(command)
                self.command_results.append(dict(t=now, command=command, reason=reason))
            self.schedule.mark("human", now)
            return
        woken = self.conditional_wait_wake(now) if getattr(self, "conditional_wait", None) else None
        if woken is not None:
            self.next_human = min(self.next_human, now)
        watch, job_woke = getattr(self, "job_watch", None), False
        if (watch is not None and not c.executor.running() and now < self.next_human
                and watch.check(now, self.job_startable)):  # fmt: skip
            self.next_human, job_woke = now, True
        by_message = seat.message_wakes(now) if gap else bool(messages and s["human_wake_message"])
        due = now >= self.next_human or (skill_ended and s["wake_skill_end"]) or by_message
        if not due or self.human_decisions >= s["human_decisions"] or not self.schedule.allows("human", now):
            return None
        if self.unchanged_recheck_holds(now, woken=woken is not None or job_woke, by_message=by_message,
                                        skill_ended=bool(skill_ended and s["wake_skill_end"])):
            return None
        if gap:
            messages, seat.inbox = list(seat.inbox), []
            if by_message:
                seat.message_wake_t = float(now)
        pending_wait = getattr(self, "conditional_wait", None)
        if pending_wait is not None:
            self.conditional_wait = None
            self.last_wake_reason = ("upper bound reached; the condition was not met" if now >= pending_wait["until"] - 1e-9
                                     else "a partner message or skill event arrived")
            c.runtime.events.append(dict(kind="human_conditional_wait", phase="woken", t=now,
                                         reason=self.last_wake_reason, task=pending_wait["record"]["key"][0],
                                         item=pending_wait["record"]["key"][1], started_t=pending_wait["t"]))
        available = self.human_candidates()
        if c.executor.current is None:
            prepared = getattr(c.executor.human, "prepared_recovery_motion", None)
            if self.human_timing_admission["parking_last_resort"]["alternative_actions"]:
                if prepared is not None and getattr(prepared.service.controller.handle, "status", None) == "pending":
                    self.cancel_held_recovery_plan("productive ordinary choice precedes optional planning")
        self.record_human_candidates(c.actor, available=available)
        observation = self.human_observation(available, messages)
        self.last_wake_reason = None
        response = c.agent.decide(observation, self.views.capture(self.human_decisions))
        return response, observation

    def human_apply(self, now, decided):
        """The second half: his answer through the timing guard and the start re-validation, the next ask time, and
        his speech after the applied command."""
        c, s = self.c, self.spec
        response, observation = decided
        seat = getattr(self, "seat", None)
        tracker = getattr(self, "partner_requests", None)
        requested_command = deepcopy(response.get("command") or {})
        if getattr(self, "human_coordinator", None) is not None:
            decision_id = f"human-decision:{self.human_decisions}"
            self.human_decision_context = dict(
                decision_id=decision_id, attempt_id=decision_id + ":attempt",
                decision_scene_token=self.coordination_snapshot.scene_token,
                decision_snapshot_id=self.coordination_snapshot.snapshot_id)
            self.decision_offers = deepcopy(observation["available_skill_definitions"])
        self.human_decisions += 1
        if seat is not None:
            seat.asked = self.human_decisions
        self.schedule.mark("human", now)
        command, reason, speech, source = self.execute_human_choice(response, observation["available_skill_definitions"])
        if reason is not None:
            admitted = any(row["admitted"] for row in self.human_timing_admission["task_admission"].values())
            delay, wake = self.human_timing.rejection_recheck(admitted)
            self.last_human_command_guard["reconsideration"] = wake
            self.next_human = now + delay
            self.arm_unchanged_recheck(now, command, wake)
        else:
            self.unchanged_recheck = None
            self.next_human = now + float(command.get("duration_s") or s["idle_ask_s"])
            bound = self.conditional_wait_bound(command) if getattr(self, "retry_guard", None) else None
            if bound is not None:
                record, seconds = bound
                self.next_human = now + seconds
                self.conditional_wait = dict(record=record, t=now, until=now + seconds,
                                             robot_motion_seen=bool(self.robot_busy()))
                c.runtime.events.append(dict(
                    kind="human_conditional_wait", phase="started", t=now, task=record["key"][0], item=record["key"][1],
                    cause=record["failure"]["cause"], max_s=seconds, robot_busy=self.robot_busy(),
                    wakes_when="the robot's blocking hand/arm moves away, the robot's motion ends, held items change"
                               + (", or partner message" if s["dialogue_enabled"] else "")))
            if getattr(self, "wait_nothing_admissible", False):
                self.unchanged_recheck = dict(t=float(now), until=float(self.next_human),
                                              available=dict(self.last_available or {}),
                                              held=tuple(sorted(c.executor.human.attached)), skipped=0)
                self.next_human = float(now) + float(c.runtime.package["runtime"]["decision_interval_s"])
        self.wait_nothing_admissible = False
        if tracker is not None and reason is None:
            if command.get("type") == "start_task":
                tracker.note_start(command.get("task_id"), now, source)
            else:
                tracker.note_command(command, now)
        receipt = None
        if getattr(self, "human_speech", None) is not None:
            receipt = self.commit_human_speech(response, requested_command, command, reason, source)
        else:
            from scripts.run.smores.human_requests import MOVE_REQUEST
            guarded = getattr(self, "retry_guard", None) is not None
            if not speech:
                pass
            elif tracker is not None and tracker.is_repeat_question(speech):
                c.runtime.events.append(dict(kind="human_speech_suppressed", t=now, text=speech,
                                             reason="repeated question; no partner reply since"))
                speech = None
            elif guarded and MOVE_REQUEST.search(speech) and self.move_request_evidence() is None:
                c.runtime.events.append(dict(kind="human_speech_suppressed", t=now, text=speech,
                                             reason="move request without a measured robot blocker"))
                speech = None
            else:
                self.talk.say(getattr(self, "person_label", "person"), speech, now)
                Episode.person_said(self, speech, now)
                if tracker is not None:
                    tracker.note_speech(speech, now)
            if guarded:
                self.deliver_move_request(speech, now)
        self.command_results.append(dict(t=now, command=command, reason=reason, executed=reason is None, source=source,
                                         command_receipt=receipt))
        from cooke.human.person_seat import JobWatch

        watch = self.__dict__.setdefault("job_watch", JobWatch())
        watch.arm(now, bool((observation.get("human_engine") or {}).get("available_tasks")), bool(c.executor.running()))

    def job_startable(self):
        """Whether the person could start a job now: the offers his next observation would show (human_candidates'
        physically and temporally safe offers, minus the jobs the failed-command retry guard and the blocked rule's
        RetryWhenClear hold back), without human_candidates' records. The shared re-ask rule's JobWatch check, as
        Sandwich (hybrid_run.job_startable), Fruit (startable_now) and Canape (its offers) do it.
        Both holds count: skipping them, while a held job was the only one, the watch would call it startable
        every 0.25 s, the model would be asked, see it not offered and wait, and the watch would fire again 0.25 s
        later. A hold that ends still asks him at once: RetryWhenClear's release
        wakes him (release_clear_retries), and the retry guard's verdict is checked here at every watch poll."""
        available, details, _ = self.timing_view().filter(self.physical_candidates(), self.c.agent.candidate_details)
        guard, clear = getattr(self, "retry_guard", None), getattr(self, "retry_clear", None)
        bypass = getattr(self, "retry_guard_bypass", None)
        holding = self.retry_holding() if guard is not None and guard.records and not bypass else None
        for task, why in available.items():
            if why or task in ("ParkHeldSkewer", "ParkHeldMaterial", "wait", "continue", "inspect", "Wait",
                               "Continue", "Inspect"):
                continue
            if clear is not None and clear.waiting(task):
                continue
            if holding is not None:
                row = details.get(task) or {}
                raw = row.get("material") or row.get("item")
                if raw is not None:
                    verdict = guard.check(task, self.reference(raw), holding=holding, plate=row.get("plate"),
                                          point=self.retry_point)
                    if verdict is not None and verdict["blocked"]:
                        continue
            return True
        return False

    def raw_diagnostics(self, force=False):
        c, now = self.c, float(self.c.data.time)
        row = dict(human_activity=c.executor.activity(), human_holding=sorted(c.executor.human.attached),
                   human_paused=self.human_paused, pause_reason=getattr(self, "pause_reason", None),
                   robot_busy=bool(self.robot and self.robot.executor.busy), robot_frozen=self.robot_frozen,
                   robot_holding=sorted(self.observer.robot_held) if self.observer else [],
                   heat_sessions=c.runtime.sessions.state,
                   falls={k: c.runtime.item_fallen(k) for k in c.runtime.items})
        if self.two_bodies:
            row["actors"] = {a["id"]: dict(activity=a["executor"].activity(), holding=sorted(a["executor"].human.attached))
                             for a in c.actors}
        serial = json.dumps(row, sort_keys=True, default=self.recorder._json)
        if force or now >= self.raw_next or serial != self.raw_previous:
            self.raw.write(json.dumps(dict(t=now, **row), default=self.recorder._json) + "\n")
            self.raw.flush()
            self.raw_previous, self.raw_next = serial, now + 1.

    def robot_call_cap_boundary(self, now):
        """Honor the existing stop policy after the last normal response/action."""
        robot = self.robot
        run = getattr(robot, "run", None)
        if (self.spec.get("at_robot_call_cap") != "stop" or run is None
                or not (run.calls >= robot.max_calls or getattr(run, "stopped", None) == "call_cap")):
            return False
        robot.request_enabled = False
        self.stop = "robot_call_cap"
        if not getattr(self, "robot_call_cap_stop", None):
            self.robot_call_cap_stop = dict(sim_s=float(now), actual_calls=run.calls,
                configured_calls=robot.max_calls, termination_scope="whole_episode",
                final_response_handling="normal robot.update completed before boundary",
                physics_after_boundary=False, human_completion_after_boundary=False)
            self.recorder.event("robot_call_cap_stop", now, actor_id="robot", **self.robot_call_cap_stop)
        return True

    def drain_robot_call_cap(self):
        """Join bookkeeping only; never collect another action or advance physics."""
        robot = self.robot
        if robot is None:
            return
        robot.request_enabled = False
        pending = getattr(getattr(robot, "run", None), "pending", None)
        if pending is None:
            return
        pending["thread"].join()
        self.robot_call_cap_drain = dict(decision=pending.get("k"), result=pending.get("result"),
            response_applied=False, worker_completed=True, sim_s=float(self.c.data.time))
        result = pending.get("result") or (None, {})
        if result[1] and result[1].get("api_failure"):
            self.api_failure = result[1]["api_failure"]

    def pair_control(self, now):
        """H+H: each idle Human takes the task-authored choice over both actors' common feasible offers."""
        from scripts.run.smores.pair import command

        c = self.c
        for actor in c.actors:
            executor = actor["executor"]
            if executor.running() or now < actor["next_decision"]:
                continue
            actor["next_decision"] = now + float(c.runtime.package["runtime"]["decision_interval_s"])
            offer = command(c, actor)
            self.record_human_candidates(actor, offer)
            if offer:
                peers = [(a["model"], a["executor"], a["hold"]) for a in c.actors]
                reason = actor["agent"].start(offer, actor["agent"].candidates(peers=peers))
                self.command_results.append(dict(t=now, actor_id=actor["id"], command=offer, reason=reason,
                                                 executed=reason is None, held=list(executor.human.attached)))

    def actor_state(self, actor):
        executor = actor["executor"]
        active = executor.current
        return dict(actor_id=actor["id"], side=actor["side"], held=list(executor.human.attached),
                    execution=executor.execution_observation(),
                    active_atomic=(dict(task=active["task"], item=active["info"]["item"],
                                        t_start=active["t_start"]) if active else None),
                    base_qpos=[float(self.c.data.qpos[i]) for i in executor.human.base_adr])

    def pair_step(self):
        """One H+H control tick: both authored Humans, shared world/heat; same stop rules as Solo."""
        c, now = self.c, float(self.c.data.time)
        c.runtime.update(now)
        c.rules.observe()
        results = []
        for actor in c.actors:
            active = actor["executor"].current
            item = active["info"].get("item") if active else None
            result = actor["executor"].update(actor["hold"], .01, paused=self.human_paused)
            if result:
                results.append((actor, dict(result, item=result.get("item") or item,
                                            actor_id=actor["id"], side=actor["side"])))
        for actor, result in results:
            self.atomic_results.append(result)
            print(json.dumps(dict(atomic=len(self.atomic_results), **{
                key: result.get(key) for key in ("actor_id", "task", "item", "t_end", "ok", "motion_ok",
                                                 "task_satisfied")})), flush=True)
            if not all((result.get("ok"), result.get("motion_ok"), result.get("task_satisfied") is True)):
                self.stop = "human_atomic_failed"
                return False
            if result.get("needs_recovery") and actor["executor"].current is not None:
                self.stop = "human_skill_blocked"
                return False
        native = c.runtime.goal()
        shared = c.rules.goal().satisfied is True
        progress = dict(completed=native["completed"], native_satisfied=native["satisfied"],
                        shared_satisfied=shared, **self.progress_state(native))
        if not self.goal_progress or any(self.goal_progress[-1][k] != v for k, v in progress.items()):
            self.goal_progress.append(dict(t=now, **progress))
        if self.hold.update(now, native["satisfied"] and shared):
            self.stop = "success"
            return False
        if c.runtime.fail:
            self.stop = c.runtime.fail["reason"]
            return False
        self.pair_control(now)
        if now >= getattr(self, "next_actor_record", 0.):
            self.recorder.event("human_pair_state", now, actors=[self.actor_state(a) for a in c.actors],
                                completed=native["completed"],
                                dose={key: c.runtime.item_dose(key) for key in c.runtime.items})
            self.next_actor_record = now + .1
        for event in c.runtime.events[self.event_cursor:]:
            self.events.write(json.dumps(event, default=self.recorder._json)+"\n")
        self.event_cursor = len(c.runtime.events)
        self.raw_diagnostics()
        self.next_control = now + .01
        return True

    def control(self):
        if self.args.condition == "pair":
            return self.pair_step()
        c, _s, now = self.c, self.spec, float(self.c.data.time)
        if self.robot_call_cap_boundary(now):
            return False
        c.runtime.update(now)
        if self.observer:
            self.observer.step(now, human_attached=c.executor.human.attached)
        c.rules.observe()
        if getattr(self, "geom_motion", None) is not None:
            self.geom_motion.sample(now, c.data.geom_xpos)
        shared_rules = getattr(self, "seat", None) is not None
        if shared_rules:
            self.guard_step(now)
        previous = c.executor.current
        result = c.executor.update(c.hold, .01, paused=self.human_paused)
        if shared_rules and result and c.executor.current is None and self.human_paused:
            self.human_paused, self.pause_reason = False, None
            self.protocol.update_clearance(False, now)
        live_pause = False
        if result and previous is not None and getattr(self, "retry_guard", None) is not None:
            self.note_human_result(previous, result, now)
        if shared_rules and result and previous is not None:
            self.lease_release_step(previous, result, now)
        if result and previous is not None and getattr(self, "partner_requests", None) is not None \
                and result.get("status") != "superseded":
            self.partner_requests.note_result(previous.get("task"), bool(
                result.get("ok") and result.get("motion_ok") and result.get("task_satisfied") is True), now)
        if result:
            if previous and getattr(self, "human_coordinator", None) is not None:
                info = previous["info"]
                preserved = self.history_preserved(info["item"], info.get("thermal_history_before"))
                verified = result.get("task_satisfied") is True and preserved
                self.native_execution_event(previous["task"], info, "effect_verified" if verified else "failed",
                                            dict(task_satisfied=result.get("task_satisfied") is True,
                                                 history_preserved=preserved,
                                                 support_valid=result.get("task_satisfied") is True,
                                                 native_result=deepcopy(result)))
            live = getattr(self, "live", None)
            live_pause = live is not None and live.note_atomic_result(result)
            self.atomic_results.append(result)
            print(json.dumps(dict(atomic=len(self.atomic_results), **{
                key: result.get(key) for key in ("task", "item", "t_end", "ok", "motion_ok", "task_satisfied")})), flush=True)
            if self.args.condition == "solo" and not all((result.get("ok"), result.get("motion_ok"),
                                                          result.get("task_satisfied") is True)):
                self.stop = "human_atomic_failed"
                if not live_pause:
                    return False
                live.deferred_stop = self.stop
            if (not live_pause and result.get("needs_recovery") and c.executor.current is not None
                    and not shared_rules):  # H-R: no early stop; the blocked rule and the own-stall exit handle it
                self.stop = "human_skill_blocked"
                return False
            if self.args.native_check and not self.args.native_models:
                self.stop = "bounded_skill_finished"
                if not live_pause:
                    return False
                live.deferred_stop = self.stop
            if live_pause:
                self.stop = "sim_cap"
        native = c.runtime.goal()
        shared = c.rules.goal().satisfied is True
        progress = dict(completed=native["completed"], native_satisfied=native["satisfied"],
                        shared_satisfied=shared, **self.progress_state(native))
        if not self.goal_progress or any(self.goal_progress[-1][k] != v for k, v in progress.items()):
            self.goal_progress.append(dict(t=now, **progress))
        if self.hold.update(now, native["satisfied"] and shared):
            self.stop = "success"
            return False
        if c.runtime.fail:
            if not shared_rules:
                self.stop = c.runtime.fail["reason"]
                return False
            if not self.runtime_shortfall:
                self.runtime_shortfall.append(dict(c.runtime.fail))
                self.recorder.event("supply_shortfall", now, actor_id="task",
                                    **{k: v for k, v in c.runtime.fail.items() if k not in ("kind", "t", "actor_id")})
        live = getattr(self, "live", None)
        if (not live_pause and result is not None and live is not None
                and (live.pause_request or {}).get("idle")):
            live_pause = True
        if live_pause:
            self._live_wake_pending = True
        else:
            woke = result is not None or getattr(self, "_live_wake_pending", False)
            self._live_wake_pending = False
            self.human_control(now, woke)
        if self.robot:
            self.robot_step(now)
            if self.stop == "robot_call_cap":
                return False
        if shared_rules:
            context = c.executor.activity()
            if context["category"] not in ("active_work", "wait", "unknown"):
                context.update(category="active_work", hold_activity=context["category"])
            if self.human_paused:
                context.update(category="wait", wait_reason=self.pause_reason)
            self.recorder.activity("human", now, **context)
        for event in c.runtime.events[self.event_cursor:]:
            self.events.write(json.dumps(event, default=self.recorder._json)+"\n")
        self.event_cursor = len(c.runtime.events)
        self.raw_diagnostics()
        self.next_control = now + .01
        return True

    def run(self):
        from scripts.run.smores.native import physics
        c, s = self.c, self.spec
        bound = min(s["sim_cap_s"], self.args.native_seconds) if self.args.native_check else s["sim_cap_s"]
        wall = min(s.get("wall_cap_min", 10)*60, self.args.native_wall_s) if self.args.native_check else s["wall_cap_min"]*60
        try:
            live = getattr(self, "live", None)
            while c.data.time < bound:
                if live is not None and live.due() and not live.boundary():
                    break
                if getattr(self, "operator_stop", None) and self.operator_stop():
                    self.stop = "operator_stop"
                    break
                if time.monotonic()-self.started >= wall:
                    self.stop = "wall_limit"
                    break
                if c.data.time >= self.next_control - 1e-9 and not self.control():
                    break
                physics(c, paused=self.human_paused, robot_controls=self.robot_controls)
                self.recorder.state(c.data)
        except PhysicsFailure as failure:
            self.stop, self.physics_failure = failure.stop, failure.record
            self.error = failure.record["message"]
        except Exception as error:
            self.stop, self.error = "exception", f"{type(error).__name__}: {error}"
            raise
        finally:
            stopper = getattr(self, "operator_stop", None)
            if stopper is None:
                self.finish()
            else:
                stopper.finishing = True
                if stopper():
                    self.stop = "operator_stop"
                closed = False
                try:
                    if stopper():
                        self.drain_operator_stop()
                    self.finish()
                    closed = True
                finally:
                    if stopper():
                        self.stop = "operator_stop"
                        (self.args.out / "operator-stop.json").write_text(json.dumps(dict(
                            **stopper.metadata(), finish_completed=closed, sim_s=float(c.data.time),
                            robot_drain=getattr(self, "operator_stop_robot", None),
                            api_failure=getattr(self, "api_failure", None)), indent=2, default=self.recorder._json))

    def drain_operator_stop(self):
        """Wait only for an existing worker; never collect/apply its answer."""
        robot = getattr(self, "robot", None)
        run = getattr(robot, "run", None)
        pending = getattr(run, "pending", None)
        if pending is None:
            return
        pending["thread"].join()
        self.operator_stop_robot = dict(decision=pending.get("k"), result=pending.get("result"),
                                        response_applied=False, worker_completed=True)
        result = pending.get("result") or (None, {})
        if result[1] and result[1].get("api_failure"):
            self.api_failure = result[1]["api_failure"]

def main():
    parser, args = parse_args(__doc__)
    spec = experiment_spec(args.experiment)
    os.environ.update(COOKE_TASK="smores", COOKE_TASK_DIR="configs/tasks/smores/engine")
    if args.condition == "collab":
        os.environ.update(ROBOT_TALK="on" if spec["dialogue_enabled"] else "off")
    import random
    import numpy as np
    random.seed(args.seed)
    np.random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    print(json.dumps(dict(smores_recipe_options=spec["smores_recipe_options"], smores_horizon=spec["smores_horizon"])),
          file=sys.stderr, flush=True)
    if not (args.out / "benchmark.json").exists():
        (args.out / "benchmark.json").write_text(json.dumps(dict(task="smores", resolved=spec)))
    if args.validate_only:
        (args.out / "launch-validation.json").write_text(json.dumps(dict(resolved=spec, model_calls=0), indent=2))
        return
    if args.condition in ("collab", "pair-qwen") and not args.native_check:
        from scripts.run.smores.common_horizon import require_qualified
        require_qualified(spec)
    host = Episode
    if args.condition == "pair-qwen":
        if not str(spec.get("evaluation_mode") or "").startswith("latency-free-"):
            parser.error("pair-qwen runs latency-free only (comm-on or comm-off): a person's thinking is free")
        from scripts.run.smores.pair_qwen import PairQwenEpisode as host
    with OperatorStop() as stopper:
        episode = host(args, spec, operator_stop=stopper)
        if args.layout_only:
            episode.stop = "initial_layout_only"
            episode.finish()
            return
        episode.run()
    if args.native_check and not args.native_models:
        passed = any(row.get("ok") and row.get("motion_ok") and row.get("task_satisfied") is True
                     and row.get("task") == "TakeLoadedSkewer" for row in episode.atomic_results)
        if not passed or episode.c.data.time <= .01:
            raise SystemExit(1)
    elif args.condition not in ("collab", "pair-qwen") and episode.stop != "success":
        raise SystemExit(1)
    elif getattr(episode, "physics_failure", None) is not None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
