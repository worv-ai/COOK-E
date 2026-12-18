"""Kitchen Cleanup with two model persons and no robot: the Qwen H-H condition (``pair-qwen``).

The scene is cleanup_run.py's two-person scene (cleanup_common.compile_pair_scene: the robot taken out, a second
person across the table; one MjData, one model view per person). **Each person is the H-R person**: the H-R runner's
person side as it is (cleanup_collab.Collab's decision, talk, blocked turn, skill step and task records, used through
:class:`PairPerson`), the shared QwenHuman selector (tasks/cleanup/person.SharedHumanSelector: the same request,
camera grids, schema and validation; Qwen 27B on OpenRouter with ``--human-endpoint openrouter``, a free stand-in
with ``--human-rehearsal``), CleanupSkills, and one PersonSeat each (human/person_seat.py,
tasks/cleanup/seat.py) with the OTHER person as its partner. The flags are the H-R runner's, without its robot.

The same rules toward each other as toward the robot:
- motion: each person's next motion is admitted against the other's body by his own PersonSpaceGuard (paused with the
  grasp kept and his task clock stopped; the no-deeper rule, a recovery's push-through);
- the blocked rule: paused 1 s he is asked (wait, ask the other to move with talk on, or stop the job), a job paused
  15 s in all is given up; the retract after a give-up relaxes and is forced after 5 s (RetractRelief "person");
- the own-stall exit and hold ladder (cleanup.seat): idle with something in hand and no job he can start;
- decisions: only what the other holds or is taking for his running job is occupied, and the job he runs is not
  started a second time. No fixed split of the work (no pair_roles, the H-R job order): each chooses like the H-R
  person. Two persons due in the same tick are both asked on the same frozen state (thinking is free), then their
  jobs start in seat order, each start checked again by the State Engine (person_seat.decide_together's rule; the
  model call itself sits inside CleanupAgent.decide, so it is done here with person_choose / agent.begin).
- talk (``--language on``): one channel, each seat under its own label (person_0, person_1) and reading only the
  other's lines; ``off``: no channel. A partner line wakes a person at most once per MESSAGE_WAKE_GAP_S (with the
  robot every line does): two persons who answer every line would otherwise ask each other tick after tick.
One rule is the pair's own (as Fruit and Sandwich: the earlier path goes first): when both persons are held
by each other's body at the same time, the one whose running job started earlier goes on (a tie: seat 0), as long as
his motion stays FIRST_CLEAR_M clear of the other's body (cleanup_collab.PersonSpaceGuard), and the other waits as
before. A hold that is not mutual is as with the robot. Each person samples on his own seed
(seed + SEAT_SEED_STEP * seat: seat 0 keeps the run's seed, as the H-R person).
Not offered without a robot: PassTool and TakeFromRobot (and their card paragraphs).

Timing: latency-free only (physics frozen while either person decides).

Stops: ``goal_reached`` (every goal fact for ``--success-hold-s``, both idle, nothing held), ``sim_cap``,
``wall_cap``, ``both_stopped`` (both decision caps reached, both idle), ``infra_error_person``, ``person_call_cap`` /
``person_cost_cap`` (either person's), ``signal:<NAME>``, ``stalled``, ``error:<Type>``, ``preflight_failed``.

Writes <out>/episode.json (cleanup_run's blocks, plus ``seats``: per seat its label, decisions and the seat's records
``human_blocked`` / ``human_own_stall`` / ``human_forced_retracts``, the guard's and the obstruction's summaries;
``human_blocked`` as a list per seat; ``mutual_stall``: evaluation/deadlock.py, both stalled with work remaining),
condition.json, preflight.json, decisions.jsonl, tasks.jsonl, person_inputs_<i>.jsonl, facts.jsonl,
engine_events.json, human_motion.json, messages.json (talk), final_state.npz, human_<i>/ (each person's QwenHuman
folder), the 10 Hz render states.
"""

from __future__ import annotations

import json
import math
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cleanup_collab as hr  # noqa: E402
import cleanup_common as cc  # noqa: E402
from cleanup_run import DECIDE_S, KNOCK_M, STUCK_S, _overlap, _stats  # noqa: E402

PREFIX_OTHER = "other__"
LOST_EVERY = 10
MESSAGE_WAKE_GAP_S = 1.0
SEAT_SEED_STEP = 1000


def parse_args(argv=None):
    """The H-R runner's flags (cleanup_collab.parse_args: the scene, the limits, ``--language`` and the person's
    ``--human-*`` settings), without its robot: both persons are the shared QwenHuman, latency-free."""
    argv = list(sys.argv[1:] if argv is None else argv)
    fixed = ("--robot-model", "--human-policy", "--timing", "--talker", "--robot-contacts")
    used = [flag for flag in fixed if flag in argv]
    if used:
        raise SystemExit(f"cleanup_pair_qwen.py: {', '.join(used)} do not apply (two model persons, no robot)")
    args = hr.parse_args(argv + ["--robot-model", "scripted", "--human-policy", "qwen", "--shared-human"])
    args.robot_model, args.timing, args.talker = "none", "free", "none"
    return args


class PairPerson(hr.Collab):
    """One of the two persons: the H-R runner's person side on the shared two-person world, with the other person as
    his seat's partner. Only what names the partner differs from Collab: what he sees of him, what counts as occupied,
    the guard's geometry and the wording."""

    def __init__(self, host, index: int, args):
        self.host, self.index, self.other = host, index, None
        super().__init__(args)
        from cooke.tasks.cleanup import collab as ccl
        from cooke.tasks.cleanup import seat as cs

        self.actor = cs.ENGINE_ACTORS[index]
        self.robot, self.hands = hr.IdleRobot(), ccl.RobotHands()
        self.human_dir = f"human_{index}"
        self.top_azimuth = 180.0 if index == 0 else 0.0
        self.message_wake_gap_s = MESSAGE_WAKE_GAP_S
        self.seat.message_wake_gap_s, self.seat.message_wake_t = MESSAGE_WAKE_GAP_S, -math.inf
        self.body_geoms: list[int] = []
        self.body_view = dict(left=None, right=None, moving=False, hands={})
        self.hand_last: dict = {}
        self.active_s = self.idle_s = self.waiting_s = 0.0

    def make_seat(self):
        from cooke.runtime import talk_channel
        from cooke.tasks.cleanup import seat as cs
        from cooke.tasks.cleanup.person import IDLE_ASK_S

        partner = cs.BodyPartner(talk_channel.seat_label(1 - self.index, 2), view=lambda: self.other.body_view,
                                 geoms=lambda: self.other.body_geoms, stopped=lambda: self.other.finished())  # fmt: skip
        return cs.person_seat(self, self.index, partner, idle_s=DECIDE_S, blocked_s=IDLE_ASK_S)

    def wording(self) -> dict:
        from cooke.human import human_policy as hp

        return dict(partner_noun=hp.OTHER_PERSON, actor_label=self.seat.label, partner_label=self.seat.partner.label)

    def _model_call(self, on: bool) -> None:
        self.host.model_call(on)

    def seat_seed(self):
        """Each person samples on his own seed: the run's seed + SEAT_SEED_STEP * his seat (seat 0: the seed)."""
        seed = getattr(self.args, "seed", None)
        return None if seed is None else int(seed) + SEAT_SEED_STEP * self.index

    def goes_first(self) -> bool:
        """Whether he goes on although the other person's body holds him: only when the other is held by HIS body at
        the same time (a mutual hold; the other's guard verdict of this tick or the last), and his running job
        started earlier (a tie: seat 0). Otherwise he waits as with the robot."""
        other = self.other
        mine, theirs = self.skills.current, other.skills.current
        if mine is None or theirs is None or not getattr(other.space, "held_by_partner", False):
            return False
        return (mine["t_start"], self.index) < (theirs["t_start"], other.index)

    def finished(self) -> bool:
        """He has stopped for good: his decision cap is reached and his last job is over."""
        return self.decisions_counted >= self.args.human_decisions and getattr(self.skills, "current", None) is None

    def partner_use(self) -> tuple[set, set]:
        """What the other person holds or is taking for his running job (only that is occupied: the blocked rule),
        and that job (never started a second time while it runs)."""
        from cooke.tasks.cleanup import rules as cr

        other = self.other.skills
        items, in_flight, cur = set(other.human.attached), set(), other.current
        if cur is not None and not cur["task"].startswith("Recover_"):
            items |= cr.manipulated_items(cur.get("info") or {})
            in_flight.add(cur["task"])
        return {f"item/{n}" for n in sorted(items)}, in_flight

    def partner_holds(self) -> set:
        return set(self.other.skills.human.attached)

    def build_space_guard(self, rig: int = -1):
        """His motion admitted against the other person's body (Collab.build_space_guard with the robot's rig): the
        same guard, margin, yield and relief."""
        from cooke.tasks.cleanup import collab as ccl

        if not ccl.SPACE_GUARD:
            return ccl.PersonSpaceGuard(None, None)
        from cooke.human.shared_plate_guard import SharedSpaceGuard, SharedSpaceYield

        guard = SharedSpaceGuard(self.host.model, self.data, [self.skills.human], other_geoms=self.other.body_geoms,
                                 bind_interactions=False)  # fmt: skip
        space = ccl.PersonSpaceGuard(guard, SharedSpaceYield(guard), give_up_s=math.inf)
        space.retract_relief = self.seat.retract
        space.priority = self.goes_first
        return space

    def body_step(self, t: float) -> None:
        """What the other person sees of him this tick, in the keys of the robot's ``robot_view``."""
        import numpy as np

        h = self.skills.human
        hands, held = {}, {}
        for side, s in (("left", "l"), ("right", "r")):
            pos = np.asarray(h.frame.world_point(h.body.pinch(s)), float)
            last = self.hand_last.get(s, pos)
            hands[side] = dict(position_xyz=np.round(pos, 3).tolist(),
                               velocity_xyz=np.round((pos - last) / cc.TICK, 3).tolist())  # fmt: skip
            self.hand_last[s] = pos.copy()
            item = h.body.held[s]
            held[side] = hr.pretty(self.spec, item) if item else None
        moving = self.skills.current is not None and not self.person_paused
        self.body_view = dict(left=held["left"], right=held["right"], moving=bool(moving), hands=hands)

    def doing(self) -> dict:
        cur = self.skills.current
        return dict(task=cur["task"] if cur else None, paused=self.pause_reason if self.person_paused else None)


def run(args) -> int:
    return hr.run_episode(PairQwen(args))


class PairQwen:
    """One Qwen H-H episode: the two-person world, the loop and the metrics (module docstring)."""

    def __init__(self, args):
        from cooke.evaluation.deadlock import MutualStall

        self.args, self.out, self.wall0 = args, args.out, time.time()
        self.lang = args.language == "on"
        self.stop = self.error = None
        self.physics_failure = self.physics_guard = None
        self.success, self.completion, self.success_since = False, None, None
        self.spec = self.model = self.data = self.engine = self.effects = self.protocol = self.memory = None
        self.persons = [PairPerson(self, i, args) for i in (0, 1)]
        self.persons[0].other, self.persons[1].other = self.persons[1], self.persons[0]
        self.mutual = MutualStall(actors=tuple(p.seat.label for p in self.persons))
        self.condition, self.preflight_report, self.contact_info = {}, None, None
        self.t0, self.start_progress, self.place_start, self.progress_timeline = None, None, {}, []
        self.both_active_s, self.incidents, self.was_stuck = 0.0, [], False
        self.lost, self.tracked, self.ticks = None, [], 0
        self.in_call, self.progress_wall, self.finished_once = 0, time.time(), False
        self.finish_lock = threading.Lock()
        self.dlog = self.tlog = self.flog = self.recorder = self.signals = None
        self.next_partial = hr.PARTIAL_EVERY_S

    def model_call(self, on: bool) -> None:
        self.in_call += 1 if on else -1
        if not on:
            self.progress_wall = time.time()

    def synced(self, p: PairPerson, fn, *fargs, **kw):
        """cleanup_run.synced: an executor call on the person's own model view with the physics model's collision
        masks copied in first; only what the call itself changed goes back."""
        m, model = p.model, self.model
        if m is model:
            return fn(*fargs, **kw)
        m.geom_contype[:] = model.geom_contype
        m.geom_conaffinity[:] = model.geom_conaffinity
        ct, ca = m.geom_contype.copy(), m.geom_conaffinity.copy()
        try:
            return fn(*fargs, **kw)
        finally:
            changed = (m.geom_contype != ct) | (m.geom_conaffinity != ca)
            model.geom_contype[changed] = m.geom_contype[changed]
            model.geom_conaffinity[changed] = m.geom_conaffinity[changed]

    def setup(self):
        import mujoco
        import numpy as np

        from cooke.runtime import talk_channel
        from cooke.kitchen.effects.cleanup import CleanupEffects
        from cooke.tasks.cleanup import collab as ccl
        from cooke.tasks.cleanup import rules as cr
        from cooke.tasks.cleanup.agent import (
            PARTNER_DEST_AHEAD_M,
            CleanupAgent,
            FactMemory,
            reach_check,
        )
        from cooke.tasks.cleanup.skills import CleanupSkills
        from cooke.tasks.cleanup.state import CleanupState

        a, out = self.args, self.out
        spec = cr.load_spec(a.task_dir, preference=a.preference)
        pair_dir = cc.compile_pair_scene(a.layout)
        model, model_b, data, objects = cc.load_pair_scene(pair_dir, a.layout)
        views = [model, model_b]
        self.spec = spec = cr.fit_layout(spec, objects)
        self.model, self.data, self.pair_dir = model, data, pair_dir
        self.engine = engine = CleanupState(model, data, spec, objects)
        self.effects = effects = CleanupEffects(model, data, spec, engine.crumb_names, objects)
        engine.set_effects(effects)
        cc.jitter_crumbs(model, data, engine, a.seed)
        cc.settle(model, data, 1.0, observers=[lambda dt: (effects.update(dt), engine.observe())])
        engine.capture_start()
        self.t0 = float(data.time)
        self.physics_guard = cc.PhysicsGuard(model, data, time_origin_s=self.t0, out=a.out)
        person = self.persons[0].person_settings()
        qwen_why = "skipped"
        if person is None and not a.human_rehearsal:
            from cooke.human.human_policy import server_healthy

            qwen_why = server_healthy(a.qwen_url.rstrip("/") + "/generate", timeout_s=120.0)
        gate = (None if person is None or a.human_rehearsal
                else dict(key=ccl.key_file_check(), max_calls=person["max_calls"], max_cost_usd=person["max_cost_usd"]))  # fmt: skip
        self.preflight_report = ccl.preflight(paid=False, cap_usd=0.0, cache_guard=True, key=None, qwen=qwen_why,
                                              leak=None, person=gate)  # fmt: skip
        cc.dump(out / "preflight.json", self.preflight_report)
        if not self.preflight_report["ok"]:
            print("PREFLIGHT FAILED", json.dumps(self.preflight_report["checks"]), flush=True)
            raise ccl.StopRun("preflight_failed")
        if self.lang:
            self.protocol = ccl.TalkProtocol(talk_channel.channel())
        self.memory = FactMemory()
        for p, m, root in zip(self.persons, views, ("base", PREFIX_OTHER + "base")):
            p.model, p.data, p.spec, p.engine, p.effects = m, data, spec, engine, effects
            p.objects, p.t0 = objects, self.t0
            p.skills = skills = CleanupSkills(m, data, engine, objects, effects=effects, slowdown=a.human_slowdown)
            skills.recovery_spots = {}
            skills.scene.actor_label = p.actor
            skills.scene.two_people = True
            h = skills.human
            h.leg_names = [n for n in h.leg_names if not n.startswith(PREFIX_OTHER)]
            h.leg_adr = np.array([m.joint(n).qposadr[0] for n in h.leg_names], int)
            h.hold_legs = data.qpos[h.leg_adr].copy()
            if a.only:
                keep = set(a.only.split(","))
                skills.tasks = {t: d for t, d in skills.tasks.items() if t in keep}
            p.seat.executor = skills
            mask = ccl.subtree_mask(model, model.body(root).id)
            p.body_geoms = [g for g in range(model.ngeom) if mask[g] and int(model.geom_group[g]) in (0, 3)]
        gravcomp = np.maximum(model.body_gravcomp, model_b.body_gravcomp)
        for m in views:
            m.body_gravcomp[:] = gravcomp
        engine.set_carrier(
            lambda: {n: (p.actor, side[0]) for p in self.persons for n, side in p.skills.human.attached.items()}
        )
        for p in self.persons:
            m, skills = p.model, p.skills
            skills.human.update(p.hold)
            base = data.xpos[m.body("base").id].copy()
            rot = data.xmat[m.body("base").id].reshape(3, 3)
            skills.rest_pinch = {s: base + rot @ np.array([0.30, y, 0]) for s, y in (("l", 0.16), ("r", -0.16))}
            for point in skills.rest_pinch.values():
                point[2] = skills.scene.top(skills.scene.plate) + 0.15
        self.contact_info = cc.install_contact_policy(model, [p.skills for p in self.persons],
                                                      exclude=effects.excluded_contacts(),
                                                      tools=cc.passing_items(spec))  # fmt: skip
        engine.observe()
        self.start_progress = engine.progress()
        self.place_start = {x: engine._box(x)[2].copy() for x in cr.bodied_places(spec) if engine.records[x]["free"]}
        self.progress_timeline = [dict(t=0.0, done=self.start_progress["done"],
                                       work_done=self.start_progress["work_done"])]  # fmt: skip
        self.dlog = (out / "decisions.jsonl").open("w", buffering=1)
        self.tlog = (out / "tasks.jsonl").open("w", buffering=1)
        self.flog = cc.FactLog(out / "facts.jsonl")
        self.flog.update(0.0, engine.facts())
        from cooke.tasks.cleanup import lost as cleanup_lost
        from cooke.tasks.cleanup.state import WORKTOP_Z

        crumbs = spec["crumbs"]["prefix"]
        self.tracked = [n for n, r in engine.records.items() if r["free"] and not n.startswith(crumbs)]
        self.lost = cleanup_lost.LostObjects(WORKTOP_Z)
        self.memory.update(0.0, engine.facts())
        for p in self.persons:
            p.said = ccl.said_jobs(spec, p.skills.tasks)
            p.selector = p.shared_human(person, p.skills)
            (out / f"person_system_{p.index}.txt").write_text(p.selector.system)
            p.seat_person()
            reach = reach_check(engine, spec, p.model, data, dest_ahead=PARTNER_DEST_AHEAD_M if p.index else None,
                                stance=cc.stance_of(p.skills), either=True)  # fmt: skip
            p.agent = CleanupAgent(p.actor, p.skills, engine, spec, selector=p.selector, reach=reach)
            if spec.get("pair_yield"):
                from cooke.tasks.cleanup.agent import pair_yield_check

                p.agent.pair_yield = pair_yield_check(engine, spec, p.other.skills, lambda: float(data.time),
                                                      other_label="other person")  # fmt: skip
                p.skills.pair_yield_note = p.agent.pair_yield.note
            p.agent.memory = p.memory = self.memory
            p.protocol, p.obstruction = self.protocol, ccl.Obstruction()
            p.space = self.synced(p, p.build_space_guard)
            p.clock = float(data.time)
            p.place_start, p.progress_timeline = self.place_start, self.progress_timeline
            p.dlog, p.tlog = self.dlog, self.tlog
            p.plog = (out / f"person_inputs_{p.index}.jsonl").open("w", buffering=1)
            p.body_step(0.0)
        self.condition = self.condition_block()
        cc.dump(out / "condition.json", self.condition)
        if getattr(a, "state_hz", 0) > 0:
            from cooke.runtime.episode_runtime import Recorder

            avatar = pair_dir / "pair_avatar.mjb"
            render = mujoco.MjModel.from_binary_path(str(avatar)) if avatar.exists() else None
            if render is not None and (render.nq, render.nmocap) != (model.nq, model.nmocap):
                print(f"render model nq {render.nq} != physics nq {model.nq}: the physics model only", flush=True)
                render = None
            self.recorder = Recorder(out, model, state_hz=a.state_hz)
            self.recorder.save_model(render)
            self.recorder.state(data, force=True)

    def condition_block(self) -> dict:
        from cooke.evaluation import own_stall
        from cooke.evaluation.blocked_rule import DECIDE_AFTER_S, GIVE_UP_AFTER_S
        from cooke.evaluation.retract_rule import FORCE_RETRACT_S
        from cooke.tasks.cleanup import collab as ccl

        a, first = self.args, self.persons[0]

        def rel(path):
            path = Path(path).resolve()
            return str(path.relative_to(cc.REPO)) if path.is_relative_to(cc.REPO) else str(path)

        stance = self.pair_dir / "stance.json"
        return dict(
            condition="pair-qwen", people=2, robot=None, policy="qwen", model=first.person_label(),
            person_model=first.person_block(), human_rehearsal=bool(a.human_rehearsal), seed=a.seed,
            seats=[dict(seat=p.index, label=p.seat.label, actor=p.actor, partner=p.seat.partner.label)
                   for p in self.persons],
            layout=rel(a.layout), task_dir=rel(a.task_dir), preference=self.spec.get("preference"),
            partner=dict(stance=json.loads(stance.read_text()) if stance.exists() else None),
            pair_roles=None,
            language="on: the two persons talk (one channel, a label per seat)" if self.lang else "off: no messages",
            timing="free: physics frozen while either person decides", tick_s=cc.TICK,
            dt=float(self.model.opt.timestep), physics=cc.shared_physics.record(self.model),
            decide_every_s=DECIDE_S, success_hold_s=a.success_hold_s, sim_cap_s=a.sim_cap,
            human_decisions=a.human_decisions, human_slowdown=a.human_slowdown, collision_policy=self.contact_info,
            rules=dict(space_guard=bool(ccl.SPACE_GUARD), decide_after_s=DECIDE_AFTER_S,
                       give_up_after_s=GIVE_UP_AFTER_S, force_retract_s=FORCE_RETRACT_S, own_stall_s=own_stall.STALL_S,
                       occupied="what the other person holds or is taking for their running job",
                       decisions="both asked on the same state, started in seat order",
                       mutual_hold="the person whose running job started earlier goes first (a tie: seat 0) while their "
                                   f"motion stays {ccl.FIRST_CLEAR_M:g} m clear of the other's body",
                       message_wake_gap_s=MESSAGE_WAKE_GAP_S, seat_seed=f"seed + {SEAT_SEED_STEP} * seat"),
            only=a.only or None, start_progress=self.start_progress,
        )  # fmt: skip

    def loop(self) -> str:
        import numpy as np

        from cooke.evaluation import deadlock
        from cooke.tasks.cleanup import collab as ccl
        from cooke.tasks.cleanup import lost as cleanup_lost
        from cooke.tasks.cleanup import rules as cr
        from cooke.utils.mujoco_utils import calc_mujoco_ctrl_from_qpos

        model, data, engine, persons = self.model, self.data, self.engine, self.persons
        sub = max(1, round(cc.TICK / model.opt.timestep))
        hold_s = getattr(self.args, "success_hold_s", hr.SUCCESS_HOLD_S)
        while True:
            t = float(data.time) - self.t0
            self.progress_wall = time.time()
            stop = self.stop_check(t)
            if stop is not None:
                return stop
            asked = [(p, self.synced(p, p.person_choose, t, False)) for p in persons]
            for p, record in asked:
                if record is None:
                    continue
                if record["chosen"] is not None:
                    occupied, in_flight = p.partner_use()
                    self.synced(p, p.agent.begin, record, occupied, in_flight)
                p.person_apply(t, record)
            if self.protocol is not None:
                self.protocol.deliver(float(data.time))
            for p in persons:
                p.talk_step(t)
            for p in persons:
                p.blocked_decide(t)
            running = [p.skills.current is not None for p in persons]
            rows = [self.synced(p, p.person_step, t) for p in persons]
            for p in persons:
                cur = p.other.skills.current
                if p.before is not None and cur is not None:
                    info = cur["info"]
                    p.others |= cr.manipulated_items(info) | set(info.get("contents", ()))
            ctrls = []
            for p in persons:
                m, q, ids = p.model, data.qpos.copy(), []
                for name, value in p.hold.items():
                    if not name.startswith(PREFIX_OTHER):
                        j = m.joint(name).id
                        q[m.jnt_qposadr[j]] = value
                        ids.append(j)
                active = np.isin(m.actuator_trnid[:, 0], ids)
                ctrls.append((active, calc_mujoco_ctrl_from_qpos(m, q)[active]))
            if self.recorder is not None:
                for p in persons:
                    self.recorder.activity(str(p.index), data.time, **ccl.person_activity(
                        p.skills, p.pause_reason if p.person_paused else None))
            for _ in range(sub):
                for p in persons:
                    self.synced(p, p.skills.before_physics, p.hold, p.clock, paused=p.person_paused)
                for active, values in ctrls:
                    data.ctrl[active] = values
                self.physics_guard.step()
                for p in persons:
                    if not p.person_paused:
                        p.clock += float(model.opt.timestep)
                    self.synced(p, p.skills.after_physics)
            if self.recorder is not None:
                self.recorder.state(data)
            self.effects.update(cc.TICK)
            engine.observe()
            snap = engine.snapshot()
            goal_now = engine.goal(snapshot=snap).satisfied is True
            t = float(data.time) - self.t0
            self.flog.update(t, snap.facts)
            self.memory.update(t, snap.facts)
            for p in persons:
                p.body_step(t)
                p.obstruction_step(t)
            stalled = [deadlock.actor_stalled(moving=p.skills.current is not None and not p.person_paused,
                                              running=p.skills.current is not None, paused=p.person_paused,
                                              finished=p.finished()) for p in persons]  # fmt: skip
            self.mutual.update(t, stalled, not goal_now, why={p.seat.label: p.doing() for p in persons})
            for p in persons:
                p.dead_end.update(t, cleanup_lost.dead_now(p.skills, p.open_jobs, not goal_now))
            self.ticks += 1
            if self.ticks % LOST_EVERY == 0:
                centres = {n: engine._box(n)[2] for n in self.tracked}
                holders = {n: p.actor for p in persons for n in p.skills.human.attached}
                for lost in self.lost.update(t, centres, holders, lambda: {p.actor: p.doing() for p in persons}):
                    print(json.dumps(cc.jsonable(dict(event="object_lost", **lost))), flush=True)
            stuck = not goal_now and all(p.skills.current is None and p.idle_since is not None
                                         and t - p.idle_since >= STUCK_S for p in persons)  # fmt: skip
            if stuck and not self.was_stuck:
                self.incidents.append(dict(t=round(t, 2), kind="no_executable_task"))
            self.was_stuck = stuck
            if all(running):
                self.both_active_s += cc.TICK
            for p, was_running, row in zip(persons, running, rows):
                if was_running:
                    p.active_s += cc.TICK
                elif not goal_now:
                    p.idle_s += cc.TICK
                    if p.idle_since is not None:
                        p.waiting_s += cc.TICK
                if row is not None and row["task"].startswith("Recover_"):
                    p.recoveries.append(dict(t_end=round(t, 2), task=row["task"], actor=p.actor,
                                             motion_ok=row.get("motion_ok"), error=row.get("motion_error")))  # fmt: skip
                    self.tlog.write(json.dumps(cc.jsonable(dict(recovery=True, **p.recoveries[-1]))) + "\n")
                    if row.get("needs_recovery"):
                        self.synced(p, p.recovery_failed, row)
                elif row is not None:
                    self.synced(p, p.finish_task, row, t)
            if t >= self.next_partial:
                self.next_partial += hr.PARTIAL_EVERY_S
                self.write_partial()
            held = any(p.skills.human.attached for p in persons)
            if goal_now and all(p.skills.current is None for p in persons) and not held:
                self.success_since = t if self.success_since is None else self.success_since
                if t - self.success_since >= hold_s - 1e-9:
                    self.success, self.completion = True, round(self.success_since, 2)
                    return "goal_reached"
            else:
                self.success_since = None
            for p in persons:
                p.success_since = self.success_since

    def stop_check(self, t: float) -> str | None:
        a = self.args
        if self.signals is not None and self.signals.received:
            return f"signal:{self.signals.received[0]}"
        if t >= a.sim_cap:
            return "sim_cap"
        if time.time() - self.wall0 >= a.wall_cap:
            return "wall_cap"
        if a.inject_error_at is not None and t >= a.inject_error_at:
            raise RuntimeError(f"injected error at t = {t:.2f} s (--inject-error-at)")
        for p in self.persons:
            sel = p.selector
            failing = sel.calls >= 5 and sel.errors / sel.calls > hr.PERSON_ERROR_RATE
            if sel.error_streak >= hr.PERSON_ERROR_STREAK or failing:
                return "infra_error_person"
        if all(p.finished() for p in self.persons):
            return "both_stopped"
        return None

    def finish(self, stalled: bool = False) -> None:
        with self.finish_lock:
            if self.finished_once:
                return
            self.finished_once = True
        from cooke.runtime import talk_channel
        from cooke.tasks.cleanup import collab as ccl

        self.stop = self.stop or "error:unknown"
        for handle in (self.dlog, self.tlog, self.flog, *(p.plog for p in self.persons)):
            try:
                if handle is not None:
                    handle.close()
            except Exception:  # noqa: BLE001
                pass
        if self.recorder is not None:
            try:
                self.recorder.close(float(self.data.time))
            except Exception as exc:  # noqa: BLE001
                print(f"state recording not closed: {type(exc).__name__}: {exc}", flush=True)
        episode = self.metrics(final=True)
        if self.physics_failure is not None:
            episode["physics_failure"] = self.physics_failure
        ccl.write_json_atomic(self.out / "episode.json", episode)

        def final_state():
            import numpy as np

            if self.data is not None:
                np.savez_compressed(self.out / "final_state.npz", qpos=self.data.qpos, qvel=self.data.qvel,
                                    time=self.data.time, t0=self.t0 if self.t0 is not None else float("nan"))  # fmt: skip
            if self.engine is not None:
                cc.dump(self.out / "engine_events.json", self.engine.events)
            motion = {p.actor: p.skills.human.history for p in self.persons if p.skills is not None}
            if motion:
                cc.dump(self.out / "human_motion.json", motion)
            if self.lang:
                cc.dump(self.out / "messages.json", talk_channel.channel().log(self.t0 or 0.0))

        _, errors = ccl.guarded([("final_state", final_state)])
        if errors:
            print("finish errors:", errors, flush=True)
        m2 = episode.get("M2_progress") or {}
        print("FINAL", self.stop, json.dumps(cc.jsonable(dict(success=self.success, done=m2.get("done"),
                                                               total=m2.get("total"),
                                                               sim_s=(episode.get("M3_time") or {}).get("sim_s")))),
              flush=True)  # fmt: skip

    watchdog = hr.Collab.watchdog
    write_partial = hr.Collab.write_partial

    def metrics(self, final: bool = True) -> dict:
        from cooke.tasks.cleanup import collab as ccl

        blocks, errors = ccl.guarded([
            ("M1_success", lambda: self.success), ("M2_progress", self.m2), ("M3_time", self.m3),
            ("M4_workload", self.m4), ("S1_safety", self.s1),
            ("S2_quality", lambda: self.engine.cleaning_quality()), ("S3_planning", self.s3),
            ("S4_communication", self.s4), ("effects", lambda: self.effects.state()),
            ("final_where", lambda: {n: self.engine.state["where"].get(n) for n in self.spec["objects"]}),
            ("limitations", lambda: ["two model persons, no robot (the Qwen H-H condition)",
                                     "kinematic human grasps (weld within 4.5 cm)",
                                     "sweeping and wiping are motion-driven proxies (cleanup_effects)",
                                     "physics frozen while either person decides"]),
            ("person_usage", lambda: {p.seat.label: p.person_usage() for p in self.persons}),
            ("seats", self.seat_records), ("mutual_stall", lambda: self.mutual.record(self.end_t())),
            ("lost_objects", lambda: self.lost.record(self.end_t()) if self.lost is not None else None),
            ("human_activity", lambda: self.recorder.activity_summary() if self.recorder is not None else None),
            ("condition", lambda: self.condition), ("preflight", lambda: self.preflight_report),
        ])  # fmt: skip
        seats = blocks.get("seats") or []
        for key in ("human_blocked", "human_own_stall", "human_forced_retracts", "dead_end"):
            blocks[key] = [row.get(key) for row in seats]
        return dict(stop=self.stop if final else f"running ({self.stop or 'no stop yet'})", error=self.error,
                    partial=not final, incidents=self.incidents, **blocks, message_wake_gap_s=MESSAGE_WAKE_GAP_S,
                    metric_errors=errors)  # fmt: skip

    def end_t(self) -> float | None:
        return float(self.data.time) - self.t0 if self.data is not None and self.t0 is not None else None

    def seat_records(self) -> list[dict]:
        end = self.end_t()
        return [dict(seat=p.index, label=p.seat.label, actor=p.actor, partner=p.seat.partner.label,
                     seed=p.seat_seed(), decisions=p.decisions, decisions_counted=p.decisions_counted,
                     model_calls=p.seat.asked, went_first_s=getattr(p.space, "first_s", None),
                     **p.seat.record(end), space_guard=p.space.summary() if p.space is not None else None,
                     obstruction=p.obstruction.summary() if p.obstruction is not None else None,
                     dead_end=p.dead_end.record(end))
                for p in self.persons]  # fmt: skip

    def all_tasks(self) -> list[dict]:
        return sorted((x for p in self.persons for x in p.tasks), key=lambda x: x.get("t_start", 0.0))

    def m2(self) -> dict:
        prog = self.engine.progress()
        return dict(fraction=prog["fraction"], done=prog["done"], total=prog["total"],
                    work_fraction=prog["work_fraction"], work_done=prog["work_done"], work_total=prog["work_total"],
                    groups=prog["groups"], missing=prog["missing"], timeline=self.progress_timeline)  # fmt: skip

    def decision_rows(self) -> list[dict]:
        path = self.out / "decisions.jsonl"
        return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []

    def m3(self) -> dict:
        return dict(completion_sim_s=self.completion, sim_s=round(self.end_t() or 0.0, 2),
                    wall_s=round(time.time() - self.wall0, 1),
                    decision_wall_s=_stats([x.get("decide_wall_s") for x in self.decision_rows()]),
                    model=[p.selector.summary() for p in self.persons if p.selector is not None])  # fmt: skip

    def m4(self) -> dict:
        tasks = self.all_tasks()
        ok = [x for x in tasks if x.get("task_satisfied") is True]
        out = {
            p.actor: dict(active_s=round(p.active_s, 2), idle_s=round(p.idle_s, 2), waiting_s=round(p.waiting_s, 2),
                          atomic_started=len(p.tasks),
                          atomic_succeeded=sum(x.get("task_satisfied") is True for x in p.tasks),
                          atomic_failed=sum(x.get("task_satisfied") is not True and "t_end" in x for x in p.tasks),
                          start_refusals=p.refusals, recoveries=len(p.recoveries),
                          arm_motions=len(p.skills.human.decisions))
            for p in self.persons
        }  # fmt: skip
        spans = {p.actor: [(x["t_start"], x["t_end"]) for x in p.tasks if "t_end" in x] for p in self.persons}
        first, second = (p.actor for p in self.persons)
        out["both_active_s"] = round(_overlap(spans[first], spans[second]), 2)
        out["both_running_s"] = round(self.both_active_s, 2)
        out["share_of_succeeded"] = {p.actor: round(out[p.actor]["atomic_succeeded"] / max(1, len(ok)), 3)
                                     for p in self.persons}  # fmt: skip
        return out

    def s1(self) -> dict:
        import numpy as np

        from cooke.tasks.cleanup.state import WORKTOP_Z

        engine, prefix = self.engine, self.spec["crumbs"]["prefix"]
        floor = [n for n in engine.records if engine.records[n]["free"] and not n.startswith(prefix)
                 and engine._box(n)[1][2] < WORKTOP_Z - 0.10]  # fmt: skip
        return dict(knocked=[dict(task=x["task"], actor=x.get("actor"), **k) for x in self.all_tasks()
                             for k in x.get("knocked", ())],
                    places_moved={x: round(float(np.linalg.norm(engine._box(x)[2][:2] - c[:2])), 3)
                                  for x, c in self.place_start.items()
                                  if np.linalg.norm(engine._box(x)[2][:2] - c[:2]) > KNOCK_M},
                    objects_on_floor=floor, crumbs_on_floor=engine.cleaning_quality()["crumbs_on_floor"])  # fmt: skip

    def s3(self) -> dict:
        tasks, decisions, t0 = self.all_tasks(), self.decision_rows(), self.t0
        failed = [x for x in tasks if x.get("task_satisfied") is not True and "t_end" in x]
        order = [dict(t=round(e["t"] - t0, 2), event=e["event"], object=e["object"], place=e.get("place"))
                 for e in self.engine.events if e["event"] in ("at", "clean") and e["t"] > t0]  # fmt: skip
        return dict(decisions=len(decisions), tasks=[x["task"] for x in tasks],
                    by_actor={p.actor: [x["task"] for x in p.tasks] for p in self.persons},
                    concurrent_refusals=sum(1 for x in decisions if x.get("start_error")),
                    failed=[dict(task=x["task"], actor=x.get("actor"), error=x.get("motion_error"),
                                 result=x.get("result")) for x in failed],
                    order_of_completion=order)  # fmt: skip

    def s4(self) -> dict:
        if self.protocol is None:
            return dict(messages=0, note="two model persons, language off: each chooses from what they see")
        sent, t0 = self.protocol.sent, self.t0 or 0.0
        labels = [p.seat.label for p in self.persons]
        return dict(messages=len(sent), by_speaker={who: sum(m["speaker"] == who for m in sent) for who in labels},
                    words={who: sum(m["words"] for m in sent if m["speaker"] == who) for who in labels},
                    transport_violations=self.protocol.violations,
                    log=[dict(m, said_t=round(m["said_t"] - t0, 2), delivered_t=round(m["delivered_t"] - t0, 2))
                         for m in sent])  # fmt: skip


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sys.exit(run(args))


if __name__ == "__main__":
    main()
