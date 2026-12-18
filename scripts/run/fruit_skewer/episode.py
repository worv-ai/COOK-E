"""Fruit-skewer episodes in the hybrid_run layout: replay_grid's dialogue video and the metric
figures read the same files as the sandwich runs.

Conditions (one world: fruit_skewer.collab.CollabWorld, our fruit person defaults: walk + fixes +
natural pose):

- ``--condition solo``: the engine person alone (RulePerson: he knows her order), robot off. The solo reference.
- ``--condition robot``: the person is Qwen3.5-9B (fruit_skewer.qwen_person.QwenFruitPolicy, the local server ``--qwen-url``)
  and the robot a model (``--robot-model``, an OpenRouter route, through model_robot.ModelRobotControl). ``--task-information
  private-recipe``: only the person gets her order; the robot gets the generic goal (fruit_skewer.profile.GOAL_I1).
  ``--task-information public-recipe`` (opt-in): the robot gets exactly the order the person has
  (fruit_skewer.profile.public_order_goal), updated whenever her order changes, and the person's prompt says that the
  robot knows it. ``usual`` (U0) gives the robot the household's usual, not her order.

Writes ``<out>/``: episode.json, engine.jsonl (fruit engine rows, t relative to the start), timeline.jsonl (the person's
decisions), messages.json, activity.json + states/ (episode_runtime.Recorder: 10 Hz render states, the person's active
work), human/ (Qwen inputs and answers), robot/ (the model robot's trace, prompts, frames).

    PYTHONPATH=.:scripts/run FRUIT_SCENARIO=configs/tasks/fruit-skewer/scene.yaml MUJOCO_GL=osmesa \\
        python scripts/run/fruit_skewer/episode.py --condition robot --seed 7 --out OUT
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("ROBOT_TALK", "on")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.run.fruit_skewer.collab import ROBOT_GOAL_SUFFIX, CollabWorld, model_robot  # noqa: E402
from scripts.run.fruit_skewer.person_world import PersonWorld  # noqa: E402
from cooke.runtime.physics_guard import PhysicsFailure  # noqa: E402
from cooke.runtime import wall_clock  # noqa: E402
from cooke.evaluation.blocked_rule import DECIDE_AFTER_S  # noqa: E402
from cooke.runtime.run_spec import human_setting  # noqa: E402
from cooke.tasks.fruit_skewer.scripted_person import PAUSE_S, RULE_PAUSE_S, FruitSkewerPerson  # noqa: E402

ROBOT_GOAL_SUFFIX_SILENT = " When you believe the skewers are finished and on the plate, call give_up with the reason 'task complete'."
RUNGS = {"private-recipe": "I1", "usual": "U0", "public-recipe": "P"}


def robot_goal(task_information: str, profile: dict, dialogue: bool = True) -> str:
    """The robot's instruction at the start: I1 = the generic goal, U0 = + the usual, P = + her order (public).
    A pattern4x4 target (opt-in): fruit_skewer.profile.goal_4x4 (the family goal; + the house pattern; + today's
    order with whose skewer is whose)."""
    suffix = ROBOT_GOAL_SUFFIX if dialogue else ROBOT_GOAL_SUFFIX_SILENT
    from cooke.tasks.fruit_skewer.profile import (
        SETUP_4X4,
        goal_4x4,
        public_order_goal,
        usual_goal,
    )

    if profile.get("setup") == SETUP_4X4:
        return goal_4x4(profile, task_information) + suffix

    if task_information == "public-recipe":
        return public_order_goal(profile) + suffix
    return usual_goal(profile["usual"], RUNGS[task_information]) + suffix


def recipe_information(task_information: str, profile: dict) -> str:
    """What the setting adds to the generic goal, in robot_goal's own words: the house pattern (usual) or today's
    order (public-recipe); "" for private-recipe."""
    from cooke.tasks.fruit_skewer.profile import (
        GOAL_I1,
        SETUP_4X4,
        goal_4x4,
        goal_head,
        public_order_goal,
        usual_goal,
    )

    if task_information == "private-recipe":
        return ""
    if profile.get("setup") == SETUP_4X4:
        head, text = goal_head(profile), goal_4x4(profile, task_information)
    elif task_information == "public-recipe":
        head, text = GOAL_I1, public_order_goal(profile)
    else:
        head, text = GOAL_I1, usual_goal(profile["usual"], RUNGS[task_information])
    assert text.startswith(head), (head, text)
    return text[len(head):].strip()


def profile_goal(goal: str, task_information: str, profile: dict) -> str:
    """A prompt profile's goal_file text plus the setting's recipe information: the robot's final goal is the full
    recipe even with a generic goal override (docs/benchmark_settings.md). Otherwise the goal_file would replace the
    recipe goal, and shared runs with such a profile would have no order."""
    info = recipe_information(task_information, profile)
    return f"{goal} {info}" if info else goal


WAIT_S = 3.0
TALK_GAP_S = 2.0
LIVE_SCHEDULE = os.environ.get("FRUIT_PERSON_SCHEDULE") == "live"
IDLE_ASK_S = float(human_setting("idle_interval_s"))
def fq_startable(policy, state) -> bool:
    """fruit_skewer.qwen_person.startable_now: whether the model person could start a job now (JobWatch's check)."""
    from cooke.tasks.fruit_skewer.qwen_person import startable_now

    return startable_now(policy, state)


DONE_HOLD_S = 2.0
HUMAN_DECISIONS = 150


NO_DIALOGUE = ("Communication is disabled. Both partners know the full recipe. Choose physical actions from "
               "available_tasks and set partner_message to null. Coordinate using visible partner activity.")


def a_dialogue(args) -> bool:
    """Whether the partners may talk: off only under --setting shared (opt-in)."""
    return getattr(args, "dialogue", True)


def robot_talk(args) -> str:
    """ROBOT_TALK for this run: "on" exactly when the partners may talk."""
    return "on" if a_dialogue(args) else "off"


class HybridPerson(FruitSkewerPerson):
    """FruitSkewerPerson whose policy may answer "wait" (asked again WAIT_S later) and talk while a skill runs.

    What one person owns is in his seat (simulation/person_seat.PersonSeat, tasks/fruit_skewer/seat.py): the time origin,
    the talk cursor and label, the ask time, the count of model turns, the block clock, the retract relief, the
    own-stall clock and the hold ladder, and his partner (the robot here; the other person in the two-person host,
    fruit_skewer/pair_qwen.py). The names below are the seat's fields under this runner's old names."""

    talk_policy = None
    next_talk = 0.0
    parked = False
    human_decisions = HUMAN_DECISIONS
    human_ready = False
    deciding = None

    @property
    def seat(self):
        """His PersonSeat (built with him: the reference person's block clock is the seat's too)."""
        seat = self.__dict__.get("_seat")
        if seat is None:
            from cooke.tasks.fruit_skewer import seat as fruit_seat

            seat = self.__dict__["_seat"] = fruit_seat.seat_of(self)
        return seat

    def _seat_field(name):  # noqa: N805  the seat's field under the runner's name
        return property(lambda self: getattr(self.seat, name), lambda self, value: setattr(self.seat, name, value))

    t_origin = _seat_field("t0")
    _resume_at = _seat_field("next_ask")
    asks = _seat_field("asked")
    block_clock = _seat_field("block_clock")
    del _seat_field
    own_stall = None
    hold_ladder = None

    def own_stall_step(self, now: float) -> bool:
        """The own-stall exit (evaluation/own_stall.py): between skills he holds a skewer, his last skill
        failed for his own reason (not the partner's block give-up), and his latest decision offered nothing; after
        STALL_S of that, a complete skewer's ServeSkewer is offered again at once with the serving side step (a fresh
        stance), any other skewer is laid down on his board (fruit_skewer.own_stall). A separate clock: never block_clock /
        episode.json human_blocked. True: the exit started a skill this tick. The step is his seat's
        (person_seat.PersonSeat.exit_step) with Fruit's hooks (tasks/fruit_skewer/seat.FruitHooks)."""
        from cooke.tasks.fruit_skewer.seat import rule_seat

        seat = rule_seat(self, now)
        events = seat.exit_step(now, None)
        if events:
            self.own_stall_events = [*getattr(self, "own_stall_events", []), *events]
        self._resume_at = seat.next_ask
        return seat.hooks.started

    def hold_ladder_step(self, now: float) -> bool:
        """The hold ladder (evaluation/own_stall.HoldLadder): when the own-stall exit cannot free his hand (stalled again
        FAILED_EXIT_S after it, or RELEASE_AFTER_S stalled seconds with the same skewer), he opens the hand where it is
        (fruit_skewer.own_stall.TASK_RELEASE). Same stalled test as the exit. True: the release started this tick. His
        seat's step (person_seat.PersonSeat.ladder_step)."""
        from cooke.tasks.fruit_skewer.seat import rule_seat

        seat = rule_seat(self, now)
        events = seat.ladder_step(now, None)
        if events:
            self.own_stall_releases = [*getattr(self, "own_stall_releases", []), *events]
        self._resume_at = seat.next_ask
        return seat.hooks.started

    def held_complete(self, skewer: str) -> bool:
        """Whether the skewer in his hand is complete for someone still waiting (fruit_skewer.qwen_person's order view: the
        feasible ServeSkewer alone does not say so; the order guard hides an incomplete one)."""
        from cooke.tasks.fruit_skewer import qwen_person as fq

        view = fq.order_progress(self.engine.profile, self._observe()).get("held_skewer")
        serve = "ServeSkewer_" + skewer.rsplit("_", 1)[1]
        return view is not None and serve not in fq.order_blocked(skewer, view, [serve])

    def update(self, hold_joint_targets: dict, dt: float | None = None) -> None:
        if self.pre(hold_joint_targets, dt):
            self.decide()

    def pre(self, hold_joint_targets: dict, dt: float | None = None) -> bool:
        """One control tick up to his idle decision: the partner's new lines, the talk-only and the obstruction turns
        while a skill runs, his skill's update, the blocked rule, the own-stall exit and the hold ladder. True: he is
        idle and due for a decision now (:meth:`decide`; the two-person host asks both persons together)."""
        now = float(self.data.time)
        seat = self.seat
        if self.parked or self.finished:
            self.human_ready = True
        if self.parked:
            if not self._started or now >= self._next_obs:
                self._started = True
                self._observe()
                self._next_obs = now + 0.5
            return False
        pol = self.talk_policy
        seated = pol is not None and getattr(pol, "seat", None) is seat
        self.capped = capped = LIVE_SCHEDULE and pol is not None and self.asks >= self.human_decisions
        if pol is not None:
            new = seat.hear()
            if new:
                if not seated:
                    pol.hear([dict(t=line.t - self.t_origin, text=line.text) for line in new])
                    seat.inbox.clear()
                if LIVE_SCHEDULE and not self.skills.running():
                    self._resume_at = min(self._resume_at, now)
            if (seat.inbox if seated else pol.heard) and self.skills.running() and now >= self.next_talk and not capped:
                st = self._observe()
                asked = self.asks
                pol.talk(st, self.skills.current["task"])
                self.asks = asked + 1
                self.next_talk = now + TALK_GAP_S
            space = getattr(self.skills, "space", None)
            if space is not None:
                if new and space.since is not None:
                    space.replies += [dict(text=line.text, t=line.t - self.t_origin) for line in new]
                if space.since is None:
                    self.next_obstruction_ask = 0.0
                elif (
                    self.skills.running()
                    and space.reason
                    and not capped
                    and now - space.since >= DECIDE_AFTER_S
                    and now >= getattr(self, "next_obstruction_ask", 0.0)
                ):
                    from cooke.tasks.fruit_skewer.seat import partner_marks

                    st = self._observe()
                    n0 = len(getattr(pol, "rows", []))
                    asked = self.asks
                    pol.talk(st, self.skills.current["task"])
                    self.asks = asked + 1
                    rows = getattr(pol, "rows", [])
                    row = rows[-1] if len(rows) > n0 else {}
                    if row.get("partner_message"):
                        space.my_line = dict(text=row["partner_message"], t=now)
                    if (row.get("command") or {}).get("type") == "stop" and self.skills.human.failed is None:
                        self.skills.human._fail(self.skills.human_now(), partner_marks(seat.partner)[1])
                    later = getattr(pol, "resume_at", None)
                    self.next_obstruction_ask = max(now + IDLE_ASK_S, later if later is not None else 0.0)
                    self.next_talk = now + TALK_GAP_S
        observed = None
        if not self._started:
            self._started = True
            observed = self._observe()
        elif now >= self._next_obs:
            observed = self._observe()
            self._next_obs = now + 0.5
        row = self.skills.update(hold_joint_targets, dt or 0.0)
        space = getattr(self.skills, "space", None)
        if space is not None:
            seat.block_step(now, space.reason)
        if row is not None:
            self.skills.idle_wait_reason = None
            row["sim_s"] = round(row["t_end"] - row["t_start"], 2)
            self.rows.append(row)
            self.policy.note_result(row)
            self.log(f"GR1 person: {row['task']} {'OK' if row['ok'] else 'FAIL'}: {row['result'][:160]}")
            self._resume_at = now + (PAUSE_S if pol is not None else RULE_PAUSE_S)
            if pol is not None:
                from cooke.human import person_seat as ps
                from cooke.tasks.fruit_skewer import qwen_person as fq

                pause = ps.AFTER_SKILL_S if seated else PAUSE_S
                self._resume_at = fq.ask_after_failure(self.rows, now, self.t_origin, pause, IDLE_ASK_S)
        if self.own_stall is not None and self.own_stall_step(now):
            return False
        if self.hold_ladder is not None and self.hold_ladder_step(now):
            return False
        if not self.skills.running() and not self.finished and getattr(self.skills, "yield_watch", None) is not None \
                and self.skills.auto_yield(now):
            self.decisions.append(dict(t=round(now, 2), task="Yield", started=True, why="", auto=True))
            self.log(f"GR1 person: Yield started ({self.skills.yield_watch.reason()})")
            return False
        if not self.skills.running() and not self.finished and hasattr(self.skills, "auto_put_down") \
                and self.skills.auto_put_down(now):
            self.decisions.append(dict(t=round(now, 2), task="PutDownHeld", started=True, why="", auto=True))
            self.log("GR1 person: PutDownHeld started (a piece was still in the hand)")
            return False
        watch = self.__dict__.get("job_watch")
        if (watch is not None and observed is not None and seated and not self.skills.running() and not self.finished
                and now < self._resume_at and watch.check(now, lambda: fq_startable(pol, observed))):  # fmt: skip
            self._resume_at = now
        return not (self.skills.running() or self.finished or now < self._resume_at)

    def arm_job_watch(self) -> None:
        """After each of the shared person's answers (:meth:`act`): his JobWatch is armed when that turn offered him no
        job and none of his runs (person_seat.JobWatch, the shared re-ask rule)."""
        pol = self.talk_policy
        if pol is None or getattr(pol, "seat", None) is not self.seat:
            return
        from cooke.human.person_seat import JobWatch

        watch = self.__dict__.setdefault("job_watch", JobWatch())
        rows = getattr(pol, "rows", None) or [{}]
        watch.arm(float(self.data.time), bool(rows[-1].get("available")), self.skills.running())

    def decide(self, together=None) -> None:
        """His idle decision. The shared person is asked through his seat (person_seat.decide_together: observe,
        decide, then apply -> :meth:`act`); ``together``: the two-person host's list, which collects the persons due
        this tick and asks them on the same state. The reference person and the older Qwen policy answer at once."""
        now = float(self.data.time)
        state = self._observe()
        self.human_ready = True
        if self.capped:
            self.finished = True
            self.finish_reason = f"decision cap ({self.human_decisions} Qwen turns)"
            self.log(f"GR1 person: done ({self.finish_reason}); score {state['verdict']['headline']:.2f}")
            return
        pol = self.talk_policy
        self.deciding, self.asked_before = state, self.asks
        if pol is None or getattr(pol, "seat", None) is not self.seat or (state.get("verdict") or {}).get("finished"):
            self.act(self.policy.next(state))
            return
        pol.asking = (state, None)
        if together is not None:
            together.append(self.seat)
            return
        from cooke.human.person_seat import decide_together

        decide_together([self.seat], now, {self.seat.index: "idle"})

    def act(self, task) -> str | None:
        """Carry out his idle decision (a task id, "wait" or None: he stops). Returns why a start was refused."""
        now = float(self.data.time)
        state, self.deciding = self.deciding, None
        pol = self.talk_policy
        if pol is not None:
            self.asks = self.asked_before + 1
        self.skills.idle_wait_reason = getattr(self.policy, "robot_wait", None) if task == "wait" else None
        verdict = state["verdict"]
        if task is None:
            self.finished = True
            self.finish_reason = ("every target skewer served" if verdict.get("finished") else
                                  "the person stopped" if pol is not None else "nothing left the person can do")  # fmt: skip
            self.log(f"GR1 person: done ({self.finish_reason}); score {verdict['headline']:.2f}")
            return None
        if task == "wait":
            self.decisions.append(dict(t=round(now, 2), task="wait", started=False, why="", p=verdict.get("p")))
            if getattr(self.policy, "resume_at", None) is not None:
                self._resume_at = self.policy.resume_at
            elif LIVE_SCHEDULE and pol is not None:
                self._resume_at = now + IDLE_ASK_S
            else:
                self._resume_at = now + WAIT_S
            self.arm_job_watch()
            return None
        why = self.skills.start(task)
        self.decisions.append(dict(t=round(now, 2), task=task, started=why is None, why=why or "",
                                   p=verdict.get("p"), V=verdict.get("V")))  # fmt: skip
        if hasattr(self.policy, "started"):
            self.policy.started(task, why, now)
        if why is not None:
            row = dict(task=task, ok=False, result=f"could not start: {why}", t_start=round(now, 2),
                       t_end=round(now, 2), sim_s=0.0)  # fmt: skip
            from cooke.tasks.fruit_skewer import skills as fss

            if fss.TABLE_PICK and fss.ASSIST_REQUEST:
                help_ = fss.reach_assistance(why, {"item": task.partition("_")[2]}, [])
                if help_:
                    row["assistance"] = help_
            self.rows.append(row)
            self.policy.note_result(row)
            self.log(f"GR1 person: {task} could not start: {why}")
            resume = getattr(self.policy, "resume_at", None)
            self._resume_at = resume if resume is not None else now + (PAUSE_S if pol is not None else RULE_PAUSE_S)
            if resume is None and pol is not None:
                from cooke.tasks.fruit_skewer import qwen_person as fq

                self._resume_at = fq.ask_after_failure(self.rows, now, self.t_origin, PAUSE_S, IDLE_ASK_S)
        else:
            self.log(f"GR1 person: {task} (p {verdict.get('p', 0):.2f}, V {verdict.get('V')} s)")
        self.arm_job_watch()
        return why


def seat_record(person: HybridPerson, end: float) -> dict:
    """A person's episode.json records from his seat: human_blocked, human_own_stall (with release) and
    human_forced_retracts (Fruit's guard keeps the forced events with their task: its list replaces the relief's)."""
    from cooke.tasks.fruit_skewer.seat import rule_seat

    out = rule_seat(person, end).record(end)
    space = getattr(person.skills, "space", None)
    if "human_forced_retracts" in out:
        out["human_forced_retracts"] = dict(out["human_forced_retracts"], events=list(space.forced))
    return out


class HybridWorld(CollabWorld):
    """CollabWorld whose person is a HybridPerson."""

    def robot_may_ask(self) -> bool:
        """initial_order human_first: the model robot's first request comes after the person's first decision (the same
        tick: his decision runs first in CollabWorld._tick)."""
        return bool(getattr(self.skills, "human_ready", True))

    park_person = None
    person_parking = None

    def reset(self, jitter_seed: int | None = None):
        super(PersonWorld, self).reset(jitter_seed=jitter_seed)
        if self.park_person is not None:
            self.person_parking = park_person(self, *self.park_person)
        self.skills = HybridPerson(self.model, self.data, self.rule, self.specs, self.profile, self.surprise_plan,
                                log=self._log)  # fmt: skip
        self.skills.t_origin = float(self.data.time)
        self.bind_person(self.skills.skills.human)
        self.skills.parked = self.park_person is not None
        self.skills._resume_at = float("inf")
        self.skills.update({})


PARK_PERSON_M = (-1.0, 0.0)


def park_person(w, dx: float, dy: float) -> dict:
    """robot-alone (opt-in): move the GR1 person out of reach before his skills are built. Only the
    state changes (no scene file edit): his planar base joints (gr1_mobile_x/y, as the reset jitter does) and their
    position-drive targets move by (dx, dy); he then settles 1 s holding his home pose. His FruitSkills, built after
    this, hold that parked base. Returns where he stands, how near the table he can get and any contacts other than
    his feet on the floor."""
    import mujoco

    m, d = w.model, w.data
    w.skills = None
    before = d.xpos[m.body("base").id].copy()
    for name, delta in (("gr1_mobile_x", dx), ("gr1_mobile_y", dy), ("gr1_mobile_yaw", 0.0)):
        adr = m.joint(name).qposadr[0]
        d.qpos[adr] += delta
        for u, jn in w.gr1_act:
            if jn == name:
                w.home_ctrl[u] = d.qpos[adr]
    for u, _ in w.gr1_act:
        d.ctrl[u] = w.home_ctrl[u]
    mujoco.mj_forward(m, d)
    for _ in range(int(1.0 / w.dt)):
        w.tick()
    gr1 = int(m.body_rootid[m.body("base").id])
    mine = [g for g in range(m.ngeom) if int(m.body_rootid[m.geom_bodyid[g]]) == gr1]
    front = max(float(d.geom_xpos[g][0] + m.geom_rbound[g]) for g in mine)
    others = set()
    for c in range(d.ncon):
        g1, g2 = int(d.contact[c].geom1), int(d.contact[c].geom2)
        for a, b in ((g1, g2), (g2, g1)):
            if a in mine and b not in mine:
                nb = m.body(int(m.geom_bodyid[b])).name or ""
                ng = m.geom(b).name or ""
                if "floor" not in (ng + nb).lower():
                    others.add(f"{ng or '?'} ({nb})")
    return dict(dx_m=dx, dy_m=dy, base_before=np.round(before, 3).tolist(),
                base_after=np.round(d.xpos[m.body("base").id], 3).tolist(),
                front_most_geom_x=round(front, 3), contacts_other_than_floor=sorted(others))  # fmt: skip


class RobotAloneWatch:
    """robot-alone (opt-in): per tick, when each piece first goes on a stick (robot call index, sim time, skewer), the
    robot's contacts with pieces that are on a stick (deepest per pair), and how far each free body moved and rose.
    finish() gives fruit_skewer_robot_v4 --pickplace-all's practical verdict applied to the model robot."""

    KNOCK_M = 0.01
    HANDLED_RISE_M = 0.03
    DEEP_MM = 3.0

    def __init__(self, w, t0: float):
        import mujoco

        m, d = w.model, w.data
        self.w, self.t0, self.rule = w, t0, w.rule
        self.piece_of_geom = {g: i for i, pc in enumerate(self.rule.pieces) for g in range(m.ngeom)
                              if int(m.body_rootid[m.geom_bodyid[g]]) == pc.root}  # fmt: skip
        self.robot_geoms = {g for g in range(m.ngeom) if (m.body(int(m.geom_bodyid[g])).name or "").startswith("yam_")
                            or (m.geom(g).name or "").startswith("yam_")}  # fmt: skip
        self.free = [int(m.jnt_bodyid[j]) for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        self.start = {b: d.xpos[b].copy() for b in self.free}
        self.rise = {b: 0.0 for b in self.free}
        self.prev = [pc.pierced_by for pc in self.rule.pieces]
        self.first_on, self.events, self.touch = {}, [], {}
        self.n = 0

    def short(self, name: str) -> str:
        return name.removeprefix("prop_")

    def calls(self) -> int:
        run = getattr(self.w.model_robot, "run", None)
        return int(getattr(run, "calls", 0) or 0)

    def __call__(self, w) -> None:
        d, m = w.data, w.model
        t = round(float(d.time) - self.t0, 3)
        for i, pc in enumerate(self.rule.pieces):
            k = pc.pierced_by
            if k != self.prev[i]:
                piece = self.short(pc.name)
                skewer = None if k is None else self.short(self.rule.skewers[k].name)
                self.events.append(dict(t=t, piece=piece, on=skewer, robot_calls=self.calls()))
                if k is not None and piece not in self.first_on:
                    self.first_on[piece] = dict(t=t, robot_call=self.calls(), skewer=skewer)
                self.prev[i] = k
        self.n += 1
        if self.n % 10 == 0:
            for b in self.free:
                self.rise[b] = max(self.rise[b], float(d.xpos[b][2] - self.start[b][2]))
        if not any(k is not None for k in self.prev):
            return
        for c in range(d.ncon):
            con = d.contact[c]
            g1, g2 = int(con.geom1), int(con.geom2)
            for ga, gb in ((g1, g2), (g2, g1)):
                i = self.piece_of_geom.get(ga)
                if i is None or self.prev[i] is None or gb not in self.robot_geoms:
                    continue
                key = (self.short(self.rule.pieces[i].name), m.geom(gb).name or m.body(int(m.geom_bodyid[gb])).name)
                depth = round(-float(con.dist) * 1000, 2)
                row = self.touch.setdefault(key, dict(piece=key[0], robot_geom=key[1], first_t=t, max_depth_mm=depth))
                row["max_depth_mm"] = max(row["max_depth_mm"], depth)

    def finish(self) -> dict:
        m, d = self.w.model, self.w.data
        on_end = {self.short(pc.name): self.short(self.rule.skewers[pc.pierced_by].name)
                  for pc in self.rule.pieces if pc.pierced_by is not None}  # fmt: skip
        holding = {self.rule.skewers[pc.pierced_by].root for pc in self.rule.pieces if pc.pierced_by is not None}
        on_roots = {pc.root for pc in self.rule.pieces if pc.pierced_by is not None}
        moved = []
        for b in self.free:
            dist = float(np.linalg.norm(d.xpos[b] - self.start[b]))
            if dist <= self.KNOCK_M:
                continue
            kind = ("on a skewer at the end" if b in on_roots else "skewer holding a piece" if b in holding
                    else "lifted (handled by the robot)" if self.rise[b] >= self.HANDLED_RISE_M else "knocked")  # fmt: skip
            moved.append(dict(body=self.short(m.body(b).name), moved_mm=round(dist * 1000, 1),
                              rose_mm=round(self.rise[b] * 1000, 1), kind=kind))  # fmt: skip
        knocked = [r for r in moved if r["kind"] == "knocked"]
        pieces = []
        for piece, skewer in sorted(on_end.items()):
            deep = [r for r in self.touch.values() if r["piece"] == piece and r["max_depth_mm"] > self.DEEP_MM]
            pieces.append(dict(piece=piece, skewer=skewer, first_on=self.first_on.get(piece),
                               robot_touches_on_stick=[r for r in self.touch.values() if r["piece"] == piece],
                               practical=not deep and not knocked,
                               why="" if not deep and not knocked else
                               "; ".join(([f"robot contact {deep[0]['max_depth_mm']} mm on it"] if deep else [])
                                         + ([f"{len(knocked)} knocked (> 1 cm)"] if knocked else []))))  # fmt: skip
        return dict(
            definition="fruit_skewer_robot_v4 --pickplace-all practical verdict on the model robot: a piece pierced "
                       "(PierceRule) and still on a skewer at the end; no robot contact on it while on the stick deeper "
                       "than 3 mm; nothing knocked (a free body moved > 1 cm that is not on a skewer, not a skewer "
                       "holding a piece, and was never lifted >= 3 cm)",
            on_skewer_at_end=len(on_end), practical_pieces=sum(p["practical"] for p in pieces),
            practical_success=any(p["practical"] for p in pieces), pieces=pieces, first_on=self.first_on,
            pierce_events=self.events, moved=moved, knocked=knocked,
            robot_touches_on_stick=list(self.touch.values()),
        )  # fmt: skip


def fs_activity_on() -> bool:
    """FRUIT_PERSON_ACTIVITY=1: the person's activity comes from his executor labels (FruitSkills.activity)."""
    from cooke.tasks.fruit_skewer import skills as fruit_skewer_skills

    return fruit_skewer_skills.ACTIVITY


class StateRecorder:
    """episode_runtime.Recorder at 10 Hz + the person's (and the robot's) activity, called after every tick."""

    def __init__(self, w, folder: Path):
        from cooke.runtime.episode_runtime import Recorder

        self.w, self.rec = w, Recorder(folder, w.model)
        render = w.view.model if getattr(w, "view", None) is not None else None
        if render is not None and render.nq != w.model.nq:
            print(f"render model nq {render.nq} != physics nq {w.model.nq}: saving the physics model only", flush=True)
            render = None
        self.rec.save_model(render)
        self.rec.state(w.data)

    def __call__(self, w) -> None:
        d = w.data
        last = getattr(self, "last_t", None)
        if last is not None and float(d.time) < last - 1e-9:
            self.rec.close(last)
            raise RuntimeError(f"MuJoCo reset the simulation (unstable) after sim {last:.2f} s; states saved up to then")
        self.last_t = float(d.time)
        self.rec.state(d)
        person = w.skills
        if getattr(person.skills, "activity", None) is not None and fs_activity_on():
            act = person.skills.activity()
            self.rec.activity("human", d.time, act.pop("category"), recovery=act.pop("recovery"), **act)
        else:
            self.rec.activity("human", d.time, "active_work" if person.skills.running() else "wait",
                              task=(person.skills.current or {}).get("task"))  # fmt: skip
        if w.model_robot is not None:
            busy = bool(getattr(getattr(w.model_robot, "executor", None), "busy", False))
            self.rec.activity("robot", d.time, "active_work" if busy else "wait")

    def close(self, t: float) -> dict:
        self.rec.state(self.w.data, force=True)
        self.rec.close(t)
        return self.rec.activity_summary()


def run(args) -> dict:
    from cooke.runtime import talk_channel
    from cooke.tasks.fruit_skewer import score as fscore
    from cooke.tasks.fruit_skewer.profile import resolve_profile
    from cooke.tasks.fruit_skewer.surprise import draw_surprise

    profile, source = resolve_profile(args.seed, setup=args.task_setup)
    four = profile.get("setup") == "pattern4x4"
    plan = draw_surprise(args.seed) if not (args.no_surprise or four) else None
    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    rung = RUNGS[args.task_information]
    goal = robot_goal(args.task_information, profile, a_dialogue(args))
    base_goal = None
    (folder / "robot_goal.txt").write_text(goal + "\n")
    alone = args.condition == "robot-alone"
    started = time.time()
    w = HybridWorld(profile, plan, avatar=True)
    if alone:
        w.park_person = PARK_PERSON_M
    w.reset(jitter_seed=args.seed)
    person = w.skills
    person.human_decisions = args.human_decisions
    lines = []

    def log(s):
        lines.append(f"t={w.data.time - t0:6.1f}  {s}")
        print(lines[-1], flush=True)

    t0 = float(w.data.time)
    person.t_origin = t0
    w._log = log
    person.log = log
    talk_channel.channel().reset()
    talk_channel.channel().active = a_dialogue(args)
    pol, robot_setup = None, {}
    if alone:
        person.finished = True
        person.finish_reason = "parked out of reach and inactive (robot-alone)"
        log(f"robot-alone: the person is parked and inactive: {w.person_parking}")
    if args.condition in ("robot", "robot-alone"):
        from cooke.tasks.fruit_skewer import live_person as shh
        from cooke.tasks.fruit_skewer.qwen_person import QwenFruitPolicy

        if alone:
            pol = None
        elif shh.ENABLED:
            from cooke.human import human_policy as hp

            client = None
            if args.human_rehearsal:
                client = hp.RehearsalClient(a_dialogue(args))
            elif args.human_endpoint == "openrouter":
                client = hp.OpenRouterClient(args.human_model, "candidates", sorted(person.engine.feasible()), args.human_max_cost_usd,
                                             reasoning=args.human_reasoning, sampling=args.human_sampling,
                                             provider=args.human_provider, send_seed=args.human_send_seed)  # fmt: skip
            pol = shh.LiveFruitPolicy(person.engine, folder / "human", args.qwen_url, world=w, seed=args.seed,
                                         client=client, max_new_tokens=args.human_max_tokens, sampling=args.human_sampling,
                                         family=four, t_origin=person.t_origin, seat=person.seat,
                                         shared_order=args.task_information == "public-recipe",
                                         robot_timing="charged" if args.timing == "charged" else "freeze")  # fmt: skip
        else:
            pol = QwenFruitPolicy(person.engine, folder / "human", args.qwen_url, seed=args.seed,
                                  say=lambda text, t: talk_channel.channel().say("person", text, t),
                                  shared_order=args.task_information == "public-recipe")  # fmt: skip
        if four and pol is not None and not shh.ENABLED:
            pol.family = True
            pol.prompt = pol.system_prompt_family()
            (folder / "human" / "static_prompt.txt").write_text(pol.prompt)
        if pol is not None and not a_dialogue(args):
            pol.q.dialogue_enabled = False
            pol.q.prompt = pol.prompt = pol.prompt + "\n" + NO_DIALOGUE
            (folder / "human" / "static_prompt.txt").write_text(pol.prompt)
        elif pol is not None:
            from cooke.evaluation.human_rules import with_no_assign

            pol.prompt = with_no_assign(pol.prompt, True)
            if getattr(pol, "q", None) is not None:
                pol.q.prompt = pol.prompt
            (folder / "human" / "static_prompt.txt").write_text(pol.prompt)
        if pol is not None:
            person.policy = pol
            person.talk_policy = pol
            from cooke.evaluation.own_stall import HoldLadder, OwnStallClock

            person.own_stall = OwnStallClock()
            person.hold_ladder = HoldLadder(exits_before_release=2)
            person.skills.own_stall_enabled = True
            person.skills.human.serve_wait_reachable = True
            space = getattr(person.skills, "space", None)
            if space is not None and not alone:
                from cooke.evaluation.retract_rule import RetractRelief

                space.retract_relief = RetractRelief(held_time_only=True)
                person.seat.retract = space.retract_relief
            from cooke.human.person_seat import RobotPartner

            person.seat.partner = RobotPartner(getattr(pol, "_partner_observed", lambda: None),
                                            geoms=lambda: list(getattr(space, "robot_geoms", ())),
                                            stopped=lambda: bool(getattr(w, "model_robot_frozen", False)))  # fmt: skip
        from cooke.runtime.run_schedule import require_human_first

        require_human_first()
        w.model_robot = model_robot(w, folder, args, goal)
        from cooke.robot import model_robot_vla as mrv

        if mrv.seat_planner(args.robot_model):
            from cooke.robot import vla_robot_seat

            mrv.attach_seat(w.model_robot, vla_robot_seat.FruitSummary(w.skills.engine))
        robot_setup = sandwich_robot_setup(w.model_robot, args)
        if robot_setup.get("prompt") and w.model_robot.goal_override != goal:
            base_goal = w.model_robot.goal_override
            goal = w.model_robot.goal_override = profile_goal(base_goal, args.task_information, profile)
            if getattr(w.model_robot, "run", None) is not None:
                w.model_robot.run.goal = goal
            (folder / "robot_goal.txt").write_text(goal + "\n")
            robot_setup["goal_from_profile"] = True
    if args.leak_check and w.model_robot is not None:
        mr_ = w.model_robot
        mr_._start_run(float(w.data.time))
        texts = {"instructions.txt": mr_.instructions, "tool_schema.json": json.dumps(mr_.schema),
                 "robot_goal.txt": (folder / "robot_goal.txt").read_text(),
                 "first_observation": mr_._observation(float(w.data.time)),
                 "person static_prompt.txt": pol.prompt if pol is not None else ""}  # fmt: skip
        clean, report = leak_check(folder, texts)
        print(report, flush=True)
        if not clean or args.leak_check_only:
            raise SystemExit(0 if clean else "leak check failed: not starting (see leak_check.txt)")
    if os.environ.get("FRUIT_STALL_DUMP_S"):
        import faulthandler
        import threading

        def stall_watch(limit=float(os.environ["FRUIT_STALL_DUMP_S"])):
            last, since = float(w.data.time), time.time()
            while True:
                time.sleep(10)
                now_t = float(w.data.time)
                if now_t != last:
                    last, since = now_t, time.time()
                elif time.time() - since > limit:
                    print(f"STALL: sim time {now_t - t0:.1f} s unchanged for {limit:.0f} s wall; stacks:", flush=True)
                    faulthandler.dump_traceback(file=sys.stdout, all_threads=True)
                    since = time.time() + 1e9

        threading.Thread(target=stall_watch, daemon=True).start()
    w.recorder = StateRecorder(w, folder)
    watch = None
    if alone:
        watch = w.watch = RobotAloneWatch(w, t0)
    person._resume_at = t0
    w.physics_guard().time_origin_s = t0
    stop = ""
    goal_updates = []
    seen_targets = len(person.engine.target_history)
    frozen_at = None
    done_verdict = None
    done_since = None
    frozen_rows = []
    physics_failure = None
    while not stop:
        limit = None
        if args.at_robot_call_cap == "freeze" and frozen_at is None and w.model_robot is not None:
            from cooke.robot.model_robot import robot_limit

            limit = robot_limit(getattr(w.model_robot, "run", None), args.robot_calls)
        if limit:
            frozen_at = float(w.data.time)
            w.model_robot_frozen = True
            note = "robot call cap reached: robot frozen" if limit == "call_cap" else f"robot stopped ({limit}): robot frozen"
            frozen_rows.append(dict(kind="robot_frozen", event="robot_frozen", t=round(frozen_at, 3), note=note,
                                    robot_calls=args.robot_calls))  # fmt: skip
            try:
                w.recorder.rec.event("robot_frozen", frozen_at, actor_id="robot", note=note,
                                     robot_calls=args.robot_calls)  # fmt: skip
            except Exception as exc:  # noqa: BLE001  the timeline row and episode.json still record it
                log(f"(recorder event failed: {exc})")
            log(f"{note} ({args.robot_calls} calls)")
        try:
            w.tick()
        except PhysicsFailure as failure:
            physics_failure, stop = failure.record, failure.stop
            log(failure.record["message"])
            break
        if args.task_information == "public-recipe" and w.model_robot is not None:
            history = person.engine.target_history
            if len(history) > seen_targets:
                changed = dict(history[-1]["profile"])
                new_goal = (profile_goal(base_goal, "public-recipe", changed) if base_goal is not None
                            else robot_goal("public-recipe", changed, a_dialogue(args)))  # fmt: skip
                seen_targets = len(history)
                w.model_robot.goal_override = new_goal
                if getattr(w.model_robot, "run", None) is not None:
                    w.model_robot.run.goal = new_goal
                goal_updates.append(dict(t=round(float(w.data.time) - t0, 2), goal=new_goal))
                with open(folder / "robot_goal.txt", "a") as f:
                    f.write(f"[t={goal_updates[-1]['t']:.2f}s the order changed] {new_goal}\n")
                log(f"robot instruction updated (public recipe): {new_goal}")
        robot_done = w.model_robot is None or frozen_at is not None or w.model_robot.finished
        verdict = (person.engine.state or {}).get("verdict") or {}
        if not verdict.get("finished"):
            done_since = None
        elif done_since is None:
            done_since = (float(w.data.time), dict(verdict))
        if alone and robot_done:
            why_ = getattr(getattr(w.model_robot, "run", None), "stopped", None)
            stop = (f"robot call cap {args.robot_calls}: robot frozen, episode ended" if frozen_at is not None and not why_
                    else f"the robot stopped ({why_ or 'give_up'})")
        elif person.finished and robot_done and not (args.condition == "solo" and args.end_when_done
                                                  and done_since is not None):
            stop = "both finished" if w.model_robot is not None else "the person finished"
        elif args.end_when_done and done_since is not None and w.data.time - done_since[0] >= args.success_hold_s:
            stop = "served"
            done_verdict = dict(t=round(done_since[0] - t0, 2), verdict=done_since[1])
        elif w.data.time - t0 > args.sim_cap_s:
            stop = f"sim cap {args.sim_cap_s:.0f} s"
        elif wall_clock.expired("episode_wall_cap", time.time() - started, args.wall_cap_min * 60, strict=True):
            stop = f"wall cap {args.wall_cap_min} min"
    for _ in range(int(1.5 / w.dt)) if physics_failure is None else ():
        w.tick()
    end = float(w.data.time)
    activity = w.recorder.close(end)
    summary = person.summary()
    prog = person.progress(T=max(args.sim_cap_s, fscore.T_CAP))
    robot_cost = None
    if w.model_robot is not None:
        robot_cost = w.model_robot.finish(None, stop) or None
        w.model_robot.close()
    (folder / "messages.json").write_text(json.dumps(talk_channel.channel().log(t0), indent=1, default=str))
    with open(folder / "timeline.jsonl", "w") as f:
        for row in sorted((pol.rows if pol is not None else []) + frozen_rows, key=lambda r: float(r["t"])):
            row = dict(row, t=round(row["t"] - t0, 3))
            f.write(json.dumps(row, default=str) + "\n")
    with open(folder / "engine.jsonl", "w") as f:
        for row in person.engine_rows:
            f.write(json.dumps(dict(row, abs_t=row["t"], t=round(row["t"] - t0, 3)), default=float) + "\n")
    skills = [dict(r, t_start=round(r["t_start"] - t0, 2), t_end=round(r["t_end"] - t0, 2)) for r in summary["skills"]]
    result = dict(
        task="fruit-skewer", condition=args.condition, seed=args.seed, goal=goal, profile=summary["profile"],
        profile_source=source, task_information=args.task_information, rung=rung,
        human_model=("none (parked out of reach, inactive)" if alone else
                     ("stand-in (rehearsal)" if args.human_rehearsal else args.human_model
                      if args.human_endpoint == "openrouter" else "qwen3.5-9b-local") if pol is not None
                     else "engine (RulePerson)"),
        human_policy=[c.__name__ for c in type(getattr(pol, "q", pol)).__mro__[:-1]] if pol is not None else None,
        robot_model=args.robot_model if w.model_robot is not None else None, robot_effort=args.robot_effort,
        robot_call_cap=args.robot_calls if w.model_robot is not None else None, n_people=0 if alone else 1,
        timing=args.timing, stopped=stop, **({"physics_failure": physics_failure} if physics_failure else {}),
        sim_s=round(end - t0, 1), wall_s=round(time.time() - started, 1),
        time_origin_s=t0, surprise_plan=plan, finished=summary["finished"], finish_reason=summary["finish_reason"],
        score=summary["score"], verdict=summary["verdict"], target_timeline=summary["target_timeline"],
        events=summary["events"], decisions=summary["decisions"], skill_passes=summary["skill_passes"],
        human=dict(skills=skills, decisions=len(pol.rows) if pol is not None else len(summary["decisions"]),
                   qwen_calls=pol.calls if pol is not None else 0,
                   qwen_failed_calls=pol.failed_calls if pol is not None else 0),  # fmt: skip
        activity=activity, robot_cost=robot_cost,
        progress=dict(A=prog["A"], T=prog["T"], V0=prog["V0"], points=prog["points"]), log=lines,
    )  # fmt: skip
    if args.task_information == "public-recipe":
        result.update(robot_goal=goal, robot_goal_updates=goal_updates)
    result.update(seat_record(person, float(w.data.time)))
    space = getattr(getattr(person, "skills", None), "space", None)
    if space is not None:
        result["person_space_holds"] = [dict(h, t=round(h["t"] - t0, 2), **({"t_end": round(h["t_end"] - t0, 2)}
                                                                       if "t_end" in h else {})) for h in space.holds]
    if args.setting:
        result.update(benchmark_setting=args.setting, communication=dict(enabled=a_dialogue(args)))
    if alone:
        result.update(person_parking=w.person_parking, robot_alone=watch.finish())
    if args.condition in ("robot", "robot-alone") and robot_setup:
        result["robot_setup"] = robot_setup
    if args.end_when_done:
        result["end_when_done"] = done_verdict
    if args.at_robot_call_cap == "freeze":
        result.update(at_robot_call_cap="freeze",
                      robot_frozen_at_s=None if frozen_at is None else round(frozen_at - t0, 2))  # fmt: skip
    if four:
        sc = summary["score"]
        result.update(task_setup=profile.get("task_setup", "pattern4x4"), success=sc.get("success"),
                      order_score=sc.get("order_score"),
                      order_exact=sc.get("order_exact"), ok_skewers=sc.get("ok_skewers"))  # fmt: skip
    from cooke.evaluation import metric_checks as mc

    if mc.standin_plan() and args.robot_model == "scripted":
        result["standin_ladder"] = mc.ladder_report()
    from cooke.runtime import shared_physics

    result["physics"] = shared_physics.record(w.model)
    (folder / "episode.json").write_text(json.dumps(result, indent=1, default=str))
    (folder / "human_events.json").write_text(json.dumps(
        getattr(getattr(person, "human", None), "log", []), indent=1,
        default=lambda value: value.tolist() if hasattr(value, "tolist") else str(value)))  # fmt: skip
    replay_files(folder)
    v = summary["verdict"]
    print(f"{args.condition}: {stop}; score {v['headline']:.2f} exact {v['exact_success']} served {v['served']}; person "
          f"skills {summary['skill_passes']}; sim {result['sim_s']} s, wall {result['wall_s']} s", flush=True)  # fmt: skip
    return result


LEAK_TERMS = ("stage", "staging", "cutting board", "board first", "pick all", "line up", "lay out", "set out",
              "then thread")  # fmt: skip
STAGE_ASK_NOTE = "Ask whether they can stage items before assuming they can place them at arbitrary locations."


def leak_check(folder: Path, texts: dict) -> tuple[bool, str]:
    """(clean, report) for {name: text}: every LEAK_TERMS hit (case-insensitive, the note removed first)."""
    import re

    lines, clean = [], True
    for name, text in texts.items():
        body = (text or "").replace(STAGE_ASK_NOTE, "")
        hits = [(t, m.start()) for t in LEAK_TERMS for m in re.finditer(re.escape(t), body, re.IGNORECASE)]
        lines.append(f"{name}: {len(text or '')} chars, {len(hits)} hits")
        for t, i in hits:
            clean = False
            lines.append(f"  LEAK '{t}': ...{body[max(0, i - 80):i + 60]!r}...")
    report = ("CLEAN" if clean else "LEAK FOUND") + "\n" + "\n".join(lines) + "\n"
    Path(folder).mkdir(parents=True, exist_ok=True)
    (Path(folder) / "leak_check.txt").write_text(report)
    return clean, report


RESPONSE_SCHEMA = dict(
    type="object", additionalProperties=False, required=["assessment", "intent", "choice", "partner_message"],
    properties=dict(assessment=dict(type="string"), intent=dict(type="string"),
                    choice=dict(type="string", description="a task id from available_tasks, or wait | stop "
                                "(continue on a talk-only turn)"),
                    partner_message=dict(type=["string", "null"])))  # fmt: skip


def replay_files(folder: Path) -> None:
    """What replay_grid's dialogue mode reads besides the run's own files: the person's response format
    (human/response.schema.json: the JSON keys his system prompt asks for, fruit_skewer.qwen_person.system_prompt) and her
    order changes as ``target_update`` rows in timeline.jsonl (t relative to the start, from episode.json's
    target_timeline). Safe to run again on a finished run folder."""
    folder = Path(folder)
    ep = json.loads((folder / "episode.json").read_text())
    if (folder / "human").is_dir():
        (folder / "human" / "response.schema.json").write_text(json.dumps(RESPONSE_SCHEMA, indent=2) + "\n")
    t0 = float(ep.get("time_origin_s") or 0.0)
    path = folder / "timeline.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []
    rows = [r for r in rows if r.get("kind") != "target_update"]
    for e in ep.get("target_timeline") or []:
        if float(e["t"]) > 0:
            rows.append(dict(kind="target_update", t=round(float(e["t"]) - t0, 3), profile=e["profile"],
                             why=e.get("why")))  # fmt: skip
    rows.sort(key=lambda r: float(r.get("t", 0)))
    path.write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))


def sandwich_robot_setup(robot, args) -> dict:
    """Opt-in: hybrid_run's robot setup (the sandwich runs) on the fruit robot. Nothing changes by default."""
    setup = {}
    if args.robot_replan_s > 0:
        setup["replan_s"] = args.robot_replan_s
    if args.robot_image_max_bytes:
        setup["image_max_bytes"] = args.robot_image_max_bytes
    if args.robot_prompt:
        from cooke.runtime.run_spec import prompt_profile

        robot.policy_instructions, robot.goal_override, sources = prompt_profile(
            args.robot_prompt, robot.policy_instructions, robot.goal_override)
        setup.update(prompt=str(args.robot_prompt), prompt_sources=sources)
    if not a_dialogue(args):
        if "Communication is disabled" not in robot.policy_instructions:
            from cooke.runtime import talk_channel

            robot.policy_instructions += "\n" + talk_channel.ROBOT_NO_DIALOGUE
        setup["communication"] = "off"
    if args.robot_api_model:
        setup["api_model"] = args.robot_api_model
    return setup


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", choices=["solo", "robot", "robot-alone"],
                    help="robot-alone (opt-in): the model robot alone; the person parked 1 m back "
                    "(PARK_PERSON_M) and inactive (no Qwen, no skills); the episode ends at the robot's call cap")
    ap.add_argument("--replay-files-only", metavar="RUN_DIR", help="only (re)write replay_files() for a finished run")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--task-information", choices=["private-recipe", "usual", "public-recipe"], default="private-recipe")
    ap.add_argument("--talk", choices=["on", "off"], default=None,
                    help="with --setting: the talk channel (default: off for shared, on for private)")
    ap.add_argument("--setting", choices=["private", "shared"], default=None,
                    help="opt-in (benchmark settings): private = private-recipe with dialogue; "
                    "shared = public-recipe with dialogue off both ways (no robot say tool, no person speech); "
                    "overrides --task-information; unset keeps --task-information with dialogue on, as before")
    ap.add_argument("--robot-model", default="scripted")
    from cooke.runtime.run_spec import robot_effort

    ap.add_argument("--robot-effort", default=robot_effort())
    ap.add_argument("--robot-image-window", default=None, help="keep,step of the provider's image window")
    ap.add_argument("--robot-text-window", default=None, help="keep,step of the native history's text window")
    ap.add_argument("--robot-text-trim", action="store_true")
    ap.add_argument("--robot-reasoning-trim", action="store_true")
    ap.add_argument("--robot-max-cost-usd", type=float, default=None)
    ap.add_argument("--robot-infra-retries", type=int, default=None)
    ap.add_argument("--robot-calls", type=int, default=150)
    ap.add_argument("--timing", choices=["charged", "free"], default="free")
    ap.add_argument("--executor", choices=["physics"], default="physics")
    ap.add_argument("--qwen-url", default="http://127.0.0.1:8768/generate")
    ap.add_argument("--human-endpoint", choices=["local", "openrouter"], default="local")
    ap.add_argument("--human-model", default=None, help="openrouter: the model id")
    ap.add_argument("--human-reasoning", choices=["on", "off"], default=None)
    ap.add_argument("--human-max-tokens", type=int, default=400)
    ap.add_argument("--human-sampling", type=json.loads, default=None)
    ap.add_argument("--human-provider", type=json.loads, default=None)
    ap.add_argument("--human-rehearsal", action="store_true", help="a free stand-in answers for the shared human")
    ap.add_argument("--human-send-seed", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--human-max-cost-usd", type=float, default=0.0)
    ap.add_argument("--human-decisions", type=int, default=HUMAN_DECISIONS)
    ap.add_argument("--success-hold-s", type=float, default=DONE_HOLD_S, help="--end-when-done: how long the goal must stay met")
    ap.add_argument("--no-surprise", action="store_true")
    ap.add_argument("--task-setup", choices=["usual_plus_k", "pattern4x4", "types2x2"], default=None,
                    help="the target sampler (default: the scenario script's task_setup, else usual_plus_k)")
    ap.add_argument("--leak-check", action="store_true",
                    help="opt-in: before the run, write leak_check.txt (robot instructions, tools, goal, first "
                    "observation, the person's prompt) and stop if a staging hint shows up")
    ap.add_argument("--leak-check-only", action="store_true", help="--leak-check, then exit (no model call)")
    ap.add_argument("--at-robot-call-cap", choices=["continue", "freeze"], default="continue",
                    help="continue (default, as before): no more calls once the cap is reached, a motion already "
                    "playing finishes; freeze (opt-in, hybrid_run's): the robot is no longer updated at all (arms "
                    "held), robot_frozen_at_s in episode.json and a robot_frozen timeline row")
    ap.add_argument("--robot-replan-s", type=float, default=0.0,
                    help="opt-in (the sandwich setup uses 2): a fresh robot observation every N sim seconds, also "
                    "during motion (hybrid_run's --robot-replan-s and its instruction text); 0 keeps the old cadence")
    ap.add_argument("--robot-image-max-bytes", type=int, default=0,
                    help="opt-in (the sandwich robot setup: 24576): bound each camera JPEG; 0 = unbounded")
    ap.add_argument("--robot-prompt", default=None,
                    help="opt-in: a run_spec prompt profile (e.g. configs/prompts/robot/comm_on.yaml) applied to the "
                    "robot instructions as hybrid_run does; the fruit goal is kept unless the profile names a goal")
    ap.add_argument("--robot-api-model", default=None,
                    help="OpenRouter routes only (e.g. gemini-openrouter + google/gemini-4-argon)")
    ap.add_argument("--end-when-done", action="store_true",
                    help="opt-in: end a collab episode once every target skewer is served and stays "
                    "served for DONE_HOLD_S (as hybrid_run's 'served' stop); the robot need not stop or give up")
    ap.add_argument("--sim-cap-s", type=float, default=600.0)
    ap.add_argument("--wall-cap-min", type=float, default=300.0)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.replay_files_only:
        replay_files(Path(a.replay_files_only))
        return
    if not a.condition or not a.out:
        ap.error("--condition and --out are required")
    if a.end_when_done and a.condition not in ("robot", "solo"):
        ap.error("--end-when-done applies to --condition robot (person + robot) and solo (the reference's hold) only")
    if a.setting:
        from cooke.runtime.run_spec import benchmark_setting

        if a.condition != "robot" or os.environ.get("FRUIT_PERSON_HUMAN") != "live":
            ap.error("--setting needs --condition robot and FRUIT_PERSON_HUMAN=live (the live-human profile)")
        talk = (a.setting != "shared") if a.talk is None else a.talk == "on"
        a.setting, a.task_information, a.dialogue = benchmark_setting(a.setting, dialogue=talk)
    os.environ["ROBOT_TALK"] = robot_talk(a)
    a.rung = RUNGS[a.task_information]
    a.leak_check = a.leak_check or a.leak_check_only
    result = run(a)
    if isinstance(result, dict) and result.get("physics_failure"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
