"""One interface for a model person in an episode: PersonSeat and what he sees of his partner, PartnerView.

Every task's H-R runner and the new Qwen H-H condition (two
model persons, no robot) use the same person. He is the H-R person: the task's ``human_policy.QwenHuman`` (or its
subclass), the task's executor and skills, and the same rules toward his partner whether that is the robot or the other
person (freeze in the shared space, decide after 1 s, give up after 15 s, forced retract 5 s after a give-up, own-stall
exit and hold ladder, idle-wait limit).

What is here is the part the runners have in common today, taken from them without changing it:

- the state one person owns (singletons in the runners): the talk cursor, the ask time and reason, the block clock,
  the retract relief, the own-stall clock and the hold ladder;
- when he is asked (:meth:`PersonSeat.due`: hybrid_run.Protocol.ask_person and person_decision's reason);
- the keys of his observation every task fills the same way (partner_messages, recent_dialogue, robot_observed);
- the dispatch of his answer (start / continue / wait / stop / put_down / inspect, then speech under his own label);
- the rule steps per control tick (blocked_rule, retract_rule, own_stall) and their episode.json records.

What differs between tasks is a hook (:class:`SeatHooks`) or a schedule object. The model person's re-ask rule is one
rule on every task (the block "the shared re-ask rule" below: :class:`SinceDecisionAsk` and
:class:`JobWatch` on Sandwich, :class:`IdleDelayAsk` on Canapé, Fruit's and Cleanup's own loops on the same values);
:class:`PeriodicAsk` (fixed boundaries from the start) stays for the rule person of hybrid_run.

No MuJoCo import at module level: the seat is driven by callables, so its tests run on stubs.
"""

from __future__ import annotations

import math
from typing import Callable, Protocol, runtime_checkable

from cooke.runtime import talk_channel
from cooke.evaluation.blocked_rule import ROBOT_STOPPED_NOTE, BlockClock, robot_stopped
from cooke.evaluation.own_stall import HoldLadder, OwnStallClock, ladder_step
from cooke.evaluation.own_stall import reason as stall_reason
from cooke.evaluation.retract_rule import RetractRelief
from cooke.runtime.run_schedule import next_periodic

ROBOT_NOUN = "robot"
PERSON_NOUN = "the other person"
PERSON_STOPPED_NOTE = (
    "The other person has stopped for the rest of the episode: they no longer move, pick up or answer. "
    "Do not wait for them; finish the task yourself, clearing anything they left."
)
OBSERVED_KEY = "robot_observed"


@runtime_checkable
class PartnerView(Protocol):
    """What one person sees of the other actor (the robot or the other person)."""

    label: str
    kind: str
    noun: str

    def observed(self, t: float) -> dict:
        """Today's robot_observed shape: visible_activity, hands {left/right: position_xyz, velocity_xyz}, holding,
        and the stop notice (active=False, note) once it has stopped for good."""

    def geoms(self) -> list[int]:
        """Its body geoms, for the SharedSpaceGuard and the retract's gap test."""

    def stopped(self) -> bool:
        """The robot finished or retired, or the other person finished: it will not move again."""

    def blocker_text(self) -> str:
        """How a guard or give-up reason names it ("the robot", "the robot's arm", "the other person")."""


class RobotPartner:
    """The robot, through the task's own code: ``observed`` is the runner's existing robot_observed() (returned as it
    is; every runner already adds the stop notice itself), ``geoms`` its robot geoms and ``stopped`` its frozen /
    retired test. ``blocker``: the task's words in its give-up reason (Sandwich and Fruit "the robot", Canapé and
    Cleanup "the robot's arm"). ``add_stop_note``: for a task whose callable returns the plain dict."""

    kind = "robot"
    noun = ROBOT_NOUN

    def __init__(self, observed: Callable[[], dict], geoms=(), stopped: Callable[[], bool] = lambda: False,
                 blocker: str = "the robot", label: str = talk_channel.ROBOT, add_stop_note: bool = False):  # fmt: skip
        self._observed, self._geoms, self._stopped = observed, geoms, stopped
        self.blocker, self.label, self.add_stop_note = blocker, label, add_stop_note

    def observed(self, t: float | None = None) -> dict:
        out = self._observed()
        return robot_stopped(out, self.stopped()) if self.add_stop_note else out

    def geoms(self) -> list[int]:
        return list(self._geoms() if callable(self._geoms) else self._geoms)

    def stopped(self) -> bool:
        return bool(self._stopped())

    def blocker_text(self) -> str:
        return self.blocker


def site_hands(model, data, sites: dict) -> dict:
    """{side: (position_xyz, velocity_xyz)} of named or numbered sites, measured as hybrid_run.robot_observed measures
    the robot's grippers (world position, world linear velocity)."""
    import mujoco
    import numpy as np

    out = {}
    for side, site in sites.items():
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site) if isinstance(site, str) else int(site)
        if sid < 0:
            continue
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, sid, velocity, 0)
        out[side] = (np.asarray(data.site_xpos[sid], float).tolist(), np.asarray(velocity[3:], float).tolist())
    return out


class PersonPartner:
    """The other model person, as his partner sees him: the same keys as robot_observed.

    ``hands``: () -> {"left" | "right": (position_xyz, velocity_xyz)} (:func:`site_hands` on his hand sites);
    ``holding``: () -> {item: hand} or a list of item names (what the engine says he holds); ``geoms``: his body geoms
    (SharedSpaceGuard._actor_geoms of his index); ``stopped``: he finished for good. ``to_observer``: an optional
    (xyz, is_velocity) -> xyz change of frame; None keeps the world frame, which is what robot_observed reports of the
    robot today. ``activity``: his visible activity in words; the default says what he holds, as Fruit's
    robot_observed does for the robot ("the robot holds ...")."""

    kind = "person"
    noun = PERSON_NOUN

    def __init__(self, label: str, hands: Callable[[], dict], holding: Callable[[], object] = lambda: {},
                 geoms=(), stopped: Callable[[], bool] = lambda: False, activity: Callable[[], str] | None = None,
                 to_observer: Callable | None = None, blocker: str = PERSON_NOUN, plain_name=None):  # fmt: skip
        self.label, self._hands, self._holding, self._geoms, self._stopped = label, hands, holding, geoms, stopped
        self._activity, self.to_observer, self.blocker, self.plain_name = activity, to_observer, blocker, plain_name

    def _held(self):
        held = self._holding() or {}
        return dict(held) if isinstance(held, dict) else list(held)

    def visible_activity(self) -> str:
        if self._activity is not None:
            return self._activity()
        name = self.plain_name or (lambda x: x)
        held = self._held()
        if not held:
            return f"{self.noun}'s hands are empty"
        if isinstance(held, dict):
            rows = [f"{self.noun} holds {name(item)} in the {hand} hand" for item, hand in held.items()]
        else:
            rows = [f"{self.noun} holds {name(item)}" for item in held]
        return "; ".join(rows)

    def observed(self, t: float | None = None) -> dict:
        hands = {}
        for side, (position, velocity) in (self._hands() or {}).items():
            if self.to_observer is not None:
                position, velocity = self.to_observer(position, False), self.to_observer(velocity, True)
            hands[side] = dict(position_xyz=[round(float(x), 3) for x in position],
                               velocity_xyz=[round(float(x), 3) for x in velocity])  # fmt: skip
        out = dict(visible_activity=self.visible_activity(), hands=hands, holding=self._held())
        if self.stopped():
            out.update(active=False, note=PERSON_STOPPED_NOTE)
        return out

    def geoms(self) -> list[int]:
        return list(self._geoms() if callable(self._geoms) else self._geoms)

    def stopped(self) -> bool:
        return bool(self._stopped())

    def blocker_text(self) -> str:
        return self.blocker


class PeriodicAsk:
    """Sandwich's ask schedule (hybrid_run.Episode: person_decision, execute and the result row): an idle or blocked
    person is asked on fixed ``idle_s`` boundaries from the episode start (run_schedule.next_periodic), a started skill
    or put-down is not interrupted (inf), a wait is asked again when it has elapsed."""

    def __init__(self, idle_s: float = 5.0, wake_skill_end: bool = True):
        self.idle_s, self.wake_skill_end = float(idle_s), bool(wake_skill_end)

    def periodic(self, seat, t: float) -> float:
        return next_periodic(t, seat.t0, self.idle_s)

    def asked(self, seat, t: float) -> None:
        """hybrid_run.person_decision: the wake-up is consumed before the model answers."""
        seat.next_ask, seat.next_reason = self.periodic(seat, t), "idle"

    def after_command(self, seat, t: float, kind: str | None, ok: bool, *, wait_s: float = 0.0, busy: bool = False,
                      blocked: bool = False) -> None:  # fmt: skip
        """hybrid_run.execute, command by command. ``blocked``: measured before the command ran, as there."""
        if kind == "inspect":
            seat.next_reason, seat.next_ask = "target_inspection", t
            return
        seat.next_reason = "idle"
        if kind == "put_down":
            seat.next_ask = math.inf if ok else self.periodic(seat, t)
        elif kind == "start_task":
            seat.next_ask = math.inf if ok else self.periodic(seat, t)
        elif kind == "stop":
            seat.next_reason, seat.next_ask = "paused_review", self.periodic(seat, t)
        elif kind == "wait":
            seat.next_reason, seat.next_ask = "wait_elapsed", t + max(0.0, wait_s)
        else:
            seat.next_ask = self.periodic(seat, t) if blocked or not busy else math.inf

    def skill_ended(self, seat, t: float) -> None:
        seat.next_ask = t if self.wake_skill_end else self.periodic(seat, t)
        seat.next_reason = "skill_end" if self.wake_skill_end else "idle"

    def woken(self, seat, t: float, reason: str) -> None:
        """A rule asks him now (blocked decide, own stall with no exit, give-up with a held piece)."""
        seat.next_ask, seat.next_reason = t, reason

    def held_until_done(self, seat, t: float, reason: str) -> None:
        """A rule started a motion for him (own-stall put-down, a ladder rung): asked again when it ends."""
        seat.next_ask, seat.next_reason = math.inf, reason


AFTER_SKILL_S = 0.0
JOB_POLL_S = 0.25


class SinceDecisionAsk(PeriodicAsk):
    """The shared rule's idle part on the seat: :class:`PeriodicAsk` with the idle re-ask ``idle_s`` after his answer
    (or after the moment he was asked, before the answer applies) instead of on fixed boundaries from the episode
    start. Everything else is PeriodicAsk's (a started skill or put-down is not interrupted, a wait ends on time, a
    skill end wakes him)."""

    def periodic(self, seat, t: float) -> float:
        return t + self.idle_s


class JobWatch:
    """The shared rule's "a job appears" wake. :meth:`arm` after each of his answers with whether his offers had a job
    he could start and whether a job of his is running; while armed (no job offered, none running), :meth:`check`
    looks at his offers at most every ``poll_s`` and returns True once one is startable (the runner then asks him at
    once); it then disarms until his next answer."""

    def __init__(self, poll_s: float = JOB_POLL_S):
        self.poll_s = float(poll_s)
        self.armed = False
        self.next_t = -math.inf
        self.wakes = 0

    def arm(self, t: float, offered: bool, running: bool) -> None:
        self.armed = not offered and not running
        self.next_t = float(t) + self.poll_s

    def check(self, t: float, startable: Callable[[], bool]) -> bool:
        if not self.armed or t < self.next_t - 1e-9:
            return False
        self.next_t = float(t) + self.poll_s
        if not startable():
            return False
        self.armed = False
        self.wakes += 1
        return True


class IdleDelayAsk(PeriodicAsk):
    """Canapé's ask schedule (canape/collab_partner.CollabPartner.after_human / human_result): pair_run asks only an
    idle person and holds a wait itself, so after a wait or a start he is due at once (asked when idle again); while
    the guard holds him or a held skill is blocked he is asked after the wait he chose, never sooner than ``idle_s``;
    otherwise ``idle_s`` after the decision."""

    def periodic(self, seat, t: float) -> float:
        return t + self.idle_s

    def asked(self, seat, t: float) -> None:
        return None

    def after_command(self, seat, t: float, kind: str | None, ok: bool, *, wait_s: float = 0.0, busy: bool = False,
                      blocked: bool = False, guard_paused: bool = False, started: bool | None = None) -> None:  # fmt: skip
        """``guard_paused``: the shared-space guard holds him now (human_paused_since); ``blocked``: a held skill
        that needs recovery (CollabPartner.blocked); ``started``: a task was started by this answer."""
        started = bool(ok and kind == "start_task") if started is None else bool(started)
        wait = float(wait_s or 0.0) if kind == "wait" else 0.0
        if guard_paused and kind in (None, "wait", "continue"):
            seat.next_ask = t + max(self.idle_s, wait)
        elif blocked:
            seat.next_ask = t + max(self.idle_s, wait)
        elif kind == "wait":
            seat.next_ask = t
        elif started:
            seat.next_ask = t
        else:
            seat.next_ask = t + self.idle_s

    def skill_ended(self, seat, t: float) -> None:
        seat.next_ask = t

    def held_until_done(self, seat, t: float, reason: str) -> None:
        seat.next_ask = t


class SeatHooks:
    """What a task adapter supplies. Every method takes the seat first. The defaults do nothing / say "no", so an
    adapter overrides only what its task has; a rule whose clock is None on the seat never calls its hooks."""

    def busy(self, seat) -> bool:
        """A skill of his is running."""
        return bool(getattr(seat.executor, "running", lambda: False)())

    def blocked(self, seat) -> bool:
        """He may be asked although busy (hybrid_run.person_decision: clearance blocked, a dependency wait, his own
        executor's hold, his own stop, a wait that elapsed)."""
        return False

    def task_observation(self, seat, obs: dict) -> dict:
        """The task's observation with the seat's common keys already in ``obs``."""
        return obs

    def images(self, seat) -> list:
        return []

    def put_down_offer(self, seat):
        return None

    def start(self, seat, command: dict) -> str | None:
        raise NotImplementedError

    def put_down(self, seat, command: dict) -> str | None:
        return "put_down is not offered in this task"

    def stop(self, seat, command: dict) -> str | None:
        return None

    def wait(self, seat, seconds: float) -> str | None:
        return None

    def continue_(self, seat, command: dict) -> str | None:
        return None

    def inspect(self, seat, command: dict) -> str | None:
        return "inspect is not offered in this task"

    def apply(self, seat, t: float, answer: dict):
        """A task whose runner carries out the policy's answer itself (Fruit: its HybridPerson starts the skill and keeps
        the rows and the ask time) returns what :meth:`PersonSeat.apply` returns: None when the command was accepted,
        else why not. NotImplemented (the default): the seat dispatches the command to the hooks above."""
        return NotImplemented

    def wait_seconds(self, seat, command: dict) -> float:
        from cooke.human.human_policy import wait_seconds

        return wait_seconds(command)

    def speech(self, seat, answer: dict, accepted: bool) -> tuple[str | None, str | None]:
        """(the line to say or None, why a proposed line is not said or None). The default says it whenever the channel
        is on (Canapé); Sandwich says it only with an accepted command and overrides this."""
        return answer.get("partner_message") or None, None

    def said(self, seat, text: str, t: float) -> None:
        """After his line went onto the channel (the runner's own bookkeeping and recorder events)."""

    def job(self, seat):
        """The block clock's job key (None: nothing is given up). Sandwich (task, t_start)."""
        return None

    def held_by_partner(self, seat, pause_reason) -> tuple[bool, str | None]:
        """What the block clock counts this tick (hybrid_run.robot_block(space_reason, stopped)): the partner's body
        holding him, not while his own stop command holds the motion."""
        held = bool(pause_reason) and not seat.own_stop
        return held, pause_reason if held else None

    def give_up_text(self, seat, reason) -> str:
        """The give-up reason on the runner (Sandwich's words, with the partner's name)."""
        return f"gave up after {seat.block_clock.give_up_after_s:g} s: {seat.partner.blocker_text()} kept your way blocked"

    def give_up(self, seat, why: str) -> bool | None:
        """End the running job (hybrid_run.give_up_job, pair_run.abandon_task). Return False when nothing was given
        up to the partner's blocking (his own move had already failed: hybrid_run.give_up_job returns early); the
        seat then does not mark the hold as the partner's."""

    def retract_case(self, seat) -> str | None:
        """"give_up" | "task_satisfied" | None (retract_rule.in_retract or the runner's own test; S'mores adds
        "heat_exit": a rod carried out of the heat, scripts/run/smores/seat.py)."""
        return None

    def retract_key(self, seat):
        return None

    def partner_only(self, seat) -> bool:
        """No third actor is among the blockers (SharedSpaceGuard.blockers of his index is empty)."""
        return True

    def gap_shrinks(self, seat, path) -> bool:
        """The retract path brings him closer to the partner: guard.robot_gap_shrinks(path, actor) for the robot,
        guard.robot_gap_shrinks(path, actor, geoms=seat.partner.geoms()) for the other person. True: cannot tell."""
        return True

    def stall_state(self, seat, pause_reason) -> tuple[bool, object, str | None]:
        """(stalled, key, why) for the own-stall clock (hybrid_run.own_stall_state, canape.own_stall.stalled_state)."""
        return False, None, None

    def stall_exit(self, seat, text: str, why: str | None) -> tuple[str, object]:
        """Take the task's exit once: (action, detail), action "none" when nothing could be started."""
        return "none", "no exit in this task"

    def stall_text(self, seat, why: str | None) -> str:
        held = ", ".join(self.held(seat))
        return f"held {held} for {seat.own_stall.stall_s:g} s with no executable job ({why})"

    def held(self, seat) -> list[str]:
        return sorted(getattr(getattr(seat.executor, "human", None), "attached", None) or [])

    def stall_task(self, seat) -> str | None:
        return (getattr(seat.executor, "current", None) or {}).get("task")

    def ladder_stalled(self, seat, pause_reason) -> bool:
        """The hold ladder's stalled test. Sandwich's: the exit's own test, and never a hold the partner's give-up
        left (hybrid_run.hold_ladder_step reads "the robot kept your way blocked" in the failure; the seat keeps that
        as ``seat.partner_give_up``, whoever the partner is)."""
        return self.stall_state(seat, pause_reason)[0] and not seat.partner_give_up

    def rungs(self, seat):
        """The hold ladder's ordered [(name, fn(reason) -> None | refusal)]; the last must be the release."""
        return [("release", lambda reason: "no release in this task")]

    def progress(self, seat):
        """The runner's count of finished jobs (restarts the ladder after real progress)."""
        return None

    def event(self, seat, event: dict) -> None:
        """Every rule event of the seat (the runner's recorder / timeline / print)."""


class PersonSeat:
    """One model person. ``index`` and ``seats`` give his talk label ("person" alone, "person_<index>" with two);
    ``policy`` is the task's QwenHuman (built exactly as in H-R; H-H passes partner.noun and the label to it),
    ``executor`` the task's skills object, ``partner`` what he sees of the other actor, ``hooks`` the task adapter.
    Times passed in are simulation seconds on the runner's clock; ``t0`` is the episode start (the rule clocks and the
    records count from it, as the runners do with ``now - self.t0``)."""

    def __init__(self, index: int, policy, executor, partner: PartnerView, hooks: SeatHooks | None = None, *,
                 seats: int = 1, label: str | None = None, talk=None, t0: float = 0.0, schedule=None,
                 block_clock: BlockClock | None = None, retract: RetractRelief | None = None,
                 own_stall: OwnStallClock | None = None, ladder: HoldLadder | None = None,
                 wake_message: bool = True, wake_obstruction: bool = True, max_decisions: float = math.inf,
                 time_digits: int = 1, dialogue_rows: int = 16, message_wake_gap_s: float = 0.0):  # fmt: skip
        self.index, self.seats = int(index), int(seats)
        self.label = label or talk_channel.seat_label(index, seats)
        self.policy, self.executor, self.partner = policy, executor, partner
        self.hooks = hooks or SeatHooks()
        self.talk = talk if talk is not None else talk_channel.channel()
        self.t0 = float(t0)
        self.schedule = schedule or PeriodicAsk()
        self.block_clock = block_clock or BlockClock()
        self.retract, self.own_stall, self.ladder = retract, own_stall, ladder
        self.wake_message, self.wake_obstruction = bool(wake_message), bool(wake_obstruction)
        self.message_wake_gap_s = float(message_wake_gap_s)
        self.message_wake_t = -math.inf
        self.max_decisions, self.time_digits, self.dialogue_rows = max_decisions, int(time_digits), int(dialogue_rows)
        self.next_ask: float = self.t0
        self.next_reason: str = "initial"
        self.heard: int = 0
        self.inbox: list = []
        self.asked: int = 0
        self.human_reason: str | None = None
        self.own_stop = False
        self.pause_reason: str | None = None
        self.partner_give_up = False
        self._gave_up_job = None
        self.events: list[dict] = []

    def hear(self) -> list:
        """New lines of the partner since the cursor (he never reads his own), added to the inbox."""
        lines, self.heard = self.talk.since(self.heard, self.partner.label)
        self.inbox.extend(lines)
        return lines

    def say(self, text: str, t: float) -> bool:
        """His line under his own label (the channel drops it when communication is off or it is empty)."""
        before = len(self.talk.lines)
        self.talk.say(self.label, text, t)
        return len(self.talk.lines) > before

    def message_wakes(self, t: float) -> bool:
        """A partner line in his inbox may wake him now (wake_message, and message_wake_gap_s since the last one)."""
        return self.wake_message and bool(self.inbox) and t - self.message_wake_t >= self.message_wake_gap_s - 1e-9

    def due(self, t: float, *, skill_ended: bool = False, paused_s: float = 0.0) -> str | None:
        """Why he is asked now, or None. ``skill_ended``: his skill returned a result this tick. ``paused_s``: how long
        the shared-space guard has held his running skill (Canapé's obstruction wake; Sandwich passes 0 and lets the
        block clock's "decide" wake him through :meth:`block_step`)."""
        self.hear()
        if skill_ended:
            self.schedule.skill_ended(self, t)
        if self.asked >= self.max_decisions:
            return None
        if self.asked == 0:
            return "initial"
        busy = bool(self.hooks.busy(self))
        blocked = bool(self.hooks.blocked(self)) or self.own_stop or self.next_reason in ("wait_elapsed", "paused_review")
        if self.message_wakes(t):
            return "partner_message"
        if t >= self.next_ask and (not busy or blocked):
            return self.next_reason
        if self.wake_obstruction and busy and paused_s >= self.block_clock.decide_after_s and t >= self.next_ask:
            return "obstruction"
        return None

    def observe(self, t: float) -> tuple[dict, list]:
        """His observation and images for this decision. The seat fills the keys every task fills the same way
        (partner_messages, recent_dialogue, robot_observed); the task hook adds its own."""
        self.hear()
        if self.human_reason is None:
            self.human_reason = ("initial" if self.asked == 0
                                 else "partner_message" if self.message_wakes(t) else self.next_reason)  # fmt: skip
        if self.human_reason == "partner_message":
            self.message_wake_t = float(t)
        self.schedule.asked(self, t)
        lines, self.inbox = self.inbox, []
        obs = {
            "partner_messages": [dict(t=round(line.t - self.t0, self.time_digits), text=line.text) for line in lines],
            "recent_dialogue": self.talk.log(self.t0)[-self.dialogue_rows :],
            OBSERVED_KEY: self.partner.observed(t),
        }
        obs = self.hooks.task_observation(self, obs)
        return obs, self.hooks.images(self)

    def decide(self, obs: dict, images: list) -> dict:
        """policy.decide, unchanged."""
        self.asked += 1
        answer = self.policy.decide(obs, images)
        self.human_reason = None
        return answer

    def apply(self, t: float, answer: dict) -> str | None:
        """Carry out his answer: the command through the task hooks, the ask schedule, then his speech under his own
        label. Returns None when the command was accepted, else why it was not."""
        hooks = self.hooks
        own = hooks.apply(self, t, answer)
        if own is not NotImplemented:
            return own
        cmd = answer.get("command")
        busy, blocked = bool(hooks.busy(self)), bool(hooks.blocked(self))
        wait_s = 0.0
        if cmd is None:
            kind, why = None, "Command rejected: " + str(answer.get("error") or "invalid response")
        else:
            kind = cmd.get("type")
            if kind != "inspect":
                self.own_stop = False
            if kind == "start_task":
                why = hooks.start(self, cmd)
            elif kind == "put_down":
                why = hooks.put_down(self, cmd)
            elif kind == "stop":
                why = hooks.stop(self, cmd)
                self.own_stop = why is None
            elif kind == "wait":
                wait_s = hooks.wait_seconds(self, cmd)
                why = hooks.wait(self, wait_s)
            elif kind == "inspect":
                why = hooks.inspect(self, cmd)
            else:
                why = hooks.continue_(self, cmd)
            self.schedule.after_command(self, t, kind, why is None, wait_s=wait_s, busy=busy, blocked=blocked)
        text, refused = hooks.speech(self, answer, why is None)
        if text and refused is None and self.say(text, t):
            hooks.said(self, text, t)
        return why

    def _emit(self, event: dict) -> dict:
        event = dict(event, seat=self.index) if self.seats > 1 else dict(event)
        self.events.append(event)
        self.hooks.event(self, event)
        return event

    def retract_step(self, t: float, pause_reason, path=None):
        """retract_rule: in the empty-hand retract after a give-up (or of a job already satisfied) the hold relaxes
        while the gap to the partner does not shrink and is forced after FORCE_RETRACT_S. Returns the hold to apply."""
        self.pause_reason = pause_reason
        if self.retract is None or not pause_reason:
            return pause_reason
        case = self.hooks.retract_case(self)
        if case is None:
            return pause_reason
        since = self.block_clock.since
        reason, forced = self.retract.step(
            t - self.t0, self.hooks.retract_key(self), pause_reason, bool(self.hooks.partner_only(self)),
            lambda: self.hooks.gap_shrinks(self, path),
            hold_s=None if since is None else (t - self.t0) - since,
        )  # fmt: skip
        if forced is not None:
            self._emit(dict(forced, after=case, task=self.hooks.stall_task(self)))
        self.pause_reason = reason
        return reason

    def block_step(self, t: float, pause_reason) -> str | None:
        """blocked_rule: paused DECIDE_AFTER_S he is asked once; a job paused GIVE_UP_AFTER_S in all is given up.
        Returns the clock's "decide" / "give_up" / None."""
        held, reason = self.hooks.held_by_partner(self, pause_reason)
        job = self.hooks.job(self)
        if self.partner_give_up and job is not None and job != self._gave_up_job:
            self.partner_give_up = False
        block = self.block_clock.update(t - self.t0, held, job, reason)
        if block == "decide":
            if self.wake_obstruction:
                self.schedule.woken(self, t, "obstruction")
            self._emit(dict(t=round(t - self.t0, 2), event="blocked_decide", reason=reason))
        elif block == "give_up":
            why = self.hooks.give_up_text(self, reason)
            if self.hooks.give_up(self, why) is not False:
                self.partner_give_up, self._gave_up_job = True, job
            self._emit(dict(t=round(t - self.t0, 2), event="blocked_give_up", reason=why, guard=reason))
        return block

    def stall_step(self, t: float, pause_reason) -> list[dict]:
        """own_stall: the exit after STALL_S of a stalled hold, then the hold ladder. A give-up the partner caused is
        never an own stall (``partner_give_up``, cleared when he holds nothing or a new job runs). A runner that ends
        its tick between the two (Fruit: an exit that started a skill) calls :meth:`exit_step` and
        :meth:`ladder_step` itself."""
        return [*self.exit_step(t, pause_reason), *self.ladder_step(t, pause_reason)]

    def exit_step(self, t: float, pause_reason) -> list[dict]:
        """The first half of :meth:`stall_step`: the own-stall exit."""
        out = []
        hooks = self.hooks
        if self.own_stall is not None:
            stalled, key, why = hooks.stall_state(self, pause_reason)
            if self.own_stall.update(t - self.t0, stalled, key):
                held, task = hooks.held(self), hooks.stall_task(self)
                text = stall_reason(hooks.stall_text(self, why))
                action, detail = hooks.stall_exit(self, text, why)
                if action == "none":
                    self.schedule.woken(self, t, "own_stall")
                else:
                    self.own_stop = False
                    self.schedule.held_until_done(self, t, "own_stall")
                row = self.own_stall.note(t - self.t0, task=task, held=held, reason=text, action=action, detail=detail)
                if self.ladder is not None:
                    self.ladder.exited(t - self.t0)
                out.append(self._emit(dict(event="own_stall_exit", **row)))
        return out

    def ladder_step(self, t: float, pause_reason) -> list[dict]:
        """The second half of :meth:`stall_step`: the hold ladder."""
        out = []
        hooks = self.hooks
        if self.ladder is not None:
            held = hooks.held(self)
            if not held:
                self.partner_give_up = False
            stalled = bool(hooks.ladder_stalled(self, pause_reason))
            row = ladder_step(self.ladder, t - self.t0, held, stalled, hooks.rungs(self), hooks.progress(self))
            if row is not None:
                if row["action"] == "none":
                    self.schedule.woken(self, t, "own_stall")
                else:
                    self.own_stop = False
                    self.schedule.held_until_done(self, t, "own_stall")
                out.append(self._emit(dict(event="own_stall_release", **row)))
        return out

    def rules_step(self, t: float, pause_reason, path=None) -> list[dict]:
        """One control tick of every rule, in Sandwich's order (hybrid_run.run): retract relief, block clock (decide,
        give-up), own-stall exit, hold ladder. The hold to apply after the relief is ``self.pause_reason``. A runner
        whose loop has these steps at different points calls :meth:`retract_step`, :meth:`block_step` and
        :meth:`stall_step` there instead. Returns this tick's events (also sent to ``hooks.event``)."""
        first = len(self.events)
        reason = self.retract_step(t, pause_reason, path)
        self.block_step(t, reason)
        self.stall_step(t, reason)
        return self.events[first:]

    def record(self, end_t: float | None = None) -> dict:
        """His episode.json records, in the shapes the runners write today: ``human_blocked`` (by "robot" or
        "partner"), ``human_own_stall`` (with ``release`` when the ladder is on), ``human_forced_retracts``."""
        end = None if end_t is None else float(end_t) - self.t0
        out = dict(human_blocked=self.block_clock.record(end, by="robot" if self.partner.kind == "robot" else "partner"))
        if self.own_stall is not None:
            out["human_own_stall"] = self.own_stall.record()
            if self.ladder is not None:
                out["human_own_stall"]["release"] = self.ladder.record()
        if self.retract is not None:
            out["human_forced_retracts"] = self.retract.record()
        return out


def two_seats(policies, executors, partners, hooks, *, own_stall: bool = True, ladder: bool = True,
              **options) -> list[PersonSeat]:  # fmt: skip
    """The Qwen H-H pair: seat 0 and seat 1 on one channel, each with the other as its PersonPartner and a retract
    relief that treats the other person as the robot is treated. Decision order between two idle persons (spec): both
    are asked on the same frozen state, the answers applied in seat order 0 then 1 (:func:`decide_together`).
    Each seat gets its own clocks (block clock, retract relief, own-stall clock, hold ladder): none is shared."""
    owned = {"block_clock", "retract", "seats", "label"} & set(options)
    if owned:
        raise TypeError(f"each seat owns its {sorted(owned)}: two_seats builds them per seat")
    return [
        PersonSeat(i, policies[i], executors[i], partners[i], hooks[i] if isinstance(hooks, (list, tuple)) else hooks,
                   seats=2, retract=RetractRelief(partner_kind="person"), own_stall=OwnStallClock() if own_stall else None,
                   ladder=HoldLadder() if ladder else None, **options)  # fmt: skip
        for i in range(2)
    ]


def decide_together(seats, t: float, due=None) -> list[tuple[PersonSeat, dict, str | None]]:
    """Ask every due seat on the same frozen simulation state (thinking is free), then apply the answers in seat order;
    each start is validated again by the task's engine at apply time (``hooks.start``), so the second seat cannot start
    what the first one just took. ``due``: {seat index: reason} when the runner already called :meth:`PersonSeat.due`."""
    asked = []
    for seat in sorted(seats, key=lambda s: s.index):
        reason = seat.due(t) if due is None else due.get(seat.index)
        if reason is None:
            continue
        seat.human_reason = reason
        obs, images = seat.observe(t)
        asked.append((seat, seat.decide(obs, images)))
    return [(seat, answer, seat.apply(t, answer)) for seat, answer in asked]


__all__ = [
    "OBSERVED_KEY", "PERSON_NOUN", "PERSON_STOPPED_NOTE", "ROBOT_NOUN", "ROBOT_STOPPED_NOTE", "IdleDelayAsk",
    "PartnerView", "PeriodicAsk", "PersonPartner", "PersonSeat", "RobotPartner", "SeatHooks", "decide_together",
    "site_hands", "two_seats",
]  # fmt: skip
