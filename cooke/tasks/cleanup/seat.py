"""Kitchen Cleanup's adapter of the unified model person (human/person_seat.py: PersonSeat, PartnerView).

The H-R runner (scripts/run/cleanup/cleanup_collab.py) has ONE seat with the robot as its partner; the Qwen H-H
runner (cleanup_pair_qwen.py) has two, each with the other person as its partner. What a person owns alone lives in his
seat: when he is asked next (:class:`CleanupAsk`), his talk cursor and the partner lines not yet shown to him, the
block clock, the retract relief, the own-stall clock and the hold ladder. The rules run through the seat
(``block_step``, ``stall_step``, ``record``) with the hooks below (:class:`CleanupSeatHooks`).

What Cleanup keeps as it is (it does not fit the seat's ``due / observe / decide / apply``): the person's model is
called inside the State Engine's assignment (CleanupAgent.decide -> the selector -> QwenHuman.decide), which offers the
executable jobs, asks and starts in one call; the runner polls it while he is idle. The retract relief is applied
inside PersonSpaceGuard.step (between the guard's reasons and the no-deeper rule), so the seat's relief object is
handed to the guard instead of ``retract_step``.

The own-stall exit and hold ladder (evaluation/own_stall.py; Cleanup had none before the seat): a Cleanup job that
stops with something in hand ends at once and the runner's recovery puts the thing down (Recover_<item>, then the hand
opening where it is), so a stalled hold is an IDLE person with something in his hand and no job he can start. After
STALL_S of that the exit is Cleanup's own put-down (CleanupSkills.recover: a tool goes home, anything else onto the
free worktop nearest the hand); when that did not free the hand, the ladder's one rung opens the hand where it is
(CleanupSkills.drop). The guard's hold (the partner's body) is never an own stall. Only the model person has it.

No MuJoCo import: everything is read through the runner's person side (``host``).
"""

from __future__ import annotations

from cooke.human import person_seat as ps
from cooke.evaluation.blocked_rule import BlockClock
from cooke.evaluation.own_stall import HoldLadder, OwnStallClock
from cooke.evaluation.retract_rule import RetractRelief
from cooke.runtime.run_spec import human_setting

POLL_S = 0.25
BLOCKED_S = float(human_setting("idle_interval_s"))
ROBOT_ARM = "the robot's arm"
SHARED_SPACE = "shared space:"
NO_JOB = "no job you can start while you hold it"
RUNG_RELEASE = "release"
ENGINE_ACTORS = ("person", "partner")


class CleanupAsk(ps.PeriodicAsk):
    """Cleanup's ask schedule, on two timers as the runner had them (Collab.next_decide, Collab.next_blocked_ask).

    ``seat.next_ask``: an idle person. His agent is polled every ``idle_s`` (it offers the executable jobs and calls
    his model only with something to choose or to answer); after a wait he chose, when it has elapsed; a partner's line
    wakes him at once. ``next_blocked``: a person the guard holds in a running job is asked DECIDE_AFTER_S into the
    pause (the block clock's "decide"), then every ``blocked_s`` or after the wait he chose when that is longer. Two
    timers because the idle poll is due the moment the job ends, whatever the blocked turn chose."""

    def __init__(self, idle_s: float = POLL_S, blocked_s: float = BLOCKED_S):
        super().__init__(idle_s)
        self.blocked_s = float(blocked_s)
        self.next_blocked = 0.0

    def periodic(self, seat, t: float) -> float:
        return t + self.idle_s

    def asked(self, seat, t: float) -> None:
        seat.next_ask = t + self.idle_s

    def waited(self, seat, t: float, wait_s: float) -> None:
        seat.next_ask = t + wait_s

    def heard(self, seat, t: float) -> None:
        seat.next_ask = min(seat.next_ask, t)

    def woken(self, seat, t: float, reason: str) -> None:
        if reason == "obstruction":
            self.next_blocked = t
        else:
            seat.next_ask = min(seat.next_ask, t)

    def held_until_done(self, seat, t: float, reason: str) -> None:
        return None

    def blocked_due(self, seat, t: float) -> bool:
        return t >= self.next_blocked and seat.block_clock.paused_for >= seat.block_clock.decide_after_s

    def blocked_asked(self, seat, t: float, wait_s: float = 0.0) -> None:
        self.next_blocked = t + max(self.blocked_s, float(wait_s or 0.0))


class CleanupSeatHooks(ps.SeatHooks):
    """``host``: the runner's person side (Collab, or cleanup_pair_qwen.PairPerson). Read from it: ``space`` (his
    PersonSpaceGuard), ``clock`` (his task clock), ``open_jobs`` (whether his last idle decision had a job to start),
    ``agent``; called on it: ``own_put_down()``, ``own_release()``, ``stall_event(event)``."""

    def __init__(self, host):
        self.host = host

    def busy(self, seat) -> bool:
        return getattr(seat.executor, "current", None) is not None

    def job(self, seat):
        """(task, t_start); None for a recovery, which waits the arm out (PersonSpaceGuard's push-through) and gives
        nothing up."""
        cur = getattr(seat.executor, "current", None)
        if cur is None or str(cur["task"]).startswith("Recover_"):
            return None
        return (cur["task"], cur["t_start"])

    def held_by_partner(self, seat, pause_reason):
        return bool(pause_reason), pause_reason

    def give_up_text(self, seat, reason) -> str:
        return (f"shared space: {seat.partner.blocker_text()} kept your way blocked for "
                f"{seat.block_clock.give_up_after_s:g} s ({reason})")  # fmt: skip

    def give_up(self, seat, why: str):
        skills, space = seat.executor, self.host.space
        if skills.human.failed is not None:
            return False
        space.stats["give_ups"] += 1
        space.events.append(dict(t=round(seat.block_clock.last, 2), yielding="gave_up", task=skills.current["task"],
                                 reason=seat.pause_reason))  # fmt: skip
        skills.human.block(why, self.host.clock)
        return None

    def held(self, seat) -> list[str]:
        return sorted(getattr(seat.executor.human, "attached", None) or [])

    def stall_task(self, seat):
        cur = getattr(seat.executor, "current", None)
        return cur["task"] if cur else None

    def stall_state(self, seat, pause_reason):
        """(stalled, key, why); attribute reads only (called every control tick). Stalled: he holds something, the
        partner's body is not what holds him, and either he is idle with no job he can start (his last decision
        offered none), or his running job is blocked or failed by his own executor (Cleanup ends such a job on the
        next tick, so that case lasts a tick)."""
        skills = seat.executor
        h = skills.human
        if not h.attached or pause_reason:
            return False, None, None
        if any(str(text or "").startswith(SHARED_SPACE) for text in (h.blocked_reason, h.failed)):
            return False, None, None
        held, cur = tuple(sorted(h.attached)), skills.current
        if cur is not None:
            why = h.blocked_reason or h.failed
            if not why:
                return False, None, None
            return True, ((cur["task"], cur["t_start"]), held), str(why)
        if self.host.open_jobs is not False:
            return False, None, None
        return True, ("idle", held), NO_JOB

    def stall_exit(self, seat, text: str, why):
        skills, held = seat.executor, self.held(seat)
        if skills.current is not None:
            skills.human.block(text, self.host.clock)
            return "end_job", dict(task=skills.current["task"], items=held)
        refused = self.host.own_put_down()
        if refused is not None:
            return "none", refused
        return "put_down", dict(items=held, recovery=self.stall_task(seat))

    def rungs(self, seat):
        """One rung: the hand opens where it is. Cleanup's put-down has one spot per item (set_down_spot, a tool's
        home), so there is no "next destination" rung as on Canapé."""
        return [(RUNG_RELEASE, lambda reason: self.host.own_release())]

    def progress(self, seat):
        return getattr(getattr(self.host, "agent", None), "done_count", None)

    def event(self, seat, event: dict) -> None:
        if str(event.get("event", "")).startswith("own_stall"):
            self.host.stall_event(event)


class BodyPartner(ps.PersonPartner):
    """The other model person in the keys Cleanup's person reads of the robot (Collab.robot_activity's ``robot_view``:
    ``left`` / ``right`` what each hand holds, ``moving``, ``hands`` with position and velocity), and the stop notice
    once he has finished for good. ``view``: () -> that dict, kept per tick by his own side."""

    def __init__(self, label: str, view, geoms=(), stopped=lambda: False):
        super().__init__(label, hands=lambda: {}, geoms=geoms, stopped=stopped)
        self._view = view

    def observed(self, t: float | None = None) -> dict:
        out = dict(self._view() or {})
        if self.stopped():
            out.update(active=False, note=ps.PERSON_STOPPED_NOTE)
        return out


def in_the_way(partner) -> str:
    """The blocked turn's note when the guard gave no reason (Collab.blocked_decide)."""
    return "its arm is in your way" if partner.kind == "robot" else "they are in your way"


def model_person(seat, on: bool = True):
    """The own-stall exit and hold ladder: the model person only (the State Engine person never has them)."""
    seat.own_stall, seat.ladder = (OwnStallClock(), HoldLadder()) if on else (None, None)
    return seat


def robot_seat(host, idle_s: float = POLL_S, blocked_s: float = BLOCKED_S):
    """The H-R person's seat: label "person", the robot as his partner (what he sees of it is the runner's
    ``robot_view``, its geoms the guard's ``robot_geoms``, stopped once it is frozen). Episode time: ``t0`` is 0 and
    the runner passes its ``t``. The executor, the policy and the retract relief are set by the runner's setup."""
    partner = ps.RobotPartner(observed=lambda: host.robot_view, geoms=lambda: host.robot_geoms,
                              stopped=host.robot_frozen, blocker=ROBOT_ARM)  # fmt: skip
    return ps.PersonSeat(0, None, None, partner, CleanupSeatHooks(host), t0=0.0,
                         schedule=CleanupAsk(idle_s, blocked_s), block_clock=BlockClock())  # fmt: skip


def person_seat(host, index: int, partner, talk=None, idle_s: float = POLL_S, blocked_s: float = BLOCKED_S):
    """One of the two Qwen H-H seats: label "person_<index>", the other person as his partner, the retract relief that
    treats him as the robot is treated, his own block clock, own-stall clock and hold ladder."""
    seat = ps.PersonSeat(index, None, None, partner, CleanupSeatHooks(host), seats=2, talk=talk, t0=0.0,
                         schedule=CleanupAsk(idle_s, blocked_s), block_clock=BlockClock(),
                         retract=RetractRelief(partner_kind="person"))  # fmt: skip
    return model_person(seat)


__all__ = ["BLOCKED_S", "ENGINE_ACTORS", "NO_JOB", "POLL_S", "ROBOT_ARM", "BodyPartner", "CleanupAsk",
           "CleanupSeatHooks", "in_the_way", "model_person", "person_seat", "robot_seat"]  # fmt: skip
