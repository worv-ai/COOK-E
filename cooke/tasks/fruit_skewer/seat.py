"""Fruit Skewer on the one person interface (human/person_seat.py): its task hooks and its ask schedule.

What the seat owns for a Fruit person (singletons of fruit_skewer.episode.HybridPerson before): the time origin, the talk
cursor and label, the ask time (``next_ask``, HybridPerson's ``_resume_at``), the count of model turns, the block clock,
the retract relief (handed to his fruit_skewer.person_space.Guard, which runs it on the guard's own path), the own-stall clock
and the hold ladder, and what he sees of his partner (the robot in H-R, the other person in the Qwen H-H condition).

What stays Fruit's: WHEN he is asked (HybridPerson.update: the 0.6 s pause after a skill, the wait he chose, the 5 s
boundaries, the talk-only and the obstruction turns while a skill runs) and HOW his answer is carried out (HybridPerson.act
with LiveFruitPolicy's rows, through ``SeatHooks.apply``): the seat's own dispatch has no place for the timeline
and history rows Fruit writes between the answer and a start that may fail.

No MuJoCo import at module level (the hooks run on stubs in tests/test_fruit_seat.py).
"""

from __future__ import annotations

from cooke.evaluation.blocked_rule import GIVE_UP_AFTER_S
from cooke.human.person_seat import OBSERVED_KEY, PersonPartner, PersonSeat, RobotPartner, SeatHooks

GAVE_UP = "{who} kept your way blocked"
STOPPED = "you stopped it while {whose} was in your way"


def partner_marks(partner) -> tuple[str, str]:
    """The two result texts of a job the partner ended, in this partner's words (H-R: fruit_skewer.qwen_person.
    ROBOT_CAUSED_RESULTS, unchanged)."""
    who = partner.blocker_text()
    whose = "the robot's arm" if partner.kind == "robot" else who
    return GAVE_UP.format(who=who), STOPPED.format(whose=whose)


class FruitAsk:
    """Fruit's ask schedule object. The schedule itself is HybridPerson.update's; the seat keeps its clock (``next_ask``)
    and the rules wake him through it: an own-stall exit or a ladder rung that could start nothing asks him now."""

    idle_s = 5.0

    def asked(self, seat, t: float) -> None:
        return None

    def after_command(self, seat, t: float, kind, ok: bool, **_) -> None:
        return None

    def skill_ended(self, seat, t: float) -> None:
        return None

    def woken(self, seat, t: float, reason: str) -> None:
        if getattr(seat.hooks, "quiet", False):
            return
        seat.next_ask, seat.next_reason = t, reason

    def held_until_done(self, seat, t: float, reason: str) -> None:
        return None


class FruitHooks(SeatHooks):
    """``person``: the person's fruit_skewer.episode.HybridPerson (his executor, engine, rows); ``policy``: his
    LiveFruitPolicy (None for the reference person, who has no model). ``started``: an own-stall exit or a ladder
    rung started a skill this tick (HybridPerson.update then ends the tick, as before)."""

    def __init__(self, person=None, policy=None):
        self.person, self.policy = person, policy
        self.now = 0.0
        self.started = False
        self.view = (None, False, None)
        self.kept = None
        self.kept_exit = None
        self.quiet = False

    def task_observation(self, seat, obs: dict) -> dict:
        state, running = self.policy.asking
        return self.policy.observation(state, running, common=obs)

    def images(self, seat) -> list:
        return self.policy.views()

    def apply(self, seat, t: float, answer: dict):
        self.policy.deliver(t)
        if self.person is not None and self.person.deciding is not None:
            return self.person.act(answer.get("choice"))
        return None

    def job(self, seat):
        cur = self.person.skills.current
        return (cur["task"], id(cur)) if cur is not None and cur["task"] not in ("Yield", "PutDownHeld") else None

    def held_by_partner(self, seat, pause_reason):
        return bool(pause_reason), pause_reason

    def give_up_text(self, seat, reason) -> str:
        return f"gave up after {GIVE_UP_AFTER_S:g} s: {partner_marks(seat.partner)[0]} ({reason})"

    def give_up(self, seat, why: str):
        skills = self.person.skills
        skills.space.given_up_cur = skills.current
        if skills.human.failed is None:
            skills.human._fail(skills.human_now(), why)

    def partner_ended(self, seat, row) -> bool:
        """His last skill row was ended by the partner's block give-up (never an own stall)."""
        return row is not None and partner_marks(seat.partner)[0] in str(row.get("result", ""))

    def stall_state(self, seat, pause_reason):
        from cooke.tasks.fruit_skewer import skills as fss

        person = self.person
        skills = person.skills
        held = fss.held_skewer(skills.scene, skills.human)
        rows = [r for r in getattr(person.policy, "rows", []) if r.get("running_skill") is None]
        offered = rows[-1].get("available") if rows else None
        last = person.rows[-1] if person.rows else None
        holding = bool(held is not None and not person.finished and last is not None and not last.get("ok")
                       and not self.partner_ended(seat, last))  # fmt: skip
        stalled = holding and not skills.running() and offered == []
        retrying = False
        if holding and not stalled and offered:
            stalled, retrying = self.only_failed(seat, offered)
        if seat.own_stall is not None:
            seat.own_stall.hold_fire = retrying
        key = (held[0], len(skills.scene.on(held[0]))) if held is not None else None
        self.view = (held, stalled, last)
        if stalled and key is not None and key == self.kept_exit:
            key = (*key, "kept", self.now)
        return stalled, key, None

    def only_failed(self, seat, offered) -> tuple[bool, bool]:
        """(stalled, retrying): whether everything he is offered has already failed twice in this hold for one same
        reason each, his own (not the partner's): retrying it the same way changes nothing, so the hold is as stalled
        as an empty menu. A retry of one of them running now counts as stalled too (``retrying``: the own-stall clock
        then does not fire until it ends; a retry that works ends the stall, as a piece added changes the hold).

        Two paid H-R runs (ServeSkewer_3, 30 failures, 47-419 s; ServeSkewer_2 "no clear serving lane",
        29 failures, 181-430 s): a failed serve is masked at most SERVE_FAIL_MASK_S (10 s), so it came back every 10 s,
        the menu was never empty for the 15 s the own-stall clock needs, and the exit (a serve from the side step)
        never fired. "This hold": his rows since his last skill that worked (the pick of this skewer, a piece added)."""
        from cooke.tasks.fruit_skewer import qwen_person as fq

        marks = partner_marks(seat.partner)
        reasons: dict = {}
        for row in reversed(self.person.rows):
            if row.get("ok"):
                break
            if fq.robot_caused(row, marks):
                continue
            reasons.setdefault(row.get("task"), []).append(fq.reason_key(row.get("result")))
        failed = {t for t, why in reasons.items() if len(why) >= 2 and why[0] == why[1]}
        if not all(t in failed for t in offered):
            return False, False
        skills = self.person.skills
        if not skills.running():
            return True, False
        retrying = (skills.current or {}).get("task") in failed
        return retrying, retrying

    def held(self, seat) -> list[str]:
        return [self.view[0][0]] if self.view[0] else []

    def stall_task(self, seat):
        return (self.view[2] or {}).get("task")

    def stall_text(self, seat, why) -> str:
        last = self.view[2]
        return (f"held {self.view[0][0]} for {seat.own_stall.stall_s:g} s with no executable job "
                f"(last: {last.get('task')}: {str(last.get('result', ''))[:120]})")  # fmt: skip

    def stall_exit(self, seat, text: str, why):
        from cooke.tasks.fruit_skewer import own_stall as fruit_own_stall

        person, now = self.person, self.now
        skills, skewer = person.skills, self.view[0][0]
        serve = "ServeSkewer_" + skewer.rsplit("_", 1)[1]
        if person.engine.feasible().get(serve) == "" and person.held_complete(skewer):
            getattr(person.policy, "masked", {}).pop(serve, None)
            skills.human.serve_reach_failed = skewer
            seat.next_ask = now
            return "retry_serve", dict(task=serve, fresh_stance="serve side step")
        if self.loaded() is not None:
            self.kept_exit, self.quiet = self.loaded(), True
            return "none", "loaded skewer"
        refused = skills.start(fruit_own_stall.TASK)
        if refused is not None:
            seat.next_ask = now
            return "none", refused
        self.started = True
        person.decisions.append(dict(t=round(now, 2), task=fruit_own_stall.TASK, started=True, why="", auto=True))
        return "put_down", None

    def loaded(self):
        """(skewer, pieces on it) of the skewer he holds when it carries a piece, else None."""
        held = self.view[0]
        n = len(self.person.skills.scene.on(held[0])) if held else 0
        return (held[0], n) if n else None

    def ladder_stalled(self, seat, pause_reason) -> bool:
        return self.view[1] and not self.person.skills.running() and (self.kept is None or self.kept != self.loaded())

    def rungs(self, seat):
        from cooke.tasks.fruit_skewer import own_stall as fruit_own_stall

        def release(_reason):
            if self.loaded() is not None:
                self.kept, self.quiet = self.loaded(), True
                return "loaded skewer"
            person, now = self.person, self.now
            refused = person.skills.start(fruit_own_stall.TASK_RELEASE)
            if refused is None:
                self.started = True
                person.decisions.append(dict(t=round(now, 2), task=fruit_own_stall.TASK_RELEASE, started=True, why="",
                                          auto=True))  # fmt: skip
            else:
                seat.next_ask = now
            return refused

        return [("release", release)]

    def progress(self, seat):
        return sum(1 for r in self.person.rows if r.get("ok"))

    def event(self, seat, event: dict) -> None:
        kind, detail = event.get("event"), event.get("detail")
        if kind == "own_stall_exit" and detail == "loaded skewer":
            self.person.log(f"GR1 person: own stall: held {', '.join(event['held'])} for {seat.own_stall.stall_s:g} s with no "
                         "executable job: kept (a loaded skewer is never put down)")  # fmt: skip
        elif kind == "own_stall_exit":
            self.person.log(f"GR1 person: {event['reason']}: {event['action']}" + (f" ({detail})" if isinstance(detail, str) else ""))
        elif kind == "own_stall_release" and detail == "loaded skewer":
            self.person.log(f"GR1 person: own stall: held {', '.join(event['held'])} stalled for {event['stuck_s']:.0f} s: "
                         "kept (a loaded skewer is never let go of)")  # fmt: skip
        elif kind == "own_stall_release":
            self.person.log(f"GR1 person: {event['reason']}: {event['action']}" + (f" ({detail})" if detail else ""))


def seat_of(person=None, policy=None, *, index: int = 0, seats: int = 1, t0: float = 0.0, partner=None) -> PersonSeat:
    """A Fruit person's seat. Built with his HybridPerson (the reference person has one too: his block clock is the
    seat's) or, for a policy used without a runner (tests), with the policy alone; fruit_skewer.episode.run and the
    two-person host then set the policy, the partner and the clocks of the model person."""
    return PersonSeat(
        index, getattr(policy, "q", None), getattr(person, "skills", None), partner or RobotPartner(lambda: None),
        FruitHooks(person, policy), seats=seats, t0=t0, schedule=FruitAsk(), wake_message=False, wake_obstruction=False,
    )  # fmt: skip


def rule_seat(person, now: float) -> PersonSeat:
    """His seat, ready for one rule step at ``now``: the clocks run() gave the person under the runner's names
    (``own_stall``, ``hold_ladder``), his time origin and his ask time. For a HybridPerson the last two ARE the seat's;
    an object that only looks like one (a test's stub person with plain fields) gets a seat here."""
    seat = getattr(person, "seat", None)
    if seat is None:
        seat = person.seat = seat_of(person)
    seat.t0, seat.next_ask = person.t_origin, person._resume_at
    seat.own_stall, seat.ladder = getattr(person, "own_stall", None), getattr(person, "hold_ladder", None)
    seat.hooks.now, seat.hooks.started, seat.hooks.quiet = float(now), False, False
    return seat


__all__ = ["OBSERVED_KEY", "FruitAsk", "FruitHooks", "PersonPartner", "RobotPartner", "partner_marks", "rule_seat", "seat_of"]
