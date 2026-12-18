"""Fruit on the person seat (tasks/fruit_skewer/seat.py): the rule steps of the H-R person are the runner's old ones.

The free rehearsal episode never pauses or stalls the person, so it cannot see these paths. Here the code HybridPerson
had before the port (frozen below: its give-up block, own_stall_step and hold_ladder_step) runs beside
the seat's block_step / stall_step with Fruit's hooks on the same scripted trace; clocks, records, starts, the ask
time and the log lines must be equal tick by tick. Then the same hooks with a person partner (the Qwen H-H wording)."""

from types import SimpleNamespace

import pytest

from cooke.human import person_seat as ps
from cooke.evaluation.blocked_rule import GIVE_UP_AFTER_S, BlockClock
from cooke.evaluation.own_stall import HoldLadder, OwnStallClock, ladder_step
from cooke.evaluation.own_stall import reason as stall_reason
from cooke.tasks.fruit_skewer import own_stall as fruit_own_stall, seat as fruit_seat
from cooke.tasks.fruit_skewer import qwen_person as fq


class Person:
    """What the rule steps touch of a HybridPerson, scripted per tick by ``script(person, t)``."""

    def __init__(self, refuse=(), complete=False):
        self.t = 0.0
        self.data = SimpleNamespace(time=0.0)
        self.t_origin = 0.0
        self.refuse, self.complete = set(refuse), complete
        self.failed, self.fails, self.starts, self.logs, self.decisions, self.rows = None, [], [], [], [], []
        self.finished, self.running_task, self._resume_at = False, None, 0.0
        self.policy = SimpleNamespace(rows=[], masked={"ServeSkewer_3": 99.0})
        human = SimpleNamespace(attached={}, failed=None, serve_reach_failed=None, _fail=self._fail)
        scene = SimpleNamespace(skewers={"skewer_3": 1}, on=lambda name: [])
        space = SimpleNamespace(reason=None, given_up_cur=None)
        self.skills = SimpleNamespace(scene=scene, human=human, space=space, current=None, running=lambda: self.running_task
                                      is not None, start=self.start, human_now=lambda: self.data.time)  # fmt: skip
        self.engine = SimpleNamespace(feasible=lambda: {"ServeSkewer_3": "" if self.complete else "not complete"})

    def _fail(self, t, why):
        self.skills.human.failed = why
        self.fails.append((round(t, 2), why))

    def start(self, task):
        self.starts.append((round(self.data.time, 2), task))
        if task in self.refuse:
            return f"{task} refused"
        self.running_task = task
        self.skills.current = dict(task=task)
        return None

    def held_complete(self, skewer):
        return self.complete

    def log(self, text):
        self.logs.append(text)


class Old:
    def __init__(self, person):
        self.person, self.block_clock, self.own_stall = person, BlockClock(), OwnStallClock()
        self.hold_ladder = HoldLadder(exits_before_release=2)

    def block(self, now):
        person, space = self.person, self.person.skills.space
        cur = person.skills.current
        job = (cur["task"], id(cur)) if cur is not None and cur["task"] not in ("Yield", "PutDownHeld") else None
        if self.block_clock.update(now - person.t_origin, bool(space.reason), job, space.reason) == "give_up":
            space.given_up_cur = cur
            if person.skills.human.failed is None:
                person.skills.human._fail(person.skills.human_now(), f"gave up after {GIVE_UP_AFTER_S:g} s: the "
                                       f"robot kept your way blocked ({space.reason})")  # fmt: skip

    def own_stall_step(self, now):
        from cooke.tasks.fruit_skewer import skills as fss

        person = self.person
        skills, pol = person.skills, person.policy
        held = fss.held_skewer(skills.scene, skills.human)
        rows = [r for r in getattr(pol, "rows", []) if r.get("running_skill") is None]
        offered = rows[-1].get("available") if rows else None
        last = person.rows[-1] if person.rows else None
        robot = last is not None and "the robot kept your way blocked" in str(last.get("result", ""))
        stalled = bool(
            held is not None and not skills.running() and not person.finished and offered == []
            and last is not None and not last.get("ok") and not robot
        )  # fmt: skip
        key = (held[0], len(skills.scene.on(held[0]))) if held is not None else None
        self._own_stall_view = (held, stalled)
        if not self.own_stall.update(now - person.t_origin, stalled, key):
            return False
        skewer = held[0]
        serve = "ServeSkewer_" + skewer.rsplit("_", 1)[1]
        text = stall_reason(f"held {skewer} for {self.own_stall.stall_s:g} s with no executable job "
                            f"(last: {last.get('task')}: {str(last.get('result', ''))[:120]})")  # fmt: skip
        started = False
        if person.engine.feasible().get(serve) == "" and person.held_complete(skewer):
            getattr(pol, "masked", {}).pop(serve, None)
            skills.human.serve_reach_failed = skewer
            person._resume_at = now
            action, detail = "retry_serve", dict(task=serve, fresh_stance="serve side step")
        else:
            why = skills.start(fruit_own_stall.TASK)
            started = why is None
            action, detail = ("put_down", None) if started else ("none", why)
            if started:
                person.decisions.append(dict(t=round(now, 2), task=fruit_own_stall.TASK, started=True, why="", auto=True))
            else:
                person._resume_at = now
        self.own_stall.note(now - person.t_origin, task=last.get("task"), held=[skewer], reason=text, action=action,
                            detail=detail)  # fmt: skip
        person.log(f"GR1 person: {text}: {action}" + (f" ({detail})" if isinstance(detail, str) else ""))
        self.hold_ladder.exited(now - person.t_origin)
        return started

    def hold_ladder_step(self, now):
        person = self.person
        held, stalled = getattr(self, "_own_stall_view", (None, False))
        progress = sum(1 for r in person.rows if r.get("ok"))
        started = []

        def release(_reason):
            why = person.skills.start(fruit_own_stall.TASK_RELEASE)
            if why is None:
                started.append(True)
                person.decisions.append(dict(t=round(now, 2), task=fruit_own_stall.TASK_RELEASE, started=True, why="",
                                          auto=True))  # fmt: skip
            else:
                person._resume_at = now
            return why

        event = ladder_step(self.hold_ladder, now - person.t_origin, [held[0]] if held else [], stalled, release, progress)
        if event is None:
            return False
        person.log(f"GR1 person: {event['reason']}: {event['action']}" + (f" ({event['detail']})" if event["detail"] else ""))
        return bool(started)

    def tick(self, now):
        self.block(now)
        if self.own_stall_step(now):
            return True
        return self.hold_ladder_step(now)

    def records(self):
        return dict(blocked=self.block_clock.record(self.person.data.time, by="robot"),
                    stall=dict(self.own_stall.record(), release=self.hold_ladder.record()))  # fmt: skip


class New:
    def __init__(self, person, partner=None):
        self.person = person
        from scripts.run.fruit_skewer.episode import HybridPerson

        self.steps = HybridPerson
        self.seat = person.seat = fruit_seat.seat_of(person, partner=partner)
        person.own_stall, person.hold_ladder = OwnStallClock(), HoldLadder(exits_before_release=2)

    def tick(self, now):
        person = self.person
        fruit_seat.rule_seat(person, now).block_step(now, person.skills.space.reason)
        if self.steps.own_stall_step(person, now):
            return True
        return self.steps.hold_ladder_step(person, now)

    def records(self):
        out = fruit_seat.rule_seat(self.person, self.person.data.time).record(self.person.data.time)
        return dict(blocked=out["human_blocked"], stall=out["human_own_stall"])


def blocked_then_stalled(person, t):
    """0-20 s: his SkewerPiece is held by the partner (given up at 15 s). 20 s on: he holds the skewer, his last skill
    failed for his own reason and nothing is offered (the exit at +15 s, then the ladder)."""
    if t == 0.0:
        person.running_task, person.skills.current = "SkewerPiece_kiwi_3", dict(task="SkewerPiece_kiwi_3")
        person.skills.human.attached = {"skewer_3": ("l", None, None)}
    person.skills.space.reason = "shared space: an arm is within 5 mm of his hand" if 2.0 <= t < 20.0 else None
    if t == 20.0:
        person.running_task = person.skills.current = None
        person.rows.append(dict(task="SkewerPiece_kiwi_3", ok=False, result="pinch: right hand pose unreachable"))
        person.policy.rows.append(dict(running_skill=None, available=[]))
    if person.running_task in (fruit_own_stall.TASK, fruit_own_stall.TASK_RELEASE) and t >= person.starts[-1][0] + 4.0:
        ok = person.running_task == fruit_own_stall.TASK_RELEASE
        person.rows.append(dict(task=person.running_task, ok=False, result="could not lay it down"))
        person.running_task = person.skills.current = None
        if ok:
            person.skills.human.attached = {}


CASES = dict(
    put_down_then_release=dict(),
    put_down_refused=dict(refuse={fruit_own_stall.TASK}),
    nothing_can_start=dict(refuse={fruit_own_stall.TASK, fruit_own_stall.TASK_RELEASE}),
    complete_skewer_serve_retry=dict(complete=True),
)


def run(side, person, seconds=140.0, dt=0.25):
    trace, t = [], 0.0
    while t <= seconds:
        person.data.time = t
        blocked_then_stalled(person, t)
        started = side.tick(t)
        trace.append((t, bool(started), person._resume_at, person.running_task, person.skills.human.failed))
        t = round(t + dt, 6)
    return trace


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_seats_rule_steps_are_the_runners_old_ones(case):
    old_person, new_person = Person(**CASES[case]), Person(**CASES[case])
    old, new = Old(old_person), New(new_person)
    assert run(old, old_person) == run(new, new_person)
    assert old.records() == new.records()
    for name in ("fails", "starts", "logs", "decisions", "rows"):
        assert getattr(old_person, name) == getattr(new_person, name), name
    assert old_person.policy.masked == new_person.policy.masked
    assert old_person.skills.human.serve_reach_failed == new_person.skills.human.serve_reach_failed
    assert old.records()["blocked"]["give_ups"] == 1 and old.records()["stall"]["attempts"] >= 1
    assert old_person.fails[0][1].startswith("gave up after 15 s: the robot kept your way blocked (shared space")


def test_a_partner_give_up_is_never_an_own_stall_whoever_the_partner_is():
    for partner, who in ((None, "the robot"), (ps.PersonPartner("person_1", lambda: {}), "the other person")):
        person = Person()
        new = New(person, partner)
        gave_up, stopped = fruit_seat.partner_marks(new.seat.partner)
        assert gave_up == f"{who} kept your way blocked"
        person.skills.human.attached = {"skewer_3": ("l", None, None)}
        person.rows.append(dict(task="SkewerPiece_kiwi_3", ok=False, result=f"gave up after 15 s: {gave_up} (shared space)"))
        person.policy.rows.append(dict(running_skill=None, available=[]))
        for k in range(200):
            person.data.time = k * 0.25
            new.tick(person.data.time)
        assert new.records()["stall"]["attempts"] == 0 and person.starts == []
        assert fq.robot_caused(person.rows[-1], (gave_up, stopped))
    assert fruit_seat.partner_marks(ps.RobotPartner(lambda: None)) == fq.ROBOT_CAUSED_RESULTS


def test_fruit_applies_its_answer_itself_and_two_persons_are_asked_before_either_acts():
    """SeatHooks.apply (the core's one addition for Fruit): decide_together observes and decides for both seats, then
    Fruit's own apply runs in seat order."""
    order = []

    class Hooks(ps.SeatHooks):
        def task_observation(self, seat, obs):
            order.append(("observe", seat.index))
            return obs

        def apply(self, seat, t, answer):
            order.append(("apply", seat.index))
            return None if seat.index == 0 else "refused"

    policy = SimpleNamespace(decide=lambda obs, images: dict(command=dict(type="start_task", task_id="PickSkewer_3")))
    partners = [ps.PersonPartner("person_1", lambda: {}), ps.PersonPartner("person_0", lambda: {})]
    seats = ps.two_seats([policy, policy], [None, None], partners, Hooks(), own_stall=False, ladder=False)
    out = ps.decide_together(seats, 1.0, {0: "idle", 1: "idle"})
    assert order == [("observe", 0), ("observe", 1), ("apply", 0), ("apply", 1)]
    assert [why for _, _, why in out] == [None, "refused"]
    assert ps.SeatHooks().apply(seats[0], 0.0, {}) is NotImplemented


def test_person_wording_leaves_the_h_r_text_alone_and_fixes_the_h_h_pronouns():
    from cooke.tasks.fruit_skewer import live_person as shh
    from cooke.human import human_policy as hp

    text = hp.ACTOR_CONTRACT + " together with a two-armed robot standing across the table."
    assert shh.person_wording(text) is text
    person = shh.person_wording(text, hp.OTHER_PERSON, "person_0")
    assert "robot" not in person.replace("robot_observed", "") and "two-armed" not in person
    assert "do not ask them to do task work; you may ask them to move out of your way" in person
    assert "Track the jobs they announce in" in person and "together with another person standing" in person
    assert shh.person_words(dict(robot_holds=["the robot's gripper"]), hp.OTHER_PERSON) == dict(robot_holds=["the other person's hand"])
    assert shh.person_words(dict(a="the robot")) == dict(a="the robot")


def test_two_persons_keep_the_guards_path_order_and_the_no_deeper_exception_is_for_the_partners_body():
    """fruit_skewer.pair_qwen.QwenPairWorld._pair_check: a hold by the partner's BODY may relax when the motion comes no
    closer (the H-R guard's exception); a hold by the partner's earlier PATH stays (in a probe, clearing it let both
    walk into the same place and stand still until the give-up)."""
    import sys
    from pathlib import Path

    here = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(here)]
    from scripts.run.fruit_skewer import pair_qwen as pq

    def world(blockers, deepens):
        w = object.__new__(pq.QwenPairWorld)
        w.d = SimpleNamespace(time=3.0)
        calls = []
        w.pair_guard = SimpleNamespace(reasons=lambda paths: ["hit", "hit"], blockers=blockers,
                                       deepens=lambda path, actor: calls.append(actor) or deepens)  # fmt: skip
        space = lambda: SimpleNamespace(retract_relief=None, given_up_cur=None)  # noqa: E731
        w.person_a = SimpleNamespace(skills=SimpleNamespace(space=space(), current=dict(task="x")))
        w.person_b = SimpleNamespace(skills=SimpleNamespace(space=space(), current=dict(task="y")))
        w._pair_proposals = lambda person, turned: [{}, {}]
        w._pair_check()
        return w.pair_reasons, calls

    assert world([{1}, set()], deepens=False) == ([None, "hit"], [0])
    assert world([{1}, {0}], deepens=True) == (["hit", "hit"], [0, 1])
    assert world([{1}, {0}], deepens=False) == ([None, None], [0, 1])


def test_his_own_lines_in_recent_dialogue_are_labelled_as_his():
    """H-R too: the row carries the channel's ``who``, so QwenHuman.user_text's speaker labels tell his own
    line from the robot's. Before, both read speaker "partner (robot)"."""
    from cooke.tasks.fruit_skewer import live_person as shh
    from cooke.human import human_policy as hp

    pol = SimpleNamespace(seat=SimpleNamespace(label="person", partner=ps.RobotPartner(lambda: None)), partner_noun="robot")
    rows = [shh.LiveFruitPolicy._line(pol, dict(id=k, t=float(k), who=who, text="hello"))
            for k, who in enumerate(("person", "robot"))]  # fmt: skip
    assert rows == [dict(speaker="you", t=0.0, text="hello", who="person"), dict(speaker="robot", t=1.0, text="hello", who="robot")]
    seen = hp._speaker_observation(dict(recent_dialogue=rows))["recent_dialogue"]
    assert [(r["speaker"], r["addressee"]) for r in seen] == [("self (human/person)", "partner (robot)"),
                                                              ("partner (robot)", "self (human/person)")]  # fmt: skip


def test_the_retract_relief_between_two_persons_runs_on_the_pair_guard_against_the_partners_body():
    """The whole chain of fruit_skewer.pair_qwen: _pair_check -> the person's fruit_skewer.person_space.Guard.retract_step -> his
    seat's RetractRelief(partner_kind="person") -> QwenPairWorld.gap_test (the pair guard, his index, the partner's
    geoms). A given-up job's withdrawal with only the skewer in hand goes on while the gap does not shrink and is
    forced 5 s after it began to be held; with a fruit piece in hand the hold stays. (No live probe reaches this: a
    Fruit job given up with empty hands ends where it is, fruit_skewer.skills.block, so there is no withdrawal; in 75
    H-R runs all 11 forced retracts were of a finished job, none after 112 give-ups.)"""
    import sys
    from pathlib import Path

    here = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(here)]
    from scripts.run.fruit_skewer import pair_qwen as pq

    from cooke.evaluation.retract_rule import FORCED_REASON, RetractRelief
    from cooke.tasks.fruit_skewer import person_space

    asked, shrinks = [], [False]
    w = object.__new__(pq.QwenPairWorld)
    w.d = SimpleNamespace(time=0.0)
    w.pair_guard = SimpleNamespace(
        reasons=lambda paths: [None, "shared space: person 0 is within 5 mm"], blockers=[set(), {0}],
        deepens=lambda path, actor: True, _actor_geoms=lambda k: [100 + k],
        robot_gap_shrinks=lambda path, actor, geoms: asked.append((actor, list(geoms))) or shrinks[0])  # fmt: skip
    w._pair_proposals = lambda person, turned: [{}, {}]
    persons = []
    for i in range(2):
        cur = dict(task="SkewerPiece_orange_6", info={}, track={})
        space = object.__new__(person_space.Guard)
        space.skills = SimpleNamespace(current=cur, human=SimpleNamespace(attached={"skewer_6": ("l",)}), scene=None,
                                       log=lambda text: None)  # fmt: skip
        space.retract_relief, space.given_up_cur, space.forced = RetractRelief(partner_kind="person"), cur, []
        space.guard, space.gap_shrinks = None, w.gap_test(i)
        persons.append(SimpleNamespace(skills=SimpleNamespace(space=space, current=cur)))
    w.person_a, w.person_b = persons
    space = persons[1].skills.space

    def tick(t):
        w.d.time = t
        w._pair_check()
        return w.pair_reasons[1]

    assert tick(0.0) is None and space.retract_relief.relaxed_ticks == 1
    assert asked == [(1, [100])]
    shrinks[0] = True
    held = [tick(0.5 * k) for k in range(1, 10)]
    assert all(held) and space.forced == []
    assert tick(5.0) is None and tick(5.5) is None
    assert [(e["reason"], e["after"], e["held_s"]) for e in space.forced] == [(FORCED_REASON, "give_up", 5.0)]
    assert space.retract_relief.record()["rule"]["partner_kind"] == "person"
    piece = persons[1].skills.space
    piece.retract_relief, piece.forced = RetractRelief(partner_kind="person"), []
    piece.skills.human.attached = {"skewer_6": ("l",), "orange_1": ("r",)}
    assert all(tick(10.0 + 0.5 * k) for k in range(20)) and piece.forced == []


def test_each_of_the_two_persons_samples_on_his_own_seed():
    """fruit_skewer.pair_qwen: seat 0 keeps the episode's seed, seat 1 gets + 1000 (the rule every task uses); each person's
    policy is built with it and episode.json records it under persons[label].seed."""
    import inspect
    import sys
    from pathlib import Path

    here = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(here)]
    from scripts.run.fruit_skewer import pair_qwen as pq

    assert [pq.seat_seed(8, i) for i in range(2)] == [8, 1008]
    assert pq.seat_seed(0, 1) == 1000 and pq.seat_seed(7, 0) == 7
    source = " ".join(inspect.getsource(pq.run).split())
    assert "seed=seat_seed(args.seed, i)," in source
    assert "sticks=getattr(pol, \"sticks\", None), seed=seat_seed(args.seed, i)," in source
    assert "seed=args.seed, n_people=2" in source
