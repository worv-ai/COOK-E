"""The own-stall exit of the Fruit model person when the only jobs offered keep failing the same way (F2).

Two H-R runs (ServeSkewer_3, 30 failures 47-419 s; ServeSkewer_2 "no clear serving lane", 29
failures 176-430 s): a failed serve is masked at most 10 s, so it was offered again every 10 s and the own-stall clock
(15 s with nothing offered) never fired. The failure rows below are those runs' own times and results; the menu
follows the masks the two guards gave them. The rule steps are HybridPerson's (tasks/fruit_skewer/seat.py hooks)."""

from types import SimpleNamespace
from unittest import mock

from cooke.evaluation.own_stall import HoldLadder, OwnStallClock
from cooke.tasks.fruit_skewer import seat as fruit_seat

LIFT = ("stopped: lift it clear: left hand pose unreachable (the body or carried object would intersect a fixture). "
        "This motion was not executed.")  # fmt: skip
LANE = "stopped: no clear serving lane within a natural reach"
SERVE_FAILS = [(46.7, 46.8), (47.4, 47.4), (73.0, 73.1), (98.0, 98.1), (125.0, 125.1), (134.7, 134.8), (165.0, 165.1)]
KNOCK = "; KNOCKED: orange_2, pineapple_2, skewer_3, strawberry_3"
LANE_FAILS = [(176.33, 180.72), (181.33, 183.79), (184.4, 186.86), (199.51, 201.97, LANE + KNOCK), (202.58, 205.04),
              (211.67, 214.13), (226.78, 229.24), (232.86, 235.32), (235.93, 238.39)]  # fmt: skip


class Person:
    """What the rule steps touch of a HybridPerson: he holds ``skewer`` with ``pieces`` on it."""

    def __init__(self, task, pieces=3, complete=True):
        self.task, self.complete = task, complete
        self.data = SimpleNamespace(time=0.0)
        self.t_origin, self._resume_at = 0.0, 0.0
        self.finished, self.running_task = False, None
        self.starts, self.logs, self.decisions, self.rows = [], [], [], []
        self.policy = SimpleNamespace(rows=[], masked={})
        skewer = "skewer_" + task.rsplit("_", 1)[1]
        human = SimpleNamespace(attached={skewer: ("l", None, None)}, failed=None, serve_reach_failed=None,
                                _fail=lambda t, why: None)  # fmt: skip
        scene = SimpleNamespace(skewers={skewer: 1}, on=lambda name: ["piece"] * pieces)
        self.skills = SimpleNamespace(scene=scene, human=human, space=SimpleNamespace(reason=None, given_up_cur=None),
                                      current=None, running=lambda: self.running_task is not None, start=self.start,
                                      human_now=lambda: self.data.time, data=self.data)  # fmt: skip
        self.engine = SimpleNamespace(feasible=lambda: {task: "" if complete else "not complete"})
        from scripts.run.fruit_skewer.episode import HybridPerson

        self.steps = HybridPerson
        self.seat = fruit_seat.seat_of(self)
        self.own_stall, self.hold_ladder = OwnStallClock(), HoldLadder(exits_before_release=2)

    def start(self, task):
        self.starts.append((round(self.data.time, 2), task))
        self.running_task = task
        self.skills.current = dict(task=task, t_start=self.data.time)
        return None

    def held_complete(self, skewer):
        return self.complete

    def log(self, text):
        self.logs.append(text)

    def offer(self, t, tasks):
        self.policy.rows.append(dict(t=t, running_skill=None, available=list(tasks)))

    def tick(self, now):
        self.data.time = now
        fruit_seat.rule_seat(self, now).block_step(now, None)
        if self.steps.own_stall_step(self, now):
            return
        self.steps.hold_ladder_step(self, now)


def replay(person, failures, result, mask_after, start, end, dt=0.05, mask_s=10.0):
    """His recorded failures of ``person.task`` (each a decision offering it, the run, the row), the menu empty for
    ``mask_s`` after every ``mask_after``-th failure (the guards' masks), offered again otherwise."""
    t, i, masked_until = start, 0, -1.0
    person.offer(start, [person.task])
    while t <= end:
        if i < len(failures) and person.running_task is None and t >= failures[i][0] - 1e-9:
            person.offer(t, [person.task])
            person.start(person.task)
        if person.running_task == person.task and t >= failures[i][1] - 1e-9:
            person.running_task = person.skills.current = None
            text = failures[i][2] if len(failures[i]) > 2 else result
            person.rows.append(dict(task=person.task, ok=False, result=text, t_start=failures[i][0], t_end=failures[i][1]))
            i += 1
            if i % mask_after == 0:
                masked_until = t + mask_s
            person.offer(t, [] if masked_until > t else [person.task])
        elif person.running_task is None and masked_until <= t and person.policy.rows[-1]["available"] == []:
            person.offer(t, [person.task])
        person.tick(t)
        t = round(t + dt, 6)
    return person


def first_exit(person):
    rows = [e for e in person.seat.own_stall.events if e.get("action") not in (None, "none")]
    return rows[0] if rows else None


def test_recorded_run_the_serve_retry_exit_fires_15_s_after_the_second_failure():
    person = replay(Person("ServeSkewer_3"), SERVE_FAILS, LIFT, mask_after=2, start=46.0, end=170.0)
    row = first_exit(person)
    assert row is not None and row["action"] == "retry_serve"
    assert abs(row["t"] - (47.4 + 15.0)) < 0.2
    assert row["detail"] == dict(task="ServeSkewer_3", fresh_stance="serve side step")
    assert person.skills.human.serve_reach_failed == "skewer_3"


def test_recorded_run_serve_retry_before_it_never_fired():
    with mock.patch.object(fruit_seat.FruitHooks, "only_failed", lambda self, seat, offered: (False, False)):
        person = replay(Person("ServeSkewer_3"), SERVE_FAILS, LIFT, mask_after=2, start=46.0, end=170.0)
    assert first_exit(person) is None and person.seat.own_stall.events == []


def test_recorded_run_slow_retries_count_and_the_exit_waits_for_the_retry_to_end():
    person = replay(Person("ServeSkewer_2"), LANE_FAILS, LANE, mask_after=3, start=176.0, end=240.0)
    assert abs(person.seat.own_stall.events[1]["t"] - 214.13) < 0.06
    row = first_exit(person)
    assert row is not None and row["action"] == "retry_serve"
    assert abs(row["t"] - (183.79 + 15.0)) < 0.1
    for start, end, *_ in LANE_FAILS:
        assert not start < row["t"] < end
    with mock.patch.object(fruit_seat.FruitHooks, "only_failed", lambda self, seat, offered: (False, False)):
        before = replay(Person("ServeSkewer_2"), LANE_FAILS, LANE, mask_after=3, start=176.0, end=240.0)
    assert first_exit(before) is None


def test_a_retry_running_when_it_is_due_delays_the_exit_to_its_end():
    failures = [(10.0, 10.1), (11.0, 11.1), (25.0, 30.0)]
    person = replay(Person("ServeSkewer_3"), failures, LIFT, mask_after=99, start=9.0, end=40.0)
    row = first_exit(person)
    assert row is not None and abs(row["t"] - 30.0) < 0.06


def test_one_failure_two_reasons_or_the_robots_block_leave_it_as_before():
    blocked = "stopped: gave up after 15 s: the robot kept your way blocked (shared space)"
    cases = {
        "one failure": [(10.0, 10.1, LIFT)],
        "two reasons": [(10.0, 10.1, LIFT), (11.0, 11.1, LANE)],
        "the robot's block": [(10.0, 10.1, LIFT), (11.0, 26.0, blocked)],
    }
    for name, failures in cases.items():
        person = Person("ServeSkewer_3")
        t, i = 9.0, 0
        person.offer(t, [person.task])
        while t <= 80.0:
            if i < len(failures) and person.running_task is None and t >= failures[i][0] - 1e-9:
                person.offer(t, [person.task])
                person.start(person.task)
            if person.running_task and t >= failures[i][1] - 1e-9:
                person.running_task = person.skills.current = None
                person.rows.append(dict(task=person.task, ok=False, result=failures[i][2], t_start=failures[i][0],
                                     t_end=failures[i][1]))  # fmt: skip
                i += 1
                person.offer(t, [person.task])
            person.tick(t)
            t = round(t + 0.05, 6)
        assert person.seat.own_stall.events == [], name


def test_a_loaded_skewer_is_still_never_put_down():
    person = Person("SkewerPiece_kiwi_3", complete=False)
    replay(person, [(10.0, 10.1), (11.0, 11.1)], "stopped: pinch: forearm up: right hand pose unreachable",
           mask_after=99, start=9.0, end=40.0)
    rows = person.seat.own_stall.events
    assert rows and rows[0]["action"] == "none" and rows[0]["detail"] == "loaded skewer"
    assert abs(rows[0]["t"] - 26.1) < 0.06
    assert len(person.starts) == 2
