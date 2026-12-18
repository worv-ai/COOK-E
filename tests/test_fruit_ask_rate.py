"""A failed Fruit skill retries at the next idle boundary. Repeated failures release an empty held skewer."""

import importlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

from cooke.evaluation.own_stall import HoldLadder, OwnStallClock  # noqa: E402
from cooke.runtime.run_schedule import next_periodic  # noqa: E402
from cooke.tasks.fruit_skewer import own_stall as fruit_own_stall, seat as fruit_seat  # noqa: E402

FOUR = ["SkewerPiece_kiwi_2", "SkewerPiece_orange_2", "SkewerPiece_pineapple_2", "SkewerPiece_strawberry_2"]
FOREARM = ("stopped: pinch: forearm up from your side: right hand pose unreachable (the body or carried object would "
           "intersect a fixture). This motion was not executed. No feasible reach after 1 standing-pose plan")  # fmt: skip
WORDS = ["approach", "pinch", "lift", "turn", "line up", "push", "slide", "hold", "settle", "release", "withdraw",
         "reach", "grip", "aim", "tilt", "rest"]  # fmt: skip


def load(**env):
    for k in ("FRUIT_PERSON_FAIL_REPEAT", "FRUIT_PERSON_FAIL_GUARD"):
        os.environ.pop(k, None)
    os.environ.update(env)
    from cooke.tasks.fruit_skewer import qwen_person as fruit_skewer_qwen

    return importlib.reload(fruit_skewer_qwen)


def row(task, t, ok=False, dur=0.05, result=FOREARM):
    return dict(task=task, ok=ok, result=result, t_start=t, t_end=t + dur)


def test_at_once_failures_in_a_row_move_the_next_ask_to_the_idle_boundary():
    fq = load()
    rows = [row("PickSkewer_2", 90.0, ok=True, dur=9.0), row(FOUR[0], 99.6), row(FOUR[1], 100.3)]
    assert fq.failed_at_once(rows) == 2
    assert fq.ask_after_failure(rows, 100.35, 0.0, 0.6, 5.0) == 100.35 + 0.6
    rows.append(row(FOUR[2], 101.0))
    assert fq.failed_at_once(rows) == 3
    assert fq.ask_after_failure(rows, 101.05, 0.0, 0.6, 5.0) == 105.0
    rows.append(row(FOUR[3], 105.0, dur=4.0))
    assert fq.failed_at_once(rows) == 0
    assert fq.ask_after_failure(rows, 109.0, 0.0, 0.6, 5.0) == 109.6


def test_jobs_that_fail_at_once_each_for_a_new_reason_are_asked_at_most_every_5_s():
    fq = load(FRUIT_PERSON_FAIL_GUARD="2", FRUIT_PERSON_FAIL_REPEAT="3")
    rows, calls, t, k = [], 0, 0.0, 0
    resume = 0.0
    while t < 120.0:
        if t >= resume:
            calls += 1
            rows.append(row(f"SkewerPiece_{k}_2", t, result=f"stopped: {WORDS[k % len(WORDS)]} {'x' * k} unreachable"))
            k += 1
            resume = fq.ask_after_failure(rows, t + 0.05, 0.0, 0.6, 5.0)
        t = round(t + 0.05, 6)
    assert calls <= 3 + 120 / 5 + 1


class Person:
    """What the rule steps touch of a HybridPerson holding the empty skewer_2 (tests/test_fruit_stuck_serve_stall)."""

    def __init__(self, policy):
        self.data = SimpleNamespace(time=0.0)
        self.t_origin, self._resume_at, self.finished, self.running_task = 0.0, 0.0, False, None
        self.starts, self.logs, self.decisions, self.rows = [], [], [], []
        self.policy = policy
        human = SimpleNamespace(attached={"skewer_2": ("l", None, None)}, failed=None, serve_reach_failed=None,
                                _fail=lambda t, why: None)  # fmt: skip
        scene = SimpleNamespace(skewers={"skewer_2": 1}, on=lambda name: [])
        self.skills = SimpleNamespace(scene=scene, human=human, space=SimpleNamespace(reason=None, given_up_cur=None),
                                      current=None, running=lambda: self.running_task is not None, start=self.start,
                                      human_now=lambda: self.data.time, data=self.data)  # fmt: skip
        self.engine = SimpleNamespace(feasible=lambda: {})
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
        return False

    def log(self, text):
        self.logs.append(text)


def replay_recorded_run(fq, end=240.0):
    """From 97.8 s: at each ask he takes the next of the four jobs offered (as he alternated them), refused at once."""
    pol = fq.QwenFruitPolicy.__new__(fq.QwenFruitPolicy)
    pol.last_result, pol.fail_streak, pol.masked, pol.guard_note, pol.repeat_streak = None, None, {}, None, None
    pol.engine = SimpleNamespace(state=dict(skewers={"skewer_2": dict(where="held_person")}))
    pol.rows = []
    person = Person(pol)
    person._resume_at, t, calls, turn = 97.8, 97.8, 0, 0
    while t <= end:
        person.data.time = t
        if person.running_task in FOUR and t >= person.skills.current["t_start"] + 0.05 - 1e-9:
            person.rows.append(row(person.running_task, person.skills.current["t_start"]))
            person.running_task = person.skills.current = None
            pol.note_result(person.rows[-1])
            person._resume_at = fq.ask_after_failure(person.rows, t, 0.0, 0.6, 5.0)
        fruit_seat.rule_seat(person, t).block_step(t, None)
        if person.steps.own_stall_step(person, t) or person.steps.hold_ladder_step(person, t):
            if person.running_task == fruit_own_stall.TASK:
                return person, calls, t
        if person.running_task is None and t >= person._resume_at:
            calls += 1
            menu = [x for x in FOUR if pol.masked.get(x, -1.0) <= t]
            pol.rows.append(dict(t=t, running_skill=None, available=menu))
            if menu:
                person.start(menu[turn % len(menu)])
                turn += 1
            else:
                person._resume_at = next_periodic(t, 0.0, 5.0)
        t = round(t + 0.05, 6)
    return person, calls, None


def test_recorded_run_the_empty_skewer_is_laid_down_after_a_few_calls():
    fq = load(FRUIT_PERSON_FAIL_GUARD="2", FRUIT_PERSON_FAIL_REPEAT="3")
    person, calls, t = replay_recorded_run(fq)
    assert t is not None and t < 97.8 + 40.0, (t, calls)
    assert calls <= 12
    exit_row = [e for e in person.seat.own_stall.events if e["action"] == "put_down"]
    assert exit_row and exit_row[0]["held"] == ["skewer_2"]


def test_recorded_run_before_the_fixes_he_is_asked_every_0_65_s_and_never_exits():
    fq = load(FRUIT_PERSON_FAIL_GUARD="2", FRUIT_PERSON_FAIL_REPEAT="3")
    with mock.patch.object(fruit_seat.FruitHooks, "only_failed", lambda self, seat, offered: (False, False)), \
            mock.patch.object(fq.QwenFruitPolicy, "_cause_count", lambda self, name, r: None), \
            mock.patch.object(fq, "ask_after_failure", lambda rows, now, origin, pause, idle: now + pause):
        person, calls, t = replay_recorded_run(fq)
    assert t is None and calls > 150
    load()


def test_the_shared_rule_job_check_reads_his_offers_without_changing_them():
    """The shared re-ask rule: fruit_skewer.qwen_person.startable_now says whether a job he could start is offered
    now (feasible, his sticks, unexpired FAIL_GUARD masks), without pruning the masks; the live person asks the idle
    interval after his answer and the seated person has no 0.6 s after-job pause (person_seat.AFTER_SKILL_S)."""
    fq = load()
    feasible = {"PickSkewer_2": "", "PickSkewer_9": "", "SkewerPiece_kiwi_2": "your other hand is not free"}
    policy = SimpleNamespace(engine=SimpleNamespace(feasible=lambda: dict(feasible), profile={}), sticks=["2"],
                             masked={"PickSkewer_2": 12.0})  # fmt: skip
    state = dict(t=10.0, skewers={})
    assert not fq.startable_now(policy, state)
    assert policy.masked == {"PickSkewer_2": 12.0}
    assert fq.startable_now(policy, dict(state, t=12.0))
    policy.masked = {}
    assert fq.startable_now(policy, state)
    feasible["PickSkewer_2"] = "skewer_2 is held by the robot"
    assert not fq.startable_now(policy, state)
    live = (ROOT / "cooke/tasks/fruit_skewer/live_person.py").read_text()
    assert "next_periodic" not in live and live.count("now + IDLE_ASK_S") == 3
    hybrid = (ROOT / "scripts/run/fruit_skewer/episode.py").read_text()
    assert "pause = ps.AFTER_SKILL_S if seated else PAUSE_S" in hybrid and "next_periodic" not in hybrid
