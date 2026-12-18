"""The H+R own-stall exit (evaluation/own_stall.py): a person holding an item whose own job stalls gets a
way out after STALL_S, on a clock separate from the robot-blocked rule. No scene, no model call (stubs only)."""

import inspect
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

from cooke.evaluation import own_stall  # noqa: E402
from cooke.evaluation.blocked_rule import BlockClock  # noqa: E402


def run_clock(clock, seconds, stalled=True, key="k", t0=0.0, dt=0.01):
    fired = []
    for k in range(int(round(seconds / dt)) + 1):
        t = t0 + k * dt
        if clock.update(t, stalled, key):
            fired.append(round(t, 2))
    return fired


class OwnStallClockTest(unittest.TestCase):
    def test_fires_after_stall_s_and_rearms(self):
        clock = own_stall.OwnStallClock()
        self.assertEqual(clock.stall_s, 15.0)
        self.assertEqual(run_clock(clock, 31.0), [15.0, 30.0])

    def test_a_break_or_a_new_job_restarts_it(self):
        clock = own_stall.OwnStallClock()
        self.assertEqual(run_clock(clock, 14.0), [])
        self.assertFalse(clock.update(14.01, False, "k"))
        self.assertEqual(run_clock(clock, 14.0, t0=14.02), [])
        self.assertEqual(run_clock(clock, 14.0, key="other", t0=28.03), [])

    def test_record_and_reason_are_its_own(self):
        clock = own_stall.OwnStallClock()
        run_clock(clock, 16.0)
        clock.note(15.0, task="ToastBread_brown", held=["bread_3"], action="put_down",
                   reason=own_stall.reason("held bread_3"))  # fmt: skip
        rec = clock.record()
        self.assertEqual(rec["exits"], 1)
        self.assertTrue(rec["events"][0]["reason"].startswith("own stall: "))
        self.assertEqual(own_stall.reason("own stall: x"), "own stall: x")
        self.assertNotIn("paused_s", rec)


class SandwichRunnerTest(unittest.TestCase):
    """hybrid_run.Episode's own-stall hooks behind the person's seat (PersonSeat.stall_step), on a stub episode."""

    @classmethod
    def setUpClass(cls):
        from scripts.run import hybrid_run

        cls.hr = hybrid_run

    def episode(self, *, blocked="down into the slot: right hand pose unreachable", frames=(), offer=True):
        runner = SimpleNamespace(attached={"bread_3": ("r", None, None)}, blocked_reason=blocked, failed=None,
                                 frames=list(frames))  # fmt: skip
        calls = []

        def put_down(dest, walk=False):
            calls.append((dest, walk))
            return None

        offers = dict(item="bread_3", destinations=[
            dict(on="cutting_board_robot", role="partner board", command_destination="cutting_board_robot"),
            dict(on="cutting_board_human", role="your board", command_destination="cutting_board_human",
                 walk_home=True)]) if offer else None  # fmt: skip
        skills = SimpleNamespace(
            human=runner, current=dict(task="ToastBread_brown", execution_id="e1"), pnp_replay=None,
            pending_pnp_fallback=None, dependency_wait=lambda: None, phase=lambda: "BLOCKED", put_down=put_down,
            put_down_offer=lambda walk=False: offers if walk else None,
        )  # fmt: skip
        recorder = SimpleNamespace(events=[])
        recorder.event = lambda kind, time_s, **kw: recorder.events.append((kind, kw))
        timeline = SimpleNamespace(write=lambda s: None, flush=lambda: None)
        from tests.sandwich_seat_stub import stub_episode

        ep, p = stub_episode(self.hr, skills, recorder=recorder, timeline=timeline, own_stall=own_stall.OwnStallClock(),
                             block_clock=BlockClock())  # fmt: skip
        p.protocol = SimpleNamespace(clearance_blocked=False)
        p.paused, p.seat.own_stop, p.seat.next_ask, p.seat.next_reason = True, True, 0.0, None
        return ep, calls

    def step(self, ep, seconds, space=None):
        for k in range(int(round(seconds / 0.01)) + 1):
            ep.data.time = k * 0.01
            ep.seat.stall_step(k * 0.01, space)

    def test_own_hold_puts_the_slice_down_with_a_walk(self):
        ep, calls = self.episode()
        self.step(ep, 15.0)
        self.assertEqual(calls, [("cutting_board_human", True)])
        self.assertFalse(ep.seat.own_stop)
        kind, event = ep.recorder.events[0]
        self.assertEqual(kind, "own_stall_exit")
        self.assertEqual(event["action"], "put_down")
        self.assertTrue(event["reason"].startswith("own stall: held bread_3 for 15 s in ToastBread_brown"))
        self.assertEqual(ep.seat.block_clock.give_ups, 0)
        self.assertEqual(ep.seat.block_clock.pauses, 0)

    def test_robot_caused_pause_or_moving_never_counts(self):
        ep, calls = self.episode()
        self.step(ep, 20.0, space="shared space: yam_left_link6")
        self.assertEqual(calls, [])
        ep, calls = self.episode(blocked=None, frames=[1, 2, 3])
        ep.person.paused, ep.seat.own_stop = False, False
        self.step(ep, 20.0)
        self.assertEqual(calls, [])

    def test_empty_hands_never_count(self):
        ep, calls = self.episode()
        ep.skills.human.attached = {}
        self.step(ep, 20.0)
        self.assertEqual(calls, [])

    def test_no_spot_asks_him_again(self):
        ep, calls = self.episode(offer=False)
        self.step(ep, 15.0)
        self.assertEqual(calls, [])
        self.assertEqual(ep.recorder.events[0][1]["action"], "none")
        self.assertEqual(ep.seat.next_reason, "own_stall")

    def test_the_runner_enables_it_for_the_model_person_only(self):
        source = inspect.getsource(self.hr.Episode.make_seats)
        self.assertIn("if not self.args.human_recipe_engine:", source)
        tick = inspect.getsource(self.hr.Episode.person_tick)
        self.assertIn("p.seat.stall_step(now, space_reason)", tick)
        self.assertNotIn("own_stall", inspect.getsource(self.hr.robot_block))


class SandwichPutDownPreviewTest(unittest.TestCase):
    """The own-stall put-down preview releases the failed move's wrist command (an Astra probe, seed 205: the slot's
    rotation made every board reach unreachable) and may walk home; the default preview is unchanged."""

    def preview(self, **kw):
        from cooke.human import human_skills as sk
        from cooke.human import skill_phases

        seen = {}
        nat = SimpleNamespace(home=np.array([0.0, 0.7, -1.57]), stance=lambda: np.array([-0.37, 0.63, -1.68, 0.96]),
                              stance_ok=lambda g: True)  # fmt: skip
        hh = SimpleNamespace(natural=nat, wrist_rotation={"l": None, "r": np.eye(3)}, extra_rot={"l": None, "r": None},
                             step_toward=False, stance_goal=None)  # fmt: skip

        def preview_reach(step, prepare=None):
            if prepare is not None:
                prepare(hh)
            seen.update(wrist=hh.wrist_rotation["r"], goal=hh.stance_goal, step=hh.step_toward)
            return True

        ex = object.__new__(sk.HumanTaskExecutor)
        ex.human = SimpleNamespace(natural=nat, preview_reach=preview_reach)
        ex.scene = SimpleNamespace(items={"bread_3": dict(kind="bread")}, top=lambda n: 0.0)
        with mock.patch.object(skill_phases, "to_point", lambda point, side: point):
            self.assertTrue(sk.HumanTaskExecutor.parking_reachable(ex, "bread_3", "cutting_board", np.zeros(2), **kw))
        return seen

    def test_default_keeps_the_wrist_command(self):
        seen = self.preview()
        self.assertIsNotNone(seen["wrist"])
        self.assertIsNone(seen["goal"])

    def test_free_wrist_and_walk(self):
        seen = self.preview(free_wrist=True)
        self.assertIsNone(seen["wrist"])
        self.assertIsNone(seen["goal"])
        seen = self.preview(walk=True, free_wrist=True)
        self.assertIsNone(seen["wrist"])
        self.assertTrue(np.allclose(seen["goal"], [0.0, 0.7, -1.57, 0.96]))
        self.assertTrue(self.preview(step=True, free_wrist=True)["step"])


class FruitServeMaskTest(unittest.TestCase):
    def test_a_failed_serve_is_masked_ten_seconds(self):
        from cooke.tasks.fruit_skewer import qwen_person as fq

        pol = object.__new__(fq.QwenFruitPolicy)
        pol.repeat_streak, pol.masked, pol.guard_note = None, {}, None
        fail = dict(task="ServeSkewer_4", ok=False, t_start=284.1, t_end=288.4,
                    result="stopped: no clear serving lane within a natural reach")  # fmt: skip
        with mock.patch.object(fq, "FAIL_REPEAT", 3):
            for _ in range(3):
                pol.note_repeat(fail)
            self.assertAlmostEqual(pol.masked["ServeSkewer_4"], 288.4 + 10.0)
            self.assertIn("next 10 s", pol.guard_note)
            other = dict(fail, task="TakeOffTop_4")
            for _ in range(3):
                pol.note_repeat(other)
        self.assertAlmostEqual(pol.masked["TakeOffTop_4"], 288.4 + fq.FAIL_REPEAT_MASK_S)
        self.assertEqual(fq.mask_seconds("ServeSkewer_2", 30.0), 10.0)
        self.assertEqual(fq.mask_seconds("SkewerPiece_orange_3", 30.0), 30.0)


class FruitPersonTest(unittest.TestCase):
    """fruit_skewer.episode.HybridPerson.own_stall_step on a stub person."""

    @classmethod
    def setUpClass(cls):
        from scripts.run.fruit_skewer import episode as fruit_skewer_hybrid

        cls.fh = fruit_skewer_hybrid

    def person(self, *, serve_feasible=False, result="stopped: pinch: raise toward it: right hand pose unreachable"):
        human = SimpleNamespace(attached={"skewer_3": ("l", None, None)})
        started = []

        def start(task):
            started.append(task)
            return None

        scene = SimpleNamespace(skewers=["skewer_3", "skewer_4"], on=lambda s: ["strawberry_1", "kiwi_2"])
        skills = SimpleNamespace(scene=scene, human=human, running=lambda: False, start=start)
        pol = SimpleNamespace(rows=[dict(running_skill=None, available=[])], masked={"ServeSkewer_3": 999.0})
        feasible = {"ServeSkewer_3": "" if serve_feasible else "this skewer is not yet complete for anyone"}
        person = SimpleNamespace(skills=skills, policy=pol, finished=False, t_origin=0.0, _resume_at=0.0,
                              rows=[dict(task="SkewerPiece_orange_3", ok=False, result=result)], decisions=[],
                              engine=SimpleNamespace(feasible=lambda: feasible), log=lambda s: None,
                              own_stall=own_stall.OwnStallClock())  # fmt: skip
        person.held_complete = lambda skewer: serve_feasible
        return person, started

    def step(self, person, seconds):
        out = []
        for k in range(int(round(seconds / 0.01)) + 1):
            if self.fh.HybridPerson.own_stall_step(person, k * 0.01):
                out.append(k * 0.01)
        return out

    def test_a_loaded_skewer_is_never_put_down(self):
        """PickSkewer takes only an empty skewer, so a loaded one laid down is lost with its pieces. The exit is skipped and recorded
        once per hold; nothing starts, his ask time is untouched, his stalled seconds go on counting."""
        person, started = self.person()
        logs = []
        person.log = logs.append
        person._resume_at = 123.0
        self.assertEqual(self.step(person, 50.0), [])
        self.assertEqual(started, [])
        self.assertEqual(person._resume_at, 123.0)
        record = person.own_stall.record()
        self.assertEqual((record["attempts"], record["exits"]), (1, 0))
        event = record["events"][0]
        self.assertEqual((event["t"], event["action"], event["detail"], event["held"]), (15.0, "none", "loaded skewer", ["skewer_3"]))
        self.assertAlmostEqual(record["stalled_s"], 50.0, places=1)
        self.assertTrue(any("kept (a loaded skewer is never put down)" in x for x in logs))
        person.skills.scene.on = lambda s: ["strawberry_1"]
        for k in range(5001, 6700):
            self.fh.HybridPerson.own_stall_step(person, k * 0.01)
        self.assertEqual(person.own_stall.record()["attempts"], 2)
        self.assertEqual(started, [])

    def test_an_empty_skewer_is_laid_down(self):
        from cooke.tasks.fruit_skewer import own_stall as fruit_own_stall

        person, started = self.person()
        person.skills.scene.on = lambda s: []
        self.assertEqual(len(self.step(person, 15.0)), 1)
        self.assertEqual(started, [fruit_own_stall.TASK])
        event = person.own_stall_events[0]
        self.assertEqual(event["action"], "put_down")
        self.assertTrue(event["reason"].startswith("own stall: held skewer_3 for 15 s"))

    def test_a_complete_skewer_is_offered_again_with_a_fresh_stance(self):
        person, started = self.person(serve_feasible=True, result="stopped: no clear serving lane within a natural reach")
        self.step(person, 15.0)
        self.assertEqual(started, [])
        self.assertNotIn("ServeSkewer_3", person.policy.masked)
        self.assertEqual(person.skills.human.serve_reach_failed, "skewer_3")
        self.assertEqual(person.own_stall_events[0]["action"], "retry_serve")

    def test_a_robot_give_up_or_an_offered_task_never_counts(self):
        person, started = self.person(result="stopped: gave up after 15 s: the robot kept your way blocked (shared space)")
        self.step(person, 20.0)
        person2, started2 = self.person()
        person2.policy.rows = [dict(running_skill=None, available=["PickSkewer_4"])]
        self.step(person2, 20.0)
        self.assertEqual(started + started2, [])

    def test_an_incomplete_skewer_is_not_offered_for_serving(self):
        person, started = self.person(serve_feasible=False)
        person.engine.feasible = lambda: {"ServeSkewer_3": ""}
        self.step(person, 15.0)
        self.assertEqual(person.own_stall_events[0]["action"], "none")
        self.assertEqual(person.own_stall_events[0]["detail"], "loaded skewer")
        self.assertEqual(started, [])
        self.assertIn("ServeSkewer_3", person.policy.masked)

    def test_held_complete_reads_the_order_view(self):
        from cooke.tasks.fruit_skewer import qwen_person as fq

        person = SimpleNamespace(engine=SimpleNamespace(profile={}), _observe=lambda: {})
        for view, expect in (
            (None, False),
            (dict(complete_for_type=["strawberry, kiwi, orange"]), True),
            (dict(fruits_still_needed_by_type={"strawberry, kiwi, orange": ["orange"]}), False),
        ):
            with mock.patch.object(fq, "order_progress", lambda prof, state, v=view: dict(held_skewer=v)):
                self.assertIs(self.fh.HybridPerson.held_complete(person, "skewer_3"), expect)

    def test_only_the_model_person_run_enables_it(self):
        source = inspect.getsource(self.fh.run)
        i = source.index("person.own_stall = OwnStallClock()")
        self.assertIn("if pol is not None:", source[max(0, i - 600) : i])
        self.assertIsNone(self.fh.HybridPerson.own_stall)


class FruitBoardSpotTest(unittest.TestCase):
    def test_the_spot_keeps_the_stick_away_from_pieces(self):
        from cooke.tasks.fruit_skewer import own_stall as fruit_own_stall

        centres = {"skewer_3": np.array([0.40, 0.10, 0.95]), "orange_1": np.array([0.45, -0.10, 0.93]),
                   "orange_2": np.array([0.35, -0.10, 0.93])}  # fmt: skip
        scene = SimpleNamespace(
            box=lambda n: (np.array([0.25, -0.15, 0.90]), np.array([0.55, 0.15, 0.92])),
            centre=lambda n: centres[n], stick=lambda s: (centres[s], np.array([0.0, 1.0, 0.0]), 0.12, -0.12),
            pieces={"orange_1": "orange", "orange_2": "orange"}, items={"orange_1": {}, "orange_2": {}},
            on=lambda s: [], body=lambda n: 1 if n in centres else -1, top=lambda n: 0.92,
        )  # fmt: skip
        spot = fruit_own_stall.board_lay_spot(scene, "skewer_3")
        self.assertAlmostEqual(spot[2], 0.92)
        self.assertGreater(spot[1], -0.05)


class FruitRetractTest(unittest.TestCase):
    def test_a_refused_step_home_relaxes_in_place(self):
        from cooke.tasks.fruit_skewer import retract as fruit_retract

        stances, emitted = [], []

        class Nat:
            home = np.array([0.0, 0.0, 0.0, 0.9])
            pending = "old"
            body = SimpleNamespace(ik=SimpleNamespace(m=None, d=None))
            d = SimpleNamespace(slowdown=1.0, _emit=lambda kind, **kw: emitted.append(kind))
            sh = SimpleNamespace(IK_DT=0.02)

            def __init__(self):
                self.at = np.array([0.2, 0.0, 0.0, 0.9])

            def stance(self):
                return self.at.copy()

            def near_home(self, s):
                return True

            def set_stance(self, s):
                self.at = np.asarray(s, float)

            def _set_pending(self, st, step, frames):
                stances.append(step)
                if step is not None:
                    raise ValueError("human body would intersect a fixture along the movement")

        nat = Nat()
        with mock.patch.object(fruit_retract.mujoco, "mj_kinematics", lambda m, d: None):
            frames = fruit_retract.natural_retract_frames(nat, [np.zeros(3)] * 5)
        self.assertGreaterEqual(len(frames), 5)
        self.assertTrue(np.allclose(nat.stance(), [0.2, 0.0, 0.0, 0.9]))
        self.assertEqual(emitted, ["retract_in_place"])
        self.assertIsNone(stances[-1])



class HoldLadderTest(unittest.TestCase):
    """own_stall.HoldLadder: keyed on the held items, stalled seconds only, ends a hold the exit cannot free."""

    def run_ladder(self, ladder, seconds, held=("bread_5",), stalled=True, t0=0.0, dt=0.01, progress=0, exit_at=()):
        out = []
        for k in range(int(round(seconds / dt)) + 1):
            t = round(t0 + k * dt, 4)
            if any(abs(t - e) < dt / 2 for e in exit_at):
                ladder.exited(t)
            why = ladder.update(t, held, stalled, progress)
            if why:
                out.append((round(t, 2), why))
                ladder.exited(t)
        return out

    def test_deadline_after_release_after_s_stalled(self):
        ladder = own_stall.HoldLadder()
        self.assertEqual(ladder.release_after_s, 40.0)
        self.assertEqual(self.run_ladder(ladder, 41.0)[0], (40.0, "deadline"))

    def test_failed_exit_ends_it_failed_exit_s_later(self):
        ladder = own_stall.HoldLadder()
        self.assertEqual(self.run_ladder(ladder, 21.0, exit_at=(15.0,))[0], (20.0, "failed_exit"))

    def test_a_moving_exit_then_a_new_stall(self):
        ladder = own_stall.HoldLadder()
        self.assertEqual(self.run_ladder(ladder, 15.0), [])
        ladder.exited(15.0)
        self.assertEqual(self.run_ladder(ladder, 1.0, stalled=False, t0=15.01), [])
        self.assertEqual(self.run_ladder(ladder, 6.0, t0=16.02)[0], (21.02, "failed_exit"))

    def test_only_stalled_seconds_count_and_a_new_item_or_progress_restarts(self):
        ladder = own_stall.HoldLadder()
        self.assertEqual(self.run_ladder(ladder, 30.0), [])
        self.assertEqual(self.run_ladder(ladder, 30.0, stalled=False, t0=30.01), [])
        self.assertEqual(self.run_ladder(ladder, 9.0, t0=60.02), [])
        self.assertEqual(self.run_ladder(ladder, 20.0, t0=69.03, progress=1), [])
        self.assertEqual(self.run_ladder(ladder, 30.0, held=("bread_6",), t0=89.04), [])
        self.assertEqual(self.run_ladder(ladder, 30.0, held=(), t0=119.05), [])

    def test_ladder_step_records_and_retries_a_refusal(self):
        ladder, calls, held = own_stall.HoldLadder(), [], ["bread_5"]

        def release(text):
            calls.append(text)
            if len(calls) == 1:
                return "busy"
            held.clear()
            return None

        events = []
        for k in range(int(60.0 / 0.01) + 1):
            e = own_stall.ladder_step(ladder, k * 0.01, held, True, release, progress=0)
            if e:
                events.append(e)
        self.assertEqual([e["action"] for e in events], ["none", "release"])
        self.assertAlmostEqual(events[0]["t"], 40.0)
        self.assertAlmostEqual(events[1]["t"], 45.0)
        self.assertTrue(calls[0].startswith("own stall: held bread_5 stalled for 40 s"))
        rec = ladder.record()
        self.assertEqual((rec["releases"], rec["attempts"]), (1, 2))
        self.assertEqual(rec["rule"], dict(release_after_s=40.0, failed_exit_s=5.0, exits_before_release=1))

    def test_rungs_in_order_a_refused_rung_passes_on_and_a_cooldown_follows(self):
        ladder, calls, held = own_stall.HoldLadder(), [], ["bread_5"]
        rungs = [("put_down_retry", lambda text: calls.append("retry")), ("release",
                 lambda text: calls.append("release") or held.clear())]  # fmt: skip
        events = []
        for k in range(int(30.0 / 0.01) + 1):
            t = round(k * 0.01, 4)
            if abs(t - 15.0) < 0.005:
                ladder.exited(t)
            e = own_stall.ladder_step(ladder, t, held, True, rungs, progress=0)
            if e:
                events.append((round(e["t"], 2), e["action"]))
        self.assertEqual(events, [(20.0, "put_down_retry"), (25.0, "release")])
        ladder2, calls2 = own_stall.HoldLadder(), []
        rungs2 = [("put_down_retry", lambda text: calls2.append("retry") or "no spot"),
                  ("release", lambda text: calls2.append("release"))]  # fmt: skip
        e = None
        for k in range(int(21.0 / 0.01) + 1):
            t = round(k * 0.01, 4)
            if abs(t - 15.0) < 0.005:
                ladder2.exited(t)
            e = own_stall.ladder_step(ladder2, t, ["bread_3"], True, rungs2, progress=0)
            if e:
                break
        self.assertEqual(calls2, ["retry", "release"])
        self.assertEqual(e["skipped"][0]["refused"], "no spot")

    def test_fruit_needs_two_exits(self):
        ladder = own_stall.HoldLadder(exits_before_release=2)
        self.assertEqual(self.run_ladder(ladder, 30.0, exit_at=(15.0,)), [])
        ladder.exited(30.0)
        self.assertEqual(self.run_ladder(ladder, 6.0, t0=30.01)[0][1], "failed_exit")


class SandwichHoldLadderTest(SandwichRunnerTest):
    """The hold ladder behind the seat (PersonSeat.stall_step with hybrid_run's rungs) on the stub episode: the exits
    fail, the hand opens where it is."""

    def ladder_episode(self, offer):
        ep, calls = self.episode(offer=offer)
        ep.seat.ladder = own_stall.HoldLadder()
        released = []
        ep.skills.results = []
        ep.skills.release_held = lambda text: released.append(text) or None
        if offer:
            ep.skills.put_down = lambda dest, walk=False, force=None: calls.append((dest, walk, force)) or None
        return ep, calls, released

    def run_both(self, ep, seconds):
        self.step(ep, seconds)

    def test_no_spot_releases_failed_exit_s_after_the_exit(self):
        ep, calls, released = self.ladder_episode(offer=False)
        self.run_both(ep, 21.0)
        self.assertEqual(calls, [])
        self.assertEqual(len(released), 1)
        kinds = [k for k, _ in ep.recorder.events]
        self.assertEqual(kinds, ["own_stall_exit", "own_stall_release"])
        event = ep.recorder.events[1][1]
        self.assertEqual((event["action"], event["why"]), ("release", "failed_exit"))
        self.assertAlmostEqual(event["t"], 20.0)
        self.assertEqual(ep.seat.next_reason, "own_stall")
        self.assertEqual(ep.seat.block_clock.pauses, 0)

    def test_a_failing_put_down_is_retried_elsewhere_then_released(self):
        ep, calls, released = self.ladder_episode(offer=True)
        self.run_both(ep, 26.0)
        self.assertEqual(calls, [("cutting_board_human", True, None), ("cutting_board_robot", True, None)])
        self.assertEqual(len(released), 1)
        actions = [e["action"] for k, e in ep.recorder.events if k == "own_stall_release"]
        self.assertEqual(actions, ["put_down_retry", "release"])

    def test_robot_caused_pause_never_counts(self):
        ep, calls, released = self.ladder_episode(offer=False)
        self.step(ep, 60.0, space="shared space: yam_left_link6")
        self.assertEqual(released, [])

    def test_the_runner_enables_it_for_the_model_person_only(self):
        source = inspect.getsource(self.hr.Episode.make_seats)
        i = source.index("own_stall, ladder = OwnStallClock(), HoldLadder()")
        self.assertIn("if not self.args.human_recipe_engine:", source[max(0, i - 400) : i])
        self.assertIn("p.seat.stall_step(now, space_reason)", inspect.getsource(self.hr.Episode.person_tick))


class FruitHoldLadderTest(FruitPersonTest):
    """fruit_skewer.episode.HybridPerson.hold_ladder_step: a lay-down exit that fails ends in the hand opening."""

    def test_a_failed_lay_down_opens_the_hand(self):
        from cooke.tasks.fruit_skewer import own_stall as fruit_own_stall

        person, started = self.person()
        person.skills.scene.on = lambda s: []
        person.hold_ladder = own_stall.HoldLadder()
        person.skills.start = lambda task: started.append(task) or (None if task == fruit_own_stall.TASK_RELEASE else "no spot")
        out = []
        for k in range(int(round(21.0 / 0.01)) + 1):
            t = k * 0.01
            self.fh.HybridPerson.own_stall_step(person, t)
            if self.fh.HybridPerson.hold_ladder_step(person, t):
                out.append(round(t, 2))
        self.assertEqual(started, [fruit_own_stall.TASK, fruit_own_stall.TASK_RELEASE])
        self.assertEqual(out, [20.0])
        self.assertEqual(person.own_stall_releases[0]["why"], "failed_exit")

    def test_a_loaded_skewer_is_never_let_go_of(self):
        """PickSkewer takes only an empty skewer, so a loaded one let go of is lost with its pieces
        (a two-person probe: the complete fourth skewer was released after 40 s of failed serves and the run
        could not be finished). The release rung is refused, the skip is recorded once per hold, nothing starts and
        his ask time is not touched; when the load changes the ladder looks again."""
        from cooke.tasks.fruit_skewer import own_stall as fruit_own_stall

        person, started = self.person()
        person.hold_ladder = own_stall.HoldLadder()
        person.skills.start = lambda task: started.append(task) or "no spot"
        logs = []
        person.log = logs.append
        person._resume_at = 123.0
        out = []
        for k in range(int(round(60.0 / 0.01)) + 1):
            t = k * 0.01
            self.fh.HybridPerson.own_stall_step(person, t)
            if k * 0.01 > 16.0:
                person._resume_at = 123.0
            if self.fh.HybridPerson.hold_ladder_step(person, t):
                out.append(round(t, 2))
        self.assertNotIn(fruit_own_stall.TASK_RELEASE, started)
        self.assertEqual(out, [])
        events = person.hold_ladder.record()
        self.assertEqual((events["releases"], events["attempts"]), (0, 1))
        skip = events["events"][0]
        self.assertEqual((skip["rung"], skip["action"], skip["detail"], skip["held"]), ("release", "none", "loaded skewer", ["skewer_3"]))
        self.assertEqual(person._resume_at, 123.0)
        self.assertTrue(any("kept (a loaded skewer is never let go of)" in x for x in logs))
        person.skills.scene.on = lambda s: ["strawberry_1"]
        for k in range(int(round(60.0 / 0.01)) + 1, int(round(75.0 / 0.01)) + 1):
            self.fh.HybridPerson.own_stall_step(person, k * 0.01)
            self.fh.HybridPerson.hold_ladder_step(person, k * 0.01)
        self.assertEqual(person.hold_ladder.record()["attempts"], 2)
        self.assertNotIn(fruit_own_stall.TASK_RELEASE, started)

    def test_only_the_model_person_run_enables_it(self):
        source = inspect.getsource(self.fh.run)
        i = source.index("person.hold_ladder = HoldLadder(")
        self.assertIn("if pol is not None:", source[max(0, i - 700) : i])
        self.assertIsNone(self.fh.HybridPerson.hold_ladder)


if __name__ == "__main__":
    unittest.main()
