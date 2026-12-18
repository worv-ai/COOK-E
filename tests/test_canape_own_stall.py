"""Canapé's adapter of the H+R own-stall exit and hold ladder (tasks/canape/own_stall.py): the model person in the
Canapé collaboration gets a way out of a stalled hold, on a clock separate from the robot-blocked rule. Stubs only: no
scene, no model call."""

import json
import math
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
from cooke.tasks.canape import own_stall as cos  # noqa: E402

UNREACHABLE = "above the canape: right hand pose unreachable"
GUARD = "shared space: person_right_hand / yam_left_link6 clearance 0.0040 m"
GIVE_UP = "gave up after 15 s held: the robot's arm kept the shared space occupied"


def person(*, blocked=UNREACHABLE, failed="same", frames=(), offers=("canape_5", "source"), held=("feta_h_2",),
           job=True, sticky=True):  # fmt: skip
    """A stub executor of a person holding a piece in a blocked transfer. ``sticky``: a started put-down fails at
    once (he stays blocked in the new job); otherwise it empties the hand."""
    runner = SimpleNamespace(
        attached={name: ("r", None, None) for name in held}, blocked_reason=blocked,
        failed=blocked if failed == "same" else failed, frames=list(frames), phase_name="lower onto the canape",
    )  # fmt: skip
    calls, state = [], dict(offers=list(offers))

    def put_down_offer(walk=False):
        if not state["offers"] or skills.current is None or len(runner.attached) != 1:
            return None
        rows = [dict(on=on, role=f"role of {on}", xy=[0.3, 0.1] if on in ("source", "table") else None)
                for on in state["offers"]]  # fmt: skip
        return dict(item=next(iter(runner.attached)), destinations=rows)

    def put_down(destination, walk=False, force=None):
        calls.append((destination, walk))
        task = {"source": "PutDownHeld", "table": "PutAside"}.get(destination, f"PlaceFeta_{destination}")
        skills.current = dict(task=task, execution_id=f"e{len(calls) + 1}")
        if not sticky:
            runner.attached.clear()
            runner.blocked_reason = runner.failed = None
        return None

    skills = SimpleNamespace(
        human=runner, current=dict(task="PlaceFeta_canape_4", execution_id="e1") if job else None, pnp_replay=None,
        pending_pnp_fallback=None, results=[], put_down_offer=put_down_offer, put_down=put_down,
    )  # fmt: skip
    return skills, calls, state


def run(rule, skills, seconds, pause=None, t0=0.0, dt=0.01):
    rows = []
    for k in range(int(round(seconds / dt)) + 1):
        rows += rule.step(t0 + k * dt, skills, pause)
    return rows


class StalledStateTest(unittest.TestCase):
    def test_a_blocked_hold_is_stalled_with_the_job_and_pieces_as_key(self):
        skills, _, _ = person()
        stalled, key, why = cos.stalled_state(skills, None)
        self.assertTrue(stalled)
        self.assertEqual(key, ("e1", ("feta_h_2",)))
        self.assertEqual(why, UNREACHABLE)
        self.assertTrue(cos.ladder_stalled(skills, None))

    def test_the_robot_s_body_never_counts(self):
        skills, _, _ = person()
        self.assertFalse(cos.stalled_state(skills, GUARD)[0])
        self.assertFalse(cos.ladder_stalled(skills, GUARD))
        for kw in (dict(blocked=GUARD), dict(blocked=None, failed=GUARD)):
            skills, _, _ = person(**kw)
            self.assertFalse(cos.stalled_state(skills, None)[0], kw)
            self.assertFalse(cos.ladder_stalled(skills, None), kw)

    def test_a_playing_move_empty_hands_and_a_replay_are_not_stalled(self):
        self.assertFalse(cos.stalled_state(person(blocked=None, frames=[1, 2])[0], None)[0])
        self.assertTrue(cos.stalled_state(person(frames=[1, 2])[0], None)[0])
        self.assertFalse(cos.stalled_state(person(held=())[0], None)[0])
        for name in ("pnp_replay", "pending_pnp_fallback"):
            skills, _, _ = person()
            setattr(skills, name, object())
            self.assertFalse(cos.stalled_state(skills, None)[0], name)
            self.assertFalse(cos.ladder_stalled(skills, None), name)

    def test_holding_with_no_job_counts_for_the_ladder_only(self):
        skills, _, _ = person(blocked=None, job=False)
        self.assertFalse(cos.stalled_state(skills, None)[0])
        self.assertTrue(cos.ladder_stalled(skills, None))
        self.assertFalse(cos.ladder_stalled(skills, GUARD))

    def test_a_robot_give_up_never_takes_a_ladder_rung(self):
        skills, _, _ = person(blocked=GIVE_UP)
        self.assertFalse(cos.ladder_stalled(skills, None))


class ExitTest(unittest.TestCase):
    def test_the_exit_takes_a_neutral_destination_first_after_stall_s(self):
        skills, calls, _ = person(sticky=False)
        rule = cos.CanapeHoldExit()
        rows = run(rule, skills, 40.0)
        self.assertEqual(calls, [("source", True)])
        self.assertEqual([name for name, _ in rows], ["own_stall_exit"])
        event = rows[0][1]
        self.assertAlmostEqual(event["t"], 15.0)
        self.assertEqual(event["action"], "put_down")
        self.assertEqual(event["detail"]["on"], "source")
        self.assertEqual(event["task"], "PlaceFeta_canape_4")
        self.assertTrue(event["reason"].startswith(own_stall.REASON_PREFIX))
        self.assertIn(UNREACHABLE, event["reason"])
        rec = rule.record()
        self.assertEqual((rec["exits"], rec["attempts"], rec["release"]["releases"]), (1, 1, 0))
        self.assertEqual(rec["rule"]["stall_s"], own_stall.STALL_S)
        json.dumps(rec)

    def test_nothing_happens_before_stall_s_or_while_he_works(self):
        skills, calls, _ = person()
        rule = cos.CanapeHoldExit()
        self.assertEqual(run(rule, skills, 14.9), [])
        skills, calls, _ = person(blocked=None, frames=[1])
        rule = cos.CanapeHoldExit()
        self.assertEqual(run(rule, skills, 120.0), [])
        self.assertEqual(calls, [])
        self.assertEqual(rule.record()["attempts"], 0)
        self.assertEqual(rule.record()["longest_stalled_s"], 0.0)

    def test_the_guard_s_pause_never_counts_and_the_blocked_clock_is_untouched(self):
        skills, calls, _ = person()
        rule, block = cos.CanapeHoldExit(), BlockClock()
        with mock.patch.object(cos, "held_release") as release:
            self.assertEqual(run(rule, skills, 90.0, pause=GUARD), [])
        release.assert_not_called()
        self.assertEqual(calls, [])
        self.assertEqual((block.pauses, block.paused_s), (0, 0.0))
        self.assertFalse(hasattr(rule, "block_clock"))

    def test_a_refused_destination_passes_on_to_the_next_offered_one(self):
        skills, calls, _ = person(sticky=False)
        accept = skills.put_down

        def put_down(destination, walk=False, force=None):
            if destination == "source":
                raise ValueError("the source dish is gone")
            return accept(destination, walk=walk)

        skills.put_down = put_down
        rows = run(cos.CanapeHoldExit(), skills, 16.0)
        self.assertEqual(calls, [("canape_5", True)])
        self.assertEqual(rows[0][1]["detail"]["on"], "canape_5")
        self.assertEqual(rows[0][1]["detail"]["refused"][0]["on"], "source")


class LadderTest(unittest.TestCase):
    def test_no_offer_releases_failed_exit_s_after_the_exit(self):
        """A dish, the piping bag or two held pieces have no Canapé put-down (held_offer is None): the exit can do
        nothing, the rung has nothing untried, so the hand opens FAILED_EXIT_S later."""
        skills, calls, _ = person(offers=())
        rule = cos.CanapeHoldExit()
        with mock.patch.object(cos, "held_release", return_value=None) as release:
            rows = run(rule, skills, 21.0)
        self.assertEqual(calls, [])
        self.assertEqual([name for name, _ in rows], ["own_stall_exit", "own_stall_release"])
        self.assertEqual((rows[0][1]["action"], rows[0][1]["detail"]), ("none", cos.NO_OFFER))
        event = rows[1][1]
        self.assertEqual((event["action"], event["why"], event["rung"]), ("release", "failed_exit", "release"))
        self.assertAlmostEqual(event["t"], 20.0)
        self.assertEqual(event["skipped"], [dict(rung="put_down_next", refused=cos.NO_OFFER)])
        self.assertEqual(release.call_count, 1)
        self.assertIs(release.call_args[0][0], skills)
        self.assertIn("the hand opens where it is", release.call_args[0][1])
        self.assertEqual(rule.record()["release"]["releases"], 1)

    def test_a_failing_put_down_takes_the_next_untried_destination_then_the_release(self):
        skills, calls, _ = person(offers=("canape_5", "source"))
        rule = cos.CanapeHoldExit()
        with mock.patch.object(cos, "held_release", return_value=None) as release:
            rows = run(rule, skills, 26.0)
        self.assertEqual(calls, [("source", True), ("canape_5", True)])
        self.assertEqual([(n, r["action"]) for n, r in rows],
                         [("own_stall_exit", "put_down"), ("own_stall_release", "put_down_next"),
                          ("own_stall_release", "release")])  # fmt: skip
        self.assertEqual([round(r["t"], 2) for _, r in rows], [15.0, 20.0, 25.0])
        self.assertEqual(rows[1][1]["detail"]["on"], "canape_5")
        self.assertEqual(release.call_count, 1)

    def test_a_destination_already_started_in_this_hold_is_not_the_rung_s(self):
        skills, calls, _ = person(offers=("source",))
        with mock.patch.object(cos, "held_release", return_value=None) as release:
            rows = run(cos.CanapeHoldExit(), skills, 21.0)
        self.assertEqual(calls, [("source", True)])
        self.assertEqual(rows[1][1]["action"], "release")
        self.assertIn("already started in this hold", rows[1][1]["skipped"][0]["refused"])
        self.assertEqual(release.call_count, 1)

    def test_new_jobs_do_not_restart_it_the_deadline_releases(self):
        """He (or his model) starts a new failing job every 10 s: the exit clock restarts each time and never fires;
        after RELEASE_AFTER_S stalled seconds holding the same piece the hand opens."""
        skills, calls, _ = person()
        rule, rows = cos.CanapeHoldExit(), []
        with mock.patch.object(cos, "held_release", return_value=None) as release:
            for k in range(int(round(41.0 / 0.01)) + 1):
                if k % 1000 == 999:
                    skills.current = dict(task="PlaceFeta_canape_6", execution_id=f"m{k}")
                rows += rule.step(k * 0.01, skills, None)
        self.assertEqual(calls, [])
        self.assertEqual([(n, r["action"], r["why"]) for n, r in rows], [("own_stall_release", "release", "deadline")])
        self.assertAlmostEqual(rows[0][1]["t"], own_stall.RELEASE_AFTER_S, delta=0.05)
        self.assertEqual(release.call_count, 1)

    def test_a_put_down_that_frees_the_hand_ends_the_ladder(self):
        skills, calls, _ = person(sticky=False)
        rule = cos.CanapeHoldExit()
        with mock.patch.object(cos, "held_release") as release:
            rows = run(rule, skills, 80.0)
        release.assert_not_called()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rule.tried, [])

    def test_after_a_robot_give_up_the_exit_may_put_down_but_the_hand_never_opens(self):
        skills, calls, _ = person(blocked=GIVE_UP, offers=())
        rule = cos.CanapeHoldExit()
        with mock.patch.object(cos, "held_release") as release:
            rows = run(rule, skills, 90.0)
        release.assert_not_called()
        self.assertTrue(rows and all(name == "own_stall_exit" and r["action"] == "none" for name, r in rows))
        skills, calls, _ = person(blocked=GIVE_UP, sticky=False)
        rows = run(cos.CanapeHoldExit(), skills, 16.0)
        self.assertEqual((calls, rows[0][1]["action"]), ([("source", True)], "put_down"))

    def test_a_refused_release_is_tried_again_after_the_cooldown(self):
        skills, _, _ = person(offers=())
        with mock.patch.object(cos, "held_release", return_value="a pick-and-place replay owns the hand") as r:
            rows = run(cos.CanapeHoldExit(), skills, 26.0)
        self.assertEqual(r.call_count, 2)
        self.assertEqual([row["action"] for name, row in rows if name == "own_stall_release"], ["none", "none"])


class ReleaseTest(unittest.TestCase):
    def executor(self):
        log = []
        h = SimpleNamespace(
            attached={"feta_h_2": ("r", None, None)}, release_checks={"feta_h_2": lambda: "not over the canape"},
            body=SimpleNamespace(held={"l": None, "r": "feta_h_2"}), slice_descent_guard=object(),
            placement_path_guard=object(), carried_path=object(), wrist_rotation={"l": None, "r": "R"},
            extra_rot={"l": None, "r": "R"}, reach_rotation={"r": 1}, carried_turn={"r": 1}, reach_progress=0.4,
            queue=["old"], frames=["f"], events=["e"], failed=UNREACHABLE, blocked_reason=UNREACHABLE,
            recovery_error="x", skill_recovery=object(), tries=3, state="blocked_holding", next_ask=math.inf,
            _execution_paused=True, allowed=None, step_toward=True, precise_motion=False,
        )  # fmt: skip
        h.sync_pose = lambda: log.append("sync_pose")
        h.reset_motion_constraints = lambda: log.append("reset_motion_constraints")

        def detach(item):
            log.append(("detach", item, ex.current["task"]))
            h.attached.pop(item)

        h._detach = detach
        h._enable_contacts = lambda side, item: log.append(("contacts", side, item))
        ex = SimpleNamespace(
            human=h, pnp_replay=None, results=[], data=SimpleNamespace(time=30.0), execution_time=29.5,
            scene=SimpleNamespace(centre=lambda item: np.array([0.31, 0.12, 0.93])),
            current=dict(task="PlaceFeta_canape_4", info=dict(item="feta_h_2"), t_start=12.0, execution_id="e1",
                         attempt_id="a1"),
        )  # fmt: skip
        return ex, h, log

    def test_the_job_becomes_put_aside_before_anything_is_detached(self):
        ex, h, log = self.executor()
        self.assertIsNone(cos.held_release(ex, "own stall: held feta_h_2 stalled for 20 s"))
        self.assertEqual(ex.current["task"], "PutAside")
        info = ex.current["info"]
        self.assertTrue(info["forced_release"] and info["recovery"])
        self.assertEqual((info["item"], info["on"], info["placement_xy"]), ("feta_h_2", "table", [0.31, 0.12]))
        self.assertEqual((info["interrupted_task"], info["interrupted_execution_id"]), ("PlaceFeta_canape_4", "e1"))
        self.assertEqual(info["execution_id"], ex.current["execution_id"])
        row = ex.results[-1]
        self.assertEqual((row["task"], row["status"], row["ok"], row["replacement_task"], row["forced_release"]),
                         ("PlaceFeta_canape_4", "interrupted", False, "PutAside", True))  # fmt: skip
        self.assertNotIn("holding", row)
        self.assertEqual(log, ["sync_pose", "reset_motion_constraints"])
        self.assertEqual(h.attached, {"feta_h_2": ("r", None, None)})

    def test_the_guards_and_the_block_are_cleared_as_a_new_skill_would(self):
        ex, h, _ = self.executor()
        cos.held_release(ex, "why")
        for name in ("slice_descent_guard", "placement_path_guard", "carried_path", "failed", "blocked_reason",
                     "recovery_error", "skill_recovery"):  # fmt: skip
            self.assertIsNone(getattr(h, name), name)
        self.assertEqual((h.wrist_rotation, h.extra_rot), ({"l": None, "r": None}, {"l": None, "r": None}))
        self.assertEqual((h.reach_rotation, h.carried_turn, h.reach_progress), ({}, {}, 1.0))
        self.assertEqual((h.frames, h.events, h.release_checks), ([], [], {}))
        self.assertEqual((h.state, h.next_ask, h.tries, h._execution_paused), ("idle", 29.5, 0, False))
        self.assertEqual(h.allowed, {"feta_h_2"})
        self.assertEqual((h.step_toward, h.precise_motion), (False, True))

    def test_the_hand_opens_with_no_reach_and_the_detach_is_guaranteed(self):
        ex, h, log = self.executor()
        cos.held_release(ex, "why")
        names = [(p["kind"], p["name"]) for p in h.queue]
        self.assertEqual(names, [("steps", "let go where the hand is"), ("call", "nothing left in the hand"),
                                 ("hold", "let it settle"), ("call", "replan from the new scene")])  # fmt: skip
        self.assertTrue(h.queue[0]["optional"])
        h.release_checks["feta_h_2"] = lambda: "not over the canape"
        self.assertEqual(h.queue[0]["steps"][0](h), {"r": dict(gripper=1.0)})
        self.assertNotIn("feta_h_2", h.release_checks)
        h.queue[1]["fn"](h)
        self.assertEqual(log[-2:], [("detach", "feta_h_2", "PutAside"), ("contacts", "r", "feta_h_2")])
        self.assertEqual((h.attached, h.body.held["r"]), ({}, None))
        self.assertNotIn("superseded", ex.current["info"])
        h.queue[3]["fn"](h)
        self.assertEqual(ex.current["info"]["superseded"], cos.RELEASE_NOTE)

    def test_it_refuses_empty_hands_and_a_replay_and_works_with_no_job(self):
        ex, h, _ = self.executor()
        ex.pnp_replay = object()
        self.assertIn("replay", cos.held_release(ex, "why"))
        self.assertEqual(ex.current["task"], "PlaceFeta_canape_4")
        ex, h, _ = self.executor()
        h.attached.clear()
        self.assertEqual(cos.held_release(ex, "why"), "the hands are empty")
        ex, h, _ = self.executor()
        ex.current = None
        self.assertIsNone(cos.held_release(ex, "why"))
        self.assertEqual((ex.current["task"], ex.results), ("PutAside", []))
        self.assertNotIn("interrupted_task", ex.current["info"])


class RunnerHookTest(unittest.TestCase):
    """pair_run is a script (it builds a scene at import): where the model person's seat steps is checked in its text.
    The exit itself is the stall hook of the seat (canape/collab_person.CanapeSeatHooks)."""

    @classmethod
    def setUpClass(cls):
        cls.source = (ROOT / "scripts/run/two_human/pair_run.py").read_text()

    def test_it_is_built_for_the_collaboration_only(self):
        s = self.source
        self.assertEqual(s.count("\nseats = []\n"), 1)
        build = s.index("seats.append(collab_person.make_seat(")
        gate = s.rindex("\nif collab is not None:\n", 0, build)
        self.assertLess(build - gate, 1100)
        self.assertNotIn("canape_own_stall import", s)
        self.assertNotIn("import canape_own_stall", s)
        from scripts.run.canape import collab_person

        self.assertIs(collab_person.cos, cos)

    def test_the_step_runs_after_the_blocked_rule_and_before_the_person_s_tick(self):
        s = self.source
        j = s.index("seats[i].stall_step(")
        self.assertLess(s.index("seats[i].block_step("), j)
        self.assertLess(j, s.index("result = tick_actor(i, paused=bool(pause_reasons[i]))"))
        self.assertIn("if seats:", s[j - 700 : j])
        self.assertEqual(s.count("seats[i].stall_step("), 1)
        self.assertLess(j, s.index("block_clocks[i].update("))
        self.assertIn("continue", s[j : j + 120])

    def test_every_use_is_under_its_gate_and_the_record_has_its_own_key(self):
        s = self.source
        self.assertIn('**({"human_own_stall": collab.person.hold_exit.record()} if seats and not PAIR_QWEN else {})', s)
        self.assertIn(
            '**({"human_own_stall": [person.hold_exit.record() for person in collab.persons]} if PAIR_QWEN else {})', s
        )
        uses = [line.strip() for line in s.splitlines() if "hold_exit" in line and not line.strip().startswith("#")]
        self.assertEqual(len(uses), 2, uses)


class SeatStallTest(unittest.TestCase):
    """The same exit and ladder through the person's seat (PersonSeat.stall_step with Canapé's hooks)."""

    def seated(self, **kw):
        from canape_person_stub import person as seated_person

        skills, calls, state = person(**kw)
        p = seated_person(time=0.0)
        p.executor = p.seat.executor = skills
        return p, skills, calls

    def run_ticks(self, p, until, pause=None, start=0.0):
        rows, t = [], start
        while t <= until + 1e-9:
            p.data.time = t
            rows += [(e["event"], e) for e in p.seat.stall_step(t, pause(t) if callable(pause) else pause)]
            t = round(t + 0.01, 2)
        return rows

    def test_the_seat_takes_the_same_exit_and_ladder_as_the_bare_step(self):
        p, skills, calls = self.seated()
        bare_skills, bare_calls, _ = person()
        bare = cos.CanapeHoldExit()
        with mock.patch.object(cos, "held_release", return_value=None) as release:
            rows = self.run_ticks(p, 26.0)
            bare_rows = run(bare, bare_skills, 26.0)
        self.assertEqual(release.call_count, 2)
        self.assertEqual([(n, r["action"], r["t"]) for n, r in rows], [(n, r["action"], r["t"]) for n, r in bare_rows])
        self.assertEqual([(n, r["action"], r["t"]) for n, r in rows],
                         [("own_stall_exit", "put_down", 15.0), ("own_stall_release", "put_down_next", 20.0),
                          ("own_stall_release", "release", 25.0)])  # fmt: skip
        self.assertEqual(calls, bare_calls)
        self.assertEqual(calls, [("source", True), ("canape_5", True)])
        self.assertEqual(p.hold_exit.record(), bare.record())
        self.assertEqual(rows[1][1]["detail"]["on"], "canape_5")
        self.assertEqual(p.seat.ladder.events[0]["detail"]["on"], "canape_5")
        logged = [c for c in p.seat.hooks.runner.calls if c[0] in ("event", "record")]
        self.assertEqual([c[0] for c in logged][:2], ["event", "record"])
        self.assertEqual(logged[0][1]["own_stall_exit"], "put_down")
        self.assertEqual([json.loads(x)["event"] for x in p.timeline.getvalue().splitlines()],
                         ["own_stall_exit", "own_stall_release", "own_stall_release"])  # fmt: skip
        self.assertEqual(p.blocked, None)
        self.assertEqual(p.seat.next_ask, 25.0)

    def test_the_guard_s_hold_is_never_an_own_stall_on_the_seat(self):
        p, skills, calls = self.seated()
        self.assertEqual(self.run_ticks(p, own_stall.RELEASE_AFTER_S + 5.0, pause=GUARD), [])
        self.assertEqual(calls, [])


class CollabBookkeepingTest(unittest.TestCase):
    def partner(self):
        from canape_person_stub import person as seated_person

        p = seated_person(t0=2.0, time=22.0)
        p.blocked, p.human_idle_wait_since, p.seat.next_ask = dict(task="PlaceFeta_canape_4"), 12.0, 99.0
        return p

    def test_a_started_motion_clears_the_stale_block(self):
        p = self.partner()
        p.seat.schedule.held_until_done(p.seat, 22.0, "own_stall")
        p.own_stall("own_stall_release", dict(t=20.0, action="release", reason="own stall: x"))
        self.assertEqual((p.blocked, p.human_idle_wait_since, p.seat.next_ask), (None, None, 20.0))
        row = json.loads(p.timeline.getvalue())
        self.assertEqual((row["event"], row["action"]), ("own_stall_release", "release"))
        self.assertNotIn("k", row)

    def test_an_exit_that_did_nothing_changes_nothing(self):
        p = self.partner()
        p.seat.schedule.woken(p.seat, 17.0, "own_stall")
        p.own_stall("own_stall_exit", dict(t=15.0, action="none", reason="own stall: x"))
        self.assertEqual((p.blocked, p.human_idle_wait_since, p.seat.next_ask),
                         (dict(task="PlaceFeta_canape_4"), 12.0, 99.0))  # fmt: skip
        self.assertEqual(json.loads(p.timeline.getvalue())["event"], "own_stall_exit")


if __name__ == "__main__":
    unittest.main()
