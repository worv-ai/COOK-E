"""Robot blocker reopen = the command's path is actually clear (an H+R run, sim 51.8-52.6 s).

A Robot hand moving 3 cm is only the trigger to re-check. The identical command
reopens and a conditional wait wakes only when the path check finds no Robot geom
in the path. Production Episode methods on the shared retry fixtures; the path
probe is a stub except in RetryPathProbe, which patches only the adapter.
"""

from copy import deepcopy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from scripts.run.smores.human_coordination import HumanRetryGuard
from test_smores_human_conditions import CONDITIONS, setup, waiting
from test_smores_human_retry import fail, physical_filter, robot_blocked

FILTER = "scripts.run.smores.human_timing.HumanTiming.filter"
HAND = ("yam_left_tip_left_body", "yam_left_gripper_collision_0")


def install_probe(e, ids, state):
    """Stub path check: clear only when state['clear']; records every probe call."""
    calls = []

    def probe(record):
        calls.append(float(e.c.data.time))
        blocked = [] if state["clear"] else [f"@geom:{ids['yam_left_tip_left_body']}"]
        return dict(clear=state["clear"], robot_blockers=blocked, other_blockers=[], stage="carry", method="stub")

    e.retry_guard.path_probe, e.retry_guard.emit = probe, e.emit_path_check
    return calls


def move_hand(c, ids, dz=.05):
    for g in HAND:
        c.data.geom_xpos[ids[g]] += [0., 0., dz]


def path_events(c):
    return [row for row in c.runtime.events if row.get("kind") == "human_path_check"]


class PathClearReopen(unittest.TestCase):
    def test_hand_moved_3cm_but_still_blocking_keeps_command_closed_and_wait_held(self):
        for talk, aware in CONDITIONS:
            with self.subTest(talk=talk, aware=aware):
                e, c, ids, _ = setup(talk, aware)
                state = dict(clear=False)
                calls = install_probe(e, ids, state)
                fail(e, ids, **robot_blocked(ids))
                decisions = []
                waiting(c, decisions)
                with patch(FILTER, side_effect=physical_filter):
                    e.human_control(100., skill_ended=True)
                    self.assertIsNotNone(e.conditional_wait)
                    move_hand(c, ids)
                    c.data.time = 100.3
                    e.human_control(100.3)
                    e.human_control(100.6)
                self.assertEqual(len(decisions), 1)
                self.assertIsNotNone(e.conditional_wait)
                verdict = e.retry_guard.check("PlaceChocolate", "choc", holding=e.retry_holding(), plate=1,
                                              point=e.retry_point)
                self.assertTrue(verdict["blocked"])
                self.assertEqual(verdict["changes_since_failure"], [])
                self.assertIn("re-check of this command's path", verdict["reason"])
                self.assertTrue(calls)
                rows = path_events(c)
                self.assertEqual(rows[-1]["basis"], "path_dry_run")
                self.assertFalse(rows[-1]["clear"])
                self.assertEqual(rows[-1]["robot_blockers"], [f"@geom:{ids['yam_left_tip_left_body']}"])

    def test_path_actually_clear_reopens_immediately(self):
        for talk, aware in CONDITIONS:
            with self.subTest(talk=talk, aware=aware):
                e, c, ids, _ = setup(talk, aware)
                state = dict(clear=False)
                install_probe(e, ids, state)
                fail(e, ids, **robot_blocked(ids))
                decisions = []
                waiting(c, decisions)
                with patch(FILTER, side_effect=physical_filter):
                    e.human_control(100., skill_ended=True)
                    move_hand(c, ids)
                    state["clear"] = True
                    c.data.time = 100.3
                    e.human_control(100.3)
                self.assertEqual(len(decisions), 2)
                feedback = decisions[1]["failure_feedback"]
                self.assertEqual(feedback["woken_by"], HumanRetryGuard.PATH_CLEAR)
                self.assertTrue(feedback["path_clear_now"])
                self.assertIn("PlaceChocolate", decisions[1]["human_engine"]["available_tasks"])
                woken = [row for row in c.runtime.events if row.get("kind") == "human_conditional_wait"
                         and row.get("phase") == "woken"]
                self.assertEqual(woken[-1]["path_check"]["basis"], "path_dry_run")
                self.assertTrue(woken[-1]["path_check"]["clear"])

    def test_unmoved_blocker_is_not_probed_and_time_alone_never_reopens(self):
        for talk, aware in CONDITIONS:
            with self.subTest(talk=talk, aware=aware):
                e, c, ids, _ = setup(talk, aware)
                calls = install_probe(e, ids, dict(clear=True))
                fail(e, ids, **robot_blocked(ids))
                move_hand(c, ids, dz=.01)
                for t in (100., 130., 1000.):
                    c.data.time = t
                    verdict = e.retry_guard.check("PlaceChocolate", "choc", holding=e.retry_holding(), plate=1,
                                                  point=e.retry_point)
                    self.assertTrue(verdict["blocked"])
                self.assertEqual(calls, [])
                self.assertEqual(path_events(c)[-1]["basis"], "blocker_not_moved")

    def test_probe_unavailable_falls_back_to_displacement_and_says_so(self):
        e, c, ids, _ = setup(True, False)
        e.retry_guard.path_probe, e.retry_guard.emit = (lambda record: None), e.emit_path_check
        fail(e, ids, **robot_blocked(ids))
        move_hand(c, ids)
        verdict = e.retry_guard.check("PlaceChocolate", "choc", holding=e.retry_holding(), plate=1, point=e.retry_point)
        self.assertFalse(verdict["blocked"])
        self.assertEqual(path_events(c)[-1]["basis"], "displacement_fallback")


class StillBlockedAfterMotion(unittest.TestCase):
    def test_motion_ended_still_blocked_notifies_and_comm_on_asks_again(self):
        for talk, aware in CONDITIONS:
            with self.subTest(talk=talk, aware=aware):
                e, c, ids, said = setup(talk, aware)
                install_probe(e, ids, dict(clear=False))
                fail(e, ids, **robot_blocked(ids))
                decisions = []
                waiting(c, decisions)
                with patch(FILTER, side_effect=physical_filter):
                    e.human_control(100., skill_ended=True)
                    move_hand(c, ids)
                    c.data.time = 100.5
                    e.human_control(100.5)
                    self.assertEqual(len(decisions), 1)
                    e.robot.executor.busy = False
                    c.data.time = 101.
                    e.human_control(101.)
                self.assertEqual(len(decisions), 2)
                feedback = decisions[1]["failure_feedback"]
                self.assertIn("still in this command's path", feedback["woken_by"])
                self.assertIn("still in this command's path", feedback["still_blocked"])
                self.assertFalse(feedback["path_clear_now"])
                self.assertIn("PlaceChocolate", decisions[1]["human_engine"]["blocked_tasks"])
                asks = [o for o in feedback["options_now"] if "partner_message" in o]
                requests = [row for row in c.runtime.events if row.get("kind") == "human_move_request"]
                if talk:
                    self.assertTrue(asks and asks[0].startswith("it stopped moving but still blocks you: ask the robot again"))
                    self.assertEqual([row["still_blocked_round"] for row in requests], [0, 1])
                    self.assertEqual(len(said), 2)
                    self.assertTrue(said[1][1].startswith("You stopped, but your hand is still in my way."))
                else:
                    self.assertEqual(asks, [])
                    self.assertEqual(requests, [])
                    self.assertEqual(said, [])

    def test_latency_aware_wait_bound_unchanged_by_path_check(self):
        for talk in (True, False):
            with self.subTest(talk=talk):
                e, c, ids, _ = setup(talk, True)
                install_probe(e, ids, dict(clear=False))
                fail(e, ids, **robot_blocked(ids))
                decisions = []
                waiting(c, decisions)
                with patch(FILTER, side_effect=physical_filter):
                    e.human_control(100., skill_ended=True)
                    bound = e.next_human - 100.
                    self.assertAlmostEqual(bound, e.conditional_wait_limit()["max_s"])
                    self.assertTrue(e.conditional_wait_limit()["basis"]["latency_charged"])
                    move_hand(c, ids)
                    c.data.time = 100. + bound - .05
                    e.human_control(100. + bound - .05)
                    self.assertEqual(len(decisions), 1)
                    c.data.time = 100. + bound
                    e.human_control(100. + bound)
                self.assertEqual(len(decisions), 2)
                self.assertEqual(decisions[1]["failure_feedback"]["woken_by"],
                                 "upper bound reached; the condition was not met")
                self.assertIn("PlaceChocolate", decisions[1]["human_engine"]["blocked_tasks"])


class RetryPathProbe(unittest.TestCase):
    """Episode.retry_path_probe on the real adapter interface (adapter.blockers patched)."""

    def probe_env(self, owners):
        e, c, ids, _ = setup(True, False)
        c.runtime.package["runtime"]["human_obstruction_recovery"] = dict(enabled=True)
        c.executor.adapter = NS(skills=object())
        seen = []

        class Adapter:
            def __init__(self, skills, task, binding, cfg):
                seen.append(dict(task=task, binding=deepcopy(binding)))
                binding["nominal_corridor_native_witnesses"] = "scratch"

            def blockers(self, stage):
                seen[-1]["stage"] = stage
                return list(owners(ids))

        return e, c, ids, seen, Adapter

    def test_robot_geom_blocks_other_blockers_do_not(self):
        e, c, ids, seen, Adapter = self.probe_env(
            lambda ids: [f"@geom:{ids['yam_left_tip_left_body']}", f"@geom:{ids['kitchen_preparation_counter_island_top_0']}"])
        record = fail(e, ids, **robot_blocked(ids))
        with patch("cooke.tasks.smores.obstruction_adapter.SmoresObstructionAdapter", Adapter):
            verdict = e.retry_path_probe(record)
            again = e.retry_path_probe(record)
        self.assertFalse(verdict["clear"])
        self.assertEqual(verdict["robot_blockers"], [f"@geom:{ids['yam_left_tip_left_body']}"])
        self.assertEqual(verdict["other_blockers"], [f"@geom:{ids['kitchen_preparation_counter_island_top_0']}"])
        self.assertIs(again, verdict)
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0]["task"], "PlaceChocolate")
        self.assertEqual(seen[0]["binding"], dict(item="s1", plate=1, material="choc"))
        self.assertEqual(seen[0]["stage"], "carry")
        self.assertNotIn("nominal_corridor_native_witnesses", record["witness"]["binding"])

    def test_only_fixture_left_counts_as_clear_of_the_robot(self):
        e, c, ids, seen, Adapter = self.probe_env(lambda ids: [f"@geom:{ids['kitchen_preparation_counter_island_top_0']}"])
        record = fail(e, ids, **robot_blocked(ids))
        with patch("cooke.tasks.smores.obstruction_adapter.SmoresObstructionAdapter", Adapter):
            self.assertTrue(e.retry_path_probe(record)["clear"])

    def test_task_without_material_corridor_is_not_probed(self):
        e, c, ids, seen, Adapter = self.probe_env(lambda ids: [])
        record = fail(e, ids, task="AssembleSkewer", **robot_blocked(ids))
        with patch("cooke.tasks.smores.obstruction_adapter.SmoresObstructionAdapter", Adapter):
            self.assertIsNone(e.retry_path_probe(record))
        self.assertEqual(seen, [])


if __name__ == "__main__":
    unittest.main()
