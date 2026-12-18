"""Latency-aware start delay (DecisionSchedule.issue; Sandwich).

With initial_order human_first the person's second decision waited for the robot's first ANSWER to apply. With
latency-aware (charged) robot timing that answer applies only after the robot's thinking time, so he stood idle from
his first job's end until then: 3-35 s in 23 of the 24 latency-aware Sandwich runs (one: 7.8 -> 42.6 s). He now
waits only until the robot's first request is sent, as S'mores (it marks the robot when it asks), Fruit, Cleanup and
Canape (they gate only the robot) already do."""

from types import SimpleNamespace as NS
import sys
from pathlib import Path
import unittest

from cooke.runtime.run_schedule import DecisionSchedule

ROOT = Path(__file__).resolve().parents[1]


class ScheduleIssueTest(unittest.TestCase):
    def test_first_actor_goes_on_once_the_second_has_asked(self):
        s = DecisionSchedule("human_first", 0.0)
        s.mark("human", 0.0)
        self.assertTrue(s.allows("robot", 0.0))
        self.assertFalse(s.allows("human", 7.8))
        s.issue("robot", 0.0)
        self.assertTrue(s.allows("human", 7.8))
        s.mark("robot", 42.6)
        self.assertEqual(s.applied, {"human": 0.0, "robot": 42.6})
        self.assertTrue(s.allows("human", 42.6) and s.allows("robot", 42.6))

    def test_gap_still_counts_from_the_first_application(self):
        for order, first, second in (("human_first", "human", "robot"), ("robot_first", "robot", "human")):
            s = DecisionSchedule(order, 0.1)
            s.mark(first, 20)
            self.assertFalse(s.allows(second, 20.099))
            self.assertTrue(s.allows(second, 20.1))
            s.issue(second, 20.1)
            self.assertTrue(s.allows(first, 20.1))
            self.assertFalse(s.allows(second, 20.0))

    def test_mark_alone_keeps_the_old_rule(self):
        """S'mores never calls issue: it marks the robot when it asks, which counts as issued too."""
        s = DecisionSchedule("human_first", 0.0)
        s.mark("human", 0.0)
        self.assertFalse(s.allows("human", 1.0))
        s.mark("robot", 1.0)
        self.assertTrue(s.allows("human", 1.0))

    def test_hybrid_run_robot_decision_issues_the_first_request(self):
        sys.path.insert(0, str(ROOT / "scripts/run"))
        from scripts.run import hybrid_run as hr

        for pending, decisions, issued in ((None, [], False), (dict(t_issue=0.0), [], True), (None, [{}], True)):
            with self.subTest(pending=pending, decisions=decisions):
                ep = hr.Episode.__new__(hr.Episode)
                ep.args = NS(human_only=False)
                ep.partner_kind, ep.robot_frozen_at, ep.progress_wall, ep.in_call = "robot", None, 0.0, False
                ep.schedule = DecisionSchedule("human_first", 0.0)
                ep.schedule.mark("human", 0.0)
                run = NS(pending=None, decisions=[])

                def update(targets, run=run, pending=pending, decisions=decisions):
                    run.pending, run.decisions = pending, decisions

                ep.robot = NS(run=run, update=update, request_enabled=None, defer_application=False)
                ep.robot_decision(0.0, {})
                self.assertIs(ep.robot.request_enabled, True)
                self.assertEqual("robot" in ep.schedule.issued, issued)
                self.assertEqual(ep.schedule.allows("human", 7.8), issued)


if __name__ == "__main__":
    unittest.main()
