"""Integration of the Human skill fix, the decision retry guard and live control.

Skill blocker records must reach the decision cause categories, and an
operator live-control start/retry must never be withheld by the retry guard.
No API, no physics step.
"""
from copy import deepcopy
import unittest
from unittest.mock import patch

from test_smores_human_retry import WORKTOP_REFUSAL, fail, guarded, physical_filter
from cooke.tasks.smores.adapter import structured_blocker_fields

PHYSICAL = dict(PlaceChocolate="", ParkHeldMaterial="", PlaceBottomCracker="")


def nominal_robot_result(row, *, top_level=True):
    """As produced by HumanObstructionRecovery.fail + SmoresTaskExecutor for a nominal Robot refusal."""
    event = {k: v for k, v in row.items() if k not in ("reason", "blockers", "branch", "t")}
    event.update(t=row["t"], branch="obstruction_blocked", reason="protected_or_owned_obstruction",
                 blockers=[r["owner"] for r in row["blockers"]], blocker_details=row["blockers"])
    result = dict(ok=False, motion_ok=False, task_satisfied=False,
                  motion_error="physical obstruction: protected_or_owned_obstruction",
                  result="physical obstruction: protected_or_owned_obstruction", recovery_events=[event])
    if top_level:
        result.update(structured_blocker_fields(dict(obstruction_blocker=row), row["t"]))
    return result


class StructuredFieldsOnTheResult(unittest.TestCase):
    def test_only_a_record_from_this_failure_is_surfaced(self):
        row = dict(t=10., blocker_role="robot", blocker_geom=207, blocker_part="gripper", blocker_side="left",
                   blockers=[dict(role="robot", geom=207), dict(role="robot", geom=204)])
        fields = structured_blocker_fields(dict(obstruction_blocker=row), 10.01)
        self.assertEqual((fields["blocker_role"], fields["blocker_geom"], fields["blocker_geoms"]),
                         ("robot", 207, [207, 204]))
        self.assertEqual(structured_blocker_fields(dict(obstruction_blocker=row), 12.), {})
        self.assertEqual(structured_blocker_fields({}, 10.), {})


class OperatorRetryBypassesTheGuard(unittest.TestCase):
    def blocked_twice(self):
        e, c, calls, observations, ids = guarded()
        c.agent.candidates = lambda **kwargs: dict(PHYSICAL)
        c.agent.candidate_details = {t: deepcopy(c.offers[t]) for t in PHYSICAL}
        fail(e, ids)
        fail(e, ids, now=100.01)
        return e, c, calls, ids

    def test_guard_still_withholds_the_model_re_choice(self):
        e, c, calls, ids = self.blocked_twice()
        with patch("scripts.run.smores.human_timing.HumanTiming.filter", side_effect=physical_filter):
            available = e.human_candidates()
        self.assertTrue(available["PlaceChocolate"].startswith("not offered now"))

    def test_operator_live_start_reaches_the_executor_and_restores_the_guard(self):
        e, c, calls, ids = self.blocked_twice()
        e.live, e.human_coordinator = None, None
        command = dict(type="start_task", task_id="PlaceChocolate", binding=None,
                       live_control=dict(source="retry", attempt=1))
        with patch("scripts.run.smores.human_timing.HumanTiming.filter", side_effect=physical_filter):
            reason = e.live_start(command, "retry")
        self.assertIsNone(reason)
        self.assertEqual([row["task_id"] for row in calls], ["PlaceChocolate"])
        self.assertEqual(e.retry_admission["bypassed_for"], "live-control:retry")
        self.assertIsNone(e.retry_guard_bypass)
        self.assertTrue(e.command_results[-1]["executed"])
        c.executor.current = None
        c.agent.candidates = lambda **kwargs: dict(PHYSICAL)
        with patch("scripts.run.smores.human_timing.HumanTiming.filter", side_effect=physical_filter):
            available = e.human_candidates()
        self.assertTrue(available["PlaceChocolate"].startswith("not offered now"))


class FeedbackCategoriesFromSkillRecords(unittest.TestCase):
    """Tiny scene: the skill's structured record reaches failure_feedback's category."""

    def feedback(self, result):
        e, c, calls, observations, ids = guarded()
        fail(e, ids, **result)
        fail(e, ids, now=100.01, **result)
        with patch("scripts.run.smores.human_timing.HumanTiming.filter", side_effect=physical_filter):
            e.human_control(100.02, skill_ended=True)
        return observations[0]["failure_feedback"]

    def test_robot_hand_and_worktop(self):
        _, _, _, _, ids = guarded()
        hand = ids["yam_left_tip_left_body"]
        row = dict(t=100., blocker_role="robot", blocker_geom=hand, blocker_part="gripper", blocker_side="left",
                   blockers=[dict(role="robot", geom=hand, owner=f"@geom:{hand}")])
        self.assertEqual(self.feedback(nominal_robot_result(row))["cause_category"], "robot_left_hand")
        self.assertEqual(self.feedback(nominal_robot_result(row, top_level=False))["cause_category"],
                         "robot_left_hand")
        top = ids["kitchen_preparation_counter_island_top_0"]
        segment = dict(motion_error=WORKTOP_REFUSAL.format(top), blocker_role="fixture", blocker_geom=top)
        self.assertEqual(self.feedback(segment)["cause_category"], "fixed_worktop")


if __name__ == "__main__":
    unittest.main()
