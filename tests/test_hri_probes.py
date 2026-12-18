"""The model robot's contact and refusal texts (cooke/robot/model_robot_eef.py)."""

from __future__ import annotations

import unittest

import numpy as np


class ContactTextTest(unittest.TestCase):
    """model_robot_eef's opt-in neutral contact texts; internal names are omitted in both styles."""

    def test_contact_categories_and_neutral_person_text(self):
        from unittest import mock

        from cooke.robot import model_robot_eef as me

        stop = [("left", "blocked", "rh_rfmiddle with yam_left_tip_left, 5 mm")]
        hit = "collision (right arm: rh_lfmiddle with yam_right_gripper at 6% of the path)"
        own = "collision (right arm: yam_left_link4 with yam_right_link4 at 100% of the path)"
        with mock.patch.object(me, "CONTACT_TEXT", "default"):
            self.assertIn("stopped by contact on the way (the person's right hand", me.outcome_text(stop))
            self.assertIn("collision predicted on the tested path", me.refusal_text("right", hit))
        with mock.patch.object(me, "CONTACT_TEXT", "neutral"):
            self.assertIn("paused on contact with the person's right hand", me.outcome_text(stop))
            self.assertIn("collision predicted on the tested path", me.refusal_text("right", hit))
            self.assertIn("collision predicted on the tested path", me.refusal_text("right", own))
        for style in ("default", "neutral"):
            with mock.patch.object(me, "CONTACT_TEXT", style):
                for text in (me.outcome_text(stop), me.refusal_text("right", hit), me.refusal_text("right", own)):
                    self.assertNotIn("pose unreachable", text)
                    self.assertNotIn("nothing was damaged", text)
                    self.assertNotIn("within a few seconds", text)
                    self.assertIn(
                        "Reachability of the object or destination by other approaches remains undetermined", text
                    )

    def test_ik_failure_is_a_solver_result_not_a_measured_arm_pose(self):
        from cooke.robot import model_robot_eef as me
        from cooke.robot.model_robot_exec import EefExecutor

        executor = object.__new__(EefExecutor)
        executor.index = lambda side: 0
        executor._solve = lambda *args: (None, "none", 0.009, 11.0)
        motion, side, status = executor.plan({"left": (np.zeros(3), np.eye(3))}, {})
        text = me.refusal_text(side, status)
        self.assertIsNone(motion)
        self.assertIn("IK search found no solution within tolerance", text)
        self.assertIn("best candidate error: position 0.9 cm, orientation 11 deg", text)
        self.assertIn("tolerances: 1.0 cm, 3 deg", text)
        self.assertIn("Neither arm moved", text)
        self.assertNotIn("pose unreachable", text)
        self.assertIn("Reachability of the object or destination by other approaches remains undetermined", text)

    def test_execution_stop_and_settling_are_not_planning_refusals(self):
        from cooke.robot import model_robot_eef as me

        for status in ("blocked", "timeout", "settled", "jaw_timeout"):
            text = me.outcome_text([("left", status, "5 mm")])
            self.assertTrue(text.startswith("Execution:"))
            self.assertNotIn("Neither arm moved", text)
            self.assertNotIn("pose unreachable", text)
            self.assertIn("Reachability of the object or destination by other approaches remains undetermined", text)

    def test_food_identifiers_stay_out_of_policy_feedback(self):
        from unittest import mock
        from cooke.robot import model_robot_eef as me

        for style in ("default", "neutral"):
            with mock.patch.object(me, "CONTACT_TEXT", style):
                detail = "yam_left_tip_left with prop_bread_3_object, 5 mm"
                stopped = me.outcome_text([("left", "blocked", detail)])
                refused = me.refusal_text("left", "collision (left arm: " + detail + ")")
                for text in (stopped, refused):
                    self.assertNotIn("bread", text)
                    self.assertNotIn("yam_left_tip", text)
                    self.assertIn("an obstacle", text)
                    self.assertIn("5 mm", text)


if __name__ == "__main__":
    unittest.main()
