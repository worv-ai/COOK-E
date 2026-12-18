"""Opt-in sandwich-style attach for the scripted fruit person (FRUIT_PERSON_ATTACH)."""

import importlib
import os
import unittest
from unittest import mock

import numpy as np
from scipy.spatial.transform import Rotation

from cooke.tasks.fruit_skewer import person_attach as fa


class AttachTests(unittest.TestCase):
    def test_attach_is_opt_in(self):
        if os.environ.get("FRUIT_PERSON_ATTACH") is None:
            self.assertFalse(fa.ATTACH)

    def test_capture_radius_default(self):
        if os.environ.get("FRUIT_PERSON_ATTACH_CAPTURE_M") is None:
            self.assertAlmostEqual(fa.CAPTURE_M, 0.01)

    def test_other_tasks_keep_their_plans(self):
        for task in ("TakeOffTop_3", "PutPieceOnSaucer_kiwi", "HandSkewerToRobot_3"):
            self.assertIsNone(fa.plan(task, scene=None, h=None))

    def test_quaternion_is_wxyz(self):
        R = Rotation.from_euler("xyz", [10, -20, 30], degrees=True).as_matrix()
        q = fa._quat(R)
        back = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        self.assertTrue(np.allclose(back, R, atol=1e-9))

    def test_install_runs_welds_after_the_carry(self):
        calls = []

        class Human:
            def _carry(self):
                calls.append("carry")

        class Skills:
            scene = object()
            human = Human()
            model = data = None

        skills = Skills()
        welds = fa.install(skills)
        welds.apply = lambda: calls.append("welds")
        skills.human._carry()
        self.assertEqual(calls, ["carry", "welds"])
        self.assertIs(skills.human.stick_welds, welds)


class SkewerOrderTests(unittest.TestCase):
    def test_default_and_override(self):
        from cooke.tasks.fruit_skewer import scripted_person as ap

        with mock.patch.dict(os.environ, {"FRUIT_PERSON_SKEWER_ORDER": ""}):
            self.assertEqual(importlib.reload(ap).SKEWER_ORDER, [])
        with mock.patch.dict(os.environ, {"FRUIT_PERSON_SKEWER_ORDER": "3, 4,1,2"}):
            self.assertEqual(importlib.reload(ap).SKEWER_ORDER, ["3", "4", "1", "2"])
        importlib.reload(ap)


if __name__ == "__main__":
    unittest.main()


class HandoffGateTests(unittest.TestCase):
    class Scene:
        def __init__(self, shared):
            self.shared = shared

        def body(self, name):
            return 3 if (name == "holder_shared" and self.shared) else -1

    def test_v4_scene_has_no_handoffs_by_default(self):
        from cooke.tasks.fruit_skewer import state as st

        with mock.patch.dict(os.environ, {"FRUIT_PERSON_HANDOFFS": "auto"}):
            self.assertFalse(st.handoffs_offered(self.Scene(True)))
            self.assertTrue(st.handoffs_offered(self.Scene(False)))
        with mock.patch.dict(os.environ, {"FRUIT_PERSON_HANDOFFS": "1"}):
            self.assertTrue(st.handoffs_offered(self.Scene(True)))
        with mock.patch.dict(os.environ, {"FRUIT_PERSON_HANDOFFS": "0"}):
            self.assertFalse(st.handoffs_offered(self.Scene(False)))

    def test_prompt_without_handoffs_drops_only_those_lines(self):
        from cooke.tasks.fruit_skewer import qwen_person as q

        for family in (False, True):
            make = q.system_prompt_family if family else q.system_prompt
            full, cut = make(False, True), make(False, False)
            self.assertIn("TakeSkewerFromRobot", full)
            self.assertNotIn("TakeSkewerFromRobot", cut)
            self.assertNotIn("HandSkewerToRobot", cut)
            removed = [line for line in full.splitlines() if line not in cut.splitlines()]
            self.assertEqual(len(removed), 2)
            self.assertTrue(all(line.startswith(("TakeSkewerFromRobot", "HandSkewerToRobot")) for line in removed))
