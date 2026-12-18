"""Extra pose help must not replace a working normal plan or leak to another human."""
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch
import unittest

from cooke.tasks.fruit_skewer import skills as fs
from cooke.tasks.fruit_skewer import grasp_search
from cooke.tasks.fruit_skewer import motion_settings


class PoseFallbackTests(unittest.TestCase):
    def run_plan(self, succeeds):
        human = SimpleNamespace()
        calls = []

        def planner(task, scene, h):
            state = (fs.pose_assistance_active(), h.pose_relaxed)
            calls.append(state)
            if state == succeeds:
                return ['motion'], {'item': 'fruit'}
            raise fs.sk.SkillError('no natural pinch of a fruit reaches and turns onto the stick')

        with patch.object(motion_settings, 'ASSIST_POSE', False), patch.object(motion_settings, 'ASSIST_POSE_FALLBACK', True), \
                patch.object(motion_settings, 'POSE', True), patch.object(grasp_search, '_Pose', lambda h: nullcontext()), \
                patch.object(fs, 'plan', planner):
            result = fs.plan_with_assistance('SkewerPiece_fruit_3', object(), human)
            self.assertFalse(fs.pose_assistance_active())
        return human, calls, result

    def test_successful_first_pass_is_unchanged(self):
        human, calls, (_, info) = self.run_plan((False, False))
        self.assertEqual(calls, [(False, False)])
        self.assertFalse(human.assisted_pose_fallback)
        self.assertNotIn('assisted_pose_fallback', info)

    def test_existing_relaxed_pass_has_priority_over_assistance(self):
        human, calls, (_, info) = self.run_plan((False, True))
        self.assertEqual(calls, [(False, False), (False, True)])
        self.assertTrue(info['pose_relaxed'])
        self.assertFalse(human.assisted_pose_fallback)

    def test_assistance_runs_only_after_both_normal_passes_fail(self):
        human, calls, (_, info) = self.run_plan((True, True))
        self.assertEqual(calls, [(False, False), (False, True), (True, False), (True, True)])
        self.assertTrue(info['assisted_pose_fallback'])
        self.assertEqual(human.assisted_pose_fallback_attempts, 1)

    def test_nonreach_error_is_not_retried(self):
        with patch.object(motion_settings, 'ASSIST_POSE', False), patch.object(motion_settings, 'ASSIST_POSE_FALLBACK', True), \
                patch.object(grasp_search, '_Pose', lambda h: nullcontext()), \
                patch.object(fs, 'plan', side_effect=fs.sk.SkillError('hand is not free')) as planner:
            with self.assertRaisesRegex(fs.sk.SkillError, 'hand is not free'):
                fs.plan_with_assistance('task', object(), SimpleNamespace())
            self.assertEqual(planner.call_count, 1)

    def test_nested_human_scopes_restore_pose_and_wrist_preferences(self):
        helped = SimpleNamespace(assisted_pose_fallback=True)
        normal = SimpleNamespace(assisted_pose_fallback=False)
        with patch.object(motion_settings, 'ASSIST_POSE', False), patch.object(motion_settings, 'ASSIST_POSE_FALLBACK', True):
            with fs.assisted_pose_scope(helped):
                self.assertEqual(fs.thread_wrist_tolerance(), 8.)
                self.assertTrue(fs.natural_pose(.003, 25., (-8., 24.5)))
                self.assertFalse(fs.natural_pose(.005, 25., (-8., 24.5)))
                with fs.assisted_pose_scope(normal):
                    self.assertEqual(fs.thread_wrist_tolerance(), 5.)
                    self.assertFalse(fs.natural_pose(.003, 25., (-8., 24.5)))
                self.assertEqual(fs.thread_wrist_tolerance(), 8.)
            self.assertEqual(fs.thread_wrist_tolerance(), 5.)


if __name__ == '__main__':
    unittest.main()
