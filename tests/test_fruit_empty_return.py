"""Changing an empty wrist must leave the loaded hand and contact screen intact."""
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np

from cooke.tasks.fruit_skewer import skills as fs
from cooke.tasks.fruit_skewer import grasp_search
from cooke.tasks.fruit_skewer import motion_settings
from cooke.tasks.fruit_skewer import pick_plans


class EmptyReturnTests(unittest.TestCase):
    def human(self):
        return SimpleNamespace(
            body=SimpleNamespace(held={'l': 'skewer_3', 'r': None}, closure={'r': .8}),
            natural=SimpleNamespace(index_pinches={'r': object()},
                                    bowl_grasps={'l': (np.eye(3), .2), 'r': (np.eye(3), .8)}),
            frame=SimpleNamespace(rotation=lambda r: r),
            attached={'skewer_3': object()}, phase_name='hand back beside you')

    def test_only_released_hand_rotates_with_actual_open_closure(self):
        h, info = self.human(), {}
        original = h.natural.bowl_grasps['l']
        rotation = fs.yaw_rotation(45.)
        with patch.object(pick_plans, 'ready_point', return_value=lambda h: np.ones(3)), \
                patch.object(grasp_search, 'heading', return_value=np.array([1., 0., 0.])), \
                patch.object(grasp_search, 'pinch_rotation', return_value=rotation) as make_rotation:
            fs.prepare_empty_return(None, h, 'r', 'skewer_3', info)
        self.assertIs(h.natural.bowl_grasps['l'], original)
        self.assertEqual(make_rotation.call_args.args[1], .8)
        np.testing.assert_array_equal(h.natural.bowl_grasps['r'][0], rotation)
        self.assertEqual(h.body.held, {'l': 'skewer_3', 'r': None})
        self.assertTrue(info['return_wrist_reset'])

    def test_still_held_fruit_refuses_before_changing_wrist(self):
        h = self.human()
        h.body.held['r'] = 'grape_red_1'
        with patch.object(grasp_search, 'set_grasp') as change:
            with self.assertRaises(fs.sk.SkillError):
                fs.prepare_empty_return(None, h, 'r', 'skewer_3', {})
            change.assert_not_called()

    def test_return_trajectory_is_screened_when_enabled(self):
        h = self.human()
        with patch.object(motion_settings, 'RETURN_WRIST_RESET', True):
            self.assertTrue(fs.guarded_fruit_phase(h))
        with patch.object(motion_settings, 'RETURN_WRIST_RESET', False):
            self.assertFalse(fs.guarded_fruit_phase(h))

    def test_return_after_serving_does_not_query_a_missing_held_skewer(self):
        h = self.human()
        h.attached = {}
        with patch.object(motion_settings, 'RETURN_WRIST_RESET', True):
            self.assertFalse(fs.guarded_fruit_phase(h))


if __name__ == '__main__':
    unittest.main()
