"""Reachable shifted endpoints must also have a clear complete transfer route."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np

from cooke.tasks.fruit_skewer import skills as fs
from cooke.tasks.fruit_skewer import grasp_search


class ShiftedTransferTests(unittest.TestCase):
    def test_selects_same_best_clear_shift_without_testing_worse_routes(self):
        candidates = [(score, str(score), {}) for score in (4., 1., 3., 2.)]
        calls = []

        def preview(shift):
            calls.append(shift)
            return shift != '1.0', [{'gap_mm': 5. if shift != '1.0' else -2.}]

        chosen = fs.select_clear_shift(candidates, preview)
        self.assertEqual(chosen[0], 2.)
        self.assertEqual(calls, ['1.0', '2.0'])
        self.assertIsNone(candidates[0][2]['valid'])
        self.assertFalse(candidates[0][2]['route_checked'])

    def test_no_clear_candidate_returns_none(self):
        candidates = [(1., 'one', {}), (2., 'two', {})]
        self.assertIsNone(fs.select_clear_shift(candidates, lambda shift: (False, [])))
        self.assertTrue(all(not row[2]['valid'] and row[2]['route_checked'] for row in candidates))

    def run_preview(self, gaps, *, residual=0., fail=False):
        points = {'l': np.zeros(3), 'r': np.zeros(3)}
        body = SimpleNamespace(T=np.eye(4), names=['joint'], engaged={},
                               pinch=lambda side: points[side],
                               save=lambda: deepcopy(points))
        body.restore = lambda saved: (points.clear(), points.update(deepcopy(saved)))
        body.ik = SimpleNamespace(set_base=lambda base: None)
        natural = SimpleNamespace(bowl_grasps={'l': (np.eye(3), .5), 'r': (np.eye(3), .6)},
                                  pending='original pending', refused='original refusal')
        h = SimpleNamespace(body=body, natural=natural, phase_name='original phase',
                            fruit_previewing=False, objects_h=lambda: {},
                            frame=SimpleNamespace(point=lambda p: p, world_point=lambda p: p,
                                                  world_rotation=lambda r: r))
        moves = []

        def move(targets, objects):
            moves.append(deepcopy(targets))
            natural.pending = 'preview pending'
            natural.refused = 'preview refusal'
            if fail:
                return None, None, 'unreachable'
            for side, target in targets.items():
                points[side] = np.array([target[k] for k in ('x', 'y', 'z')])
                if side == 'r':
                    points[side][0] += residual
            return [np.zeros(1)], [], None

        h._move = move
        scene = SimpleNamespace(on=lambda stick: ['kiwi_1'])
        checks = []

        class Query:
            def __init__(self, *args):
                pass

            def trajectory_gap(self, frames, names, carried, side, **kwargs):
                checks.append((len(frames), carried, kwargs))
                return dict(gap_mm=gaps[min(len(checks)-1, len(gaps)-1)])

        with patch('cooke.tasks.fruit_skewer.grasp_clearance.PinchClearance', Query), \
                patch.object(grasp_search, 'set_grasp'):
            result = fs.preview_shifted_transfer(h, scene, 'r', ('skewer_3', 'l'),
                                                np.array([.1, 0., 0.]), np.array([.2, 0., 0.]), np.eye(3))
        np.testing.assert_array_equal(points['l'], np.zeros(3))
        np.testing.assert_array_equal(points['r'], np.zeros(3))
        self.assertEqual(natural.pending, 'original pending')
        self.assertEqual(natural.refused, 'original refusal')
        self.assertEqual(h.phase_name, 'original phase')
        self.assertFalse(h.fruit_previewing)
        return result, checks, moves

    def test_torso_collision_rejects_reachable_endpoints(self):
        (valid, trials), checks, _ = self.run_preview([-20.])
        self.assertFalse(valid)
        self.assertEqual(len(trials), 3)
        self.assertTrue(all(c[2]['check_carried_environment'] for c in checks))
        self.assertEqual(checks[0][0], 2)
        self.assertEqual(checks[0][1], ['skewer_3', 'kiwi_1'])

    def test_elevated_route_can_pass_after_direct_collision(self):
        (valid, trials), checks, _ = self.run_preview([-.5, 2.])
        self.assertTrue(valid)
        self.assertEqual(trials[-1]['height_m'], .03)
        self.assertEqual(checks[-1][0], 4)

    def test_clear_path_still_requires_endpoint_accuracy(self):
        (valid, _), _, _ = self.run_preview([5.], residual=.005)
        self.assertFalse(valid)

    def test_failed_holding_move_does_not_try_fruit_motion(self):
        (valid, trials), checks, moves = self.run_preview([5.], fail=True)
        self.assertFalse(valid)
        self.assertEqual(checks, [])
        self.assertTrue(all(list(move) == ['l'] for move in moves))
        self.assertTrue(all(trial['error'] == 'unreachable' for trial in trials))


if __name__ == '__main__':
    unittest.main()
