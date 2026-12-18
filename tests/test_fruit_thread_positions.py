"""A shifted threading pose needs both endpoints and must not change live targets."""
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np

from cooke.tasks.fruit_skewer import skills as fs
from cooke.tasks.fruit_skewer import motion_settings


class ThreadPositionTests(unittest.TestCase):
    def fixture(self):
        h = SimpleNamespace(body=SimpleNamespace(engaged={'l': np.zeros(3)}, T=np.eye(4),
                                                 pinch=lambda side: np.zeros(3)),
                            frame=SimpleNamespace(world_point=lambda p: p, point=lambda p: p,
                                                  world_rotation=lambda r: r))
        scene = SimpleNamespace(on=lambda stick: ['kiwi_1'])
        query = SimpleNamespace(carried_body_gap=lambda *a, **k: .005)
        return h, scene, query

    def run_probe(self, h, scene, query, probe):
        return fs.probe_thread_offsets(h, scene, 'r', ('skewer_3', 'l'),
                                       [np.array([.1, 0., 0.]), np.array([.2, 0., 0.])],
                                       np.eye(3), .5, (-8., 24.5), query, probe)

    def test_shift_can_resolve_both_endpoints_without_relaxing_limits(self):
        h, scene, query = self.fixture()
        original = h.body.engaged['l']
        def probe(human, side, target, rotation, closure, arm_out, **kwargs):
            shift = human.body.engaged['l']
            arm_out.update(wrist_rotation=rotation, joints=[], peer_miss=.001)
            return .002, 20. if shift[0] < -.02 else 26.
        selected, trials = self.run_probe(h, scene, query, probe)
        self.assertIs(h.body.engaged['l'], original)
        self.assertIsNotNone(selected)
        self.assertLess(selected[1][0], -.02)
        self.assertFalse(trials[0]['valid'])
        self.assertTrue(all(len(t['endpoints']) == 2 for t in trials))

    def test_second_endpoint_or_peer_miss_or_collision_still_refuses(self):
        for failure in ('second_endpoint', 'peer', 'collision'):
            with self.subTest(failure=failure):
                h, scene, query = self.fixture()
                def probe(human, side, target, rotation, closure, arm_out, **kwargs):
                    arm_out.update(wrist_rotation=rotation, joints=[],
                                   peer_miss=.005 if failure == 'peer' else .001)
                    unshifted = target - human.body.engaged['l']
                    return (.005 if failure == 'second_endpoint' and unshifted[0] > .15 else .002), 20.
                if failure == 'collision':
                    query.carried_body_gap = lambda *a, **k: .0005
                selected, trials = self.run_probe(h, scene, query, probe)
                self.assertIsNone(selected)
                self.assertTrue(all(not t['valid'] for t in trials))

    def test_probe_exception_restores_peer_target(self):
        h, scene, query = self.fixture()
        original = h.body.engaged['l']
        def fail(*a, **k):
            raise RuntimeError('probe failed')
        with self.assertRaises(RuntimeError):
            self.run_probe(h, scene, query, fail)
        self.assertIs(h.body.engaged['l'], original)

    def test_offsets_rotate_with_body_and_remain_bounded(self):
        with patch.object(motion_settings, 'THREAD_FORWARD_M', .05):
            x = fs.thread_position_offsets([1., 0., 0.])
            y = fs.thread_position_offsets([0., 1., 0.])
        for a, b in zip(x, y):
            np.testing.assert_allclose(fs.yaw_rotation(90.) @ a, b, atol=1e-12)
            self.assertLessEqual(np.linalg.norm(a), .05)

    def test_extended_offsets_preserve_default_and_rotate_with_body(self):
        default = fs.thread_position_offsets([1., 0., 0.])
        extended = fs.thread_position_offsets([1., 0., 0.], extended=True)
        rotated = fs.thread_position_offsets([0., 1., 0.], extended=True)
        np.testing.assert_array_equal(default, extended[:len(default)])
        self.assertEqual(len(extended), len(default) + 9)
        for a, b in zip(extended, rotated):
            np.testing.assert_allclose(fs.yaw_rotation(90.) @ a, b, atol=1e-12)
            self.assertLessEqual(np.linalg.norm(a), .079)
        self.assertTrue(any(np.allclose(a, [-.05, .03, 0.]) for a in extended))


if __name__ == '__main__':
    unittest.main()
