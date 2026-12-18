"""Angular in-grasp help preserves the plug position and physical piercing state."""
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from cooke.tasks.fruit_skewer.person_assistance import HumanTipGuide


class TipOrientationTests(unittest.TestCase):
    def fixture(self, *, offset=None):
        offset = np.zeros(3) if offset is None else np.asarray(offset)
        rotation = Rotation.from_euler('z', 26., degrees=True).as_matrix()
        pivot = np.array([.13, .004, 0.])
        root = pivot - rotation @ offset
        h = SimpleNamespace(phase_name='sight along the stick (30 mm out)',
            robot_touched=lambda: set(), _hand_pose=lambda side: (np.zeros(3), np.eye(3)),
            attached={'stick': ('l', np.zeros(3), np.eye(3)), 'fruit': ('r', root, rotation)})
        scene = SimpleNamespace(skewers=['stick'], pieces=['fruit'], on=lambda s: [],
            pierced_by=lambda p: None, half_len=lambda p: .01, body=lambda p: 0,
            data=SimpleNamespace(xpos=np.array([root.copy()])),
            stick=lambda s: (np.zeros(3), np.array([1., 0., 0.]), .1, -.1))

        def plug(piece):
            _, position, orientation = h.attached[piece]
            scene.data.xpos[0] = position
            return position + orientation @ offset, orientation[:, 0]

        scene.plug_pose = plug
        guide = HumanTipGuide(lateral=False, orientation=True)
        guide.contact_query.robot_contacts = lambda scene: set()
        return guide, scene, h

    def test_aligns_channel_without_moving_plug_or_inserting(self):
        guide, scene, h = self.fixture(offset=[0., .003, 0.])
        initial, _ = scene.plug_pose('fruit')
        for _ in range(100):
            guide.update(scene, h, .01)
            np.testing.assert_allclose(scene.plug_pose('fruit')[0], initial, atol=1e-12)
        _, channel = scene.plug_pose('fruit')
        self.assertGreater(channel[0], .99999)
        self.assertLessEqual(guide.stats['max_angular_step_deg'], .50000001)
        self.assertLessEqual(guide.stats['max_grasp_rotation_deg'], 35.000001)
        self.assertEqual(guide.stats['correction_samples'], 0)
        self.assertIsNone(scene.pierced_by('fruit'))

    def test_persistent_error_cannot_exceed_total_rotation_limit(self):
        guide, scene, h = self.fixture()
        point, channel = scene.plug_pose('fruit')
        scene.plug_pose = lambda p: (point, channel)
        for _ in range(300):
            guide.update(scene, h, .1)
        self.assertLessEqual(guide.stats['max_grasp_rotation_deg'], 35.000001)
        self.assertLessEqual(guide.stats['max_angular_step_deg'], .50000001)

    def test_robot_pause_pierce_and_phase_gates_block_rotation(self):
        for mode in ('robot', 'robot_link', 'paused', 'pierced', 'phase', 'far'):
            guide, scene, h = self.fixture()
            initial = h.attached['fruit'][2].copy()
            if mode == 'robot': h.robot_touched = lambda: {'stick'}
            elif mode == 'robot_link': guide.contact_query.robot_contacts = lambda scene: {'fruit'}
            elif mode == 'paused': h._execution_paused = True
            elif mode == 'pierced': scene.pierced_by = lambda p: 'stick'
            elif mode == 'phase': h.phase_name = 'push it down the stick'
            else: h.attached['fruit'][1][0] = .3
            guide.update(scene, h, .01)
            np.testing.assert_array_equal(h.attached['fruit'][2], initial)

    def test_rotation_persists_after_pierce_and_origin_clears_on_release(self):
        guide, scene, h = self.fixture()
        guide.update(scene, h, .01)
        adjusted = h.attached['fruit'][2].copy()
        scene.pierced_by = lambda p: 'stick'
        guide.update(scene, h, .01)
        np.testing.assert_array_equal(h.attached['fruit'][2], adjusted)
        h.attached.pop('fruit')
        guide.update(scene, h, .01)
        self.assertNotIn('fruit', guide.rotation_origins)


if __name__ == '__main__':
    unittest.main()
