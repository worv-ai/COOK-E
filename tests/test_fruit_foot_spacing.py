"""Human foot assistance screens the played joint path using native geometry."""
import unittest

import mujoco
import numpy as np

from cooke.human.natural_human import assist_foot_spacing
from cooke.human.scripted_human import gr1_dex_model


class FootSpacingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = gr1_dex_model()
        cls.names = [cls.model.joint(j).name for j in range(cls.model.njnt)
                     if '_leg_' in cls.model.joint(j).name]

    def crossing_path(self):
        pose = {'l_leg_hip_roll': .00455, 'l_leg_hip_yaw': -.26758,
                'l_leg_hip_pitch': -.03741, 'l_leg_knee_pitch': -.00918,
                'l_leg_ankle_pitch': .04528, 'l_leg_ankle_roll': -.00438,
                'r_leg_hip_roll': -.001, 'r_leg_hip_yaw': .12260,
                'r_leg_hip_pitch': -.01786, 'r_leg_knee_pitch': -.00204,
                'r_leg_ankle_pitch': .01972, 'r_leg_ankle_roll': .00099}
        return np.sin(np.linspace(0, np.pi, 33))[:, None] ** 2 * np.array(
            [pose[name] for name in self.names])

    def gap(self, frames):
        data = mujoco.MjData(self.model)
        adr = [self.model.joint(name).qposadr[0] for name in self.names]
        geoms = [self.model.geom(name).id for name in ('geom_left_A1_col', 'geom_right_A1_col')]
        gaps = []
        for row in frames:
            data.qpos[adr] = row
            mujoco.mj_kinematics(self.model, data)
            gaps.append(mujoco.mj_geomDistance(self.model, data, *geoms, .1, None))
        return min(gaps)

    def test_clear_standing_path_remains_exactly_unchanged(self):
        path = np.zeros((33, len(self.names)))
        actual, report = assist_foot_spacing(self.model, self.names, path)
        np.testing.assert_array_equal(actual, path)
        self.assertEqual(report['angle_deg'], 0.)

    def test_native_overlap_is_removed_without_changing_endpoints_or_other_joints(self):
        path = self.crossing_path()
        original = path.copy()
        self.assertLess(self.gap(path), 0.)
        actual, report = assist_foot_spacing(self.model, self.names, path)
        self.assertGreaterEqual(self.gap(actual), .003)
        self.assertGreater(report['angle_deg'], 0.)
        self.assertLessEqual(report['angle_deg'], 3.)
        np.testing.assert_array_equal(path, original)
        np.testing.assert_array_equal(actual[[0, -1]], path[[0, -1]])
        for column, name in enumerate(self.names):
            if name.endswith(('hip_roll', 'ankle_roll')):
                low, high = self.model.joint(name).range
                self.assertTrue(np.all((actual[:, column] >= low) & (actual[:, column] <= high)))
            else:
                np.testing.assert_array_equal(actual[:, column], path[:, column])

    def test_insufficient_bound_refuses_instead_of_returning_colliding_motion(self):
        with self.assertRaisesRegex(ValueError, 'no collision-clear assisted foot spacing'):
            assist_foot_spacing(self.model, self.names, self.crossing_path(), max_angle_deg=0.)

    def test_endpoint_collision_cannot_be_hidden_by_midstep_correction(self):
        path = self.crossing_path()
        path[0] = path[len(path)//2]
        with self.assertRaisesRegex(ValueError, 'no collision-clear assisted foot spacing'):
            assist_foot_spacing(self.model, self.names, path)


if __name__ == '__main__':
    unittest.main()
