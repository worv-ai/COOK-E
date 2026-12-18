"""Native MuJoCo dose/fall fixture with the exact flat-task thermal parameters."""

from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cooke.tasks.smores.task import flat_params
from cooke.tasks.smores.common import HeatSessionTracker
from cooke.tasks.smores.heat import HeatZone, GrillHeatRuntime, add_grill_visual_geoms


def fixture():
    root = ET.fromstring('''<mujoco><option timestep="0.01" gravity="0 0 -9.81"/>
      <worldbody><body name="rod" pos="0 0 0.1"><geom type="sphere" size="0.001" contype="0" conaffinity="0"/></body>
      <body name="food" pos="0 0 0.1"><freejoint/><geom type="box" size="0.0275 0.0225 0.005" mass="0.0075"/>
      </body></worldbody><equality><weld name="mount" body1="rod" body2="food"/></equality></mujoco>''')
    params = flat_params()
    add_grill_visual_geoms(root, ["food"], params)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    zone = HeatZone.from_box([0, 0, .1], np.eye(3).ravel(), [.1625, .0875, .1])
    heat = GrillHeatRuntime(model, data, ["food"], params, zone)
    sessions = HeatSessionTracker(["food"], params.stages.success_start_s, params.stages.fall_s)
    return model, data, heat, sessions


def step(model, data, heat, sessions, seconds):
    for _ in range(round(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        heat.update(model.opt.timestep)
        sessions.update(data.time, heat.last_heated, {"food": heat.dose("food")}, model.opt.timestep)


def move_out(model, data, heat, sessions):
    model.body_pos[model.body("rod").id, 0] = .5
    data.qpos[0] = .5
    mujoco.mj_forward(model, data)
    heat.update(0)
    sessions.update(data.time, heat.last_heated, {"food": heat.dose("food")}, model.opt.timestep)


class NativeThermal(unittest.TestCase):
    def test_first_exit_window_and_reentry(self):
        success = flat_params().stages.success_start_s
        for exposure, expected in ((success - .1, False), (success + .1, True)):
            model, data, heat, sessions = fixture()
            step(model, data, heat, sessions, exposure)
            move_out(model, data, heat, sessions)
            self.assertEqual(sessions.roast_ok_at_exit("food", False), expected)
            if expected:
                model.body_pos[model.body("rod").id, 0] = 0
                data.qpos[0] = 0
                mujoco.mj_forward(model, data)
                heat.update(0)
                sessions.update(data.time, heat.last_heated, {"food": heat.dose("food")}, .01)
                self.assertTrue(sessions.violated("food"))
                self.assertFalse(sessions.roast_ok_at_exit("food", False))

    def test_fall_releases_the_native_mount_and_food_falls(self):
        model, data, heat, sessions = fixture()
        step(model, data, heat, sessions, heat.p.stages.fall_s)
        self.assertFalse(data.eq_active[model.equality("mount").id])
        height = float(data.qpos[2])
        step(model, data, heat, sessions, .1)
        self.assertLess(data.qpos[2], height-.01)
        self.assertEqual(heat.stage("food"), "melt_fall")


if __name__ == "__main__":
    unittest.main()
