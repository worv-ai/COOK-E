"""GR1 planar physics, PICO input guards and the moving base."""

from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from cooke.human.gr1_end_effectors import gr1_scene_with_tools
from cooke.human.gr1_mobile_base import Gr1MobileBase, MOBILE_JOINTS

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "assets/fourier/gr1_robosuite/scene_gr1.xml"


class FakeXR:
    def __init__(self):
        self.axes = np.zeros((2, 2))
        self.stamp = 1
        self.x = False

    def get_timestamp_ns(self):
        return self.stamp

    def get_joystick_state(self, side):
        return self.axes[0 if side == "left" else 1]

    def get_button_state_by_name(self, name):
        assert name == "X"
        return self.x


class Gr1MobileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gr1_scene_with_tools(str(SCENE), "gripper", gr1_base="mobile") as (path, _):
            cls.xml = Path(path).read_text()

    def setUp(self):
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        mujoco.mj_forward(self.model, self.data)
        self.xr = FakeXR()
        self.control = Gr1MobileBase(self.model, self.data, self.xr)
        self.targets = {"panda_joint1": 0.321}
        self.tick = 0

    def step(self, count=1, fresh=True):
        for _ in range(count):
            self.tick += 1
            if fresh:
                self.xr.stamp += 1
            self.control.update(self.targets, now=self.tick * 0.01)
            for name in MOBILE_JOINTS:
                self.data.ctrl[self.model.actuator(name).id] = self.targets[name]
            for _ in range(5):
                mujoco.mj_step(self.model, self.data)

    def test_translation_rotation_and_stop_preserve_pose_and_other_targets(self):
        self.step(30)
        for name in ("left_gripper_finger_a", "right_gripper_finger_a"):
            self.assertAlmostEqual(self.data.joint(name).qpos[0], 0.04, delta=0.001)
        self.xr.axes[0, 1] = 1
        self.step(100)
        self.assertGreater(self.data.qpos[self.control.qadr][0], 0.12)
        self.xr.axes[:] = 0
        self.step(80)
        stopped = self.data.qpos[self.control.qadr].copy()
        target = self.control.q.copy()
        self.step(80)
        np.testing.assert_array_equal(self.control.q, target)
        np.testing.assert_allclose(self.data.qpos[self.control.qadr], stopped, atol=5e-4)
        self.xr.axes[0, 0] = 1
        self.step(100)
        self.assertLess(self.data.qpos[self.control.qadr][1], -0.12)
        self.xr.axes[:] = 0
        self.xr.axes[1, 0] = 1
        self.step(100)
        self.assertLess(self.data.qpos[self.control.qadr][2], -0.3)
        self.assertEqual(self.targets["panda_joint1"], 0.321)
        self.assertFalse(self.data.warning.number.any())

    def test_rotated_base_moves_in_body_frame(self):
        self.data.qpos[self.control.qadr] = [0, 0, np.pi / 2]
        self.control.q = self.data.qpos[self.control.qadr].copy()
        mujoco.mj_forward(self.model, self.data)
        self.step(30)
        self.xr.axes[0, 1] = 1
        self.step(100)
        x, y, _ = self.data.qpos[self.control.qadr]
        self.assertGreater(y, 0.12)
        self.assertLess(abs(x), 0.002)

    def test_startup_stale_invalid_and_toggle_require_neutral(self):
        self.xr.axes[0, 1] = 1
        self.step(40)
        self.assertFalse(self.control.armed)
        self.assertLess(np.linalg.norm(self.control.q[:2]), 0.001)
        self.xr.axes[:] = 0
        self.step()
        self.xr.axes[0, 1] = 1
        self.step(50)
        self.step(40, fresh=False)
        self.assertFalse(self.control.armed)
        self.step(30)
        self.assertFalse(self.control.armed)
        self.xr.axes[:] = 0
        self.step()
        self.assertTrue(self.control.armed)
        self.xr.x = True
        self.step(20)
        self.assertFalse(self.control.enabled)
        self.xr.x = False
        self.step()
        self.xr.axes[0, 0] = 1
        self.xr.x = True
        self.step()
        self.assertTrue(self.control.enabled)
        self.assertFalse(self.control.armed)
        self.xr.axes[:] = 0
        self.step()
        self.assertTrue(self.control.armed)
        self.xr.axes[0, 0] = np.nan
        self.step()
        self.assertFalse(self.control.armed)
        self.assertTrue(np.isfinite(self.control.q).all())

    def test_obstacle_blocks_and_retreat_is_possible(self):
        root = ET.fromstring(self.xml)
        ET.SubElement(root.find("worldbody"), "geom", name="wall", type="box", pos=".5 0 0", size=".05 2 2")
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        mujoco.mj_forward(self.model, self.data)
        self.control = Gr1MobileBase(self.model, self.data, self.xr)
        self.step(20)
        self.xr.axes[0, 1] = 1
        self.step(400)
        self.assertIn("blocked", self.control.status)
        before = self.control.q[0]
        self.assertLess(before, 0.4)
        self.xr.axes[0, 1] = -1
        self.step(100)
        self.assertLess(self.control.q[0], before - 0.1)

    def test_gripped_object_does_not_block_base(self):
        root = ET.fromstring(self.xml)
        pads = [
            g
            for g in range(self.model.ngeom)
            if self.model.body(self.model.geom_bodyid[g]).name.startswith("left_gripper_finger")
            and self.model.geom_contype[g]
        ]
        middle = np.mean([self.data.geom_xpos[g] for g in pads], axis=0)
        cube = ET.SubElement(root.find("worldbody"), "body", name="cube", pos=" ".join(map(str, middle)))
        ET.SubElement(cube, "freejoint")
        ET.SubElement(cube, "geom", type="box", size=".02 .02 .02", mass=".05", friction="2 .01 .001")
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.data.qpos[-7:] = [*middle, 1, 0, 0, 0]
        mujoco.mj_forward(self.model, self.data)
        self.control = Gr1MobileBase(self.model, self.data, self.xr)
        for finger in ("a", "b"):
            actuator = self.model.actuator(f"left_gripper_finger_{finger}")
            self.data.ctrl[actuator.id] = actuator.ctrlrange[0]
        self.step(100)
        height = self.data.body("cube").xpos[2]
        self.assertGreater(height, 0)
        self.xr.axes[0, 0] = 1
        self.step(100)
        self.assertNotIn("blocked", self.control.status)
        self.assertLess(self.control.q[1], -0.12)
        self.assertGreater(self.data.body("cube").xpos[2], height - 0.03)

    def test_auto_lean_follows_reach_without_carrying_targets_and_straightens_up(self):
        from cooke.human.gr1_mobile_base import LEAN_JOINT, LEAN_RANGE

        reach = {}
        control = Gr1MobileBase(self.model, self.data, self.xr, auto_lean=True, reach_targets=lambda: reach)
        self.control = control
        shoulder, length = control.shoulders["right"], control.arm_length["right"]
        forward = np.array([1.0, 0.0, 0.0])

        def step(count):
            for _ in range(count):
                self.step()
                self.data.ctrl[self.model.actuator(LEAN_JOINT).id] = self.targets[LEAN_JOINT]

        step(20)
        self.assertEqual(control.auto, 0.0)
        reach["right"] = shoulder + 0.5 * length * forward
        step(20)
        self.assertEqual(control.auto, 0.0)
        reach["right"] = shoulder + 1.15 * length * forward
        step(3)
        first = control.auto
        self.assertTrue(0 < first <= 3 * control.lean_speed * 0.05 + 1e-9)
        step(400)
        wanted = control._lean_for("right", reach["right"])
        self.assertGreater(wanted, 0.2)
        self.assertAlmostEqual(control.auto, wanted, delta=1e-6)
        self.assertAlmostEqual(self.targets[LEAN_JOINT], control.lean + control.auto)
        np.testing.assert_array_equal(control.pop_arm_carry(), np.eye(4))
        further = control._lean_for("right", shoulder + 1.4 * length * forward)
        self.assertGreater(further, wanted)
        self.assertLessEqual(control._lean_for("right", shoulder + 5 * length * forward), LEAN_RANGE[1])
        reach["left"] = control.shoulders["left"] + 1.4 * control.arm_length["left"] * forward
        step(400)
        self.assertGreater(control.auto, wanted + 0.05)
        held = control.auto
        control.lean = 0.2
        step(200)
        self.assertLess(control.auto, held - 0.1)
        reach.clear()
        step(600)
        self.assertEqual(control.auto, 0.0)
        control.auto = 0.3
        control.reset()
        self.assertEqual(control.auto, 0.0)
        with self.assertRaisesRegex(ValueError, "auto-lean reach"):
            Gr1MobileBase(self.model, self.data, self.xr, auto_lean=True, auto_lean_reach=1.5)

    def test_lean_goal_holds_through_small_reach_changes_and_waist_can_be_stiffened(self):
        from cooke.human.gr1_mobile_base import WAIST_JOINTS, stiffen_waist

        reach = {}
        control = Gr1MobileBase(self.model, self.data, self.xr, auto_lean=True, reach_targets=lambda: reach)
        self.control = control
        shoulder, length = control.shoulders["right"], control.arm_length["right"]
        reach["right"] = shoulder + np.array([1.2 * length, 0.0, 0.0])
        self.step(400)
        settled = control.auto
        self.assertGreater(settled, 0.2)
        for wiggle in (-0.01, -0.03, -0.015, 0.0):
            reach["right"] = shoulder + np.array([1.2 * length + wiggle, 0.0, 0.0])
            self.step(50)
            self.assertEqual(control.auto, settled)
        reach["right"] = shoulder + np.array([1.2 * length + 0.08, 0.0, 0.0])
        self.step(200)
        self.assertGreater(control.auto, settled + 0.05)
        further = control.auto
        reach["right"] = shoulder + np.array([1.2 * length - 0.02, 0.0, 0.0])
        self.step(300)
        self.assertLess(control.auto, further - 0.05)

        before = {n: (self.model.actuator(n).gainprm[0], *self.model.actuator(n).biasprm[1:3]) for n in WAIST_JOINTS}
        stiffen_waist(self.model, 4.0)
        for name, (kp, bias_p, bias_v) in before.items():
            actuator = self.model.actuator(name)
            self.assertAlmostEqual(actuator.gainprm[0], 4 * kp)
            self.assertAlmostEqual(actuator.biasprm[1], 4 * bias_p)
            self.assertAlmostEqual(actuator.biasprm[2], 2 * bias_v)
        with self.assertRaisesRegex(ValueError, "waist stiffness"):
            stiffen_waist(self.model, 100.0)

    def test_fixed_default_and_bare_wrist_mobile(self):
        with gr1_scene_with_tools(str(SCENE), "none") as (path, _):
            self.assertEqual(path, str(SCENE))
        with gr1_scene_with_tools(str(SCENE), "none", gr1_base="mobile") as (path, _):
            model = mujoco.MjModel.from_xml_path(path)
            self.assertGreaterEqual(model.joint(MOBILE_JOINTS[0]).id, 0)
        with self.assertRaises(ValueError):
            Gr1MobileBase(self.model, self.data, self.xr, speed=np.nan)


if __name__ == "__main__":
    unittest.main()
