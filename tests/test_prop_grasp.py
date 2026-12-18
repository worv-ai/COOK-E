"""The GR1 parallel gripper must be able to pinch and lift the rack and the tools from a flat counter."""

import unittest
import xml.etree.ElementTree as ET

import numpy as np


class PropGraspTests(unittest.TestCase):
    def lift(self, build, grasp_x, grasp_z, held=None):
        import mujoco

        from cooke.human.gr1_end_effectors import _parallel_gripper
        from cooke.kitchen.kitchen_scene import distribute_mass

        root = ET.fromstring(
            '<mujoco><option timestep=".002" integrator="implicitfast" cone="elliptic" impratio="10"/><worldbody>'
            '<geom name="counter" type="plane" size="1 1 .1" friction="1 .01 .001"/></worldbody><actuator/></mujoco>'
        )
        world = root.find("worldbody")
        if held is not None:
            from cooke.kitchen.kitchen_scene import add_held_tool

            add_held_tool(world, "prop", held, (0.0, 0.0), 0.0, 0.06).set("name", "prop")
        else:
            prop = ET.SubElement(world, "body", name="prop", pos=f"0 {-grasp_x} .002", quat=".70710678 0 0 .70710678")
            ET.SubElement(prop, "freejoint")
            build(prop)
            distribute_mass(prop, 0.15)
        mount = ET.SubElement(world, "body", name="mount", pos="0 0 .45")
        ET.SubElement(mount, "joint", name="lift", type="slide", axis="0 0 1", damping="50")
        ET.SubElement(mount, "geom", type="sphere", size=".01", mass="1", contype="0", conaffinity="0")
        ET.SubElement(root.find("actuator"), "position", name="lift", joint="lift", kp="2000", kv="200")
        config = _parallel_gripper(root, mount, "left")
        model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        data = mujoco.MjData(model)
        fingers = [model.actuator(name).id for name in config["joint_names"]]
        lift = model.actuator("lift").id
        down = grasp_z + 0.087 - 0.45

        def run(seconds, height, opening):
            data.ctrl[lift] = height
            data.ctrl[fingers] = opening
            for _ in range(round(seconds / model.opt.timestep)):
                mujoco.mj_step(model, data)

        run(0.5, 0.0, 0.04)
        rest = data.body("prop").xpos[2]
        run(1.5, down, 0.04)
        run(1.0, down, 0.0)
        run(2.0, down + 0.15, 0.0)
        run(1.0, down + 0.15, 0.0)
        self.assertFalse(data.warning.number.any())
        self.assertGreater(data.body("prop").xpos[2] - rest, 0.12)
        self.assertLess(np.abs(data.body("prop").cvel).max(), 0.05)

    def test_rack_lifts_by_its_carry_handle(self):
        from cooke.kitchen.kitchen_scene import _ribs

        self.lift(_ribs, grasp_x=0.0, grasp_z=0.085)

    def test_corn_props_lift_with_a_fingertip_pinch(self):
        from cooke.kitchen.kitchen_scene import _butter, _corn, _shaker

        for name, build in (("corn", _corn), ("butter", _butter), ("shaker", _shaker)):
            with self.subTest(prop=name):
                self.lift(build, grasp_x=0.0, grasp_z=0.053)

    def test_cob_stays_where_it_is_released_but_rolls_when_pushed(self):
        import mujoco

        from cooke.kitchen.kitchen_scene import CORN_RADIUS, _corn, distribute_mass

        root = ET.fromstring(
            '<mujoco><option timestep=".002" integrator="implicitfast" cone="elliptic" impratio="10"/><worldbody>'
            '<geom name="counter" type="plane" size="2 2 .1" friction="1 .01 .001"/></worldbody></mujoco>'
        )
        cob = ET.SubElement(root.find("worldbody"), "body", name="cob", pos="0 0 .002")
        ET.SubElement(cob, "freejoint")
        _corn(cob)
        distribute_mass(cob, 0.2)
        model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        data = mujoco.MjData(model)

        def rolled(speed):
            mujoco.mj_resetData(model, data)
            for _ in range(500):
                mujoco.mj_step(model, data)
            start = data.body("cob").xpos[1]
            data.qvel[1], data.qvel[3] = speed, -speed / CORN_RADIUS
            for _ in range(2000):
                mujoco.mj_step(model, data)
            self.assertLess(abs(data.qvel[1]), 0.005)
            return abs(data.body("cob").xpos[1] - start)

        self.assertLess(rolled(0.05), 0.01)
        self.assertGreater(rolled(0.4), 0.08)

    def test_tools_pull_out_of_their_holders_by_the_handle(self):
        for kind in ("knife", "brush", "spoon"):
            with self.subTest(kind=kind):
                self.lift(None, grasp_x=0.0, grasp_z=0.16, held=kind)


if __name__ == "__main__":
    unittest.main()
