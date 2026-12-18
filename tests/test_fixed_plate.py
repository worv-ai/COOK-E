"""Fixed assembly supports retain native food contact and state-engine evidence."""

from types import SimpleNamespace
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import patch

import mujoco
import numpy as np

from cooke.kitchen.props import _model_task_prop
from cooke.evaluation.placement import plate_on_fixture, support_status


class FixedPlateTests(unittest.TestCase):
    def test_fixed_plate_supports_food_without_a_free_joint(self):
        source = ET.fromstring(
            '<mujoco><asset/><worldbody><body><geom name="dish" type="box" '
            'size=".1 .1 .01" mass=".14"/></body></worldbody></mujoco>'
        )
        scene = ET.fromstring('<mujoco><option timestep=".002"/><asset/><worldbody/></mujoco>')
        spec = dict(kind="plate", asset="plate/plate_1", xy=[0, 0], mass=0.14, fixed=True)
        with patch(
            "cooke.kitchen.props.objaverse_prop",
            return_value=(source, np.array([-0.1, -0.1, -0.01]), np.array([0.1, 0.1, 0.01])),
        ):
            plate = _model_task_prop(scene, "plate", spec, 0)
        self.assertIsNone(plate.find("freejoint"))
        food = ET.SubElement(scene.find("worldbody"), "body", name="food", pos="0 0 .06")
        ET.SubElement(food, "freejoint")
        ET.SubElement(food, "geom", name="food_geom", type="box", size=".03 .03 .005", mass=".04")
        model = mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))
        data = mujoco.MjData(model)
        mujoco.mj_step(model, data, nstep=500)
        dish, bread = model.body("prop_plate").id, model.body("food").id
        self.assertEqual(model.body_rootid[dish], dish)
        self.assertTrue(plate_on_fixture(model, data, dish))
        result = support_status(
            model, data, SimpleNamespace(body_id=bread), required_support_geoms={model.geom("dish").id}
        )
        self.assertTrue(result["supported"], result)
        self.assertGreater(data.xpos[bread, 2], 0.02)
        np.testing.assert_allclose(data.xpos[dish], [0, 0, 0.01], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
