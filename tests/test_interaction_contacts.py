import unittest
import mujoco
from cooke.human.interaction_contacts import interaction_geoms


class InteractionContactsTest(unittest.TestCase):
    def test_generic_moving_handle_and_fixed_touch_button(self):
        model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
          <body name="appliance"><geom name="housing" size=".1"/>
            <body pos="0 0 .3"><joint name="control" type="slide"/>
              <geom name="handle" size=".02"/></body>
            <body pos="0 0 .4"><joint name="other_control" type="slide"/>
              <geom name="other_handle" size=".02"/></body>
            <geom name="touch_button" pos="0 0 .5" size=".01"/>
          </body></worldbody></mujoco>""")
        gid = lambda n: model.geom(n).id
        self.assertEqual(interaction_geoms(model, {"joints": ["control"]}), {gid("handle")})
        self.assertEqual(interaction_geoms(model, {"geoms": ["touch_button"]}), {gid("touch_button")})
        self.assertEqual(interaction_geoms(model, {}), set())
        with self.assertRaises(ValueError):
            interaction_geoms(model, {"geoms": ["missing"]})

    def test_explicit_body_includes_unnamed_shapes_but_not_surroundings(self):
        model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
          <geom name="table" size=".1"/>
          <body name="appliance"><geom size=".1"/>
            <body name="button"><geom size=".02"/></body>
          </body></worldbody></mujoco>""")
        self.assertEqual(interaction_geoms(model, {"bodies": ["appliance"]}), {1, 2})
        self.assertEqual(interaction_geoms(model, {"bodies": ["button"]}), {2})
        for name in ("missing", "world"):
            with self.assertRaises(ValueError):
                interaction_geoms(model, {"bodies": [name]})
