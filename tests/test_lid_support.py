"""A sandwich lid is ordered by loaded contact when food box centres cross."""

import unittest

import mujoco

from cooke.tasks.state_base import StateBase, load_script


class LidSupportTest(unittest.TestCase):
    def scene(self, *, filling_on_top=False):
        top = 'pos="0 0 .030"' if filling_on_top else 'pos="0 0 .040"'
        filling = 'pos="0 0 .045"' if filling_on_top else 'pos="0 0 .028"'
        model = mujoco.MjModel.from_xml_string(f"""<mujoco>
          <option timestep=".001"><flag multiccd="enable"/></option>
          <default><geom solref=".005 1" solimp=".99 .99 .001"/></default>
          <worldbody>
            <geom type="plane" size="1 1 .1"/>
            <site name="prop_final_serving_area_region" pos="0 0 .05" size=".15 .15 .15" type="box"/>
            <body name="prop_plate" pos="0 0 .01"><freejoint/>
              <geom type="box" size=".12 .12 .01" mass="1"/></body>
            <body name="prop_bottom" pos="0 0 .022"><freejoint/>
              <geom type="box" size=".06 .05 .002" mass=".15"/></body>
            <body name="prop_pickle" {filling}><freejoint/>
              <geom type="box" size=".04 .025 .004" mass=".02"/>
              <geom type="box" pos="-.063 0 .012" size=".005 .02 .016" mass=".001"/></body>
            <body name="prop_top" {top}><freejoint/>
              <geom type="box" size=".05 .045 .002" mass=".15"/></body>
          </worldbody></mujoco>""")
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        script = load_script()
        script["profile"] = dict(bread="brown", toast="none", cheese="none", sauces=[], fillings={"pickle": 1})
        objects = dict(
            plate=dict(asset="plate/plate_1"),
            bottom=dict(asset="custom/bread/brown_plain"),
            top=dict(asset="custom/bread/brown_plain"),
            pickle=dict(asset="custom/pickle/chip"),
        )
        engine = StateBase(model, data, script=script, objects=objects)
        for _ in range(1000):
            mujoco.mj_step(model, data)
        engine.observe()
        return model, data, engine

    def test_lid_can_rest_on_a_higher_centred_filling(self):
        model, data, engine = self.scene()
        centres = {
            it["name"]: data.xpos[it["body"]] + data.xmat[it["body"]].reshape(3, 3) @ engine.item_centres[i]
            for i, it in enumerate(engine.items)
        }
        self.assertLess(centres["top"][2], centres["pickle"][2])
        self.assertEqual(engine.state["sandwich"]["top"], "top")
        self.assertEqual(engine.state["sandwich"]["inside"], {"pickle": 1})
        self.assertTrue(engine.state["sandwich"]["assembly_settled"])

    def test_food_actually_resting_on_the_lid_still_rejects_closure(self):
        _, _, engine = self.scene(filling_on_top=True)
        self.assertTrue(engine.state["sandwich"]["assembly_settled"])
        self.assertIsNone(engine.state["sandwich"]["top"])
        self.assertFalse(engine.state["sandwich"]["closed"])


if __name__ == "__main__":
    unittest.main()
