"""Native candidate checks must retain finger size and preserve live state."""

from types import SimpleNamespace
import unittest

import mujoco
import numpy as np

from cooke.tasks.fruit_skewer.grasp_clearance import PinchClearance


class PinchClearanceTests(unittest.TestCase):
    def test_alignment_hand_contact_does_not_exempt_forearm_or_neighbor_fruit(self):
        model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <body name="base">
            <body name="forearm" pos=".08 .05 0"><geom name="forearm" size=".01"/></body>
            <body name="left_wrist" pos="0 .05 0">
              <joint name="left_slide" type="slide" axis="1 0 0"/>
              <geom name="left_finger" size=".005"/>
            </body>
            <body name="right_wrist" pos=".013 .05 0"><geom name="right_finger" size=".005"/></body>
          </body>
          <body name="stick" pos="0 .05 0"><geom name="stick" size=".01"/></body>
          <body name="fruit" pos=".2 .05 0"><joint name="fruit_slide" type="slide" axis="1 0 0"/>
            <geom name="fruit" size=".01"/></body>
        </worldbody></mujoco>''')
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        scene = SimpleNamespace(model=model, data=data, items=["stick", "fruit"],
                                geoms=lambda item: [model.geom(item).id])
        pinch = SimpleNamespace(prefix="rh_", names=[], joints=lambda c: [],
                                at=lambda c: (np.zeros(3), None, None))
        human = SimpleNamespace(hand_geoms={s: [model.geom(name + "_finger").id]
                                           for s, name in (("l", "left"), ("r", "right"))},
                                hand_body={s: model.body(name + "_wrist").id
                                           for s, name in (("l", "left"), ("r", "right"))},
                                body=SimpleNamespace(held={"l": "stick", "r": None}),
                                natural=SimpleNamespace(index_pinches={"r": pinch}))
        query = PinchClearance(scene, human, "r")
        args = (["left_slide", "fruit_slide"], ["stick"], "l")
        self.assertAlmostEqual(query.trajectory_gap([[0., 0.]], *args)["gap_mm"], -2.)
        allowed = dict(allow_hand_contact=["stick"])
        self.assertGreater(query.trajectory_gap([[0., 0.]], *args, **allowed)["gap_mm"], 1.)
        self.assertAlmostEqual(query.trajectory_gap([[.08, 0.]], *args, **allowed)["gap_mm"], -20.)
        self.assertAlmostEqual(query.trajectory_gap([[0., -.187]], *args, **allowed)["gap_mm"], -15.)
        self.assertEqual(query.trajectory_gap([[.2, 0.]], *args)["gap_mm"], 5.)
        self.assertAlmostEqual(query.trajectory_gap([[.2, 0.]], *args,
                               check_carried_environment=True)["gap_mm"], -20.)
        np.testing.assert_array_equal(data.qpos, 0.)

    def test_trajectory_moves_carried_stick_and_catches_intermediate_collision(self):
        model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <body name="base">
            <body name="forearm" pos=".08 .05 0"><geom name="forearm" size=".01"/></body>
            <body name="left_wrist" pos="0 .05 0">
              <joint name="left_slide" type="slide" axis="1 0 0"/>
              <geom name="left_finger" size=".005"/>
            </body>
            <body name="right_wrist" pos="0 .3 0"><geom name="right_finger" size=".005"/></body>
          </body>
          <body name="stick" pos="0 .05 0"><geom name="stick" size=".01"/></body>
        </worldbody></mujoco>''')
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        scene = SimpleNamespace(model=model, data=data, items=["stick"],
                                geoms=lambda item: [model.geom(item).id])
        pinch = SimpleNamespace(prefix="rh_", names=[], joints=lambda c: [],
                                at=lambda c: (np.zeros(3), None, None))
        human = SimpleNamespace(hand_geoms={s: [model.geom(name + "_finger").id]
                                           for s, name in (("l", "left"), ("r", "right"))},
                                hand_body={s: model.body(name + "_wrist").id
                                           for s, name in (("l", "left"), ("r", "right"))},
                                body=SimpleNamespace(held={"l": "stick", "r": None}),
                                natural=SimpleNamespace(index_pinches={"r": pinch}))
        query = PinchClearance(scene, human, "r")
        before = data.qpos.copy(), data.geom_xpos.copy()
        ends = query.trajectory_gap([[0.], [0.]], ["left_slide"], ["stick"], "l")
        self.assertEqual(ends["gap_mm"], 5.)
        result = query.trajectory_gap([[0.], [.08], [0.]], ["left_slide"], ["stick"], "l")
        self.assertAlmostEqual(result["gap_mm"], -20.)
        self.assertEqual(result["frame"], 1)
        self.assertEqual(result["geometry"], ["forearm", "stick"])
        np.testing.assert_array_equal(data.qpos, before[0])
        np.testing.assert_array_equal(data.geom_xpos, before[1])

    def test_parked_robot_gripper_is_an_obstacle_without_scene_inventory(self):
        model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <body name="wrist"><geom name="finger" size=".009"/></body>
          <body name="robot_rig"><body name="yam_gripper" pos=".02 0 0">
            <geom name="pad" size=".01"/>
            <geom name="visual_only" size="1" contype="0" conaffinity="0"/>
          </body></body>
        </worldbody></mujoco>''')
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        scene = SimpleNamespace(model=model, data=data, items=[], geoms=lambda item: [])
        pinch = SimpleNamespace(prefix="rh_", names=[], joints=lambda c: [],
                                at=lambda c: (np.zeros(3), None, None))
        human = SimpleNamespace(hand_geoms={"r": [model.geom("finger").id]},
                                hand_body={"r": model.body("wrist").id},
                                natural=SimpleNamespace(index_pinches={"r": pinch}))
        query = PinchClearance(scene, human, "r")
        before = data.geom_xpos.copy()
        self.assertAlmostEqual(query.gap("target", np.zeros(3), np.eye(3), .5), .001)
        self.assertAlmostEqual(query.gap("target", np.array([.002, 0., 0.]), np.eye(3), .5), -.001)
        np.testing.assert_array_equal(data.geom_xpos, before)

    def test_fixed_bowl_absent_from_inventory_is_still_an_obstacle(self):
        model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <body name="wrist"><geom name="finger" size=".009"/></body>
          <body name="prop_bowl" pos=".02 0 0">
            <geom name="bowl" size=".01"/>
            <geom name="visual_only" size="1" contype="0" conaffinity="0"/>
          </body>
        </worldbody></mujoco>''')
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        scene = SimpleNamespace(model=model, data=data, items=[], geoms=lambda item: [])
        pinch = SimpleNamespace(prefix="rh_", names=[], joints=lambda c: [],
                                at=lambda c: (np.zeros(3), None, None))
        human = SimpleNamespace(hand_geoms={"r": [model.geom("finger").id]},
                                hand_body={"r": model.body("wrist").id},
                                natural=SimpleNamespace(index_pinches={"r": pinch}))
        query = PinchClearance(scene, human, "r")
        self.assertAlmostEqual(query.gap("target", np.zeros(3), np.eye(3), .5), .001)
        self.assertAlmostEqual(query.gap("target", np.array([.002, 0., 0.]), np.eye(3), .5), -.001)

    def test_carried_skewer_is_checked_against_solved_torso_pose(self):
        model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <body name="base"><body name="torso">
            <joint name="waist" axis="0 0 1"/>
            <geom name="torso" pos=".03 0 0" size=".009"/>
          </body><body name="wrist" pos="0 .05 0"><geom name="finger" size=".009"/></body></body>
          <body name="stick" pos="0 .05 0"><geom name="stick" size=".015"/></body>
        </worldbody></mujoco>''')
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        scene = SimpleNamespace(model=model, data=data, items=["stick"],
                                geoms=lambda item: [model.geom(item).id])
        pinch = SimpleNamespace(prefix="rh_", names=[], joints=lambda c: [],
                                at=lambda c: (np.zeros(3), None, None))
        human = SimpleNamespace(hand_geoms={"r": [model.geom("finger").id]},
                                hand_body={"r": model.body("wrist").id},
                                natural=SimpleNamespace(index_pinches={"r": pinch}))
        query = PinchClearance(scene, human, "r")
        self.assertAlmostEqual(query.carried_body_gap(["stick"], {"waist": 0.}), .005)
        self.assertAlmostEqual(query.carried_body_gap(["stick"], {"waist": 0.}, margin=.01), .01)
        self.assertAlmostEqual(query.carried_body_gap(["stick"], {"waist": np.pi/2}), -.004)
        self.assertAlmostEqual(query.carried_body_gap(["stick"], {"waist": 0.}), .005)
        self.assertAlmostEqual(query.carried_body_gap(
            ["stick"], {"waist": 0.}, carried_transform=(np.eye(3), np.array([.03, -.05, 0.]))), -.024)
        self.assertAlmostEqual(query.carried_body_gap(["stick"], {"waist": 0.}), .005)
        self.assertEqual(float(data.qpos[0]), 0.)

    def test_wrist_housing_uses_proposed_joint_pose_and_carried_prop_transform(self):
        model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <body name="r_hand_yaw"><geom name="housing" pos=".03 0 0" size=".009"/>
            <geom name="visual_only" size=".3" contype="0" conaffinity="0"/>
            <body name="r_hand_roll"><body name="r_hand_pitch">
              <joint name="pitch" axis="0 0 1"/>
              <geom name="finger" pos="-.03 0 0" size=".009"/>
            </body></body>
          </body>
          <body name="stick" pos="0 .15 0"><geom name="stick" size=".015"/></body>
          <body name="bowl" pos="1 0 0"><geom name="bowl" size=".015"/></body>
        </worldbody></mujoco>''')
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        scene = SimpleNamespace(model=model, data=data, items=["stick", "bowl"],
                                geoms=lambda item: [model.geom(item).id])
        pinch = SimpleNamespace(prefix="rh_", names=[], joints=lambda c: [],
                                at=lambda c: (np.zeros(3), None, None))
        human = SimpleNamespace(hand_geoms={"r": [model.geom("finger").id]},
                                hand_body={"r": model.body("r_hand_pitch").id},
                                natural=SimpleNamespace(index_pinches={"r": pinch}))
        query = PinchClearance(scene, human, "r")
        before = data.qpos.copy(), data.geom_xpos.copy()
        kwargs = dict(arm_joints={"pitch": -np.pi/2}, carried=["stick"],
                      carried_transform=(np.eye(3), np.array([0., -.10, 0.])))
        self.assertAlmostEqual(query.gap("target", np.zeros(3), np.eye(3), .5, **kwargs), -.004)
        self.assertAlmostEqual(query.gap("target", np.zeros(3), np.eye(3), .5,
                                        arm_joints={"pitch": 0.}, carried=["stick"],
                                        carried_transform=kwargs["carried_transform"]), .005)
        self.assertAlmostEqual(query.gap("target", np.zeros(3), np.eye(3), .5,
                                        arm_joints={"pitch": -np.pi/2}), .005)
        self.assertAlmostEqual(query.gap("target", np.zeros(3), np.eye(3), .5, **kwargs), -.004)
        np.testing.assert_array_equal(query.data.geom_xpos[model.geom("bowl").id],
                                      data.geom_xpos[model.geom("bowl").id])
        np.testing.assert_array_equal(data.qpos, before[0])
        np.testing.assert_array_equal(data.geom_xpos, before[1])

    def test_joint_closure_and_world_rotation_change_the_collision_shape_pose(self):
        model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <body name="wrist" pos=".1 .2 .3"><body name="digit">
            <joint name="rh_J" axis="0 0 1"/>
            <geom name="finger" pos=".03 0 0" size=".009"/>
          </body></body>
          <body name="neighbor" pos="0 .05 0"><geom name="neighbor" size=".015"/></body>
        </worldbody></mujoco>''')
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        scene = SimpleNamespace(model=model, data=data, items=["neighbor"],
                                geoms=lambda item: [model.geom(item).id])
        pinch = SimpleNamespace(prefix="rh_", names=["J"], joints=lambda c: [c],
                                at=lambda c: (np.zeros(3), None, None))
        human = SimpleNamespace(hand_geoms={"r": [model.geom("finger").id]},
                                hand_body={"r": model.body("wrist").id},
                                natural=SimpleNamespace(index_pinches={"r": pinch}))
        query = PinchClearance(scene, human, "r")
        quarter_turn = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        self.assertAlmostEqual(query.gap("target", np.zeros(3), np.eye(3), 0.), .005)
        self.assertAlmostEqual(query.gap("target", np.zeros(3), np.eye(3), np.pi/2), -.004)
        self.assertAlmostEqual(query.gap("target", np.zeros(3), quarter_turn, 0.), -.004)
        self.assertAlmostEqual(query.gap("target", np.zeros(3), np.eye(3), 0.), .005)
        self.assertEqual(float(data.qpos[0]), 0.)

    def test_actual_radius_detects_overlap_without_mutating_live_state(self):
        self.check_shape('<geom name="finger" size=".009"/>')

    def test_mesh_queries_use_the_proposed_pose_in_scratch_data(self):
        vertices = " ".join(str(s * .009) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)
                            for s in (x, y, z))
        self.check_shape('<geom name="finger" type="mesh" mesh="tip"/>',
                         f'<asset><mesh name="tip" vertex="{vertices}"/></asset>')

    def check_shape(self, geom, asset=""):
        model = mujoco.MjModel.from_xml_string(f'''<mujoco>{asset}<worldbody>
          <body name="wrist" pos=".1 .2 .3">{geom}</body>
          <body name="neighbor" pos=".02 0 0"><geom name="neighbor" size=".01"/></body>
          <body name="target"><geom name="target" size=".01"/></body>
        </worldbody></mujoco>''')
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        scene = SimpleNamespace(model=model, data=data, items=["target", "neighbor"],
                                geoms=lambda item: [model.geom(item).id])
        pinch = SimpleNamespace(prefix="rh_", names=[], joints=lambda c: [],
                                at=lambda c: (np.zeros(3), None, None))
        human = SimpleNamespace(hand_geoms={"r": [model.geom("finger").id]},
                                hand_body={"r": model.body("wrist").id},
                                natural=SimpleNamespace(index_pinches={"r": pinch}))
        before = data.qpos.copy(), data.geom_xpos.copy(), int(model.opt.disableflags)
        query = PinchClearance(scene, human, "r")
        self.assertAlmostEqual(query.gap("target", np.zeros(3), np.eye(3), .5), .001)
        self.assertAlmostEqual(query.gap("target", np.array([.002, 0., 0.]), np.eye(3), .5), -.001)
        self.assertAlmostEqual(query.gap("target", np.array([-.1, 0., 0.]), np.eye(3), .5), .005)
        np.testing.assert_array_equal(data.qpos, before[0])
        np.testing.assert_array_equal(data.geom_xpos, before[1])
        self.assertEqual(int(model.opt.disableflags), before[2])


if __name__ == "__main__":
    unittest.main()
