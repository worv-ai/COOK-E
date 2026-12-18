"""Recovery safety/order regressions; run through the root's Slurm packet."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from cooke.tasks.smores.recovery_procedure import (
    departure, heater_withdrawal, own_side_direction,
)
from cooke.human.human_obstruction_recovery import HumanObstructionRecovery
from cooke.tasks.smores.heat import HeatZone
from cooke.tasks.smores.grasp_compliance import prepare_recovery_pick, HumanGraspCompliance


class ProceduralDeparture(unittest.TestCase):
    def test_hood_is_left_horizontally_before_any_upward_motion(self):
        zone = HeatZone.from_box([.2, .1, .12], np.eye(3), [.16, .09, .08])
        start = np.array([.2, .1, .10])
        direction = own_side_direction(start, [-.4, .1, .1])
        distance = heater_withdrawal(zone, [start, start+[.04, 0., 0.]], direction)
        prefix, above = departure(start, [.4, -.3, .02], direction,
                                   withdraw_m=distance, withdraw_first=True)
        self.assertEqual(prefix[0][0][2], start[2])
        for point in (start, start+[.04, 0., 0.]):
            self.assertFalse(zone.contains(point+direction*distance))
        self.assertGreater(prefix[1][0][2], start[2])
        self.assertGreaterEqual(above[2], .10)

    def test_free_table_starts_with_small_lift_and_uses_measured_own_side(self):
        start, goal = np.array([.3, -.2, .02]), np.array([.2, .2, .01])
        direction = own_side_direction(start, [-.4, -.4, 0.])
        prefix, above = departure(start, goal, direction, withdraw_m=.12)
        self.assertTrue(np.allclose(prefix[0][0][:2], start[:2]))
        self.assertGreater(prefix[0][0][2], start[2])
        self.assertLessEqual(prefix[0][0][2]-start[2], .03)
        self.assertGreater(float((prefix[1][0]-prefix[0][0])@direction), 0.)
        self.assertTrue(np.allclose(above[:2], goal[:2]))

    def test_heater_ordering_uses_rotated_footprint_and_full_payload_points(self):
        rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        zone = HeatZone.from_box([0., 0., .1], rotation, [.16, .09, .08])
        points = [np.array([0., .14, .1]), np.array([0., -.14, .1])]
        direction = np.array([1., 0., 0.])
        distance = heater_withdrawal(zone, points, direction)
        self.assertGreater(distance, 0.)
        self.assertTrue(all(not zone.contains(point+direction*distance) for point in points))
        self.assertEqual(heater_withdrawal(zone, [[.4, .4, .4]], direction), 0.)


class Phase2AfterUsefulClearance(unittest.TestCase):
    def controller(self):
        human = NS(queue=[], attached={})
        extraction = NS(blockers={"minor"}, phases=Mock(return_value=[dict(kind="hold")]))
        adapter = NS(runtime=NS(data=NS(time=2.)), support_failure=lambda: None,
            blockers=lambda stage: ["minor"], exposed=Mock(return_value="minor"),
            unavailable=lambda item: None, material_extraction=lambda item: extraction)
        recovery = NS(task="PlaceChocolate", item="same_original", info={},
            progress=NS(status="active", begin=Mock(return_value=True)), log=Mock())
        controller = HumanObstructionRecovery(adapter, recovery,
            dict(world_time_s=30., max_clearances=5, dependency_depth=4))
        return human, extraction, controller

    def test_two_clearances_handoff_to_same_original_exact_pair_route(self):
        human, extraction, controller = self.controller()
        controller.cleared = ["first", "second"]
        controller.inspect(human)
        self.assertEqual(controller.active, "same_original")
        self.assertEqual(controller.pending["material"], "same_original")
        self.assertEqual(controller.pending["state"], "separating_material_tangle")
        extraction.phases.assert_called_once_with(controller.extraction_finished)
        controller.adapter.exposed.assert_not_called()

    def test_phase2_does_not_recurse_or_reapply_to_extracted_original(self):
        human, extraction, controller = self.controller()
        controller.extracted.append("same_original")
        self.assertFalse(controller.separate_minor_tangle(human, ["minor"], "already attempted"))
        extraction.phases.assert_not_called()

    def test_unrelated_major_obstacle_never_gets_minor_pair_assistance(self):
        human, extraction, controller = self.controller()
        self.assertFalse(controller.separate_minor_tangle(human, ["@geom:heater"], "fixture"))
        extraction.phases.assert_not_called()


class RecoveryPinchSelection(unittest.TestCase):
    def setup_pick(self, answers):
        contact = dict(delta=np.zeros(3))
        position = np.array([.3, .1, .02])
        human = NS(grab_points={"cracker": lambda: position+contact["delta"]},
            wrist_rotation={"l": np.eye(3)}, preview_reach=Mock(side_effect=answers), _emit=Mock(),
            data=NS(xpos=np.array([[-.2, .1, .02]])), model=NS(body=lambda name: NS(id=0)))
        skills = NS(human=human, position=lambda name: position.copy(), rotation=lambda name: np.eye(3),
                    runtime=NS(materials={"cracker": dict(size_xyz_m=[.05, .05, .006])}))
        return skills, contact, position

    def test_normal_reachable_pick_keeps_existing_wrist_and_contact(self):
        skills, contact, position = self.setup_pick([True])
        prepare_recovery_pick(skills, "cracker", "l", contact)
        self.assertTrue(np.array_equal(skills.human.wrist_rotation["l"], np.eye(3)))
        self.assertTrue(np.array_equal(contact["delta"], np.zeros(3)))
        self.assertEqual(skills.human.preview_reach.call_count, 1)

    def test_refused_prescribed_wrist_uses_native_natural_wrist_first(self):
        skills, contact, position = self.setup_pick([False, True])
        prepare_recovery_pick(skills, "cracker", "l", contact)
        self.assertIsNone(skills.human.wrist_rotation["l"])
        self.assertTrue(np.array_equal(contact["delta"], np.zeros(3)))
        self.assertTrue(np.array_equal(skills.position("cracker"), position))

    def test_nearby_pinch_is_bounded_inside_face_without_moving_item(self):
        skills, contact, position = self.setup_pick([False, False, True])
        prepare_recovery_pick(skills, "cracker", "l", contact)
        self.assertGreater(np.linalg.norm(contact["delta"]), 0.)
        self.assertLessEqual(np.linalg.norm(contact["delta"]), .020001)
        self.assertEqual(contact["delta"][2], 0.)
        self.assertTrue(np.array_equal(skills.position("cracker"), position))

    def test_all_refused_pick_preserves_original_wrist_and_contact(self):
        skills, contact, position = self.setup_pick([False, False, False])
        prepare_recovery_pick(skills, "cracker", "l", contact)
        self.assertTrue(np.array_equal(skills.human.wrist_rotation["l"], np.eye(3)))
        self.assertTrue(np.array_equal(contact["delta"], np.zeros(3)))


class MeasuredHeldGraspCompliance(unittest.TestCase):
    def test_native_free_payload_stays_steady_while_actual_wrist_relation_changes(self):
        model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <body name="hand" mocap="true" pos="0 0 .1"/>
          <body name="rod" pos=".1 0 .1"><freejoint/><geom size=".01" mass=".01"/></body>
          <body name="food" pos=".2 0 .1"><freejoint/><geom size=".01" mass=".01"/></body>
          </worldbody><equality><weld body1="rod" body2="food"/></equality></mujoco>''')
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        hand = model.body("hand").id
        free = {name: (int(model.jnt_qposadr[model.body_jntadr[model.body(name).id]]),
                       int(model.jnt_dofadr[model.body_jntadr[model.body(name).id]])) for name in ("rod", "food")}
        human = NS(model=model, data=data, free=free, body=NS(held={"l": "rod"}),
            attached={"rod": ("l", np.array([.1, 0., 0.]), np.eye(3))})
        human._hand_pose = lambda side: (data.xpos[hand].copy(), data.xmat[hand].reshape(3, 3).copy())
        runtime = NS(sessions=NS(state={"same": {"exit_dose": 35.}}))
        skills = NS(human=human, runtime=runtime)
        motion = NS(s=skills, item="same", rod="rod", binding=dict(actor="0"))
        helper = HumanGraspCompliance(motion)
        helper.active, helper.started, helper.hand = True, 0., "l"
        helper.pose = np.array([.1, 0., .1]), np.eye(3)
        helper.history = dict(runtime.sessions.state["same"])
        helper.relative = {"rod": (np.zeros(3), np.eye(3)), "food": (np.array([.1, 0., 0.]), np.eye(3))}
        helper.scene = NS(carried={"rod", "food"}, obstacle=Mock(return_value=None))
        original_qpos, welds = data.qpos.copy(), data.eq_active.copy()
        with patch("cooke.tasks.smores.grasp_compliance.partner_conflict", return_value=None):
            for angle in np.linspace(0., 30., 16):
                data.mocap_quat[0] = Rotation.from_euler("z", angle, degrees=True).as_quat()[[3, 0, 1, 2]]
                mujoco.mj_kinematics(model, data)
                helper.tick()
                self.assertTrue(np.allclose(data.qpos, original_qpos, atol=1e-12))
                wrist_p, wrist_r = human._hand_pose("l")
                self.assertTrue(np.allclose(wrist_p+wrist_r@human.attached["rod"][1], helper.pose[0]))
                self.assertTrue(np.allclose(wrist_r@human.attached["rod"][2], helper.pose[1]))
        self.assertTrue(np.array_equal(data.eq_active, welds))
        self.assertEqual(runtime.sessions.state["same"], helper.history)
        self.assertFalse(np.allclose(human.attached["rod"][2], np.eye(3)))


if __name__ == "__main__":
    unittest.main()
