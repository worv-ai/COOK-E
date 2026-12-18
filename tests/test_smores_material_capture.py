"""Actual measured bind retains its material wrist frame, without pose writes."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from cooke.human.natural_human import NaturalMotion
from cooke.tasks.smores.motion import SmoresMotionController
from cooke.tasks.smores.skills_base import SmoresSkills
from cooke.human.scripted_human import InteractionBlocked


class MeasuredMaterialCapture(unittest.TestCase):
    def test_material_close_tracking_requires_selected_registered_material_and_live_adapter(self):
        h = self.human()
        h.body.held["l"] = None
        close = {"l": {"gripper": 0.}}
        for allowed, expected in ((["piece"], "piece"), (["rod"], None),
                                  (["piece", "rod"], None), (None, None)):
            with self.subTest(allowed=allowed):
                h.allowed = allowed
                self.assertEqual(h.pick_close_pose_hold_sides(close), ["l"])
                self.assertEqual(h.material_pick_close_target(), expected)
        h.allowed = ["piece"]
        del h._smores_payload_adapter
        self.assertIsNone(h.material_pick_close_target())
        h.body.held["l"] = "rod"
        self.assertEqual(h.pick_close_pose_hold_sides(close), [])
        self.assertEqual(h.pick_close_pose_hold_sides({"l": {"gripper": 0., "z": .2}}), [])

    def test_source_correction_and_rejoin_clock_survives_filter_close_midseries(self):
        from cooke.tasks.smores.material_extraction import SourceMaterialExtraction
        from cooke.human.human_recovery_pair_lease import HumanRecoveryPairLease
        for tagged, interval in ((True, .01), (False, .1)):
            with self.subTest(tagged=tagged):
                h = SmoresMotionController.__new__(SmoresMotionController)
                h.t0, h.failed, h.queue = 0., None, []
                h.attached = {"piece": ("l", np.zeros(3), np.eye(3))}
                extraction = SourceMaterialExtraction.__new__(SourceMaterialExtraction)
                extraction.adapter = NS(human=h, skills=SmoresSkills.__new__(SmoresSkills), runtime=NS())
                extraction.name, extraction.hand, extraction.measured_grasp = "piece", "l", h.attached["piece"]
                forward = extraction.correction_phases(np.array([0., 0., .03]))
                h.attached["piece"] = ("l", np.array([0., 0., .03]), np.eye(3))
                rejoin = extraction.correction_phases(np.zeros(3), rejoin=True)
                holds = [phase for phase in forward+rejoin if phase["kind"] == "hold"]
                self.assertGreaterEqual(len(holds), 60)
                self.assertTrue(all(phase["source_attachment_correction"] for phase in holds))
                policy = NS(release=Mock())
                lease = HumanRecoveryPairLease.__new__(HumanRecoveryPairLease)
                lease.active, lease.owner, lease.policy, lease.record = True, "source", policy, Mock()
                lease.before = {}
                lease.masks = lambda: {}
                h.recovery_pair_lease = lease
                h._result, h._finish = Mock(), Mock()
                corrections = []
                def correction(driver):
                    corrections.append(now)
                    if len(corrections) == 10:
                        lease.close("identified pairs separated before correction tail")
                    elif len(corrections) == len(holds)//2:
                        driver.recovery_pair_lease = None
                for phase in holds:
                    if not tagged:
                        phase.pop("source_attachment_correction")
                    h.queue.extend([SmoresSkills.call(None, correction), phase])
                now = 0.
                while h.queue:
                    h._decide(now)
                    if h.queue:
                        self.assertGreater(h.next_ask, now)
                        now = h.next_ask + 1e-10
                self.assertEqual(len(corrections), len(holds))
                np.testing.assert_allclose(corrections, np.arange(len(holds))*interval, atol=1e-8)
                self.assertAlmostEqual(now, len(holds)*interval)
                self.assertFalse(lease.active)
                policy.release.assert_called_once_with("source")
                self.assertIsNone(h.recovery_pair_lease)

    def human(self, *, material=True):
        model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <body name="wrist"><geom size=".001" mass=".01"/></body>
          <body><joint name="lh_J1"/><geom size=".001" mass=".01"/></body>
          <body><joint name="lh_J2"/><geom size=".001" mass=".01"/></body>
          <body name="piece" pos=".02 0 .03"><freejoint/><geom size=".005" mass=".01"/></body>
        </worldbody></mujoco>''')
        data = mujoco.MjData(model)
        data.qpos[:2] = [.7, -.2]
        mujoco.mj_forward(model, data)
        h = SmoresMotionController.__new__(SmoresMotionController)
        h.model, h.data, h.attached, h.group = model, data, {}, {}
        h.grab_points = {}
        h.hand_body, h.body_id, h.offset = {"l": model.body("wrist").id}, {"piece": model.body("piece").id}, {"piece": np.zeros(3)}
        h.frame = NS(point=lambda p: np.asarray(p), world_point=lambda p: np.asarray(p), rotation=lambda r: r)
        h.body = NS(held={"l": "piece"}, gripper={"l": 0.}, closure={"l": .6}, engaged={"l": None},
            ik=NS(shapes={"l": NS(prefix="lh_", names=["J1", "J2"], open=np.zeros(2))},
                  hands={"l": NS(at=lambda closure: (np.array([.015, 0., .02]), np.eye(3)))}))
        natural = NaturalMotion.__new__(NaturalMotion)
        natural.d, natural.body = h, h.body
        natural.carried_grasps, natural.bowl_grasps, natural.kind = {}, {}, {"l": "top"}
        natural.classify = Mock()
        h.natural, h.body.grasp_offset = natural, natural.grasp_offset
        h._smores_payload_adapter = NS(runtime=NS(materials={"piece": {}} if material else {}))
        h.wrist_rotation, h.log = {"l": None}, []
        h._emit = lambda kind, **row: h.log.append(dict(kind=kind, **row))
        return h

    def test_actual_material_bind_preserves_pose_fingers_and_measured_frame_then_explicit_target(self):
        h = self.human()
        before = h.data.qpos.copy(), h.model.geom_contype.copy(), h.model.geom_conaffinity.copy()
        pinch, wrist = h.measured_pinch("l"), h._hand_pose("l")
        h._attach("l", "piece", manage_contacts=False)
        grasp = h.natural.carried_grasps["l"]
        np.testing.assert_allclose(grasp["rotation"], wrist[1])
        np.testing.assert_allclose(grasp["offset"], wrist[1].T@(pinch-wrist[0]))
        np.testing.assert_allclose(h.natural.finger_pose("l"), before[0][:2])
        np.testing.assert_allclose(h.natural.grasp_frame("l", np.array([.5, .4, .8]))[0], wrist[1])
        np.testing.assert_allclose(h.attached["piece"][1], wrist[1].T@(h.data.xpos[h.body_id["piece"]]-wrist[0]))
        desired = Rotation.from_euler("y", 20, degrees=True).as_matrix()
        target = np.array([.2, .1, .3])
        command = SmoresSkills.object_to(NS(), "piece", lambda driver: target, object_rotation=desired)(h)
        expected_r = desired@h.attached["piece"][2].T
        np.testing.assert_allclose(h.wrist_rotation["l"], expected_r)
        expected_p = target-expected_r@h.attached["piece"][1]+expected_r@grasp["offset"]
        np.testing.assert_allclose([command["l"][axis] for axis in "xyz"], expected_p)
        for value, expected in zip((h.data.qpos, h.model.geom_contype, h.model.geom_conaffinity), before):
            np.testing.assert_array_equal(value, expected)

    def test_nonmaterial_capture_keeps_prior_path(self):
        h = self.human(material=False)
        h._attach("l", "piece", manage_contacts=False)
        self.assertFalse(h.natural.carried_grasps)
        self.assertEqual(set(h.attached), {"piece"})

    def test_ownership_refusal_does_not_adopt_or_bind(self):
        h = self.human()
        h.interaction_guard = lambda side, item: "partner owns the material"
        with self.assertRaisesRegex(InteractionBlocked, "partner"):
            h._attach("l", "piece", manage_contacts=False)
        self.assertFalse(h.natural.carried_grasps)
        self.assertFalse(h.attached)


if __name__ == "__main__":
    unittest.main()
