"""A held material lift starts from the measured Human pose (first-frame IK dip)."""
from types import SimpleNamespace as NS
import unittest

import mujoco
import numpy as np

from cooke.tasks.smores.motion import SmoresMotionController

XML = """<mujoco><worldbody>
  <body name="base"><joint name="base_z" type="slide" axis="0 0 1"/><geom type="sphere" size=".05"/>
    <body name="arm" pos="0 0 1"><joint name="shoulder" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 .4 0 0" size=".02"/>
      <body name="wrist" pos=".4 0 0"><geom type="sphere" size=".02"/></body>
    </body>
  </body></worldbody></mujoco>"""


class MeasuredLiftStartTests(unittest.TestCase):
    def fixture(self, first_dip_rad=.07, phase="raise ingredient clear of supply"):
        model = mujoco.MjModel.from_xml_string(XML)
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        events = []
        runtime = NS(materials={"cracker": {}}, events=events)
        adapter = NS(runtime=runtime, actor="0")
        wrist = model.body("wrist").id
        log = []
        h = NS(model=model, data=data, phase_name=phase, attached={"cracker": ("l", np.array([0., 0., -.1]), np.eye(3))},
               body=NS(names=("shoulder",)), base_adr=np.array([0]), leg_adr=np.array([], int),
               hand_body={"l": wrist}, natural=NS(pending=(np.zeros((12, 1)), None)),
               _hand_pose=lambda side: (data.xpos[wrist].copy(), data.xmat[wrist].reshape(3, 3).copy()),
               _emit=lambda kind, **row: log.append((kind, row)))
        frames = [np.array([first_dip_rad + (-.25 - first_dip_rad) * k / 11]) for k in range(12)]
        return h, adapter, frames, log

    def call(self, h, adapter, frames, **kwargs):
        return SmoresMotionController.material_lift_measured_start(h, (frames, [], "ok"), adapter, **kwargs)

    def test_any_held_clip_from_the_measured_pose_is_rebased(self):
        h, adapter, frames, log = self.fixture(phase="carry ingredient above shared assembly")
        blended = self.call(h, adapter, frames, start_joints=h.data.qpos[[1]].copy())[0]
        np.testing.assert_allclose(blended[0], h.data.qpos[[1]])
        np.testing.assert_allclose(blended[-1], frames[-1])
        self.assertLessEqual(log[-1][1]["blended_dip_below_lower_end_m"], .001)

    def test_chained_clip_keeps_native_frames(self):
        h, adapter, frames, log = self.fixture(phase="carry ingredient above shared assembly")
        self.assertIs(self.call(h, adapter, frames, start_joints=np.array([.2]))[0], frames)

    def test_blend_that_still_dips_below_both_ends_is_declined(self):
        h, adapter, frames, log = self.fixture()
        frames = [np.array([.03 + .5*np.sin(np.pi*k/11)]) if 0 < k < 11 else np.array([.03]) for k in range(12)]
        frames[-1] = np.array([0.])
        self.assertIs(self.call(h, adapter, frames)[0], frames)
        self.assertEqual(log[-1][1]["reason"], "blended clip still dips below its measured start and planned end")

    def test_dipping_first_frame_is_rebased_on_measured_pose(self):
        h, adapter, frames, log = self.fixture()
        blended, events, text = self.call(h, adapter, frames)
        self.assertEqual((events, text, len(blended)), ([], "ok", len(frames)))
        np.testing.assert_allclose(blended[0], h.data.qpos[[1]])
        np.testing.assert_allclose(blended[-1], frames[-1])
        self.assertEqual(log[-1][0], "smores_material_lift_measured_start")
        row = log[-1][1]
        self.assertGreater(row["planned_first_payload_drop_m"], .02)
        self.assertLess(row["blended_first_payload_residual_m"], 1e-9)
        self.assertGreaterEqual(row["blended_min_payload_rise_m"], -1e-9)
        self.assertFalse(row["goal_credit"])
        self.assertEqual(adapter.runtime.events[-1]["kind"], "human_source_lift_measured_start")

    def test_scratch_preview_logs_no_runtime_event(self):
        h, adapter, frames, log = self.fixture()
        h._smores_payload_scratch_owner = True
        self.call(h, adapter, frames)
        self.assertEqual(adapter.runtime.events, [])
        self.assertEqual(log[-1][0], "smores_material_lift_measured_start")

    def test_out_of_scope_moves_keep_native_frames(self):
        h, adapter, frames, log = self.fixture(first_dip_rad=.002)
        self.assertIs(self.call(h, adapter, frames)[0], frames)
        h, adapter, frames, log = self.fixture()
        h.smores_motion_config = {"measured_lift_start": {"phases": ["some other phase"]}}
        self.assertIs(self.call(h, adapter, frames)[0], frames)
        h, adapter, frames, log = self.fixture()
        h.attached = {"skewer": h.attached["cracker"]}
        self.assertIs(self.call(h, adapter, frames)[0], frames)
        h, adapter, frames, log = self.fixture()
        self.assertIs(SmoresMotionController.material_lift_measured_start(
            h, (frames, [(5, "release", "l", "cracker")], "ok"), adapter)[0], frames)
        h, adapter, frames, log = self.fixture(first_dip_rad=.3)
        self.assertIs(self.call(h, adapter, frames)[0], frames)
        self.assertEqual(log[-1][1]["reason"], "first-frame mismatch exceeds bound")


class RodRecoveryLiftStartTests(unittest.TestCase):
    """An H+R run: a parked rod's recovery lift starts from the measured pose (live first frame 2 cm aside)."""

    def rod(self, first_dip_rad, phase="lift single recovery target clear of its support"):
        h, adapter, frames, log = MeasuredLiftStartTests.fixture(self, first_dip_rad=first_dip_rad, phase=phase)
        h.attached = {"human_skewer_01": h.attached["cracker"]}
        adapter.runtime.materials = {}
        adapter.runtime.items = {"01": dict(skewer="human_skewer_01", marshmallow="human_marshmallow_01")}
        return h, adapter, frames, log

    def call(self, h, adapter, frames, **kwargs):
        return SmoresMotionController.material_lift_measured_start(h, (frames, [], "ok"), adapter, **kwargs)

    def test_small_first_frame_offset_after_the_grasp_clip_is_rebased(self):
        h, adapter, frames, log = self.rod(.004)
        blended = self.call(h, adapter, frames, start_joints=np.array([.2]))[0]
        np.testing.assert_allclose(blended[0], h.data.qpos[[1]])
        np.testing.assert_allclose(blended[-1], frames[-1])
        self.assertTrue(log[-1][1]["rod"])

    def test_other_rod_clips_and_tiny_offsets_keep_native_frames(self):
        h, adapter, frames, log = self.rod(.004, phase="carry the roasted skewer to the plate")
        self.assertIs(self.call(h, adapter, frames)[0], frames)
        h, adapter, frames, log = self.rod(.001)
        self.assertIs(self.call(h, adapter, frames)[0], frames)


if __name__ == "__main__":
    unittest.main()
