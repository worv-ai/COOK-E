"""Held material clips near low fixed geometry (an H+R run: heater stand foot under the held cracker).

Small XML/namespace cases are artificial fixtures, not recipe evidence.
"""
from types import SimpleNamespace as NS
import unittest

import mujoco
import numpy as np

from cooke.tasks.smores.motion import SmoresMotionController

EYE = np.eye(3)


class HeldHeightFloor(unittest.TestCase):
    def human(self, *, material="cracker", config=None):
        box = NS(center=np.array([0., 0., .9]), half=np.array([.02, .02, .002]), rotation=EYE)
        adapter = NS(runtime=NS(materials={"cracker": {}}), boxes=lambda name: [box])
        return NS(smores_motion_config=config or {}, _smores_payload_adapter=adapter, phase_name="carry",
                  attached={material: ("l", np.array([0., 0., -.1]), EYE)},
                  _hand_pose=lambda side: (np.array([0., 0., 1.]), EYE),
                  body=NS(hand_rotation=lambda side: EYE, pinch=lambda side: np.array([0., 0., 1.05]),
                          grasp_offset=lambda side: np.array([0., 0., .05])))

    def floor(self, h, by_hand):
        return SmoresMotionController.held_height_floor(h, by_hand)

    def test_floor_is_the_lower_of_start_and_end_payload_heights(self):
        h = self.human()
        targets, row = self.floor(h, {"l": dict(x=.3, y=0., z=1.25)})
        self.assertAlmostEqual(row["start_payload_low_h"], .898)
        self.assertAlmostEqual(row["end_payload_low_h"], 1.098)
        self.assertAlmostEqual(targets["l"]["payload_clearance"]["floor"], .893)
        vertices = np.asarray(targets["l"]["payload_clearance"]["vertices"])
        self.assertAlmostEqual(vertices[:, 2].min(), -.102)
        self.assertFalse(row["goal_credit"])
        targets, row = self.floor(h, {"l": dict(x=.3, y=0., z=.95)})
        self.assertAlmostEqual(targets["l"]["payload_clearance"]["floor"], .793)
        targets, row = self.floor(h, {"l": dict(x=.3, y=0.)})
        self.assertAlmostEqual(targets["l"]["payload_clearance"]["floor"], .893)

    def test_out_of_scope_commands_are_unchanged(self):
        command = {"l": dict(x=.3, y=0., z=1.)}
        targets, row = SmoresMotionController.held_height_floor(self.human(), command, measured_start=False)
        self.assertIs(targets, command)
        self.assertIsNone(row)
        for h, by_hand in ((self.human(material="skewer"), command),
                           (self.human(config={"held_height_floor": {"enabled": False}}), command),
                           (self.human(), {"l": dict(gripper=1.)}),
                           (self.human(), {"r": dict(x=.3, y=0., z=1.)}),
                           (self.human(), {"l": dict(x=.3, payload_clearance=dict(vertices=[], floor=0.))})):
            targets, row = self.floor(h, by_hand)
            self.assertIs(targets, by_hand)
            self.assertIsNone(row)


XML = """<mujoco><worldbody>
  <geom name="foot" type="box" pos=".3 0 .005" size=".02 .02 .005"/>
  <body name="arm"><joint name="slide_x" type="slide" axis="1 0 0"/>
    <geom type="sphere" size=".01" pos="0 0 .5" contype="0" conaffinity="0"/>
    <body name="wrist" pos="0 0 .1"/>
  </body>
  <body name="cracker" pos="0 0 .03"><freejoint/><geom name="cracker_geom" type="box" size=".02 .02 .002"/></body>
</worldbody></mujoco>"""


class HeldStanceClearance(unittest.TestCase):
    def setUp(self):
        model = mujoco.MjModel.from_xml_string(XML)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        cracker = model.geom("cracker_geom").id
        self.log = []
        self.adapter = NS(runtime=NS(materials={"cracker": {}}, model=model, body=lambda n: model.body(n).id),
                          geoms=lambda name: [cracker], _geom_owners={cracker: "cracker"})
        self.h = NS(model=model, data=data, attached={"cracker": ("l", np.array([0., 0., -.07]), EYE)},
                    body=NS(names=("slide_x",)), base_adr=np.array([], int), leg_adr=np.array([], int),
                    hand_body={"l": model.body("wrist").id}, smores_motion_config={"held_stance_clearance_m": .02},
                    _emit=lambda kind, **row: self.log.append((kind, row)))

    def check(self, start, end):
        frames = [np.array([start + (end - start) * k / 4]) for k in range(5)]
        return SmoresMotionController.held_stance_clearance(self.h, self.adapter, frames, None, None)

    def test_step_ending_close_above_fixed_geometry_is_refused(self):
        with self.assertRaisesRegex(ValueError, "within 0.020m of fixed geometry @geom:0"):
            self.check(0., .3)
        self.assertEqual(self.log[-1][0], "smores_held_stance_clearance_refused")
        self.assertAlmostEqual(self.log[-1][1]["end_clearance_m"], .018, places=4)

    def test_clear_or_not_worse_steps_pass(self):
        self.assertIsNone(self.check(0., .1))
        self.assertIsNone(self.check(.3, .3))
        self.h.smores_motion_config = {"held_stance_clearance_m": 0.}
        self.assertIsNone(self.check(0., .3))
        self.h.smores_motion_config = {}
        self.assertIsNone(self.check(0., .3))
        self.h.smores_motion_config = {"held_stance_clearance_m": .02}
        self.h.attached = {"skewer": self.h.attached["cracker"]}
        self.assertIsNone(self.check(0., .3))


class AdjacentFixtureDeparture(unittest.TestCase):
    """A recorded run: a held piece lifted off its support 0.1-0.3 mm beside a static rack face."""

    def setUp(self):
        self.callback = mujoco.get_mjcb_contactfilter()
        mujoco.set_mjcb_contactfilter(None)

    def tearDown(self):
        mujoco.set_mjcb_contactfilter(self.callback)

    def escape(self, initial_support=True):
        from test_smores_source_lift_reanchor import fixture
        from cooke.tasks.smores.recovery_segments import _SourceContactEscape
        f = fixture(obstacle="grill")
        side = f.model.geom("overhead").id
        f.model.geom_pos[side] = [.0225+.05+.0005, 0., .003]
        mujoco.mj_forward(f.model, f.data)
        f.scratch.qpos[:] = f.data.qpos
        mujoco.mj_kinematics(f.model, f.scratch)
        return f, side, _SourceContactEscape(f.adapter, "piece", f.scratch, initial_support=initial_support)

    def test_lift_away_from_an_adjacent_fixture_is_a_strict_departure(self):
        from cooke.tasks.smores.recovery_segments import ADJACENT_FIXED
        from cooke.human.human_skills import SkillError
        f, side, escape = self.escape()
        piece = f.model.geom("piece_geom").id
        self.assertIn((piece, side), escape.rows)
        row = next(r for r in escape.classifications if r.get("source_geom") == side)
        self.assertEqual(row["source_kind"], ADJACENT_FIXED)
        start = f.rt.pos("piece")
        for k in range(1, 5):
            escape._sample(escape.rows[(piece, side)], piece, side, (start+[0., 0., .004*k], EYE), .1*k)
        escape.finish()
        self.assertTrue(escape.rows[(piece, side)]["cleared"])
        f, side, escape = self.escape()
        row = escape.rows[(piece, side)]
        escape._sample(row, piece, side, (start+[.0012, 0., .001], EYE), .1)
        self.assertLess(row["deepest_gap"], 0.)
        with self.assertRaisesRegex(SkillError, "did not actually separate"):
            escape.finish()
        f, side, escape = self.escape()
        with self.assertRaisesRegex(SkillError, "shallow adjacent bound"):
            escape._sample(escape.rows[(piece, side)], piece, side, (start+[.002, 0., 0.], EYE), .1)

    def test_no_adjacent_departure_without_an_initial_support_lift(self):
        f, side, escape = self.escape(initial_support=False)
        self.assertFalse(any(pair[1] == side for pair in escape.rows))


if __name__ == "__main__":
    unittest.main()
