"""Arrival is measured before a supported recovery advances to its next phase."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from cooke.human.human_skills import HumanMotionController


class ArrivalTest(unittest.TestCase):
    def test_floor_source_requires_a_nearby_fixture_clear_standing_pose(self):
        from unittest.mock import patch
        from cooke.human import floor_motion

        natural = SimpleNamespace(stance=lambda: np.array([0.0, 0.0, 0.0, 1.0]), stance_ok=Mock(return_value=True))
        human = SimpleNamespace(natural=natural, frame=SimpleNamespace(point=lambda p: p))
        scene = SimpleNamespace(centre=lambda item: np.array([0.2, -0.23, -0.95]))
        with patch.object(floor_motion, "floor_capable", return_value=True):
            self.assertTrue(floor_motion.source_supported(scene, human, "bread"))
            scene.centre = lambda item: np.array([3.0, 0.0, -0.95])
            self.assertFalse(floor_motion.source_supported(scene, human, "bread"))
            scene.centre = lambda item: np.array([0.2, -0.23, -0.95])
            natural.stance_ok.return_value = False
            self.assertFalse(floor_motion.source_supported(scene, human, "bread"))

    def test_supported_preview_restores_private_pose_and_motion_context(self):
        class State:
            pass

        h, natural, body, ik = (State() for _ in range(4))
        h.body, h.natural, body.ik = body, natural, ik
        body.T, ik.qpos = np.eye(4), np.array([0.1, 0.2, 0.3])
        body.save = lambda: ik.qpos.copy()
        body.restore = lambda q: ik.qpos.__setitem__(slice(None), q)
        ik.set_base = Mock()
        h.log, natural.steps = [], []
        h.grab_points, h.extra_rot, h.wrist_rotation = {}, {"l": None}, {"l": None}
        h.hold_legs = np.array([0.3])
        natural.bowl_grasps, natural.support_origin = {}, {"lean": 26.0, "wrist": False}
        h.sync_pose, h.reset_motion_constraints = Mock(), Mock()
        h.objects_h = lambda: {}

        def prepare(driver):
            ik.qpos[-1] = 1.8
            driver.hold_legs[:] = 1.8
            driver.grab_points["cheese"] = object()
            natural.bowl_grasps["l"] = (np.eye(3), 0.5)
            natural.support_origin["lean"] = 69.0

        def move(*args):
            self.assertEqual(ik.qpos[-1], 1.8)
            self.assertEqual(natural.support_origin["lean"], 69.0)
            return [np.zeros(2)], [], "accepted"

        h._move = move
        self.assertTrue(HumanMotionController.preview_reach(h, lambda h: {}, prepare=prepare))
        np.testing.assert_array_equal(ik.qpos, [0.1, 0.2, 0.3])
        np.testing.assert_array_equal(h.hold_legs, [0.3])
        self.assertEqual(h.grab_points, {})
        self.assertEqual(natural.bowl_grasps, {})
        self.assertEqual(natural.support_origin, {"lean": 26.0, "wrist": False})

    def test_approach_records_the_accepted_frames_before_playback(self):
        frames = [np.array([0.1, 0.2])]
        events = []

        def capture(h, planned):
            events.append(("capture", [q.copy() for q in planned]))

        h = SimpleNamespace(
            failed=None,
            t0=0.0,
            decisions=[],
            queue=[dict(kind="steps", name="approach", steps=[lambda h: {"l": {"x": 0.2}}], on_planned=capture)],
            objects_h=lambda: {},
            _move=lambda *a: (frames, [], "accepted"),
            _result=Mock(),
            _play=lambda *a: events.append(("play", None)),
        )
        HumanMotionController._decide(h, 1.0)
        self.assertEqual([e[0] for e in events], ["capture", "play"])
        np.testing.assert_array_equal(events[0][1][0], frames[0])

    def test_frames_keep_the_goal_until_measured_arrival(self):
        arrival = Mock(side_effect=[(False, {"position_m": 0.068}), (True, {"position_m": 0.001})])
        plan, next_phase = Mock(return_value=[np.zeros(2)]), Mock()
        h = SimpleNamespace(
            failed=None,
            t0=0.0,
            motion_contacts=None,
            queue=[dict(kind="frames", name="walk", plan=plan, arrival=arrival), dict(kind="call", fn=next_phase)],
            sync_pose=Mock(),
            _play=Mock(),
            _emit=Mock(),
            _fail=Mock(),
            _finish=Mock(),
            hold_base=np.array([0.1, 0.2, 0.0]),
        )
        HumanMotionController._decide(h, 0.0)
        HumanMotionController._decide(h, 0.23)
        next_phase.assert_not_called()
        self.assertEqual(h.queue[0]["kind"], "frames")
        np.testing.assert_array_equal(h.hold_base, [0.1, 0.2, 0.0])
        HumanMotionController._decide(h, 0.40)
        next_phase.assert_called_once_with(h)
        plan.assert_called_once_with(h)
        h.sync_pose.assert_called_once_with()
        h._fail.assert_not_called()
        h._finish.assert_called_once_with(0.40)


class WorktopTest(unittest.TestCase):
    def test_visual_plate_child_cannot_hide_physical_table(self):
        import mujoco
        from cooke.tasks.state_base import StateBase

        model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
        <body name="table" pos="0 0 .9"><geom name="tabletop" type="box" size=".5 .5 .05"/></body>
        <body name="plate" pos="0 0 .98"><freejoint/><geom type="box" size=".1 .1 .005"/>
          <body name="decoration"><geom type="box" size=".1 .1 .001" pos="0 0 -.025"
           contype="0" conaffinity="0" group="1"/></body></body>
        </worldbody></mujoco>""")
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        engine = SimpleNamespace(model=model, serving_plate=dict(body=model.body("plate").id), worktop=0.95)
        groups = model.geom_group.copy()
        surface = StateBase._work_surface(engine, data)
        self.assertIsNotNone(surface)
        self.assertAlmostEqual(surface["high"][2], 0.95)
        self.assertIn(model.geom("tabletop").id, surface["geoms"])
        np.testing.assert_array_equal(model.geom_group, groups)


if __name__ == "__main__":
    unittest.main()


class WalkGoalTest(unittest.TestCase):
    def test_walk_goal_stops_short_of_the_object_facing_it(self):
        """A floor object beyond the stance search (Kitchen Cleanup's walk_first): the walk ends ``stop`` m short
        of it on the straight way there, turned to face it by the smaller turn, at the same height."""
        import math

        from cooke.human.floor_motion import walk_goal

        stance = np.array([0.0, 0.7, -math.pi / 2, 0.96])
        goal = walk_goal(stance, np.array([0.35, 2.05, 0.02]), 0.45)
        to = np.array([0.35, 2.05]) - stance[:2]
        self.assertAlmostEqual(float(np.linalg.norm(goal[:2] - np.array([0.35, 2.05]))), 0.45, places=6)
        self.assertAlmostEqual(float(np.cross(to, goal[:2] - stance[:2])), 0.0, places=6)
        self.assertAlmostEqual(goal[2], math.atan2(to[1], to[0]), places=6)
        self.assertLess(abs(goal[2] - stance[2]), math.pi + 1e-9)
        self.assertEqual(goal[3], stance[3])
        goal = walk_goal(np.array([0.0, 0.0, 3.0, 0.96]), np.array([-1.0, -0.2, 0.0]), 0.45)
        self.assertAlmostEqual(goal[2], 3.0 + math.atan2(math.sin(math.atan2(-0.2, -1.0) - 3.0),
                                                        math.cos(math.atan2(-0.2, -1.0) - 3.0)), places=9)
        self.assertLess(abs(goal[2] - 3.0), 0.5)
        np.testing.assert_allclose(walk_goal(stance, stance[:2], 0.45), stance)
