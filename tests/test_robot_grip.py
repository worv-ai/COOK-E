"""The robot grip rule of every task (all tasks): a robot hand holds an item only when
two of its fingers press it from opposite sides (tasks/robot_grip.py, settings.yaml state_engine.robot_pinch_hold).
Sandwich / Canape: state_base._holders; Cleanup: cleanup_collab.RobotHands (tests/test_cleanup_collab.py HoldersTest);
Fruit: fruit_skewer.skills.FruitScene.robot_pinched (fruit_skewer.state held_robot). No scene, no model call."""

from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from cooke.runtime.run_spec import state_engine_setting
from cooke.tasks import robot_grip
from cooke.tasks import state_base

UP, SIDE_A, SIDE_B = np.array([0.0, 0, 1]), np.array([0.0, 1, 0]), np.array([0.0, -1, 0])


class PinchRuleTest(unittest.TestCase):
    def test_on_in_the_evaluation_settings_and_shared(self):
        self.assertIs(state_engine_setting("robot_pinch_hold"), True)
        self.assertTrue(robot_grip.ROBOT_PINCH_HOLD)
        self.assertTrue(state_base.ROBOT_PINCH_HOLD)
        self.assertEqual(state_base.PINCH_OPPOSITION, robot_grip.PINCH_OPPOSITION)

    def test_opposite_sides_hold_same_side_does_not(self):
        self.assertTrue(robot_grip.pinched({1: SIDE_A, 2: SIDE_B}))
        self.assertFalse(robot_grip.pinched({1: UP, 2: UP + 0.1 * SIDE_A}))
        self.assertFalse(robot_grip.pinched({1: SIDE_A}))
        self.assertTrue(robot_grip.pinched({1: [SIDE_A, SIDE_A + UP], 2: [SIDE_B]}))
        self.assertFalse(robot_grip.pinched({1: np.zeros(3), 2: SIDE_B}))

    def test_state_base_uses_the_shared_rule(self):
        pushes = {(0, 0, 1): [SIDE_A], (0, 0, 2): [SIDE_B], (1, 0, 1): [UP], (1, 0, 2): [UP]}
        self.assertTrue(state_base.StateBase._pinched(0, 0, {1, 2}, pushes))
        self.assertFalse(state_base.StateBase._pinched(1, 0, {1, 2}, pushes))


class FakeContacts:
    """Contacts as (geom1, geom2, normal geom1 -> geom2, dist)."""

    def __init__(self, rows, t=0.0):
        self.time, self.ncon = t, len(rows)
        frame = np.zeros((len(rows), 9))
        frame[:, :3] = [r[2] for r in rows] if rows else np.zeros((0, 3))
        self.contact = SimpleNamespace(geom=np.array([r[:2] for r in rows], int).reshape(-1, 2), frame=frame,
                                       dist=np.array([r[3] for r in rows], float))  # fmt: skip


class FruitGripTest(unittest.TestCase):
    """geoms 0, 1: two fingers (bodies 10, 11) of the left hand; 2: a finger (body 12) of the right hand; 5: kiwi."""

    def scene(self, rows, t=0.0):
        model = SimpleNamespace(geom_bodyid=np.array([10, 11, 12, 0, 0, 20]),
                                body=lambda b: SimpleNamespace(name=f"finger_{b}"))  # fmt: skip
        sc = SimpleNamespace(model=model, data=FakeContacts(rows, t), _finger_geoms=np.array([0, 1, 2]),
                             _root_name={5: "kiwi_1"})  # fmt: skip
        sc.robot_touched = lambda: set()
        return sc

    def pinched(self, rows, t=0.0):
        from cooke.tasks.fruit_skewer import skills as fss

        owners = {"finger_10": ("robot", "left"), "finger_11": ("robot", "left"), "finger_12": ("robot", "right")}
        with mock.patch("cooke.robot.kitchen_robots.finger_owner", owners.get):
            return fss.FruitScene.robot_pinched(self.scene(rows, t))

    def test_two_fingers_of_one_hand_from_opposite_sides(self):
        self.assertEqual(self.pinched([(0, 5, SIDE_B, 0.0), (5, 1, SIDE_B, 0.0)]), {"kiwi_1"})

    def test_resting_jaws_one_finger_two_hands_or_a_gap_do_not_hold(self):
        self.assertEqual(self.pinched([(0, 5, -UP, 0.0), (1, 5, -UP, 0.0)]), set())
        self.assertEqual(self.pinched([(0, 5, SIDE_B, 0.0)]), set())
        self.assertEqual(self.pinched([(0, 5, SIDE_B, 0.0), (5, 2, SIDE_B, 0.0)]), set())
        self.assertEqual(self.pinched([(0, 5, SIDE_B, 0.0), (5, 1, SIDE_B, 0.01)]), set())

    def test_held_robot_and_its_mirrors_read_the_grip(self):
        import inspect

        from cooke.tasks.fruit_skewer import (
            person_recovery,
            skills as fruit_skewer_skills,
            state as fruit_skewer_state,
        )

        self.assertIn("robot_pinched()", inspect.getsource(fruit_skewer_state.FruitSkewerState.observe))
        self.assertIn("robot_pinched()", inspect.getsource(fruit_skewer_skills.robot_carried))
        self.assertIn("robot_pinched()", inspect.getsource(person_recovery.surface))


if __name__ == "__main__":
    unittest.main()
