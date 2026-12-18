"""Fruit reach checks keep the starting clearance during a move when the initial stance already touches the worktop."""

import math
import types
import unittest
from unittest import mock

import mujoco
import numpy as np

from cooke.human import natural_human as nh
from cooke.tasks.fruit_skewer import skills as fs

TURN = -math.pi / 2 + 0.1
HALF_Y = fs.PRE_AUDIT_FOOTPRINT[0] * abs(math.sin(TURN)) + fs.PRE_AUDIT_FOOTPRINT[1] * abs(math.cos(TURN))


def rule(geoms=""):
    """A NaturalMotion stand-in with the rule: home (0, 1.0) facing -y, worktop edge at y 0.5."""
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="base"><freejoint/>'
                                           f'<geom size=".1"/></body>{geoms}</worldbody></mujoco>')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    frame = types.SimpleNamespace(point=lambda p: np.asarray(p), R=np.eye(3))
    nat = types.SimpleNamespace(d=types.SimpleNamespace(model=model, data=data, frame=frame, table=np.array([0.0, 0.5]),
                                                        _emit=mock.Mock()),
                                sh=types.SimpleNamespace(_subtree=lambda m, b: np.array([b])),
                                home=np.array([0.0, 1.0, -math.pi / 2, 0.965]))
    fs.pre_audit_stance_rule(nat)
    return nat



class PreAuditStanceTests(unittest.TestCase):
    def test_forward_room_takes_an_origin(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="base"><freejoint/>'
                                               '<geom size=".1"/></body></worldbody></mujoco>')
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        frame = types.SimpleNamespace(point=lambda p: np.asarray(p), R=np.eye(3))
        nat = types.SimpleNamespace(d=types.SimpleNamespace(model=model, data=data, frame=frame, table=np.array([0.0, 0.5])),
                                    sh=types.SimpleNamespace(_subtree=lambda m, b: np.array([b])),
                                    home=np.array([0.0, 1.0, 0.0]))
        fs.pre_audit_stance_rule(nat)
        self.assertEqual(nat.forward_room(np.array([0.0, 0.9, 0.0])), nat.forward_room())


class PreAuditMarginKeptTests(unittest.TestCase):
    Y_TOP = 0.70 - HALF_Y + 0.0006
    GEOMS = (f'<geom type="box" pos="0.5 {Y_TOP / 2:.6f} 0.925" size="0.2 {Y_TOP / 2:.6f} 0.025"/>'
             '<geom type="box" pos="0.95 0.8 0.5" size="0.05 0.05 0.3"/>')

    def setUp(self):
        self.nat = rule(self.GEOMS)
        self.start = np.array([0.5, 0.70, TURN, 0.965])
        self.nat.stance = lambda: self.start

    def test_a_refused_start_keeps_what_it_has_for_its_move(self):
        nat, start = self.nat, self.start
        found = nat.pre_audit_violations(start)
        self.assertEqual(list(found), [0])
        self.assertAlmostEqual(found[0], 0.0006, places=5)
        self.assertFalse(nat.stance_ok(start))
        detail = {}
        self.assertFalse(nat.stance_ok(start, detail=detail))
        self.assertEqual(detail["rule"], "pre_audit")
        with nat.margin_kept():
            self.assertTrue(nat.stance_ok(start))
            self.assertTrue(nat.stance_ok(start + [0.0, 0.0003, 0.0, 0.0]))
            self.assertTrue(nat.stance_ok(start + [0.0, 0.01, 0.0, 0.0]))
            self.assertFalse(nat.stance_ok(start + [0.0, -0.0003, 0.0, 0.0]))
            self.assertFalse(nat.stance_ok(np.array([0.70, 0.82, TURN, 0.965])))
            self.assertFalse(nat.stance_ok(np.array([0.0, 0.69, -math.pi / 2, 0.965])))
            with nat.margin_kept():
                self.assertTrue(nat.stance_ok(start))
        self.assertIsNone(nat.pre_audit_kept)
        self.assertFalse(nat.stance_ok(start))
        self.assertEqual(nat.d._emit.call_args.args[0], "stance_margin_kept")
        self.assertEqual(nat.d._emit.call_count, 1)

    def test_an_allowed_start_or_one_deep_inside_is_unchanged(self):
        nat = self.nat
        for start in (np.array([0.0, 1.0, -math.pi / 2, 0.965]),
                      np.array([0.5, 0.70 - 0.02, TURN, 0.965])):
            with self.subTest(start=start.tolist()):
                self.nat.stance = lambda: start
                ok = nat.stance_ok(start)
                deeper = start + [0.0, -0.001, 0.0, 0.0]
                with nat.margin_kept():
                    self.assertIsNone(nat.pre_audit_kept)
                    self.assertEqual(nat.stance_ok(start), ok)
                    self.assertEqual(nat.stance_ok(deeper), not nat.pre_audit_violations(deeper))
        nat.d._emit.assert_not_called()

    def test_the_moves_use_it(self):
        seen = nh._keeps_margin(lambda motion: motion.pre_audit_kept)(self.nat)
        self.assertEqual(list(seen), [0])
        self.assertIsNone(self.nat.pre_audit_kept)


if __name__ == "__main__":
    unittest.main()
