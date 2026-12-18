"""Pierce rule (cooke/tasks/fruit_skewer/pierce.py) on the skewer bench with the benchmark's fruit pieces and skewer: centred
pushes pierce, off-centre pushes do not, pieces stack in order and the top piece comes off again."""

import unittest

import numpy as np

from cooke.tasks.fruit_skewer.pierce_bench import Bench


def bench(kinds, orientation):
    b = Bench(kinds, orientation, piece_scale=1.25)
    s = b.rule.skewers[0]
    for g in (s.stick, s.tip):
        b.model.geom_friction[g] = [2.5, 0.05, 0.0001]
    return b


class PierceRuleTests(unittest.TestCase):
    def test_centred_push_pierces_and_stays_on(self):
        b = bench(["strawberry"], "level")
        self.assertTrue(b.push_on(0, (0.0, 0.0), depth=0.02))
        b.wait(0.5)
        self.assertEqual(b.rule.order()["skewer_0"], ["piece_0"])
        plug = b.rule.pieces[0].plug
        self.assertEqual(int(b.model.geom_contype[plug]), 0)
        self.assertGreater(b.piece_pos(0)[2], 0.25)

    def test_off_centre_push_does_not_pierce(self):
        for offset in ((0.006, 0.0), (0.0, 0.006)):
            b = bench(["kiwi"], "level")
            self.assertFalse(b.push_on(0, offset, depth=0.02), offset)
            self.assertEqual(b.rule.order()["skewer_0"], [])
            self.assertEqual(int(b.model.geom_contype[b.rule.pieces[0].plug]), b.rule.pieces[0].contype)

    def test_weak_contact_does_not_pierce(self):
        b = bench(["orange"], "up")
        b.grip(0, b.tip + np.array([0, 0, 0.012]))
        b.release(0)
        b.wait(0.4)
        self.assertFalse(b.pierced(0))

    def test_order_is_read_along_the_stick(self):
        kinds = ["strawberry", "kiwi", "orange"]
        b = bench(kinds, "up")
        for j in range(3):
            self.assertTrue(b.push_on(j, (0.0, 0.0), depth=b.rule.pieces[j].half_len + 0.006), kinds[j])
            b.wait(0.8)
        self.assertEqual(b.rule.order()["skewer_0"], ["piece_0", "piece_1", "piece_2"])
        z = [b.piece_pos(j)[2] for j in range(3)]
        self.assertTrue(z[0] < z[1] < z[2], z)

    def test_top_piece_comes_off(self):
        b = bench(["pineapple", "kiwi"], "up")
        for j in range(2):
            self.assertTrue(b.push_on(j, (0.0, 0.0), depth=b.rule.pieces[j].half_len + 0.006))
            b.wait(0.8)
        top = b.piece_pos(1)
        b.grip(1, top, (0.7071068, 0, -0.7071068, 0))
        b.move_hand(1, (0, 0, 0.25), speed=0.1)
        b.wait(0.2)
        self.assertFalse(b.pierced(1))
        self.assertEqual(b.rule.order()["skewer_0"], ["piece_0"])
        self.assertEqual(int(b.model.geom_contype[b.rule.pieces[1].plug]), b.rule.pieces[1].contype)
        self.assertTrue(any(e["event"] == "freed" for e in b.rule.events))


if __name__ == "__main__":
    unittest.main()
