"""Any-direction piercing (cooke/tasks/fruit_skewer/pierce.py): the benchmark's fruit pieces (a ``pierce_any`` site) can be
pierced from any side; the ring is rebuilt around the stick and restored when the piece comes off."""

import unittest

import numpy as np

from cooke.tasks.fruit_skewer.pierce_bench import Bench

SIDE = (0.7071068, 0.0, 0.0, 0.7071068)
FACE = (0.7071068, 0.0, -0.7071068, 0.0)
OBLIQUE = (0.9238795, 0.0, 0.0, 0.3826834)


def push(kind, quat, offset_mm=0.0, depth=0.03):
    b = Bench([kind], "level", library="custom/fruit", skewer="custom/fruit/skewer", piece_scale=1.25)
    s = b.rule.skewers[0]
    for g in (s.stick, s.tip):
        b.model.geom_friction[g] = [2.5, 0.05, 0.0001]
    b.grip(0, b.tip + b.axis * 0.035 + np.array([0.0, offset_mm / 1000, 0.0]), quat)
    b.wait(0.1)
    b.move_hand(0, -b.axis * (0.035 + depth), 0.04)
    return b


class PierceAnyDirectionTests(unittest.TestCase):
    def test_v5_pieces_pierce_from_the_side_and_stay_on(self):
        for kind, quat in (("strawberry", SIDE), ("kiwi", FACE), ("orange", FACE), ("pineapple", OBLIQUE)):
            b = push(kind, quat)
            self.assertTrue(b.rule.pieces[0].any_direction, kind)
            b.release(0)
            b.wait(1.5)
            self.assertTrue(b.pierced(0), kind)
            self.assertGreater(b.piece_pos(0)[2], 0.28, kind)

    def test_off_centre_side_push_does_not_pierce(self):
        b = push("strawberry", SIDE, offset_mm=6.0)
        self.assertFalse(b.pierced(0))
        self.assertEqual(b.rule.events, [])

    def test_pulled_off_piece_is_freed_and_its_ring_restored(self):
        b = push("kiwi", FACE)
        self.assertTrue(b.pierced(0))
        p = b.rule.pieces[0]
        moved = [g for g, (pos, quat, _, _) in p.home.items() if not np.allclose(b.model.geom_quat[g], quat)]
        self.assertTrue(moved)
        b.move_hand(0, b.axis * 0.1, 0.04)
        b.release(0)
        b.wait(0.5)
        self.assertFalse(b.pierced(0))
        for g, (pos, quat, size, sameframe) in p.home.items():
            np.testing.assert_allclose(b.model.geom_pos[g], pos)
            np.testing.assert_allclose(b.model.geom_quat[g], quat)
            np.testing.assert_allclose(b.model.geom_size[g], size)
            self.assertEqual(int(b.model.geom_sameframe[g]), sameframe)


if __name__ == "__main__":
    unittest.main()
