"""The retry's return_empty_hands must still open a hand that pinches a seated piece (the attach drops it from
h.attached at capture). Communication-off latency-aware seed 8: after an unreachable push the hand kept
the kiwi and every later SkewerPiece said "the right hand is not free". No scene."""

import types
import unittest

from cooke.tasks.fruit_skewer import skills as fs


def person(held, attached):
    released = []
    return types.SimpleNamespace(body=types.SimpleNamespace(held=held), attached=attached, pending_restore={},
                                 data=types.SimpleNamespace(time=734.8),
                                 stick_welds=types.SimpleNamespace(release=released.append)), released


class SeatedLetGoTests(unittest.TestCase):
    def test_hand_on_a_seated_piece_lets_go(self):
        h, released = person({"l": "skewer_5", "r": "kiwi_3"}, {"skewer_5": ("l", None, None)})
        phases = fs.let_go_seated(h)
        self.assertEqual([p["kind"] for p in phases], ["steps", "call"])
        self.assertEqual(phases[0]["steps"][0](h), {"r": {"gripper": 1.0}})
        phases[1]["fn"](h)
        self.assertEqual(released, ["kiwi_3"])
        self.assertIn(("r", "kiwi_3"), h.pending_restore)

    def test_hands_that_hold_attached_items_or_nothing_stay(self):
        h, _ = person({"l": "skewer_5", "r": "orange_2"}, {"skewer_5": ("l", None, None), "orange_2": ("r", None, None)})
        self.assertEqual(fs.let_go_seated(h), [])
        h, _ = person({"l": "skewer_5", "r": None}, {"skewer_5": ("l", None, None)})
        self.assertEqual(fs.let_go_seated(h), [])


if __name__ == "__main__":
    unittest.main()
