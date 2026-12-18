"""A TakeOffTop that does not end leaves the piece where it is on the stick (an Argon run, seed 9, crashed):
it followed the hand after a failed take-off, and a refused grasp then left it freed and unheld."""

import unittest
from types import SimpleNamespace

import numpy as np

from cooke.tasks.fruit_skewer import person_attach as fa
from cooke.human.scripted_human import InteractionBlocked


def welds(validate):
    w = fa.StickWelds.__new__(fa.StickWelds)
    w.entries = {"kiwi_4": dict(skewer="skewer_5", side="r", mode="slide_out", s0=0.02)}
    w.events = []
    w.data = SimpleNamespace(time=1039.5)
    w.h = SimpleNamespace(validate_attach=validate)
    w.scene = SimpleNamespace(stick=lambda _: (np.zeros(3), np.array([1.0, 0.0, 0.0]), 0.10, None), half_len=lambda _: 0.01)
    w._plug = lambda _: (None, np.array([0.15, 0.0, 0.0]), None)
    w._s_now = lambda e: 0.13 if e["mode"] == "slide_out" else e["s"]
    return w


class TakeoffStopTests(unittest.TestCase):
    def test_refused_grasp_keeps_the_piece_on_the_stick(self):
        def refuse(side, label):
            raise InteractionBlocked(f"grasp rejected: actual hand is 63.8 cm from {label}")

        w = welds(refuse)
        self.assertFalse(w.finish_takeoff("kiwi_4", "r"))
        self.assertEqual(w.entries["kiwi_4"]["mode"], "fixed")
        self.assertAlmostEqual(w.entries["kiwi_4"]["s"], 0.13)
        self.assertEqual(w.events[-1]["event"], "take off stopped")
        self.assertIn("63.8 cm", w.events[-1]["why"])

    def test_stop_only_acts_on_a_sliding_piece(self):
        w = welds(None)
        w.entries["kiwi_4"].update(mode="fixed", s=0.05)
        w.stop_takeoff("kiwi_4", "x")
        w.stop_takeoff("orange_1", "x")
        self.assertEqual((w.entries["kiwi_4"]["s"], w.events), (0.05, []))


if __name__ == "__main__":
    unittest.main()
