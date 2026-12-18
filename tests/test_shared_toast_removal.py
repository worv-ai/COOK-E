"""An idle peer may retrieve ready toast from the other heater, without stealing a reservation."""
import unittest
from contextlib import ExitStack
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from cooke.human import human_skills as sk, skill_geometry, skill_phases
from cooke.tasks.sandwich import skills as sandwich_skills


class SharedToastRemovalTest(unittest.TestCase):
    def run_plan(self, shared=True, reserved=(), heating=False):
        scene = NS(data=None, schedule_peers=[object()] if shared else [], reserved_items=set(reserved),
                   breads=lambda: ["toast_a"], centre=lambda n: np.array([0., 0., 0.]),
                   top=lambda n: 0.1, toaster="toaster", plate="plate")
        with ExitStack() as stack:
            mocks = dict(person_half=lambda s: "b", half_of=lambda s,p: "a",
                         in_toaster=lambda s,n,half=None: half in (None, "a"),
                         toasting=lambda s,h: heating, toaster_popping=lambda s,h: False,
                         bottom_bread=lambda s: None, pick_steps=lambda *a: [],
                         _lay_slice=lambda *a: [])
            for name, value in mocks.items():
                owner = {"pick_steps": skill_phases, "_lay_slice": sandwich_skills}.get(name, skill_geometry)
                stack.enter_context(patch.object(owner, name, value))
            return sk.plan("TakeToastOut", scene, NS(grab_points={}))

    def test_peer_can_empty_other_ready_half(self):
        _, info = self.run_plan()
        self.assertEqual((info["item"], info["half"]), ("toast_a", "a"))

    def test_reservation_heating_and_solo_boundary_remain(self):
        for kwargs in (dict(reserved=["toast_a"]), dict(heating=True), dict(shared=False)):
            with self.subTest(kwargs=kwargs), self.assertRaises(sk.SkillError):
                self.run_plan(**kwargs)


if __name__ == "__main__":
    unittest.main()
