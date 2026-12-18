"""A rod let go where its recovery lift was refused is not work in progress (an H-H pair-qwen run).

Seed 2, latency-free talk: person 0's RecoverReleasedSkewer of the partner's parked raw rod R01 was
refused by the fixed worktop (89.7 s); ParkHeldSkewer let it go in place (phase displaced,
lift_refused_poses), so RecoverReleasedSkewer leaves it until it moves. From 130.1 s both hands were empty, two
s'mores were done, slot 1 held a ready base and raw rods 03 / R02 / R03 were on the stands, yet TakeLoadedSkewer was
refused for both ("enough valid skewers already in progress": R01 still counted) until the 222 s cap. Rules under
test (GrillTaskRules.active_valid / stranded_rod): such a rod, unmoved and not held, is not counted, so a fresh rod
may be taken; once it moves, is held, or was never refused, the count is as before. No physics episode, no model
call; namespace stubs are artificial fixtures.
"""
from types import SimpleNamespace as NS
import unittest

import numpy as np

from cooke.tasks.smores.rules import BindingUnavailable, GrillTaskRules

R01_AT = [0.62, -0.18, 0.93]


def stuck_world():
    """The recorded state at 130.13 s: 01 and 02 assembled, R01 displaced (raw) where its lift was refused."""
    actors = [dict(id="0", side="human", kind="human", human=NS(attached={})),
              dict(id="1", side="robot", kind="human", human=NS(attached={}))]
    poses = {"robot_skewer_01": np.array(R01_AT)}
    rt = NS(actors=actors, N=3, rack_cfg=dict(reach_by_side={}),
            rack_line=NS(positions=[NS(index=i) for i in (1, 2, 3, 4)]), rack_free=lambda index, attached: True, usable_material=lambda key: True,
            attached=lambda: set().union(*(set(a["human"].attached) for a in actors)),
            pos=lambda name: poses.get(name, np.zeros(3)), lift_refused_poses={"R01": list(R01_AT)})
    rules = GrillTaskRules.__new__(GrillTaskRules)
    rules.runtime, rules.actors, rules.binding_diagnostics = rt, actors, {}
    phases = {"01": "assembled", "02": "assembled", "03": "supply", "R01": "displaced", "R02": "supply",
              "R03": "supply"}
    rules.items = {key: dict(side="robot" if key.startswith("R") else "human", phase=phase, k=int(key[-1]), spare=False,
                             skewer=("robot" if key.startswith("R") else "human") + "_skewer_0" + key[-1])
                   for key, phase in phases.items()}
    return rules, rt, poses


def takeable(rules, aid):
    try:
        return [row["item"] for row in rules.bind_take(aid, dict(task="TakeLoadedSkewer"), set(), None)]
    except BindingUnavailable as why:
        return str(why)


class StrandedRod(unittest.TestCase):
    def test_a_rod_let_go_where_its_lift_was_refused_frees_a_fresh_take(self):
        rules, rt, _ = stuck_world()
        self.assertTrue(rules.stranded_rod("R01"))
        self.assertEqual(rules.active_valid(), 2)
        self.assertEqual(takeable(rules, "0"), ["03"])
        self.assertEqual(takeable(rules, "1"), ["R02", "R03"])

    def test_without_a_refused_lift_the_count_is_unchanged(self):
        rules, rt, _ = stuck_world()
        rt.lift_refused_poses = {}
        self.assertEqual(rules.active_valid(), 3)
        self.assertEqual(takeable(rules, "0"), "enough valid skewers already in progress")
        del rt.lift_refused_poses
        self.assertEqual(rules.active_valid(), 3)

    def test_a_moved_or_held_rod_counts_again(self):
        rules, rt, poses = stuck_world()
        poses["robot_skewer_01"] = np.array(R01_AT) + [0.02, 0., 0.]
        self.assertFalse(rules.stranded_rod("R01"))
        self.assertEqual(takeable(rules, "0"), "enough valid skewers already in progress")
        poses["robot_skewer_01"] = np.array(R01_AT) + [0.004, 0., 0.]
        self.assertTrue(rules.stranded_rod("R01"))
        rt.actors[1]["human"].attached["robot_skewer_01"] = ("r",)
        self.assertFalse(rules.stranded_rod("R01"))
        self.assertEqual(rules.active_valid(), 3)


if __name__ == "__main__":
    unittest.main()
