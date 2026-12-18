"""Rod phase follows the measured state after a refused rack grasp or a drop (the S'mores branch's tests,
from an H+R run). Ported: FailedRemovalPhase and RobotDroppedRodPhase. Not ported (their code is not ported: the bounded
rack-grasp wait and bind_remove's Robot-contact exclusion, which change normal episodes): RackGraspRobotWait,
AttachHoldHook and the bind_remove "withheld with reason" case.

An H+R run at 58.42 s: RemoveFromRack of rod 01 was refused at the capture ("Robot is contacting the target")
while the Robot re-grasped its own dropped rod R01 beside it. The Human never held 01 and it stayed on the rack
heating, but abort() recorded it as held_removed (attached() counts the Robot gripper's contact as held) and the
H+R observer never re-adopted it (its own rack lease counted as another claim): it vanished from on_heater and
RemoveFromRack was never offered again. R01 kept held_loaded while it lay on the table.

Toy runtimes only (no MuJoCo scene); the recorded-state fixture is separate. Execution belongs to Slurm.
"""
import unittest
from types import SimpleNamespace as NS

import numpy as np  # noqa: F401

ROBOT_CONTACTING_TARGET = "Robot is contacting the target"

from cooke.tasks.smores.common import OCCUPANCY, ClaimManager
from cooke.tasks.smores.rules import GrillTaskRules
from cooke.tasks.smores.runtime import GrillRuntime
from cooke.tasks.smores.robot_observer import GrillHRObserver


class RackLine:
    def __init__(self, n=4):
        self.positions = [NS(index=i, half_width=.02) for i in range(n)]

    def keys(self, index):
        return [f"rack/{int(index)}"]

    def nearest(self, coord):
        index = int(round(float(coord) / .1))
        return index, abs(float(coord) - index * .1)

    def position(self, index):
        return self.positions[int(index)]

    def blocked_by(self, observed):
        out = {p.index: [] for p in self.positions}
        for name, coord in observed.items():
            out[self.nearest(coord)[0]].append(name)
        return out


class ToyRuntime:
    """Measured state set by the test: who grasps / touches each rod, rack contacts, put-down zone."""
    abort = GrillRuntime.abort
    observed_rod_phase = GrillRuntime.observed_rod_phase
    grasp_held = GrillRuntime.grasp_held
    _drop = GrillRuntime._drop
    _reserve = GrillRuntime._reserve
    prefix = ""

    def __init__(self):
        self.items = {k: dict(skewer=f"skewer_{k}", marshmallow=f"marsh_{k}", phase="supply", rack=None, plate=None,
                              side="robot" if k.startswith("R") else "human") for k in ("01", "R01")}
        self.claims, self.leases, self.events = ClaimManager(), {}, []
        self.rack_line = RackLine()
        self.human = NS(attached={})
        self.actors = [dict(id="0", kind="human", side="human", human=self.human, current=None)]
        self.external_held = set()
        self.touching = set()
        self.on_rack = {"01": 1}
        self.in_zone = set()
        self.started = {"01"}
        self.data = NS(time=0., ncon=0, contact=[])
        self.model = NS(body=lambda b: NS(name=b))
        self.history = NS(stable=lambda data, body: True)
        self.sessions = NS(exit_dose=lambda key: 0.)

    def attached(self):
        return set(self.human.attached) | set(self.external_held) | set(self.touching)

    def facts(self, key, held):
        it = self.items[key]
        index = self.on_rack.get(key)
        contacts = [index is not None, index is not None]
        return dict(skewer_held=it["skewer"] in held, marsh_held=it["marshmallow"] in held, mounted=True,
                    fallen=False, rack_contacts=contacts, rack_coord_m=.1 * (index or 0), rack_target=index or 0,
                    rack_target_error_m=0., on_rack_geometry=index is not None, heated=index is not None,
                    in_discard=key in self.in_zone, off_rack=index is None, out_of_holder=True)

    def heat_started(self, key):
        return key in self.started

    def terminal_material(self, key):
        return False

    def rack_observed(self, held):
        return {k: .1 * i for k, i in self.on_rack.items() if self.items[k]["skewer"] not in held}

    def rack_contacts(self, skewer):
        key = next(k for k, it in self.items.items() if it["skewer"] == skewer)
        return [key in self.on_rack] * 2

    def body(self, name):
        return name

    def goal(self, attached=None):
        return dict(slots={})

    def item_dose(self, key):
        return 50. if key == "01" else 0.

    def lease_owners(self, index):
        return self.claims.owners(f"rack/{index}")

    def place_on_rack(self, key, index):
        self.items[key].update(phase="on_rack", rack=index)
        self._reserve("item:" + key, self.rack_line.keys(index), OCCUPANCY, 0., "rack")


def toy_rules(rt):
    return NS(runtime=rt, items=rt.items, binding_diagnostics={}, rack_reach=lambda aid: {0, 1, 2, 3},
              actor_kind=lambda aid: "human")


class FailedRemovalPhase(unittest.TestCase):
    def setUp(self):
        self.rt = ToyRuntime()
        self.rt.place_on_rack("01", 1)
        self.rt.items["01"]["phase"] = "removing"

    def test_refused_capture_with_robot_touching_leaves_rod_on_rack(self):
        rt = self.rt
        rt.touching = {"skewer_01"}
        rt.abort("RemoveFromRack", "01", 58.42, dict(actor="0", rack=1), ROBOT_CONTACTING_TARGET)
        self.assertEqual(rt.items["01"]["phase"], "on_rack")
        self.assertEqual(rt.items["01"]["rack"], 1)
        self.assertEqual(rt.lease_owners(1), {"item:01"})
        self.assertEqual(rt.events[-1]["reobserved_phase"], "on_rack")

    def test_rod_really_in_hand_is_held_and_rod_fallen_to_table_frees_rack(self):
        rt = self.rt
        rt.human.attached = {"skewer_01": ("r",)}
        rt.abort("RemoveFromRack", "01", 58.42, dict(actor="0", rack=1), "lift refused")
        self.assertEqual(rt.items["01"]["phase"], "held_removed")
        rt.human.attached = {}
        rt.on_rack = {}
        rt.items["01"]["phase"] = "removing"
        rt.abort("RemoveFromRack", "01", 59., dict(actor="0", rack=1), "dropped")
        self.assertEqual(rt.items["01"]["phase"], "displaced")
        self.assertIsNone(rt.items["01"]["rack"])
        self.assertEqual(rt.lease_owners(1), set())

    def test_interrupted_recovery_ending_on_rack_takes_its_occupancy(self):
        rt = ToyRuntime()
        rt.items["01"]["phase"] = "displaced"
        rt.on_rack = {"01": 2}
        rt.abort("RecoverReleasedSkewer", "01", 70., dict(actor="0"), "segment refused")
        self.assertEqual(rt.items["01"]["phase"], "on_rack")
        self.assertEqual(rt.items["01"]["rack"], 2)
        self.assertEqual(rt.lease_owners(2), {"item:01"})

    def test_observer_readopts_stale_held_rod_resting_on_rack_and_removal_is_offered_again(self):
        rt = self.rt
        rt.items["01"]["phase"] = "held_removed"
        rules = toy_rules(rt)
        observer = GrillHRObserver(rt, NS(update=lambda now: {}))
        rt.touching = {"skewer_01"}
        observer.step(60.)
        self.assertEqual(rt.items["01"]["phase"], "held_removed")
        rt.touching = set()
        observer.step(64.)
        self.assertEqual(rt.items["01"]["phase"], "on_rack")
        self.assertEqual(rt.items["01"]["rack"], 1)
        self.assertEqual(len([l for l in rt.claims.leases.values() if "rack/1" in l.keys]), 1)
        self.assertEqual(observer.events[-1]["after"], "on_rack")
        offered = GrillTaskRules.bind_remove(rules, "0", dict(actor="0", task="RemoveFromRack"), set(), None)
        self.assertEqual([b["item"] for b in offered], ["01"])


class RobotDroppedRodPhase(unittest.TestCase):
    def test_dropped_robot_rod_on_table_is_displaced_then_held_again(self):
        rt = ToyRuntime()
        rt.items["R01"]["phase"] = "held_loaded"
        rt.started = set()
        grip = {}
        observer = GrillHRObserver(rt, NS(update=lambda now: dict(grip)))
        observer.step(56.)
        self.assertEqual(rt.items["R01"]["phase"], "displaced")
        grip["skewer_R01"] = "left"
        observer.step(60.)
        self.assertEqual(rt.items["R01"]["phase"], "held_loaded")

    def test_rod_touched_or_moving_keeps_its_phase(self):
        rt = ToyRuntime()
        rt.items["R01"]["phase"] = "held_loaded"
        rt.touching = {"skewer_R01"}
        observer = GrillHRObserver(rt, NS(update=lambda now: {}))
        observer.step(56.)
        self.assertEqual(rt.items["R01"]["phase"], "held_loaded")
        rt.touching = set()
        rt.history = NS(stable=lambda data, body: False)
        observer.step(56.1)
        self.assertEqual(rt.items["R01"]["phase"], "held_loaded")


if __name__ == "__main__":
    unittest.main()
