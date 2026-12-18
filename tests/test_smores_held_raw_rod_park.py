"""A held raw rod always has a put-down once the person is stuck (from the S'mores branch, an H+R run).

After a failed RecoverReleasedSkewer the Human held the Robot's raw loaded rod: ParkHeldSkewer took only
roast-valid rods, DiscardSkewer only failed/underdone ones and PlaceOnRack was refused by the receiving-base
timing witness, so no task could free the hand. Rules under test (smores.repair):
- parkable_rod: roast-valid, or never heated and not terminal (failed/detached/discarded keep DiscardSkewer);
- ParkHeldSkewer is offered for such a held raw rod (own or partner's) once the own-stall exit asked for a put-down
  (smores.repair.own_stall_putdown; our port: a normal take-to-rack is not shown a park);
- a parked raw rod is offered for recovery only when one more roast would be admitted.

Namespace stubs are artificial fixtures, not recipe evidence.
"""
from types import SimpleNamespace as NS
import unittest
from unittest import mock

import numpy as np

from test_smores_held_rod_wait import ROD, world
from cooke.tasks.smores import repair


def raw_world(*, heat_started=False, terminal=False, roast_ok=False, **kwargs):
    rules, rt = world({}, chocolate=(True, True), **kwargs)
    rt.roast_ok = lambda key: roast_ok
    rt.heat_started = lambda key: heat_started
    rt.terminal_material = lambda key: terminal
    rules.binding_diagnostics = {}
    rules.resources = lambda task, info: sorted({info["item"]})
    rt.pos = lambda name: np.array([0.5, 0.36, -0.01])
    return rules, rt


def park(rules, stalled=True):
    base = dict(actor="0", side="human", task="ParkHeldSkewer")
    held = {ROD["skewer"], ROD["marshmallow"]}
    if stalled:
        repair.mark_own_stall_putdown(rules.runtime, "0", held)
    with mock.patch.object(repair, "partner_conflict", return_value=None):
        return repair.RepairRules.bind_repair(rules, "0", base, held, "01")


class ParkableRod(unittest.TestCase):
    def test_raw_intact_and_roasted_rods_are_parkable_failed_ones_are_not(self):
        for name, kwargs, expected in (
                ("raw intact", dict(), True),
                ("roast valid", dict(roast_ok=True, heat_started=True), True),
                ("underdone or failed after heat", dict(heat_started=True), False),
                ("raw but detached/discarded", dict(terminal=True), False)):
            with self.subTest(name):
                _, rt = raw_world(**kwargs)
                self.assertIs(repair.parkable_rod(rt, "01"), expected)


class HeldRawRodPark(unittest.TestCase):
    def test_held_raw_rod_is_offered_parking(self):
        rules, rt = raw_world(phase="held_loaded")
        rows = park(rules)
        self.assertEqual([r["item"] for r in rows], ["01"])
        self.assertTrue(rows[0]["raw_rod"])
        self.assertIn("raw rod", rows[0]["intended_effect"])

    def test_not_offered_before_the_own_stall_exit_asks_for_it(self):
        """Every normal episode holds a raw rod between TakeLoadedSkewer and PlaceOnRack: no park is shown then."""
        rules, rt = raw_world(phase="held_loaded")
        self.assertEqual(park(rules, stalled=False), [])
        self.assertEqual([r["item"] for r in park(rules)], ["01"])
        with mock.patch.object(repair, "partner_conflict", return_value=None):
            rows = repair.RepairRules.bind_repair(rules, "0", dict(actor="0", side="human", task="ParkHeldSkewer"),
                                                  {ROD["skewer"]}, "01")
        self.assertEqual(rows, [])
        self.assertEqual(park(rules, stalled=False), [])

    def test_failed_or_heated_unroasted_rods_are_left_to_discard_until_he_is_stuck(self):
        for kwargs in (dict(heat_started=True), dict(terminal=True)):
            with self.subTest(**kwargs):
                rules, rt = raw_world(phase="held_removed", **kwargs)
                self.assertEqual(park(rules, stalled=False), [])
                rows = park(rules)
                self.assertEqual([r["item"] for r in rows], ["01"])
                self.assertTrue(rows[0]["stall_putdown"])
                self.assertNotIn("raw_rod", rows[0])

    def test_two_failed_discards_of_the_held_rod_open_the_put_downs(self):
        rt = _Runtime()
        rt.items = {"R01": dict(skewer="robot_skewer_01", marshmallow="robot_marshmallow_01", phase="held_removed")}
        held = {"robot_skewer_01": ("r",)}
        rt.actors = [dict(id="1", human=NS(attached=held))]
        rt.abort("DiscardSkewer", "R01", 78.1, dict(actor="1"), "Human putdown motion blocked: no_certified_route")
        self.assertFalse(repair.own_stall_putdown(rt, "1", held))
        rt.abort("DiscardSkewer", "R01", 78.2, dict(actor="1"), "Human putdown motion blocked: no_certified_route")
        self.assertTrue(repair.own_stall_putdown(rt, "1", held))
        self.assertFalse(repair.own_stall_putdown(rt, "1", {}))

    def test_roasted_rod_keeps_its_existing_offer(self):
        rules, rt = raw_world(phase="held_removed", roast_ok=True, heat_started=True)
        rows = park(rules)
        self.assertEqual([r["item"] for r in rows], ["01"])
        self.assertNotIn("raw_rod", rows[0])


class ParkedRawRodRecovery(unittest.TestCase):
    def recover(self, admitted):
        rules, rt = raw_world(phase="parked", parked={"01": dict(binding={}, history="h")})
        rt.attached = lambda: set()
        rt.facts = lambda key, attached: dict(on_rack_geometry=False, out_of_holder=True, skewer_held=False,
                                              mounted=True, heated=False)
        rt.sessions = NS(state={"01": "h"}, allow_underdone_reheat=True)
        rt.surface = -0.015
        rt.materials = {}
        rt.placed = lambda *a: dict(satisfied=False)
        rules.admission = lambda aid, task: 8.0
        rules.receiving_projection = lambda now, aid, commit, new_item=None, preparing=None: NS(ok=admitted)
        base = dict(actor="0", side="human", task="RecoverReleasedSkewer")
        with mock.patch.object(repair, "finished_or_settling_rods", return_value=(set(), set())), \
                mock.patch.object(repair, "partner_conflict", return_value=None), \
                mock.patch.object(repair, "materials_resting_on", return_value=[]), \
                mock.patch.object(repair, "restore_base", return_value=None), \
                mock.patch.object(repair, "parked_support_status", return_value=(True, {})):
            rows = repair.RepairRules.bind_repair(rules, "0", base, set(), None)
        return rows, rules.binding_diagnostics[("0", "RecoverReleasedSkewer")]["excluded"]

    def test_offered_only_when_one_more_roast_would_be_admitted(self):
        rows, excluded = self.recover(admitted=False)
        self.assertEqual(rows, [])
        self.assertEqual((excluded[-1]["item"], excluded[-1]["base_ready"]), ("01", False))
        rows, _ = self.recover(admitted=True)
        self.assertEqual([r["item"] for r in rows], ["01"])

    def test_toast_admission_failure_is_conservative(self):
        rules, rt = raw_world()
        rules.admission = mock.Mock(side_effect=KeyError("RecoverReleasedSkewer"))
        rules.receiving_projection = lambda *a, **k: NS(ok=True)
        self.assertFalse(repair.raw_rod_toast_admitted(rules, "0"))
        del rules.receiving_projection
        self.assertFalse(repair.raw_rod_toast_admitted(rules, "0"))



class HeldRodResting(unittest.TestCase):
    """held_rod_resting on a toy MuJoCo scene: a rod + mounted food lying on a counter, and the holding hand
    (the S'mores branch's tests; our gate: the lift was refused with the grasp kept, or the own stall)."""

    def scene(self, z):
        import mujoco
        model = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
          <geom name="counter" type="box" size=".3 .3 .01" pos="0 0 -.01"/>
          <body name="rod" pos="0 0 {z + .0012}"><freejoint/>
            <geom name="shaft" type="capsule" size=".0015 .1" euler="0 90 0" mass=".01"/></body>
          <body name="marsh" pos="0 0 {z + .0095}"><freejoint/><geom type="cylinder" size=".015 .01" mass=".01"/></body>
          <body name="hand" pos=".1 0 {z + .001}"><geom name="palm" type="sphere" size=".004"/></body>
        </worldbody></mujoco>''')
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        rt = NS(model=model, data=data, items={"01": dict(skewer="rod", marshmallow="marsh")},
                body=lambda name: model.body(name).id, pos=lambda name: data.xpos[model.body(name).id].copy())
        human = NS(hand_geoms={"r": [model.geom("palm").id]})
        return rt, human

    def park_offer(self, z, *, refused=True, stalled=False):
        rt, human = self.scene(z)
        rt.roast_ok = lambda key: False
        rt.heat_started = lambda key: False
        rt.terminal_material = lambda key: False
        if refused:
            rt.lift_refused_held = {"0": "01"}
        if stalled:
            repair.mark_own_stall_putdown(rt, "0", {"rod", "marsh"})
        rules = NS(runtime=rt, binding_diagnostics={}, resources=lambda task, info: [info["item"]],
                   actor=lambda aid: dict(id="0", side="human", kind="human", human=human))
        base = dict(actor="0", side="human", task="ParkHeldSkewer")
        with mock.patch.object(repair, "partner_conflict", return_value=None):
            return repair.RepairRules.bind_repair(rules, "0", base, {"rod", "marsh"}, "01")

    def test_a_held_rod_still_lying_where_grasped_is_let_go_in_place(self):
        rows = self.park_offer(0.)
        self.assertEqual([r["item"] for r in rows], ["01"])
        self.assertTrue(rows[0]["release_in_place"])
        rows = self.park_offer(.08, stalled=True)
        self.assertEqual([r["item"] for r in rows], ["01"])
        self.assertNotIn("release_in_place", rows[0])
        self.assertTrue(rows[0]["raw_rod"])

    def test_only_after_a_refused_lift_or_an_own_stall(self):
        self.assertEqual(self.park_offer(0., refused=False), [])
        rows = self.park_offer(0., refused=False, stalled=True)
        self.assertTrue(rows[0]["release_in_place"])

    def test_resting_on_the_counter_until_lifted_hand_contacts_ignored(self):
        rt, human = self.scene(0.)
        self.assertTrue(repair.held_rod_resting(rt, "01", human))
        rt, human = self.scene(.08)
        self.assertFalse(repair.held_rod_resting(rt, "01", human))


class _Engine:
    def abort(self, *args):
        pass


class _Runtime(repair.RepairRuntime, _Engine):
    pass


class RefusedLiftRecord(unittest.TestCase):
    def runtime(self, held=True):
        rt = _Runtime()
        rt.items = {"R01": dict(skewer="robot_skewer_01", marshmallow="robot_marshmallow_01", phase="held_loaded")}
        rt.actors = [dict(id="0", human=NS(attached={"robot_skewer_01": ("r",)} if held else {}))]
        rt.roast_ok = lambda key: False
        return rt

    def test_a_refused_recovery_lift_with_the_grasp_kept_is_recorded_until_the_hand_changes(self):
        rt = self.runtime()
        rt.abort("RecoverReleasedSkewer", "R01", 10., dict(actor="0"), "lift refused")
        self.assertEqual(rt.lift_refused_held, {"0": "R01"})
        self.assertTrue(repair.lift_refused_in_hand(rt, "0", "R01"))
        self.assertFalse(repair.lift_refused_in_hand(rt, "0", "01"))
        self.assertFalse(repair.lift_refused_in_hand(rt, "0", "R01"))
        rt = self.runtime(held=False)
        rt.abort("RecoverReleasedSkewer", "R01", 10., dict(actor="0"), "lift refused")
        self.assertFalse(getattr(rt, "lift_refused_held", None))

class StallPutdownRecord(unittest.TestCase):
    def test_an_unusable_rod_put_down_by_a_stuck_person_is_waste_a_usable_one_is_parked(self):
        for usable, phase in ((False, "discarded"), (True, "parked")):
            with self.subTest(usable=usable):
                rt = _Runtime()
                rt.items = {"R01": dict(skewer="robot_skewer_01", marshmallow="robot_marshmallow_01",
                                        phase="held_removed", plate=None)}
                rt.events, drops = [], []
                rt._drop = lambda *a: drops.append(a)
                rt._reserve = lambda *a, **k: None
                rt.usable_material = lambda key: usable
                rt.item_outcome = lambda key: "failed_roast"
                rt.terminal_material = lambda key: True
                binding = dict(actor="1", stall_putdown=True, park_heat_history={}, intended_effect="put down")
                repair.RepairRuntime.complete(rt, "ParkHeldSkewer", "R01", 90., dict(satisfied=True), binding)
                self.assertEqual(rt.items["R01"]["phase"], phase)
                self.assertEqual("R01" in getattr(rt, "parked_payloads", {}), usable)


class OwnStallMark(unittest.TestCase):
    def test_the_own_stall_exit_marks_the_held_items_before_it_looks_for_a_put_down(self):
        """run.Episode.park_held: an own-stall source marks the gate; any other source (a model start) does not."""
        from pathlib import Path
        source = (Path(__file__).resolve().parents[1] / "scripts/run/smores/run.py").read_text()
        body = source[source.index("    def park_held("):source.index("    def own_stall_exit(")]
        self.assertLess(body.index("mark_own_stall_putdown("), body.index("available = self.human_candidates()"))
        self.assertIn('str(source).startswith("own_stall")', body)


if __name__ == "__main__":
    unittest.main()
