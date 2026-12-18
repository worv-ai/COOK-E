"""Recover/park alternation of a roasted rod (an H+R run, 71-97 s).

A parked roasted rod was recovered while a ready base was free; the Robot hand reached that base during the
lift, AssembleSkewer was withheld ("partner is working at this base: Robot hand") and ParkHeldSkewer put the
rod straight back, then again. Rules under test (smores.repair):
- a parked rod is offered for recovery only where AssembleSkewer would accept it now (rod_receiving_bases);
- a held roasted rod whose only otherwise-ready base is blocked just by the partner working there is kept in
  hand for a bounded time (held_rod_wait_reason) instead of being parked again.

Namespace stubs are artificial fixtures, not recipe evidence.
"""
from types import SimpleNamespace as NS
import unittest
from unittest import mock

import numpy as np

from cooke.tasks.smores import repair

ROD = dict(skewer="human_skewer_01", marshmallow="human_marshmallow_01")


def world(blockers=None, *, chocolate=(True, True), claims=None, rack_dose=None, phase="held_removed",
          parked=None, kind="human", chocolate_enabled=True):
    """Two started bases s01, s02 with bottom + chocolate; ``blockers`` {slot: [...]} from layer_partner_blockers."""
    blockers = blockers if blockers is not None else {1: ["Robot hand"], 2: ["Robot hand"]}
    items = {"01": dict(ROD, phase=phase, rack=None)}
    if rack_dose is not None:
        items["02"] = dict(skewer="human_skewer_02", marshmallow="human_marshmallow_02", phase="on_rack", rack=1)
    sandwiches = {s: dict(bottom=f"b{s}", chocolate=f"c{s}" if chocolate[s - 1] else None, skewer=None, top=None)
                  for s in (1, 2)}
    rt = NS(data=NS(time=50.0), sandwiches=sandwiches, items=items, success_s=60.0, package={"runtime": {}},
            parked_payloads=dict(parked or {}),
            sandwich_facts=lambda s: dict(checks=dict(bottom=True, chocolate=sandwiches[s]["chocolate"] is not None)),
            claims=NS(owners=lambda key: set((claims or {}).get(key, ()))),
            layer_partner_blockers=lambda slot, side: list(blockers.get(slot, [])),
            item_dose=lambda key: float(rack_dose), roast_ok=lambda key: True)
    rules = NS(runtime=rt, actor=lambda aid: dict(id="0", side="human", kind=kind),
               base_roles=lambda: ("bottom", "chocolate") if chocolate_enabled else ("bottom",),
               rack_reach=lambda aid: {0, 1, 2, 3})
    return rules, rt


class ReceivingBases(unittest.TestCase):
    def test_assembly_slot_rules(self):
        rules, rt = world({1: [], 2: ["Robot hand"]})
        self.assertEqual(repair.rod_receiving_bases(rules, "0"), {1: [], 2: ["Robot hand"]})
        rules, rt = world({1: []}, chocolate=(False, True), claims={"assembly/2": {"actor:1"}})
        self.assertEqual(repair.rod_receiving_bases(rules, "0"), {2: ["assembly claimed by another actor"]})
        rules, rt = world({1: []}, chocolate=(False, False), chocolate_enabled=False)
        self.assertEqual(sorted(repair.rod_receiving_bases(rules, "0")), [1, 2])
        rt.sandwiches[2]["skewer"] = "02"
        self.assertEqual(sorted(repair.rod_receiving_bases(rules, "0")), [1])


class HeldRodWait(unittest.TestCase):
    def test_partner_hand_at_the_ready_base_holds_the_rod_for_a_bounded_time(self):
        rules, rt = world({1: ["Robot hand"]}, chocolate=(True, False))
        reason = repair.held_rod_wait_reason(rules, "0", "01")
        self.assertRegex(reason, r"base s01 is ready but the partner is working at it \(Robot hand\)")
        rt.data.time = 61.9
        self.assertIsNotNone(repair.held_rod_wait_reason(rules, "0", "01"))
        rt.data.time = 62.0
        self.assertIsNone(repair.held_rod_wait_reason(rules, "0", "01"))

    def test_partner_coming_and_going_does_not_extend_the_hold_until_the_rod_is_released(self):
        state = {1: ["Robot hand"]}
        rules, rt = world(state, chocolate=(True, False))
        self.assertIsNotNone(repair.held_rod_wait_reason(rules, "0", "01"))
        rt.data.time, state[1] = 55.0, []
        self.assertIsNone(repair.held_rod_wait_reason(rules, "0", "01"))
        rt.data.time, state[1] = 58.0, ["Robot hand"]
        self.assertRegex(repair.held_rod_wait_reason(rules, "0", "01"), r"held 8\.0 of")
        rt.data.time = 62.5
        self.assertIsNone(repair.held_rod_wait_reason(rules, "0", "01"))
        self.assertIsNone(repair.held_rod_wait_reason(rules, "0", None))
        self.assertRegex(repair.held_rod_wait_reason(rules, "0", "01"), r"held 0\.0 of")

    def test_no_hold_when_waiting_does_not_help_or_the_hand_is_needed(self):
        cases = dict(
            free_base=world({1: [], 2: ["Robot hand"]}),
            lasting_partner_food=world({1: ["partner robot_chocolate_01"], 2: ["Robot hand", "partner robot_cracker"]}),
            no_ready_base=world({}, chocolate=(False, False)),
            urgent_retrieval=world(rack_dose=50.0),
            still_on_parked_support=world(parked={"01": {}}),
            before_heat_exit=world(phase="held_loaded"),
            robot_actor=world(kind="robot"),
        )
        for name, (rules, rt) in cases.items():
            with self.subTest(name):
                self.assertIsNone(repair.held_rod_wait_reason(rules, "0", "01"))
        rules, rt = world(rack_dose=40.0)
        self.assertIsNotNone(repair.held_rod_wait_reason(rules, "0", "01"))
        rules, rt = world({1: ["partner-held robot_chocolate_02"]}, chocolate=(True, False))
        self.assertIsNotNone(repair.held_rod_wait_reason(rules, "0", "01"))
        rules, rt = world()
        rt.package["runtime"]["human_held_rod_wait"] = dict(enabled=False)
        self.assertIsNone(repair.held_rod_wait_reason(rules, "0", "01"))


class Binders(unittest.TestCase):
    def rules(self, blockers, **kwargs):
        rules, rt = world(blockers, **kwargs)
        rules.binding_diagnostics = {}
        rules.resources = lambda task, info: sorted({info["item"]})
        rt.pos = lambda name: np.array([0.4, -0.5, 0.0])
        return rules, rt

    def park(self, rules):
        base = dict(actor="0", side="human", task="ParkHeldSkewer")
        with mock.patch.object(repair, "partner_conflict", return_value=None):
            return repair.RepairRules.bind_repair(rules, "0", base, {ROD["skewer"], ROD["marshmallow"]}, "01")

    def test_park_is_withheld_while_holding_then_offered(self):
        rules, rt = self.rules({1: ["Robot hand"]}, chocolate=(True, False))
        self.assertEqual(self.park(rules), [])
        excluded = rules.binding_diagnostics[("0", "ParkHeldSkewer")]["excluded"]
        self.assertRegex(excluded[-1]["reason"], "keep the roasted rod in hand")
        rt.data.time += 12.0
        self.assertEqual([b["item"] for b in self.park(rules)], ["01"])
        rules, rt = self.rules({1: []}, chocolate=(True, False))
        self.assertEqual([b["item"] for b in self.park(rules)], ["01"])

    def test_parked_rod_recovery_waits_while_the_partner_works_at_every_ready_base(self):
        rules, rt = self.rules({1: ["Robot hand"]}, chocolate=(True, False), phase="parked",
                               parked={"01": dict(binding={}, history="h")})
        rt.attached = lambda: set()
        rt.facts = lambda key, attached: dict(on_rack_geometry=False, out_of_holder=True, skewer_held=False)
        base = dict(actor="0", side="human", task="RecoverReleasedSkewer")
        with mock.patch.object(repair, "finished_or_settling_rods", return_value=(set(), set())), \
                mock.patch.object(repair, "partner_conflict", return_value=None), \
                mock.patch.object(repair, "parked_support_status", return_value=(True, {})):
            self.assertEqual(repair.RepairRules.bind_repair(rules, "0", base, set(), None), [])
        row = rules.binding_diagnostics[("0", "RecoverReleasedSkewer")]["excluded"][-1]
        self.assertEqual((row["item"], row["base_ready"]), ("01", False))


if __name__ == "__main__":
    unittest.main()
