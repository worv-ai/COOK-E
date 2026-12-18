"""Admission searches real alternate bindings without changing authored ordering."""
from types import SimpleNamespace as NS
import unittest

from cooke.state_engine.core.engine import StateSnapshot
from cooke.tasks.smores.rules import BindingUnavailable, GrillTaskRules


class NativeBindingSearch(unittest.TestCase):
    def setUp(self):
        document = dict(PlaceChocolate=dict(
            pre=["hand_free(a)", "bottom_supported(c,p)", "exposed_material(h)"],
            success=["chocolate_on_bottom(h,c)"]))
        runtime = NS(model=None, data=NS(time=1.), items={}, task_id="binding-test",
                     package=dict(atomics=dict(atomics=document), runtime=dict(
                         durations=dict(PlaceChocolate=1.), admission_s={}, policy={})),
                     sandwiches={1: dict(bottom="bad"), 2: dict(bottom="good")},
                     assembly_slots={1: dict(mount_xyz_m=[0., 0., 0.]),
                                     2: dict(mount_xyz_m=[1., 0., 0.])})
        actors = [dict(id="0", side="human", kind="human", human=NS(attached={}))]
        self.rules = GrillTaskRules(runtime, actors)
        self.facts = {("hand_free", "0"), ("bottom_supported", "good", "2"),
                      ("exposed_material", "choc")}
        self.rules.snapshot = lambda: StateSnapshot(dict(t=1., tick=500), "live", frozenset(self.facts),
                                                    frozenset(), "live:500")
        self.rules.binders["PlaceChocolate"] = lambda aid, base, attached, held: [
            dict(base, item=f"s{slot:02d}", plate=slot, material="choc") for slot in (1, 2)]

    def test_invalid_first_native_binding_does_not_mask_valid_second(self):
        info = self.rules.binding("0", "PlaceChocolate")
        self.assertEqual(info["plate"], 2)
        rows = self.rules.binding_trace["0"]["PlaceChocolate"]["candidates"]
        self.assertEqual([row["admitted"] for row in rows], [False, True])
        self.assertTrue(rows[0]["reason"])

    def test_live_occupied_first_slot_allows_distinct_valid_slot(self):
        self.facts.add(("bottom_supported", "bad", "1"))
        info = self.rules.binding("0", "PlaceChocolate", occupied={"assembly/1"})
        self.assertEqual(info["plate"], 2)
        self.assertEqual(self.rules.binding_trace["0"]["PlaceChocolate"]["candidates"][0]["conflicts"],
                         ["assembly/1"])

    def test_explicit_invalid_target_never_switches_to_valid_alternative(self):
        with self.assertRaises(BindingUnavailable):
            self.rules.binding("0", "PlaceChocolate", item="s01")
        self.assertEqual(self.rules.binding("0", "PlaceChocolate", item="s02")["plate"], 2)

    def test_no_valid_target_does_not_weaken_native_support(self):
        self.facts.remove(("bottom_supported", "good", "2"))
        with self.assertRaises(BindingUnavailable):
            self.rules.binding("0", "PlaceChocolate")

    def test_occupied_material_remains_protected_for_every_slot(self):
        with self.assertRaises(BindingUnavailable):
            self.rules.binding("0", "PlaceChocolate", occupied={"material/choc"})
        self.assertTrue(all(not row["admitted"] for row in
                            self.rules.binding_trace["0"]["PlaceChocolate"]["candidates"]))


if __name__ == "__main__":
    unittest.main()
