"""Heat-early receiving witness (runtime.yaml policy.base_projection = actor_interleaved_edf).

Load fresh skewers as early as the deadline admission allows and prepare bases while they toast. The legacy witness
("all bases before every retrieval") refused a third skewer that a concrete serial schedule fits easily, which left
the ingredient-mat Solo waiting idle at the heater (115-135 s). Numbers below use the authored admission_s values.
Pure Python: no MuJoCo, no model call.
"""
from types import SimpleNamespace as NS
import unittest

from cooke.tasks.smores.common import CapabilityHook
from cooke.tasks.smores.rules import INTERLEAVED_BASE_PROJECTION, GrillTaskRules

ADMISSION = dict(TakeLoadedSkewer=5.0, PlaceOnRack=8.0, RemoveFromRack=5.6205, RemoveExit=5.6205,
                 PlaceBottomCracker=8.0, PlaceChocolate=7.2, AssembleSkewer=7.0)
LEGACY = "actor_serial_unclaimed_slots_before_all_retrievals"
TAKE = dict(task="TakeLoadedSkewer", item="new")


class Claims:
    def __init__(self):
        self.owned = {}

    def owners(self, key):
        return set(self.owned.get(key, ()))


def fixture(doses, *, bottoms=(), chocolates=(), people=1, projection=INTERLEAVED_BASE_PROJECTION):
    """Rods on the rack with these doses (rate 1); three receiving slots with the given layers present."""
    rt = NS(fall_s=90.0, claims=Claims(), rack_cfg={}, rack_line=NS(positions=[NS(index=i) for i in (1, 2, 3, 4)]))
    rt.items = {key: dict(phase="on_rack", rack=i + 1, skewer="skewer_" + key, marshmallow="marsh_" + key,
                          side="human") for i, key in enumerate(doses)}
    rt.item_dose = lambda key: float(doses.get(key, 0.0))
    rt.item_rate = lambda key: 1.0 if key in doses else 0.0
    rt.item_fallen = lambda key: False
    rt.usable_material = lambda key: True
    rt.sandwiches = {slot: dict(skewer=None, bottom="b%d" % slot if slot in bottoms else None,
                                chocolate="c%d" % slot if slot in chocolates else None) for slot in (1, 2, 3)}
    rt.sandwich_facts = lambda slot: dict(checks=dict(bottom=rt.sandwiches[slot]["bottom"] is not None,
                                                      chocolate=rt.sandwiches[slot]["chocolate"] is not None))
    rules = GrillTaskRules.__new__(GrillTaskRules)
    rules.runtime, rules.items = rt, rt.items
    rules.actors = [dict(id=str(a), side=("human", "robot")[a], kind="human", human=NS(attached={}), current=None)
                    for a in range(people)]
    rules.admission_s, rules.durations = dict(ADMISSION), dict(ADMISSION)
    rules.policy_cfg = dict(retrieval_margin_s=10, retrieve_from_dose_s=30, base_projection=projection)
    rules.capabilities = CapabilityHook(dict(human=dict(allow=["*"])), tuple(ADMISSION))
    return rules, rt


class InterleavedWitness(unittest.TestCase):
    def test_third_skewer_admitted_while_two_toast_and_one_base_is_ready(self):
        rules, _ = fixture({"01": 33.0, "02": 20.0}, bottoms=(1,), chocolates=(1,))
        result = rules.receiving_projection(41.0, "0", 13.0, "take", TAKE)
        self.assertTrue(result.ok, result.rows)
        slacks = [row["slack_s"] for row in result.rows if "slack_s" in row]
        self.assertEqual(len(slacks), 3)
        self.assertGreaterEqual(min(slacks), 10.0)
        prepared = [row["receiving_slot"] for row in result.rows if "preparation_s" in row]
        self.assertEqual(prepared, [2, 3])
        legacy, _ = fixture({"01": 33.0, "02": 20.0}, bottoms=(1,), chocolates=(1,), projection=LEGACY)
        refused = legacy.receiving_projection(41.0, "0", 13.0, "take", TAKE)
        self.assertFalse(refused.ok)
        self.assertEqual(refused.reason, "receiving base misses retrieval deadline")

    def test_margin_still_bounds_how_many_rods_toast_at_once(self):
        rules, _ = fixture({"01": 16.5, "02": 3.5})
        result = rules.receiving_projection(24.5, "0", 13.0, "take", TAKE)
        self.assertFalse(result.ok)
        self.assertEqual(result.reason, "retrieval margin violated")
        last = [row for row in result.rows if row.get("item") == "new"][0]
        self.assertAlmostEqual(last["slack_s"], 5.5385, places=3)

    def test_retrieval_waits_for_the_configured_dose(self):
        rules, _ = fixture({"01": 0.0}, bottoms=(1,), chocolates=(1,))
        result = rules.receiving_projection(10.0, "0", 0.0)
        row = [r for r in result.rows if r.get("item") == "01"][0]
        self.assertAlmostEqual(row["projected_exit_s"], 10.0 + 30.0 + ADMISSION["RemoveExit"])

    def test_missing_base_slot_refuses(self):
        rules, rt = fixture({"01": 10.0, "02": 5.0})
        rt.claims.owned.update({"assembly/1": {"actor:9"}, "assembly/2": {"actor:9"}})
        result = rules.receiving_projection(20.0, "0", 13.0, "take", TAKE)
        self.assertFalse(result.ok)
        self.assertEqual(result.reason, "no unclaimed receiving-base preparation witness")

    def test_peer_running_last_layer_counts_as_a_base_when_it_ends(self):
        rules, rt = fixture({"01": 20.0, "02": 8.0}, bottoms=(1, 3), chocolates=(3,), people=2)
        rt.claims.owned["assembly/1"] = {"actor:0"}
        rules.actors[0]["current"] = dict(task="PlaceChocolate", item="s01", start=25.0, binding=dict(plate=1))
        result = rules.receiving_projection(27.0, "1", 13.0, "take", TAKE)
        self.assertTrue(result.ok, result.rows)
        peer = [row for row in result.rows if row.get("completed_by") == "0"]
        self.assertEqual([(row["receiving_slot"], row["base_ready_s"]) for row in peer], [(1, 25.0 + 7.2)])
        legacy, rt2 = fixture({"01": 20.0, "02": 8.0}, bottoms=(1, 3), chocolates=(3,), people=2, projection=LEGACY)
        rt2.claims.owned["assembly/1"] = {"actor:0"}
        legacy.actors[0]["current"] = dict(task="PlaceChocolate", item="s01", start=25.0, binding=dict(plate=1))
        self.assertEqual(legacy.receiving_projection(27.0, "1", 13.0, "take", TAKE).reason,
                         "no unclaimed receiving-base preparation witness")


if __name__ == "__main__":
    unittest.main()
