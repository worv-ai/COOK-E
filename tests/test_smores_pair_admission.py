"""Regression boundaries for the recorded A01/BChocolate02 admission conflict."""
from types import SimpleNamespace as NS
import unittest

from scripts.run.smores.pair_admission import retrieved_peer_conflict


class RetrievedPeerAdmission(unittest.TestCase):
    def setUp(self):
        self.actor = dict(id="1", kind="human", human=NS(attached={}, failed=None), current=None)
        self.peer = dict(id="0", kind="human", human=NS(attached={"rod": ("r",)}, failed=None),
                         current=dict(task="RemoveFromRack"), paused=False)
        self.good_roast, self.native_ok = True, True
        self.held, self.ready = "01", [3, 4]
        resources = {2: {"assembly/2", "assembly-edge/2-3", "assembly-edge/2-4"},
                     3: {"assembly/3", "assembly-edge/2-3"},
                     4: {"assembly/4", "assembly-edge/2-4"}, 1: {"assembly/1"}}
        self.rt = NS(items={"01": dict(phase="removing")}, claims=NS(leases={}),
                     roast_ok=lambda key: self.good_roast,
                     satisfied=lambda *args: (self.native_ok, dict(skewer_held=True, off_rack=True, heated=False, fallen=False)))
        self.rules = NS(policy_cfg=dict(pair_retrieved_peer_first=dict(enabled=True,
                        tasks=["PlaceBottomCracker", "PlaceChocolate", "PlaceTopCracker"])),
                        slot_resources=lambda p: resources[p], ready_bases=lambda: self.ready,
                        holding=lambda aid: self.held)
        self.c = NS(runtime=self.rt, rules=self.rules, actors=[self.peer, self.actor])
        self.plans = {"0": {"AssembleSkewer": dict(item="01", plate=3)}}

    def decision(self, task="PlaceChocolate", plate=2):
        return retrieved_peer_conflict(self.c, self.actor, task, dict(plate=plate), self.plans)

    def test_actual_conflict_before_remove_returns(self):
        witness = self.decision()
        self.assertEqual(witness["ready_bases"], [3, 4])
        self.assertEqual(witness["conflicts"], {"3": ["assembly-edge/2-3"], "4": ["assembly-edge/2-4"]})
        self.assertEqual(self.rt.claims.leases, {})

    def test_thermal_and_native_exit_are_both_required(self):
        self.good_roast = False
        self.assertIsNone(self.decision())
        self.good_roast, self.native_ok = True, False
        self.assertIsNone(self.decision())

    def test_no_prediction_before_grasp(self):
        self.held = None
        self.assertIsNone(self.decision())

    def test_running_other_work_is_not_preempted(self):
        self.peer["current"] = dict(task="PlaceTopCracker")
        self.assertIsNone(self.decision())

    def test_paused_or_failed_peer_cannot_hold_admission(self):
        self.peer["paused"] = True
        self.assertIsNone(self.decision())
        self.peer["paused"], self.peer["human"].failed = False, "failed"
        self.assertIsNone(self.decision())

    def test_one_independent_ready_base_keeps_work_admitted(self):
        self.ready.append(1)
        self.assertIsNone(self.decision())

    def test_no_available_receiving_base_does_not_invent_one(self):
        self.rt.claims.leases["live"] = NS(owner="peer-work", keys={"assembly/3", "assembly/4"})
        self.assertIsNone(self.decision())

    def test_human_robot_and_held_chain_keep_existing_policy(self):
        self.actor["kind"] = "robot"
        self.assertIsNone(self.decision())
        self.actor["kind"] = "human"
        self.actor["human"].attached = {"chocolate": ("l",)}
        self.assertIsNone(self.decision())
        self.actor["human"].attached = {}
        self.assertIsNone(self.decision("RemoveFromRack"))
        self.assertIsNone(self.decision("AssembleSkewer"))

    def test_returned_retrieval_yields_only_until_next_chain(self):
        self.rt.items["01"]["phase"] = "held_removed"
        self.peer["current"] = None
        self.assertIsNotNone(self.decision())
        self.peer["current"] = dict(task="AssembleSkewer")
        self.assertIsNone(self.decision())

    def test_free_peer_unable_to_assemble_cannot_deadlock_work(self):
        self.rt.items["01"]["phase"] = "held_removed"
        self.peer["current"] = None
        self.plans = {}
        self.assertIsNone(self.decision())


if __name__ == "__main__":
    unittest.main()
