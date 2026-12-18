"""Public B evidence boundaries: estimates, route proofs and native effects."""
from types import SimpleNamespace as NS
from copy import deepcopy
import unittest
from unittest.mock import patch

from cooke.tasks.smores.adapter import SmoresAdapter
from cooke.tasks.smores.recovery_motion import prospective_chain_estimates, held_chain_options


class EvidenceBoundaries(unittest.TestCase):
    def adapter(self, *, ready=True):
        human = NS(attached={})
        rt = NS(items={"r": dict(skewer="rod", marshmallow="food")},
                sandwiches={1: dict(bottom="b", chocolate="c", top=None, skewer=None)}, actors=[],
                claims=NS(owners=lambda key: set()),
                attached=lambda: set(), heat_started=lambda key: True,
                facts=lambda *a: dict(mounted=True, fallen=False),
                body=lambda name: 1, data=NS(contact=[], ncon=0),
                sandwich_facts=lambda slot: dict(checks=dict(bottom=ready, chocolate=ready)))
        adapter = SmoresAdapter(rt, NS(admission=lambda aid, task: 11.), dict(id="7", side="human", human=human))
        adapter.skills = NS(resolved=dict(skewer_boards=[], sides=dict(human=dict(holder=dict(slots=[])))))
        return adapter

    def test_future_base_estimate_never_becomes_a_route_certificate(self):
        adapter = self.adapter()
        with patch("cooke.tasks.smores.discard_motion.Scene",
                   side_effect=AssertionError("no model/IK construction for base estimate")):
            rows = prospective_chain_estimates(adapter, "7", "scene")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["scope"], "prospective_estimate")
        self.assertEqual(rows[0]["feasibility"], "unknown")
        self.assertFalse(rows[0]["selected"])
        self.assertIsNone(rows[0]["plan_token"])
        self.assertEqual(rows[0]["estimated_remaining_s"], 11.)
        self.assertTrue(rows[0]["native_base_ready"])
        self.assertEqual(held_chain_options(adapter, "7", "scene"), [])

    def test_no_base_no_measured_support_has_no_invented_zero_tail(self):
        self.assertEqual(prospective_chain_estimates(self.adapter(ready=False), "7", "scene"), [])

    def test_wrong_actor_cannot_borrow_held_or_prospective_evidence(self):
        adapter = self.adapter()
        adapter.actor["human"].attached = {"rod": ("l", None, None)}
        self.assertEqual(prospective_chain_estimates(adapter, "other", "scene"), [])
        self.assertEqual(held_chain_options(adapter, "other", "scene"), [])

    def test_fresh_bridge_keeps_original_provenance_and_needs_current_native_witness(self):
        adapter = self.adapter()
        event = dict(kind="human_recovery_motion", event_id="actual-effect", actor="7", item="r",
                     attempt_id="attempt", phase="effect_verified", actual_correction="clear_route",
                     verification=dict(motion_ok=True, task_satisfied=True, history_preserved=True, support_valid=True))
        adapter.runtime.events = [event]
        effect = dict(task_satisfied=True, history_preserved=True, support_valid=True)
        service = NS(state="done", handle=NS(intent=NS(item="r", attempt_id="attempt")),
                     adapter=NS(native_effect=lambda: dict(effect)))
        adapter.actor["human"].recovery_motion_service = service
        result = adapter.reverify_effect(dict(event), "fresh", "generation")
        self.assertEqual(result["source_event_id"], "actual-effect")
        self.assertEqual(result["current_scene_token"], "fresh")
        self.assertEqual(event["event_id"], "actual-effect")
        effect["support_valid"] = False
        self.assertIsNone(adapter.reverify_effect(dict(event), "fresh", "generation"))
        effect["support_valid"] = True
        self.assertIsNone(adapter.reverify_effect(dict(event, attempt_id="other"), "fresh", "generation"))
        self.assertIsNone(adapter.reverify_effect(dict(event, phase="started"), "fresh", "generation"))


class ScratchPairBoundaries(unittest.TestCase):
    def setUp(self):
        import mujoco
        from cooke.human.contact_rules import ContactPolicy
        self.model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <body name="base"><geom name="torso" size=".1"/></body>
          <body name="food" pos=".2 0 0"><geom name="food" size=".01"/></body>
          <body name="yam_peer" pos=".4 0 0"><geom name="peer" size=".01"/></body>
        </worldbody></mujoco>''')
        self.policy = ContactPolicy(self.model, backend="python")

    def tearDown(self):
        self.policy.close()

    def test_scratch_view_cannot_mutate_live_policy_or_extend_observed_capability(self):
        import mujoco
        from cooke.human.human_recovery_pair_lease import ScratchRecoveryPairView
        pair = self.model.geom("torso").id, self.model.geom("food").id
        before, callback = deepcopy(self.policy.exclusions), mujoco.get_mjcb_contactfilter()
        view = ScratchRecoveryPairView(self.policy, [pair], [pair])
        self.assertTrue(view.excludes(*pair))
        self.assertEqual(self.policy.exclusions, before)
        self.assertIs(mujoco.get_mjcb_contactfilter(), callback)
        with self.assertRaises(ValueError):
            ScratchRecoveryPairView(self.policy, [pair], [])
        with self.assertRaises(ValueError):
            ScratchRecoveryPairView(self.policy, [(pair[0], pair[0])], [(pair[0], pair[0])])

    def test_robot_pair_cannot_be_leased_by_scratch_view(self):
        from cooke.human.human_recovery_pair_lease import ScratchRecoveryPairView
        pair = self.model.geom("food").id, self.model.geom("peer").id
        with self.assertRaisesRegex(ValueError, "peer geometry"):
            ScratchRecoveryPairView(self.policy, [pair], [pair])

    def test_bound_guard_exception_restores_exact_owner_before_propagating(self):
        from cooke.human.human_recovery_pair_lease import HumanRecoveryPairLease
        pair = self.model.geom("torso").id, self.model.geom("food").id
        def fail():
            raise RuntimeError("declared guard failure")
        lease = HumanRecoveryPairLease(self.policy, "fixture", [pair], actor="7", phase="bounded", guard=fail)
        lease.begin(0., "fixture")
        with self.assertRaisesRegex(RuntimeError, "declared guard"):
            lease.tick(.01)
        self.assertFalse(lease.active)
        self.assertNotIn(lease.owner, self.policy.exclusions)


class CompoundBudgetBoundaries(unittest.TestCase):
    def recovery(self):
        from cooke.tasks.smores.rod_obstruction import RodRecovery
        human = NS(attached={"rod": ("l",)}, body=NS(held={"l": "rod"}),
                   queue=["pending release"], frames=["pending frame"], events=["pending release event"],
                   _emit=lambda *a, **k: None)
        rt = NS(data=NS(time=0., contact=[], ncon=0), actors=[], body=lambda n: 1,
                claims=NS(owners=lambda n: set()), sessions=NS(state={"r": {"dose": 31.}, "peer": {"dose": 0.}}))
        binding = dict(preview_profiles=[dict(wall_s=30.)])
        motion = NS(task="DiscardSkewer", item="r", binding=binding)
        adapter = NS(motion=motion, item="rod", runtime=rt, human=human, actor="0",
                     binding={}, config=dict(world_time_s=120., max_clearances=3))
        return RodRecovery(adapter)

    def test_new_grasp_does_not_reset_outer_preview_cost_or_pending_release_guard(self):
        recovery = self.recovery()
        recovery.adapter.binding["segment_previews"] = [dict(wall_s=80.)]
        recovery.guard()
        self.assertEqual(recovery.info["compound_budget"]["preview_wall_s"], 110.)
        recovery.info["preview_profiles"].append(dict(wall_s=11.))
        with self.assertRaisesRegex(Exception, "compound_preview_budget"):
            recovery.guard()
        self.assertEqual(recovery.adapter.human.queue, [])
        self.assertEqual(recovery.adapter.human.events, [])
        self.assertIn("rod", recovery.adapter.human.attached)

    def test_unrelated_cooking_continues_but_original_history_is_preserved(self):
        recovery = self.recovery()
        recovery.adapter.runtime.sessions.state["peer"]["dose"] = 5.
        recovery.guard()
        recovery.adapter.runtime.sessions.state["r"]["dose"] = 0.
        with self.assertRaisesRegex(Exception, "compound_original_heat_history_changed"):
            recovery.guard()


if __name__ == "__main__":
    unittest.main()
