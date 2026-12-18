"""Original-action pair qualification and actual ContactPolicy lifetime."""
from contextlib import contextmanager
from types import SimpleNamespace as NS
import unittest

import mujoco
import numpy as np

from test_smores_obstruction_recovery import fixture
from cooke.human.contact_rules import ContactPolicy
from cooke.human.human_skills import SkillError
from cooke.human.human_recovery_pair_lease import (
    RecoveryPairLeaseExpired, activate_original_action_pairs,
    close_original_action_pairs, recovery_pair_excluded,
)
from cooke.tasks.smores.motion import SmoresMotionController, clear_smores_motion_helpers


class OriginalActionPairs(unittest.TestCase):
    @contextmanager
    def scene(self):
        rt, h, adapter = fixture()
        rt.actors[0]["kind"] = "human"
        h.data, h.model = rt.data, rt.model
        policy = ContactPolicy(rt.model, backend="python")
        try:
            yield rt, h, adapter, policy
        finally:
            close_original_action_pairs(h, "test teardown")
            policy.close()

    def hold(self, h, adapter):
        h.attached[adapter.item] = ("l", np.zeros(3), np.eye(3))

    def test_source_selection_is_inert_until_original_held_then_exact_policy_matches_checker(self):
        with self.scene() as (rt, h, a, policy):
            before = rt.data.qpos.copy(), rt.model.geom_contype.copy(), rt.model.geom_conaffinity.copy()
            self.assertTrue(a.prepare_original_action_pairs(["ingredient_b"]))
            pairs = h.original_action_pair_scope["pairs"]
            activate_original_action_pairs(h)
            self.assertFalse(policy.exclusions)
            self.assertTrue(all(not recovery_pair_excluded(h, *p) for p in pairs))
            self.hold(h, a)
            activate_original_action_pairs(h)
            self.assertEqual(policy._excluded, pairs)
            for pair in pairs:
                self.assertTrue(policy._filter(rt.model, rt.data, *pair))
                self.assertTrue(recovery_pair_excluded(h, *pair))
            protected = (a.geoms(a.item)[0], rt.model.geom("floor").id)
            self.assertFalse(recovery_pair_excluded(h, *protected))
            for value, expected in zip((rt.data.qpos, rt.model.geom_contype, rt.model.geom_conaffinity), before):
                np.testing.assert_array_equal(value, expected)

    def test_normal_action_without_selected_scope_never_installs_lease(self):
        with self.scene() as (_, h, a, policy):
            self.hold(h, a)
            activate_original_action_pairs(h)
            self.assertFalse(policy.exclusions)
            self.assertIsNone(getattr(h, "recovery_pair_lease", None))

    def test_bounded_minor_scope_requires_a_complete_native_preview(self):
        with self.scene() as (rt, h, a, policy):
            self.hold(h, a)
            rt.material_measure = lambda name: NS(hot=False, in_discard=False)
            pair = (a.geoms(a.item)[0], a.geoms("ingredient_b")[0])
            self.assertTrue(a.prepare_original_action_pairs(["ingredient_b"], exact_pair=pair, predicted_gap=-.0003))
            self.assertEqual(h.original_action_pair_scope["pairs"], {tuple(sorted(pair))})
            with self.assertRaisesRegex(SkillError, "complete native segment"):
                activate_original_action_pairs(h)
            self.assertFalse(policy.exclusions)
            h.original_action_pair_scope["native_preview"] = dict(complete=True)
            h.original_action_pair_scope["duration_s"] = .2
            activate_original_action_pairs(h)
            self.assertEqual(policy._excluded, {tuple(sorted(pair))})
            lease = h.original_action_pair_scope["lease"]
            self.assertTrue(lease.tick(.01, separated=False))
            self.assertTrue(lease.tick(.02, separated=True))
            self.assertFalse(lease.tick(.2, separated=True))
            self.assertFalse(policy.exclusions)
            close_original_action_pairs(h, "focused scope cleanup")
            self.assertFalse(policy.exclusions)

    def test_configured_minor_depth_is_enforced_before_any_scope(self):
        with self.scene() as (rt, h, a, policy):
            self.hold(h, a)
            rt.material_measure = lambda name: NS(hot=False, in_discard=False)
            a.config = dict(a.config, minor_overlap_m=.0005)
            pair = (a.geoms(a.item)[0], a.geoms("ingredient_b")[0])
            self.assertFalse(a.prepare_original_action_pairs(["ingredient_b"], exact_pair=pair, predicted_gap=-.0007))
            self.assertFalse(policy.exclusions)

    def test_bounded_preview_keeps_an_explicit_multi_pair_set_and_count_limit(self):
        from cooke.tasks.smores.recovery_geometry import (
            NativeClearance, measure_minor_interval, finish_minor_preview,
        )
        with self.scene() as (rt, h, a, policy):
            self.hold(h, a)
            rt.material_measure = lambda name: NS(hot=False, in_discard=False)
            own = a.geoms(a.item)[0]
            pairs = [(own, a.geoms(name)[0]) for name in ("ingredient_b", "ingredient_c")]
            self.assertTrue(a.prepare_original_action_pairs(["ingredient_b"], exact_pair=pairs[0], predicted_gap=-.0003))
            scratch = mujoco.MjData(rt.model)
            scratch.qpos[:] = rt.data.qpos
            start = rt.pos(a.item), np.eye(3)
            end = start[0]+np.array([0., .001, 0.]), start[1]
            audit = {}
            measure_minor_interval(a, NativeClearance(a, scratch, allow_loose=True), a.item,
                                   start, end, .03, 0., .04, audit, pairs=pairs)
            finish_minor_preview(a, audit)
            self.assertEqual(len(audit["minor_pair_witness"]["pairs"]), 2)
            self.assertFalse(policy.exclusions)
            h.original_action_pair_scope["max_pairs"] = 1
            with self.assertRaisesRegex(SkillError, "pair-count"):
                measure_minor_interval(a, NativeClearance(a, scratch, allow_loose=True), a.item,
                                       start, end, .03, 0., .04, {}, pairs=pairs)

    def test_bounded_live_depth_failure_restores_the_exact_pair(self):
        with self.scene() as (rt, h, a, policy):
            self.hold(h, a)
            rt.material_measure = lambda name: NS(hot=False, in_discard=False)
            pair = (a.geoms(a.item)[0], a.geoms("ingredient_b")[0])
            self.assertTrue(a.prepare_original_action_pairs(["ingredient_b"], exact_pair=pair, predicted_gap=-.0003))
            h.original_action_pair_scope["native_preview"] = dict(complete=True)
            activate_original_action_pairs(h)
            joint = int(rt.model.body_jntadr[rt.body(a.item)])
            address = int(rt.model.jnt_qposadr[joint])
            rt.data.qpos[address:address+3] = rt.pos("ingredient_b")+np.array([.032, 0., 0.])
            mujoco.mj_forward(rt.model, rt.data)
            lease = h.original_action_pair_scope["lease"]
            with self.assertRaises(RecoveryPairLeaseExpired):
                lease.tick(.01, separated=False)
            self.assertFalse(lease.active)
            self.assertFalse(policy.exclusions)

    def test_live_release_restores_before_native_check_but_scratch_does_not_mutate_scope(self):
        with self.scene() as (rt, h, a, policy):
            self.hold(h, a)
            self.assertTrue(a.prepare_original_action_pairs(["ingredient_b"]))
            controller = SmoresMotionController.__new__(SmoresMotionController)
            controller.__dict__.update(h.__dict__)
            activate_original_action_pairs(controller)
            controller._smores_payload_scratch_owner = True
            controller.release_checks = {}
            controller.validate_release(a.item)
            self.assertTrue(policy.exclusions)
            controller._smores_payload_scratch_owner = False
            def native_check():
                self.assertFalse(policy.exclusions)
                self.assertNotIn("original_action_pair_scope", controller.__dict__)
            controller.release_checks[a.item] = native_check
            controller.validate_release(a.item)

    def test_release_error_and_cancel_remove_pending_and_active_scopes(self):
        for ending in ("before native release", "error", "cancel"):
            with self.subTest(ending=ending), self.scene() as (_, h, a, policy):
                self.assertTrue(a.prepare_original_action_pairs(["ingredient_b"]))
                self.hold(h, a)
                activate_original_action_pairs(h)
                lease = h.original_action_pair_scope["lease"]
                clear_smores_motion_helpers(h, ending)
                self.assertFalse(lease.active)
                self.assertFalse(policy.exclusions)
                self.assertNotIn("original_action_pair_scope", h.__dict__)
                self.assertIsNone(h.recovery_pair_lease)

    def test_contact_separation_and_segment_boundary_restore_without_extending_expired_contact(self):
        with self.scene() as (rt, h, a, policy):
            self.hold(h, a)
            self.assertTrue(a.prepare_original_action_pairs(["ingredient_b"]))
            activate_original_action_pairs(h)
            first = h.original_action_pair_scope["lease"]
            self.assertTrue(first.tick(.01, separated=False))
            self.assertFalse(first.tick(.02, separated=True))
            self.assertFalse(policy.exclusions)
            close_original_action_pairs(h, "authored segment completed", clear=False)
            rt.data.time = .03
            activate_original_action_pairs(h)
            second = h.original_action_pair_scope["lease"]
            self.assertIsNot(first, second)
            with self.assertRaises(RecoveryPairLeaseExpired):
                second.tick(2.03, separated=False)
            self.assertFalse(policy.exclusions)

    def test_major_intended_and_peer_owned_objects_cannot_gain_exemption(self):
        with self.scene() as (rt, h, a, policy):
            for name in ("floor", "base", "@geom:0"):
                self.assertFalse(a.prepare_original_action_pairs([name]))
            rt.external_held = {"ingredient_b"}
            self.assertFalse(a.prepare_original_action_pairs(["ingredient_b"]))
            self.assertFalse(policy.exclusions)
            self.assertNotIn("original_action_pair_scope", h.__dict__)

    def test_released_hot_rack_payload_qualifies_including_food_without_thermal_or_mount_write(self):
        with self.scene() as (rt, h, a, policy):
            rt.items = {"rod02": dict(skewer="ingredient_b", marshmallow="ingredient_c")}
            history = dict(heated=True, rack_contacts=[True, False], dose=37., mounted=True)
            rt.facts = lambda key, attached: history.copy()
            rt.material_measure = lambda name: self.fail("thermal qualification is forbidden")
            before = rt.data.eq_active.copy(), rt.data.qpos.copy(), history.copy()
            self.assertTrue(a.prepare_original_action_pairs(["ingredient_c"]))
            self.assertEqual(h.original_action_pair_scope["blockers"], {"ingredient_b", "ingredient_c"})
            self.hold(h, a)
            activate_original_action_pairs(h)
            self.assertEqual(len(policy._excluded), 2)
            np.testing.assert_array_equal(rt.data.eq_active, before[0])
            np.testing.assert_array_equal(rt.data.qpos, before[1])
            self.assertEqual(history, before[2])

    def test_ownership_change_is_typed_failure_and_restores_existing_scope(self):
        with self.scene() as (rt, h, a, policy):
            self.hold(h, a)
            self.assertTrue(a.prepare_original_action_pairs(["ingredient_b"]))
            activate_original_action_pairs(h)
            rt.external_held = {"ingredient_b"}
            with self.assertRaisesRegex(SkillError, "Robot"):
                activate_original_action_pairs(h)
            self.assertFalse(policy.exclusions)
            self.assertNotIn("original_action_pair_scope", h.__dict__)


if __name__ == "__main__":
    unittest.main()
