"""Controller counterexamples: no native/model/provider dependency."""

from copy import deepcopy
import unittest

from cooke.human.human_recovery_motion import (
    HumanRecoveryMotion,
    RecoveryIntent,
)


class Adapter:
    def __init__(self):
        self.fingerprint = dict(scene="same", grasp="left", support="dish", claims="free", own_stance="here")
        self.events, self.previews, self.restored = [], [], []
        self.normal, self.assisted = [False], [True]
        self.time = 0.0
        self.effect = dict(motion_ok=True, task_satisfied=True, support_valid=True, history_preserved=True)
        self.slack, self.preview_hook, self.guard = None, None, None
        self.cancelled, self.started = False, False

    def capture_observation(self):
        return dict(
            scene_token="scene",
            snapshot_id="snapshot",
            fingerprint=deepcopy(self.fingerprint),
            remaining_exit_slack_s=self.slack,
        )

    def normal_candidates(self, obs):
        return iter(self.normal)

    def assisted_candidates(self, obs, failures):
        assert failures, "normal failure evidence must precede assisted planning"
        return iter(self.assisted)

    def preview(self, candidate, mode):
        self.previews.append(mode)
        if self.preview_hook:
            self.preview_hook()
        return dict(
            ok=candidate,
            full_route=True,
            scratch_restored=True,
            route=["capture", "carry", "release", "withdraw"],
            estimated_remaining_s=2.0,
            estimate_basis="native frame intervals",
            support_ref="dish",
        )

    def emit(self, event):
        self.events.append(event)

    def start(self, certificate):
        self.started = True

    def execution_guard(self, measured):
        return self.guard

    def restore(self, reason):
        self.restored.append(reason)

    def world_time(self):
        return self.time

    def native_effect(self):
        assert self.restored, "restore must precede native effect check"
        return self.effect

    def cancel(self, reason):
        self.cancelled = True


class RecoveryMotionChecks(unittest.TestCase):
    def setUp(self):
        self.adapter = Adapter()
        self.wall = 0.0
        self.service = HumanRecoveryMotion(self.adapter, clock=lambda: self.wall)
        self.intent = RecoveryIntent("ParkHeldSkewer", "random-rod", "7", "park", attempt_id="attempt-1")

    def plan(self, budget=None):
        h = self.service.begin(self.intent, budget=budget)
        for _ in range(20):
            self.service.advance(h)
            if h.status != "pending":
                return h
        self.fail("unbounded planning")

    def test_normal_plan_only_never_executes_and_unknown_is_not_certificate(self):
        h = self.service.begin(self.intent)
        option = self.service.held_chain_options("7", "scene")[0]
        self.assertEqual(option["feasibility"], "unknown")
        self.assertIsNone(option["estimated_remaining_s"])
        self.assertIsNone(option["plan_token"])
        self.service.advance(h)
        self.assertEqual(self.adapter.previews, ["normal"])
        self.assertFalse(self.adapter.started)
        self.assertFalse(any(e["phase"] == "effect_verified" for e in self.adapter.events))

    def test_normal_failure_then_assisted_certificate_then_actual_native_effect(self):
        h = self.plan()
        self.assertEqual(self.adapter.previews, ["normal", "assisted"])
        self.assertEqual(h.status, "assisted")
        option = self.service.held_chain_options("7", "scene")[0]
        self.assertEqual(option["feasibility"], "verified")
        self.assertEqual(option["estimated_remaining_s"], 2.0)
        self.assertFalse(self.adapter.started)
        self.assertTrue(self.service.start(h.certificate))
        result = self.service.verify()
        self.assertEqual(result["status"], "done")
        self.assertEqual(self.adapter.events[-1]["phase"], "effect_verified")
        self.assertEqual(self.adapter.events[-1]["attempt_id"], "attempt-1")
        self.assertEqual(self.adapter.events[-1]["actual_correction"], "park")

    def test_stale_claim_or_stance_cancels_pending_release(self):
        for key in ("claims", "own_stance", "grasp", "support", "scene"):
            with self.subTest(key=key):
                self.setUp()
                h = self.plan()
                self.adapter.fingerprint[key] = "changed"
                self.assertEqual(self.service.held_chain_options("7", "scene")[0]["feasibility"], "unknown")
                self.assertFalse(self.service.start(h.certificate))
                self.assertFalse(self.adapter.started)

    def test_late_success_cannot_cross_wall_or_hot_deadline(self):
        self.adapter.normal = [True]
        self.adapter.slack = 1.0
        self.adapter.preview_hook = lambda: setattr(self, "wall", 1.0)
        h = self.plan()
        self.assertEqual(h.status, "timeout")
        self.assertIsNone(h.certificate)
        self.assertFalse(self.adapter.started)

    def test_insufficient_execution_slack_is_bounded_refusal(self):
        self.adapter.normal = [True]
        self.adapter.slack = 1.0
        self.assertEqual(self.plan().status, "blocked")

    def test_false_effect_and_history_change_have_zero_success_credit(self):
        for key in ("motion_ok", "task_satisfied", "support_valid", "history_preserved"):
            with self.subTest(key=key):
                self.setUp()
                h = self.plan()
                self.service.start(h.certificate)
                self.adapter.effect[key] = False
                self.assertEqual(self.service.verify()["status"], "blocked")
                self.assertNotIn("effect_verified", [e["phase"] for e in self.adapter.events])

    def test_cancel_pause_and_execution_expiry_restore_once(self):
        h = self.plan()
        self.service.start(h.certificate)
        self.service.cancel("pause")
        self.service.cancel("close again")
        self.assertEqual(len(self.adapter.restored), 1)
        self.assertTrue(self.adapter.cancelled)
        self.assertEqual(self.adapter.events[-1]["phase"], "cancelled")
        self.setUp()
        h = self.plan()
        self.service.start(h.certificate)
        self.adapter.time = h.budget.execution_s
        self.service.tick()
        self.assertEqual(len(self.adapter.restored), 1)
        self.assertTrue(self.adapter.cancelled)

    def test_exceptions_restore_and_emit_no_native_success(self):
        h = self.plan()

        def fail(cert):
            raise RuntimeError("declared execution exception")

        self.adapter.start = fail
        with self.assertRaises(RuntimeError):
            self.service.start(h.certificate)
        self.assertEqual(len(self.adapter.restored), 1)
        self.assertNotIn("effect_verified", [e["phase"] for e in self.adapter.events])

    def test_same_failed_scene_cannot_silently_retry(self):
        self.adapter.assisted = []
        first = self.plan()
        self.assertEqual(first.status, "blocked")
        count = len(self.adapter.previews)
        h = self.service.begin(self.intent)
        self.assertEqual(h.status, "blocked")
        self.assertEqual(len(self.adapter.previews), count)

    def test_missing_full_route_restore_or_duration_is_not_verified(self):
        original = self.adapter.preview
        for field in ("full_route", "scratch_restored", "estimated_remaining_s"):
            with self.subTest(field=field):
                self.setUp()
                self.adapter.normal = [True]
                self.adapter.assisted = []

                def incomplete(candidate, mode):
                    result = original(candidate, mode)
                    result.pop(field)
                    return result

                self.adapter.preview = incomplete
                h = self.plan()
                self.assertIsNone(h.certificate)
                self.assertFalse(self.adapter.started)

    def test_each_advance_has_at_most_one_preview_and_caps_total(self):
        self.adapter.normal = [False] * 1000
        self.adapter.assisted = [False] * 1000
        h = self.service.begin(self.intent)
        for _ in range(19):
            before = len(self.adapter.previews)
            self.service.advance(h)
            self.assertLessEqual(len(self.adapter.previews) - before, 1)
        self.assertEqual(h.status, "blocked")
        self.assertEqual(h.previews, dict(normal=12, assisted=4))

    def test_checkpoint_restores_metadata_and_invalidates_executable_certificate(self):
        self.plan()
        saved = self.service.export_state()
        self.assertFalse(saved["certificate_restorable"])
        self.assertNotIn("route", saved)
        self.service.restore_state(saved)
        self.assertEqual(self.service.state, "blocked")
        self.assertIsNone(self.service.handle.certificate)
        self.assertEqual(self.service.handle.retry_after_change, "checkpoint_requires_native_reobservation")
        self.assertNotIn("effect_verified", [e["phase"] for e in self.adapter.events])

    def test_normal_search_yields_wall_budget_to_assisted_before_global_deadline(self):
        h = self.service.begin(self.intent)
        self.service.advance(h)
        self.wall = 11.0
        self.service.advance(h)
        self.assertEqual(h.stage, "assisted")
        self.service.advance(h)
        self.assertEqual(h.status, "assisted")

    def test_intermediate_support_never_certifies_final_park_or_task_effect(self):
        capture = self.adapter.capture_observation
        self.adapter.capture_observation = lambda: dict(capture(), certificate_scope="current_segment")
        self.adapter.effect["segment_satisfied"] = True
        self.adapter.effect["task_satisfied"] = False
        h = self.plan()
        self.assertEqual(h.certificate.scope, "current_segment")
        self.assertEqual(self.service.held_chain_options("7", "scene")[0]["feasibility"], "unknown")
        self.service.start(h.certificate)
        self.assertEqual(self.service.verify()["status"], "done")
        self.assertEqual(self.adapter.events[-1]["phase"], "segment_verified")
        self.assertFalse(self.adapter.events[-1]["verification"]["task_satisfied"])
        self.assertTrue(self.adapter.events[-1]["final_effect_pending"])
        self.assertNotIn("effect_verified", [event["phase"] for event in self.adapter.events])

    def test_exhausted_strategy_is_pending_without_invented_future_certificate(self):
        self.adapter.assisted = []
        h = self.plan()
        self.assertEqual(h.status, "blocked")
        self.service.defer_continuation("supported posture reset")
        self.assertEqual(self.service.state, "assisted_pending")
        self.assertIsNone(h.certificate)
        self.assertTrue(self.adapter.events[-1]["final_effect_pending"])
        self.assertFalse(self.adapter.events[-1]["future_segments_verified"])
        self.assertFalse(self.adapter.started)
        self.setUp()
        self.plan()
        with self.assertRaises(ValueError):
            self.service.defer_continuation("cannot replace current certificate")


if __name__ == "__main__":
    unittest.main()
