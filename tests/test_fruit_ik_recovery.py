"""Millimetre precision must try the existing alternative IK seeds."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from cooke.human import human_retarget as hr
from cooke.human.scripted_human import gr1_dex_model
from cooke.tasks.fruit_skewer import skills as fs
from cooke.tasks.fruit_skewer import motion_settings


class IkRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = gr1_dex_model()

    def run_recovery(self, precise, errors):
        ik = hr.Gr1Ik(self.model, hr.Placement(), .02)
        if precise:
            ik.recover_error_m = .003
            ik.recover_improvement_m = .0001
        remaining = iter(errors)

        def solve(fun, seed, **kwargs):
            residual = np.zeros(6)
            residual[0] = next(remaining) * hr.IK_POSITION
            return SimpleNamespace(x=seed.copy(), fun=residual)

        with patch.object(hr, "least_squares", side_effect=solve) as solver:
            ik.step("r", np.array([.3, .4, 1.]), np.eye(3), np.zeros(3), .5)
        return solver.call_count

    def test_default_reaching_keeps_existing_25mm_early_exit(self):
        self.assertEqual(self.run_recovery(False, [.022]), 1)

    def test_precision_tries_rest_seed_after_22mm_local_minimum(self):
        self.assertEqual(self.run_recovery(True, [.022, .002]), 2)

    def test_precision_accepts_improvements_smaller_than_3mm(self):
        self.assertEqual(self.run_recovery(True, [.0045, .0025]), 2)

    def test_threading_scope_restores_defaults_even_after_failure(self):
        ik = SimpleNamespace()
        h = SimpleNamespace(body=SimpleNamespace(ik=ik), phase_name="turn it and bring it to the tip")
        with patch.object(motion_settings, "PRECISE_IK_RECOVERY", True):
            with self.assertRaisesRegex(RuntimeError, "probe"):
                with fs.precise_thread_recovery(h):
                    self.assertEqual(ik.recover_error_m, .003)
                    self.assertEqual(ik.move_settle_error_m, .003)
                    with fs.precise_thread_recovery(h):
                        self.assertEqual(ik.recover_improvement_m, .0001)
                    self.assertEqual(ik.recover_error_m, .003)
                    raise RuntimeError("probe")
        self.assertFalse(hasattr(ik, "recover_error_m"))
        self.assertFalse(hasattr(ik, "recover_improvement_m"))
        self.assertFalse(hasattr(ik, "move_settle_error_m"))

    def test_pickup_and_grip_keep_the_existing_recovery_policy(self):
        ik = SimpleNamespace(recover_error_m=.02)
        h = SimpleNamespace(body=SimpleNamespace(ik=ik))
        with patch.object(motion_settings, "PRECISE_IK_RECOVERY", True):
            for phase in ("the strawberry: straight down", "the strawberry: thumb and index pinch",
                          "the strawberry: straight up", "lift the skewer before turning"):
                h.phase_name = phase
                with fs.precise_thread_recovery(h):
                    self.assertEqual(ik.recover_error_m, .02)
                    self.assertFalse(hasattr(ik, "recover_improvement_m"))

    def test_new_plan_does_not_inherit_failed_thread_phase(self):
        ik = SimpleNamespace()
        h = SimpleNamespace(body=SimpleNamespace(ik=ik), fruit_planning=True,
                            phase_name="bring it in front of the tip")
        with patch.object(motion_settings, "PRECISE_IK_RECOVERY", True), fs.precise_thread_recovery(h):
            self.assertFalse(hasattr(ik, "recover_error_m"))

    def test_explicit_insertion_probe_uses_precision_during_cold_planning(self):
        ik = SimpleNamespace()
        h = SimpleNamespace(body=SimpleNamespace(ik=ik), fruit_planning=True, phase_name="")
        with patch.object(motion_settings, "PRECISE_IK_RECOVERY", True):
            with fs.precise_thread_recovery(h, insertion_probe=True):
                self.assertEqual(ik.recover_error_m, .003)
            self.assertFalse(hasattr(ik, "recover_error_m"))

    def test_tip_advancement_keeps_the_same_precision_as_alignment(self):
        ik = SimpleNamespace()
        h = SimpleNamespace(body=SimpleNamespace(ik=ik), phase_name="push it onto the tip")
        with patch.object(motion_settings, "PRECISE_IK_RECOVERY", True):
            with fs.precise_thread_recovery(h):
                self.assertEqual(ik.recover_error_m, .003)
                self.assertEqual(ik.recover_improvement_m, .0001)
        self.assertFalse(hasattr(ik, "recover_error_m"))

    def test_approach_assistance_is_independent_and_restores_solver_settings(self):
        ik = SimpleNamespace(recover_error_m=.02)
        h = SimpleNamespace(body=SimpleNamespace(ik=ik), attached={'skewer_3': object()})
        with patch.object(motion_settings, "PRECISE_IK_RECOVERY", False), patch.object(motion_settings, "ASSIST_APPROACH_IK", True):
            for phase in ("the grape_green: raise toward it", "the grape_green: directly above",
                          "the grape_green: align above"):
                h.phase_name = phase
                with fs.precise_thread_recovery(h):
                    self.assertEqual(ik.recover_error_m, .003)
                    self.assertEqual(ik.move_settle_error_m, .003)
                self.assertEqual(ik.recover_error_m, .02)
                self.assertFalse(hasattr(ik, "move_settle_error_m"))

    def test_approach_assistance_excludes_planning_grip_descent_and_empty_hands(self):
        ik = SimpleNamespace()
        h = SimpleNamespace(body=SimpleNamespace(ik=ik), attached={'skewer_3': object()})
        with patch.object(motion_settings, "PRECISE_IK_RECOVERY", False), patch.object(motion_settings, "ASSIST_APPROACH_IK", True):
            for phase in ("the grape_green: straight down", "the grape_green: thumb and index pinch",
                          "let go and lift the hand"):
                h.phase_name = phase
                with fs.precise_thread_recovery(h):
                    self.assertFalse(hasattr(ik, "recover_error_m"))
            h.phase_name = "the grape_green: directly above"
            h.fruit_planning = True
            with fs.precise_thread_recovery(h):
                self.assertFalse(hasattr(ik, "recover_error_m"))
            h.fruit_planning = False
            h.attached = {}
            with fs.precise_thread_recovery(h):
                self.assertFalse(hasattr(ik, "recover_error_m"))


class ThreadLeanFallbackTests(unittest.TestCase):
    def test_upright_first_pass_is_unchanged(self):
        with patch.object(motion_settings, "THREAD_LEAN_FALLBACK", True):
            self.assertEqual(fs.thread_lean_range(SimpleNamespace(pose_relaxed=False)), (-8., 15.))

    def test_disabled_fallback_keeps_existing_nineteen_degree_limit(self):
        with patch.object(motion_settings, "THREAD_LEAN_FALLBACK", False):
            self.assertEqual(fs.thread_lean_range(SimpleNamespace(pose_relaxed=True)), (-8., 19.))

    def test_opt_in_uses_existing_pickup_limit_only_on_relaxed_pass(self):
        with patch.object(motion_settings, "THREAD_LEAN_FALLBACK", True):
            self.assertEqual(fs.thread_lean_range(SimpleNamespace(pose_relaxed=True)),
                             (-8., fs.WALK_FAR_LEAN_MAX_DEG))
            self.assertLessEqual(fs.thread_lean_range(SimpleNamespace(pose_relaxed=True))[1], 24.5)
