"""Production interval admission, independent of simulator/model dependencies."""

import unittest

from cooke.tasks.smores.common import EPS, HeatSessionTracker


class ReheatSessions(unittest.TestCase):
    def tracker(self, allow=True):
        return HeatSessionTracker(["rod"], 30, 90, allow_underdone_reheat=allow)

    def tick(self, tracker, t, heated, dose):
        return tracker.update(t, {"rod": heated}, {"rod": dose}, .01)

    def early_exit(self, tracker, dose=10):
        self.tick(tracker, 0, True, 0)
        self.tick(tracker, 10, False, dose)

    def test_underdone_repeated_intervals_accumulate_and_preserve_first_exit(self):
        s = self.tracker()
        self.early_exit(s)
        self.assertTrue(s.recoverable_underdone("rod"))
        self.tick(s, 20, False, 10)
        self.tick(s, 21, True, 10.01)
        self.tick(s, 26, False, 15)
        self.tick(s, 28, True, 15.01)
        self.tick(s, 48, False, 35)
        self.assertTrue(s.roast_ok_at_exit("rod", False))
        self.assertFalse(s.violated("rod"))
        self.assertEqual(s.state["rod"]["exit_dose"], 10)
        self.assertEqual(s.exit_dose("rod"), 35)
        self.assertEqual(s.state["rod"]["reentries"], [21, 28])
        self.assertEqual([i["exit_dose"] for i in s.state["rod"]["intervals"]], [10, 15, 35])

    def test_admission_uses_outside_dose_and_is_fixed_until_exit(self):
        s = self.tracker()
        self.early_exit(s, 29.999)
        self.tick(s, 11, True, 30.009)
        self.assertFalse(s.roast_ok_at_exit("rod", False))
        self.assertEqual(s.outcome("rod", False), "in_heat")
        self.tick(s, 12, True, 31)
        self.tick(s, 13, False, 32)
        self.assertTrue(s.roast_ok_at_exit("rod", False))

    def test_valid_food_new_reentry_is_permanently_invalid(self):
        s = self.tracker()
        self.early_exit(s, 35)
        self.assertTrue(s.roast_ok_at_exit("rod", False))
        self.tick(s, 11, True, 35.01)
        self.tick(s, 12, False, 36)
        self.tick(s, 13, True, 36.01)
        self.tick(s, 14, False, 37)
        self.assertTrue(s.violated("rod"))
        self.assertEqual(s.outcome("rod", False), "invalid_heat_history")

    def test_original_default_still_rejects_underdone_reentry(self):
        s = self.tracker(False)
        self.early_exit(s)
        self.tick(s, 11, True, 10.01)
        self.tick(s, 40, False, 39)
        self.assertTrue(s.violated("rod"))

    def test_existing_boundary_and_single_cycle_success(self):
        for dose, valid in ((30-2*EPS, False), (30, True), (89.99, True), (90, False)):
            for allow in (False, True):
                with self.subTest(dose=dose, allow=allow):
                    s = self.tracker(allow)
                    self.early_exit(s, dose)
                    self.assertEqual(s.roast_ok_at_exit("rod", False), valid)
                    self.assertFalse(s.roast_ok_at_exit("rod", True))

    def test_terminal_material_never_recovers_and_keeps_history(self):
        for reason in ("failed_roast", "detached", "discarded"):
            with self.subTest(reason=reason):
                s = self.tracker()
                self.early_exit(s)
                s.mark_unusable("rod", reason, 11)
                s.mark_unusable("rod", "discarded", 12)
                self.tick(s, 13, True, 10.01)
                self.tick(s, 40, False, 37)
                self.assertFalse(s.roast_ok_at_exit("rod", False))
                self.assertFalse(s.recoverable_underdone("rod"))
                self.assertEqual(s.outcome("rod", False), reason)
                self.assertEqual(s.state["rod"]["terminal"]["t"], 11)
                self.assertEqual(len(s.state["rod"]["intervals"]), 2)

    def test_snapshot_preserves_admitted_interval_and_rejects_old_or_wrong_policy(self):
        s = self.tracker()
        self.early_exit(s)
        self.tick(s, 11, True, 11)
        restored = self.tracker()
        restored.restore(s.snapshot())
        self.tick(restored, 40, False, 40)
        self.assertTrue(restored.roast_ok_at_exit("rod", False))
        self.assertEqual(len(s.state["rod"]["intervals"]), 2)
        with self.assertRaises(ValueError):
            self.tracker(False).restore(s.snapshot())
        with self.assertRaises(ValueError):
            restored.restore(dict(s.snapshot(), schema="grill_heat_sessions/1"))


if __name__ == "__main__":
    unittest.main()
