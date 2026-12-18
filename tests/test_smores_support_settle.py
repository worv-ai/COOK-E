"""Settling-only classification and bounded hold of the shared support check (no simulator)."""

import unittest
from types import SimpleNamespace

from cooke.tasks.smores.hr_recovery import (
    support_settle_only, support_settle_phases)


class FakeRuntime:
    def __init__(self, reasons, skewer=None):
        self.reasons = dict(reasons)
        self.sandwiches = {2: dict(bottom="cracker_b", chocolate="choc", skewer=skewer, top=None)}
        self.items = {"01": dict(marshmallow="marsh_01", skewer="skewer_01")}
        self.package = {"runtime": {"skills": {}}}
        self.events = []
        self.invalid = None

    def sandwich_facts(self, slot, attached=None):
        return dict(evidence={k: dict(reason=v) for k, v in self.reasons.items()})


def invalid(missing, changes=None):
    return dict(satisfied=False, reason="support_invalidated", task="PlaceChocolate", item="s02", plate=2,
                identity_changes=changes or {}, missing_native_checks=list(missing))


class SettleOnlyTest(unittest.TestCase):
    def test_still_moving_bottom_is_settle_only(self):
        rt = FakeRuntime(dict(bottom="still_moving"))
        self.assertTrue(support_settle_only(rt, invalid(["bottom"])))

    def test_other_reasons_are_not_settle_only(self):
        for reason in ("no_support_contact", "still_held", "tilted_face"):
            rt = FakeRuntime(dict(bottom=reason))
            self.assertFalse(support_settle_only(rt, invalid(["bottom"])), reason)

    def test_mixed_and_identity_changes_are_not_settle_only(self):
        rt = FakeRuntime(dict(bottom="still_moving", chocolate="no_support_contact"))
        self.assertFalse(support_settle_only(rt, invalid(["bottom", "chocolate"])))
        rt = FakeRuntime(dict(bottom="still_moving"))
        self.assertFalse(support_settle_only(rt, invalid(["bottom"], {"bottom": dict(expected="a", observed="b")})))
        self.assertFalse(support_settle_only(rt, invalid(["bottom", "slot_xy"])))
        self.assertFalse(support_settle_only(rt, None))
        self.assertFalse(support_settle_only(rt, invalid([])))

    def test_rod_stable_is_a_stability_window(self):
        rt = FakeRuntime(dict(marsh="still_moving"), skewer="01")
        self.assertTrue(support_settle_only(rt, invalid(["marsh", "rod_stable"])))


class SettlePhasesTest(unittest.TestCase):
    def test_hold_then_resume_with_event(self):
        import cooke.tasks.smores.hr_recovery as mod

        rt = FakeRuntime(dict(bottom="still_moving"))
        clock = SimpleNamespace(time=82.71)
        skills = SimpleNamespace(runtime=rt, data=clock, call=lambda fn: dict(kind="call", fn=fn))
        state = dict(invalid=invalid(["bottom"]))
        original = mod.support_invalidation
        mod.support_invalidation = lambda *a, **k: state["invalid"]
        try:
            resumed = []
            hold, finish = support_settle_phases(skills, "PlaceChocolate", "s02", dict(plate=2), state["invalid"],
                                                 lambda h, final: resumed.append(final), "phase_boundary")
            self.assertEqual(hold["kind"], "hold")
            self.assertEqual(hold["timeout"], 1.5)
            self.assertFalse(hold["until"](None))
            state["invalid"] = None
            clock.time = 83.1
            self.assertTrue(hold["until"](None))
            finish["fn"](None)
        finally:
            mod.support_invalidation = original
        self.assertEqual(resumed, [None])
        (event,) = rt.events
        self.assertEqual(event["kind"], "human_support_settle_wait")
        self.assertEqual(event["result"], "settled")
        self.assertEqual(event["targets"], {"bottom": "cracker_b"})
        self.assertAlmostEqual(event["waited_s"], 0.39, places=6)
        self.assertIs(event["goal_credit"], False)


if __name__ == "__main__":
    unittest.main()
