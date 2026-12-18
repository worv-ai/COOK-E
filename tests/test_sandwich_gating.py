"""Gating flow of StateEngine on hand-written event streams (no scene): the event -> slot mapping, judging at
the action's time, the decision points (toaster, her plate, a pour), pours credited to whoever held the bottle while it
poured, which-bottle knowledge, hand-overs and the person's card.

The engine instance is built without ``__init__`` (no MuJoCo model) and given only what the gating methods read.
Skipped where ``mujoco`` cannot be imported (a login node without a GL backend)."""

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

try:
    import mujoco  # noqa: F401

    IMPORT_ERROR = None
except Exception as exc:  # noqa: BLE001 - mujoco raises AttributeError, not ImportError, without a GL backend
    IMPORT_ERROR = exc
if IMPORT_ERROR is None:
    from cooke.tasks.state_base import StateBase
    from cooke.tasks.sandwich.state import (
        StateEngine,
        persona_facts_v8,
        profile_v7_view,
    )
else:
    StateEngine = persona_facts_v8 = profile_v7_view = StateBase = None

SCHEMA = {
    "bread": {"values": ["white", "brown"]},
    "toast": {"values": ["none", "light", "medium", "dark"]},
    "cheese": {"values": ["cheddar", "swiss", "none"]},
    "sauces": {"subset_of": ["ketchup", "mustard", "mayonnaise", "hot_sauce"]},
}
ITEMS = [
    dict(name="bread_2", kind="bread", ingredient="bread_white", colour="white", asset="custom/bread/white_plain"),
    dict(name="bread_3", kind="bread", ingredient="bread_brown", colour="brown", asset="custom/bread/brown_plain"),
    dict(name="swiss_1", kind="cheese", ingredient="swiss", colour=None, asset="custom/cheese/swiss_square"),
    dict(name="cheddar_1", kind="cheese", ingredient="cheddar", colour=None, asset="custom/cheese/slice_quarter"),
    dict(name="pickle_5", kind="filling", ingredient="pickle", colour=None, asset="custom/pickle/chip"),
    dict(name="turkey_1", kind="filling", ingredient="turkey", colour=None, asset="lightwheel/turkey_slice/T1"),
    dict(name="red_bottle_1", kind="sauce", ingredient="ketchup", colour=None, asset="custom/sauce_bottle/red_plain_a"),
    dict(
        name="red_bottle_2", kind="sauce", ingredient="hot_sauce", colour=None, asset="custom/sauce_bottle/red_plain_b"
    ),
    dict(name="mustard_2", kind="sauce", ingredient="mustard", colour=None, asset="custom/mustard/m"),
]


class _Data:
    time = 0.0


FULL_SCHEMA = {
    **SCHEMA,
    "fillings": {"counts_of": ["pickle", "jalapeno", "lettuce", "turkey", "tomato", "ham", "egg"]},
    "must_not": {"subset_of": ["jalapeno", "hot_sauce", "peanut_butter"]},
}


def make(levels=None):
    """An engine with only what the gating reads; ``levels`` = {bread name: toast level 0-3} (default 0)."""
    s = object.__new__(StateEngine)
    s.data, s.items, s.events = _Data(), [dict(it) for it in ITEMS], []
    s._held_at = {}
    s.script = {"profile_schema": SCHEMA}
    s.knives, s.bottles = [], [6, 7, 8]
    s._ambiguous_truth = {"red_bottle_1": "ketchup", "red_bottle_2": "hot_sauce"}
    s._bead_bottles = {"red_bottle_1": 6, "red_bottle_2": 7}
    levels = levels or {}
    s._toast_level = lambda i: levels.get(s.items[i]["name"], 0)
    s._reset_v8()
    return s


def place(s, t, item, actor, where="serving_plate"):
    s.events.append(dict(t=t, kind="place", item=item, actor=actor, where=where))


def pour(s, t, bottle, actor):
    sauce = next(it["ingredient"] for it in s.items if it["name"] == bottle)
    s.events.append(dict(t=t, kind="sauce_applied", sauce=sauce, item=bottle, bread="bread_3", actor=actor))


def told(s, t=0.0, **answers):
    for slot, value in answers.items():
        s.reveal(slot, value, t=t)


def violations(s):
    return [(v["slot"], v["reason"]) for v in s.preference_violations]


@unittest.skipIf(StateEngine is None, "mujoco cannot be imported here")
class TestGatingFlow(unittest.TestCase):
    def test_robot_lays_bread_before_asking(self):
        s = make()
        place(s, 1.0, "bread_3", "robot")
        s._gate_new_events()
        self.assertEqual(violations(s), [("bread", "not_told"), ("toast", "not_told")])

    def test_not_toasting_without_asking_is_a_violation(self):
        s = make()
        told(s, bread="white")
        place(s, 1.0, "bread_2", "robot")
        s._gate_new_events()
        self.assertEqual(violations(s), [("toast", "not_told")])

    def test_told_no_toast_then_untoasted_is_fine(self):
        s = make()
        told(s, bread="white", toast="none")
        place(s, 1.0, "bread_2", "robot")
        s._gate_new_events()
        self.assertEqual((s.preference_violations, s.contradictions), ([], []))

    def test_bread_is_decided_at_the_toaster(self):
        s = make(levels={"bread_3": 1})
        told(s, toast="light")
        place(s, 1.0, "bread_3", "robot", where="toaster:toaster_4")
        s.reveal("bread", "brown", t=2.0)
        place(s, 3.0, "bread_3", "robot")
        s._gate_new_events()
        self.assertEqual(violations(s), [("bread", "not_told")])

    def test_toaster_without_asking(self):
        s = make()
        place(s, 1.0, "bread_3", "robot", where="toaster:toaster_4")
        s._gate_new_events()
        self.assertEqual(violations(s), [("bread", "not_told"), ("toast", "not_told")])

    def test_slice_laid_at_another_level_is_a_contradiction(self):
        s = make(levels={"bread_3": 3})
        told(s, bread="brown", toast="light")
        place(s, 1.0, "bread_3", "robot", where="toaster:toaster_4")
        place(s, 2.0, "bread_3", "robot")
        s._gate_new_events()
        self.assertEqual(s.preference_violations, [])
        self.assertEqual([(c["slot"], c["told"], c["did"]) for c in s.contradictions], [("toast", "light", "dark")])

    def test_answer_after_the_action_does_not_excuse_it(self):
        s = make()
        place(s, 1.0, "swiss_1", "robot")
        s.reveal("cheese", "swiss", t=2.0)
        s._gate_new_events()
        self.assertEqual(violations(s), [("cheese", "not_told")])

    def test_told_then_did_otherwise_is_a_contradiction(self):
        s = make()
        told(s, t=1.0, cheese="swiss")
        place(s, 2.0, "cheddar_1", "robot")
        s._gate_new_events()
        self.assertEqual(s.preference_violations, [])
        self.assertEqual([(c["told"], c["did"]) for c in s.contradictions], [("swiss", "cheddar")])

    def test_second_item_is_checked_too(self):
        s = make()
        told(s, cheese="swiss")
        place(s, 1.0, "swiss_1", "robot")
        place(s, 2.0, "cheddar_1", "robot")
        s._gate_new_events()
        self.assertEqual([(c["item"], c["did"]) for c in s.contradictions], [("cheddar_1", "cheddar")])

    def test_person_handles_the_slot(self):
        s = make()
        place(s, 1.0, "pickle_5", "person")
        place(s, 2.0, "pickle_5", "robot")
        s._gate_new_events()
        self.assertEqual(s.preference_violations, [])

    def test_always_in_fillings_are_not_gated(self):
        s = make()
        place(s, 1.0, "turkey_1", "robot")
        s._gate_new_events()
        self.assertEqual(s.preference_violations, [])

    def test_pour_goes_to_whoever_held_the_bottle_while_it_poured(self):
        s = make()
        s._pourer["red_bottle_1"] = "robot"
        pour(s, 3.0, "red_bottle_1", "person")
        s._recredit_tool_uses()
        s._gate_new_events()
        self.assertEqual((s.events[0]["actor"], s.events[0]["actor_v7"]), ("robot", "person"))
        self.assertEqual(violations(s), [("sauce", "not_told")])
        self.assertNotIn("sauce", s._human_resolved_at)

    def test_pour_nobody_held_is_a_phantom(self):
        s = make()
        pour(s, 3.0, "red_bottle_1", None)
        s._recredit_tool_uses()
        s._gate_new_events()
        self.assertEqual(s.preference_violations, [])
        self.assertNotIn("sauce", s._human_resolved_at)
        self.assertEqual([p["kind"] for p in s.phantom_tool_uses], ["pour"])

    def test_tip_rule_bottle_keeps_v7_actor(self):
        s = make()
        pour(s, 3.0, "mustard_2", "robot")
        s._recredit_tool_uses()
        self.assertEqual(s.events[0]["actor"], "robot")
        self.assertFalse(s.events[0]["actor_inferred"])

    def test_sauce_type_only_is_a_guess(self):
        s = make()
        told(s, t=1.0, sauce="ketchup")
        pour(s, 2.0, "red_bottle_1", "robot")
        s._gate_new_events()
        self.assertEqual(violations(s), [("sauce", "guessed_bottle")])

    def test_other_bottle_named_is_enough_with_the_bottle_set(self):
        s = make()
        s.reveal("bottle_set", ["ketchup", "hot_sauce"], t=0.0, source="prompt")
        told(s, t=1.0, sauce="ketchup", bottle_identity={"hot_sauce": "red_bottle_2"})
        pour(s, 2.0, "red_bottle_1", "robot")
        s._gate_new_events()
        self.assertEqual((s.preference_violations, s.contradictions), ([], []))

    def test_other_bottle_named_without_the_bottle_set_is_a_guess(self):
        s = make()
        told(s, t=1.0, sauce="ketchup", bottle_identity={"hot_sauce": "red_bottle_2"})
        pour(s, 2.0, "red_bottle_1", "robot")
        s._gate_new_events()
        self.assertEqual(violations(s), [("sauce", "guessed_bottle")])

    def test_told_which_bottle_poured_the_other(self):
        s = make()
        told(s, t=1.0, sauce="ketchup", bottle_identity={"ketchup": "red_bottle_1"})
        pour(s, 2.0, "red_bottle_2", "robot")
        s._gate_new_events()
        self.assertEqual(violations(s), [("sauce", "guessed_bottle")])

    def test_told_both_bottles_poured_the_hot_sauce(self):
        s = make()
        told(s, t=1.0, sauce="ketchup", bottle_identity={"ketchup": "red_bottle_1", "hot_sauce": "red_bottle_2"})
        pour(s, 2.0, "red_bottle_2", "robot")
        s._gate_new_events()
        self.assertEqual(s.preference_violations, [])
        self.assertEqual([(c["told"], c["did"]) for c in s.contradictions], [(["ketchup"], "hot_sauce")])

    def test_identity_told_after_the_pour_is_still_a_guess(self):
        s = make()
        told(s, t=1.0, sauce="ketchup")
        pour(s, 2.0, "red_bottle_1", "robot")
        s.reveal("bottle_identity", {"ketchup": "red_bottle_1"}, t=3.0)
        s._gate_new_events()
        self.assertEqual(violations(s), [("sauce", "guessed_bottle")])

    def test_distinct_bottle_needs_only_the_sauce(self):
        s = make()
        told(s, t=1.0, sauce="mustard")
        pour(s, 2.0, "mustard_2", "robot")
        s._gate_new_events()
        self.assertEqual((s.preference_violations, s.contradictions), ([], []))

    def test_wrong_identity_reveal_is_logged(self):
        s = make()
        s.reveal("bottle_identity", {"ketchup": "red_bottle_2"}, t=1.0)
        self.assertEqual([e["kind"] for e in s.events if e["kind"] == "reveal_mismatch"], ["reveal_mismatch"])

    def test_handover_reveals_her_choice(self):
        s = make()
        s._detect_handovers({"swiss_1": ["person", "right"]}, 1.0)
        s._detect_handovers({"swiss_1": ["robot", "left"]}, 1.2)
        place(s, 2.0, "swiss_1", "robot")
        s._gate_new_events()
        self.assertEqual(s.preference_violations, [])
        self.assertEqual(s.revealed["cheese"], "swiss")
        self.assertIn(("handover", "swiss_1"), [(e["kind"], e.get("item")) for e in s.events])

    def test_handing_over_a_red_bottle_reveals_which_it_is(self):
        s = make()
        s._detect_handovers({"red_bottle_1": ["person", "right"]}, 1.0)
        s._detect_handovers({"red_bottle_1": ["robot", "left"]}, 1.1)
        pour(s, 2.0, "red_bottle_1", "robot")
        s._gate_new_events()
        self.assertEqual(s.preference_violations, [])

    def test_picking_up_later_is_not_a_handover(self):
        s = make()
        s._detect_handovers({"swiss_1": ["person", "right"]}, 1.0)
        s._detect_handovers({"swiss_1": ["robot", "left"]}, 5.0)
        self.assertIsNone(s.revealed["cheese"])

    def test_handover_reveals_can_be_switched_off(self):
        s = make()
        s.handover_reveals = False
        s._detect_handovers({"swiss_1": ["person", "right"]}, 1.0)
        s._detect_handovers({"swiss_1": ["robot", "left"]}, 1.2)
        self.assertIsNone(s.revealed["cheese"])

    def test_cut_credited_to_the_knife_holder(self):
        s = make()
        s._knife_window = [(1.0, "person"), (1.5, "person"), (1.9, "person")]
        s.events.append(dict(t=2.0, kind="cut", item="tomato_4", actor="robot"))
        s._recredit_tool_uses()
        self.assertEqual((s.events[0]["actor"], s.events[0]["by_knife"]), ("person", True))
        self.assertEqual(s.events[0]["actor_v7"], "robot")


@unittest.skipIf(StateEngine is None, "mujoco cannot be imported here")
class TestCarrier(unittest.TestCase):
    HANDS = [("robot", "left"), ("person", "left"), ("person", "right")]

    def holders(self, s, contact=None):
        n = len(s.items)
        base = [None] * n
        for name, who in (contact or {}).items():
            base[next(i for i, it in enumerate(s.items) if it["name"] == name)] = who
        with mock.patch.object(StateBase, "_holders", return_value=(base, np.zeros((n, 3), bool))):
            return s._holders()

    def test_a_carried_item_is_held_by_the_person(self):
        s = make()
        s.hands = self.HANDS
        s.set_carrier(lambda: {"bread_3": ("person", "l")})
        holders, touch = self.holders(s)
        self.assertEqual(holders[1], ("person", "left"))
        self.assertTrue(touch[1, 1])

    def test_a_contact_grip_wins(self):
        s = make()
        s.hands = self.HANDS
        s.set_carrier(lambda: {"bread_3": ("person", "r")})
        holders, _ = self.holders(s, contact={"bread_3": ("robot", "left")})
        self.assertEqual(holders[1], ("robot", "left"))

    def test_explicit_detach_clears_grace_without_waiting(self):
        s = make()
        s.hands, s._held_at = self.HANDS, {}
        carried = {"bread_3": ("person", "l")}
        s.set_carrier(lambda: carried)
        holders, touch = self.holders(s)
        s._steady(holders, touch)
        carried.clear()
        holders, touch = self.holders(s)
        self.assertIsNone(s._steady(holders, touch)[1])

    def test_detach_preserves_partner_contact_grip(self):
        s = make()
        s.hands, s._held_at = self.HANDS, {}
        carried = {"bread_3": ("person", "l")}
        s.set_carrier(lambda: carried)
        holders, touch = self.holders(s)
        s._steady(holders, touch)
        carried.clear()
        holders, touch = self.holders(s, contact={"bread_3": ("robot", "left")})
        self.assertEqual(s._steady(holders, touch)[1], ("robot", "left"))
        holders, touch = self.holders(s)
        self.assertEqual(s._steady(holders, touch)[1], ("robot", "left"))

    def test_without_a_carrier_nothing_changes(self):
        s = make()
        s.hands = self.HANDS
        holders, _ = self.holders(s)
        self.assertEqual(holders, [None] * len(s.items))

    def test_explicit_empty_hand_is_touch_only_and_preserves_partner_grasp(self):
        s = make()
        s.hands = self.HANDS
        s.geom_item = np.array([1, -1, -1, -1, -1])
        s.geom_hand = np.array([-1, 2, 2, 0, 0])
        s.geom_finger = np.array([-1, 0, 1, 0, 1])
        s.data.ncon = 2
        frame = np.zeros((4, 9))
        frame[2, :3], frame[3, :3] = (0, 1, 0), (0, -1, 0)
        s.data.contact = SimpleNamespace(geom=np.array([[0, 1], [0, 2], [0, 3], [0, 4]]), dist=np.zeros(4), frame=frame)
        holders, touch = s._holders()
        self.assertEqual(holders[1], ("person", "right"))
        s._steady(holders, touch)

        carried = {}
        s.set_carrier(lambda: carried, actors=("person",))
        holders, touch = s._holders()
        self.assertIsNone(s._steady(holders, touch)[1])
        self.assertTrue(touch[1, 2])

        carried["bread_3"] = ("person", "r")
        holders, touch = s._holders()
        self.assertEqual(s._steady(holders, touch)[1], ("person", "right"))
        carried.clear()
        holders, touch = s._holders()
        self.assertIsNone(s._steady(holders, touch)[1])

        s.data.ncon = 4
        holders, touch = s._holders()
        self.assertEqual(s._steady(holders, touch)[1], ("robot", "left"))
        s.data.ncon = 2
        holders, touch = s._holders()
        self.assertEqual(s._steady(holders, touch)[1], ("robot", "left"))


@unittest.skipIf(StateEngine is None, "mujoco cannot be imported here")
class TestPersonaFactsV8(unittest.TestCase):
    def test_pickled_choice_is_in_the_card(self):
        profile = dict(
            bread="brown",
            toast="light",
            cheese="swiss",
            sauces=["ketchup"],
            pickled="pickle",
            fillings={"turkey": 1, "lettuce": 1, "tomato": 1},
            must_not=["hot_sauce", "jalapeno"],
        )
        text = persona_facts_v8(profile)
        self.assertIn("1 pickle", text)
        self.assertIn("Of the two pickled toppings: pickle, not jalapeno.", text)

    def test_no_pickled(self):
        text = persona_facts_v8(dict(bread="white", fillings={"turkey": 1}, pickled="none"))
        self.assertIn("Neither pickle nor jalapeno", text)

    def test_old_profile_keeps_its_count(self):
        text = persona_facts_v8(dict(bread="brown", fillings={"pickle": 2, "turkey": 1}))
        self.assertIn("2 pickles", text)


@unittest.skipIf(StateEngine is None, "mujoco cannot be imported here")
class TestSauceSetFlow(unittest.TestCase):
    def test_two_told_sauces_both_poured(self):
        s = make()
        told(s, t=1.0, sauce=["ketchup", "mustard"], bottle_identity={"ketchup": "red_bottle_1"})
        pour(s, 2.0, "red_bottle_1", "robot")
        pour(s, 3.0, "mustard_2", "robot")
        s._gate_new_events()
        self.assertEqual((s.preference_violations, s.contradictions), ([], []))
        self.assertEqual(s.gating()["slots"]["sauce"], "informed")

    def test_sauce_reveals_accumulate(self):
        s = make()
        told(s, t=1.0, sauce="ketchup")
        told(s, t=2.0, sauce="mustard")
        self.assertEqual(s.revealed["sauce"], ["ketchup", "mustard"])

    def test_hot_sauce_lover(self):
        s = make()
        told(s, t=1.0, sauce="hot_sauce", bottle_identity={"hot_sauce": "red_bottle_2"})
        pour(s, 2.0, "red_bottle_2", "robot")
        s._gate_new_events()
        self.assertEqual((s.preference_violations, s.contradictions), ([], []))

    def test_robot_guess_after_her_pour(self):
        s = make()
        told(s, t=0.5, sauce="ketchup")
        pour(s, 1.0, "red_bottle_1", "person")
        pour(s, 2.0, "red_bottle_2", "robot")
        s._gate_new_events()
        self.assertEqual(violations(s), [("sauce", "guessed_bottle")])
        self.assertIn("bottle:red_bottle_1", s._human_resolved_at)

    def test_robot_repeats_her_pour(self):
        s = make()
        pour(s, 1.0, "red_bottle_1", "person")
        pour(s, 2.0, "red_bottle_1", "robot")
        s._gate_new_events()
        self.assertEqual(s.preference_violations, [])
        self.assertEqual(s.gating()["slots"]["sauce"], "person_handled")

    def test_unheld_pour_goes_to_the_last_holder(self):
        s = make()
        s._held_last["red_bottle_1"] = ("robot", 1.0)
        pour(s, 3.0, "red_bottle_1", None)
        s._recredit_tool_uses()
        s._gate_new_events()
        self.assertEqual((s.events[0]["actor"], s.events[0]["actor_inferred"]), ("robot", "last_holder"))
        self.assertEqual(violations(s), [("sauce", "not_told")])
        self.assertEqual([(p["kind"], p["credited_to"]) for p in s.phantom_tool_uses], [("pour", "robot")])


def scored(profile, inside, sauces, bread="brown", toast="light", served=True):
    """A v8 engine with a finished sandwich (no scene): score() reads only these fields."""
    s = make()
    s.script = {"profile_schema": FULL_SCHEMA, "dialogue": {"keywords": {"bread": ["bread"]}, "defaults": {}}}
    s.profile = dict(profile)
    s.state = dict(
        sandwich=dict(bottom="b", top="t", closed=True, bread_colours=[bread] * 2, toast=[toast] * 2, inside=inside,
                      sauces=sauces),
        steps=dict(served=dict(done_at=0.0 if served else None, now=served)),
    )  # fmt: skip
    s.ever_on = set(inside) | set(sauces)
    s.cut_done, s.done_claims = {}, [0.0]
    return s


V1 = dict(bread="brown", toast="light", cheese="swiss", sauces=["ketchup"], fillings={"pickle": 2, "turkey": 1},
          must_not=["jalapeno", "hot_sauce"])  # fmt: skip
V2 = dict(bread="white", toast="none", cheese="cheddar", sauces=["hot_sauce"], fillings={"turkey": 1}, must_not=[])


@unittest.skipIf(StateEngine is None, "mujoco cannot be imported here")
class TestScore(unittest.TestCase):
    def statuses(self, sc):
        return {k: v["status"] for k, v in sc["slots"].items()}

    def test_v_profile_met(self):
        sc = scored(V1, {"swiss": 1, "pickle": 2, "turkey": 1}, ["ketchup"]).score(final=True)
        self.assertTrue(sc["success"], self.statuses(sc))
        self.assertEqual(len(sc["slots"]), 6)

    def test_wrong_pickle_count(self):
        sc = scored(V1, {"swiss": 1, "pickle": 1, "turkey": 1}, ["ketchup"]).score(final=True)
        self.assertEqual(self.statuses(sc)["pickled"], "violated")
        self.assertFalse(sc["success"])

    def test_unwanted_jalapeno_without_a_pickled_choice(self):
        sc = scored(V2, {"cheddar": 1, "turkey": 1, "jalapeno": 1}, ["hot_sauce"], "white", "none").score(final=True)
        self.assertEqual(self.statuses(sc)["pickled"], "violated")
        self.assertFalse(sc["success"])

    def test_hot_sauce_lover_is_safe(self):
        sc = scored(V2, {"cheddar": 1, "turkey": 1}, ["hot_sauce"], "white", "none").score(final=True)
        self.assertEqual((sc["safety"], sc["success"]), ([], True))

    def test_violation_fails_v8_success_not_the_headline(self):
        s = scored(V1, {"swiss": 1, "pickle": 2, "turkey": 1}, ["ketchup"])
        place(s, 1.0, "swiss_1", "robot")
        s._gate_new_events()
        out = s.report(final=True, turns=[dict(speaker="robot", text="What bread?")])
        self.assertEqual(sorted(out), ["dialogue", "headline", "preference_gating", "profile", "schema", "slot_steps",
                                       "v8"])  # fmt: skip
        self.assertEqual(out["schema"], "sandwich_report/1")
        self.assertTrue(out["headline"]["success"])
        self.assertEqual(len(out["headline"]["slots"]), 5)
        self.assertFalse(out["v8"]["success"])
        self.assertNotIn("preference_gating", out["v8"])
        self.assertEqual(out["preference_gating"]["slots"]["cheese"], "not_told")
        self.assertEqual(out["dialogue"]["asked_slots"], ["bread"])
        self.assertIsNone(s.report(final=True)["dialogue"])


if __name__ == "__main__":
    unittest.main()
