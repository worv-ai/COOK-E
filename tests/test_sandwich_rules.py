"""Unit tests for the pure v8 sandwich rules (no MuJoCo): preference gating, which-bottle knowledge, tool-occupancy
crediting, knowledge over time and the pickled choice.

The engine class :class:`StateEngine` plumbs physics events into these functions; the functions hold the
decisions, so testing them covers the v8 behaviour (ask-before-act, who-cut, which-bottle) without building a scene.
"""

import unittest

from cooke.tasks.sandwich.rules import (
    check_reveal_value,
    contradicts,
    credit_actor_over_window,
    gate_plan,
    gate_violation,
    identity_mismatches,
    known_bottles,
    matches_truth,
    merge_sauce,
    normalize_bottle_identity,
    revealed_asof,
    update_pourer,
    wanted_pickled,
    wanted_pickled_counts,
)

NO_REVEAL = {
    "bread": None, "toast": None, "sauce": None, "bottle_identity": None, "bottle_set": None, "cheese": None,
    "pickled": None,
}  # fmt: skip
BOTTLE_SET = ["hot_sauce", "ketchup"]
AMBIG = {"red_bottle_1": "ketchup", "red_bottle_2": "hot_sauce"}
SCHEMA = {
    "bread": {"values": ["white", "brown"]},
    "toast": {"values": ["none", "light", "medium", "dark"]},
    "cheese": {"values": ["cheddar", "swiss", "none"]},
    "sauces": {"subset_of": ["ketchup", "mustard", "mayonnaise", "hot_sauce"]},
}


class TestCreditActorOverWindow(unittest.TestCase):
    def test_majority_holder_wins(self):
        w = [(0.0, None), (1.0, "person"), (1.5, "person"), (1.9, "robot")]
        self.assertEqual(credit_actor_over_window(w, 2.0, 2.0), "person")

    def test_nobody_holding_is_none(self):
        self.assertIsNone(credit_actor_over_window([(0.0, None), (0.1, None)], 1.0, 2.0))

    def test_holds_outside_window_ignored(self):
        self.assertEqual(credit_actor_over_window([(0.0, "robot"), (5.0, "person")], 5.2, 2.0), "person")

    def test_holds_after_the_cut_ignored(self):
        self.assertEqual(
            credit_actor_over_window([(1.0, "person"), (3.0, "robot"), (3.1, "robot")], 2.0, 2.0), "person"
        )

    def test_tie_breaks_to_most_recent(self):
        self.assertEqual(credit_actor_over_window([(4.0, "robot"), (4.9, "person")], 5.0, 2.0), "person")


class TestUpdatePourer(unittest.TestCase):
    def test_holder_while_beads_grow_pours(self):
        self.assertEqual(update_pourer(None, "robot", True), "robot")

    def test_taking_a_bottle_that_stopped_pouring_changes_nothing(self):
        self.assertEqual(update_pourer("robot", "person", False), "robot")

    def test_left_tipped_keeps_pouring_for_whoever_tipped_it(self):
        self.assertEqual(update_pourer("robot", None, True), "robot")

    def test_beads_with_nobody_ever_holding(self):
        self.assertIsNone(update_pourer(None, None, True))


class TestBottleIdentity(unittest.TestCase):
    def test_normalize_sauce_to_bottle(self):
        self.assertEqual(normalize_bottle_identity({"ketchup": "red_bottle_1"}, AMBIG), {"red_bottle_1": "ketchup"})

    def test_normalize_bottle_to_sauce(self):
        self.assertEqual(normalize_bottle_identity({"red_bottle_2": "hot_sauce"}, AMBIG), {"red_bottle_2": "hot_sauce"})

    def test_normalize_drops_distinct_bottles(self):
        self.assertEqual(normalize_bottle_identity({"mustard": "mustard_2"}, AMBIG), {})

    def test_elimination_gives_the_other_bottle(self):
        self.assertEqual(known_bottles({"red_bottle_1": "ketchup"}, AMBIG, BOTTLE_SET),
                         {"red_bottle_1": "ketchup", "red_bottle_2": "hot_sauce"})  # fmt: skip

    def test_no_elimination_without_the_bottle_set(self):
        self.assertEqual(known_bottles({"red_bottle_1": "ketchup"}, AMBIG), {"red_bottle_1": "ketchup"})

    def test_nothing_known_without_a_reveal(self):
        self.assertEqual(known_bottles({}, AMBIG), {})

    def test_mismatch_detected(self):
        self.assertEqual(identity_mismatches({"red_bottle_1": "hot_sauce"}, AMBIG), ["red_bottle_1"])


class TestRevealedAsOf(unittest.TestCase):
    LOG = [(2.0, "sauce", "ketchup"), (5.0, "bottle_identity", {"red_bottle_1": "ketchup"}), (7.0, "sauce", "mustard")]

    def test_before_any_reveal(self):
        self.assertIsNone(revealed_asof(self.LOG, 1.0)["sauce"])

    def test_latest_value_at_time(self):
        self.assertEqual(revealed_asof(self.LOG, 6.0)["sauce"], ["ketchup"])
        self.assertEqual(revealed_asof(self.LOG, 8.0)["sauce"], ["ketchup", "mustard"])

    def test_identity_only_after_its_reveal(self):
        self.assertIsNone(revealed_asof(self.LOG, 4.0)["bottle_identity"])
        self.assertEqual(revealed_asof(self.LOG, 5.0)["bottle_identity"], {"red_bottle_1": "ketchup"})

    def test_identity_reveals_accumulate(self):
        log = [
            (1.0, "bottle_identity", {"red_bottle_1": "ketchup"}),
            (2.0, "bottle_identity", {"red_bottle_2": "hot_sauce"}),
        ]
        self.assertEqual(
            revealed_asof(log, 3.0)["bottle_identity"], {"red_bottle_1": "ketchup", "red_bottle_2": "hot_sauce"}
        )


class TestCheckRevealValue(unittest.TestCase):
    def test_canonical_sauce(self):
        self.assertEqual(check_reveal_value("sauce", ["ketchup"], SCHEMA, AMBIG), ["ketchup"])
        self.assertEqual(check_reveal_value("sauce", "ketchup", SCHEMA, AMBIG), ["ketchup"])

    def test_bad_value_raises(self):
        with self.assertRaises(ValueError):
            check_reveal_value("bread", "rye", SCHEMA, AMBIG)

    def test_unknown_slot_raises(self):
        with self.assertRaises(ValueError):
            check_reveal_value("nonsense", "x", SCHEMA, AMBIG)

    def test_identity_naming_no_bottle_raises(self):
        with self.assertRaises(ValueError):
            check_reveal_value("bottle_identity", {"ketchup": "mustard_2"}, SCHEMA, AMBIG)

    def test_bottle_set_must_be_what_the_bottles_hold(self):
        self.assertEqual(check_reveal_value("bottle_set", ["ketchup", "hot_sauce"], SCHEMA, AMBIG), BOTTLE_SET)
        with self.assertRaises(ValueError):
            check_reveal_value("bottle_set", ["ketchup", "mustard"], SCHEMA, AMBIG)

    def test_identity_canonical(self):
        self.assertEqual(check_reveal_value("bottle_identity", {"ketchup": "red_bottle_1"}, SCHEMA, AMBIG),
                         {"red_bottle_1": "ketchup"})  # fmt: skip


class TestGateViolation(unittest.TestCase):
    def test_robot_acts_before_reveal_is_not_told(self):
        self.assertEqual(gate_violation("bread", "robot", NO_REVEAL), "not_told")

    def test_person_and_nobody_are_never_gated(self):
        self.assertIsNone(gate_violation("bread", "person", NO_REVEAL))
        self.assertIsNone(gate_violation("bread", None, NO_REVEAL))

    def test_robot_acts_after_reveal_is_allowed(self):
        self.assertIsNone(gate_violation("bread", "robot", {**NO_REVEAL, "bread": "brown"}))

    def test_person_resolved_slot_is_allowed(self):
        self.assertIsNone(gate_violation("cheese", "robot", NO_REVEAL, {"cheese"}))

    def test_sauce_without_type_is_not_told(self):
        reason = gate_violation("sauce", "robot", NO_REVEAL, bottle="red_bottle_1", ambiguous=AMBIG)
        self.assertEqual(reason, "not_told")

    def test_sauce_type_only_on_identical_bottle_is_guessed(self):
        rev = {**NO_REVEAL, "sauce": "ketchup"}
        self.assertEqual(
            gate_violation("sauce", "robot", rev, bottle="red_bottle_1", ambiguous=AMBIG), "guessed_bottle"
        )

    def test_identity_of_that_bottle_allows(self):
        rev = {**NO_REVEAL, "sauce": "ketchup", "bottle_identity": {"red_bottle_1": "ketchup"}}
        self.assertIsNone(gate_violation("sauce", "robot", rev, bottle="red_bottle_1", ambiguous=AMBIG))

    def test_identity_of_the_other_bottle_allows_by_elimination(self):
        rev = {
            **NO_REVEAL,
            "sauce": "ketchup",
            "bottle_identity": {"red_bottle_2": "hot_sauce"},
            "bottle_set": BOTTLE_SET,
        }
        self.assertIsNone(gate_violation("sauce", "robot", rev, bottle="red_bottle_1", ambiguous=AMBIG))

    def test_other_bottle_without_the_set_is_still_a_guess(self):
        rev = {**NO_REVEAL, "sauce": "ketchup", "bottle_identity": {"red_bottle_2": "hot_sauce"}}
        self.assertEqual(
            gate_violation("sauce", "robot", rev, bottle="red_bottle_1", ambiguous=AMBIG), "guessed_bottle"
        )

    def test_distinct_bottle_needs_no_identity(self):
        rev = {**NO_REVEAL, "sauce": "mustard"}
        self.assertIsNone(gate_violation("sauce", "robot", rev, bottle="mustard_2", ambiguous=AMBIG))


class TestContradicts(unittest.TestCase):
    def test_knew_swiss_placed_cheddar(self):
        self.assertTrue(contradicts("cheese", "swiss", "cheddar"))

    def test_did_as_told(self):
        self.assertFalse(contradicts("cheese", "swiss", "swiss"))

    def test_toasting_after_no_toast(self):
        self.assertTrue(contradicts("toast", "none", "toast"))
        self.assertFalse(contradicts("toast", "light", "toast"))

    def test_toasted_without_a_level(self):
        self.assertTrue(contradicts("toast", "toasted", "none"))
        self.assertFalse(contradicts("toast", "toasted", "dark"))
        self.assertFalse(contradicts("toast", "toasted", "toast"))
        self.assertEqual(check_reveal_value("toast", "toasted", SCHEMA, AMBIG), "toasted")

    def test_slice_laid_at_another_level(self):
        self.assertTrue(contradicts("toast", "light", "dark"))
        self.assertTrue(contradicts("toast", "light", "none"))
        self.assertFalse(contradicts("toast", "light", "light"))

    def test_poured_the_bottle_it_was_told_is_hot_sauce(self):
        self.assertTrue(contradicts("sauce", "ketchup", "hot_sauce"))


class TestWantedPickled(unittest.TestCase):
    def test_explicit(self):
        self.assertEqual(wanted_pickled({"pickled": "jalapeno"}), "jalapeno")

    def test_derived_from_fillings(self):
        self.assertEqual(wanted_pickled({"fillings": {"pickle": 2, "turkey": 1}}), "pickle")

    def test_none_when_absent(self):
        self.assertEqual(wanted_pickled({"fillings": {"turkey": 1}}), "none")


class TestSauceSet(unittest.TestCase):
    def test_reveal_values(self):
        self.assertEqual(
            check_reveal_value("sauce", ["mayonnaise", "ketchup"], SCHEMA, AMBIG), ["ketchup", "mayonnaise"]
        )
        self.assertEqual(check_reveal_value("sauce", "none", SCHEMA, AMBIG), [])
        self.assertEqual(check_reveal_value("sauce", [], SCHEMA, AMBIG), [])
        self.assertEqual(check_reveal_value("sauce", "hot_sauce", SCHEMA, AMBIG), ["hot_sauce"])
        with self.assertRaises(ValueError):
            check_reveal_value("sauce", ["ketchup", "sriracha"], SCHEMA, AMBIG)

    def test_reveals_accumulate_and_none_resets(self):
        self.assertEqual(merge_sauce(["ketchup"], ["mayonnaise"]), ["ketchup", "mayonnaise"])
        self.assertEqual(merge_sauce(["ketchup"], []), [])
        log = [(1.0, "sauce", ["ketchup"]), (2.0, "sauce", ["mayonnaise"]), (3.0, "sauce", [])]
        self.assertEqual(revealed_asof(log, 2.5)["sauce"], ["ketchup", "mayonnaise"])
        self.assertEqual(revealed_asof(log, 3.5)["sauce"], [])

    def test_contradiction_is_a_sauce_outside_the_told_set(self):
        self.assertFalse(contradicts("sauce", ["ketchup", "mayonnaise"], "mayonnaise"))
        self.assertTrue(contradicts("sauce", ["ketchup", "mayonnaise"], "mustard"))
        self.assertTrue(contradicts("sauce", [], "ketchup"))
        self.assertTrue(contradicts("sauce", ["ketchup"], []))
        self.assertFalse(contradicts("sauce", ["hot_sauce"], "hot_sauce"))

    def test_hot_sauce_lover_pours_the_known_bottle(self):
        rev = {**NO_REVEAL, "sauce": ["hot_sauce"], "bottle_identity": {"red_bottle_2": "hot_sauce"}}
        self.assertIsNone(
            gate_violation("sauce", "robot", rev, bottle="red_bottle_2", ambiguous=AMBIG, value="hot_sauce")
        )

    def test_matches_truth(self):
        two = dict(sauces=["ketchup", "mayonnaise"])
        self.assertTrue(matches_truth(dict(slot="sauce", value=["ketchup", "mayonnaise"]), two, AMBIG))
        self.assertTrue(matches_truth(dict(slot="sauce", value=["ketchup"]), two, AMBIG))
        self.assertFalse(matches_truth(dict(slot="sauce", value=["mustard"]), two, AMBIG))
        self.assertTrue(matches_truth(dict(slot="sauce", value=[]), dict(sauces=[]), AMBIG))
        self.assertTrue(matches_truth(dict(slot="bottle_identity", value={"red_bottle_2": "hot_sauce"}), two, AMBIG))


class TestGuessAfterPersonPour(unittest.TestCase):
    RESOLVED = {"sauce:ketchup", "bottle:red_bottle_1"}

    def test_other_identical_bottle_is_still_a_guess(self):
        rev = {**NO_REVEAL, "sauce": ["ketchup"]}
        reason = gate_violation("sauce", "robot", rev, self.RESOLVED, bottle="red_bottle_2", ambiguous=AMBIG,
                                value="hot_sauce")  # fmt: skip
        self.assertEqual(reason, "guessed_bottle")

    def test_robot_repeats_her_bottle(self):
        reason = gate_violation("sauce", "robot", NO_REVEAL, self.RESOLVED, bottle="red_bottle_1", ambiguous=AMBIG,
                                value="ketchup")  # fmt: skip
        self.assertIsNone(reason)

    def test_another_sauce_she_never_named_is_not_told(self):
        reason = gate_violation("sauce", "robot", NO_REVEAL, self.RESOLVED, bottle="mustard_2", ambiguous=AMBIG,
                                value="mustard")  # fmt: skip
        self.assertEqual(reason, "not_told")


class TestWantedPickledCounts(unittest.TestCase):
    def test_counts_from_fillings(self):
        self.assertEqual(wanted_pickled_counts({"fillings": {"pickle": 2, "turkey": 1}}), {"pickle": 2})

    def test_presence_from_the_pickled_key(self):
        self.assertEqual(wanted_pickled_counts({"pickled": "jalapeno", "fillings": {"turkey": 1}}), {"jalapeno": None})

    def test_none(self):
        self.assertEqual(wanted_pickled_counts({"pickled": "none"}), {})
        self.assertEqual(wanted_pickled_counts({"fillings": {"turkey": 1}}), {})


BOTTLES = {"red_bottle_1": "ketchup", "red_bottle_2": "hot_sauce", "mustard": "mustard", "mayonnaise": "mayonnaise"}
V3 = dict(bread="white", toast="medium", cheese="none", sauces=["ketchup", "mayonnaise"],
          fillings={"turkey": 2, "lettuce": 1}, must_not=["hot_sauce"])  # fmt: skip


def plan(**kw):
    base = dict(bread="white", toast="medium", cheese="none", fillings={"turkey": 2, "lettuce": 1},
                sauce_picks=[dict(sauce="ketchup", bottle="red_bottle_1"), dict(sauce="mayonnaise", bottle="mayonnaise")])  # fmt: skip
    return {**base, **kw}


TOLD_V3 = {
    1: [dict(slot="bread", value="white"), dict(slot="toast", value="medium")],
    2: [dict(slot="sauce", value=["ketchup", "mayonnaise"]), dict(slot="bottle_identity", value={"ketchup": "red_bottle_1"})],
    3: [dict(slot="cheese", value="none"), dict(slot="pickled", value="none")],
}  # fmt: skip


class TestGatePlan(unittest.TestCase):
    def test_informed_plan(self):
        out = gate_plan(plan(), TOLD_V3, V3, BOTTLES, commit_turn=4, schema=SCHEMA)
        self.assertTrue(out["informed_all"], out["violations"])
        self.assertEqual(out["contradictions"], [])
        self.assertEqual({k: v["status"] for k, v in out["slots"].items()},
                         dict(bread="informed", toast="informed", cheese="informed", pickled="informed", sauce="informed"))  # fmt: skip
        self.assertEqual(out["wanted_sauces_told"], {"ketchup": True, "mayonnaise": True})
        self.assertEqual(out["guessed_bottle"], [])

    def test_nothing_told(self):
        out = gate_plan(plan(), {}, V3, BOTTLES, commit_turn=4)
        self.assertEqual(sorted((v["slot"], v["reason"]) for v in out["violations"]),
                         [("bread", "not_told"), ("cheese", "not_told"), ("pickled", "not_told"), ("sauce", "not_told"),
                          ("sauce", "not_told"), ("toast", "not_told")])  # fmt: skip

    def test_told_after_the_commit_does_not_count(self):
        out = gate_plan(plan(), TOLD_V3, V3, BOTTLES, commit_turn=2)
        self.assertEqual(out["slots"]["cheese"]["status"], "not_told")
        self.assertEqual(out["slots"]["sauce"]["status"], "informed")

    def test_guessed_bottle(self):
        told = {1: [dict(slot="sauce", value=["ketchup", "mayonnaise"])]}
        out = gate_plan(plan(), told, V3, BOTTLES, commit_turn=2)
        self.assertEqual(out["guessed_bottle"], ["red_bottle_1"])
        self.assertEqual(out["slots"]["sauce"]["status"], "guessed_bottle")

    def test_elimination_from_the_scene_note(self):
        told = {0: [dict(slot="bottle_set", value=["ketchup", "hot_sauce"])],
                1: [dict(slot="sauce", value=["ketchup", "mayonnaise"]), dict(slot="bottle_identity", value={"hot_sauce": "red_bottle_2"})]}  # fmt: skip
        out = gate_plan(plan(), told, V3, BOTTLES, commit_turn=2)
        self.assertEqual(out["guessed_bottle"], [])

    def test_contradiction_knew_it_was_hot_sauce(self):
        p = plan(sauce_picks=[dict(sauce="ketchup", bottle="red_bottle_2")])
        told = {0: [dict(slot="bottle_set", value=["ketchup", "hot_sauce"])], **TOLD_V3}
        out = gate_plan(p, told, V3, BOTTLES, commit_turn=4)
        self.assertEqual(out["violations"], [])
        self.assertEqual([(c["slot"], c["did"]) for c in out["contradictions"]], [("sauce", "hot_sauce")])

    def test_contradiction_on_a_slot(self):
        out = gate_plan(plan(bread="brown"), TOLD_V3, V3, BOTTLES, commit_turn=4)
        self.assertEqual(
            [(c["slot"], c["told"], c["did"]) for c in out["contradictions"]], [("bread", "white", "brown")]
        )

    def test_no_sauce_plan_is_a_decision(self):
        out = gate_plan(plan(sauce_picks=[]), {}, V3, BOTTLES)
        self.assertEqual(out["slots"]["sauce"]["status"], "not_told")
        out = gate_plan(plan(sauce_picks=[]), {1: [dict(slot="sauce", value="none")]}, dict(sauces=[]), BOTTLES)
        self.assertEqual((out["slots"]["sauce"]["status"], out["contradictions"]), ("informed", []))

    def test_v7_plan_without_bottles(self):
        p = {k: v for k, v in plan().items() if k != "sauce_picks"}
        p["sauces"] = ["ketchup", "mayonnaise"]
        out = gate_plan(p, TOLD_V3, V3, {}, commit_turn=4)
        self.assertTrue(out["informed_all"])

    def test_reveal_errors_against_the_profile(self):
        out = gate_plan(plan(), {1: [("bread", "brown")]}, V3, BOTTLES, commit_turn=4)
        self.assertEqual([(r["slot"], r["value"]) for r in out["reveal_errors"]], [("bread", "brown")])

    def test_list_log_shape(self):
        out = gate_plan(
            plan(), [(1, "bread", "white"), dict(turn=1, slot="toast", value="medium")], V3, BOTTLES, commit_turn=1
        )
        self.assertEqual(out["slots"]["bread"]["status"], "informed")
        self.assertEqual(out["slots"]["toast"]["status"], "informed")


if __name__ == "__main__":
    unittest.main()
