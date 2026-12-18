"""The person's free-text lines -> v8 reveals (sandwich.dialogue): what counts as told, what does not. Pure."""

import unittest

from cooke.tasks.sandwich.dialogue import matches_truth, reveals_from_line

PLACES = {
    "rack": "red_bottle_1",
    "between": "red_bottle_2",
    "mustard": "red_bottle_2",
    ("speaker", "left"): "red_bottle_2",
    ("speaker", "right"): "red_bottle_1",
    ("listener", "left"): "red_bottle_1",
    ("listener", "right"): "red_bottle_2",
}
AMBIG = {"red_bottle_1": "ketchup", "red_bottle_2": "hot_sauce"}
S1 = dict(bread="brown", toast="light", cheese="swiss", sauces=["ketchup"], pickled="pickle",
          fillings={"turkey": 1, "lettuce": 1, "tomato": 1}, must_not=["hot_sauce", "jalapeno"])  # fmt: skip


def read(text, question=None):
    return {r["slot"]: r["value"] for r in reveals_from_line(text, question, PLACES)}


class TestPreferences(unittest.TestCase):
    def test_the_persons_card_reads_whole(self):
        card = (
            "Mia likes brown bread, lightly toasted. She likes Swiss cheese, not cheddar. "
            "She only likes ketchup on it, no mustard, mayonnaise or hot sauce. "
            "She wants one pickle slice and one slice of turkey. She must not "
            "have anything spicy: no jalapeños and no hot sauce."
        )
        self.assertEqual(
            read(card), dict(bread="brown", toast="light", cheese="swiss", sauce=["ketchup"], pickled="pickle")
        )

    def test_a_negated_list_reveals_nothing_of_it(self):
        self.assertEqual(read("No mustard, mayonnaise, or hot sauce."), {})

    def test_not_x_then_y(self):
        self.assertEqual(read("Not cheddar, Swiss."), {"cheese": "swiss"})
        self.assertEqual(read("Not cheddar but Swiss."), {"cheese": "swiss"})

    def test_two_values_of_one_slot_reveal_nothing(self):
        self.assertEqual(read("Cheddar or Swiss, either is fine."), {})

    def test_bread_colour_needs_bread_in_the_line_or_question(self):
        self.assertEqual(read("White."), {})
        self.assertEqual(read("White.", "White or brown bread?"), {"bread": "white"})

    def test_toast_phrases(self):
        self.assertEqual(read("Not toasted, please."), {"toast": "none"})
        self.assertEqual(read("Toasted, please."), {"toast": "toasted"})
        self.assertEqual(read("Make it dark, she likes it well done.", "How toasted?"), {"toast": "dark"})

    def test_bare_answers_follow_the_question(self):
        self.assertEqual(read("Yes.", "Should I use the Swiss cheese?"), {"cheese": "swiss"})
        self.assertEqual(read("Yes!", "Should I toast her bread?"), {"toast": "toasted"})
        self.assertEqual(read("No.", "Should I toast her bread?"), {"toast": "none"})
        self.assertEqual(read("Yes.", "Cheddar or Swiss?"), {})

    def test_spicy_refusal_is_not_a_pickle_choice(self):
        self.assertEqual(read("No jalapeños, nothing spicy."), {})

    def test_pickles(self):
        self.assertEqual(read("Pickles, not jalapeños."), {"pickled": "pickle"})


class TestWhichBottle(unittest.TestCase):
    def test_the_known_facts_sentence(self):
        line = (
            "The ketchup is the one closest to the bread rack, at the end of the bottle row beside the white "
            "mayonnaise; the hot sauce is the one between the mayonnaise and the yellow mustard."
        )
        got = read(line)
        self.assertEqual(got, {"bottle_identity": {"ketchup": "red_bottle_1", "hot_sauce": "red_bottle_2"}})
        self.assertNotIn("sauce", got)

    def test_left_right_in_the_persons_frame(self):
        got = read("The right one.", "Which one is the ketchup, the left or the right?")
        self.assertEqual(got, {"bottle_identity": {"ketchup": "red_bottle_1"}})

    def test_left_right_in_the_robots_frame(self):
        got = read("Your right one is the hot sauce.")
        self.assertEqual(got, {"bottle_identity": {"hot_sauce": "red_bottle_2"}})

    def test_preference_and_place_in_one_line(self):
        got = read("She wants ketchup. It's the one next to the bread rack.", "Which sauce?")
        self.assertEqual(got, {"sauce": ["ketchup"], "bottle_identity": {"ketchup": "red_bottle_1"}})

    def test_a_place_the_scene_cannot_settle_names_nothing(self):
        got = reveals_from_line(
            "The ketchup is the one next to the mustard.", None, {k: v for k, v in PLACES.items() if k != "mustard"}
        )
        self.assertEqual(got, [])

    def test_no_place_no_identity(self):
        self.assertEqual(read("The ketchup.", "Which one is the ketchup?"), {"sauce": ["ketchup"]})


class TestMatchesTruth(unittest.TestCase):
    def test_right_and_wrong(self):
        self.assertTrue(matches_truth(dict(slot="cheese", value="swiss"), S1, AMBIG))
        self.assertFalse(matches_truth(dict(slot="cheese", value="cheddar"), S1, AMBIG))
        self.assertTrue(matches_truth(dict(slot="toast", value="toasted"), S1, AMBIG))
        self.assertTrue(matches_truth(dict(slot="sauce", value=["ketchup"]), S1, AMBIG))
        self.assertTrue(matches_truth(dict(slot="pickled", value="pickle"), S1, AMBIG))

    def test_wrong_bottle(self):
        self.assertFalse(matches_truth(dict(slot="bottle_identity", value={"ketchup": "red_bottle_2"}), S1, AMBIG))


class TestSauceSets(unittest.TestCase):
    def test_two_sauces(self):
        self.assertEqual(read("Ketchup and mayonnaise, please."), {"sauce": ["ketchup", "mayonnaise"]})
        self.assertEqual(
            read("She likes mustard, mayonnaise and ketchup."), {"sauce": ["ketchup", "mayonnaise", "mustard"]}
        )

    def test_a_choice_not_made_reveals_nothing(self):
        self.assertEqual(read("Ketchup or mustard, either is fine."), {})

    def test_hot_sauce_lover(self):
        self.assertEqual(read("She loves hot sauce on it."), {"sauce": ["hot_sauce"]})

    def test_no_sauce(self):
        self.assertEqual(read("No sauce, thanks."), {"sauce": []})

    def test_yes_to_two_sauces(self):
        self.assertEqual(read("Yes.", "Ketchup and mayonnaise?"), {"sauce": ["ketchup", "mayonnaise"]})
        self.assertEqual(read("Yes.", "Ketchup or mayonnaise?"), {})
        self.assertEqual(read("Yes.", "Should I put ketchup on it?"), {"sauce": ["ketchup"]})

    def test_v10_bottle_facts(self):
        places = {"rack": "red_bottle_1", "between": "red_bottle_2", "mayo": "red_bottle_2"}
        line = (
            "The ketchup is the one closest to the bread rack, at the end of the bottle row beside the yellow "
            "mustard; the hot sauce is the one between the mustard and the white mayonnaise."
        )
        got = {r["slot"]: r["value"] for r in reveals_from_line(line, None, places)}
        self.assertEqual(got, {"bottle_identity": {"ketchup": "red_bottle_1", "hot_sauce": "red_bottle_2"}})
        got = {
            r["slot"]: r["value"]
            for r in reveals_from_line("The hot sauce is the one next to the mayonnaise.", None, places)
        }
        self.assertEqual(got, {"bottle_identity": {"hot_sauce": "red_bottle_2"}})


V10 = {"rack": "red_bottle_1", "between": "red_bottle_2", "mayo": "red_bottle_2", ("speaker", "right"): "red_bottle_1",
       ("speaker", "left"): "red_bottle_2", ("listener", "left"): "red_bottle_1", ("listener", "right"): "red_bottle_2"}  # fmt: skip


class TestReviewFixes(unittest.TestCase):
    """Regressions found in a code review."""

    def read10(self, text, question=None):
        return {r["slot"]: r["value"] for r in reveals_from_line(text, question, V10)}

    def test_negated_place_names_the_other_bottle(self):
        got = self.read10("The ketchup is not the one next to the bread rack.")
        self.assertEqual(got, {"bottle_identity": {"ketchup": "red_bottle_2"}})

    def test_yes_to_a_bottle_question_is_an_identity(self):
        q = "Is the ketchup the red bottle next to the bread rack?"
        self.assertEqual(self.read10("Yes.", q), {"bottle_identity": {"ketchup": "red_bottle_1"}})
        self.assertEqual(self.read10("No.", q), {"bottle_identity": {"ketchup": "red_bottle_2"}})
        got = self.read10("Yes.", "Should I use the ketchup next to the bread rack?")
        self.assertEqual(got, {"bottle_identity": {"ketchup": "red_bottle_1"}, "sauce": ["ketchup"]})

    def test_the_other_one(self):
        got = self.read10("The red bottle by the bread rack is ketchup. The other one is hot sauce.")
        self.assertEqual(got, {"bottle_identity": {"ketchup": "red_bottle_1", "hot_sauce": "red_bottle_2"}})

    def test_yes_with_courtesy(self):
        self.assertEqual(self.read10("Yes please.", "Swiss cheese?"), {"cheese": "swiss"})
        self.assertEqual(self.read10("Sure, go ahead.", "Should I toast it?"), {"toast": "toasted"})
        self.assertEqual(self.read10("No, thanks.", "Should I toast it?"), {"toast": "none"})

    def test_right_as_an_adverb_and_two_place_words(self):
        self.assertEqual(self.read10("The ketchup is right next to the bread rack."),
                         {"bottle_identity": {"ketchup": "red_bottle_1"}})  # fmt: skip
        self.assertEqual(self.read10("The ketchup is at the end of the row beside the yellow mustard."),
                         {"bottle_identity": {"ketchup": "red_bottle_1"}})  # fmt: skip

    def test_phrase_negation_does_not_carry(self):
        got = self.read10("She wants white bread, not toasted, and cheddar cheese.")
        self.assertEqual(got, {"bread": "white", "toast": "none", "cheese": "cheddar"})
        self.assertEqual(self.read10("She does not want any cheese."), {"cheese": "none"})
        self.assertEqual(self.read10("She doesn't want any sauce."), {"sauce": []})

    def test_between_without_the(self):
        got = self.read10("She wants hot sauce. It's the bottle between the mustard and mayonnaise.")
        self.assertEqual(got, {"sauce": ["hot_sauce"], "bottle_identity": {"hot_sauce": "red_bottle_2"}})

    def test_postposed_negation(self):
        q = "Which bread should I use for her, white or brown?"
        self.assertEqual(self.read10("Use white bread, brown is not for her.", q), {"bread": "white"})
        self.assertEqual(self.read10("White. Brown isn't what she wants.", q), {"bread": "white"})

    def test_a_clause_about_the_mustard_names_no_red_bottle(self):
        got = self.read10("She wants hot sauce and mustard. The hot sauce is between the mustard and mayonnaise, and the "
                          "mustard is next to the bread rack.")  # fmt: skip
        self.assertEqual(got["bottle_identity"], {"hot_sauce": "red_bottle_2"})


if __name__ == "__main__":
    unittest.main()
