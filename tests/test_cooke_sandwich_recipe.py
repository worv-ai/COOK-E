"""Regressions from the 243794/243811 physical solo failures."""

import unittest
from cooke.human.recipe_policy import choose


class RecipeFailures(unittest.TestCase):
    def setUp(self):
        self.profile = dict(
            bread="brown", toast="light", cheese="swiss", sauces=["ketchup"], fillings={"pickle": 2, "turkey": 1}
        )

    def test_initial_state_loads_bread_when_no_matching_toast_is_available(self):
        cmd, _, error = choose(
            self.profile, {}, {}, {"PlaceBottomBread_brown": "wrong toast level", "ToastBread_brown": ""}
        )
        self.assertIsNone(error)
        self.assertEqual(cmd["task_id"], "ToastBread_brown")

    def test_prepared_bread_outside_toaster_can_be_used(self):
        cmd, _, error = choose(self.profile, {}, {}, {"PlaceBottomBread_brown": ""})
        self.assertIsNone(error)
        self.assertEqual(cmd["task_id"], "PlaceBottomBread_brown")
        sw = dict(
            bottom="bread",
            bread_colours=["brown"],
            toast=["light"],
            inside=dict(swiss=1, pickle=2, turkey=1),
            sauces=["ketchup"],
        )
        cmd, _, error = choose(self.profile, sw, {}, {"CloseSandwich_brown": ""})
        self.assertIsNone(error)
        self.assertEqual(cmd["task_id"], "CloseSandwich_brown")

    def test_popped_top_does_not_close_before_fillings(self):
        sw = dict(bottom="bread_5", bread_colours=["brown"], toast=["light"], inside={}, sauces=[])
        cmd, _, error = choose(
            self.profile,
            sw,
            {"toaster_4/a": dict(popped=True, slices=["bread_3"])},
            {"TakeToastOut": "", "SqueezeSauce_ketchup": ""},
        )
        self.assertIsNone(error)
        self.assertEqual(cmd["task_id"], "SqueezeSauce_ketchup")

    def test_blocked_brown_bread_never_substitutes_white(self):
        sw = dict(
            bottom="bread_5",
            bread_colours=["brown"],
            toast=["light"],
            inside=dict(swiss=1, pickle=2, turkey=1),
            sauces=["ketchup"],
        )
        cmd, _, error = choose(self.profile, sw, {}, {"ToastBread_brown": "failed twice", "CloseSandwich_white": ""})
        self.assertTrue(error)
        self.assertEqual(cmd["type"], "wait")
        self.assertIsNone(cmd["task_id"])

    def test_raw_bottom_and_empty_closed_sandwich_are_not_success(self):
        for sw in [dict(bottom="b", bread_colours=["brown"], toast=["none"]), dict(closed=True)]:
            cmd, _, error = choose(self.profile, sw, {}, {})
            self.assertTrue(error)
            self.assertNotEqual(cmd["type"], "stop")


if __name__ == "__main__":
    unittest.main()
