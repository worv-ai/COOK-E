"""Regression cases for executor/recipe disagreement; no geometric mock-success."""

import unittest
from cooke.tasks.state_base import StateBase


class RecipeOutcomeTest(unittest.TestCase):
    def setUp(self):
        self.e = object.__new__(StateBase)
        self.e.profile = dict(
            bread="brown", toast="light", cheese="swiss", sauces=["ketchup"], fillings={"pickle": 2, "turkey": 1}
        )
        self.e.items = [
            dict(name="bread", kind="bread", colour="brown"),
            dict(name="cheese", kind="cheese", ingredient="swiss"),
            dict(name="pickle", kind="filling", ingredient="pickle"),
        ]
        self.e.containers = {"board": [dict(name="board_object", label="Human board")]}
        self.e.state = dict(
            sandwich=dict(
                bottom="bread",
                top=None,
                stack=["bread"],
                bread_colours=["brown"],
                toast=["light"],
                inside={},
                sauces=[],
            ),
            holders={},
            where={},
            toaster={},
            toast_levels={"bread": 1},
            cut={},
        )

    def check(self, task, info):
        return self.e.task_evaluation(task, info).satisfied

    def test_nearby_but_engine_excluded_food_fails(self):
        self.assertFalse(self.check("PlaceCheese_swiss", dict(item="cheese", on="bread")))
        self.e.state["sandwich"]["stack"].append("cheese")
        self.e.state["sandwich"]["inside"]["swiss"] = 1
        self.assertTrue(self.check("PlaceCheese_swiss", dict(item="cheese", on="bread")))

    def test_first_pickle_can_succeed_without_second_but_excess_fails(self):
        sw = self.e.state["sandwich"]
        sw["stack"].append("pickle")
        for count, expected in [(1, True), (2, True), (3, False)]:
            sw["inside"]["pickle"] = count
            self.assertEqual(self.check("PlaceFilling_pickle", dict(item="pickle", on="bread")), expected)

    def test_supported_moving_contents_do_not_complete_atomic_placement(self):
        from cooke.tasks import state_rules

        sw = self.e.state["sandwich"]
        sw.update(stack=["bread", "cheese"], inside={"swiss": 1}, settled_stack=[])
        self.assertEqual(
            state_rules.remaining_quantity(self.e.profile, self.e.state, self.e.items, "PlaceCheese_swiss"), 0
        )
        self.assertFalse(self.check("PlaceCheese_swiss", dict(item="cheese", on="bread")))
        self.assertFalse(self.check("TakeToastOut", dict(item="bread", on="plate")))
        sw["settled_stack"] = ["bread", "cheese"]
        self.assertTrue(self.check("PlaceCheese_swiss", dict(item="cheese", on="bread")))
        self.assertTrue(self.check("TakeToastOut", dict(item="bread", on="plate")))

    def test_raw_bread_is_not_order_correct_placement(self):
        self.assertTrue(self.check("TakeToastOut", dict(item="bread", on="plate")))
        self.e.state["sandwich"]["toast"] = ["none"]
        self.e.state["toast_levels"]["bread"] = 0
        self.assertFalse(self.check("TakeToastOut", dict(item="bread", on="plate")))

    def test_sauce_uses_engine_not_bottle_home(self):
        self.assertFalse(self.check("SqueezeSauce_ketchup", dict(item="bottle")))
        self.e.state["sandwich"]["sauces"] = ["ketchup"]
        self.assertTrue(self.check("SqueezeSauce_ketchup", dict(item="bottle")))
        self.e.state["holders"]["bottle"] = ["person", "right"]
        self.assertTrue(self.check("SqueezeSauce_ketchup", dict(item="bottle")))
        self.assertFalse(self.check("SqueezeSauce_hot_sauce", dict(item="bottle")))

    def test_held_food_is_not_placed(self):
        self.e.state["holders"]["bread"] = ["person", "left"]
        self.assertFalse(self.check("TakeToastOut", dict(item="bread", on="plate")))

    def test_board_object_name_is_not_display_label(self):
        self.e.state["where"]["tomato"] = "board:Human board"
        self.assertTrue(self.check("PlaceTomatoOnBoard", dict(item="tomato", on="board_object")))
        self.e.state["where"]["tomato"] = "table"
        self.assertFalse(self.check("PlaceTomatoOnBoard", dict(item="tomato", on="board_object")))

    def test_heating_and_cut_are_observed_not_commanded(self):
        self.assertFalse(self.check("PressToasterLever", dict(half="a")))
        self.e.state["toaster"] = {"toaster/a": dict(toasting=True)}
        self.assertTrue(self.check("PressToasterLever", dict(half="a")))
        self.assertFalse(self.check("PressToasterLever", dict(half="b")))
        self.e.state["cut"]["tomato"] = 0.0
        self.assertTrue(self.check("CutTomato", dict(item="tomato")))
