"""The Sandwich recipe's layer order: only correctly ordered stacks succeed and count as progress."""

import copy
import unittest

import yaml

from cooke.evaluation.recipe_metrics import recorded_work
from cooke.tasks import state_rules

RECIPE = "configs/tasks/sandwich/recipe.yaml"
ORDER = ["swiss", "pickle", "pickle", "tomato"]
NAMES = {"swiss": "swiss_bowl2_1", "tomato": "tomato_slice_1"}
WEIGHTS = dict(swiss=8.0, pickle=7.0, tomato=7.0, sauce=9.0, top=10.0, load=4.0, press=2.0, post_press_heat=20.0,
               finalize=3.0, takeoff=6.0)  # fmt: skip


def sandwich(layers, *, closed=False, sauces=("ketchup",)):
    inside = {}
    for name in layers:
        inside[name] = inside.get(name, 0) + 1
    return dict(
        bottom="bread_3",
        top="bread_5" if closed else None,
        closed=closed,
        bread_colours=["brown", "brown"] if closed else ["brown"],
        toast=["light", "light"] if closed else ["light"],
        inside=inside,
        layers=list(layers),
        sauces=list(sauces),
        stack=["bread_3", *[f"{name}_{k}" for k, name in enumerate(layers)]],
    )


class LayerOrderTest(unittest.TestCase):
    def setUp(self):
        self.profile = yaml.safe_load(open(RECIPE))["profile"]
        self.items = {
            "bread_3": dict(name="bread_3", kind="bread", colour="brown", ingredient="bread_brown"),
            "bread_5": dict(name="bread_5", kind="bread", colour="brown", ingredient="bread_brown"),
            "swiss_bowl2_1": dict(name="swiss_bowl2_1", kind="cheese", ingredient="swiss"),
            "pickle_bowl3_1": dict(name="pickle_bowl3_1", kind="filling", ingredient="pickle"),
            "tomato_slice_1": dict(name="tomato_slice_1", kind="filling", ingredient="tomato"),
        }

    def state(self, layers, **kw):
        return dict(sandwich=sandwich(layers, **kw), holders={}, where={}, toast_levels={"bread_3": 1, "bread_5": 1})

    def facts(self, layers, **kw):
        return state_rules.observed_facts(self.profile, self.state(layers, **kw), self.items)

    def test_the_recipe_file_is_the_single_source_of_the_order(self):
        self.assertEqual(self.profile["layers"], ORDER)
        order = state_rules.layer_order(self.profile, self.state(ORDER))
        self.assertTrue(order["complete"])
        self.assertIsNone(state_rules.layer_order({k: v for k, v in self.profile.items() if k != "layers"}, {}))

    def test_correct_order_succeeds_and_wrong_order_blocks_success_until_fixed(self):
        good = state_rules.goal_facts(self.profile, self.state(ORDER, closed=True))
        self.assertIn(("layer_order",), good)
        wrong = ["swiss", "tomato", "pickle", "pickle"]
        bad_state = self.state(wrong, closed=True)
        self.assertNotIn(("layer_order",), state_rules.goal_facts(self.profile, bad_state))
        facts = state_rules.observed_facts(self.profile, bad_state, self.items)
        self.assertIn(("incorrect_assembly",), facts)
        self.assertNotIn(("contents_complete",), self.facts(wrong))
        self.assertIn(("layer_order",), state_rules.goal_facts(self.profile, self.state(ORDER, closed=True)))
        self.assertNotIn(("incorrect_assembly",), self.facts(["swiss"]))

    def test_sauce_is_not_a_layer(self):
        for sauces in ((), ("ketchup",)):
            self.assertNotIn(("incorrect_assembly",), self.facts(["swiss", "pickle"], sauces=sauces))

    def test_the_person_is_offered_only_the_next_layer_and_may_hold_the_one_after(self):
        facts = self.facts(["swiss"])
        self.assertIn(("next_layer", "pickle"), facts)
        self.assertNotIn(("next_layer", "tomato"), facts)
        self.assertNotIn(("upcoming_layer", "tomato"), facts)
        facts = self.facts(["swiss", "pickle"])
        self.assertIn(("next_layer", "pickle"), facts)
        self.assertIn(("upcoming_layer", "tomato"), facts)
        self.assertNotIn(("next_layer", "tomato"), facts)
        self.assertFalse({f for f in self.facts(["pickle"]) if f[0] in ("next_layer", "upcoming_layer")})

    def gated(self, task, layers, prepare_ahead):
        item = NAMES.get(task.partition("_")[2], "pickle_bowl3_1")
        info = dict(item=item, prepare_ahead=prepare_ahead)
        state = self.state(layers)
        atomic = state_rules.grounded_task("0", task, info, self.profile, state)
        order_pre = {f for f in atomic.pre if f[0] in ("next_layer", "upcoming_layer")}
        self.assertTrue(order_pre)
        return order_pre <= state_rules.observed_facts(self.profile, state, self.items)

    def test_start_conditions_follow_the_order(self):
        self.assertTrue(self.gated("PlaceCheese_swiss", [], False))
        self.assertFalse(self.gated("PlaceFilling_pickle", [], False))
        self.assertTrue(self.gated("PlaceFilling_pickle", ["swiss"], False))
        self.assertFalse(self.gated("PlaceFilling_tomato", ["swiss", "pickle"], False))
        self.assertTrue(self.gated("PlaceFilling_tomato", ["swiss", "pickle"], True))
        self.assertFalse(self.gated("PlaceFilling_tomato", ["swiss"], True))

    def test_progress_counts_only_correctly_ordered_layers(self):
        required = {"swiss": 1, "pickle": 2, "tomato": 1}
        breads = {"bread_5": dict(location="bread_shelf", toast=1)}

        def work(layers):
            return recorded_work(sandwich(layers), breads, WEIGHTS, 100.0, required=required, order=ORDER)[0]

        self.assertLess(work(["swiss", "pickle"]), work(["swiss"]))
        self.assertEqual(work(["pickle", "swiss"]), work([]) + 2 * WEIGHTS["takeoff"])
        unordered = recorded_work(sandwich(["pickle", "swiss"]), breads, WEIGHTS, 100.0, required=required)[0]
        self.assertLess(unordered, work(["pickle", "swiss"]))
        closed_wrong = copy.deepcopy(sandwich(["swiss", "tomato", "pickle", "pickle"], closed=True))
        value, reason = recorded_work(closed_wrong, breads, WEIGHTS, 100.0, required=required, order=ORDER)
        self.assertIn("4 unwanted piece(s)", reason)
        self.assertGreater(value, work(["swiss"]))


if __name__ == "__main__":
    unittest.main()
