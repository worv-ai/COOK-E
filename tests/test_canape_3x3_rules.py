"""카나페 3x3: YAML 의존성·자기 세트·관측 부재·최종 goal의 반례 검사."""

import copy
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from cooke.tasks.canape import rules
from cooke.tasks import state_rules

ROOT = Path(__file__).resolve().parents[1]


class CanapeRulesTest(unittest.TestCase):
    def setUp(self):
        env = patch.dict(
            os.environ, COOKE_TASK_DIR=str(ROOT / "tests/fixtures/state_engine/canape_3x3")
        )
        env.start()
        self.addCleanup(env.stop)
        self.doc = state_rules.task_documents()[0]
        self.items = {
            n: dict(name=n, kind="base", ingredient="cracker")
            for n in ["cracker_h_1", "cracker_r_1"]
        }
        self.items.update(
            {n: dict(name=n, kind="topping", ingredient="dill") for n in ["dill_h_1", "dill_r_1"]}
        )
        self.items["piping_bag_h_1"] = dict(
            name="piping_bag_h_1", kind="tool", ingredient="piping_bag"
        )
        self.state = dict(
            holders={},
            where={n: "tray" for n in self.items},
            canape=dict(
                slots={
                    p: dict(base=None, cheese=False, toppings={}, complete=False)
                    for p in self.doc["slots"]
                },
                cheese_on={},
                min_dabs=3,
                nothing_held=True,
            ),
        )

    def facts(self):
        return rules.observed_facts({}, self.state, self.items)

    def atomic(self, task, place, item, actor="person", target="cracker_h_1"):
        return rules.grounded_task(
            actor, task + "_" + place, dict(place=place, item=item, target=target), {}, self.state
        )

    def test_actor_cannot_take_opposite_set(self):
        own = self.atomic("PlaceCracker", "canape_1", "cracker_h_1")
        other = self.atomic("PlaceCracker", "canape_1", "cracker_r_1")
        self.assertTrue(set(own.pre) <= self.facts())
        self.assertFalse(set(other.pre) <= self.facts())
        pair = self.atomic("PlaceCracker", "canape_1", "cracker_r_1", actor="person:other")
        self.assertTrue(set(pair.pre) <= self.facts())

    def test_scheduler_numeric_id_preserves_semantic_actor_ownership(self):
        recipe, facts = rules.recipe_view({}, self.state, self.items, {
            "0": {"PlaceCracker_canape_1": dict(place="canape_1", item="cracker_h_1", actor="person")},
            "1": {"PlaceCracker_canape_2": dict(place="canape_2", item="cracker_r_1", actor="person:other")},
        })
        for task in recipe.tasks.values():
            self.assertTrue(set(task.pre) <= facts)
        self.assertIn("0:PlaceCracker_canape_1", recipe.tasks)
        wrong = rules.grounded_task("0", "PlaceCracker_canape_1", dict(
            place="canape_1", item="cracker_r_1", actor="person"), {}, self.state)
        self.assertFalse(set(wrong.pre) <= facts)

    def test_placed_or_held_item_is_not_a_source(self):
        task = self.atomic("PlaceCracker", "canape_2", "cracker_h_1")
        self.state["where"]["cracker_h_1"] = "serving_plate"
        self.assertFalse(set(task.pre) <= self.facts())
        self.state["where"]["cracker_h_1"] = "tray"
        self.state["holders"]["cracker_h_1"] = ["person", "left"]
        self.assertFalse(set(task.pre) <= self.facts())

    def test_base_slots_are_the_remaining_menu_quota(self):
        self.items["cucumber_h_1"] = dict(name="cucumber_h_1", kind="base", ingredient="cucumber")
        self.state["where"]["cucumber_h_1"] = "bowl:cucumber_h"
        for place in ("canape_1", "canape_2", "canape_3", "canape_4", "canape_5", "canape_6"):
            self.state["canape"]["slots"][place]["base"] = "used_" + place
        for place in ("canape_1", "canape_2", "canape_3"):
            cracker = self.atomic("PlaceCracker", place, "cracker_h_1")
            self.assertFalse(set(cracker.pre) <= self.facts())
        for place in ("canape_4", "canape_5", "canape_6"):
            cucumber = self.atomic("PlaceCucumber", place, "cucumber_h_1")
            self.assertFalse(set(cucumber.pre) <= self.facts())
        self.assertTrue(set(self.atomic("PlaceCracker", "canape_7", "cracker_h_1").pre) <= self.facts())

    def test_base_success_depends_on_menu_plate_not_requested_logical_id(self):
        task = self.atomic("PlaceCracker", "canape_1", "cracker_h_1")
        self.state["canape"]["slots"]["canape_1"]["plate"] = "plate_1"
        self.state["canape"]["slots"]["canape_2"].update(plate="plate_1", base="cracker_h_1")
        self.state["canape"]["plate_base_items"] = {"plate_1": ["cracker_h_1"]}
        self.assertTrue(set(task.success) <= self.facts())
        self.state["canape"]["plate_base_items"] = {"plate_2": ["cracker_h_1"]}
        self.assertFalse(set(task.success) <= self.facts())

    def test_wrong_food_does_not_use_a_menu_instance(self):
        row = self.state["canape"]["slots"]["canape_4"]
        row["base"] = None
        self.state["canape"]["plate_food"] = {"plate_2": ["stray_cracker"]}
        self.assertIn(("slot_free", "canape_4"), self.facts())
        self.assertNotIn(("base_in_slot", None, "canape_4"), self.facts())

    def test_bowl_source_keeps_ownership_and_release_requirements(self):
        for item, bowl in [("cracker_h_1", "sauce_bowl_h_1"), ("cracker_r_1", "sauce_bowl_r_1")]:
            self.state["where"][item] = "bowl:" + bowl
        own = self.atomic("PlaceCracker", "canape_1", "cracker_h_1")
        other = self.atomic("PlaceCracker", "canape_1", "cracker_r_1")
        self.assertTrue(set(own.pre) <= self.facts())
        self.assertFalse(set(other.pre) <= self.facts())
        self.state["holders"]["cracker_h_1"] = ["person", "left"]
        self.assertFalse(set(own.pre) <= self.facts())

    def test_cream_precedes_salmon_and_is_not_needed_for_hamcheese(self):
        salmon = self.state["canape"]["slots"]["canape_1"]
        salmon.update(base="cracker_h_1")
        self.assertNotIn(("next_layer", "canape_1", "salmon"), self.facts())
        salmon["cheese"] = True
        self.assertIn(("next_layer", "canape_1", "salmon"), self.facts())
        ham = self.state["canape"]["slots"]["canape_7"]
        ham.update(base="cracker_h_1")
        self.assertIn(("next_layer", "canape_7", "cheese"), self.facts())
        pipe = self.atomic("PipeCheese", "canape_7", "piping_bag_h_1")
        self.assertFalse(set(pipe.pre) <= self.facts())

    def test_dill_requires_menu_specific_previous_layer(self):
        for slot, ingredient in [("canape_1", "salmon"), ("canape_4", "shrimp")]:
            row = self.state["canape"]["slots"][slot]
            row.update(base="cracker_h_1", cheese=True)
            self.assertNotIn(("next_layer", slot, "dill"), self.facts())
            row["toppings"] = {ingredient: ["protein_h_1"]}
            self.assertIn(("next_layer", slot, "dill"), self.facts())
        ham = self.state["canape"]["slots"]["canape_7"]
        ham.update(base="cracker_h_1", toppings={"cheese": ["cheese_h_1"]})
        self.assertIn(("next_layer", "canape_7", "ham"), self.facts())
        self.assertNotIn(("next_layer", "canape_7", "olive"), self.facts())

    def test_shrimp_needs_cucumber_and_cream_then_unlocks_dill(self):
        self.items["shrimp_h_1"] = dict(
            name="shrimp_h_1", kind="topping", ingredient="shrimp"
        )
        self.state["where"]["shrimp_h_1"] = "bowl:shrimp_h"
        shrimp = self.atomic(
            "PlaceShrimp", "canape_5", "shrimp_h_1", target="cucumber_h_1"
        )
        self.assertFalse(set(shrimp.pre) <= self.facts())
        row = self.state["canape"]["slots"]["canape_5"]
        row.update(base="cucumber_h_1")
        self.assertFalse(set(shrimp.pre) <= self.facts())
        row["cheese"] = True
        self.assertTrue(set(shrimp.pre) <= self.facts())
        self.assertFalse(set(shrimp.success) <= self.facts())
        self.assertNotIn(("next_layer", "canape_5", "dill"), self.facts())
        row["toppings"] = {"shrimp": ["shrimp_h_1"]}
        self.assertTrue(set(shrimp.success) <= self.facts())
        self.assertIn(("next_layer", "canape_5", "dill"), self.facts())

    def test_missing_observation_does_not_create_empty_slots(self):
        self.state.pop("canape")
        self.assertFalse(any(f[0] == "slot_free" for f in self.facts()))
        self.assertIn("slot_free", rules.unknown_predicates(self.state))
        self.state.pop("holders")
        self.state.pop("where")
        self.assertTrue({"released", "source_available"} <= rules.unknown_predicates(self.state))

    def test_goal_requires_all_nine_release_and_safety(self):
        for place, row in self.state["canape"]["slots"].items():
            menu = self.doc["slots"][place]
            plate = next(p for p, spec in self.doc["serving"].items() if spec["menu"] == menu)
            toppings = {
                ingredient: [f"{ingredient}_{place}_{i}" for i in range(count)]
                for ingredient, count in self.doc["canapes"][menu]["toppings"].items()
            }
            row.update(complete=True, kind=menu, plate=plate,
                       base="base_" + place, toppings=toppings)
        goal = set(rules.goal_recipe().goal)
        facts = rules.goal_facts({}, self.state)
        self.assertTrue(goal <= facts)
        extra = self.state["canape"]["slots"]["canape_3"]["toppings"]["salmon"]
        extra.append("salmon_extra")
        self.assertFalse(goal <= rules.goal_facts({}, self.state))
        self.assertNotIn(("complete", "canape_3"), self.facts())
        self.assertEqual(rules.score_slots({}, self.state)["canape_3"]["status"], "undecided")
        extra.pop()
        canape = self.state["canape"]
        canape["plate_food"] = {
            plate: [row["base"] for row in canape["slots"].values() if row["plate"] == plate]
            for plate in self.doc["serving"]
        }
        canape["plate_base_count"] = {plate: 3 for plate in self.doc["serving"]}
        self.assertTrue(goal <= rules.goal_facts({}, self.state))
        canape["plate_food"]["plate_1"].append("extra_cracker")
        self.assertFalse(goal <= rules.goal_facts({}, self.state))
        canape["plate_food"]["plate_1"].pop()
        canape["slots"]["canape_1"]["members"] = ["shared_salmon"]
        canape["slots"]["canape_2"]["members"] = ["shared_salmon"]
        canape["plate_food"]["plate_1"].append("shared_salmon")
        self.assertFalse(goal <= rules.goal_facts({}, self.state))
        canape["slots"]["canape_1"]["members"] = []
        canape["slots"]["canape_2"]["members"] = []
        canape["plate_food"]["plate_1"].pop()
        self.state["canape"]["slots"]["canape_9"]["complete"] = False
        self.assertFalse(goal <= rules.goal_facts({}, self.state))
        self.state["canape"]["slots"]["canape_9"]["complete"] = True
        self.state["canape"]["nothing_held"] = False
        self.assertFalse(goal <= rules.goal_facts({}, self.state))
        self.state["canape"]["nothing_held"] = True
        self.assertFalse(
            goal <= rules.goal_facts({"must_not": ["shrimp"]}, self.state, ever_on=["shrimp"])
        )

    def test_no_fold_board_or_cream_dependency_for_hamcheese(self):
        templates = state_rules.task_documents()[1]["atomics"]
        self.assertNotIn("RollSalmon", templates)
        self.assertFalse(
            any("board" in p or "rolled" in p for row in templates.values() for p in row["pre"])
        )
        changed = copy.deepcopy(self.doc)
        changed["goal"].append("reviewed_marker")
        with patch.object(rules, "_docs", return_value=(changed, state_rules.task_documents()[1])):
            self.assertIn(("reviewed_marker",), rules.goal_recipe().goal)

    def test_report_keeps_cream_and_cheese_slice_count_separate(self):
        row = self.state["canape"]["slots"]["canape_7"]
        row.update(base="cracker_h_1", cheese=False, toppings={"cheese": ["cheese_h_1"], "ham": [], "olive": []})
        report = rules.score_slots({}, self.state, final=True)
        assert report["canape_7"]["got"]["cream_cheese"] is False
        assert report["canape_7"]["got"]["toppings"]["cheese"] == 1


if __name__ == "__main__":
    unittest.main()


def test_every_canape_atomic_has_a_loadable_skill_contract(monkeypatch):
    """A template with an unknown recovery profile breaks HumanTaskExecutor.catalogue for every run."""
    monkeypatch.setenv("COOKE_TASK_DIR", "tests/fixtures/state_engine/canape_3x3_tomato")
    from cooke.tasks import state_rules

    state_rules.task_documents.cache_clear() if hasattr(state_rules.task_documents, "cache_clear") else None
    atomics = state_rules.task_documents()[1]["atomics"]
    assert "PutDownHeld" in atomics
    for task in atomics:
        assert state_rules.skill_contract(task) is not None
