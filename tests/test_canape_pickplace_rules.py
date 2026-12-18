"""The pick-and-place menu keeps per-canape DAG state and plate-wide success."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

from cooke.tasks.canape import rules as canape_rules
from cooke.tasks import state_rules


TASK_DIR = Path(__file__).resolve().parents[1] / "tests/fixtures/state_engine/canape_3x3_pickplace"


def _doc():
    with patch.dict(os.environ, COOKE_TASK_DIR=str(TASK_DIR)):
        return state_rules.task_documents()[0]


def _facts(state, items):
    with patch.dict(os.environ, COOKE_TASK_DIR=str(TASK_DIR)):
        return canape_rules.observed_facts({}, state, items)


def _goal(state):
    with patch.dict(os.environ, COOKE_TASK_DIR=str(TASK_DIR)):
        return canape_rules.goal_facts({}, state)


def test_menu_dag_opens_only_the_next_layer_for_each_instance():
    doc = _doc()
    assert len(doc["slots"]) == 9
    assert doc["canapes"]["salmon"]["order"] == ["herb_cheese", "salmon", "caperberry"]
    assert doc["canapes"]["shrimp"]["order"] == ["feta", "shrimp", "lemon"]
    assert doc["canapes"]["hamcheese"]["order"] == ["cheese", "ham", "olive"]
    rows = {name: dict(base=None, toppings={}, cheese=False) for name in doc["slots"]}
    state = dict(holders={}, where={}, canape=dict(slots=rows, nothing_held=True))
    assert sum(fact[0] == "slot_free" for fact in _facts(state, {})) == 9
    rows["canape_1"]["base"] = "cracker_h_1"
    rows["canape_2"].update(base="cracker_h_2", toppings={"herb_cheese": ["herb_cheese_h_1"]})
    rows["canape_4"]["base"] = "cucumber_h_1"
    facts = _facts(state, {})
    assert sum(fact[0] == "slot_free" for fact in facts) == 6
    assert ("next_layer", "canape_1", "herb_cheese") in facts
    assert ("next_layer", "canape_2", "salmon") in facts
    assert ("next_layer", "canape_4", "feta") in facts
    assert ("next_layer", "canape_3", "herb_cheese") not in facts
    assert ("next_layer", "canape_2", "caperberry") not in facts


def test_goal_accepts_any_plate_position_but_exact_layers_and_menu_plate():
    doc = _doc()
    serving = {entry["menu"]: plate for plate, entry in doc["serving"].items()}
    slots, plate_food, plate_base_count = {}, {}, {}
    for slot, menu in doc["slots"].items():
        number = int(slot.split("_")[-1])
        recipe = doc["canapes"][menu]
        base = f"{recipe['base']}_h_{number}"
        tops = {layer: [f"{layer}_h_{number}"] for layer in recipe["order"]}
        members = [name for names in tops.values() for name in names]
        plate = serving[menu]
        slots[slot] = dict(kind=menu, plate=plate, base=base,
                           toppings=tops, members=members, complete=True)
        plate_food.setdefault(plate, []).extend([base, *members])
        plate_base_count[plate] = plate_base_count.get(plate, 0) + 1
    state = dict(holders={}, canape=dict(slots=slots, plate_food=plate_food,
                                         plate_base_count=plate_base_count,
                                         nothing_held=True))
    assert sum(fact[0] == "complete" for fact in _goal(state)) == 9
    assert sum(fact[0] == "menu_on_plate" for fact in _goal(state)) == 3
    state["canape"]["slots"]["canape_1"]["plate"] = "plate_2"
    assert ("menu_on_plate", "salmon", "plate_1") not in _goal(state)
    state["canape"]["slots"]["canape_1"]["plate"] = "plate_1"
    state["canape"]["slots"]["canape_1"]["toppings"]["caperberry"].append("extra")
    assert ("complete", "canape_1") not in _goal(state)
    assert ("menu_on_plate", "salmon", "plate_1") not in _goal(state)
