import json
from pathlib import Path

import yaml

from cooke.evaluation import canape_metrics as cm
from cooke.tasks.canape import rules
from cooke.tasks import state_rules
from scripts.run.canape import campaign, recipe_script

ROOT = Path(__file__).resolve().parents[1]


def test_six_canapes_eighteen_layers_and_matching_prompts(monkeypatch):
    path = ROOT / "configs/tasks/canape/engine"
    monkeypatch.setenv("COOKE_TASK_DIR", str(path))
    doc = yaml.safe_load((path / "task.yaml").read_text())
    assert len(doc["slots"]) == 6
    assert all(s["count"] == 2 for s in doc["serving"].values())
    assert len([g for g in doc["goal"] if g.startswith("complete(")]) == 6
    assert sum(len(cm.recipe_layers(doc)[k]) for k in doc["slots"].values()) == 18
    assert state_rules.task_documents()[0]["variant"] == "pickplace_cheese_and_garnish"
    assert campaign.recipe_of({"script": recipe_script.RECIPE}) == recipe_script.RECIPE
    monkeypatch.setenv("CANAPE_SCRIPT", recipe_script.RECIPE)
    assert recipe_script.task_dir() == Path("configs/tasks/canape/engine")
    recipe = (ROOT / "configs/tasks/canape/prompts/recipe.md").read_text().strip()
    robot = (ROOT / "configs/tasks/canape/prompts/goal_shared.md").read_text()
    assert recipe in robot and "Make six canapes" in recipe
    assert "nine canapes" not in robot and "three salmon canapes" not in robot
    slots = {}
    for i, (place, kind) in enumerate(doc["slots"].items(), 1):
        layers = cm.recipe_layers(doc)[kind]
        slots[place] = dict(kind=kind, plate=next(p for p, r in doc["serving"].items() if r["menu"] == kind),
                            base=f"{layers[0]}_h_{i}", members=[f"{n}_h_{i}" for n in layers[1:]],
                            toppings={n: [f"{n}_h_{i}"] for n in layers[1:]}, cheese=False, complete=True)
    facts = rules.goal_facts({}, dict(holders={}, where={}, canape=dict(slots=slots, nothing_held=True)))
    assert all(("complete", place) in facts for place in slots)
    assert all(("menu_on_plate", r["menu"], p) in facts for p, r in doc["serving"].items())

    slots["canape_4"]["base_served"] = False
    state = dict(canape=dict(slots=slots, nothing_held=True))
    assert ("menu_on_plate", "shrimp", "plate_2") in rules.goal_facts({}, state, final=False)
    final = rules.goal_facts({}, state, final=True)
    assert ("complete", "canape_4") not in final
    assert ("menu_on_plate", "shrimp", "plate_2") not in final
    assert ("menu_on_plate", "salmon", "plate_1") in final


def test_six_canape_experiments_name_files_in_the_repository():
    for name in ("solo", "pair"):
        spec = yaml.safe_load((ROOT / f"configs/tasks/canape/{name}.yaml").read_text())
        assert (ROOT / spec["task"]["compiled_scene"]).is_file()
        assert spec["task"]["recipe"] == "configs/tasks/canape/recipe.yaml"
    script = yaml.safe_load((ROOT / "configs/tasks/canape/recipe.yaml").read_text())
    assert (ROOT / script["layout"]).is_file()
    calibration = json.loads((ROOT / "configs/tasks/canape/score.json").read_text())
    assert (ROOT / calibration["source"]["repository_scene"]).is_file()
