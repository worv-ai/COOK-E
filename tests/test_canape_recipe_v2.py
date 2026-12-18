"""Recipe v2: three layers per canape, no garnish, its own prompts and calibration."""

from pathlib import Path

import yaml

from scripts.run.canape import campaign
from cooke.evaluation import canape_metrics as cm

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "tests/fixtures/state_engine/canape_3x3_v2"


def test_v2_recipe_has_three_layers_and_no_garnish_tasks():
    doc = yaml.safe_load((V2 / "task.yaml").read_text())
    assert cm.recipe_layers(doc) == {"salmon": ["cracker", "herb_cheese", "salmon"],
                                     "shrimp": ["cucumber", "feta", "shrimp"],
                                     "hamcheese": ["cracker", "cheese", "ham"]}
    assert doc["variant"] == "pickplace_cheese_and_garnish"
    atomics = yaml.safe_load((V2 / "atomics.yaml").read_text())["atomics"]
    assert not {"PlaceCherryTomato", "PlaceLemon", "PlaceOlive"} & set(atomics)
    assert not {"PlaceCherryTomato", "PlaceLemon", "PlaceOlive"} & set(doc["schedule_order"])


def test_shared_talk_is_the_shared_recipe_with_dialogue_on():
    from cooke.runtime.run_spec import benchmark_setting

    assert benchmark_setting("shared_talk") == ("shared_talk", "public-recipe", True)
    assert benchmark_setting("shared", dialogue=False) == ("shared", "public-recipe", False)
    assert benchmark_setting("private") == ("private", "private-recipe", True)
    assert campaign.collab_command


