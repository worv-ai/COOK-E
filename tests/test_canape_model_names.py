"""The Canapé person reads plain names (cooke/tasks/canape/observation.CanapeNames) and its command is mapped back to the
State Engine's names. No physics, no model call."""

from pathlib import Path
import re

import yaml

from cooke.tasks.canape.observation import CanapeNames

ROOT = Path(__file__).resolve().parents[1]
DOC = yaml.safe_load((ROOT / "configs/tasks/canape/engine/task.yaml").read_text())
DISHES = ["cracker_source_h_1", "cracker_source_r_1"] + [f"sauce_bowl_{s}_{n}" for s in "hr"
                                                        for n in (1, 3, 4, 5, 6, 9, 10)]


def test_the_six_canapes_have_plain_names_without_gaps():
    names = CanapeNames(DOC, DISHES)
    assert sorted(names.slots.values()) == [
        "ham_and_cheese_canape_1", "ham_and_cheese_canape_2", "salmon_canape_1", "salmon_canape_2",
        "shrimp_canape_1", "shrimp_canape_2",
    ]  # fmt: skip
    assert names.slots["canape_7"] == "ham_and_cheese_canape_1"
    assert names.dishes["sauce_bowl_h_10"] == "your_bowl_7"
    assert names.dishes["cracker_source_r_1"] == "robot_cracker_dish_1"


def test_the_model_view_maps_back_to_the_engine():
    names = CanapeNames(DOC, DISHES)
    raw = {"available_tasks": ["PlaceCracker_canape_1", "PlaceHam_canape_8", "ReturnDish_sauce_bowl_h_10"],
           "blocked_tasks": {"PlaceHerbCheese_canape_2": "next_layer(canape_2, herb_cheese)"},
           "where": {"cracker_h_3": "bowl:cracker_source_h_1", "herb_cheese_r_2": "canape_7"}, "menu": "hamcheese"}
    seen = names.model(raw)
    text = repr(seen)
    assert not re.search(r"(?<![A-Za-z0-9_])canape_\d|sauce_bowl|cracker_source|_[hr]_\d|hamcheese", text), text
    assert seen["available_tasks"] == ["PlaceCracker_salmon_canape_1", "PlaceHam_ham_and_cheese_canape_2",
                                       "ReturnDish_your_bowl_7"]  # fmt: skip
    assert seen["where"] == {"your_cracker_3": "bowl:your_cracker_dish_1",
                             "robot_herb_cheese_2": "ham_and_cheese_canape_1"}
    back = names.engine(seen)
    assert back["available_tasks"] == raw["available_tasks"] and back["where"] == raw["where"]
    command = dict(type="put_down", task_id=None, destination="your_bowl_2")
    assert names.engine(command) == dict(type="put_down", task_id=None, destination="sauce_bowl_h_3")


def test_another_seat_reads_its_own_set_as_yours_and_no_doc_renames_nothing():
    seat = CanapeNames(DOC, DISHES, {"r": "your", "h": "other_person"})
    assert seat.model("cracker_r_1 cracker_h_2") == "your_cracker_1 other_person_cracker_2"
    assert seat.engine("your_cracker_1 other_person_cracker_2") == "cracker_r_1 cracker_h_2"
    plain = CanapeNames()
    assert plain.model({"canape_1": "cracker_h_1"}) == {"canape_1": "cracker_h_1"}


def test_the_canape_person_decides_in_plain_names_and_runs_the_engine_task(tmp_path, monkeypatch):
    import sys

    sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "scripts/run")]
    from canape_person_stub import host
    from scripts.run.canape import collab_partner as cp
    from scripts.run.canape import collab_person as cps

    monkeypatch.setattr(cp, "REHEARSAL", True)
    owner = host(dialogue=False, setting="shared", human_model="stand-in", human_max_tokens=400, human_sampling=None,
                 robot_timing="freeze")  # fmt: skip
    owner.out, owner.task_doc = tmp_path, DOC
    person = cps.CollabPerson(owner, 0, 1)
    q = person.make_human({"PlaceCracker_canape_7": "start this canape with a cracker anywhere on its plate"})
    assert "PlaceCracker_ham_and_cheese_canape_1:" in q.prompt and "canape_7" not in q.prompt
    observation = dict(sim_time_s=1.0, human_engine=dict(available_tasks=["PlaceCracker_canape_7"], blocked_tasks={}),
                       partner_messages=[], recent_dialogue=[])  # fmt: skip
    answer = q.decide(observation, [])
    assert answer["command"]["task_id"] == "PlaceCracker_canape_7"
    text = (tmp_path / person.folder / "decision-000" / "user_text.txt").read_text()
    assert "PlaceCracker_ham_and_cheese_canape_1" in text and "canape_7" not in text
