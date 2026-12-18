"""Canape grounding keeps its measured success while adopting phase contracts."""

from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import os

from cooke.tasks.canape import rules as canape_rules
from cooke.tasks import state_rules


TASK_DIR = Path(__file__).resolve().parents[1] / "tests/fixtures/state_engine/canape_3x3_tomato"


def test_phase_admission_does_not_replace_atomic_success():
    with patch.dict(os.environ, COOKE_TASK_DIR=str(TASK_DIR)):
        documents = deepcopy(state_rules.task_documents())
        documents[1]["atomics"]["PlaceShrimp"]["phases"] = {
            "place": {"requires": ["next_layer({slot}, shrimp)", "base_in_slot({target}, {slot})"]},
        }
        info = dict(item="shrimp_h_1", place="canape_4", target="cucumber_h_1")
        with patch.object(canape_rules, "_docs", return_value=documents):
            task = state_rules.grounded_task("person", "PlaceShrimp_canape_4", info, {}, {})
            phase = state_rules.grounded_task("person", "PlaceShrimp_canape_4", info, {}, {}, phase="place")
            assert set(task.success) == {("released", "shrimp_h_1"), ("topping_in_slot", "shrimp_h_1", "canape_4")}
            assert set(phase.success) == {("next_layer", "canape_4", "shrimp"), ("base_in_slot", "cucumber_h_1", "canape_4")}
            assert state_rules.grounded_task("person", "PlaceShrimp_canape_4", info, {}, {}, phase="unknown") is None


def test_recovery_item_is_reserved_without_reserving_support_as_manipulated():
    with patch.dict(os.environ, COOKE_TASK_DIR=str(TASK_DIR)):
        info = dict(item="shrimp_h_1", recovery_item="loose_food", on="cucumber_h_1", place="canape_4")
        assert state_rules.manipulated_items(info) == {"shrimp_h_1", "loose_food"}
        assert "loose_food" in state_rules.resources("PlaceShrimp_canape_4", info)


def test_canape_duration_override_is_optional_and_does_not_change_predicates():
    with patch.dict(os.environ, COOKE_TASK_DIR=str(TASK_DIR)):
        plans = {"person": {"PlaceCracker_canape_1": dict(item="cracker_h_1", place="canape_1")}}
        baseline, facts = state_rules.recipe_view({}, {}, {}, plans)
        timed, timed_facts = state_rules.recipe_view({}, {}, {}, plans, task_times={"PlaceCracker_canape_1": 12.5})
        key = "person:PlaceCracker_canape_1"
        assert timed.tasks[key].duration == 12.5
        assert timed.tasks[key].pre == baseline.tasks[key].pre
        assert timed.tasks[key].success == baseline.tasks[key].success
        assert timed_facts == facts


def test_progress_tracks_separate_recipe_instances_and_excess_without_served_slot():
    state = {"canape": {"slots": {
        "canape_1": {"base": "cracker_h_1", "toppings": {"herb_cheese": ["herb_h_1"]}},
        "canape_2": {"base": "cracker_h_2", "complete": True,
                     "toppings": {"herb_cheese": ["herb_h_2"], "salmon": ["salmon_h_1"],
                                  "cherry_tomato": ["tomato_h_1", "tomato_h_2"]}},
    }}}
    with patch.dict(os.environ, COOKE_TASK_DIR=str(TASK_DIR)):
        progress = state_rules.item_progress({}, state)
    assert progress["steps"]["canape_1/base"]["done"]
    assert progress["steps"]["canape_1/herb_cheese"]["done"]
    assert not progress["steps"]["canape_1/salmon"]["done"]
    assert not progress["steps"]["canape_3/base"]["done"]
    assert not progress["steps"]["canape_2"]["done"]
    assert progress["quantities"]["canape_2/cherry_tomato"]["excess"] == 1
    assert "success" not in progress["finalization"]


def test_recovery_protects_canape_layers_even_before_recipe_is_complete():
    from cooke.human.human_recovery import SkillRecovery

    recovery = object.__new__(SkillRecovery)
    recovery.scene = SimpleNamespace(engine=SimpleNamespace(state={"canape": {"slots": {
        "canape_1": {"base": "cracker_h_1", "members": ["herb_h_1"],
                     "toppings": {"salmon": ["salmon_h_1"]}, "complete": False},
        "canape_4": {"base": "cucumber_h_1", "members": []},
    }}}))
    assert recovery.assembly_items() == {"cracker_h_1", "herb_h_1", "salmon_h_1", "cucumber_h_1"}


def test_transfer_recovery_reobserves_bound_item_and_held_retry_does_not_pick_again():
    from cooke.state_engine.core.engine import EvaluationResult
    from cooke.tasks.canape import skills as canape_skills
    from cooke.human import human_skills
    import pytest

    position = [1.0]
    calls = []
    info = dict(item="shrimp_h_1", place="canape_4", target="cucumber_h_1", on="cucumber_h_1")
    admitted = [True]
    scene = SimpleNamespace(engine=SimpleNamespace(phase_evaluation=lambda *args: EvaluationResult(
        admitted[0], "live", missing=() if admitted[0] else (("next_layer", "canape_4", "shrimp"),),
    )))
    human = SimpleNamespace()

    def take():
        calls.append(("pick", info["item"], position[0]))
        return [dict(kind="test", phase="pick")]

    def place():
        calls.append(("place", info["item"], position[0]))
        return [dict(kind="test", phase="place")]

    with patch.dict(os.environ, COOKE_TASK_DIR=str(TASK_DIR)):
        phases = canape_skills._recover_transfer("PlaceShrimp_canape_4", scene, human, info, take(), take, place)
        phases[0]["fn"](human)
        recovery = human.skill_recovery
        assert recovery.policy.max_attempts == 2
        assert recovery.policy.active_time_s == 90
        position[0] = 2.0
        calls.clear()
        held = recovery.make_held_phases()
        assert calls == [("place", "shrimp_h_1", 2.0)]
        held[0]["fn"](human)
        admitted[0] = False
        with pytest.raises(human_skills.SkillError, match="no longer admitted"):
            held[0]["fn"](human)
        calls.clear()
        recovery.make_phases()
        assert calls == [("pick", "shrimp_h_1", 2.0), ("place", "shrimp_h_1", 2.0)]
        assert info["place"] == "canape_4"
