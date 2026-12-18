"""ClearPlate: the person's recovery for food that blocks a menu plate (collaboration only)."""

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from scripts.run.canape import collab_partner as cp
from cooke.tasks.canape import rules
from cooke.tasks import state_rules

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def tomato_task():
    with patch.dict(os.environ, COOKE_TASK_DIR=str(ROOT / "tests/fixtures/state_engine/canape_3x3_tomato")):
        state_rules.task_documents.cache_clear() if hasattr(state_rules.task_documents, "cache_clear") else None
        yield


def row(plate, base=None, members=()):
    return dict(plate=plate, kind="hamcheese", base=base, members=list(members), toppings={})


def engine(slots, plate_food, holders=None):
    return SimpleNamespace(state=dict(canape=dict(slots=slots, plate_food=plate_food), holders=holders or {}))


def partner(fits=True, shiftable=(), admitted=False):
    """``fits``: the next base fits as the plate is; ``shiftable``: exposed bases the planner can lay again;
    ``admitted``: the missing base's own PlaceCracker is still offered (its planner finds a spot)."""
    p = cp.CollabPartner.__new__(cp.CollabPartner)
    import numpy as np

    p.data, p.t0 = SimpleNamespace(time=10.0, xpos=np.zeros((4, 3))), 0.0
    p.task_doc = {"canapes": {"hamcheese": {"base": "cracker"}}}
    p._fits = lambda scene, plate, item, occupied: fits if item == "cracker_h_9" else item in shiftable
    p._base_admitted = lambda engine, scene, place, base_kind: admitted
    return p


SCENE = SimpleNamespace(of=lambda food: ["cracker_h_9"], body=lambda name: 0)


def test_off_recipe_food_on_a_plate_is_clutter_after_it_settles():
    slots = {"canape_7": row("plate_3", "cracker_r_5"), "canape_8": row("plate_3")}
    e = engine(slots, {"plate_3": ["cracker_r_5", "cracker_r_6"]})
    p = partner(fits=True)
    assert p.plate_clutter(e, SCENE) == {}
    p.data.time = 10.0 + cp.CLUTTER_HOLD_S
    assert p.plate_clutter(e, SCENE) == {"plate_3": ["cracker_r_6"]}


def test_a_crowding_base_is_shifted_when_it_can_be_laid_again_else_cleared():
    slots = {
        "canape_7": row("plate_3", "cracker_r_5"),
        "canape_8": row("plate_3"),
        "canape_9": row("plate_3", "cracker_h_1", ["cheese_h_1"]),
    }
    e = engine(slots, {"plate_3": ["cracker_r_5", "cracker_h_1", "cheese_h_1"]})
    for fits, shiftable, clutter, crowding in (
        (True, (), {}, {}),
        (False, ("cracker_r_5",), {}, {"plate_3": ["cracker_r_5"]}),
        (False, (), {"plate_3": ["cracker_r_5"]}, {}),
    ):
        p = partner(fits, shiftable)
        p.plate_clutter(e, SCENE)
        p.data.time += cp.CLUTTER_HOLD_S
        assert p.plate_clutter(e, SCENE) == clutter and p.crowding == crowding


def test_held_food_is_never_clutter():
    slots = {"canape_8": row("plate_3")}
    e = engine(slots, {"plate_3": ["cheese_r_4"]}, holders={"cheese_r_4": "robot"})
    p = partner()
    p.plate_clutter(e, SCENE)
    p.data.time += cp.CLUTTER_HOLD_S
    assert p.plate_clutter(e, SCENE) == {}


def test_clutter_becomes_the_clear_plate_precondition():
    doc, atomics = state_rules.task_documents()[:2]
    assert "ClearPlate" in atomics["atomics"]
    state = dict(holders={}, where={}, canape=dict(slots={}, plate_clutter={"plate_3": ["cracker_r_6"]}))
    facts = rules.observed_facts(None, state, {})
    assert ("clutter_on_plate", "cracker_r_6", "plate_3") in facts
    task = rules.grounded_task("0", "ClearPlate_plate_3", dict(item="cracker_r_6"), None, state)
    assert [str(p) for p in task.pre] and any("clutter_on_plate" in str(p) for p in task.pre)


def test_put_down_without_the_two_null_fields_is_accepted_as_null():
    from cooke.human import human_policy as hp

    answer = dict(
        assessment="blocked",
        intent="return it",
        goal_complete=False,
        partner_message=None,
        partner_work=[],
        command=dict(type="put_down", destination="source"),
    )
    hp.validate(answer, "candidates", ["PlaceCracker_canape_8"], [], "PlaceCracker_canape_8")
    assert answer["command"]["task_id"] is None and answer["command"]["duration_s"] is None
    start = dict(answer, command=dict(type="start_task", task_id="PlaceCracker_canape_8"))
    hp.validate(start, "candidates", ["PlaceCracker_canape_8"], ["PlaceCracker_canape_8"], None)
    assert start["command"]["duration_s"] is None
    with pytest.raises(ValueError):
        hp.validate(
            dict(answer, command=dict(type="start_task")),
            "candidates",
            ["PlaceCracker_canape_8"],
            ["PlaceCracker_canape_8"],
            None,
        )


def test_cleared_food_goes_to_a_free_table_spot_never_onto_a_dish():
    import mujoco
    import numpy as np

    from cooke.tasks.canape import skills as cs

    bowls = "".join(
        f'<body name="prop_bowl_{i}" pos="{x} {y} 0.02"><geom type="cylinder" size="0.05 0.01"/></body>'
        for i, (x, y) in enumerate(
            [(0.285, 0.0), (0.46, 0.0), (0.285, 0.16), (0.46, 0.16), (0.285, -0.16), (0.46, -0.16)]
        )
    )
    xml = (
        f'<mujoco><worldbody><geom name="table" type="box" pos="0.5 0 -0.01" size="1 1 0.01"/>{bowls}'
        '<body name="prop_cracker_r_5" pos="0.65 0.22 0.03"><freejoint/><geom type="box" size="0.02 0.02 0.004"/>'
        "</body></worldbody></mujoco>"
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    body = lambda n: model.body("prop_" + n).id  # noqa: E731
    scene = SimpleNamespace(
        model=model, data=data, body=body, box=lambda n: (data.xpos[body(n)] - 0.004, data.xpos[body(n)] + 0.004)
    )
    spot = cs._clear_destination(scene, "cracker_r_5")
    centres = np.array([data.xpos[model.body(f"prop_bowl_{i}").id][:2] for i in range(6)])
    assert np.min(np.linalg.norm(centres - spot[:2], axis=1)) >= cs.CLEAR_GAP_M
    assert cs.CLEAR_X[0] <= spot[0] <= cs.CLEAR_X[1]
    assert spot[2] == pytest.approx(0.0 + 0.004 + 0.02, abs=1e-6)


def test_off_menu_plates_is_the_clear_plate_success():
    state = dict(holders={}, where={}, canape=dict(slots={}, plate_food={"plate_3": ["cracker_h_1"]}))
    items = [
        dict(name="cracker_r_5", kind="base", ingredient="cracker"),
        dict(name="cracker_h_1", kind="base", ingredient="cracker"),
    ]
    facts = rules.observed_facts(None, state, items)
    assert ("off_menu_plates", "cracker_r_5") in facts and ("off_menu_plates", "cracker_h_1") not in facts


def test_a_crowding_base_grounds_shift_base_for_its_canape():
    state = dict(
        holders={},
        where={},
        canape=dict(
            slots={"canape_7": dict(plate="plate_3", base="cracker_r_5", members=[], toppings={})},
            plate_crowding={"plate_3": ["cracker_r_5"]},
            plate_food={"plate_3": ["cracker_r_5"]},
            plate_base_items={"plate_3": ["cracker_r_5"]},
        ),
    )
    items = [dict(name="cracker_r_5", kind="base", ingredient="cracker")]
    facts = rules.observed_facts(None, state, items)
    assert ("crowding_base", "cracker_r_5", "canape_7") in facts
    task = rules.grounded_task("0", "ShiftBase_canape_7", dict(item="cracker_r_5", place="canape_7"), None, state)
    assert set(task.pre) <= facts


def test_shift_base_is_not_done_while_its_plate_is_still_crowded():
    rows = {
        "canape_7": dict(plate="plate_3", base="cracker_r_5", members=[], toppings={}),
        "canape_8": dict(plate="plate_3", base=None, members=[], toppings={}),
    }
    items = [dict(name="cracker_r_5", kind="base", ingredient="cracker")]
    info = dict(item="cracker_r_5", place="canape_7", target="plate_3")
    crowded = dict(
        holders={},
        where={},
        canape=dict(
            slots=rows,
            plate_crowding={"plate_3": ["cracker_r_5"]},
            plate_food={"plate_3": ["cracker_r_5"]},
            plate_base_items={"plate_3": ["cracker_r_5"]},
        ),
    )
    shifted = dict(crowded, canape=dict(crowded["canape"], plate_crowding={}))
    task = rules.grounded_task("0", "ShiftBase_canape_7", info, None, crowded)
    assert not set(task.success) <= rules.observed_facts(None, crowded, items)
    assert set(task.success) <= rules.observed_facts(None, shifted, items)


def stacked_state(misaligned):
    rows = {
        "canape_3": dict(plate="plate_1", base="cracker_h_2", toppings={}, members=["herb_cheese_r_3", "salmon_h_1"])
    }
    return dict(
        holders={},
        where={},
        canape=dict(
            slots=rows,
            layer_misaligned=misaligned,
            plate_food={"plate_1": ["cracker_h_2", "herb_cheese_r_3", "salmon_h_1"]},
        ),
    )


def test_a_misaligned_layer_under_the_top_asks_to_take_the_top_off_first():
    items = [dict(name=n, kind="topping", ingredient=n.rsplit("_", 2)[0]) for n in ("herb_cheese_r_3", "salmon_h_1")]
    facts = rules.observed_facts(None, stacked_state({"canape_3": ["herb_cheese_r_3"]}), items)
    assert ("top_over_misaligned", "salmon_h_1", "canape_3") in facts
    assert ("layers_aligned", "canape_3") not in facts
    facts = rules.observed_facts(None, stacked_state({"canape_3": ["salmon_h_1"]}), items)
    assert ("misaligned_top", "salmon_h_1", "canape_3") in facts
    both = rules.observed_facts(None, stacked_state({"canape_3": ["herb_cheese_r_3", "salmon_h_1"]}), items)
    assert ("top_over_misaligned", "salmon_h_1", "canape_3") in both
    assert not any(f[0] == "misaligned_top" for f in both)
    facts = rules.observed_facts(None, stacked_state({}), items)
    assert ("layers_aligned", "canape_3") in facts


def test_misaligned_layers_follow_the_recipe_pose_margins():
    import mujoco

    xml = (
        "<mujoco><worldbody>"
        '<body name="prop_cracker_h_2" pos="0 0 0"><freejoint/><geom size="0.02 0.02 0.003" type="box"/></body>'
        '<body name="prop_herb_cheese_r_3" pos="0.0285 0 0.01"><freejoint/><geom size="0.01" type="sphere"/></body>'
        '<body name="prop_shrimp_h_1" pos="0.0138 0 0.02"><freejoint/><geom size="0.01" type="sphere"/></body>'
        "</worldbody></mujoco>"
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    p = cp.CollabPartner.__new__(cp.CollabPartner)
    p.model, p.data, p.t0 = model, data, 0.0
    scene = SimpleNamespace(
        body=lambda n: model.body("prop_" + n).id,
        items={"herb_cheese_r_3": dict(ingredient="herb_cheese"), "shrimp_h_1": dict(ingredient="shrimp")},
    )
    e = SimpleNamespace(
        state=dict(
            holders={},
            canape=dict(slots={"canape_3": dict(base="cracker_h_2", members=["herb_cheese_r_3", "shrimp_h_1"])}),
        )
    )
    assert p.misaligned_layers(e, scene) == {}
    data.time += cp.CLUTTER_HOLD_S
    assert p.misaligned_layers(e, scene) == {"canape_3": ["herb_cheese_r_3"]}


def test_a_task_that_failed_twice_on_an_unchanged_canape_is_withheld():
    p = cp.CollabPartner.__new__(cp.CollabPartner)
    p.data, p.t0 = SimpleNamespace(time=10.0), 0.0
    slots = {"canape_3": dict(base="cracker_h_2", members=["herb_cheese_r_3", "salmon_h_1"])}
    e = SimpleNamespace(state=dict(canape=dict(slots=slots)))
    fail = dict(task="PlaceCherryTomato_canape_3", ok=False)
    skills = SimpleNamespace(results=[fail])
    assert p.failed_tasks(e, skills) == []
    skills.results.append(fail)
    assert p.failed_tasks(e, skills) == ["PlaceCherryTomato_canape_3"]
    slots["canape_3"] = dict(base="cracker_h_2", members=["herb_cheese_r_3"])
    assert p.failed_tasks(e, skills) == []


def test_a_task_the_person_stopped_is_not_withheld_as_failed():
    p = cp.CollabPartner.__new__(cp.CollabPartner)
    p.data, p.t0 = SimpleNamespace(time=190.0), 0.0
    e = SimpleNamespace(state=dict(canape=dict(slots={}, plate_food={"plate_3": ["cracker_r_5"]})))
    stop = dict(
        task="ClearPlate_plate_3",
        ok=False,
        result="state_engine (live): unsatisfied: missing off_menu_plates(cracker_r_5)",
        motion_error="stopped by the person: I will stop the current clearance task.",
    )
    skills = SimpleNamespace(results=[stop, stop])
    assert p.failed_tasks(e, skills) == []
    skills.results.append(dict(stop, motion_error="stopped by the person: the robot gave up after 30 s, I stop too."))
    assert p.failed_tasks(e, skills) == []
    fail = dict(task="ClearPlate_plate_3", ok=False, motion_error="the carried piece did not reach the destination")
    skills.results += [fail, fail]
    assert p.failed_tasks(e, skills) == ["ClearPlate_plate_3"]


def test_a_held_transfer_the_person_redirected_is_not_withheld_as_failed():
    p = cp.CollabPartner.__new__(cp.CollabPartner)
    p.data, p.t0 = SimpleNamespace(time=164.7), 0.0
    slots = {"canape_7": dict(base="cracker_r_5", members=[]), "canape_8": dict(base="cracker_r_6", members=[])}
    e = SimpleNamespace(state=dict(canape=dict(slots=slots)))

    def redirected(task, on):
        return dict(
            task=task,
            ok=False,
            status="interrupted",
            task_satisfied=False,
            replacement_destination=on,
            result=f"Held transfer redirected to {on}; remaining work is replanned from the new scene",
        )

    skills = SimpleNamespace(
        results=[
            redirected("PlaceCheese_canape_7", "canape_8"),
            redirected("PlaceCheese_canape_8", "canape_7"),
            redirected("PlaceCheese_canape_7", "canape_8"),
            redirected("PlaceCheese_canape_8", "table"),
        ]
    )
    assert p.failed_tasks(e, skills) == []
    fail = dict(task="PlaceCheese_canape_7", ok=False, result="arrival correction budget exhausted")
    skills.results += [fail, fail]
    assert p.failed_tasks(e, skills) == ["PlaceCheese_canape_7"]


def test_collaboration_relays_get_the_release_assist_of_the_placement_they_repeat():
    from scripts.run.canape.visible_stack.runtime import collaboration_task_assist

    seen = []

    def assist(model, data, state, task_doc, task, item, anchor, *, actor=""):
        seen.append(task)

    assist.requires_actor_context = True
    wrapped = collaboration_task_assist(assist)
    for task, item in (
        ("ShiftBase_canape_7", "cracker_r_5"),
        ("RealignLayer_canape_3", "herb_cheese_r_3"),
        ("PlaceSalmon_canape_3", "salmon_h_1"),
    ):
        wrapped(None, None, {}, {}, task, item, None, actor="person")
    assert seen == ["PlaceCracker_canape_7", "PlaceHerbCheese_canape_3", "PlaceSalmon_canape_3"]
    assert wrapped.requires_actor_context


def test_clutter_lying_on_a_canape_is_reported_for_that_canape():
    import numpy as np

    xpos = np.array([[0, 0, 0.0], [0.005, 0, 0.012], [0.08, 0, 0.0]])
    ids = {"cracker_r_5": 0, "olive_r_7": 1, "cheese_r_4": 2}
    slots = {"canape_7": row("plate_3", "cracker_r_5")}
    e = engine(slots, {"plate_3": ["cracker_r_5", "olive_r_7", "cheese_r_4"]})
    p = partner(fits=True)
    p.data.xpos = xpos
    scene = SimpleNamespace(of=lambda food: ["cracker_h_9"], body=lambda n: ids[n])
    p.plate_clutter(e, scene)
    p.data.time += cp.CLUTTER_HOLD_S
    assert p.plate_clutter(e, scene) == {"plate_3": ["cheese_r_4", "olive_r_7"]}
    assert p.clutter_on_canape == {"canape_7": ["olive_r_7"]}


@pytest.mark.parametrize("item,category", [("cracker_r_3", "crowding"), ("cheese_r_4", "restorable")])
def test_salvageable_food_covering_a_base_blocks_new_toppings(item, category):
    import numpy as np

    ids = {"cracker_r_2": 0, item: 1}
    slots = {"canape_7": row("plate_3", "cracker_r_2"), "canape_8": row("plate_3")}
    e = engine(slots, {"plate_3": list(ids)})
    p = partner(fits=True, shiftable=(item,))
    p.task_doc["canapes"]["hamcheese"].update(order=["cheese", "ham"], toppings={"cheese": 1, "ham": 1})
    p.data.xpos = np.array([[0.0, 0.0, 0.002], [0.001, 0.0, 0.006]])
    scene = SimpleNamespace(of=lambda food: ["cracker_h_9"], body=lambda n: ids[n])
    assert p.plate_clutter(e, scene) == {}
    assert p.clutter_on_canape == {}
    p.data.time += cp.CLUTTER_HOLD_S
    assert p.plate_clutter(e, scene) == {}
    assert getattr(p, category) == {"plate_3": [item]}
    assert p.clutter_on_canape == {"canape_7": [item]}
    e.state["holders"][item] = "robot"
    p.plate_clutter(e, scene)
    assert p.clutter_on_canape == {}
    e.state["holders"].clear()
    p.data.xpos[1, 0] = 0.08
    p.plate_clutter(e, scene)
    p.data.time += cp.CLUTTER_HOLD_S
    p.plate_clutter(e, scene)
    assert p.clutter_on_canape == {}


def test_put_down_naming_the_source_bowl_returns_it_to_the_source():
    from cooke.human import human_policy as hp

    offers = [dict(on="canape_2"), dict(on="source")]
    command = dict(type="put_down", destination="bowl:cracker_source_h_1")
    hp.match_put_down(command, offers)
    assert command["destination"] == "source"
    with pytest.raises(ValueError, match="canape_2"):
        hp.match_put_down(dict(type="put_down", destination="plate_1"), offers)


def bound_overlap(members=(), shiftable=True):
    import numpy as np

    names = ["cracker_r_2", "cracker_r_4", "cracker_r_5", *members]
    ids = {name: i for i, name in enumerate(names)}
    slots = {
        "canape_7": row("plate_3", names[0]),
        "canape_8": row("plate_3", names[1]),
        "canape_9": row("plate_3", names[2], members),
    }
    e = engine(slots, {"plate_3": names})
    p = partner(fits=True, shiftable=(names[2],) if shiftable else ())
    p.data.xpos = np.array(
        [
            [0.09, 0, 0.002],
            [0, 0, 0.002],
            [0.01, 0, 0.009],
            *[[0.01, 0, 0.016 + i * 0.007] for i, _ in enumerate(members)],
        ]
    )
    scene = SimpleNamespace(of=lambda food: ["cracker_h_9"], body=lambda n: ids[n])
    return p, e, scene


def test_all_bound_bases_still_offer_upper_overlap_recovery_and_block_the_lower_one():
    p, e, scene = bound_overlap()
    assert p.plate_clutter(e, scene) == {} and not p.crowding
    p.data.time += cp.CLUTTER_HOLD_S
    assert p.plate_clutter(e, scene) == {}
    assert p.crowding == {"plate_3": ["cracker_r_5"]}
    assert p.clutter_on_canape == {"canape_8": ["cracker_r_5"]}
    p.data.xpos[2] = [-0.08, 0, 0.002]
    p.plate_clutter(e, scene)
    assert p.crowding == {} and p.clutter_on_canape == {}


@pytest.mark.parametrize("held", ["cracker_r_5", "cheese_r_1"])
def test_overlapping_held_stack_is_not_taken_from_the_partner(held):
    p, e, scene = bound_overlap(["cheese_r_1"])
    e.state["holders"][held] = "robot"
    p.plate_clutter(e, scene)
    p.data.time += cp.CLUTTER_HOLD_S
    p.plate_clutter(e, scene)
    assert p.crowding == {} and p.clutter_on_canape == {}


def test_bound_upper_stack_is_dismantled_before_shift_or_clear():
    p, e, scene = bound_overlap(["cheese_r_1", "ham_r_1"], shiftable=False)
    p.plate_clutter(e, scene)
    p.data.time += cp.CLUTTER_HOLD_S
    assert p.plate_clutter(e, scene) == {}
    assert p.crowding == {"plate_3": ["cracker_r_5"]}
    e.state["canape"]["plate_crowding"] = p.crowding
    facts = rules.observed_facts(None, e.state, [])
    assert ("top_over_misaligned", "ham_r_1", "canape_9") in facts
    p, e, scene = bound_overlap(shiftable=False)
    p.plate_clutter(e, scene)
    p.data.time += cp.CLUTTER_HOLD_S
    assert p.plate_clutter(e, scene) == {"plate_3": ["cracker_r_5"]}


def test_removing_a_cover_does_not_reset_the_bad_base_observation_dwell():
    p, e, scene = bound_overlap(["cheese_r_1", "ham_r_1"])
    p.plate_clutter(e, scene)
    p.data.time += cp.CLUTTER_HOLD_S
    p.plate_clutter(e, scene)
    assert p.crowding == {"plate_3": ["cracker_r_5"]}
    e.state["holders"]["ham_r_1"] = "person"
    p.data.time += 0.1
    p.plate_clutter(e, scene)
    assert p.crowding == {}
    e.state["holders"].clear()
    e.state["canape"]["slots"]["canape_9"]["members"].pop()
    p.data.time += 0.1
    p.plate_clutter(e, scene)
    assert p.crowding == {"plate_3": ["cracker_r_5"]}
    e.state["canape"]["plate_crowding"] = p.crowding
    diagnosis = cp.CollabPartner.recovery_diagnosis(e.state["canape"])["canape_9"]
    assert diagnosis["root_item"] == "cracker_r_5"
    assert diagnosis["remove_above_top_first"] == ["cheese_r_1"]
    assert diagnosis["next_task"] == "TakeOffLayer_canape_9"
    p.data.xpos[2] = [-0.08, 0, 0.002]
    p.plate_clutter(e, scene)
    assert not p.crowding and not p._base_overlap_since
    p.data.xpos[2] = [0.01, 0, 0.009]
    p.plate_clutter(e, scene)
    assert not p.crowding


def test_lifting_the_bad_base_itself_requires_fresh_settling_after_release():
    p, e, scene = bound_overlap()
    p.plate_clutter(e, scene)
    p.data.time += cp.CLUTTER_HOLD_S
    p.plate_clutter(e, scene)
    assert p.crowding
    e.state["holders"]["cracker_r_5"] = "robot"
    p.plate_clutter(e, scene)
    assert not p.crowding and not p._base_overlap_since
    e.state["holders"].clear()
    p.plate_clutter(e, scene)
    assert not p.crowding


def test_bad_base_membership_flicker_during_cover_removal_does_not_erase_root():
    p, e, scene = bound_overlap(["cheese_r_1", "ham_r_1"])
    e.state["where"] = {"cracker_r_5": "plate:plate_3"}
    p.plate_clutter(e, scene)
    p.data.time += cp.CLUTTER_HOLD_S
    p.plate_clutter(e, scene)
    assert p.crowding == {"plate_3": ["cracker_r_5"]}
    old_since = dict(p._base_overlap_since)
    e.state["holders"]["ham_r_1"] = "person"
    e.state["canape"]["slots"]["canape_9"] = row("plate_3")
    p.data.time += 0.1
    p.plate_clutter(e, scene)
    assert p._base_overlap_since == old_since
    e.state["holders"].clear()
    e.state["canape"]["slots"]["canape_9"] = row("plate_3", "cracker_r_5", ["cheese_r_1"])
    p.data.time += 0.1
    p.plate_clutter(e, scene)
    assert p.crowding == {"plate_3": ["cracker_r_5"]}
    e.state["canape"]["plate_crowding"] = p.crowding
    diagnosis = p.recovery_diagnosis(e.state["canape"])["canape_9"]
    assert diagnosis["root_item"] == "cracker_r_5"
    assert diagnosis["next_task"] == "TakeOffLayer_canape_9"
    assert diagnosis["remove_above_top_first"] == ["cheese_r_1"]


@pytest.mark.parametrize("dx,dz", [(0.045, 0.007), (0.01, 0.001)])
def test_nearby_or_level_bound_bases_are_not_vertical_overlap(dx, dz):
    p, e, scene = bound_overlap()
    p.data.xpos[2] = [dx, 0, 0.002 + dz]
    p.plate_clutter(e, scene)
    p.data.time += cp.CLUTTER_HOLD_S
    assert p.plate_clutter(e, scene) == {}
    assert p.crowding == {} and p.clutter_on_canape == {}


def test_a_withheld_task_returns_after_a_while_because_an_empty_slot_never_changes():
    p = cp.CollabPartner.__new__(cp.CollabPartner)
    p.data, p.t0 = SimpleNamespace(time=100.0), 0.0
    e = SimpleNamespace(state=dict(canape=dict(slots={"canape_2": dict(base=None, members=[])})))
    fail = dict(task="PlaceCracker_canape_2", ok=False)
    skills = SimpleNamespace(results=[fail, fail])
    assert p.failed_tasks(e, skills) == ["PlaceCracker_canape_2"]
    p.data.time = 100.0 + cp.RETRY_AFTER_S
    assert p.failed_tasks(e, skills) == []
    skills.results.append(fail)
    assert p.failed_tasks(e, skills) == ["PlaceCracker_canape_2"]


def test_recovery_work_resets_the_stall_timer():
    p = cp.CollabPartner.__new__(cp.CollabPartner)
    p.data, p.t0 = SimpleNamespace(time=400.0), 0.0
    slots = {"canape_7": dict(base="cracker_h_6", toppings={"cheese": ["cheese_h_4"]})}
    e = SimpleNamespace(state=dict(canape=dict(slots=slots), holders={}))
    skills = SimpleNamespace(results=[])
    p.track_progress(e, skills)
    assert p.last_progress_t == 400.0
    p.data.time = 468.0
    e.state["holders"] = {"feta_r_2": ["person", "left"]}
    p.track_progress(e, skills)
    assert p.last_progress_t == 400.0
    p.data.time = 475.5
    e.state["holders"] = {}
    p.track_progress(e, skills)
    assert p.last_progress_t == 475.5
    p.data.time = 480.0
    skills.results.append(dict(task="ClearPlate_plate_3", ok=True))
    p.track_progress(e, skills)
    assert p.last_progress_t == 480.0
    p.data.time = 490.0
    e.state["holders"] = {"feta_r_1": ["robot", "yam_right"]}
    p.track_progress(e, skills)
    e.state["holders"] = {}
    p.track_progress(e, skills)
    assert p.last_progress_t == 480.0


def test_recipe_food_is_kept_a_loose_base_is_shifted_and_a_built_canape_moved_never_cleared():
    slots = {"canape_7": row("plate_3", "cracker_h_1"), "canape_8": row("plate_3")}
    e = engine(slots, {"plate_3": ["cracker_h_1", "cracker_r_3"]})
    p = partner(fits=True, shiftable=("cracker_r_3",))
    p.plate_clutter(e, SCENE)
    p.data.time += cp.CLUTTER_HOLD_S
    assert p.plate_clutter(e, SCENE) == {} and p.crowding == {"plate_3": ["cracker_r_3"]}
    slots = {"canape_7": row("plate_3", "cracker_r_5", ["cheese_r_1"]), "canape_8": row("plate_3")}
    e = engine(slots, {"plate_3": ["cracker_r_5", "cheese_r_1"]})
    for shiftable, crowding in ((("cracker_r_5",), {"plate_3": ["cracker_r_5"]}), ((), {})):
        p = partner(fits=False, shiftable=shiftable)
        p.plate_clutter(e, SCENE)
        p.data.time += cp.CLUTTER_HOLD_S
        assert p.plate_clutter(e, SCENE) == {} and p.crowding == crowding
    p = partner(fits=False, shiftable=("cracker_r_5",))
    p._misaligned_since = {("canape_7", "cheese_r_1"): 0.0}
    p.plate_clutter(e, SCENE)
    p.data.time += cp.CLUTTER_HOLD_S
    assert p.plate_clutter(e, SCENE) == {} and p.crowding == {}


def test_no_crowding_while_the_missing_base_is_still_offered():
    slots = {"canape_7": row("plate_3", "cracker_r_5", ["cheese_r_1"]), "canape_8": row("plate_3")}
    e = engine(slots, {"plate_3": ["cracker_r_5", "cheese_r_1"]})
    for admitted, crowding in ((True, {}), (False, {"plate_3": ["cracker_r_5"]})):
        p = partner(fits=False, shiftable=("cracker_r_5",), admitted=admitted)
        p.plate_clutter(e, SCENE)
        p.data.time += cp.CLUTTER_HOLD_S
        assert p.plate_clutter(e, SCENE) == {} and p.crowding == crowding


def test_the_missing_base_is_offered_as_its_planner_and_the_failure_withholding_say():
    from cooke.tasks.canape import skills as cs

    p = cp.CollabPartner.__new__(cp.CollabPartner)
    asked = []

    def planner(result):
        def base_xy(scene, place):
            asked.append(place)
            if isinstance(result, Exception):
                raise result
            return result

        return base_xy

    e = SimpleNamespace(canape_failed_tasks=[])
    with patch.object(cs, "base_xy", planner([0.5, 0.2])):
        assert p._base_admitted(e, SCENE, "canape_8", "cracker") is True
        e.canape_failed_tasks = ["PlaceCracker_canape_8"]
        assert p._base_admitted(e, SCENE, "canape_8", "cracker") is False and asked == ["canape_8"]
        assert p._base_admitted(SimpleNamespace(), SCENE, "canape_8", "tomato") is False
    with patch.object(cs, "base_xy", planner(ValueError("no flat spot keeps room"))):
        assert p._base_admitted(SimpleNamespace(), SCENE, "canape_8", "cracker") is False


def test_a_loose_base_can_become_the_base_of_any_canape_of_its_plate_still_without_one():
    state = dict(
        canape=dict(
            slots={
                "canape_7": dict(plate="plate_3", base="cracker_h_1", members=[]),
                "canape_8": dict(plate="plate_3", base=None, members=[]),
                "canape_9": dict(plate="plate_3", base=None, members=[]),
            },
            plate_crowding={"plate_3": ["cracker_r_3"]},
        )
    )
    facts = rules.observed_facts(None, state, {})
    assert {("crowding_base", "cracker_r_3", "canape_8"), ("crowding_base", "cracker_r_3", "canape_9")} <= facts
    assert not any(f[0] == "crowding_base" and f[2] == "canape_7" for f in facts)


@pytest.mark.parametrize("upper_shiftable", [False, True])
def test_a_loose_base_under_another_piece_waits_and_is_never_cleared(upper_shiftable):
    import numpy as np

    slots = {"canape_7": row("plate_3"), "canape_8": row("plate_3", "cracker_r_6")}
    e = engine(slots, {"plate_3": ["cracker_r_5", "cracker_r_6"]})
    p = partner(fits=True, shiftable=("cracker_r_5", "cracker_r_6") if upper_shiftable else ("cracker_r_5",))
    p.data.xpos = np.array([[0.5, 0.0, 0.010], [0.5, 0.0, 0.016]])
    scene = SimpleNamespace(of=lambda food: ["cracker_h_9"], body={"cracker_r_5": 0, "cracker_r_6": 1}.__getitem__)
    p.plate_clutter(e, scene)
    p.data.time += cp.CLUTTER_HOLD_S
    assert p.plate_clutter(e, scene) == ({} if upper_shiftable else {"plate_3": ["cracker_r_6"]})
    assert p.crowding == ({"plate_3": ["cracker_r_6"]} if upper_shiftable else {})
    p.data.xpos[1] = [0.55, 0.05, 0.010]
    p.plate_clutter(e, scene)
    p.data.time += cp.CLUTTER_HOLD_S
    assert p.plate_clutter(e, scene) == {} and p.crowding == {"plate_3": ["cracker_r_5"]}


def test_a_fallen_next_layer_is_restorable_not_clutter():
    slots = {"canape_7": dict(plate="plate_3", kind="hamcheese", base="cracker_r_5", members=[], toppings={})}
    e = engine(slots, {"plate_3": ["cracker_r_5", "cheese_r_1", "olive_r_2"]})
    p = partner(fits=True)
    p.task_doc = {
        "canapes": {
            "hamcheese": {
                "base": "cracker",
                "toppings": {"cheese": 1, "ham": 1, "olive": 1},
                "order": ["cheese", "ham", "olive"],
            }
        }
    }
    p.plate_clutter(e, SCENE)
    p.data.time += cp.CLUTTER_HOLD_S
    assert p.plate_clutter(e, SCENE) == {"plate_3": ["olive_r_2"]}
    assert p.restorable == {"plate_3": ["cheese_r_1"]}
    state = dict(canape=dict(slots=slots, plate_restorable=p.restorable))
    facts = rules.observed_facts(None, state, {})
    assert ("restorable", "cheese_r_1", "canape_7") in facts


def test_a_built_canape_is_not_moved_while_loose_pieces_take_the_room():
    slots = {"canape_7": row("plate_3", "cracker_h_1", ["cheese_h_1"]), "canape_8": row("plate_3")}
    e = engine(slots, {"plate_3": ["cracker_h_1", "cheese_h_1", "ham_r_2"]})
    p = partner(fits=False, shiftable=("cracker_h_1",))
    p.plate_clutter(e, SCENE)
    p.data.time += cp.CLUTTER_HOLD_S
    assert p.plate_clutter(e, SCENE) == {"plate_3": ["ham_r_2"]} and p.crowding == {}


def test_waiting_on_the_shared_space_guard_is_not_a_stall_for_a_while():
    p = cp.CollabPartner.__new__(cp.CollabPartner)
    p.data, p.t0 = SimpleNamespace(time=100.0), 0.0
    e = SimpleNamespace(state=dict(canape=dict(slots={}), holders={}))
    p.track_progress(e, SimpleNamespace(results=[]))
    p.human_paused_since = 110.0
    p.data.time = 150.0
    p.track_progress(e, SimpleNamespace(results=[]))
    assert p.last_progress_t == 150.0
    p.data.time = 110.0 + cp.PAUSE_GRACE_S + 1
    p.track_progress(e, SimpleNamespace(results=[]))
    assert p.last_progress_t == 150.0


def test_a_crowding_built_canape_comes_down_layer_by_layer_before_its_base_moves():
    state = dict(
        canape=dict(
            slots={
                "canape_7": dict(plate="plate_3", base="cracker_h_1", members=["cheese_h_1", "ham_h_1"]),
                "canape_8": dict(plate="plate_3", base=None, members=[]),
            },
            plate_crowding={"plate_3": ["cracker_h_1"]},
        )
    )
    facts = rules.observed_facts(None, state, {})
    assert ("top_over_misaligned", "ham_h_1", "canape_7") in facts


def test_bad_base_takes_priority_over_realigning_the_visible_top():
    state = dict(
        canape=dict(
            slots={"canape_7": row("plate_3", "cracker_r_3", ["cheese_r_3", "ham_h_2"])},
            plate_crowding={"plate_3": ["cracker_r_3"]},
            layer_misaligned={"canape_7": ["ham_h_2"]},
        )
    )
    for top, covers in (("ham_h_2", ["ham_h_2", "cheese_r_3"]), ("cheese_r_3", ["cheese_r_3"])):
        facts = rules.observed_facts(None, state, {})
        assert ("top_over_misaligned", top, "canape_7") in facts
        assert not any(f[0] == "misaligned_top" for f in facts)
        d = cp.CollabPartner.recovery_diagnosis(state["canape"])["canape_7"]
        assert d["root_item"] == "cracker_r_3" and d["root_layer"] == 0
        assert d["remove_above_top_first"] == covers and d["next_task"] == "TakeOffLayer_canape_7"
        state["canape"]["slots"]["canape_7"]["members"].pop()
    d = cp.CollabPartner.recovery_diagnosis(state["canape"])["canape_7"]
    assert d["next_task"] == "ShiftBase_canape_7" and d["remove_above_top_first"] == []


def test_overlapping_neighbor_is_repaired_before_lower_stack_top_realign(monkeypatch):
    from cooke.tasks.canape import skills as cs
    from cooke.human.human_skills import SkillError

    state = dict(
        holders={},
        where={},
        canape=dict(
            slots={
                "canape_7": row("plate_3", "cracker_r_2", ["cheese_r_2"]),
                "canape_8": row("plate_3", "cracker_r_4", ["cheese_r_4", "ham_r_4"]),
            },
            plate_crowding={"plate_3": ["cracker_r_2"]},
            clutter_on_canape={"canape_8": ["cracker_r_2"]},
            layer_misaligned={"canape_8": ["ham_r_4"]},
        ),
    )
    facts = rules.observed_facts(None, state, {})
    assert ("top_over_misaligned", "cheese_r_2", "canape_7") in facts
    assert ("misaligned_top", "ham_r_4", "canape_8") not in facts
    diagnosis = cp.CollabPartner.recovery_diagnosis(state["canape"])
    assert diagnosis["canape_7"]["next_task"] == "TakeOffLayer_canape_7"
    assert diagnosis["canape_8"]["repair_other_canapes_first"] == ["canape_7"]
    assert diagnosis["canape_8"]["next_task"] is None
    monkeypatch.setattr(cs, "row", lambda scene, place: state["canape"]["slots"][place])
    scene = SimpleNamespace(engine=SimpleNamespace(state=state))
    with pytest.raises(SkillError, match="obstructed by other food"):
        cs._plan_realign("RealignLayer_canape_8", scene, None, "canape_8")
    state["canape"]["clutter_on_canape"] = {}
    assert ("misaligned_top", "ham_r_4", "canape_8") in rules.observed_facts(None, state, {})
    assert cp.CollabPartner.recovery_diagnosis(state["canape"])["canape_8"]["next_task"] == "RealignLayer_canape_8"


@pytest.mark.parametrize("unloaded", [False, True])
def test_native_base_support_outside_old_center_threshold_is_detected(monkeypatch, unloaded):
    import mujoco
    import numpy as np

    model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
      <geom type="plane" size="1 1 .01"/>
      <body name="prop_cracker_r_1" pos="0 0 .003"><freejoint/><geom type="box" size=".025 .025 .003" mass=".006"/></body>
      <body name="prop_cracker_r_2" pos=".036 0 .0089"><freejoint/><geom type="box" size=".025 .025 .003" mass=".006"/></body>
      <body name="prop_cracker_r_3" pos="0 .08 .003"><freejoint/><geom type="box" size=".025 .025 .003" mass=".006"/></body>
    </worldbody></mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    names = ["cracker_r_1", "cracker_r_2", "cracker_r_3"]
    scene = SimpleNamespace(body=lambda n: model.body("prop_" + n).id, of=lambda _: names)
    p = partner(shiftable=("cracker_r_2",))
    p.model, p.data = model, data
    if unloaded:
        from dataclasses import replace
        from cooke.evaluation import physical_state

        original_contacts = physical_state.read_contacts
        monkeypatch.setattr(
            physical_state, "read_contacts", lambda *args: [replace(c, force_z=0.0) for c in original_contacts(*args)]
        )
    e = engine({f"canape_{i+7}": row("plate_3", n) for i, n in enumerate(names)}, {"plate_3": names})
    before = data.qpos.copy()
    p.plate_clutter(e, scene)
    data.time += cp.CLUTTER_HOLD_S
    p.plate_clutter(e, scene)
    assert p.crowding == {"plate_3": ["cracker_r_2"]}
    assert p.clutter_on_canape == {"canape_7": ["cracker_r_2"]}
    np.testing.assert_array_equal(data.qpos, before)
    data.joint(model.body("prop_cracker_r_2").jntadr[0]).qpos[:3] = [0.08, 0, 0.003]
    mujoco.mj_forward(model, data)
    p.plate_clutter(e, scene)
    assert p.crowding == {} and p.clutter_on_canape == {}


def test_a_loose_base_shift_base_keeps_failing_on_is_cleared_instead():
    slots = {"canape_7": row("plate_3", "cracker_r_5"), "canape_8": row("plate_3")}
    e = engine(slots, {"plate_3": ["cracker_r_5", "cracker_r_6"]})
    for failures, kind in ((0, "crowding"), (cp.SHIFT_FAILURES, "clutter")):
        p = partner(fits=True, shiftable=("cracker_r_6",))
        p._shift_failed = {"cracker_r_6": failures}
        p.plate_clutter(e, SCENE)
        p.data.time += cp.CLUTTER_HOLD_S
        clutter = p.plate_clutter(e, SCENE)
        assert (clutter == {"plate_3": ["cracker_r_6"]}) == (kind == "clutter")


def test_a_loose_base_under_a_canape_layer_asks_for_that_layer_off_first():
    import numpy as np

    names = ["cracker_r_1", "cracker_r_2", "cheese_r_3"]
    slots = {"canape_7": row("plate_3", "cracker_r_1", ["cheese_r_3"]), "canape_8": row("plate_3")}
    e = engine(slots, {"plate_3": names})
    p = partner(fits=True, shiftable=("cracker_r_2",))
    p.data.xpos = np.array([[0.5, 0, 0.010], [0.5, 0.01, 0.016], [0.5, 0.01, 0.022]])
    scene = SimpleNamespace(of=lambda food: ["cracker_h_9"], body=names.index)
    skills = SimpleNamespace(results=[], scene=scene)
    p.plate_clutter(e, scene)
    p.failed_tasks(e, skills)
    assert p.recovery_blocking_layers == {}
    p.data.time += cp.CLUTTER_HOLD_S
    assert p.plate_clutter(e, scene) == {} and p.crowding == {}
    p.failed_tasks(e, skills)
    assert p.recovery_blocking_layers == {"canape_7": ["cheese_r_3"]}
    e.state["canape"].update(
        recovery_blocking_layers=p.recovery_blocking_layers, layer_misaligned={"canape_7": ["cheese_r_3"]}
    )
    facts = rules.observed_facts(None, e.state, [])
    assert ("top_requires_removal", "cheese_r_3", "canape_7") in facts
    assert ("misaligned_top", "cheese_r_3", "canape_7") not in facts
    p.data.xpos[2] = [0.7, 0.3, 0.010]
    p.plate_clutter(e, scene)
    p.failed_tasks(e, skills)
    assert p.recovery_blocking_layers == {}
    p.data.time += cp.CLUTTER_HOLD_S
    p.plate_clutter(e, scene)
    assert p.crowding == {"plate_3": ["cracker_r_2"]}


@pytest.mark.parametrize("above", ["cheese_r_1", "olive_r_9", None])
def test_clear_plate_is_withheld_before_it_fails_on_a_canape_layer(monkeypatch, above):
    import numpy as np

    from cooke.human import human_recovery

    names = ["cracker_r_4", "cheese_r_1", "ham_r_4", "cheese_r_2", "olive_r_9"]
    state = dict(
        holders={},
        canape=dict(
            slots={"canape_8": dict(plate="plate_3", base="cracker_r_4", members=["cheese_r_1", "ham_r_4"])},
            plate_clutter={"plate_3": ["cheese_r_2"]},
            plate_food={"plate_3": names},
        ),
    )
    e = SimpleNamespace(state=state)
    p = cp.CollabPartner.__new__(cp.CollabPartner)
    p.data, p.t0 = SimpleNamespace(time=10.0, xpos=np.zeros((len(names), 3))), 0.0
    scene = SimpleNamespace(engine=e, body=names.index, top=lambda n: 0.01 * names.index(n))
    skills = SimpleNamespace(results=[], scene=scene, human=SimpleNamespace(frame=object(), attached={}))
    checked = []

    def obstructions(self, h):
        checked.append(self.item)
        return [above] if above else []

    monkeypatch.setattr(human_recovery.SkillRecovery, "obstructions", obstructions)
    withheld = p.failed_tasks(e, skills)
    assert checked == ["cheese_r_2"]
    if above == "cheese_r_1":
        assert withheld == ["ClearPlate_plate_3"] and p.recovery_blocking_layers == {"canape_8": ["cheese_r_1"]}
    else:
        assert withheld == [] and p.recovery_blocking_layers == {}
    p.failed_tasks(e, skills)
    assert checked == ["cheese_r_2"]


def overlap_state(crowding=False):
    """Recorded s2, plate 3: canape_8's base cracker_r_1 overlaps canape_7's base cracker_r_2. Bare (decision 033,
    199.4 s) it is clutter beside the loose cracker_r_3; with a layer on it (decision 034, 178.4 s) it crowds."""
    slots = {
        "canape_7": dict(row("plate_3", "cracker_r_2", ["cheese_r_3"]), toppings={"cheese": ["cheese_r_3"]}),
        "canape_8": dict(
            row("plate_3", "cracker_r_1", ["cheese_h_2"] if crowding else []),
            toppings={"cheese": ["cheese_h_2"]} if crowding else {},
        ),
    }
    canape = dict(
        slots=slots,
        plate_crowding={"plate_3": ["cracker_r_1"]} if crowding else {},
        plate_clutter={"plate_3": ["cracker_r_3"] if crowding else ["cracker_r_1", "cracker_r_3"]},
        plate_restorable={"plate_3": ["ham_h_1"]} if crowding else {},
        layer_misaligned={"canape_7": ["cheese_r_3"]},
        clutter_on_canape={"canape_7": ["cracker_r_1", "cracker_r_3"]},
    )
    engine = SimpleNamespace(
        state=dict(holders={}, where={}, canape=canape),
        canape_cfg={"plates": {"canape_7": "plate_3", "canape_8": "plate_3"}},
    )
    top = {"cracker_r_1": 0.006, "cracker_r_2": 0.004, "cracker_r_3": 0.003, "cheese_h_2": 0.01, "ham_h_1": 0.002}
    return SimpleNamespace(
        engine=engine, plate="plate_3", items={n: dict(ingredient=n.split("_")[0]) for n in top}, top=top.get
    )


def test_a_topping_is_withheld_on_a_bare_base_overlapping_another_canape(monkeypatch):
    import numpy as np

    from cooke.tasks.canape import skills as cs
    from cooke.human import human_skills as sk

    monkeypatch.setenv("CANAPE_COLLAB", "1")
    monkeypatch.setattr(cs, "_free_in_bowl", lambda scene, topping, arg=None: [])
    monkeypatch.setattr(sk, "pick_from", lambda scene, pieces, human: None)
    scene = overlap_state()
    with pytest.raises(sk.SkillError, match="the base of canape_8 overlaps another canape on plate_3; clear it first"):
        cs.plan("PlaceCheese_canape_8", scene, SimpleNamespace(attached={}))
    monkeypatch.setattr(cs, "_source_drop", lambda scene, item: None)
    monkeypatch.setattr(cs, "_clear_destination", lambda scene, item: np.zeros(3))
    monkeypatch.setattr(cs, "_plate_pick", lambda scene, human, item, info: [])
    monkeypatch.setattr("cooke.tasks.canape.bowl_motion.bowl_place", lambda *a, **k: [])
    monkeypatch.setattr(sk, "supports_recovery", lambda task: False)
    _, info = cs.plan("ClearPlate_plate_3", scene, None)
    assert info["item"] == "cracker_r_1"
    diagnosis = cp.CollabPartner.recovery_diagnosis(scene.engine.state["canape"])["canape_8"]
    assert diagnosis["next_task"] == "ClearPlate_plate_3" and diagnosis["reason"] == "base_crowding_or_overlap"
    scene.engine.state["canape"]["plate_clutter"] = {"plate_3": ["cracker_r_3"]}
    with pytest.raises(sk.SkillError, match="no cheese left in its bowl"):
        cs.plan("PlaceCheese_canape_8", scene, SimpleNamespace(attached={}))
    assert "canape_8" not in cp.CollabPartner.recovery_diagnosis(scene.engine.state["canape"])


@pytest.mark.parametrize("crowding", [True, False])
def test_a_fallen_layer_is_not_restored_onto_a_crowding_or_overlapping_base(monkeypatch, crowding):
    from cooke.tasks.canape import skills as cs
    from cooke.human import human_skills as sk

    monkeypatch.setenv("CANAPE_COLLAB", "1")
    monkeypatch.setattr(cs, "plan", lambda task, scene, human, arg=None, relay=False: ([], {}))
    monkeypatch.setattr(cs, "_plate_pick", lambda scene, human, item, info: [])
    scene = overlap_state(crowding=True)
    canape = scene.engine.state["canape"]
    if not crowding:
        canape["slots"]["canape_8"].update(members=[], toppings={})
        canape.update(
            plate_crowding={},
            plate_clutter={"plate_3": ["cracker_r_1", "cracker_r_3"]},
            plate_restorable={"plate_3": ["cheese_h_2"]},
        )
    with pytest.raises(sk.SkillError, match="the base of canape_8 crowds or overlaps another canape on plate_3"):
        cs._plan_restore("RestoreLayer_canape_8", scene, None, "canape_8")
    canape.update(plate_crowding={}, plate_clutter={"plate_3": ["cracker_r_3"]})
    _, info = cs._plan_restore("RestoreLayer_canape_8", scene, None, "canape_8")
    assert info["item"] == ("ham_h_1" if crowding else "cheese_h_2")


def test_a_fallen_layer_is_not_restored_over_food_lying_on_the_canape(monkeypatch):
    from cooke.tasks.canape import skills as cs
    from cooke.human import human_skills as sk

    monkeypatch.setenv("CANAPE_COLLAB", "1")
    monkeypatch.setattr(cs, "_plate_pick", lambda scene, human, item, info: [])
    slots = {"canape_7": dict(row("plate_3", "cracker_r_2"), toppings={})}
    canape = dict(
        slots=slots,
        plate_crowding={},
        plate_clutter={"plate_3": ["ham_r_1"]},
        plate_restorable={"plate_3": ["cheese_r_2"]},
        layer_misaligned={},
        clutter_on_canape={"canape_7": ["ham_r_1"]},
    )
    engine = SimpleNamespace(
        state=dict(holders={}, where={}, canape=canape), canape_cfg={"plates": {"canape_7": "plate_3"}}
    )
    top = {"cracker_r_2": 0.004, "ham_r_1": 0.01, "cheese_r_2": 0.002, "cheese_r_3": 0.008}
    scene = SimpleNamespace(
        engine=engine, plate="plate_3", items={n: dict(ingredient=n.split("_")[0]) for n in top}, top=top.get
    )
    with pytest.raises(sk.SkillError, match="food that is not a layer lies on canape_7; clear it first"):
        cs.plan("PlaceCheese_canape_7", scene, SimpleNamespace(attached={}))
    relayed = []
    real_plan = cs.plan
    monkeypatch.setattr(cs, "plan", lambda task, scene, human, arg=None, relay=False: relayed.append(task) or ([], {}))
    with pytest.raises(sk.SkillError, match="canape_7 is obstructed by other food"):
        cs._plan_restore("RestoreLayer_canape_7", scene, None, "canape_7")
    assert relayed == []
    slots["canape_7"].update(members=["cheese_r_3"], toppings={"cheese": ["cheese_r_3"]})
    canape.update(
        clutter_on_canape={},
        plate_restorable={"plate_3": ["ham_r_1"]},
        recovery_blocking_layers={"canape_7": ["cheese_r_3"]},
    )
    with pytest.raises(sk.SkillError, match="canape_7 is obstructed by other food"):
        cs._plan_restore("RestoreLayer_canape_7", scene, None, "canape_7")
    canape["recovery_blocking_layers"] = {}
    _, info = cs._plan_restore("RestoreLayer_canape_7", scene, None, "canape_7")
    assert info["item"] == "ham_r_1" and relayed == ["PlaceHam_canape_7"]
    slots["canape_7"].update(members=[], toppings={})
    canape.update(
        plate_clutter={}, plate_restorable={"plate_3": ["cheese_r_2"]}, clutter_on_canape={"canape_7": ["cheese_r_2"]}
    )
    _, info = cs._plan_restore("RestoreLayer_canape_7", scene, None, "canape_7")
    assert info["item"] == "cheese_r_2" and relayed[-1] == "PlaceCheese_canape_7"
    monkeypatch.setattr(cs, "plan", real_plan)
    with pytest.raises(
        sk.SkillError, match="cheese_r_2 lies on the plate and can go back on canape_7: use RestoreLayer_canape_7"
    ):
        cs.plan("PlaceCheese_canape_7", scene, SimpleNamespace(attached={}))


@pytest.mark.parametrize("release", ["cleared", "tried", "timeout"])
def test_a_layer_taken_off_for_clear_plate_is_not_put_back_before_that_clear_plate(monkeypatch, release):
    import numpy as np

    from cooke.tasks.canape import skills as cs
    from cooke.human import human_recovery
    from cooke.human import human_skills as sk

    monkeypatch.setenv("CANAPE_COLLAB", "1")
    names = ["cracker_r_4", "cheese_h_1", "ham_h_1", "cheese_r_2"]
    slot = dict(
        plate="plate_3",
        kind="hamcheese",
        base="cracker_r_4",
        members=["cheese_h_1", "ham_h_1"],
        toppings={"cheese": ["cheese_h_1"], "ham": ["ham_h_1"]},
    )
    canape = dict(
        slots={"canape_7": slot},
        plate_clutter={"plate_3": ["cheese_r_2"]},
        plate_food={"plate_3": names},
        plate_crowding={},
        plate_restorable={},
        layer_misaligned={},
        clutter_on_canape={},
    )
    e = SimpleNamespace(state=dict(holders={}, where={}, canape=canape), canape_cfg={"plates": {"canape_7": "plate_3"}})
    p = cp.CollabPartner.__new__(cp.CollabPartner)
    p.data, p.t0 = SimpleNamespace(time=170.0, xpos=np.zeros((len(names), 3))), 0.0
    top = {n: 0.01 * k for k, n in enumerate(names)}
    scene = SimpleNamespace(
        engine=e,
        body=names.index,
        top=top.get,
        plate="plate_3",
        items={n: dict(ingredient=n.split("_")[0]) for n in [*names, "ham_r_9"]},
    )
    skills = SimpleNamespace(results=[], scene=scene, human=SimpleNamespace(frame=object(), attached={}))
    monkeypatch.setattr(
        human_recovery.SkillRecovery,
        "obstructions",
        lambda self, h: ["ham_h_1"] if "ham_h_1" in slot["members"] else [],
    )
    monkeypatch.setattr(cs, "_free_in_bowl", lambda scene, topping, arg=None: [])
    monkeypatch.setattr(sk, "pick_from", lambda scene, pieces, human: None)
    monkeypatch.setattr(cs, "_plate_pick", lambda scene, human, item, info: [])

    assert p.failed_tasks(e, skills) == ["ClearPlate_plate_3"]
    assert p.recovery_blocking_layers == {"canape_7": ["ham_h_1"]}
    slot.update(members=["cheese_h_1"], toppings={"cheese": ["cheese_h_1"]})
    p.data.xpos[2] = [0.3, -0.3, 0.0]
    skills.results.append(dict(task="TakeOffLayer_canape_7", ok=True))
    p.data.time = 178.0
    assert p.failed_tasks(e, skills) == [] and p.recovery_blocking_layers == {}
    assert p.access_kept == {"canape_7": "ClearPlate_plate_3"}
    e.canape_access_kept = p.access_kept
    with pytest.raises(sk.SkillError, match="do ClearPlate_plate_3 first"):
        cs.plan("PlaceHam_canape_7", scene, SimpleNamespace(attached={}))
    canape["plate_restorable"] = {"plate_3": ["ham_r_9"]}
    with pytest.raises(sk.SkillError, match="do ClearPlate_plate_3 first"):
        cs._plan_restore("RestoreLayer_canape_7", scene, None, "canape_7")
    canape["plate_restorable"] = {}
    p.data.time = 185.0
    p.failed_tasks(e, skills)
    assert p.access_kept == {"canape_7": "ClearPlate_plate_3"}
    if release == "cleared":
        canape["plate_clutter"] = {}
    elif release == "tried":
        skills.results.append(dict(task="ClearPlate_plate_3", ok=False, motion_error="arrival timeout: lift"))
    else:
        p.data.time = 178.0 + cp.RETRY_AFTER_S
    p.failed_tasks(e, skills)
    assert p.access_kept == {}
    e.canape_access_kept = p.access_kept
    with pytest.raises(sk.SkillError, match="no ham left in its bowl"):
        cs.plan("PlaceHam_canape_7", scene, SimpleNamespace(attached={}))


def test_a_take_off_for_misalignment_keeps_nothing_open(monkeypatch):
    import numpy as np

    names = ["cracker_r_4", "cheese_h_1", "ham_h_1", "cheese_r_2"]
    slot = dict(plate="plate_3", kind="hamcheese", base="cracker_r_4", members=["cheese_h_1"])
    canape = dict(slots={"canape_7": slot}, plate_clutter={"plate_3": ["cheese_r_2"]}, plate_food={"plate_3": names})
    e = SimpleNamespace(state=dict(holders={}, canape=canape))
    p = cp.CollabPartner.__new__(cp.CollabPartner)
    p.data, p.t0 = SimpleNamespace(time=170.0, xpos=np.zeros((len(names), 3))), 0.0
    scene = SimpleNamespace(engine=e, body=names.index, top=lambda n: 0.01 * names.index(n))
    skills = SimpleNamespace(
        results=[dict(task="TakeOffLayer_canape_7", ok=True)],
        scene=scene,
        human=SimpleNamespace(frame=None, attached={}),
    )
    assert p.failed_tasks(e, skills) == [] and p.access_kept == {}
