"""ReturnDish: the person's recovery for an ingredient dish pushed out of its place (collaboration only).

A shared run (s0): the robot dragged sauce_bowl_r_5 onto plate 3 and every plate-3 task failed with "obstruction
sauce_bowl_r_5 persisted after bounded clearing" until the stall stop at 6/9.
"""

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from scripts.run.canape import collab_partner as cp
from cooke.tasks.canape import rules
from cooke.tasks.canape import skills as cs
from cooke.tasks import state_rules
from cooke.human.human_skills import SkillError, SkillScene

ROOT = Path(__file__).resolve().parents[1]
DISH = "sauce_bowl_r_5"


@pytest.fixture(autouse=True)
def v2_task():
    with patch.dict(os.environ, COOKE_TASK_DIR=str(ROOT / "tests/fixtures/state_engine/canape_3x3_v2")):
        state_rules.task_documents.cache_clear() if hasattr(state_rules.task_documents, "cache_clear") else None
        yield
    state_rules.task_documents.cache_clear() if hasattr(state_rules.task_documents, "cache_clear") else None


def dish_world(extra=""):
    """A worktop at z=0 with two dishes (a 70 mm radius disc with a rim) and a cheese slice in sauce_bowl_r_5."""
    dish = ('<body name="prop_{n}" pos="{x} {y} 0.007"><freejoint/>'
            '<geom group="3" type="cylinder" size="0.0697 0.002" pos="0 0 -0.005"/>'
            '<geom group="3" type="box" size="0.002 0.0697 0.005" pos="0.0627 0 0.001"/>'
            '<geom group="3" type="box" size="0.002 0.0697 0.005" pos="-0.0627 0 0.001"/></body>')
    xml = ('<mujoco><worldbody><geom group="3" name="table" type="box" pos="0.6 0 -0.01" size="0.6 0.6 0.01"/>'
           + dish.format(n=DISH, x=0.84, y=0.08) + dish.format(n="sauce_bowl_r_3", x=0.84, y=-0.08)
           + '<body name="prop_cheese_r_1" pos="0.84 0.08 0.006"><freejoint/>'
             '<geom group="3" type="box" size="0.02 0.02 0.002"/></body>'
           + extra + '</worldbody></mujoco>')
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def partner(model, data):
    p = cp.CollabPartner.__new__(cp.CollabPartner)
    p.model, p.data, p.t0 = model, data, 0.0
    p.dish_places = {n: data.xpos[model.body("prop_" + n).id].copy() for n in cs.dishes(model)}
    return p


def skills(touch=(), attached=(), current=None, results=()):
    scene = SimpleNamespace(finger_touch=lambda n: n in touch)
    return SimpleNamespace(scene=scene, human=SimpleNamespace(attached=dict.fromkeys(attached)), current=current,
                           results=list(results))


def move(model, data, name, dx, dy):
    a = model.jnt_qposadr[model.body("prop_" + name).jntadr[0]]
    data.qpos[a:a + 2] += (dx, dy)
    mujoco.mj_forward(model, data)


def test_dishes_are_the_free_ingredient_dishes():
    model, _ = dish_world('<body name="prop_plate_3" pos="0.65 0.22 0"><freejoint/>'
                          '<geom group="3" type="cylinder" size="0.1 0.005"/></body>')
    assert cs.dishes(model) == ["sauce_bowl_r_3", DISH]


def test_a_dish_away_from_its_place_is_displaced_after_it_settles():
    model, data = dish_world()
    p, e = partner(model, data), SimpleNamespace()
    p.displaced_dishes(e, skills())
    assert e.canape_dish_displaced == [] and e.canape_dish_home == ["sauce_bowl_r_3", DISH]
    move(model, data, DISH, -0.122, 0.21)
    p.displaced_dishes(e, skills())
    assert e.canape_dish_displaced == [] and e.canape_dish_home == ["sauce_bowl_r_3"]
    data.time += cp.CLUTTER_HOLD_S
    p.displaced_dishes(e, skills())
    assert e.canape_dish_displaced == [DISH]
    assert e.canape_dish_places[DISH][:2] == pytest.approx([0.84, 0.08])


def test_a_nudged_dish_is_not_displaced():
    model, data = dish_world()
    p, e = partner(model, data), SimpleNamespace()
    move(model, data, DISH, 0.02, 0.0)
    p.displaced_dishes(e, skills())
    data.time += cp.CLUTTER_HOLD_S
    p.displaced_dishes(e, skills())
    assert e.canape_dish_displaced == [] and DISH in e.canape_dish_home


def test_a_dish_the_robot_touches_or_the_person_holds_is_not_offered():
    model, data = dish_world()
    p, e = partner(model, data), SimpleNamespace()
    move(model, data, DISH, -0.12, 0.2)
    for _ in range(3):
        p.displaced_dishes(e, skills(touch={DISH}))
        data.time += cp.CLUTTER_HOLD_S
    assert e.canape_dish_displaced == []
    p.displaced_dishes(e, skills(attached={DISH}))
    data.time += cp.CLUTTER_HOLD_S
    p.displaced_dishes(e, skills(attached={DISH}))
    assert e.canape_dish_displaced == [] and DISH not in e.canape_dish_home and e.canape_dish_held == [DISH]
    p.displaced_dishes(e, skills())
    assert e.canape_dish_displaced == []
    data.time += cp.CLUTTER_HOLD_S
    p.displaced_dishes(e, skills())
    assert e.canape_dish_displaced == [DISH]


def test_an_obstruction_failure_offers_the_dish_at_once_and_its_tasks_again_once_it_is_back():
    model, data = dish_world()
    p, e = partner(model, data), SimpleNamespace()
    engine = SimpleNamespace(state=dict(canape=dict(slots={})))
    move(model, data, DISH, -0.015, 0.0)
    failed = dict(task="ClearPlate_plate_3", ok=False, motion_error=f"obstruction {DISH} persisted after bounded clearing")
    s = skills(results=[failed, failed])
    assert p.failed_tasks(engine, s) == ["ClearPlate_plate_3"]
    p.displaced_dishes(e, s)
    assert e.canape_dish_displaced == [DISH]
    s.current = dict(task=f"ReturnDish_{DISH}", info=dict(item=DISH, return_to=[0.84, 0.08, 0.0]))
    p.displaced_dishes(e, s)
    assert DISH in e.canape_dish_home
    s.current = None
    s.results.append(dict(task=f"ReturnDish_{DISH}", ok=True))
    assert p.failed_tasks(engine, s) == []


def test_a_dish_returned_beside_its_place_belongs_there_now():
    model, data = dish_world()
    p, e = partner(model, data), SimpleNamespace()
    move(model, data, DISH, -0.12, 0.2)
    data.time += cp.CLUTTER_HOLD_S
    s = skills(current=dict(task=f"ReturnDish_{DISH}", info=dict(item=DISH, return_to=[0.80, 0.0, 0.0])),
               attached={DISH})
    p.displaced_dishes(e, s)
    move(model, data, DISH, 0.08, -0.28)
    p.displaced_dishes(e, skills())
    assert DISH in e.canape_dish_home and e.canape_dish_displaced == []
    assert e.canape_dish_places[DISH][:2] == pytest.approx([0.80, 0.0])


def test_displaced_dish_grounds_return_dish():
    atomics = state_rules.task_documents()[1]["atomics"]
    assert "ReturnDish" in atomics and DISH in atomics["ReturnDish"]["skill"]["catalogue"]["variants"]
    places = {DISH: [0.84, 0.08, 0.0], "sauce_bowl_r_3": [0.84, -0.08, 0.0]}
    state = dict(holders={}, where={}, canape=dict(slots={}, dish_displaced=[DISH], dish_home=["sauce_bowl_r_3"],
                                                   dish_places=places, dish_held=[]))
    facts = rules.observed_facts(None, state, {})
    assert ("dish_displaced", DISH) in facts and ("dish_home", "sauce_bowl_r_3") in facts
    assert ("released", DISH) in facts
    held = dict(state, canape=dict(state["canape"], dish_held=[DISH]))
    assert ("released", DISH) not in rules.observed_facts(None, held, {})
    task = rules.grounded_task("0", f"ReturnDish_{DISH}", dict(item=DISH), None, state)
    assert set(task.pre) <= facts and not set(task.success) <= facts
    back = dict(state, canape=dict(slots={}, dish_displaced=[], dish_home=[DISH]))
    assert set(task.success) <= rules.observed_facts(None, back, {})


def test_return_dish_is_offered_only_in_collaboration_with_a_one_line_description():
    model, _ = dish_world()
    scene = SimpleNamespace(model=model, of=lambda kind: [], engine=SimpleNamespace(canape_cfg={"plates": {}}))
    with patch.dict(os.environ, CANAPE_COLLAB="0"):
        assert not any(t.startswith("ReturnDish") for t in cs.catalogue(scene))
    with patch.dict(os.environ, CANAPE_COLLAB="1"):
        text = cs.catalogue(scene)[f"ReturnDish_{DISH}"]
    assert "pushed out of place" in text and "back where it belongs" in text and "\n" not in text


def spot_scene(model, data, where=None):
    state = dict(where=where or {"cheese_r_1": f"bowl:{DISH}"}, holders={})
    return SkillScene(model, data, items={}, engine=SimpleNamespace(state=state))


def person(reach_x=1.0):
    """A stand-in for the person's executor: shoulders near x=0, a hand that reaches pinch points up to reach_x."""
    frame = SimpleNamespace(world_point=lambda p: np.asarray(p, float))
    asked = []

    def preview_reach(step):
        point = step(h)["l"]
        asked.append((point["x"], point["y"]))
        return point["x"] <= reach_x

    h = SimpleNamespace(body=SimpleNamespace(T=np.eye(4)), frame=frame, data=SimpleNamespace(qpos=np.zeros(3)),
                        base_adr=[0, 1, 2], preview_reach=preview_reach)
    h.frame.point = lambda p: np.asarray(p, float)
    return h, asked


def test_the_dish_goes_back_to_its_place_when_it_is_free_and_reachable():
    model, data = dish_world()
    place = data.xpos[model.body("prop_" + DISH).id].copy()
    move(model, data, DISH, -0.12, 0.2)
    h, _ = person()
    xy, surface = cs._dish_spot(spot_scene(model, data), h, DISH, "l", place)
    assert xy == pytest.approx(place[:2]) and surface == pytest.approx(0.0, abs=1e-3)


def test_a_taken_or_unreachable_place_gives_the_nearest_free_reachable_spot():
    model, data = dish_world('<body name="prop_cracker_r_6" pos="0.84 0.09 0.004"><freejoint/>'
                             '<geom group="3" type="box" size="0.02 0.02 0.004"/></body>')
    place = data.xpos[model.body("prop_" + DISH).id].copy()
    move(model, data, DISH, -0.12, 0.25)
    move(model, data, "cheese_r_1", -0.12, 0.25)
    h, asked = person(reach_x=0.80)
    xy, _ = cs._dish_spot(spot_scene(model, data), h, DISH, "l", place)
    radius = 0.0697
    assert np.linalg.norm(xy - [0.84, 0.09]) >= radius + 0.02 + cs.DISH_GAP_M - 1e-6
    assert np.linalg.norm(xy - [0.84, -0.08]) >= 2 * radius + cs.DISH_GAP_M - 1e-6
    assert xy[0] + (radius - 0.007) * cs._toward_person(h, "l", xy)[0] <= 0.80 + 1e-6
    assert np.linalg.norm(xy - place[:2]) <= cs.DISH_SPOT_M
    h, _ = person(reach_x=0.0)
    xy, _ = cs._dish_spot(spot_scene(model, data), h, DISH, "l", place)
    assert np.linalg.norm(xy + (radius - 0.007) * cs._toward_person(h, "l", xy) - [0.0, 0.16]) <= cs.DISH_ARM_M
    h.body.T[0, 3] = -1.0
    with pytest.raises(SkillError):
        cs._dish_spot(spot_scene(model, data), h, DISH, "l", place)


def test_the_test_fixture_moves_a_dish_with_its_food_onto_a_plate_edge():
    model, data = dish_world('<body name="prop_plate_3" pos="0.65 0.22 0.005"><freejoint/>'
                             '<geom group="3" type="cylinder" size="0.1 0.005"/></body>')
    p = partner(model, data)
    placed = p.place_test_clutter(f"{DISH}:plate_3:0.068:0.070")
    assert placed[0]["dish_moved"] == ["cheese_r_1"]
    dish, cheese = (data.xpos[model.body("prop_" + n).id] for n in (DISH, "cheese_r_1"))
    assert dish[:2] == pytest.approx([0.718, 0.29]) and cheese[:2] == pytest.approx([0.718, 0.29])
    assert dish[2] - 0.007 == pytest.approx(0.010 + 0.005, abs=1e-6)
    assert p.dish_places[DISH][:2] == pytest.approx([0.84, 0.08])


def test_food_lying_in_a_dragged_dish_is_not_plate_clutter():
    """A recorded run: while sauce_bowl_r_5 lay on plate 3, its cheeses were listed as plate-3 clutter (ClearPlate)."""
    p = cp.CollabPartner.__new__(cp.CollabPartner)
    p.data, p.t0 = SimpleNamespace(time=10.0, xpos=np.zeros((4, 3))), 0.0
    p.task_doc = {"canapes": {"hamcheese": {"base": "cracker"}}}
    p._fits = lambda scene, plate, item, occupied: True
    slots = {"canape_7": dict(plate="plate_3", kind="hamcheese", base=None, members=[], toppings={})}
    e = SimpleNamespace(state=dict(canape=dict(slots=slots, plate_food={"plate_3": ["cheese_r_1", "olive_r_2"]}),
                                   holders={}, where={"cheese_r_1": f"bowl:{DISH}", "olive_r_2": "plate:plate_3"}))
    scene = SimpleNamespace(of=lambda food: ["cracker_h_9"], body=lambda name: 0)
    p.plate_clutter(e, scene)
    p.data.time += cp.CLUTTER_HOLD_S
    assert p.plate_clutter(e, scene) == {"plate_3": ["olive_r_2"]}


@pytest.mark.parametrize("home", [True, False])
def test_food_leaning_from_a_dish_at_home_onto_the_plate_is_plate_clutter(home):
    """Recorded s3: the robot dropped ham_r_2 between cracker_source_r_1 (in its place) and plate 3. The engine counted
    it on plate 3 (contact) but in the dish (centre), so menu_on_plate never held and ClearPlate was never offered."""
    p = cp.CollabPartner.__new__(cp.CollabPartner)
    p.data, p.t0 = SimpleNamespace(time=10.0, xpos=np.zeros((4, 3))), 0.0
    p.task_doc = {"canapes": {"hamcheese": {"base": "cracker"}}}
    p._fits = lambda scene, plate, item, occupied: True
    slots = {
        "canape_7": dict(
            plate="plate_3",
            kind="hamcheese",
            base="cracker_r_2",
            members=["cheese_r_3", "ham_h_2"],
            toppings={},
            complete=True,
        )
    }
    canape = dict(
        slots=slots,
        plate_food={"plate_3": ["cheese_r_3", "cracker_r_2", "ham_h_2", "ham_r_2"]},
        dish_home=["cracker_source_r_1"] if home else [],
    )
    e = SimpleNamespace(state=dict(canape=canape, holders={}, where={"ham_r_2": "bowl:cracker_source_r_1"}))
    scene = SimpleNamespace(of=lambda food: ["cracker_h_9"], body=lambda name: 0)
    p.plate_clutter(e, scene)
    p.data.time += cp.CLUTTER_HOLD_S
    assert p.plate_clutter(e, scene) == ({"plate_3": ["ham_r_2"]} if home else {})


def test_a_task_a_loose_food_piece_blocked_waits_until_the_piece_moves():
    model, data = dish_world()
    p = partner(model, data)
    engine = SimpleNamespace(state=dict(canape=dict(slots={})))
    failed = dict(task="PlaceCracker_canape_3", ok=False,
                  motion_error="obstruction cheese_r_1 persisted after bounded clearing")
    s = skills(results=[failed])
    s.scene.body = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_XBODY, "prop_" + n)
    assert p.failed_tasks(engine, s) == ["PlaceCracker_canape_3"]
    data.time = cp.RETRY_AFTER_S + 1.0
    assert p.failed_tasks(engine, s) == ["PlaceCracker_canape_3"]
    a = model.jnt_qposadr[model.body("prop_cheese_r_1").jntadr[0]]
    data.qpos[a] += 0.05
    mujoco.mj_forward(model, data)
    assert p.failed_tasks(engine, s) == []


def test_a_blocker_that_is_no_body_withholds_nothing():
    model, data = dish_world()
    p = partner(model, data)
    engine = SimpleNamespace(state=dict(canape=dict(slots={})))
    failed = dict(task="PlaceCracker_canape_3", ok=False, motion_error="obstruction ghost_r_9 persisted after bounded clearing")
    s = skills(results=[failed])
    s.scene.body = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_XBODY, "prop_" + n)
    assert p.failed_tasks(engine, s) == []


def test_a_placement_that_just_succeeded_is_not_offered_again_while_it_settles():
    model, data = dish_world()
    p = partner(model, data)
    engine = SimpleNamespace(state=dict(canape=dict(slots={"canape_4": dict(base="cucumber_h_1", members=[])})))
    s = skills(results=[dict(task="PlaceShrimp_canape_4", ok=True, item="shrimp_h_1")])
    assert p.failed_tasks(engine, s) == ["PlaceShrimp_canape_4"]
    data.time = cp.JUST_PLACED_S + 0.1
    assert p.failed_tasks(engine, s) == []


def test_a_task_an_assembly_piece_blocks_waits_until_the_piece_moves():
    model, data = dish_world()
    p = partner(model, data)
    engine = SimpleNamespace(state=dict(canape=dict(slots={})))
    failed = dict(task="ClearPlate_plate_3", ok=False,
                  motion_error="obstruction cheese_r_1 belongs to the current assembly; a separate task is required")
    s = skills(results=[failed])
    s.scene.body = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_XBODY, "prop_" + n)
    assert p.failed_tasks(engine, s) == ["ClearPlate_plate_3"]


@pytest.mark.parametrize("reason_to_withhold", [None, "held", "no_clutter", "other_plate", "moved"])
def test_measured_assembly_blocker_gets_top_down_removal_only_while_needed(reason_to_withhold):
    model, data = dish_world()
    p = partner(model, data)
    state = dict(holders={}, canape=dict(
        slots={"canape_8": dict(plate="plate_3", base="cracker_r_4", members=["cheese_r_1", "ham_r_4"])},
        plate_clutter={"plate_3": ["cheese_r_2"]}, plate_food={"plate_3": ["cheese_r_2", "cheese_r_1"]}))
    engine = SimpleNamespace(state=state)
    failed = dict(task="ClearPlate_plate_3", ok=False,
                  motion_error="obstruction cheese_r_1 belongs to the current assembly; a separate task is required")
    s = skills(results=[failed])
    s.scene.body = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_XBODY, "prop_" + n)
    p.failed_tasks(engine, s)
    if reason_to_withhold == "held":
        state["holders"] = {"cheese_r_1": ["robot", "left"]}
    elif reason_to_withhold == "no_clutter":
        state["canape"]["plate_clutter"] = {}
    elif reason_to_withhold == "other_plate":
        state["canape"]["slots"]["canape_8"]["plate"] = "plate_1"
    elif reason_to_withhold == "moved":
        move(model, data, "cheese_r_1", .05, 0)
    p.failed_tasks(engine, s)
    assert p.recovery_blocking_layers == ({"canape_8": ["cheese_r_1"]} if reason_to_withhold is None else {})
    if reason_to_withhold is not None:
        return
    state["canape"]["recovery_blocking_layers"] = p.recovery_blocking_layers
    facts = rules.observed_facts(None, state, {})
    assert ("top_requires_removal", "ham_r_4", "canape_8") in facts
    assert ("top_over_misaligned", "ham_r_4", "canape_8") not in facts
    diagnosis = p.recovery_diagnosis(state["canape"])["canape_8"]
    assert diagnosis["root_item"] == "cheese_r_1" and diagnosis["remove_root_too"]
    assert diagnosis["remove_above_top_first"] == ["ham_r_4"]
    assert diagnosis["next_task"] == "TakeOffLayer_canape_8"
    state["canape"]["slots"]["canape_8"]["members"].pop()
    assert ("top_requires_removal", "cheese_r_1", "canape_8") in rules.observed_facts(None, state, {})
    task = rules.grounded_task("0", "TakeOffLayer_canape_8", dict(item="cheese_r_1"), None, state)
    assert any("top_requires_removal" in str(pre) for pre in task.pre)


def test_a_dish_is_picked_like_a_bowl_although_it_is_no_food_item():
    """Recorded runs (s3/s4): bowl_pick looked the dish up in scene.items (the food list) and raised KeyError."""
    from cooke.human import bowl_skill_motion as bm

    scene = SimpleNamespace(
        items={"cheese_r_1": dict(kind="cheese"), "board": dict(kind="support")},
        centre=lambda _: np.array([0.84, 0.08, 1.0]),
        plate="plate_3",
        top=lambda _: 0.95,
    )
    assert not bm.is_support(scene, DISH) and bm.is_support(scene, "board")
    names = [p.get("name") for p in bm.bowl_pick(scene, SimpleNamespace(natural=None), DISH, {})]
    assert "approach above the piece" in names
    assert "lift beside the support" not in names and "enter the exposed edge" not in names


def test_a_bound_base_in_the_way_is_retried_after_the_short_window():
    model, data = dish_world(
        '<body name="prop_cracker_r_5" pos="0.6 0.2 0.005"><freejoint/>'
        '<geom group="3" type="box" size="0.02 0.02 0.002"/></body>'
    )
    p = partner(model, data)
    engine = SimpleNamespace(
        state=dict(canape=dict(slots={"canape_8": dict(plate="plate_3", base="cracker_r_5", members=[])}))
    )
    failed = dict(
        task="ClearPlate_plate_3",
        ok=False,
        motion_error="obstruction cracker_r_5 belongs to the current assembly; a separate task is required",
    )
    s = skills(results=[failed])
    s.scene.body = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_XBODY, "prop_" + n)
    assert p.failed_tasks(engine, s) == ["ClearPlate_plate_3"]
    data.time = cp.RETRY_AFTER_S - 1.0
    assert p.failed_tasks(engine, s) == ["ClearPlate_plate_3"]
    data.time = cp.RETRY_AFTER_S + 1.0
    assert p.failed_tasks(engine, s) == []
