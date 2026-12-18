"""3x3 사람 계획의 소유권, 세 접시, 메뉴별 스킬 및 실제 아래층 좌표 계약."""

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from cooke.tasks.canape import skills
from cooke.human.human_skills import SkillError, SkillScene

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def scene(monkeypatch):
    monkeypatch.setenv("COOKE_TASK_DIR", str(ROOT / "tests/fixtures/state_engine/canape_3x3"))
    ingredients = (
        "cracker",
        "cucumber",
        "salmon",
        "shrimp",
        "dill",
        "cheese",
        "ham",
        "olive",
        "piping_bag",
    )
    items = {
        f"{kind}_{side}_1": dict(
            ingredient=kind, kind="tool" if kind == "piping_bag" else "topping"
        )
        for kind in ingredients
        for side in ("h", "r")
    }
    where = {n: "bowl:sauce_bowl_" + ("h" if "_h_" in n else "r") for n in items}
    obj = SimpleNamespace(
        items=items,
        actor_label="person",
        plate="plate_1",
        reserved_items=set(),
        engine=SimpleNamespace(
            state=dict(where=where, holders={}, canape=dict(slots={})),
            canape_cfg=dict(
                plates={"canape_5": "plate_2"}, places={"canape_5": np.array([0.02, 0])}
            ),
        ),
        data=SimpleNamespace(
            xpos=np.array([[0.0, 0, 0], [1.0, 2, 0.1], [-1.0, 2, .1]]),
            xmat=np.array(
                [np.eye(3).ravel(), np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]).ravel(), np.eye(3).ravel()]
            ),
        ),
    )
    obj.of = lambda ingredient: [n for n, spec in items.items() if spec["ingredient"] == ingredient]
    obj.in_play = lambda name: True
    obj.body = lambda name: {"plate_1": 0, "plate_2": 1, "plate_3": 2}[name]
    obj.top = lambda name: {
        "plate_1": 0.01,
        "plate_2": 0.12,
        "cucumber_h_1": 0.14,
        "shrimp_h_1": 0.16,
    }.get(name, 0.03)
    obj.centre = lambda name: np.array(
        {"cucumber_h_1": [1.01, 2.01, 0.13], "shrimp_h_1": [1.015, 2.012, 0.15]}[name]
    )
    return obj


def test_three_menus_have_exactly_36_atomics(scene):
    tasks = skills.catalogue(scene)
    assert len(tasks) == 36
    assert "PlaceSalmon_canape_1" in tasks
    assert (
        "PlaceCheese_canape_7" in tasks
        and "PlaceHam_canape_7" in tasks
        and "PlaceOlive_canape_7" in tasks
    )
    assert "PipeCheese_canape_7" not in tasks
    assert not any("RollSalmon" in name or "SalmonRoll" in name for name in tasks)


def test_bowl_and_bag_candidates_follow_actor_not_nearest_side(scene):
    assert skills._free_in_bowl(scene, "shrimp") == ["shrimp_h_1"]
    assert skills._piping_bag(scene) == "piping_bag_h_1"
    scene.actor_label = "person:other"
    assert skills._free_in_bowl(scene, "shrimp") == ["shrimp_r_1"]
    assert skills._piping_bag(scene) == "piping_bag_r_1"
    assert skills._free_in_bowl(scene, "shrimp", "shrimp_h_1") == []
    scene.reserved_items.add("piping_bag_r_1")
    with pytest.raises(SkillError):
        skills._piping_bag(scene)
    scene.engine.state["holders"]["shrimp_r_1"] = ["robot", "left"]
    assert skills._free_in_bowl(scene, "shrimp") == []
    scene.actor_label = "unknown"
    assert skills._free_in_bowl(scene, "shrimp") == []


def test_slot_tracks_its_own_moving_rotated_plate(scene):
    np.testing.assert_allclose(skills.place_xy(scene, "canape_5"), [1.0, 2.02])
    assert skills.place_top(scene, "canape_5") == 0.12
    scene.data.xpos[1, 0] += 0.03
    np.testing.assert_allclose(skills.place_xy(scene, "canape_5"), [1.03, 2.02])


def test_upper_layer_follows_observed_lower_layer(scene):
    scene.engine.state["canape"]["slots"]["canape_5"] = dict(
        base="cucumber_h_1", members=["shrimp_h_1"]
    )
    np.testing.assert_allclose(skills.topping_xy(scene, "canape_5"), [1.015, 2.012])
    assert skills.place_top(scene, "canape_5") == 0.16


def test_new_base_chooses_free_plate_position_not_logical_id_coordinate(scene):
    cfg = scene.engine.canape_cfg
    cfg["places"].update(canape_4=np.array([0.02, -0.056]),
                         canape_6=np.array([0.02, 0.056]))
    cfg["plates"].update(canape_4="plate_2", canape_6="plate_2")
    scene.engine.state["canape"]["plate_food"] = {"plate_2": ["cucumber_h_1"]}
    preferred = skills.place_xy(scene, "canape_5")
    chosen = skills.base_xy(scene, "canape_5")
    assert np.linalg.norm(chosen - scene.centre("cucumber_h_1")[:2]) > np.linalg.norm(
        preferred - scene.centre("cucumber_h_1")[:2]
    )


def test_new_rigid_salmon_uses_bowl_plan_without_rolled_fact(scene):
    scene.engine.state["canape"]["slots"]["canape_1"] = dict(base="cracker_h_1", members=[])
    with (
        patch(
            "cooke.human.human_skills.pick_from",
            side_effect=lambda s, names, human=None: names[0],
        ),
        patch(
            "cooke.tasks.canape.bowl_motion.bowl_pick",
            return_value=[{"phase": "pick"}],
        ),
        patch(
            "cooke.tasks.canape.bowl_motion.bowl_place",
            return_value=[{"phase": "place"}],
        ),
    ):
        phases, info = skills.plan("PlaceSalmon_canape_1", scene, SimpleNamespace())
    assert info["item"] == "salmon_h_1"
    assert info["target"] == "cracker_h_1"
    assert [p["phase"] for p in phases] == ["pick", "place"]


def test_scene_plate_comes_from_observer_and_explicit_override_wins():
    engine = SimpleNamespace(items=[], serving_plate=dict(name="plate_1", body=4))
    assert SkillScene.from_engine(None, None, engine).plate == "plate_1"
    assert (
        SkillScene.from_engine(None, None, engine, plate="another_plate").plate == "another_plate"
    )


def test_legacy_names_and_plate_mapping_remain_available(scene):
    with patch.dict(
        os.environ, COOKE_TASK_DIR=str(ROOT / "tests/fixtures/state_engine/canape_v1")
    ):
        tasks = skills.catalogue(scene)
        assert any(name.startswith("PlaceSalmonRoll_") for name in tasks)
        assert skills._piping_bag(scene) == "cream_cheese_piping_bag"


def test_low_base_release_uses_current_bottom_and_keeps_clearance_modes(scene, monkeypatch):
    monkeypatch.setattr(skills, "plate_surface_height", lambda *args: .12)
    scene.box = lambda name: (np.array([0, 0, 0.12]), np.array([0, 0, 0.14]))
    old = skills.base_drop(scene, "cucumber_h_1", "canape_5")
    low = skills.base_drop(scene, "cucumber_h_1", "canape_5", 0.004)
    assert old[2] == pytest.approx(0.12 + 0.035)
    assert low[2] == pytest.approx(0.12 + 0.01 + 0.004)
    scene.box = lambda name: (np.array([0, 0, 0.11]), np.array([0, 0, 0.15]))
    tilted = skills.base_drop(scene, "cucumber_h_1", "canape_5", 0.004)
    assert tilted[2] == pytest.approx(low[2] + 0.01)


def test_native_plate_floor_ignores_rim_and_transparent_visual_geometry():
    model = mujoco.MjModel.from_xml_string("""<mujoco><asset>
      <mesh name="floor" vertex="-.05 -.05 -.001  .05 -.05 -.001  .05 .05 -.001  -.05 .05 -.001
                                 -.05 -.05 .001   .05 -.05 .001   .05 .05 .001   -.05 .05 .001"/>
      </asset><worldbody><body name="prop_plate_1" pos=".2 .3 .1">
        <geom type="mesh" mesh="floor" rgba="1 1 1 0"/>
        <geom type="box" pos=".07 0 .02" size=".01 .05 .01"/>
        <geom type="box" pos="0 0 .05" size=".05 .05 .01" contype="0" conaffinity="0"/>
      </body></worldbody></mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    scene = SkillScene(model, data, {})
    rgba, qpos = model.geom_rgba.copy(), data.qpos.copy()
    assert scene.top("plate_1") == pytest.approx(0.13)
    assert skills.plate_surface_height(scene, "plate_1", [0.2, 0.3]) == pytest.approx(0.101)
    assert skills.plate_surface_height(scene, "plate_1", [0.27, 0.3]) == pytest.approx(0.13)
    with pytest.raises(SkillError, match="no native plate surface"):
        skills.plate_surface_height(scene, "plate_1", [0.4, 0.3])
    np.testing.assert_array_equal(model.geom_rgba, rgba)
    np.testing.assert_array_equal(data.qpos, qpos)


def test_human_cucumber_height_uses_target_surface_not_high_plate_guard(monkeypatch):
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <body name="prop_plate_2"><geom type="box" size=".08 .08 .002"/>
        <geom type="box" pos=".09 0 .04" size=".005 .08 .04"/></body>
      <body name="prop_cucumber_h_1" pos=".3 0 .1"><freejoint/>
        <geom type="cylinder" size=".02 .004"/></body>
    </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    engine = SimpleNamespace(canape_cfg={'plates': {'canape_5': 'plate_2'}})
    scene = SkillScene(model, data, {}, engine=engine)
    monkeypatch.setattr(skills, '_planned_base_xy', lambda scene, place: np.zeros(2))
    qpos, masks = data.qpos.copy(), model.geom_contype.copy()
    scene.actor_label = 'person'
    assert scene.top('plate_2') == pytest.approx(.08)
    assert skills.base_drop(scene, 'cucumber_h_1', 'canape_5', .004)[2] == pytest.approx(.010)
    assert skills.base_support_height(scene, 'canape_5') == pytest.approx(.002)
    scene.actor_label = 'robot'
    assert skills.base_drop(scene, 'cucumber_h_1', 'canape_5', .004)[2] == pytest.approx(.088)
    np.testing.assert_array_equal(data.qpos, qpos)
    np.testing.assert_array_equal(model.geom_contype, masks)


@pytest.mark.parametrize("profile", ["canape"])
@pytest.mark.parametrize("slot", ["canape_2", "canape_8"])
@pytest.mark.parametrize("face_up", [False, True])
def test_continuous_cracker_profile_keeps_native_floor_and_descent_guards(scene, monkeypatch, profile, slot, face_up):
    from cooke.tasks.canape.reaching import ReachProfile
    from cooke.human import human_skills as sk

    monkeypatch.delenv("CANAPE_CONTINUOUS_SLICE", raising=False)
    monkeypatch.setenv("CANAPE_CRACKER_FACE_UP", "1" if face_up else "0")
    scene.engine.state["where"]["cracker_h_1"] = "bread_shelf"
    scene.engine.canape_cfg["places"][slot] = np.zeros(2)
    scene.engine.canape_cfg["plates"][slot] = "plate_1" if slot == "canape_2" else "plate_3"
    monkeypatch.setattr(sk, "away_from_bottles", lambda scene, names: names[0])
    monkeypatch.setattr(sk, "over_the_bottles", lambda *args: {})
    monkeypatch.setattr(sk, "lift_clear", lambda *args: lambda h: None)
    monkeypatch.setattr(skills, "plate_surface_height", lambda *args: .101)
    captured = {}

    def lay(scene, item, target_xy, base_z, **options):
        captured.update(options, native_floor=base_z())
        return []

    monkeypatch.setattr(skills.canape_slice_motion, "lay_slice", lay)
    human = SimpleNamespace(
        grab_points={}, reach_profile=ReachProfile(name=profile, closed_loop_slice=True)
    )
    skills.plan("PlaceCracker_" + slot, scene, human)
    release_ready = captured.pop("release_ready")
    assert callable(release_ready)
    assert release_ready(human) is False
    assert captured == dict(
        smooth_turn=True, guarded_descent=True, refine_height=True,
        continuous_descent=False,
        face_up=face_up and slot == "canape_2",
        smooth_descent=True,
        closed_loop=True, precise=True, clearance=.004, native_floor=.101,
        stable_waist=False,
    )


@pytest.mark.parametrize("profile", ["canape"])
@pytest.mark.parametrize("target_gap,max_gap", [(.003, .005), (.012, .014)])
def test_measured_dill_follows_admitted_lower_layer_only(scene, monkeypatch, profile, target_gap, max_gap):
    from cooke.tasks.canape import bowl_motion as bowl_skill_motion
    from cooke.tasks.canape.reaching import ReachProfile
    from cooke.human import human_skills as sk

    row = dict(base="cucumber_h_1", members=["shrimp_h_1"])
    scene.engine.state["canape"]["slots"]["canape_5"] = row
    monkeypatch.setattr(sk, "pick_from", lambda scene, names, human=None: names[0])
    monkeypatch.setattr(bowl_skill_motion, "bowl_pick", lambda *a: [])
    captured = {}

    def place(scene, item, drop, **options):
        captured.update(options, drop=drop)
        return []

    monkeypatch.setattr(bowl_skill_motion, "bowl_place", place)
    human = SimpleNamespace(reach_profile=ReachProfile(
        name=profile, closed_loop_slice=True,
        garnish_clearance_m=target_gap, garnish_max_gap_m=max_gap))
    skills.plan("PlaceDill_canape_5", scene, human)
    assert captured["bottom_clearance"] == target_gap
    assert captured["refine_low"]
    assert captured["orient_low_garnish"]
    assert captured["max_release_gap_m"] == max_gap
    assert captured["support_top"]() == pytest.approx(.16)
    row["members"].append("dill_h_1")
    original_top = scene.top
    scene.top = lambda name: .9 if name == "dill_h_1" else original_top(name) + .002
    assert captured["support_top"]() == pytest.approx(.162)
    np.testing.assert_allclose(captured["drop"](), [1.015, 2.012, .174])
