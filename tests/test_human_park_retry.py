"""Model-free regressions for the blocked toast park and interrupted sauce return."""

from types import SimpleNamespace as NS

import mujoco
import numpy as np
import pytest

from cooke.human import human_skills as sk
from cooke.tasks.sandwich import skills as sandwich_skills
from cooke.human import skill_geometry


def test_failed_park_offers_a_reachable_free_table_footprint_and_keeps_the_grasp(monkeypatch):
    from cooke.kitchen.props import geom_points

    model = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody>
      <geom name="surface" type="box" size=".6 .45 .05"/>
      <body name="own" pos="-.24 0 .065"><geom type="box" size=".13 .13 .015"/></body>
      <body name="clutter" pos="-.24 0 .12"><freejoint/><geom type="box" size=".13 .13 .04"/></body>
      <body name="other" pos=".24 0 .065"><geom type="box" size=".13 .13 .015"/></body>
      <body name="bread" pos=".24 0 .26"><freejoint/><geom type="box" size=".04 .04 .009"/></body>
    </worldbody></mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    def geoms(name):
        return np.flatnonzero(model.geom_bodyid == model.body(name).id)

    def box(name):
        p = geom_points(model, data, geoms(name))
        return p.min(0), p.max(0)

    skills = object.__new__(sk.HumanTaskExecutor)
    skills.data, skills.model, skills.pnp_replay = data, model, None
    floor = model.geom("surface").id
    surface = dict(name="table", low=np.array([-0.6, -0.45, -0.05]), high=np.array([0.6, 0.45, 0.05]), geoms=[floor])
    skills.engine = NS(containers={"board": [dict(name="own"), dict(name="other")]}, work_surface=surface)
    skills.scene = NS(
        items={"bread": dict(kind="bread"), "clutter": dict(kind="whole")},
        board="own",
        geoms=geoms,
        model=model,
        data=data,
        engine=skills.engine,
        body=lambda n: model.body(n).id,
        box=box,
        centre=lambda n: np.mean(box(n), axis=0),
        in_play=lambda n: True,
    )
    skills.human = NS(attached={"bread": ("r",)}, failed=None, board_spot=True)
    skills.current = dict(task="PutDownHeld", info=dict(on="other", placement_xy=[0.24, 0.0]))
    monkeypatch.setattr(skill_geometry, "all_bystanders", lambda *args: {})
    skills.parking_reachable = lambda item, on, xy, **kw: on == "other" or (on == "table" and xy[0] < 0)
    assert [p["on"] for p in skills.put_down_offer()["destinations"]] == ["other"]
    skills.human.failed = "gave up after 15 s: the robot kept your way blocked"
    opts = skills.put_down_offer()["destinations"]
    assert opts[0]["command_destination"] == "table"
    xy = np.array(opts[0]["xy"])
    assert xy[0] < 0 and np.any(np.abs(xy - [-0.24, 0]) > 0.17)
    assert all(np.linalg.norm(np.array(p["xy"]) - [0.24, 0]) >= 0.12 for p in opts)
    assert skills.parking_height("table") == 0.05
    assert skills.human.attached == {"bread": ("r",)}
    skills.human.board_spot = False
    assert [p["on"] for p in skills.put_down_offer()["destinations"]] == ["other"]


def test_stop_and_resume_sauce_return_uses_original_home_and_refuses_to_release_on_board(monkeypatch):
    from cooke.human import bowl_skill_motion as bowl

    home = np.array([0.659, 0.431, 0.073])
    centre = home.copy()
    scene = NS(
        of=lambda _: ["ketchup"],
        centre=lambda _: centre,
        box=lambda _: (centre - [0.024, 0.024, 0.088], centre + [0.024, 0.024, 0.088]),
        engine=NS(assembly=lambda *args: {"closed": False, "bottom": "bread"}),
    )
    monkeypatch.setattr(skill_geometry, "carry_path", lambda *a: dict(out=[], back=[], bottom_z=0.25))
    monkeypatch.setattr(skill_geometry, "bystanders", lambda *args: {})
    monkeypatch.setattr(sandwich_skills, "supports_recovery", lambda task: False)
    h = NS(sauce_approach=True, release_checks={}, attached={"ketchup": ("l",)})
    real_place = bowl.bowl_place
    measured = {}

    def place(scene, item, drop, *, support_z):
        measured.update(point=drop, support=support_z)
        return real_place(scene, item, drop, support_z=support_z)

    monkeypatch.setattr(bowl, "bowl_place", place)
    phases, info = sk._plan_sauce("SqueezeSauce_ketchup", scene, h)
    centre[:] = [0.435, 0.125, 0.083]
    assert np.allclose(measured["point"]()[:2], home[:2])
    assert measured["support"]() == pytest.approx(home[2] - 0.088)
    assert not any(p.get("name") == "park sauce bottle nearby" for p in phases)
    release = next(p for p in phases if p.get("name") == "release the piece")
    with pytest.raises(sk.SkillError, match="did not reach the destination"):
        release["steps"][0](h)
    assert "ketchup" in h.attached and info["home"] is not centre
    measured.clear()
    h.sauce_approach = False
    se, _ = sk._plan_sauce("SqueezeSauce_ketchup", scene, h)
    assert any(p.get("name") == "park sauce bottle nearby" for p in se) and not measured


def test_explicit_bottle_park_only_offers_the_supply_area(monkeypatch):
    from cooke.human.human_recovery import SkillRecovery

    skills = object.__new__(sk.HumanTaskExecutor)
    home = np.array([0.659, 0.431, 0.073])
    skills.current = dict(task="SqueezeSauce_ketchup", info=dict(item="ketchup", home=home, on="bread"))
    skills.scene = NS(items={"ketchup": dict(kind="sauce")}, board="own")
    skills.engine = NS(work_surface=dict(name="table"), containers={"board": [dict(name="own"), dict(name="other")]})
    skills.human = NS(sauce_approach=True, attached={"ketchup": ("l",)}, failed=None)
    skills.pnp_replay = None
    monkeypatch.setattr(skill_geometry, "all_bystanders", lambda *args: {})

    def parking(recovery, item, *, support, footprint, accept, near):
        assert support == "table" and np.allclose(near, home[:2])
        assert not accept(np.array([0.435, 0.125]))
        assert accept(home[:2])
        return home[:2]

    monkeypatch.setattr(SkillRecovery, "parking", parking)
    skills.parking_reachable = lambda *args, **kwargs: True
    offers = skills.put_down_offer()["destinations"]
    assert [(d["on"], d["xy"]) for d in offers] == [("table", home[:2].tolist())]


def test_fruit_retry_excludes_the_failed_spot_and_occupied_spots():
    from cooke.tasks.fruit_skewer import own_stall as stall
    from cooke.tasks.fruit_skewer import skills as fs

    boxes = {
        fs.BOARD: ([0.3, -0.18, 0], [0.52, 0.1, 0.02]),
        "berry": ([0.2, -0.2, 0.2], [0.22, -0.18, 0.22]),
        "other": ([0.34, -0.17, 0.02], [0.38, -0.12, 0.05]),
    }
    scene = NS(
        box=lambda n: tuple(np.array(x) for x in boxes[n]),
        items={"berry", "other"},
        body=lambda n: 1 if n in boxes else -1,
    )
    first = fs.board_spot(scene)
    info = dict(piece="berry", spot=first.tolist())
    skills = NS(results=[dict(task="PutDownHeld", ok=False, info=info, t_end=5)])
    tried = stall.failed_board_spots(skills, "PutDownHeld", "piece", "berry", 6)
    alternate = fs.board_spot(scene, retry_piece="berry", avoided=tried)
    assert np.linalg.norm(alternate[:2] - first[:2]) >= 0.045
    assert not np.allclose(alternate[:2], [0.36, -0.145])
    skills.results.append(dict(task="PutDownHeld", ok=True, info=info, t_end=7))
    assert not stall.failed_board_spots(skills, "PutDownHeld", "piece", "berry", 8)


def test_failed_canape_source_return_offers_table_before_a_result_is_logged(monkeypatch):
    from cooke.tasks.canape import skills as cs

    scene = NS(robot_partner_present=True, items={"piece": {"kind": "topping"}}, engine=NS(state={}))
    executor = NS(
        current=dict(task="PutDownHeld", info=dict(interrupted_task="PlaceFeta_canape_4")),
        scene=scene,
        human=NS(attached={"piece": ("r",)}, failed="gave up after 15 s"),
        results=[],
    )
    monkeypatch.setattr(cs, "_doc", lambda: {"slots": {}})
    monkeypatch.setattr(cs, "_source_drop", lambda *args: np.array([0.3, 0.1, 0]))
    monkeypatch.setattr(cs, "_owned", lambda *args: True)
    monkeypatch.setattr(cs, "_clear_destination", lambda *args: np.array([0.4, 0, 0]))
    assert [d["on"] for d in cs.held_offer(executor)["destinations"]] == ["table"]
    scene.robot_partner_present = False
    assert [d["on"] for d in cs.held_offer(executor)["destinations"]] == ["source"]


def test_cleanup_failed_tool_return_temporarily_parks_elsewhere_only_once(monkeypatch):
    from cooke.tasks.cleanup import skills as cl
    from cooke.tasks.cleanup import floor_plans
    from cooke.tasks.cleanup import placement_plans
    from cooke.tasks.cleanup import support_geometry
    from cooke.tasks.cleanup import tool_plans

    skills = object.__new__(cl.CleanupSkills)
    home = np.array([0.72, -0.1, 0.0])
    skills.engine = NS(spec={"tools": ["dustpan"]}, home={"dustpan": home.copy()})
    skills.scene = NS(centre=lambda _: home)
    skills.data, skills.execution_time = NS(time=20.0), 20.0
    skills.human = NS(group={}, attached={"dustpan": ("r",)}, begin=lambda *args: None)
    skills.recovery_spots = {}
    monkeypatch.setattr(tool_plans, "home_steps", lambda *args: [])
    monkeypatch.setattr(floor_plans, "stand_up_phases", lambda *args: [])
    monkeypatch.setattr(support_geometry, "near_him", lambda scene, xy: xy)

    def free(scene, item, near, *, avoid):
        np.testing.assert_allclose(avoid, home[:2])
        return np.array([0.42, -0.1]), 0.0

    monkeypatch.setattr(support_geometry, "free_spot", free)
    drops = []

    def place(scene, item, xy, z, name, over_m):
        drops.append(xy().tolist())
        return []

    monkeypatch.setattr(placement_plans, "place_steps", place)
    assert skills.recover() is None
    assert skills.recover(alternate=True) is None and drops == [[0.42, -0.1]]
    assert skills.recover(alternate=True) is not None
    np.testing.assert_array_equal(skills.engine.home["dustpan"], home)
