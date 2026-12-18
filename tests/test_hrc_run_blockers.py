"""Two failures that stopped Canapé H+R evaluation runs."""

import os
from pathlib import Path
from types import SimpleNamespace

from cooke.runtime import native_contacts
from cooke.human import human_skills


def test_stop_reason_is_not_read_as_a_reach_failure():
    executor = human_skills.HumanTaskExecutor.__new__(human_skills.HumanTaskExecutor)
    executor.human = SimpleNamespace(reach_failure="person stopped the task", attached=[])
    row = {}
    executor._reach_assistance({"info": {"item": "cracker_h_3"}}, row)
    assert row == {"reach_diagnostic": {"stopped": "person stopped the task"}}


def test_native_contacts_cache_skips_an_unwritable_default(tmp_path, monkeypatch):
    monkeypatch.delenv("COOKE_RUNTIME", raising=False)
    seen = []
    real = Path.mkdir

    def mkdir(self, *a, **k):
        seen.append(self)
        if str(self).startswith("<lab-storage>"):
            raise AssertionError("used an unwritable default")
        return real(self, *a, **k)

    monkeypatch.setattr(os, "access", lambda path, mode: not str(path).startswith("<lab-storage>"))
    monkeypatch.setattr(Path, "mkdir", mkdir)
    monkeypatch.setattr(native_contacts.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stop")))
    try:
        native_contacts.library()
    except Exception:
        pass
    assert seen and seen[0].parts[-1] == "native" and not str(seen[0]).startswith("<lab-storage>")


def _pair_run():
    import ast

    source = Path(__file__).resolve().parents[1] / "scripts/run/two_human/pair_run.py"
    return source, ast.parse(source.read_text())


def test_a_robot_line_ends_the_persons_wait_and_rebuilds_the_offers():
    import ast

    source, tree = _pair_run()
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "wake_offers")
    namespace = dict(exception_wait_until=[150.0])
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    wake_offers = namespace["wake_offers"]
    asked = []

    def schedule(paused):
        asked.append(set(paused))
        return "offers"

    assert wake_offers(0, 142.0, {"0", "1"}, schedule) == "offers"
    assert asked == [{"1"}] and namespace["exception_wait_until"] == [142.0]
    assert wake_offers(0, 143.0, {"1"}, schedule) is None
    assert asked == [{"1"}] and namespace["exception_wait_until"] == [142.0]
    seats = next(n for n in ast.walk(tree) if isinstance(n, ast.If) and ast.unparse(n.test) == "seats"
                 and "collab_person.due(" in ast.unparse(n))
    wake = next(n for n in ast.walk(seats) if isinstance(n, ast.If) and ast.unparse(n.test) == "i not in idle")
    assert "wake_offers(i, t, paused, schedule_now)" in ast.unparse(wake)


def test_a_held_piece_keeps_a_destination_after_every_one_failed(monkeypatch):
    import numpy as np

    from cooke.tasks.canape import skills as cs

    doc = dict(
        slots={"canape_4": "shrimp"}, canapes={"shrimp": dict(base="cucumber", toppings={"feta": 1, "shrimp": 1})}
    )
    monkeypatch.setattr(cs, "_doc", lambda: doc)
    monkeypatch.setattr(cs, "_source_drop", lambda scene, item: np.array([0.30, 0.10, 0.02]))
    monkeypatch.setattr(cs, "_clear_destination", lambda scene, item: np.array([0.40, 0.00, 0.02]))
    scene = SimpleNamespace(items={"feta_h_2": dict(kind="topping", ingredient="feta")})

    def executor(*failed):
        results = [dict(task=t, ok=False, holding=["feta_h_2"]) for t in failed]
        return SimpleNamespace(
            human=SimpleNamespace(attached={"feta_h_2": "r"}),
            scene=scene,
            current=dict(task="PlaceFeta_canape_4"),
            results=results,
        )

    def offered(*failed):
        return [d["on"] for d in (cs.held_offer(executor(*failed)) or {}).get("destinations", [])]

    assert offered() == ["source"]
    assert offered("PutDownHeld") == ["table"]
    assert offered("PutDownHeld", "PutAside", "PlaceFeta_canape_4") == ["source"]


def test_a_held_piece_is_not_re_offered_a_destination_it_keeps_failing(monkeypatch):
    import numpy as np

    from cooke.tasks.canape import skills as cs

    doc = dict(
        slots={"canape_4": "shrimp"},
        actor_sets={"person": "h", "robot": "r"},
        canapes={"shrimp": dict(base="cucumber", toppings={"feta": 1, "shrimp": 1})},
    )
    monkeypatch.setattr(cs, "_doc", lambda: doc)
    monkeypatch.setattr(cs, "plan", lambda task, scene, h, arg=None: ([], {}))
    monkeypatch.setattr(cs, "_source_drop", lambda scene, item: np.array([-0.30, 0.10, 0.02]))
    monkeypatch.setattr(cs, "_clear_destination", lambda scene, item: np.array([0.40, 0.00, 0.02]))
    scene = SimpleNamespace(
        items={"feta_r_2": dict(kind="topping", ingredient="feta")},
        engine=SimpleNamespace(phase_evaluation=lambda *a: SimpleNamespace(satisfied=True)),
    )

    def offered(now, *failed):
        results = [dict(task="RealignLayer_canape_4", ok=False, holding=["feta_r_2"], t_end=129.86)]
        results += [dict(task=t, ok=False, holding=["feta_r_2"], t_end=end) for t, end in failed]
        executor = SimpleNamespace(
            human=SimpleNamespace(attached={"feta_r_2": "r"}),
            scene=scene,
            results=results,
            current=dict(task="PutAside"),
            data=SimpleNamespace(time=now),
        )
        return [d["on"] for d in (cs.held_offer(executor) or {}).get("destinations", [])]

    once = [("PutAside", 129.89), ("PlaceFeta_canape_4", 130.15)]
    assert offered(129.9) == ["canape_4", "table"]
    assert offered(130.2, *once) == ["canape_4", "table"]
    assert offered(130.4, *once, ("PutAside", 130.39)) == ["canape_4"]
    assert offered(132.8, *once, ("PutAside", 130.39), ("PlaceFeta_canape_4", 132.72)) == []
    assert offered(152.8, *once, ("PutAside", 130.39), ("PlaceFeta_canape_4", 132.72)) == ["canape_4", "table"]


def test_a_held_piece_is_not_offered_the_canape_it_was_taken_off(monkeypatch):
    import numpy as np

    from cooke.tasks.canape import skills as cs

    monkeypatch.setenv("CANAPE_COLLAB", "1")
    hamcheese = dict(base="cracker", toppings={"cheese": 1, "ham": 1}, order=["cheese", "ham"])
    monkeypatch.setattr(cs, "plan", lambda task, scene, h, arg=None: ([], {}))
    monkeypatch.setattr(cs, "_clear_destination", lambda scene, item: np.array([0.37, 0.16, 0.02]))
    monkeypatch.setattr(cs, "_source_drop", lambda scene, item: None)
    clutter = dict(
        clutter_on_canape={"canape_7": ["cracker_r_3"]},
        layer_misaligned={"canape_7": ["cheese_r_1"]},
        recovery_blocking_layers={"canape_7": ["cheese_r_1"]},
        plate_crowding={},
    )
    take_off = dict(task="TakeOffLayer_canape_7", info=dict(item="ham_r_3", place="canape_7"))
    put_aside = dict(task="PutAside", info=dict(item="ham_r_3", on="table", interrupted_task="TakeOffLayer_canape_7"))

    def offered(slots, current, canape):
        doc = dict(
            name="canape_3x3", slots=slots, actor_sets={"person": "h", "robot": "r"}, canapes={"hamcheese": hamcheese}
        )
        monkeypatch.setattr(cs, "_doc", lambda: doc)
        engine = SimpleNamespace(
            state=dict(canape=canape), canape_cfg={}, phase_evaluation=lambda *a: SimpleNamespace(satisfied=True)
        )
        scene = SimpleNamespace(items={"ham_r_3": dict(kind="topping", ingredient="ham")}, engine=engine)
        executor = SimpleNamespace(
            human=SimpleNamespace(attached={"ham_r_3": "r"}),
            scene=scene,
            results=[],
            current=current,
            data=SimpleNamespace(time=152.2),
        )
        return [d["on"] for d in (cs.held_offer(executor) or {}).get("destinations", [])]

    assert offered({"canape_7": "hamcheese"}, take_off, clutter) == ["table"]
    assert offered({"canape_7": "hamcheese"}, put_aside, clutter) == ["table"]
    assert offered({"canape_7": "hamcheese"}, put_aside, {}) == ["table"]
    both = {"canape_4": "hamcheese", "canape_7": "hamcheese"}
    assert offered(both, take_off, clutter) == ["canape_4", "table"]
    assert offered(both, dict(task="PlaceHam_canape_4", info={}), clutter) == ["table"]
    assert offered(both, dict(task="PlaceCheese_canape_4", info={}), {}) == ["canape_4", "canape_7", "table"]


def test_stop_is_acknowledged_for_a_failed_transfer_that_keeps_its_grasp():
    import ast

    source, tree = _pair_run()
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "abandon_task")
    blocked = []

    def skills(current, failed=None, attached=()):
        human = SimpleNamespace(
            failed=failed,
            attached=dict.fromkeys(attached),
            skill_recovery="retry",
            block=lambda why, now: blocked.append((why, now)),
        )
        return SimpleNamespace(current=current, human=human)

    namespace = dict(actor_clocks=[130.6], humans=[None])
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    abandon = namespace["abandon_task"]
    namespace["humans"][0] = (None, skills(dict(task="PutAside"), "raise before the carrying step", ["feta_r_2"]), None)
    assert abandon(0, "stopped by the person") is None and blocked == []
    namespace["humans"][0] = (None, skills(None), None)
    assert abandon(0, "stopped by the person") == "no running task to stop"
    namespace["humans"][0] = (None, skills(dict(task="PlaceHam_canape_7"), "reach failed"), None)
    assert abandon(0, "stopped by the person") == "no running task to stop"
    namespace["humans"][0] = (None, skills(dict(task="PutAside"), None, ["feta_r_2"]), None)
    assert abandon(0, "stopped by the person") is None and blocked == [("stopped by the person", 130.6)]


def test_a_resumed_take_off_does_not_pull_a_layer_the_partner_has_covered(monkeypatch):
    import copy

    from cooke.tasks.canape import bowl_motion as canape_bowl_motion
    from cooke.tasks.canape import skills as cs

    doc = dict(
        name="canape_3x3",
        slots={"canape_7": "hamcheese"},
        actor_sets={"person": "h", "robot": "r"},
        canapes={"hamcheese": dict(base="cracker", toppings={"cheese": 1, "ham": 1}, order=["cheese", "ham"])},
    )
    monkeypatch.setattr(cs, "_doc", lambda: doc)
    monkeypatch.setattr(cs, "_clear_destination", lambda scene, item: [0.40, 0.00, 0.02])
    moved = []

    def hold(name):
        return dict(kind="hold", name=name, until=lambda h: moved.append(name) or True, timeout=1.0)

    monkeypatch.setattr(
        canape_bowl_motion,
        "bowl_pick",
        lambda scene, human, item, info: [
            hold("approach above the piece"),
            hold("straight down into the bowl"),
            hold("thumb and index pinch"),
        ],
    )
    monkeypatch.setattr(canape_bowl_motion, "bowl_place", lambda scene, item, drop: [hold("let go")])
    covered = dict(
        kind="hamcheese",
        plate="plate_3",
        base="cracker_r_2",
        toppings={"cheese": ["cheese_r_3"], "ham": []},
        members=["cheese_r_3"],
        complete=False,
    )
    started = dict(
        canape=dict(
            slots={"canape_7": covered},
            layer_misaligned={"canape_7": ["cheese_r_3"]},
            recovery_blocking_layers={"canape_7": ["cheese_r_3"]},
        )
    )
    engine = SimpleNamespace(
        state=started,
        canape_cfg={"plates": {"canape_7": "plate_3"}},
        observe=lambda: None,
        task_evaluation=lambda task, info: SimpleNamespace(satisfied=True),
    )
    scene = SimpleNamespace(engine=engine, plate="plate_3", actor_label="person")

    def run(state):
        engine.state = copy.deepcopy(started)
        phases, info = cs._plan_take_off("TakeOffLayer_canape_7", scene, None, "canape_7")
        assert info["item"] == "cheese_r_3"
        engine.state = state
        finished, moved[:] = [], []
        h = SimpleNamespace(
            t0=58.46, failed=None, queue=[dict(p) for p in phases], _result=lambda *a: None, _finish=finished.append
        )
        human_skills.HumanMotionController._decide(h, 62.05)
        return info, finished, h.queue

    info, finished, queue = run(copy.deepcopy(started))
    assert moved == ["approach above the piece", "straight down into the bowl", "thumb and index pinch", "let go"]
    assert "superseded" not in info and finished == [62.05] and queue == []
    ham = copy.deepcopy(started)
    ham["canape"]["slots"]["canape_7"].update(
        toppings={"cheese": ["cheese_r_3"], "ham": ["ham_r_2"]}, members=["cheese_r_3", "ham_r_2"], complete=True
    )
    info, finished, queue = run(ham)
    assert moved == ["approach above the piece"]
    assert info["superseded"] == "cheese_r_3 is no longer the top layer to take off canape_7"
    assert finished == [62.05] and queue == []


def test_an_accepted_held_redirect_lets_the_person_continue_it(tmp_path):
    from canape_person_stub import answer, person
    from scripts.run.canape import collab_partner as cp

    p = person(attached=["cheese_r_2"])
    rule = cp.held_transfer_rule()
    obs = dict(put_down_available=dict(item="cheese_r_2", destinations=[dict(on="canape_8"), dict(on="table")]))
    p.human_blocked(141.56, dict(task="RestoreLayer_canape_7", holding=["cheese_r_2"],
                                 result="arrival correction budget exhausted: straight down to place"))
    p.seat.hooks.runner.refuse["put_down"] = "selected destination is unavailable"
    assert answer(p, 141.57, dict(type="put_down", destination="canape_9"), obs=obs)
    assert p.blocked is not None and p.due(141.57 + 5.0, in_idle=False)
    p.seat.hooks.runner.refuse.clear()
    assert answer(p, 141.58, dict(type="put_down", destination="canape_7"), obs=obs) is None
    assert p.blocked is None and not p.due(146.66, in_idle=False)
    rule(dict(type="continue"), dict(obs, blocked_skill=p.blocked))
    rule(dict(type="wait", duration_s=2.0), dict(obs, blocked_skill=p.blocked))
    p.human_blocked(146.6, dict(task="PlaceCheese_canape_7", holding=["cheese_r_2"], result="failed again"))
    assert p.due(146.6, in_idle=False)
    p.executor.human.attached.clear()
    assert not p.due(146.7, in_idle=False) and p.blocked is None


def test_the_person_is_asked_as_soon_as_a_skill_ends_after_a_guard_hold(tmp_path):
    import ast

    from canape_person_stub import answer, person

    p = person()
    p.human_paused_since = 22.9
    answer(p, 24.26, dict(type="continue"), obs=dict(running_skill="PlaceHam_canape_7"))
    assert not p.due(24.3, in_idle=False) and not p.due(25.24, in_idle=False)
    p.human_paused_since = None
    p.human_result(25.24, dict(task="PlaceHam_canape_7", ok=True, fallback_pending=True))
    assert not p.due(25.24, in_idle=False)
    p.human_result(25.24, dict(task="PlaceHam_canape_7", ok=True))
    assert p.due(25.24, in_idle=True)
    p.blocked = dict(task="PutAside", holding=["ham_r_1"])
    answer(p, 170.0, dict(type="wait", duration_s=2.0))
    assert not p.due(173.93, in_idle=True)
    p.human_result(173.93, dict(task="PutDownHeld", ok=False))
    assert p.due(173.93, in_idle=True)
    _, tree = _pair_run()
    call = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                and "collab.persons[i].human_result(t, result)" in ast.unparse(n))
    assert ast.unparse(call.test) == "collab is not None and result" and len(call.body) == 1
    loop = next(n for n in ast.walk(tree) if isinstance(n, ast.For) and ast.unparse(n.iter) == "range(PEOPLE)"
                and any("tick_actor(i" in ast.unparse(s) for s in n.body))
    body = [ast.unparse(s) for s in loop.body]
    assert body.index(ast.unparse(call)) < next(k for k, s in enumerate(body) if "needs_recovery" in s)


def test_stop_and_give_up_retreat_a_person_frozen_where_his_empty_hand_skill_failed():
    import ast

    source, tree = _pair_run()
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("abandon_task", "frozen_after_failure")]
    blocked = []

    def skills(state, frames=(), attached=()):
        human = SimpleNamespace(failed="shared space: rh_ffproximal / yam_right_tip_left_body clearance -0.0000 m",
                                attached=dict.fromkeys(attached), skill_recovery="retry", state=state,
                                frames=list(frames), phase_name="thumb and index pinch",
                                block=lambda why, now: blocked.append((why, now)))  # fmt: skip
        return SimpleNamespace(current=dict(task="RealignLayer_canape_4"), human=human)

    namespace = dict(actor_clocks=[160.09], humans=[None])
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), namespace)
    abandon = namespace["abandon_task"]
    namespace["humans"][0] = (None, skills("blocked"), None)
    assert abandon(0, "stopped by the person") == "no running task to stop" and blocked == []
    namespace["collab"] = object()
    frozen = skills("blocked")
    namespace["humans"][0] = (None, frozen, None)
    assert abandon(0, "stopped by the person") is None and blocked == [("stopped by the person", 160.09)]
    assert frozen.human.reach_failure["kind"] == "given_up" and frozen.human.skill_recovery is None
    blocked.clear()
    for state, frames, attached in (("playing", [1], ()), ("blocked", [1], ()), ("blocked", (), ["feta_r_1"])):
        namespace["humans"][0] = (None, skills(state, frames, attached), None)
        assert abandon(0, "stopped by the person") == (None if attached else "no running task to stop")
    assert blocked == []


def test_the_blocked_rule_keeps_the_job_of_a_person_frozen_by_the_robot_after_a_failure():
    from scripts.run.canape import collab_person as cperson

    def hooks(failed, state, frames=(), attached=()):
        human = SimpleNamespace(failed=failed, state=state, frames=list(frames), attached=dict.fromkeys(attached))
        executor = SimpleNamespace(current=dict(task="RealignLayer_canape_4", t_start=147.33), human=human)
        return cperson.CanapeSeatHooks(SimpleNamespace(executor=executor))

    robot = "shared space: rh_ffproximal / yam_right_tip_left_body clearance -0.0000 m"
    assert hooks(robot, "blocked").job(None) == ("RealignLayer_canape_4", 147.33)
    assert hooks(robot, "playing", [1]).job(None) is None
    assert hooks("approach above the piece: unreachable", "blocked").job(None) is None
    assert hooks(robot, "blocked", (), ["feta_r_1"]).job(None) == ("RealignLayer_canape_4", 147.33)


def test_an_approach_failure_shows_the_person_the_need_as_a_fact():
    """Shared no-assign rule (as Fruit's fix): the row the model person reads
    (last_executor_result.assistance) states the need as a fact, never "Ask your partner to ..."."""
    executor = human_skills.HumanTaskExecutor.__new__(human_skills.HumanTaskExecutor)
    executor.scene = SimpleNamespace(items={"swiss_1": {"ingredient": "swiss", "kind": "cheese"}, "bread_2": {}})
    for attached, need in (([], "The swiss cheese is out of your reach from your side of the table."),
                           (["swiss_1"], "Where the item you hold goes is out of your reach.")):  # fmt: skip
        executor.human = SimpleNamespace(reach_failure={"phase": "approach"}, attached=attached)
        row = {}
        executor._reach_assistance({"info": {"item": "swiss_1", "on": "bread_2"}}, row)
        help_ = row["assistance"]
        assert help_["need"] == need
        assert "request" not in help_ and "Ask your partner" not in str(help_)
        assert help_["reason"] == "approach_plan_failed" and help_["retry_when"]


def test_smores_reach_text_names_items_in_plain_words():
    """S'mores bindings are rod keys ("02", "R03") and assembly slots ("s01"), not scene items: the adapter names them
    (SmoresAdapter.describe_item), so the person reads "The marshmallow skewer is out of your reach ...", not "The 02"."""
    from cooke.tasks.smores.adapter import SmoresAdapter

    rt = SimpleNamespace(
        items={"02": dict(skewer="human_skewer_02", marshmallow="human_marshmallow_02"),
               "R03": dict(skewer="robot_skewer_03", marshmallow="robot_marshmallow_03")},
        materials={"cracker_bottom_01": dict(kind="cracker"), "chocolate_02": dict(kind="chocolate")})  # fmt: skip
    adapter = SmoresAdapter.__new__(SmoresAdapter)
    adapter.runtime = rt
    adapter.location = lambda slot: f"central shared board, position {slot} counting from the overhead heater"
    describe = adapter.describe_item
    assert describe({"item": "02"}, "02") == describe({}, "R03") == describe({}, "human_skewer_02") == "marshmallow skewer"
    assert describe({}, "robot_marshmallow_03") == "marshmallow"
    assert describe({"item": "s01", "material": "cracker_bottom_01"}, "s01") == "cracker"
    assert describe({"item": "s02", "material": "chocolate_02"}, "s02") == "chocolate"
    assert describe({}, "chocolate_02") == "chocolate"
    assert describe({"plate": 2}, None).startswith("central shared board, position 2")
    assert describe({"rack": 1}, None) == "heater rack" and describe({}, "unknown") is None
    executor = human_skills.HumanTaskExecutor.__new__(human_skills.HumanTaskExecutor)
    executor.adapter = adapter
    executor.scene = SimpleNamespace(items={"human_skewer_02": {"kind": "tool"}})
    executor.human = SimpleNamespace(reach_failure={"phase": "approach"}, attached=[])
    row = {}
    executor._reach_assistance({"info": {"item": "02"}}, row)
    assert row["assistance"]["need"] == "The marshmallow skewer is out of your reach from your side of the table."
    assert row["assistance"]["target_description"] == "marshmallow skewer"


def test_smores_person_reads_support_names_without_the_simulator_prefix():
    """The S'mores person's object view names supports as the scene does ("flat_board"), not by the
    simulator body name ("prop_flat_board")."""
    from scripts.run.smores import human_prompt

    snapshot = dict(snapshot_id="s", objects={"cracker_top_01": dict(kind="cracker", support=dict(
        satisfied=True, status="stable", support=dict(supported=True, reason="contact_local_supported",
                                                      support_body="prop_flat_board",
                                                      support_geom="prop_flat_board_floor")))})  # fmt: skip
    view = human_prompt._model_snapshot(snapshot)["objects"]["cracker_top_01"]["support"]["support"]
    assert (view["support_body"], view["support_geom"]) == ("flat_board", "flat_board_floor")
    assert snapshot["objects"]["cracker_top_01"]["support"]["support"]["support_body"] == "prop_flat_board"


def test_smores_binding_diagnostics_shown_without_the_simulator_prefix():
    from scripts.run.smores import human_prompt

    rows = {"RecoverReleasedSkewer": {"excluded": [{"parking": {"native": [{"support": {
        "support_body": "prop_human_supply_board", "contact_local_contacts": [
            {"support_geom": "prop_human_supply_board_geom", "force": 1.0}]}}]}}]}}
    view = human_prompt.plain_support_names(rows)
    native = view["RecoverReleasedSkewer"]["excluded"][0]["parking"]["native"][0]["support"]
    assert native["support_body"] == "human_supply_board"
    assert native["contact_local_contacts"][0] == {"support_geom": "human_supply_board_geom", "force": 1.0}
    assert "prop_" in str(rows) and "prop_" not in str(view)
