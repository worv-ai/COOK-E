"""Nine-slot scheduler observations reach Qwen without a scene build or API call."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cooke.state_engine.core.engine import StateSnapshot
from cooke.tasks.canape import skills as canape_skills
from cooke.tasks import state_rules
from cooke.tasks.canape.observation import shared_recipe
from cooke.human.human_policy import MODES, system_prompt
from cooke.human.human_schedule import schedule
from cooke.tasks.state_base import StateBase
from cooke.tasks.sandwich.state import StateEngine

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "PlaceSalmon_canape_1",
    "PlaceSalmon_canape_2",
    "PipeCheese_canape_3",
    *(f"PlaceCucumber_canape_{i}" for i in (4, 5, 6)),
    *(f"PlaceCracker_canape_{i}" for i in (7, 8, 9)),
}


@pytest.fixture
def mixed(monkeypatch):
    monkeypatch.setenv("COOKE_TASK_DIR", str(ROOT / "tests/fixtures/state_engine/canape_3x3"))
    monkeypatch.setenv("BENCHMARK_SEED", "17")
    doc = state_rules.task_documents()[0]
    plates = {
        slot: next(p for p, row in doc["serving"].items() if row["menu"] == menu) for slot, menu in doc["slots"].items()
    }
    ingredients = ("cracker", "cucumber", "salmon", "shrimp", "cheese", "ham", "dill", "olive", "piping_bag")
    items = {
        f"{ingredient}_h_{i}": dict(
            name=f"{ingredient}_h_{i}", ingredient=ingredient, kind="tool" if ingredient == "piping_bag" else "topping"
        )
        for ingredient in ingredients
        for i in range(1, 10)
    }
    observed = dict(
        holders={},
        where={name: "tray" for name in items},
        sandwich={},
        canape=dict(
            slots={
                slot: dict(
                    kind=menu, plate=plates[slot], base=None, cheese=False, toppings={}, members=[], complete=False
                )
                for slot, menu in doc["slots"].items()
            },
            cheese_on={},
            cream_volume_ml={},
            min_volume_ml=0.45,
            nothing_held=True,
        ),
    )
    for i in range(1, 4):
        base = f"cracker_h_{i}"
        observed["canape"]["slots"][f"canape_{i}"].update(base=base, cheese=i < 3)
        observed["where"][base] = "serving_plate"
        observed["canape"]["cheese_on"][base] = 0
        observed["canape"]["cream_volume_ml"][base] = 0.46 if i < 3 else 0.0
    engine = StateEngine.__new__(StateEngine)
    engine.items, engine.state, engine.profile = items, observed, {}
    engine.observe = lambda: observed
    engine.snapshot = lambda: StateSnapshot(observed, snapshot_id="mixed-nine")
    engine.slot_steps = lambda profile: state_rules.slot_steps(profile, observed)
    scene = SimpleNamespace(
        actor_label="person",
        items=items,
        engine=engine,
        of=lambda ingredient: [n for n, it in items.items() if it["ingredient"] == ingredient],
    )
    human = SimpleNamespace(
        grab_points={},
        group={},
        frame=None,
        base_adr=np.array([0, 1, 2]),
        body=SimpleNamespace(held={"l": None, "r": None}),
    )
    skills = SimpleNamespace(
        scene=scene,
        engine=engine,
        human=human,
        tasks=canape_skills.catalogue(scene),
        current=None,
        running=lambda: False,
        phase=lambda: "idle",
        execution_observation=lambda: None,
        dependency_wait=lambda: None,
        put_down_offer=lambda: [],
    )
    ingredients_by_task = (
        {v: k for k, v in canape_skills.BASE_TASK.items()}
        | {v: k for k, v in canape_skills.TOPPING_TASK.items()}
        | {"PipeCheese": "piping_bag"}
    )
    plans = {}
    for task in skills.tasks:
        kind, _, slot = task.partition("_")
        plans[task] = dict(
            item=f"{ingredients_by_task[kind]}_h_9",
            place=slot,
            actor="person",
            target=observed["canape"]["slots"][slot]["base"] or "",
            on=plates[slot],
            planner_callback=lambda: None,
        )
    planner = SimpleNamespace(
        person_half=lambda _: "a",
        SkillError=ValueError,
        heater_key=lambda scene, info=None: None,
        plan=lambda task, scene, human: ([], plans[task]),
    )
    commands, blocked, trace = schedule([(None, skills, {})], {}, planner, select=False)
    assert not commands
    assert {task for task, reason in blocked["0"].items() if not reason} == EXPECTED
    return SimpleNamespace(
        doc=doc,
        observed=observed,
        engine=engine,
        skills=skills,
        planner=planner,
        plans=plans,
        blocked=blocked["0"],
        trace=trace,
    )


@pytest.fixture
def episode(mixed, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "hybrid_canape_observation_test", ROOT / "scripts/run/hybrid_run.py"
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    ep = module.Episode.__new__(module.Episode)
    ep.skills, ep.engine, ep.sk = mixed.skills, mixed.engine, mixed.planner
    ep.human_agent = SimpleNamespace(
        candidates=lambda **kwargs: mixed.blocked, scheduling=mixed.trace, candidate_details={}
    )
    ep.model, ep.hold, ep.profile = None, {}, {}
    ep.data = SimpleNamespace(qpos=np.zeros(3), time=4.0)
    ep.last_result, ep.catalogue = None, mixed.skills.tasks
    ep.toaster_seen = lambda _: {}
    ep.mode, ep.is_canape, ep.task_doc = "candidates", True, mixed.doc
    ep.args = SimpleNamespace(human_recipe_engine=False)
    ep.k, ep.t0, ep.human_paused, ep.human_pause_reason = 3, 0.0, False, None
    ep.human_clock = 4.0
    ep.protocol = module.Protocol()
    ep.robot_observed = lambda: {"holding": []}
    ep.talk, ep.history = SimpleNamespace(lines=[], log=lambda t0: []), []
    return ep


def test_state_base_progress_reads_all_nine_canape_slots(mixed):
    engine = StateBase.__new__(StateBase)
    engine.profile, engine.state = {}, mixed.observed
    assert len(engine.progress()["still_needed"]) == 9
    for index, (slot, row) in enumerate(engine.state["canape"]["slots"].items(), 1):
        recipe = mixed.doc["canapes"][row["kind"]]
        row.update(
            base=f'{recipe["base"]}_h_{index}',
            cheese=recipe["cheese"],
            complete=True,
            toppings={ingredient: [f"{ingredient}_h_{index}"] for ingredient in recipe["toppings"]},
        )
    assert engine.progress()["still_needed"] == []
    engine.state["canape"]["slots"]["canape_8"]["complete"] = False
    assert len(engine.progress()["still_needed"]) == 1


@pytest.mark.parametrize("mode", MODES)
def test_only_the_sandwich_gets_its_own_text_and_canape_completion_is_specific(mixed, mode):
    catalogue = {"PlaceSalmon_canape_1": "Place salmon on its prepared canape."}
    default = system_prompt(mode, catalogue, "profile")
    explicit = system_prompt(mode, catalogue, "profile", task_family="sandwich")
    assert "toaster_state" in explicit and "toaster_state" not in default
    assert "bread_3" in explicit and "bread_3" not in default
    prompt = system_prompt(
        mode,
        catalogue,
        shared_recipe(mixed.doc),
        public_task=True,
        workspace="Three menu plates on a shared table.",
        task_family="canape",
    )
    assert "each anywhere on the plate for its kind" in prompt and "evaluator" not in prompt
    assert "the sandwich is closed" not in prompt
    assert '"min_volume_ml": 0.45' in prompt
    assert all(plate in prompt for plate in ("plate_1", "plate_2", "plate_3"))
