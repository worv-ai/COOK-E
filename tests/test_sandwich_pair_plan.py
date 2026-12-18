"""The two-human Sandwich reference's ordered plan (configs/tasks/sandwich/pair_plan.yaml): it follows this
lineage's recipe order and the roles each actor can reach, and only the pair reference experiment uses it."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "configs/tasks/sandwich/pair_plan.yaml"


def schedule():
    from cooke.state_engine.execution.plan_dispatch import PlanDispatch

    dispatch = PlanDispatch(yaml.safe_load(PLAN.read_text()))
    return dispatch, {row["id"]: row for row in dispatch.solution["tasks"]}


def test_the_plan_places_the_layers_in_the_recipes_order():
    """swiss, pickle, pickle, tomato (the recipe's exact layer order), between the bottom and the top toast; the
    sauce at any time after the bottom. The order on the plate is the order of the tasks' 'assembly' windows."""
    plan = yaml.safe_load(PLAN.read_text())
    recipe = yaml.safe_load((ROOT / "configs/tasks/sandwich/recipe.yaml").read_text())
    layers = next(v["layers"] for v in recipe.values() if isinstance(v, dict) and "layers" in v)
    _, rows = schedule()
    placing = [t for t in plan["tasks"] if "assembly" in t.get("resources", {})]
    over_plate = sorted(((rows[t["id"]]["start_s"] + t["resources"]["assembly"][0], t) for t in placing), key=lambda x: x[0])
    names = [t.get("role") or t["skill"].split("_", 1)[1] for _, t in over_plate]
    assert names[0] == "bottom" and names[-1] == "top"
    assert [n for n in names if n not in ("bottom", "top", "ketchup")] == layers
    assert names.index("ketchup") > names.index("bottom")
    windows = [(start, start - t["resources"]["assembly"][0] + t["resources"]["assembly"][1]) for start, t in over_plate]
    assert all(b[0] >= a[1] - 1e-6 for a, b in zip(windows, windows[1:]))


def test_the_far_person_lays_the_bottom_and_the_near_person_starts_at_the_rack_later():
    """Actor 0's own slice cannot be laid flat on the empty plate from his side (recorded pair runs): the bottom is
    actor 1's. Actor 0 reaches into the rack 2.5 s later, so neither waits there."""
    plan = {t["id"]: t for t in yaml.safe_load(PLAN.read_text())["tasks"]}
    assert plan["bottom"]["actors"] == ["1"] and plan["bottom"]["role"] == "bottom"
    assert plan["top"]["actors"] == ["0"] and plan["top"]["role"] == "top"
    assert plan["load_0"]["earliest_s"] == 2.5 and "earliest_s" not in plan["load_1"]
    assert plan["swiss_1"]["after"]["bottom"] == 0
    dispatch, rows = schedule()
    assert {r["actor"] for r in rows.values()} == {None, "0", "1"}
    assert dispatch.solution["makespan_s"] < 60.0


def test_only_the_pair_reference_uses_the_plan():
    from cooke.runtime.run_spec import load_experiment

    pair = load_experiment(ROOT / "configs/tasks/sandwich/pair.yaml")
    assert str(pair["human_plan"]).endswith("configs/tasks/sandwich/pair_plan.yaml")
    assert "human_plan" not in load_experiment(ROOT / "configs/tasks/sandwich/solo.yaml")
    users = [p.relative_to(ROOT / "configs").as_posix() for p in (ROOT / "configs").rglob("*.yaml")
             if "configs/tasks/sandwich/pair_plan.yaml" in p.read_text()]
    assert users == ["tasks/sandwich/pair.yaml"]
