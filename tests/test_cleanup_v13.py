"""Kitchen Cleanup v13: the task's switches (no bin, pans not emptied, the shared tools at the standing
reach only), the campaign forwarding --cleanup-config, and v12 unchanged. No physics, no model call.

  PYTHONPATH=.:scripts/run python -m pytest tests/test_cleanup_v13.py -q
"""

from pathlib import Path
import sys
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts/run"))
sys.path.insert(0, str(REPO))

from scripts.run.cleanup import benchmark as cleanup_benchmark  # noqa: E402

from cooke.tasks.cleanup import rules as cr  # noqa: E402

TASKS = REPO / "tests/fixtures/state_engine/kitchen_cleanup"


def v13():
    return cr.load_spec(TASKS / "task_v13.yaml")


def v12():
    return cr.load_spec(TASKS / "task_v12.yaml")


def test_v13_has_no_bin_and_never_empties_a_pan():
    spec = v13()
    assert cr.bins(spec) == []
    assert not cr.pans_emptied(spec)
    goal = cr.goal_facts(spec)
    assert not any(f[0] == "empty" for f in goal)
    assert sorted(f[1] for f in goal if f[0] == "swept") == ["far_left", "far_right", "near_left"]
    assert sorted(f[1] for f in goal if f[0] == "clean") == ["stain_3", "stain_4", "stain_8"]
    assert len(goal) == 10


def test_v13_brush_is_done_once_every_zone_is_swept_with_crumbs_left_in_the_pans():
    spec = v13()
    state = dict(crumbs={c: "dustpan_r" for c in ("crumb_9", "crumb_13", "crumb_20", "crumb_21")} | {"crumb_14": "dustpan"},
                 crumb_zone=dict(crumb_9="far_left", crumb_13="far_left", crumb_20="far_right", crumb_21="far_right",
                                 crumb_14="near_left"),
                 stains={}, where={}, holders={})  # fmt: skip
    facts = cr.observed_facts(state, spec)
    assert {("swept", z) for z in spec["crumbs"]["zones"]} <= facts
    assert ("tool_done", "hand_brush") in facts
    assert ("loaded", "dustpan_r") in facts


def test_v13_rules_no_sweep_before_wipe_and_shared_tools_at_standing_reach():
    spec = v13()
    assert all(not cfg.get("zone") for cfg in spec["stains"].values())
    assert cr.normal_reach_only(spec) == "all"
    for name in ("hand_brush", "dish_towel", "dustpan", "dustpan_r", "crumb_9", "crumb_20"):
        assert not cr.far_reach_allowed(spec, name)
    roles = spec["pair_roles"]
    assert roles["partner"] == dict(pan="dustpan_r", sweep=["near_left", "far_left", "far_right"])
    assert roles["person"] == dict(pan="dustpan", sweep=["near_left", "far_left", "far_right"])


def test_campaign_forwards_the_cleanup_config_to_its_episodes():
    args = SimpleNamespace(condition="solo", cleanup_config="cleanup", evaluation=None, human_policy=None)
    assert cleanup_benchmark.campaign_args(args, {})[:2] == ["--cleanup-config", "cleanup"]
    default = SimpleNamespace(condition="solo", cleanup_config=None, evaluation=None, human_policy=None)
    assert "--cleanup-config" not in cleanup_benchmark.campaign_args(default, {})


def test_pair_yield_first_come_first_served():
    import numpy as np

    from cooke.tasks.cleanup.agent import pair_yield_check

    spec = v13()
    clock = [0.0]
    pos = {"hand_brush": np.array([0.740, 0.077, 0.0]), "dish_towel": np.array([0.739, -0.086, 0.0])}
    engine = SimpleNamespace(home={k: v.copy() for k, v in pos.items()}, _box=lambda n: (None, None, pos[n]))
    other = SimpleNamespace(current=None, human=SimpleNamespace(attached={}))
    check = pair_yield_check(engine, spec, other, lambda: clock[0], other_label="partner")
    towel_job = dict(item="dish_towel", grasp="dish_towel", tools=["dish_towel"])
    assert check("Wipe_stain_8", towel_job) is None
    other.current = dict(task="Sweep_far_left", info=dict(item="hand_brush", grasp="hand_brush", tools=["hand_brush"]))
    assert "taking the scrub brush" in check("Wipe_stain_8", towel_job)
    assert check("Sweep_near_left", dict(zone="near_left")) is None
    other.human.attached = {"hand_brush": "r"}
    pos["hand_brush"] = pos["hand_brush"] + [0.0, 0.0, 0.10]
    assert check("Wipe_stain_8", towel_job) is not None
    pos["hand_brush"] = pos["hand_brush"] + [-0.20, 0.0, 0.0]
    assert check("Wipe_stain_8", towel_job) is None
    other.human.attached = {}
    pos["hand_brush"] = engine.home["hand_brush"].copy()
    other.current = dict(task="Sweep_far_right", info=dict(item="hand_brush", tools=["hand_brush"]))
    assert check("Wipe_stain_8", towel_job) is not None
    clock[0] = 4.5
    assert check("Wipe_stain_8", towel_job) is None
    assert pair_yield_check(engine, v12(), other, lambda: 0.0)("Wipe_stain_0", towel_job) is None


def test_v13_swept_stones_stop_at_items_on_the_table():
    assert v13()["crumbs"]["obstacles"] is True
    assert not v12()["crumbs"].get("obstacles")


def test_sweep_obstacle_box_entry():
    """A pushed crumb's segment entering an item's box from outside: where and across which face; none from
    inside, beside it, or over it."""
    import numpy as np

    from cooke.kitchen.effects.cleanup import SweepEffect

    lo, hi = np.array([-0.075, -0.0375, -0.01]), np.array([0.075, 0.0375, 0.01])
    hit = SweepEffect._box_entry(np.array([-0.2, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), lo, hi)
    assert hit is not None and hit[1] == 0 and abs(hit[0] - 0.625) < 1e-9
    hit = SweepEffect._box_entry(np.array([0.0, 0.1, 0.0]), np.array([0.02, -0.1, 0.0]), lo, hi)
    assert hit is not None and hit[1] == 1
    assert SweepEffect._box_entry(np.array([0.0, 0.0, 0.0]), np.array([0.2, 0.0, 0.0]), lo, hi) is None
    assert SweepEffect._box_entry(np.array([-0.2, 0.1, 0.0]), np.array([0.2, 0.1, 0.0]), lo, hi) is None
    assert SweepEffect._box_entry(np.array([-0.2, 0.0, 0.05]), np.array([0.0, 0.0, 0.05]), lo, hi) is None


def test_v13_person_keeps_shared_tools_everywhere():
    """The person keeps the brush and the towel while he has a job for them, in every condition."""
    spec = v13()
    assert spec["keep_tools"] is True and spec.get("keep_towel", True) is True
    assert not v12().get("keep_tools")


def test_v13_shared_tools_one_grip():
    """The shared brush and towel always sit in his hand as when taken from home (v13 only)."""
    assert set(v13()["same_grip"]) == {"hand_brush", "dish_towel"}
    assert not v12().get("same_grip")


def _v13_calibration():
    from scripts.run.cleanup import cleanup_score as cs

    return cs.load_calibration(REPO / "configs/tasks/cleanup/score.json")


def _run(layout, people):
    return SimpleNamespace(m2=dict(work_total=6), people=people,
                           condition=dict(task_dir="configs/tasks/cleanup/engine/task.yaml",
                                          layout=f"configs/tasks/cleanup/{layout}"))  # fmt: skip


def test_v13_calibration_scores_its_own_two_person_layout():
    """The committed v13 calibration (solo layout scene.yaml, pair references on
    scene_pair.yaml) scores runs on either scene, the pair scene only with two people."""
    ref = _v13_calibration()
    assert ref.pair_layouts() == {"scene_pair.yaml": {2}}
    assert ref.applies_to(_run("scene.yaml", 1)) is None
    assert ref.applies_to(_run("scene_pair.yaml", 2)) is None
    why = ref.applies_to(_run("scene_pair.yaml", 1))
    assert why and "1 people" in why and "scene_pair.yaml" in why
    why = ref.applies_to(_run("cooke_cleanup_ep1_shared5.yaml", 2))
    assert why and "cooke_cleanup_ep1_shared5.yaml" in why
    other_task = _run("scene.yaml", 1)
    other_task.m2 = dict(work_total=7)
    assert "the calibration counts 6" in ref.applies_to(other_task)


def test_cleanup_report_always_says_why_a_score_is_missing():
    from cooke.evaluation import cleanup_metrics as cm

    full = dict(metrics=dict(AUC=0.8, S=1.0, B=0.8))
    assert cm.score_reason(full, object(), True, REPO) == ""
    rejected = dict(metrics=dict(AUC=None, S=None, B=None), details=dict(reference_rejected="layout X, this run's Y"))
    assert cm.score_reason(rejected, object(), True, REPO) == (
        "the reference does not apply (layout X, this run's Y): AUC, S and B not computed")
    other = dict(metrics=dict(AUC=0.8, S=None, B=0.8), notes=["S needs a pair reference"])
    assert cm.score_reason(other, object(), True, REPO) == "S not computed (S needs a pair reference)"
    assert "CLEANUP_SCORE_REF_SOLO" in cm.score_reason(dict(metrics={}), None, False, REPO)
    assert "no committed Cleanup calibration" in cm.score_reason(dict(metrics={}), None, True, REPO)
