"""Cleanup v13 tool returns in the work measure: a tool away from home
is remaining work, so p < 1 and V_end > 0 while one is out, and p = 1 only with all ten goal facts. No physics, no
model call.

  PYTHONPATH=.:scripts/run python -m pytest tests/test_cleanup_tool_returns.py -q
"""

import json
from pathlib import Path
import sys
import tempfile

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts/run"))
sys.path.insert(0, str(REPO))

from scripts.run.cleanup import cleanup_score as cs  # noqa: E402

V13 = "configs/tasks/cleanup/engine/task.yaml"
CAL = REPO / "configs/tasks/cleanup/score.json"
REFS = REPO / "configs/references/refs-8f1f8d5b9.json"
SOLO_TL = [(0.0, 4, 0), (25.58, 4, 1), (49.9, 5, 2), (73.51, 6, 3), (81.95, 7, 3), (99.71, 7, 4), (113.94, 8, 5),
           (128.53, 10, 6)]  # fmt: skip
SOLO_TASKS = [("Sweep_near_left", 0.0, 25.58), ("Sweep_far_left", 25.58, 49.9), ("Sweep_far_right", 49.9, 73.51),
              ("ReturnTool_hand_brush", 73.51, 81.95), ("Wipe_stain_4", 81.95, 99.71),
              ("Wipe_stain_3", 99.71, 113.94), ("Wipe_stain_8", 113.94, 128.53)]  # fmt: skip
PAIR_TL = [(0.0, 4, 0), (20.89, 4, 2), (25.58, 4, 2), (49.9, 5, 3), (70.5, 7, 4), (84.27, 8, 5), (92.71, 9, 5),
           (112.17, 10, 6)]  # fmt: skip


def episode(tl, *, sim_s, success, comp=None, active=None, people=1, layout="scene.yaml", end=None):
    done, work = end or tl[-1][1:]
    return dict(M1_success=success, partial=False, stop="goal_reached" if success else "time_limit",
                M2_progress=dict(done=done, total=10, work_done=work, work_total=6,
                                 timeline=[dict(t=t, done=d, work_done=w) for t, d, w in tl]),
                M3_time=dict(sim_s=sim_s, completion_sim_s=comp), M4_workload=dict(person=dict(active_s=active)),
                condition=dict(people=people, robot=None, human_policy="engine", task_dir=V13,
                               layout=f"configs/tasks/cleanup/{layout}", seed=401))  # fmt: skip


def folder(root, name, ep, tasks=()):
    d = Path(root) / name
    d.mkdir(parents=True)
    (d / "episode.json").write_text(json.dumps(ep))
    (d / "tasks.jsonl").write_text("".join(json.dumps(dict(task=t, t_start=a, t_end=b, task_satisfied=True)) + "\n"
                                           for t, a, b in tasks))  # fmt: skip
    return d


def refs(root):
    solo = folder(root, "solo", episode(SOLO_TL, sim_s=130.53, success=True, comp=128.52, active=128.53),
                  SOLO_TASKS)  # fmt: skip
    pair = folder(root, "pair", episode(PAIR_TL, sim_s=114.17, success=True, comp=112.16, active=112.17, people=2,
                                        layout="scene_pair.yaml"))  # fmt: skip
    return solo, pair


@pytest.fixture(scope="module")
def committed():
    return cs.load_calibration(CAL)


def test_the_committed_v13_file_costs_every_tool_out(committed):
    assert committed.cal["schema"] == cs.CALIBRATION_SCHEMA and committed.returns is not None
    c = committed.returns["return_s"]
    assert c == pytest.approx(8.44, abs=1e-6)
    assert committed.returns["tools_out"] == [0, 1, 1, 1, 1, 1, 0]
    for k in range(7):
        for out in range(5):
            p = committed.p_state(k, out)
            assert 0.0 <= p <= 1.0
            assert (p == 1.0) == (k == 6 and out == 0), (k, out, p)
    assert committed.p_state(6, 1) < committed.p_state(6, 0)
    assert committed.p_state(6, 2) < committed.p_state(6, 1)
    assert committed.p_of(6) == 1.0 and committed.p_of(5) == pytest.approx(113.94 / 130.53)


def test_six_work_facts_with_tools_out_is_not_done_and_charges_b(committed):
    """Like a recorded run: all six work facts, the last sample with one tool out, the end state with two (the M2 end
    counts): p < 1 and V_end = the solo's remaining time at level 6 plus a return for each tool out beyond its own."""
    tl = [(0.0, 4, 0), (26.02, 3, 1), (76.13, 4, 2), (111.16, 7, 4), (145.55, 9, 6), (165.72, 9, 6)]
    ep = episode(tl, sim_s=261.06, success=False, active=150.0, end=(8, 6))
    outs = cs.m2_out_curve(ep)
    assert outs[-1] == (261.06, 2) and outs[-2] == (165.72, 1)
    curve, _ = cs.m2_curve(ep)
    sc = committed.score("m2", curve, 150.0, outs)
    c, T = committed.returns["return_s"], committed.T
    assert sc["V_end"] == pytest.approx(T - 128.53 + c * (2 - committed.returns["tools_out"][6]), abs=1e-6)
    assert sc["B"] == pytest.approx((150.0 + sc["V_end"]) / committed.H)
    old = committed.score("m2", curve, 150.0)
    assert old["V_end"] == 0.0 and sc["AUC"] < old["AUC"] and sc["B"] > old["B"]
    assert all(p < 1.0 for _, p in committed.p_points(curve, outs))
    assert max(p for _, p in committed.p_series(ep)) < 1.0


def test_all_ten_facts_reach_one_and_leave_no_work(committed):
    tl = SOLO_TL
    ep = episode(tl, sim_s=130.53, success=True, comp=128.52, active=128.53)
    curve, outs = cs.m2_curve(ep)[0], cs.m2_out_curve(ep)
    pts = committed.p_points(curve, outs)
    assert pts[-1] == (128.53, 1.0) and all(p < 1.0 for _, p in pts[:-1])
    sc = committed.score("m2", curve, 128.53, outs)
    assert sc["V_end"] == 0.0 and sc["B"] == pytest.approx(1.0)


def test_a_tool_taken_before_any_work_clips_at_zero(committed):
    assert committed.p_state(0, 0) == 0.0 and committed.p_state(0, 2) == 0.0
    assert committed.p_state(1, 1) == pytest.approx(25.58 / 130.53, abs=1e-6)


def test_single_run_reference_matches_the_mean_reference_and_scores_the_refs_0_and_1():
    with tempfile.TemporaryDirectory() as root:
        solo, pair = refs(root)
        one = cs.make_ref(solo, pair)
        mean = cs.MeanRef(cs.rounded(cs.calibrate([solo], [pair])))
        assert one.returns["return_s"] == pytest.approx(8.44) and one.returns["tools_out"] == [0, 1, 1, 1, 1, 1, 0]
        assert mean.returns["tools_out"] == one.returns["tools_out"]
        for ref in (one, mean):
            s, p = cs.score_folder(solo, ref)["metrics"], cs.score_folder(pair, ref)["metrics"]
            assert s["S"] == pytest.approx(0.0, abs=1e-6) and p["S"] == pytest.approx(1.0, abs=1e-6)
            assert s["B"] == pytest.approx(1.0) and p["B"] == pytest.approx(112.17 / 128.53, abs=1e-3)
            assert s["V_end_s"] == 0.0 and s["tools_out_end"] == 0
            assert s["AUC"] == pytest.approx(one.auc_solo["m2"], abs=1e-3)
        assert one.p_state(6, 1) == pytest.approx((128.53 - 8.44) / 130.53)
        assert one.p_state(3, 0) == pytest.approx(73.51 / 130.53)
        assert one.p_state(3, 2) == pytest.approx((73.51 - 8.44) / 130.53)


def test_refs_time_and_success_match_the_frozen_references(committed):
    """The calibration's ten reference runs are the frozen refs (the current reference file): the same simulation
    seconds and success per seed and condition."""
    frozen = json.loads(REFS.read_text())
    want = {(r["condition"], r["seed"]): (r["sim_s"], r["success"]) for r in frozen["runs"] if r["task"] == "cleanup"}
    have = {(role, r["seed"]): (r["sim_s"], r["success"]) for role in ("solo", "pair")
            for r in committed.cal["references"][role]["runs"]}  # fmt: skip
    assert have == want and len(have) == 10
    assert committed.T == 130.53 and committed.horizon == 261.06
    assert committed.cal["summary"]["B_pair"] == pytest.approx(0.872715, abs=1e-6)


def test_v_end_uses_the_episode_end_state(committed):
    """A success whose last M2 sample predates the robot's final facts (in a recorded run: last sample 8 facts / 5 work,
    end state 10 / 6) leaves no work; a failure ending with one tool beyond the solo's out pays one return."""
    tl = [(0.0, 4, 0), (100.0, 7, 4), (155.42, 8, 5)]
    done = episode(tl, sim_s=160.0, success=True, comp=158.0, active=100.0, end=(10, 6))
    sc = committed.score("m2", cs.m2_curve(done)[0], 100.0, cs.m2_out_curve(done), cs.m2_end(done))
    assert cs.m2_end(done) == (6, 0) and sc["V_end"] == 0.0
    tl = [(0.0, 4, 0), (100.0, 7, 4), (150.0, 7, 5)]
    left = episode(tl, sim_s=261.06, success=False, active=100.0, end=(7, 5))
    sc = committed.score("m2", cs.m2_curve(left)[0], 100.0, cs.m2_out_curve(left), cs.m2_end(left))
    assert cs.m2_end(left) == (5, 2)
    assert sc["V_end"] == pytest.approx(committed.T - 113.94 + committed.returns["return_s"], abs=1e-6)
