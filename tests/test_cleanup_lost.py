"""Kitchen Cleanup's lost-object and dead-end records (tasks/cleanup/lost.py): recording only. Stubs, no scene."""

import inspect
from pathlib import Path
import sys
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts/run"), str(REPO / "scripts/run/cleanup")]

from cooke.tasks.cleanup import lost as cl  # noqa: E402

WORKTOP_Z = -0.015


def test_an_object_under_the_table_for_two_seconds_is_lost_with_who_and_where():
    lost = cl.LostObjects(WORKTOP_Z)
    table, floor = (0.6, 0.1, 0.03), (0.58, -0.83, -0.94)
    assert lost.update(10.0, dict(mustard=table, fork=table), dict(mustard="person")) == []
    assert lost.update(12.0, dict(mustard=table, fork=table)) == []
    doing = dict(person="PutAway_napkin_0", partner="StackDish_small_plate_0")
    assert lost.update(121.9, dict(mustard=floor, fork=table), {}, lambda: doing, lambda name: "partner") == []
    assert lost.update(123.0, dict(mustard=floor, fork=table)) == []
    (row,) = lost.update(123.9, dict(mustard=floor, fork=table))
    assert (row["object"], row["t"], row["last_holder"], row["last_held_t"]) == ("mustard", 121.9, "person", 10.0)
    assert row["doing"] == doing and row["moved_by"] == "partner"
    assert row["position_xyz"] == [0.58, -0.83, -0.94] and row["below_worktop_m"] == 0.925
    assert lost.update(130.0, dict(mustard=floor, fork=table)) == []
    record = lost.record(502.1)
    assert (record["lost"], record["recovered"], len(record["objects"])) == (1, 0, 1)
    assert record["rule"] == dict(below_worktop_m=0.1, after_s=2.0) and "confirmed" not in record["objects"][0]


def test_a_carried_object_is_not_lost_and_a_picked_up_one_is_recovered():
    lost = cl.LostObjects(WORKTOP_Z)
    low = (0.1, 0.5, -0.6)
    for t in (1.0, 2.0, 3.0, 4.0):
        assert lost.update(t, dict(towel=low), dict(towel="person")) == []
    assert lost.record()["objects"] == []
    lost.update(5.0, dict(towel=low))
    lost.update(7.0, dict(towel=low))
    assert lost.record()["lost"] == 1
    lost.update(9.0, dict(towel=low), dict(towel="partner"))
    record = lost.record()
    assert (record["lost"], record["recovered"]) == (0, 1) and record["objects"][0]["recovered_t"] == 9.0
    late = cl.LostObjects(WORKTOP_Z)
    late.update(500.5, dict(cup=low))
    assert late.record(502.1)["lost"] == 0 and late.record(502.1)["under_at_end"] == [dict(object="cup", t=500.5)]


def test_a_dead_end_is_empty_hands_no_job_and_work_remaining():
    idle = SimpleNamespace(current=None, human=SimpleNamespace(attached={}))
    assert cl.dead_now(idle, False, True)
    assert not cl.dead_now(idle, None, True) and not cl.dead_now(idle, True, True)
    assert not cl.dead_now(idle, False, False)
    assert not cl.dead_now(SimpleNamespace(current=dict(task="x"), human=idle.human), False, True)
    assert not cl.dead_now(SimpleNamespace(current=None, human=SimpleNamespace(attached={"fork": "l"})), False, True)
    end = cl.DeadEnd()
    t = 0.0
    for dead in [False] * 100 + [True] * 300 + [False] * 50 + [True] * 2000:
        end.update(round(t, 2), dead)
        t += 0.01
    record = end.record(round(t, 2))
    assert (record["count"], record["t"], record["open_at_end"]) == (2, 4.5, True)
    assert abs(record["longest_s"] - 20.0) < 0.02 and abs(record["total_s"] - 23.0) < 0.03
    assert cl.DeadEnd().record(10.0) == dict(longest_s=0.0, t=None, total_s=0.0, count=0, open_at_end=False, why=None)


def test_both_runners_write_the_records_and_change_nothing_else():
    import cleanup_collab as hr
    import cleanup_pair_qwen as pair

    finish = inspect.getsource(hr.Collab.finish)
    assert 'episode["lost_objects"] = self.lost.record(end_t)' in finish and 'episode["dead_end"]' in finish
    assert "self.lost.update(t, centres, holders" in inspect.getsource(hr.Collab.track)
    loop = inspect.getsource(pair.PairQwen.loop)
    assert "self.lost.update(t, centres, holders" in loop and "p.dead_end.update(" in loop
    assert "self.mutual.update(" in loop
    assert '"lost_objects"' in inspect.getsource(pair.PairQwen.metrics)
    source = inspect.getsource(cl)
    for word in ("mujoco", "skills.", ".block(", ".start("):
        assert word not in source.split('"""', 2)[2], word
