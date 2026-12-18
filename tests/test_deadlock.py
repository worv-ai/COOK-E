"""evaluation/deadlock.MutualStall: both actors stalled while work remains (recording only)."""

from cooke.evaluation import deadlock as dl


def run(clock, rows, dt=0.5):
    t = 0.0
    for stalled, work in rows:
        clock.update(t, stalled, work)
        t += dt
    return t - dt


def test_a_stretch_needs_both_stalled_and_work_remaining():
    clock = dl.MutualStall()
    run(clock, [((True, False), True)] * 10 + [((True, True), False)] * 10)
    rec = clock.record()
    assert rec["longest_s"] == 0 and rec["stretches"] == [] and rec["flag"] is False and rec["count"] == 0


def test_stretches_longest_and_the_flag_over_30_s():
    clock = dl.MutualStall(actors=("person_0", "person_1"))
    rows = [((True, True), True)] * 21 + [((False, True), True)] * 4 + [((True, True), True)] * 65 + [((False, False), True)]
    run(clock, rows)
    rec = clock.record()
    assert [s["s"] for s in rec["stretches"]] == [10.5, 32.5]
    assert rec["stretches"][0]["t"] == 0.0 and rec["stretches"][0]["t_end"] == 10.5
    assert rec["longest_s"] == 32.5 and rec["flag"] is True and rec["count"] == 2
    assert rec["actors"] == ["person_0", "person_1"]
    assert rec["rule"] == dict(flag_after_s=30.0, list_from_s=1.0, flag="MUTUAL_STALL")


def test_exactly_30_s_is_not_flagged_and_short_stretches_are_not_listed():
    clock = dl.MutualStall()
    run(clock, [((True, True), True)] * 60 + [((False, True), True)] + [((True, True), True)] + [((False, True), True)])
    rec = clock.record()
    assert rec["longest_s"] == 30.0 and rec["flag"] is False
    assert len(rec["stretches"]) == 1 and rec["count"] == 2
    assert rec["stalled_s"] == 30.5


def test_a_stretch_still_going_at_the_end_lasts_to_the_end():
    clock = dl.MutualStall()
    end = run(clock, [((False, False), True)] * 4 + [((True, True), True)] * 10)
    rec = clock.record(end + 40.0)
    assert rec["stretches"][-1]["t_end"] is None and rec["stretches"][-1]["t"] == 2.0
    assert rec["longest_s"] == end + 40.0 - 2.0 and rec["flag"] is True
    assert clock.stalled_for == end - 2.0


def test_the_why_of_a_stretch_is_kept():
    clock = dl.MutualStall()
    clock.update(0.0, (True, True), True, why=dict(person_0="wait", person_1="paused"))
    clock.update(5.0, (True, True), True, why="ignored: the stretch began earlier")
    clock.update(6.0, (False, True), True)
    assert clock.record()["stretches"][0]["why"] == dict(person_0="wait", person_1="paused")


def test_actor_and_robot_stalled():
    assert dl.actor_stalled(moving=False) and not dl.actor_stalled(moving=True, running=True)
    assert not dl.actor_stalled(moving=False, running=True)
    assert dl.actor_stalled(moving=True, running=True, paused=True)
    assert dl.actor_stalled(moving=False, running=True, waiting=True)
    assert dl.actor_stalled(moving=True, running=True, finished=True)
    assert dl.robot_stalled(has_command=False, moving=False) and not dl.robot_stalled(has_command=True, moving=False)
    assert not dl.robot_stalled(has_command=False, moving=True) and dl.robot_stalled(has_command=True, moving=True, stopped=True)
