"""Sandwich pair-qwen (scripts/run/pair_qwen_run.py): two H-R persons, no robot. The wiring and the wording;
the episode itself is checked by a free stand-in run (HRC_REHEARSAL=1)."""

import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

from cooke.human import human_policy as hp  # noqa: E402


@pytest.fixture(scope="module")
def pq():
    try:
        import pair_qwen_run
    except Exception as exc:  # noqa: BLE001 - no GL backend for mujoco on this machine
        pytest.skip(f"pair_qwen_run not importable: {exc}")
    return pair_qwen_run



COLLAB = Path(__file__).resolve().parent / "fixtures/experiments/sandwich_collab.yaml"

def test_benchmark_run_launches_the_pair_host_on_the_short_table():
    from scripts.run.sandwich.launch import sandwich_command

    with mock.patch.dict(os.environ, {"HRC_REHEARSAL": "1"}):
        argv, env, meta = sandwich_command("pair-qwen", None, Path("/tmp/unused"), seed=3, experiment=COLLAB)
    assert argv[1].endswith("scripts/run/pair_qwen_run.py")
    assert "--human-rehearsal" in argv and "--benchmark-setting" in argv
    assert env["PAIR_TABLE_EDGE"] == "1.02" and env["PEOPLE"] == "2"
    assert meta["condition"] == "pair-qwen" and meta["layout"] == "short"
    with mock.patch.dict(os.environ, {"HRC_REHEARSAL": "1"}):
        collab, _, _ = sandwich_command("collab", None, Path("/tmp/unused"), seed=3, experiment=COLLAB)
    assert collab[1].endswith("scripts/run/hybrid_run.py")


def test_the_host_is_hybrid_runs_episode_with_a_person_partner(pq):
    assert issubclass(pq.PairEpisode, pq.hr.Episode)
    assert pq.PairEpisode.partner_kind == "person" and pq.hr.Episode.partner_kind == "robot"
    stub = pq.PairEpisode.__new__(pq.PairEpisode)
    stub.args = SimpleNamespace(human_only=False)
    assert stub.no_robot
    for name in ("make_human", "model_person_switches", "observation", "decision_images", "ask_model",
                 "start_command", "command_applied", "person_due", "person_decision", "person_tick", "run",
                 "give_up_job", "retract_case", "own_stall_state", "own_stall_exit", "ladder_stalled",
                 "ladder_rungs"):  # fmt: skip
        assert getattr(pq.PairEpisode, name) is getattr(pq.hr.Episode, name), name


def test_the_pronoun_pairs_only_touch_the_reworded_text(pq):
    text = ("Ask the robot; never assign work to it. When what it holds blocks your next move, ask it to move out of "
            "your way.")  # fmt: skip
    reworded = hp.partner_wording(text, hp.OTHER_PERSON, "person_0")
    assert reworded == ("Ask the other person; never assign work to them. When what they hold blocks your next move, "
                        "ask them to move out of your way.")  # fmt: skip
    assert hp.partner_wording(reworded, hp.OTHER_PERSON, "person_0") == reworded
    assert hp.partner_wording(text) is text
    episode = pq.hr.Episode.__new__(pq.hr.Episode)
    assert episode.partner_text(None, text) is text
    assert episode.policy_options(None) == {}
    contract = hp.partner_wording(hp.ACTOR_CONTRACT, hp.OTHER_PERSON)
    assert "do not ask them to do task work; you may ask them to move out of your way" in contract
    assert "Track the jobs they announce" in contract
    rule = hp.partner_wording((ROOT / "configs/prompts/person_comm_on.md").read_text().split("\n")[0], hp.OTHER_PERSON)
    for left in ("tell it", "it offers", "let it decide", "what it holds", "ask it"):
        assert left not in rule, left


def test_each_person_reads_himself_as_person_and_the_other_as_other_person(pq):
    people = [SimpleNamespace(skills=SimpleNamespace(scene=SimpleNamespace(actor_label=label)))
              for label in ("person", "person:other")]  # fmt: skip
    stub = pq.PairEpisode.__new__(pq.PairEpisode)
    stub.people = people
    fields = dict(holders=dict(bread_2=["person", "l"], cheese_1=["person:other", "r"], pickle=None),
                  object_occupancy=dict(bread_2="held:person", cheese_1="held:person:other", plate="serving_plate"))  # fmt: skip
    first, second = stub.actor_view(people[0], fields), stub.actor_view(people[1], fields)
    assert first["holders"] == dict(bread_2=["person", "l"], cheese_1=["other_person", "r"], pickle=None)
    assert second["holders"] == dict(bread_2=["other_person", "l"], cheese_1=["person", "r"], pickle=None)
    assert second["object_occupancy"] == dict(bread_2="held:other_person", cheese_1="held:person", plate="serving_plate")
    assert pq.hr.Episode.actor_view(stub, people[0], fields) is fields


def stalled_pair(pq, *, moving=(False, False), satisfied=False):
    """A PairEpisode without its world: two persons who stand idle (or play a motion), work remaining or not."""
    from cooke.evaluation.deadlock import MutualStall

    stub = pq.PairEpisode.__new__(pq.PairEpisode)
    stub.t0, stub.profile = 0.0, {}
    stub.engine = SimpleNamespace(goal=lambda profile, final=True: SimpleNamespace(satisfied=satisfied))
    stub.people = [
        SimpleNamespace(
            index=i, paused=False, pause_reason=None,
            skills=SimpleNamespace(human=SimpleNamespace(frames=[1] if moving[i] else [], attached={}),
                                   running=lambda i=i: moving[i], dependency_wait=lambda: None,
                                   current=dict(task="PlaceTomato") if moving[i] else None),
            seat=SimpleNamespace(next_reason="idle", next_ask=0.0, label=f"person_{i}"),
        )  # fmt: skip
        for i in range(2)
    ]
    stub.mutual = MutualStall(actors=("person_0", "person_1"))
    return stub


def test_forced_stall_both_idle_with_work_remaining_is_a_mutual_stall(pq):
    stub = stalled_pair(pq)
    for k in range(4001):
        stub.after_tick(k * 0.01)
    record = stub.mutual.record(40.0)
    assert record["flag"] is True and record["count"] == 1
    assert record["longest_s"] == pytest.approx(40.0, abs=0.02)
    assert record["actors"] == ["person_0", "person_1"]
    assert record["stretches"][0]["why"][0]["task"] is None


def test_one_person_working_or_nothing_left_is_no_mutual_stall(pq):
    for stub in (stalled_pair(pq, moving=(True, False)), stalled_pair(pq, satisfied=True)):
        for k in range(4001):
            stub.after_tick(k * 0.01)
        record = stub.mutual.record(40.0)
        assert record["flag"] is False and record["count"] == 0


def test_the_hh_card_names_the_other_person_and_mirrors_the_second_seat(pq):
    import yaml

    script = yaml.safe_load((ROOT / "configs/tasks/sandwich/recipe.yaml").read_text())
    workspace = script["person"]["workspace"]
    first, second = pq.hh_card(workspace, 0), pq.hh_card(workspace, 1)
    for card in (first, second):
        assert "robot" not in card.lower() and "two-armed" not in card
        assert "The other person stands at the far side, facing you." in card
        assert "the other person's cutting board on their side" in card
    assert "the bread rack and the sauce bottles on your left" in first
    assert "the ingredient bowls on a tray on your right" in first and "at the far right" in first
    assert "the bread rack and the sauce bottles on your right" in second
    assert "the ingredient bowls on a tray on your left" in second and "at the far left" in second
    with pytest.raises(ValueError):
        pq.hh_card("A robot arm stands beside you.", 0)
    episode = pq.hr.Episode.__new__(pq.hr.Episode)
    episode.script = script
    assert episode.workspace_text(None) is workspace


def test_a_pause_reason_names_the_two_bodies_from_the_readers_side(pq):
    first = "shared space: rh_palm / other__lh_palm clearance 0.0134 m"
    second = "shared space: other__lh_rfdistal / rh_palm clearance 0.0148 m"
    assert pq.guard_text(first, 0) == "shared space: rh_palm / the other person's lh_palm clearance 0.0134 m"
    assert pq.guard_text(second, 1) == "shared space: lh_rfdistal / the other person's rh_palm clearance 0.0148 m"
    assert pq.guard_text(first, 1) == "shared space: lh_palm / the other person's rh_palm clearance 0.0134 m"
    for other in (None, "policy stop", "down into the slot: right hand pose unreachable",
                  "shared space: rh_palm / bread_3 clearance 0.0100 m"):  # fmt: skip
        assert pq.guard_text(other, 0) is other
    episode = pq.hr.Episode.__new__(pq.hr.Episode)
    assert episode.pause_text(None, first) is first


def test_each_seats_usage_rows_carry_the_seat_and_the_totals_are_both(pq, tmp_path):
    import json

    from cooke.runtime.run_usage import RunUsage

    usage = RunUsage(tmp_path)
    for seat in (0, 1):
        ledger = pq.SeatLedger(usage, seat)
        ledger.write("request", "human", "0:0", sim_s=1.0)
        ledger.response("human", "0:0", dict(model="stand-in", usage={}), sim_s=1.0)
    rows = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert [(r["event"], r["actor"], r["seat"]) for r in rows] == [
        ("request", "human", 0), ("response", "human", 0), ("request", "human", 1), ("response", "human", 1)
    ]  # fmt: skip
    assert not usage.pending and len(usage.rows) == 2
    assert pq.SeatLedger(usage, 1).save() == usage.save()


def test_owner_rules_of_two_persons_message_gap_seed_and_the_references_tie_break(pq):
    stub = pq.PairEpisode.__new__(pq.PairEpisode)
    stub.args = SimpleNamespace(seed=204, idle_ask_s=5.0, wake_skill_end=True, human_wake_message=True,
                                human_wake_obstruction=True, human_decisions=400)  # fmt: skip
    stub.talk, stub.t0 = None, 0.0
    assert stub.seat_options()["message_wake_gap_s"] == 1.0
    people = [SimpleNamespace(index=i, skills=SimpleNamespace(human=SimpleNamespace(failed=None))) for i in (0, 1)]
    assert [stub.seat_seed(p) for p in people] == [204, 1204]
    seeds = {stub.seat_seed(p) + grid - 204 for grid in range(204, 209) for p in people}
    assert len(seeds) == 10
    stub.people = people
    stub.space_guard = SimpleNamespace(blockers=[{1}, set()])
    assert stub.no_deeper_applies(people[0]) and not stub.no_deeper_applies(people[1])
    stub.space_guard = SimpleNamespace()
    assert not stub.no_deeper_applies(people[0])
    host = pq.hr.Episode.__new__(pq.hr.Episode)
    host.args, host.talk, host.t0 = stub.args, None, 0.0
    assert "message_wake_gap_s" not in host.seat_options()
    assert host.seat_seed(people[1]) == 204 and host.no_deeper_applies(people[1])
