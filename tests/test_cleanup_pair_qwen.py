"""Kitchen Cleanup's Qwen H-H condition (pair-qwen: two model persons, no robot): the launch command, the H-H card and
prompt, the two seats and what each treats as occupied, the talk labels and the start in seat order. No physics, no
model call."""

import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts/run"), str(REPO / "scripts/run/cleanup")]

from scripts.run.cleanup import benchmark as cleanup_benchmark  # noqa: E402

from cooke.runtime import talk_channel  # noqa: E402
from cooke.tasks.cleanup import collab as ccl  # noqa: E402
from cooke.tasks.cleanup import person as ch  # noqa: E402
from cooke.tasks.cleanup import rules as cr  # noqa: E402
from cooke.tasks.cleanup.agent import CleanupAgent  # noqa: E402

CATALOGUE = dict(PutAway_fork="put the black fork into the utensil cup", WipeSpill_0="wipe the coffee spill")
OBSERVATION = dict(
    observation_id=3, sim_time_s=12.5, running_skill="PutAway_fork",
    current_execution=dict(task="PutAway_fork", description="put the black fork into the utensil cup"),
    human_engine=dict(available_tasks=["WipeSpill_0"], table=dict(fork="in your hand"), your_recent_results=[],
                      last_executor_result=None),
    robot_observed=dict(left=None, right="the grey towel", moving=True, hands={}),
    partner_messages=[dict(t=11.0, text="I take the towel.")],
    recent_dialogue=[dict(t=3.0, who="person_1", text="I put the fork away."),
                     dict(t=11.0, who="person_0", text="I take the towel.")],
    last_delivered_own_message=dict(t=3.0, text="I put the fork away.", who="person_1"), command_history=[],
    obstruction=dict(blocked=True, kind="path", what="black fork", wait_s=2.5, you_asked=None, robot_replied=[]),
    own_state=dict(hands=dict(left=dict(holding=None), right=dict(holding="fork"))),
)  # fmt: skip


def value(argv, flag):
    return argv[argv.index(flag) + 1]


def v12_spec():
    config = cleanup_benchmark.cleanup_config_path("cleanup_v12")
    return cr.load_spec(REPO / json.loads(config.read_text())["task"])


def test_the_condition_is_cleanups_own_and_runs_the_pair_runner():
    assert cleanup_benchmark.CONDITIONS == ("pair-qwen",) and cleanup_benchmark.EVAL_CONDITIONS == ("pair-qwen",)
    with tempfile.TemporaryDirectory() as folder:
        argv, _, meta = cleanup_benchmark.cleanup_command("pair-qwen", Path(folder) / "seed-401", seed=401,
                                                          language="on", human_rehearsal=True)  # fmt: skip
    assert argv[1].endswith("scripts/run/cleanup/cleanup_pair_qwen.py")
    assert value(argv, "--language") == "on" and "--human-rehearsal" in argv
    for flag in ("--robot-model", "--people", "--policy", "--timing", "--human-policy"):
        assert flag not in argv
    assert (meta["condition"], meta["robot"], meta["timing"], meta["language"]) == ("pair-qwen", None, "free", "on")
    assert meta["human_policy"] == "qwen"


def test_an_evaluation_mode_gives_both_persons_the_h_r_persons_settings():
    from cooke.runtime.run_spec import load_experiment, write_evaluation

    with tempfile.TemporaryDirectory() as folder:
        spec = load_experiment(write_evaluation("cleanup", "latency-free-comm-off", "argon", folder))
        pair, _, meta = cleanup_benchmark.cleanup_command("pair-qwen", Path(folder) / "a", seed=401, language="off",
                                                          evaluation=spec, human_rehearsal=True)  # fmt: skip
        collab, _, _ = cleanup_benchmark.cleanup_command("collab", Path(folder) / "b", seed=401, language="off",
                                                         robot_model="scripted", evaluation=spec, recipe="public",
                                                         human_rehearsal=True)  # fmt: skip
        aware = load_experiment(write_evaluation("cleanup", "latency-aware-comm-on", "argon", folder))
    def person_flags(argv):
        other = ("--human-policy", "--human-decisions", "--human-rehearsal")
        return [flag for flag in argv if flag.startswith(("--human-", "--no-human-")) and flag not in other]

    assert len(person_flags(collab)) >= 9 and person_flags(pair) == person_flags(collab)
    for flag in ("--human-model", "--human-max-calls", "--human-max-cost-usd", "--human-sampling", "--sim-cap",
                 "--task-dir", "--state-hz", "--wall-cap"):  # fmt: skip
        assert value(pair, flag) == value(collab, flag), flag
    own = cleanup_benchmark.runner_config("cleanup", "pair-qwen")["conditions"]["pair-qwen"]["layout"]
    if own:
        assert Path(value(pair, "--layout")).name == Path(own).name
    else:
        assert value(pair, "--layout") == value(collab, "--layout")
    assert value(pair, "--human-model") == "qwen/qwen3.5-27b" and value(pair, "--human-endpoint") == "openrouter"
    assert (value(pair, "--success-hold-s"), value(pair, "--human-decisions")) == ("2", "400")
    assert (value(collab, "--success-hold-s"), value(collab, "--human-decisions")) == ("2", "400")
    assert meta["human_endpoint"] == "openrouter" and "--video" not in pair
    assert aware["timing"] == "charged"
    with pytest.raises(ValueError, match="latency-free only"):
        cleanup_benchmark.cleanup_command("pair-qwen", "/nonexistent", language="on", timing="charged")
    args = SimpleNamespace(condition="pair-qwen", experiment=None, variants=None, setting=None, layout=None,
                           pnp_fallback=False, robot_api_model=None, language="on", talker=None,
                           timing="charged", recipe=None, human_policy=None, human_endpoint=None)  # fmt: skip
    assert "latency-free only" in cleanup_benchmark.cleanup_errors(args)
    args.timing = "free"
    assert cleanup_benchmark.cleanup_errors(args) is None
    args.language = None
    assert "--language" in cleanup_benchmark.cleanup_errors(args)


def test_the_rehearsal_switch_gives_pair_qwen_no_robot():
    args = SimpleNamespace(condition="pair-qwen", robot_model="gemini-openrouter", recipe="public")
    with patch.dict(os.environ, {"HRC_REHEARSAL": "1"}):
        cleanup_benchmark._standin_switch(args)
    assert (args.robot_model, args.recipe, args.human_rehearsal) == (None, None, True)
    args = SimpleNamespace(condition="pair-qwen", robot_model="gemini-openrouter", recipe="public")
    with patch.dict(os.environ, {"HRC_REHEARSAL": "", "HRC_IDLE_ROBOT": "1"}):
        cleanup_benchmark._standin_switch(args)
    assert (args.robot_model, args.human_rehearsal) == (None, False)
    args = SimpleNamespace(condition="collab", robot_model="gemini-openrouter")
    with patch.dict(os.environ, {"HRC_REHEARSAL": "1"}):
        cleanup_benchmark._standin_switch(args)
    assert (args.robot_model, args.human_rehearsal) == ("scripted", True)


def test_the_card_of_a_spec_without_a_matching_note_still_names_no_robot():
    spec = dict(robot_note="A robot works on the other side.")
    assert ch.pair_note(spec) == ch.PAIR_PERSON
    assert ch.pair_note(dict(spec, pair_note="Your flatmate cleans up with you.")) == "Your flatmate cleans up with you."
    assert ch.pair_note({}) == ("Another person works across the table from you at the same time, using the set "
                                "on their side.")  # fmt: skip


def pair(language="on"):
    import cleanup_pair_qwen as runner

    with tempfile.TemporaryDirectory() as folder:
        args = runner.parse_args(["--out", folder, "--language", language, "--human-rehearsal", "--seed", "401"])
    return runner, runner.PairQwen(args)


def test_the_runner_takes_the_h_r_flags_without_a_robot():
    runner, host = pair()
    a = host.args
    assert (a.robot_model, a.human_policy, a.shared_human, a.timing, a.language) == ("none", "qwen", True, "free", "on")
    with pytest.raises(SystemExit):
        runner.parse_args(["--out", "/nonexistent", "--robot-model", "scripted"])


def test_two_seats_each_with_the_other_as_partner():
    runner, host = pair()
    first, second = host.persons
    assert isinstance(first, runner.hr.Collab)
    assert [(p.seat.label, p.seat.partner.label, p.actor) for p in host.persons] == [
        ("person_0", "person_1", "person"), ("person_1", "person_0", "partner")]  # fmt: skip
    assert first.seat is not second.seat and first.seat.block_clock is not second.seat.block_clock
    for p in host.persons:
        assert p.seat.partner.kind == "person" and p.seat.retract.partner_kind == "person"
        assert p.seat.own_stall is not None and p.seat.ladder is not None
        assert p.seat.schedule is not p.other.seat.schedule
        assert p.wording() == dict(partner_noun="the other person", actor_label=p.seat.label,
                                   partner_label=p.other.seat.label)  # fmt: skip
    assert (first.human_dir, second.human_dir) == ("human_0", "human_1")
    assert (first.top_azimuth, second.top_azimuth) == (180.0, 0.0)
    assert host.mutual.actors == ("person_0", "person_1")
    second.body_view = dict(left="the grey towel", right=None, moving=True, hands={})
    second.skills = SimpleNamespace(current=None, human=SimpleNamespace(attached={}))
    assert first.seat.partner.observed() == second.body_view
    second.decisions_counted = second.args.human_decisions
    assert first.seat.partner.observed()["active"] is False and first.seat.partner.stopped()
    second.body_geoms = [5, 6]
    assert first.seat.partner.geoms() == [5, 6]


def test_only_what_the_other_holds_or_is_taking_is_occupied():
    _, host = pair()
    first, second = host.persons
    second.skills = SimpleNamespace(current=None, human=SimpleNamespace(attached={}))
    assert first.partner_use() == (set(), set())
    second.skills.human.attached = {"dish_towel": ("r",)}
    assert first.partner_use() == ({"item/dish_towel"}, set()) and first.partner_holds() == {"dish_towel"}
    second.skills.current = dict(task="PutAway_fork", info=dict(item="fork", place="utensil_cup"))
    assert first.partner_use() == ({"item/dish_towel", "item/fork"}, {"PutAway_fork"})
    second.skills.current = dict(task="Recover_fork", info=dict(item="fork"))
    assert first.partner_use() == ({"item/dish_towel"}, set())


def test_the_second_seat_cannot_start_what_the_first_just_took():
    agent = CleanupAgent.__new__(CleanupAgent)
    started = []
    agent.start = lambda task, occupied=(): started.append((task, set(occupied))) and None
    agent.start_result = None
    record = agent.begin(dict(chosen="PutAway_fork", start_error=None), {"item/fork"}, {"PutAway_fork"})
    assert not started and "other person first" in record["start_error"]
    record = agent.begin(dict(chosen="PutAway_spoon", start_error=None), {"item/fork"}, {"PutAway_fork"})
    assert started == [("PutAway_spoon", {"item/fork"})] and record["start_error"] is None
    assert agent.begin(dict(chosen=None, start_error=None)) == dict(chosen=None, start_error=None)


def test_each_seat_speaks_under_its_own_label_and_hears_only_the_other():
    channel = talk_channel.TalkChannel()
    protocol = ccl.TalkProtocol(channel)
    assert protocol.person_says("I take the plates.", 3.0, None, speaker="person_0")
    assert protocol.person_says("Then I wipe.", 3.5, None, speaker="person_1")
    assert [(line.who, line.text) for line in channel.lines] == [("person_0", "I take the plates."),
                                                                 ("person_1", "Then I wipe.")]  # fmt: skip
    new, cursor = channel.since(0, "person_1")
    heard = protocol.partner_lines(new, 4.0)
    assert [line.text for line in heard] == ["Then I wipe."] and cursor == 2
    assert [m["speaker"] for m in protocol.sent] == ["person_0", "person_1"]
    channel, protocol = talk_channel.TalkChannel(), None
    protocol = ccl.TalkProtocol(channel)
    protocol.person_says("Could you take the cups?", 1.0)
    channel.say("robot", "Yes.", 2.0)
    assert [line.text for line in protocol.robot_lines(2.5)] == ["Yes."]
    assert [(m["speaker"], m["text"]) for m in protocol.sent] == [("person", "Could you take the cups?"),
                                                                  ("robot", "Yes.")]  # fmt: skip


class GuardStub:
    """SharedSpaceGuard / SharedSpaceYield as PersonSpaceGuard.step uses them: the other's body always in the way."""

    active = None

    def __init__(self, clear=True):
        self.resumes, self.clear, self.margins = [], clear, []

    def clear_of_partners(self, actor, path, margin=None):
        self.margins.append(margin)
        return self.clear

    def reasons(self, proposals):
        return ["shared space: rh_palm / other__lh_palm clearance 0.0040 m"]

    def deepens(self, path, actor=0, tol=0.001):
        return True

    def update(self, proposals, reasons, eligible, **kw):
        self.resumes.append(kw["resume_targets"][0])
        return {}, None


def guarded(priority, clear=True):
    stub = GuardStub(clear)
    space = ccl.PersonSpaceGuard(stub, stub, give_up_s=float("inf"))
    space.priority = priority
    skills = SimpleNamespace(human=SimpleNamespace(blocked_reason=None, attached={}),
                             reservation_preview=lambda t, dt: [dict(joint=0.0)],
                             resume_target=lambda t: dict(joint=0.1))  # fmt: skip
    return space, stub, skills


def test_in_a_mutual_hold_the_earlier_job_goes_first_and_any_other_hold_is_as_before():
    for priority in (None, lambda: False):
        space, stub, skills = guarded(priority)
        paused, reason, _ = space.step(skills, {}, 5.0, 0.01, ("PutAway_fork", 3.0), 7.0)
        assert paused and reason.startswith("shared space:") and space.held_by_partner and not space.first
        assert stub.resumes == [dict(joint=0.1)] and not [e for e in space.events if e.get("yielding") == "goes_first"]
    space, stub, skills = guarded(lambda: True)
    paused, reason, _ = space.step(skills, {}, 5.0, 0.01, ("PutAway_fork", 3.0), 7.0)
    assert not paused and reason is None and space.first
    assert space.held_by_partner
    assert stub.resumes == [None]
    space.step(skills, {}, 5.01, 0.01, ("PutAway_fork", 3.0), 7.01)
    assert [e["yielding"] for e in space.events] == ["goes_first"] and space.first_s == 0.02
    assert "first_s" not in space.summary() and "goes_first" not in space.stats
    assert stub.margins == [ccl.FIRST_CLEAR_M, ccl.FIRST_CLEAR_M]
    space, stub, skills = guarded(lambda: True, clear=False)
    paused, reason, _ = space.step(skills, {}, 5.0, 0.01, ("PutAway_fork", 3.0), 7.0)
    assert paused and reason.startswith("shared space:") and not space.first and space.held_by_partner
    assert stub.resumes == [dict(joint=0.1)] and not space.events


def test_who_goes_first_is_the_earlier_job_then_seat_0():
    _, host = pair()
    first, second = host.persons
    for p in host.persons:
        p.skills = SimpleNamespace(current=dict(task="PutAway_x", t_start=10.0), human=SimpleNamespace(attached={}))
        p.space = SimpleNamespace(held_by_partner=True)
    assert first.goes_first() and not second.goes_first()
    second.skills.current["t_start"] = 9.5
    assert second.goes_first() and not first.goes_first()
    first.space.held_by_partner = False
    assert not second.goes_first()
    first.space.held_by_partner, first.skills.current = True, None
    assert not second.goes_first() and not first.goes_first()


def test_a_partner_line_wakes_a_person_at_most_once_a_second_and_each_seat_has_its_seed():
    runner, host = pair()
    p = host.persons[1]
    assert p.message_wake_gap_s == runner.MESSAGE_WAKE_GAP_S == 1.0 and p.seat.message_wake_gap_s == 1.0
    line = talk_channel.Line(0.0, "person_0", "I take the plates.")
    p.seat.inbox = [line]
    assert p.message_wakes(5.0, [line])
    p.seat.inbox = [line, line]
    assert not p.message_wakes(5.4, [line])
    assert not p.message_wakes(5.9, []) and p.seat.inbox
    assert p.message_wakes(6.0, [])
    assert not p.message_wakes(6.01, [])
    assert not p.message_wakes(7.5, [])
    p.seat.inbox = [line]
    assert not p.message_wakes(6.5, [line])
    p.seat.inbox = []
    assert not p.message_wakes(7.2, [])
    assert [q.seat_seed() for q in host.persons] == [401, 1401]
    hr = runner.hr.Collab(host.args)
    hr.seat.inbox = [line]
    assert hr.message_wake_gap_s == 0.0 and hr.message_wakes(5.0, [line]) and hr.message_wakes(5.01, [line])
    assert not hr.message_wakes(5.02, []) and hr.seat_seed() == 401
