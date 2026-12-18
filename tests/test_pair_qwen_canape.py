"""Canapé on the person seat (canape/collab_person.py): the H+R person through one seat, and the Qwen H-H condition
(pair-qwen: two seats of the same person, no robot). Stubs only: no MuJoCo scene, no model call."""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run"), str(ROOT / "tests")]

from canape_person_stub import Runner, answer, executor, host, person  # noqa: E402
from scripts.run.canape import collab_partner as cp  # noqa: E402
from scripts.run.canape import collab_person as cps  # noqa: E402
from cooke.human import person_seat as ps  # noqa: E402
from cooke.runtime import talk_channel  # noqa: E402, F401
from cooke.evaluation import blocked_rule  # noqa: E402
from cooke.human import human_policy as hp  # noqa: E402

PAIR_RUN = (ROOT / "scripts/run/two_human/pair_run.py").read_text()
CATALOGUE = {"PlaceCracker_canape_1": "lay a cracker as the base of canape 1",
             "TakeOffLayer_canape_1": "take the top layer off canape 1 (yours back to its bowl, the partner's to a free "
                                      "table spot)"}  # fmt: skip
GUARD = "shared space: person_right_hand / other__left_hand clearance 0.0040 m"


def prompts(tmp_path, monkeypatch, *, dialogue, pair):
    """The static prompt of each person, built by CollabPerson.make_human with the stand-in client."""
    monkeypatch.setattr(cp, "REHEARSAL", True)
    seats = 2 if pair else 1
    owner = host(dialogue=dialogue, seats=seats, partner_noun=hp.OTHER_PERSON if pair else hp.PARTNER_NOUN,
                 setting="shared_talk" if dialogue else "shared", human_model="stand-in", human_max_tokens=400,
                 human_sampling=None, robot_timing="freeze")  # fmt: skip
    owner.out, owner.usage = tmp_path, None
    owner.script = dict(person=dict(workspace="You use only the one set of ingredients at your own station."))
    owner.recipe_text = (cp.PROMPTS / "recipe.md").read_text().strip()
    out = []
    for i in range(seats):
        p = cps.CollabPerson(owner, i, seats)
        q = p.make_human(CATALOGUE)
        assert (tmp_path / p.folder / "static_prompt.txt").read_text() == q.prompt
        out.append((p, q))
    return out


@pytest.mark.parametrize("dialogue", [True, False])
def test_the_h_r_person_keeps_the_robot_wording_and_his_folder(tmp_path, monkeypatch, dialogue):
    [(p, q)] = prompts(tmp_path, monkeypatch, dialogue=dialogue, pair=False)
    assert (p.label, p.folder, q.partner_noun, q.actor_label) == ("person", "human", "robot", "person")
    assert "the other person" not in q.prompt and "You are the human partner working with a robot." in q.prompt
    assert "Shared recipe (both partners receive exactly this specification):" in q.prompt
    for k, (robot_text, _) in enumerate(cps.HH_WORDING):
        assert (robot_text in q.prompt) == (dialogue or k not in cps.HH_TALK_ONLY), robot_text
    assert q.client.chat.cache == "cache_control" and q.client.chat.meter is p.meter


@pytest.mark.parametrize("dialogue", [True, False])
def test_the_h_h_card_and_prompt_name_the_other_person(tmp_path, monkeypatch, dialogue):
    pair = prompts(tmp_path, monkeypatch, dialogue=dialogue, pair=True)
    (tmp_path / "hr").mkdir()
    [(_, robot_q)] = prompts(tmp_path / "hr", monkeypatch, dialogue=dialogue, pair=False)
    for i, (p, q) in enumerate(pair):
        text = q.prompt
        assert (p.label, p.folder, q.partner_noun, q.actor_label) == (
            f"person_{i}",
            f"human_{i}",
            "the other person",
            f"person_{i}",
        )
        assert q.seed == p.seed == 1000 * i
        assert re.search(r"(?<![A-Za-z_])robot(?![A-Za-z_])", text, re.I) is None, re.findall(
            r".{40}(?<![A-Za-z_])robot(?![A-Za-z_]).{20}", text, re.I
        )[:3]
        assert "robot_observed" in text
        assert "Shared recipe (both partners receive exactly this specification):" in text
        assert ("You can talk with the other person." in text) == dialogue
        assert f"(dialogue actor 'person_{i}')" in text and "Your partner is the other person." in text
        for left in ("ask it", "tell it", "let it decide", "it announces", "it offers", "it holds", "work to it",
                     "its own", "its reply", "its involvement", "its delivered", "changed its work", "not its job",
                     "gripper", "other person arm", "other person tasks", "other person compliance",
                     "other person recovery"):  # fmt: skip
            assert left not in text, left
        assert "do not ask them to do task work; you may ask them to move out of your way." in text
        assert "even when no arm of the other person physically blocks you." in text
        assert '"Could you move your hands away' in text
        if dialogue:
            assert "ask them only to move out of your way, without naming what you want to take or do" in text
        assert len(text.splitlines()) == len(robot_q.prompt.splitlines())
        schema = json.loads((tmp_path / p.folder / "response.schema.json").read_text())
        assert "robot" not in json.dumps(schema).replace("robot_observed", "")
    sides = ["Seen from the other person, plate 1 is on the other person's left (your right), plate 2 is in the middle "
             "and plate 3 is on the other person's right (your left).",
             "Plate 1 is on your left (the other person's right), plate 2 is in the middle and plate 3 is on your right "
             "(the other person's left)."]  # fmt: skip
    assert all(texts.count(side) == 1 for texts, side in zip((pair[0][1].prompt, pair[1][1].prompt), sides))
    assert "the person's right" not in pair[0][1].prompt + pair[1][1].prompt
    assert cps.HH_CARD_SIDES[0] in robot_q.prompt
    assert pair[0][1].prompt.replace("person_0", "person_1").replace(sides[0], sides[1]) == pair[1][1].prompt
    assert pair[0][0].meter is not pair[1][0].meter


@pytest.mark.parametrize("dialogue", [True, False])
def test_each_turns_text_names_the_other_person_too(tmp_path, monkeypatch, dialogue):
    observation = dict(
        sim_time_s=12.5, running_skill=None, partner_messages=[dict(t=11.0, text="The robot is not here, ask it later.")],
        recent_dialogue=[dict(id=0, t=11.0, who="person_0", text="The robot is not here, ask it later.")],
        robot_observed=dict(visible_activity="the other person's hands are empty", hands={}, holding={}),
        human_engine=dict(available_tasks=["PlaceCracker_canape_1"]),
    )  # fmt: skip
    turn = dict(observation=dict(sim_time_s=8.0),
                response=dict(command=dict(type="wait", duration_s=2), partner_message=None, partner_work=[]))  # fmt: skip
    (tmp_path / "hr").mkdir()
    [(_, robot_q)] = prompts(tmp_path / "hr", monkeypatch, dialogue=dialogue, pair=False)
    assert "user_text" not in vars(robot_q)
    robot_q.turns = [turn]
    robot_text = robot_q.user_text(dict(observation))
    for i, (p, q) in enumerate(prompts(tmp_path, monkeypatch, dialogue=dialogue, pair=True)):
        q.turns = [turn]
        text = q.user_text(dict(observation))
        static = "\n".join(line for line in text.splitlines()
                           if not line.startswith(("CURRENT OBSERVATION ", "CURRENT MEASURED FACTS ", "NEW PARTNER MESSAGES: ")))  # fmt: skip
        assert re.search(r"(?<![A-Za-z_])robot(?![A-Za-z_])", static, re.I) is None
        for left in ("ask it", "it announces", "its job", "gripper", "its own"):
            assert left not in static, left
        assert (
            "do not ask them to do task work; you may ask them to move out of your way. Track the jobs they announce in"
            in text
        )
        assert ("is not their job." in text) == dialogue and ("yielding or empty hands." in text) == dialogue
        assert "The robot is not here, ask it later." in text
        assert len(text.splitlines()) == len(robot_text.splitlines())
        assert f"(dialogue actor 'person_{i}')" in text
    for robot_side, _ in cps.HH_TURN_WORDING:
        assert (robot_side in robot_text) == (dialogue or robot_side == cps.HH_WORDING[0][0]), robot_side


def test_a_moved_sentence_fails_instead_of_leaving_the_robot_pronoun():
    with pytest.raises(ValueError, match="H-H wording"):
        cps.hh_wording("The robot chooses its own work.", hp.OTHER_PERSON, "person_0")


def test_the_first_decision_is_an_idle_persons_and_the_cap_ends_them():
    p = person(asked=0)
    assert p.due(0.0, in_idle=False) is None and p.due(0.0, in_idle=True) == "initial"
    p.seat.asked = 1
    p.qwen.turns = [None] * 200
    assert p.due(100.0, in_idle=True) is None


def asked_before_the_seat(state, t, in_idle):
    """Whether pair_run asked the Canapé person at a decision tick before the port, written out:
    CollabPartner.human_due for a person in the idle list, else CollabPartner.message_wake (which also ends a block
    whose piece is gone). ``state``: capped, dialogue, lines, next_ask, blocked, attached, paused_s."""
    if state["capped"]:
        return False
    due = (state["dialogue"] and state["lines"]) or t >= state["next_ask"]
    if in_idle and due:
        return True
    if state["blocked"] and not state["attached"]:
        state["blocked"] = False
    if state["blocked"] and t >= state["next_ask"]:
        return True
    if state["paused_s"] is not None and state["paused_s"] >= blocked_rule.DECIDE_AFTER_S and t >= state["next_ask"]:
        return True
    return bool(state["dialogue"] and state["lines"])


def test_new_job_wake_is_consumed_and_the_next_idle_interval_starts_at_the_answer():
    p = person()
    answer(p, 2.0, {"type": "continue"})
    assert p.due(3.0, in_idle=True, offered=False) is None
    assert p.due(3.5, in_idle=False, offered=True) is None
    assert p.due(3.5, in_idle=True, offered=True) == "job_available"
    answer(p, 3.5, {"type": "continue"}, obs={"human_engine": {"available_tasks": ["PlaceCracker"]}})
    assert p.due(8.49, in_idle=True, offered=True) is None
    assert p.due(8.5, in_idle=True, offered=True) == "idle"


def test_he_is_asked_exactly_when_pair_run_asked_him_before_the_seat():
    import itertools

    t, checked = 40.0, 0
    grid = itertools.product((False, True), (False, True), (False, True), (False, True), (False, True), (False, True),
                             (None, 0.5, 1.0, 4.0), (39.0, 40.0, 41.0, None), (False, True))  # fmt: skip
    for dialogue, lines, in_idle, blocked, attached, capped, paused_s, next_ask, speaks_first in grid:
        if (lines and not dialogue) or (next_ask is None and blocked):
            continue
        first = next_ask is None
        state = dict(capped=capped, dialogue=dialogue, lines=lines, blocked=blocked, attached=attached,
                     paused_s=paused_s, next_ask=-math.inf if first else next_ask)  # fmt: skip
        p = person(host(dialogue=dialogue, time=t), attached=["feta_h_2"] if attached else [], asked=0 if first else 1)
        if not first:
            p.seat.next_ask = next_ask
        p.blocked = dict(task="PlaceFeta_canape_4") if blocked else None
        p.human_paused_since = None if paused_s is None else t - paused_s
        p.qwen.turns = [None] * (200 if capped else 3)
        if speaks_first and dialogue:
            p.talk.say("person", "my own line", 39.5)
        if lines:
            p.talk.say("robot", "Could you pass the salmon?", 39.9)
        expected = asked_before_the_seat(state, t, in_idle)
        why = p.due(t, in_idle)
        assert (why is not None) == expected, (state, in_idle, why)
        assert (p.blocked is not None) == bool(state["blocked"]), (state, in_idle)
        checked += 1
    assert checked == 1344


def test_a_partner_line_wakes_him_idle_or_busy_and_is_shown_once():
    p = person(host(dialogue=True, t0=2.0, time=12.0))
    p.seat.next_ask = 50.0
    assert p.due(10.0, in_idle=True) is None and p.due(10.0, in_idle=False) is None
    p.talk.say("robot", "Could you pass the salmon?", 11.5)
    p.talk.say("person", "my own line", 11.6)
    assert p.due(10.0, in_idle=False) == "partner_message"
    obs, _ = p.seat.observe(12.0)
    assert obs["partner_messages"] == [dict(t=9.5, text="Could you pass the salmon?")]
    assert [x["who"] for x in obs["recent_dialogue"]] == ["robot", "person"]
    assert list(obs)[:3] == ["sim_time_s", "running_skill", "partner_messages"]
    assert obs["robot_observed"] == dict(hands={}, holding={})
    assert p.due(10.0, in_idle=False) is None


def test_the_guard_wakes_a_busy_person_only_when_his_ask_time_has_come():
    p = person(time=30.0)
    p.human_paused_since, p.human_pause_reason = 29.5, GUARD
    p.seat.next_ask = 20.0
    assert p.due(30.0, in_idle=False) is None
    p.data.time = 29.5 + blocked_rule.DECIDE_AFTER_S
    assert p.due(30.5, in_idle=False) == "obstruction"
    p.seat.next_ask = 33.0
    assert p.due(30.5, in_idle=False) is None


def test_the_ask_schedule_counts_from_the_episode_start_and_no_rule_moves_it():
    p = person(t0=2.5, time=12.5)
    seat, schedule = p.seat, p.seat.schedule
    assert isinstance(schedule, cps.CanapeAsk) and schedule.idle_s == 5.0
    assert answer(p, 10.0, dict(type="continue")) is None and seat.next_ask == 15.0
    assert answer(p, 10.0, dict(type="wait", duration_s=7)) is None and seat.next_ask == 10.0
    assert p.seat.hooks.runner.calls[-1] == ("wait", 7)
    assert answer(p, 10.0, dict(type="start_task", task_id="A")) is None and seat.next_ask == 10.0
    p.human_paused_since = 11.0
    assert answer(p, 10.0, dict(type="wait", duration_s=7)) is None and seat.next_ask == 17.0
    assert answer(p, 10.0, dict(type="wait", duration_s=None)) is None and seat.next_ask == 15.0
    p.human_paused_since = None
    assert answer(p, 10.0, None, error="bad JSON") == "Command rejected: bad JSON" and seat.next_ask == 15.0
    assert answer(p, 10.0, dict(type="stop"), intent="the robot asked") is None and seat.own_stop is False
    assert p.seat.hooks.runner.calls[-1] == ("stop", "the robot asked")
    seat.next_ask = 99.0
    schedule.woken(seat, 14.5, "obstruction")
    assert seat.next_ask == 99.0
    schedule.held_until_done(seat, 14.5, "own_stall")
    assert seat.next_ask == 12.0
    assert p.host.human_ready is True


def test_the_blocked_rule_gives_up_in_pair_runs_words_with_the_seats_partner():
    p = person(time=0.0)
    skills = p.executor
    skills.current = dict(task="PlaceFeta_canape_4", t_start=3.0, execution_id="e1", info={})
    t = 0.0
    while t <= blocked_rule.GIVE_UP_AFTER_S + 0.02:
        p.data.time = t
        p.seat.block_step(t, GUARD)
        t = round(t + 0.01, 2)
    give_up = [c for c in p.seat.hooks.runner.calls if c[0] == "give_up"]
    assert give_up == [
        (
            "give_up",
            "PlaceFeta_canape_4",
            15.0,
            GUARD,
            "gave up after 15 s held: the robot's arm kept the shared space occupied",
        )
    ]
    assert p.seat.record(20.0)["human_blocked"]["by"] == "robot" and p.seat.block_clock.give_ups == 1
    skills.current = dict(task="PutDownHeld", t_start=20.0, execution_id="e2", info={})
    assert p.seat.hooks.job(p.seat) is None
    skills.current = dict(task="PlaceFeta_canape_5", t_start=21.0, execution_id="e3", info={})
    skills.human.failed = "x"
    assert p.seat.hooks.job(p.seat) is None
    skills.human.attached["feta_h_2"] = ("r", None, None)
    assert p.seat.hooks.job(p.seat) == ("PlaceFeta_canape_5", 21.0)


def pair():
    owner = host(dialogue=True, seats=2, partner_noun=hp.OTHER_PERSON)
    people = [cps.CollabPerson(owner, i, 2) for i in range(2)]
    for p in people:
        p.qwen = SimpleNamespace(turns=[])
        p.executor = executor(label="person" if p.index == 0 else "person:other")
        p.executor.human.hand_body = dict(l=1, r=2)
        p.model = None
    guard = SimpleNamespace(_actor_geoms=lambda i: [10 + i])
    for i, p in enumerate(people):
        other = people[1 - i]
        partner = ps.PersonPartner(other.label, lambda: {}, lambda o=other: {n: "right" for n in o.executor.human.attached},
                                   geoms=lambda o=other: guard._actor_geoms(o.index), stopped=other.finished)  # fmt: skip
        p.make_seat(None, p.executor, partner, Runner())
        p.seat.asked = 1
    return owner, people


def test_two_seats_hear_each_other_under_their_own_labels():
    owner, (a, b) = pair()
    assert (a.label, b.label, a.seat.partner.label, b.seat.partner.label) == (
        "person_0",
        "person_1",
        "person_1",
        "person_0",
    )
    assert (a.seat.partner.kind, a.seat.partner.noun, a.seat.retract.partner_kind) == (
        "person",
        "the other person",
        "person",
    )
    assert a.seat.block_clock is not b.seat.block_clock and a.seat.own_stall is not b.seat.own_stall
    assert a.hold_exit is not b.hold_exit and a.hold_exit.clock is a.seat.own_stall
    a.seat.next_ask = b.seat.next_ask = 50.0
    assert answer(a, 4.0, dict(type="continue"), "I am laying the crackers.") is None
    assert [(x.who, x.text) for x in owner.talk.lines] == [("person_0", "I am laying the crackers.")]
    a.seat.next_ask = 50.0
    assert a.due(5.0, in_idle=True) is None
    assert b.due(5.0, in_idle=False) == "partner_message"
    obs, _ = b.seat.observe(5.0)
    assert obs["partner_messages"] == [dict(t=4.0, text="I am laying the crackers.")]
    assert obs["robot_observed"]["visible_activity"] == "the other person's hands are empty"
    b.human_paused_since, b.human_pause_reason = 4.5, GUARD
    answer(b, 5.0, dict(type="wait", duration_s=2), "Could you move your hand?")
    hold = b.obstruction_observation()
    assert (
        hold["safety_hold"] == GUARD
        and hold["obstruction"]["last_own_utterance"]["text"] == "Could you move your hand?"
    )
    assert hold["obstruction"]["partner_replies"] == []
    rows = [json.loads(x) for x in owner.timeline.getvalue().splitlines()]
    assert [(r["seat"], r["image"]) for r in rows] == [(0, "human_0/frames/000.jpg"), (1, "human_1/frames/000.jpg")]


def woken(p, t, command=None, message=None):
    """One decision as pair_run runs it: due at episode time ``t``, the seat observes at world time, then the answer."""
    why = p.due(t, in_idle=False)
    if why is not None:
        p.seat.human_reason = why
        p.data.time = t + p.t0
        p.seen = p.seat.observe(t + p.t0)[0]
        answer(p, t, command or dict(type="continue"), message)
    return why


def test_each_seat_has_its_own_seed_and_a_partner_line_wakes_him_once_a_second():
    owner, (a, b) = pair()
    assert (a.seed, b.seed, person().seed) == (0, 1000, 0) and cps.seat_seed(204, 1) == 1204
    assert (a.seat.message_wake_gap_s, b.seat.message_wake_gap_s) == (cps.MESSAGE_WAKE_GAP_S, 1.0)
    a.seat.next_ask = b.seat.next_ask = 99.0
    owner.talk.say("person_0", "First line.", 10.0)
    assert woken(b, 10.0) == "partner_message"
    b.seat.next_ask = 99.0
    owner.talk.say("person_0", "Second line.", 10.3)
    assert woken(b, 10.5) is None and woken(b, 10.99) is None
    assert woken(b, 11.0) == "partner_message"
    assert b.seen["partner_messages"] == [dict(t=10.3, text="Second line.")]
    b.seat.next_ask = 11.2
    owner.talk.say("person_0", "Third line.", 11.1)
    assert b.due(11.25, in_idle=True) == "initial"


def test_with_the_robot_every_line_wakes_him_at_once_on_the_episode_clock():
    p = person(host(dialogue=True, t0=2.0))
    assert p.seat.message_wake_gap_s == 0.0
    p.seat.next_ask = 99.0
    p.talk.say("robot", "First line.", 12.0)
    assert woken(p, 10.0) == "partner_message" and p.seat.message_wake_t == 10.0
    p.seat.next_ask = 99.0
    p.talk.say("robot", "Second line.", 12.25)
    assert woken(p, 10.25) == "partner_message"


def test_each_person_reads_his_own_holdings_as_person_and_the_others_under_the_partners_name():
    """The engine names the bodies "person" and "person:other" whoever reads. Seat 1 read himself as "person:other"
    and his partner as "person" (his own label with the robot)."""
    state = dict(t=3.0, holders={"ham_h_2": ["person", "left"], "feta_r_1": ["person:other", "right"]},
                 where={"ham_h_2": "held:person:left", "feta_r_1": "held:person:other:right", "cracker_h_1": "plate:plate_1"})  # fmt: skip
    kept = json.loads(json.dumps(state))
    _, (a, b) = pair()
    alone = person()
    for p in (a, b, alone):
        p.seat.hooks.runner.observation = lambda: dict(
            sim_time_s=1.0, human_engine=dict(available_tasks=["A"], state=state)
        )
    seen = [p.seat.observe(1.0)[0]["human_engine"] for p in (a, b, alone)]
    assert seen[0]["state"]["holders"] == {"ham_h_2": ["person", "left"], "feta_r_1": ["other person", "right"]}
    assert seen[0]["state"]["where"]["feta_r_1"] == "held:other person:right"
    assert seen[1]["state"]["holders"] == {"ham_h_2": ["other person", "left"], "feta_r_1": ["person", "right"]}
    assert seen[1]["state"]["where"] == {"ham_h_2": "held:other person:left", "feta_r_1": "held:person:right",
                                         "cracker_h_1": "plate:plate_1"}  # fmt: skip
    assert all(x["available_tasks"] == ["A"] and x["state"]["t"] == 3.0 for x in seen)
    assert seen[2]["state"] is state and state == kept
    assert (
        hp.partner_bare(hp.OTHER_PERSON) == "other person"
    )


def test_the_same_start_probe_lists_both_stand_ins_offers_lowest_canape_first(monkeypatch):
    """HRC_CHECK_PAIR_START=same (a free check with stand-ins; episode.sbatch clears HRC_CHECK_*): both persons go for
    the same plate from the start. A real model's offers and the H+R person's are never reordered."""
    tasks = ["PlaceCracker_canape_7", "ClearPlate_plate_1", "PlaceCucumber_canape_4", "PlaceCracker_canape_2"]
    same = ["PlaceCracker_canape_2", "PlaceCucumber_canape_4", "PlaceCracker_canape_7", "ClearPlate_plate_1"]
    _, (a, b) = pair()
    alone = person()
    for p in (a, b, alone):
        p.seat.hooks.runner.observation = lambda: dict(sim_time_s=1.0, human_engine=dict(available_tasks=list(tasks)))
    offers = lambda p: p.seat.observe(1.0)[0]["human_engine"]["available_tasks"]  # noqa: E731
    monkeypatch.setattr(cp, "REHEARSAL", True)
    assert offers(a) == tasks and offers(b) == tasks
    monkeypatch.setenv(cps.PROBE_START_ENV, "same")
    assert offers(a) == same and offers(b) == same and offers(alone) == tasks
    assert "HRC_CHECK_PAIR_START=same" in cps.PROBE_START_NOTE
    monkeypatch.setattr(cp, "REHEARSAL", False)
    assert offers(b) == tasks and not cps.probe_same_start()


def test_the_guard_between_two_persons_frees_a_body_hold_and_keeps_the_path_order():
    """pair_run: a hold by the other person's body follows the no-deeper exception (as toward the robot's body); a hold
    by his earlier admitted path stays (a tie: seat 0); no automatic yield. H+R keeps its own line."""
    s = PAIR_RUN
    base = s.index("drawing_back = collab is not None or ended.human.failed is not None")
    pair_rule = s.index('drawing_back = bool((getattr(space_guard, "blockers", None) or [set()] * PEOPLE)[i])')
    assert 0 < pair_rule - base < 1100 and "if PAIR_QWEN:" in s[base:pair_rule]
    assert pair_rule < s.index("if not space_guard.deepens(proposals[i], actor=i):") < s.index("seats[i].retract_step(")
    assert "allow_yield=collab is None," in s
    guard = (ROOT / "cooke/human/shared_plate_guard.py").read_text()
    reasons = guard[
        guard.index("    def reasons(self, proposals):") : guard.index("    def robot_reason(self, scratch):")
    ]
    assert "self.blockers[actor].add(other)" in reasons
    assert 'loser = max((first, second), key=lambda i: (self._order.get(i, float("inf")), i))' in reasons
    assert reasons.index("self.blockers[actor].add(other)") < reasons.index("if reasons[first] or reasons[second]:")
    rules = cp.CollabPartner.seat_rules(SimpleNamespace(persons=[SimpleNamespace(seed=4), SimpleNamespace(seed=1004)]))
    assert rules["seat_seeds"] == [4, 1004] and rules["message_wake_gap_s"] == 1.0 and rules["seat_seed_step"] == 1000
    assert rules["guard"]["automatic_yield"] is False and "no-deeper" in rules["guard"]["body_hold"]


def test_a_person_is_not_told_the_other_persons_task():
    """pair_run's partner_activity (the other human's task and item) is empty for the H+R person; a model person of the
    pair sees his partner through robot_observed only, as he sees the robot."""
    activity = [dict(actor=0, task="PlaceCracker_canape_1", item="cracker_h_3")]
    _, (a, b) = pair()
    alone = person()
    seen = lambda: dict(sim_time_s=1.0, running_skill=None, partner_activity=list(activity))  # noqa: E731
    for p in (a, b, alone):
        p.seat.hooks.runner.observation = seen
    assert b.seat.observe(1.0)[0]["partner_activity"] == [] and a.seat.observe(1.0)[0]["partner_activity"] == []
    assert alone.seat.observe(1.0)[0]["partner_activity"] == activity
    assert list(b.seat.observe(1.0)[0])[:3] == ["sim_time_s", "running_skill", "partner_activity"]


def test_two_persons_give_up_and_retract_with_the_other_person_as_the_robot():
    owner, (a, b) = pair()
    assert a.seat.hooks.give_up_text(a.seat, GUARD).endswith("the other person kept the shared space occupied")
    assert (
        "kept the shared space occupied" in cps.cos.ROBOT_GIVE_UP
    )
    a.executor.current = dict(task="PlaceFeta_canape_4", execution_id="e1", info={})
    a.executor.human.failed, a.executor.human.reach_failure = "gave up", dict(kind="given_up")
    a.seat.retract_step(1.0, GUARD, [])
    assert a.seat.hooks.runner.calls[-1] == ("gap_shrinks", [11])
    assert a.seat.record(2.0)["human_blocked"]["by"] == "partner"
    assert a.seat.record(2.0)["human_forced_retracts"]["rule"]["partner_kind"] == "person"
    b.qwen.turns = [None] * 200
    assert b.finished() and not a.finished()
    assert a.seat.partner.observed(2.0)["active"] is False


def test_the_host_tells_the_state_engine_the_union_of_both_persons():
    tracker = cp.CollabPartner.__new__(cp.CollabPartner)
    tracker.data, tracker.t0, tracker.model = SimpleNamespace(time=10.0), 0.0, None
    tracker.dish_places = {}
    slots = {"canape_3": dict(base="cracker_h_2", members=["herb_cheese_r_3"]),
             "canape_4": dict(base="cracker_r_1", members=[])}  # fmt: skip
    engine = SimpleNamespace(state=dict(canape=dict(slots=slots), holders={}))
    scene = SimpleNamespace(finger_touch=lambda n: False, data=tracker.data, body=lambda n: 0)
    fail = lambda task: dict(task=task, ok=False)  # noqa: E731
    first = SimpleNamespace(results=[fail("PlaceSalmon_canape_3")] * 2, scene=scene, human=SimpleNamespace(attached={}),
                            current=dict(task="PlaceFeta_canape_4", info=dict(place="canape_4", item="feta_h_1")))  # fmt: skip
    second = SimpleNamespace(results=[fail("PlaceHam_canape_4")] * 2, scene=scene, human=SimpleNamespace(attached={}),
                             current=dict(task="PlaceSalmon_canape_3", info=dict(place="canape_3", item="salmon_r_1")))  # fmt: skip
    tracker.plate_clutter = lambda e, s: {}
    tracker.misaligned_layers = lambda e, s: {}
    tracker.duplicate_recovery_order = lambda state, s: {}
    tracker.reserve_human_places(engine, first, [second])
    assert engine.canape_reserved_places == {"canape_4": "feta_h_1", "canape_3": "salmon_r_1"}
    assert engine.canape_failed_tasks == ["PlaceHam_canape_4", "PlaceSalmon_canape_3"]
    tracker.reserve_human_places(engine, first)
    assert engine.canape_reserved_places == {"canape_4": "feta_h_1"}
    assert engine.canape_failed_tasks == ["PlaceSalmon_canape_3"]


def test_both_persons_out_of_decisions_and_idle_end_the_pair_episode():
    host_ = cp.CollabPartner.__new__(cp.CollabPartner)
    host_.settings = dict(human_decisions=3, stall_stop_s=0.0, robot_end="still", robot_calls=400)
    host_.robot, host_.robot_retired, host_.partner_kind = None, None, "person"
    host_.human_meters = [SimpleNamespace(refused=0), SimpleNamespace(refused=0)]
    host_.persons = [
        SimpleNamespace(qwen=SimpleNamespace(turns=[None] * 3)),
        SimpleNamespace(qwen=SimpleNamespace(turns=[None])),
    ]
    host_.human_busy = False
    assert host_.stop_reason() is None
    host_.persons[1].qwen.turns = [None] * 3
    host_.human_busy = True
    assert host_.stop_reason() is None
    host_.human_busy = False
    assert host_.stop_reason() == "both_stopped"
    host_.human_meters[1].refused = 1
    assert host_.stop_reason() == "human_spend_cap"
    with pytest.raises(ValueError):
        cp.CollabPartner(Path("/nowhere"), None, None, {}, Path("x"), Path("y"), 0, people=2, partner="robot")


def test_pair_qwen_is_a_canape_condition_with_an_evaluation_mode():
    from scripts.run.canape import launch
    from cooke.runtime.run_spec import case_record, write_evaluation

    assert launch.CONDITIONS == ("pair-qwen",) and "pair-qwen" in launch.EVAL_CONDITIONS
    with tempfile.TemporaryDirectory() as folder:
        for mode, setting in (("latency-free-comm-on", "shared_talk"), ("latency-free-comm-off", "shared")):
            path = write_evaluation("canape", mode, "argon", folder)
            args = argparse.Namespace(experiment=path, condition="pair-qwen", layout=None, out=Path("/out"),
                                      validate=False, pnp_fallback=False, seed=3, setting=None)  # fmt: skip
            argv, env, meta = launch.command(args)
            assert (env["CANAPE_PEOPLE"], env["CANAPE_COLLAB_PARTNER"], env["CANAPE_COLLAB_SETTING"]) == (
                "2",
                "person",
                setting,
            )
            assert (
                env["CANAPE_COLLAB_HUMAN_MODEL"] == "qwen/qwen3.5-27b" and env["CANAPE_COLLAB_ROBOT_TIMING"] == "freeze"
            )
            assert "scripts.run.canape.collab_visible_run" in argv
            assert meta["condition"] == "pair-qwen" and meta["configuration"]["people"] == 2
            assert meta["configuration"]["robot"] is None
            record = case_record("canape", "pair-qwen", path)
            assert record["evaluation"]["agent"] is None and record["evaluation"]["communication"] == (
                setting == "shared_talk"
            )
            collab = launch.command(argparse.Namespace(**{**vars(args), "condition": "collab"}))[1]
            assert collab["CANAPE_PEOPLE"] == "1" and "CANAPE_COLLAB_PARTNER" not in collab
            prepared = argparse.Namespace(experiment=path, setting=None, condition="pair-qwen")
            launch.campaign_prepare(prepared, argparse.ArgumentParser())
            assert prepared.setting == setting
        charged = write_evaluation("canape", "latency-aware-comm-on", "argon", folder)
        args = argparse.Namespace(experiment=charged, condition="pair-qwen", layout=None, out=Path("/out"),
                                  validate=False, pnp_fallback=False, seed=3, setting=None)  # fmt: skip
        with pytest.raises(ValueError, match="latency-free"):
            launch.command(args)


def test_pair_run_seats_only_the_collaborations_model_persons():
    s = PAIR_RUN
    assert 'PAIR_QWEN = COLLAB and os.environ.get("CANAPE_COLLAB_PARTNER") == "person"' in s
    assert "if COLLAB and (PEOPLE != (2 if PAIR_QWEN else 1) or not QWEN_ALL):" in s
    assert "keep_robot=COLLAB and not PAIR_QWEN" in s
    assert "if collab is not None and not PAIR_QWEN:\n    collab.make_robot(rm, ff)" in s
    tree = ast.parse(s)
    uses = [n for n in ast.walk(tree) if isinstance(n, ast.Subscript) and ast.unparse(n.value) == "seats"]
    guarded = {
        id(u)
        for n in ast.walk(tree)
        if isinstance(n, ast.If) and ast.unparse(n.test) == "seats"
        for u in ast.walk(n)
        if isinstance(u, ast.Subscript) and ast.unparse(u.value) == "seats"
    }
    assert uses and all(id(u) in guarded for u in uses)
    build = next(n for n in tree.body if isinstance(n, ast.If) and "make_seat" in ast.unparse(n))
    assert ast.unparse(build.test) == "collab is not None"
    for line in ('allow_yield=collab is None,', "if collab is None:\n            release_clear_retries()",
                 "drawing_back = collab is not None or ended.human.failed is not None",
                 'who = "the robot\'s arm" if collab is not None else "his partner"'):  # fmt: skip
        assert line in s, line
    assert "person_seat.decide_together([seats[i] for i in asked], float(d.time), due)" in s
    assert '"mutual_stall": mutual_stall.record(float(d.time) - t0)' in s and "mutual_stall = None\nif PAIR_QWEN:" in s


def test_two_persons_woken_from_a_wait_in_one_tick_are_both_offered_their_tasks():
    """Both chose a wait and each hears the other's line at the same tick: the second wake schedules with the first
    one no longer waiting (a recorded run's empty available_tasks, here for two seats)."""
    tree = ast.parse(PAIR_RUN)
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "wake_offers")
    seats = next(n for n in ast.walk(tree) if isinstance(n, ast.If) and ast.unparse(n.test) == "seats"
                 and "collab_person.due(" in ast.unparse(n))  # fmt: skip
    wake = next(n for n in ast.walk(seats) if isinstance(n, ast.If) and ast.unparse(n.test) == "i not in idle")
    namespace = dict(exception_wait_until=[50.0, 50.0])
    exec(compile(ast.Module(body=[function], type_ignores=[]), "pair_run.py", "exec"), namespace)
    scheduled = []

    def schedule_now(waiting):
        scheduled.append(set(waiting))
        return {}, {str(k): ({} if str(k) in waiting else {"PlaceCracker_canape_1": ""}) for k in (0, 1)}, {}

    state = dict(namespace, t=40.0, paused={"0", "1"}, idle=[], schedule_now=schedule_now, offers=None)
    for i in (0, 1):
        state["i"] = i
        exec(compile(ast.Module(body=wake.body, type_ignores=[]), "pair_run.py", "exec"), state)
    assert scheduled == [{"1"}, set()] and state["paused"] == set()
    assert all(state["offers"][k] for k in ("0", "1"))
    assert namespace["exception_wait_until"] == [40.0, 40.0]


def test_the_seat_runner_revalidates_the_second_start_of_a_tick():
    """Two persons decided on the same state: before the second start the offers are scheduled again."""
    tree = ast.parse(PAIR_RUN)
    runner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SeatRunner")
    start = next(n for n in runner.body if isinstance(n, ast.FunctionDef) and n.name == "start")
    text = ast.unparse(start)
    assert text.index("decision['schedule'](decision['paused'])") < text.index("start_command(i, cmd")
    assert "if decision['started']:" in text and "decision['started'].append(i)" in text
