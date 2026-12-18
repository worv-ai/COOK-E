"""The speech rule: configs/prompts/person_comm_on.md (settings ``human.comm_on_prompt``), the last paragraph of the
person's prompt on every task, only with communication on. No physics, no model call."""

import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run"), str(ROOT / "scripts/run/cleanup")]

from cooke.runtime import run_spec  # noqa: E402
from cooke.evaluation import human_rules  # noqa: E402
from cooke.human import human_policy as hp  # noqa: E402

COMM_ON = "configs/prompts/person_comm_on.md"
QUIET_SHA256 = "b8bf650b2d13112e0125e006f6edf0c740ff59c9756d448ba2a5c249963054c8"
QUIET_OTHER_PERSON = (
    "The other person decides their own actions. Do not tell them which object to use, which part of the task to do, "
    "or where to put anything, and do not choose between options they offer for their own actions. Do not narrate "
    "your work: do not report your progress after each step, do not announce what you are about to do, do not "
    "announce a change of your plan even when it affects the other person's work, and do not point out the other "
    "person's mistakes or the state of the workspace unless they ask. Set partner_message to null unless one of these "
    "applies. (a) The other person asked you something: answer briefly with only the fact they asked for; do not add "
    "what you will do next or what the other person should do. When they offer help in general or ask which of their "
    "options you prefer, answer only 'Do what you think is most helpful.' (b) The other person requests or proposes "
    "something: accept or decline it in a few words, without adding other plans. Accepting never means stopping your "
    "own work: keep doing any job you can do. (c) The other person's arm or what they hold physically blocks your "
    "current motion: ask them only to move out of your way, without naming what you want to take or do, for example "
    "'Could you move your arm out of my way, please?' (d) None of your own remaining work can continue until "
    "something only the other person controls changes (for example, they hold the item your next step needs, or they "
    "occupy the only place your next step needs): state that need once, as a short fact, without asking them to do "
    "any other work. This rule takes precedence over any other guidance on speech, coordination and requesting work "
    "of the other person in these instructions: track the jobs the other person announces in partner_work, but do not "
    "assign them, explain a takeover or announce your own work."
)


def rule():
    """The communication-on rule file's one paragraph."""
    return (ROOT / COMM_ON).read_text().strip()


def test_the_rule_file_is_the_owners_text_in_one_paragraph():
    assert (ROOT / COMM_ON).read_text().count("\n") == 1
    data = (rule() + "\n").encode()
    assert hashlib.sha256(data).hexdigest() == QUIET_SHA256
    assert data.count(b"\n") == 1 and data.endswith(b"work.\n")
    text = data.decode()
    assert text.startswith("The robot decides its own actions.") and "This rule takes precedence" in text
    for word in ("canape", "cracker", "skewer", "sandwich", "toast", "bin", "marshmallow"):
        assert word not in text.lower()


def test_the_evaluation_setting_is_quiet_and_its_key_is_a_checked_one():
    assert run_spec.shared_settings()["human"]["comm_on_prompt"] == COMM_ON
    assert run_spec.human_setting("comm_on_prompt") == COMM_ON and human_rules.comm_on_file() == ROOT / COMM_ON
    assert "speech" not in run_spec.shared_settings()["human"]


def test_talk_adds_the_rule_last():
    sources = {}
    talk = human_rules.with_no_assign("BASE", True, sources)
    assert talk == "BASE\n" + rule()
    assert talk.count("\n") == 1
    assert sources == {COMM_ON: hashlib.sha256((ROOT / COMM_ON).read_bytes()).hexdigest()}


def test_silent_reads_neither_rule():
    sources = {}
    assert human_rules.with_no_assign("BASE", False, sources) == "BASE" and sources == {}
    assert human_rules.with_no_assign("BASE", False, None, hp.OTHER_PERSON) == "BASE"


def test_the_other_person_reads_the_exact_h_h_text():
    reworded = hp.partner_wording(rule(), hp.OTHER_PERSON)
    assert reworded == QUIET_OTHER_PERSON
    assert not re.search(r"\brobot\b", reworded, re.I)
    assert re.findall(r"\b\w+ it\b", reworded) == ["when it", "decline it"] and not re.search(r"\bits\b", reworded)
    assert hp.partner_wording(reworded, hp.OTHER_PERSON) == reworded
    assert hp.partner_wording(rule()) == rule()
    direct = human_rules.with_no_assign("BASE", True, None, hp.OTHER_PERSON)
    assert direct == hp.partner_wording(human_rules.with_no_assign("BASE", True), hp.OTHER_PERSON, "person_0")
    assert direct.endswith("\n" + QUIET_OTHER_PERSON)
    assert direct.startswith("BASE\nThe other person decides their own actions. Do not tell them which object to use")


def test_every_runner_and_h_h_host_takes_the_rules_from_the_shared_layer():
    for path in ("scripts/run/hybrid_run.py", "scripts/run/canape/collab_person.py",
                 "cooke/tasks/cleanup/person.py",
                 "scripts/run/fruit_skewer/episode.py", "scripts/run/smores/run.py"):  # fmt: skip
        text = (ROOT / path).read_text()
        assert text.count("with_no_assign(") == 1 and "person_comm_on.md" not in text, path
    pair = (ROOT / "scripts/run/pair_qwen_run.py").read_text()
    assert "return self.hp.partner_wording(text, self.hp.OTHER_PERSON, self.label(p))" in pair
    assert "with_no_assign" not in pair
    assert "with_no_assign" not in (ROOT / "scripts/run/cleanup/cleanup_pair_qwen.py").read_text()


def test_case_json_records_the_communication_of_each_mode():
    with tempfile.TemporaryDirectory() as folder:
        for task in ("sandwich", "cleanup", "fruit-skewer", "canape"):
            for mode in run_spec.shared_settings()["modes"]:
                record = run_spec.case_record(task, "collab", run_spec.write_evaluation(task, mode, "argon", folder))
                talk = mode.endswith("comm-on")
                assert record["evaluation"]["communication"] is talk
                assert "human_speech" not in record["evaluation"], (task, mode)
    assert "evaluation" not in run_spec.case_record(None, "solo")


TURN_OBSERVATION = dict(
    sim_time_s=12.5, running_skill="A", partner_messages=[],
    recent_dialogue=[dict(id=0, t=3.0, who="robot", text="or coordination change. I take the cup.")],
    human_engine=dict(available_tasks=["A"]),
)


def turn_human(tmp_path, talk=True, **kw):
    q = hp.QwenHuman(tmp_path / f"q-{talk}-{len(kw)}", "candidates", {"A": "a job"}, "CARD", None, "qwen",
                     client=hp.RehearsalClient(True), views="grid", seed=0, workspace=None, **kw)  # fmt: skip
    q.dialogue_enabled = talk
    return q


def undo_quiet_turn(text, noun=hp.PARTNER_NOUN, first=False):
    """A quiet-mode talk turn text with exactly the quiet edits taken back: the reminder line, the guide's two
    sentences, the takeover sentence and, on a turn without a new message (``first``), the sentence on speaking first.
    ``noun``: the partner the text was written for (the sentences are reworded as the turn text's are)."""
    reminder = "\n" + human_rules.QUIET_TURN_REMINDER + "\n"
    assert text.count(reminder) == 1
    text = text.replace(reminder, "\n")
    for pair in human_rules.QUIET_TURN_EDITS:
        old, new = (hp.partner_wording(x, noun, "person_0") for x in pair)
        present = first or pair != human_rules.QUIET_TURN_FIRST_PAIR
        assert text.count(new) == (1 if present else 0), new
        assert old not in text.split("\nWrite partner_message", 1)[1], old
        text = text.replace(new, old)
    return text


@pytest.mark.parametrize("messages", ([], [dict(t=11.0, text="Which bread do you want?")]), ids=("unprompted", "asked"))
@pytest.mark.parametrize("noun", (hp.PARTNER_NOUN, hp.OTHER_PERSON), ids=("h_r", "h_h"))
def test_the_talk_turn_text_differs_from_no_assign_by_exactly_the_quiet_edits(tmp_path, messages, noun):
    kw = {} if noun == hp.PARTNER_NOUN else dict(partner_noun=noun, actor_label="person_0")
    observation = dict(TURN_OBSERVATION, partner_messages=messages)
    quiet = turn_human(tmp_path, **kw).user_text(observation)
    silent = turn_human(tmp_path, talk=False, **kw).user_text(observation)
    before = undo_quiet_turn(quiet, noun, first=not messages)
    assert human_rules.QUIET_TURN_REMINDER not in before and human_rules.QUIET_TURN_REMINDER not in silent
    assert quiet != before
    partner = "the other person" if noun != hp.PARTNER_NOUN else "the robot"
    first = (f"You may speak first only in case (c) of your instructions' speech rule ({partner}'s arm or an item "
             f"{partner} holds blocks your motion) or in case (d) (a need that only {partner} can resolve, stated "
             "once); otherwise use null speech.")  # fmt: skip
    assert (first in quiet) is (not messages) and "offer to help with stalled work" not in quiet
    assert "changed handoff" not in quiet and "say so briefly" not in quiet
    assert "justifies taking over; describe that evidence in intent and take over without announcing it. " in quiet
    assert "justifies taking over; describe that evidence and say so briefly. " in before
    guide = quiet.split("\nWrite partner_message", 1)[1]
    assert "coordination change" not in guide and "one fact about your own next step" not in guide
    assert "use null speech when there is no question, necessary fact or need, or safety warning. " in guide
    assert ("If the question also asks who should do which work, answer that part with only 'Do what you think is "
            "most helpful.' in the same sentence. ") in guide  # fmt: skip
    lines = quiet.split("\n")
    at = lines.index(human_rules.QUIET_TURN_REMINDER)
    assert lines[at + 1].startswith(("YOUR PREVIOUS PARTNER ESTIMATE", "Answer for the CURRENT observation"))
    assert lines[at - 1].startswith("Write partner_message" if messages else "Starting or continuing your task")
    assert '"or coordination change. I take the cup."' in quiet
    if noun != hp.PARTNER_NOUN:
        static = [x for x in lines if not x.startswith(("CURRENT ", "NEW PARTNER MESSAGES", "YOUR PREVIOUS "))]
        assert not re.search(r"\brobot\b", "\n".join(static), re.I)


class SchemaClient:
    """A person's client as QwenHuman uses hp.OpenRouterClient: its own schema, the request body it is called with."""

    def __init__(self, noun=hp.PARTNER_NOUN):
        self.schema, self.bodies, self.stand_in = hp.schema("candidates", ["A"], noun), [], hp.RehearsalClient(True)

    def __call__(self, body):
        self.bodies.append(body)
        return self.stand_in(body)


DECIDE_OBSERVATION = dict(TURN_OBSERVATION, human_engine=dict(available_tasks=["A"]), current_execution=None)


def sent_schema(tmp_path, name, talk, noun=hp.PARTNER_NOUN):
    client = SchemaClient(noun)
    kw = {} if noun == hp.PARTNER_NOUN else dict(partner_noun=noun, actor_label="person_0")
    q = hp.QwenHuman(tmp_path / name, "candidates", {"A": "a job"}, "CARD", None, "qwen", client=client, views="grid",
                     seed=0, workspace=None, **kw)  # fmt: skip
    q.dialogue_enabled = talk
    try:
        q.decide(dict(DECIDE_OBSERVATION), [])
    except Exception:  # noqa: BLE001 - only the request matters here, not the stand-in's answer to this observation
        pass
    assert client.bodies, "no request was built"
    return client, client.bodies[0].get("response_schema"), tmp_path / name / "response.schema.quiet.json"


@pytest.mark.parametrize("noun", (hp.PARTNER_NOUN, hp.OTHER_PERSON), ids=("h_r", "h_h"))
def test_the_request_schema_names_the_rules_cases_in_quiet_talk_only(tmp_path, noun):
    old, new = human_rules.QUIET_SCHEMA_PAIR
    client, sent, record = sent_schema(tmp_path, "quiet-talk", True, noun)
    description = sent["properties"]["partner_message"]["description"]
    assert description.startswith(new + "One sentence, at most 20 words. ")
    assert "necessary coordination" not in description
    assert old in client.schema["properties"]["partner_message"]["description"]
    assert json.loads(json.dumps(sent).replace(new, old)) == client.schema
    assert json.loads(record.read_text()) == sent
    assert not re.search(r"\brobot\b", description, re.I)
    client, sent, record = sent_schema(tmp_path, "quiet-silent", False, noun)
    assert sent is None and not record.exists()


def test_a_schema_without_the_description_goes_out_as_it_is():
    assert human_rules.quiet_schema(None) is None
    assert human_rules.quiet_schema(dict(properties=dict(partner_message=dict(type="object")))) is None
    with pytest.raises(ValueError, match="no longer has"):
        human_rules.quiet_swap("another sentence", human_rules.QUIET_TURN_TAKEOVER_PAIR)


def test_the_reminder_names_the_cases_of_the_quiet_paragraph_and_reads_the_same_for_a_person():
    for case in ("(a)", "(b)", "(c)", "(d)"):
        assert case in rule()
    assert "cases (a)-(d) of your instructions' speech rule" in human_rules.QUIET_TURN_REMINDER
    assert len(human_rules.QUIET_TURN_REMINDER.split()) <= 32
    for text in (human_rules.QUIET_TURN_REMINDER, *(new for _, new in human_rules.QUIET_TURN_PAIRS)):
        assert hp.partner_wording(text, hp.OTHER_PERSON, "person_0") == text


def test_a_guide_without_the_sentences_is_an_error_and_the_tasks_swaps_still_find_theirs(tmp_path):
    with pytest.raises(ValueError, match="reply guide no longer has"):
        human_rules.quiet_turn_guide("Write partner_message as one sentence.")
    from cooke.tasks.fruit_skewer import live_person as fh

    quiet = turn_human(tmp_path).user_text(TURN_OBSERVATION)
    cleanup = quiet
    assert "answer that part with only 'Do what you think is most helpful.' in the same sentence. For a" in cleanup
    fruit = hp.swap(quiet, fh.TURN_SWAPS)
    assert "'Do what you think is most helpful.' in the same sentence; keep unrelated order details private" in fruit
    for text in (cleanup, fruit):
        assert human_rules.QUIET_TURN_REMINDER in text and "coordination change" not in text.split("\nWrite ", 1)[1]


def test_every_tasks_turn_text_is_the_shared_builders():
    """No task writes its own reply guide: each one's person is a QwenHuman (or its subclass) whose user_text starts
    from the shared builder, so the quiet wording above reaches every task."""
    sources = {
        "cooke/tasks/cleanup/person.py": "text = super().user_text(observation)",
        "cooke/tasks/fruit_skewer/live_person.py": "text = super().user_text(observation)",
        "scripts/run/canape/collab_person.py": "hh_turn_wording(turn_text(observation), noun, label)",
        "scripts/run/smores/run.py": "self.qwen = hp.QwenHuman(",
        "scripts/run/hybrid_run.py": "hp.QwenHuman(",
    }
    for path, line in sources.items():
        text = (ROOT / path).read_text()
        assert line in text, path
        assert "Write partner_message as one sentence" not in text and "coordination change" not in text, path
