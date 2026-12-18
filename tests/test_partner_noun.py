"""partner_noun (person_seat): the H-R person's prompt, turn text and schema with the default "robot" are the golden
texts; "the other person" (Qwen H-H) rewords the static sentences only.

tests/person_seat_golden.py builds every task's H-R prompt path that needs no scene (Sandwich, Canapé, Cleanup, Fruit;
talk and silent; latency-free and latency-aware) plus a fixed turn text per QwenHuman class; its files' sha256 are
tests/golden/person_seat/sha256.txt (written by running that script and hashing its output; a deliberate prompt change
regenerates them). It runs in a subprocess: the Fruit prompt modules read their switches from the environment at
import. Every talk prompt ends with the speech rule (configs/prompts/person_comm_on.md)."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

from cooke.evaluation import human_rules
from cooke.human import human_policy as hp

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests/golden/person_seat/sha256.txt"
RULE = (ROOT / "configs/prompts/person_comm_on.md").read_text().strip()
ROBOT = re.compile(r"\brobot\b", re.I)
BROKEN = re.compile(r"\b(?:[Tt]he the|[Aa]n? the other|[Aa] other|other person person)\b")
RECORD_LINES = ("CURRENT OBSERVATION ", "CURRENT MEASURED FACTS ", "YOUR PREVIOUS RESPONSE ", "NEW PARTNER MESSAGES: ",
                "YOUR PREVIOUS PARTNER ESTIMATE ")  # fmt: skip


def generate(folder: Path, **env) -> dict:
    base = {k: v for k, v in os.environ.items() if not k.startswith(("FRUIT_", "SEAT_"))}
    base.update(HRC_ROOT=str(ROOT), PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "scripts/run")]), **env)
    done = subprocess.run([sys.executable, str(ROOT / "tests/person_seat_golden.py"), str(folder)], env=base, cwd=ROOT,
                          capture_output=True, text=True)  # fmt: skip
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-4000:]
    return {p.name: p.read_bytes() for p in sorted((folder / "golden").iterdir())}


@pytest.fixture(scope="module")
def h_r(tmp_path_factory):
    return generate(tmp_path_factory.mktemp("h_r"))


@pytest.fixture(scope="module")
def h_h(tmp_path_factory):
    return generate(tmp_path_factory.mktemp("h_h"), SEAT_PARTNER_NOUN=hp.OTHER_PERSON, SEAT_ACTOR_LABEL="person_0")


def test_h_r_prompt_turn_text_and_schema_match_the_golden(h_r):
    golden = dict(reversed(line.split(maxsplit=1)) for line in GOLDEN.read_text().splitlines())
    golden = {name.strip().lstrip("*"): digest for name, digest in golden.items()}
    assert sorted(h_r) == sorted(golden)
    talk = [name for name, data in h_r.items() if data.endswith(("\n" + RULE).encode())]
    assert sorted(talk) == sorted(n for n in golden if n.endswith(".talk.static_prompt.txt"))
    reminder = ("\n" + human_rules.QUIET_TURN_REMINDER + "\n").encode()
    turns = [name for name, data in h_r.items() if reminder in data]
    assert sorted(turns) == sorted(n for n in golden if ".talk." in n and n.endswith("user_text.txt"))
    assert all(h_r[name].count(reminder) == 1 for name in turns)
    changed = [name for name, data in h_r.items() if hashlib.sha256(data).hexdigest() != golden[name]]
    assert changed == []
    for task in ("sandwich", "canape", "cleanup", "fruit"):
        assert any(n.startswith(task) and n.endswith("static_prompt.txt") for n in golden), task
    assert sum(n.endswith("user_text.txt") for n in golden) == 12


def test_other_person_static_prompts_have_no_robot_left(h_h, h_r):
    for name, data in h_h.items():
        if not name.endswith("static_prompt.txt"):
            continue
        text = data.decode()
        assert text != h_r[name].decode(), name
        assert ROBOT.findall(text) == [], (name, [text[max(0, m.start() - 60): m.end() + 40] for m in ROBOT.finditer(text)][:3])
        assert BROKEN.findall(text) == [], (name, BROKEN.findall(text)[:3])
        assert "Your partner is the other person." in text and "(dialogue actor 'person_0')" in text, name
        assert "robot_observed describes the partner" in text, name


def test_other_person_turn_text_rewords_the_static_sentences_only(h_h, h_r):
    for name, data in h_h.items():
        if not name.endswith("user_text.txt"):
            continue
        text, before = data.decode(), h_r[name].decode()
        for line, old in zip(text.splitlines(), before.splitlines(), strict=True):
            if line.startswith(RECORD_LINES):
                continue
            assert ROBOT.findall(line) == [], (name, line[:200])
        for kept in ('"I will take the top slice, the robot said so."', '"robot_board"', "the robot's board",
                     "the robot's grippers are empty", '"robot_observed"'):  # fmt: skip
            assert kept in text or kept not in before, (name, kept)
        assert '"robot_observed"' in text, name
        assert "partner (other person)" in text and "partner (robot)" not in text, name


def test_default_wording_returns_the_text_itself():
    for text in (hp.ACTOR_CONTRACT, hp.PARTNER_WORK, "", "robot"):
        assert hp.partner_wording(text) is text
        assert hp.partner_wording(text, hp.PARTNER_NOUN, hp.ACTOR_LABEL) is text
    assert hp.partner_wording(None, hp.OTHER_PERSON) is None
    assert hp.schema("candidates", ["A"]) == hp.schema("candidates", ["A"], hp.PARTNER_NOUN)
    assert hp.template("candidates") == hp.template("candidates", hp.PARTNER_NOUN)


def test_other_person_wording_grammar_and_identifiers():
    w = lambda text: hp.partner_wording(text, hp.OTHER_PERSON)  # noqa: E731
    assert w("Your partner is the robot.") == "Your partner is the other person."
    assert w("The robot chooses its own jobs") == "The other person chooses their own jobs"
    assert w("the robot's 'I will' commits the ROBOT.") == "the other person's 'I will' commits the OTHER PERSON."
    assert w("working with a robot.") == "working with another person."
    assert w("For each robot job, list") == "For each job of the other person, list"
    assert w("Concrete ROBOT jobs from speech") == "Concrete jobs of the OTHER PERSON from speech"
    assert w("A robot offer not yet confirmed") == "An offer of the other person not yet confirmed"
    assert w("partner (robot)") == "partner (other person)"
    for identifier in ("robot_observed", "robot_timing", "board_robot", "TakeFromRobot_cup"):
        assert w(f"read {identifier} now") == f"read {identifier} now"
    assert hp.partner_wording("(dialogue actor 'person')", hp.PARTNER_NOUN, "person_1") == "(dialogue actor 'person_1')"
    assert w(w(hp.ACTOR_CONTRACT)) == w(hp.ACTOR_CONTRACT)


def test_own_lines_are_told_by_the_seats_own_label():
    obs = dict(recent_dialogue=[dict(who="person_0", text="mine"), dict(who="person_1", text="yours")],
               partner_messages=[dict(t=1.0, text="yours")])  # fmt: skip
    seen = hp._speaker_observation(obs, hp.OTHER_PERSON, "person_0")
    assert [x["speaker"] for x in seen["recent_dialogue"]] == ["self (human/person)", "partner (other person)"]
    assert seen["partner_messages"][0]["addressee"] == "self (human/person)"
    default = hp._speaker_observation(dict(recent_dialogue=[dict(who="person", text="a"), dict(who="robot", text="b")]))
    assert [x["speaker"] for x in default["recent_dialogue"]] == ["self (human/person)", "partner (robot)"]


def test_reserved_task_error_names_the_partner():
    answer = dict(assessment="a", intent="i", goal_complete=False, partner_message=None,
                  partner_work=[dict(task="t", status="s", evidence="e", reserved_tasks=["A"])],
                  command=dict(type="start_task", task_id="A", duration_s=None))  # fmt: skip
    with pytest.raises(ValueError, match="You assigned A to the robot in partner_work.reserved_tasks, but start_task"):
        hp.validate(json.loads(json.dumps(answer)), "candidates", ["A"], ["A"])
    with pytest.raises(ValueError, match="You assigned A to the other person in partner_work.reserved_tasks"):
        hp.validate(json.loads(json.dumps(answer)), "candidates", ["A"], ["A"], partner_noun=hp.OTHER_PERSON)


def test_no_assign_rule_default_is_the_file_and_the_other_person_is_reworded():
    assert human_rules.with_no_assign("BASE", True) == "BASE\n" + RULE
    other = human_rules.with_no_assign("BASE", True, None, hp.OTHER_PERSON)
    assert other.startswith("BASE\nThe other person decides their own actions.") and ROBOT.findall(other) == []
    assert human_rules.with_no_assign("BASE", False, None, hp.OTHER_PERSON) == "BASE"
