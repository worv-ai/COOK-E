"""The shared speech rule (configs/prompts/person_comm_on.md), the same on every task's H+R person: the robot chooses
its own work, so the person never assigns it work (tests/test_human_quiet.py has the rest of the rule)."""

import json
from pathlib import Path

from cooke.evaluation import human_rules

ROOT = Path(__file__).resolve().parents[1]
COMM_ON = "configs/prompts/person_comm_on.md"
RULE = (ROOT / COMM_ON).read_text().strip()


def test_rule_is_appended_only_with_communication_on():
    sources = {}
    on = human_rules.with_no_assign("BASE", True, sources)
    assert on == "BASE\n" + RULE
    assert list(sources) == [COMM_ON]
    assert human_rules.with_no_assign("BASE", False) == "BASE"


def test_rule_text_is_task_neutral_and_keeps_the_move_request():
    for word in ("canape", "cracker", "skewer", "sandwich", "toast", "bin", "marshmallow"):
        assert word not in RULE.lower()
    assert "'Do what you think is most helpful.'" in RULE
    assert "ask it only to move out of your way" in RULE


def test_every_task_runner_uses_the_shared_rule():
    for path in (
        "scripts/run/hybrid_run.py",
        "scripts/run/canape/collab_person.py",
        "cooke/tasks/cleanup/person.py",
        "scripts/run/fruit_skewer/episode.py",
        "scripts/run/smores/run.py",
    ):
        assert "with_no_assign(" in (ROOT / path).read_text(), path
    assert not (ROOT / "cooke/sim/scenarios/fruit_person_no_assign.py").exists()
    for path in ROOT.glob("configs/tasks/**/*.yaml"):
        assert "FRUIT_PERSON_NO_ASSIGN: " not in path.read_text(), path


def test_cleanup_prompt_carries_the_rule_with_language_only(monkeypatch):
    from cooke.tasks.cleanup import person as ch

    monkeypatch.setattr(ch, "card", lambda spec, language: "CARD")
    assert RULE in ch.human_prompt({}, {}, True, "freeze")
    assert RULE not in ch.human_prompt({}, {}, False, "freeze")


ASSIGNING = (
    "ask for help or propose a change in the division of work",
    "assign extra work to the partner",
    "needs a work request",
    "your request asks the ROBOT to work",
    "To ask the robot to act",
    "Request robot work through partner_message",
    "Robot requests belong in partner_message",
    "including requests you make in this response",
    "assigned or proposed to the ROBOT",
    "ask the partner to handle that part",
    "use its request to coordinate help",
    "When assigning work",
    "A useful new request",
    "division of work needs coordination",
    "When a work request is needed",
    "help/space request",
    "Request help with that recorded target",
    "ask the partner to put it down or offer it",
    "This rule takes precedence",
    "reducing the human partner's hands-on workload",
)


def _assigning(text):
    return [phrase for phrase in ASSIGNING if phrase in text]


def test_the_shared_prompt_and_turn_guide_never_ask_for_robot_work():
    from cooke.human import human_policy as hp

    prompt = hp.system_prompt("candidates", {}, "CARD", public_task=True)
    assert _assigning(prompt) == []
    assert _assigning(json.dumps(hp.schema("candidates", ["PlaceCheese"]))) == []
    assert _assigning((ROOT / "cooke/human/human_policy.py").read_text()) == []


def test_task_prompts_never_ask_for_robot_work(monkeypatch):
    from cooke.tasks.cleanup import person as ch
    from cooke.tasks.fruit_skewer import live_person as shh

    for shared_order in (True, False):
        assert _assigning(shh.fruit_system_prompt(False, True, shared_order, "freeze")) == []
    monkeypatch.setattr(ch, "card", lambda spec, language: "CARD")
    talk = ch.human_prompt({}, {}, True, "freeze")
    assert talk.endswith("\n" + RULE) and "This rule takes precedence" in RULE
    assert _assigning(talk[: -len(RULE)]) == []
    assert _assigning(RULE) == ["This rule takes precedence"]
    for path in ("cooke/tasks/cleanup/collab.py",
                 "scripts/run/smores/human_prompt.py",
                 "cooke/tasks/fruit_skewer/live_person.py"):  # fmt: skip
        assert _assigning((ROOT / path).read_text()) == [], path
