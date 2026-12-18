"""Shared rules for the person's prompt in H+R, the same on every task (configs/benchmark/settings.yaml ``human``).

With communication on, every task's H+R runner appends one prompt file to the person's system prompt
(settings ``human.comm_on_prompt``, configs/prompts/person_comm_on.md), as its last paragraph: the speech rule. The
robot chooses its own work, so the person never assigns it work, and speaks only to answer, to accept or decline, to
ask the robot out of the way, or to state once a need that only the robot can resolve (its cases (a)-(d)); the rule
says that it takes precedence over any other guidance on speech in the prompt. Prompt text only: nothing rewrites or
filters what the person says. With communication off nothing is added. Two-human references have no robot and no
model person, so they never read it.

The reply guide of every talk turn (human_policy.QwenHuman.user_text, the one turn text of every task) follows the
quiet rule too (after 20 paid two-person talk runs: of 92 spoken lines, 24 fell outside the rule's
cases, about half of them plain announcements): the guide no longer names a "coordination
change" as a reason to speak, answers "who should do which work" with the rule's own sentence, and ends with one
reminder line (QUIET_TURN_PAIRS, QUIET_TURN_REMINDER).
Second follow-up, the same gate: on a turn without a new message the person may speak first only in the
rule's cases (c) and (d); a takeover is not announced; and the response schema the person is sent describes
partner_message by the rule's cases (QUIET_TURN_FIRST_PAIR, QUIET_TURN_TAKEOVER_PAIR, QUIET_SCHEMA_PAIR). S'mores' own execution guidance
in its turn text follows in its own file (scripts/run/smores/human_prompt.quiet_execution_guidance).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = ROOT / "configs/benchmark/settings.yaml"
QUIET_TURN_PAIRS = (
    ("question, necessary fact or need, safety warning or coordination change. ",
     "question, necessary fact or need, or safety warning. "),
    ("answer with one fact about your own next step and 'do what you think is most helpful' in the same sentence",
     "answer that part with only 'Do what you think is most helpful.' in the same sentence"),
)  # fmt: skip
QUIET_TURN_REMINDER = (
    "Speech rule: partner_message stays null unless one of the cases (a)-(d) of your instructions' speech rule "
    "applies; never announce your own next step, your progress or a change of plan."
)


def comm_on_file() -> Path:
    """The person's communication-on rule file (settings ``human.comm_on_prompt``)."""
    return ROOT / yaml.safe_load(SETTINGS.read_text())["human"]["comm_on_prompt"]


QUIET_TURN_FIRST_PAIR = (
    "You may speak first for a concrete safety warning, stated need, request for space, offer to help with stalled "
    "work, or changed handoff that needs the partner to respond; otherwise use null speech.",
    "You may speak first only in case (c) of your instructions' speech rule (the robot's arm or an item the robot "
    "holds blocks your motion) or in case (d) (a need that only the robot can resolve, stated once); otherwise use "
    "null speech.",
)
QUIET_TURN_TAKEOVER_PAIR = (
    "justifies taking over; describe that evidence and say so briefly. ",
    "justifies taking over; describe that evidence in intent and take over without announcing it. ",
)
QUIET_TURN_EDITS = QUIET_TURN_PAIRS + (QUIET_TURN_FIRST_PAIR, QUIET_TURN_TAKEOVER_PAIR)
QUIET_SCHEMA_PAIR = (
    "An answer to a new question or necessary coordination, otherwise null. ",
    "Only what the cases (a)-(d) of your instructions' speech rule allow; otherwise null. ",
)


def quiet_swap(text: str, pair: tuple[str, str]) -> str:
    """``text`` with one quiet pair applied; a missing old text is an error (no silent no-op)."""
    old, new = pair
    if old not in text:
        raise ValueError(f"the turn text no longer has {old[:60]!r} (evaluation/human_rules.py quiet pairs)")
    return text.replace(old, new)


def quiet_schema(schema: dict | None) -> dict | None:
    """The response schema of a request with partner_message described by the quiet rule's cases; None when the
    schema has no such description (no schema, or a task's own speech wire such as S'mores' typed draft), so the
    request then goes out as it was. The schema passed in is not changed."""
    speech = ((schema or {}).get("properties") or {}).get("partner_message")
    old, new = QUIET_SCHEMA_PAIR
    if not isinstance(speech, dict) or old not in str(speech.get("description") or ""):
        return None
    speech = dict(speech, description=speech["description"].replace(old, new))
    return dict(schema, properties=dict(schema["properties"], partner_message=speech))


def quiet_turn_guide(guide: str) -> str:
    """The talk turn's reply guide in quiet mode's wording (QUIET_TURN_PAIRS). A missing sentence is an error: a
    silent no-op would leave the turn text inviting what the quiet rule forbids."""
    for old, new in QUIET_TURN_PAIRS:
        if old not in guide:
            raise ValueError(f"the turn text's reply guide no longer has {old[:60]!r} (human_rules.QUIET_TURN_PAIRS)")
        guide = guide.replace(old, new)
    return guide


def with_no_assign(prompt: str, dialogue_enabled: bool, sources: dict | None = None, partner_noun: str = "robot") -> str:
    """``prompt`` with the shared speech rule (comm_on_file) appended as its own paragraph when communication is
    on; the rule file's sha256 is added to ``sources`` (the prompt's recorded inputs) when given. ``partner_noun``: the rules are written for the robot; another partner (Qwen H-H, "the other
    person") gets them reworded (human_policy.partner_wording; the default leaves the file's text as it is)."""
    if not dialogue_enabled:
        return prompt
    path = comm_on_file()
    if sources is not None:
        sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    rule = path.read_text().strip()
    if partner_noun != "robot":
        from cooke.human.human_policy import partner_wording

        rule = partner_wording(rule, partner_noun)
    return prompt + "\n" + rule
