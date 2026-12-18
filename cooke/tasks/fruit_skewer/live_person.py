"""The Fruit H+R person (after the shared retract change; FRUIT_PERSON_HUMAN=live, the benchmark's setting).

The Qwen person is driven by the ``human_policy.QwenHuman`` (hybrid_run's human) instead of
``fruit_skewer.qwen_person.QwenFruitPolicy``. These parts are his and unchanged:
- the response format {assessment, intent, command{type, task_id, duration_s, destination}, goal_complete,
  partner_message}, his ``validate`` and his one repair turn (the rejected answer goes back as the assistant turn);
- an invalid answer after the repair holds the current state (no command);
- the history (only the previous turn's full observation; past turns keep only command and speech, never the model's
  own assessment/intent), the decoding request (max_new_tokens 400, the run seed), the transport retries;
- the prompt blocks DECISION_OUTPUTS, WORKSPACE, PRIVATE, IMAGES, OUTPUT, SHORT_SPEECH, HELP_COORDINATION, STATE_REASONING;
- the 2x2 image grid (head view, left wrist eye_in_left_hand, right wrist eye_in_right_hand, top view at (0.62, 0, 0),
  1.55 m, 320 x 240 per cell), the previous and the current grid attached, black frames refused;
- speech is delivered only when the command is accepted (a start that cannot start drops it, as his runner);
- the timing: a wait lasts duration_s (3 s default); a rejected start, a continue while idle or an invalid answer is
  asked again on the next 5 s boundary (FRUIT_PERSON_SCHEDULE=live supplies the rest of his schedule).

Fruit replaces only the sandwich content:
- the goal sentence, the person's card (the skewer order instead of the sandwich recipe), the skill list (fruit_skewer.qwen_person's
  templates; the concrete ids are validated), CAN_DO and the task-specific half of STATE_REASONING;
- the sandwich examples inside the speech rules (a dish name, tomato, a red bottle), and the measured-facts block.

The fruit executor has no pause and no temporary put-down: those commands are left out of the prompt; in an ordinary
decision a ``stop`` is handled as a wait until the next check, and ``put_down`` is never offered, so his validator
rejects it. In the obstruction ask (FRUIT_PERSON_SPACE_GUARD, the shared blocked_rule) a ``stop`` gives the blocked job
up instead: fruit_skewer.episode ends the skill, as fruit_skewer.person_space.PROMPT tells him.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any, Callable, Mapping

import numpy as np

from cooke.tasks.fruit_skewer import qwen_person as fq

from cooke.human import human_policy as hp

EXEC_VIEW = os.environ.get("FRUIT_PERSON_EXEC_VIEW") == "1"

from cooke.runtime.run_spec import human_setting  # noqa: E402
from cooke.human.human_views import HumanViews  # noqa: E402

ENABLED = os.environ.get("FRUIT_PERSON_HUMAN") == "live"
IDLE_ASK_S = float(human_setting("idle_interval_s"))
MODEL = "qwen/qwen3.5-27b"

GOAL = "Work together to make the fruit skewers on the serving plate efficiently."

NO_DIRECTING = os.environ.get("FRUIT_PERSON_NO_DIRECTING") == "1"
DISCLOSURE_ASSIGN = ("When stating a need, share the recipe details needed for it. "
                     "Keep the rest of the recipe private until the robot asks.")
DISCLOSURE_COMMON = (
    ("A question asking what meal or sandwich to make asks for its name. Infer the dish name from the recipe; ",
     "A question asking what to make asks for the dish, such as fruit skewers, one for each person, not every "
     "skewer's fruits. Infer it from the order; "),
    ("Check proposed plans against the recipe, and briefly", "Check proposed plans against the order, and briefly"),
)
DISCLOSURE_TALK = hp.swap(hp.DISCLOSURE_TALK, (
    *DISCLOSURE_COMMON,
    (DISCLOSURE_ASSIGN,
     "Apart from that, do not tell the robot the order unless it asks." if NO_DIRECTING else
     "When stating a need, share the order details needed for it, such as which fruit goes next on "
     "whose skewer. Keep the rest of the order private until the robot asks."),
))  # fmt: skip
DISCLOSURE_PUBLIC = hp.swap(hp.DISCLOSURE_TALK, (*DISCLOSURE_COMMON, (" " + DISCLOSURE_ASSIGN, "")))  # fmt: skip

SHORT_SPEECH = hp.swap(hp.short_speech(
    "For example, say 'the kiwi in the bowl on my left' instead of 'kiwi_3', "
    "and 'the skewer I am holding' instead of 'skewer_4' when those descriptions are supported. ",
    "Examples of form: a broad question about what to make -> only the dish (fruit skewers); "
    "a quantity question -> only the requested items and counts; "
    "a location question -> one identifying landmark; "
    "an unsafe proposal -> 'Use the permitted fruit instead, please.' ",
), (("omit unrelated recipe details", "omit unrelated order details"),))  # fmt: skip

DECISION_OUTPUTS_PUBLIC = hp.swap(hp.DECISION_OUTPUTS, (("measured state and the recipe", "measured state and the order"),))
DECISION_OUTPUTS = hp.swap(hp.DECISION_OUTPUTS, (
    ("measured state and the recipe", "measured state and the order"),
    *((("\nWhen coordination needs words, briefly state the fact or need: its object, destination and intended outcome.", ""),)
      if NO_DIRECTING else ()),
))  # fmt: skip

HELP_COORDINATION = hp.swap(hp.HELP_COORDINATION, (
    ("review dependency_wait.elapsed_s, the unmet\nrequirement and the partner's progress",
     "review the unmet\nrequirement and the partner's progress"),
))  # fmt: skip

CAN_DO = """Act through the listed skills. Do not invent task ids or low-level hand commands.
Agree to actions supported by the listed skill effects. If a request needs an unavailable motion,
briefly explain the limit and propose a listed skill, or state that part as a need.
Check task completion using the current observation, human_engine.skewers_on_plate, human_engine.you_hold and
human_engine.last_executor_result. human_engine.blocked_tasks gives the measured reason a skill cannot start now.
Retry the affected task after the target or access changes.
Pieces go on a skewer at its tip and slide toward the handle, so the first piece you add ends nearest the handle.
Check the skewer you hold against the order before you add a piece or serve it. A served skewer is final.
For work outside your skills, state what you need to the robot as a fact."""
CAN_DO += """
An approach_plan_failed result identifies the attempted motion and its target; it establishes neither a blocking
object nor global unreachability. State that recorded target's problem in plain words as a fact, or choose other work.
Partner speech describes intended work; actual state changes confirm progress and completion.
Reconsider your next task when actual progress changes. Keep the current useful motion while answering or coordinating."""
PROGRESS_KEYS = ("currently_valid", "completed_steps", "remaining_steps", "ingredient_quantities", "object_occupancy",
                 "served_matching_nobody", "unit_semantics")  # fmt: skip
if fq.PROGRESS:
    CAN_DO = CAN_DO.replace(
        "Check task completion using the current observation, human_engine.skewers_on_plate, human_engine.you_hold and\n"
        "human_engine.last_executor_result.",
        "Check task completion using the current observation, human_engine.currently_valid, human_engine.you_hold and\n"
        "human_engine.last_executor_result. currently_valid says, for each ordered skewer, whether a served skewer\n"
        "satisfies it; remaining_steps lists the ordered skewers still needed, and ingredient_quantities how many\n"
        "pieces of each fruit they need and where those pieces are.",
    )

STATE_REASONING = """Base assessment on the current measured state. Your earlier statements and the robot's
requests describe beliefs or plans; current_execution and human_engine describe what has actually happened.
Read the chosen command's exact effect and target:
continue advances current_execution and wait schedules another check while the current task remains active.
A requested future task can start only after its start_task command is accepted. If you must wait, communicate the
unmet prerequisite or answer the robot's question; promise immediate work only when your command actually starts or
continues it.
Read each skewer piece by piece: pieces_handle_to_tip is measured, the robot's skewers included.
human_engine.finalization reports how many skewers are served and whether the order is complete.
Choose further manipulation for a measured unmet condition and a matching available skill effect.
When correcting an invalid response, replace its assessment, command, intent and speech together. The rejected
command did not happen. For example, continuing a skewer you are filling means continuing that skill;
a partner's request to serve asks for a future step. If that step is unavailable, say what must happen first,
for example "I need to finish this piece first." A promise such as "I'll serve it now" requires an accepted
start_task for that operation. When correcting to continue or wait, replace that promise too."""
STATE_REASONING = STATE_REASONING.replace(
    "describe what has actually happened.\n",
    "describe what has actually happened.\n"
    "current_execution and human_engine.last_executor_result belong to YOU, the human partner: the latter is your earlier\n"
    "skill's measured result. Estimate the robot's work from its delivered messages and images.\n"
    "Read human_engine.your_hands for what each of your hands holds now; null means that hand is empty. An\n"
    "earlier failed motion can have released its piece. Choose the next action from your hands and the skill\n"
    "conditions.\n",
).replace(
    "The rejected\ncommand did not happen.",
    "The rejected\ncommand did not happen. Do not resubmit the same rejected command while its blocking conditions\n"
    "remain unchanged; choose feasible independent work or wait for the required state change. Before repeating\n"
    "completed work, check the skewer against the order: another required piece is new work, while a piece\n"
    "already on the skewer needs no repetition. continue advances an active task without starting it again.",
)
PARTNER_WORK = hp.swap(hp.PARTNER_WORK, (
    (" An appliance cycle alone describes\nfood preparation; link a job to the robot through evidence of its involvement.",
     ""),
    ("Check an already running task too: continue and wait retain it; stop pauses its motion when the robot should\n"
     "perform that same work. ", "Check an already running task too: continue and wait retain it. "),
))  # fmt: skip
ROBOT_OBSERVED = os.environ.get("FRUIT_PERSON_ROBOT_OBSERVED") == "1"
if ROBOT_OBSERVED:
    assert "Estimate the robot's work from its delivered messages and images." in STATE_REASONING
    STATE_REASONING = STATE_REASONING.replace("Estimate the robot's work from its delivered messages and images.",
                                              "Estimate the robot's work from its delivered messages and images,\nwith "
                                              "robot_observed describing its current visible motion.")
if fq.PROGRESS:
    STATE_REASONING = STATE_REASONING.replace(
        "human_engine.finalization reports how many skewers are served and whether the order is complete.",
        "human_engine.finalization reports how many skewers are served, whether the order is complete and, in unmet,\n"
        "which skewers are still needed.",
    )

COMMAND_TEXT = (
    "command.type: start_task (task_id = one task id), continue (keep the running skill), or wait (check again after "
    "duration_s seconds while preserving the skill). task_id is null unless start_task. Read "
    "human_engine.finalization.success for goal_complete."
)


def card(family: bool, shared_order: bool) -> str:
    """The person's card: the fruit equivalent of human_policy.card (the order and who knows it)."""
    if family:
        who = ("You are a person making fruit skewers, one for each of four people, at the kitchen table, together "
               "with a two-armed robot standing across the table.")
        order = ("today's order (human_engine.order): whose skewer is whose and each one's fruits from "
                 "the handle end to the tip (usually the house pattern; today one or two of them differ by one fruit, "
                 "see notes), the places that must be exactly right, and the fruits nobody may have. Each skewer must "
                 "end up with exactly its fruits; keep the order too where you can. The skewers can go on the plate in "
                 "any order.")  # fmt: skip
    else:
        who = ("You are a person making fruit skewers at the kitchen table, together with a two-armed robot standing "
               "across the table.")
        order = ("the order (human_engine.order): which skewers to make, each as a list of fruits from the handle end "
                 "to the tip, and the fruits no skewer may have. The order can change during the task; the observation "
                 "always shows the current one.")  # fmt: skip
    know = ("You and the robot both know " if shared_order else "Only you know ")
    return (f"{who} The pieces are already cut and lie in bowls, one fruit per bowl. Each finished skewer goes on the "
            f"serving plate. {know}{order} {DISCLOSURE_PUBLIC if shared_order else DISCLOSURE_TALK}")


def skill_lines(handoffs: bool, family: bool) -> str:
    """fruit_skewer.qwen_person's skill templates (the four-skewer scene has one shared skewer holder)."""
    text = "\n".join(f"{k}: {v}" for k, v in fq.SKILLS.items() if handoffs or k not in fq.HANDOFF_SKILLS)
    if family:
        text = text.replace("from your holder cup", "from the skewer holder")
    return text


def replace_span(text: str, start: str, end: str, new: str) -> str:
    """``text`` with everything from ``start`` up to ``end`` replaced; a missing mark is an error."""
    first = text.index(start)
    return text[:first] + new + text[text.index(end, first):]


def fruit_system_prompt(handoffs: bool, family: bool, shared_order: bool, robot_timing: str = "freeze",
                        types: bool = False, partner_noun: str = hp.PARTNER_NOUN,
                        actor_label: str = hp.ACTOR_LABEL) -> str:
    """human_policy.system_prompt, the same one every task uses, with Fruit's own content in place of the sandwich's.
    ``types`` (a types2x2 target): the counted wording, then its any-order wording."""
    from cooke.tasks.fruit_skewer import person_space, order_counted as fruit_order_counted

    prompt = hp.system_prompt("candidates", {}, card(family, shared_order), public_task=shared_order,
                              robot_timing=robot_timing, goal=GOAL, abilities=CAN_DO)  # fmt: skip
    template = hp.template("candidates")
    placeholders = json.dumps(template)
    template["command"]["type"] = "start_task | continue | wait"
    counted = fruit_order_counted.ENABLED or types
    order = " and the order"
    prompt = hp.swap(prompt, (
        ("Your skills (task ids):\n", "Your skills (task ids; <k> is a skewer number, <fruit> a fruit name; the ids you "
         "can start now are in human_engine.available_tasks):\n" + skill_lines(handoffs, family)),
        (hp.TARGET_SELECTION + "\n\n", ""),
        ("While a task is running, continue, wait and stop operate on that task; put_down changes the held item's "
         "destination when offered.",
         "While a task is running, continue and wait operate on that task."),
        (placeholders, json.dumps(template)),
        (hp.DECISION_OUTPUTS, DECISION_OUTPUTS_PUBLIC if shared_order else DECISION_OUTPUTS),
        (hp.SHORT_SPEECH, SHORT_SPEECH),
        (hp.HELP_COORDINATION, HELP_COORDINATION),
        (hp.STATE_REASONING, STATE_REASONING),
        (hp.PARTNER_WORK, PARTNER_WORK),
        *((() if shared_order else ((hp.PRIVATE_RECIPE, order),))),
    ))  # fmt: skip
    prompt = replace_span(prompt, "command.type: start_task", "\n\n", COMMAND_TEXT)
    prompt = replace_span(prompt, "current_execution identifies your active task", "\n\nUse English",
                          "current_execution identifies your active task and what you hold. available_tasks lists new "
                          "tasks you can start; an empty list while busy is compatible with continuing the active task.")
    space = " " + (person_space.PROMPT_OBSERVED if ROBOT_OBSERVED else person_space.PROMPT)
    prompt = replace_span(prompt, "Use English for spoken messages.", "\n\n" + SHORT_SPEECH[:60],
                          "Use English for spoken messages." + (space if person_space.ENABLED else ""))
    prompt = fruit_order_counted.system_prompt(prompt, types) if counted and family else prompt
    return person_wording(prompt, partner_noun, actor_label)


PERSON_PAIRS = (
    ("together with a two-armed robot standing across the table", "together with another person standing across the table"),
    ("do not ask it to do task work; you may ask it to move out of your way",
     "do not ask them to do task work; you may ask them to move out of your way"),
    ("Track the jobs it announces in", "Track the jobs they announce in"),
    ("so never assign work to it", "so never assign work to them"),
    ("Distinguish the partner describing its own work", "Distinguish the partner describing their own work"),
    ("has not announced or started is not its job", "has not announced or started is not their job"),
    ("A robot with empty\ngrippers or temporarily moving aside", "A robot with empty\nhands or temporarily moving aside"),
    ("through temporary yielding or empty grippers", "through temporary yielding or empty hands"),
    ("Estimate the robot's work from its delivered messages and images",
     "Estimate the robot's work from their delivered messages and images"),
    ("with robot_observed describing its current visible motion", "with robot_observed describing their current visible motion"),
    ("do not tell the robot the order unless it asks", "do not tell the robot the order unless they ask"),
    ("The robot decides its own actions. Do not tell it which item to pick",
     "The robot decides their own actions. Do not tell them which item to pick"),
    ("do not choose between options it offers for its own actions", "do not choose between options they offer for their own actions"),
    ("Say what you are doing or need next and let it decide", "Say what you are doing or need next and let them decide"),
    ("asks which option you prefer for its own actions", "asks which option you prefer for their own actions"),
    ("When the robot's arm or what it holds blocks your next move, ask it to move out of your way",
     "When the robot's arm or what they hold blocks your next move, ask them to move out of your way"),
    ("answer the robot if it said something", "answer the robot if they said something"),
    ("the robot's gripper", "the robot's hand"),
    ("waiting for the robot: it holds", "waiting for the robot: they hold"),
)


def person_wording(text, partner_noun: str = hp.PARTNER_NOUN, actor_label: str = hp.ACTOR_LABEL):
    """``text`` (written for the robot partner) for this person's partner: unchanged for the robot (H-R, byte for
    byte); for the other person (Qwen H-H) PERSON_PAIRS, then hp.partner_wording."""
    if text is None or partner_noun == hp.PARTNER_NOUN:
        return hp.partner_wording(text, partner_noun, actor_label)
    for old, new in PERSON_PAIRS:
        text = text.replace(old, new)
    return hp.partner_wording(text, partner_noun, actor_label)


def person_words(value, partner_noun: str = hp.PARTNER_NOUN):
    """Every string VALUE of an observation (nested dicts and lists) through :func:`person_wording`; the keys are
    identifiers and stay (``robot_observed``, ``robot_holds``, ``pieces_on_robot_board``). H-R: ``value`` itself."""
    if partner_noun == hp.PARTNER_NOUN:
        return value
    if isinstance(value, str):
        return person_wording(value, partner_noun)
    if isinstance(value, list):
        return [person_words(v, partner_noun) for v in value]
    if isinstance(value, dict):
        return {k: person_words(v, partner_noun) for k, v in value.items()}
    return value


TURN_SWAPS = (
    ("at most 20 words. For a specific question, give ONLY the requested facts. ",
     "at most 20 words. For a question asking only what to make, state the dish (fruit skewers, one per person); save "
     "the fruits for follow-up. For a specific question, give ONLY the requested facts. "),
    ("Match the level of detail asked to the specific question and the observed task state. ",
     "Match the level of detail asked: what to make -> the dish; one person's skewer -> its fruits handle end first; "
     "a fruit -> where it goes. Use the actual order. "),
    ("in the same sentence. For a specific question", "in the same sentence; keep unrelated order details private. "
     "For a specific question"),
    ("identify its object, destination and intended outcome. ",
     "identify its object, destination and intended outcome, checking the skewer's measured pieces against the "
     "order. "),
    ("unmet recipe requirement", "unmet order requirement"),
    ("continue and wait keep that same task active, whereas stop pauses it.", "continue and wait keep that same task active."),
)  # fmt: skip
SILENT_SWAPS = (("both partners know the recipe", "both partners know the order"),)


def plain_name(name: str | None) -> str | None:
    """A fruit-scene object in plain words: kiwi_3 -> 'a kiwi piece', skewer_4 -> 'a skewer'."""
    if name is None:
        return None
    if name.startswith("skewer"):
        return "a skewer"
    words = {"plate": "the serving plate", "board_person": "your cutting board", "board_robot": "the robot's board",
             "saucer": "the hand-over saucer", "holder_shared": "the skewer holder"}  # fmt: skip
    if name in words:
        return words[name]
    kind = name.rsplit("_", 1)[0] if name.rsplit("_", 1)[-1].isdigit() else name
    return f"a {kind.replace('_', ' ')} piece"


def person_assistance(help_: Mapping[str, Any]) -> dict:
    """What the model person sees of an out-of-reach failure (fruit_skewer.skills.reach_assistance, FRUIT_PERSON_ASSIST_
    REQUEST): its reason, target, explanation and retry condition, and its need as a fact, not as a request to the
    partner (the shared no-assign rule: "If something you need is out of your reach, say so as a fact, not as a
    request"; configs/prompts/person_comm_on.md (d)). Before, the row's ``request`` ("Ask your partner to bring the X
    closer to your side of the table.") was shown as it was."""
    out = {k: help_[k] for k in ("reason", "target_description", "explanation") if k in help_}
    if help_.get("reason") == "plate_blocked":
        out["need"] = "The serving plate is not clear of your partner's arm or items, so you cannot serve now."
    elif help_.get("holding"):
        out["need"] = "Where the item you hold goes is out of your reach."
    else:
        label = help_.get("target_description") or "item"
        out["need"] = f"The {label} is out of your reach from your side of the table."
    if "retry_when" in help_:
        out["retry_when"] = help_["retry_when"]
    return out


PLACE_IDS = (("board_person", "your board"), ("holder_person", "your skewer holder"), ("held_person", "your hand"),
             ("board_robot", "the robot's board"), ("holder_robot", "the robot's skewer holder"),
             ("holder_shared", "the skewer holder"), ("held_robot", "the robot's gripper"))
_PLACE_ID = re.compile(r"\b(" + "|".join(k for k, _ in PLACE_IDS) + r")\b")
_OWN_SKEWER = re.compile(r"\bskewer_person_(\d+)\b")
_KNOCKED = re.compile(r"KNOCKED: ([^;]+)")


def knocked_word(name: str) -> str:
    """One displaced object of a knock report in plain words (``orange_2`` -> "an orange piece")."""
    name = name.strip()
    places = dict(PLACE_IDS)
    if name in places:
        return places[name]
    if name.startswith("skewer"):
        return "skewer " + name.rsplit("_", 1)[-1] if name.rsplit("_", 1)[-1].isdigit() else "a skewer"
    return plain_name(name) or name


def place_words(text: str) -> str:
    """Engine place ids and knock reports inside a text in plain words, as the person reads them (H-R); the records
    keep the ids."""
    if not isinstance(text, str):
        return text
    text = _KNOCKED.sub(lambda m: "also knocked: " + ", ".join(knocked_word(x) for x in m.group(1).split(",")), text)
    text = _OWN_SKEWER.sub(lambda m: f"skewer {m.group(1)}", text)
    return _PLACE_ID.sub(lambda m: dict(PLACE_IDS)[m.group(1)], text)


def person_view(value, key=None):
    """Every string value of an observation through :func:`place_words`; keys, task ids and spoken text stay."""
    if isinstance(value, str):
        return value if key == "text" else place_words(value)
    if isinstance(value, list):
        return [person_view(v, key) for v in value]
    if isinstance(value, dict):
        return {k: person_view(v, k) for k, v in value.items()}
    return value


def off_scene(task: str, fruits) -> bool:
    """Whether ``task`` names a fruit that is not on the scene (the engine grounds every fruit of its library)."""
    for prefix in ("SkewerPiece_", "PutPieceOnSaucer_", "HandPieceToRobot_", "TakePieceFromRobot_"):
        if task.startswith(prefix):
            rest = task[len(prefix):]
            fruit = rest.rsplit("_", 1)[0] if prefix == "SkewerPiece_" else rest
            return fruit not in fruits
    return False


class FruitQwenHuman(hp.QwenHuman):
    """QwenHuman with the fruit measured facts and speech examples in its user text (everything else is his)."""

    def decide(self, observation: dict, images: list[str], engine_command: dict | None = None) -> dict:
        if getattr(self, "partner_noun", hp.PARTNER_NOUN) == hp.PARTNER_NOUN:
            observation = person_view(observation)
        return super().decide(observation, images, engine_command)

    def user_text(self, observation: dict) -> str:
        if getattr(self, "partner_noun", hp.PARTNER_NOUN) == hp.PARTNER_NOUN:
            observation = person_view(observation)
        text = super().user_text(observation)
        engine = observation.get("human_engine", {})
        facts = dict(current_execution=observation.get("current_execution"), you_hold=engine.get("you_hold"),
                     skewers_on_plate=engine.get("skewers_on_plate"), bowls=engine.get("bowls"),
                     finalization=engine.get("finalization"), available_tasks=engine.get("available_tasks"))  # fmt: skip
        facts = dict(facts, your_hands=engine.get("your_hands"),
                     your_last_executor_result=engine.get("last_executor_result"),
                     obstruction=observation.get("obstruction"))  # fmt: skip
        if ROBOT_OBSERVED and observation.get("robot_observed") is not None:
            facts["robot_observed"] = observation["robot_observed"]
        text = re.sub(r"^CURRENT MEASURED FACTS .*$", lambda _: "CURRENT MEASURED FACTS "
                      + json.dumps(facts, ensure_ascii=False), text, count=1, flags=re.M)  # fmt: skip
        text = hp.swap(text, TURN_SWAPS if getattr(self, "dialogue_enabled", True) else SILENT_SWAPS)
        noun = getattr(self, "partner_noun", hp.PARTNER_NOUN)
        if noun != hp.PARTNER_NOUN:
            for was, now in PERSON_PAIRS:
                text = text.replace(hp.partner_wording(was, noun), hp.partner_wording(now, noun))
        from cooke.tasks.fruit_skewer import order_counted as fruit_order_counted

        types = getattr(self, "types", False)
        return fruit_order_counted.turn_text(text, types) if fruit_order_counted.ENABLED or types else text


def _fruit_robot_observed(model, data, holds) -> dict:
    """the robot_observed on the fruit YAM: each tcp site's world position and linear velocity (m, m/s) and what
    the grippers hold, in his visible_robot_text words; no targets or private notes."""
    import mujoco

    hands = {}
    for side in ("left", "right"):
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"yam_{side}_tcp")
        if sid < 0:
            continue
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, sid, velocity, 0)
        hands[side] = dict(position_xyz=np.round(data.site_xpos[sid], 3).tolist(), velocity_xyz=np.round(velocity[3:], 3).tolist())
    held = [plain_name(str(h).split(" (")[0]) or str(h) for h in holds]
    activity = "; ".join(f"the robot holds {h}" for h in held) if held else "the robot's grippers are empty"
    return dict(visible_activity=activity, hands=hands)


class LiveFruitPolicy(fq.QwenFruitPolicy):
    """HybridPerson's policy surface (next / talk / hear / note_result / rows) on the QwenHuman.

    ``next`` returns a task id, "wait" (``resume_at`` = when to ask again) or None (the order is complete).
    ``started(task, why, now)`` must follow every start: speech is delivered only for an accepted command."""

    def __init__(self, engine, out: Path, url: str, *, world, seed: int = 0, family: bool = False,
                 say: Callable[[str, float], None] | None = None, shared_order: bool = False, t_origin: float = 0.0,
                 client=None, robot_timing: str = "freeze", max_new_tokens: int = 400, sampling=None, seat=None,
                 executor=None, partner_noun: str = hp.PARTNER_NOUN, actor_label: str = hp.ACTOR_LABEL,
                 run_seed: int | None = None):
        """``seat``: his simulation/person_seat.PersonSeat (fruit_skewer.episode: his HybridPerson's; None: a seat of his
        own, for a policy used without a runner). ``executor``: his FruitSkills when ``world.skills.skills`` is not
        his (two persons in one world). ``partner_noun`` / ``actor_label``: who his partner is and his talk label
        (the Qwen H-H condition; the defaults are the H-R person). ``run_seed``: the run's seed, which orders his job
        list (settings human.job_order); None: ``seed`` (H-R, where it is the run's seed)."""
        super().__init__(engine, out, url, seed=seed, say=say, shared_order=shared_order)
        self.family, self.t_origin = family, float(t_origin)
        self.executor, self.partner_noun = executor, partner_noun
        tasks = sorted(engine.feasible())
        catalogue = {t: "" for t in tasks}
        model = getattr(getattr(client, "chat", None), "model", None) or MODEL
        from cooke.evaluation import job_order

        self.q = FruitQwenHuman(self.out, "candidates", catalogue, "", url, model, max_new_tokens=max_new_tokens, seed=seed,
                                views="grid", client=client, sampling=sampling, partner_noun=partner_noun,
                                actor_label=actor_label,
                                job_order=job_order.for_run("fruit-skewer", seed if run_seed is None else run_seed))  # fmt: skip
        from cooke.tasks.fruit_skewer.profile import any_order

        self.q.types = any_order(getattr(engine, "profile", None))
        self.q.prompt = fruit_system_prompt(self.handoffs, family, shared_order, robot_timing,
                                                          types=self.q.types, partner_noun=partner_noun,
                                                          actor_label=actor_label)  # fmt: skip
        self.prompt = self.q.prompt
        (self.out / "static_prompt.txt").write_text(self.prompt)
        self.views = HumanViews(world, self.out / "frames") if world is not None else (lambda: [])
        self.world = world
        self.history: list[dict] = []
        self.delivered: list[dict] = []
        self.resume_at: float | None = None
        self.pending: tuple[str, str | None, float] | None = None
        self.asking: tuple = (None, None)
        self.speech: tuple[str, float] | None = None
        from cooke.tasks.fruit_skewer import seat as fruit_seat

        self.seat = seat if seat is not None else fruit_seat.seat_of(
            policy=self, t0=self.t_origin, partner=fruit_seat.RobotPartner(self._partner_observed))
        self.seat.policy, self.seat.hooks.policy = self, self
        if say is None:
            self.say = lambda text, t: self.seat.say(text, t)

    def _skills(self):
        """His executor (FruitSkills): the one given, else the world's one person."""
        if self.executor is not None:
            return self.executor
        return getattr(getattr(getattr(self, "world", None), "skills", None), "skills", None)

    def _partner_observed(self) -> dict | None:
        """RobotPartner.observed in H-R: his robot_observed for the turn being asked."""
        return self._robot_observed((self.asking[0] or {}).get("robot_holds") or [])

    @property
    def calls(self):
        return getattr(self.q, "calls", 0)

    @calls.setter
    def calls(self, value):
        pass

    @property
    def failed_calls(self):
        return getattr(self.q, "failed_calls", 0)

    @failed_calls.setter
    def failed_calls(self, value):
        pass

    def observation(self, state: Mapping[str, Any], running: str | None, common: Mapping[str, Any] | None = None) -> dict:
        """``common``: the keys his seat fills (person_seat.PersonSeat.observe: the partner's new lines, the dialogue
        and the partner's observed state); None: the same from the policy's own seat state (a direct call)."""
        from cooke.tasks.fruit_skewer.seat import OBSERVED_KEY

        if common is None:
            self.asking = (state, running)
            common = {"partner_messages": [], "recent_dialogue": self._dialogue()[-16:],
                      OBSERVED_KEY: self.seat.partner.observed(None)}  # fmt: skip
        base = super().observation(state, running)
        engine_keys = ("order", "you_hold", "pieces_in_your_hands", "skewers_on_plate",
                       "your_empty_skewers", "bowls", "pieces_on_your_board", "pieces_on_robot_board", "robot_holds",
                       *PROGRESS_KEYS)  # fmt: skip
        human_engine = {k: base[k] for k in engine_keys if k in base}
        human_engine["available_tasks"] = base["available_tasks"]
        if not running:
            feas = self.engine.feasible()
            human_engine["blocked_tasks"] = {t: why[:160] for t, why in sorted(feas.items())
                                             if why and t not in base["available_tasks"]}  # fmt: skip
            human_engine["blocked_tasks"].update(self.order_blocked)
            from cooke.tasks.fruit_skewer.profile import scene_fruits

            fruits = set(scene_fruits())
            human_engine["blocked_tasks"] = {t: why for t, why in human_engine["blocked_tasks"].items()
                                             if not off_scene(t, fruits)}  # fmt: skip
        verdict = state.get("verdict") or {}
        human_engine["finalization"] = dict(served=len(base["skewers_on_plate"]),
                                            success=bool(verdict.get("finished")))  # fmt: skip
        if "remaining_steps" in base:
            human_engine["finalization"]["unmet"] = base["remaining_steps"]
        human_engine["last_executor_result"] = base["last_result"]
        hands = self._hands()
        if hands is not None:
            human_engine["your_hands"] = {side: h["holding"] for side, h in hands.items()}
        if base.get("note") and not running:
            human_engine["note"] = base["note"]
        dialogue = [self._line(x) for x in common["recent_dialogue"]]
        skills = self._skills()
        space = getattr(skills, "space", None)
        obstruction = space.observation(float(state["t"]), float(self.t_origin or 0.0)) if space is not None else None
        robot_observed = common[OBSERVED_KEY] if ROBOT_OBSERVED else None
        if self.partner_noun != hp.PARTNER_NOUN:
            human_engine, obstruction = person_words(human_engine, self.partner_noun), person_words(obstruction, self.partner_noun)
        return dict(
            **({"robot_observed": robot_observed} if robot_observed is not None else {}),
            observation_id=len(self.turns),
            sim_time_s=base["sim_time_s"],
            running_skill=running,
            current_execution=self._execution(running, base) if running else None,
            **({"obstruction": obstruction} if obstruction else {}),
            human_engine=human_engine,
            partner_messages=base["partner_messages"] + list(common["partner_messages"]),
            recent_dialogue=dialogue,
            last_delivered_own_message=self.delivered[-1] if self.delivered else None,
            command_history=self.history[-8:],
            **({"own_state": {"hands": hands}} if hands is not None else {}),
        )

    def _line(self, row: Mapping[str, Any]) -> dict:
        """One recent_dialogue row: who said it ("you" or the partner), when and what, with the channel's ``who``
        (the talk label). QwenHuman.user_text labels each row's speaker and addressee from ``who``; earlier the
        row had none, so every line, his own too, read speaker "partner (robot)" (H-R golden, decision-008)."""
        own = row["who"] == self.seat.label
        partner = "robot" if self.seat.partner.kind == "robot" else hp.partner_bare(self.partner_noun)
        return dict(speaker="you" if own else partner, t=row["t"], text=row["text"], who=row["who"])

    def _hands(self) -> dict | None:
        """{left/right: {holding: what that hand holds (plain words) or None}} from the body."""
        human = getattr(self._skills(), "human", None)
        body = getattr(human, "body", None)
        if body is None:
            return None
        return {("left" if s_ == "l" else "right"): dict(holding=plain_name(body.held[s_])) for s_ in "lr"}

    def _robot_observed(self, holds) -> dict | None:
        """FRUIT_PERSON_ROBOT_OBSERVED: his robot_observed from the shared physics (None when the world is not reachable)."""
        world = getattr(self, "world", None)
        skills = self._skills()
        model, data = getattr(skills, "model", None), getattr(skills, "data", None)
        if model is None or data is None:
            return None
        from cooke.evaluation.blocked_rule import robot_stopped

        return robot_stopped(
            _fruit_robot_observed(model, data, holds), bool(getattr(world, "model_robot_frozen", False))
        )

    def note_result(self, row: Mapping[str, Any]) -> None:
        super().note_result(row)
        if self.last_result is not None:
            if row.get("status"):
                self.last_result["status"] = row["status"]
            help_ = row.get("assistance")
            if help_:
                self.last_result["assistance"] = person_assistance(help_)

    def _dialogue(self) -> list[dict]:
        from cooke.runtime import talk_channel

        return talk_channel.channel().log(self.t_origin)

    def turn(self, state: Mapping[str, Any], running: str | None) -> dict:
        """One whole turn through his seat: observe, decide, apply (person_seat.PersonSeat)."""
        self.asking = (state, running)
        now = float(state["t"])
        obs, images = self.seat.observe(now)
        res = self.seat.decide(obs, images)
        self.seat.apply(now, res)
        return res

    def talk(self, state: Mapping[str, Any], running: str) -> None:
        """A talk-only turn while ``running`` plays (a new partner line, or the obstruction ask)."""
        self.turn(state, running)

    def decide(self, obs: dict, images: list) -> dict:
        """person_seat.PersonSeat.decide's policy call: the model's answer to ``obs`` (seat.observe's, for the turn in
        ``asking``) with Fruit's rows written (history, timeline) and nothing carried out yet: his line is said and his
        task started when the answer is applied (:meth:`deliver`, HybridPerson.act and :meth:`started`). The answer gains
        ``choice``: a task id, "wait" or "continue"."""
        state, running = self.asking
        now = float(state["t"])
        res = self.q.decide(obs, images)
        self.turns.append(dict(observation=obs, response=res))
        self.heard = []
        cmd = res.get("command")
        kind = cmd.get("type") if cmd else None
        speech = res.get("partner_message") if isinstance(res.get("partner_message"), str) else None
        speech = speech.strip() if speech and speech.strip().lower() not in ("null", "none") else None
        self.resume_at = None
        self.speech = None
        if kind == "start_task":
            self.pending = (cmd["task_id"], speech, now)
            choice = cmd["task_id"]
        else:
            if kind == "wait":
                self.resume_at = now + hp.wait_seconds(cmd)
                result = f"wait {hp.wait_seconds(cmd):g} s"
            elif kind in ("continue", "stop"):
                self.resume_at = None if running else now + IDLE_ASK_S
                result = "continue" if kind == "continue" else "no pause available; next decision scheduled"
            else:
                self.resume_at = None if running else now + IDLE_ASK_S
                result = "rejected: " + str(res.get("error") or "invalid answer")
            accepted = cmd is not None
            self.history.append(dict(observation_id=obs["observation_id"], command=cmd, accepted=accepted,
                                     result=result,
                                     **(dict(requested_command=res.get("requested_command") or res.get("command"),
                                             error=res.get("error"), current_execution=obs.get("current_execution"))
                                        if EXEC_VIEW else {})))  # fmt: skip
            if accepted and speech:
                self.speech = (speech, now)
            choice = "continue" if running else "wait"
        self.rows.append(dict(t=round(now, 3), k=len(self.turns) - 1, partner_message=speech if kind != "start_task"
                              and cmd is not None else None, command=cmd, running_skill=running,
                              assessment=res.get("assessment"), intent=res.get("intent"), choice=choice,
                              available=obs["human_engine"]["available_tasks"], result=self.last_result,
                              latency_s=res.get("latency_s"), source=res.get("command_source"),
                              goal_complete=res.get("goal_complete")))  # fmt: skip
        return dict(res, choice=choice)

    def _execution(self, running: str, base: dict) -> dict:
        """current_execution: the task and what he holds; with FRUIT_PERSON_EXEC_VIEW=1 (the
        execution_observation) also the motion phase, whether he is working or waiting (and why), the elapsed time
        and any recovery in progress, read from the executor only."""
        out = dict(task=running, holding=base.get("you_hold"))
        skills = self._skills()
        if not EXEC_VIEW or skills is None or skills.current is None:
            return out
        act = skills.activity()
        cur = skills.current
        out.update(motion_phase=act.get("phase"), activity=act.get("category"), wait_reason=act.get("wait_reason"),
                   elapsed_s=round(float(skills.data.time) - float(cur["t_start"]), 1),
                   recovery=[r.get("action") or "failed" for r in cur.get("track", {}).get("recovery", [])]
                   + (["put the held piece down"] if getattr(skills.human, "putting_down", False) else []))  # fmt: skip
        return out

    def deliver(self, now: float | None = None) -> None:
        """His line of a command other than a start, said when the answer is applied (a start's line: started())."""
        if self.speech is not None:
            (text, t), self.speech = self.speech, None
            self._say(text, t)

    def _say(self, text: str, now: float) -> None:
        self.say(text, now)
        self.delivered.append(dict(t=round(now - self.t_origin, 2), text=text))

    def started(self, task: str, why: str | None, now: float) -> None:
        """The executor's answer to a start_task: speech only for an accepted start (hybrid_run.execute)."""
        if self.pending is None or self.pending[0] != task:
            return
        _, speech, _ = self.pending
        self.pending = None
        accepted = why is None
        self.history.append(dict(observation_id=len(self.turns) - 1, command=dict(type="start_task", task_id=task),
                                 accepted=accepted, result=f"started {task}" if accepted else f"rejected: {why}"))
        if accepted and speech:
            self._say(speech, now)
            if self.rows:
                self.rows[-1]["partner_message"] = speech
        if not accepted:
            self.resume_at = now + IDLE_ASK_S

    def next(self, state: Mapping[str, Any]) -> str | None:
        if (state.get("verdict") or {}).get("finished"):
            return None
        res = self.turn(state, running=None)
        return res["choice"]
