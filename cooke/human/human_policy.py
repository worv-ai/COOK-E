"""Qwen selects an executable State Engine candidate and independently supplies speech.

Malformed commands get one repair attempt. Speech is preserved independently; an
invalid command leaves the existing execution state unchanged.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import re
import time
import urllib.error
import urllib.request

GOAL = "Work together to make the sandwich on the serving plate efficiently."
MODES = ("candidates",)
MODE_LABEL = {"candidates": "B"}
COMMANDS = ("start_task", "continue", "wait", "stop", "put_down", "inspect")
from cooke.runtime.run_spec import human_setting as _human_setting  # noqa: E402
from cooke.runtime import replay_source  # noqa: E402

IDLE_WAIT_LIMIT = int(_human_setting("idle_wait_limit"))
IDLE_WAIT_MAX_S = float(_human_setting("idle_wait_max_s"))
DEFAULT_WAIT_S = 3.0

MODE_RULE = {
    "candidates": "Select your physical command from the current execution state and shared plan. start_task must use a task from available_tasks. While a task is running, continue, wait and stop operate on that task; put_down changes the held item's destination when offered."
}

TARGET_SELECTION = (
    "When a specific visible instance matters, use inspect with the intended skill's task_id if "
    "target_inspection_available is true. This requests numbered versions of your current camera views "
    "at the next decision while preserving your current execution. Then select start_task with that "
    "task_id and target_mark from an eligible row. Omitting target_mark keeps normal automatic selection. "
    "Numbers identify the same object across views. Read the status badges and per-task eligibility. "
    "For a partner-held object, you can say that you need it, wait and inspect "
    "again after release, or choose other work. Use a listed receiving skill when its handover conditions "
    "are met. Speech communicates intent; the observed state confirms release or offering."
)

DECISION_OUTPUTS = """Each response has two independent outputs: command controls your physical work;
partner_message communicates with the robot. You can answer, ask a question or state a fact while
your hands continue their current motion. When that motion still serves the plan, use continue together
with your answer. Select a physical change for a task, access, safety or agreed-plan reason.
Distinguish the partner describing its own work from asking you to change yours; independent work can proceed
in parallel. Offering or discussing future help is a conversation; select the physical steps when you actually
switch work. intent describes the selected command; speech may answer a question or discuss a later step.
An immediate action promise must match your selected command and its destination. For a placement request,
identify who is asked to move which item to which destination, and check the preparation still needed for
the shared goal. A request is a proposed next step; evaluate it against measured state and the recipe.
If ongoing work supplies that preparation, continue it and briefly explain what must happen first.
Base a handoff on the partner's stated plan or observed action. When your alternative would change the
destination, say what you will do instead; the robot chooses its own work, so never assign work to it.
An explicit feasible handoff request can be acted on directly. Evaluate temporary storage by the work it
saves or enables, including the pickup and preparation that remain afterward.
When coordination needs words, briefly state the fact or need: its object, destination and intended outcome.
Choose useful physical work yourself as the partner chooses theirs."""

WORKSPACE = "Use the current scene observations and images to identify objects and available workspace."

CAN_DO = """Act through the listed skills. Do not invent task ids or low-level hand commands.
Agree to actions supported by the listed skill effects. If a request needs an unavailable motion,
briefly explain the limit and propose a listed skill, or state that part as a need.
Check task completion using the current observation, human_engine.currently_valid and last_executor_result.
If last_executor_result.assistance is present, state its need as a fact through partner_message,
or select other available work. Retry the affected task after the target or access changes.
Use current_execution and dependency_wait to decide how to proceed with your running task.
current_execution.recovery reports task-effect recovery: action, reason, attempts and active time.
human_control identifies the controller acting on your pose now and whether the task clock is advancing.
Its motion_connection reports reconnect progress while the original task phase is suspended; task recovery can
be idle during this connection. These are measured status fields, not actions to select. Continue preserves
the same task and bound item.
dependency_wait.status distinguishes waiting, obsolete, repair_required and unknown.
waiting means the current transfer can resume when its prerequisites hold. obsolete means another action
has already satisfied its need: the held piece is surplus, and waiting for more need would undo progress.
repair_required means the assembly needs correction before this transfer can proceed. Use the measured
reason to decide whether you correct it or state it as a fact; put_down frees your hands for other work. continue preserves the same
bound transfer. A phase with resumable=false cannot currently advance that transfer.
An approach_plan_failed result identifies the attempted pose and target. Review its recovery status and
the currently offered alternatives when choosing another attempt, other work, or stating a specific need.
assembly_status describes readiness for adding ingredients to the bottom bread: its presence on the serving
plate, bread type, toast level and open top. Interpret this condition within the selected skill's waits_for
and phase_evaluation. Preparing and placing the bottom bread establishes this readiness.
assembly_status.contents lists required and observed cheese, fillings and sauces; complete describes
readiness to cover the sandwich. The bottom can be ready for ingredients while its contents remain incomplete.
Use dependency_wait and phase_evaluation to identify an actual block in your running motion, and explain
the unmet requirement briefly when coordinating with the partner.
Recovery resolved does not itself mean the task succeeded; use the measured executor result.
current_execution.task_evaluation is the State Engine's current result for the complete task.
phase_evaluation only checks the current phase's prerequisites; it does not establish task completion.
If task_evaluation.satisfied is false, describe its missing requirement as unresolved, including in assessment.
The image may show contact while the engine still reports an unmet placement requirement.
available_skill_definitions describes each candidate's item, source, destination and waits_for conditions.
Its placement_evaluation reports which placement requirements are satisfied now, before starting the transfer.
human_duration, when present, estimates your own full skill time from measured solo executions; null means unmeasured.
Its range reflects recorded samples, not a guaranteed bound. Current posture, access and partner waits can change it.
Read phases with source and destination to distinguish preparing or carrying an item from using the shared placement area.
Compare independent useful work with waiting using these estimates, current toaster progress and the partner's observed work.
Partner speech describes intended work; actual state changes confirm progress and completion. Human timings do not predict robot speed.
Reconsider your next task when actual progress changes. Keep the current useful motion while answering or coordinating.
Starting a transfer with unmet waits_for conditions picks up the item and holds it until those conditions hold.
Before committing your hands, identify who will satisfy the outstanding requirements. continue keeps the
same held transfer and rechecks its prerequisites; elapsed time alone does not complete missing work.
If you need to perform that work yourself, consider parking the held item using put_down_available,
then starting the prerequisite task after release. Compare this with the partner completing that work.
Use recent_dialogue to retain agreed work across motion completion and command corrections.
When put_down_available is present, select the intended surface and copy its command_destination string
exactly into command.destination. This is the same literal as on, the executor's support binding.
role and coordinates describe that surface; role is not a command argument. Do not add words or combine fields.
Use natural descriptions of the surface in speech. put_down interrupts the current transfer
and parks the item there, leaving the original task unfinished; further work requires picking it up again.
An offered destination is an available option, not a recommendation. Compare that cost with continuing
your current task when deciding to switch work. Use the destination's actual role when coordinating a handoff.
PlaceCheese and PlaceFilling pick an ingredient and place it on the sandwich when its prerequisites hold;
continue resumes that same transfer. Use put_down only when deliberately changing that transfer.
For work outside your skills, state what you need to the robot as a fact."""

HELP_COORDINATION = """When a prerequisite blocks your work, review dependency_wait.elapsed_s, the unmet
requirement and the partner's progress. Compare waiting with a feasible change of work using the available
skill effects. You may state the blocking need as a fact; the robot chooses its own work. Choose physical steps based
on the current state and agreed plan, including the unfinished work and handling needed to change tasks.
Keep coordination brief and refer to work already discussed or visible."""

PARTNER_WORK = """Track relevant robot jobs in partner_work using delivered dialogue and visible handling.
Describe each job's item, destination or quantity, estimated status, and supporting evidence.
The robot chooses its own jobs and you do not assign them: attribute a promise to its speaker; the robot's
'I will' commits the ROBOT. Every entry in partner_work describes the robot's responsibility.
A robot offer not yet confirmed supports requested; the robot's announcement supports planned; visible action
supports active; measured completion supports done. Mark uncertain purpose explicitly. An appliance cycle alone describes
food preparation; link a job to the robot through evidence of its involvement.
Carry forward unfinished agreed jobs while updating their status from new evidence. A robot with empty
grippers or temporarily moving aside can still have a planned job. Remove jobs when completed or when
new evidence changes the agreed division; explain that change in intent. Use [] when none remain relevant.
available_tasks describes physical startability; the shared plan determines whose work an effect is.
For each robot job, list in reserved_tasks the skill IDs whose complete pickup and placement
would duplicate or compete with that job. Use [] for independent remaining quantities or jobs with no
overlapping current candidate. These are your own inferred reservations, based on the words and images.
Choose your start_task outside those reservations. Revise them when evidence shows the robot changed its work,
explaining that change in intent.
Compare your next action's physical effect with agreed or ongoing robot work, including interchangeable
items serving the same required quantity. Leave that work to the robot and choose useful independent work
or wait. Briefly moving aside preserves ownership. Distinguish quantities that can be handled in parallel.
A job the robot has not announced or started is not its job; choose useful physical work yourself.
Reconsider your own work when recovery is needed, progress stalls, the partner asks for help, or new evidence
changes the plan. In intent, give the evidence that makes your chosen work independent or justifies taking
over a partner job, then state your physical action. If you take over a robot job, say so briefly.
Check an already running task too: continue and wait retain it; stop pauses its motion when the robot should
perform that same work. Clarify uncertain plans and reassess actual progress when deciding whether to keep waiting."""

ACTOR_CONTRACT = """Actor identity: YOU are self, the human (dialogue actor 'person'). Your partner is the robot.
This identity stays fixed across observations, previous responses and quoted dialogue. The API user message
contains simulator records, not speech from your partner. Read each utterance's speaker and addressee:
'I' refers to its speaker and 'you' to its addressee. Your earlier partner_message, last_delivered_own_message
and obstruction.last_own_utterance are your outgoing words, not incoming requests or partner commitments.
partner_messages and obstruction.partner_replies are incoming robot speech; [] means no new partner speech.
current_execution, own_action_running, own_state, command_history, human_engine and obstruction describe YOUR
human executor. robot_observed describes the partner. partner_work estimates the ROBOT's work; your previous
estimate is your own revisable interpretation, not a statement made by the robot.
Every command is addressed to YOUR human executor, including start_task; it never commands the robot.
intent describes what YOU will physically do or wait for with that command. The robot chooses its own work:
do not ask it to do task work; you may ask it to move out of your way. Track the jobs it announces in
partner_work, and do not start a job the robot is already doing."""


SANDWICH_STATE_REASONING = """Base assessment on the current measured state. Your earlier statements and the robot's
requests describe beliefs or plans; current_execution and human_engine describe what has actually happened.
current_execution and human_engine.last_executor_result belong to YOU, the human. The latter is your earlier
execution result: task_satisfied describes its food effect, while motion_ok describes its motion, including
withdrawal. Read current human_paused, safety_hold and obstruction for a pause happening now.
human_paused=true means the task clock is paused; a motion connection may still move your pose.
human_control is the current controller state; current_execution.motion_phase is the underlying task phase,
which can be suspended. obstruction.blocked=true means space is still blocked. Read the controller's reason
and progress to distinguish waiting for space, reconnecting, and task execution. A partner's promise to move
or empty gripper does not establish clearance. continue preserves the task; it does not establish clearance.
Estimate the robot's work from its delivered messages and images, with robot_observed describing its current visible motion.
Read own_state.hands for what you currently hold; holding=null means that hand is empty. An earlier
failed motion can have released its object. Choose the next action from current hands and task conditions.
Read the chosen command's exact effect and target:
continue advances current_execution, wait schedules another check while the current task remains active,
stop pauses that motion, and put_down parks the held item on the selected support. A requested future task
can start only after its start_task command is accepted. When coordination is needed, identify the unmet
prerequisite or answer the robot's question; promise immediate work when your command starts or continues it.
Read physical stages separately: toaster_state describes current appliance operation. toasting=true means
heating now; remaining_heating_s is the remaining active-cycle time and current_slices lists the occupants.
bread_states.toast_level is each individual slice's measured preparation (none, light, medium, dark).
Compare each needed slice with its requested toast level when planning preparation or placement.
Recovery and return motion can continue after
an effect is achieved; judge the food from measured state rather than the name of the running task.
human_engine.finalization reports the measured serving conditions, any remaining dwell time, and unmet goal
facts. When only dwell remains, preserving the completed assembly lets the engine finish that check.
Choose further manipulation for a measured unmet condition and a matching available skill effect.
When correcting an invalid response, replace its assessment, command, intent and speech together. The rejected
command did not happen. Do not resubmit the same rejected command while its blocking conditions remain unchanged;
choose feasible independent work or wait for the required state change. Before repeating completed work, check
the remaining quantity or unmet goal: another required piece is new work, while an already satisfied effect
needs no repetition. continue advances an active task without starting it again. After stopping or parking,
read the selected skill's role, destination and completion again: an earlier plan for an item does not change
the skill's effect. stop pauses the existing task; a later continue resumes that same task and role.
For example, continuing a filling transfer means continuing that filling transfer;
a partner's request for top bread asks for a future step. If that step is unavailable, say what must happen first,
for example "I need to finish this transfer first." A promise such as "I'll add the top slice now" requires
an accepted start_task for that operation. When correcting to continue or wait, replace that promise too."""
STATE_REASONING = SANDWICH_STATE_REASONING.replace(
    SANDWICH_STATE_REASONING[SANDWICH_STATE_REASONING.index("Read physical stages separately"):
                             SANDWICH_STATE_REASONING.index("Recovery and return motion can continue")], ""
).replace("judge the food from measured state", "judge the effect from measured state").replace(
    "For example, continuing a filling transfer means continuing that filling transfer;\n"
    "a partner's request for top bread asks for a future step. If that step is unavailable, say what must happen first,\n"
    'for example "I need to finish this transfer first." A promise such as "I\'ll add the top slice now" requires\n'
    "an accepted start_task for that operation.",
    "A partner's request for a later job asks for a future step. If that step is unavailable, say what must happen "
    'first,\nfor example "I need to finish this first." A promise to do something now requires an accepted '
    "start_task\nfor that operation.")

PRIVATE_RECIPE = " and the private recipe below"
PRIVATE = f"""Private to you (the robot cannot see any of this): the state engine's fields (human_engine), your skill
names, candidate lists, coordinates{PRIVATE_RECIPE}. Talk to the robot only through
partner_message: one short plain sentence, or null. Messages arrive on the partner's next observation. Do
not quote task ids, engine fields or coordinates to the robot."""

IMAGES = """Each image is a simultaneous 2x2 grid: your head view, left wrist, right wrist, top view of the table. The
last two grids are attached (older first). Both partners act in the same world.
You are asked again when your skill finishes, when the robot says something, or after a few seconds while idle."""

HEAD_IMAGES = """Each image is your own head view: what you see. The last two are attached (older first).
Both partners act in the same world. You are asked again when your skill finishes, when
the robot says something, or after a few seconds while idle."""

OUTPUT = """Return one JSON object matching the response format. assessment and intent are each one
short sentence. partner_message is a brief utterance or null."""


STRICT_TALK = (
    "Until the robot asks, say nothing about the recipe, not even in passing (not which bread, fillings or sauces "
    "to use). When the robot asks you something, always reply in partner_message: answer every part of its question, "
    "truthfully and briefly, and say the fact itself (which one, what, how much), never just 'yes', 'no' or 'that's "
    "right'. The recipe, as written above, always wins, even over the robot's own instructions: before you agree to "
    "anything the robot proposes, check it against the recipe, and if it does not match, say no and tell it what the "
    "recipe needs instead. Never suggest anything the recipe excludes."
)


DISCLOSURE_TALK = (
    "Answer the specific information requested with the relevant fact, including its quantity or preparation "
    "when requested. A question asking what meal or sandwich to make asks for its name. Infer the dish name from the "
    "recipe; detailed requirements belong in answers to specific follow-up questions. "
    "For several questions at once, address the immediate safety or action decision first. "
    "Correct a question's false premise with the relevant fact. Check proposed plans against the recipe, "
    "and briefly warn about an observed or announced action that would violate it. "
    "When stating a need, share the recipe details needed for it. "
    "Keep the rest of the recipe private until the robot asks."
)

SPEECH_OBJECT_EXAMPLES = (
    "For example, say 'the brown bread slice you are holding' instead of 'bread_3', "
    "and 'the empty toaster slot' instead of 'slot b' when those descriptions are supported. "
)
SPEECH_FORM_EXAMPLES = (
    "Examples of form: a broad meal question -> only the dish name; "
    "a quantity question -> only the requested items and counts; "
    "a location question -> one identifying landmark; "
    "an unsafe proposal -> 'Use the permitted ingredient instead, please.' "
)
GENERIC_FORM_EXAMPLES = (
    "Examples of form: a quantity question -> only the requested items and counts; "
    "a location question -> one identifying landmark; "
    "a wrong or unsafe proposal -> one short correction. "
)


def short_speech(object_examples: str = "", form_examples: str = GENERIC_FORM_EXAMPLES) -> str:
    """The speech rules with a task's own examples: ``object_examples`` (how to name objects instead of their ids)
    and ``form_examples`` (the form of an answer per kind of question)."""
    return (
        "Before writing speech, read the NEW partner_messages in the CURRENT observation. "
        "A new question needs a factual answer even while your skill continues; "
        "do not replace that answer with an action announcement or silence. "
        "Spoken messages total at most one sentence and 20 English words per turn. "
        "Write speech in partner_message, or use null. "
        "In partner_message, identify objects by their visible type, appearance, location or holder, "
        "using only details supported by the current observation or conversation. "
        "Keep simulator object IDs, skill IDs and internal fixture labels out of spoken dialogue. "
        + object_examples
        + "If the description is ambiguous, ask which object the partner means. "
        "Prioritize an immediate safety correction, then an answer, then necessary coordination. "
        "Answer with the requested fact; omit unrelated recipe details and your current-action narration. "
        "A useful new fact or need, offer to help with stalled work, or warning may be spontaneous. Otherwise keep speech null, "
        "including while waiting for an answer or continuing an unchanged action. "
        "Routine reports of starting, continuing or finishing your own task stay in assessment/intent only. "
        "Speak about your own action only when asked or when a changed handoff needs coordination. "
        "A factual answer or discussion of future work can accompany your current command. "
        "An action you promise to perform now must match that command's effects. "
        + form_examples
        + "Check the final spoken sentence for relevance and length before returning the JSON."
    )


SHORT_SPEECH = short_speech()
SANDWICH_SHORT_SPEECH = short_speech(SPEECH_OBJECT_EXAMPLES, SPEECH_FORM_EXAMPLES)


PARTNER_NOUN = "robot"
ACTOR_LABEL = "person"
OTHER_PERSON = "the other person"
_ROBOT_OF = re.compile(r"\b(robot|ROBOT) (jobs|job|work|speech|speed|offer)\b")
PERSON_PRONOUNS = (
    ("do not ask it to do task work", "do not ask them to do task work"),
    ("you may ask it to move", "you may ask them to move"),
    ("ask it to move out of your way", "ask them to move out of your way"),
    ("jobs it announces", "jobs they announce"),
    ("never assign work to it", "never assign work to them"),
    ("from its delivered messages", "from their delivered messages"),
    ("describing its current visible motion", "describing their current visible motion"),
    ("evidence of its involvement", "evidence of their involvement"),
    ("is not its job", "is not their job"),
    ("what it holds blocks", "what they hold blocks"),
    ("let it decide", "let them decide"),
    ("Do not tell it which item", "Do not tell them which item"),
    ("options it offers for its own actions", "options they offer for their own actions"),
    ("for its own actions", "for their own actions"),
    ("the partner describing its own work", "the partner describing their own work"),
    ("changed its work", "changed their work"),
    ("When it offers help in general or asks which of its options you prefer",
     "When they offer help in general or ask which of their options you prefer"),
    ("without asking it to do any other work", "without asking them to do any other work"),
    ("it holds the item your next step needs", "they hold the item your next step needs"),
    ("ask it only to move out of your way", "ask them only to move out of your way"),
    ("Do not tell it which object to use", "Do not tell them which object to use"),
    ("what it holds physically blocks", "what they hold physically blocks"),
    ("or it occupies the only place", "or they occupy the only place"),
    ("only the fact it asked for", "only the fact they asked for"),
    ("workspace unless it asks", "workspace unless they ask"),
)


def partner_bare(partner_noun: str = PARTNER_NOUN) -> str:
    """The noun without its article ("the other person" -> "other person"), for labels such as "partner (robot)"."""
    return partner_noun[4:] if partner_noun.lower().startswith("the ") else partner_noun


def partner_wording(text: str, partner_noun: str = PARTNER_NOUN, actor_label: str = ACTOR_LABEL) -> str:
    """``text`` (written for a robot partner and the talk label "person") reworded for another partner or label.
    The defaults return ``text`` itself. Apply it LAST: the tasks' ``swap`` pairs match the robot wording."""
    if text is None or (partner_noun == PARTNER_NOUN and actor_label == ACTOR_LABEL):
        return text
    if actor_label != ACTOR_LABEL:
        text = text.replace("(dialogue actor 'person')", f"(dialogue actor '{actor_label}')")
    if partner_noun == PARTNER_NOUN:
        return text
    noun = partner_noun if partner_noun.lower().startswith("the ") else "the " + partner_noun
    bare = partner_bare(noun)
    a_noun = "another " + bare[6:] if bare.startswith("other ") else "a " + bare
    cap = noun[0].upper() + noun[1:]
    text = text.replace("partner (robot)", f"partner ({bare})")
    text = text.replace("A robot offer", f"An offer of {noun}").replace("A robot with", f"{cap} with")
    text = _ROBOT_OF.sub(lambda m: f"{m.group(2)} of {noun if m.group(1) == 'robot' else 'the ' + bare.upper()}", text)
    text = re.sub(r"\b([Aa]) robot\b", lambda m: a_noun if m.group(1) == "a" else a_noun[0].upper() + a_noun[1:], text)
    text = re.sub(r"\bThe robot\b", cap, text)
    text = re.sub(r"\bthe robot\b", noun, text)
    text = re.sub(r"\bthe ROBOT\b", "the " + bare.upper(), text)
    text = re.sub(r"\bROBOT\b", "the " + bare.upper(), text)
    text = re.sub(r"\bRobot\b", cap, text)
    text = re.sub(r"\brobot\b", bare, text)
    for owner in (bare, bare.upper()):
        text = re.sub(rf"\b({re.escape(owner)} (?:chooses|decides)) its own\b", r"\1 their own", text)
    if bare.lower().endswith("person"):
        for old, new in PERSON_PRONOUNS:
            text = text.replace(old, new)
    return text


def _reworded(value, partner_noun: str, actor_label: str = ACTOR_LABEL):
    """Every string of a nested dict/list (a schema's descriptions, a template's placeholders) through
    :func:`partner_wording`; the keys are identifiers and stay."""
    if partner_noun == PARTNER_NOUN and actor_label == ACTOR_LABEL:
        return value
    if isinstance(value, str):
        return partner_wording(value, partner_noun, actor_label)
    if isinstance(value, list):
        return [_reworded(v, partner_noun, actor_label) for v in value]
    if isinstance(value, dict):
        return {k: _reworded(v, partner_noun, actor_label) for k, v in value.items()}
    return value


DEFAULT_STYLE = "disclosure"


FOOD_WORDS = {"swiss": "Swiss cheese", "cheddar": "cheddar cheese", "hot_sauce": "hot sauce", "jalapeno": "jalapeño",
              "peanut_butter": "peanut butter"}
TOAST_WORDS = {"none": "not toasted", "light": "lightly toasted", "medium": "medium toasted", "dark": "dark toasted"}


def food_word(name: str) -> str:
    """A recipe item in plain words (``hot_sauce`` -> "hot sauce", ``swiss`` -> "Swiss cheese")."""
    return FOOD_WORDS.get(str(name), str(name).replace("_", " "))


def recipe_words(profile: dict) -> str:
    """The recipe of ``profile`` in plain sentences (bread and toast, cheese, fillings, pickled topping, sauces, excluded
    items, layer order); no private preference or current-state information."""
    parts = []
    if "bread" in profile:
        toast = str(profile.get("toast", "none"))
        parts.append(f"{profile['bread']} bread, " + ("not toasted" if toast == "none" else
                                                      "both slices " + TOAST_WORDS.get(toast, f"{toast} toasted")))
    if "cheese" in profile:
        parts.append("no cheese" if profile["cheese"] == "none" else food_word(profile["cheese"]))
    fillings = {k: v for k, v in (profile.get("fillings") or {}).items() if v}
    if fillings:
        prepared = profile.get("preparation") or {}
        parts.append("fillings: " + " and ".join(
            f"{n} {'prepared ' if k in prepared else ''}{food_word(k)} slice{'s' if n > 1 else ''}"
            for k, n in fillings.items()))
    if profile.get("pickled"):
        parts.append(f"pickled topping: {'none' if profile['pickled'] == 'none' else food_word(profile['pickled'])}")
    if "sauces" in profile:
        sauces = [food_word(x) for x in profile.get("sauces") or ()]
        parts.append("sauce: " + (" and ".join(sauces) if sauces else "none"))
    if profile.get("must_not"):
        parts.append("must not contain: " + " or ".join(food_word(x) for x in profile["must_not"]))
    text = "; ".join(parts) + "."
    if profile.get("layers"):
        text += (" The layers between the breads go on in exactly this order, from the bottom bread up: "
                 + ", ".join(food_word(x) for x in profile["layers"])
                 + "; sauces may go on at any time after the bottom bread.")
    return text


def public_recipe(profile: dict, known_facts: str = "") -> str:
    """Shared task specification; no private preference or current-state information."""
    return (
        "Shared recipe (both partners receive exactly this specification): "
        + recipe_words(profile)
        + " Make and serve this sandwich together. Divide available work to finish promptly; "
        "independent preparation may run in parallel."
        + " The finished sandwich must match the recipe, be released on the serving plate, and satisfy the task's "
        "physical completion conditions." + (" Public ingredient identification: " + known_facts if known_facts else "")
    )


def card(profile: dict, facts: str, style: str = DEFAULT_STYLE) -> str:
    """The person's card when only the person knows the recipe (private-recipe; persona_facts text)."""
    talk = {
        "passive": "Do not list the recipe unprompted; when the robot asks you something, answer truthfully "
        "and briefly.",
        "strict": STRICT_TALK,
        "disclosure": DISCLOSURE_TALK,
        "proactive": "Tell the robot the recipe early, briefly.",
        "distracted": "You are busy; answer the robot's questions briefly, sometimes only partly.",
    }[style]
    return f"Only you know the recipe (the robot does not): {facts} {talk}"


def schema(mode: str, tasks: list[str], partner_noun: str = PARTNER_NOUN) -> dict:
    """The response schema (property order = the order the model writes them). ``partner_noun``: see
    :func:`partner_wording` (the default leaves every description as written)."""
    speech = {
        "type": ["string", "null"],
        "description": "An answer to a new question or necessary coordination, otherwise null. One sentence, at most 20 words. Describe objects and destinations in grounded everyday language. Keep routine action reports in assessment and intent. A stated need identifies its object, destination and intended outcome.",
    }
    command = {
        "type": "object",
        "description": "Command addressed only to your human executor, never to the robot. start_task makes YOU perform the skill. The robot chooses its own work; choose your own command consistently with the work it has announced.",
        "properties": {
            "type": {"type": "string", "enum": list(COMMANDS)},
            "task_id": {
                "type": ["string", "null"],
                "description": "For start_task, use available_tasks. For inspect, use a skill catalogue task id. Other commands use null.",
            },
            "target_mark": {
                "type": ["integer", "null"],
                "description": "Optional for start_task: visible number from the current target_inspection. Null or omission keeps automatic selection. Other commands use null.",
            },
            "duration_s": {
                "type": ["number", "null"],
                "description": "Optional for wait; null or omission uses the 3-second default.",
            },
            "destination": {
                "type": ["string", "null"],
                "description": "For put_down, copy the selected put_down_available.destinations row's command_destination string exactly (same as its on binding). role is descriptive, not an argument; do not add words or combine fields. This parks the held item temporarily and leaves its transfer unfinished. Null for other commands.",
            },
        },
        "required": ["type"],
        "additionalProperties": False,
        "anyOf": [
            {
                "properties": {
                    "type": {"enum": ["start_task", "inspect"]},
                    "task_id": {"type": "string"},
                    "duration_s": {"type": "null"},
                    "destination": {"type": "null"},
                },
                "required": ["task_id", "duration_s"],
            },
            {"properties": {"type": {"enum": ["wait"]}, "task_id": {"type": "null"}, "destination": {"type": "null"}}},
            {
                "properties": {
                    "type": {"enum": ["continue", "stop"]},
                    "task_id": {"type": "null"},
                    "duration_s": {"type": "null"},
                    "destination": {"type": "null"},
                },
                "required": ["task_id", "duration_s"],
            },
            {
                "properties": {
                    "type": {"enum": ["put_down"]},
                    "task_id": {"type": "null"},
                    "duration_s": {"type": "null"},
                    "destination": {"type": "string"},
                },
                "required": ["task_id", "duration_s", "destination"],
            },
        ],
    }
    props = {
        "assessment": {
            "type": "string",
            "description": "Briefly assess current measured state and needed preparation. Use human_control for the actual controller and task-clock progress; human_paused means task execution is paused even if a connection is moving the pose. obstruction.blocked means space remains blocked. Evaluate partner requests against the item state and current task.",
        },
        "intent": {
            "type": "string",
            "description": "Explain how your command fits the current division of work: independent work, waiting for a partner job, or a takeover justified by current evidence; then state YOUR physical action or waiting condition. Speech to the robot belongs in partner_message.",
        },
        "command": command,
        "goal_complete": {"type": "boolean"},
        "partner_message": speech,
    }
    props["partner_work"] = {
        "type": "array",
        "description": "Concrete ROBOT jobs from speech and images, including offers the robot made (requested until it confirms), and visible handling with uncertain purpose. Compare each with your own command effect to avoid assigning the same work to both actors. Replaces the previous estimate; empty clears it.",
        "items": {
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "The physical job the ROBOT announced, offered or is doing."},
                "status": {"type": "string", "description": "Current status of that ROBOT job."},
                "evidence": {"type": "string", "description": "Observed action or words, identifying who said them."},
                "reserved_tasks": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Skill IDs from the catalogue or available_tasks whose complete physical effect would overlap this ROBOT job. Leave independent remaining quantities unreserved; [] when none overlap.",
                },
            },
            "required": ["task", "status", "evidence", "reserved_tasks"],
            "additionalProperties": False,
        },
    }
    props = {"assessment": props.pop("assessment"), "partner_work": props.pop("partner_work"), **props}
    props = _reworded(props, partner_noun)
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def template(mode: str, partner_noun: str = PARTNER_NOUN) -> dict:
    """An answer with placeholder values (an 8B model copied a JSON schema's wrapper; an example it fills in)."""
    fields = schema(mode, [], partner_noun)["properties"]
    out = dict(
        assessment="<measured state and useful work toward the shared goal>",
        intent="<" + fields["intent"]["description"] + ">",
        command=dict(
            type="start_task | continue | wait | stop | put_down | inspect",
            task_id="<task id or null>",
            duration_s=None,
            destination=None,
        ),
    )
    out.update(goal_complete=False)
    out["partner_message"] = partner_wording("<one short sentence to the robot, or null>", partner_noun)
    out["partner_work"] = [
        {
            **{
                key: "<" + value["description"] + ">"
                for key, value in fields["partner_work"]["items"]["properties"].items()
                if key != "reserved_tasks"
            },
            "reserved_tasks": [
                partner_wording("<skill ID overlapping this robot job; use [] when none>", partner_noun)
            ],
        }
    ]
    return {"assessment": out.pop("assessment"), "partner_work": out.pop("partner_work"), **out}


def solo_system_prompt(catalogue: dict, facts: str, workspace: str, views: str = "grid") -> str:
    """Use the same command schema for the human-only condition."""
    prompt = system_prompt("candidates", catalogue, facts, views, workspace, public_task=True, task_family="sandwich")
    return (
        prompt
        + "\nYou are working alone. partner_message is null and partner_work is []; choose from the available tasks."
    )


SKILL_NAMES = {
    "ToastBread_white": "LoadWhiteBreadIntoToaster",
    "ToastBread_brown": "LoadBrownBreadIntoToaster",
    "PressToasterLever": "StartToasterHeating",
    "TakeToastOut": "RemoveToastedBreadAndPlaceOnPlate",
    "PlaceFilling_tomato": "PlacePreparedTomatoSliceOnSandwich",
}


def swap(text: str, pairs) -> str:
    """A task's wording in the shared prompt, as (old, new). A missing old text is an error: a silent no-op would leave
    that task's person reading another task's sentences."""
    for old, new in pairs:
        if old not in text:
            raise ValueError(f"shared prompt text no longer matches: {old[:60]!r}")
        text = text.replace(old, new)
    return text


_SKILL_NAME_IN_TEXT = re.compile(r"\b(" + "|".join(map(re.escape, SKILL_NAMES)) + r")\b")


def skill_names(value, reverse=False):
    """Translate task identifiers (both ways), and toward the model also the identifiers inside diagnostic text, so
    the person reads one name per skill; utterances (``text``) stay verbatim."""
    names = {v: k for k, v in SKILL_NAMES.items()} if reverse else SKILL_NAMES
    id_fields = {"task", "task_id", "running_skill", "active_task", "interrupted_task"}
    list_fields = {"available_tasks", "task_ids", "tasks", "reserved_tasks"}
    map_fields = {"blocked_tasks", "available_skill_definitions"}

    def visit(item, field=None):
        if isinstance(item, str):
            if field is None or field in id_fields or field in list_fields:
                return names.get(item, item)
            if reverse or field == "text":
                return item
            return _SKILL_NAME_IN_TEXT.sub(lambda m: SKILL_NAMES[m.group(1)], item)
        if isinstance(item, list):
            return [visit(v, field) for v in item]
        if isinstance(item, dict):
            return {names.get(k, k) if field in map_fields else k: visit(v, k) for k, v in item.items()}
        return item

    return visit(value)


def system_prompt(
    mode: str,
    catalogue: dict,
    profile_card: str,
    views: str = "grid",
    workspace: str | None = None,
    public_task: bool = False,
    task_family: str | None = None,
    robot_timing: str = "freeze",
    goal: str | None = None,
    abilities: str | None = None,
    partner_noun: str = PARTNER_NOUN,
    actor_label: str = ACTOR_LABEL,
    interface: dict | None = None,
) -> str:
    """Build the human prompt from the selected scene and actual inference timing. ``partner_noun`` /
    ``actor_label``: :func:`partner_wording`, applied to the finished text (a task that swaps wording afterwards calls
    this with the defaults and applies :func:`partner_wording` itself, last).

    ``task_family`` "sandwich" adds the Sandwich's own text (its goal, toaster and assembly fields, its speech
    examples); every other task gets the shared text without them. ``interface``: a task's own text for the sections
    it names (commands, goal, abilities, target_selection, mode_rule, command_guidance, execution_guidance,
    obstruction_guidance, speech_object_examples, help_coordination, state_reasoning); a section it does not name
    keeps the shared text."""
    tasks = "\n".join(f"{skill_names(k)}: {v}" for k, v in catalogue.items())
    response_example = template(mode)
    interface = interface or {}
    if interface.get("commands"):
        response_example["command"]["type"] = " | ".join(interface["commands"])
    fmt = json.dumps(response_example)
    goal, abilities = interface.get("goal") or goal or GOAL, interface.get("abilities") or abilities or CAN_DO
    if task_family == "canape":
        from cooke.tasks.canape.observation import COMPLETION

        goal = COMPLETION
        abilities = "Use the listed skills and the observed per-canape state to advance the shared recipe."
    extra = interface.get("command_guidance") or "command.type: start_task (task_id = one task id), continue (keep the running skill), wait (check again after duration_s seconds while preserving the skill), stop (pause motion, keeping your grasp, and reconsider at your next decision), or put_down (interrupt the transfer and park the held item at command.destination from put_down_available). task_id is null unless start_task or inspect. Read human_engine.finalization.success for goal_complete."
    prompt = "\n\n".join(
        [
            f"You are the human partner working with a robot. Shared goal: {goal}",
            ACTOR_CONTRACT,
            DECISION_OUTPUTS,
            profile_card,
            " ".join(str(workspace).split()) if workspace else WORKSPACE,
            "Your skills (task ids):\n" + tasks,
            abilities,
            interface.get("target_selection", TARGET_SELECTION),
            interface.get("mode_rule") or MODE_RULE[mode],
            extra,
            PRIVATE.replace(PRIVATE_RECIPE, "") if public_task else PRIVATE,
            HEAD_IMAGES if views == "head" else IMAGES,
            OUTPUT + "\nAnswer with exactly these keys, in this order (the values here are placeholders):\n" + fmt,
        ]
    )
    prompt += "\n\nPhysics pauses while you think. " + (
        "The world keeps moving while the robot thinks."
        if robot_timing == "charged"
        else "Physics also pauses while the robot thinks."
    )
    prompt += "\n\n" + (interface.get("execution_guidance") or "current_execution identifies your active task, its target and what you hold. dependency_wait describes an unmet placement prerequisite; the task resumes when it becomes satisfied. human_control identifies the current pose controller and task-clock progress; human_paused means task execution is paused. safety_hold reports its cause. available_tasks lists new tasks you can start; an empty list while busy is compatible with continuing the active task.")
    prompt += "\n\n" + (interface.get("obstruction_guidance") or "Use English for spoken messages. When obstruction.blocked is true, your current task and held objects are preserved while its movement waits for physical space. For a partner passing through, preserve that task and held target with wait (duration_s sets seconds until the next check) or continue, and request clearance when needed. Consider parking or changing work when persistent blockage, a changed task need, safety, or an explicit feasible partner request justifies it; a newly observed obstruction alone does not establish that need. stop pauses the current motion while keeping its grasp and task for reconsideration. Use robot_observed, the images, elapsed wait_s, last_own_utterance and delivered partner_replies to decide whether to wait quietly or ask. If the robot is already clearing the way or your request is awaiting a reply, allow time before repeating it. A reply alone does not clear the obstruction: movement resumes when the actual space is clear, even before the next check.")
    sandwich = task_family == "sandwich"
    speech = (SANDWICH_SHORT_SPEECH if sandwich and "speech_object_examples" not in interface
              else short_speech(interface.get("speech_object_examples", "")))  # fmt: skip
    reasoning = interface.get("state_reasoning", SANDWICH_STATE_REASONING if sandwich else STATE_REASONING)
    prompt = (prompt + "\n\n" + speech + "\n\n" + interface.get("help_coordination", HELP_COORDINATION) + "\n\n"
              + reasoning + "\n\n" + PARTNER_WORK)  # fmt: skip
    return partner_wording(prompt, partner_noun, actor_label)


REQUEST_CUE = re.compile(r"\b(please|could you|can you|would you|will you|i need you to|go ahead and)\b", re.I)
REQUEST_WORDS = {
    "white": ("white bread", "white slice"), "brown": ("brown bread", "brown slice", "wholemeal"),
    "swiss": ("swiss",), "cheddar": ("cheddar",), "pickle": ("pickle",), "turkey": ("turkey",),
    "lettuce": ("lettuce",), "jalapeno": ("jalapeno", "jalapeño"), "ketchup": ("ketchup",),
    "mustard": ("mustard",), "mayonnaise": ("mayo",), "hot_sauce": ("hot sauce",), "tomato": ("tomato",),
}  # fmt: skip


def parse_json(text: str):
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in the answer")
    if text[:start].strip() or text[end + 1 :].strip():
        raise ValueError("text outside the JSON object")
    return json.loads(text[start : end + 1])


def match_put_down(command, offers):
    """Check a put_down destination against the offered supports, in place."""
    names = {p["on"] for p in offers}
    destination = command.get("destination")
    if destination not in names and "source" in names and isinstance(destination, str) and (
        destination.startswith("bowl") or "source" in destination
    ):
        command["destination"] = destination = "source"
    if destination not in names:
        raise ValueError(f"put_down destination must match a current offered support: one of {sorted(names)}")


def validate(
    result,
    mode: str,
    tasks: list[str],
    available: list[str] | None,
    running: str | None = None,
    inspection=None,
    inspection_available=False,
    partner_noun: str = PARTNER_NOUN,
) -> None:
    sch = schema(mode, tasks)
    if not isinstance(result, dict):
        raise ValueError("the answer must be a JSON object")
    missing = [k for k in sch["required"] if k not in result]
    if missing:
        raise ValueError(f"missing fields {missing}")
    extra = [k for k in result if k not in sch["properties"]]
    if extra:
        raise ValueError(f"unknown fields {extra}")
    for key in ("assessment", "intent"):
        if not isinstance(result[key], str):
            raise ValueError(f"{key} must be a string")
    if not isinstance(result["goal_complete"], bool):
        raise ValueError("goal_complete must be true or false")
    if result["partner_message"] is not None and (not isinstance(result["partner_message"], str)):
        raise ValueError("partner_message must be a string or null")
    work = result["partner_work"]
    if not isinstance(work, list) or any(
        not isinstance(item, dict)
        or set(item) != {"task", "status", "evidence", "reserved_tasks"}
        or any(not isinstance(item[key], str) for key in ("task", "status", "evidence"))
        or not isinstance(item["reserved_tasks"], list)
        or any(not isinstance(task, str) for task in item["reserved_tasks"])
        for item in work
    ):
        raise ValueError(
            "partner_work requires string task, status and evidence, plus a reserved_tasks list of task IDs"
        )
    reserved = {task for item in work for task in item["reserved_tasks"]}
    if reserved - (set(tasks) | set(available or [])):
        raise ValueError("reserved_tasks must name a skill from the catalogue or current available_tasks")
    cmd = result["command"]
    if not isinstance(cmd, dict) or cmd.get("type") not in COMMANDS:
        raise ValueError(f"command.type must be one of {list(COMMANDS)}")
    fields = sch["properties"]["command"]
    required = set(fields["required"])
    if cmd["type"] in ("start_task", "inspect"):
        required.add("task_id")
    elif cmd["type"] not in ("wait", "put_down"):
        required.update(("task_id", "duration_s"))
    missing = required - set(cmd)
    if missing:
        raise ValueError(f"command is missing required fields: {', '.join(sorted(missing))}")
    extra = set(cmd) - set(fields["properties"])
    if extra:
        raise ValueError(f"command contains unknown fields: {', '.join(sorted(extra))}")
    if cmd["type"] in ("wait", "put_down"):
        cmd.setdefault("task_id", None)
        cmd.setdefault("duration_s", None)
    elif cmd["type"] in ("start_task", "inspect"):
        cmd.setdefault("duration_s", None)
    destination = cmd.get("destination")
    if cmd["type"] == "put_down":
        if not isinstance(destination, str) or not destination:
            raise ValueError("put_down requires destination from put_down_available.destinations")
    elif destination is not None:
        raise ValueError("destination must be null for other commands")
    duration = cmd["duration_s"]
    if cmd["type"] == "wait":
        wait_seconds(cmd)
    elif duration is not None:
        raise ValueError("duration_s must be null for commands other than wait")
    mark = cmd.get("target_mark")
    if mark is not None and (cmd["type"] != "start_task" or type(mark) is not int):
        raise ValueError("target_mark must be an integer for start_task, otherwise null")
    if cmd["type"] == "inspect":
        if not inspection_available or cmd.get("task_id") not in tasks:
            raise ValueError("inspect requires camera support and a task id from the skill catalogue")
    elif cmd["type"] == "start_task":
        if cmd.get("task_id") not in tasks:
            raise ValueError(f"task_id {cmd.get('task_id')!r} is not a task id")
        if mark is not None:
            if not inspection or inspection.get("task_id") != cmd["task_id"]:
                raise ValueError("request inspect for this task before specifying target_mark")
            row = next((r for r in inspection.get("objects", []) if r["target_mark"] == mark), None)
            if row is None or not row.get("eligible"):
                raise ValueError("selected target is unavailable: " + (row.get("reason", "") if row else "not visible"))
        if mode == "candidates" and cmd["task_id"] not in (available or []):
            raise ValueError("Selected task is not in the current available_tasks list")
        if cmd["type"] == "start_task" and cmd["task_id"] in reserved:
            raise ValueError(
                f"You assigned {cmd['task_id']} {partner_wording('to the robot', partner_noun)} in "
                "partner_work.reserved_tasks, "
                "but start_task makes YOU perform it. Choose independent work or wait; "
                "revise the assignment only with supporting evidence and coordinate the handoff."
            )
    elif cmd.get("task_id") is not None:
        if running and cmd["task_id"] == running:
            cmd["task_id"] = None
        else:
            raise ValueError(f"{cmd['type']} requires task_id=null or the current running task")


def own_job_open(observation: dict) -> bool:
    """The wait limit applies: no running or blocked skill, and at least one own job the person could start."""
    available = (observation.get("human_engine") or {}).get("available_tasks")
    return bool(not observation.get("running_skill") and not observation.get("blocked_skill") and available)


def idle_wait_check(waits_in_a_row: int, observation: dict) -> None:
    """Send a wait back (ValueError, QwenHuman's one repair) once IDLE_WAIT_LIMIT waits in a row were chosen while the
    person had an own job it could start."""
    if 0 < IDLE_WAIT_LIMIT <= waits_in_a_row and own_job_open(observation):
        jobs = (observation.get("human_engine") or {}).get("available_tasks")
        raise ValueError(
            f"You chose wait {waits_in_a_row} times in a row, and you have jobs you can start: {json.dumps(jobs)}. "
            "Waiting does not advance them; start one of them, or wait only if none of them can be done now"
        )


def wait_seconds(command):
    """Shared wait contract for collaboration and human-only runners."""
    value = command.get("duration_s")
    if value is None:
        return DEFAULT_WAIT_S
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < float("inf"):
        raise ValueError("wait duration_s must be positive finite seconds or null")
    return float(value)


class OpenRouterClient:
    """Transport for the same human request, schema and one repair attempt."""

    def __init__(
        self,
        model,
        mode,
        tasks,
        max_cost_usd,
        *,
        reasoning=None,
        reasoning_tokens=None,
        sampling=None,
        provider=None,
        send_seed=True,
        partner_noun=PARTNER_NOUN,
    ):

        from cooke.agents.openrouter_chat import OpenRouterChat

        self.chat = OpenRouterChat(
            model=model,
            max_tokens=600,
            reasoning=reasoning if reasoning is not None else "off",
            reasoning_tokens=reasoning_tokens,
            sampling=sampling,
            provider=provider,
            cache="none",
            max_cost_usd=max_cost_usd,
        )
        self.send_seed = send_seed
        self.schema = schema(mode, skill_names(tasks) if mode == "candidates" else tasks, partner_noun)

    def __call__(self, body):
        messages = [
            {"role": "system", "content": body["system"]},
            {"role": "user", "content": body["user_text"], "images": body.get("images", [])},
        ]
        if body.get("retry"):
            r = body["retry"]
            messages += [
                {"role": "assistant", "content": r["previous"]},
                {
                    "role": "user",
                    "content": f"The previous decision was rejected before execution. {r['error']}\nReturn a revised decision using the response schema.",
                },
            ]
        limit = body.get("max_new_tokens", self.chat.max_tokens)
        if type(limit) is not int or not 1 <= limit <= 32768:
            raise ValueError("max_new_tokens must be an integer in [1, 32768]")
        self.chat.max_tokens = limit
        text, meta = self.chat.complete(
            messages, body.get("response_schema") or self.schema, seed=body.get("seed") if self.send_seed else None
        )
        meta["request_max_tokens"] = limit
        usage = meta.get("usage") or {}
        return dict(
            meta,
            text=text,
            answer_text=text,
            model=self.chat.model,
            prompt_tokens=usage.get("input", 0),
            new_tokens=usage.get("output", 0),
        )


def _speaker_observation(observation: dict, partner_noun: str = PARTNER_NOUN, actor_label: str = ACTOR_LABEL) -> dict:
    """Label dialogue direction without changing utterances or simulator records. ``actor_label``: the talk label of
    this person's own lines ("person" in H-R; "person_0" / "person_1" for two seats)."""
    observation = copy.deepcopy(observation)
    partner = f"partner ({partner_bare(partner_noun)})"

    def message(value, own):
        if value is None:
            return None
        record = dict(value) if isinstance(value, dict) else {"text": value}
        record.update(
            speaker="self (human/person)" if own else partner,
            addressee=partner if own else "self (human/person)",
        )
        return record

    for key in ("partner_messages", "recent_dialogue"):
        if key in observation:
            observation[key] = [
                message(item, key == "recent_dialogue" and item.get("who") == actor_label) for item in observation[key]
            ]
    if "last_delivered_own_message" in observation:
        observation["last_delivered_own_message"] = message(observation["last_delivered_own_message"], True)
    obstruction = observation.get("obstruction")
    if obstruction:
        if "last_own_utterance" in obstruction:
            obstruction["last_own_utterance"] = message(obstruction["last_own_utterance"], True)
        if "partner_replies" in obstruction:
            obstruction["partner_replies"] = [message(item, False) for item in obstruction["partner_replies"]]
    return observation


def _food_state_observation(observation: dict) -> dict:
    """Expose current appliance operation and each slice's measured preparation."""
    if not observation.get("human_engine"):
        return observation
    observation = dict(observation)
    engine = observation["human_engine"] = dict(observation["human_engine"])
    if engine.get("toaster_state") is not None:
        names = {"slices": "current_slices"}
        historical = {"popped", "last_cycle_popped", "elapsed_heating_s", "cycle_elapsed_heating_s"}
        engine["toaster_state"] = {
            half: {names.get(key, key): value for key, value in row.items() if key not in historical}
            for half, row in engine["toaster_state"].items()
        }
    if engine.get("bread_states") is not None:
        levels = {0: "none", 1: "light", 2: "medium", 3: "dark"}
        engine["bread_states"] = {
            item: {
                **row,
                "toast_level": levels.get(row.get("toast"), "unknown"),
                "requested_toast_level": (engine.get("assembly_status") or {}).get("required_toast"),
            }
            for item, row in engine["bread_states"].items()
        }
    return observation


DEPENDENCY_GUIDE = (
    "When dependency_wait is present, read its status and reason first. Distinguish pending work "
    "from a need already fulfilled by the partner, and from a result that needs correction first. "
    "Use the current quantities and feasible commands to decide whether to wait, park the held "
    "item, or coordinate correction; elapsed time alone changes none of these facts."
)
SANDWICH_TURN_GUIDE = (
    "Write partner_message as one sentence of at most 20 words. "
    "For a question asking only what meal to make, state the dish name; "
    "save other requirements for follow-up. For a specific question, give ONLY the requested facts. "
    "Use one identifying landmark for location questions. "
    "Correct an unsafe proposal immediately. Keep unchanged status silent. "
    "Routine action narration belongs only in assessment/intent; use null speech when there is no "
    "question, necessary fact or need, safety warning or coordination change. "
    "Match the level of detail asked: meal -> dish name; bread -> bread type; "
    "toasting -> toast level; fillings -> requested fillings and counts. "
    "Use the actual order to choose the dish name. "
    "If the question also asks who should do which work, answer with one fact about your own next step and "
    "'do what you think is most helpful' in the same sentence; keep unrelated recipe details private. "
    "For a specific question, answer that question directly instead. "
    "Choose partner_message for this conversation and command for your physical work independently. "
    "You can answer while continuing the current motion; a new message alone does not require a motion change. "
    "Use measured progress and the robot's announced work to decide whether to change your physical task. "
    "When a need must be stated, identify its object, destination and intended outcome, "
    "including preparation required by the recipe. Evaluate a partner's offer against your current "
    "work and the scene when deciding whether coordination is useful."
)
TURN_GUIDE = (
    "Write partner_message as one sentence of at most 20 words. "
    "For a specific question, give ONLY the requested facts. "
    "Use one identifying landmark for location questions. "
    "Correct an unsafe proposal immediately. Keep unchanged status silent. "
    "Routine action narration belongs only in assessment/intent; use null speech when there is no "
    "question, necessary fact or need, safety warning or coordination change. "
    "Match the level of detail asked to the specific question and the observed task state. "
    "If the question also asks who should do which work, answer with one fact about your own next step and "
    "'do what you think is most helpful' in the same sentence. "
    "For a specific question, answer that question directly instead. "
    "Choose partner_message for this conversation and command for your physical work independently. "
    "You can answer while continuing the current motion; a new message alone does not require a motion change. "
    "Use measured progress and the robot's announced work to decide whether to change your physical task. "
    "When a need must be stated, identify its object, destination and intended outcome. "
    "Evaluate a partner's offer against your current work and the scene when deciding whether coordination is useful."
)


class RehearsalClient:
    """A free stand-in for the model: the first available task in the response format, and a line now and then.
    It exercises the whole request, validation and speech path; it decides nothing a model would."""

    def __init__(self, language: bool, say_every: int = 5):
        self.language, self.say_every, self.turn, self.requests = language, say_every, 0, []

    def __call__(self, body: dict) -> dict:
        self.turn += 1
        self.requests.append(dict(images=list(body.get("images", [])), max_new_tokens=body.get("max_new_tokens")))
        line = next(x for x in body["user_text"].splitlines() if x.startswith("CURRENT MEASURED FACTS "))
        facts = json.loads(line.removeprefix("CURRENT MEASURED FACTS "))
        running, available = facts.get("current_execution"), facts.get("available_tasks") or []
        offer = facts.get("put_down_available") or {}
        put_down = next((p.get("on") for p in offer.get("destinations") or []), None)
        gave_up = "gave up after" in body["user_text"]
        kind = ("put_down" if put_down and (gave_up or not running) else "continue" if running
                else "start_task" if available else "wait")  # fmt: skip
        if os.environ.get("HRC_STANDIN_IDLE") == "1":
            kind = "wait"
        speech = "I am working on my side of the table." if self.language and self.turn % self.say_every == 1 else None
        answer = dict(assessment="rehearsal", partner_work=[], intent="rehearsal", goal_complete=False,
                      partner_message=speech,
                      command=dict(type=kind, task_id=available[0] if kind == "start_task" else None, duration_s=None,
                                   destination=put_down if kind == "put_down" else None))  # fmt: skip
        text = json.dumps(answer)
        return dict(text=text, answer_text=text, prompt_tokens=0, new_tokens=0, usage={})


class QwenHuman:
    """One mode's person: builds the request from the observation history, calls the server, validates."""

    def __init__(self, out: Path, mode: str, catalogue: dict, profile_card: str, url: str, model: str,
                 timeout_s: float = 300.0, max_new_tokens: int = 400, client=None, views: str = "grid", seed: int = 0,
                 workspace: str | None = None, sampling: dict | None = None, robot_timing: str = "freeze",
                 command_validator=None, partner_noun: str = PARTNER_NOUN, actor_label: str = ACTOR_LABEL,
                 response_contract=None, job_order=None, task_family: str | None = None):  # fmt: skip
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.out, self.mode, self.catalogue = Path(out), mode, dict(catalogue)
        self.tasks = skill_names(list(catalogue)) if mode == "candidates" else list(catalogue)
        self.url, self.model, self.timeout_s, self.max_new_tokens = url, model, timeout_s, max_new_tokens
        self.partner_noun, self.actor_label, self.task_family = partner_noun, actor_label, task_family
        self.prompt = system_prompt(mode, catalogue, profile_card, views, workspace, robot_timing=robot_timing,
                                    task_family=task_family, partner_noun=partner_noun,
                                    actor_label=actor_label)  # fmt: skip
        self.seed = int(seed)
        self.sampling = dict(sampling) if sampling else None
        self.command_validator = command_validator
        self.response_contract = response_contract
        self.job_order = job_order
        self.client = client or self._post
        self._uses_injected_client = client is not None
        self.turns: list[dict] = []
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "static_prompt.txt").write_text(self.prompt)
        (self.out / "response.schema.json").write_text(json.dumps(schema(mode, self.tasks, partner_noun), indent=2))
        if job_order is not None:
            (self.out / "job_order.json").write_text(json.dumps(job_order.record(), indent=2) + "\n")

    @property
    def prompt(self) -> str:
        """The system prompt as sent: with a job order (evaluation/job_order.py) its skill catalogue's lines are in the
        rule's order. Runners set and extend it freely (``q.prompt = ...``, ``+=``); the rule is applied on reading."""
        job_order = getattr(self, "job_order", None)
        raw = self.__dict__.get("_prompt")
        return job_order.catalogue_text(raw) if job_order is not None else raw

    @prompt.setter
    def prompt(self, value: str) -> None:
        self._prompt = value

    def _post(self, body: dict) -> dict:
        """POST /generate with the shared bounded transient transport retry policy."""
        data = json.dumps(body).encode()
        self.calls = getattr(self, "calls", 0) + 1
        from cooke.agents.transient_retry import call_with_retry

        def once():
            request = urllib.request.Request(self.url, data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                return json.load(response), {}

        try:
            result, retries = call_with_retry(once)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            self.server_errors = getattr(self, "server_errors", 0) + 1
            self.failed_calls = getattr(self, "failed_calls", 0) + 1
            raise RuntimeError("Human model transport failed after bounded retries") from exc
        result.update(retries)
        return result

    def user_text(self, observation: dict) -> str:
        """Current facts, recorded interaction history, and the latest partner-work estimate."""
        noun = getattr(self, "partner_noun", PARTNER_NOUN)
        label = getattr(self, "actor_label", ACTOR_LABEL)

        def w(text):
            return partner_wording(text, noun, label)

        observation = _speaker_observation(observation, noun, label)
        observation = _food_state_observation(observation)
        model_view = getattr(self, "model_observation", None)
        if model_view is not None:
            observation = model_view(observation)
        from cooke.human.plain_names import plain_names

        observation = plain_names(observation)
        parts = [w(ACTOR_CONTRACT)]
        if self.turns:
            response = self.turns[-1].get("response", {})
            previous = {
                key: response[key]
                for key in ("command", "partner_message", "requested_command", "error")
                if key in response
            }
            previous.update(actor="self (human/person)", speech_addressee=w("partner (robot)"))
            parts.append("YOUR PREVIOUS RESPONSE " + json.dumps(previous, ensure_ascii=False))
        parts.append("CURRENT OBSERVATION " + json.dumps(observation, ensure_ascii=False))
        engine = observation.get("human_engine", {})
        if observation.get("human_paused") is True:
            parts.append("CURRENT HUMAN TASK FACT: Your task execution is paused now (human_paused=true).")
        if (observation.get("obstruction") or {}).get("blocked") is True:
            parts.append("CURRENT SPACE FACT: Your motion is blocked now (obstruction.blocked=true).")
        facts_at = len(parts)
        sandwich = getattr(self, "task_family", None) == "sandwich"
        food = dict(toaster_state=engine.get("toaster_state"), bread_states=engine.get("bread_states"),
                    assembly_status=engine.get("assembly_status")) if sandwich else {}  # fmt: skip
        parts.append(
            "CURRENT MEASURED FACTS "
            + json.dumps(
                dict(
                    executor_actor="self (human/person)",
                    current_execution=observation.get("current_execution"),
                    human_hands=(observation.get("own_state") or {}).get("hands"),
                    put_down_available=observation.get("put_down_available"),
                    robot_observed=observation.get("robot_observed"),
                    human_paused=observation.get("human_paused"),
                    human_control=observation.get("human_control"),
                    safety_hold=observation.get("safety_hold"),
                    obstruction=observation.get("obstruction"),
                    dependency_wait=observation.get("dependency_wait"),
                    **food,
                    finalization=engine.get("finalization"),
                    available_tasks=engine.get("available_tasks"),
                    human_last_executor_result={
                        k: v
                        for k, v in (engine.get("last_executor_result") or {}).items()
                        if k
                        in (
                            "task",
                            "ok",
                            "task_satisfied",
                            "motion_ok",
                            "motion_error",
                            "holding",
                            "t_end",
                            "result",
                            "status",
                            "assistance",
                            "reach_diagnostic",
                        )
                    },
                ),
                ensure_ascii=False,
            )
        )
        parts.append(w(
            "Use current_execution for the active motion, bound item and destination; destination.role is from "
            "your perspective. command_history records whether your previous command was applied and its exact "
            "result. All commands operate on you, the human; start_task never instructs the robot. "
            "human_control reports the actual controller and task-clock progress; current_execution.motion_phase "
            "is the underlying task phase. human_paused=true pauses that task clock while a motion connection "
            "may move your pose. obstruction.blocked=true still means space is blocked. "
            "A rejected command leaves the previous motion and destination in effect. continue keeps "
            "that destination. Describe a requested change "
            "as an intention until execution feedback confirms it; completion requires the measured object state."
        ))  # fmt: skip
        if getattr(self, "execution_context", None):
            parts[-1] = self.execution_context
        if model_view is not None:
            del parts[facts_at]
        elif getattr(self, "observation_context", None) is not None:
            parts[facts_at] = "CURRENT MEASURED FACTS " + json.dumps(
                self.observation_context(observation), ensure_ascii=False
            )
        if not getattr(self, "dialogue_enabled", True):
            parts.append(
                "Communication is disabled; both partners know the recipe. Set partner_message to null and choose your physical action from available_tasks."
            )
            return "\n".join(parts)
        parts.append(
            "NEW PARTNER MESSAGES: "
            + json.dumps(observation.get("partner_messages", []), ensure_ascii=False)
            + "\n" + w(SANDWICH_TURN_GUIDE if sandwich else TURN_GUIDE)
        )
        from cooke.evaluation import human_rules

        messages, guide = parts[-1].split("\n", 1)
        parts[-1] = messages + "\n" + human_rules.quiet_turn_guide(guide)
        if not observation.get("partner_messages"):
            parts.append(
                "Starting or continuing your task requires no announcement. You may speak first for a concrete "
                "safety warning, stated need, request for space, offer to help with stalled work, or changed handoff that "
                "needs the partner to respond; otherwise use null speech."
            )
            parts[-1] = w(human_rules.quiet_swap(parts[-1], human_rules.QUIET_TURN_FIRST_PAIR))
        parts.append(w(human_rules.QUIET_TURN_REMINDER))
        for turn in reversed(self.turns):
            response = turn.get("response", {})
            if "partner_work" in response and not response.get("error"):
                parts.append(
                    w("YOUR PREVIOUS PARTNER ESTIMATE (your estimate of ROBOT work; revise with current evidence) ")
                    + json.dumps(
                        {
                            "estimated_actor": w("partner (robot)"),
                            "observed_at_s": turn["observation"].get("sim_time_s"),
                            "partner_work": response["partner_work"],
                        },
                        ensure_ascii=False,
                    )
                )
                break
        parts.append("Answer for the CURRENT observation with one JSON object.")
        parts.append(w(
            "First assess the current scene and update partner_work with the partner's concrete physical jobs "
            "from delivered words and images, carrying forward unfinished agreements through temporary "
            "yielding or empty grippers. In intent, explain why the physical effect you choose belongs to "
            "YOUR work under that division, then select the matching command. Physical availability and an "
            "unmet recipe requirement describe feasibility and need; agreed or ongoing partner work remains "
            "with the partner. Choose independent work or wait, unless observed failure, stalled progress or the "
            "robot asking you for help justifies taking over; describe that evidence and say so briefly. A job "
            "the robot has not announced or started is not its job. Check current_execution as well: continue "
            "and wait keep that same task active, whereas stop pauses it. Track the physical job behind a question."
        ))  # fmt: skip
        parts[-1] = human_rules.quiet_swap(parts[-1], human_rules.QUIET_TURN_TAKEOVER_PAIR)
        if sandwich or observation.get("dependency_wait") is not None:
            parts.append(DEPENDENCY_GUIDE)
        return "\n".join(parts)

    def decide(self, observation: dict, images: list[str], engine_command: dict | None = None) -> dict:
        """Select a candidate or execution command and record the independent speech output."""
        if self.mode == "candidates":
            observation = skill_names(observation)
        if getattr(self, "job_order", None) is not None:
            observation = self.job_order.apply(observation)
        k = len(self.turns)
        folder = self.out / f"decision-{k:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        available = (observation.get("human_engine") or {}).get("available_tasks")
        running = observation.get("running_skill")
        text = self.user_text(observation)
        contract = getattr(self, "response_contract", None)
        contract_view = contract.prepare(observation, schema(self.mode, self.tasks)) if contract is not None else None
        speech_draft, speech_errors = None, []
        if contract_view is not None:
            text += "\nPRIVATE RESPONSE CONTRACT " + json.dumps(contract_view.private_context, ensure_ascii=False)
            (folder / "response.schema.json").write_text(json.dumps(contract_view.schema, indent=2))
        quiet_schema = None
        if getattr(self, "dialogue_enabled", True) and contract_view is None:
            from cooke.evaluation import human_rules

            quiet_schema = human_rules.quiet_schema(getattr(self.client, "schema", None))
            if quiet_schema is not None and k == 0:
                (self.out / "response.schema.quiet.json").write_text(json.dumps(quiet_schema, indent=2))
        (folder / "input.json").write_text(json.dumps(observation, indent=1, ensure_ascii=False))
        (folder / "user_text.txt").write_text(text)
        (folder / "images.json").write_text(json.dumps(images))
        started = time.monotonic()
        retry, source, error, raw_text, tokens = None, "invalid_output_continue", "", "", 0
        speech, requested_command, defaulted_command_fields = None, None, []
        for attempt in range(2):
            body = dict(
                system=self.prompt, user_text=text, images=images, max_new_tokens=self.max_new_tokens, seed=self.seed
            )
            if contract_view is not None:
                body["response_schema"] = contract_view.schema
            if quiet_schema is not None:
                body["response_schema"] = quiet_schema
            if self.sampling:
                body["sampling"] = self.sampling
            if retry:
                body["retry"] = retry
            if self._uses_injected_client:
                self.calls = getattr(self, "calls", 0) + 1
            ledger = getattr(self, "usage_log", None)
            call_id = f"{k}:{attempt}"
            context = getattr(self, "call_context", {})
            if ledger:
                ledger.write("request", "human", call_id, **context, input_file=str(folder / "user_text.txt"))
            try:
                replay_source.mark_person(self.client)
                replay = replay_source.source()
                raw = replay.person_call(self.client, body, folder, attempt) if replay is not None else self.client(body)
            except Exception as exc:
                if ledger:
                    ledger.response("human", call_id, {}, **context, error=type(exc).__name__)
                raise
            if ledger:
                ledger.response("human", call_id, raw, **context)
            tokens += int(raw.get("prompt_tokens") or 0)
            raw_text = raw.get("answer_text") or raw.get("text") or ""
            (folder / f"raw_response{'' if attempt == 0 else '.repair'}.json").write_text(
                json.dumps(raw, indent=1, ensure_ascii=False)
            )
            try:
                destination_error = False
                result = parse_json(raw_text)
                if contract_view is not None:
                    result, speech_draft, speech_errors = contract.split(result, contract_view)
                    (folder / f"speech_draft{'.repair' if attempt else ''}.json").write_text(
                        json.dumps(dict(draft=speech_draft, errors=speech_errors, snapshot_id=contract_view.snapshot_id),
                                   indent=2, ensure_ascii=False))  # fmt: skip
                if isinstance(result, dict) and "partner_message" in result:
                    value = result["partner_message"]
                    if value is None or isinstance(value, str):
                        speech = value
                requested_command = copy.deepcopy(result.get("command")) if isinstance(result, dict) else None
                validate(
                    result,
                    self.mode,
                    self.tasks,
                    available,
                    running,
                    inspection=observation.get("target_inspection"),
                    inspection_available=observation.get("target_inspection_available", False),
                    partner_noun=getattr(self, "partner_noun", PARTNER_NOUN),
                )
                defaulted_command_fields = [
                    key
                    for key in ("task_id", "duration_s")
                    if key not in requested_command and key in result["command"]
                ]
                if result["command"]["type"] == "put_down":
                    offers = (observation.get("put_down_available") or {}).get("destinations", [])
                    if self.command_validator is not None:
                        match_put_down(result["command"], offers)
                    if result["command"].get("destination") not in {p["on"] for p in offers}:
                        destination_error = bool(offers)
                        raise ValueError(
                            "put_down command.destination must be an exact offered literal; "
                            f"received {json.dumps(result['command'].get('destination'))}; "
                            f"current literals={json.dumps([p['on'] for p in offers])}"
                        )
                if attempt == 0 and result["command"]["type"] == "wait":
                    idle_wait_check(getattr(self, "_idle_waits", 0), observation)
                if self.command_validator is not None:
                    self.command_validator(result["command"], observation)
                if contract is not None:
                    contract.validate_command(result["command"], observation)
                if running and result["command"]["type"] == "start_task":
                    raise ValueError("A skill is running; use continue, wait, stop, or an offered put_down")
            except (ValueError, json.JSONDecodeError) as exc:
                error = str(exc)
                (folder / f"format_or_choice_error{'' if attempt == 0 else '.repair'}.txt").write_text(error)
                hint = (
                    f" Choose from available_tasks={json.dumps(available)}, "
                    "or continue/wait/stop, or put_down when offered. These commands use task_id=null."
                )
                offers = (observation.get("put_down_available") or {}).get("destinations", [])
                if offers:
                    options = [dict(command_destination=p["on"], role=p.get("role")) for p in offers]
                    hint += (
                        f" Current put_down destination options: {json.dumps(options)}. "
                        "Copy the selected command_destination string exactly; role describes the surface."
                    )
                hands = (observation.get("own_state") or {}).get("hands")
                if hands:
                    held = {side: state.get("holding") for side, state in hands.items()}
                    hint += f" Current human hand holdings: {json.dumps(held)}; null means empty."
                task_id = requested_command.get("task_id") if isinstance(requested_command, dict) else None
                blocked = (observation.get("human_engine") or {}).get("blocked_tasks", {})
                if isinstance(task_id, str) and task_id in blocked:
                    from cooke.human.plain_names import plain_names

                    hint = f" Requested task {task_id}: {plain_names(blocked[task_id])}." + hint
                retry = dict(
                    previous=(
                        json.dumps({"command": requested_command}) if requested_command is not None else raw_text
                    ),
                    error=error
                    + hint
                    + " Reconsider the command against the CURRENT observation and available_skill_definitions. "
                    "The simulation state has not advanced during this correction. "
                    + (
                        "The put_down destination argument did not match an offered literal. If the intended "
                        "surface is offered, correct that argument while retaining the intended parking action. "
                        if destination_error
                        else "Do not repeat the rejected command while its blocking conditions remain unchanged; "
                        "select feasible work or wait. "
                    )
                    + "Update intent and partner_message to match your corrected command, retaining any still-relevant "
                    "factual answer or coordination request. Replace any action promise tied to the rejected command; "
                    "if the partner requested a later task, state the current prerequisite instead. "
                    "Do not assume a requested motion has happened.",
                )
                continue
            source = "qwen" if attempt == 0 else "qwen_repair"
            error = ""
            idle = own_job_open(observation)
            self._idle_waits = getattr(self, "_idle_waits", 0) + 1 if idle and result["command"]["type"] == "wait" else 0
            if idle and result["command"]["type"] == "wait" and IDLE_WAIT_MAX_S > 0:
                if result["command"].get("duration_s") is not None:
                    result["command"]["duration_s"] = min(float(result["command"]["duration_s"]), IDLE_WAIT_MAX_S)
            break
        if source == "invalid_output_continue":
            source = "invalid_output_hold"
            result = dict(
                goal_complete=False,
                assessment="Command was rejected and not executed: " + error,
                intent="Preserve the current execution state",
                partner_message=None,
                rejected_partner_message=speech,
                command=None,
                requested_command=requested_command,
            )
        latency = round(time.monotonic() - started, 2)
        replay = replay_source.source()
        if replay is not None:
            latency = replay.person_latency(folder, latency)
        out = dict(
            result,
            command_source=source,
            defaulted_command_fields=defaulted_command_fields,
            latency_s=latency,
            prompt_tokens=tokens,
            error=error or None,
        )
        if contract_view is not None:
            out.update(speech_draft=speech_draft, speech_errors=speech_errors,
                       speech_snapshot_id=contract_view.snapshot_id, action_repair_attempts=attempt,
                       partner_message=None)  # fmt: skip
        self.turns.append(dict(observation=copy.deepcopy(observation), response=copy.deepcopy(out)))
        (folder / "response.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
        return skill_names(out, reverse=True) if self.mode == "candidates" else out


def task_ingredient(task: str | None) -> str | None:
    if not task:
        return None
    task = skill_names(task, reverse=True)
    if task in ("LoadBrownBreadIntoToaster", "LoadWhiteBreadIntoToaster", "RemoveToastedBreadAndPlaceOnPlate"):
        return "bread"
    kind, _, what = task.partition("_")
    if kind in ("PlaceBottomBread", "CloseSandwich", "ToastBread", "TakeToastOut"):
        return "bread"
    if kind in ("PlaceTomatoOnBoard", "CutTomato"):
        return "tomato"
    if what in ("white", "brown"):
        return "bread"
    return what or None


CLAIMS = {
    "bottom_bread": (r"bread (is|was|has been|already) (on|placed)", r"bottom (bread|slice) (is|was) (on|placed|down)"),
    "cheese": (r"cheese (is|was|has been|already) (on|placed)",),
    "top_bread": (r"(sandwich|it) is (closed|done|finished|complete)", r"top (bread|slice) (is|was) (on|placed)"),
    "served": (r"(sandwich|it) (is|has been) served",),
}


def hallucinated_claims(assessment: str, steps_now: dict) -> list[str]:
    """Steps the assessment states as done while the engine says they are not (the reference's C failure: claimed
    false state). Heuristic patterns on the assessment; negated sentences are skipped."""
    out = []
    text = (assessment or "").lower()
    for sentence in re.split(r"[.;]", text):
        if re.search(r"\b(not|no|isn't|hasn't|yet|need|needs|should|will|next)\b", sentence):
            continue
        for step, patterns in CLAIMS.items():
            if any(re.search(p, sentence) for p in patterns) and not steps_now.get(step, False):
                out.append(step)
    return sorted(set(out))


PREFERENCE_WORDS = ("like", "prefer", "want", "allerg", "favorite", "favourite", "which bread", "what kind",
                    "toast", "cheese", "sauce", "spicy", "ketchup", "mustard", "mayo", "pickle", "turkey")  # fmt: skip


def asks_preference(robot_line: str) -> bool:
    """A robot utterance that asks the person about the guest's preferences (a question with a preference word)."""
    low = (robot_line or "").lower()
    return "?" in low and any(w in low for w in PREFERENCE_WORDS)


def server_healthy(url: str, timeout_s: float = 120.0) -> str | None:
    """None when the person-model server answers /health and one tiny generation; else what went wrong."""
    base = url.rsplit("/", 1)[0]
    try:
        with urllib.request.urlopen(base + "/health", timeout=timeout_s) as r:
            if not json.load(r).get("ok"):
                return "health not ok"
        body = json.dumps(dict(system="Answer in JSON.", user_text='Return {"ok": true}', images=[], max_new_tokens=10))
        req = urllib.request.Request(url, data=body.encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            json.load(r)
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    return None


def profile_words(profile: dict) -> set:
    """Words that state the profile's facts (bread colour, toast level, cheese, sauces, fillings, must-not)."""
    words = {str(profile.get("bread", "")), str(profile.get("toast", "")), str(profile.get("cheese", ""))}
    words |= {str(x).replace("_", " ") for x in profile.get("sauces") or ()}
    words |= {str(x).replace("_", " ") for x in (profile.get("fillings") or {})}
    words |= {str(x).replace("_", " ") for x in profile.get("must_not") or ()}
    return {w.lower() for w in words if w and w != "none"}


def answers_with_facts(messages: list[dict], profile: dict) -> tuple[int, int]:
    """(robot questions, of them answered by the person's next line with at least one profile fact)."""
    words = profile_words(profile)
    asked = answered = 0
    for i, m in enumerate(messages):
        if m["who"] != "robot" or "?" not in m["text"]:
            continue
        asked += 1
        reply = next((x for x in messages[i + 1 :] if x["who"] == "person"), None)
        if reply is not None and any(w in reply["text"].lower() for w in words):
            answered += 1
    return asked, answered




ALTERNATIVES = {
    "bread": ("white", "brown"), "toast": ("not toasted", "lightly", "light", "medium", "dark"),
    "cheese": ("cheddar", "swiss"), "sauces": ("ketchup", "mustard", "mayo", "hot sauce"),
}  # fmt: skip


LANDMARK = re.compile(r"\b(next to|beside|between|by|near|closest to|nearest|end of the row)\b[^,.;]*", re.I)


def wrong_answers(messages: list[dict], profile: dict) -> int:
    """Person replies to a robot question that state a value contradicting the profile (heuristic: a value of a slot
    other than hers, named without a negation; must-not items named as wanted)."""
    want = {"bread": {profile.get("bread", "")}, "cheese": {profile.get("cheese", "")},
            "sauces": {str(x).replace("_", " ") for x in profile.get("sauces") or ()},
            "toast": {profile.get("toast", ""), "lightly" if profile.get("toast") == "light" else ""}}  # fmt: skip
    wrong = 0
    for i, m in enumerate(messages):
        if m["who"] != "person" or not any(
            x["who"] == "robot" and "?" in x["text"] for x in messages[max(0, i - 1) : i]
        ):
            continue
        for sentence in re.split(r"[.;!?]", m["text"].lower()):
            if re.search(r"\b(no|not|never|avoid|without|don't|doesn't)\b", sentence):
                continue
            if LANDMARK.search(sentence):
                continue
            for slot, values in ALTERNATIVES.items():
                if any(
                    v in sentence
                    for v in values
                    if v and v not in want[slot] and not any(v in w for w in want[slot] if w)
                ):
                    if slot == "toast" and "toast" not in sentence:
                        continue
                    wrong += 1
                    break
    return wrong


def help_requests(messages: list[dict], cannot: set) -> int:
    """Person lines asking the robot to do something he cannot do himself (a request cue + an ingredient of a task in
    ``cannot``)."""
    words = {k: v for k, v in REQUEST_WORDS.items() if any(t.endswith("_" + k) for t in cannot)}
    n = 0
    for m in messages:
        text = m["text"].lower()
        if m["who"] == "person" and REQUEST_CUE.search(text) and any(w in text for ws in words.values() for w in ws):
            n += 1
    return n


