"""Actual Human interface capabilities; cooking text belongs to the public card."""

from copy import deepcopy
import re


SIM_PREFIX = "prop_"
FIXTURE = re.compile(r"(?<![A-Za-z0-9_])(?:prop_)?(grill[A-Za-z0-9_]*|hri_kitchen[A-Za-z0-9_]*"
                     r"|kitchen_preparation_counter[A-Za-z0-9_]*)")
HIDDEN_FIELDS = frozenset({"model_view_version", "contract_version", "policy_version"})
QUOTED = frozenset({"partner_messages", "recent_dialogue", "own_message_history", "last_delivered_own_message",
                    "partner_replies", "last_own_utterance", "clearance_replies", "text", "delivered_text", "quote"})
CHECK_KEYS = {"native_checks": "checks", "missing_native_checks": "missing_checks"}
CHECK_NAMES = {"marsh": "marshmallow"}
PREDICATES = re.compile(r"\b(marsh_on_base|top_on_marsh)\b")
PREDICATE_NAMES = {"marsh_on_base": "marshmallow_on_base", "top_on_marsh": "top_cracker_on_marshmallow"}
ROBOT_NOUNS = ("hand/arm|hand or arm|hand|arm|gripper|geometry|geom|pose|body|blocker|material claim|motion|work|help|"
               "position|rescue|claim|message|side")
WORDS = (
    (re.compile(r"\b([Tt]he|[Aa]) Robot's\b"), r"\1 robot's"),
    (re.compile(r"\bRobot-"), "robot-"),
    (re.compile(rf"(?<=[a-z,;] )Robot ({ROBOT_NOUNS})\b"), r"\1 of the robot"),
    (re.compile(rf"\bRobot ({ROBOT_NOUNS})\b"), r"the robot's \1"),
    (re.compile(r"\b([Tt]he|[Aa]) Robot\b"), r"\1 robot"),
    (re.compile(r"\bRobot\b"), "the robot"),
    (re.compile(r"\b(the|another|this) Human\b"), lambda m: "the other person" if m.group(1) == "another"
     else f"{m.group(1)} person"),
    (re.compile(r"\bHuman\b"), "person"),
    (re.compile(r"\brods\b"), "skewers"),
    (re.compile(r"\brod\b"), "skewer"),
    (re.compile(r"\bOBBs\b"), "bounding boxes"),
    (re.compile(r"\bOBB\b"), "bounding box"),
    (re.compile(r"\b(?:observed )?YAML predicates\b"), "observed task conditions"),
    (re.compile(r"\bheld-chain branch\b"), "put-down option for the held item"),
    (re.compile(r"\buncertified\b"), "unverified"),
    (re.compile(r"\bnatively "), ""),
    (re.compile(r"\bnative\b"), "measured"),
    (re.compile(r"\bthermal GT\b"), "heating facts"),
)


def plain_place(name):
    """A support's scene name in plain words: the grill and its rack, the kitchen counter; other names lose
    SIM_PREFIX (``human_ingredient_mat``)."""
    name = name.removeprefix(SIM_PREFIX)
    if name.startswith("grill_rack_near"):
        return "the grill rack (near support)"
    if name.startswith("grill_rack_far"):
        return "the grill rack (far support)"
    if name.startswith("grill_rack"):
        return "the grill rack"
    if name.startswith("grill"):
        return "the grill"
    if name.startswith(("kitchen_preparation_counter", "hri_kitchen")):
        return "the kitchen counter"
    return name


def plain_support_names(value):
    """A copy of ``value`` whose support_body / support_geom strings (at any depth) are plain place names
    (:func:`plain_place`): what the person reads of the binding diagnostics and results (the records keep the body
    names)."""
    if isinstance(value, dict):
        return {k: (plain_place(v) if k in ("support_body", "support_geom") and isinstance(v, str)
                    else plain_support_names(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [plain_support_names(v) for v in value]
    return value


def plain_view(value, key=None):
    """The person's text view of ``value``: version fields dropped, the check and predicate names of a support check
    in plain words (``marsh`` -> ``marshmallow``, ``top_on_marsh`` -> ``top_cracker_on_marshmallow``), and inside
    sentences fixture names (:func:`plain_place`), "the robot" / "the
    person" in lower case, "skewer" for the rod and plain words for internal terms (OBB, native, held-chain branch);
    identifiers and dialogue stay as they are."""
    if isinstance(value, dict):
        return {CHECK_KEYS.get(k, k): (plain_view({CHECK_NAMES.get(n, n): c for n, c in v.items()}, k)
                                        if k == "native_checks" and isinstance(v, dict) else plain_view(v, k))
                for k, v in value.items() if k not in HIDDEN_FIELDS}
    if isinstance(value, list):
        if key == "missing_native_checks":
            return [CHECK_NAMES.get(v, v) if isinstance(v, str) else v for v in value]
        return [plain_view(v, key) for v in value]
    if isinstance(value, str) and key not in QUOTED:
        value = PREDICATES.sub(lambda m: PREDICATE_NAMES[m.group(1)], value)
    if isinstance(value, str) and key not in QUOTED and " " in value:
        value = FIXTURE.sub(lambda m: plain_place(m.group(1)), value)
        for pattern, replacement in WORDS:
            value = pattern.sub(replacement, value)
    return value


def _fields(row, names):
    return {name: deepcopy(row[name]) for name in names if name in row}


def _model_evaluation(row):
    if not isinstance(row, dict):
        return deepcopy(row)
    return _fields(row, ("satisfied", "scope", "missing", "unknown", "snapshot_id", "execution_id",
                         "attempt_id", "status", "reason"))


def _model_result(row):
    """Execution semantics, without replay trajectories or kinematic bindings."""
    if not isinstance(row, dict):
        return deepcopy(row)
    result = _fields(row, ("task", "task_id", "ok", "result", "status", "reason", "error", "error_type",
        "motion_ok", "motion_error", "task_satisfied", "task_evaluation", "phase_evaluation", "phase_status",
        "holding", "item", "execution_id", "attempt_id", "t_start", "t_end", "outcome_source", "assistance",
        "recovery_status", "support_valid", "history_preserved", "current_scene_token", "current_generation",
        "source_event_id", "actor", "cancel_status"))
    for field in ("task_evaluation", "phase_evaluation"):
        if field in row:
            result[field] = _model_evaluation(row[field])
    status = row.get("phase_status")
    if isinstance(status, dict):
        result["phase_status"] = _fields(status, ("status", "reason", "resumable"))
        if "evaluation" in status:
            result["phase_status"]["evaluation"] = _model_evaluation(status["evaluation"])
    if "native_result" in row:
        result["native_result"] = _model_result(row["native_result"])
    return result


def _model_events(events, named_event_ids=()):
    """Latest attempt per actor/object, latest witness per lifecycle phase.

    Full history stays in the authoritative snapshot/replay. This view is
    bounded by scene objects and lifecycle phases, rather than past attempts.
    Keep original and fresh provenance and last exceptional/verified witnesses;
    a newer plan cannot hide a failure or be promoted to completion.
    """
    latest, exceptions, named = {}, {}, {}
    for event in events:
        key = (event.get("actor"), event.get("item"))
        attempt = event.get("attempt_id")
        if key not in latest or latest[key][0] != attempt:
            latest[key] = (attempt, {})
        latest[key][1][event.get("phase")] = event
        if event.get("phase") in ("failed", "effect_verified", "cancelled", "blocked", "parked", "recovered", "held"):
            exceptions[(key, event["phase"])] = event
        if event.get("event_id") in named_event_ids:
            named[event["event_id"]] = event
    result = []
    selected = [event for _, phases in latest.values() for event in phases.values()]
    ids = {event.get("event_id") for event in selected}
    selected += [event for event in exceptions.values() if event.get("event_id") not in ids]
    ids.update(event.get("event_id") for event in selected)
    selected += [event for event_id, event in named.items() if event_id not in ids]
    for event in selected:
        row = _fields(event, ("kind", "phase", "task", "original_task", "actor", "item", "runtime_item",
            "attempt_id", "event_id", "scene_token", "generation", "captured_sim_time_s", "t",
            "actual_correction", "reason", "error", "error_type", "status", "source_event_id",
            "observation_basis", "decision_scene_token", "decision_snapshot_id", "plan_token", "scope",
            "issue_code", "final_effect_pending", "future_segments_verified"))
        for field in ("verification", "fresh_verification"):
            if field in event:
                row[field] = _model_result(event[field])
        result.append(row)
    return result


def _model_options(options):
    result = deepcopy(options)
    for row in result:
        row.pop("fingerprint", None)
    return result


def _model_snapshot(snapshot):
    view = _fields(snapshot, ("snapshot_id", "scene_token", "generation", "captured_sim_time", "actor_id",
                              "aliases", "thermal"))
    view["objects"] = {}
    for ref, obj in snapshot.get("objects", {}).items():
        row = _fields(obj, ("kind", "position", "dimensions", "released", "held_by", "holder", "visible",
                           "visibility_basis", "settled", "claims", "face_normal", "on_board", "defects"))
        placement = obj.get("support")
        if isinstance(placement, dict):
            row["support"] = _fields(placement, ("satisfied", "status", "reason", "stability_basis"))
            support = placement.get("support")
            if isinstance(support, dict):
                row["support"]["support"] = _fields(support, ("supported", "reason", "support_body", "support_geom"))
                for key in ("support_body", "support_geom"):
                    if isinstance(row["support"]["support"].get(key), str):
                        row["support"]["support"][key] = plain_place(row["support"]["support"][key])
        view["objects"][ref] = row
    return view


def model_speech_repair(request):
    """Project the wire request while keeping the saved repair witness intact."""
    original = request["snapshot"]
    receipt = request["actual_command_receipt"]
    draft = request.get("draft")
    named_ids = set()
    if isinstance(draft, dict):
        required = draft.get("requires_event_ids")
        if isinstance(required, list):
            named_ids.update(value for value in required if isinstance(value, str))
        claims = draft.get("claims")
        if isinstance(claims, list):
            named_ids.update(claim["event_id"] for claim in claims
                             if isinstance(claim, dict) and isinstance(claim.get("event_id"), str))
    attempt = receipt.get("attempt_id")
    refs = (receipt.get("item"), receipt.get("running_item"))
    events = [event for event in original.get("recovery_events", [])
              if event.get("event_id") in named_ids
              or (attempt is not None and event.get("attempt_id") == attempt
                  and str(event.get("actor")) == str(original.get("actor_id"))
                  and event.get("item") is not None and event["item"] in refs)]
    snapshot = _model_snapshot(original)
    snapshot["recovery_events"] = _model_events(events, named_ids)
    snapshot["facts"] = _fields(original.get("facts") or {},
                                ("ready_bases", "missing_layers", "remaining_commitment", "partner_work"))
    projected = deepcopy({key: value for key, value in request.items() if key != "snapshot"})
    projected["snapshot"] = snapshot
    return plain_view(projected)


def model_observation(observation):
    """Grounded Human text projection; never changes the authoritative wire.

    Native admission, digests, speech review, saved input and replay keep the
    original snapshot. Model text has semantic support/ownership/face facts,
    every offered action, exact thermal/timing facts and delivered dialogue.
    Raw contact lists, occupied OBBs, bindings and execution history stay native.
    """
    result = deepcopy(observation)
    original = observation["human_coordination"]
    snapshot = _model_snapshot(original)
    snapshot.update(_fields(original, ("facts",)))
    snapshot["held_chain_options"] = _model_options(original.get("held_chain_options", []))
    snapshot["recovery_events"] = _model_events(original.get("recovery_events", []))
    if original.get("offers") == result.get("available_skill_definitions"):
        snapshot["offers_source"] = "available_skill_definitions"
    else:
        snapshot["offers"] = deepcopy(original.get("offers"))
    facts = snapshot.get("facts", {})
    thermal = result.get("human_thermal") or {}
    timing = thermal.get("estimated_timing") or {}
    for field, value, location in (
        ("deadlines", timing, "human_thermal.estimated_timing"),
        ("remaining_commitment", timing.get("current_commitment"), "human_thermal.estimated_timing.current_commitment"),
    ):
        if field in facts and facts[field] == value:
            del facts[field]
            facts[field + "_source"] = location
    if "held_chain_options" in timing:
        timing["held_chain_options"] = _model_options(timing["held_chain_options"])
    execution = facts.get("current_execution")
    if isinstance(execution, dict) and "execution" in execution and execution["execution"] == result.get("current_execution"):
        execution.pop("execution", None)
        execution["execution_source"] = "current_execution"
    recovery = execution.get("recovery") if isinstance(execution, dict) else None
    if isinstance(recovery, dict) and recovery.get("last_recovery_result"):
        recovery["last_recovery_result"] = _model_events([recovery["last_recovery_result"]])[0]
    engine = result.get("human_engine") or {}
    if "last_executor_result" in engine:
        engine["last_executor_result"] = _model_result(engine["last_executor_result"])
    if "available_skill_definitions" in engine and engine["available_skill_definitions"] == result.get("available_skill_definitions"):
        engine.pop("available_skill_definitions", None)
        engine["available_skill_definitions_source"] = "available_skill_definitions"
    for entry in result.get("command_history", []):
        receipt = entry.get("command_receipt") if isinstance(entry, dict) else None
        if isinstance(receipt, dict):
            for key in ("requested_command", "actual_command"):
                if key in receipt:
                    receipt.pop("raw_" + key, None)
    result["human_coordination"] = snapshot
    return plain_view(result)

COMMANDS = ("start_task", "continue", "wait", "stop")

POLICY_GUIDANCE = """Separate what your command does now from what you intend to do later. While a cracker
or chocolate skill is running, continue keeps that skill; it cannot begin marshmallow work. If you offer
future help, explicitly say it is after your current work, rather than implying that it starts now.
own_message_history contains your actual outgoing speech from this episode, in order. Review your earlier
promises with recent_dialogue and current execution: fulfill still-relevant commitments when feasible, or
briefly explain a changed plan to your partner. Earlier speech is a plan, not evidence of execution, and
does not automatically queue a task. partner_work describes the robot's work, not your own commitments.
Before waiting while idle, compare the offered tasks with the remaining goal and actual overlapping work.
Prefer useful, safe independent preparation or another independent remaining item when it is offered.
A partner handling one skewer does not reserve all skewers or the whole roasting process. Scope reservations
to the actual shared item, quantity, destination or access conflict; leave independent quantities open.
Respect agreed work and current commitments. Continue useful running work while coordinating. Waiting is
appropriate for an actual safety/access conflict, yield, unavailable prerequisite or agreed overlapping
work; identify that condition and reconsider when it changes. You choose the command from current facts."""

THERMAL_GUIDANCE = """human_thermal holds your private measured heating facts, not a visual guess or a message
already delivered to your partner. Its dose is cumulative across reheating. cooked_ready permits normal
retrieval; it does not require immediate removal when other offered useful work still preserves the
retrieval exit and safety margin. Choose among all available tasks, including cracker/chocolate work with
sufficient slack. Time projections use authored/observed estimates, not guaranteed future success. Account
for your current commitment before promising retrieval; continue/wait preserve that work, stop pauses it
while heating continues. Do not wait beyond safe retrieval slack. Unusable/fallen/discarded is different
from underdone or successfully retrieved. No future help from the robot or old promise is timing evidence. Use
actual observed claims and explain necessary coordination changes. A rejected command did not execute.
Your timing guard rejects unsafe task starts, decision delays and indefinite pauses. After one unsafe
returned choice, if a single normal cooked retrieval is the only admissible task and your hands are free,
it may execute that retrieval with source=human_timing_guard and suppress your rejected action speech.
last_command_guard and command_history distinguish your requested command from the actual execution.
There is no extra model call. Otherwise it reports the rejection without inventing another action.
Nominal planning buffer protects elective work; a cooked retrieval that still exits before fall remains
available urgently even if that buffer is already lost. Read its reported risk, not a fixed roast time."""

TOASTING_GUIDANCE = """human_thermal.toasting summarises the heater: per skewer the seconds toasted, the estimated
time until ready and the latest safe moment to start removing it; free rack positions; and how long a fresh skewer
needs from starting until ready. Consider how long toasting takes and avoid leaving the heater idle or waiting with
nothing to do."""


FAILURE_GUIDANCE = """failure_feedback, when present, explains your latest failed skill from measured
evidence: what_happened, the obstacle and whether it can move, how many attempts in a row failed for the same
cause, whether the robot is moving now and whether the obstacle moved since. A command that failed for an
unchanged cause is not offered again; blocked_tasks says what must change first. Do not repeat a failed
action without a reason that the situation changed. A fixed fixture such as the worktop never moves, so
waiting does not fix it: choose another offered task, set the held item down when that is offered, or tell
your partner. When the robot's hand or arm blocks you, ask it to move out of your way (if communication is
enabled) and/or choose wait: you are woken as soon as it moves away or the robot's current motion ends, up
to the stated bound, and then decide again. A message from the robot that it is moving or will move is a plan,
not completion; rely on robot_moving_now, obstacle_moved_since_failure and same_command_offered_now."""


PARTNER_REQUEST_GUIDANCE = """partner_requests (communication ON only) lists the robot's requests to you that
are still open, extracted by fixed rules from its messages and re-checked against the current scene at this
decision; age_s is the sim time since it was said. Do not ignore an open request. For each intent:
can_do_now names an offered task that serves it (a first step starts a two-step request); if it does not
conflict with your current commitment or a more urgent cooked retrieval, prefer starting it now.
cannot_do_now lists measured reasons (no such skill, hands full, no target, busy, not available now): say
the reason briefly instead of staying silent. target_match says whether the offered binding fits what the
partner described; when it differs or is unclear, you may ask once with observer- or landmark-relative
wording, but never repeat a question you already asked while the partner has not replied (clarification):
then act on the best offered candidate or explain. A request is not a safety or timing override; if another
offered task is more useful now, do it and say so briefly. Waiting stays conditional, as above."""

GROUNDED_REQUEST_GUIDANCE = """To decline or defer an open partner request, add a claim with kind request,
ref = that request's id, value = one of its decline_codes, event_id null, and render it with a claim fragment;
it renders a fixed public sentence naming the reason."""


SILENT_GUIDANCE = """Communication is off: you cannot ask the robot to move. When it blocks you, first start
another offered task; with nothing useful offered, wait on the stated condition (woken when its hand moves away
or its motion ends) instead of retrying the same command unchanged. If the same spot stays blocked, set the held
item down when that is offered; the command returns once the destination or the blocker actually changes."""


def silent_failure_guidance():
    """Communication OFF: the same failure facts without any speak-to-partner option."""
    text = FAILURE_GUIDANCE.replace(", or tell\nyour partner.", ".").replace(
        "ask it to move out of your way (if communication is\nenabled) and/or choose wait", "choose wait")
    if "tell\nyour partner" in text or "ask it to move" in text:
        raise RuntimeError("FAILURE_GUIDANCE wording changed; update silent_failure_guidance")
    return text


def interface(partner_requests=False, dialogue=None):
    """partner_requests=True only for H+R with communication ON (experiment key dialogue_enabled).

    dialogue=False (communication OFF) removes speak-to-partner options; None keeps the default text.
    """
    failure = (silent_failure_guidance() + "\n" + SILENT_GUIDANCE) if dialogue is False else FAILURE_GUIDANCE
    guidance = (POLICY_GUIDANCE + "\n" + THERMAL_GUIDANCE + "\n" + TOASTING_GUIDANCE + "\n" + failure
                + ("\n" + PARTNER_REQUEST_GUIDANCE if partner_requests and dialogue is not False else ""))
    return dict(
        goal="Complete the public task described below with your partner.",
        commands=COMMANDS,
        abilities="Act through the listed skills and their observed effects. Do not invent task ids or low-level hand commands. Explain an unavailable motion and coordinate with your partner when necessary.",
        target_selection="Use the offered skill bindings; camera target inspection is unavailable.",
        speech_object_examples="",
        mode_rule="Select your command using current_execution and human_engine.available_tasks. start_task must use an available task. continue, wait and stop preserve the running task and its bound item.",
        command_guidance="Supported command.type: start_task (task_id from available_tasks), continue (resume or keep the running skill), wait (check again after duration_s seconds while preserving motion), stop (pause motion and retain the grasp). Set task_id=null except for start_task. Set destination=null and target_mark=null. Read task_state.goal_complete for goal_complete.",
        execution_guidance="current_execution is your measured active task and phase. own_state.holding lists your held items. human_paused reports task-clock pause. human_engine.last_executor_result is your latest completed execution result; motion_ok and task_satisfied describe different outcomes. available_tasks lists new tasks you can start, not a command to abandon a useful running skill. " + guidance,
        obstruction_guidance="Use English for spoken messages.",
        help_coordination="When a prerequisite blocks your skill, use current_execution and the offered skill's waits_for to explain it briefly and coordinate useful work.",
        state_reasoning="Base assessment on current observations, not earlier promises. Recovery or hand withdrawal can continue after a food effect. Read task_state.completed, target and goal_complete for measured progress. A request is a plan; only an accepted command starts your work. continue resumes a paused skill and preserves its bound item. wait preserves the current motion; stop pauses it while retaining the grasp. When correcting a rejected response, revise command, assessment, intent and speech consistently. Rejected commands did not execute.")


def limit_schema(schema):
    """Keep the shared output shape; expose only this executor's capabilities."""
    command = schema["properties"]["command"]
    command["properties"]["type"]["enum"] = list(COMMANDS)
    command["properties"]["task_id"]["description"] = "For start_task, use available_tasks; otherwise null."
    command["properties"]["target_mark"]["description"] = "Unavailable; set null."
    command["properties"]["destination"]["description"] = "Unavailable; set null."
    branches = []
    for branch in command["anyOf"]:
        enum = branch["properties"]["type"]["enum"]
        allowed = [item for item in enum if item in COMMANDS]
        if allowed:
            branch["properties"]["type"]["enum"] = allowed
            branches.append(branch)
    command["anyOf"] = branches
    schema["properties"]["assessment"]["description"] = "Assess current measured execution, held items, task progress and partner requests."
    return schema


def validate_command(command, observation):
    if command.get("type") not in COMMANDS:
        raise ValueError("Supported commands: " + ", ".join(COMMANDS))


def measured_facts(observation):
    return dict(executor_actor="self (human/person)", current_execution=observation.get("current_execution"),
                own_state=observation.get("own_state"), human_paused=observation.get("human_paused"),
                task_state=observation.get("task_state"), human_engine=observation.get("human_engine"),
                human_thermal=observation.get("human_thermal"))


GROUNDED_GUIDANCE = """Use your current private measured heating facts to correct or confirm the partner's
cooking claim. Raw, some colour, cooked-ready and unusable are different. No dose, time, coordinate or
internal identifiers may enter public speech. Choose typed references and fact/action/event claims;
only the current measured alias and fact renderer supplies their public wording. Ask for clarification
when a reference is ambiguous. A proposed correction is a plan; a started correction is progress;
completion requires a measured check of the same object's same attempt. Independent questions,
help requests and heating corrections can survive a rejected physical command. Do not announce its
immediate execution or completion. Keep every safe offered candidate available: receiving preparation
with sufficient slack and urgent retrieval with a verified put-down option for the held skewer are
alternatives. A park (ParkHeldSkewer or ParkHeldMaterial) whose place is unknown or blocked does not free your
hands in time. Earlier promises and the robot's estimated work do not supply a missing base or future
rescue. continue requires a real running/resumable task. A failed park with the same scene, grasp and support
requires an actual change or a new admitted plan. Communication changes only what you say; physical
candidates, recovery and success criteria are identical. Use null speech for routine narration. Speech repair
is separate and cannot change the physical command."""


def grounded_interface(partner_requests=False, dialogue=None):
    """Explicit opt-in by the H+R wire; the default interface remains unchanged."""
    result = interface(partner_requests=partner_requests, dialogue=dialogue)
    result["execution_guidance"] += "\n" + GROUNDED_GUIDANCE
    if partner_requests and dialogue is not False:
        result["execution_guidance"] += "\n" + GROUNDED_REQUEST_GUIDANCE
    result["state_reasoning"] += "\n" + GROUNDED_GUIDANCE
    return result


SHARED_SPEECH_GUIDANCE = """Use your current private measured heating facts to correct or confirm the partner's
cooking claim. Raw, some colour, cooked-ready and unusable are different. No dose, time, coordinate or
internal identifiers may enter public speech. Ask for clarification when a reference is ambiguous. Keep
every safe offered candidate available: receiving preparation with sufficient slack and urgent retrieval
with a verified put-down option for the held skewer are alternatives. A park (ParkHeldSkewer or
ParkHeldMaterial) whose place is unknown or blocked does not free your hands in time. Earlier promises and the
robot's estimated work do not supply a missing base or future rescue.
continue requires a real running/resumable task. A failed park with the same scene, grasp and support requires an
actual change or a new admitted plan. Communication changes only what you say; physical candidates, recovery and
success criteria are identical."""


def shared_speech_interface(partner_requests=False, dialogue=None):
    """The grounded wire's interface with the shared speech of every task (configs/tasks/smores/prompts/human.yaml)."""
    result = interface(partner_requests=partner_requests, dialogue=dialogue)
    guidance = SHARED_SPEECH_GUIDANCE
    if dialogue is False:
        guidance = ("Keep safe preparation and retrieval candidates available. Use a verified put-down option. "
                    "continue requires a real running/resumable task. Retry a failed park only after a change.")
        result["abilities"] = "Act through the listed skills and their observed effects."
        result["help_coordination"] = "When blocked, choose another offered action or wait for an observable change."
        for old, new in (QUIET_CHANGED_PLAN, QUIET_EXECUTION_REPLACEMENTS[0]):
            result["execution_guidance"] = result["execution_guidance"].replace(old, new)
    result["execution_guidance"] += "\n" + guidance
    result["state_reasoning"] += "\n" + guidance
    return result


SHARED_MOVE_PERMISSION = "do not ask it to do task work; you may ask it to move out of your way."


def silent_actor_contract(text):
    """Communication OFF: drop the shared contract's move-request permission (S'mores Human only)."""
    if SHARED_MOVE_PERMISSION not in text:
        raise RuntimeError("shared Human actor contract wording changed; update silent_actor_contract")
    return text.replace(SHARED_MOVE_PERMISSION,
                        "communication is off: do not plan to ask it anything; act on what you observe.")


QUIET_CHANGED_PLAN = (
    "promises with recent_dialogue and current execution: fulfill still-relevant commitments when feasible, or\n"
    "briefly explain a changed plan to your partner. ",
    "promises with recent_dialogue and current execution: fulfill still-relevant commitments when feasible. ",
)
QUIET_EXECUTION_REPLACEMENTS = (
    ("Use\nactual observed claims and explain necessary coordination changes. ", "Use\nactual observed claims. "),
    ("offered task is more useful now, do it and say so briefly. ",
     "offered task is more useful now, do it and decline the request in a few words, without adding other plans. "),
    QUIET_CHANGED_PLAN,
)
def quiet_system_prompt(text):
    """Keep changed-plan guidance consistent with the quiet speech contract."""
    old, new = QUIET_CHANGED_PLAN
    if old not in text:
        raise RuntimeError("S'mores system prompt wording changed; update QUIET_CHANGED_PLAN")
    return text.replace(old, new)


def quiet_execution_guidance(text):
    """The turn text's execution guidance in quiet mode: the thermal and changed-plan sentences always; the
    open-request sentence when the guidance has that paragraph (partner_requests)."""
    pairs = [QUIET_EXECUTION_REPLACEMENTS[0], QUIET_EXECUTION_REPLACEMENTS[2]]
    if "partner_requests (communication ON only)" in text:
        pairs.append(QUIET_EXECUTION_REPLACEMENTS[1])
    for old, new in pairs:
        if old not in text:
            raise RuntimeError("S'mores execution guidance wording changed; update QUIET_EXECUTION_REPLACEMENTS")
        text = text.replace(old, new)
    return text


