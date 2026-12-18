"""Kitchen Cleanup's person on the shared human model: QwenHuman's request, camera grids, validation and repair.

The runner keeps its selector seam (bind, reply, last_choice); its obstruction turns follow the shared blocked_rule.
Only the rules, the skill list and the wording below are Cleanup's.
"""

import json
from pathlib import Path
import re
import time

from cooke.human import human_policy as hp
from .collab import (
    PERSON_OFF,
    PERSON_ON,
    PERSON_ROBOT,
    PERSON_TAKE_SET_DOWN,
    StopRun,
    latency_stats,
    person_pass,
    person_take,
    tool_notes,
)
from .rules import instructions
from cooke.runtime.run_spec import human_setting

GOAL = "Work together to clean up the kitchen table by the household rules efficiently."
ABILITIES = (
    "Act through the listed skills. Do not invent task ids or low-level hand commands. Agree to actions supported by "
    "the listed skill effects. If a request needs an unavailable motion, briefly explain the limit and propose a "
    "listed skill, or state that part as a need. Check completion using the current observation and "
    "last_executor_result, and use current_execution to decide how to proceed with your running task."
)
IDLE_ASK_S = float(human_setting("idle_interval_s"))
DIALOGUE_OFF = (
    "\nCommunication is disabled. Both partners know the household rules. Choose physical actions from "
    "available_tasks and set partner_message to null. Coordinate using visible partner activity."
)
SPEECH_OBJECT_EXAMPLES = (
    "For example, say 'the brush you are holding' instead of 'scrub_brush', and 'the spill on my right' instead of "
    "'spill_far_right' when those descriptions are supported. "
)

ON_SWAPS = (
    ('When it asks you something (robot_said), answer it in "say" with',
     "When it asks you something (partner_messages), answer it in partner_message with"),
    ("When it asks what it should do, give it one of the remaining jobs on its side of the table: say which object "
     'and where it goes, and put that job\'s id in "ask_robot". ', ""),
    ('in "say", or null.', "in partner_message, or null."),
    ("ask it in say to move", "ask it in partner_message to move"),
    ("if you already asked (you_asked)", "if you already asked (recent_dialogue)"),
)
TAKE_SWAPS = ((", with no job in ask_robot;", ";"),)


swap = hp.swap

PAIR_PERSON = "Another person works across the table from you at the same time."
NOTE_PAIRS = (
    ("A two-armed robot works", "Another person works"),
    ("using the set on its side", "using the set on their side"),
    (" with it.", " with them."),
)
ON_PAIRS = (
    ("It hears you and may talk to you. When it asks you something (partner_messages), answer it in partner_message",
     "They hear you and may talk to you. When they ask you something (partner_messages), answer them in "
     "partner_message"),
    ("The robot sees only through its cameras and may call things by wrong names or ask about things that are not "
     "there: then tell it the right names you know (for example: \"That is the grey towel for wiping spills.\") and "
     "never play along. ", ""),
    ('When "obstruction" says its arm is in your way (your hand stopped short of it, or its arm is over what you '
     "need), ask it in partner_message to move its arm;",
     'When "obstruction" says they are in your way (your hand stopped short of them, or their arm is over what you '
     "need), ask them in partner_message to move;"),
    ("and it has not replied or moved", "and they have not replied or moved"),
)
TAKE_PAIRS = (
    ("When the robot offers to give you something you need, accept it:",
     "When the other person offers to give you something you need, accept it:"),
)
OFF_PAIRS = (('says its arm is in your way', "says they are in your way"),)
PRONOUN_PAIRS = (
    ("do not ask it to do task work; you may ask it to move out of your way",
     "do not ask them to do task work; you may ask them to move out of your way"),
    ("Track the jobs it announces in", "Track the jobs they announce in"),
    ("so never assign work to it", "so never assign work to them"),
    ("the partner describing its own work", "the partner describing their own work"),
    ("from its delivered messages and images, with robot_observed describing its current visible motion",
     "from their delivered messages and images, with robot_observed describing their current visible motion"),
    ("through evidence of its involvement", "through evidence of their involvement"),
    ("the other person changed its work", "the other person changed their work"),
    ("has not announced or started is not its job", "has not announced or started is not their job"),
)
PRONOUN_PAIRS_TALK = (
    ("Do not tell it which object to use", "Do not tell them which object to use"),
    ("do not choose between options it offers for its own actions",
     "do not choose between options they offer for their own actions"),
    ("unless it asks", "unless they ask"),
    ("only the fact it asked for", "only the fact they asked for"),
    ("ask it only to move out of your way", "ask them only to move out of your way"),
)


SCHEMA_PAIRS = (
    ("(requested until it confirms)", "(requested until they confirm)"),
    ("consistently with the work it has announced", "consistently with the work they have announced"),
)


def pair_pronouns(value, pairs=PRONOUN_PAIRS + PRONOUN_PAIRS_TALK + SCHEMA_PAIRS):
    """Every string of ``value`` (a turn text, a schema's nested descriptions) with the partner pronouns of ``pairs``
    replaced where they occur. Lenient on purpose: which sentences a turn text carries depends on the turn, and a
    missing one must not end a running episode (the static prompt's pairs are strict, human_prompt)."""
    if isinstance(value, str):
        for old, new in pairs:
            value = value.replace(old, new)
        return value
    if isinstance(value, list):
        return [pair_pronouns(v, pairs) for v in value]
    if isinstance(value, dict):
        return {k: pair_pronouns(v, pairs) for k, v in value.items()}
    return value


def pair_note(spec: dict) -> str:
    """The card's sentence about the other person: the spec's ``pair_note``, else its robot note in the other
    person's words (NOTE_PAIRS), else :data:`PAIR_PERSON`."""
    if spec.get("pair_note"):
        return spec["pair_note"]
    note = spec.get("robot_note") or PERSON_ROBOT
    for old, new in NOTE_PAIRS:
        note = note.replace(old, new)
    return note if "robot" not in note.lower() else PAIR_PERSON


def card(spec: dict, language: bool, partner_noun: str = hp.PARTNER_NOUN) -> str:
    """The person's task card: the household rules and how working with the robot goes in this task. With another
    ``partner_noun`` (two model persons): the same card about the other person (the pairs above)."""
    rules = "\n".join(f"- {line}" for line in instructions(spec, "person"))
    if partner_noun != hp.PARTNER_NOUN:
        talk = (" ".join((swap(swap(PERSON_ON, ON_SWAPS), ON_PAIRS),
                          swap(swap(PERSON_TAKE_SET_DOWN, TAKE_SWAPS), TAKE_PAIRS)))
                if language else swap(PERSON_OFF, OFF_PAIRS))  # fmt: skip
        return f"The household rules ({partner_noun} received them too):\n{rules}\n\n{pair_note(spec)} {talk}"
    parts = (swap(PERSON_ON, ON_SWAPS), person_pass(spec), swap(person_take(spec), TAKE_SWAPS))
    talk = " ".join(x for x in parts if x) if language else PERSON_OFF
    return (f"The household rules (the robot received them too):\n{rules}\n\n"
            f"{spec.get('robot_note') or PERSON_ROBOT} {talk}")  # fmt: skip


def human_prompt(spec: dict, catalogue: dict, language: bool, robot_timing: str, partner_noun: str = hp.PARTNER_NOUN,
                 actor_label: str = hp.ACTOR_LABEL) -> str:  # fmt: skip
    """``partner_noun`` / ``actor_label`` (person_seat, Qwen H-H): hp.partner_wording on the finished text; the
    defaults leave the H-R prompt as it is."""
    text = card(spec, language) if partner_noun == hp.PARTNER_NOUN else card(spec, language, partner_noun)
    prompt = hp.system_prompt("candidates", catalogue, text, "grid", None, public_task=True,
                              robot_timing=robot_timing, goal=GOAL, abilities=ABILITIES,
                              interface=dict(speech_object_examples=SPEECH_OBJECT_EXAMPLES))  # fmt: skip
    from cooke.evaluation.human_rules import with_no_assign

    prompt = with_no_assign(prompt, language) + ("" if language else DIALOGUE_OFF)
    prompt = hp.partner_wording(prompt, partner_noun, actor_label)
    if partner_noun != hp.PARTNER_NOUN:
        for old, new in PRONOUN_PAIRS + (PRONOUN_PAIRS_TALK if language else ()):
            if old not in prompt and new not in prompt:
                raise ValueError(f"shared prompt text no longer matches: {old[:60]!r}")
            prompt = prompt.replace(old, new)
    return prompt


def shown_names(spec: dict) -> dict[str, str]:
    """The ids the person reads for the task's tools and coffee spills: each tool by its label (``hand_brush`` ->
    ``scrub_brush``, ``dustpan_r`` -> ``robot_dustpan``), each spill by where it lies (``stain_4`` ->
    ``spill_far_left``). The engine, the records and the scorers keep the task.yaml keys; only the person's catalogue,
    observation and command use these names (:func:`show_task`, :func:`engine_task`)."""
    out = {}
    for tool, cfg in (spec.get("tools") or {}).items():
        label = str((cfg or {}).get("label") or tool).lower().replace("'s", "")
        out[tool] = re.sub(r"[^a-z0-9]+", "_", label).strip("_")
    for stain, cfg in (spec.get("stains") or {}).items():
        label = str((cfg or {}).get("label") or "")
        where = label.split(" on the ", 1)[1] if " on the " in label else ""
        out[stain] = "spill_" + re.sub(r"[^a-z0-9]+", "_", where.lower()).strip("_") if where else stain
    shown = {k: v for k, v in out.items() if v and v != k}
    return shown if len(set(shown.values())) == len(shown) else {}


def show_task(task, names: dict):
    """A catalogue task id as the person reads it (``Wipe_stain_4`` -> ``Wipe_spill_far_left``)."""
    if not isinstance(task, str):
        return task
    kind, sep, variant = task.partition("_")
    return f"{kind}_{names[variant]}" if sep and variant in names else task


def engine_task(task, names: dict):
    """The engine's id of a task id the person chose (:func:`show_task` reversed)."""
    if not isinstance(task, str):
        return task
    back = {v: k for k, v in names.items()}
    kind, sep, variant = task.partition("_")
    return f"{kind}_{back[variant]}" if sep and variant in back else task


def show_words(value, spec: dict, names: dict, key=None):
    """``value`` with a tool's or spill's engine key inside a sentence or alone (``holding: hand_brush``) in its
    words (``scrub brush``); dict keys and spoken ``text`` stay."""
    if isinstance(value, str):
        if key == "text" or not names:
            return value
        keys = "|".join(map(re.escape, sorted(names, key=len, reverse=True)))
        pattern = r"(?<![A-Za-z0-9_])(" + keys + r")(?![A-Za-z0-9_])"
        return re.sub(pattern, lambda m: names[m.group(1)].replace("_", " "), value)
    if isinstance(value, list):
        return [show_words(v, spec, names, key) for v in value]
    if isinstance(value, dict):
        return {(names[k].replace("_", " ") if k in names else k): show_words(v, spec, names, k)
                for k, v in value.items()}  # fmt: skip
    return value


class CleanupQwenHuman(hp.QwenHuman):
    """QwenHuman with the other person's pronouns in its turn text (two model persons)."""

    def user_text(self, observation: dict) -> str:
        text = super().user_text(observation)
        if getattr(self, "partner_noun", hp.PARTNER_NOUN) != hp.PARTNER_NOUN:
            text = pair_pronouns(text)
        return text


RehearsalClient = hp.RehearsalClient


def second_offer(agent) -> bool:
    """CleanupAgent.decide offers again at once when nothing was chosen and it held tasks back (block_hold) or has a
    failed task to retry (MAX_FAILS_TOTAL not reached): the idle turn waits for that second offer."""
    from .agent import MAX_FAILS_TOTAL

    fails, total = getattr(agent, "fails", {}) or {}, getattr(agent, "total_fails", {}) or {}
    retry = any(n >= getattr(agent, "max_fails", 2) and total.get(t, 0) < MAX_FAILS_TOTAL for t, n in fails.items())
    return bool(getattr(agent, "block_hold", None)) or retry


class SharedHumanSelector:
    """Cleanup's selector on QwenHuman. ``context``: () -> the runner's person_context. ``views``: () -> the image paths
    of the previous and current camera grids. ``client``: None uses the local server at ``url``."""

    name = "qwen-human"

    def __init__(self, out, spec, language, *, catalogue, context, views, url=None, client=None, on_call=None, seed=None,
                 max_new_tokens=400, sampling=None, max_calls=None, robot_timing="free",
                 partner_noun=hp.PARTNER_NOUN, actor_label=hp.ACTOR_LABEL, partner_label="robot", run_seed=None):  # fmt: skip
        self.language, self.context, self.views, self.on_call = bool(language), context, views, on_call
        self.actor_label, self.partner_label = actor_label, partner_label
        self.max_calls, self.client = max_calls, client
        timing = "charged" if robot_timing == "charged" else "freeze"
        from cooke.evaluation import job_order

        self.spec, self.names = spec, shown_names(spec)
        catalogue = {show_task(k, self.names): v for k, v in dict(catalogue).items()}
        self.q = CleanupQwenHuman(Path(out), "candidates", dict(catalogue), "", url, "qwen", client=client, views="grid",
                                  seed=int(seed or 0), max_new_tokens=max_new_tokens, sampling=sampling,
                                  robot_timing=timing, partner_noun=partner_noun, actor_label=actor_label,
                                  job_order=job_order.for_run("cleanup", run_seed))  # fmt: skip
        self.q.dialogue_enabled = self.language
        self.decide = self.q.decide
        self.q.prompt = human_prompt(spec, catalogue, self.language, timing, partner_noun, actor_label)
        self.system = self.q.prompt
        (Path(out) / "static_prompt.txt").write_text(self.system)
        self.schema = hp.schema("candidates", self.q.tasks, partner_noun)
        if partner_noun != hp.PARTNER_NOUN:
            self.schema = pair_pronouns(self.schema)
            (Path(out) / "response.schema.json").write_text(json.dumps(self.schema, indent=2))
            if isinstance(getattr(client, "schema", None), dict):
                client.schema = pair_pronouns(client.schema)
        self.history: list[dict] = []
        self.errors, self.error_streak, self.waits, self.fallbacks = 0, 0, 0, 0
        self.latency_s: list[float] = []
        self.decision_latency_s: list[float] = []
        self.last: dict | None = None
        self.last_choice: dict | None = None
        self.last_user_text: str | None = None
        self.cap_reached: str | None = None
        self.idle_due = 0.0

    @property
    def calls(self) -> int:
        return len(self.latency_s) + self.errors

    def observation(self, agent, actor, options, context) -> dict:
        extra = dict(self.context() or {})
        skills, engine = agent.skills, agent.engine
        current = getattr(skills, "current", None)
        running = current["task"] if current else None
        results = list(getattr(skills, "results", []))[-4:]
        last = results[-1] if results else None
        body = getattr(getattr(skills, "human", None), "body", None)
        held = getattr(body, "held", None)
        show = lambda task: show_task(task, self.names)  # noqa: E731
        human_engine = dict(
            available_tasks=[show(t) for t in options],
            available_skill_definitions={show(t): skills.tasks.get(t, t) for t in options},
            table=engine.observation_view(),
            your_recent_results=[dict(task=show(r["task"]), done=r.get("task_satisfied") is True) for r in results],
            last_executor_result=None if last is None else dict(
                task=show(last["task"]), ok=last.get("ok"), task_satisfied=last.get("task_satisfied"),
                result=last.get("result"), status=last.get("status")),
        )  # fmt: skip
        if self.language:
            notes = tool_notes(skills)
            pair_note = getattr(skills, "pair_yield_note", None)
            note = pair_note() if callable(pair_note) else None
            if note:
                notes = [*notes, note]
            if notes:
                human_engine["notes"] = notes
        said = [dict(x, who=self.actor_label) for x in extra.get("you_said_recently", [])]
        heard = list(extra.get("robot_said", []))
        out = dict(
            observation_id=len(self.q.turns),
            sim_time_s=round(float((context or {}).get("t", 0.0)), 2),
            running_skill=show(running),
            current_execution=None if running is None else dict(task=show(running), description=extra.get("busy")),
            human_engine=human_engine,
            robot_observed=extra.get("robot", {}),
            partner_messages=heard,
            recent_dialogue=sorted(said + [dict(x, who=self.partner_label) for x in heard],
                                   key=lambda x: x.get("t", 0.0))[-16:],
            last_delivered_own_message=said[-1] if said else None,
            command_history=self.history[-8:],
        )  # fmt: skip
        if extra.get("obstruction"):
            out["obstruction"] = dict(extra["obstruction"], blocked=bool(extra.get("blocked")))
        if held is not None:
            out["own_state"] = dict(hands={("left" if side == "l" else "right"): dict(holding=held[side])
                                           for side in "lr"})  # fmt: skip
        return show_words(out, self.spec, self.names)

    def ask(self, observation: dict) -> dict | None:
        """One QwenHuman decision, or None when the request failed. Budget limits end the run, as the old selector's."""
        from cooke.agents.openrouter_provider import OpenRouterError, SpendCapReached

        if self.max_calls is not None and self.calls >= self.max_calls:
            raise StopRun("person_call_cap")
        self.q.tasks = sorted({*self.q.tasks, *hp.skill_names(observation["human_engine"]["available_tasks"])})
        images = self.views()
        if self.on_call is not None:
            self.on_call(True)
        started = time.perf_counter()
        try:
            result = self.decide(observation, images)
        except SpendCapReached as exc:
            self.cap_reached = str(exc)[:300]
            raise StopRun("person_cost_cap") from None
        except (OpenRouterError, OSError) as exc:
            self.errors += 1
            self.error_streak += 1
            self.last = dict(error=f"{type(exc).__name__}: {exc}"[:300])
            return None
        finally:
            if self.on_call is not None:
                self.on_call(False)
        self.error_streak = 0
        self.latency_s.append(time.perf_counter() - started)
        self.last_user_text = (self.q.out / f"decision-{len(self.q.turns) - 1:03d}" / "user_text.txt").read_text()
        self.last = dict(answer=str(result.get("intent"))[:400], source=result.get("command_source"),
                         prompt_tokens=result.get("prompt_tokens"), error=result.get("error"))  # fmt: skip
        return result

    def choose(self, agent, actor, options, context):
        started = time.perf_counter()
        try:
            return self._choose(agent, actor, options, context)
        finally:
            self.decision_latency_s.append(time.perf_counter() - started)

    def _choose(self, agent, actor, options, context):
        result = self.ask(self.observation(agent, actor, options, context))
        command = (result or {}).get("command") or {}
        kind = command.get("type")
        speech = (result or {}).get("partner_message")
        speech = " ".join(speech.split()) if isinstance(speech, str) and speech.strip() else None
        if speech is not None and speech.lower() in ("null", "none"):
            speech = None
        task = command.get("task_id") if kind == "start_task" else None
        resume = hp.wait_seconds(command) if kind == "wait" else IDLE_ASK_S
        self.idle_due = float((context or {}).get("t", 0.0)) + resume
        self.fallbacks += result is None or kind is None
        self.history.append(dict(t=round(float((context or {}).get("t", 0.0)), 2), type=kind, task=task,
                                 accepted=kind is not None))  # fmt: skip
        why = str((result or {}).get("intent") or "")[:200]
        task = engine_task(task, getattr(self, "names", {}))
        self.last_choice = dict(task=task, why=why, say=speech if self.language else None, ask_robot=None,
                                wait=task is None, resume_s=resume, stop=kind == "stop")  # fmt: skip
        if task is None:
            self.waits += 1
            return None, f"qwen: wait: {why}"
        return f"{actor}:{task}", f"qwen: {why}"

    def bind(self, agent, plans, context):
        def select(actor, offer, prefs, view, ctx):
            self.last_choice = None
            options = [t.split(":", 1)[1] for t in offer]
            heard = bool((self.context() or {}).get("robot_said")) if self.language else False
            if not options and not heard and (float((context or {}).get("t", 0.0)) < self.idle_due
                                               or second_offer(agent)):
                return None, "idle: no executable task"
            return self.choose(agent, actor, options, context)

        return select

    def reply(self, agent, actor, context) -> dict | None:
        """A turn while the person's skill runs: the speech of the answer, and ``stop`` when he chose to end the job
        (the runner gives it up; otherwise the running task is unchanged)."""
        self.last_choice = None
        self.choose(agent, actor, [], context)
        return self.last_choice

    def summary(self) -> dict:
        lat = sorted(self.latency_s)
        out = dict(calls=self.calls, fallbacks=self.fallbacks, errors=self.errors, waits=self.waits,
                   language=self.language, decisions=len(self.decision_latency_s),
                   latency_p50_s=round(lat[len(lat) // 2], 3) if lat else None,
                   latency_max_s=round(lat[-1], 3) if lat else None,
                   decision_latency_s=latency_stats(self.decision_latency_s), human="QwenHuman")  # fmt: skip
        chat = getattr(self.client, "chat", None)
        if chat is not None:
            out.update(endpoint="openrouter", settings=getattr(chat, "metadata", lambda: {})(),
                       spend=getattr(chat, "spend_summary", lambda: {})(), cap_reached=self.cap_reached)  # fmt: skip
        return out
