"""``molmoact2+planner``: VLA + planner, exactly as ``molmoact2+astra``, with the person's Qwen as the planner and the
State Engine's task-state summary as an extra input (the simpler design).

The planner (:class:`SeatBrainPlanner`, the provider of model_robot_vla.VlaAgentControl) is Qwen 3.5 27B with the
person's model settings (settings.yaml ``human``: model, reasoning, token limit, sampling, provider pins), on its own
spend cap (settings.yaml ``agents.molmoact2+planner.cost_usd``). Everything else is molmoact2+astra's:

- the same system text (VlaAgentControl.instructions: the robot interface + the task's policy instructions, the same
  task description and shared rules the agent conditions get) and the same tool description;
- the same observation each turn (the control's own observation text: instruction, robot state, cameras' calibration,
  events: the VLA's outcome, the person's lines in talk modes) with the three robot camera images;
- the same output: the instruct_vla tool schema the control passes (``text`` + ``duration_s``, a null text holds the
  arms; ``say`` with communication on), answered as one JSON object (Qwen's structured output, as the person's);
- the same slice rule (a guard hold ends the slice), call cap, hold and timing (latency-aware: the planner's real
  thinking time is charged, as every agent's).

The one addition: ``STATE ENGINE SUMMARY``, the task's measured progress from the robot's side (what is done, what is
left, who holds what), the same kind of engine summary the person's prompt carries (privileged task state: the person
gets it too). A task's :class:`TaskSummary` builds it from the runner's engine (no option menu, no seat rules). The
planner is stateless per call, as the person's Qwen: its turn text carries the previous turns' events and its own
previous answers (the last HISTORY_TURNS).

Records: ``<robot run>/planner_decisions.jsonl`` (turn text, answer, cost), ``planner_system_prompt.txt``,
``planner_frames/``; the cost sits in the decision rows' meta (robot spend in spend.py, apart from the person's
records). ``SeatBrainPlanner(standin=True)`` answers with fixed sentences and makes no call (tests).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

HISTORY_TURNS = 12
ANSWER_NOTE = (
    "Answer with one JSON object matching the response format: tool (instruct_vla), instruct_vla (text, duration_s, "
    "note)"
)
SUMMARY_NOTE = (
    "STATE ENGINE SUMMARY: the simulator's measured task state from your side (what is done, what is left, who holds "
    "what). It is exact; the cameras may be ambiguous."
)


def words(name) -> str:
    """'prop_cracker_r_3' -> 'cracker', 'pickle_bowl3_4' -> 'pickle', 'small_plate_1' -> 'small plate'."""
    if not name:
        return "object"
    base = re.sub(r"^prop_", "", str(name))
    base = re.sub(r"(_bowl\d+)?(_[rh])?(_\d+)*$", "", base)
    base = re.sub(r"^(robot|human)_", "", base)
    base = re.sub(r"_(bottom|top|\d+)$", "", base)
    return base.replace("_", " ")


def holder_word(holder) -> str | None:
    """An engine holder (("robot", side), ("person", hand), a label) in the robot's words."""
    who = holder[0] if isinstance(holder, (list, tuple)) and holder else holder
    if not who:
        return None
    who = str(who)
    return "you (the robot)" if who.startswith(("robot", "external_robot")) else "the person"


def held_by(holders: dict) -> dict:
    out = {}
    for name, holder in (holders or {}).items():
        who = holder_word(holder)
        if who:
            out.setdefault(who, []).append(str(name).removeprefix("prop_"))
    return {k: sorted(v) for k, v in out.items()}


class TaskSummary:
    """The State Engine's task-state summary for the robot's turn text."""

    task = ""

    def summary(self) -> dict:
        raise NotImplementedError


class _ProgressSummary(TaskSummary):
    """Sandwich and Canapé (state_base engines): the person's own progress fields (human_engine completed_steps /
    remaining_steps / ingredient_quantities, from engine.item_progress) and who holds what."""

    def __init__(self, engine, profile):
        self.engine, self.profile = engine, profile

    def summary(self):
        snapshot = self.engine.snapshot()
        detail = self.engine.item_progress(self.profile, snapshot=snapshot)
        steps = detail.get("steps", {})
        out = dict(completed_steps=[k for k, r in steps.items() if r.get("done")],
                   remaining_steps=[k for k, r in steps.items() if r.get("needed", True) and not r.get("done")],
                   ingredient_quantities=detail.get("quantities"),
                   held=held_by(snapshot.observed.get("holders") or {}))  # fmt: skip
        return out


class SandwichSummary(_ProgressSummary):
    task = "sandwich"

    def summary(self):
        out = super().summary()
        state = self.engine.state or {}
        out["sandwich"] = {k: v for k, v in (state.get("sandwich") or {}).items() if k in ("bottom", "stack", "closed")}
        if state.get("toaster"):
            out["toasters"] = state["toaster"]
        return out


class CanapeSummary(_ProgressSummary):
    """Canapé: the progress summary in the plain names the person reads too (canape observation.CanapeNames, from the
    robot's side: its own set "your", the person's "person"); ``names`` None keeps the engine's names."""

    task = "canape"

    def __init__(self, engine, profile, names=None):
        super().__init__(engine, profile)
        self.names = names

    def summary(self):
        out = super().summary()
        return self.names.model(out) if self.names is not None else out


CLEANUP_GROUPS = {"T1_sorting": "sorting", "T2_dishes": "dishes", "T3_sweeping": "sweeping", "T4_wiping": "wiping",
                  "T5_restoration": "tools back in place"}


def cleanup_fact_words(spec: dict, fact: str) -> str:
    """A Cleanup goal fact ("swept far_left", "clean stain_4", "tool_returned hand_brush") in the robot's words: the
    zones and spills as the person says them across the table, the tools by their labels."""
    from cooke.tasks.cleanup import rules as cr

    kind, _, rest = str(fact).partition(" ")
    name = rest.split(" ")[0]
    zones, stains = (spec.get("crumbs") or {}).get("zones") or {}, spec.get("stains") or {}

    def said(cfg):
        words = str(cfg.get("said") or cfg.get("label") or name)
        return words.replace("my ", "the person's ").replace("near me", "near the person").replace("near you", "near the robot")

    if kind == "swept" and name in zones:
        return f"crumbs {said(zones[name])} swept into a dustpan"
    if kind == "clean" and name in stains:
        return f"{said(stains[name])} wiped"
    if kind == "tool_returned":
        return f"{cr.name_of(spec, name)} back in its place"
    return " ".join(cr.name_of(spec, word) if word in (spec.get("tools") or {}) else word for word in str(fact).split())


class CleanupSummary(TaskSummary):
    """Kitchen Cleanup (CleanupState.progress, the person's progress view): goal facts done / missing in plain words,
    who holds what."""

    task = "cleanup"

    def __init__(self, engine):
        self.engine = engine

    def summary(self):
        if not getattr(self.engine, "state", None):
            self.engine.observe()
        p = self.engine.progress()
        spec = getattr(self.engine, "spec", None) or {}
        groups = {CLEANUP_GROUPS.get(g, g): v for g, v in (p.get("groups") or {}).items() if (v or {}).get("total")}
        held = held_by((self.engine.state or {}).get("holders") or {})
        if spec:
            from cooke.tasks.cleanup import rules as cr

            held = {who: [cr.name_of(spec, n) for n in names] for who, names in held.items()}
        return dict(done=p.get("done"), total=p.get("total"), groups=groups,
                    missing=[cleanup_fact_words(spec, f) for f in p.get("missing") or ()], held=held)  # fmt: skip


class FruitSummary(TaskSummary):
    """Fruit skewer (FruitSkewerState): the served skewers' stacks, the skewers and pieces each actor holds, what is
    left in the bowls."""

    task = "fruit-skewer"

    def __init__(self, engine):
        self.engine = engine

    def summary(self):
        st = self.engine.state or self.engine.observe()
        sk = st["skewers"]
        return dict(served=[dict(skewer=n, stack=s["stack"]) for n, s in sk.items() if s["served"]],
                    on_held_skewers={n: s["stack"] for n, s in sk.items() if s["where"] in ("held_robot", "held_person")},
                    held={"you (the robot)": list(st.get("robot_holds") or []),
                          "the person": list(st.get("person_holds") or [])},
                    left_in_bowls={k: v for k, v in st["stock"].items() if v})  # fmt: skip


class SmoresSummary(TaskSummary):
    """S'mores (the Grill runtime): the goal's count of finished s'mores, each assembly slot's layers, who holds
    what."""

    task = "smores"

    def __init__(self, c, observer):
        self.c, self.observer = c, observer

    def summary(self):
        rt = self.c.runtime
        goal = rt.goal()
        slots = {str(slot): {k: v for k, v in entry.items() if v} for slot, entry in rt.sandwiches.items()}
        person = sorted(getattr(self.c.actor.get("human"), "attached", None) or ())
        rods = {key: dict(side=it.get("side"), phase=it.get("phase")) for key, it in rt.items.items()}
        return dict(goal=dict(finished=goal.get("completed"), needed=goal.get("N"), satisfied=goal.get("satisfied")),
                    assembly_slots={k: v for k, v in slots.items() if v}, marshmallow_skewers=rods,
                    held={"you (the robot)": sorted(self.observer.robot_held), "the person": person})  # fmt: skip


class _Standin:
    """The free stand-in brain (tests): fixed sentences in turn, no call."""

    def __init__(self, steps=None):
        self.steps, self.k = list(steps or ["pick up the object in front of the left gripper"]), 0

    def __call__(self, system, user, images, schema, retry=None):
        text = self.steps[self.k % len(self.steps)]
        self.k += 1
        answer = dict(tool="instruct_vla", instruct_vla=dict(text=text, duration_s=10.0, note="stand-in"))
        if "say" in schema.get("properties", {}):
            answer["say"] = None
        return json.dumps(answer), dict(cost_usd=0.0, usage={})


class _QwenBrain:
    """Qwen 3.5 27B on OpenRouter with the person's settings (settings.yaml human), the robot's own spend cap."""

    def __init__(self, cap_usd: float, **chat):
        """``chat``: OpenRouterChat overrides for tests only (key, session)."""
        from cooke.agents.openrouter_chat import OpenRouterChat
        from cooke.runtime.run_spec import shared_settings

        shared = shared_settings()
        human = shared["human"]
        self.human = {k: human[k] for k in ("model", "reasoning", "max_tokens", "sampling", "provider", "send_seed")}
        self.human["reasoning"] = (shared.get("vla_planner") or {}).get("reasoning", human["reasoning"])
        self.chat = OpenRouterChat(model=human["model"], max_tokens=int(human["max_tokens"]),
                                   reasoning=self.human["reasoning"], sampling=human.get("sampling"),
                                   provider=human.get("provider"), cache="none", max_cost_usd=float(cap_usd),
                                   timeout_s=float(human.get("timeout_s", 300)), use_person_endpoint=False, **chat)  # fmt: skip

    def __call__(self, system, user, images, schema, retry=None):
        messages = [dict(role="system", content=system), dict(role="user", content=user, images=images)]
        if retry:
            messages += [dict(role="assistant", content=retry[0]),
                         dict(role="user", content=f"The previous answer was rejected. {retry[1]}\nReturn a revised "
                                                   "answer using the response schema.")]  # fmt: skip
        return self.chat.complete(messages, schema)


def _tokens(meta: dict) -> dict:
    usage = meta.get("usage") or {}
    return dict(input=int(usage.get("input") or 0), cached_input=int(usage.get("cached_input") or 0),
                output=int(usage.get("output") or 0), reasoning=int(usage.get("reasoning") or 0),
                cost_usd=float(meta.get("cost_usd") or 0.0))  # fmt: skip


def validate(answer) -> str | None:
    """The instruct_vla call's shape (a null text holds the arms, as an agent's)."""
    if not isinstance(answer, dict):
        return "The answer is not a JSON object."
    order = answer.get("instruct_vla")
    if answer.get("tool") != "instruct_vla" or not isinstance(order, dict):
        return "Set tool to instruct_vla and give instruct_vla {text, duration_s, note}."
    if order.get("text") is not None and not isinstance(order.get("text"), str):
        return "instruct_vla.text must be a sentence or null."
    try:
        float(order.get("duration_s"))
    except (TypeError, ValueError):
        return "instruct_vla.duration_s must be a number of seconds (1 to 10)."
    return None


class SeatBrainPlanner:
    """The provider of ``molmoact2+planner`` (module docstring) on model_robot_vla.VlaAgentControl."""

    tool_description = ""
    history_compact = True

    def __init__(self, standin: bool = False, cap_usd: float = 0.0, timing: str = "free", steps=None):
        self.standin = bool(standin)
        self.brain = _Standin(steps) if standin else _QwenBrain(cap_usd)
        self.timing = timing
        self.task_summary: TaskSummary | None = None
        self.control, self.k, self.cost, self.answers = None, 0, 0.0, []
        self.metadata = dict(provider="vla-planner", condition="VLA + planner: the person's Qwen with the State Engine "
                             "summary", model="stand-in (fixed sentences)" if standin else
                             getattr(self.brain, "human", {}).get("model"),
                             brain=None if standin else self.brain.human)  # fmt: skip

    def bind(self, control) -> None:
        self.control = control

    def attach(self, task_summary: TaskSummary) -> None:
        """The runner's task summary, once its engine exists; one summary now (a summary that cannot be built fails
        the run at its start)."""
        self.task_summary = task_summary
        task_summary.summary()

    @property
    def folder(self) -> Path:
        run = getattr(self.control, "run", None)
        return Path(run.log_dir) if run is not None else Path(".")

    def system_text(self, instructions: str, schema: dict) -> str:
        return "\n\n".join([str(instructions), "TOOL\n" + (self.tool_description or ""),
                            SUMMARY_NOTE, ANSWER_NOTE + (", say" if "say" in schema.get("properties", {}) else "") + "."])  # fmt: skip

    def user_text(self, summary: dict) -> str:
        """The control's own observation of this turn (the agents' text), the earlier turns' events with this
        planner's answers and their results, and the State Engine summary."""
        turns = list(getattr(getattr(self.control.run, "conversation", None), "turns", []) or [])
        current = str(turns[-1]["text"]) if turns else ""
        history = []
        for turn in turns[:-1][-HISTORY_TURNS:]:
            events = getattr(turn["text"], "events", "") or ""
            calls = [f"you answered {json.dumps(call, default=str)} -> {result}" for call, result in turn["calls"]]
            history.append(f"[step {turn['step']}] " + " | ".join(x for x in [events, *calls] if x))
        parts = []
        if history:
            parts.append("EARLIER TURNS (oldest first)\n" + "\n".join(history))
        parts += ["CURRENT OBSERVATION\n" + current, "STATE ENGINE SUMMARY " + json.dumps(summary, default=str)]
        return "\n\n".join(parts)

    def _images(self, jpegs) -> list[str]:
        folder = self.folder / "planner_frames"
        folder.mkdir(parents=True, exist_ok=True)
        paths = []
        for i, jpeg in enumerate(list(jpegs or [])[-3:]):
            path = folder / f"{self.k:04d}_{i}.jpg"
            path.write_bytes(jpeg if isinstance(jpeg, (bytes, bytearray)) else Path(jpeg).read_bytes())
            paths.append(str(path))
        return paths

    def _meter_usd(self) -> float:
        chat = getattr(self.brain, "chat", None)
        return float(getattr(getattr(chat, "meter", None), "cost_usd", 0.0) or 0.0)

    def decide(self, instructions, prompt, jpegs, schema):
        if self.task_summary is None:
            raise RuntimeError("<backend>+planner: the runner has not attached the task's State Engine summary")
        try:
            summary = self.task_summary.summary()
        except Exception as exc:
            import traceback

            where = " <- ".join(f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in
                                reversed(traceback.extract_tb(exc.__traceback__)[-4:]))  # fmt: skip
            raise RuntimeError(f"State Engine summary failed: {type(exc).__name__}: {exc} at {where}") from exc
        system = self.system_text(instructions, schema)
        if self.k == 0:
            (self.folder / "planner_system_prompt.txt").write_text(system)
        user = self.user_text(summary)
        images = self._images(jpegs)
        tokens = dict(input=0, cached_input=0, output=0, reasoning=0, cost_usd=0.0)
        row = dict(k=self.k, user=user, images=images, calls=[])
        answer, raw, error, retry = None, None, None, None
        for attempt in range(2):
            spent = self._meter_usd()
            try:
                raw, meta = self.brain(system, user, images, schema, **(dict(retry=retry) if retry else {}))
            except Exception as exc:
                tokens["cost_usd"] += max(0.0, self._meter_usd() - spent)
                self.cost += tokens["cost_usd"]
                exc.meta = dict(getattr(exc, "meta", None) or {}, tokens=dict(tokens))
                raise
            used = _tokens(meta)
            used["cost_usd"] = max(used["cost_usd"], self._meter_usd() - spent)
            for key in tokens:
                tokens[key] += used[key]
            row["calls"].append(dict(latency_s=meta.get("latency_s"), cost_usd=used["cost_usd"],
                                     finish=meta.get("finish_reason"), provider=meta.get("provider")))  # fmt: skip
            try:
                from cooke.human.human_policy import parse_json

                answer = parse_json(raw)
            except (AttributeError, TypeError, ValueError):
                answer = None
            error = validate(answer)
            if error is None:
                break
            retry, answer = (raw, error), None
        if answer is None:
            answer = dict(tool="instruct_vla", instruct_vla=dict(text=None, duration_s=1.0, note=f"invalid: {error}"))
            row["invalid"] = error
        order = answer["instruct_vla"]
        args = dict(tool="instruct_vla", instruct_vla=dict(text=order.get("text"), duration_s=order.get("duration_s"),
                                                           note=str(order.get("note") or "")[:300]))  # fmt: skip
        if "say" in schema.get("properties", {}):
            args["say"] = answer.get("say") or None
        self.cost += tokens["cost_usd"]
        row.update(answer=answer, raw=raw, tokens=tokens, summary=summary)
        with (self.folder / "planner_decisions.jsonl").open("a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        self.k += 1
        return args, dict(tokens=tokens, planner=dict(invalid=row.get("invalid")))

    def spend_summary(self):
        chat = getattr(self.brain, "chat", None)
        return dict(cost_usd=round(self.cost, 6), calls=self.k, chat=chat.spend_summary() if chat is not None else None)
