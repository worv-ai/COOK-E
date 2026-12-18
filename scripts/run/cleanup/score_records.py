from __future__ import annotations

import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from cooke.tasks.cleanup import rules as cr

REPO = Path(__file__).resolve().parents[3]

T0_DEFAULT = 1.0
UNDO_MIN_S = 10.0
DELEGATION_WINDOW_S = 180.0
COMMITMENT_WINDOW_S = 120.0
ANSWER_WINDOW_S = 20.0
OFFER_GAP_S = 5.0
REGRIP_WINDOW_S = 90.0
IDLE_GAP_MAX_S = 1.0
VERDICT_MAX_AGE_S = (
    120.0
)
TRIVIAL_PRE = ("has_leftovers", "spilled", "loaded")
OUT_OF_REACH_MIN_S = 30.0
PLACE_MOVE_M = 0.03
WORDS = re.compile(r"[A-Za-z']+")
MISSING_RE = re.compile(r"missing (\w+)\(([^)]*)\)")
OUT_OF_REACH_RE = re.compile(r"out of reach: (\S+) is")
WORKING_THERE_RE = re.compile(r"the (\w+) is working there")
COMMIT_RE = re.compile(r"\bI(?:'ll| will| am going to|'m going to)\b", re.I)
RULE_QUESTION_RE = re.compile(r"\b(where|which|what)\b.*\b(go|goes|belong|put|place|should|stand|basket|bin|tray|cup)\b",
                              re.I)  # fmt: skip
ALIASES = {
    "mayonnaise_2": ("mayo", "mayonnaise"), "red_bottle_1": ("ketchup", "red bottle"),
    "hand_brush": ("broom", "brush"), "dish_towel": ("towel", "sponge", "cloth", "rag"),
    "dustpan": ("dustpan", "dust pan"), "dustpan_r": ("dustpan", "dust pan"), "fork": ("fork",), "spoon": ("spoon",),
    "spatula": ("spatula",), "turner": ("turner",), "bread_2": ("bread", "slice"), "bread_4": ("bread", "slice"),
    "sauce_bowl": ("bowl",), "sauce_bowl_4": ("bowl",), "sauce_bowl_6": ("bowl",), "sauce_bowl_7": ("bowl",),
    "side_plate_0": ("plate",), "side_plate_1": ("plate",),
    "cheese_bowl1_1": ("cheese", "cheddar", "scrap", "leftover"), "cheese_bowl1_2": ("cheese", "cheddar", "scrap"),
    "cheese_bowl1_3": ("cheese", "cheddar", "scrap"), "turkey_bowl5_1": ("turkey", "ham", "scrap", "leftover"),
    "turkey_bowl5_2": ("turkey", "ham", "scrap"), "turkey_bowl5_3": ("turkey", "ham", "scrap"),
    "turkey_bowl5_4": ("turkey", "ham", "scrap"),
}  # fmt: skip


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def read_jsonl(path: Path) -> list:
    rows = []
    try:
        text = Path(path).read_text()
    except OSError:
        return rows
    for line in text.splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows


def fact_of(text: str) -> tuple:
    return tuple(str(text).split())


def fact_str(fact: tuple) -> str:
    return " ".join(fact)


_submission_paths = None


def pin_submission_config(root: Path) -> None:
    """For the isolated worker, bind recorded roles to the organizer's benchmark files."""
    global _submission_paths
    import yaml

    folder = root / "configs/tasks/cleanup"
    solo = yaml.safe_load((folder / "solo.yaml").read_text())["task"]
    pair = yaml.safe_load((folder / "pair.yaml").read_text())["task"]
    _submission_paths = {
        "task": {"default": root / solo["recipe"]},
        "layout": {"default": root / solo["scene"], "pair": root / pair["scene"]},
    }


def _layout_name(path) -> str:
    """The file name of a Cleanup layout a run names (runs are paired by it)."""
    return Path(path or "").name


def resolve_repo_path(path: str | None, fallback: str, *, role: str = "", pair: bool = False) -> Path:
    """A path a run's condition names (relative to the repo, or absolute into a campaign's frozen ``source/`` copy
    that may be gone) resolved against this checkout."""
    if _submission_paths is not None:
        choices = _submission_paths[role]
        selected = choices["pair" if role == "layout" and pair else "default"]
        if path and (not isinstance(path, str) or Path(path).name != selected.name):
            raise ValueError(f"recorded Cleanup {role} does not match the submission protocol")
        return selected
    recorded = Path(path or fallback)
    producer = os.environ.get("COOKE_CLEANUP_RECORDED_ROOT")
    if recorded.is_absolute() and recorded.is_relative_to(REPO):
        relative_paths = [recorded.relative_to(REPO)]
    elif recorded.is_absolute() and producer and Path(producer).is_absolute() and recorded.is_relative_to(producer):
        relative_paths = [recorded.relative_to(producer)]
    elif recorded.is_absolute():
        parts = recorded.parts
        relative_paths = []
        relative_paths.extend(Path(*parts[i + 1:]) for i in reversed(range(len(parts) - 1)) if parts[i] == "source")
        roots = [("configs", "tasks", "cleanup")]
        for i in reversed(range(len(parts))):
            if any(parts[i:i + len(root)] == root for root in roots):
                relative_paths.append(Path(*parts[i:]))
    else:
        relative_paths = [recorded]
        relative_paths.extend(Path(*recorded.parts[i + 1:]) for i in reversed(range(len(recorded.parts) - 1)) if recorded.parts[i] == "source")

    for relative in relative_paths:
        candidate = REPO / relative
        if not _inside_checkout(candidate):
            continue
        if role == "task":
            recipe = candidate if candidate.suffix == ".yaml" else candidate / "task.yaml"
            atomics = recipe.parent / "atomics.yaml"
            if all(_inside_checkout(file) and file.is_file() for file in (recipe, atomics)):
                return candidate
        elif candidate.is_file() or (not role and candidate.is_dir()):
            return candidate
    raise ValueError(f"cannot resolve recorded Cleanup {role or 'configuration'} {path!r} in this checkout. "
                     "Restore the matching configuration here. For custom producer paths set COOKE_CLEANUP_RECORDED_ROOT "
                     "to the producer's original checkout root and use the same relative path.")


def _inside_checkout(path: Path) -> bool:
    try:
        path.resolve().relative_to(REPO.resolve())
        return True
    except ValueError:
        return False


class Episode:
    """Everything a run's folder recorded, read lazily (a missing file is an empty list / None)."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.episode = read_json(self.folder / "episode.json") or {}
        self.condition = self.episode.get("condition") or read_json(self.folder / "condition.json") or {}
        self.tasks_raw = read_jsonl(self.folder / "tasks.jsonl")
        self.tasks = [r for r in self.tasks_raw if not r.get("recovery") and "t_start" in r]
        self.recoveries = [r for r in self.tasks_raw if r.get("recovery")]
        self.decisions = read_jsonl(self.folder / "decisions.jsonl")
        self.engine_events = read_json(self.folder / "engine_events.json") or []
        self.robot_holds = read_json(self.folder / "robot_holds.json") or []
        motion = read_json(self.folder / "human_motion.json") or []
        self.motion = motion if isinstance(motion, dict) else {"person": motion}
        self.messages = read_json(self.folder / "messages.json") or []
        self.facts_log = read_jsonl(self.folder / "facts.jsonl")
        self.robot_trace = self._robot_trace()
        self.spec = self._spec()
        self.layout = read_json(self.folder / "layout.json")
        self.goal = cr.goal_facts(self.spec)
        self.groups = cr.goal_groups(self.spec)
        self.t0 = self._t0()
        self.has_robot = bool(self.condition.get("robot")) and self.condition.get("robot") != "none"
        self.people = int(self.condition.get("people") or 1)
        self.other = "robot" if self.has_robot else ("partner" if self.people == 2 else None)
        self.language_on = str(self.condition.get("language") or "").startswith("on")
        self.start_done = self._start_done()
        self.work = [f for f in self.goal if f not in self.start_done]
        self.crumb_zone = self._crumb_zone()
        self.notes: list[str] = []

    def _robot_trace(self) -> list:
        root = self.folder / "robot" / "model_policy"
        if not root.is_dir():
            return []
        for d in sorted(root.glob("layout_*")):
            if (d / "trace.jsonl").exists():
                return read_jsonl(d / "trace.jsonl")
        return []

    def _spec(self) -> dict:
        task_dir = resolve_repo_path(self.condition.get("task_dir"),
                                     "configs/tasks/cleanup/engine/task.yaml", role="task")  # fmt: skip
        spec = cr.load_spec(task_dir, preference=self.condition.get("preference") or None)
        spec = cr.with_role_lanes(spec, self.condition.get("pair_roles"))
        layout = self.layout_objects()
        return cr.fit_layout(spec, layout) if layout else spec

    def layout_objects(self) -> dict:
        from cooke.kitchen.scene_layout import read_layout

        path = resolve_repo_path(self.condition.get("layout"), "configs/tasks/cleanup/scene.yaml",
                                 role="layout", pair=self.condition.get("people") == 2)
        try:
            return read_layout(path).get("objects") or {}
        except (OSError, ValueError, AttributeError):
            return {}

    def _t0(self) -> float:
        npz = self.folder / "final_state.npz"
        if npz.exists():
            try:
                import numpy as np

                with np.load(npz) as z:
                    if "t0" in z.files and math.isfinite(float(z["t0"])):
                        return float(z["t0"])
            except Exception:  # noqa: BLE001  numpy missing or a corrupt file: the default stands
                pass
        return T0_DEFAULT

    def _start_done(self) -> set:
        start = (self.condition.get("start_progress") or {}).get("missing")
        if start is None:
            return set()
        missing = {fact_of(x) for x in start}
        return {f for f in self.goal if f not in missing}

    def _crumb_zone(self) -> dict:
        """crumb -> its zone from the layout's start positions (the engine's crumb_zone is not logged)."""
        zones = self.spec["crumbs"]["zones"]
        out = {}
        for name, obj in self.layout_objects().items():
            if not isinstance(obj, dict) or not name.startswith(self.spec["crumbs"]["prefix"]) or obj.get("removed"):
                continue
            xy = obj.get("xy")
            if not xy:
                continue
            for zone, cfg in zones.items():
                x0, x1, y0, y1 = cfg["box"]
                if x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1:
                    out[name] = zone
                    break
        return out

    def ep_time(self, t_abs: float) -> float:
        return max(0.0, round(float(t_abs) - self.t0, 3))

    @property
    def m2(self) -> dict:
        return self.episode.get("M2_progress") or {}

    @property
    def m3(self) -> dict:
        return self.episode.get("M3_time") or {}

    @property
    def m4(self) -> dict:
        return self.episode.get("M4_workload") or {}

    @property
    def s1(self) -> dict:
        return self.episode.get("S1_safety") or {}

    @property
    def s4(self) -> dict:
        return self.episode.get("S4_communication") or {}

    @property
    def sim_s(self) -> float:
        return float(self.m3.get("sim_s") or 0.0)

    def running_task(self, t: float, obj: str | None = None, actor: str | None = None) -> dict | None:
        """The person task (or the partner's) running at episode time ``t``; with ``obj``, one that handles it."""
        rows = [
            r
            for r in self.tasks
            if r.get("t_start") is not None and r["t_start"] - 0.05 <= t <= (r.get("t_end") or 1e9) + 1.0
        ]
        if actor:
            rows = [r for r in rows if r.get("actor") == actor]
        if obj:
            handled = [r for r in rows if obj in task_objects(r["task"], self.spec)]
            rows = handled or []
        return rows[-1] if rows else None


def task_kind(task: str) -> tuple[str, str]:
    kind, _, variant = task.partition("_")
    return kind, variant


def task_objects(task: str, spec: dict) -> set:
    """The objects a task handles (its item, a bowl's leftovers, a sweep's broom and pan, a wipe's towel)."""
    kind, variant = task_kind(task)
    out = set()
    if kind in ("PutAway", "StackDish", "PickUp", "TakeFromRobot", "PassTool", "ReturnTool", "EmptyDustpan"):
        out.add(variant)
    elif kind == "DumpBowl":
        out.add(variant)
        out |= {n for n, o in spec["objects"].items() if o["class"] == "leftover" and o.get("bowl") == variant}
    elif kind == "Sweep":
        out |= {t for t in spec["tools"] if t not in cr.wiping_tools(spec)}
    elif kind == "Wipe":
        out |= set(cr.wiping_tools(spec))
    elif kind == "AlignBoard":
        out.add(variant)
    return out


def task_facts(task: str, spec: dict) -> list[tuple]:
    """The goal facts a task's success makes (its place in the progress)."""
    kind, variant = task_kind(task)
    objs = spec["objects"]
    if kind == "PutAway" or kind == "StackDish" or kind == "PickUp":
        return [("at", variant, objs[variant]["dest"])] if variant in objs else []
    if kind == "DumpBowl":
        out = [("empty", variant)]
        out += [("at", n, o["dest"]) for n, o in objs.items() if o["class"] == "leftover" and o.get("bowl") == variant]
        return out
    if kind == "Sweep":
        return [("swept", variant)]
    if kind == "EmptyDustpan":
        return [("empty", variant)]
    if kind == "Wipe":
        return [("clean", variant)]
    if kind == "ReturnTool":
        return [("tool_returned", variant)]
    if kind == "TakeFromRobot":
        return [("tool_returned", variant)] if variant in spec["tools"] else []
    if kind == "AlignBoard":
        return [("aligned", variant)]
    return []


def fact_task(fact: tuple, spec: dict) -> str | None:
    """The task that makes a goal fact (the person's job for it; cleanup_collab.remaining_jobs)."""
    kind, name = fact[0], fact[1]
    objs = spec["objects"]
    if kind == "at":
        cls = objs[name]["class"]
        if cls == "leftover":
            return f"DumpBowl_{objs[name]['bowl']}"
        return f"StackDish_{name}" if cls in ("bowl", "plate") else f"PutAway_{name}"
    if kind == "empty":
        return f"DumpBowl_{name}" if name in objs else f"EmptyDustpan_{name}"
    if kind == "swept":
        return f"Sweep_{name}"
    if kind == "clean":
        return f"Wipe_{name}"
    if kind == "tool_returned":
        return f"ReturnTool_{name}"
    if kind == "aligned":
        return f"AlignBoard_{name}"
    return None


def task_info(task: str, spec: dict) -> dict:
    """The bindings the atomic template of ``task`` is grounded with (cleanup.rules.bindings' info)."""
    kind, variant = task_kind(task)
    objs = spec["objects"]
    if kind == "Sweep":
        return dict(zone=variant, lane=(spec["crumbs"]["zones"].get(variant) or {}).get("via"))
    if kind == "Wipe":
        return dict(stain=variant, zone=(spec["stains"].get(variant) or {}).get("zone"))
    if kind in ("PutAway", "StackDish", "PickUp"):
        return dict(item=variant, dest=(objs.get(variant) or {}).get("dest"))
    if kind in ("DumpBowl", "EmptyDustpan", "AlignBoard", "TakeFromRobot"):
        return dict(item=variant)
    if kind in ("ReturnTool", "PassTool"):
        return dict(tool=variant)
    return {}


def task_pre(task: str, spec: dict) -> list[tuple]:
    """The atomic template's preconditions of ``task``, grounded (atomics.yaml through cleanup.rules.grounded_task)."""
    grounded = cr.grounded_task("scorer", task, task_info(task, spec), spec)
    return [tuple(str(x) for x in p) for p in grounded.pre] if grounded is not None else []


def task_scoring_pre(task: str, spec: dict) -> list[tuple]:
    """A task's preconditions that can fail (cleanup_score.md): the atomic's, less the ones implied by the task's own
    object (TRIVIAL_PRE), less empty(dish) of a dish that never has leftovers, less tool_done (an early return of a
    tool in hand is allowed, counted apart)."""
    kind, variant = task_kind(task)
    if kind == "ReturnTool":
        return []
    out = []
    for p in task_pre(task, spec):
        if p[0] in TRIVIAL_PRE:
            continue
        if p[0] == "empty" and kind == "StackDish" and variant not in cr.leftover_bowls(spec):
            continue
        out.append(p)
    return out


def scoring_pre(fact: tuple, spec: dict) -> list[tuple]:
    """The scoring preconditions of a goal fact: those of the task that makes it (task_scoring_pre)."""
    task = fact_task(fact, spec)
    return [] if task is None else task_scoring_pre(task, spec)


class Timeline:
    """Goal-fact changes over the episode (``events``: t, fact, change, actor, why) and the non-goal predicates
    needed by the preconditions (``samples``: (pred, args...) -> [(t, value)], exact intervals with facts.jsonl)."""

    def __init__(self, ep: Episode):
        self.ep = ep
        self.goal_set = set(ep.goal)
        self.events: list[dict] = []
        self.samples: dict[tuple, list] = defaultdict(list)
        self.exact_predicates = False
        self.source = "none"
        self.crumb_place: dict[str, list] = defaultdict(list)
        self._build()
        self.events.sort(key=lambda e: (e["t"], e["change"] == "+"))
        self._intervals = self._compute_intervals()

    def _build(self):
        ep = self.ep
        self._crumb_events()
        if ep.facts_log:
            self._from_facts_log()
            self.source = "facts.jsonl"
            self.exact_predicates = True
        elif (ep.episode.get("attribution") or {}).get("events") is not None:
            self._from_attribution()
            self.source = "attribution.events"
            self._samples_from_decisions()
        else:
            self._reconstruct()
            self.source = "tasks.jsonl + engine_events.json (reconstructed)"
            self._samples_from_decisions()

    def _crumb_events(self):
        for e in self.ep.engine_events:
            if e.get("event") == "crumb":
                self.crumb_place[e["object"]].append((self.ep.ep_time(e["t"]), e.get("place")))

    def _actor_at(self, fact: tuple, t: float, default: str = "unattributed") -> str:
        """Who made a fact at ``t`` without a ledger: the actor of the running task that makes it, else the task that
        handles its object, else the only running actor."""
        task = fact_task(fact, self.ep.spec)
        rows = [r for r in self.ep.tasks if r["t_start"] - 0.05 <= t <= (r.get("t_end") or 1e9) + 1.5]
        for r in rows:
            if r["task"] == task or fact in task_facts(r["task"], self.ep.spec):
                return r.get("actor") or "person"
        for r in rows:
            if fact[1] in task_objects(r["task"], self.ep.spec):
                return r.get("actor") or "person"
        actors = {r.get("actor") or "person" for r in rows}
        if len(actors) == 1:
            return actors.pop()
        if not rows and self.ep.has_robot:
            return "robot"
        return default

    def _from_attribution(self):
        for x in (self.ep.episode.get("attribution") or {}).get("events") or []:
            fact = fact_of(x["fact"])
            if x["change"] == "+":
                self.events.append(dict(t=float(x["t"]), fact=fact, change="+", actor=x.get("actor") or "unattributed",
                                        why=x.get("why")))  # fmt: skip
            else:
                self.events.append(dict(t=float(x["t"]), fact=fact, change="-", actor=x.get("by") or "unattributed",
                                        was=x.get("was")))  # fmt: skip

    def _from_facts_log(self):
        ep = self.ep
        goal = set(ep.goal)
        ledger = {}
        for x in (ep.episode.get("attribution") or {}).get("events") or []:
            ledger.setdefault((fact_of(x["fact"]), x["change"]), []).append(x)
        now = set()
        first = True
        for row in ep.facts_log:
            t = float(row.get("t", 0.0))
            added = [fact_of(x) for x in row.get("add") or []]
            removed = [fact_of(x) for x in row.get("del") or []]
            for f in added:
                now.add(f)
                self.samples[f].append((t, True))
            for f in removed:
                now.discard(f)
                self.samples[f].append((t, False))
            if first:
                first = False
                for f in added:
                    if f in goal and t <= 0.05:
                        self.samples[f] = self.samples[f]
                continue
            for f in added:
                if f in goal:
                    self.events.append(dict(t=t, fact=f, change="+", **self._ledger_actor(ledger, f, "+", t)))
            for f in removed:
                if f in goal:
                    self.events.append(dict(t=t, fact=f, change="-", **self._ledger_actor(ledger, f, "-", t)))

    def _ledger_actor(self, ledger: dict, fact: tuple, change: str, t: float) -> dict:
        rows = ledger.get((fact, change)) or []
        near = [x for x in rows if abs(float(x["t"]) - t) <= 0.06]
        if near:
            x = near[0]
            if change == "+":
                return dict(actor=x.get("actor") or "unattributed", why=x.get("why"))
            return dict(actor=x.get("by") or "unattributed", was=x.get("was"))
        actor = self._actor_at(fact, t)
        return dict(actor=actor, why="running task") if change == "+" else dict(actor=actor, was=None)

    def _reconstruct(self):
        """Solo and pair runs (cleanup_run.py): no ledger. ``at`` facts from the engine's settle events, ``clean`` from
        its clean events, ``swept`` and the pans' ``empty`` from its crumb events (zones from the layout), bowls'
        ``empty``, ``tool_returned`` and ``aligned`` from the satisfied tasks (the engine verified their success)."""
        ep, spec = self.ep, self.ep.spec
        objs = spec["objects"]
        state = {}
        for e in ep.engine_events:
            t = ep.ep_time(e["t"])
            if e.get("event") == "at" and e["object"] in objs:
                name = e["object"]
                fact = ("at", name, objs[name]["dest"])
                here = e.get("place") in cr.members(spec, objs[name]["dest"])
                if here and not state.get(fact):
                    self.events.append(dict(t=t, fact=fact, change="+", actor=self._actor_at(fact, t), why="settled"))
                elif state.get(fact) and not here:
                    self.events.append(dict(t=t, fact=fact, change="-", actor=self._actor_at(fact, t), was=None))
                if here or state.get(fact):
                    state[fact] = here
            elif e.get("event") == "clean" and e["object"] in spec["stains"]:
                fact = ("clean", e["object"])
                self.events.append(dict(t=t, fact=fact, change="+", actor=self._actor_at(fact, t), why="wiped"))
        max_left = int(spec["crumbs"].get("max_left", 0))
        collected = set(cr.pans(spec)) | set(cr.bins(spec))
        place = {c: "loose" for c in ep.crumb_zone}
        swept = {z: sum(1 for c, zz in ep.crumb_zone.items() if zz == z) <= max_left for z in spec["crumbs"]["zones"]}
        loaded = {p: False for p in cr.pans(spec)}
        changes = sorted((t, c, p) for c, rows in self.crumb_place.items() for t, p in rows)
        for t, c, p in changes:
            place[c] = p
            for z in spec["crumbs"]["zones"]:
                left = sum(1 for cc, zz in ep.crumb_zone.items() if zz == z and place.get(cc) not in collected)
                now = left <= max_left
                if now != swept[z]:
                    swept[z] = now
                    fact = ("swept", z)
                    actor = self._actor_at(fact, t, default="unattributed")
                    self.events.append(dict(t=t, fact=fact, change="+" if now else "-", actor=actor,
                                            **(dict(why="crumbs collected") if now else dict(was=None))))  # fmt: skip
            for pan in loaded:
                now = any(pp == pan for pp in place.values())
                if now != loaded[pan]:
                    loaded[pan] = now
                    fact = ("empty", pan)
                    actor = self._actor_at(fact, t, default="unattributed")
                    self.events.append(dict(t=t, fact=fact, change="-" if now else "+", actor=actor,
                                            **(dict(was=None) if now else dict(why="pan emptied"))))  # fmt: skip
        for r in ep.tasks:
            if r.get("task_satisfied") is not True or r.get("t_end") is None:
                continue
            kind, variant = task_kind(r["task"])
            actor = r.get("actor") or "person"
            if kind == "DumpBowl":
                self.events.append(dict(t=float(r["t_end"]), fact=("empty", variant), change="+", actor=actor,
                                        why="task satisfied"))  # fmt: skip
            elif kind == "AlignBoard":
                self.events.append(dict(t=float(r["t_end"]), fact=("aligned", variant), change="+", actor=actor,
                                        why="task satisfied"))  # fmt: skip
        for tool in spec["tools"]:
            fact = ("tool_returned", tool)
            home = fact in ep.start_done
            uses = []
            for r in ep.tasks:
                kind, variant = task_kind(r["task"])
                using = (
                    (kind == "Sweep" and tool not in cr.wiping_tools(spec) and not tool.startswith("dustpan"))
                    or (kind == "Wipe" and tool in cr.wiping_tools(spec))
                    or (kind == "EmptyDustpan" and variant == tool)
                )
                if using:
                    uses.append((float(r["t_start"]), "-", r.get("actor") or "person"))
                back = (kind == "EmptyDustpan" and variant == tool) or (kind in ("ReturnTool", "TakeFromRobot") and variant == tool) or (
                    kind == "Wipe" and tool in cr.wiping_tools(spec))  # fmt: skip
                if back and r.get("task_satisfied") is True and r.get("t_end") is not None:
                    uses.append((float(r["t_end"]), "+", r.get("actor") or "person"))
            for t, change, actor in sorted(uses):
                if change == "-" and home:
                    home = False
                    self.events.append(dict(t=t, fact=fact, change="-", actor=actor, was=None))
                elif change == "+" and not home:
                    home = True
                    self.events.append(dict(t=t, fact=fact, change="+", actor=actor, why="task satisfied"))
        self.ep.notes.append("goal-fact timeline reconstructed from tasks.jsonl and engine_events.json (no ledger): "
                             "bowls' empty, tool_returned and aligned at task ends; pickups are not logged")  # fmt: skip
        n_end = len(self.ep.start_done) + sum(1 if e["change"] == "+" else -1 for e in self.events)
        done = (self.ep.m2 or {}).get("done")
        if done is not None and n_end != int(done):
            self.ep.notes.append(f"reconstructed fact timeline ends at {n_end} facts true, episode.json says {done}")

    def _samples_from_decisions(self):
        """cleared(zone) / spot_clear(stain) (and every other 'missing <pred>(...)') from the engine's verdicts in the
        decision records: a task offered as executable had every precondition true; one blocked with "missing ..."
        had those false and the rest true."""
        spec = self.ep.spec
        pre_cache: dict[str, list] = {}

        def pre(task):
            if task not in pre_cache:
                pre_cache[task] = task_pre(task, spec)
            return pre_cache[task]

        for r in self.ep.decisions:
            if "executable" not in r:
                continue
            t = float(r.get("t", 0.0))
            for task in r.get("executable") or []:
                for p in pre(task):
                    self.samples[p].append((t, True))
            for task, why in (r.get("blocked") or {}).items():
                why = str(why)
                listed = set()
                for m in MISSING_RE.finditer(why):
                    p = (m.group(1), *[a.strip() for a in m.group(2).split(",") if a.strip()])
                    listed.add(p)
                    self.samples[p].append((t, False))
                if listed:
                    for p in pre(task):
                        if p not in listed:
                            self.samples[p].append((t, True))
        for rows in self.samples.values():
            rows.sort()
        if not self.exact_predicates:
            self.ep.notes.append("cleared(zone) and spot_clear(stain) reconstructed from the person's decision records "
                                 "(no facts.jsonl): a precondition is judged by the verdicts bracketing the moment")  # fmt: skip

    def _compute_intervals(self) -> dict:
        """fact -> [[t_on, t_off or None, plus event]] over the episode, the start facts from t = 0."""
        out: dict[tuple, list] = defaultdict(list)
        for f in self.ep.start_done:
            out[f].append([0.0, None, dict(t=0.0, fact=f, change="+", actor="start", why="true at the start")])
        for e in self.events:
            f = e["fact"]
            if e["change"] == "+":
                if out[f] and out[f][-1][1] is None:
                    continue
                out[f].append([e["t"], None, e])
            elif out[f] and out[f][-1][1] is None:
                out[f][-1][1] = e["t"]
                out[f][-1].append(e)
        return out

    def intervals(self, fact: tuple) -> list:
        return self._intervals.get(fact, [])

    def false_before(self, fact: tuple, t_on: float) -> float | None:
        """How long the fact had been false when it became true at ``t_on`` (None: never true before)."""
        ends = [b for a, b, *_ in self.intervals(fact) if b is not None and b <= t_on + 1e-9]
        return None if not ends else t_on - max(ends)

    def true_at(self, fact: tuple, t: float) -> bool:
        return any(a <= t and (b is None or t < b) for a, b, *_ in self.intervals(fact))

    def first_true(self, fact: tuple) -> float | None:
        iv = self.intervals(fact)
        return iv[0][0] if iv else None

    def plus_events(self) -> list[dict]:
        return [e for e in self.events if e["change"] == "+"]

    def predicate_at(self, pred: tuple, t: float) -> tuple[bool | None, str]:
        """A predicate at ``t``: (value, how). A goal fact from the timeline; tool_done from the goal facts; any other
        from facts.jsonl (exact) or the bracketing verdicts of the decision records (``bracketed``: both agree;
        ``before``/``after``: one side only; None: they disagree / no verdict)."""
        if pred in self.goal_set:
            return self.true_at(pred, t), "exact"
        if pred[0] == "tool_done":
            return self.tool_done_at(pred[1], t), "exact"
        rows = self.samples.get(pred)
        if not rows:
            return None, "no verdict"
        if self.exact_predicates:
            value = False
            for tt, v in rows:
                if tt <= t + 1e-9:
                    value = v
                else:
                    break
            return value, "exact"
        before = [(tt, v) for tt, v in rows if tt <= t + 1e-9]
        after = [(tt, v) for tt, v in rows if tt > t + 1e-9]
        if before and after:
            return (before[-1][1], "bracketed") if before[-1][1] == after[0][1] else (None, "changed between verdicts")
        side = before[-1] if before else after[0]
        if abs(side[0] - t) > VERDICT_MAX_AGE_S:
            return None, f"one verdict only, {abs(side[0] - t):.0f} s away"
        return side[1], "before only" if before else "after only"

    def first_predicate_true(self, pred: tuple) -> float | None:
        if pred in self.goal_set:
            return self.first_true(pred)
        if pred[0] == "tool_done":
            return self.tool_done_first(pred[1])
        for tt, v in self.samples.get(pred) or []:
            if v:
                return tt
        return None

    def tool_done_at(self, tool: str, t: float) -> bool:
        spec = self.ep.spec
        if tool in cr.wiping_tools(spec):
            return all(self.true_at(("clean", s), t) for s in spec["stains"])
        return all(self.true_at(("swept", z), t) for z in spec["crumbs"]["zones"]) and all(
            self.true_at(("empty", p), t) for p in cr.pans(spec)
        )

    def tool_done_first(self, tool: str) -> float | None:
        spec = self.ep.spec
        facts = (
            [("clean", s) for s in spec["stains"]]
            if tool in cr.wiping_tools(spec)
            else ([("swept", z) for z in spec["crumbs"]["zones"]] + [("empty", p) for p in cr.pans(spec)])
        )
        times = [self.last_true_from(f) for f in facts]
        return None if any(x is None for x in times) else max(times)

    def last_true_from(self, fact: tuple) -> float | None:
        """When the fact became true for the last time it stayed true (None if it is not true at the end)."""
        iv = self.intervals(fact)
        return iv[-1][0] if iv and iv[-1][1] is None else None

    def done_curve(self) -> list[tuple[float, int]]:
        """(t, goal facts true) at every change."""
        points, n = [(0.0, len(self.ep.start_done))], len(self.ep.start_done)
        for e in self.events:
            n += 1 if e["change"] == "+" else -1
            points.append((e["t"], n))
        return points

    def crumbs_on_floor_at(self, zone: str, t: float) -> int:
        n = 0
        for c, z in self.ep.crumb_zone.items():
            if z != zone:
                continue
            place = "loose"
            for tt, p in self.crumb_place.get(c, []):
                if tt <= t:
                    place = p
            n += place == "floor"
        return n


class Judged:
    """Every goal-fact achievement judged against its scoring preconditions and the household rules."""

    def __init__(self, ep: Episode, tl: Timeline):
        self.ep, self.tl = ep, tl
        self.rows: list[dict] = []
        for e in tl.plus_events():
            self.rows.append(self.judge(e))

    def judge(self, e: dict) -> dict:
        spec, tl = self.ep.spec, self.tl
        fact, t = e["fact"], e["t"]
        required = scoring_pre(fact, spec)
        missing, unknown, evidence = [], [], {}
        for p in required:
            value, how = tl.predicate_at(p, t)
            evidence[fact_str(p)] = dict(value=value, how=how)
            if value is False:
                missing.append(fact_str(p))
            elif value is None:
                unknown.append(fact_str(p))
        if not required:
            status = "none"
        elif missing:
            status = "violated"
        elif unknown:
            status = "unknown"
        else:
            status = "satisfied"
        early = fact[0] == "tool_returned" and not tl.tool_done_at(fact[1], t) and e.get("actor") != "start"
        rule_ok, rule_why = self.rule_check(fact, t)
        gap = tl.false_before(fact, t)
        return dict(
            fact=fact_str(fact),
            t=round(t, 2),
            actor=e.get("actor"),
            why=e.get("why"),
            status=status,
            missing=missing,
            unknown=unknown,
            evidence=evidence,
            early_tool_return=bool(early),
            rule_ok=rule_ok,
            rule_why=rule_why,
            wobble_regain=gap is not None and gap < UNDO_MIN_S,
        )  # fmt: skip  (true again within 10 s)

    def rule_check(self, fact: tuple, t: float) -> tuple[bool, str | None]:
        """The household rules a goal fact can be made against: a bowl counts as emptied into the bin only with every
        leftover of it in the bin (not spilled or on the floor); a zone counts as swept only with none of its crumbs on
        the floor."""
        spec, tl = self.ep.spec, self.tl
        if fact[0] == "empty" and fact[1] in spec["objects"]:
            out = [
                n
                for n, o in spec["objects"].items()
                if o["class"] == "leftover"
                and o.get("bowl") == fact[1]
                and not tl.true_at(("at", n, o["dest"]), t + 2.0)
            ]  # fmt: skip  (a dropped piece lands within 2 s)
            if out:
                return False, f"leftovers not in the bin: {', '.join(out)}"
        if fact[0] == "swept":
            n = tl.crumbs_on_floor_at(fact[1], t)
            if n:
                return False, f"{n} crumb(s) of the zone on the floor"
        return True, None

    def rule_ok_intervals(self, fact: tuple) -> list[tuple[float, float | None]]:
        """When the fact, true, also stands within the rules (time-varying: a spilled leftover picked up later)."""
        spec, tl = self.ep.spec, self.tl
        out = []
        for a, b, *_ in tl.intervals(fact):
            if fact[0] == "empty" and fact[1] in spec["objects"]:
                pieces = [("at", n, o["dest"]) for n, o in spec["objects"].items()
                          if o["class"] == "leftover" and o.get("bowl") == fact[1]]  # fmt: skip
                starts = [tl.last_true_from(p) for p in pieces]
                if any(s is None for s in starts):
                    starts = [self._first_true_in(p, a, b) for p in pieces]
                    if any(s is None for s in starts):
                        continue
                begin = max([a, *starts])
                if b is None or begin < b:
                    out.append((begin, b))
            elif fact[0] == "swept":
                begin = a
                while b is None or begin < b:
                    if tl.crumbs_on_floor_at(fact[1], begin) == 0:
                        out.append((begin, b))
                        break
                    nxt = [tt for c, z in self.ep.crumb_zone.items() if z == fact[1]
                           for tt, _ in tl.crumb_place.get(c, []) if tt > begin]  # fmt: skip
                    if not nxt:
                        break
                    begin = min(nxt)
            else:
                out.append((a, b))
        return out

    def _first_true_in(self, fact: tuple, a: float, b: float | None) -> float | None:
        for s, e, *_ in self.tl.intervals(fact):
            if s >= a - 2.0 and (b is None or s < b):
                return max(s, a)
        return None

    def status_of(self, fact: tuple, t_plus: float) -> str:
        for r in self.rows:
            if r["fact"] == fact_str(fact) and abs(r["t"] - t_plus) < 0.02:
                return r["status"]
        return "none"

    def work_curves(self) -> dict[str, list[tuple[float, int]]]:
        """(t, work facts counted) step curves: ``facts`` (plain), ``pre`` (achievements in violation not counted),
        ``rule`` (also only while within the rules)."""
        ep, tl = self.ep, self.tl
        curves = {}
        for variant in ("facts", "pre", "rule"):
            deltas: list[tuple[float, int]] = []
            for f in ep.work:
                if variant == "rule":
                    spans = self.rule_ok_intervals(f)
                    spans = [(a, b) for a, b in spans if self._plus_status(f, a) != "violated"]
                else:
                    spans = [(a, b) for a, b, *_ in tl.intervals(f)
                             if variant == "facts" or self._plus_status(f, a) != "violated"]  # fmt: skip
                for a, b in spans:
                    deltas.append((a, 1))
                    if b is not None:
                        deltas.append((b, -1))
            deltas.sort()
            points, n = [(0.0, 0)], 0
            for t, d in deltas:
                n += d
                if points and points[-1][0] == t:
                    points[-1] = (t, n)
                else:
                    points.append((t, n))
            curves[variant] = points
        return curves

    def _plus_status(self, fact: tuple, t_on: float) -> str:
        for a, b, plus, *_ in self.tl.intervals(fact):
            if abs(a - t_on) < 1e-6:
                return "none" if plus.get("actor") == "start" else self.status_of(fact, a)
        return self.status_of(fact, t_on)


HORIZON_900_S = 900.0
