"""Observed sandwich predicates and grounded YAML tasks; no executor effects."""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache, wraps
from importlib import import_module
import os
from pathlib import Path

import yaml

from cooke.state_engine.core.predicates import expand_conditions, parse_preds
from cooke.state_engine.core.schema import AtomicTask, Recipe
from cooke.human.skill_contract import SkillContract
from .sandwich.rules import wanted_pickled_counts

TOAST_NAMES = ("none", "light", "medium", "dark")
ROOT = Path(__file__).resolve().parents[2]
TASK_DIR = ROOT / "configs/tasks/sandwich/engine"
FAMILY_RULES = {"canape": "cooke.tasks.canape.rules", "smores": "cooke.tasks.smores.shared_rules"}


def task_dir() -> Path:
    """The selected task's documents: $COOKE_TASK_DIR, set by a task's launcher, else Sandwich's."""
    value = os.environ.get("COOKE_TASK_DIR")
    if not value:
        return TASK_DIR
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


@lru_cache(maxsize=None)
def _documents(path: str):
    return tuple(yaml.safe_load((Path(path) / name).read_text()) for name in ("task.yaml", "atomics.yaml"))


def task_documents():
    return _documents(str(task_dir()))


def family() -> str:
    """``family`` of the selected task.yaml; sandwich when absent."""
    return str(task_documents()[0].get("family", "sandwich"))


def family_rule(function):
    """Use the selected family's rule of this name when it defines one; otherwise this shared rule."""

    @wraps(function)
    def rule(*args, **kwargs):
        module = FAMILY_RULES.get(family())
        if module is None:
            return function(*args, **kwargs)
        override = getattr(import_module(module), function.__name__, function)
        return override(*args, **kwargs)

    return rule


def skill_contract(task):
    return SkillContract.from_document(task, task_documents()[1])


def item_map(items):
    return items if isinstance(items, dict) else {it["name"]: it for it in items}


@family_rule
def context_unknown(context):
    if context:
        return frozenset()
    return frozenset(
        {
            "slot_met",
            "safe",
            "informed",
            "recipe_bread",
            "recipe_toast",
            "assembly_open",
            "contents_complete",
            "needs",
            "needs_sauce",
            "needs_bread_loading",
            "wanted_bread",
            "wanted_toast",
            "wanted_ingredient",
            "within_quantity",
            "wanted_sauce",
            "sauces_complete",
            "incorrect_assembly",
            "next_layer",
            "upcoming_layer",
            "layer_order",
        }
    )


def human_catalogue(catalogue):
    """Only expose task families supported by the recipe's candidate scheduler."""
    atomics = task_documents()[1]["atomics"]
    return {
        task: description
        for task, description in catalogue.items()
        if (rule := atomics.get(task.partition("_")[0])) is not None
        and rule.get("supported", True)
        and rule.get("schedule", True)
    }


@family_rule
def unknown_predicates(state):
    """Required observation fields absent from an otherwise live snapshot."""
    required = {
        "holders": {"released"},
        "where": {"on_board", "in_toaster"},
        "settled_supports": {"settled_on"},
        "toaster": {"heating", "ready_to_heat", "needs_bread_loading"},
        "toast_levels": {"toast", "wanted_toast", "ready_to_heat"},
        "cut": {"cut"},
        "steps": {"served"},
    }
    unknown = set().union(*(preds for key, preds in required.items() if key not in state))
    sw = state.get("sandwich", {})
    for field, predicates in {
        "stack": {"inside", "needs_bread_loading"},
        "bottom": {"sandwich_bread", "plate_empty", "assembly_open", "incorrect_assembly", "destination"},
        "bread_colours": {"assembly_open", "incorrect_assembly"},
        "toast": {"assembly_open", "incorrect_assembly"},
        "inside": {"within_quantity", "needs", "contents_complete", "incorrect_assembly", "next_layer"},
        "sauces": {"sauce_present", "needs_sauce", "sauces_complete", "contents_complete", "incorrect_assembly"},
    }.items():
        if field not in sw:
            unknown.update(predicates)
    if any(key not in sw for key in ("bread_colours", "toast", "inside", "sauces", "closed")):
        unknown.add("slot_met")
    if "bread_colours" not in sw or "closed" not in sw:
        unknown.add("bread_pair")
    return frozenset(unknown)


def quantities(wanted, got, presence=False):
    """One count/set comparison, shared by scores, scheduling and atomic limits."""
    same = set(got) == set(wanted)
    ok = same if presence else same and all(n is None or got[k] == n for k, n in wanted.items())
    excess = bool(set(got) - set(wanted)) or (
        not presence and any(wanted.get(k, 0) is not None and v > wanted.get(k, 0) for k, v in got.items())
    )
    return ok, excess


def filling_targets(profile):
    """Explicit pickled choices share the same targets as counted fillings."""
    return {**(profile.get("fillings") or {}), **wanted_pickled_counts(profile)}


def layer_order(profile, state):
    """The recipe's order of the solid layers (``profile.layers``, bottom to top between the breads) against the
    measured stack (``sandwich.layers``). Sauces are not layers: they may go on at any time after the bottom bread.

    None when the profile names no order. ``correct``: how many layers from the bottom match the recipe; ``wrong``:
    a piece lies above that prefix (it and everything above it must come off before the stack can continue);
    ``next``: the one layer that may be placed now; ``upcoming``: the layers a person may pick up and hold ready (the
    next one and the one after it). ``next`` and ``upcoming`` are empty while the stack is wrong or complete."""
    wanted = list(profile.get("layers") or ())
    if not wanted:
        return None
    got = list(state.get("sandwich", {}).get("layers") or ())
    correct = 0
    while correct < min(len(wanted), len(got)) and wanted[correct] == got[correct]:
        correct += 1
    wrong = len(got) > correct
    ahead = [] if wrong else wanted[correct : correct + 2]
    return dict(
        wanted=wanted,
        got=got,
        correct=correct,
        wrong=wrong,
        complete=got == wanted,
        next=ahead[0] if ahead else None,
        upcoming=sorted(set(ahead)),
    )


@family_rule
def slot_rules(profile, state, version="v7"):
    """Slot evidence before report formatting: wanted, got, match, excess, judging rule."""
    sw = state.get("sandwich", {})
    inside = sw.get("inside", {})
    spec = task_documents()[0]["slots"]
    cheese_items, pickled_items = spec["cheese"]["ingredients"], spec["pickled"]["ingredients"]
    levels_order = spec["toast"]["levels"]
    out = {}
    if "bread" in profile:
        got = sorted(set(sw.get("bread_colours", [])))
        out["bread"] = (
            profile["bread"],
            got,
            got == [profile["bread"]] and len(sw.get("bread_colours", [])) >= spec["bread"]["report_minimum"],
            bool(got) and got != [profile["bread"]],
            False,
        )
    if "toast" in profile:
        got = list(sw.get("toast", []))
        levels = [levels_order.index(x) for x in got]
        want = levels_order.index(profile["toast"])
        ok = (
            (not spec["toast"]["closed"] or bool(sw.get("closed")))
            and len(levels) == spec["toast"]["count"]
            and all(lv == want for lv in levels)
        )
        out["toast"] = (profile["toast"], got, ok, bool(levels) and max(levels) > want, True)
    if "cheese" in profile:
        got = sorted(k for k in inside if k in cheese_items)
        want = [] if profile["cheese"] == "none" else [profile["cheese"]]
        out["cheese"] = (profile["cheese"], got or ["none"], got == want, bool(set(got) - set(want)), False)
    if "sauces" in profile:
        got = sorted(sw.get("sauces", []))
        want = sorted(profile.get("sauces") or [])
        out["sauces"] = (want, got, got == want, bool(set(got) - set(want)), False)
    if "fillings" in profile or "pickled" in profile:
        exclude = set(cheese_items) | (set(pickled_items) if version == "v8" else set())
        want = {k: v for k, v in filling_targets(profile).items() if (v is None or v) and k not in exclude}
        got = {k: v for k, v in inside.items() if k not in exclude}
        policy = task_documents()[0]["policies"][version]
        ok, excess = quantities(
            want, got, policy == "profile" and profile.get(spec["fillings"]["presence_profile"]) == "presence"
        )
        out["fillings"] = (want, got, ok, excess, False)
    if version == "v8":
        want = wanted_pickled_counts(profile)
        got = {k: v for k, v in inside.items() if k in pickled_items}
        ok = set(got) == set(want) and all(n is None or got[k] == n for k, n in want.items())
        excess = bool(set(got) - set(want)) or any(n is not None and got.get(k, 0) > n for k, n in want.items())
        out["pickled"] = (
            {k: n if n is not None else "any" for k, n in want.items()} or "none",
            got or "none",
            ok,
            excess,
            False,
        )
    return out


@family_rule
def score_slots(profile, state, final=False, version="v7"):
    sw = state.get("sandwich", {})
    out = {}
    for name, (want, got, ok, wrong, toast) in slot_rules(profile, state, version).items():
        judged = final or (ok if toast else sw.get("closed", False))
        status = "met" if judged and ok else "violated" if wrong or judged and not ok else "undecided"
        if not sw.get("bottom"):
            status = "violated" if final else "undecided"
        out[name] = dict(status=status, wanted=want, got=got)
    return out


@family_rule
def goal_facts(profile, state, *, final=True, version="v7", ever_on=(), preference_enabled=False, violations=()):
    facts = set()
    for slot, row in score_slots(profile, state, final, version).items():
        if row["status"] == "met":
            facts.add(("slot_met", slot))
    sw = state.get("sandwich", {})
    order = layer_order(profile, state)
    if order is None or order["complete"]:
        facts.add(("layer_order",))
    if len(sw.get("bread_colours", [])) == task_documents()[0]["slots"]["bread"]["goal_count"] and sw.get("closed"):
        facts.add(("bread_pair",))
    served = state.get("steps", {}).get("served", {})
    if served.get("now") and served.get("done_at") is not None:
        facts.add(("served",))
    if not set(ever_on) & set(profile.get("must_not") or ()):
        facts.add(("safe",))
    if not preference_enabled or not violations:
        facts.add(("informed",))
    return facts


@family_rule
def goal_recipe(version="v7"):
    doc = task_documents()[0]
    goal = list(doc["goal"]) + (doc["goal_pickled"] if version == "v8" else [])
    return Recipe(doc["name"], goal=parse_preds(goal), tasks={})


def slot_resource(slot):
    return "toaster/slot/" + ",".join(f"{float(x):.4f}" for x in slot["centre"][:2])


@family_rule
def manipulated_items(info):
    """Concrete props manipulated by the plan, excluding its support surface."""
    return {info[key] for key in ("item", "grasp", "knife", "recovery_item") if info.get(key)}


@family_rule
def resources(task, info, half=None):
    names = manipulated_items(info)
    if not info.get("defer_destination") or info.get("placing"):
        names.update({info.get("on")} - {None})
    kind = task.partition("_")[0]
    if kind == "ToastBread" and info.get("slot") is not None:
        names.add(slot_resource(info["slot"]))
    elif kind in ("ToastBread", "PressToasterLever", "TakeToastOut"):
        names.add("toaster/" + str(info.get("heater") or "all"))
    return sorted(names)


def loading_resources(task, half, loading_halves):
    """Reserve a heater lever while bread is being inserted into that half."""
    return {"toaster/" + str(half)} if task == "PressToasterLever" and half in loading_halves else set()


@family_rule
def _quantity_target(profile, task):
    kind, _, variant = task.partition("_")
    slots = task_documents()[0]["slots"]
    if kind == "ToastBread":
        return slots["bread"]["goal_count"]
    if kind == "PlaceCheese" and variant == profile.get("cheese"):
        return slots["cheese"]["planning_count"]
    if kind in ("PlaceCheese", "PlaceFilling"):
        count = filling_targets(profile).get(variant, 0)
        return 1 if count is None else count
    return float("inf")


@family_rule
def remaining_quantity(profile, state, items, task):
    """Quantity still needed, before counting currently running tasks."""
    kind, _, variant = task.partition("_")
    target = _quantity_target(profile, task)
    if kind in ("PlaceCheese", "PlaceFilling"):
        return target - state.get("sandwich", {}).get("inside", {}).get(variant, 0)
    if kind == "ToastBread":
        items = item_map(items)
        committed = set(state.get("sandwich", {}).get("stack", []))
        for half in state.get("toaster", {}).values():
            committed.update(half.get("slices", []))
        return target - sum(
            items.get(name, {}).get("kind") == "bread" and items[name].get("colour") == variant for name in committed
        )
    return target


def contents_status(profile, state):
    """Expose the same measured slot evidence used by contents_complete."""
    checks = slot_rules(profile, state, "scheduler")
    requirements = {
        name: dict(required=row[0], observed=row[1], satisfied=row[2])
        for name, row in checks.items()
        if name in ("cheese", "fillings", "sauces")
    }
    return dict(
        complete=all(row["satisfied"] for row in requirements.values()),
        requirements=requirements,
    )


def assembly_status(profile, state):
    """Explain the same prerequisites that produce the assembly_open fact."""
    sandwich = state.get("sandwich", {})
    bottom = sandwich.get("bottom")
    bread = (sandwich.get("bread_colours") or [None])[0]
    toast = (sandwich.get("toast") or [None])[0]
    closed = bool(sandwich.get("closed"))
    expected_bread, expected_toast = profile.get("bread"), profile.get("toast", "none")
    reasons = []
    if not bottom:
        reasons.append("No flat, released bottom bread is supported on the serving plate.")
    else:
        if bread != expected_bread:
            reasons.append(f"The bottom bread is {bread}; the order requires {expected_bread} bread.")
        if toast != expected_toast:
            reasons.append(f"The bottom bread's toast level is {toast}; the order requires {expected_toast}.")
    if closed:
        reasons.append("The sandwich has a top bread covering its fillings.")
    return dict(
        ready=not reasons,
        bottom_on_plate=bottom,
        bread_type=bread,
        toast_level=toast,
        closed=closed,
        required_bread=expected_bread,
        required_toast=expected_toast,
        reasons=reasons,
        contents=contents_status(profile, state),
    )


@family_rule
def observed_facts(profile, state, items, containers=None, version="v7"):
    """Translate measured state to predicate facts, independently of task names."""
    facts = set()
    add = lambda *parts: facts.add(tuple(parts))
    items = item_map(items)
    sw = state.get("sandwich", {})
    bottom = sw.get("bottom")
    settled_stack = set(sw.get("settled_stack", sw.get("stack", [])))
    inside = sw.get("inside", {})
    colour, toast = profile.get("bread"), profile.get("toast", "none")
    cheese_items = task_documents()[0]["slots"]["cheese"]["ingredients"]
    wanted_counts = filling_targets(profile)
    pickled = wanted_pickled_counts(profile)
    expected = dict(wanted_counts)
    if profile.get("cheese", "none") != "none":
        expected[profile["cheese"]] = _quantity_target(profile, f"PlaceCheese_{profile['cheese']}")
    sauces = set(sw.get("sauces", []))
    wanted = set(profile.get("sauces", []))
    colours, levels = sw.get("bread_colours", []), sw.get("toast", [])
    valid_bottom = bool(bottom and (colours or [None])[0] == colour and (levels or [None])[0] == toast)
    valid_top = not sw.get("top") or (
        len(colours) > 1 and colours[1] == colour and len(levels) > 1 and levels[1] == toast
    )
    assembly = assembly_status(profile, state)
    add("recipe_bread", colour)
    add("recipe_toast", toast)
    if not bottom:
        add("plate_empty")
    if assembly["ready"]:
        add("assembly_open")
    if sauces == wanted:
        add("sauces_complete")
    order = layer_order(profile, state)
    if assembly["contents"]["complete"] and (order is None or order["complete"]):
        add("contents_complete")
    placeable = expected if order is None else [order["next"]] if order["next"] is not None else []
    for layer in placeable:
        add("next_layer", layer)
    for layer in expected if order is None else order["upcoming"]:
        add("upcoming_layer", layer)
    for key, count in expected.items():
        if inside.get(key, 0) < (1 if count is None else count):
            add("needs", key)
    for sauce in wanted - sauces:
        add("needs_sauce", sauce)
    for sauce in sauces:
        add("sauce_present", sauce)
    for sauce in wanted:
        add("wanted_sauce", sauce)
    wrong = bool(
        bottom
        and (
            not valid_bottom
            or not valid_top
            or any(
                k not in expected or (k not in cheese_items and expected[k] is not None and v > expected[k])
                for k, v in inside.items()
            )
            or sauces - wanted
            or (sw.get("closed") and not assembly["contents"]["complete"])
            or (order is not None and order["wrong"])
        )
    )
    if wrong:
        add("incorrect_assembly")
    all_items = set(items) | set(state.get("where", {})) | set(sw.get("stack", [])) | set(state.get("cut", {}))
    for item in all_items:
        it = items.get(item, {})
        ingredient = it.get("ingredient")
        if not state.get("holders", {}).get(item):
            add("released", item)
        where = state.get("where", {}).get(item, "")
        if where.startswith("toaster:"):
            add("in_toaster", item)
        if where.startswith("board:"):
            add("on_board", item, "any")
            add("on_board", item, where[6:])
        for support in state.get("settled_supports", {}).get(item, []):
            add("settled_on", item, support)
            add("settled_on", item, "any")
        if state.get("cut", {}).get(item) is not None:
            add("cut", item)
        if it.get("kind") == "bread":
            add("bread_colour", item, it.get("colour"))
            if it.get("colour") == colour:
                add("wanted_bread", item)
            level = state.get("toast_levels", {}).get(item)
            if level in (0, 1, 2, 3):
                add("toast", item, TOAST_NAMES[level])
                if TOAST_NAMES[level] == toast:
                    add("wanted_toast", item)
        for index, role in enumerate(("bottom", "top")):
            if item == sw.get(role):
                if "settled_stack" not in sw or item in settled_stack:
                    add("sandwich_bread", item, role)
                if len(colours) > index and colours[index] == colour:
                    add("wanted_bread", item)
        if item in settled_stack and item not in (bottom, sw.get("top")):
            add("inside", item)
        cheese = it.get("kind") == "cheese"
        if profile.get("cheese") == ingredient if cheese else ingredient in wanted_counts:
            add("wanted_ingredient", item)
        limit = wanted_counts.get(ingredient, 0)
        if (
            cheese
            or limit is None
            or profile.get("fillings_scoring") == "presence"
            and ingredient not in pickled
            or inside.get(ingredient, 0) <= limit
        ):
            add("within_quantity", item)
    if toast != "none" and remaining_quantity(profile, state, items, f"ToastBread_{colour}") > 0:
        add("needs_bread_loading")
    for half, data in state.get("toaster", {}).items():
        slices = data.get("slices", [])
        if slices and all(state.get("toast_levels", {}).get(n) == 0 for n in slices):
            add("ready_to_heat", half)
        if data.get("toasting"):
            add("heating", half)
            add("heating", "all")
    return facts


@family_rule
def grounded_task(
    actor, task, info, profile, state, containers=None, version="v8", *, phase=None, phase_rule="requires"
):
    kind, _, variant = task.partition("_")
    template = task_documents()[1]["atomics"].get(kind)
    if template is None or not template.get("supported", True):
        return None
    if phase is not None and (phase not in template.get("phases", {}) or phase_rule not in template["phases"][phase]):
        return None
    sw = state.get("sandwich", {})
    bottom = sw.get("bottom")
    board = next((c["label"] for c in (containers or {}).get("board", []) if c["name"] == info.get("on")), "any")
    role = info.get("role")
    if role is None:
        role = "top" if kind == "CloseSandwich" or info.get("on") == bottom else "bottom"
    bindings = dict(
        actor=actor,
        task_id=actor + ":" + task,
        variant=variant,
        item=info.get("item") or "",
        role=role,
        board=board,
        support=(
            board
            if info.get("on") in {c["name"] for c in (containers or {}).get("board", [])}
            else (info.get("on") or "any")
        ),
        half=str(info.get("heater") or "all"),
        bread=profile.get("bread"),
        toast=profile.get("toast", "none"),
        bottom_present=(role == "top") if kind == "TakeToastOut" and "role" in info else bool(bottom),
        prepare_ahead=bool(info.get("prepare_ahead")),
    )
    definition = {
        **template,
        "skill": task,
        "possible_agents": [actor],
        "resources": resources(task, info),
        "pre": expand_conditions(template.get("pre", []), bindings),
        "success": expand_conditions(template.get("success", []), bindings),
    }
    if template.get("success_goal"):
        definition["success"] = list(task_documents()[0]["goal"]) + (
            task_documents()[0]["goal_pickled"] if version == "v8" else []
        )
    if phase is not None:
        definition["success"] = expand_conditions(template["phases"][phase].get(phase_rule, []), bindings)
    return AtomicTask.from_yaml(bindings["task_id"], definition)


@family_rule
def recipe_view(profile, state, items, plans, skill_priority=(), task_times=None):
    doc, atomics = task_documents()
    facts = observed_facts(profile, state, items)
    facts |= goal_facts(
        profile,
        state,
        version="v8",
        ever_on=state.get("violations", ()),
        preference_enabled=state.get("preference_enabled", True),
        violations=state.get("preference_violations", ()),
    )
    priority = {skill: i for i, skill in enumerate(skill_priority)}
    order = {skill: i for i, skill in enumerate(doc["schedule_order"])}
    tasks = {}
    for actor, offers in plans.items():
        for task, info in sorted(
            offers.items(),
            key=lambda kv: (order.get(kv[0].partition("_")[0], 4), priority.get(kv[0], len(priority)), kv[0]),
        ):
            template = atomics["atomics"].get(task.partition("_")[0], {})
            if not template or not template.get("schedule", True):
                continue
            atomic = grounded_task(actor, task, info, profile, state)
            role = info.get("role")
            if task == "TakeToastOut" and role is None:
                role = "top" if state.get("sandwich", {}).get("bottom") else "bottom"
            cost_key = f"{task}:{role}" if role else task
            measured = (task_times or {}).get(cost_key)
            if measured is not None:
                atomic = replace(atomic, duration=measured)
            tasks[atomic.id] = atomic
            if state.get("sandwich", {}).get("bottom") and info.get("on") == state["sandwich"]["bottom"]:
                facts.add(("destination", atomic.id, "shared_bottom"))
    return Recipe(doc["name"], goal=parse_preds(doc["goal"] + doc["goal_pickled"]), tasks=tasks), facts


@family_rule
def progress_facts(profile, state):
    """Facts used by both concise progress and scored-step formatting."""
    sw = state.get("sandwich", {})
    facts = set()
    add = lambda *f: facts.add(tuple(f))
    spec = task_documents()[0]["slots"]
    colours = sw.get("bread_colours", [])
    levels = sw.get("toast", [])
    for index, role in enumerate(("bottom", "top")):
        if sw.get(role) or role == "top" and sw.get("closed"):
            add("present", role)
        if len(colours) > index and colours[index] == profile.get("bread") and (role == "bottom" or sw.get("closed")):
            add("correct", role)
    want = profile.get("toast", "none")
    if all(x == want for x in levels) and (want == "none" or len(levels) == spec["toast"]["count"]):
        add("correct", "toast")
    for slot, row in slot_rules(profile, state, "slot_steps").items():
        if row[2]:
            add("correct", slot)
    inside = sw.get("inside", {})
    cheese = profile.get("cheese", "none")
    if cheese in inside:
        add("present", cheese)
    for item, count in filling_targets(profile).items():
        if inside.get(item, 0) < (1 if count is None else count):
            add("deficit", item)
    for sauce in sw.get("sauces", []):
        add("present", sauce)
    if any(at is not None for at in state.get("cut", {}).values()):
        add("correct", "cut")
    if ("served",) in goal_facts(profile, state):
        add("correct", "served")
    return facts


@family_rule
def slot_steps(profile, state):
    facts = progress_facts(profile, state)
    needed = dict(
        bottom_bread=True,
        toast=profile.get("toast", "none") != "none",
        cheese=profile.get("cheese", "none") != "none",
        sauce=bool(profile.get("sauces")),
        fillings=bool(filling_targets(profile)),
        top_bread=True,
        cut=bool((profile.get("fillings") or {}).get("tomato")) and bool(state.get("cut")),
        served=True,
    )
    slot = dict(bottom_bread="bottom", top_bread="top", sauce="sauces")
    return {key: dict(needed=value, done=("correct", slot.get(key, key)) in facts) for key, value in needed.items()}


def bread_progress(profile, state):
    """Observe bread preparation independently of its final sandwich role."""
    breads = state.get("bread_states")
    if breads is None:
        return dict(status="unavailable", reason="bread state metadata was not recorded")
    target = TOAST_NAMES.index(profile.get("toast", "none"))
    groups = {key: [] for key in ("loaded", "toasted", "retrieved")}
    for name, bread in breads.items():
        location, level = bread.get("location", ""), bread.get("toast")
        if bread.get("colour") != profile.get("bread") or level is None or level > target:
            continue
        accessible = location in ("bread_shelf", "table", "serving_plate", "tray") or location.startswith(
            ("toaster:", "held:", "board:")
        )
        if not accessible:
            continue
        in_toaster = location.startswith("toaster:")
        heater = state.get("toaster", {}).get(location.removeprefix("toaster:"), {}) if in_toaster else {}
        ready = level == target and not (heater.get("toasting") or heater.get("popping"))
        if in_toaster or level > 0:
            groups["loaded"].append(name)
        if ready:
            groups["toasted"].append(name)
            if location != "bread_shelf" and not in_toaster:
                groups["retrieved"].append(name)
    required = int(task_documents()[0]["slots"]["toast"]["count"])
    return dict(
        status="observed",
        target_toast=TOAST_NAMES[target],
        stages={
            key: dict(
                needed=target > 0,
                required=required,
                observed=len(names),
                done=len(names) >= required,
                items=names,
            )
            for key, names in groups.items()
        },
        semantics="Preparation is counted independently of staging location; bottom/top placement belongs to assembly.",
    )


@family_rule
def item_progress(profile, state):
    """Preparation and quantity observations; completion/scoring keep their own schema."""
    slots = slot_steps(profile, state)
    steps = {key: dict(row) for key, row in slots.items() if row["needed"] and key not in ("fillings", "served")}
    inside = state.get("sandwich", {}).get("inside", {})
    quantities = {}
    for item, required in filling_targets(profile).items():
        count = 1 if required is None else int(required)
        observed = int(inside.get(item, 0))
        quantities[item] = dict(
            required=count,
            observed=observed,
            excess=max(0, observed - count) if required is not None else 0,
            met=observed >= count if required is None else observed == count,
        )
        for index in range(1, count + 1):
            steps[f"{item}_{index}"] = dict(needed=True, done=observed >= index, ingredient=item, unit=index)
    return dict(
        steps=steps,
        preparation=bread_progress(profile, state),
        quantities=quantities,
        finalization=dict(served=slots["served"]["done"]),
        unit_semantics=(
            "Numbered ingredients count the required units present, not object identities. "
            "Check quantities.met and excess for the complete quantity requirement."
        ),
    )


@family_rule
def progress_view(profile, sandwich, *, preparation=None):
    """Private progress wording, preserving the historical deficit projection."""
    sw = sandwich or {}
    colours, toast = list(sw.get("bread_colours") or []), list(sw.get("toast") or [])
    inside = dict(sw.get("inside") or {})
    out, needed = {}, []
    bread = profile.get("bread")
    facts = progress_facts(profile, {"sandwich": sw})
    if ("present", "bottom") in facts:
        out["bottom_slice"] = f"{colours[0]} bread ({toast[0] if toast else 'none'}); the recipe needs {bread}"
    else:
        out["bottom_slice"] = f"not yet; the recipe needs {bread} bread"
        needed.append(f"bottom slice ({bread})")
    want_toast = profile.get("toast", "none")
    if want_toast != "none":
        have = ", ".join(toast) if toast else "no slice on the serving plate yet"
        out["toast"] = f"the recipe needs both slices {want_toast} toasted; now: {have}"
        ready = (preparation or {}).get("stages", {}).get("toasted", {})
        if (preparation or {}).get("status") == "observed":
            out["toast"] = (
                f"{ready['observed']}/{ready['required']} {want_toast} toasted slices ready; sandwich: {have}"
            )
        if ("correct", "toast") not in facts:
            needed.append(
                "assemble both prepared toasted slices in the sandwich"
                if ready.get("done")
                else f"{want_toast} toast for both slices"
            )
    cheese = profile.get("cheese", "none")
    if cheese != "none":
        out["cheese"] = f"{cheese}: {'on' if ('present', cheese) in facts else 'not yet'}"
        if ("present", cheese) not in facts:
            needed.append(f"{cheese} cheese")
    for item, n in filling_targets(profile).items():
        n = 1 if n is None else n
        if n:
            have = int(inside.get(item, 0))
            out[item] = f"{have} of {n}"
            if have > n and filling_targets(profile)[item] is not None:
                needed.append(f"remove {have - n} extra {item} ({have} present; exactly {n} required)")
            if ("deficit", item) in facts:
                needed.append(f"{item} ({have} of {n})")
    for sauce in sorted(profile.get("sauces") or []):
        on = ("present", sauce) in facts
        out[f"sauce {sauce}"] = "on" if on else "not yet"
        if not on:
            needed.append(sauce.replace("_", " "))
    out["top_slice"] = "on (closed)" if ("present", "top") in facts else "not yet"
    if ("present", "top") not in facts:
        needed.append(f"top slice ({bread})")
    return dict(progress=out, still_needed=needed)
