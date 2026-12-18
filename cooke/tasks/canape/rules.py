"""Observed canape predicates and grounded YAML tasks (task family ``canape``, configs/tasks/canape/engine).

state_rules dispatches here when the active task.yaml says ``family: canape``. The inputs are the same as the sandwich
rules': the hidden profile, the observed state (state_base.StateBase.observe, which adds ``state["canape"]`` when the
layout has ``targets.canape_plate``), the items and the containers. Nothing here asserts an effect: every fact comes
from the observation.

``state["canape"]``::

    slots:    {canape_1: {kind: salmon, base: cracker_2 | None, cheese: bool, toppings: {salmon: [names], caper: [..]},
                          complete: bool, members: [names on that place]}, ...}
    rolled:   {salmon item -> bool}
    cheese_on: {base item -> dab count}
    boards:   {board label -> [items on it]}
    nothing_held: bool
"""

from __future__ import annotations

from dataclasses import replace

from cooke.state_engine.core.predicates import expand_conditions, parse_preds
from cooke.state_engine.core.schema import AtomicTask, Recipe

PLACE_RESOURCE = "plate/place/"
CANAPE_PREDICATES = frozenset(
    {
        "slot_free",
        "slot_kind",
        "base_in_slot",
        "base_on_menu_plate",
        "cheese_on",
        "no_cheese",
        "rolled",
        "unrolled",
        "board_free",
        "needs_topping",
        "topping_present",
        "topping_in_slot",
        "complete",
        "nothing_held",
        "tool_released",
        "slot_base",
        "requires_cream",
        "next_layer",
        "own_set",
        "source_available",
        "menu_on_plate",
        "clutter_on_plate",
        "off_menu_plates",
        "crowding_base",
        "plate_has_room",
        "misaligned_top",
        "top_over_misaligned",
        "top_requires_removal",
        "layers_aligned",
        "restorable",
        "dish_displaced",
        "dish_home",
    }
)


def _docs():
    from cooke.tasks.state_rules import task_documents

    return task_documents()


def exact_topping_counts(doc, place, row):
    """Reject extra recipe layers in either multi-canape goal and slot report."""
    if doc.get("name") not in ("canape_3x3", "canape_3x2"):
        return True
    recipe = doc.get("canapes", {}).get(doc.get("slots", {}).get(place), {})
    wanted = {name: int(count) for name, count in recipe.get("toppings", {}).items()
              if int(count) > 0}
    got = {name: len(items) for name, items in row.get("toppings", {}).items() if items}
    return got == wanted


def recovery_members(canape, place, row):
    """Human recovery order, only when it is a permutation of measured members."""
    members = list(row.get("members") or [])
    measured = canape.get("recovery_order", {}).get(place)
    if measured is not None and len(measured) == len(members) and set(measured) == set(members):
        return list(measured)
    return members


def surplus_layer_root(doc, place, row, members=None):
    """Lowest observed surplus topping; remove its covers before removing it.

    Uses the same observed recipe-layer order as TakeOffLayer. This is a human
    recovery candidate, not a change to the observation or success evidence.
    """
    if doc.get("name") not in ("canape_3x3", "canape_3x2"):
        return None
    recipe = doc.get("canapes", {}).get(doc.get("slots", {}).get(place), {})
    kinds = {name: kind for kind, names in row.get("toppings", {}).items() for name in names}
    seen = {}
    for name in row.get("members", []) if members is None else members:
        kind = kinds.get(name)
        if kind is None:
            continue
        seen[kind] = seen.get(kind, 0) + 1
        if seen[kind] > max(0, int(recipe.get("toppings", {}).get(kind, 0))):
            return name
    return None


def item_map(items):
    return items if isinstance(items, dict) else {it["name"]: it for it in items}


def context_unknown(context):
    return frozenset() if context else frozenset({"safe"})


def unknown_predicates(state):
    """Required observation fields absent from an otherwise live snapshot."""
    unknown = set()
    if "holders" not in state:
        unknown.update({"released", "tool_released", "nothing_held"})
    if "where" not in state:
        unknown.update({"on_board", "board_free", "source_available"})
    if "canape" not in state:
        unknown.update(CANAPE_PREDICATES)
    return frozenset(unknown)


def observed_facts(profile, state, items, containers=None, version="v7"):
    """Translate the measured state to predicate facts, independently of task names."""
    facts = set()
    add = lambda *parts: facts.add(tuple(parts))  # noqa: E731
    items = item_map(items)
    doc = _docs()[0]
    kinds, recipes = doc.get("slots", {}), doc.get("canapes", {})
    canape = state.get("canape") or {}
    slots = canape.get("slots", {})
    holders = state.get("holders", {})
    for place, kind in kinds.items():
        add("slot_kind", place, kind)
        recipe = recipes.get(kind) or {}
        add("slot_base", place, recipe.get("base", ""))
        plate = (slots.get(place) or {}).get("plate")
        for name in canape.get("plate_base_items", {}).get(plate, []):
            if items.get(name, {}).get("ingredient") == recipe.get("base"):
                add("base_on_menu_plate", name, place)
        if recipe.get("cheese"):
            add("requires_cream", place)
        if place not in slots:
            continue
        row = slots.get(place) or {}
        base = row.get("base")
        if base is None:
            add("slot_free", place)
        else:
            add("base_in_slot", base, place)
        wanted = (recipes.get(kind) or {}).get("toppings", {})
        tops = row.get("toppings", {})
        if base and (row.get("cheese") or not recipe.get("cheese")) and not surplus_layer_root(doc, place, row):
            for ingredient in recipe.get("order", list(wanted)):
                if len(tops.get(ingredient, [])) < int(wanted.get(ingredient, 1)):
                    add("next_layer", place, ingredient)
                    break
        for topping, count in wanted.items():
            have = tops.get(topping, [])
            if len(have) < int(count):
                add("needs_topping", place, topping)
            if have:
                add("topping_present", place, topping)
            for name in have:
                add("topping_in_slot", name, place)
        if row.get("complete") and exact_topping_counts(doc, place, row):
            add("complete", place)
    for name, count in canape.get("cheese_on", {}).items():
        enough = (float(canape.get("cream_volume_ml", {}).get(name, 0)) >= float(canape["min_volume_ml"])
                  if canape.get("min_volume_ml") is not None
                  else count >= int(canape.get("min_dabs", 3)))
        add("cheese_on" if enough else "no_cheese", name)
    for plate, names in canape.get("plate_clutter", {}).items():
        for name in names:
            add("clutter_on_plate", name, plate)
    crowding = {n for names in canape.get("plate_crowding", {}).values() for n in names}
    blocked_plates = {p for key in ("plate_crowding", "plate_clutter") for p, names in canape.get(key, {}).items() if names}
    for plate in {row.get("plate") for row in slots.values() if row.get("plate")} - blocked_plates:
        add("plate_has_room", plate)
    for place, row in slots.items():
        if row.get("base") in crowding:
            add("crowding_base", row["base"], place)
    bound = {row.get("base") for row in slots.values()}
    for plate, names in canape.get("plate_crowding", {}).items():
        for name in names:
            if name in bound:
                continue
            for place, row in slots.items():
                if row.get("plate") == plate and not row.get("base"):
                    add("crowding_base", name, place)
    for plate, names in canape.get("plate_restorable", {}).items():
        for name in names:
            what = name.split("_h_")[0].split("_r_")[0]
            for place, row in slots.items():
                if row.get("plate") == plate and ("next_layer", place, what) in facts:
                    add("restorable", name, place)
    misaligned = canape.get("layer_misaligned", {})
    for place, row in slots.items():
        members = recovery_members(canape, place, row)
        if not row.get("base"):
            continue
        bad = [i for i, n in enumerate(members) if n in misaligned.get(place, [])]
        surplus = surplus_layer_root(doc, place, row, members)
        access_blocked = bool(set(members) & set(canape.get("recovery_blocking_layers", {}).get(place, [])))
        if row["base"] in crowding:
            if members:
                add("top_over_misaligned", members[-1], place)
        elif not bad:
            add("layers_aligned", place)
        elif bad[0] == len(members) - 1:
            if not canape.get("clutter_on_canape", {}).get(place) and not access_blocked and not surplus:
                add("misaligned_top", members[-1], place)
        else:
            add("top_over_misaligned", members[-1], place)
        if members and (surplus or access_blocked or ("top_over_misaligned", members[-1], place) in facts):
            add("top_requires_removal", members[-1], place)
    on_plates = {n for key in ("plate_food", "plate_clutter") for names in canape.get(key, {}).values() for n in names}
    for name in items:
        if name not in on_plates:
            add("off_menu_plates", name)
    for name in canape.get("dish_displaced", []):
        add("dish_displaced", name)
    for name in canape.get("dish_places", {}):
        if name not in canape.get("dish_held", []):
            add("released", name)
    for name in canape.get("dish_home", []):
        add("dish_home", name)
    for name, rolled in canape.get("rolled", {}).items():
        add("rolled" if rolled else "unrolled", name)
    boards = canape.get("boards", {})
    for c in (containers or {}).get("board", []):
        if not boards.get(c["label"]):
            add("board_free", c["label"])
    all_items = set(items) | set(state.get("where", {}))
    for item in all_items:
        it = items.get(item, {})
        for actor, tag in doc.get("actor_sets", {}).items():
            if f"_{tag}_" in item:
                add("own_set", actor, item)
        if not holders.get(item):
            add("released", item)
            if it.get("kind") == "tool":
                add("tool_released", it.get("ingredient") or item)
        where = state.get("where", {}).get(item, "")
        if where == "tray" or where == "bread_shelf" or where.startswith("bowl:"):
            add("source_available", item)
        if where.startswith("board:"):
            add("on_board", item, "any")
            add("on_board", item, where[6:])
    if canape.get("nothing_held", not holders):
        add("nothing_held")
    return facts


def goal_facts(profile, state, *, final=True, version="v7", ever_on=(), preference_enabled=False, violations=()):
    doc = _docs()[0]
    facts = set()
    for place, row in (state.get("canape") or {}).get("slots", {}).items():
        if (row.get("complete") and (not final or row.get("base_served", True))
                and exact_topping_counts(doc, place, row)):
            facts.add(("complete", place))
    canape = state.get("canape") or {}
    slots = canape.get("slots", {})
    for plate, serving in doc.get("serving", {}).items():
        menu = serving["menu"]
        places = [place for place, kind in doc["slots"].items() if kind == menu]
        rows = [slots.get(place, {}) for place in places]
        all_food = [name for row in rows for name in [row.get("base"), *row.get("members", [])] if name]
        expected_food = set(all_food)
        plate_food = canape.get("plate_food")
        plate_base_count = canape.get("plate_base_count")
        if (len(rows) == int(serving["count"])
                and all(("complete", place) in facts
                        and row.get("kind") == menu
                        and row.get("plate") == plate and row.get("base")
                        for place, row in zip(places, rows))
                and len({row["base"] for row in rows}) == len(rows)
                and len(all_food) == len(expected_food)
                and (plate_food is None or set(plate_food.get(plate, [])) == expected_food)
                and (plate_base_count is None or plate_base_count.get(plate, 0) == int(serving["count"]))
                and not canape.get("plate_clutter", {}).get(plate)):
            facts.add(("menu_on_plate", menu, plate))
    if (state.get("canape") or {}).get("nothing_held", not state.get("holders")):
        facts.add(("nothing_held",))
    if not set(ever_on) & set(profile.get("must_not") or ()):
        facts.add(("safe",))
    return facts


def validate_serving_layout(doc, plates):
    """Reject a layout that cannot satisfy the task's menu/plate contract."""
    serving = doc.get("serving", {})
    if not serving:
        return
    if set(plates) != set(doc["slots"]):
        raise ValueError("Canapé recipe slots differ from the scene slots")
    menus = [row["menu"] for row in serving.values()]
    if len(set(menus)) != len(menus) or set(menus) != set(doc["slots"].values()):
        raise ValueError("Each canapé menu must have one designated plate")
    for plate, row in serving.items():
        places = [place for place, kind in doc["slots"].items() if kind == row["menu"]]
        if len(places) != int(row["count"]) or any(plates[place] != plate for place in places):
            raise ValueError(f"Canapé menu plate or quantity mismatch: {plate}")


def goal_recipe(version="v7"):
    doc = _docs()[0]
    return Recipe(doc["name"], goal=parse_preds(doc["goal"]), tasks={})


def manipulated_items(info):
    return {info[key] for key in ("item", "grasp", "tool", "recovery_item") if info.get(key)}


def resources(task, info, half=None):
    names = manipulated_items(info)
    if info.get("place"):
        names.add(PLACE_RESOURCE + str(info["place"]))
    if task.startswith(("PlaceCracker_", "PlaceCucumber_")) and info.get("on"):
        names.add("plate/base-placement/" + str(info["on"]))
    if info.get("board"):
        names.add("board/" + str(info["board"]))
    if info.get("bowl"):
        names.add("bowl/" + str(info["bowl"]))
    return sorted(names)


def _quantity_target(profile, task):
    return float("inf")


def remaining_quantity(profile, state, items, task):
    return float("inf")


def grounded_task(actor, task, info, profile, state, containers=None, version="v8", *, phase=None, phase_rule="requires"):
    kind, _, variant = task.partition("_")
    template = _docs()[1]["atomics"].get(kind)
    if template is None or not template.get("supported", True):
        return None
    if phase is not None and phase not in template.get("phases", {}):
        return None
    bindings = dict(
        actor=info.get("actor", actor),
        task_id=actor + ":" + task,
        variant=variant,
        item=info.get("item") or "",
        slot=info.get("place") or "",
        target=info.get("target") or "",
        board=info.get("board") or "any",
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
        definition["success"] = list(_docs()[0]["goal"])
    if phase is not None:
        definition["success"] = expand_conditions(template["phases"][phase]["requires"], bindings)
    return AtomicTask.from_yaml(bindings["task_id"], definition)


def recipe_view(profile, state, items, plans, skill_priority=(), task_times=None):
    doc, atomics = _docs()
    facts = observed_facts(profile, state, items)
    facts |= goal_facts(profile, state, ever_on=state.get("violations", ()))
    priority = {skill: i for i, skill in enumerate(skill_priority)}
    order = {skill: i for i, skill in enumerate(doc.get("schedule_order", []))}
    tasks = {}
    for actor, offers in plans.items():
        for task, info in sorted(
            offers.items(),
            key=lambda kv: (order.get(kv[0].partition("_")[0], 99), priority.get(kv[0], len(priority)), kv[0]),
        ):
            template = atomics["atomics"].get(task.partition("_")[0], {})
            if not template or not template.get("schedule", True):
                continue
            atomic = grounded_task(actor, task, info, profile, state)
            measured = (task_times or {}).get(task)
            if measured is not None:
                atomic = replace(atomic, duration=measured)
            tasks[atomic.id] = atomic
    return Recipe(doc["name"], goal=parse_preds(doc["goal"]), tasks=tasks), facts


def slot_rules(profile, state, version="v7"):
    """Per place: (wanted, got, ok, wrong, _) in the sandwich report's shape."""
    doc = _docs()[0]
    out = {}
    for place, row in (state.get("canape") or {}).get("slots", {}).items():
        kind = doc.get("slots", {}).get(place)
        recipe = doc.get("canapes", {}).get(kind, {})
        counts = {k: len(v) for k, v in row.get("toppings", {}).items()}
        if doc.get("actor_sets"):
            got = dict(base=row.get("base"), cream_cheese=row.get("cheese"), toppings=counts)
        else:
            got = dict(base=row.get("base"), cheese=row.get("cheese"), **counts)
        out[place] = (recipe, got, bool(row.get("complete"))
                      and exact_topping_counts(doc, place, row), False, False)
    return out


def score_slots(profile, state, final=False, version="v7"):
    return {
        place: dict(status="met" if ok else "undecided", wanted=want, got=got)
        for place, (want, got, ok, _, _) in slot_rules(profile, state, version).items()
    }


def progress_facts(profile, state):
    facts = set()
    for place, row in (state.get("canape") or {}).get("slots", {}).items():
        if row.get("base"):
            facts.add(("present", place))
        if row.get("complete"):
            facts.add(("correct", place))
    return facts


def slot_steps(profile, state):
    doc = _docs()[0]
    facts = progress_facts(profile, state)
    return {place: dict(needed=True, done=("correct", place) in facts) for place in doc.get("slots", {})}


def item_progress(profile, state):
    """Report each logical canape separately; coordinates are never progress keys."""
    doc = _docs()[0]
    observed = (state.get("canape") or {}).get("slots", {})
    steps, quantities = {}, {}
    for place, kind in doc.get("slots", {}).items():
        row = observed.get(place, {})
        recipe = doc["canapes"][kind]
        steps[place] = dict(
            needed=True, done=bool(row.get("complete")) and exact_topping_counts(doc, place, row), menu=kind,
        )
        steps[f"{place}/base"] = dict(needed=True, done=bool(row.get("base")), ingredient=recipe["base"])
        if recipe.get("cheese"):
            steps[f"{place}/cream_cheese"] = dict(needed=True, done=bool(row.get("cheese")))
        for ingredient, required in recipe.get("toppings", {}).items():
            count = len(row.get("toppings", {}).get(ingredient, []))
            key = f"{place}/{ingredient}"
            quantities[key] = dict(required=int(required), observed=count, excess=max(0, count - int(required)),
                                   met=count == int(required))
            steps[key] = dict(needed=bool(required), done=count == int(required), ingredient=ingredient)
    return dict(
        steps=steps, quantities=quantities, finalization={},
        unit_semantics=("Each canape ID identifies one recipe instance, not a fixed plate position. "
                        "Layers count only observed members of that instance; final success also checks menu plates, "
                        "unique objects, exact quantities, released hands and safety."),
    )


def progress_view(profile, canape, *, preparation=None):
    doc = _docs()[0]
    out, needed = {}, []
    for place, kind in doc.get("slots", {}).items():
        row = (canape or {}).get("slots", {}).get(place, {})
        if row.get("complete"):
            out[place] = f"{kind} canape done"
        else:
            have = []
            if row.get("base"):
                have.append(row["base"])
            if row.get("cheese"):
                have.append("cream cheese")
            have += [f"{len(v)} {k}" for k, v in row.get("toppings", {}).items()]
            out[place] = f"{kind} canape: " + (", ".join(have) if have else "empty")
            needed.append(f"{place} ({kind})")
    return dict(progress=out, still_needed=needed)
