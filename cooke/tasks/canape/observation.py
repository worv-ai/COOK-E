"""The Canapé recipe and observation as the models read them. Nothing here chooses, costs or judges success.

The State Engine names the six canapes canape_1, 2, 4, 5, 7 and 8 (with gaps), the menus salmon, shrimp and hamcheese,
the pieces <ingredient>_h_<n> / <ingredient>_r_<n> (the person's set and the robot's), and the dishes sauce_bowl_h_<n>
(with gaps) and cracker_source_h_<n>. :class:`CanapeNames` gives the model plain names instead: salmon_canape_1,
ham_and_cheese_canape_2, your_cracker_3, robot_herb_cheese_1, your_bowl_4, your_cracker_dish_1. The records, the
scorer and the scripted references keep the engine's names; a model's command is mapped back before it runs.
"""

import json
import re
from copy import deepcopy

COMPLETION = (
    "Make exactly the number of canapes of each kind that the shared recipe names, each anywhere on the plate for "
    "its kind, "
    "and leave nothing in a hand. A canape's name (such as salmon_canape_1) names one canape, not a fixed spot on the "
    "plate; different canapes may be built in any order, but each keeps its recipe's layer order."
)
MENU_WORDS = {"hamcheese": "ham_and_cheese"}


def recipe_payload(task_doc):
    return deepcopy({key: task_doc[key] for key in
                     ("slots", "canapes", "serving", "cheese", "goal") if key in task_doc})


def shared_recipe(task_doc):
    return ("Shared recipe (both partners receive exactly this specification): "
            + json.dumps(recipe_payload(task_doc), ensure_ascii=False, sort_keys=True)
            + ". " + COMPLETION)


def fields(observed, task_doc, scheduling, available, actor="0"):
    """Every canape of one snapshot and only the bindings of the tasks offered now."""
    scheduling = scheduling or {}
    bindings = scheduling.get("candidate_bindings", {}).get(actor, {})
    return dict(
        canape=deepcopy(observed.get("canape") or {}),
        recipe=recipe_payload(task_doc),
        slot_options=deepcopy(scheduling.get("slot_options", {}).get(actor, {})),
        candidate_bindings={task: deepcopy(info) for task, info in bindings.items()
                            if task in available and available[task] == ""},
        candidate_resources={task: deepcopy(scheduling.get("resources", {}).get(f"{actor}:{task}", []))
                             for task, why in available.items() if why == ""},
        reservation_scope="the persons' tasks only; the robot's motions do not reserve a canape",
    )


def _side(word_of: dict, side: str) -> str:
    return word_of.get(side, side)


class CanapeNames:
    """Engine names <-> the plain names a model reads (module docstring). ``task_doc``: the engine's task.yaml (None:
    nothing is renamed); ``dishes``: the scene's dish names (canape skills.dishes); ``sides``: the word for each set,
    e.g. {"h": "your", "r": "robot"} for the H-R person, {"h": "person", "r": "robot"} for the robot's planner."""

    def __init__(self, task_doc=None, dishes=(), sides=None):
        self.sides = dict(sides or {"h": "your", "r": "robot"})
        self.letters = {word: letter for letter, word in self.sides.items()}
        self.slots, self.back_slots = {}, {}
        kinds = []
        if task_doc:
            by_menu = {}
            for place, menu in (task_doc.get("slots") or {}).items():
                by_menu.setdefault(menu, []).append(place)
            for menu, places in by_menu.items():
                for k, place in enumerate(sorted(places, key=lambda p: int(re.sub(r"\D", "", p) or 0)), 1):
                    name = f"{MENU_WORDS.get(menu, menu)}_canape_{k}"
                    self.slots[place], self.back_slots[name] = name, place
            for recipe in (task_doc.get("canapes") or {}).values():
                kinds += [recipe.get("base"), *(recipe.get("toppings") or {})]
        self.kinds = sorted({k for k in kinds if k}, key=len, reverse=True)
        self.dishes, self.back_dishes = {}, {}
        for letter in sorted({m.group(1) for d in dishes if (m := re.fullmatch(r"sauce_bowl_([a-z])_\d+", d))}):
            bowls = sorted((d for d in dishes if re.fullmatch(rf"sauce_bowl_{letter}_\d+", d)),
                           key=lambda d: int(d.rsplit("_", 1)[1]))
            for k, dish in enumerate(bowls, 1):
                name = f"{_side(self.sides, letter)}_bowl_{k}"
                self.dishes[dish], self.back_dishes[name] = name, dish
        for dish in dishes:
            found = re.fullmatch(r"cracker_source_([a-z])_(\d+)", dish)
            if found:
                name = f"{_side(self.sides, found.group(1))}_cracker_dish_{found.group(2)}"
                self.dishes[dish], self.back_dishes[name] = name, dish
        edge = r"(?<![A-Za-z0-9])"
        tail = r"(?![A-Za-z0-9])"
        self._slot = re.compile(edge + "(" + "|".join(map(re.escape, self.slots)) + ")" + tail) if self.slots else None
        self._back_slot = (re.compile(edge + "(" + "|".join(map(re.escape, self.back_slots)) + ")" + tail)
                           if self.back_slots else None)  # fmt: skip
        self._dish = (re.compile(edge + "(" + "|".join(map(re.escape, self.dishes)) + ")" + tail)
                      if self.dishes else None)  # fmt: skip
        self._back_dish = (re.compile(edge + "(" + "|".join(map(re.escape, self.back_dishes)) + ")" + tail)
                           if self.back_dishes else None)  # fmt: skip
        kinds = "|".join(map(re.escape, self.kinds))
        self._item = re.compile(edge + f"({kinds})_([a-z])_(\\d+)" + tail) if self.kinds else None
        words = "|".join(map(re.escape, sorted(self.letters, key=len, reverse=True)))
        self._back_item = re.compile(edge + f"({words})_({kinds})_(\\d+)" + tail) if self.kinds else None
        self._menu = re.compile(edge + "(" + "|".join(map(re.escape, MENU_WORDS)) + ")" + tail) if task_doc else None

    def text(self, value: str) -> str:
        """One string in the model's names."""
        if self._slot is not None:
            value = self._slot.sub(lambda m: self.slots[m.group(1)], value)
        if self._dish is not None:
            value = self._dish.sub(lambda m: self.dishes[m.group(1)], value)
        if self._item is not None:
            value = self._item.sub(lambda m: f"{_side(self.sides, m.group(2))}_{m.group(1)}_{m.group(3)}", value)
        if self._menu is not None:
            value = self._menu.sub(lambda m: MENU_WORDS[m.group(1)], value)
        return value

    def engine_text(self, value: str) -> str:
        """One string of a model's command in the engine's names (the inverse of :meth:`text` for its ids)."""
        if self._back_slot is not None:
            value = self._back_slot.sub(lambda m: self.back_slots[m.group(1)], value)
        if self._back_dish is not None:
            value = self._back_dish.sub(lambda m: self.back_dishes[m.group(1)], value)
        if self._back_item is not None:
            value = self._back_item.sub(lambda m: f"{m.group(2)}_{self.letters[m.group(1)]}_{m.group(3)}", value)
        return value

    def model(self, value):
        """``value`` (nested dicts, lists, strings; dict keys too) in the model's names."""
        return self._visit(value, self.text)

    def engine(self, value):
        """``value`` in the engine's names."""
        return self._visit(value, self.engine_text)

    def _visit(self, value, fn):
        if isinstance(value, str):
            return fn(value)
        if isinstance(value, list):
            return [self._visit(v, fn) for v in value]
        if isinstance(value, tuple):
            return tuple(self._visit(v, fn) for v in value)
        if isinstance(value, dict):
            return {fn(k) if isinstance(k, str) else k: self._visit(v, fn) for k, v in value.items()}
        return value
