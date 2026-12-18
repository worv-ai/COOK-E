"""Counted order wording for the Fruit person's prompt (``FRUIT_ORDER_COUNTED=1``, the benchmark's setting).

The goal is making four fruit skewers instead of one skewer for each of four people. The task is unchanged
(fruit_skewer.profile.sample_pattern4x4 draws the same skewers per seed); fruit_skewer.profile gives the ordered
skewers neutral labels and counts, and fruit_skewer.qwen_person puts the counts in the person's ``order``. This module
rewrites the per-person sentences of the system prompt and of the per-turn reply guide into counted wording. Every
system-prompt phrase must be present (a missing one raises), so a later change of the text cannot leave a per-person
sentence behind silently.
"""

from __future__ import annotations

import os

ENABLED = os.environ.get("FRUIT_ORDER_COUNTED") == "1"

_ORDER = ("whose skewer is whose and each one's fruits from the handle end to the tip (usually the house pattern; today "
          "one or two of them differ by one fruit, see notes), the places that must be exactly right, and the fruits "
          "nobody may have.")  # fmt: skip
_ORDER_COUNTED = ("how many skewers of each fruit sequence (count, fruits_handle_to_tip, from the handle end to the tip), "
                  "the places that must be exactly right, and the fruits no skewer may have.")  # fmt: skip

SYSTEM = (
    ("make the fruit skewers on the serving plate efficiently",
     "make the four fruit skewers on the serving plate efficiently"),
    ("You are a person making fruit skewers, one for each of four people, at the kitchen table, together with a "
     "two-armed robot standing across the table.",
     "You are a person making four fruit skewers at the kitchen table, together with a two-armed robot standing across "
     "the table."),
    ("today's order (human_engine.order): " + _ORDER, "today's order (human_engine.order): " + _ORDER_COUNTED),
    ("such as fruit skewers, one for each person, not every skewer's fruits", "such as four fruit skewers, not every "
     "skewer's fruits"),
)  # fmt: skip

TURN = (
    ("state the dish (fruit skewers, one per person)", "state the dish (four fruit skewers)"),
    ("one person's skewer -> its fruits handle end first", "one kind of skewer -> its fruits handle end first"),
)  # fmt: skip

SYSTEM_TYPES = (
    ("today's order (human_engine.order): " + _ORDER_COUNTED + " Each skewer must end up with exactly its fruits; keep "
     "the order too where you can.",
     "today's order (human_engine.order): four fruit skewers, two of each of two types (skewer_types: how many "
     "skewers of each type and the type's three fruits), and the fruits no skewer may have. The fruits may go on a "
     "skewer in any order: each skewer must end up with exactly the three fruits of its type."),
    ("Pieces go on at the tip and slide toward the handle, so the FIRST piece you put on ends up nearest the handle: "
     "put them on in the ordered sequence, handle end first",
     "Pieces go on at the tip and slide toward the handle; a skewer's three fruits may go on in any order"),
    ("serve it only when it matches an ordered skewer still needed",
     "serve it only when it has the three fruits of a skewer type still needed"),
    ("Pieces go on a skewer at its tip and slide toward the handle, so the first piece you add ends nearest the "
     "handle.",
     "Pieces go on a skewer at its tip and slide toward the handle. The fruits may go on a skewer in any order."),
)  # fmt: skip
SYSTEM_TYPES_PROGRESS = (
    ("currently_valid says, for each ordered skewer, whether a served skewer\nsatisfies it; remaining_steps lists "
     "the ordered skewers still needed, and ingredient_quantities how many\npieces of each fruit they need",
     "currently_valid says, for each skewer of the order, whether a served skewer\nhas its type's fruits; "
     "remaining_steps lists the skewers still needed, and ingredient_quantities how many\npieces of each fruit they "
     "need"),
)  # fmt: skip
TURN_TYPES = (
    ("one kind of skewer -> its fruits handle end first", "one type of skewer -> its three fruits (in any order)"),
)  # fmt: skip


def system_prompt(text: str, types: bool = False) -> str:
    """The person's system prompt in counted wording (``types``: then the types2x2 wording); raises when a per-person
    (or counted) phrase is missing."""
    for old, new in SYSTEM:
        if old not in text:
            raise ValueError(f"fruit_order_counted: phrase not in the person's prompt: {old[:80]!r}")
        text = text.replace(old, new)
    if types:
        from cooke.tasks.fruit_skewer import qwen_person as fq

        for old, new in SYSTEM_TYPES + (SYSTEM_TYPES_PROGRESS if fq.PROGRESS else ()):
            if old not in text:
                raise ValueError(f"fruit_order_counted: counted phrase not in the person's prompt: {old[:80]!r}")
            text = text.replace(old, new)
    return text


def turn_text(text: str, types: bool = False) -> str:
    """The per-turn text in counted wording (the guide's sentences appear only with new robot messages); ``types``:
    then the types2x2 wording."""
    for old, new in TURN + (TURN_TYPES if types else ()):
        text = text.replace(old, new)
    return text
