"""Opt-in recovery for the fruit person (``FRUIT_PERSON_RECOVERY=1``; off by default), after the human_recovery.

Rule: the fruit person had no recovery skills. A piece knocked or dropped onto the table after a missed
threading stayed there for good (SkewerPiece took pieces only from the bowls, and with FRUIT_PERSON_BOARD_PIECES from his
own board), so the seed-8 person alone stopped with one member's skewer unmade ("nothing left he can do") while its kiwi lay in
reach. the SkillRecovery (human/human_recovery.py, sandwich) re-picks a fallen item from its measured pose,
bounded by a retry budget, and never edits object poses, contacts or success rules. This module applies the same rules
to the fruit person's piece sources and skewer picks:

1. A loose piece of the needed kind lying on his board, the table or the plate (not on the floor, not on a stick, not in
   a bowl, not in the robot's gripper, not on the robot's board) is a source for SkewerPiece and counts as available
   for his plan. The pinch plans it from its measured pose like a bowl piece; nothing is moved for him.
2. Bounded: a loose piece chosen ``MAX_PIECE_TRIES`` times is not offered again (a person gives up on a piece he keeps
   missing and takes another, as human_recovery.py does for an unreachable slice).
3. An instant reach failure of PickSkewer ("grasp rejected", "unreachable") marks that stick out of his reach at once
   (the rule person otherwise retries it MAX_TRIES times first; v5b two people lost 48 s this way).

4. Opt-in (``FRUIT_PERSON_WRONG_BOWL=1``; Argon off s8: the robot dropped the last kiwi into the orange bowl
   and he waited 900 s for a kiwi in plain sight): a piece lying in another fruit's bowl is a loose piece of its own
   kind, picked from its measured pose like the others.

Every hook is guarded by :data:`ENABLED`; with the flag unset the person behaves exactly as before.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

ENABLED = os.environ.get("FRUIT_PERSON_RECOVERY") == "1"
SOURCES = ("board_person", "table", "plate")
MAX_PIECE_TRIES = 2
WRONG_BOWL = ENABLED and os.environ.get("FRUIT_PERSON_WRONG_BOWL") == "1"
REACH_FAILURES = ("grasp rejected", "unreachable", "out of reach")


def surface(scene, name: str) -> str:
    """fruit_skewer.state's location of a free piece (``held_robot`` when the robot's jaws lift it)."""
    from cooke.tasks.fruit_skewer import state as fst

    if name in scene.robot_pinched() and float(scene.box(name)[0][2]) > scene.worktop_z() + fst.LIFTED_M:
        return "held_robot"
    return fst.FruitSkewerState._surface(SimpleNamespace(scene=scene, _in_holder=lambda n: None), name)


def is_source(kind: str, where: str) -> bool:
    """A ``kind`` piece lying at ``where`` (fruit_skewer.state's location) can be picked up again (rules 1 and 4)."""
    return where in SOURCES or (WRONG_BOWL and where.startswith("bowl:") and where != f"bowl:{kind}")


def loose_pieces(scene, h, kind: str, exclude=()) -> list[str]:
    """Loose ``kind`` pieces he may pick up again (rule 1), minus those already tried MAX_PIECE_TRIES times (rule 2)."""
    tries = getattr(h, "recovery_piece_tries", {})
    out = []
    for name, k in scene.pieces.items():
        if k != kind or name in exclude or name in getattr(h, "attached", ()) or scene.pierced_by(name) is not None:
            continue
        if tries.get(name, 0) >= MAX_PIECE_TRIES:
            continue
        if is_source(k, surface(scene, name)):
            out.append(name)
    return out


def note_try(h, piece: str) -> None:
    """Count one pick of a loose piece (rule 2)."""
    if not hasattr(h, "recovery_piece_tries"):
        h.recovery_piece_tries = {}
    h.recovery_piece_tries[piece] = h.recovery_piece_tries.get(piece, 0) + 1


def loose_counts(pieces) -> dict[str, int]:
    """Kind -> loose pieces on his board, the table or the plate, from an engine state's ``pieces`` (rule 1)."""
    out: dict[str, int] = {}
    for p in pieces.values():
        if is_source(p["kind"], p.get("where", "")):
            out[p["kind"]] = out.get(p["kind"], 0) + 1
    return out


def reach_failure(result: str) -> bool:
    """A PickSkewer result that says the stick is out of his reach (rule 3)."""
    text = str(result).lower()
    return any(k in text for k in REACH_FAILURES)
