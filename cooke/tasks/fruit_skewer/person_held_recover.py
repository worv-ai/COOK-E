"""Opt-in held-piece recovery for the fruit person (``FRUIT_PERSON_HELD_RECOVER=1``; off by default).

v5c seed runs: in 3 of the final runs (Argon latency-aware comm on s7 at 278 s, Astra latency-free comm off
s7 at 192 s, Astra latency-free comm on s9 at 248 s) the person stood still with a strawberry in his hand until the
440 s cap. The robot pressed on the skewer he held while he carried the piece; his skill failed and the held put-down
(FRUIT_PERSON_HELD_PUTDOWN) started, but the robot was still pressing, so the yield watch failed the skill a second time
before the put-down moved. The second failure ended the skill with the piece still attached and the Yield then moved
the hand back keeping it. After that every SkewerPiece was blocked ("your other hand is not free"), his
human_engine.your_hands said the hand was empty, and no offered task could put the piece down.

The rule (a reflex like the Yield, not a choice offered to the Qwen person): between skills, a fruit piece still held in
one hand starts the automatic task :data:`TASK`, which lowers it onto a free spot of his board and lets go there (the
same lower_and_release + withdraw as the held put-down), then reports the result like any skill. The Yield goes first
when the robot presses on him; the yield watch does not fail this task. At most :data:`MAX_PER_MIN` tries in any 60 s.
"""

from __future__ import annotations

import os

ENABLED = os.environ.get("FRUIT_PERSON_HELD_RECOVER") == "1"
TASK = "PutDownHeld"
MAX_PER_MIN = 3


def stuck_piece(human) -> tuple[str, str] | None:
    """(piece, side) of the first fruit piece still attached to his hand, or None."""
    for name, value in getattr(human, "attached", {}).items():
        if not name.startswith("skewer_"):
            return name, value[0]
    return None


def due(skills, now: float) -> bool:
    """A piece is still in his hand between skills, his last skill (Yield and this task aside) failed, and the try
    budget is not used up."""
    if not ENABLED or skills.current is not None or stuck_piece(skills.human) is None:
        return False
    last = [r for r in getattr(skills, "results", []) if r.get("task") not in ("Yield", TASK)]
    if not last or last[-1].get("ok"):
        return False
    tries = getattr(skills, "held_recover_tries", [])
    return sum(1 for t in tries if now - t < 60.0) < MAX_PER_MIN


def plan(skills, now: float) -> tuple[list[dict], dict]:
    """The put-down's phases: the held piece onto a free spot of his board, then the hand back."""
    from cooke.tasks.fruit_skewer import skills as fs

    from .own_stall import failed_board_spots

    h, scene = skills.human, skills.scene
    piece, side = stuck_piece(h)
    held = fs.held_skewer(scene, h)

    avoided = failed_board_spots(skills, TASK, "piece", piece, now)
    info = dict(item=None, piece=piece, sides=[side], moving=[n for n in h.attached if n != piece])
    skills.held_recover_tries = [*getattr(skills, "held_recover_tries", []), now]
    spot = fs.board_spot(scene, held[0] if held else None, retry_piece=piece, avoided=avoided)
    info["spot"] = spot.tolist()
    if h.body is not None:
        h.body.held[side] = piece
    phases = [*fs.lower_and_release(scene, piece, side,
                                    lambda hh: spot,
                                    0.006, lambda hh: [piece], "put the held piece down on your board"),
              *fs.withdraw_steps(scene, side)]  # fmt: skip
    return phases, info


def check(skills) -> tuple[bool, str]:
    """Ok once the piece has left his hand and rests on his board."""
    cur = skills.current
    piece = cur["info"]["piece"]
    name = skills.scene.pieces.get(piece, piece)
    if piece in skills.human.attached:
        return False, f"could not put the {name} down; it is still in your hand"
    from cooke.tasks.fruit_skewer.skills import BOARD

    scene = skills.scene
    if not (scene.inside_xy(piece, BOARD) and scene.box(piece)[0][2] < scene.top(BOARD) + 0.02):
        return False, f"let go of the {name} but it is not on your board"
    return True, f"put the {name} down on your board; your hand is free"
