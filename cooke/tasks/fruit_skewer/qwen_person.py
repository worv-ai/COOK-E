"""The Qwen fruit-skewer person: the person model chooses the person's next fruit skill and talks to the robot.

With the private recipe only the person knows the order (the robot is told the generic goal only). Each decision gets a JSON
observation built from the fruit state engine (what he holds, the skewers on the plate, the bowls, the skills the engine
lets him start now, the robot's new lines) and returns ``{assessment, intent, choice, partner_message}``. ``choice`` is
one of ``available_tasks`` (the engine's ``feasible()`` skills that can start now), ``wait`` or ``stop``. A new robot
line while a skill runs gets a talk-only turn (``choice`` = ``continue``). Physics waits for every call (timing free).

Files (the hybrid_run layout replay_grid reads): ``human/static_prompt.txt``, ``human/decision-%03d/{input.json,
user_text.txt, images.json, raw_response.json}``; the caller writes the timeline rows (:meth:`QwenFruitPolicy.row`).
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping

from cooke.human.human_policy import parse_json

SKILLS = {
    "PickSkewer_<k>": "pick up your empty skewer k from your holder cup (you hold it in your left hand)",
    "SkewerPiece_<fruit>_<k>": "take one piece of that fruit from its bowl and push it onto skewer k in your hand. "
    "Pieces go on at the tip and slide toward the handle, so the FIRST piece you put on ends up nearest the handle: put "
    "them on in the ordered sequence, handle end first",
    "TakeOffTop_<k>": "take the outermost piece (at the tip) off skewer k and put it on your board (to fix a wrong piece)",
    "ServeSkewer_<k>": "lay skewer k on the serving plate. A served skewer is final: serve it only when it matches an "
    "ordered skewer still needed",
    "TakeSkewerFromRobot": "take a skewer the robot holds out to you",
    "HandSkewerToRobot_<k>": "give skewer k to the robot",
}
if os.environ.get("FRUIT_PERSON_BOARD_PIECES") == "1":
    SKILLS["SkewerPiece_<fruit>_<k>"] = SKILLS["SkewerPiece_<fruit>_<k>"].replace(
        "from its bowl", "from its bowl (or one lying on your board)")
if os.environ.get("FRUIT_PERSON_RECOVERY") == "1":
    SKILLS["SkewerPiece_<fruit>_<k>"] = SKILLS["SkewerPiece_<fruit>_<k>"].replace(
        "from its bowl", "from its bowl (or a dropped one lying in reach)").replace(
        "(or one lying on your board) (or a dropped one lying in reach)", "(or one lying on your board or dropped in reach)")
ROBOT_BOARD_PIECES = os.environ.get("FRUIT_PERSON_ROBOT_BOARD_PIECES") == "1"
if ROBOT_BOARD_PIECES:
    SKILLS["SkewerPiece_<fruit>_<k>"] = SKILLS["SkewerPiece_<fruit>_<k>"].replace(
        " and push it onto skewer k", " (or, when none is left there, one lying on the robot's board) and push it onto skewer k")
PROGRESS = os.environ.get("FRUIT_PERSON_PROGRESS") == "1"
ORDER_GUARD = PROGRESS and os.environ.get("FRUIT_PERSON_ORDER_GUARD") == "1"
PLACES = {"board_person": "your board", "board_robot": "the robot's board", "held_robot": "the robot's gripper",
          "held_person": "your hand", "table": "the table", "plate": "the serving plate", "floor": "the floor",
          "saucer": "the saucer"}  # fmt: skip


def place(where: str, kind: str) -> str:
    """PLACES' words for a piece location; with FRUIT_PERSON_WRONG_BOWL a piece in another fruit's bowl is "the <fruit>
    bowl" (fruit_skewer.person_recovery rule 4), otherwise a bowl is not listed under elsewhere."""
    from cooke.tasks.fruit_skewer import person_recovery as rec

    if rec.WRONG_BOWL and where.startswith("bowl:") and where != f"bowl:{kind}":
        return f"the {where.removeprefix('bowl:')} bowl"
    return PLACES.get(where, "")


def held_progress(profile: Mapping[str, Any], score: Mapping[str, Any], stack: list[str]) -> dict:
    """The skewer in his hand against the members still waiting (the item in progress, as the steps describe the
    one sandwich): the next piece for each member whose order it still follows, or that it follows nobody's (his
    recovery for a top slice that violates the recipe: take the top piece off). A replay of
    latency Astra seed 7: with only the plate-level fields he still put kiwi last for a member already served; with
    the next piece per waiting member he chose strawberry (decisions 12 and 18)."""
    from cooke.tasks.fruit_skewer.profile import ORDER_COUNTED, any_order, combo_text

    if any_order(profile):
        return held_progress_types(score, stack)
    nxt, done = {}, []
    for r in score["per_target"]:
        if r["ok"]:
            continue
        target = list(r["target"])
        who = combo_text(target) if ORDER_COUNTED else r["person"]
        if target[: len(stack)] == list(stack):
            if len(stack) < len(target):
                nxt[who] = target[len(stack)]
            elif who not in done:
                done.append(who)
    if ORDER_COUNTED:
        out = dict(next_piece_by_order=nxt)
        if done:
            out["complete_for_order"] = done
        if stack and not nxt and not done:
            out["follows_no_order"] = ("this skewer matches no ordered skewer still needed: take the top piece off "
                                       "(TakeOffTop) until it follows one")  # fmt: skip
        return out
    out = dict(next_piece_by_person=nxt)
    if done:
        out["complete_for"] = done
    if stack and not nxt and not done:
        out["follows_nobodys_order"] = ("this skewer matches no order still waiting: take the top piece off "
                                        "(TakeOffTop) until it follows one")  # fmt: skip
    return out


def held_progress_types(score: Mapping[str, Any], stack: list[str]) -> dict:
    """:func:`held_progress` for a types2x2 order (the order on a skewer does not matter): for each
    type still needed whose fruits the held skewer's pieces are part of (as counts), the fruits it still needs."""
    from collections import Counter

    from cooke.tasks.fruit_skewer.profile import combo_text

    nxt, done = {}, []
    for r in score["per_target"]:
        if r["ok"]:
            continue
        target, who = list(r["target"]), combo_text(r["target"])
        if Counter(stack) - Counter(target):
            continue
        missing = list((Counter(target) - Counter(stack)).elements())
        if missing:
            nxt.setdefault(who, sorted(set(missing), key=target.index))
        elif who not in done:
            done.append(who)
    out = dict(fruits_still_needed_by_type=nxt)
    if done:
        out["complete_for_type"] = done
    if stack and not nxt and not done:
        out["fits_no_type"] = ("the fruits on this skewer fit no skewer type still needed: take the top piece off "
                               "(TakeOffTop) until they fit one")  # fmt: skip
    return out


def order_blocked(held: str | None, held_view: Mapping[str, Any] | None, available: list[str]) -> dict[str, str]:
    """ORDER_GUARD: the offered SkewerPiece / ServeSkewer tasks for the skewer in his hand that would leave it on nobody's
    order, and TakeOffTop while it still follows a waiting member's order (the TakeOff has the precondition
    incorrect_assembly; v5b fixed2 latency-free seed 8: with the plate blocked he took pieces off a complete skewer),
    with the reason his blocked_tasks show."""
    if not held or held_view is None:
        return {}
    k = held.rsplit("_", 1)[1]
    nxt = (held_view.get("next_piece_by_person") or held_view.get("next_piece_by_order")
           or held_view.get("fruits_still_needed_by_type") or {})  # fmt: skip
    done = (held_view.get("complete_for") or held_view.get("complete_for_order") or held_view.get("complete_for_type")
            or [])  # fmt: skip
    fits = {f for v in nxt.values() for f in ([v] if isinstance(v, str) else v)}
    out = {}
    for t in available:
        if t.startswith("SkewerPiece_") and t.endswith(f"_{k}"):
            kind = t.removeprefix("SkewerPiece_").rsplit("_", 1)[0]
            if kind not in fits:
                out[t] = (f"a {kind} next fits nobody still waiting (next piece: "
                          + (", ".join(f"{p} {f if isinstance(f, str) else ' or '.join(f)}" for p, f in nxt.items())
                             or "none: take the top piece off") + ")")  # fmt: skip
        elif t == f"ServeSkewer_{k}" and not done:
            out[t] = "this skewer is not yet complete for anyone still waiting"
        elif t == f"TakeOffTop_{k}" and (nxt or done):
            out[t] = "the pieces on this skewer already follow the order of someone still waiting; none needs to come off"
    return out


LAST_PIECE_TRADE = os.environ.get("FRUIT_PERSON_LAST_PIECE_TRADE", "1") != "0"


def _need_sets(view: Mapping[str, Any] | None) -> list[set]:
    """The fruits a held skewer still needs, one set per waiting order / type it still fits (held_progress' view)."""
    if not view or view.get("complete_for") or view.get("complete_for_order") or view.get("complete_for_type"):
        return []
    nxt = (view.get("next_piece_by_person") or view.get("next_piece_by_order")
           or view.get("fruits_still_needed_by_type") or {})  # fmt: skip
    return [set([v] if isinstance(v, str) else v) for v in nxt.values()]


def last_piece_trade(profile: Mapping[str, Any], state: Mapping[str, Any], held: str | None,
                     held_view: Mapping[str, Any] | None, feasible: Mapping[str, str]) -> dict | None:
    """The deadlock above, from his view, or None. ``feasible``: his engine's start reasons ("no <fruit> left in its
    bowl": none in the bowl, on his board, loose in his reach or on the robot's board in his reach).

    A fruit is *stuck* for a skewer when none is left anywhere off a skewer (bowl, board, hand, table or plate; the
    floor is gone) and one sits on the other held skewer. Only when each held skewer cannot be finished and each holds
    a fruit stuck for the other: ``takeoff`` (TakeOffTop is offered to him: his top piece is one the other needs, or the
    other's top piece is not one he needs, so the one who frees it in one step does it), ``note`` (for you_hold).
    ``block``: SkewerPiece tasks for his skewer of a fruit the other skewer needs while his own cannot be finished
    because its fruit is stuck on that skewer (after the take-off, so he does not put the piece back on)."""
    if not LAST_PIECE_TRADE or not held or not feasible:
        return None
    from cooke.tasks.fruit_skewer.score import score_pattern4x4

    sk, pieces = state.get("skewers") or {}, state.get("pieces") or {}
    stock = state.get("stock") or {}
    mine = list((sk.get(held) or {}).get("stack") or [])
    my_need = _need_sets(held_view)
    if not mine or not my_need:
        return None
    k = held.rsplit("_", 1)[1]

    def gone_for_me(f):
        return str(feasible.get(f"SkewerPiece_{f}_{k}", "")).startswith(f"no {f} left")

    def loose(f):
        return stock.get(f, 0) > 0 or any(p.get("kind") == f and p.get("where") not in ("skewer", "floor")
                                          for p in pieces.values())  # fmt: skip

    if not all(any(gone_for_me(f) for f in need) for need in my_need):
        return None
    others = [(n, list(s["stack"])) for n, s in sk.items()
              if n != held and s.get("where") == "held_robot" and s.get("stack") and not s.get("served")]
    if not others:
        return None
    served = [list(s["stack"]) for s in sk.values() if s.get("served")]
    score = score_pattern4x4(served, profile)
    for other, theirs in others:
        my_stuck = sorted({f for need in my_need for f in need if gone_for_me(f) and not loose(f) and f in theirs})
        if not my_stuck:
            continue
        their_need = _need_sets(held_progress(profile, score, theirs))
        out = dict(block={})
        for f in sorted({f for need in their_need for f in need} - set(my_stuck)):
            out["block"][f"SkewerPiece_{f}_{k}"] = (f"the skewer the other person holds needs this {f}, and yours "
                                                    f"cannot be finished: the last {my_stuck[0]} is on their skewer")
        their_stuck = sorted({f for need in their_need for f in need if not loose(f) and f in mine})
        if not their_need or not their_stuck or not all(any(not loose(f) for f in need) for need in their_need):
            return out if out["block"] else None
        out["block"] = {}
        mine_top, their_top = mine[-1] in their_stuck, theirs[-1] in my_stuck
        out["takeoff"] = mine_top or not their_top
        need, give = " or ".join(my_stuck), " or ".join(their_stuck)
        out["note"] = (f"your skewer cannot be finished: the last {need} it needs is on the skewer the other person "
                       f"holds, and the last {give} their skewer needs is on yours. "
                       + ("Take your top piece off (TakeOffTop) onto your board so one of the two skewers can be "
                          "finished" if out["takeoff"] else
                          f"The {theirs[-1]} you need is their top piece: they can take it off onto their board"))
        return out
    return None


def apply_last_piece_trade(policy, trade: Mapping[str, Any], held: str, obs: dict) -> None:
    """:func:`last_piece_trade`'s result into ``policy.order_blocked`` and his observation. The put-back ``block`` only
    once this person has seen the mutual deadlock in this episode (``policy.trade_seen``): before that a dead skewer
    of his is left to the order guard as before."""
    k = held.rsplit("_", 1)[1]
    if trade.get("note"):
        policy.trade_seen = True
    if trade.get("takeoff"):
        policy.order_blocked.pop(f"TakeOffTop_{k}", None)
    if getattr(policy, "trade_seen", False):
        policy.order_blocked.update({t: why for t, why in trade["block"].items() if t in obs["available_tasks"]})
    if trade.get("note") and obs.get("you_hold"):
        obs["you_hold"] = dict(obs["you_hold"], cannot_finish=trade["note"])


def counted_order_view(profile: Mapping[str, Any]) -> dict:
    """FRUIT_ORDER_COUNTED: the order in his observation as counts, with a one-line total. The summary: asked for "skewers 1 through 4", the 9B person read the two groups as skewers 1 and 2 ("Skewers 3 and 4 are not in
    the order"); with the total he answers "Skewers 1-3 ... Skewer 4 ...". It is the sentence the robot gets in comm off."""
    from cooke.tasks.fruit_skewer.profile import (
        PLACE_WORDS,
        any_order,
        counted_groups,
        order_text_4x4,
    )

    if any_order(profile):
        return dict(summary=order_text_4x4(profile),
                    skewer_types=[dict(count=g["count"], fruits=list(g["skewer"])) for g in counted_groups(profile)],
                    fruit_order_on_a_skewer="any order", must_not=list(profile.get("must_not") or []))  # fmt: skip
    return dict(summary=order_text_4x4(profile),
                skewers=[dict(count=g["count"], fruits_handle_to_tip=list(g["skewer"]),
                              must_be_exact=[f"{g['skewer'][j].replace('_', ' ')} {PLACE_WORDS[j]}" for j in g["strict"]])
                         for g in counted_groups(profile)],
                must_not=list(profile.get("must_not") or []))  # fmt: skip


COUNTED_SEMANTICS = ("A step is done when a served skewer has exactly that ordered skewer's fruits (and its must-be-exact "
                     "places); each served skewer counts for one ordered skewer only. still_needed counts the pieces the "
                     "ordered skewers still needed need, including those already on the skewer you hold.")  # fmt: skip


TYPES_SEMANTICS = ("A step is done when a served skewer has exactly the three fruits of that skewer's type, in any "
                   "order; each served skewer counts for one needed skewer only. still_needed counts the pieces the "
                   "skewers still needed need, including those already on the skewer you hold.")  # fmt: skip


def order_progress(profile: Mapping[str, Any], state: Mapping[str, Any]) -> dict:
    """the item_progress (state_rules.item_progress) for the family order: one step per member, done when a served
    skewer satisfies that member's order (the scorer's one-to-one matching, fruit_skewer.score.score_pattern4x4)."""
    from collections import Counter

    from cooke.tasks.fruit_skewer.score import score_pattern4x4

    sk, pieces = state["skewers"], state["pieces"]
    served = [list(s["stack"]) for s in sk.values() if s["served"]]
    score = score_pattern4x4(served, profile)
    nobody = list(served)
    for r in score["per_target"]:
        if r["ok"]:
            nobody.remove(list(r["made"]))
    from cooke.tasks.fruit_skewer.profile import ORDER_COUNTED

    from cooke.tasks.fruit_skewer.profile import any_order

    types = any_order(profile)
    steps = {(r["person"] if ORDER_COUNTED or types else f"{r['person']}_skewer"): r["ok"] for r in score["per_target"]}
    need = Counter(k for r in score["per_target"] if not r["ok"] for k in r["target"])
    held = next((s["stack"] for s in sk.values() if s["where"] == "held_person"), None)
    quantities = {}
    for kind in sorted(need):
        elsewhere = Counter(place(p["where"], kind) for p in pieces.values()
                            if p["kind"] == kind and place(p["where"], kind))
        quantities[kind] = dict(still_needed=need[kind], on_the_skewer_you_hold=(held or []).count(kind),
                                in_its_bowl=int(state["stock"].get(kind, 0)), elsewhere=dict(sorted(elsewhere.items())))
    return dict(
        currently_valid=steps,
        completed_steps=[k for k, done in steps.items() if done],
        remaining_steps=[k for k, done in steps.items() if not done],
        ingredient_quantities=quantities,
        object_occupancy={n: PLACES[p["where"]] for n, p in sorted(pieces.items()) if p["where"] in PLACES},
        served_matching_nobody=nobody,
        held_skewer=held_progress(profile, score, held) if held is not None else None,
        unit_semantics=(TYPES_SEMANTICS if types else COUNTED_SEMANTICS if ORDER_COUNTED else
                        "A step is done when a served skewer has exactly that person's fruits (and their must-be-exact "
                        "places); each served skewer counts for one person only. still_needed counts the pieces the "
                        "remaining people's skewers need, including those already on the skewer you hold."),
    )  # fmt: skip
CHOICES = ("wait", "stop")
FAIL_GUARD = int(os.environ.get("FRUIT_PERSON_FAIL_GUARD", "0") or 0)
FAIL_MASK_S = float(os.environ.get("FRUIT_PERSON_FAIL_MASK_S", "30"))
INSTANT_S = 0.5
FAIL_REPEAT = int(os.environ.get("FRUIT_PERSON_FAIL_REPEAT", "0") or 0)
FAIL_REPEAT_MASK_S = float(os.environ.get("FRUIT_PERSON_FAIL_REPEAT_MASK_S", "120"))
SERVE_FAIL_MASK_S = float(os.environ.get("FRUIT_PERSON_SERVE_FAIL_MASK_S", "10"))


def mask_seconds(task, seconds: float, empties: bool = False) -> float:
    """How long a failed ``task`` is masked: ``seconds``, at most SERVE_FAIL_MASK_S for a ServeSkewer. ``empties``: he
    holds a skewer and the mask would leave him nothing offered: at most SERVE_FAIL_MASK_S as well."""
    if empties or str(task or "").startswith("ServeSkewer"):
        return min(seconds, SERVE_FAIL_MASK_S)
    return seconds


def reason_key(result) -> str:
    """A failure's reason without its numbers ("4.7cm", "after 1 standing-pose plan") and without the knock report the
    skill appends ("; KNOCKED: orange_2, ...", 4 of a model run's 29 serve failures): the same reason when it comes back
    with other measurements. Compared, never shown."""
    text = str(result or "").split("; KNOCKED:")[0].split("; nothing else moved")[0]
    return re.sub(r"[-+]?\d+(?:\.\d+)?", "#", text).strip()[:200]


AT_ONCE_RUN = 3


def failed_at_once(rows) -> int:
    """How many of his latest skill rows, in a row, failed without moving (under INSTANT_S)."""
    n = 0
    for row in reversed(rows or []):
        if row.get("ok") or float(row.get("t_end", 0)) - float(row.get("t_start", 0)) >= INSTANT_S:
            break
        n += 1
    return n


def startable_now(policy, state: Mapping[str, Any]) -> bool:
    """Whether the model person could start a job in ``state`` (the engine state of this tick): his observation's
    available_tasks (the engine's feasible jobs, his sticks, the FAIL_GUARD masks, the order guard) without its side
    effects (no mask pruning, no note, no last-piece trade). The shared re-ask rule's "a job appears" check
    (person_seat.JobWatch); a job only the last-piece trade offers is seen at his next ask instead."""
    available = [t for t, why in sorted(policy.engine.feasible().items()) if not why]
    available = filter_sticks(available, policy.sticks)
    now = float(state["t"])
    available = [t for t in available if (policy.masked or {}).get(t, -math.inf) <= now]
    if available and ORDER_GUARD:
        held = next((n for n, sk in state["skewers"].items() if sk["where"] == "held_person"), None)
        view = order_progress(policy.engine.profile, state).get("held_skewer")
        blocked = order_blocked(held, view, available)
        available = [t for t in available if t not in blocked]
    return bool(available)


def ask_after_failure(rows, now: float, origin: float, pause_s: float, idle_s: float) -> float:
    """When the model person is asked after his skill ``rows[-1]`` ended (see AT_ONCE_RUN)."""
    if failed_at_once(rows) >= AT_ONCE_RUN:
        from cooke.runtime.run_schedule import next_periodic

        return next_periodic(now, origin, idle_s)
    return now + pause_s


ROBOT_CAUSED_RESULTS = ("the robot kept your way blocked", "you stopped it while the robot's arm was in your way")


def robot_caused(row, marks=ROBOT_CAUSED_RESULTS) -> bool:
    """Whether a failed skill row was ended by the robot being in his way (the shared blocked rule), not by himself.
    ``marks``: the two result texts in another partner's words (the two-person Qwen host: fruit_skewer.seat.partner_marks)."""
    return not row.get("ok") and any(mark in str(row.get("result", "")) for mark in marks)


def robot_wait_reason(held: str | None, held_view, feasible, pieces, robot_holds) -> str | None:
    """Why an idle wait is the robot's doing, or None. Positive evidence only: he holds a skewer; every fruit that
    fits it next is one he cannot get (the engine's own "no <fruit> left in its bowl": none in the bowl, on his board
    or in his reach); and the robot has a piece of such a fruit, in a gripper or on its board. Then his only job
    waits for the robot (model runs: in one the robot held the last orange for 100 s; in another the last strawberry lay
    on the robot's board). A masked job, an order with nothing left to add, or a fruit that is simply gone: None."""
    if not held or held_view is None:
        return None
    k = held.rsplit("_", 1)[1]
    tasks = {t.removeprefix("SkewerPiece_").rsplit("_", 1)[0]: t for t in feasible
             if t.startswith("SkewerPiece_") and t.endswith(f"_{k}")}
    unfit = order_blocked(held, held_view, list(tasks.values()))
    fits = [f for f, t in tasks.items() if t not in unfit]
    if not fits or not all(str(feasible[tasks[f]]).startswith(f"no {f} left") for f in fits):
        return None
    in_gripper = {pieces[n]["kind"] for n in robot_holds if n in pieces}
    on_board = {p["kind"] for p in pieces.values() if p.get("where") == "board_robot"}
    for f in fits:
        if f in in_gripper:
            return f"waiting for the robot: it holds the {f} piece your skewer needs"
        if f in on_board:
            return f"waiting for the robot: the {f} piece your skewer needs is on the robot's board"
    return None
QWEN_STICKS = [k.strip() for k in os.environ.get("FRUIT_PERSON_QWEN_STICKS", "").split(",") if k.strip()]
STICKS_FALLBACK = os.environ.get("FRUIT_PERSON_STICKS_FALLBACK") == "1"


def filter_sticks(available: list[str], sticks: list[str] | None = None) -> list[str]:
    """QWEN_STICKS: PickSkewer only for those slots; STICKS_FALLBACK: all pickable ones when none of those is.
    ``sticks``: another person's list (the two-person Qwen host's person on the far side); None: QWEN_STICKS."""
    sticks = QWEN_STICKS if sticks is None else sticks
    if not sticks:
        return available
    usable = [t for t in available if not t.startswith("PickSkewer_") or t.rsplit("_", 1)[1] in sticks]
    if STICKS_FALLBACK and not any(t.startswith("PickSkewer_") for t in usable):
        return available
    return usable


def order_sticks(available: list[str], sticks: list[str] | None = None) -> list[str]:
    """The PickSkewer ids in QWEN_STICKS order (settings human.job_order as_listed only; the list was once the reference
    person's FRUIT_PERSON_SKEWER_ORDER "3,4,2,5"), the other ids where they were. The list was alphabetical, and the model person starts the first PickSkewer listed (172 of
    174 choices in the model runs): slot 2 first, the one slow pick (27 s against 9-12 s), which the reference
    person takes third. Equal total time, but his progress ran 16-18 s behind the one-human reference up to the
    half-way point: S = -0.21 for the Qwen person alone (idle-robot runs, seeds 7-11)."""
    sticks = QWEN_STICKS if sticks is None else sticks
    if not sticks:
        return available

    def rank(task):
        k = task.rsplit("_", 1)[1]
        return (sticks.index(k) if k in sticks else len(sticks), task)

    it = iter(sorted((t for t in available if t.startswith("PickSkewer_")), key=rank))
    return [next(it) if t.startswith("PickSkewer_") else t for t in available]
BOARD_PIECES = os.environ.get("FRUIT_PERSON_BOARD_PIECES") == "1"
TALK = (
    "When the robot asks you something, answer it in partner_message: truthfully and briefly, with the fact itself (which "
    "fruits, in which order, which fruits no skewer may have), never just 'yes' or 'no'. Until it asks, you need not "
    "explain the order. If the robot proposes something that does not match the order, say no and say what the order "
    "needs instead."
)


HANDOFF_SKILLS = ("TakeSkewerFromRobot", "HandSkewerToRobot_<k>")


def system_prompt(shared_order: bool = False, handoffs: bool = True) -> str:
    """``shared_order`` (--task-information public-recipe, opt-in): the robot gets the same order, so the "only you
    know" sentence says so instead; otherwise the prompt is unchanged. ``handoffs`` False (the v4 scene,
    fruit_skewer.state.handoffs_offered): the hand-over skills are left out of the skill list."""
    skills = "\n".join(f"{k}: {v}" for k, v in SKILLS.items() if handoffs or k not in HANDOFF_SKILLS)
    example = dict(assessment="<one short sentence: what you see>", intent="<one short sentence>",
                   choice="<one task id from available_tasks, or wait | stop>",
                   partner_message="<one short sentence to the robot, or null>")  # fmt: skip
    return "\n\n".join([
        "You are a person making fruit skewers at the kitchen table, together with a two-armed robot standing across "
        "the table. The pieces are already cut and lie in bowls, one fruit per bowl. Each finished skewer goes on the "
        "serving plate.",
        ("You and the robot both know the order (order in the observation; the robot receives exactly the same "
         "specification): " if shared_order else "Only you know the order (order in the observation): ")
        + "which skewers to make, each as a list of fruits from the handle end to the tip, and the fruits no skewer "
        "may have. The order can change during the task; the observation always shows the current one. " + TALK,
        "Your skills (task ids; <k> is your skewer's number, <fruit> a fruit name):\n" + skills,
        "Each turn, choose exactly one task id from available_tasks (the skills you can start right now), or wait (let "
        "the robot work or let things settle), or stop (only when every skewer of the order is on the plate). Make the "
        "skewers one at a time: pick up an empty skewer, put its pieces on in order, then serve it. Check the skewer "
        "you hold against the order before you add a piece or serve. The robot may help (for example by making a "
        "skewer); coordinate with it in partner_message, one short plain English sentence, or null.",
        "Return one JSON object with exactly these keys, in this order (the values here are placeholders):\n"
        + json.dumps(example),
    ])


def system_prompt_family(shared_order: bool = False, handoffs: bool = True) -> str:
    """The 4 x 4 task (pattern4x4, opt-in): the same prompt for four skewers, one for each of four people (order in
    the observation: whose skewer, its fruits handle end first, the places that must be exact, what no skewer may
    have)."""
    text = system_prompt(shared_order, handoffs)
    text = text.replace("You are a person making fruit skewers at the kitchen table",
                        "You are a person making fruit skewers, one for each of four people, at the kitchen table")
    text = text.replace("which skewers to make, each as a list of fruits from the handle end to the tip, and the "
                        "fruits no skewer may have. The order can change during the task; the observation always shows "
                        "the current one. ",
                        "whose skewer is whose and each one's fruits from the handle end to the tip (usually the house "
                        "pattern; today one or two of them differ by one fruit, see notes), the places that must be "
                        "exactly right, and the fruits nobody may have. Each skewer must end up with exactly its "
                        "fruits; keep the order too where you can. The skewers can go on the plate in any order. ")
    text = text.replace("(which fruits, in which order, which fruits no skewer may have)",
                        "(whose skewer, which fruits, in which order, what nobody may have)")
    text = text.replace("from your holder cup", "from the skewer holder")
    return text


class QwenFruitPolicy:
    """FruitSkewerPerson's policy (``next(state)``, ``note_result(row)``) backed by the Qwen server."""

    family = False
    sticks = None
    partner_caused = ROBOT_CAUSED_RESULTS

    def system_prompt_family(self) -> str:
        return system_prompt_family("both know" in self.prompt, self.handoffs)

    def __init__(self, engine, out: Path, url: str, *, seed: int = 0, max_new_tokens: int = 300,
                 timeout_s: float = 300.0, say: Callable[[str, float], None] | None = None,
                 shared_order: bool = False):  # fmt: skip
        self.engine, self.out, self.url = engine, Path(out), url
        self.seed, self.max_new_tokens, self.timeout_s = int(seed), int(max_new_tokens), float(timeout_s)
        self.say = say or (lambda text, t: None)
        from cooke.tasks.fruit_skewer.state import handoffs_offered

        self.handoffs = handoffs_offered(getattr(engine, "scene", None))
        self.prompt = system_prompt(shared_order, self.handoffs)
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "static_prompt.txt").write_text(self.prompt)
        self.turns: list[dict] = []
        self.rows: list[dict] = []
        self.last_result: dict | None = None
        self.fail_streak: tuple[str, int] | None = None
        self.masked: dict[str, float] = {}
        self.guard_note: str | None = None
        self.repeat_streak: tuple[str, int] | None = None
        self.cause_streak = self.cause_repeat = None
        self.order_blocked: dict[str, str] = {}
        self.robot_wait: str | None = None
        self.heard: list[dict] = []
        self.calls = self.failed_calls = 0
        self.stopped = False

    def note_result(self, row: Mapping[str, Any]) -> None:
        self.last_result = dict(task=row.get("task"), ok=bool(row.get("ok")), result=str(row.get("result", ""))[:200],
                                **({"assistance": row["assistance"]["request"]} if row.get("assistance") else {}))
        if robot_caused(row, self.partner_caused):
            return
        if FAIL_REPEAT > 0:
            self.note_repeat(row)
        if FAIL_GUARD <= 0:
            return
        task = row.get("task")
        instant = not row.get("ok") and float(row.get("t_end", 0)) - float(row.get("t_start", 0)) < INSTANT_S
        if not instant:
            self.fail_streak = None
            self.cause_streak = None
            return
        n = self.fail_streak[1] + 1 if self.fail_streak and self.fail_streak[0] == task else 1
        self.fail_streak = (task, n)
        tasks = self._cause_count("cause_streak", row)
        if n >= FAIL_GUARD:
            mask = mask_seconds(task, FAIL_MASK_S, self._empties([task], row))
            self.masked[task] = float(row.get("t_end", 0)) + mask
            self.fail_streak = self.cause_streak = None
            self.guard_note = (f"{task} failed {n} times in a row without moving ({str(row.get('result', ''))[:120]}). "
                               f"It cannot be done from where things are now, so it is not offered for the next "
                               f"{mask:.0f} s. Choose another step, or wait.")
        elif tasks is not None and len(tasks) >= FAIL_GUARD:
            mask = self._mask_cause(tasks, FAIL_MASK_S, row)
            self.cause_streak = None
            self.guard_note = (f"{', '.join(dict.fromkeys(tasks))} failed {len(tasks)} times in a row without moving, "
                               f"for the same reason ({str(row.get('result', ''))[:120]}). They cannot be done from "
                               f"where things are now, so they are not offered for the next {mask:.0f} s. Choose "
                               f"another step, or wait.")

    def note_repeat(self, row: Mapping[str, Any]) -> None:
        """FAIL_REPEAT (opt-in): mask a skill after FAIL_REPEAT failures in a row, slow ones included."""
        task = row.get("task")
        if row.get("ok"):
            self.repeat_streak = None
            self.cause_repeat = None
            return
        n = self.repeat_streak[1] + 1 if self.repeat_streak and self.repeat_streak[0] == task else 1
        self.repeat_streak = (task, n)
        tasks = self._cause_count("cause_repeat", row)
        if n >= FAIL_REPEAT:
            mask = mask_seconds(task, FAIL_REPEAT_MASK_S, self._empties([task], row))
            self.masked[task] = float(row.get("t_end", 0)) + mask
            self.repeat_streak = self.cause_repeat = None
            self.guard_note = (f"{task} failed {n} times in a row ({str(row.get('result', ''))[:120]}). Trying it again "
                               f"the same way will not work, so it is not offered for the next {mask:.0f} "
                               f"s. Choose another step, ask the robot for help, or wait.")
        elif tasks is not None and len(tasks) >= FAIL_REPEAT:
            mask = self._mask_cause(tasks, FAIL_REPEAT_MASK_S, row)
            self.cause_repeat = None
            self.guard_note = (f"{', '.join(dict.fromkeys(tasks))} failed {len(tasks)} times in a row for the same "
                               f"reason ({str(row.get('result', ''))[:120]}). Trying them again the same way will not "
                               f"work, so they are not offered for the next {mask:.0f} s. Choose another step, ask "
                               f"the robot for help, or wait.")

    def _held_skewer(self) -> str | None:
        """The skewer in his hand: the engine's latest state, else his latest observation; None when unknown."""
        state = getattr(getattr(self, "engine", None), "state", None)
        if isinstance(state, Mapping) and isinstance(state.get("skewers"), Mapping):
            return next((n for n, s in state["skewers"].items() if s.get("where") == "held_person"), None)
        turns = getattr(self, "turns", None) or []
        obs = turns[-1].get("observation", {}) if turns else {}
        hold = (obs.get("human_engine") or obs).get("you_hold")
        return hold.get("skewer") if isinstance(hold, Mapping) else None

    def _cause_count(self, name: str, row: Mapping[str, Any]) -> list | None:
        """Count ``row`` (a failure) in the (held skewer, reason) run kept under attribute ``name``; the run's task
        ids, or None while he holds no skewer (that run is dropped)."""
        held = self._held_skewer()
        if held is None:
            setattr(self, name, None)
            return None
        key = (held, reason_key(row.get("result")))
        run = getattr(self, name, None)
        tasks = [*run[1], row.get("task")] if run and run[0] == key else [row.get("task")]
        setattr(self, name, (key, tasks))
        return tasks

    def _mask_cause(self, tasks: list, seconds: float, row: Mapping[str, Any]) -> float:
        """Mask every job of a (held skewer, reason) run; the mask's length."""
        tasks = list(dict.fromkeys(tasks))
        empties = self._empties(tasks, row)
        mask = min(mask_seconds(t, seconds, empties) for t in tasks)
        for t in tasks:
            self.masked[t] = max(self.masked.get(t, 0.0), float(row.get("t_end", 0)) + mask_seconds(t, seconds, empties))
        return mask

    def _empties(self, tasks: list, row: Mapping[str, Any]) -> bool:
        """Whether masking ``tasks`` after failure ``row`` leaves him nothing offered while he holds a skewer: his
        latest idle decision's offered jobs, less ``tasks`` and the masks still in force then. False when unknown."""
        if self._held_skewer() is None:
            return False
        rows = [r for r in getattr(self, "rows", None) or [] if r.get("running_skill") is None]
        offered = rows[-1].get("available") if rows else None
        if not offered:
            return False
        now = float(row.get("t_end", 0))
        return not [t for t in offered if t not in tasks and self.masked.get(t, -1.0) <= now]

    def hear(self, lines: list[dict]) -> None:
        self.heard += lines

    def next(self, state: Mapping[str, Any]) -> str | None:
        """The next skill to start, None when he stops; ``wait`` is returned as the string "wait"."""
        if self.stopped:
            return None
        res = self.decide(state, running=None)
        choice = res.get("choice")
        if choice == "stop":
            self.stopped = True
            return None
        return choice

    def talk(self, state: Mapping[str, Any], running: str) -> None:
        """A talk-only turn while ``running`` plays (a new robot line)."""
        self.decide(state, running=running)

    def observation(self, state: Mapping[str, Any], running: str | None) -> dict:
        eng = self.engine
        prof = eng.profile
        sk = state["skewers"]
        held = next((n for n, s in sk.items() if s["where"] == "held_person"), None)
        mine = [n for n, s in sk.items() if s["owner"] in ("person", "shared")]
        feas = {} if running else eng.feasible()
        available = sorted(t for t, why in feas.items() if not why)
        available = filter_sticks(available, self.sticks)
        if getattr(getattr(self, "q", None), "job_order", None) is None:
            available = order_sticks(available, self.sticks)
        if self.masked:
            now = float(state["t"])
            self.masked = {t: until for t, until in self.masked.items() if until > now}
            available = [t for t in available if t not in self.masked]
        obs = dict(
            sim_time_s=round(float(state["t"]), 1),
            order=dict(skewers=[list(s) for s in prof.get("skewers") or []], must_not=list(prof.get("must_not") or [])),
            you_hold=(dict(skewer=held, number=held.rsplit("_", 1)[1] if held.rsplit("_", 1)[1].isdigit() else held,
                           pieces_handle_to_tip=sk[held]["stack"]) if held else None),  # fmt: skip
            pieces_in_your_hands=[n.rsplit("_", 1)[0] for n in state["person_holds"] if n in state["pieces"]],
            skewers_on_plate=[s["stack"] for s in sk.values() if s["served"]],
            your_empty_skewers=[n.rsplit("_", 1)[1] for n in mine
                                if not sk[n]["stack"] and sk[n]["where"] in ("board_person", "holder_person",
                                                                             "holder_shared")],  # fmt: skip
            bowls={k: v for k, v in state["stock"].items() if v},
            **(dict(pieces_on_your_board=sorted(p["kind"] for p in state["pieces"].values()
                                                if p["where"] == "board_person")) if BOARD_PIECES else {}),
            **(dict(pieces_lying_loose=sorted(f"{p['kind']} ({p['where'].replace('board_person', 'your board')})"
                                              for p in state["pieces"].values() if p["where"] in ("table", "plate")))
               if os.environ.get("FRUIT_PERSON_RECOVERY") == "1" else {}),
            **(dict(pieces_on_robot_board=self.robot_board_pieces(state)) if ROBOT_BOARD_PIECES else {}),
            robot_holds=state["robot_holds"],
            running_skill=running,
            available_tasks=available if not running else [],
            last_result=self.last_result,
            partner_messages=[dict(t=round(x["t"], 1), text=x["text"]) for x in self.heard],
        )
        if self.family:
            from cooke.tasks.fruit_skewer.profile import (
                ORDER_COUNTED,
                PLACE_WORDS,
                any_order,
            )

            people = list(prof.get("people") or [])
            strict = list(prof.get("strict") or [])
            obs.pop("order")
            if ORDER_COUNTED or any_order(prof):
                obs = dict(order=counted_order_view(prof), **obs)
            else:
                obs = dict(order=dict(
                    skewers=[dict(person=people[i] if i < len(people) else f"skewer {i + 1}", fruits_handle_to_tip=list(s),
                                  must_be_exact=[f"{s[j].replace('_', ' ')} {PLACE_WORDS[j]}"
                                                 for j in (strict[i] if i < len(strict) else [])])
                             for i, s in enumerate(prof.get("skewers") or [])],
                    must_not=list(prof.get("must_not") or []), notes=list(prof.get("differs") or [])), **obs)  # fmt: skip
            if PROGRESS:
                progress = order_progress(prof, state)
                held_view = progress.pop("held_skewer")
                if held_view is not None and obs.get("you_hold"):
                    obs["you_hold"] = dict(obs["you_hold"], **held_view)
                obs.update(progress)
                self.order_blocked = order_blocked(held, held_view, obs["available_tasks"]) if ORDER_GUARD else {}
                trade = last_piece_trade(prof, state, held, held_view, feas) if ORDER_GUARD else None
                if trade:
                    apply_last_piece_trade(self, trade, held, obs)
                if self.order_blocked:
                    obs["available_tasks"] = [x for x in obs["available_tasks"] if x not in self.order_blocked]
                self.robot_wait = None if running or obs["available_tasks"] else robot_wait_reason(
                    held, held_view, feas, state["pieces"], state["robot_holds"])  # fmt: skip
        if running:
            obs["note"] = "Your skill is still running: choose continue, and answer the robot if it said something."
        elif self.guard_note:
            obs["note"] = self.guard_note
            self.guard_note = None
        return obs

    def robot_board_pieces(self, state: Mapping[str, Any]) -> list[str]:
        """FRUIT_PERSON_ROBOT_BOARD_PIECES: the pieces on the robot's board, each marked in or out of his reach."""
        from cooke.tasks.fruit_skewer import state as fst

        scene = getattr(self.engine, "scene", None)
        out = []
        for n, p in sorted(state["pieces"].items()):
            if p["where"] == "board_robot":
                near = scene is None or fst.robot_board_in_reach(scene, n)
                out.append(f"{p['kind']} ({'in your reach' if near else 'out of your reach: say that you need it'})")
        return out

    def user_text(self, obs: dict) -> str:
        parts = []
        for turn in self.turns[-3:]:
            o = turn["observation"]
            parts.append("PREVIOUS OBSERVATION " + json.dumps(
                {k: o.get(k) for k in ("sim_time_s", "you_hold", "skewers_on_plate", "partner_messages",
                                       "last_result")}, ensure_ascii=False))  # fmt: skip
            parts.append("YOUR PREVIOUS RESPONSE " + json.dumps(turn.get("response"), ensure_ascii=False))
        parts.append("CURRENT OBSERVATION " + json.dumps(obs, ensure_ascii=False))
        parts.append("Answer for the CURRENT observation with one JSON object.")
        return "\n".join(parts)

    def _post(self, body: dict) -> dict:
        data = json.dumps(body).encode()
        self.calls += 1
        for attempt in range(3):
            req = urllib.request.Request(self.url, data=data, headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                    return json.load(r)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if attempt == 2:
                    self.failed_calls += 1
                    return dict(text="", error=f"server: {exc}")
                time.sleep(2.0 * (attempt + 1))
        return dict(text="")

    def decide(self, state: Mapping[str, Any], running: str | None) -> dict:
        obs = self.observation(state, running)
        k = len(self.turns)
        folder = self.out / f"decision-{k:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        text = self.user_text(obs)
        (folder / "input.json").write_text(json.dumps(obs, indent=1, ensure_ascii=False))
        (folder / "user_text.txt").write_text(text)
        (folder / "images.json").write_text("[]")
        allowed = ["continue"] if running else [*obs["available_tasks"], *CHOICES]
        started, retry, res, raw = time.monotonic(), None, None, {}
        for attempt in range(2):
            body = dict(system=self.prompt, user_text=text + (f"\n{retry}" if retry else ""), images=[],
                        max_new_tokens=self.max_new_tokens, seed=self.seed)  # fmt: skip
            raw = self._post(body)
            (folder / f"raw_response{'' if attempt == 0 else '.repair'}.json").write_text(
                json.dumps(raw, indent=1, ensure_ascii=False))  # fmt: skip
            try:
                res = parse_json(raw.get("answer_text") or raw.get("text") or "")
                if not isinstance(res, dict):
                    raise ValueError("not a JSON object")
                if res.get("choice") not in allowed:
                    raise ValueError(f"choice must be one of {allowed}")
                break
            except ValueError as exc:
                retry = f"Your answer was not valid ({exc}). Answer again with one JSON object."
                res = None
        source = "qwen" if res is not None else "invalid_output_wait"
        if res is None:
            res = dict(assessment="", intent="", choice="continue" if running else "wait", partner_message=None)
        msg = res.get("partner_message")
        if isinstance(msg, str) and msg.strip() and msg.strip().lower() not in ("null", "none"):
            self.say(msg.strip(), float(state["t"]))
        else:
            res["partner_message"] = None
        latency = time.monotonic() - started
        self.turns.append(dict(observation=obs, response=res))
        self.heard = []
        choice = res.get("choice")
        command = (dict(type="start_task", task_id=choice, duration_s=None) if choice not in (*CHOICES, "continue")
                   else dict(type=choice, task_id=None, duration_s=None))  # fmt: skip
        self.rows.append(dict(t=round(float(state["t"]), 3), k=k, partner_message=res.get("partner_message"),
                              command=command, running_skill=running, assessment=res.get("assessment"),
                              intent=res.get("intent"), choice=choice, available=obs["available_tasks"],
                              result=self.last_result, latency_s=round(latency, 2), source=source))  # fmt: skip
        return res
