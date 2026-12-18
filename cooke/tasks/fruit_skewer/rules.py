"""The fruit-skewer rules as YAML (configs/tasks/fruit-skewer/engine), opt-in.

The default fruit engine decides in Python (fruit_skewer.state.FruitSkewerState.feasible for "can this skill start",
fruit_skewer.skills.check for "did it succeed", fruit_skewer.score.score for the goal). This module is the same rules
written as atomic tasks (``pre`` / ``success`` predicates, the task ``goal``) in the sandwich_v10 format, evaluated by
the State Engine's condition evaluator (cooke/state_engine/core/engine.py, ``StateEngine.evaluate``).
Python only MEASURES predicates (one function per predicate name, :data:`START_PREDICATES` / :data:`SUCCESS_PREDICATES`
/ :data:`GOAL_PREDICATES`), from the same observed state the Python path reads; the YAML says which predicates a skill
needs, and the engine decides.

Mode (:func:`mode`): env ``FRUIT_RULES`` = ``python`` (default) | ``yaml`` | ``compare``, else the scenario script's
``rules:`` field (the task recipe, configs/tasks/fruit-skewer/recipe.yaml), else ``python``.

- ``python``: nothing here runs; the engine and the skills behave exactly as before.
- ``yaml``: the start and success decisions come from the YAML (the success text keeps the Python check's narration).
- ``compare``: decisions stay Python's; both paths run on every engine observation (and every tick while a skill runs)
  and the agreement counts go to ``FRUIT_RULES_LOG`` (jsonl of mismatches + ``<log>.summary.<pid>.json``).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Mapping

import yaml

from cooke.tasks.fruit_skewer import score as fscore
from cooke.tasks.fruit_skewer import skills as fs
from cooke.tasks.fruit_skewer.profile import scoring_view

Fact = tuple

TASK_DIR = Path(__file__).resolve().parents[3] / "configs/tasks/fruit-skewer/engine"
MODES = ("python", "yaml", "compare")
PERSON_SKEWER_HOMES = ("board_person", "holder_person", "holder_shared")


@lru_cache(maxsize=1)
def documents() -> tuple[dict, dict]:
    return tuple(yaml.safe_load((TASK_DIR / name).read_text()) for name in ("task.yaml", "atomics.yaml"))  # type: ignore


def mode() -> str:
    """``FRUIT_RULES`` env, else the scenario script's ``rules:``, else ``python``."""
    env = os.environ.get("FRUIT_RULES", "").strip().lower()
    if env:
        if env not in MODES:
            raise ValueError(f"FRUIT_RULES={env!r}: one of {MODES}")
        return env
    try:
        from cooke.tasks.fruit_skewer.profile import load_script

        value = str(load_script().get("rules") or "python").strip().lower()
    except Exception:  # noqa: BLE001  (no readable script: the default)
        return "python"
    return value if value in MODES else "python"


@lru_cache(maxsize=1)
def engine():
    """The State Engine with the fruit goal (no task DAG: only its condition evaluator is used)."""
    from cooke.state_engine.core.engine import StateEngine
    from cooke.state_engine.core.predicates import parse_preds
    from cooke.state_engine.core.schema import Recipe

    doc = documents()[0]
    return StateEngine(Recipe(doc["name"], goal=parse_preds(doc["goal"]), tasks={}))


def evaluate(conditions: list[Fact], facts: set[Fact]):
    """StateEngine.evaluate on one live snapshot whose facts are the measured ones (nothing unobserved)."""
    from cooke.state_engine.core.engine import StateSnapshot

    return engine().evaluate(list(conditions), StateSnapshot({}, facts=frozenset(facts)))


@dataclass(frozen=True)
class Grounded:
    id: str
    family: str
    pre: tuple
    why: Mapping[str, str]
    bindings: Mapping[str, str]
    schedule: bool = True


def _fill(rows, bindings) -> list[Fact]:
    from cooke.state_engine.core.predicates import parse_pred

    return [parse_pred(str(r).format_map(bindings)) for r in rows or ()]


def grounded(skewers_present, *, schedule_only: bool = True) -> list[Grounded]:
    """Every atomic grounded over the present person skewers and the library's fruits, in feasible()'s listing order:
    per skewer the skewer atomics (fruit innermost), then the rest (TakeSkewerFromRobot, PutPieceOnSaucer_<fruit>)."""
    doc, atomics = documents()
    skewers = [s for s in doc["ground"]["skewer"] if s in skewers_present]
    fruits = list(doc["ground"]["fruit"])
    out: list[Grounded] = []

    def emit(family, a, b):
        if schedule_only and not a.get("schedule", True):
            return
        out.append(Grounded(a["id"].format_map(b), family, tuple(_fill(a.get("pre"), b)), dict(a.get("why") or {}),
                            dict(b), a.get("schedule", True)))  # fmt: skip

    for s in skewers:
        k = s.rsplit("_", 1)[1]
        for family, a in atomics["atomics"].items():
            g = list(a.get("ground") or [])
            if g == ["skewer"]:
                emit(family, a, dict(skewer=s, k=k))
            elif g == ["skewer", "fruit"]:
                for f in fruits:
                    emit(family, a, dict(skewer=s, k=k, fruit=f))
    for family, a in atomics["atomics"].items():
        g = list(a.get("ground") or [])
        if not g:
            emit(family, a, {})
        elif g == ["fruit"]:
            for f in fruits:
                emit(family, a, dict(fruit=f))
    return out


@dataclass
class StartContext:
    """What feasible() reads, computed once per call (the same expressions as FruitSkewerState.feasible)."""

    scene: Any
    st: Mapping[str, Any]
    held: str | None
    hands_full: bool
    piece_in_hand: bool
    saucer_free: list = field(default_factory=list)
    h: Any = None

    @classmethod
    def of(cls, scene, st, h=None) -> "StartContext":
        sk, pieces = st["skewers"], st["pieces"]
        person = st["person_holds"]
        held = next((n for n in person if n in sk), None)
        hands_full = len([n for n in person if n in pieces]) + (1 if held else 0) >= 2
        piece_in_hand = any(n in pieces for n in person)
        on = [p for p in st["saucer"] if p not in st["robot_holds"]]
        return cls(scene, st, held, hands_full, piece_in_hand, on, h)


def _picking_hand_free(c: StartContext) -> bool:
    if c.h is None:
        return False
    held = fs.held_skewer(c.scene, c.h)
    side = fs.other(held[1]) if held else "r"
    return c.h.body.held[side] is None


START_PREDICATES: dict[str, Callable[..., bool]] = {
    "holds_no_skewer": lambda c: c.held is None,
    "holds": lambda c, s: c.held == s,
    "empty_at_home": lambda c, s: (s in c.st["skewers"] and not c.st["skewers"][s]["stack"]
                                   and c.st["skewers"][s]["where"] in PERSON_SKEWER_HOMES),  # fmt: skip
    "no_piece_in_hand": lambda c: not c.piece_in_hand,
    "loaded": lambda c, s: bool(c.st["skewers"][s]["stack"]),
    "free_hand": lambda c: not c.hands_full,
    "in_bowl": lambda c, f: c.st["stock"].get(f, 0) > 0,
    "saucer_piece": lambda c: bool(c.saucer_free),
    "robot_offers_skewer": lambda c: any(fs.robot_offers(c.scene, n) for n in c.st["skewers"]),
    "has_saucer": lambda c: bool(c.scene.has_saucer()),
    "saucer_empty": lambda c: not c.st["saucer"],
    "robot_offers_piece": lambda c, f: any(fs.robot_offers(c.scene, p) and k == f for p, k in c.scene.pieces.items()),
    "picking_hand_free": _picking_hand_free,
}


def measure(conditions, table: Mapping[str, Callable[..., bool]], ctx) -> set[Fact]:
    """The facts among ``conditions`` that hold, each measured by its predicate's Python function."""
    return {f for f in conditions if table[f[0]](ctx, *f[1:])}


def reason(g: Grounded, missing: Fact, ctx: StartContext) -> str:
    template = g.why.get(missing[0]) or documents()[0]["reasons"][missing[0]]
    holder_note = (" or standing in your holder"
                   if ctx.scene.body("holder_person") >= 0 or ctx.scene.body("holder_shared") >= 0 else "")
    return template.format(held=ctx.held, holder_note=holder_note, skewer=g.bindings.get("skewer", ""),
                           fruit=g.bindings.get("fruit", ""))  # fmt: skip


def feasible_yaml(scene, st, h=None) -> dict[str, str]:
    """feasible() from the YAML: every offered skill -> '' or the reason of its first missing ``pre``."""
    ctx = StartContext.of(scene, st, h)
    out: dict[str, str] = {}
    for g in grounded(st["skewers"]):
        res = evaluate(list(g.pre), measure(g.pre, START_PREDICATES, ctx))
        out[g.id] = "" if res.satisfied else reason(g, res.missing[0], ctx)
    return out


@dataclass
class SuccessContext:
    scene: Any
    h: Any
    info: Mapping[str, Any]
    track: Mapping[str, Any]


def _up(c: SuccessContext, x: str) -> float:
    return float(c.scene.centre(x)[2] - c.scene.worktop_z())


def _in_front(c: SuccessContext, x: str) -> bool:
    sc = c.scene
    centre = sc.centre(x)
    base = sc.data.xpos[sc.model.body("base").id]
    up = centre[2] - sc.worktop_z()
    return bool(0.12 < centre[0] - base[0] < 0.55 and abs(centre[1] - base[1]) < 0.30 and up > 0.08)


def _on_board(c: SuccessContext, x: str) -> bool:
    sc = c.scene
    return bool(sc.inside_xy(x, fs.BOARD) and sc.box(x)[0][2] < sc.top(fs.BOARD) + 0.02)


def _on_plate(c: SuccessContext, x: str) -> bool:
    stick_c, _, _, _ = c.scene.stick(x)
    lo, hi = c.scene.box(fs.PLATE)
    return bool(lo[0] < stick_c[0] < hi[0] and lo[1] < stick_c[1] < hi[1] and stick_c[2] < hi[2] + 0.04)


SUCCESS_PREDICATES: dict[str, Callable[..., bool]] = {
    "holds": lambda c, x: (hs := fs.held_skewer(c.scene, c.h)) is not None and hs[0] == x,
    "level": lambda c, x: fs.held_level_ok(c.scene, x),
    "in_front": _in_front,
    "released": lambda c, x: x not in c.h.attached,
    "off_stick": lambda c, x: c.scene.pierced_by(x) is None,
    "on_board": _on_board,
    "rest_kept": lambda c, s: c.scene.on(s) == list(c.info["before"])[:-1],
    "on_plate": _on_plate,
    "pieces_kept": lambda c, x: c.scene.on(x) == list(c.info["before"]),
    "robot_holds_skewer": lambda c, x: bool(c.scene.finger_touch(x)) and _up(c, x) > 0.06,
    "robot_holds_piece": lambda c, x: bool(c.scene.finger_touch(x)) and _up(c, x) > 0.05,
    "pierced": lambda c, x, s: c.scene.pierced_by(x) == s,
    "added_at_tip": lambda c, x, s: c.scene.on(s) == [*c.info["before"], x],
    "robot_let_go": lambda c, x: not c.scene.finger_touch(x),
    "on_saucer": lambda c, x: bool(c.scene.on_saucer(x)),
    "still": lambda c, x: fs.still(c.scene, x),
    "nothing_knocked": lambda c: not c.track.get("knocked", []),
}


def success_conditions(task: str, info: Mapping[str, Any]) -> list[Fact] | None:
    """The started skill's grounded ``success`` (None: no atomic for it, the Python 'no check')."""
    family = task.partition("_")[0]
    a = documents()[1]["atomics"].get(family)
    if a is None or not a.get("success"):
        return None
    b = dict(item=info.get("item") or "", skewer=info.get("skewer") or "", kind=info.get("kind") or "")
    return _fill(a["success"], b)


def success_yaml(task: str, scene, info, h, track):
    """(ok, EvaluationResult or None) of the started skill's YAML ``success``."""
    conds = success_conditions(task, info)
    if conds is None:
        return False, None
    res = evaluate(conds, measure(conds, SUCCESS_PREDICATES, SuccessContext(scene, h, info, track)))
    return res.satisfied is True, res


def _score(c):
    return c["score"]


GOAL_PREDICATES: dict[str, Callable[..., bool]] = {
    "targets_served_exactly": lambda c: bool(_score(c)["targets"]) and all(p["exact"] for p in _score(c)["per_target"]),
    "no_extra_skewers": lambda c: _score(c)["extra_skewers"] == 0,
    "no_banned_on_plate": lambda c: not _score(c)["banned_on_plate"],
}


def goal_yaml(served_stacks, profile) -> bool:
    ctx = dict(score=fscore.score(served_stacks, scoring_view(profile)))
    goal = engine().recipe.goal
    return evaluate(goal, measure(goal, GOAL_PREDICATES, ctx)).satisfied is True


class Ledger:
    """Agreement counts of compare mode (and the mismatches), written to FRUIT_RULES_LOG."""

    def __init__(self, path: str | None):
        self.path = Path(path) if path else None
        self.counts: dict[str, Any] = dict(feasible_calls=0, feasible_keys=0, feasible_decision_agree=0,
                                           feasible_reason_agree=0, feasible_keyset_agree=0, success_evals=0,
                                           success_agree=0, success_final=0, success_final_agree=0, goal_evals=0,
                                           goal_agree=0, errors=0, by_skill={}, final_by_skill={})  # fmt: skip
        self._since_flush = 0

    def _row(self, row: dict) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as fh:
            fh.write(json.dumps(row, default=str) + "\n")

    def flush(self, force: bool = False) -> None:
        self._since_flush += 1
        if self.path is None or not (force or self._since_flush >= 25):
            return
        self._since_flush = 0
        Path(f"{self.path}.summary.{os.getpid()}.json").write_text(json.dumps(self.counts, indent=1, sort_keys=True))

    def feasible(self, t, py: dict, ym: dict) -> None:
        c = self.counts
        c["feasible_calls"] += 1
        keys = list(py)
        c["feasible_keyset_agree"] += int(set(py) == set(ym))
        for k in keys:
            c["feasible_keys"] += 1
            fam = k.partition("_")[0]
            row = c["by_skill"].setdefault(fam, [0, 0])
            row[0] += 1
            same_decision = (py[k] == "") == (ym.get(k, None) == "")
            row[1] += int(same_decision)
            c["feasible_decision_agree"] += int(same_decision)
            c["feasible_reason_agree"] += int(py[k] == ym.get(k))
            if py[k] != ym.get(k):
                self._row(dict(kind="feasible", t=t, task=k, python=py[k], yaml=ym.get(k)))
        for k in set(ym) - set(py):
            self._row(dict(kind="feasible_extra_key", t=t, task=k, yaml=ym[k]))
        self.flush()

    def success(self, t, task, py_ok: bool, ym_ok: bool, final: bool, detail: str = "") -> None:
        c = self.counts
        fam = task.partition("_")[0]
        c["success_evals"] += 1
        c["success_agree"] += int(py_ok == ym_ok)
        row = c["by_skill"].setdefault("success:" + fam, [0, 0])
        row[0] += 1
        row[1] += int(py_ok == ym_ok)
        if final:
            c["success_final"] += 1
            c["success_final_agree"] += int(py_ok == ym_ok)
            fr = c["final_by_skill"].setdefault(fam, [0, 0, 0])
            fr[0] += 1
            fr[1] += int(py_ok == ym_ok)
            fr[2] += int(py_ok)
        if py_ok != ym_ok:
            self._row(dict(kind="success", t=t, task=task, python=py_ok, yaml=ym_ok, final=final, detail=detail))
        self.flush(force=final)

    def goal(self, t, py: bool, ym: bool) -> None:
        self.counts["goal_evals"] += 1
        self.counts["goal_agree"] += int(py == ym)
        if py != ym:
            self._row(dict(kind="goal", t=t, python=py, yaml=ym))

    def error(self, where: str, exc: Exception) -> None:
        self.counts["errors"] += 1
        self._row(dict(kind="error", where=where, error=repr(exc)))
        self.flush(force=True)


_LEDGER: Ledger | None = None


def ledger() -> Ledger:
    global _LEDGER
    if _LEDGER is None:
        _LEDGER = Ledger(os.environ.get("FRUIT_RULES_LOG"))
        import atexit

        atexit.register(_LEDGER.flush, True)
    return _LEDGER


def feasible(state_engine, rules: str) -> dict[str, str]:
    """FruitSkewerState.feasible() in the ``yaml`` / ``compare`` modes."""
    st = state_engine.state or state_engine.observe()
    if rules == "yaml":
        return feasible_yaml(state_engine.scene, st)
    py = state_engine._feasible_python()
    try:
        ledger().feasible(st.get("t"), py, feasible_yaml(state_engine.scene, st))
    except Exception as exc:  # noqa: BLE001  (compare mode never changes the episode)
        ledger().error("feasible", exc)
    return py


def compare_observation(state_engine) -> None:
    """compare mode, every engine observation: feasible() and the goal, both paths."""
    feasible(state_engine, "compare")
    try:
        py = bool(state_engine.state["verdict"]["exact_success"])
        ledger().goal(state_engine.state.get("t"), py, goal_yaml(state_engine.served_stacks(), state_engine.profile))
    except Exception as exc:  # noqa: BLE001
        ledger().error("goal", exc)


def check(rules: str, task: str, scene, info, h, track) -> tuple[bool, str]:
    """fruit_skewer.skills.check in the ``yaml`` / ``compare`` modes (the final check when the skill's motion ends).
    The text is the Python check's narration; in ``yaml`` mode the decision is the YAML's."""
    py_ok, text = fs.check(task, scene, info, h, track)
    try:
        ym_ok, res = success_yaml(task, scene, info, h, track)
    except Exception as exc:  # noqa: BLE001
        if rules == "yaml":
            raise
        ledger().error("success", exc)
        return py_ok, text
    if rules == "compare":
        ledger().success(float(scene.data.time), task, bool(py_ok), ym_ok, True, res.reason if res else "no check")
        return py_ok, text
    if ym_ok != bool(py_ok):
        text += f"; rules(yaml): {res.reason if res else 'no check'}"
    return ym_ok, text


def compare_success_tick(task: str, scene, info, h, track) -> None:
    """compare mode, every tick while a skill runs: the success check on the in-between states."""
    try:
        py_ok, _ = fs.check(task, scene, info, h, track)
        ym_ok, res = success_yaml(task, scene, info, h, track)
        ledger().success(float(scene.data.time), task, bool(py_ok), ym_ok, False, res.reason if res else "no check")
    except Exception as exc:  # noqa: BLE001
        ledger().error("success_tick", exc)


__all__ = ["MODES", "mode", "documents", "grounded", "feasible_yaml", "success_yaml", "goal_yaml", "feasible", "check",
           "START_PREDICATES", "SUCCESS_PREDICATES", "GOAL_PREDICATES"]
