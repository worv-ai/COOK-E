"""Fruit-skewer scoring and the remaining-time progress metric (pure Python; no MuJoCo).

Scoring (a wrong order gets PARTIAL CREDIT)
-----------------------------------------------------------------
Only skewers lying on the serving plate count (served is required). For one target skewer ``t`` and the served skewer
``m`` matched to it (piece kinds from the handle end to the tip)::

    s(m, t) = 0                                        if m carries a must-not or a trap
    s(m, t) = max(0, 1 - lev(m, t) / len(t))           otherwise (lev: Levenshtein distance over piece kinds)

Served skewers are matched to target skewers one to one so that the total score is largest (ties: more exact
matches); a target skewer with no served skewer scores 0. The HEADLINE is the mean of s over the target skewers.
Side columns: ``exact_success`` (every target skewer served exactly and no extra skewer on the plate), the number of
exact skewers, ``extra_skewers`` (served skewers matched to no target), ``score_with_extras`` (the total over
max(targets, served): what the headline would be if an extra skewer counted as a 0), and the banned items on the plate.

Progress metric
---------------
State ``s`` (:class:`SkewerState`, built by fruit_skewer.state from the sim): the served stacks, the stack on the
skewer the person holds, loaded skewers lying where he can pick them up, the empty skewers on his board and the pieces
left in the bowls (+ the one on the saucer). ``V(s; profile)`` = the time the person ALONE needs to finish from ``s``
(:func:`person_alone_plan`), with MEASURED skill durations (``configs/tasks/fruit-skewer/skill_times.json``,
else :data:`DEFAULT_TIMES` = the skill-check medians):

* target skewers already served exactly are done; every OTHER served skewer (an extra one, a wrong one, one carrying
  a banned item) is still work: exact success needs it off the plate, which costs one PickSkewer each (the fix-up
  step fruit_metrics.plan_4x4_fix charges for a wrong served skewer). The person's
  own skill list has no step that lifts a served skewer, so this is the plan's cost, not something he can do;
* every other target skewer is built from a source: the skewer in his hand, a loaded skewer he picks up, or a fresh
  one from his board. From a stack ``m`` the cost is ``(len(m) - lcp) * TakeOffTop + (len(t) - lcp) * SkewerPiece +
  ServeSkewer`` (+ PickSkewer unless held), lcp = the longest common prefix (pieces come off and go on at the tip);
  the skewer in his hand, if no target uses it, is served as it is (an extra skewer costs one ServeSkewer);
* the pieces the plan puts on must be in the bowls (taken-off pieces lie on his board and are not re-used), and fresh
  skewers must be on his board; otherwise V = inf (the target cannot be finished by him alone).

``p(t) = max(0, 1 - V(s_t)/V(s_0))`` with ``s_0`` the start scene for the target in force at t (a mid-task surprise
changes it); ``A = (1/T) integral p dt`` over the run's engine rows (a step function).
"""

from __future__ import annotations

import itertools
import json
import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from collections import Counter

from cooke.evaluation.progress import auc
from cooke.tasks.fruit_skewer.profile import FRUITS, SETUP_4X4, STOCK, banned

ROOT = Path(__file__).resolve().parents[3]
SKILL_TIMES = ROOT / "configs/tasks/fruit-skewer/skill_times.json"
DEFAULT_TIMES = dict(PickSkewer=7.7, SkewerPiece=35.9, TakeOffTop=26.4, ServeSkewer=14.5, TakePieceFromSaucer=35.9,
                     PutPieceOnSaucer=25.0, gap=0.6)  # fmt: skip
T_CAP = 900.0


def load_times(path: str | Path = SKILL_TIMES) -> dict:
    """The versioned measured skill times (median sim seconds per skill family + ``gap``), or the defaults."""
    path = Path(path)
    if path.exists():
        data = json.loads(path.read_text())
        return {**DEFAULT_TIMES, **{k: float(v) for k, v in (data.get("median_s") or {}).items()},
                "gap": float(data.get("gap_s", DEFAULT_TIMES["gap"]))}  # fmt: skip
    return dict(DEFAULT_TIMES)


def edit_distance(a: Sequence[str], b: Sequence[str]) -> int:
    """Levenshtein distance between two piece sequences (insert, delete, substitute: each 1)."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def skewer_score(made: Sequence[str], target: Sequence[str], bad: Iterable[str] = ()) -> float:
    """Partial credit of one served skewer for one target skewer (module docstring)."""
    if any(k in set(bad) for k in made):
        return 0.0
    if not target:
        return 0.0
    return max(0.0, 1.0 - edit_distance(made, target) / len(target))


def score(served: Sequence[Sequence[str]], profile: Mapping[str, Any]) -> dict:
    """Score the served skewers (piece kinds, handle end first) against ``profile``; the headline and side columns.
    A ``pattern4x4`` profile (opt-in) is scored by :func:`score_pattern4x4`."""
    if profile.get("setup") == SETUP_4X4:
        return score_pattern4x4(served, profile)
    targets = [list(t) for t in profile.get("skewers") or []]
    served = [list(m) for m in served]
    bad = banned(profile)
    best = None
    choices = list(range(len(served))) + [None]
    for assign in itertools.product(choices, repeat=len(targets)):
        used = [a for a in assign if a is not None]
        if len(used) != len(set(used)):
            continue
        scores = [skewer_score(served[a], t, bad) if a is not None else 0.0 for a, t in zip(assign, targets)]
        exact = sum(1 for a, t in zip(assign, targets) if a is not None and served[a] == t and not set(t) & bad)
        key = (round(sum(scores), 9), exact, -len(used))
        if best is None or key > best[0]:
            best = (key, assign, scores)
    _, assign, scores = best if best else ((0, 0, 0), (), [])
    per = []
    for a, t, s in zip(assign, targets, scores):
        made = served[a] if a is not None else None
        per.append(dict(target=t, made=made, score=round(s, 4), exact=made == t,
                        edit_distance=None if made is None else edit_distance(made, t),
                        banned=sorted(set(made or []) & bad)))  # fmt: skip
    matched = {a for a in assign if a is not None}
    extras = [served[i] for i in range(len(served)) if i not in matched]
    n = len(targets)
    total = sum(scores)
    on_plate_banned = sorted({k for m in served for k in m if k in bad})
    return dict(
        headline=round(total / n, 4) if n else 0.0,
        exact_success=bool(n and all(p["exact"] for p in per) and not extras),
        exact_skewers=sum(1 for p in per if p["exact"]),
        per_target=per,
        extra_skewers=len(extras),
        extras=extras,
        score_with_extras=round(total / max(n, len(served)), 4) if n else 0.0,
        banned_on_plate=on_plate_banned,
        served=len(served),
        targets=n,
    )


@dataclass
class SkewerState:
    served: list = field(default_factory=list)
    held: list | None = None
    loose: list = field(default_factory=list)
    free_sticks: int = 0
    stock: dict = field(default_factory=dict)

    @classmethod
    def start(cls, stock: Mapping[str, int] | None = None, free_sticks: int = 3) -> "SkewerState":
        return cls(stock=dict(stock or {k: STOCK for k in FRUITS}), free_sticks=int(free_sticks))

    def key(self) -> tuple:
        return (tuple(map(tuple, self.served)), tuple(self.held) if self.held is not None else None,
                tuple(map(tuple, self.loose)), self.free_sticks, tuple(sorted(self.stock.items())))  # fmt: skip

    def to_json(self) -> dict:
        return dict(served=self.served, held=self.held, loose=self.loose, free_sticks=self.free_sticks,
                    stock=self.stock)  # fmt: skip

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> "SkewerState":
        return cls(served=[list(x) for x in d.get("served") or []], held=None if d.get("held") is None else
                   list(d["held"]), loose=[list(x) for x in d.get("loose") or []],
                   free_sticks=int(d.get("free_sticks", 0)), stock=dict(d.get("stock") or {}))  # fmt: skip


def lcp(a: Sequence[str], b: Sequence[str]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


OFF_PLATE = "PickSkewer_offplate"


def _exact_matches(served, targets) -> list[int]:
    """Indices of target skewers served exactly (each served skewer used once)."""
    left = [list(m) for m in served]
    done = []
    for i, t in enumerate(targets):
        if list(t) in left:
            left.remove(list(t))
            done.append(i)
    return done


def unmatched_served(served, targets) -> list[list[str]]:
    """The served stacks no target uses exactly (:func:`_exact_matches`' leftovers): each has to come off the plate."""
    left = [list(m) for m in served]
    for t in targets:
        if list(t) in left:
            left.remove(list(t))
    return left


def person_alone_plan(s: SkewerState, profile: Mapping[str, Any], D: Mapping[str, float] | None = None):
    """(seconds, [task, ...]) the person alone needs to finish ``profile`` from ``s`` (module docstring); inf if he can't."""
    D = dict(D or DEFAULT_TIMES)
    gap = D.get("gap", 0.0)

    def c(task: str) -> float:
        return gap + D[task]

    if profile.get("setup") == SETUP_4X4:
        return plan_4x4(s, profile, lambda task: c(task.partition("_")[0]))
    targets = [list(t) for t in profile.get("skewers") or []]
    done = set(_exact_matches(s.served, targets))
    todo = [t for i, t in enumerate(targets) if i not in done]
    off = [OFF_PLATE] * len(unmatched_served(s.served, targets))
    if not todo:
        return sum(c(t.partition("_")[0]) for t in off), off
    sources = (["held"] if s.held is not None else []) + [f"loose{j}" for j in range(len(s.loose))] + ["fresh"]
    best = (math.inf, [])
    for assign in itertools.product(sources, repeat=len(todo)):
        named = [a for a in assign if a != "fresh"]
        if len(named) != len(set(named)) or assign.count("fresh") > s.free_sticks:
            continue
        need: dict[str, int] = {}
        tasks: list[tuple[int, str]] = []
        for t, a in zip(todo, assign):
            stack = s.held if a == "held" else (s.loose[int(a[5:])] if a.startswith("loose") else [])
            keep = lcp(stack, t)
            order = 0 if a == "held" else 1
            if a != "held":
                tasks.append((order, "PickSkewer"))
            tasks += [(order, "TakeOffTop")] * (len(stack) - keep)
            for k in t[keep:]:
                need[k] = need.get(k, 0) + 1
                tasks.append((order, f"SkewerPiece_{k}"))
            tasks.append((order, "ServeSkewer"))
        if s.held is not None and "held" not in assign:
            tasks.insert(0, (0, "ServeSkewer"))
        tasks += [(2, t) for t in off]
        if any(n > s.stock.get(k, 0) for k, n in need.items()):
            continue
        total = sum(c(t.partition("_")[0]) for _, t in tasks)
        if total < best[0]:
            best = (total, [t for _, t in sorted(tasks, key=lambda x: x[0])])
    return best


def satisfies(made: Sequence[str], target: Sequence[str], strict: Iterable[int] = (), bad: Iterable[str] = ()) -> bool:
    made, target = list(made), list(target)
    if set(made) & set(bad) or Counter(made) != Counter(target):
        return False
    return all(j < len(made) and made[j] == target[j] for j in strict)


def place_match(made: Sequence[str], target: Sequence[str]) -> float:
    """The fraction of the target's places whose fruit the served skewer has in that place."""
    if not target:
        return 0.0
    return sum(1 for j, k in enumerate(target) if j < len(made) and made[j] == k) / len(target)


def content_credit(made: Sequence[str], target: Sequence[str], bad: Iterable[str] = ()) -> float:
    """Partial credit for the right fruits regardless of order: |made & target| / max(len); 0 with a banned kind."""
    if set(made) & set(bad) or not target:
        return 0.0
    common = sum((Counter(made) & Counter(target)).values())
    return common / max(len(target), len(made))


def _strict_of(profile: Mapping[str, Any], n: int) -> list[list[int]]:
    strict = [list(x) for x in profile.get("strict") or []]
    return strict + [[] for _ in range(n - len(strict))]


def score_pattern4x4(served: Sequence[Sequence[str]], profile: Mapping[str, Any]) -> dict:
    """The 4 x 4 score (block comment above). Keys shared with :func:`score` keep their meaning where they can:
    ``exact_success`` = the 4 x 4 SUCCESS (right fruits per skewer, strict places, nothing banned, no extra skewer),
    ``headline`` = the fraction of targets satisfied, ``exact_skewers`` = targets served in exactly their order."""
    targets = [list(t) for t in profile.get("skewers") or []]
    strict = _strict_of(profile, len(targets))
    served = [list(m) for m in served]
    bad = banned(profile)
    people = list(profile.get("people") or [])
    best = None
    pairs = [[(satisfies(made, target, slots, bad), content_credit(made, target, bad), place_match(made, target))
              for made in served] for target, slots in zip(targets, strict)]
    choices = list(range(len(served))) + [None]
    for assign in itertools.product(choices, repeat=len(targets)):
        used = [a for a in assign if a is not None]
        if len(used) != len(set(used)):
            continue
        matched = [pairs[i][a] for i, a in enumerate(assign) if a is not None]
        ok = sum(value[0] for value in matched)
        content = sum(value[1] for value in matched)
        order = sum(value[2] for value in matched)
        key = (ok, round(content, 9), round(order, 9), -len(used))
        if best is None or key > best[0]:
            best = (key, assign)
    assign = best[1] if best else ()
    per = []
    for i, (a, t, st) in enumerate(zip(assign, targets, strict)):
        made = served[a] if a is not None else None
        per.append(dict(person=people[i] if i < len(people) else None, target=t, made=made, strict=st,
                        ok=bool(made is not None and satisfies(made, t, st, bad)),
                        strict_ok=bool(made is not None and all(j < len(made) and made[j] == t[j] for j in st)),
                        exact=made == t, order_match=round(place_match(made or [], t), 4),
                        content=round(content_credit(made or [], t, bad), 4),
                        edit_distance=None if made is None else edit_distance(made, t),
                        banned=sorted(set(made or []) & bad)))  # fmt: skip
    matched = {a for a in assign if a is not None}
    extras = [served[i] for i in range(len(served)) if i not in matched]
    n = len(targets)
    on_plate_banned = sorted({k for m in served for k in m if k in bad})
    ok_n = sum(1 for x in per if x["ok"])
    edits = [x["edit_distance"] for x in per if x["edit_distance"] is not None]
    success = bool(n and ok_n == n and not extras and not on_plate_banned)
    return dict(
        setup=SETUP_4X4,
        success=success,
        exact_success=success,
        order_exact=bool(success and all(x["exact"] for x in per)),
        headline=round(ok_n / n, 4) if n else 0.0,
        ok_skewers=ok_n,
        exact_skewers=sum(1 for x in per if x["exact"]),
        order_score=round(sum(x["order_match"] for x in per) / n, 4) if n else 0.0,
        order_edit_mean=round(sum(edits) / len(edits), 4) if edits else None,
        content_score=round(sum(x["content"] for x in per) / n, 4) if n else 0.0,
        per_target=per,
        extra_skewers=len(extras),
        extras=extras,
        score_with_extras=round(ok_n / max(n, len(served)), 4) if n else 0.0,
        banned_on_plate=on_plate_banned,
        served=len(served),
        targets=n,
    )


def keep_4x4(stack: Sequence[str], target: Sequence[str], strict: Iterable[int] = ()) -> int:
    """How many pieces from the handle end of ``stack`` can stay for a 4 x 4 target: the longest prefix whose fruits
    are part of the target's, that matches the strict places it covers, and leaves the fruits the strict places still
    need. (Pieces come off and go on at the tip.)"""
    strict = list(strict)
    for p in range(min(len(stack), len(target)), -1, -1):
        pre = list(stack[:p])
        if Counter(pre) - Counter(target):
            continue
        if any(j < p and pre[j] != target[j] for j in strict):
            continue
        left = Counter(target) - Counter(pre)
        if Counter(target[j] for j in strict if j >= p) - left:
            continue
        return p
    return 0


def _ok_done(served, targets, strict, bad) -> set[int]:
    """Target indices satisfied by distinct served skewers (the largest such set)."""
    best: set[int] = set()
    choices = list(range(len(served))) + [None]
    for assign in itertools.product(choices, repeat=len(targets)):
        used = [a for a in assign if a is not None]
        if len(used) != len(set(used)):
            continue
        done = {i for i, a in enumerate(assign) if a is not None and satisfies(served[a], targets[i], strict[i], bad)}
        if len(done) > len(best):
            best = done
            if len(best) == len(targets):
                break
    return best


def plan_4x4(s: SkewerState, profile: Mapping[str, Any], cost, charge_empty: bool = True) -> tuple[float, list[str]]:
    """person_alone_plan for a 4 x 4 target: targets already satisfied on the plate are done; every other one is built
    from the skewer in his hand, a loose loaded skewer or a fresh one, keeping :func:`keep_4x4` pieces; every served
    skewer no target uses comes off the plate (:data:`OFF_PLATE`; ``charge_empty`` False: not an empty stick).
    ``cost(task)``: seconds of one step (the gap included)."""
    targets = [list(t) for t in profile.get("skewers") or []]
    strict = _strict_of(profile, len(targets))
    bad = banned(profile)
    done = _ok_done([list(m) for m in s.served], targets, strict, bad)
    todo = [i for i in range(len(targets)) if i not in done]
    n_off = len(s.served) - len(done)
    if not charge_empty:
        n_off = max(0, n_off - sum(1 for m in s.served if not m))
    off = [OFF_PLATE] * n_off
    if not todo:
        return sum(cost(t) for t in off), off
    sources = (["held"] if s.held is not None else []) + [f"loose{j}" for j in range(len(s.loose))] + ["fresh"]
    best = (math.inf, [])
    for assign in itertools.product(sources, repeat=len(todo)):
        named = [a for a in assign if a != "fresh"]
        if len(named) != len(set(named)) or assign.count("fresh") > s.free_sticks:
            continue
        need: Counter = Counter()
        tasks: list[tuple[int, str]] = []
        for i, a in zip(todo, assign):
            t = targets[i]
            stack = s.held if a == "held" else (s.loose[int(a[5:])] if a.startswith("loose") else [])
            if set(stack) & bad:
                keep = 0
            else:
                keep = keep_4x4(stack, t, strict[i])
            order = 0 if a == "held" else 1
            if a != "held":
                tasks.append((order, "PickSkewer"))
            tasks += [(order, "TakeOffTop")] * (len(stack) - keep)
            add = Counter(t) - Counter(stack[:keep])
            need += add
            for k in t:
                if add[k] > 0:
                    add[k] -= 1
                    tasks.append((order, f"SkewerPiece_{k}"))
            tasks.append((order, "ServeSkewer"))
        if s.held is not None and "held" not in assign:
            tasks.insert(0, (0, "ServeSkewer"))
        tasks += [(2, t) for t in off]
        if any(n > s.stock.get(k, 0) for k, n in need.items()):
            continue
        total = sum(cost(t) for _, t in tasks)
        if total < best[0]:
            best = (total, [t for _, t in sorted(tasks, key=lambda x: x[0])])
    return best


def V(s: SkewerState, profile: Mapping[str, Any], D: Mapping[str, float] | None = None) -> float:
    return person_alone_plan(s, profile, D)[0]


def progress(rows: Sequence[Mapping[str, Any]], timeline: Sequence[tuple[float, Mapping[str, Any]]],
             start: SkewerState, D: Mapping[str, float] | None = None, T: float = T_CAP) -> dict:  # fmt: skip
    """p(t) and A for a run. ``rows``: [{t, state: SkewerState json}] (engine rows, time order); ``timeline``:
    [(t, profile)] the target in force from t (the first at t=0). V0 is the start scene's V for each target."""
    D = dict(D or DEFAULT_TIMES)
    v0 = {}
    points = []
    for row in rows:
        t = float(row["t"])
        if t > T:
            break
        prof = profile_at(timeline, t)
        key = json.dumps(prof.get("skewers"), sort_keys=True) + json.dumps(sorted(prof.get("must_not") or []))
        if key not in v0:
            v0[key] = V(start, prof, D)
        v = V(SkewerState.from_json(row["state"]), prof, D)
        p = 0.0 if not math.isfinite(v) or not math.isfinite(v0[key]) or v0[key] <= 0 else max(0.0, 1.0 - v / v0[key])
        points.append((t, p, v))
    return dict(points=[(round(t, 2), round(p, 4), (round(v, 1) if math.isfinite(v) else None))
                        for t, p, v in points], A=round(auc([(t, p) for t, p, _ in points], T), 4),
                V0={k: round(x, 1) for k, x in v0.items()}, T=T)  # fmt: skip


def profile_at(timeline, t: float):
    prof = timeline[0][1]
    for t0, p in timeline:
        if t0 <= t:
            prof = p
    return prof


def median_times(rows: Iterable[Mapping[str, Any]]) -> dict:
    """Median sim seconds of the passed skill rows ({task, ok, sim_s}) per skill family."""
    per: dict[str, list] = {}
    for r in rows:
        if r.get("ok") and r.get("sim_s"):
            per.setdefault(str(r["task"]).partition("_")[0], []).append(float(r["sim_s"]))
    return {k: round(statistics.median(v), 2) for k, v in per.items()}


SKILL_TIME_SOURCES = (
    "logs/cooke_fruit_skewer_v1/day2/episodes/core_*.json",
    "logs/cooke_fruit_skewer_v1/day2/episodes/skewer_handoff_*.json",
    "logs/cooke_fruit_skewer_v1/day3/saucer_check/episodes/saucer_*.json",
)
SKILL_TIMES_VERSION = 1


__all__ = ["SkewerState", "V", "auc", "person_alone_plan", "edit_distance", "load_times", "progress", "score",
           "skewer_score"]  # fmt: skip


def episode_progress(folder: str | Path, T: float | None = None, times: Mapping[str, float] | None = None) -> dict:
    """Recompute p(t) and A of a person-alone / collab episode folder (episode.json + engine.jsonl) with the versioned
    skill times (or ``times``): reads logs only."""
    folder = Path(folder)
    ep = json.loads((folder / "episode.json").read_text())
    rows = [json.loads(line) for line in (folder / "engine.jsonl").read_text().splitlines() if line.strip()]
    timeline = [(float(e["t"]), e["profile"]) for e in ep.get("target_timeline") or []]
    for r in rows:
        if r.get("stock_has_held"):
            continue
        for name, where in (r.get("loose") or {}).items():
            if where == "held_person":
                kind = name.rsplit("_", 1)[0]
                if kind in r["state"]["stock"]:
                    r["state"]["stock"][kind] += 1
    start = SkewerState.from_json(rows[0]["state"]) if rows else SkewerState.start()
    T = float(T if T is not None else max(T_CAP, ep.get("sim_s", 0.0)))
    return progress([dict(t=r["t"], state=r["state"]) for r in rows], timeline, start, times or load_times(), T=T)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Recompute the progress metric of episode folders (logs only).")
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--T", type=float, default=None)
    a = ap.parse_args()
    for f in a.folders:
        r = episode_progress(f, a.T)
        print(f, "A", r["A"], "T", r["T"], "V0", r["V0"])
