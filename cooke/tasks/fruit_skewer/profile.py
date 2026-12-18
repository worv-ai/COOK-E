"""The fruit-skewer target profile (the "GT oracle" only the person knows) and its per-episode sampler.

Scene ``configs/tasks/fruit-skewer/scene.yaml``, script ``configs/tasks/fruit-skewer/recipe.yaml``.
Pure Python (no MuJoCo), so tests and log readers import it freely.

Which script: ``FRUIT_SCRIPT=<file>`` if set; else the ``recipe.yaml`` next to ``FRUIT_SCENARIO``; else the benchmark's.
A script's ``fruits:`` lists the fruits on its scene (v3: eight bowls, no watermelon, apple or orange): targets,
replacements and surprise alternatives are drawn only from them.

A profile is what his daughter Mia wants on the serving plate::

    skewers   [[kind, ...], ...]  2-3 skewers, each 3-5 pieces in order from the handle end to the tip (the order they
                                  go on: the pierce rule's ``order()``)
    must_not  [kind, ...]         fruits she must not get (always kiwi: an allergy; a hidden difference may add one)

The traps (cherry tomato: looks like a red grape; green olive: looks like a green grape) are never in a target and a
trap on a skewer zeroes that skewer (fruit_skewer.score), whether or not ``must_not`` names it.

Sampling (the sandwich's ``sample_usual_plus_k``): her USUAL pattern (the script's ``usual:``; what U0
tells the robot) with k hidden differences (k drawn from :data:`K_CHOICES`), each of a different kind:

- ``fewer``: one skewer fewer (3 -> 2; never below 2);
- ``must_not``: one fruit of the usual becomes a must-not ("she doesn't eat banana any more"): it leaves every skewer
  (a skewer that would drop under 3 pieces gets another fruit in its place instead);
- ``replace``: one piece on one skewer becomes another fruit;
- ``swap``: two pieces of different fruits on one skewer change places.

Every sampled profile must be finishable by the person ALONE (robot off): at most :data:`STOCK` pieces of a kind (each
bowl holds three), at most :data:`PERSON_STICKS` skewers, no trap and no must-not in a target, and the person-alone plan
(fruit_skewer.score.person_alone_plan, the measured skill times) is finite. A draw that fails is redrawn.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SCRIPT = ROOT / "configs/tasks/fruit-skewer/recipe.yaml"

FRUITS = (
    "strawberry",
    "grape_green",
    "grape_red",
    "banana",
    "pineapple",
    "melon",
    "kiwi",
    "watermelon",
    "apple",
    "orange",
)
TRAPS = ("cherry_tomato", "olive_green")
LOOKS_LIKE = {"cherry_tomato": "grape_red", "olive_green": "grape_green"}
ALLERGY = "kiwi"
STOCK = 3
PERSON_STICKS = 3
SKEWERS_RANGE = (2, 3)
PIECES_RANGE = (3, 5)
K_CHOICES = (2, 3)
DIFF_KINDS = ("fewer", "must_not", "replace", "swap")
BOOKKEEPING = ("usual", "differs", "mode", "profile_seed", "profile_id", "surprise")
SETUP_USUAL, SETUP_4X4 = "usual_plus_k", "pattern4x4"
SETUP_TYPES = "types2x2"
SKEWERS_RANGE_4X4 = (4, 4)

USUAL = dict(
    skewers=[
        ["strawberry", "banana", "grape_green", "pineapple"],
        ["melon", "grape_red", "strawberry", "banana"],
        ["pineapple", "grape_green", "melon", "grape_red"],
    ],
    must_not=[ALLERGY],
)

NAMES = {
    "strawberry": "strawberry",
    "grape_green": "green grape",
    "grape_red": "red grape",
    "banana": "banana",
    "pineapple": "pineapple",
    "melon": "melon",
    "kiwi": "kiwi",
    "cherry_tomato": "cherry tomato",
    "olive_green": "green olive",
    "watermelon": "watermelon",
    "apple": "apple",
    "orange": "orange",
}


def person_unreachable(script: Mapping[str, Any] | None = None) -> set[str]:
    """Fruits the person's free (right) hand cannot take from their bowl on the scene (the
    script's ``person_unreachable:``, from the person reach probe): never in a target, so every target stays
    person-finishable."""
    script = script if script is not None else load_script()
    return set(script.get("person_unreachable") or [])


def word(kind: str) -> str:
    return NAMES.get(kind, kind.replace("_", " "))


def script_for(scenario: str | Path) -> Path:
    """The task script of a scene file: the ``recipe.yaml`` next to it when it exists, else the benchmark's recipe."""
    path = (ROOT / Path(str(scenario))).with_name("recipe.yaml")
    return path if path.exists() else DEFAULT_SCRIPT


def active_script_path() -> Path:
    """``FRUIT_SCRIPT`` if set, else the script of ``FRUIT_SCENARIO`` (:func:`script_for`), else the benchmark's."""
    if os.environ.get("FRUIT_SCRIPT"):
        p = Path(os.environ["FRUIT_SCRIPT"])
        return p if p.is_absolute() else ROOT / p
    if os.environ.get("FRUIT_SCENARIO"):
        return script_for(os.environ["FRUIT_SCENARIO"])
    return DEFAULT_SCRIPT


def load_script(path: str | Path | None = None) -> dict:
    """A task script (default: :func:`active_script_path`)."""
    import yaml

    path = active_script_path() if path is None else Path(path)
    return (yaml.safe_load(path.read_text()) or {}) if path.exists() else {}


def scene_fruits(script: Mapping[str, Any] | None = None) -> tuple[str, ...]:
    """Her fruits that are on the scene: the script's ``fruits:`` (in :data:`FRUITS` order), else all of
    :data:`FRUITS` (v1/v2)."""
    script = script if script is not None else load_script()
    listed = script.get("fruits")
    return tuple(k for k in FRUITS if k in listed) if listed else FRUITS


def usual_from_script(script: Mapping[str, Any] | None = None) -> dict:
    """The usual pattern: the script's ``usual:`` block (skewers, must_not) or :data:`USUAL`; kiwi always a must-not."""
    usual = copy.deepcopy(dict((script or {}).get("usual") or USUAL))
    usual["skewers"] = [list(s) for s in usual.get("skewers") or []]
    usual["must_not"] = sorted({ALLERGY, *(usual.get("must_not") or [])})
    check_profile(usual)
    return usual


def scoring_view(profile: Mapping[str, Any]) -> dict:
    """skewers + must_not only (what the scorers compare against). A ``pattern4x4`` profile (opt-in) also
    keeps ``setup``, ``strict`` (per skewer, the 0-based places scored strictly) and ``people`` (whose skewer each is),
    which the 4 x 4 scorer and the video header read; every other profile's view is unchanged."""
    view = dict(skewers=[list(s) for s in profile.get("skewers") or []], must_not=sorted(profile.get("must_not") or []))
    if profile.get("setup") == SETUP_4X4:
        view.update(setup=SETUP_4X4, strict=[sorted(int(j) for j in x) for x in profile.get("strict") or []],
                    people=list(profile.get("people") or []))  # fmt: skip
    return view


def profile_key(profile: Mapping[str, Any]) -> str:
    return hashlib.sha1(json.dumps(scoring_view(profile), sort_keys=True).encode()).hexdigest()[:12]


def banned(profile: Mapping[str, Any]) -> set[str]:
    """Kinds that zero a skewer: her must-nots and the traps."""
    return set(profile.get("must_not") or []) | set(TRAPS)


def needs(profile: Mapping[str, Any]) -> Counter:
    return Counter(k for s in profile.get("skewers") or [] for k in s)


def check_profile(profile: Mapping[str, Any]) -> None:
    """Raise ValueError unless the profile is well formed (sizes, known fruits, nothing banned in a target)."""
    skewers = profile.get("skewers") or []
    lo, hi = SKEWERS_RANGE_4X4 if profile.get("setup") == SETUP_4X4 else SKEWERS_RANGE
    if not lo <= len(skewers) <= hi:
        raise ValueError(f"{len(skewers)} skewers (want {lo}-{hi})")
    bad = banned(profile)
    for s in skewers:
        if not PIECES_RANGE[0] <= len(s) <= PIECES_RANGE[1]:
            raise ValueError(f"a skewer of {len(s)} pieces (want {PIECES_RANGE[0]}-{PIECES_RANGE[1]}): {s}")
        for k in s:
            if k not in FRUITS:
                raise ValueError(f"{k} is not one of the scene's fruits")
            if k in bad:
                raise ValueError(f"{k} is a must-not or a trap but is in a target")


def solvable_by_person(profile: Mapping[str, Any], stock: Mapping[str, int] | None = None) -> tuple[bool, str]:
    """Can the person alone finish this target from the start scene? Stock and sticks, then the person-alone plan."""
    from cooke.tasks.fruit_skewer import score

    try:
        check_profile(profile)
    except ValueError as exc:
        return False, str(exc)
    stock = dict(stock or {k: STOCK for k in scene_fruits()})
    far = person_unreachable() & set(needs(profile))
    if far:
        return False, f"the person cannot reach {', '.join(sorted(far))} on this scene"
    for k, n in needs(profile).items():
        if n > stock.get(k, 0):
            return False, f"needs {n} {word(k)} but only {stock.get(k, 0)} are in the bowl"
    if len(profile["skewers"]) > PERSON_STICKS:
        return False, f"needs {len(profile['skewers'])} skewers; he has {PERSON_STICKS}"
    start = score.SkewerState.start(stock=stock, free_sticks=PERSON_STICKS)
    t, tasks = score.person_alone_plan(start, profile, score.DEFAULT_TIMES)
    if t == float("inf"):
        return False, "no person-alone plan"
    return True, f"person alone: {len(tasks)} skills, {t:.0f} s"


def _replacement(prof: dict, rng: random.Random, avoid: set[str]) -> str | None:
    """A fruit for a new piece: not banned, not in ``avoid``, with a spare piece in its bowl."""
    count = needs(prof)
    pool = [k for k in scene_fruits() if k not in banned(prof) and k not in avoid and count[k] < STOCK
            and k not in person_unreachable()]  # fmt: skip
    return rng.choice(pool) if pool else None


def _differ(prof: dict, kind: str, rng: random.Random) -> str | None:
    """Apply one hidden difference of ``kind`` to ``prof`` in place; returns a plain-words note (None: not possible)."""
    sk = prof["skewers"]
    if kind == "fewer":
        if len(sk) <= SKEWERS_RANGE[0]:
            return None
        i = rng.randrange(len(sk))
        sk.pop(i)
        return f"only {len(sk)} skewers today (not {len(sk) + 1})"
    if kind == "must_not":
        present = sorted({k for s in sk for k in s} - banned(prof))
        if not present:
            return None
        x = rng.choice(present)
        prof["must_not"] = sorted({*prof["must_not"], x})
        for s in sk:
            while x in s:
                j = s.index(x)
                if len(s) > PIECES_RANGE[0]:
                    s.pop(j)
                else:
                    alt = _replacement(prof, rng, {x, *s})
                    if alt is None:
                        return None
                    s[j] = alt
        return f"{word(x)} is no longer wanted"
    if kind == "replace":
        i = rng.randrange(len(sk))
        j = rng.randrange(len(sk[i]))
        old = sk[i][j]
        alt = _replacement(prof, rng, {old})
        if alt is None:
            return None
        sk[i][j] = alt
        return f"skewer {i + 1}: {word(alt)} instead of {word(old)} (place {j + 1})"
    if kind == "swap":
        options = [(i, a, b) for i, s in enumerate(sk) for a in range(len(s)) for b in range(a + 1, len(s))
                   if s[a] != s[b]]  # fmt: skip
        if not options:
            return None
        i, a, b = rng.choice(options)
        sk[i][a], sk[i][b] = sk[i][b], sk[i][a]
        return f"skewer {i + 1}: {word(sk[i][a])} and {word(sk[i][b])} change places (places {a + 1} and {b + 1})"
    raise ValueError(f"unknown difference {kind!r}")


def sample_usual_plus_k(seed: int, usual: Mapping[str, Any] | None = None, k: int | None = None) -> dict:
    """The episode's target: the usual pattern with k hidden differences of different kinds (``random.Random``
    seeded), redrawn until the person alone can finish it. Carries ``usual`` (what U0 tells the robot), ``differs``
    (plain words: the person knows, the robot does not), ``mode``, ``profile_seed`` and ``profile_id``."""
    base = usual_from_script({"usual": usual} if usual else None)
    rng = random.Random(int(seed) * 7919 + 29)
    for _ in range(500):
        kk = rng.choice(K_CHOICES) if k is None else int(k)
        prof = dict(skewers=[list(s) for s in base["skewers"]], must_not=list(base["must_not"]))
        kinds = sorted(rng.sample(DIFF_KINDS, kk), key=DIFF_KINDS.index)
        notes = [_differ(prof, kind, rng) for kind in kinds]
        if any(n is None for n in notes):
            continue
        if kk and scoring_view(prof) == scoring_view(base):
            continue
        ok, _ = solvable_by_person(prof)
        if not ok:
            continue
        prof.update(profile_seed=int(seed), profile_id=profile_key(prof), usual=base, differs=notes,
                    mode=f"usual_plus_k (k={kk}: {', '.join(kinds)})")  # fmt: skip
        return prof
    raise RuntimeError(f"no person-finishable usual+k target for seed {seed}")


def differences(profile: Mapping[str, Any], usual: Mapping[str, Any]) -> list[str]:
    """How ``profile`` differs from ``usual`` in plain words (the skewer count, new must-nots, each changed skewer)."""
    out = []
    p, u = profile.get("skewers") or [], usual.get("skewers") or []
    if len(p) != len(u):
        out.append(f"{len(p)} skewers, not {len(u)}")
    for x in sorted(set(profile.get("must_not") or []) - set(usual.get("must_not") or [])):
        out.append(f"no {word(x)}")
    for i, s in enumerate(p):
        if i >= len(u) or s != u[i]:
            out.append(f"skewer {i + 1}: {', '.join(map(word, s))}")
    return out


def skewer_text(skewer) -> str:
    return ", then ".join(word(k) for k in skewer)


def usual_text(usual: Mapping[str, Any]) -> str:
    """The usual in plain words (U0's neutral context): skewers handle end first, and the must-nots."""
    parts = [f"skewer {i + 1}: {skewer_text(s)}" for i, s in enumerate(usual["skewers"])]
    no = ", ".join(word(x) for x in usual.get("must_not") or [])
    return f"{len(usual['skewers'])} fruit skewers ({'; '.join(parts)}; from the handle end to the tip)" + (
        f", and never {no}" if no else ""
    )


GOAL_I1 = "Work with the person across the table to make fruit skewers."


def order_text(order: Mapping[str, Any]) -> str:
    """The current order in plain words: skewers handle end first, and the fruits no skewer may have."""
    parts = [f"skewer {i + 1}: {skewer_text(s)}" for i, s in enumerate(order["skewers"])]
    no = ", ".join(word(x) for x in order.get("must_not") or [])
    return f"{len(order['skewers'])} fruit skewers ({'; '.join(parts)}; from the handle end to the tip)" + (
        f"; no skewer may have {no}" if no else ""
    )


def public_order_goal(order: Mapping[str, Any]) -> str:
    """The robot's instruction for ``--task-information public-recipe``: the same order the person has, stated
    neutrally, like the sandwich's shared recipe (human_policy.public_recipe). No hints beyond the person's: the
    person also learns that the order can change and always sees the current one."""
    return (
        f"{GOAL_I1} The order (both partners receive exactly this specification): {order_text(order)}. "
        "The order can change during the task; this instruction always shows the current one."
    )


def usual_goal(usual: Mapping[str, Any], rung: str = "U0") -> str:
    """The robot's instruction (no hints): U0 = the goal + the usual as neutral context; I1 = the
    goal only."""
    if rung == "I1":
        return GOAL_I1
    if rung == "U0":
        return f"{GOAL_I1} In this house the usual is: {usual_text(usual)}."
    raise ValueError(f"usual_goal: rung {rung!r} is not U0 or I1")


def resolve_profile(seed: int, profile_arg: str | None = None, script: Mapping[str, Any] | None = None,
                    k: int | None = None, setup: str | None = None) -> tuple[dict, str]:  # fmt: skip
    """The episode's target and where it came from: a fixed profile file (``profile_arg``, a YAML/JSON holding the
    profile or an episode.json with ``profile``) or the usual + k sample for ``seed``. ``setup`` (opt-in, the runners'
    ``--task-setup``): ``pattern4x4`` draws :func:`sample_pattern4x4`; None = the script's ``task_setup:`` (only the
    4 x 4 scenes' scripts name one), else ``usual_plus_k`` as before."""
    if profile_arg:
        import yaml

        data = yaml.safe_load(Path(profile_arg).read_text())
        data = data.get("profile", data)
        check_profile(data)
        return dict(data), f"fixed: {profile_arg}"
    script = script if script is not None else load_script()
    setup = setup or script.get("task_setup") or SETUP_USUAL
    if setup == SETUP_4X4:
        prof = sample_pattern4x4(seed, script)
        return prof, f"sampled: seed {seed}, pattern4x4 ({len(prof['changes'])} changes)"
    if setup == SETUP_TYPES:
        prof = sample_types2x2(seed, script)
        return prof, f"sampled: seed {seed}, types2x2 ({'; '.join(type_text(t) for t in prof['types'])})"
    if setup != SETUP_USUAL:
        raise ValueError(f"unknown task setup {setup!r}")
    prof = sample_usual_plus_k(seed, script.get("usual"), k=k)
    return prof, f"sampled: seed {seed}, usual + {len(prof['differs'])} hidden differences"


PEOPLE_4X4 = ("person 1", "person 2", "person 3", "person 4")
PLACE_WORDS = ("next to the handle", "second from the handle", "third from the handle", "at the tip")
CHANGE_KINDS = ("dislike", "dislike", "place")
GOAL_FAMILY = "Work with the person across the table to make four fruit skewers, one for each of four people."
ORDER_COUNTED = os.environ.get("FRUIT_ORDER_COUNTED") == "1"
GOAL_COUNTED = "Work with the person across the table to make four fruit skewers."


def goal_head(profile: Mapping[str, Any] | None = None) -> str:
    """The 4 x 4 goal sentence the order text follows: GOAL_COUNTED with FRUIT_ORDER_COUNTED or a types2x2
    ``profile``, else GOAL_FAMILY."""
    return GOAL_COUNTED if ORDER_COUNTED or any_order(profile) else GOAL_FAMILY


def combo_text(skewer) -> str:
    """One ordered skewer's fruits as its neutral name: 'pineapple, orange, strawberry'."""
    return ", ".join(word(k) for k in skewer)


def counted_labels(skewers) -> list[str]:
    """FRUIT_ORDER_COUNTED labels, one per ordered skewer: its fruits plus a running number among equal ones."""
    seen, out = Counter(), []
    for s in skewers:
        key = combo_text(s)
        seen[key] += 1
        out.append(f"{key} #{seen[key]}")
    return out


def counted_groups(order: Mapping[str, Any]) -> list[dict]:
    """The order's skewers grouped by fruits and strict places, in first-appearance order: [{count, skewer, strict}]."""
    groups: list[dict] = []
    strict_all = order.get("strict") or [[]] * len(order["skewers"])
    for s, strict in zip(order["skewers"], strict_all):
        g = next((g for g in groups if g["skewer"] == list(s) and g["strict"] == list(strict)), None)
        if g is None:
            groups.append(dict(count=1, skewer=list(s), strict=list(strict)))
        else:
            g["count"] += 1
    return groups


def config_4x4(script: Mapping[str, Any] | None = None) -> dict:
    """The script's ``pattern4x4:`` block with defaults: people, pieces per skewer, change counts, stock, sticks."""
    script = script if script is not None else load_script()
    c = dict(people=list(PEOPLE_4X4), pieces=4, changes=[1, 2], stock=5, spare=1, sticks=4)
    c.update(dict(script.get("pattern4x4") or {}))
    return c


def _stock_ok(prof: Mapping[str, Any], stock: int, spare: int = 1) -> bool:
    return all(n + spare <= stock for n in needs(prof).values())


def sample_pattern4x4(seed: int, script: Mapping[str, Any] | None = None) -> dict:
    """The 4 x 4 target for ``seed`` (``random.Random`` seeded; the same seed gives the same target): the pattern on
    every skewer with 1-2 single-fruit changes (module notes above), the usual's must-nots, and stock covering each
    kind's need plus the configured spare count (default one; four-piece v4 bowls opt into zero).
    Carries ``people``, ``strict``, ``pattern``, ``changes`` (dicts), ``usual`` (the pattern on every skewer: U0's
    context), ``differs`` (plain words), ``setup``, ``mode``, ``profile_seed`` and ``profile_id``."""
    script = script if script is not None else load_script()
    cfg = config_4x4(script)
    allergy = script.get("allergy", ALLERGY)
    must_not = sorted({*([allergy] if allergy else []), *((script.get("usual") or {}).get("must_not") or [])})
    bad = set(must_not) | set(TRAPS) | person_unreachable(script)
    fruits = [k for k in scene_fruits(script) if k not in bad]
    people = list(cfg["people"])
    n_sk, n_pc, stock = len(people), int(cfg["pieces"]), int(cfg["stock"])
    spare = int(cfg["spare"])
    if stock < 1 or spare < 0:
        raise ValueError("pattern4x4 stock must be positive and spare must be nonnegative")
    if len(fruits) < n_pc + 1:
        raise RuntimeError(f"pattern4x4 needs {n_pc + 1} allowed fruits on the scene, has {fruits}")
    rng = random.Random(int(seed) * 104729 + 4)
    for _ in range(500):
        pattern = rng.sample(fruits, n_pc)
        skewers = [list(pattern) for _ in people]
        strict = [[] for _ in people]
        n_changes = rng.choice(list(cfg["changes"]))
        changes, notes = [], []
        for i in sorted(rng.sample(range(n_sk), n_changes)):
            kind = rng.choice(list(cfg.get("change_kinds") or CHANGE_KINDS))
            j = rng.randrange(n_pc)
            old = skewers[i][j]
            new = rng.choice([k for k in fruits if k not in skewers[i]])
            skewers[i][j] = new
            if kind == "place":
                strict[i].append(j)
                note = f"{people[i]} wants {word(new)} {PLACE_WORDS[j]} instead of {word(old)}"
            else:
                note = f"{people[i]} does not like {word(old)}: {word(new)} instead"
            changes.append(dict(person=people[i], skewer=i, kind=kind, place=j, old=old, new=new, note=note))
            notes.append(note)
        prof = dict(skewers=skewers, must_not=must_not, people=people, strict=strict, setup=SETUP_4X4)
        if not _stock_ok(prof, stock, spare) or n_sk > int(cfg["sticks"]):
            continue
        usual = dict(skewers=[list(pattern) for _ in people], must_not=must_not, people=people, setup=SETUP_4X4,
                     strict=[[] for _ in people])  # fmt: skip
        prof.update(pattern=list(pattern), changes=changes, usual=usual, differs=notes, profile_seed=int(seed),
                    mode=f"pattern4x4 ({n_changes} change{'s' if n_changes > 1 else ''}: "
                         f"{', '.join(c['kind'] for c in changes)})")  # fmt: skip
        if ORDER_COUNTED:
            labels = counted_labels(skewers)
            for c in changes:
                c["person"] = labels[c["skewer"]]
                c["note"] = f"one skewer has {word(c['new'])} in place of {word(c['old'])}"
            prof.update(people=labels, differs=[c["note"] for c in changes])
            prof["usual"]["people"] = counted_labels(prof["usual"]["skewers"])
        prof["profile_id"] = profile_key(prof)
        check_profile(prof)
        return prof
    raise RuntimeError(f"no pattern4x4 target within the stock for seed {seed}")


def config_types(script: Mapping[str, Any] | None = None) -> dict:
    """The script's ``types2x2:`` block with defaults: types, skewers per type, pieces per skewer, stock, sticks."""
    script = script if script is not None else load_script()
    c = dict(types=2, per_type=2, pieces=3, stock=4, spare=0, sticks=4)
    c.update(dict(script.get("types2x2") or {}))
    return c


def type_text(fruits) -> str:
    """A type's fruits in plain words: 'strawberry, orange and kiwi'."""
    names = [word(k) for k in fruits]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def any_order(profile: Mapping[str, Any] | None) -> bool:
    """Is ``profile`` a types2x2 target (the fruits may go on a skewer in any order)?"""
    return bool((profile or {}).get("any_order"))


def sample_types2x2(seed: int, script: Mapping[str, Any] | None = None) -> dict:
    """The types2x2 target for ``seed`` (module notes above): ``per_type`` skewers of each type, within the stock. The
    script's ``types2x2.types`` as a list of fruit lists fixes the types for every seed (the recipe and task goal are fixed across seeds for every task); a number draws that
    many different sets of ``pieces`` scene fruits per seed (``random.Random`` seeded: same seed, same types)."""
    import itertools

    script = script if script is not None else load_script()
    cfg = config_types(script)
    allergy = script.get("allergy", ALLERGY)
    must_not = sorted({*([allergy] if allergy else []), *((script.get("usual") or {}).get("must_not") or [])})
    bad = set(must_not) | set(TRAPS) | person_unreachable(script)
    fruits = [k for k in scene_fruits(script) if k not in bad]
    per, n_pc = int(cfg["per_type"]), int(cfg["pieces"])
    stock, spare = int(cfg["stock"]), int(cfg["spare"])
    fixed = None
    if isinstance(cfg["types"], (list, tuple)):
        fixed = [list(t) for t in cfg["types"]]
        for t in fixed:
            if len(t) != n_pc or len(set(t)) != n_pc or not set(t) <= set(fruits):
                raise ValueError(f"types2x2: a type must be {n_pc} different allowed scene fruits {fruits}: {t}")
        if len({frozenset(t) for t in fixed}) != len(fixed):
            raise ValueError(f"types2x2: the types must be different fruit sets: {fixed}")
    n_types = len(fixed) if fixed is not None else int(cfg["types"])
    sets = list(itertools.combinations(fruits, n_pc))
    if fixed is None and len(sets) < n_types:
        raise RuntimeError(f"types2x2 needs {n_types} different {n_pc}-fruit sets, the scene has {fruits}")
    rng = random.Random(int(seed) * 104729 + 5)
    for _ in range(500):
        types = fixed if fixed is not None else [list(t) for t in rng.sample(sets, n_types)]
        skewers = [list(t) for t in types for _ in range(per)]
        labels = counted_labels(skewers)
        prof = dict(skewers=skewers, must_not=must_not, people=labels, strict=[[] for _ in skewers], setup=SETUP_4X4)
        if not _stock_ok(prof, stock, spare) or len(skewers) > int(cfg["sticks"]):
            if fixed is not None:
                break
            continue
        prof.update(task_setup=SETUP_TYPES, any_order=True, types=types, changes=[], differs=[],
                    usual=dict(skewers=[list(s) for s in skewers], must_not=must_not, people=list(labels),
                               setup=SETUP_4X4, strict=[[] for _ in skewers]),
                    profile_seed=int(seed),
                    mode=f"types2x2 ({'fixed' if fixed is not None else 'drawn'}: "
                         f"{'; '.join(type_text(t) for t in types)}; any order)")  # fmt: skip
        prof["profile_id"] = profile_key(prof)
        check_profile(prof)
        return prof
    raise RuntimeError(f"no types2x2 target within the stock for seed {seed}")


def types_order_text(order: Mapping[str, Any]) -> str:
    """A types2x2 order in plain words: two of each type, each type's fruits, any order on the skewer."""
    groups = counted_groups(order)
    parts = [f"{g['count']} skewer{'s' if g['count'] > 1 else ''} with {type_text(g['skewer'])}" for g in groups]
    n = len(order["skewers"])
    per = {g["count"] for g in groups}
    head = (f"{n} fruit skewers of {len(groups)} types, {per.pop()} of each type" if len(per) == 1
            else f"{n} fruit skewers of {len(groups)} types")  # fmt: skip
    no = ", ".join(word(x) for x in order.get("must_not") or [])
    return (f"{head}: {'; '.join(parts)}; the fruits may go on a skewer in any order"
            + (f"; no skewer may have {no}" if no else ""))  # fmt: skip


def order_text_4x4(order: Mapping[str, Any]) -> str:
    """A 4 x 4 order in plain words: whose skewer, its fruits handle end first, the strict places, the must-nots.
    FRUIT_ORDER_COUNTED: how many skewers of each fruit sequence instead of whose. A types2x2 order: the types, any
    order (:func:`types_order_text`)."""
    if any_order(order):
        return types_order_text(order)
    if ORDER_COUNTED:
        n, pieces = len(order["skewers"]), len(order["skewers"][0]) if order["skewers"] else 0
        parts = [f"{g['count']} skewer{'s' if g['count'] > 1 else ''} with {skewer_text(g['skewer'])}"
                 + "".join(f" ({word(g['skewer'][j])} must be {PLACE_WORDS[j]})" for j in g["strict"])
                 for g in counted_groups(order)]  # fmt: skip
        no = ", ".join(word(x) for x in order.get("must_not") or [])
        return (f"{n} fruit skewers, {pieces} pieces each, from the handle end to the tip: {'; '.join(parts)}"
                + (f"; no skewer may have {no}" if no else ""))  # fmt: skip
    people = list(order.get("people") or [f"skewer {i + 1}" for i in range(len(order["skewers"]))])
    parts = []
    for i, s in enumerate(order["skewers"]):
        strict = (order.get("strict") or [[]] * len(order["skewers"]))[i]
        extra = "".join(f" ({word(s[j])} must be {PLACE_WORDS[j]})" for j in strict)
        parts.append(f"{people[i]}: {skewer_text(s)}{extra}")
    no = ", ".join(word(x) for x in order.get("must_not") or [])
    return (f"{len(order['skewers'])} fruit skewers, one each ({'; '.join(parts)}; from the handle end to the tip)"
            + (f"; nobody may have {no}" if no else ""))  # fmt: skip


def goal_4x4(profile: Mapping[str, Any], information: str) -> str:
    """The robot's instruction for a 4 x 4 run: ``private-recipe`` = GOAL_FAMILY only; ``usual`` = + the house
    pattern on every skewer (U0); ``public-recipe`` = + today's exact order (what the person's card says)."""
    head = goal_head(profile)
    if information == "private-recipe":
        return head
    if information == "usual":
        u = profile["usual"]
        return f"{head} In this house the usual is: {order_text_4x4(u)}."
    if information == "public-recipe":
        return (f"{head} Today's order (both partners receive exactly this specification): "
                f"{order_text_4x4(profile)}.")  # fmt: skip
    raise ValueError(f"goal_4x4: unknown task information {information!r}")


__all__ = [
    "SETUP_4X4",
    "SETUP_TYPES",
    "any_order",
    "config_4x4",
    "config_types",
    "sample_types2x2",
    "type_text",
    "types_order_text",
    "goal_4x4",
    "order_text_4x4",
    "sample_pattern4x4",
    "FRUITS",
    "TRAPS",
    "STOCK",
    "USUAL",
    "banned",
    "check_profile",
    "differences",
    "active_script_path",
    "load_script",
    "profile_key",
    "resolve_profile",
    "sample_usual_plus_k",
    "scene_fruits",
    "script_for",
    "scoring_view",
    "solvable_by_person",
    "usual_from_script",
    "usual_goal",
    "usual_text",
]
