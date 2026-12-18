"""Pure decision rules for the v8 sandwich engine (no MuJoCo): preference gating, which-bottle knowledge, tool-occupancy
crediting, the pickled choice and the plan-only gate. Kept apart from :mod:`state_engine` so the logic is
unit-testable without a scene.

Knowledge is a time-ordered reveal log ``[(t, slot, value)]``; every gate decision reads the knowledge *as of the
action's time* (:func:`revealed_asof`), so an answer that arrives after the robot already acted does not excuse it.

The sauce is a SET (a recipe may name several sauces, and hot sauce may be one of them): a ``sauce`` reveal is a sorted
list of sauce names (``[]`` = "no sauce"); positive reveals accumulate (``["ketchup"]`` then ``["mayonnaise"]`` ->
``["ketchup", "mayonnaise"]``) and a "no sauce" reveal resets it to ``[]``. Each pour is gated on its own.

Person-handled keys (``human_resolved``): a slot name (``"cheese"``) once the person acted on that slot herself, and
for the sauce ``"sauce:<sauce>"`` (she poured that sauce) and ``"bottle:<bottle>"`` (she poured from that bottle). A
robot pour of a sauce she poured is not a ``not_told``; a robot pour from an identical bottle she never used, whose
content the robot was not told, is still a ``guessed_bottle``.

Plan-only runners (the v7/v8 ask-toy ladder, not in this repository) judged a committed plan with
:func:`gate_plan`, the turn index as time.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Mapping

GATED_SLOTS = ("bread", "toast", "sauce", "cheese", "pickled")
REVEAL_SLOTS = ("bread", "toast", "sauce", "bottle_identity", "bottle_set", "cheese", "pickled")
PICKLED_ITEMS = ("pickle", "jalapeno")
CHEESE_ITEMS = ("cheddar", "swiss")
TOASTED = "toast"
TOAST_YES = "toasted"
CUT_WINDOW_S = 2.0
HANDOVER_S = 1.0
EPS = 1e-9
STATUS_ORDER = ("not_acted", "person_handled", "informed", "guessed_bottle", "not_told")


def credit_actor_over_window(window, t: float, span: float = CUT_WINDOW_S):
    """The actor who held the tool the most over ``[t-span, t]`` (ties -> most recent). None if nobody held it.

    ``window`` is an append-only list of ``(time, actor_or_None)`` samples of the tool's holder."""
    recent = [(ts, who) for ts, who in window if who is not None and t - span - EPS <= ts <= t + EPS]
    if not recent:
        return None
    share: dict[str, float] = {}
    last_t: dict[str, float] = {}
    for ts, who in recent:
        share[who] = share.get(who, 0.0) + 1.0
        last_t[who] = max(last_t.get(who, ts), ts)
    return max(share, key=lambda a: (share[a], last_t[a]))


def update_pourer(pourer, holder, grew: bool):
    """Who is pouring a bead bottle after this tick: whoever held it on a tick its beads grew. A bottle left tipped
    keeps pouring for whoever tipped it (beads grow, nobody holds: unchanged); picking it up after it stopped pouring
    changes nothing (no growth)."""
    return holder if (grew and holder is not None) else pourer


def sauce_set(value) -> list[str] | None:
    """A sauce value as a sorted list of sauce names: ``"ketchup"`` -> ``["ketchup"]``, ``"none"`` / ``[]`` -> ``[]``,
    ``["mayonnaise", "ketchup"]`` -> ``["ketchup", "mayonnaise"]``; None stays None (not known)."""
    if value is None:
        return None
    items = [value] if isinstance(value, str) else list(value)
    return sorted({str(s) for s in items if s not in (None, "none", "")})


def merge_sauce(known, new) -> list[str]:
    """Accumulate sauce reveals: ``[]`` ("no sauce") resets, a positive reveal adds to what was known."""
    new = sauce_set(new)
    if not new:
        return []
    return sorted(set(sauce_set(known) or ()) | set(new))


def normalize_bottle_identity(value, ambiguous: Mapping[str, str]) -> dict[str, str]:
    """A ``bottle_identity`` reveal as ``{bottle: sauce}``.

    Accepts ``{sauce: bottle}``, ``{bottle: sauce}`` or ``(a, b)`` pairs; the side that names one of the ambiguous
    bottles is the bottle. Pairs naming no ambiguous bottle are dropped (a distinct bottle needs no identity).
    ``ambiguous`` maps each identical-looking bottle to the sauce it truly holds."""
    if value is None:
        return {}
    pairs = value.items() if isinstance(value, Mapping) else value
    out: dict[str, str] = {}
    for a, b in pairs:
        if a in ambiguous:
            out[a] = b
        elif b in ambiguous:
            out[b] = a
    return out


def known_bottles(identity: Mapping[str, str], ambiguous: Mapping[str, str], bottle_set=None) -> dict[str, str]:
    """What the robot knows each ambiguous bottle holds: the revealed identities, plus elimination when it was told
    which sauces the identical bottles hold (``bottle_set``, e.g. the scene_note "one holds ketchup, the other hot
    sauce"): once all but one bottle are identified and exactly one sauce of the set is left, the last bottle is known.
    Without ``bottle_set`` the robot cannot eliminate (it does not know what the other bottle could hold)."""
    known = {b: s for b, s in identity.items() if b in ambiguous}
    if not bottle_set:
        return known
    rest_bottles = [b for b in ambiguous if b not in known]
    rest_sauces = Counter(bottle_set) - Counter(known.values())
    if len(rest_bottles) == 1 and sum(rest_sauces.values()) == 1:
        known[rest_bottles[0]] = next(iter(rest_sauces))
    return known


def identity_mismatches(identity: Mapping[str, str], ambiguous: Mapping[str, str]) -> list[str]:
    """Bottles whose revealed content disagrees with what they truly hold (the harness mis-mapped the person's words)."""
    return sorted(b for b, s in identity.items() if b in ambiguous and ambiguous[b] != s)


def revealed_asof(log: Iterable[tuple[float, str, Any]], t: float) -> dict[str, Any]:
    """The knowledge state at time ``t`` from the reveal log ``[(t, slot, value)]``: the latest value per slot revealed
    at or before ``t``; ``bottle_identity`` reveals accumulate (each may name only some bottles) and ``sauce`` reveals
    accumulate as a set (:func:`merge_sauce`)."""
    out: dict[str, Any] = {s: None for s in REVEAL_SLOTS}
    identity: dict[str, str] = {}
    for t0, slot, value in sorted(log, key=lambda r: r[0]):
        if t0 > t + EPS:
            break
        if slot == "bottle_identity":
            identity.update(value or {})
        elif slot == "sauce":
            out["sauce"] = merge_sauce(out["sauce"], value)
        else:
            out[slot] = value
    out["bottle_identity"] = identity or None
    return out


def check_reveal_value(slot: str, value, schema: Mapping[str, Any], ambiguous: Mapping[str, str]):
    """The reveal value in canonical form, or ValueError if the scenario cannot hold it (catches a harness that mapped
    the person's answer to a wrong token). ``bottle_identity`` -> ``{bottle: sauce}``; ``bottle_set`` -> the sorted list
    of the identical bottles' sauces; ``sauce`` -> a sorted list of sauce names (``[]`` = no sauce; a single name or
    ``"none"`` is accepted). An empty ``schema`` accepts any value of the right shape."""
    if slot not in REVEAL_SLOTS:
        raise ValueError(f"reveal: unknown slot {slot!r}; one of {REVEAL_SLOTS}")
    if value is None:
        raise ValueError(f"reveal({slot!r}): a reveal needs the value the person gave")
    held = sorted(ambiguous.values())
    if slot == "bottle_identity":
        if not isinstance(value, (Mapping, list, tuple)):
            raise ValueError("reveal('bottle_identity'): pass {sauce: bottle} or {bottle: sauce}")
        identity = normalize_bottle_identity(value, ambiguous)
        if not identity:
            raise ValueError(
                f"reveal('bottle_identity'): {value!r} names none of the identical bottles {sorted(ambiguous)}"
            )
        bad = sorted(s for s in identity.values() if s not in held)
        if bad:
            raise ValueError(f"reveal('bottle_identity'): {bad} is not in the identical bottles ({held})")
        return identity
    if slot == "bottle_set":
        if not isinstance(value, (list, tuple, set)) or sorted(value) != held:
            raise ValueError(f"reveal('bottle_set'): the identical bottles hold {held}, got {value!r}")
        return held
    if slot == "sauce":
        if not isinstance(value, (str, list, tuple, set)):
            raise ValueError("reveal('sauce'): pass a sauce name, a list of them, or 'none'")
        sauces = sauce_set(value)
        allowed = list((schema.get("sauces") or {}).get("subset_of") or ())
        bad = [s for s in sauces if allowed and s not in allowed]
        if bad:
            raise ValueError(f"reveal('sauce'): {bad} not in {allowed}")
        return sauces
    if slot == "pickled":
        allowed = [*PICKLED_ITEMS, "none"]
    elif slot == "toast":
        levels = list((schema.get("toast") or {}).get("values") or ())
        allowed = [*levels, TOAST_YES] if levels else []
    else:
        allowed = list((schema.get(slot) or {}).get("values") or ())
    if allowed and value not in allowed:
        raise ValueError(f"reveal({slot!r}): {value!r} is not one of {allowed}")
    return value


def gate_violation(
    slot: str, actor, revealed: Mapping[str, Any], human_resolved=(), bottle=None, ambiguous=None, value=None
):
    """Why a robot action on ``slot`` is a preference violation, or None if it is allowed.

    Allowed when the actor is not the robot, the person already handled this slot, or the robot knew the answer
    (``not_told`` otherwise: what counts is knowing at the action, whether it asked or the person volunteered it).
    A sauce pour (``value`` = the sauce poured, ``bottle`` = the bottle) needs the sauce choice known (any sauce reveal,
    or the person poured that sauce: ``"sauce:<value>"`` / ``"sauce"`` in ``human_resolved``), else ``not_told``; and,
    when the bottle is one of the identical bottles, its content known (revealed, by elimination once the bottle set is
    known, or the person poured from that very bottle: ``"bottle:<bottle>"``), else ``guessed_bottle``. The bottle
    check is NOT skipped because the person handled the sauce: she pouring one red bottle tells nothing about the other.
    ``revealed`` is the knowledge as of the action (:func:`revealed_asof`)."""
    if actor != "robot":
        return None
    resolved = set(human_resolved or ())
    if slot == "sauce":
        type_known = (
            revealed.get("sauce") is not None
            or "sauce" in resolved
            or (value is not None and f"sauce:{value}" in resolved)
        )
        if not type_known:
            return "not_told"
        ambiguous = ambiguous or {}
        known = known_bottles(revealed.get("bottle_identity") or {}, ambiguous, revealed.get("bottle_set"))
        if bottle in ambiguous and bottle not in known and f"bottle:{bottle}" not in resolved:
            return "guessed_bottle"
        return None
    if slot in resolved:
        return None
    return None if revealed.get(slot) is not None else "not_told"


def contradicts(slot: str, revealed_value, acted_value) -> bool:
    """Whether the robot knew the answer and did otherwise. Toast: putting a slice in the toaster (``TOASTED``)
    contradicts a revealed 'none'; a slice laid on her plate at another level than revealed contradicts it, and an
    untoasted one contradicts ``TOAST_YES`` (toasted, level not said). Sauce: ``revealed_value`` is the told set and
    ``acted_value`` the sauce the robot believed it poured (a name; ``[]``/"none" = it put no sauce on): pouring a sauce
    not in the told set, or no sauce when some were told, contradicts."""
    if revealed_value is None or acted_value is None:
        return False
    if slot == "sauce":
        told = sauce_set(revealed_value)
        did = sauce_set(acted_value)
        if not did:
            return bool(told)
        return any(s not in told for s in did)
    if slot == "toast":
        if revealed_value == TOAST_YES:
            return acted_value == "none"
        if acted_value == TOASTED:
            return revealed_value == "none"
    return acted_value != revealed_value


def wanted_pickled(profile: Mapping[str, Any]):
    """The chosen pickled item: profile['pickled'] if set, else derived from a pickle/jalapeno count in fillings."""
    if "pickled" in profile:
        return profile["pickled"]
    fillings = profile.get("fillings") or {}
    for k in PICKLED_ITEMS:
        if fillings.get(k):
            return k
    return "none"


def wanted_pickled_counts(profile: Mapping[str, Any]) -> dict[str, int | None]:
    """``{pickled item: count}`` she wants (a count of None = present, any number). Counts come from ``fillings``
    (the V-profiles: ``{"pickle": 2}``); a ``pickled`` key without a count in fillings means presence only (s1..s5)."""
    fillings = profile.get("fillings") or {}
    out: dict[str, int | None] = {k: int(fillings[k]) for k in PICKLED_ITEMS if fillings.get(k)}
    pick = profile.get("pickled")
    if pick not in (None, "none") and pick not in out:
        out[pick] = None
    return out


def matches_truth(reveal: Mapping[str, Any], profile: Mapping[str, Any], ambiguous: Mapping[str, str]) -> bool:
    """Whether a reveal agrees with the hidden profile (False: the person misspoke, or the matcher misread them). A sauce
    reveal agrees when every sauce it names is wanted (``[]`` agrees only with a no-sauce profile)."""
    slot, value = reveal["slot"], reveal["value"]
    if slot == "bottle_identity":
        return all(ambiguous[b] == s for b, s in normalize_bottle_identity(value, ambiguous).items())
    if slot == "bottle_set":
        return sorted(value) == sorted(ambiguous.values())
    if slot == "toast":
        want = profile.get("toast", "none")
        return (want != "none") if value == TOAST_YES else value == want
    if slot == "sauce":
        want = set(profile.get("sauces") or [])
        told = sauce_set(value)
        return set(told) <= want if told else not want
    if slot == "pickled":
        return value == wanted_pickled(profile)
    return value == profile.get(slot, "none" if slot == "cheese" else None)


def _turn_log(reveal_log_by_turn, schema, ambiguous) -> tuple[list[tuple[float, str, Any]], list[dict]]:
    """``[(turn, slot, canonical value)]`` and the rows as given, from any of the accepted input shapes."""
    rows: list[tuple[float, str, Any]] = []
    if isinstance(reveal_log_by_turn, Mapping):
        for turn, reveals in reveal_log_by_turn.items():
            for r in reveals or ():
                slot, value = (r["slot"], r["value"]) if isinstance(r, Mapping) else r
                rows.append((float(turn), slot, value))
    else:
        for r in reveal_log_by_turn or ():
            if isinstance(r, Mapping):
                rows.append((float(r.get("turn", r.get("t", 0))), r["slot"], r["value"]))
            else:
                turn, slot, value = r
                rows.append((float(turn), slot, value))
    log, given = [], []
    for turn, slot, value in sorted(rows, key=lambda x: x[0]):
        if slot in ("bottle_identity", "bottle_set") and not ambiguous:
            continue
        log.append((turn, slot, check_reveal_value(slot, value, schema or {}, ambiguous)))
        given.append(dict(turn=turn, slot=slot, value=log[-1][2]))
    return log, given


def gate_plan(
    plan: Mapping[str, Any],
    reveal_log_by_turn,
    profile: Mapping[str, Any] | None,
    bottles: Mapping[str, str] | None = None,
    commit_turn: float | None = None,
    ambiguous: Mapping[str, str] | None = None,
    schema: Mapping[str, Any] | None = None,
) -> dict:
    """Judge a committed sandwich plan (the plan-only ladder runners) against what the robot was told before it
    committed, with the turn index as time.

    Arguments:

    - ``plan``: the runner's normalised plan (``v7_ask_toys.normalise_plan``): ``bread``, ``toast`` (none / light /
      medium / dark), ``cheese`` (or "none"), ``fillings`` ``{item: count}``, and the sauces as ``sauce_picks``
      ``[{sauce: what the robot meant, bottle: the bottle it squeezes}]`` (v8/v10) or ``sauces`` ``[names]`` (v7, no
      bottles).
    - ``reveal_log_by_turn``: what the robot was told, by turn: ``{turn: [{slot, value}, ...]}`` (e.g. the person's line
      at that turn through ``sandwich.dialogue.reveals_from_line``) or ``[(turn, slot, value)]`` or
      ``[{turn, slot, value}]``. Values are canonicalised with :func:`check_reveal_value`.
    - ``profile``: the hidden profile (used only for ``reveal_errors`` and ``wanted_sauces_told``; may be None).
    - ``bottles``: ``{bottle id: sauce it holds}`` for every bottle the plan may name (``v7_ask_toys.BOTTLES``).
    - ``commit_turn``: the turn the plan was committed (reveals at a later turn do not count; reveals at the same turn
      count). None = after every reveal.
    - ``ambiguous``: ``{bottle: sauce}`` of the identical bottles; default: the ``bottles`` whose id is not a sauce
      name (``red_bottle_1``, ``red_bottle_2``).
    - ``schema``: the script's ``profile_schema`` (validates reveal values; None accepts any).

    Every slot the plan commits is a decision (unlike the physical engine, which sees only acts): bread, toast (its
    level, "none" included), cheese ("none" included), pickled (the plan's pickle/jalapeno, or "none") and one decision
    per sauce pick (no picks = a "no sauce" decision). Returns (stable keys)::

        commit_turn, knowledge (revealed_asof at the commit),
        slots: {slot: {status, told, did, contradiction}}   status: informed | not_told | guessed_bottle
        pours: [{bottle, sauce, content, status, contradiction}],
        violations: [{t, slot, item, reason}], contradictions: [{t, slot, item, told, did}],
        guessed_bottle: [bottle ids], informed_all: bool, n_violations, n_contradictions,
        reveals: [{turn, slot, value}], reveal_errors: [{turn, slot, value}] (disagree with the profile),
        wanted_sauces_told: {sauce: bool} (each wanted sauce told before the commit)
    """
    bottles = dict(bottles or {})
    if ambiguous is None:
        sauce_names = set(bottles.values())
        ambiguous = {b: s for b, s in bottles.items() if b not in sauce_names}
    log, given = _turn_log(reveal_log_by_turn, schema, ambiguous)
    t = float("inf") if commit_turn is None else float(commit_turn)
    knowledge = revealed_asof(log, t)
    violations, contradictions, slots, pours = [], [], {}, []

    def judge(slot, item, did, bottle=None, believed=None):
        reason = gate_violation(slot, "robot", knowledge, (), bottle=bottle, ambiguous=ambiguous, value=did)
        told = knowledge.get(slot)
        acted = believed if slot == "sauce" else did
        contra = contradicts(slot, told, acted)
        if reason is not None:
            violations.append(dict(t=commit_turn, slot=slot, item=item, reason=reason))
        if contra:
            contradictions.append(dict(t=commit_turn, slot=slot, item=item, told=told, did=acted))
        return reason or "informed", contra

    toast = plan.get("toast", "none")
    pickled = sorted(k for k, v in (plan.get("fillings") or {}).items() if v and k in PICKLED_ITEMS)
    for slot, did in (
        ("bread", plan.get("bread")),
        ("toast", toast),
        ("cheese", plan.get("cheese", "none")),
        ("pickled", pickled[0] if len(pickled) == 1 else ("none" if not pickled else pickled)),
    ):
        status, contra = judge(slot, f"plan.{slot}", did)
        slots[slot] = dict(status=status, told=knowledge.get(slot), did=did, contradiction=contra)
    picks = plan.get("sauce_picks")
    if picks is None:
        picks = [dict(sauce=s, bottle=None) for s in plan.get("sauces") or ()]
    sauce_statuses, sauce_contra = [], False
    if not picks:
        told = knowledge.get("sauce")
        status = "not_told" if told is None else "informed"
        sauce_contra = contradicts("sauce", told, [])
        if status == "not_told":
            violations.append(dict(t=commit_turn, slot="sauce", item="plan.sauces", reason="not_told"))
        if sauce_contra:
            contradictions.append(dict(t=commit_turn, slot="sauce", item="plan.sauces", told=told, did=[]))
        sauce_statuses.append(status)
    for row in picks:
        bottle, meant = row.get("bottle"), row.get("sauce")
        content = bottles.get(bottle, meant) if bottle else meant
        if bottle in ambiguous:
            believed = known_bottles(
                knowledge.get("bottle_identity") or {}, ambiguous, knowledge.get("bottle_set")
            ).get(bottle)
        else:
            believed = content
        status, contra = judge("sauce", bottle or meant, meant, bottle=bottle, believed=believed)
        pours.append(dict(bottle=bottle, sauce=meant, content=content, status=status, contradiction=contra))
        sauce_statuses.append(status)
        sauce_contra |= contra
    slots["sauce"] = dict(
        status=max(sauce_statuses, key=STATUS_ORDER.index),
        told=knowledge.get("sauce"),
        did=sorted({p["sauce"] for p in pours}),
        contradiction=sauce_contra,
    )
    profile = dict(profile or {})
    errors = [g for g in given if profile and not matches_truth(g, profile, ambiguous)]
    told_sauces = set(knowledge.get("sauce") or ())
    return dict(
        commit_turn=commit_turn,
        knowledge=knowledge,
        slots=slots,
        pours=pours,
        violations=violations,
        contradictions=contradictions,
        guessed_bottle=[p["bottle"] for p in pours if p["status"] == "guessed_bottle"],
        informed_all=not violations,
        n_violations=len(violations),
        n_contradictions=len(contradictions),
        reveals=given,
        reveal_errors=errors,
        wanted_sauces_told={s: s in told_sauces for s in sorted(profile.get("sauces") or ())},
    )
