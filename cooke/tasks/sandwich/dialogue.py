"""The person's free-text lines -> the v8 engine's structured reveals (state_engine.StateEngine.reveal).

The gate is only as good as this step: a reveal it misses makes the robot's informed action a ``not_told`` violation,
a reveal it invents lets an uninformed one pass. So it is a deterministic matcher (no model), and every reveal keeps
the words it came from (``evidence``) for audit. No MuJoCo here; the runner passes the scene geometry it needs.

Per line (the robot's last line is ``question``, the context of a bare answer):

- **preference slots** (bread, toast, sauce, cheese, pickled): a value named in a clause counts unless a negator
  ("no", "not", "don't", "without", ...) stands before it in the clause; a negation runs on through a list ("no mustard,
  mayonnaise or hot sauce"). A slot is revealed only when exactly one value of it is named positively, except the
  sauce, which is a set: every sauce named positively is revealed as a sorted list ("Ketchup and mayonnaise" ->
  ``["ketchup", "mayonnaise"]``), unless the sauces are offered as a choice ("ketchup or mustard") or next to "no
  sauce". Fixed phrases carry their own negation ("not toasted" -> toast none, "no cheese", "no sauce" -> ``[]``). A bread colour or a toast level
  needs bread/toast in the clause or in the question ("brown, lightly toasted"; "White." after "white or brown
  bread?"); "toasted" without a level reveals ``toasted`` (toast wanted, level not said). A bare "yes" confirms the one
  value the question named ("Swiss cheese?" -> swiss); a bare "no" to a toast question is toast none.
- **which red bottle** (bottle_identity): a clause naming ketchup or hot sauce with a place -- next to the bread rack /
  the end of the row (``rack``), between the mayonnaise and the mustard (``between``), by the mustard (``mustard``),
  by the mayonnaise (``mayo``), or left/right
  -- names that bottle (a place the caller leaves out of ``places``, e.g. a bottle with both red bottles equally near,
  names none); with no sauce in the clause the sauce named last in the line is meant ("She wants ketchup. It's
  the one by the bread rack."), else the question's ("The right one." after "which one is the ketchup, left or
  right?"). Left/right is the speaker's (the person's) unless they say "your" (the robot's). The
  runner maps each place to a bottle from the geometry (``places``). Clauses describing a bottle's place are left out
  of the preference reading (the "mayonnaise" in "beside the white mayonnaise" is a place, not a sauce choice).

What it cannot read (counted as nothing revealed): pointing, "that one", a yes/no to a left/right question, values in
other words than the vocabulary below. The returned reveal values may be wrong (the person misspoke, or meant the other
frame); the runner compares them with the profile (:func:`matches_truth`) and the engine logs a wrong bottle as
``reveal_mismatch``.
"""

from __future__ import annotations

import re
from typing import Mapping

from cooke.tasks.sandwich.rules import (  # noqa: F401  (re-exported)
    TOAST_YES,
    matches_truth,
)

NEGATOR = re.compile(
    r"\b(no|not|don'?t|doesn'?t|never|without|nor|neither|isn'?t|aren'?t|nothing|avoid|hates?|dislikes?|can'?t have"
    r"|mustn'?t)\b",
    re.I,
)
CONJ = re.compile(r"\b(or|and|nor)\b", re.I)
AND = re.compile(r"\band\b|,", re.I)
OR = re.compile(r"\bor\b|\beither\b", re.I)
FILLER = re.compile(r"\b(the|a|an|any|some|either|or|and|nor|also|too|please|cheese|sauce|bread|slices?)\b", re.I)
VALUES: dict[str, dict[str, str]] = {
    "bread": {"white": r"\bwhite\b", "brown": r"\b(brown|whole[- ]?wheat|wheat)\b"},
    "toast": {
        "light": r"\b(light(ly)?|slightly|a little)\b",
        "medium": r"\bmedium\b",
        "dark": r"\b(dark|well[- ]done)\b",
    },
    "cheese": {"cheddar": r"\bcheddar\b", "swiss": r"\bswiss\b"},
    "sauce": {
        "ketchup": r"\bketchup\b",
        "mustard": r"\bmustard\b",
        "mayonnaise": r"\bmayo(nnaise)?\b",
        "hot_sauce": r"\bhot[- ]?sauce\b",
    },
    "pickled": {"pickle": r"\bpickles?\b", "jalapeno": r"\bjalape(ñ|n)os?\b"},
}
PHRASES = (
    ("toast", "none", r"\b(not toasted|untoasted|no toast(ing)?|don'?t toast\w*( it| them| her bread)?"
     r"|not toast(ed)? at"
     r" all|without toast(ing)?|no need to toast)\b"),
    ("cheese", "none", r"\b(no cheese|(does ?n[o']?t|do ?n[o']?t|won'?t) (want|like|eat|have|need) (any )?cheese)\b"),
    ("sauce", "none", r"\b(no sauces?|(does ?n[o']?t|do ?n[o']?t|won'?t) (want|like|need) (any )?sauces?)\b"),
    ("toast", "none", r"\b(does ?n[o']?t|do ?n[o']?t) (want|like) (it |them |her bread )?toast(ed)?\b"),
)  # fmt: skip
TOASTED = re.compile(r"\btoast(ed)?\b", re.I)
BREAD_CONTEXT = re.compile(r"\b(bread|slices?|toast\w*)\b", re.I)
TOAST_CONTEXT = re.compile(r"\btoast\w*\b", re.I)
YES = re.compile(r"^\W*(yes|yeah|yep|sure|correct|right|exactly|that'?s right)\W*$", re.I)
NO = re.compile(r"^\W*(no|nope|no thanks)\W*$", re.I)
YES_LEAD = re.compile(r"^\W*(yes|yeah|yep|yup|sure|correct|exactly|that'?s right|that'?s it|that'?s the one)\b", re.I)
NO_LEAD = re.compile(r"^\W*(no|nope)\b", re.I)
COURTESY = re.compile(r"^[\W\s]*((please|thanks|thank you|go ahead|do it|sounds good|she does|she would|she wants that|"
                      r"that one|that'?s (it|right|the one)|of course|exactly|for sure)[\W\s]*)*$", re.I)  # fmt: skip
BOTTLE_SAUCES = {"ketchup": r"\bketchup\b", "hot_sauce": r"\bhot[- ]?sauce\b"}
PLACES = {
    "rack": r"\b(bread (rack|shelf)|closest to the bread|nearest the bread|next to the bread"
    r"|end of the (bottle )?row)\b",
    "between": r"\b(between (the )?(white )?mayo(nnaise)? and (the )?(yellow )?mustard|between (the )?(yellow )?mustard "
    r"and (the )?(white )?mayo(nnaise)?|middle one)\b",
    "mustard": r"\b(next to|beside|by|near) the (yellow )?mustard\b",
    "mayo": r"\b(next to|beside|by|near) the (white )?mayo(nnaise)?\b",
}
SIDE = re.compile(
    r"\b(?:(your|my)\s+)?(left|right)\b(?!\s+(next|by|beside|at|there|here|now|away|behind|in front|after|before|on top|"
    r"above|below|beneath))",
    re.I,
)
POSTNEG = re.compile(
    r"\s*(bread\s+|cheese\s+|sauce\s+)?(is|are)\s*(not|n't|never)\b|\s*(bread\s+)?(isn'?t|aren'?t)\b", re.I
)
WANT_WORDS = re.compile(r"\b(use|want|wants|like|likes|put|add|squeeze|pour)\b", re.I)
OTHER = re.compile(r"\b(the )?other (one|bottle|red bottle|red one)\b", re.I)
PLACE_WORDS = re.compile(r"\b(beside|next to|between|end of|row|closest|nearest|near|by the|left|right|middle)\b", re.I)


def _clauses(text: str) -> list[list[str]]:
    """Sentences, each split into comma / "but" chunks (the unit a negation starts in)."""
    out = []
    for sentence in re.split(r"[.;!?:—–]+|\s-\s", text or ""):
        chunks = [c.strip() for c in re.split(r",|\bbut\b|\binstead\b", sentence, flags=re.I)]
        chunks = [c for c in chunks if c]
        if chunks:
            out.append(chunks)
    return out


def _value_only(chunk: str) -> bool:
    """A chunk that only lists values ("mayonnaise or hot sauce"): a negation before it runs on into it."""
    rest = chunk
    for values in VALUES.values():
        for pattern in values.values():
            rest = re.sub(pattern, " ", rest, flags=re.I)
    return not re.sub(r"\W+", "", FILLER.sub(" ", rest))


def _negated_chunks(chunks: list[str]) -> list[bool]:
    """Whether a negation carries into each chunk from the chunks before it (a list continuing after "no X, ...")."""
    carry = [False] * len(chunks)
    for i, chunk in enumerate(chunks):
        bare = chunk
        for _, _, pattern in PHRASES:
            bare = re.sub(pattern, " ", bare, flags=re.I)
        if not NEGATOR.search(bare):
            continue
        j = i + 1
        run = []
        while j < len(chunks) and _value_only(chunks[j]):
            run.append(j)
            j += 1
        if run and any(CONJ.search(chunks[k]) for k in run):
            for k in run:
                carry[k] = True
    return carry


def _positive_values(chunk: str, negated: bool) -> dict[str, list[str]]:
    """{slot: values named in ``chunk`` with no negator before them}."""
    out: dict[str, list[str]] = {}
    for slot, values in VALUES.items():
        for value, pattern in values.items():
            for m in re.finditer(pattern, chunk, flags=re.I):
                if negated or NEGATOR.search(chunk[: m.start()]) or POSTNEG.match(chunk[m.end() :]):
                    continue
                out.setdefault(slot, []).append(value)
    return out


def _bottle_reading(
    chunk: str, meant_sauce: str | None, places: Mapping, used: Mapping | None = None
) -> tuple[dict, bool]:
    """({sauce: bottle} the chunk names, whether the chunk describes a place).

    Several place words in one clause count when they map to one bottle ("at the end of the row beside the mustard":
    a place the caller leaves out of ``places``, like the mustard, is skipped). "The other one" is the identical bottle
    not yet named in this line (``used``). A negated place ("the ketchup is not the one by the rack") names the other
    identical bottle when there are exactly two."""
    sauces = [s for s, p in BOTTLE_SAUCES.items() if re.search(p, chunk, flags=re.I)]
    hits = [k for k, p in PLACES.items() if re.search(p, chunk, flags=re.I)]
    sides = [(("listener" if (who or "").lower() == "your" else "speaker"), side.lower()) for who, side, *_ in
             SIDE.findall(chunk)]  # fmt: skip
    other = bool(OTHER.search(chunk))
    is_place = bool(hits or sides or other or PLACE_WORDS.search(chunk))
    other_bottle = re.search(r"\b(mustard|mayo(nnaise)?)\b\s+(is|bottle is|one is|sits|stands)\b", chunk, re.I)
    sauce = sauces[0] if len(sauces) == 1 else (meant_sauce if not sauces and not other_bottle else None)
    keys = [*hits, *sides]
    if sauce is None or not (keys or other):
        return {}, is_place
    pool = sorted({b for b in places.values() if b})
    bottles = {places.get(k) for k in keys} - {None}
    if not keys and other:
        rest = [b for b in pool if b not in (used or {}).values()]
        bottles = set(rest) if len(rest) == 1 and used else set()
    if len(bottles) != 1:
        return {}, is_place
    (bottle,) = bottles
    if keys and NEGATOR.search(chunk):
        rest = [b for b in pool if b != bottle]
        if len(rest) != 1:
            return {}, is_place
        bottle = rest[0]
    return {sauce: bottle}, is_place


def _bare(text: str, lead) -> bool:
    """A yes / no that says nothing else (courtesy words only)."""
    m = lead.match(text or "")
    return bool(m) and bool(COURTESY.match(text[m.end() :]))


def reveals_from_line(text: str, question: str | None = None, places: Mapping | None = None) -> list[dict]:
    """The reveals one person line makes: ``[{slot, value, evidence, rule}]`` in the engine's terms (bottle_identity as
    ``{sauce: bottle}``). ``question``: the robot's last line. ``places``: ``{"rack": bottle, "mustard": bottle,
    ("speaker", "left"): bottle, ("speaker", "right"): bottle, ("listener", "left"): ..., ...}`` from the scene."""
    places = places or {}
    question = question or ""
    q_sauces = [s for s, p in BOTTLE_SAUCES.items() if re.search(p, question, flags=re.I)]
    question_sauce = q_sauces[0] if len(q_sauces) == 1 else None
    found: dict[str, dict[str, str]] = {}
    rules: dict[tuple, str] = {}
    out: list[dict] = []
    stripped = (text or "").strip()
    asked_bottle, _ = _bottle_reading(question, question_sauce, places) if question_sauce else ({}, False)
    if asked_bottle and (YES.match(stripped) or _bare(stripped, YES_LEAD)):
        out = [dict(slot="bottle_identity", value=asked_bottle, evidence=f"{stripped} (to: {question})",
                    rule="yes_to_bottle_question")]  # fmt: skip
        if WANT_WORDS.search(question):
            out.append(dict(slot="sauce", value=sorted(asked_bottle), evidence=f"{stripped} (to: {question})",
                            rule="yes_to_question"))  # fmt: skip
        return out
    if asked_bottle and (NO.match(stripped) or _bare(stripped, NO_LEAD)):
        ((sauce, bottle),) = asked_bottle.items()
        rest = [b for b in sorted({b for b in places.values() if b}) if b != bottle]
        if len(rest) == 1:
            return [dict(slot="bottle_identity", value={sauce: rest[0]}, evidence=f"{stripped} (to: {question})",
                         rule="no_to_bottle_question")]  # fmt: skip
        return []
    if YES.match(stripped) or _bare(stripped, YES_LEAD):
        named = {(s, v) for s, values in VALUES.items() for v, p in values.items() if re.search(p, question, re.I)}
        if len(named) == 1:
            ((slot, value),) = named
            value = [value] if slot == "sauce" else value
            return [dict(slot=slot, value=value, evidence=f"{stripped} (to: {question})", rule="yes_to_question")]
        if named and {s for s, _ in named} == {"sauce"} and AND.search(question) and not OR.search(question):
            value = sorted(v for _, v in named)
            return [dict(slot="sauce", value=value, evidence=f"{stripped} (to: {question})", rule="yes_to_question")]
        if TOAST_CONTEXT.search(question) and not named:
            return [
                dict(slot="toast", value=TOAST_YES, evidence=f"{stripped} (to: {question})", rule="yes_to_question")
            ]
        return []
    if NO.match(stripped) or _bare(stripped, NO_LEAD):
        if TOAST_CONTEXT.search(question):
            return [dict(slot="toast", value="none", evidence=f"{stripped} (to: {question})", rule="no_to_question")]
        return []
    identity: dict[str, str] = {}
    last_sauce = None
    for chunks in _clauses(text):
        carry = _negated_chunks(chunks)
        place_run = False
        for chunk, negated in zip(chunks, carry):
            named, is_place = _bottle_reading(chunk, last_sauce or question_sauce, places, identity)
            here = [s for s, p in BOTTLE_SAUCES.items() if re.search(p, chunk, flags=re.I)]
            if len(here) == 1:
                last_sauce = here[0]
            if named:
                for sauce, bottle in named.items():
                    identity[sauce] = bottle
                    rules[("bottle_identity", sauce)] = chunk
            unsettled = bool(here) and (
                any(re.search(p, chunk, re.I) for p in PLACES.values()) or SIDE.search(chunk) or OTHER.search(chunk)
            )
            if (
                named
                or unsettled
                or (place_run and is_place and not re.search("|".join(BOTTLE_SAUCES.values()), chunk, re.I))
            ):
                place_run = True
                continue
            place_run = False
            body = chunk
            for slot, value, pattern in PHRASES:
                if re.search(pattern, body, flags=re.I):
                    found.setdefault(slot, {}).setdefault(value, chunk)
                    body = re.sub(pattern, " ", body, flags=re.I)
            positives = _positive_values(body, negated)
            context = f"{chunk} {question}"
            for slot, values in positives.items():
                if slot == "bread" and not BREAD_CONTEXT.search(context):
                    continue
                if slot == "toast" and not TOAST_CONTEXT.search(context):
                    continue
                for value in values:
                    found.setdefault(slot, {}).setdefault(value, chunk)
            if (
                "toast" not in positives
                and TOASTED.search(body)
                and not NEGATOR.search(body)
                and not negated
                and not any(re.search(p, body, re.I) for _, _, p in PHRASES)
            ):
                found.setdefault("toast_yes", {}).setdefault(TOAST_YES, chunk)
    for slot in ("bread", "toast", "sauce", "cheese", "pickled"):
        values = found.get(slot) or {}
        if slot == "toast" and not values and found.get("toast_yes"):
            values = found["toast_yes"]
        if slot == "sauce" and values:
            names = sorted(values)
            either = len(names) > 1 and any(OR.search(values[v]) for v in names)
            if (len(names) > 1 and "none" in names) or either:
                continue
            evidence = " | ".join(dict.fromkeys(values[v] for v in names))
            out.append(dict(slot="sauce", value=[] if names == ["none"] else names, evidence=evidence, rule="named"))
            continue
        if len(values) == 1:
            ((value, evidence),) = values.items()
            out.append(dict(slot=slot, value=value, evidence=evidence, rule="named"))
    if identity:
        evidence = " | ".join(rules[("bottle_identity", s)] for s in identity)
        out.append(dict(slot="bottle_identity", value=identity, evidence=evidence, rule="place"))
    return out
