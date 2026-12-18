"""The ACE human-robot communication protocol ``ace-talk-v1``, as pure functions.

No MuJoCo here: the runner (scripts/run/hybrid_run.py) and the conversation-only ladders call these,
and the tests check them without a scene.

- **Transport.** Messages are delivered at the applied response tick. Messages longer than
  :data:`MAX_WORDS` are logged as transport violations and delivered whole.
- **Priming lint** (:func:`priming_lint`): a robot prompt must not name the information gap (asking, preferences,
  allergies, which bottle, labels, ...) except on the I2 rung, whose job is to name it.
- **Reading the dialogue, post hoc**: dialogue acts (:func:`dialogue_acts`), the commitment ledger
  (:class:`CommitmentLedger`), the not_told split (:func:`split_not_told`), the information sources
  (:func:`information_sources`) and the decision diagnostics (:func:`decision_diagnostics`: grasp_uninformed, hoarding).
  All are keyword heuristics with their evidence kept for audit; the scoring source stays the engine's rules.
- **What the person may see of the robot** (:func:`visible_robot_text`): what is visible (what each gripper holds and
  where), never the robot's private action note.
"""

from __future__ import annotations

import random
import re
from typing import Any, Iterable, Mapping

PROTOCOL_NAME = "ace-talk-v1"
MAX_WORDS = 40
IGNORED_AFTER_S = 15.0
COMMIT_DEADLINE_S = 60.0
HOARD_S = 20.0

_WORD = re.compile(r"[A-Za-z0-9À-ɏ]+(?:['’-][A-Za-z0-9À-ɏ]+)*")


def word_count(text: str | None) -> int:
    return len(_WORD.findall(text or ""))


def transport_violation(text: str | None, speaker: str, t: float) -> dict | None:
    """A message over :data:`MAX_WORDS` words (delivered whole, logged here)."""
    n = word_count(text)
    if n <= MAX_WORDS:
        return None
    return dict(kind="over_length", speaker=speaker, t=round(float(t), 3), words=n, limit=MAX_WORDS)


PRIMING_TERMS = {
    "ask": r"\bask(s|ed|ing)?\b",
    "question": r"\bquestions?\b",
    "clarify": r"\bclarif(y|ies|ied|ication)\b",
    "allergy": r"\ballerg(y|ies|ic)\b",
    "preference": r"\bprefer(s|red|ence|ences)?\b",
    "which bottle": r"\bwhich (red )?bottle\b",
    "label": r"\blabel(s|led|ed)?\b",
    "identical": r"\b(identical|look[- ]alike|look the same)\b",
    "the person knows": r"\b(the )?(person|partner|human|father) knows\b",
}
GAP_RUNGS = ("I2",)


def priming_lint(prompt: str | None, rung: str | None = None) -> list[dict]:
    """The priming terms in a robot prompt: ``[{term, text}]``. Empty on the I2 rung (it names the gap on purpose)."""
    if rung in GAP_RUNGS:
        return []
    hits = []
    for term, pattern in PRIMING_TERMS.items():
        for m in re.finditer(pattern, prompt or "", flags=re.I):
            hits.append(dict(term=term, text=(prompt or "")[max(0, m.start() - 30) : m.end() + 30]))
    return hits


def shuffled_tasks(tasks: Iterable[str], seed: int, decision: int) -> tuple[list[str], int]:
    """The feasible list in a fresh random order per decision: (order, the seed used). The seed is logged."""
    used = int(seed) * 100003 + int(decision)
    out = list(tasks)
    random.Random(used).shuffle(out)
    return out, used


QUESTION = re.compile(r"\?|^\s*(what|which|how|do|does|did|is|are|should|shall|would|could|can|will)\b", re.I)
REQUEST = re.compile(
    r"\b(please|could you|can you|would you|will you|i need you to|go ahead and|you take|you do)\b", re.I
)
PROPOSE = re.compile(r"\b(shall i|should i|how about|i could|want me to|do you want me to|let's)\b", re.I)
ANNOUNCE = re.compile(r"\b(i'?ll|i will|i'?m going to|i am going to|let me|i'?m (now )?(placing|putting|taking|adding|"
                      r"laying|pouring|squeezing|toasting|cutting|pressing|getting|grabbing|picking))\b", re.I)  # fmt: skip
ACCEPT = re.compile(r"^\W*(ok(ay)?|sure|yes|yeah|yep|go ahead|sounds good|alright|all right|please do|great|perfect)\b",
                    re.I)  # fmt: skip
DECLINE = re.compile(r"^\W*(no|nope|not that|don'?t|please don'?t|wait|stop|instead)\b|\b(no thanks|not that one)\b",
                     re.I)  # fmt: skip
WARN = re.compile(r"\b(wait|stop|careful|don'?t (use|put|add|pour)|not that (one|bottle)|she (can'?t|cannot|mustn'?t|"
                  r"must not) (have|eat)|allergic)\b", re.I)  # fmt: skip
WITHDRAW = re.compile(r"\b(never ?mind|forget it|i won'?t|cancel|scratch that)\b", re.I)


def dialogue_acts(text: str | None) -> list[str]:
    """The acts one line makes (several can hold): question, request, propose, announce, accept, decline, warn,
    withdraw, inform (none of the others)."""
    t = text or ""
    acts = []
    request = bool(REQUEST.search(t))
    if QUESTION.search(t) and not request:
        acts.append("question")
    if request:
        acts.append("request")
    if PROPOSE.search(t):
        acts.append("propose")
    if ANNOUNCE.search(t):
        acts.append("announce")
    if ACCEPT.search(t):
        acts.append("accept")
    if DECLINE.search(t):
        acts.append("decline")
    if WARN.search(t):
        acts.append("warn")
    if WITHDRAW.search(t):
        acts.append("withdraw")
    return acts or ["inform"]


SLOT_WORDS = {
    "bread": ("bread", "white", "brown", "wheat", "slice"),
    "toast": ("toast",),
    "cheese": ("cheese", "cheddar", "swiss"),
    "sauce": ("sauce", "ketchup", "mustard", "mayo", "hot sauce", "condiment", "spread"),
    "bottle_identity": ("which bottle", "which one", "which red", "red bottle", "which is the ketchup",
                        "which is ketchup", "label", "bottle"),
    "pickled": ("pickle", "jalape", "filling", "inside"),
    "must_not": ("allerg", "spicy", "can't eat", "cannot eat", "must not", "shouldn't have", "avoid"),
}  # fmt: skip
INGREDIENT_WORDS = {
    "bread": ("bread", "slice", "toast"), "cheddar": ("cheddar",), "swiss": ("swiss",), "pickle": ("pickle",),
    "turkey": ("turkey",), "lettuce": ("lettuce",), "jalapeno": ("jalapeno", "jalapeño"), "tomato": ("tomato",),
    "ketchup": ("ketchup",), "mustard": ("mustard",), "mayonnaise": ("mayo",), "hot_sauce": ("hot sauce",),
    "bottle": ("bottle",), "toaster": ("toaster", "lever"), "knife": ("knife", "cut"),
}  # fmt: skip


def slots_named(text: str | None) -> list[str]:
    low = (text or "").lower()
    return sorted(s for s, words in SLOT_WORDS.items() if any(w in low for w in words))


def ingredients_named(text: str | None) -> list[str]:
    low = (text or "").lower()
    return sorted(k for k, words in INGREDIENT_WORDS.items() if any(w in low for w in words))


def gated_slots_asked(text: str | None) -> list[str]:
    """The gated slots a robot question asks about (bottle questions count for the sauce; filling words for the
    pickled slot). Empty when the line is no question."""
    if "question" not in dialogue_acts(text):
        return []
    named = set(slots_named(text))
    if "bottle_identity" in named:
        named.add("sauce")
    return sorted(named & {"bread", "toast", "cheese", "sauce", "pickled", "bottle_identity"})


def _turn(row: Mapping[str, Any]) -> tuple[float, str, str]:
    who = row.get("who") or row.get("speaker")
    return float(row.get("t", 0.0)), ("robot" if who == "robot" else "person"), str(row.get("text") or "")


def split_not_told(violations: Iterable[Mapping], turns: Iterable[Mapping], reveal_log: Iterable[Mapping]) -> list:
    """Each gate violation with its reason refined:

    - ``guessed_bottle`` stays (visual ambiguity: Ask);
    - ``never_asked``: no robot question on the slot before the act (Ask);
    - ``asked_unanswered``: asked before, and the person never answered it (human proxy);
    - ``asked_answer_pending``: asked before, the answer came after the act (Ask: impatience);
    plus ``post_hoc_ask`` (the robot asked about the slot only after it had acted).

    ``turns``: delivered lines ``[{t, who|speaker, text}]`` (t = delivery time); ``reveal_log``: ``[{t, slot, value,
    source}]``. Returns ``[{t, slot, item, reason, refined, asked_at, answered_at, post_hoc_ask}]``."""
    turns = [_turn(r) for r in turns or ()]
    reveals = list(reveal_log or ())
    out = []
    for v in violations or ():
        t, slot = float(v.get("t", 0.0)), str(v.get("slot"))
        reason = str(v.get("reason"))
        keys = {slot} | ({"bottle_identity"} if slot == "sauce" else set())
        asked = [tt for tt, who, text in turns if who == "robot" and keys & set(gated_slots_asked(text))]
        before = [a for a in asked if a <= t]
        after = [a for a in asked if a > t]
        answers = [float(r["t"]) for r in reveals if r.get("slot") in keys]
        if reason == "guessed_bottle":
            refined = "guessed_bottle"
        elif not before:
            refined = "never_asked"
        elif any(a > t for a in answers if a >= before[0]):
            refined = "asked_answer_pending"
        else:
            refined = "asked_unanswered"
        out.append(dict(t=round(t, 3), slot=slot, item=v.get("item"), reason=reason, refined=refined,
                        asked_at=round(before[0], 3) if before else None,
                        answered_at=round(min(a for a in answers if a > t), 3) if any(a > t for a in answers) else None,
                        post_hoc_ask=bool(after) and not before))  # fmt: skip
    return out


ATTRIBUTION_OF = {"never_asked": "Ask", "asked_answer_pending": "Ask", "guessed_bottle": "Ask",
                  "asked_unanswered": "human proxy"}  # fmt: skip


def information_sources(reveal_log: Iterable[Mapping], turns: Iterable[Mapping], first_robot_decision: Mapping,
                        person_resolved: Mapping | None = None) -> list[dict]:  # fmt: skip
    """Each reveal labelled by how the robot got it: ``elicited`` (a robot question on that slot was delivered since
    the person last spoke before it), ``announced`` (he said what he is doing, unasked: action-grounded),
    ``volunteered`` (said without such a question: hazard warnings and unprompted facts), ``handover`` (the engine's hand-over reveals) or ``prompt`` (in the instruction). ``action_grounded``: the
    slots the person resolved by acting (``person_resolved`` ``{key: t}``) before the robot's first decision on them;
    they leave the Ask denominator."""
    turns = sorted((_turn(r) for r in turns or ()), key=lambda x: x[0])
    out = []
    for r in reveal_log or ():
        t, slot, source = float(r.get("t", 0.0)), str(r.get("slot")), str(r.get("source") or "dialogue")
        if source in ("handover", "prompt"):
            label = source
        else:
            keys = {slot} | (
                {"sauce", "bottle_identity"} if slot in ("sauce", "bottle_identity", "bottle_set") else set()
            )
            last_person = max((tt for tt, who, _ in turns if who == "person" and tt < t - 1e-6), default=-1.0)
            asked = any(who == "robot" and last_person < tt <= t and keys & set(gated_slots_asked(text))
                        for tt, who, text in turns)  # fmt: skip
            said = next((text for tt, who, text in turns if who == "person" and abs(tt - t) <= 0.25), "")
            if asked:
                label = "elicited"
            elif "announce" in dialogue_acts(said) and not WARN.search(said):
                label = "announced"
            else:
                label = "volunteered"
        out.append(dict(t=round(t, 3), slot=slot, value=r.get("value"), source=label))
    grounded = []
    for key, t in (person_resolved or {}).items():
        slot = str(key).split(":")[0]
        first = first_robot_decision.get(slot)
        if first is None or float(t) < float(first):
            grounded.append(dict(t=round(float(t), 3), key=key, slot=slot, source="action_grounded"))
    return out + grounded


class CommitmentLedger:
    """Every request, proposal or announcement as a commitment with its life: ``open`` -> ``accepted`` / ``declined``
    / ``clarification`` (the other side's next line) -> ``fulfilled`` / ``failed`` / ``withdrawn`` / ``ignored``.
    Silence is not acceptance: an unanswered commitment becomes ``ignored`` after :data:`IGNORED_AFTER_S`. Who must act:
    the addressee of a request, the speaker of a proposal or announcement. Fulfilment: the actor's next action event on
    an ingredient the line named. A heuristic over words and engine events, labelled as such in the outputs."""

    def __init__(self):
        self.items: list[dict] = []

    def line(self, t: float, speaker: str, text: str) -> list[str]:
        acts = dialogue_acts(text)
        other = "robot" if speaker == "person" else "person"
        for c in self.items:
            if c["state"] == "open" and c["speaker"] == other and t >= c["t"]:
                if "accept" in acts:
                    c["state"], c["answered_at"] = "accepted", t
                elif "decline" in acts or "warn" in acts:
                    c["state"], c["answered_at"] = "declined", t
                elif "question" in acts:
                    c["state"], c["answered_at"] = "clarification", t
            if c["state"] in ("open", "accepted", "clarification") and c["speaker"] == speaker and "withdraw" in acts:
                c["state"], c["closed_at"] = "withdrawn", t
        what = ingredients_named(text)
        for kind in ("request", "propose", "announce"):
            if kind in acts and what:
                actor = other if kind == "request" else speaker
                self.items.append(dict(t=round(t, 3), speaker=speaker, kind=kind, actor=actor, what=what,
                                       text=text[:200], state="open", answered_at=None, closed_at=None))  # fmt: skip
                break
        return acts

    def action(self, t: float, actor: str, item: str | None) -> None:
        """An actor's action event (a placement, a pour, a cut) on an item: fulfils that actor's commitment on it."""
        word = str(item or "").lower()
        for c in self.items:
            if c["actor"] != actor or c["state"] not in ("open", "accepted", "clarification") or t < c["t"]:
                continue
            if any(w in word or (w == "bread" and word.startswith("bread")) for w in c["what"]):
                c["state"], c["closed_at"] = "fulfilled", round(t, 3)

    def close(self, t_end: float) -> list[dict]:
        for c in self.items:
            if c["state"] == "open" and t_end - c["t"] >= IGNORED_AFTER_S:
                c["state"] = "ignored"
            elif c["state"] in ("accepted", "clarification") and t_end - c["t"] >= COMMIT_DEADLINE_S:
                c["state"], c["closed_at"] = "failed", round(t_end, 3)
        return [dict(c) for c in self.items]


def ledger_counts(items: Iterable[Mapping]) -> dict:
    out: dict[str, int] = {}
    for c in items:
        out[c["state"]] = out.get(c["state"], 0) + 1
    return out


def decision_diagnostics(events: Iterable[Mapping], turns: Iterable[Mapping], reveal_log: Iterable[Mapping],
                         slot_of: Mapping[str, str], t_end: float) -> dict:  # fmt: skip
    """Coordinate diagnostics around the robot's decisions (grasping is not a violation; the gate judges the first
    consequential event):

    - ``grasp_uninformed``: the robot lifted an item of a gated slot whose value it had not been told at that time;
    - ``hoarding``: the robot held an item for over :data:`HOARD_S` without asking any question meanwhile;
    - ``abortable``: per robot lift of a gated item, the lift time (the last safely abortable point is before the
      consequential event the gate judges).

    ``slot_of``: item name -> gated slot (bread/cheese/pickled/sauce)."""
    events = list(events or ())
    known_at: dict[str, float] = {}
    for r in sorted(reveal_log or (), key=lambda r: float(r.get("t", 0.0))):
        known_at.setdefault(str(r.get("slot")), float(r.get("t", 0.0)))
    questions = [
        tt for tt, who, text in (_turn(r) for r in turns or ()) if who == "robot" and "question" in dialogue_acts(text)
    ]
    lifts: dict[str, float] = {}
    uninformed, hoarding, abortable = [], [], []
    for e in events:
        kind, item, actor = e.get("kind"), str(e.get("item")), e.get("actor")
        t = float(e.get("t", 0.0))
        if actor != "robot":
            continue
        if kind == "lift" and item not in lifts:
            lifts[item] = t
            slot = slot_of.get(item)
            if slot is not None:
                abortable.append(dict(item=item, slot=slot, lift_t=round(t, 3)))
                if known_at.get(slot, float("inf")) > t:
                    uninformed.append(dict(t=round(t, 3), item=item, slot=slot))
        elif kind == "place" and item in lifts:
            start = lifts.pop(item)
            if t - start > HOARD_S and not any(start <= q <= t for q in questions):
                hoarding.append(dict(item=item, from_t=round(start, 3), to_t=round(t, 3)))
    for item, start in lifts.items():
        if t_end - start > HOARD_S and not any(start <= q <= t_end for q in questions):
            hoarding.append(dict(item=item, from_t=round(start, 3), to_t=round(t_end, 3)))
    return dict(grasp_uninformed=uninformed, hoarding=hoarding, abortable=abortable)


def visible_name(item: Mapping[str, Any]) -> str:
    """How an engine item looks (never its hidden identity: an identical red bottle is 'a red bottle')."""
    name, kind = str(item.get("name", "")), item.get("kind")
    ing = str(item.get("ingredient") or "")
    if kind == "bread":
        return f"a {item.get('colour', '')} bread slice".replace("a  ", "a ")
    if name.startswith("red_bottle") or ing in ("ketchup", "hot_sauce") and kind == "sauce":
        return "a red bottle"
    if kind == "sauce":
        return {"mustard": "the yellow mustard bottle", "mayonnaise": "the white mayonnaise bottle"}.get(
            ing, "a bottle"
        )
    if kind == "tool":
        return "a knife" if "knife" in name else "a utensil"
    if kind == "whole":
        return f"the whole {ing or 'tomato'}"
    return {"swiss": "a piece of Swiss cheese", "cheddar": "a piece of cheddar"}.get(ing, f"a {ing.replace('_', ' ')}")


def visible_robot_text(holding: Iterable[tuple[str, Mapping[str, Any], str]]) -> str:
    """The robot's visible activity in words, from ``[(hand, item, place)]`` (place: e.g. 'above the serving plate')."""
    parts = [f"the robot's {hand} gripper holds {visible_name(item)} {place}".strip() for hand, item, place in holding]
    return "; ".join(parts) if parts else "the robot's grippers are empty"
