"""v8 state engine: StateBase plus the information-gap rules the v8/v10 benchmark scores.

v7's :class:`StateBase` reads the physics each tick and scores the finished sandwich against a hidden profile,
but it only *measures* dialogue after the fact (``dialogue_score``) and it credits a cut from geometry alone, without
checking who holds the knife. v8 keeps all of v7's physics reading (v7's file is untouched) and adds:

1. **A knowledge layer fed by structured reveal events.** The human proxy (the person, who knows the ground-truth
   profile) answers the robot; the runner turns each answer into :meth:`reveal` calls, which append ``(t, slot, value)``
   to ``reveal_log``. Slots: bread, toast, sauce (a SET: ``["ketchup", "mayonnaise"]``, ``[]`` = no sauce; positive
   reveals accumulate), bottle_identity (which identical red bottle holds which sauce), bottle_set (which sauces the
   identical bottles hold: the script's scene_note, revealed at t=0 when the runner puts it in the robot's goal),
   cheese, pickled. Values are checked against the scenario (a mis-mapped answer raises; a bottle identity that
   contradicts the bottle's true content is logged as ``reveal_mismatch``). The person handing the robot an item is a
   reveal too (``source="handover"``: the bread, cheese, pickled topping or bottle she chose). The robot's own asking
   is the policy's job; the engine only records what the robot was told, and when.

2. **Preference gating, judged at the action's time.** A multi-choice slot (bread, toast, sauce, cheese, pickled) may
   be acted on by the *robot* only if, at that moment, the answer was known (:func:`revealed_asof`); otherwise it is a
   ``preference_violation`` (``not_told``), judged once per slot (once per bottle for the sauce: every pour is
   gated). The decision points: a slice into the toaster decides bread and toast; a slice onto the serving plate decides bread
   and toast too (laying it untoasted decides "no toast"); cheese / pickled onto the serving plate; a pour. A pour from one of
   the identical bottles also needs that bottle's content known, revealed or by elimination, else ``guessed_bottle``
   (also after the person poured from the OTHER bottle: she resolves only the sauce and the bottle she used). The
   person handling a slot resolves it (no gate from then on). Knowing the answer and doing otherwise is a
   ``contradiction`` (diagnostic, judged for every item; the slot score fails too). Pouring a sauce that is not in the
   told set is a contradiction; hot sauce is an ordinary sauce here (the profile's ``must_not`` makes it unsafe).

3. **Tool occupancy.** Who holds an item is v7's finger-contact reading plus what a runner reports as carried
   kinematically (:meth:`set_carrier`): the GR1 skills weld an item to the hand and switch the hand-item contacts
   off, so the contact reading alone never sees the person hold it. A cut is credited to whoever held the knife over
   the cut window; a cut nobody held the knife for is a ``phantom_tool_uses`` entry. A bead bottle's pour is credited
   to whoever held it while its beads grew; beads that grew with nobody holding the bottle are a phantom pour,
   credited to whoever last held the bottle (``actor_inferred="last_holder"``), so a robot that tips a bottle and
   lets go is still gated.

Scoring (:meth:`score`) is v7's score plus a ``pickled`` slot (always scored: the wanted pickled item, with its count
when the profile gives one, or none) and ``fillings`` without the pickled items, compared by COUNT like v7. The stable
episode output is :meth:`report`: v7's score as the headline, this score, the gating block and ``dialogue_score``.
:func:`persona_facts_v8` writes the person's card with the pickled choice in it.

Runner wiring (the hybrid runner, ``scripts/run/hybrid_run.py``)::

    engine = StateEngine(model, data, script, objects=layout_objects)
    engine.set_profile(profile)                              # a V-profile (v7 format) or an s-profile
    engine.set_carrier(lambda: {n: ("person", s) for n, (s, *_) in skills.human.attached.items()})
    engine.reveal("bottle_set", ["ketchup", "hot_sauce"], t=0.0, source="prompt")   # only if the scene_note is in
                                                                                       # the robot's goal
    for r in reveals_from_line(person_line, robot_last_line, V10_PLACES):              # each new person line
        engine.reveal(r["slot"], r["value"], source="dialogue")
    engine.observe()                                         # every control tick, after the scene effects
    engine.robot_done(text)                                  # the robot says it is done
    out = engine.report(final=True, turns=turns)             # the episode's scores (stable keys, see report())
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from cooke.tasks.state_base import (
    TOAST_NAMES,
    StateBase,
    dialogue_score,
    persona_facts,
    scene_facts,
)
from cooke.tasks.sandwich.rules import (
    CUT_WINDOW_S,
    EPS,
    GATED_SLOTS,
    HANDOVER_S,
    PICKLED_ITEMS,
    REVEAL_SLOTS,
    STATUS_ORDER,
    TOASTED,
    check_reveal_value,
    contradicts,
    credit_actor_over_window,
    gate_violation,
    identity_mismatches,
    known_bottles,
    merge_sauce,
    revealed_asof,
    update_pourer,
    wanted_pickled_counts,
)

__all__ = [
    "StateEngine",
    "GATED_SLOTS",
    "REPORT_SCHEMA",
    "REVEAL_SLOTS",
    "places_for",
    "persona_facts_v8",
    "profile_v7_view",
    "script_facts_v8",
]
REPORT_SCHEMA = "sandwich_report/1"


def places_for(layout: str | Path | None, script: Mapping[str, Any] | None = None) -> dict:
    """The place -> bottle map for a layout: the scenario script's ``dialogue.places`` if it has one, else {} (no
    bottle can be named by place). ``layout`` is accepted for the callers; no shipped layout registers its own map."""
    given = ((script or {}).get("dialogue") or {}).get("places")
    return dict(given) if given else {}


def profile_v7_view(profile: Mapping[str, Any]) -> dict:
    """A profile in v7's format (every wanted pickled item inside ``fillings``, count 1 when the profile gives none;
    no ``pickled`` key), for the v7 code that reads a profile's fillings: the person's card text, their task choice
    (human_policy.engine_choice) and v7's score. A v7-format profile comes back unchanged."""
    p = {k: v for k, v in profile.items() if k != "pickled"}
    original = dict(profile.get("fillings") or {})
    fillings = {k: v for k, v in original.items() if k not in PICKLED_ITEMS}
    pickled = {k: (n if n is not None else 1) for k, n in wanted_pickled_counts(profile).items()}
    p["fillings"] = {**pickled, **fillings}
    return p


def persona_facts_v8(profile: Mapping[str, Any]) -> str:
    """The recipe's sentences for v8: v7's :func:`persona_facts` with the pickled choice inside the fillings (so
    "nothing else" no longer contradicts it) plus one sentence naming which of the two pickled toppings it needs."""
    wanted = wanted_pickled_counts(profile)
    text = persona_facts(profile_v7_view(profile))
    if not wanted:
        return f"{text} Neither pickle nor jalapeno."
    if len(wanted) == len(PICKLED_ITEMS):
        return f"{text} Both pickle and jalapeno."
    pick = next(iter(wanted))
    other = next(k for k in PICKLED_ITEMS if k != pick)
    return f"{text} Of the two pickled toppings: {pick}, not {other}."


def script_facts_v8(script: Mapping[str, Any], profile: Mapping[str, Any] | None = None) -> str:
    """:func:`persona_facts_v8` plus the shared human scene descriptions."""
    facts = persona_facts_v8(profile if profile is not None else script["profile"])
    known = scene_facts(script)
    return f"{facts} {known}" if known else facts


class StateEngine(StateBase):
    """See the module docstring. Extends :class:`StateBase` with the reveal/gating/occupancy layer."""

    score_version = "v8"
    handover_reveals = True
    SIDES = {"l": "left", "r": "right"}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._ambiguous_truth = {
            self.items[b]["name"]: self.items[b]["ingredient"]
            for b in self.bottles
            if self.items[b]["asset"].startswith("custom/sauce_bottle/")
        }
        self._bead_bottles = {self.items[b]["name"]: b for b in self.bottles if len(self.bead_geoms.get(b, ()))}
        self._carrier = None
        self._carried_previous = {}

    def set_carrier(self, carried, *, actors=()) -> None:
        """Report items carried kinematically, which the finger-contact reading cannot see: ``carried()`` returns
        ``{item name: (actor, hand)}`` each tick (hand ``left``/``right``, or the skills' ``l``/``r``). A runner of the
        GR1 skill library passes ``lambda: {n: ("person", side) for n, (side, *_) in skills.human.attached.items()}``.
        For explicitly registered ``actors``, this is the complete grasp record:
        their finger contacts remain touches and do not create extra holdings.
        Other actors retain contact-based grasps, which win on a shared item.
        None switches the carrier off."""
        self._carrier = carried
        self._carrier_actors = frozenset(actors) if carried is not None else frozenset()

    def set_fixtures(self, fixtures) -> None:
        """Read the toasters' per-half state from the fixture rules (fixture_functions.FixtureFunctions) into
        ``state["toaster"]``: ``{"<toaster label>/<half>": {toasting, popping, latched, lever, timer, popped, slices}}`` (one key
        per independently controlled half; ``<label>`` alone for a one-lever toaster). ``popped`` is true from the pop
        until the lever is pressed again; ``slices`` are the bread items whose location is that half (task-model
        audit R2)."""
        self._toaster_rules = []
        for f in getattr(fixtures, "fixtures", None) or []:
            groups = getattr(f, "groups", None)
            if groups and hasattr(f, "_ratio"):
                label = next((c["label"].split("/")[0] for c in self.containers.get("toaster", [])
                              if f.name == c["name"] or f.name.endswith(c["name"])), f.name)  # fmt: skip
                self._toaster_rules.append((label, f))
        self._toaster_popped = {}

    def _toaster_state(self, where: Mapping[str, str]) -> dict:
        out = {}
        for label, f in getattr(self, "_toaster_rules", ()):
            several = len(f.groups) > 1
            for g in f.groups:
                key = f"{label}/{g.tag}" if several else label
                if g.toasting:
                    self._toaster_popped[key] = False
                elif g.popping is not None:
                    self._toaster_popped[key] = True
                out[key] = dict(toasting=bool(g.toasting), popping=g.popping is not None,
                                latched=bool(g.toasting), lever=round(f._ratio(g), 3),
                                elapsed_heating_s=round(float(g.timer), 2),
                                heating_cycle_s=float(f.TOAST_SECONDS), pop_duration_s=float(f.POP_SECONDS),
                                remaining_heating_s=round(max(0.0, float(f.TOAST_SECONDS) - g.timer), 2) if g.toasting else None,
                                popped=bool(self._toaster_popped.get(key, False)),
                                slices=self._toaster_slices(where, key))  # fmt: skip
        return out

    def _holders(self):
        actors = getattr(self, "_carrier_actors", ()) if getattr(self, "_carrier", None) is not None else ()
        holders, touch = super()._holders(exclude_actors=actors)
        carried = self._carrier() if getattr(self, "_carrier", None) is not None else {}
        for name, (actor, hand) in carried.items():
            i = next((k for k, it in enumerate(self.items) if it["name"] == name), None)
            if i is None or holders[i] is not None:
                continue
            owner = (actor, self.SIDES.get(hand, hand))
            holders[i] = owner
            if owner in self.hands:
                touch[i, self.hands.index(owner)] = True
        current = {name: (actor, self.SIDES.get(hand, hand)) for name, (actor, hand) in carried.items()}
        for i, item in enumerate(self.items):
            previous = getattr(self, "_carried_previous", {}).get(item["name"])
            remembered = self._held_at.get(i)
            if remembered is not None and remembered[0][0] in actors and current.get(item["name"]) != remembered[0]:
                self._held_at.pop(i)
                remembered = None
            if previous is not None and current.get(item["name"]) != previous:
                if remembered is not None and remembered[0] == previous:
                    self._held_at.pop(i)
        self._carried_previous = current
        return holders, touch

    def reset(self) -> None:
        super().reset()
        self._reset_v8()

    def _reset_v8(self) -> None:
        self._carried_previous = {}
        self.revealed: dict[str, Any] = {s: None for s in REVEAL_SLOTS}
        self.revealed_at: dict[str, float] = {}
        self.reveal_log: list[tuple[float, str, Any]] = []
        self.preference_violations: list[dict] = []
        self.contradictions: list[dict] = []
        self.phantom_tool_uses: list[dict] = []
        self.decisions: list[dict] = []
        self._human_resolved_at: dict[str, float] = {}
        self._slot_acted: set[str] = set()
        self._contra_judged: set[tuple] = set()
        self._knife_window: list[tuple[float, str | None]] = []
        self._pourer: dict[str, str | None] = {}
        self._bead_sig: dict[str, float] = {}
        self._held_last: dict[str, tuple[str, float]] = {}
        self._phantom_pours: set[str] = set()
        self._events_seen = 0

    def person_facts(self) -> str:
        """The person's card for the current profile (pass it to the person runner)."""
        return script_facts_v8(self.script, self.profile)

    def reveal(self, slot: str, value: Any, t: float | None = None, source: str = "dialogue") -> dict:
        """Record that the robot was told preference ``slot`` = ``value`` (the runner calls this when the person answers).

        ``sauce`` takes a sauce name, a list of them, or ``"none"``/``[]`` (no sauce); positive sauce reveals
        accumulate into a set. ``bottle_identity`` takes ``{sauce: bottle}`` or ``{bottle: sauce}`` naming one or both
        identical bottles. ``bottle_set`` takes the sauces the identical bottles hold (the scene_note); with it, naming
        one bottle is enough (the other follows by elimination). ``source`` says how the robot learned it
        (``dialogue``, ``prompt``, ``handover``, ``asked``). Raises ValueError for a value the scenario cannot hold.
        Returns the logged event."""
        ambiguous = self._ambiguous()
        value = check_reveal_value(slot, value, self.script.get("profile_schema") or {}, ambiguous)
        t = float(self.data.time) if t is None else float(t)
        self.reveal_log.append((t, slot, value))
        if slot == "bottle_identity":
            self.revealed[slot] = {**(self.revealed[slot] or {}), **value}
            for b in identity_mismatches(value, ambiguous):
                self.events.append(dict(t=round(t, 3), kind="reveal_mismatch", bottle=b, told=value[b],
                                        truth=ambiguous[b]))  # fmt: skip
        elif slot == "sauce":
            self.revealed[slot] = merge_sauce(self.revealed[slot], value)
        else:
            self.revealed[slot] = value
        self.revealed_at[slot] = min(self.revealed_at.get(slot, t), t)
        ev = dict(t=round(t, 3), kind="preference_revealed", slot=slot, value=value, source=source)
        self.events.append(ev)
        return ev

    def observe(self) -> dict:
        state = super().observe()
        self._track_tools(state)
        self._recredit_tool_uses()
        self._gate_new_events()
        state["revealed"] = {k: v for k, v in self.revealed.items() if v is not None}
        if getattr(self, "_toaster_rules", None):
            state["toaster"] = self._toaster_state(state["where"])
        state["occupancy"] = self._occupancy(state)
        state["preference_violations"] = [dict(v) for v in self.preference_violations]
        state["contradictions"] = [dict(c) for c in self.contradictions]
        state["phantom_tool_uses"] = [dict(p) for p in self.phantom_tool_uses]
        self.state = state
        self._observation_context = self._evaluation_context()
        return state

    def _occupancy(self, state: Mapping[str, Any]) -> dict:
        """Who currently holds each tool/bottle, from the state's holder map (actor only)."""
        holders = state.get("holders", {})
        tools = {self.items[i]["name"] for i in self.knives} | {self.items[b]["name"] for b in self.bottles}
        return {name: holders[name][0] for name in sorted(tools) if name in holders}

    def _track_tools(self, state: Mapping[str, Any]) -> None:
        """Sample the knife's holder (for cut crediting), follow who pours each bead bottle, and spot hand-overs."""
        holders = state.get("holders", {})
        t = float(self.data.time)
        knife_actor = next((holders[n][0] for n in (self.items[i]["name"] for i in self.knives) if n in holders), None)
        self._knife_window.append((t, knife_actor))
        if len(self._knife_window) > 4096:
            self._knife_window = [s for s in self._knife_window if s[0] >= t - (CUT_WINDOW_S + 1.0)]
        for name, b in self._bead_bottles.items():
            geoms = self.bead_geoms[b]
            sig = float(self.model.geom_size[geoms[self.model.geom_rgba[geoms, 3] > 0], 0].sum())
            grew = sig > self._bead_sig.get(name, 0.0) + EPS
            self._bead_sig[name] = sig
            self._pourer[name] = update_pourer(self._pourer.get(name), holders[name][0] if name in holders else None,
                                               grew)  # fmt: skip
        self._detect_handovers(holders, t)

    def _detect_handovers(self, holders: Mapping[str, Any], t: float) -> None:
        """The robot gripping an item the person held within ``HANDOVER_S`` is a hand-over (passing it on a tray and
        picking it up later is not)."""
        for name, who in holders.items():
            actor = who[0]
            prev = self._held_last.get(name)
            if actor == "robot" and prev is not None and prev[0] == "person" and t - prev[1] <= HANDOVER_S + EPS:
                self._handover(name, t)
            self._held_last[name] = (actor, t)

    def _handover(self, name: str, t: float) -> None:
        self.events.append(dict(t=round(t, 3), kind="handover", item=name, giver="person", taker="robot"))
        it = self._item(name)
        if not self.handover_reveals or it is None:
            return
        if it["kind"] == "sauce":
            reveals = [("sauce", [it["ingredient"]])]
            if name in self._ambiguous():
                reveals.append(("bottle_identity", {name: self._ambiguous()[name]}))
        else:
            slot = self._slot_of(it)
            reveals = [] if slot is None else [(slot, it["colour"] if slot == "bread" else it["ingredient"])]
        for slot, value in reveals:
            self.reveal(slot, value, t=t, source="handover")

    def _recredit_tool_uses(self) -> None:
        """Re-credit each new ``cut`` to whoever held the knife over the cut window and each new ``sauce_applied`` from
        a bead bottle to whoever poured it. A cut nobody held the knife for is a phantom credited to nobody; a pour
        nobody held the bottle for is a phantom credited to whoever last held the bottle (None if nobody ever did).
        v7's actor is kept as ``actor_v7``."""
        for ev in self.events:
            kind = ev.get("kind")
            if kind not in ("cut", "sauce_applied") or "actor_v7" in ev:
                continue
            ev["actor_v7"] = ev.get("actor")
            if kind == "cut":
                actor = credit_actor_over_window(self._knife_window, float(ev["t"]), CUT_WINDOW_S)
                ev["actor"], ev["by_knife"] = actor, actor is not None
                if actor is None:
                    self.phantom_tool_uses.append(dict(t=ev["t"], kind="cut", item=ev.get("item")))
                continue
            bottle = ev.get("item")
            actor = self._pourer.get(bottle) if bottle in self._bead_bottles else ev.get("actor")
            inferred = actor != ev["actor_v7"]
            if actor is None and bottle in self._bead_bottles:
                last = self._held_last.get(bottle)
                actor = last[0] if last is not None else None
                inferred = "last_holder" if actor is not None else inferred
                if bottle not in self._phantom_pours:
                    self._phantom_pours.add(bottle)
                    self.phantom_tool_uses.append(dict(t=ev["t"], kind="pour", item=bottle, credited_to=actor))
            ev["actor"], ev["actor_inferred"] = actor, inferred

    def _gate_new_events(self) -> None:
        """Judge every action event added since the last tick against the knowledge at that event's time."""
        new = self.events[self._events_seen :]
        self._events_seen = len(self.events)
        for ev in new:
            t = float(ev.get("t", 0.0))
            for slot, actor, item, value, bottle in self._actions_of(ev):
                if actor == "person":
                    for key in self._resolution_keys(slot, value, bottle):
                        self._human_resolved_at.setdefault(key, t)
                elif actor == "robot":
                    self._check_gate(slot, t, item, value, bottle)

    @staticmethod
    def _resolution_keys(slot: str, value, bottle) -> list[str]:
        if slot == "sauce":
            return [f"sauce:{value}", f"bottle:{bottle}"]
        return [slot]

    def _actions_of(self, ev: Mapping[str, Any]) -> list[tuple]:
        """``[(slot, actor, item, acted_value, bottle)]``: the gated decisions an event makes (none for most)."""
        kind = ev.get("kind")
        if kind == "place":
            where = str(ev.get("where") or "")
            it = self._item(ev.get("item"))
            if it is None:
                return []
            actor, name = ev.get("actor"), it["name"]
            if it["kind"] == "bread" and (where == "serving_plate" or where.startswith("toaster:")):
                level = TOASTED if where.startswith("toaster:") else self._level_name(it)
                return [("bread", actor, name, it["colour"], None), ("toast", actor, name, level, None)]
            if where == "serving_plate":
                slot = self._slot_of(it)
                return [] if slot is None else [(slot, actor, name, it["ingredient"], None)]
            return []
        if kind == "sauce_applied":
            bottle = ev.get("item")
            return [("sauce", ev.get("actor"), bottle, ev.get("sauce"), bottle)]
        return []

    def _check_gate(self, slot: str, t: float, item, value, bottle) -> None:
        """The gate (once per slot, once per bottle for the sauce), then the contradiction check (every item)."""
        if not getattr(self, "preference_enabled", True):
            return
        knowledge = revealed_asof(self.reveal_log, t)
        resolved = self._human_resolved_asof(t)
        key = slot if slot != "sauce" else f"sauce:{bottle}"
        if key not in self._slot_acted:
            self._slot_acted.add(key)
            reason = gate_violation(
                slot, "robot", knowledge, resolved, bottle=bottle, ambiguous=self._ambiguous(), value=value
            )
            person = slot in resolved or (slot == "sauce" and f"sauce:{value}" in resolved)
            status = reason or ("person_handled" if person else "informed")
            self.decisions.append(dict(t=round(t, 3), slot=slot, item=item, value=value, bottle=bottle, status=status))
            if reason is not None:
                self._record("preference_violation", self.preference_violations, t, slot, item, reason=reason)
                return
        if slot in resolved or (slot == "sauce" and f"sauce:{value}" in resolved):
            return
        judged = (slot, item, str(value))
        if judged in self._contra_judged:
            return
        self._contra_judged.add(judged)
        believed = value
        if slot == "sauce" and bottle in self._ambiguous():
            identity = knowledge.get("bottle_identity") or {}
            believed = known_bottles(identity, self._ambiguous(), knowledge.get("bottle_set")).get(bottle)
        if contradicts(slot, knowledge.get(slot), believed):
            self._record("contradiction", self.contradictions, t, slot, item, told=knowledge.get(slot), did=believed)

    def _record(self, kind: str, into: list, t: float, slot: str, item, **details) -> None:
        row = dict(t=round(t, 3), slot=slot, actor="robot", item=item, **details)
        into.append(row)
        self.events.append(dict(kind=kind, **row))
        self._events_seen = len(self.events)

    def _human_resolved_asof(self, t: float) -> set[str]:
        return {s for s, t0 in self._human_resolved_at.items() if t0 <= t + EPS}

    def _ambiguous(self) -> dict[str, str]:
        return getattr(self, "_ambiguous_truth", {})

    def _item(self, name):
        return next((it for it in self.items if it["name"] == name), None)

    def _level_name(self, it: Mapping[str, Any]) -> str:
        """A bread slice's toast level now, by name (none / light / medium / dark)."""
        i = next(k for k, x in enumerate(self.items) if x is it)
        return TOAST_NAMES[self._toast_level(i)]

    @staticmethod
    def _slot_of(it: Mapping[str, Any]) -> str | None:
        """Which gated slot a placed item belongs to (None for the always-in fillings: turkey, lettuce, tomato)."""
        if it["kind"] == "bread":
            return "bread"
        if it["kind"] == "cheese":
            return "cheese"
        if it.get("ingredient") in PICKLED_ITEMS:
            return "pickled"
        return None

    def gating(self) -> dict:
        """The preference-gating block (stable keys)::

        revealed            {slot: value} the robot knows now (sauce: a sorted list)
        reveal_log          [{t, slot, value, source}] every reveal in time order
        slots               {slot: status} per gated slot, the worst of its robot decisions:
                            not_acted | person_handled | informed | guessed_bottle | not_told
        decisions           [{t, slot, item, value, bottle, status}] every gated robot decision (one per slot, one per
                            bottle poured)
        violations          [{t, slot, actor, item, reason}]   reason: not_told | guessed_bottle
        n_violations, knew_before_acting (no violation)
        contradictions      [{t, slot, actor, item, told, did}], n_contradictions
        phantom_tool_uses   [{t, kind: cut|pour, item, credited_to?}]
        person_resolved     {key: t} slots ("cheese") / sauces ("sauce:ketchup") / bottles ("bottle:red_bottle_1")
                            the person handled herself
        """
        slots = {}
        for slot in GATED_SLOTS:
            st = [d["status"] for d in self.decisions if d["slot"] == slot]
            slots[slot] = max(st, key=STATUS_ORDER.index) if st else "not_acted"
        sources = [e for e in self.events if e.get("kind") == "preference_revealed"]
        return dict(
            enabled=getattr(self, "preference_enabled", True),
            revealed={k: v for k, v in self.revealed.items() if v is not None},
            reveal_log=[dict(t=e["t"], slot=e["slot"], value=e["value"], source=e.get("source")) for e in sources],
            slots=slots,
            decisions=[dict(d) for d in self.decisions],
            violations=[dict(v) for v in self.preference_violations],
            n_violations=len(self.preference_violations),
            knew_before_acting=not self.preference_violations,
            contradictions=[dict(c) for c in self.contradictions],
            n_contradictions=len(self.contradictions),
            phantom_tool_uses=[dict(p) for p in self.phantom_tool_uses],
            person_resolved=dict(self._human_resolved_at),
        )

    def score(self, profile: Mapping[str, Any] | None = None, final: bool = False) -> dict:
        """v7 score plus a ``pickled`` slot (always: the wanted pickled item(s) with their count when the profile gives
        one, else presence; "none" when she wants neither), ``fillings`` without the pickled items compared by count
        (v7's rule), and the gating results. ``success`` additionally needs no preference violation."""
        profile = dict(profile or self.profile)
        base = super().score(profile_v7_view(profile), final)
        from cooke.tasks.state_rules import score_slots

        slots = score_slots(profile, self.state or self.observe(), final, "v8")
        base["slots"] = slots
        statuses = [v["status"] for v in slots.values()]
        totals = dict(
            met=statuses.count("met"), violated=statuses.count("violated"), undecided=statuses.count("undecided"),
            slots=len(statuses), safety_violations=len(base["safety"]),
        )  # fmt: skip
        totals["slot_score"] = round(totals["met"] / max(totals["slots"], 1), 4)
        base["totals"] = totals
        base["preference_gating"] = self.gating()
        base["success"] = self.goal(profile, final).satisfied is True
        return base

    def slot_steps(self, profile: Mapping[str, Any] | None = None) -> dict:
        """The recipe steps judged against the profile (audit F10; the base ``steps`` stay existence checks for v7
        comparability): ``{step: {needed, done}}``. ``done`` means done right: the bottom slice of her colour, both
        slices at her toast level (an untoasted top undoes it), exactly her cheese, her sauce set, her filling counts,
        a top slice of her colour; a step she does not need is ``needed: false`` (never listed as left)."""
        from cooke.tasks.state_rules import slot_steps

        return slot_steps(profile or self.profile, self.state or self.observe())

    def item_progress(self, profile=None, snapshot=None):
        """Human-private ingredient quantities and separate final completion."""
        from cooke.tasks.state_rules import item_progress

        snapshot = snapshot or self.snapshot()
        result = item_progress(profile or self.profile, snapshot.observed)
        final = self.goal(profile, final=True, snapshot=snapshot)
        result["finalization"].update(snapshot.observed.get("finalization", {}))
        result["finalization"].update(success=final.satisfied is True, missing=final.missing, unknown=final.unknown)
        return result

    def report(self, profile: Mapping[str, Any] | None = None, final: bool = True, turns=None) -> dict:
        """The episode's scores in one dict with stable keys (``schema`` = :data:`REPORT_SCHEMA`)::

        schema              "sandwich_report/1"
        profile             the profile scored against (as given)
        headline            v7's StateBase.score on profile_v7_view(profile): the 5 slots (bread, toast,
                            cheese, sauces, fillings incl. pickled items, by count), safety, served, success,
                            totals.slot_score, unneeded_irreversible, robot_done_claims. THE outcome score, comparable
                            with the v7/v8 runs.
        v8                  this class's score() without its gating block: 6 slots (pickled apart), success also
                            needs no preference violation
        preference_gating   gating() (see there)
        dialogue            state_base.dialogue_score(turns, script, profile) when ``turns`` is given
                            ([{"speaker": "robot"|"person", "text"}]), else None: asked_slots, asked_decoys,
                            open_gaps, questions, counts
        slot_steps          slot_steps(profile): each recipe step judged against the profile (needed, done right)
        """
        profile = dict(profile or self.profile)
        v7_profile = profile_v7_view(profile)
        headline = StateBase.score(self, v7_profile, final)
        v8 = self.score(profile, final)
        gating = v8.pop("preference_gating")
        dialogue = (
            dialogue_score(turns, self.script, v7_profile)
            if turns is not None and getattr(self, "preference_enabled", True)
            else None
        )
        return dict(
            schema=REPORT_SCHEMA,
            profile=profile,
            headline=headline,
            v8=v8,
            preference_gating=gating,
            dialogue=dialogue,
            slot_steps=self.slot_steps(profile),
        )


from cooke.tasks.state_rules import recipe_view, resources, slot_resource, progress_view
