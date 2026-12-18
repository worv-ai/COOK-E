"""One mid-task surprise per fruit-skewer episode (the sandwich's cooke_sandwich_surprise, for skewers).

Drawn per episode seed (:func:`draw_surprise`), it fires once at a logged trigger and changes the target the engine
scores against from then on (the person's card gets an UPDATE line):

- ``runs_out``: a fruit her skewers still need runs out ("we're out of strawberries; use melon instead"). The pieces
  still in its bowl are taken off the table (parked far below the floor and frozen; nothing already moved is touched),
  and each piece of it in her target becomes the alternative the person names. The robot can SEE the empty bowl.
- ``change_mind``: she does not want a fruit after all ("she doesn't want banana"): it becomes a must-not and leaves
  her target (a skewer that would drop under 3 pieces gets another fruit in its place instead). The table does not
  change; only the person's card does.

Trigger: :data:`DELAY_S` after the first piece goes onto any skewer (by either partner), else at :data:`FALLBACK_S`.
Only a fruit nobody has acted on can change: not on any skewer yet, not held, not on the saucer and not the fruit of a
skill or robot step running now (``engine.engaged_hook``). The new target must stay finishable by the person alone from
the scene as it is (fruit_skewer.score.V finite). An episode with no such fruit logs ``surprise_skipped``.
"""

from __future__ import annotations

import copy
import random
from typing import Any, Mapping

from cooke.tasks.fruit_skewer.profile import (
    FRUITS,
    PIECES_RANGE,
    banned,
    person_unreachable,
    scene_fruits,
    word,
)

DELAY_S = 5.0
FALLBACK_S = 120.0
PARK_Z = -5.0
KINDS = ("runs_out", "change_mind")


def draw_surprise(seed: int) -> dict:
    rng = random.Random(int(seed) * 104729 + 11)
    kind = rng.choice(KINDS)
    order = list(FRUITS)
    rng.shuffle(order)
    here = set(scene_fruits())
    order = [k for k in order if k in here]
    return dict(kind=kind, order=order, seed=int(seed), fired=False, skipped=None)


class FruitSurprise:
    def __init__(self, plan: Mapping[str, Any]):
        self.plan = dict(plan)
        self.fired_at: float | None = None
        self.change: dict | None = None
        self.parked: list[str] = []

    def due(self, state: Mapping[str, Any]) -> bool:
        t = float(state.get("t", 0.0))
        first = state.get("first_piece_t")
        return (first is not None and t >= float(first) + DELAY_S) or t >= FALLBACK_S

    def tick(self, engine, state: Mapping[str, Any]) -> dict | None:
        if self.fired_at is not None or self.plan.get("skipped") or not self.due(state):
            return None
        t = float(state["t"])
        change = self._choose(engine, state)
        if change is None:
            self.plan["skipped"] = "no fruit left that nobody has acted on (or the change would be unfinishable)"
            ev = dict(t=round(t, 3), kind="surprise_skipped", reason=self.plan["skipped"])
            engine.events.append(ev)
            return ev
        self.fired_at, self.change = t, change
        if change["kind"] == "runs_out":
            self.parked = engine.park_kind(change["fruit"])
        new = change["new_profile"]
        engine.target_history.append(dict(t=round(t, 3), profile=copy.deepcopy(new), why=change["note"]))
        keep = {k: v for k, v in engine.profile.items() if k in ("usual", "differs", "mode", "profile_seed",
                                                                  "profile_id")}  # fmt: skip
        engine.profile.clear()
        engine.profile.update(new)
        engine.profile.update(keep)
        engine.profile["surprise"] = dict(kind=change["kind"], fruit=change["fruit"], alternative=change.get("alt"),
                                          t=round(t, 3), note=change["note"], card_update=change["card_update"],
                                          parked=list(self.parked))  # fmt: skip
        ev = dict(t=round(t, 3), kind="surprise", change=change["kind"], fruit=change["fruit"],
                  alternative=change.get("alt"), note=change["note"], parked=list(self.parked))  # fmt: skip
        engine.events.append(ev)
        return ev

    def _choose(self, engine, state) -> dict | None:
        from cooke.tasks.fruit_skewer import score

        prof = dict(skewers=[list(s) for s in engine.profile["skewers"]], must_not=list(engine.profile["must_not"]))
        on_sticks = {k for sw in state["skewers"].values() for k in sw["stack"]}
        busy = {p["kind"] for p in state["pieces"].values() if p["where"] in ("held_person", "held_robot", "saucer")}
        hook = getattr(engine, "engaged_hook", None)
        if hook is not None:
            try:
                busy |= {str(x) for x in (hook() or ())}
            except Exception:  # noqa: BLE001 - a runner hook never breaks the engine
                pass
        wanted = {k for s in prof["skewers"] for k in s}
        rng = random.Random(self.plan.get("seed", 0) * 31 + 7)
        now = engine.skewer_state()
        here = scene_fruits()
        for fruit in self.plan["order"]:
            if fruit not in wanted or fruit in on_sticks or fruit in busy:
                continue
            new = copy.deepcopy(prof)
            if self.plan["kind"] == "runs_out":
                stock = dict(now.stock)
                stock[fruit] = 0
                alts = [k for k in here if k != fruit and k not in banned(new) and k not in person_unreachable()
                        and stock.get(k, 0) >= sum(s.count(k) + s.count(fruit) for s in new["skewers"])]  # fmt: skip
                if not alts:
                    continue
                alt = rng.choice(sorted(alts))
                new["skewers"] = [[alt if k == fruit else k for k in s] for s in new["skewers"]]
                after = copy.deepcopy(now)
                after.stock = stock
                text = f"We just ran out of {word(fruit)} (its bowl is empty); use {word(alt)} instead"
            else:
                new["must_not"] = sorted({*new["must_not"], fruit})
                alt = None
                for s in new["skewers"]:
                    while fruit in s:
                        j = s.index(fruit)
                        if len(s) > PIECES_RANGE[0]:
                            s.pop(j)
                        else:
                            pool = [
                                k for k in here if k not in banned(new) and k not in s and k not in person_unreachable()
                            ]
                            if not pool:
                                break
                            alt = rng.choice(sorted(pool))
                            s[j] = alt
                after = now
                text = f"The order changed: no {word(fruit)} after all" + (
                    f" ({word(alt)} in its place where a skewer would get too short)" if alt else ""
                )
            if any(fruit in s for s in new["skewers"]):
                continue
            if score.V(after, new, engine.times) == float("inf"):
                continue
            return dict(kind=self.plan["kind"], fruit=fruit, alt=alt, new_profile=new, note=text,
                        card_update=f"UPDATE (just now): {text}. This replaces your card for that fruit. Tell the "
                        "robot when it asks about it, and once, without being asked, if you see it about to use the "
                        "old choice.")  # fmt: skip
        return None


__all__ = ["DELAY_S", "FALLBACK_S", "FruitSurprise", "KINDS", "draw_surprise"]
