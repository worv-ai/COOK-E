"""Access to the partner's raw supply (H+R and H+H).

The only restriction: a Human does not take RAW materials from the partner's own supply for first-stage work (a
loaded skewer from the partner's stand, crackers or chocolate still in the partner's mat/supply) unless the partner
has an open explicit request asking for that kind of item or help. Everything else on shared work is open to either
person: removing a marshmallow the partner put on the heater, assembling with it, and fixing, realigning or
recovering items the partner (Human or Robot) misplaced or dropped. The grant is read from the partner request
tracker's own ``human_partner_request`` events (scripts/run/smores/human_requests.py), so it needs no runner
wiring: communication OFF emits no request events and the partner's supply stays closed. (TakeLoadedSkewer is
authored for the actor's own stand only, so a partner's raw skewer is never offered.)

Ownership comes from the item's side (skewer item ``side``, material ``source_side``); never from identifiers.
H+H: the same rule applies between two Humans; the authored H+H policy has no dialogue, so each person takes raw
materials only from its own side but shares every later step.
"""

import re

ACTIVE = ("open", "answered")
INTENT_KINDS = dict(toast=("skewer",), retrieve=("skewer",), transfer=("skewer",), discard=("skewer",),
                    bottom_cracker=("cracker",), top_cracker=("cracker",), chocolate=("chocolate",))
KIND_WORDS = dict(skewer=re.compile(r"\b(?:skewers?|marshmallows?|rods?)\b", re.I),
                  cracker=re.compile(r"\bcrackers?\b", re.I),
                  chocolate=re.compile(r"\bchocolates?\b", re.I))


def request_kinds(intents, text):
    kinds = set()
    for intent in intents or ():
        kinds.update(INTENT_KINDS.get(intent, ()))
    if not kinds or "unknown" in (intents or ()):
        kinds.update(kind for kind, pattern in KIND_WORDS.items() if pattern.search(str(text or "")))
    return kinds


def granted_kinds(events, cache=None):
    """Kinds named by currently active Robot requests, from the tracker's request events (append-only list).

    ``cache`` (a dict kept by the caller) makes repeated calls incremental."""
    cache = cache if cache is not None else {}
    start = cache.get("index", 0)
    if start > len(events):
        cache.clear()
        start = 0
    rows = cache.setdefault("requests", {})
    for event in events[start:]:
        if not isinstance(event, dict) or event.get("kind") != "human_partner_request":
            continue
        row = rows.setdefault(event.get("request_id"), dict(intents=(), text=""))
        row["status"] = event.get("status")
        if event.get("phase") == "open" or not row["intents"]:
            row["intents"] = tuple(event.get("intents") or ())
            row["text"] = event.get("clause") or event.get("text") or row["text"]
    cache["index"] = len(events)
    kinds = set()
    for row in rows.values():
        if row.get("status") in ACTIVE:
            kinds |= request_kinds(row["intents"], row["text"])
    return kinds


def robot_side(rt, side):
    """``side`` is a band of this runtime that no Human actor plays (the Robot in H+R)."""
    if side is None:
        return False
    return not any(str(actor.get("side", "human")) == str(side) and actor.get("kind", "human") == "human"
                   for actor in (getattr(rt, "actors", None) or ()))


def withheld(rt, actor_side, owner, kind):
    """True when a Human on ``actor_side`` may not take a raw ``kind`` from the supply of the partner ``owner``."""
    if owner is None or actor_side is None or str(owner) == str(actor_side):
        return False
    allowed = dict((getattr(rt, "package", None) or {}).get("runtime", {}).get("human_partner_supply") or {})
    if allowed.get(kind) is True:
        return False
    cache = rt.__dict__.setdefault("_partner_help_cache", {})
    return kind not in granted_kinds(getattr(rt, "events", None) or [], cache)
