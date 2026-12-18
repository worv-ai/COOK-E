"""Layer ownership from observed holds and releases, not ingredient supply tags.

This is an offline attribution audit, not a robot task assignment. Repositioning
the same layer on the same physical base preserves its original placer. Logical
canape IDs can be rebound by the engine and are not physical identities.
"""

from collections import defaultdict


def slots(sample):
    return ((sample.get("state") or {}).get("canape") or {}).get("slots") or {}


def holder(sample, piece):
    value = ((sample.get("state") or {}).get("holders") or {}).get(piece)
    return value[0] if value else None


def location(sample, piece):
    matches = [(row.get("plate"), row.get("base")) for row in slots(sample).values()
               if piece == row.get("base") or piece in (row.get("members") or [])]
    return matches[0] if len(matches) == 1 else None


def layer_provenance(engine, actor_names=None, settle_s=3.0):
    """Audit the final layers; unknown stays unknown, with release evidence.

    Settling uses time-weighted membership (engine sampling need not be uniform).
    Direct handoffs and held-at-end pieces are never counted as releases.
    """
    if not engine:
        return {}
    if settle_s <= 0:
        raise ValueError("settle_s must be positive")
    times = [float(row["t"]) for row in engine]
    if any(b < a for a, b in zip(times, times[1:])):
        raise ValueError("provenance requires increasing engine times")
    engine = list({float(row["t"]): row for row in engine}.values())
    times = [float(row["t"]) for row in engine]
    names = actor_names or {}
    pieces = sorted({piece for row in slots(engine[-1]).values()
                     for piece in [row.get("base"), *(row.get("members") or [])] if piece})

    def settled(piece, start, finish):
        weights = defaultdict(float)
        for i in range(len(engine) - 1):
            duration = min(times[i + 1], finish) - max(times[i], start)
            if duration > 0 and holder(engine[i], piece) is None:
                weights[location(engine[i], piece)] += duration
        if not weights:
            return None, False
        maximum = max(weights.values())
        winners = [where for where, duration in weights.items() if abs(duration - maximum) < 1e-8]
        return (winners[0], True) if len(winners) == 1 else (None, False)

    def delayed_base_home(piece, release, next_hold, home):
        """Confirm a base released onto its plate before recipe binding catches up.

        The first binding must occur within the original settling window, then
        persist for a full window. Every intervening observation must put the
        unheld base on that same plate. This cannot infer a topping's support
        from a coarse plate location, bridge another grasp, or credit a piece
        that only arrives later from elsewhere.
        """
        if home is None or piece != home[1]:
            return None
        arrival = None
        for i, sample in enumerate(engine):
            if times[i] < release or times[i] > next_hold:
                continue
            if arrival is not None and times[i] >= arrival + settle_s:
                return dict(first_membership_s=arrival, confirmed_until_s=arrival + settle_s,
                            rule="same_plate_unheld_base_then_continuous_recipe_membership")
            if holder(sample, piece) is not None:
                return None
            where = ((sample.get("state") or {}).get("where") or {}).get(piece)
            if where != "plate:" + home[0]:
                return None
            matches = [(row.get("plate"), row.get("base")) for row in slots(sample).values()
                       if piece == row.get("base") or piece in (row.get("members") or [])]
            if len(matches) > 1 or (matches and matches[0] != home):
                return None
            if arrival is None:
                if times[i] > release + settle_s:
                    return None
                if matches:
                    arrival = times[i]
            elif not matches:
                return None
        return None

    result = {}
    for piece in pieces:
        home = location(engine[-1], piece)
        holds = []
        for i, sample in enumerate(engine):
            actor = holder(sample, piece)
            if actor is None:
                continue
            if holds and holds[-1][0] == actor and holds[-1][2] == i - 1:
                holds[-1][2] = i
            else:
                holds.append([actor, i, i])
        placer, adjustments, evidence = None, [], []
        for j, (actor, first, last) in enumerate(holds):
            if last + 1 == len(engine) or holder(engine[last + 1], piece) is not None:
                evidence.append(dict(actor=names.get(actor, actor), held_from_s=times[first],
                                     release_s=None, classification="held or direct handoff"))
                continue
            release = times[last + 1]
            next_hold = times[holds[j + 1][1]] if j + 1 < len(holds) else times[-1]
            before, before_known = settled(piece, times[first] - settle_s, times[first])
            after, after_known = settled(piece, release, min(release + settle_s, next_hold))
            delayed = (delayed_base_home(piece, release, next_hold, home)
                       if after_known and after is None else None)
            if delayed is not None:
                after = home
            who = names.get(actor, actor)
            if not after_known:
                classification = "ambiguous settling"
                placer, adjustments = None, []
            elif after != home:
                classification = "released elsewhere"
                placer, adjustments = None, []
            elif before_known and before == home:
                classification = "adjustment"
                adjustments.append(who)
            else:
                classification = "placement"
                placer, adjustments = who, []
            evidence.append(dict(actor=who, held_from_s=times[first], release_s=release,
                                 before=before, before_known=before_known, after=after,
                                 after_known=after_known, classification=classification,
                                 delayed_base_membership=delayed))
        if holder(engine[-1], piece) is not None or home is None:
            placer = None
        result[piece] = dict(placed_by=placer or "unknown", adjusted_by=sorted(set(adjustments)),
                             physical_home=home, evidence=evidence,
                             source="State Engine holders and settled physical-base membership",
                             limitation="Sampled observations; unobserved holds/releases cannot be attributed")
    return result
