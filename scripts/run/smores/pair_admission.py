"""Observed held-chain priority for the task-authored Human pair policy.

Keep every existing collision/resource exclusion. Do not start new board work
that would close every currently free receiving base to an already retrieved
valid rod; a running peer atomic is never interrupted or completed early.
"""


def retrieved_peer_conflict(context, actor, task, info, plans):
    rt, rules = context.runtime, context.rules
    cfg = rules.policy_cfg.get("pair_retrieved_peer_first", {})
    if (not cfg.get("enabled", False) or len(context.actors) != 2
            or any(a.get("kind") != "human" for a in context.actors)
            or task not in cfg.get("tasks", ()) or info.get("plate") is None
            or actor["human"].attached):
        return None
    candidate_keys = set(rules.slot_resources(int(info["plate"])))
    for peer in context.actors:
        if peer["id"] == actor["id"] or peer.get("paused", False):
            continue
        current = peer.get("current")
        if current is not None and current["task"] != "RemoveFromRack":
            continue
        if getattr(peer["human"], "failed", None) is not None:
            continue
        key = rules.holding(str(peer["id"]))
        if key is None:
            continue
        phase = rt.items[key]["phase"]
        if not (phase == "held_removed" or (phase == "removing" and current is not None)):
            continue
        if current is None:
            assembly = plans.get(str(peer["id"]), {}).get("AssembleSkewer")
            if not assembly or assembly.get("item") != key:
                continue
        if not rt.roast_ok(key):
            continue
        native_ok, native = rt.satisfied("RemoveFromRack", key, set(peer["human"].attached), {})
        if not native_ok:
            continue
        occupied = {resource for lease in rt.claims.leases.values() for resource in lease.keys
                    if lease.owner != f"actor:{peer['id']}"}
        ready = {int(slot): set(rules.slot_resources(int(slot))) for slot in rules.ready_bases()}
        ready = {slot: keys for slot, keys in ready.items() if not keys & occupied}
        if not ready or any(not keys & candidate_keys for keys in ready.values()):
            continue
        return dict(actor=str(actor["id"]), peer=str(peer["id"]), item=key, peer_phase=phase,
                    candidate_task=task, candidate_plate=int(info["plate"]),
                    ready_bases=sorted(ready),
                    conflicts={str(slot): sorted(keys & candidate_keys) for slot, keys in ready.items()},
                    roast_ok_at_exit=True,
                    native={name: native.get(name) for name in ("skewer_held", "off_rack", "heated", "fallen")},
                    reason="new board work would block every free base of an already retrieved valid rod")
    return None
