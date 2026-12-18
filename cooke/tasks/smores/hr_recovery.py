"""Fail interrupted placement honestly and replan from the measured grasp.

This module changes execution bookkeeping only. Native contacts, poses, grasp
transforms, mounting constraints and thermal history remain owned by physics.
"""

from __future__ import annotations

SUPPORT_ROLES = {
    "PlaceChocolate": ("bottom",),
    "AssembleSkewer": ("bottom", "chocolate"),
    "PlaceTopCracker": ("bottom", "chocolate", "skewer"),
}
PLACEMENTS = frozenset(("PlaceBottomCracker", *SUPPORT_ROLES))


def capture_support(runtime, task, binding):
    """Freeze upstream identities at admission, before queuing any motion."""
    roles = SUPPORT_ROLES.get(task, ())
    if roles:
        slot = int(binding["plate"])
        binding["support_expectation"] = {role: runtime.sandwiches[slot][role] for role in roles}
    return binding


def support_invalidation(runtime, task, item, binding, attached=None):
    """Return a failure record when the admitted native support chain is lost."""
    roles = SUPPORT_ROLES.get(task, ())
    if not roles:
        return None
    slot = int(binding["plate"])
    current = runtime.sandwiches[slot]
    expected = binding.get("support_expectation", {role: current[role] for role in roles})
    changes = {
        role: dict(expected=expected.get(role), observed=current.get(role))
        for role in roles
        if expected.get(role) is None or current.get(role) != expected.get(role)
    }
    facts = runtime.sandwich_facts(slot, attached)
    required = {"bottom": "bottom", "chocolate": "chocolate", "skewer": "marsh"}
    missing = [required[role] for role in roles if not facts["checks"].get(required[role], False)]
    if task == "PlaceTopCracker":
        for check in ("mounted", "rod_released", "rod_stable", "mounted_geometry", "axis_horizontal", "slot_xy"):
            if not facts["checks"].get(check, False):
                missing.append(check)
    if not changes and not missing:
        return None
    return dict(
        satisfied=False,
        reason="support_invalidated",
        task=task,
        item=item,
        plate=slot,
        expected_support=dict(expected),
        observed_support={role: current.get(role) for role in roles},
        identity_changes=changes,
        missing_native_checks=missing,
        native_checks=dict(facts["checks"]),
    )


SUPPORT_SETTLE_WAIT_S = 1.5
SETTLE_ONLY_CHECKS = ("bottom", "chocolate", "marsh", "rod_stable")


def support_settle_only(runtime, invalid, attached=None):
    """True when ``invalid`` fails only because a receiving layer has not finished settling.

    The admitted identities must be unchanged and every missing native check
    must be a placement whose sole failing condition is the native 0.5 s
    stability window (``still_moving``: released, natively supported, broad
    face valid) or the rod's own stability window. Any other reason (position,
    contact, ownership, face, mounting) is not a settling case.
    """
    if not invalid or invalid.get("identity_changes"):
        return False
    missing = list(invalid.get("missing_native_checks") or ())
    if not missing or any(check not in SETTLE_ONLY_CHECKS for check in missing):
        return False
    evidence = runtime.sandwich_facts(int(invalid["plate"]), attached).get("evidence", {})
    return all(check == "rod_stable" or (evidence.get(check) or {}).get("reason") == "still_moving"
               for check in missing)


def support_settle_targets(runtime, invalid):
    """Object names behind the missing settle checks (for the event record)."""
    entry = runtime.sandwiches[int(invalid["plate"])]
    out = {}
    for check in invalid.get("missing_native_checks") or ():
        if check in ("bottom", "chocolate"):
            out[check] = entry.get(check)
        elif check in ("marsh", "rod_stable") and entry.get("skewer"):
            out[check] = runtime.items[entry["skewer"]]["marshmallow" if check == "marsh" else "skewer"]
    return out


def support_settle_phases(skills, task, item, binding, invalid, resume, source):
    """Hold the hands while a briefly disturbed receiving support settles, then resume.

    Physics keeps running during the hold (the Human is idle at its current
    pose). The hold ends as soon as the support chain is natively valid again,
    when the failure stops being a settling-only case, or after
    ``support_settle_wait_s``. ``resume(h, final_invalid)`` then runs the
    original check, which still fails exactly as before when the support did
    not recover. Event ``human_support_settle_wait`` records targets, waited
    time, result and goal_credit=False.
    """
    rt = skills.runtime
    cfg = rt.package["runtime"].get("skills") or {}
    limit = float(cfg.get("support_settle_wait_s", SUPPORT_SETTLE_WAIT_S))
    began = float(skills.data.time)
    row = dict(kind="human_support_settle_wait", task=task, item=item, plate=int(invalid["plate"]),
               actor=str(binding.get("actor", "0")), source=source, t=began, max_wait_s=limit,
               targets=support_settle_targets(rt, invalid),
               missing_native_checks=list(invalid.get("missing_native_checks") or ()), goal_credit=False)

    def recovered(h):
        current = support_invalidation(rt, task, item, binding)
        return current is None or not support_settle_only(rt, current)

    def finish(h):
        final = support_invalidation(rt, task, item, binding)
        result = ("settled" if final is None else
                  "timed_out_still_moving" if support_settle_only(rt, final) else "other_failure")
        rt.events.append(dict(row, waited_s=float(skills.data.time) - began, result=result,
                              t_end=float(skills.data.time),
                              final_missing_native_checks=list((final or {}).get("missing_native_checks") or ())))
        resume(h, final)

    hold = dict(kind="hold", name="let the receiving support settle", activity="wait", until=recovered,
                timeout=limit)
    return [hold, skills.call(finish)]


def cancel_stale_motion(human, motion, now):
    """Cancel future releases and poses while preserving every actual grasp.

    Do not reset either the pause clock or the native pose. The trajectory's
    next target is the current measured human pose, so resumed playback cannot
    apply the canceled frame after a checkpoint or a stopped interval.
    """
    human.__dict__.pop("_smores_payload_adapter", None)
    human.queue, human.frames, human.events = [], [], []
    human.release_checks.clear()
    if human.natural is not None:
        human.natural.pending = human.natural.playing = None
    human.reset_motion_constraints()
    human.allowed, human.force_side, human.motion_contacts = [], None, None
    human.failed = human.blocked_reason = human.reach_failure = human.recovery_error = None
    human.skill_recovery = None
    human.retract = True
    human.placement_tolerance_m = None
    human._forced_goal, human._forced_armed = None, False
    for side in "lr":
        human.body.held[side] = next((name for name, grasp in human.attached.items() if grasp[0] == side), None)
        if human.body.held[side] is None:
            human.body.engaged[side] = None
    human.sync_pose()
    if human.natural is not None:
        for side in "lr":
            item = human.body.held[side]
            if item is not None:
                human.natural.adopt_grasp(side, item)
    human.from_target = human.target.copy()
    human.state, human.phase_name, human.next_ask = "done", "support invalidated; awaiting a new plan", float("inf")
    execution_now = motion.execution_now(now)
    human.play_t0, human.k_frame = execution_now, 0
    targets = human.preview(execution_now)
    motion.pose.previous = dict(targets)
    motion.pose.last_time = execution_now
    motion.pose.prepare(targets, execution_now)
    motion.policy.refresh()


