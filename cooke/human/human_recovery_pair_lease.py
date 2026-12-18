"""Short exact-pair Human recovery leases on the world's ContactPolicy.

The caller authorizes the particular pair for one bounded Human motion segment.
This module never replaces a callback, changes a geom mask, moves an object,
or grants a Robot action any additional capability.
"""

from contextlib import contextmanager
import math


class RecoveryPairLeaseExpired(RuntimeError):
    pass


def recovery_pair_excluded(human, first, second):
    """Match the current Human lease in redundant geometry checks only.

    Merely being excluded by another ContactPolicy owner is not recovery
    authorization. Once the lease ends, this view ends with it; nothing is
    cached on the Human or on a scratch checker.
    """
    pair = tuple(sorted((int(first), int(second))))
    view = getattr(human, "_recovery_scratch_pair_view", None)
    if view is not None and pair in view.pairs:
        return True
    scope = getattr(human, "original_action_pair_scope", None) or {}
    for lease in (getattr(human, "recovery_pair_lease", None), scope.get("lease")):
        if (lease is not None and lease.active and pair in lease.pairs
                and pair in lease.policy.exclusions.get(lease.owner, ())):
            return True
    guard = getattr(human, "smores_product_guard", None)
    if guard is not None and guard.covers(*pair):
        return True
    return False


def activate_original_action_pairs(human):
    """Begin the prepared exact-pair lease for one actual held-motion segment."""
    scope = getattr(human, "original_action_pair_scope", None)
    if (not scope or scope["item"] not in human.attached
            or getattr(human, "_smores_payload_scratch_owner", False)):
        return
    violation = scope["guard"]()
    if violation:
        from cooke.human.human_skills import SkillError
        close_original_action_pairs(human, str(violation))
        raise SkillError("original-action pair scope refused: " + str(violation))
    lease = scope.get("lease")
    if lease is None or not lease.active:
        if scope.get("bounded_minor") and not (scope.get("native_preview") or {}).get("complete"):
            from cooke.human.human_skills import SkillError
            raise SkillError("bounded minor relief requires its complete native segment preview")
        scope["serial"] += 1
        lease_type = HumanRecoveryPairLease if scope.get("bounded_minor") else OriginalActionPairLease
        lease = lease_type(scope["policy"], ("original_action", scope["item"], scope["serial"]),
            scope["pairs"], actor=scope["actor"], phase="original_action_movement",
            duration_s=scope.get("duration_s", 2.),
            emit=scope["emit"], guard=scope["guard"])
        scope["lease"] = lease.begin(float(human.data.time), "selected minor blockers; same original action")
    current = getattr(human, "recovery_pair_lease", None)
    if current is None or not current.active:
        human.recovery_pair_lease = lease


def close_original_action_pairs(human, reason, *, clear=True):
    scope = getattr(human, "original_action_pair_scope", None)
    if not scope:
        return
    if clear:
        human.__dict__.pop("original_action_pair_scope", None)
    lease = scope.get("lease")
    if lease is not None:
        try:
            lease.close(reason)
        finally:
            if getattr(human, "recovery_pair_lease", None) is lease:
                human.recovery_pair_lease = None


class ScratchRecoveryPairView:
    """Immutable geometry-only exclusions; never registers a model/callback.

    Callers must supply the measured, authorized pairs for their scratch
    trajectory. Current physical contact and predicted overlap are recorded
    separately. A
    scratch view cannot expand that capability or exclude Robot geometry.
    Native FK geometry still checks every unrelated pair without this view.
    """
    def __init__(self, policy, exact_pairs, observed_pairs):
        pairs = frozenset(tuple(sorted(map(int, p))) for p in exact_pairs)
        observed = frozenset(tuple(sorted(map(int, p))) for p in observed_pairs)
        if (not pairs or any(len(p) != 2 or p[0] == p[1] for p in pairs)
                or not pairs <= observed or pairs & policy.explicit):
            raise ValueError("scratch pair view needs exact observed non-explicit pairs")
        for pair in pairs:
            for geom in pair:
                if not 0 <= geom < policy.model.ngeom:
                    raise ValueError("invalid scratch pair geom")
                body = int(policy.model.geom_bodyid[geom])
                while body:
                    if (policy.model.body(body).name or "").startswith(("yam_", "panda_", "other__")):
                        raise ValueError("peer geometry cannot receive Human pair assistance")
                    body = int(policy.model.body_parentid[body])
        self.pairs = pairs
        self.baseline = frozenset(pair for values in policy.exclusions.values() for pair in values)

    def excludes(self, first, second):
        return tuple(sorted((int(first), int(second)))) in self.pairs | self.baseline


@contextmanager
def scoped_recovery_pairs(human, view):
    """Share an already-authorized exact pair view during a scratch solve.

    The caller owns a complete scratch check; this never disables live
    contacts. Nested previews restore the outer view even on cancellation.
    """
    if not isinstance(view, ScratchRecoveryPairView):
        raise TypeError("scratch recovery scope requires an authorized pair view")
    missing = object()
    previous = getattr(human, "_recovery_scratch_pair_view", missing)
    human._recovery_scratch_pair_view = view
    try:
        yield
    finally:
        if previous is missing:
            human.__dict__.pop("_recovery_scratch_pair_view", None)
        else:
            human._recovery_scratch_pair_view = previous


class HumanRecoveryPairLease:
    def __init__(self, policy, owner, exact_pairs, *, actor, phase, duration_s=2., emit=None,
                 max_displacement_m=None, max_rotation_deg=None, progress_direction=None, guard=None):
        if not actor or not phase or not 0 < duration_s <= 2.:
            raise ValueError("recovery lease needs an actor, phase and duration in (0, 2] sim seconds")
        self.policy = policy
        self.owner = ("human_recovery_pair", str(actor), str(phase), owner)
        self.actor, self.phase = str(actor), str(phase)
        self.pairs = {tuple(sorted(map(int, pair))) for pair in exact_pairs}
        if not self.pairs or any(a == b or a < 0 or b >= policy.model.ngeom for a, b in self.pairs):
            raise ValueError("recovery lease requires finite distinct valid geom pairs")
        if self.pairs & policy.explicit:
            raise ValueError("explicit MJCF contacts cannot be leased")
        if self.owner in policy.exclusions:
            raise ValueError("recovery lease owner is already active")
        self.duration_s, self.emit = float(duration_s), emit
        if max_displacement_m is not None and not 0 < max_displacement_m <= .03:
            raise ValueError("pair assistance displacement must be in (0,30mm]")
        if max_rotation_deg is not None and not 0 < max_rotation_deg <= 15.:
            raise ValueError("pair assistance rotation must be in (0,15deg]")
        if progress_direction is not None:
            progress_direction = tuple(map(float, progress_direction))
            if len(progress_direction) != 3 or not all(math.isfinite(x) for x in progress_direction) or not any(progress_direction):
                raise ValueError("pair assistance needs a finite separating direction")
        self.max_displacement_m, self.max_rotation_deg = max_displacement_m, max_rotation_deg
        self.progress_direction, self.guard = progress_direction, guard
        self.active, self.started = False, None
        self.before = None

    def masks(self):
        model = self.policy.model
        return {str(g): dict(contype=int(model.geom_contype[g]), conaffinity=int(model.geom_conaffinity[g]))
                for g in sorted({g for pair in self.pairs for g in pair})}

    def record(self, event, **detail):
        if self.emit is not None:
            self.emit("human_recovery_pair_lease", event=event, actor=self.actor, phase=self.phase,
                      owner=repr(self.owner), max_displacement_m=self.max_displacement_m,
                      max_rotation_deg=self.max_rotation_deg, progress_direction=self.progress_direction,
                      exact_pairs=[dict(geoms=list(pair), names=[self.policy.model.geom(g).name for g in pair])
                                   for pair in sorted(self.pairs)], **detail)

    def begin(self, now, reason):
        if self.active or self.started is not None:
            raise RuntimeError("a recovery pair lease cannot be restarted")
        self.before = self.masks()
        self.started = float(now)
        self.policy.set_pairs(self.owner, self.pairs)
        self.active = True
        try:
            self.record("begin", sim_time=self.started, expires=self.started+self.duration_s,
                        reason=reason, masks_before=self.before, masks_after=self.masks())
        except BaseException:
            self.policy.release(self.owner)
            self.active = False
            raise
        return self

    def close(self, reason):
        if not self.active:
            return
        try:
            self.policy.release(self.owner)
        finally:
            self.active = False
        self.record("end", reason=reason, masks_before=self.before, masks_after=self.masks())

    def tick(self, now, *, active=True, separated=True):
        """Restore before the next physics step on end/cancel/expiry.

        A late still-intersecting case fails explicitly after restoration;
        callers must stop the motion and report it, never extend the lease.
        """
        if not self.active:
            return False
        if self.guard is not None:
            try:
                violation = self.guard()
            except BaseException:
                self.close("lease bound guard raised before physics")
                raise
            if violation:
                self.close(str(violation))
                raise RecoveryPairLeaseExpired("recovery lease bound violated: "+str(violation))
        if not active:
            self.close("motion ended or cancelled")
        elif float(now)-self.started >= self.duration_s-1e-9:
            self.close("bounded sim-time lease expired")
            if not separated:
                raise RecoveryPairLeaseExpired("recovery pair did not separate within the authorized lease")
        return self.active

    @contextmanager
    def scoped(self, now, reason):
        self.begin(now, reason)
        try:
            yield self
        finally:
            self.close("scope completed or raised")


def release_human_recovery_pair_lease(human, reason):
    lease = getattr(human, "recovery_pair_lease", None)
    if lease is not None:
        try:
            lease.close(reason)
        finally:
            human.recovery_pair_lease = None


class OriginalActionPairLease(HumanRecoveryPairLease):
    """One authored motion segment; restore once a contacted pair separates."""

    def tick(self, now, *, active=True, separated=True):
        self.contacted = getattr(self, "contacted", False) or not separated
        if self.active and self.contacted and separated:
            self.close("original payload separated from selected minor blockers")
        return super().tick(now, active=active, separated=separated)
