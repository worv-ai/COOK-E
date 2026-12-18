"""Continue an original Human action through selected released minor objects.

Only exact collision pairs gain a movement scope. Native success is unchanged.
Legacy explicit clearance helpers remain available but are not auto-scheduled.
"""

from dataclasses import dataclass

import numpy as np

from cooke.human.human_skills import SkillError


@dataclass(frozen=True)
class CollisionBox:
    """Conservative oriented collision bounds in world metres; columns are axes."""

    center: np.ndarray
    half: np.ndarray
    rotation: np.ndarray
    geom: int
    owner: str

    @property
    def bounds(self):
        extent = np.abs(self.rotation) @ self.half
        return self.center - extent, self.center + extent

    def intersects(self, other, margin=0.0):
        """Separating-axis test; bounding boxes never omit primitive/mesh volume."""
        low, high = self.bounds
        a, b = other.bounds
        if np.any(high + margin < a) or np.any(b + margin < low):
            return False
        axes = [*self.rotation.T, *other.rotation.T]
        axes += [np.cross(x, y) for x in self.rotation.T for y in other.rotation.T]
        delta = other.center - self.center
        for axis in axes:
            length = np.linalg.norm(axis)
            if length < 1e-10:
                continue
            axis = axis / length
            radius = np.abs(axis @ self.rotation) @ self.half + np.abs(axis @ other.rotation) @ other.half
            if abs(axis @ delta) > radius + margin:
                return False
        return True

    def sweeps_into(self, displacement, other, margin=0.0):
        """Continuous SAT for a translating box; avoids sampled near-miss inflation."""
        first, last = 0., 1.
        axes = [*self.rotation.T, *other.rotation.T]
        axes += [np.cross(x, y) for x in self.rotation.T for y in other.rotation.T]
        for axis in axes:
            length = np.linalg.norm(axis)
            if length < 1e-10:
                continue
            axis = axis/length
            distance = float(axis @ (self.center-other.center))
            velocity = float(axis @ displacement)
            radius = float(np.abs(axis @ self.rotation) @ self.half + np.abs(axis @ other.rotation) @ other.half + margin)
            if abs(velocity) < 1e-12:
                if abs(distance) > radius:
                    return False
                continue
            a, b = sorted(((-radius-distance)/velocity, (radius-distance)/velocity))
            first, last = max(first, a), min(last, b)
            if first > last:
                return False
        return True


class HumanObstructionRecovery:
    """Continue the original action through qualified minor-object pairs.

    The adapter owns capabilities, intended contact, ownership and the actual
    motion/native support factories. Geometry alone never declares success.
    """

    def __init__(self, adapter, recovery, config):
        self.adapter, self.recovery, self.config = adapter, recovery, config
        self.started = None
        self.cleared = []
        self.active = None
        self.failed = None
        self.wait_signature = None
        self.extraction = None
        self.extracted = []
        self.pending = dict(task=recovery.task, material=recovery.item,
                            plate=recovery.info.get("plate"), state="original")
        recovery.info["pending_original"] = self.pending

    def event(self, branch, **details):
        self.recovery.log(branch, **details)

    def fail(self, reason, **details):
        if hasattr(self.adapter, "human"):
            from .human_recovery_pair_lease import close_original_action_pairs
            close_original_action_pairs(self.adapter.human, reason)
        lease = getattr(self.adapter.human, "recovery_pair_lease", None) if hasattr(self.adapter, "human") else None
        if lease is not None:
            lease.close(reason)
            self.adapter.human.recovery_pair_lease = None
        self.failed = reason
        self.pending.update(state="blocked", reason=reason)
        self.event("obstruction_blocked", reason=reason, **details)
        raise SkillError("physical obstruction: " + reason)

    def budget(self):
        now = float(self.adapter.runtime.data.time)
        if self.started is not None and now - self.started >= self.config["world_time_s"]:
            self.fail("world_time_budget")
        progress = self.recovery.progress
        if progress and progress.status == "exhausted":
            self.fail("active_time_budget")

    def guard(self, stage="pickup"):
        return dict(kind="call", name="inspect physical " + stage,
                    fn=lambda h: self.inspect(h, stage))

    def separate_minor_tangle(self, human, blockers, reason):
        """One exact-pair Phase2 after ordinary useful clearances.

        The adapter may refuse qualification; major fixtures and another
        actor's objects never become movable through this fallback.
        """
        name = self.recovery.item
        if name in self.extracted:
            return False
        factory = getattr(self.adapter, "material_extraction", None)
        extraction = factory(name) if factory else None
        if extraction is None or not set(blockers) & extraction.blockers:
            return False
        if not self.recovery.progress.begin("separate_tangle", reason):
            self.fail("active_time_budget")
        self.active, self.extraction = name, extraction
        self.pending["state"] = "separating_material_tangle"
        self.event("native_material_separation", item=name, blockers=sorted(extraction.blockers),
                   after_clearances=len(self.cleared), normal_first=True)
        human.queue = extraction.phases(self.extraction_finished)
        return True

    def inspect(self, human, stage="pickup"):
        self.budget()
        if self.active:
            return
        available = getattr(self.recovery, "available", lambda item: None)(self.recovery.item)
        conflict = getattr(self.adapter, "original_conflict", lambda: None)()
        if available or conflict:
            self.wait_or_fail(human, self.recovery.item, available or conflict, stage)
            return
        invalid = self.adapter.support_failure()
        if invalid:
            self.fail("support_invalidated", evidence=invalid)
        blockers = self.adapter.blockers(stage)
        if not blockers:
            if self.started is not None:
                self.pending.update(state="continuing", reason=None)
            return
        prepare = getattr(self.adapter, "prepare_original_action_pairs", None)
        if prepare is not None and prepare(blockers):
            if self.started is None:
                self.started = float(self.adapter.runtime.data.time)
            self.pending.update(state="same_original_action", blockers=list(blockers))
            self.event("original_action_collision_scope_prepared", stage=stage, blockers=list(blockers),
                       original=self.recovery.item, clears_blockers=False)
            return
        current_segment = getattr(self.adapter, "defer_to_current_segment", None)
        if current_segment is not None and current_segment(stage, blockers):
            self.event("nominal_obstruction_deferred_to_current_segment", stage=stage, blockers=blockers,
                       final_effect_pending=True, geometry_clear=False)
            return
        structured = {}
        describe = getattr(self.adapter, "describe_blockers", None)
        if describe is not None:
            try:
                structured = dict(describe(blockers, stage=stage) or {})
            except Exception as exc:
                structured = dict(blocker_role="unknown", descriptor_error=type(exc).__name__+": "+str(exc))
        if structured:
            self.pending.update({key: structured[key] for key in ("blocker_role", "blocker_geom") if key in structured})
        self.fail("protected_or_owned_obstruction", blockers=blockers,
                  **{key: value for key, value in structured.items() if key not in ("reason", "blockers", "branch", "t")},
                  **({"blocker_details": structured["blockers"]} if "blockers" in structured else {}))

    def wait_or_fail(self, human, item, reason, stage):
        signature = (item, reason)
        if self.wait_signature == signature or not self.adapter.is_partner_reason(reason):
            self.fail(reason, blocker=item)
        self.wait_signature = signature
        if self.started is None:
            self.started = float(self.adapter.runtime.data.time)
        self.recovery.progress.begin("wait_for_partner", reason)
        self.event("obstruction_wait", blocker=item, reason=reason)
        def released(h):
            if item == self.recovery.item:
                available = getattr(self.recovery, "available", lambda n: None)(item)
                return not available and not getattr(self.adapter, "original_conflict", lambda: None)()
            return not self.adapter.unavailable(item)
        human.queue[:0] = [dict(kind="hold", name="bounded wait for obstruction owner", activity="wait",
                               until=released, timeout=self.config["partner_wait_s"], required=False), self.guard(stage)]

    def park_original(self, human):
        self.budget()
        if human.attached:
            if set(human.attached) != {self.recovery.item}:
                self.fail("incompatible_held_payload", held=sorted(human.attached))
            phases = self.adapter.parking_phases(self.recovery.item)
            self.event("park_original", item=self.recovery.item)
            human.queue[:0] = [*phases, dict(kind="call", fn=lambda h: self.clear(h))]
        else:
            self.clear(human)

    def clear(self, human):
        self.budget()
        if human.attached:
            self.fail("hand_not_free_after_parking", held=sorted(human.attached))
        blocker = self.active
        reason = self.adapter.unavailable(blocker)
        if reason:
            self.fail(reason, blocker=blocker)
        if blocker not in self.adapter.exposed_candidates([blocker], min(1, self.config["dependency_depth"])):
            self.fail("blocker_no_longer_exposed", blocker=blocker)
        self.pending["state"] = "clearing"
        self.event("clear_obstruction", item=blocker, original=self.recovery.item)
        self.recovery.info.get("all_bystanders", {}).pop(blocker, None)
        self.recovery.info.setdefault("recovery_moved_items", []).append(blocker)
        human.queue[:0] = [*self.adapter.clearance_phases(blocker),
                           dict(kind="call", fn=lambda h: self.cleared_one(h))]

    def cleared_one(self, human):
        self.budget()
        blocker = self.active
        if human.attached:
            self.fail("blocker_not_released", blocker=blocker)
        self.cleared.append(blocker)
        self.adapter.moved_bookkeeping(blocker)
        if "all_bystanders" in self.recovery.info:
            rt = self.adapter.runtime
            self.recovery.info["all_bystanders"][blocker] = (
                rt.pos(blocker), rt.data.xmat[rt.body(blocker)].reshape(3, 3)[:, 2].copy())
        self.event("obstruction_parked", item=blocker, position=self.adapter.runtime.pos(blocker).tolist(),
                   recovery_s=float(self.adapter.runtime.data.time)-self.started)
        self.active = None
        self.extraction = None
        self.pending["state"] = "continuing"
        human.queue = [self.guard(), *self.recovery.make_phases()]

    def extraction_finished(self, human):
        item = self.active
        self.extracted.append(item)
        self.event("material_tangle_separated", item=item, fallback=self.extraction.fallback_used,
                   recovery_s=float(self.adapter.runtime.data.time)-self.started)
        self.active = self.extraction = None
        self.pending["state"] = "continuing"
        human.queue = [self.guard(), *self.recovery.make_held_phases()]

    def retry(self, human, reason, now):
        """A refused original action is reported; never start blocker clearance."""
        return False
