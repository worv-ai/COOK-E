"""Approved s'mores motions through the shared HumanTaskExecutor and HumanAgent.

The task owns native heat/support measurements and its Human-only trajectory assistance.
The common executor still owns phase execution, recovery accounting and predicate results.
"""

from types import SimpleNamespace
from copy import deepcopy

import numpy as np

from cooke.human.human_skills import HumanTaskExecutor, SkillError
from .roast_skills import MarshMotionController, MarshMotionExecution, band_for
from .task import SPEC
from .rules import BindingUnavailable

BLOCKER_RESULT_KEYS = ("blocker_role", "blocker_geom", "blocker_geom_name", "blocker_part", "blocker_side")


def structured_blocker_fields(info, now, tolerance_s=.05):
    """Top-level atomic-result fields from the skill's ``obstruction_blocker`` record.

    Only a record written at this failure (same sim time) is surfaced, so an
    earlier recovered refusal never labels a later unrelated failure. The
    reason string itself is never changed.
    """
    blocker = (info or {}).get("obstruction_blocker")
    if not isinstance(blocker, dict) or not blocker.get("blocker_role"):
        return {}
    try:
        if abs(float(blocker.get("t")) - float(now)) > tolerance_s:
            return {}
    except (TypeError, ValueError):
        return {}
    fields = {key: deepcopy(blocker[key]) for key in BLOCKER_RESULT_KEYS if blocker.get(key) is not None}
    fields["blocker_geoms"] = [row["geom"] for row in blocker.get("blockers") or ()
                               if isinstance(row, dict) and row.get("geom") is not None]
    return fields


class PausableMotion(MarshMotionExecution):
    """Human stop preserves its trajectory; physics and heat keep their world clock."""

    def execution_now(self, now):
        return float(now) - getattr(self, "paused_seconds", 0.0)

    def before_physics(self, now, *, paused=False):
        last = getattr(self, "last_world_time", float(now))
        if paused or getattr(self, "was_paused", False):
            self.paused_seconds = getattr(self, "paused_seconds", 0.0) + max(0.0, float(now)-last)
            start = getattr(self.pose, "last_time", None)
            if start is not None and float(now) - self.paused_seconds < start:
                self.paused_seconds = float(now) - start
        self.last_world_time, self.was_paused = float(now), bool(paused)
        clock = self.execution_now(now)
        guard = getattr(self, "product_guard", None)
        if guard is not None:
            guard.tick(now)
        if not paused:
            return super().before_physics(clock)
        self.pose.enforce()
        hold = {}
        self.human.update(hold, execution_time=clock, paused=True)
        self.carry_mounted_payloads()
        self.policy.refresh()
        return hold


class SmoresAdapter:
    def __init__(self, runtime, rules, actor):
        self.runtime, self.rules, self.actor = runtime, rules, actor

    def human_controller(self, *args, **kwargs):
        kwargs["engine"] = self.runtime
        return MarshMotionController(*args, **kwargs)

    def build_scene(self, model, data, engine, fixtures):
        rt = self.runtime
        items = {name: {"kind": "tool" if "skewer" in name else "filling"}
                 for name in rt.manipulable_items()}
        scene = SimpleNamespace(
            model=model, data=data, engine=engine, fixtures=fixtures, items=items,
            actor_label=str(self.actor["id"]), plate=self.actor["side"] + "_supply_board",
            board=self.actor["side"] + "_supply_board", toaster=None, _offers={}, schedule_peers=(),
            reserved_items=(), occupied_resources=(), finger_touch=lambda name: False,
            body=rt.body, centre=rt.pos, in_play=lambda name: name in items)
        return scene

    def configure_human(self, human):
        from .repair import partner_conflict

        def interaction_guard(side, label):
            names = [label]
            rod = next((entry for entry in self.runtime.items.values() if entry["skewer"] == label), None)
            if rod:
                names.append(rod["marshmallow"])
            return partner_conflict(self.runtime, self.actor["id"], names)

        human.interaction_guard = interaction_guard
        human.leg_names = [name for name in human.leg_names if not name.startswith("other__")]
        human.leg_adr = np.array([human.model.joint(name).qposadr[0] for name in human.leg_names], int)
        human.hold_legs = human.data.qpos[human.leg_adr].copy()
        human.integrated_pair_grasp_compliance = (len(self.runtime.actors) == 2
                                                   and self.actor["id"] == "1"
                                                   and self.actor["kind"] == "human")
        human.smores_motion_config = {}
        human.allowed = []
        human._start(float(human.data.time))
        human.set_keep_out(list(self.runtime.package["runtime"].get("keep_out_bodies", ())))
        cfg = self.runtime.package["runtime"].get("keep_out_grill_parts", {})
        if cfg:
            from cooke.human.human_retarget import Box
            from cooke.kitchen.props import geom_points
            boxes = []
            model, data = human.model, human.data
            for part in ("head", "knob"):
                geoms = [g for g in range(model.ngeom) if cfg.get(part)
                         and (model.geom(g).name or "").startswith(self.runtime.prefix + "grill_" + part)
                         and (model.geom_contype[g] or model.geom_conaffinity[g])]
                if geoms:
                    points = geom_points(model, data, geoms)
                    low, high = points.min(0), points.max(0)
                    boxes.append(Box(human.frame.point((low+high)/2), human.frame.rotation(np.eye(3)),
                                     (high-low)/2 + float(cfg.get("margin_m", .01))))
            human.body.ik.obstacles = list(human.body.ik.obstacles) + boxes
            human.base_obstacles = list(human.body.ik.obstacles)
        self.actor["human"] = human
        self.motion = PausableMotion(human, self.actor["contact_policy"],
                                           side=self.actor["side"], owner="smores_" + str(self.actor["id"]))
        self.motion.sides = ("human", "robot")
        from .product_guard import ProductGuard
        actor = self.actor
        self.motion.product_guard = ProductGuard(
            self.runtime, human, self.actor["contact_policy"], actor,
            binding=lambda: self.rules.binding_for_current(actor) if actor.get("current") else None,
            config=self.runtime.package["runtime"].get("human_product_guard"))
        human.smores_product_guard = self.motion.product_guard
        self.skills = SPEC.skills_factory(
            model=human.model, data=human.data, resolved=self.runtime.resolved,
            surface=self.runtime.surface, human=human, runtime=self.runtime,
            band=band_for(self.runtime.resolved, self.actor["side"]), spec=SPEC,
            mirror_models=self.actor.get("mirror_models", ()))
        self.skills.engine = self.rules

    def catalogue(self, scene):
        from cooke.tasks.state_rules import skill_contract

        return {task: skill_contract(task).description for task in self.rules.tasks}

    def held_chain_options(self, actor_id, scene_token):
        from .recovery_motion import held_chain_options
        return held_chain_options(self, actor_id, scene_token)

    def prospective_chain_estimates(self, actor_id, scene_token):
        from .recovery_motion import prospective_chain_estimates
        return prospective_chain_estimates(self, actor_id, scene_token)

    def begin_held_recovery_plan(self, task="ParkHeldSkewer", item=None):
        """Explicit planning request, separate from the observation-only query."""
        from .discard_motion import DiscardMotion
        from .recovery_motion import SmoresRecoveryMotion
        h = self.actor["human"]
        if task not in ("ParkHeldSkewer", "DiscardSkewer"):
            raise ValueError("held putdown adapter does not certify this effect")
        if self.actor.get("current") is not None or h.queue or h.frames:
            return None
        existing = getattr(h, "prepared_recovery_motion", None)
        if existing is not None:
            service = existing.service.controller
            if (existing.task == task and (item is None or existing.item == item)
                    and service.handle is not None
                    and service.observation_matches(service.handle.observation,
                        service.adapter.capture_observation(),
                        service.handle.certificate.route if service.handle.certificate else None)):
                return service.handle
            service.cancel("explicit held-plan request replaced or reobserved")
        info = self.rules.binding(str(self.actor["id"]), task, item=item)
        info = dict(info, actor=str(self.actor["id"]), task=task)
        motion = DiscardMotion(self.skills, info["item"], info)
        motion.hand = h.holding(motion.rod)
        if motion.hand is None:
            return None
        motion.grasp = deepcopy(h.attached[motion.rod])
        motion.saved_tol = getattr(h, "placement_tolerance_m", None)
        motion.saved_retract, motion.saved_hold_stance = h.retract, h.hold_stance
        motion.saved_soft_wrist = getattr(h, "soft_wrist_turns", None)
        motion.scene = motion.measured_scene()
        motion.service = SmoresRecoveryMotion(motion, h)
        h.prepared_recovery_motion = motion
        motion.service.begin()
        return motion.service.controller.handle

    def poll_held_recovery_plan(self, wall_deadline=None):
        motion = getattr(self.actor["human"], "prepared_recovery_motion", None)
        if motion is None:
            return None
        return motion.service.controller.advance(motion.service.controller.handle, wall_deadline)

    def recovery_observation(self):
        """Cheap private lifecycle facts; unknown is explicit, no planning here."""
        service = getattr(self.actor["human"], "recovery_motion_service", None)
        remaining = None
        if service is not None and service.execution_started is not None:
            remaining = max(0., service.handle.budget.execution_s-(float(self.runtime.data.time)-service.execution_started))
        last = next((e for e in reversed(self.runtime.events) if e.get("kind") == "human_recovery_motion"
                     and str(e.get("actor")) == str(self.actor["id"])), None)
        return dict(recovery_route_status=service.state if service else "unknown",
                    last_recovery_result=deepcopy(last),
                    parked_payloads=deepcopy(getattr(self.runtime, "parked_payloads", {})),
                    world_budget_remaining_s=remaining)

    def recovery_route_context(self):
        """Bounded sampled occupied solids for C facts, never a route-clear proof."""
        service = getattr(self.actor["human"], "recovery_motion_service", None)
        motion = getattr(service.adapter, "motion", None) if service is not None else None
        if motion is None or not motion.route:
            return None
        samples = []
        for index, action in enumerate(motion.route[motion.index:], motion.index):
            for pose in action.get("fk_path", ()):
                for local in motion.scene.payload:
                    box = local.at(*pose)
                    samples.append(dict(center_world_m=box.center.tolist(), rotation_world=box.rotation.tolist(),
                                        half_size_m=box.half.tolist(), geom_id=local.geom,
                                        geometry_basis="conservative_payload_obb", segment=index))
                    if len(samples) >= 32:
                        break
                if len(samples) >= 32:
                    break
            if len(samples) >= 32:
                break
        return dict(action=motion.task, target=motion.binding.get("support_identity"),
                    payload_ids=sorted(motion.scene.carried), intended_support_ids=[], sweep_samples=samples,
                    coverage="at most 32 samples; incomplete coverage cannot certify route clear")

    def reverify_effect(self, event, scene_token, generation):
        """Fresh native witness for a real prior event, retaining provenance."""
        original = next((row for row in self.runtime.events if row.get("kind") == "human_recovery_motion"
                         and row.get("event_id") == event.get("event_id")), None)
        keys = ("actor", "item", "attempt_id", "phase", "actual_correction")
        if (original is None or original.get("phase") != "effect_verified"
                or any(original.get(k) != event.get(k) for k in keys)
                or str(original["actor"]) != str(self.actor["id"])):
            return None
        verification = original.get("verification", {})
        if not all(verification.get(k) is True for k in ("motion_ok", "task_satisfied", "history_preserved")):
            return None
        native = None
        remembered = getattr(self, "_native_recovery_witnesses", {}).get(original["event_id"])
        parked = getattr(self.runtime, "parked_payloads", {}).get(original["item"])
        if original.get("actual_correction") == "park" and parked:
            from .repair import parked_support_status
            ok, evidence = parked_support_status(self.runtime, original["item"], self.runtime.attached(), parked["binding"])
            native = dict(task_satisfied=ok, support_valid=ok, history_preserved=evidence["history_preserved"])
        elif remembered is not None:
            ok, evidence = self.runtime.satisfied(remembered["task"], original["item"],
                                                 self.runtime.attached(), remembered["binding"])
            history = remembered["history"]
            native = dict(task_satisfied=bool(ok), support_valid=bool(ok),
                          history_preserved=history is None or self.runtime.sessions.state.get(original["item"]) == history)
        else:
            service = getattr(self.actor["human"], "recovery_motion_service", None)
            if (service is not None and service.state == "done" and service.handle is not None
                    and service.handle.intent.item == original["item"]
                    and service.handle.intent.attempt_id == original.get("attempt_id")):
                native = service.adapter.native_effect()
        if native is None or not all(native.get(k) is True for k in ("task_satisfied", "history_preserved", "support_valid")):
            return None
        return dict(current_scene_token=scene_token, current_generation=generation,
                    source_event_id=original["event_id"], actor=original["actor"], item=original["item"],
                    attempt_id=original.get("attempt_id"), task_satisfied=True, history_preserved=True, support_valid=True)

    def record_recovery_result(self, task, info, ok, evidence):
        """Actual normal recovery effects also have typed native evidence."""
        from .repair import RECOVERY_TASKS
        if task not in RECOVERY_TASKS:
            return
        previous = info.get("last_recovery_result", {})
        if previous.get("original_task") == task and previous.get("phase") == "effect_verified" and ok:
            return
        rt, item = self.runtime, info["item"]
        serial = getattr(self, "_recovery_event_serial", 0)+1
        self._recovery_event_serial = serial
        attempt = info.get("attempt_id", info.get("decision_id"))
        history = info.get("recovery_native_history")
        history_ok = history is None or rt.sessions.state.get(item) == history
        event_id = f"{self.actor['id']}:{item}:{attempt}:native:{serial}"
        event = dict(kind="human_recovery_motion", event_id=event_id, actor=str(self.actor["id"]), item=item,
                     original_task=task, attempt_id=attempt, phase="effect_verified" if ok and history_ok else "failed",
                     scene_token=info.get("decision_scene_token"), snapshot_id=info.get("decision_snapshot_id"),
                     decision_scene_token=info.get("decision_scene_token"), t=float(rt.data.time),
                     issue_code="native_effect" if ok else "native_effect_rejected", cause_evidence=info.get("cause_evidence", {}),
                     actual_correction={"ParkHeldMaterial": "park", "ParkHeldSkewer": "park",
                                        "RecoverReleasedSkewer": "reacquire", "TakeOffSmoresLayer": "lift"}[task] if ok else None,
                     verification=dict(motion_ok=bool(ok), task_satisfied=bool(ok), support_valid=bool(ok),
                                       history_preserved=bool(history_ok)), native_evidence=deepcopy(evidence))
        rt.events.append(event)
        info["last_recovery_result"] = deepcopy(event)
        if ok and history_ok:
            cache = getattr(self, "_native_recovery_witnesses", {})
            cache[event_id] = dict(task=task, binding=deepcopy(info), history=deepcopy(history))
            if len(cache) > 64:
                cache.pop(next(iter(cache)))
            self._native_recovery_witnesses = cache

    def export_recovery_state(self):
        service = getattr(self.actor["human"], "recovery_motion_service", None)
        return dict(schema="smores_recovery/1", parked_payloads=deepcopy(getattr(self.runtime, "parked_payloads", {})),
                    motion=service.export_state() if service else None)

    def restore_recovery_state(self, saved):
        """Metadata restore only. C restores the modules' native world first."""
        if saved.get("schema") != "smores_recovery/1":
            raise ValueError("unknown smores recovery schema")
        self.actor["executor"].clear_recovery_contacts("restoring recovery metadata")
        from .repair import parked_support_status
        parked = {}
        for item, payload in saved.get("parked_payloads", {}).items():
            if item in self.runtime.items and parked_support_status(
                    self.runtime, item, self.runtime.attached(), payload["binding"])[0]:
                parked[item] = deepcopy(payload)
        self.runtime.parked_payloads = parked
        self.actor["human"].recovery_motion_service = None

    def plan(self, task, scene, human, item=None):
        try:
            info = self.rules.binding(scene.actor_label, task, reserved=scene.reserved_items,
                                      occupied=scene.occupied_resources, item=item)
        except BindingUnavailable as exc:
            raise SkillError(str(exc)) from exc
        if item is not None and info["item"] != item:
            raise SkillError("bound target changed since the decision observation")
        atomic = self.rules.ground_task(scene.actor_label, task, info, {})
        info.update(resources=atomic.resources, preconditions=atomic.pre, success_conditions=atomic.success,
                    duration_s=atomic.duration, actor=scene.actor_label)
        if getattr(scene, "commit_plan", False):
            context = self.actor.get("decision_context") or {}
            info.update({key: context[key] for key in ("decision_id", "decision_scene_token", "decision_snapshot_id", "attempt_id")
                         if key in context})
            if task in ("ParkHeldSkewer", "ParkHeldMaterial", "TakeOffSmoresLayer"):
                info["recovery_native_history"] = deepcopy(self.runtime.sessions.state.get(info["item"]))
        key = info["item"]
        physical = self.runtime.items.get(key, {})
        info["manipulated_items"] = [n for n in (physical.get("skewer"), physical.get("marshmallow"),
                                                  info.get("material")) if n]
        skill = self.skills
        for name in human.items:
            if "_skewer_" in name:
                human.grab_points[name] = (
                    lambda name=name: skill.site(name + "_" + skill.grip_site.get(name, "grasp"))
                    + skill.rotation(name)[:, 0] * skill.paddle_shift)
        saved = {name: deepcopy(getattr(skill, name, None)) for name in ("grip_site", "_material_names")}
        try:
            phases = skill.plan(task, key, info)
            if task == "PlaceOnRack" and getattr(human, "integrated_pair_grasp_compliance", False):
                cfg = (self.runtime.package["runtime"].get("skills") or {}).get("pair_rack_grasp_compliance", {})
                if cfg.get("enabled"):
                    for phase in phases:
                        if phase.get("flat_carry_alignment") is not None:
                            phase["flat_carry_alignment"]["retained_grasp_compliance"] = dict(cfg)
            return phases, info
        finally:
            if not getattr(scene, "commit_plan", False):
                for name, value in saved.items():
                    if value is None:
                        skill.__dict__.pop(name, None)
                    else:
                        setattr(skill, name, value)

    def details(self, scene, info, task, phases, **kwargs):
        result = self.rules.plan_details(scene, info, task, phases)
        result["item"] = info["item"]
        for key in ("observed_issue", "intended_effect", "prerequisites"):
            if key in info:
                result[key] = info[key]
        if info.get("plate") is not None:
            result["destination_description"] = self.location(int(info["plate"]))
        elif info.get("park_support"):
            container = ("empty spot on an own-side ingredient mat" if (getattr(self.runtime, "resolved", None) or {}).get(
                "ingredient_mats") else "empty cell in an own-side ingredient dish")
            result["destination_description"] = info.get("park_description", container)
        return result

    def describe_item(self, info, target):
        """What the person calls a binding target in plain words (human_skills._reach_assistance's label; the shared
        scene spec has only kind tool / filling here): a loaded rod's key ("02", "R03") or its skewer -> "marshmallow
        skewer", its marshmallow -> "marshmallow", an assembly slot ("s01") -> the material its task places ("cracker",
        "chocolate"), a material source -> its kind, no target (a held item's destination) -> the destination: the
        plate position or "heater rack". None: not a S'mores binding (the shared label applies)."""
        rt = self.runtime
        rods = {key: it for key, it in rt.items.items()}
        if target in rods or any(target == it["skewer"] for it in rods.values()):
            return "marshmallow skewer"
        if any(target == it["marshmallow"] for it in rods.values()):
            return "marshmallow"
        if target in rt.materials:
            return str(rt.materials[target].get("kind") or "").replace("_", " ") or None
        material = info.get("material")
        if isinstance(target, str) and target.startswith("s") and material in rt.materials:
            return str(rt.materials[material].get("kind") or "").replace("_", " ") or None
        if target is None and info.get("plate") is not None:
            return self.location(int(info["plate"]))
        if target is None and info.get("rack") is not None:
            return "heater rack"
        return None

    def location(self, slot):
        row = self.runtime.assembly_slots
        axis = np.asarray(self.runtime.resolved["grill"]["center_xy_m"], float)
        ordered = sorted(row, key=lambda k: float(np.linalg.norm(np.asarray(row[k]["mount_xyz_m"][:2])-axis)))
        return f"central shared board, position {ordered.index(slot)+1} counting from the overhead heater"


class SmoresTaskExecutor(HumanTaskExecutor):
    """Task bookkeeping around the unchanged common phase/recovery/result path."""

    recovery_pair_lifecycle = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.human.recovery_pair_lifecycle = True

    def clear_recovery_contacts(self, reason="cancelled or reset", *, preserve_prepared=False):
        """Actor-local cleanup; callers may use this before explicit cancellation."""
        from cooke.human.human_recovery_pair_lease import release_human_recovery_pair_lease
        from .motion import clear_smores_motion_helpers

        try:
            self.human.__dict__.pop("_smores_payload_adapter", None)
            release_human_recovery_pair_lease(self.human, reason)
            outer = getattr(self.human, "skill_recovery", None)
            if hasattr(outer, "guard_before_physics"):
                outer.cancel(reason)
            service = getattr(self.human, "recovery_motion_service", None)
            prepared = getattr(self.human, "prepared_recovery_motion", None)
            keep = preserve_prepared and prepared is not None and prepared.service.controller is service
            if service is not None and not keep:
                service.cancel(reason)
            context = getattr(self.human, "putdown_motion_context", None)
            if context is not None:
                self.human.putdown_motion_context = None
                context.cleanup(self.human)
        finally:
            clear_smores_motion_helpers(self.human, reason)

    def _guard_recovery_contacts(self, *, paused=False):
        from cooke.human.human_recovery_pair_lease import RecoveryPairLeaseExpired

        human = self.human
        outer = getattr(human, "skill_recovery", None)
        if hasattr(outer, "guard_before_physics") and not getattr(outer, "completed", False):
            try:
                if paused:
                    outer.cancel("paused before physics; compound continuation cancelled")
                else:
                    outer.guard_before_physics()
            except Exception as exc:
                human.block("Human compound recovery cancelled: "+str(exc), float(self.data.time))
        service = getattr(human, "recovery_motion_service", None)
        if service is not None:
            if paused:
                service.cancel("paused before physics; pending release cancelled")
            elif service.state == "execute":
                result = service.tick()
                if result is not None and result.get("status") != "done":
                    human.block("Human recovery route cancelled: "+str(result), float(self.data.time))
        if human.failed or human.blocked_reason or not (human.queue or human.frames):
            prepared = getattr(human, "prepared_recovery_motion", None)
            if (not human.failed and not human.blocked_reason and not paused and prepared is not None
                    and prepared.service.controller.state in ("plan_normal", "plan_assisted", "ready")):
                return
            self.clear_recovery_contacts("motion stopped before physics")
            return
        lease = getattr(human, "recovery_pair_lease", None)
        original = (getattr(human, "original_action_pair_scope", None) or {}).get("lease")
        leases = [value for value in (lease, original) if value is not None and value.active]
        if original is lease and leases:
            leases.pop()
        if not leases:
            return
        import mujoco

        active = bool(human.queue or human.frames) and not (human.failed or human.blocked_reason or paused)
        for current in leases:
            separated = all(mujoco.mj_geomDistance(self.model, self.data, a, b, .01, None) >= .0001
                            for a, b in current.pairs)
            try:
                current.tick(float(self.data.time), active=active, separated=separated)
            except RecoveryPairLeaseExpired as exc:
                human.block("Human recovery contact lease expired before separation: " + str(exc), float(self.data.time))
            finally:
                if not current.active and getattr(human, "recovery_pair_lease", None) is current:
                    human.recovery_pair_lease = None

    RELEASE_MAX_DROP_M = 0.12

    def release_support(self, label):
        """What lies straight below a held piece, or why it may not be let go there. A piece is let go only where it
        can be picked up again: close above the bare worktop (a cracker or chocolate there is where a worktop park
        leaves one; a rod there is a displaced rod, RecoverReleasedSkewer's case), never over the heater, the rack,
        the shared board, a stack, a mat or supply board of either side, or off the table: he keeps it there.
        Returns (None, rows) when every probe point has the worktop within RELEASE_MAX_DROP_M, else (why, rows)."""
        import mujoco

        model, data, rt = self.model, self.data, self.adapter.runtime
        own = {g for g in self.human.item_geoms.get(label, ())}
        rod = next((it for it in rt.items.values() if it["skewer"] == label), None)
        if rod is not None:
            own |= {g for g in self.human.item_geoms.get(rod["marshmallow"], ())}
        own = np.array(sorted(int(g) for g in own), int)
        if not len(own):
            return "its geometry is unknown", []
        rot = data.geom_xmat[own].reshape(-1, 3, 3)
        centre = data.geom_xpos[own] + np.einsum("nij,nj->ni", rot, model.geom_aabb[own, :3])
        extent = np.einsum("nij,nj->ni", np.abs(rot), model.geom_aabb[own, 3:])
        low = float((centre - extent)[:, 2].min())
        body = int(rt.body(label))
        origin = np.asarray(data.xpos[body], float)
        points = [origin[:2]]
        if rod is not None:
            axis = data.xmat[body].reshape(3, 3)[:, 0]
            reach = 0.45 * float(rt.resolved["skewer"]["length_m"])
            points += [origin[:2] + axis[:2] * reach, origin[:2] - axis[:2] * reach]
        rows, geomid = [], np.zeros(1, np.int32)
        for xy in points:
            start = np.array([xy[0], xy[1], low - 0.002])
            distance = float(mujoco.mj_ray(model, data, start, np.array([0.0, 0.0, -1.0]), None, 1, body, geomid))
            hit = int(geomid[0])
            name = (model.geom(hit).name or "") if hit >= 0 else ""
            owner = (model.body(int(model.geom_bodyid[hit])).name or "") if hit >= 0 else ""
            kind = "worktop" if "preparation_counter" in name or "preparation_counter" in owner else None
            rows.append(dict(xy=[round(float(v), 3) for v in xy], below=owner or name or None,
                             drop_m=None if hit < 0 else round(distance, 3), support=kind))
            if hit < 0:
                return "nothing is below it", rows
            if kind is None:
                return f"it is over {owner or name or 'something that is not the worktop'}", rows
            if distance > self.RELEASE_MAX_DROP_M:
                return f"it is {distance:.2f} m above the {kind}, more than {self.RELEASE_MAX_DROP_M:g} m", rows
        return None, rows

    def release_in_place(self, reason, *, any_support=False):
        """S'mores' rung of the H-R hold ladder (evaluation/own_stall.HoldLadder): the hand opens where it is, with no
        reach to plan, when no job runs and every held piece may be let go there (release_support). The shared
        executor's release_held is not used: it writes Sandwich's scene fields. A rod under the lamp is never let go.
        The runtime re-observes a released rod (displaced: RecoverReleasedSkewer picks it up again). Returns None
        when released, else why not; nothing is changed on a refusal."""
        h, rt = self.human, self.adapter.runtime
        now = float(self.data.time)
        if self.current is not None or h.queue or h.frames:
            return "a job or a motion is still running"
        if not h.attached:
            return "the hands are empty"
        held, evidence = sorted(h.attached), {}
        for label in held:
            key = next((k for k, it in rt.items.items() if it["skewer"] == label), None)
            if key is not None and rt.item_rate(key) > 0:
                return f"{label} is in the heat: it is taken out, never let go there"
            why, rows = self.release_support(label)
            evidence[label] = rows
            if why is not None and not (any_support and key is None):
                return f"{label} is not let go here: {why}"
        self.clear_recovery_contacts("hold released in place")
        actor = str(self.adapter.actor["id"])
        from cooke.human.scripted_human import RETREAT_TIMEOUT_S

        for label in held:
            side = h.attached[label][0]
            h._detach(label)
            if h.body.held.get(side) == label:
                h.body.held[side] = None
                h.body.engaged[side] = None
            h.pending_restore[(side, label)] = now + RETREAT_TIMEOUT_S
            key = next((k for k, it in rt.items.items() if it["skewer"] == label), None)
            if key is not None:
                rt.abort("ReleaseHeld", key, now, dict(actor=actor), "hold released in place (own stall)")
        h.sync_pose()
        rt.events.append(dict(kind="human_hold_released", t=now, actor=actor, items=held, reason=str(reason),
                              support=evidence))
        return None

    def close(self):
        """Restore actor-owned exceptions before world teardown."""
        self.clear_recovery_contacts("executor closed")
        self.human.recovery_pair_lifecycle = False

    def start(self, task, arg=None, *, start_check=None):
        if self.current is None:
            prepared = getattr(self.human, "prepared_recovery_motion", None)
            keep = (prepared is not None and prepared.task == task and arg in (None, prepared.item)
                    and prepared.service.controller.state == "ready")
            self.clear_recovery_contacts("new task or reset", preserve_prepared=keep)
        skill = self.adapter.skills
        retained = {name: deepcopy(getattr(skill, name, None)) for name in ("grip_site", "_material_names")}
        runtime = self.adapter.runtime

        def claim_check(task_, info_):
            reason = start_check(task_, info_) if start_check is not None else None
            if reason:
                return reason
            check = getattr(runtime, "begin_conflicts", None)
            found = check(task_, info_.get("item"), info_) if check is not None else ()
            if found:
                return (f"{task_} cannot start yet: {found[0]['key']} is in use by "
                        f"{', '.join(found[0]['holders'])}; wait until it is free")
            return None

        self.scene.commit_plan = True
        try:
            error = super().start(task, arg, start_check=claim_check)
        except Exception:
            for name, value in retained.items():
                if value is not None:
                    setattr(skill, name, value)
            raise
        finally:
            self.scene.commit_plan = False
        if error:
            for name, value in retained.items():
                if value is None:
                    skill.__dict__.pop(name, None)
                else:
                    setattr(skill, name, value)
            return error
        info = self.current["info"]
        self.adapter.runtime.begin(task, info["item"], float(self.data.time), info)
        self.adapter.actor["current"] = dict(task=task, item=info["item"], binding=info,
                                             start=float(self.data.time), info=info)
        return None

    def update(self, hold_joint_targets, dt, *, execution_time=None, paused=False):
        previous = self.current
        try:
            return self._update_task(hold_joint_targets, dt, execution_time=execution_time, paused=paused)
        except BaseException:
            self.clear_recovery_contacts("executor update raised")
            raise
        finally:
            if self.human.failed or self.human.blocked_reason or (previous is not None and self.current is None):
                self.clear_recovery_contacts("task ended or motion blocked")

    def _update_task(self, hold_joint_targets, dt, *, execution_time=None, paused=False):
        previous = self.current
        clock = self.adapter.motion.execution_now(float(self.data.time))
        result = super().update(hold_joint_targets, dt, execution_time=clock, paused=paused)
        if result is not None and previous is not None:
            if result.get("needs_recovery") and self.current is not None:
                if str(result.get("result", "")).startswith("shared space:"):
                    return result
                from .hr_recovery import cancel_stale_motion
                retained = sorted(self.human.attached)
                self.clear_recovery_contacts("cancel stale motion")
                cancel_stale_motion(self.human, self.adapter.motion, float(self.data.time))
                self.current = None
                result.update(ok=False, motion_ok=False, task_satisfied=False, needs_recovery=False,
                              replan_required=True, retained_grasps=retained,
                              recovery="replan_from_actual_held_state")
            info, task = previous["info"], previous["task"]
            rt = self.adapter.runtime
            evidence = None
            if result["ok"]:
                ok, evidence = rt.satisfied(task, info["item"], rt.attached(), info)
                if not ok:
                    reason = evidence.get("reason") if isinstance(evidence, dict) else None
                    result.update(ok=False, task_satisfied=False, predicate_disagreement=True,
                                  predicate_evidence=evidence,
                                  result=f"shared predicate rejected completed motion: {reason or evidence}")
            if result["ok"]:
                rt.complete(task, info["item"], float(self.data.time), evidence, info)
                self.adapter.record_recovery_result(task, info, True, evidence)
            else:
                for key, value in structured_blocker_fields(info, float(self.data.time)).items():
                    result.setdefault(key, value)
                rt.abort(task, info["item"], float(self.data.time), info, str(result.get("result")))
                self.adapter.record_recovery_result(task, info, False, dict(reason=result.get("result")))
            self.adapter.actor["current"] = None
            self.adapter.actor["observed"].setdefault(task, []).append(float(self.data.time)-previous["t_start"])
        return result

    def before_physics(self, hold, execution_time, **kwargs):
        try:
            self._guard_recovery_contacts(paused=kwargs.get("paused", False))
            super().before_physics(hold, execution_time, **kwargs)
            hold.update(self.adapter.motion.before_physics(execution_time, paused=kwargs.get("paused", False)))
        except BaseException:
            self.clear_recovery_contacts("before_physics raised")
            raise

    def after_physics(self):
        try:
            super().after_physics()
            self.adapter.motion.after_physics()
        except BaseException:
            self.clear_recovery_contacts("after_physics raised")
            raise
