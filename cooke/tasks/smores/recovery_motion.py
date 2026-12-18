"""Task adapter around existing native putdown previews and support witnesses.

Public Park may choose a free holder after normal putdown admission fails.
This is a terminal hands-free Park, never Discard or an automatic regrasp.
"""
from copy import deepcopy
from hashlib import sha256
from itertools import islice
import json
from time import monotonic

import numpy as np

from cooke.human.human_recovery_motion import HumanRecoveryMotion, PlanningBudget, RecoveryIntent
from cooke.human.human_skills import SkillError


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, set)):
        return [_plain(v) for v in value]
    return value


def digest(value):
    return sha256(json.dumps(_plain(value), sort_keys=True, default=str).encode()).hexdigest()


def pose_defects(runtime, attached=None):
    """Use C's pure measurement contract; absence is unknown, never healthy."""
    cfg = (getattr(runtime, "package", {}) or {}).get("runtime", {}).get("assembly", {}).get("broad_face", {})
    if not cfg.get("enabled", False):
        return None, []
    try:
        from .pose_contract import build_pose_snapshot, material_defects
    except ImportError:
        return None, []
    held = runtime.attached() if attached is None else attached
    token = digest((float(runtime.data.time), runtime.data.qpos, runtime.data.eq_active, sorted(held)))
    cached = getattr(runtime, "_recovery_pose_observation", None)
    if cached is not None and cached[0] == token:
        return cached[1], cached[2]
    snapshot = build_pose_snapshot(runtime, held)
    defects = material_defects(snapshot)
    runtime._recovery_pose_observation = token, snapshot, defects
    return snapshot, defects


def defective_materials(runtime, attached=None):
    snapshot, defects = pose_defects(runtime, attached)
    result = {}
    for defect in defects:
        if defect.get("kind") not in ("unsupported_face", "off_board", "food_overlap",
                                       "layer_not_flat", "receiving_support_invalid"):
            continue
        for name in defect.get("object_ids", defect.get("objects", ())):
            if name in runtime.materials:
                result[name] = dict(defect, snapshot_id=snapshot.get("snapshot_id"))
    return result


def released_minor_names(motion, geom):
    """Identify one cold released movable payload; fixtures and peers fail closed."""
    import mujoco
    from .repair import partner_conflict
    rt, model = motion.s.runtime, motion.s.model
    body = int(model.geom_bodyid[geom])
    joint = int(model.body_jntadr[body])
    if joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
        return ()
    names = ()
    for name in rt.materials:
        if rt.body(name) == body:
            if (rt.material_measure(name).hot or name in rt.material_used or rt.in_assembly(name)):
                return ()
            names = (name,)
            break
    if not names:
        for key, item in rt.items.items():
            members = (item["skewer"], item["marshmallow"])
            if body not in {rt.body(name) for name in members}:
                continue
            facts = rt.facts(key, rt.attached())
            if (facts["heated"] or any(facts["rack_contacts"])
                    or any(entry.get("skewer") == key for entry in rt.sandwiches.values())):
                return ()
            names = members
            break
    if (not names or set(names) & (set(rt.attached()) | motion.scene.carried)
            or partner_conflict(rt, motion.binding["actor"], names)
            or any(not np.isfinite(rt.speed(name)) or rt.speed(name) >= .05 for name in names)):
        return ()
    return names


HOLDER_FIRST_PREVIEWS = 3


class SmoresRecoveryMotion:
    def __init__(self, motion, human):
        self.motion, self.human = motion, human
        self.runtime = motion.s.runtime
        self.controller = HumanRecoveryMotion(self)
        self.selected = motion
        self.history = deepcopy(self.runtime.sessions.state[motion.item])
        self.terminal = {k: deepcopy(self.runtime.items[motion.item].get(k)) for k in ("outcome", "failure")}
        self.start_mounted = bool(self.runtime.facts(motion.item, self.runtime.attached())["mounted"])
        self.support = None
        self.cancelled = False
        self.event_namespace = digest((motion.item, motion.task, float(self.runtime.data.time),
                                       len(self.runtime.events)))[:16]

    def begin(self):
        m = self.motion
        cfg = self.runtime.package["runtime"].get("human_recovery_motion", {})
        budget = PlanningBudget(**{k: cfg[k] for k in ("normal_previews", "assisted_previews", "candidates",
                                                     "wall_s", "execution_s") if k in cfg})
        intent = RecoveryIntent(m.binding.get("original_task", m.task), m.item, str(m.binding["actor"]),
                                "park" if m.task == "ParkHeldSkewer" else "discard",
                                deepcopy(m.binding.get("cause_evidence", {})),
                                m.binding.get("attempt_id", m.binding.get("decision_id")))
        self.human.recovery_motion_service = self.controller
        self.controller.begin(intent, budget=budget)

    def world_time(self):
        return float(self.runtime.data.time)

    def capture_observation(self):
        m, h, rt = self.motion, self.human, self.runtime
        import mujoco
        policy = getattr(mujoco.get_mjcb_contactfilter(), "__self__", None)
        relevant = set(m.binding.get("resources", ())) | set(m.scene.carried)
        relevant.update("material/"+name for name in m.scene.carried)
        claims = [(str(k), str(v.owner), tuple(sorted(set(v.keys) & relevant)))
                  for k, v in rt.claims.leases.items() if set(v.keys) & relevant
                  and (v.owner != "actor:"+str(m.binding["actor"]) or v.kind == "occupancy")]
        support = self.selected.temporary if self.selected.temporary else m.binding.get("support_identity", "putdown")
        support_id = support.get("support") if isinstance(support, dict) else support
        fingerprint = dict(scene=digest(m.signature()), grasp=digest(h.attached),
                           support=support_id, claims=digest(sorted(claims)),
                           target=digest({key: m.binding.get(key) for key in
                               ("plate", "material", "pose_region", "support_identity", "park_support", "park_cell")}),
                           own_stance=digest(np.round(h.data.qpos[h.base_adr], 4)),
                           history=digest(rt.sessions.state[m.item]),
                           controller=digest((h.body.save(), h.body.T, h.wrist_rotation, h.extra_rot,
                                              h.natural.kind, h.natural.item, h.natural.width,
                                              h.natural.carried_grasps, h.natural.bowl_grasps)),
                           contact_policy=digest((getattr(policy, "exclusions", {}), getattr(policy, "permissions", {}))),
                           mounted=bool(rt.facts(m.item, rt.attached())["mounted"]))
        scene_token = digest(fingerprint)
        return dict(scene_token=scene_token, snapshot_id=scene_token, fingerprint=fingerprint,
                    certificate_scope="current_segment" if m.temporary and m.task == "TemporaryParkSkewer" else "terminal_effect",
                    segment_kind=m.binding.get("segment_kind"), segment_index=m.binding.get("segment_index"),
                    captured_sim_time=self.world_time(), remaining_exit_slack_s=m.binding.get("remaining_exit_slack_s"))

    def recovery_observation_valid(self, previous, live, route=None):
        """Retain search/route across irrelevant scene changes, with current geometry proof."""
        old, current = dict(previous["fingerprint"]), dict(live["fingerprint"])
        old.pop("scene", None)
        current.pop("scene", None)
        if old != current or "mounted" not in current:
            return False
        m, h = self.motion, self.human
        scope = getattr(h, "original_action_pair_scope", None)
        if scope and scope["item"] == m.rod and scope["guard"]():
            return False
        if route is None:
            return True
        if self.execution_guard(tick_lease=False):
            return False
        assistance = route.get("assisted_pairs") or {}
        minor_geoms = {int(geom): tuple(names) for geom, names in assistance.get("minor_geoms", {}).items()}
        for geom, names in minor_geoms.items():
            if tuple(released_minor_names(m, geom)) != names:
                return False
        carried_geoms = {box.geom for box in m.scene.payload if box.geom is not None}
        for pair in assistance.get("pairs", ()):
            others = set(pair) - carried_geoms
            if len(others) != 1 or not set(pair) & carried_geoms:
                return False
            other = next(iter(others))
            if other not in minor_geoms and int(m.s.model.geom_bodyid[other]) not in m.scene.own_bodies:
                return False
        temporary = route.get("temporary")
        if temporary:
            key = "parking/"+temporary["support"]+"/"+str(temporary["cell"])
            if self.runtime.claims.owners(key) - {"actor:"+str(m.binding["actor"]), "item:"+m.item}:
                return False
        from contextlib import nullcontext
        from cooke.human.human_recovery_pair_lease import ScratchRecoveryPairView, scoped_recovery_pairs
        import mujoco

        pairs = {tuple(pair) for pair in (route.get("assisted_pairs") or {}).get("pairs", ())}
        if scope and scope["item"] == m.rod:
            pairs.update(scope["pairs"])
        policy = getattr(mujoco.get_mjcb_contactfilter(), "__self__", None)
        view = ScratchRecoveryPairView(policy, pairs, pairs) if pairs else None
        before = self._invariants()
        scene, old_temporary = m.scene, m.temporary
        try:
            m.temporary = temporary
            m.scene = m.measured_scene()
            with scoped_recovery_pairs(h, view) if view is not None else nullcontext():
                return m.grasp_unchanged(h) and not m.geometry(route["actions"], live=True)
        finally:
            m.scene, m.temporary = scene, old_temporary
            if self._invariants() != before:
                raise RuntimeError("recovery route revalidation changed live state")

    def normal_candidates(self, observation):
        m = self.motion
        if m.task != "ParkHeldSkewer" or m.temporary is not None:
            for identifier, route in m.candidates():
                yield m, identifier, route
            return
        early = set()
        for candidate, identifier, route in self._holder_candidates(("heater_exit", "procedure")):
            early.add(identifier)
            yield candidate, identifier, route
            if len(early) >= HOLDER_FIRST_PREVIEWS:
                break
        for identifier, route in m.candidates(families=("procedure", "heater_exit", "retract")):
            yield m, identifier, route
        for families in (("heater_exit",), ("procedure", "retract"), ("retract_wide",)):
            for candidate, identifier, route in self._holder_candidates(families):
                if identifier not in early:
                    yield candidate, identifier, route
            if families == ("procedure", "retract"):
                for identifier, route in m.candidates(families=("retract_wide",)):
                    yield m, identifier, route

    def _clone(self, temporary=None):
        m = self.motion
        from .discard_motion import DiscardMotion
        candidate = DiscardMotion(m.s, m.item, m.binding, temporary=temporary)
        candidate.task = m.task
        for name in ("hand", "grasp", "saved_tol", "saved_retract", "saved_hold_stance", "saved_soft_wrist"):
            setattr(candidate, name, deepcopy(getattr(m, name)))
        candidate.scene = candidate.measured_scene()
        return candidate

    def _holder_motions(self):
        """One cloned Park motion per actually vacant own holder (measured once, lazily)."""
        holders = getattr(self, "_holders", None)
        if holders is not None:
            return holders
        m = self.motion
        holders = self._holders = []
        if m.task != "ParkHeldSkewer" or m.temporary is not None:
            return holders
        cfg = self.runtime.package["runtime"].get("human_obstruction_recovery", {})
        cfg = dict(cfg, max_support_candidates=int(cfg.get("max_support_candidates", 12)))
        from .rod_obstruction import RodPutdownAdapter
        try:
            adapter = RodPutdownAdapter(m, cfg)
            for support in adapter.temporary_supports():
                holders.append(self._clone(support))
            m.binding["rod_support_candidates"] = deepcopy(adapter.binding.get("rod_support_candidates", []))
            if not holders:
                m.binding["park_support_refusal"] = "physical obstruction: no_free_authored_holder_support"
        except (SkillError, KeyError) as exc:
            m.binding["park_support_refusal"] = str(exc)
        return holders

    def _holder_candidates(self, families):
        previewed = getattr(self, "_previewed", set())
        for candidate in self._holder_motions():
            for identifier, route in candidate.candidates(families=families):
                identifier = "holder/"+str(candidate.temporary["cell"])+"/"+identifier
                if identifier not in previewed:
                    yield candidate, identifier, route

    def assisted_candidates(self, observation, normal_failures):
        m = self.motion
        from .discard_motion import signed_separation
        clone = self._clone
        import mujoco
        pairs, gaps = set(), {}
        minor_geoms = {}
        contacts = {tuple(sorted((int(c.geom1), int(c.geom2))))
                    for c in m.s.data.contact[:m.s.data.ncon] if float(c.dist) <= .001}
        current = {b.geom: b.at(*m.snapshot()) for b in m.scene.payload}
        for failure in normal_failures:
            blocker = failure.get("evidence", {}).get("blocker", {})
            other, carried = blocker.get("geom_id"), blocker.get("payload_geom_id")
            if carried not in current or other is None:
                continue
            pair = tuple(sorted((int(other), int(carried))))
            own_body = int(m.s.model.geom_bodyid[other]) in m.scene.own_bodies
            minor = () if own_body else released_minor_names(m, other)
            if not own_body and (not minor or pair not in contacts):
                continue
            distance = float(mujoco.mj_geomDistance(m.s.model, m.s.data, *pair, .05, None))
            gap = signed_separation(current[carried], m.scene.box(other, m.s.data))
            if -.006 <= distance <= .001 and -.006 <= gap <= .001:
                pairs.add(pair)
                gaps[pair] = gap
                if minor:
                    minor_geoms[int(other)] = minor
        if pairs and len(pairs) <= 4:
            from cooke.human.human_recovery_pair_lease import ScratchRecoveryPairView
            policy = getattr(mujoco.get_mjcb_contactfilter(), "__self__", None)
            if policy is not None:
                ScratchRecoveryPairView(policy, pairs, pairs)
                candidate = clone()
                candidate.assisted_pairs = dict(pairs=tuple(sorted(pairs)), initial_gaps=gaps,
                                                minor_geoms=minor_geoms)
                for identifier, route in islice(candidate.candidates(), 2):
                    yield candidate, "exact_pair/"+identifier, route
        if m.task != "ParkHeldSkewer" or m.temporary is not None:
            return
        for candidate, identifier, route in self._holder_candidates(
                ("heater_exit", "procedure", "retract", "retract_wide")):
            yield candidate, identifier, route

    def _invariants(self):
        import mujoco
        h, rt = self.human, self.runtime
        policy = getattr(mujoco.get_mjcb_contactfilter(), "__self__", None)
        return dict(qpos=digest(h.data.qpos), qvel=digest(h.data.qvel), eq=digest(h.data.eq_active),
                    mocap=digest((h.data.mocap_pos, h.data.mocap_quat)), time=float(h.data.time),
                    grasp=digest(h.attached), body=digest(h.body.save()), transform=digest(h.body.T),
                    queues=(tuple(map(id, h.queue)), tuple(map(id, h.frames))),
                    masks=digest((h.model.geom_contype, h.model.geom_conaffinity)),
                    claims=digest([(str(k), str(v.owner), tuple(v.keys)) for k, v in rt.claims.leases.items()]),
                    claim_history=digest(rt.claims.history), thermal=digest(rt.heat.snapshot()),
                    contact_owners=digest((getattr(policy, "exclusions", {}), getattr(policy, "permissions", {}))),
                    callback_id=id(mujoco.get_mjcb_contactfilter()),
                    history=digest(rt.sessions.state), delivered=len(rt.events), log=len(h.log),
                    natural_steps=len(h.natural.steps))

    def preview(self, candidate, mode):
        motion, identifier, route = candidate
        if not isinstance(getattr(self, "_previewed", None), set):
            self._previewed = set()
        self._previewed.add(identifier)
        before = self._invariants()
        started = monotonic()
        try:
            from contextlib import nullcontext
            from cooke.human.human_recovery_pair_lease import ScratchRecoveryPairView, scoped_recovery_pairs
            scope = getattr(self.human, "original_action_pair_scope", None)
            view = (ScratchRecoveryPairView(scope["policy"], scope["pairs"], scope["pairs"])
                    if scope and scope["item"] == motion.rod else None)
            with scoped_recovery_pairs(self.human, view) if view is not None else nullcontext():
                ok, reason = motion.preview(self.human, route)
        finally:
            after = self._invariants()
            if before != after:
                raise RuntimeError("native recovery preview changed live state: "+str(
                    sorted(key for key in before if before[key] != after[key])))
        self.motion.budget.candidates += 1
        self.motion.budget.previews += 1
        self.motion.binding.setdefault("preview_profiles", []).append(dict(candidate=identifier,
            mode=mode, wall_s=monotonic()-started, accepted=bool(ok),
            hard_preemptible=False, budget_enforcement="between native solves; late result never admitted"))
        if not ok:
            self.motion.budget.reject(identifier, reason, stage=mode+"_native_preview")
        expanded = getattr(motion, "expanded_route", None)
        full = bool(expanded and getattr(motion, "preview_withdrawal", None) is not None)
        return dict(ok=ok, candidate=identifier, reason=reason, evidence=getattr(reason, "evidence", {}),
                    full_route=full, scratch_restored=True,
                    route=dict(identifier=identifier, actions=expanded or route,
                               temporary=motion.temporary, withdrawal=getattr(motion, "preview_withdrawal", None),
                               assisted_pairs=getattr(motion, "assisted_pairs", None),
                               separation_s=getattr(motion, "preview_pair_separation_s", None)),
                    support_ref=motion.temporary["support"] if motion.temporary else "putdown/"+self.motion.s.band.side,
                    estimated_remaining_s=getattr(motion, "preview_duration_s", None),
                    estimate_basis="native preview frame intervals plus 3s bounded settle")

    def start(self, certificate):
        m, route, rt = self.motion, certificate.route, self.runtime
        from cooke.human.human_recovery_pair_lease import activate_original_action_pairs
        activate_original_action_pairs(self.human)
        temporary = route["temporary"]
        if route.get("assisted_pairs"):
            m.assisted_pairs = deepcopy(route["assisted_pairs"])
            self.pair_origin, self.pair_rotation = m.snapshot()
            self.pair_lease = PutdownPairLease(self)
            self.human.recovery_pair_lease = self.pair_lease.begin(self.world_time(),
                "normal scratch refused shallow own-body or released minor pair; separating route checked")
        if temporary:
            from .rod_obstruction import RodPutdownAdapter
            cfg = dict(rt.package["runtime"].get("human_obstruction_recovery", {}), max_support_candidates=12)
            RodPutdownAdapter(m, cfg).reserve(m.rod, temporary["support"], temporary["cell"])
            m.temporary = temporary
            m.binding.update(parking_mode="stable_holder", support_identity=temporary["support"],
                             park_support=temporary["support"], park_cell=temporary["cell"],
                             pose_region=deepcopy(temporary["zone"]), payload_members=sorted(m.scene.carried),
                             park_history_digest=digest(self.history))
        else:
            m.binding.update(parking_mode="putdown", support_identity="putdown/"+m.s.band.side,
                             payload_members=sorted(m.scene.carried), park_history_digest=digest(self.history))
            if m.task == "ParkHeldSkewer":
                final = route["actions"][-1]
                center = final["fk_path"][-1][0] if final.get("fk_path") else final["pose"][0]
                m.binding["park_cell"] = ",".join(str(int(round(float(x)/.01))) for x in center[:2])
                from .rod_obstruction import RodPutdownAdapter
                cfg = dict(rt.package["runtime"].get("human_obstruction_recovery", {}), max_support_candidates=12)
                RodPutdownAdapter(m, cfg).reserve(m.rod, m.binding["support_identity"], m.binding["park_cell"])
        self.motion.binding.setdefault("park_heat_history", deepcopy(self.history))
        m.used.add(route["identifier"])
        m.route, m.index = route["actions"], 0
        m.preview_withdrawal = route["withdrawal"]
        m.audit(self.human, "admitted", selected=route["identifier"], planning_mode=certificate.mode,
                plan_token=certificate.token)

    def execution_guard(self, measured_state=None, *, tick_lease=True):
        m = self.motion
        if self.cancelled:
            return "cancelled"
        if self.runtime.sessions.state[m.item] != self.history:
            return "heat_history_changed"
        if any(self.runtime.items[m.item].get(k) != v for k, v in self.terminal.items()):
            return "terminal_state_changed"
        if getattr(self, "start_mounted", True) and not self.runtime.facts(m.item, self.runtime.attached())["mounted"]:
            return "payload_detached"
        from .repair import partner_conflict
        lease = getattr(self.human, "recovery_pair_lease", None)
        if lease is not None and lease.active and isinstance(lease, PutdownPairLease):
            if tick_lease:
                lease.tick(self.world_time())
            else:
                if lease.started is None or self.world_time()-lease.started >= lease.duration_s:
                    return "putdown_pair_lease_expired"
                reason = lease.bound_violation()
                if reason:
                    return reason
        return partner_conflict(self.runtime, m.binding["actor"], m.scene.carried, m.binding.get("resources", ()))

    def restore(self, reason):
        from cooke.human.human_recovery_pair_lease import release_human_recovery_pair_lease
        release_human_recovery_pair_lease(self.human, reason)

    def cancel(self, reason):
        self.cancelled = True
        self.human.queue.clear()
        self.human.frames = []
        self.human.events = []
        for hand in self.human.body.held:
            self.human.body.held[hand] = next((name for name, grasp in self.human.attached.items()
                                                if grasp[0] == hand), None)
        self.motion.cleanup(self.human)

    def native_effect(self):
        m, rt = self.motion, self.runtime
        reason = self.execution_guard()
        if reason:
            return dict(motion_ok=False, task_satisfied=False, support_valid=False,
                        history_preserved=rt.sessions.state[m.item] == self.history, reason=reason)
        if m.temporary:
            ok = bool(m.temporary["satisfied"](self.human))
            support_valid = ok
        else:
            ok, evidence = rt.satisfied(m.task, m.item, rt.attached(), m.binding)
            support_valid = bool(ok)
        intermediate = m.temporary is not None and m.task == "TemporaryParkSkewer"
        return dict(motion_ok=not bool(self.human.failed or self.human.blocked_reason),
                    task_satisfied=bool(ok) and not intermediate, segment_satisfied=bool(ok), support_valid=support_valid,
                    history_preserved=rt.sessions.state[m.item] == self.history)

    def emit(self, event):
        binding = self.motion.binding
        event = dict(event, event_id=event["event_id"]+":"+self.event_namespace,
                     route_scene_token=event["scene_token"],
                     decision_scene_token=binding.get("decision_scene_token"),
                     decision_snapshot_id=binding.get("decision_snapshot_id"),
                     decision_id=binding.get("decision_id"))
        if binding.get("decision_scene_token") is not None:
            event["scene_token"] = binding["decision_scene_token"]
        self.runtime.events.append(dict(event, t=self.world_time()))
        binding["last_recovery_result"] = deepcopy(event)


from cooke.human.human_recovery_pair_lease import HumanRecoveryPairLease


class PutdownPairLease(HumanRecoveryPairLease):
    def __init__(self, adapter):
        import mujoco
        self.adapter = adapter
        m = adapter.motion
        policy = getattr(mujoco.get_mjcb_contactfilter(), "__self__", None)
        super().__init__(policy, "putdown/"+m.item, m.assisted_pairs["pairs"], actor=m.binding["actor"],
                         phase="initial_shallow_pair_separation", duration_s=2.,
                         max_displacement_m=.03, max_rotation_deg=15., guard=self.bound_violation)

    def bound_violation(self):
        m, a = self.adapter.motion, self.adapter
        position, rotation = m.snapshot()
        if not m.grasp_unchanged(a.human):
            return "putdown_pair_grasp_changed"
        for geom, names in m.assisted_pairs.get("minor_geoms", {}).items():
            if tuple(released_minor_names(m, int(geom))) != tuple(names):
                return "putdown_minor_pair_no_longer_released_cold_unclaimed"
        if np.linalg.norm(position-a.pair_origin) > .03:
            return "putdown_pair_displacement_exceeds_30mm"
        angle = np.degrees(np.arccos(np.clip((np.trace(rotation@a.pair_rotation.T)-1)/2, -1., 1.)))
        if angle > 15.:
            return "putdown_pair_rotation_exceeds_15deg"
        return None

    def tick(self, now, *, active=True, separated=False):
        import mujoco
        m = self.adapter.motion
        separated = all(mujoco.mj_geomDistance(m.s.model, m.s.data, *pair, .05, None) >= .001 for pair in self.pairs)
        if separated and self.active:
            self.close("raw native exact pairs separated; restored before next step")
        return super().tick(now, active=active, separated=separated)


def held_chain_options(adapter, actor_id, scene_token):
    """Public A API: bounded observation only, no candidate previews or claims."""
    if str(actor_id) != str(adapter.actor["id"]):
        return []
    human, rt = adapter.actor["human"], adapter.runtime
    service = getattr(human, "recovery_motion_service", None)
    certified = service.held_chain_options(str(actor_id), service.adapter.capture_observation()["scene_token"]) if service else []
    for option in certified:
        option["route_scene_token"], option["scene_token"] = option["scene_token"], scene_token
    out = []
    for item, row in sorted(rt.items.items()):
        if row["skewer"] not in human.attached:
            continue
        for branch in ("assemble", "park"):
            existing = next((option for option in certified if option["item"] == item and option["branch"] == branch), None)
            out.append(existing or dict(item=item, branch=branch, support_ref=None, feasibility="unknown",
                selected=False, scene_token=scene_token,
                plan_token=None, fingerprint=dict(scene=scene_token, grasp=digest(human.attached), support=None,
                                                   claims=None, own_stance=None),
                estimated_remaining_s=None, estimate_basis="no current full scratch certificate",
                recovery_status="unplanned", cancel_status=None, required_state_change="route planning required"))
    return out


def prospective_chain_estimates(adapter, actor_id, scene_token):
    """Scheduling estimates for unheld rods; no IK, certificate or reservation.

    A native ready base or measured vacant supported holder is evidence for an
    authored duration estimate. It does not prove the future capture/carry path.
    """
    from .discard_motion import Scene, supported
    from .repair import partner_conflict
    rt, skills, aid = adapter.runtime, adapter.skills, str(actor_id)
    if aid != str(adapter.actor["id"]):
        return []
    cache = getattr(adapter, "_prospective_chain_cache", None)
    if cache is not None and cache[0] == scene_token:
        return deepcopy(cache[1])
    ready = [slot for slot, entry in sorted(rt.sandwiches.items()) if not entry.get("skewer") and
             all(rt.sandwich_facts(slot)["checks"].get(role, False) for role in ("bottom", "chocolate"))]
    side = adapter.actor["side"]
    board = next((row for row in skills.resolved["skewer_boards"] if row["name"].startswith(side+"_")), None)
    slots = skills.resolved["sides"][side]["holder"]["slots"][:4]
    out = []
    for item, it in sorted(rt.items.items()):
        facts = rt.facts(item, rt.attached())
        if it["skewer"] in rt.attached() or not rt.heat_started(item) or not facts["mounted"] or facts["fallen"]:
            continue
        if partner_conflict(rt, aid, [it["skewer"], it["marshmallow"]]):
            continue
        common = dict(item=item, scene_token=scene_token, scope="prospective_estimate", feasibility="unknown",
                      selected=False, plan_token=None, native_success=False,
                      uncertainty="future grasp, IK and peer motion unverified; authored estimate is not a duration guarantee")
        if ready:
            out.append(dict(common, branch="assemble", estimated_remaining_s=float(adapter.rules.admission(aid, "AssembleSkewer")),
                            estimate_basis="max observed mean/authored admission for AssembleSkewer; actual native flat base ready",
                            native_base_ready=True, native_base_ids=ready, measured_free_support=False,
                            declared_supported_parking=False))
        vacant = None
        if board:
            geoms = set(rt.support.support_geoms(rt, board["name"]))
            scene = Scene(skills, item, skills.band.rod_hand, geoms)
            for slot in slots:
                center, axis = rt.world(np.asarray(slot["skewer_center_xyz_m"], float)), np.asarray(slot["axis_xyz"], float)
                axis = axis/max(np.linalg.norm(axis), 1e-9)
                cross = np.cross([0., 0., 1.], axis)
                if np.linalg.norm(cross) < 1e-8:
                    continue
                cross /= np.linalg.norm(cross)
                rotation = np.column_stack((axis, cross, np.cross(axis, cross)))
                pose = (center, rotation)
                key = "parking/"+board["name"]+"/"+slot["name"]
                if rt.claims.conflicts("actor:"+aid, [key]):
                    continue
                if (supported(scene.payload, pose, scene.worktops, 0.)[0]
                        and not scene.obstacle(pose, allow_support_contact=True) and not scene.landing(pose)):
                    vacant = dict(support_identity=board["name"], cell=slot["name"],
                                  center_world_m=center.tolist(), payload_members=sorted(scene.carried),
                                  footprint="full native payload OBB at authored holder pose", route_checked=False)
                    break
        if vacant:
            out.append(dict(common, branch="park", estimated_remaining_s=float(adapter.rules.admission(aid, "ParkHeldSkewer")),
                            estimate_basis="max observed mean/authored admission for ParkHeldSkewer; current measured vacant support",
                            native_base_ready=bool(ready), measured_free_support=vacant, declared_supported_parking=True))
    adapter._prospective_chain_cache = scene_token, deepcopy(out)
    return out
