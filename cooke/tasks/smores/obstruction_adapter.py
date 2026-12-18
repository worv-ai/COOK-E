"""Measured s'mores scene/capability adapter for bounded Human obstruction recovery.

All names, targets, payloads and temporary supports come from the live runtime
and its authored configuration. No historical object IDs or slot coordinates.
"""

from itertools import product

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from scipy.spatial import ConvexHull, QhullError

from cooke.human.human_obstruction_recovery import CollisionBox
from cooke.human.human_skills import SkillError
from .hr_recovery import support_invalidation
from .repair import partner_conflict
from cooke.human.human_recovery_pair_lease import recovery_pair_excluded

WORKTOP_PARKING_DEFAULTS = dict(
    enabled=True,
    grid_m=0.02,
    clearance_m=0.03,
    heater_clearance_m=0.08,
    robot_clearance_m=0.10,
    region_clearance_m=0.02,
    vertical_clearance_m=0.05,
    surface_tolerance_m=0.005,
    release_gap_max_m=0.018,
)
_WORKTOP_GEOM_CLASSES = {}

NOMINAL_PICKUP_DEFER_DEFAULTS = dict(enabled=True)


def worktop_geom_classes(model, prefix):
    """Static per-model geom classes: counter tops, heater fixture, Robot geometry.

    Counter tops follow the existing worktop rule (``preparation_counter`` and
    ``_top_`` in the geom name); heater and Robot membership follow the body
    tree (``<prefix>grill_*`` and ``yam_*``), never an object ID.
    """
    key = (id(model), int(model.ngeom), int(model.nbody), prefix)
    cached = _WORKTOP_GEOM_CLASSES.get(key)
    if cached is not None:
        return cached
    heater_body = np.zeros(model.nbody, bool)
    robot_body = np.zeros(model.nbody, bool)
    for body in range(1, model.nbody):
        name = model.body(body).name or ""
        parent = int(model.body_parentid[body])
        heater_body[body] = name.startswith(prefix+"grill_") or heater_body[parent]
        robot_body[body] = name.startswith("yam_") or robot_body[parent]
    names = [model.geom(g).name or "" for g in range(model.ngeom)]
    owner = np.asarray(model.geom_bodyid, int)
    cached = dict(
        counters=[g for g, n in enumerate(names) if "preparation_counter" in n and "_top_" in n],
        heater=heater_body[owner] | np.array([n.startswith(prefix+"grill_") for n in names], bool),
        robot=robot_body[owner])
    if len(_WORKTOP_GEOM_CLASSES) > 8:
        _WORKTOP_GEOM_CLASSES.clear()
    _WORKTOP_GEOM_CLASSES[key] = cached
    return cached


def rotation_sweep_intervals(start, end, radius, max_samples):
    """Continuous translations with conservative rotation-only padding.

    At each interval's midpoint orientation, a payload vertex at radius rho
    differs from its actual orientation by at most rho*theta_interval/2.
    Translating that representative box covers linear root travel exactly;
    adding translation again to the padding invents near-support collisions.
    The radius must include every payload offset as well as its half extents.
    """
    if not np.isfinite(max_samples) or max_samples < 1 or not np.isfinite(radius) or radius < 0:
        raise ValueError("sweep requires a positive finite sample cap and payload radius")
    first, r0 = start
    last, r1 = end
    displacement = np.asarray(last)-np.asarray(first)
    angle = float((Rotation.from_matrix(r1)*Rotation.from_matrix(r0).inv()).magnitude())
    samples = max(1, min(int(max_samples), int(np.ceil((np.linalg.norm(displacement)+radius*angle)/.01))+1))
    intervals = max(1, samples-1)
    rotations = Slerp([0., 1.], Rotation.from_matrix([r0, r1]))
    for index in range(intervals):
        fraction = index/intervals
        yield ((np.asarray(first)+displacement*fraction, rotations((index+.5)/intervals).as_matrix()),
               displacement/intervals, radius*angle/(2*intervals))


class SmoresObstructionAdapter:
    def __init__(self, skills, task, binding, config):
        self.skills, self.runtime, self.human = skills, skills.runtime, skills.human
        self.task, self.binding, self.config = task, binding, config
        self.actor = str(binding.get("actor", "0"))
        self.item = binding.get("material") or self.runtime.items[binding["item"]]["skewer"]
        self._geom_owners = {}
        for name in self.runtime.manipulable_items():
            for geom in self.geoms(name):
                self._geom_owners[geom] = name

    def geoms(self, name):
        rt = self.runtime
        root = rt.body(name)
        bodies = {root}
        for body in range(root + 1, rt.model.nbody):
            if int(rt.model.body_parentid[body]) in bodies:
                bodies.add(body)
        return [int(g) for g in np.flatnonzero(np.isin(rt.model.geom_bodyid, tuple(bodies)) &
                                             ((rt.model.geom_contype != 0) | (rt.model.geom_conaffinity != 0)))]

    def geom_box(self, geom):
        rt = self.runtime
        center, half = rt.model.geom_aabb[geom, :3], rt.model.geom_aabb[geom, 3:]
        rotation = rt.data.geom_xmat[geom].reshape(3, 3).copy()
        return CollisionBox(rt.data.geom_xpos[geom] + rotation @ center, half.copy(), rotation,
                            int(geom), self._geom_owners.get(int(geom), "@geom:" + str(int(geom))))

    def boxes(self, name):
        return [self.geom_box(g) for g in self.geoms(name)]

    def payload(self, name):
        for item, rod in self.runtime.items.items():
            if rod["skewer"] == name:
                if self.runtime.facts(item, self.runtime.attached())["mounted"]:
                    return [name, rod["marshmallow"]]
        return [name]

    def transformed(self, name, center, rotation):
        rt = self.runtime
        old_center, old_rotation = rt.pos(name), rt.data.xmat[rt.body(name)].reshape(3, 3)
        delta = np.asarray(rotation) @ old_rotation.T
        return [CollisionBox(np.asarray(center) + delta @ (box.center-old_center), box.half,
                             delta @ box.rotation, box.geom, box.owner)
                for member in self.payload(name) for box in self.boxes(member)]

    def world_boxes(self, excluding=()):
        excluded = {g for name in excluding for g in self.geoms(name)}
        for geoms in getattr(self.human, "hand_geoms", {}).values():
            excluded.update(geoms)
        rt = self.runtime
        return [self.geom_box(int(g)) for g in np.flatnonzero(
            (rt.model.geom_contype != 0) | (rt.model.geom_conaffinity != 0)) if int(g) not in excluded]

    def target(self):
        keys = dict(PlaceBottomCracker="bottom", PlaceChocolate="chocolate", PlaceTopCracker="top")
        return np.asarray(self.skills.slot_targets(int(self.binding["plate"]))[keys[self.task]], float)

    def support_failure(self):
        return support_invalidation(self.runtime, self.task, self.binding["item"], self.binding)

    def original_conflict(self):
        return partner_conflict(self.runtime, self.actor, self.payload(self.item))

    def intended(self):
        expected = self.binding.get("support_expectation", {})
        names = {n for role, n in expected.items() if n and role != "skewer"}
        for role, name in expected.items():
            if role == "skewer" and name:
                names.update(self.payload(self.runtime.items[name]["skewer"]))
        if self.task == "PlaceBottomCracker":
            support = self.runtime.support.bottom_support(int(self.binding["plate"]))
        elif self.task == "PlaceChocolate":
            support = expected.get("bottom")
        else:
            rod = expected.get("skewer")
            support = self.runtime.items[rod]["marshmallow"] if rod else None
        geoms = set(self.runtime.support.support_geoms(self.runtime, support)) if support else set()
        return names, geoms

    def path(self, stage):
        rt = self.runtime
        start, goal = rt.pos(self.item), self.target() + [0., 0., .001]
        initial = rt.data.xmat[rt.body(self.item)].reshape(3, 3).copy()
        final = self.skills.material_rotation(self.task, int(self.binding["plate"]))
        if stage == "release":
            return [(start, initial)]
        if stage == "descent":
            return [(start, initial), (goal, final)]
        raised = start if stage == "carry" else start + [0., 0., self.skills.material_raise_m]
        height = max(raised[2], goal[2]) + self.skills.material_carry_clear_m
        return [(start, initial), (raised, initial), (np.r_[start[:2], height], final),
                (np.r_[goal[:2], height], final), (goal, final)]

    def blockers(self, stage="pickup"):
        """Check the complete carried volume, not just the grasped object's top."""
        rt = self.runtime
        paths = self.path(stage)
        source = [box for name in self.payload(self.item) for box in self.boxes(name)]
        world = self.world_boxes(self.payload(self.item))
        bounds = [box.bounds for box in world]
        lows, highs = np.asarray([b[0] for b in bounds]), np.asarray([b[1] for b in bounds])
        policy = getattr(mujoco.get_mjcb_contactfilter(), "__self__", None)
        _, intended = self.intended()
        source_support = set()
        declared_source = rt.materials[self.item].get("source_container")
        if declared_source and rt.material_in_supply(self.item):
            source_support = set(rt.support.support_geoms(rt, declared_source))
        source_low = min(box.bounds[0][2] for box in source)
        margin = self.config["clearance_m"]
        found = set()
        from .recovery_geometry import NativeClearance
        scratch = mujoco.MjData(rt.model)
        scratch.qpos[:] = rt.data.qpos
        scratch.mocap_pos[:] = rt.data.mocap_pos
        scratch.mocap_quat[:] = rt.data.mocap_quat
        narrow = NativeClearance(self, scratch)
        certified = {}
        radius = max(np.linalg.norm(box.center-rt.pos(self.item))+np.linalg.norm(box.half) for box in source)
        def native_clear(carried, obstacle, start, end):
            key = carried.geom, obstacle.geom, tuple(np.r_[start[0], start[1].reshape(9), end[0], end[1].reshape(9)])
            if key not in certified:
                certified[key] = narrow.certify(self.item, carried.geom, obstacle.geom, start, end, radius)
            return certified[key]
        for index, (position, rotation) in enumerate(paths):
            end_position, end_rotation = paths[min(index+1, len(paths)-1)]
            angle = float((Rotation.from_matrix(end_rotation) * Rotation.from_matrix(rotation).inv()).magnitude())
            if angle < 1e-8:
                delta = end_position-position
                for carried in self.transformed(self.item, position, rotation):
                    low, high = carried.bounds
                    sweep_low, sweep_high = np.minimum(low, low+delta), np.maximum(high, high+delta)
                    nearby = np.flatnonzero(np.all(sweep_high+margin >= lows, axis=1) &
                                            np.all(highs+margin >= sweep_low, axis=1))
                    for candidate in nearby:
                        obstacle = world[int(candidate)]
                        if recovery_pair_excluded(self.human, carried.geom, obstacle.geom):
                            continue
                        if policy is not None and hasattr(policy, "_filter") and policy._filter(
                                rt.model, rt.data, carried.geom, obstacle.geom):
                            continue
                        top = obstacle.bounds[1][2]
                        if (index == 0 and stage == "pickup" and obstacle.geom in source_support
                                and delta[2] > 0 and np.linalg.norm(delta[:2]) < 1e-8):
                            separating = False
                            for contact in rt.data.contact[:rt.data.ncon]:
                                pair = (int(contact.geom1), int(contact.geom2))
                                if {carried.geom, obstacle.geom} != set(pair) or contact.dist > .001:
                                    continue
                                away = np.asarray(contact.frame[:3]) * (-1. if pair[0] == carried.geom else 1.)
                                separating |= bool(delta @ away > 1e-9)
                            if separating:
                                continue
                        if obstacle.geom in intended and sweep_low[2] >= top-.001:
                            continue
                        if top <= source_low+.001 and sweep_low[2] >= source_low-.001:
                            continue
                        if carried.sweeps_into(delta, obstacle, margin):
                            if native_clear(carried, obstacle, (position, rotation), (end_position, end_rotation)):
                                continue
                            found.add(obstacle.owner)
                continue
            radius = max(np.linalg.norm(box.center-rt.pos(self.item))+np.linalg.norm(box.half) for box in source)
            for pose, delta, rotation_pad in rotation_sweep_intervals(
                    (position, rotation), (end_position, end_rotation), radius,
                    self.config["max_corridor_samples"]):
                for carried in self.transformed(self.item, *pose):
                    low, high = carried.bounds
                    sweep_low, sweep_high = np.minimum(low, low+delta), np.maximum(high, high+delta)
                    nearby = np.flatnonzero(np.all(sweep_high+margin+rotation_pad >= lows, axis=1) &
                                            np.all(highs+margin+rotation_pad >= sweep_low, axis=1))
                    for candidate in nearby:
                        obstacle = world[int(candidate)]
                        if recovery_pair_excluded(self.human, carried.geom, obstacle.geom):
                            continue
                        if policy is not None and hasattr(policy, "_filter") and policy._filter(
                                rt.model, rt.data, carried.geom, obstacle.geom):
                            continue
                        _, top = obstacle.bounds
                        if obstacle.geom in intended and sweep_low[2]-rotation_pad >= top[2]-.001:
                            continue
                        if top[2] <= source_low+.001 and sweep_low[2]-rotation_pad >= source_low-.001:
                            continue
                        if carried.sweeps_into(delta, obstacle, margin+rotation_pad):
                            if native_clear(carried, obstacle, (position, rotation), (end_position, end_rotation)):
                                continue
                            found.add(obstacle.owner)
        self.binding["nominal_corridor_native_witnesses"] = dict(stage=stage, witnesses=narrow.records,
            blockers=sorted(found), scope="nominal object corridor, not future native grasp or played motion")
        if len(found) > self.config["max_blockers"]:
            raise SkillError("physical obstruction: blocker_count_budget")
        return sorted(found)

    def describe_blockers(self, blockers, *, stage=None):
        """Structured roles of refused nominal blockers; the refusal is unchanged.

        The caller's ``obstruction_blocked`` recovery event carries these
        fields, so they are not duplicated into ``recovery_events`` here.
        """
        from .recovery_segments import record_blocker
        return record_blocker(self, "nominal_blocked", list(blockers), recovery_log=False, stage=stage,
                              held=sorted(self.human.attached))

    def defer_to_current_segment(self, stage, blockers):
        """A held nominal refusal must reach the measured FK route gateway.

        Two H+R runs (sim 17.3 s worktop, sim 41.3 s source
        dish walls): the pre-grasp ``pickup`` corridor is a coarse box sweep of
        the whole authored path, not the played motion. When every blocker is a
        static non-heater fixture or a released, unowned material, defer it to
        the same measured per-segment gateway (and its route/extraction
        fallbacks). Nothing is relaxed here: Robot, Human, heater, unknown and
        partner-owned blockers still refuse at once, and every played segment
        is still checked against the full world.
        """
        if not self.binding.get("held_segment_gateway"):
            return False
        if stage in ("carry", "descent") and set(self.human.attached) == {self.item}:
            return True
        cfg = dict(NOMINAL_PICKUP_DEFER_DEFAULTS, **dict(self.config.get("nominal_pickup_defer") or {}))
        if stage != "pickup" or self.human.attached or not cfg["enabled"] or not blockers:
            return False
        from .recovery_geometry import blocker_descriptor
        rt = self.runtime
        rows = blocker_descriptor(self, list(blockers)).get("blockers", [])
        if len(rows) != len(blockers):
            return False
        held_anywhere = set(rt.attached())
        for row in rows:
            if row["role"] == "fixture":
                continue
            owner = row.get("owner")
            if (row["role"] != "material" or owner not in rt.materials or owner in held_anywhere
                    or owner == self.item or partner_conflict(rt, self.actor, self.payload(owner))):
                return False
        rt.events.append(dict(kind="human_nominal_pickup_deferred", t=float(rt.data.time), actor=self.actor,
            original_task=self.task, material=self.item, blockers=sorted(map(str, blockers)),
            roles=sorted({row["role"] for row in rows}), geometry_clear=False, goal_credit=False,
            scope="pre-grasp nominal corridor deferred to the measured current-segment gateway"))
        self.binding["nominal_pickup_deferred"] = dict(blockers=sorted(map(str, blockers)),
                                                       roles=sorted({row["role"] for row in rows}))
        return True

    def prepare_original_action_pairs(self, blockers, *, exact_pair=None, predicted_gap=None):
        """Select released movable blockers; keep the authored original motion.

        Temperature/rack status is observed by the native task, not a reason
        to relocate a blocker or fabricate thermal state. Fixtures and actors
        never enter this exact-pair capability.
        """
        from cooke.human.human_recovery_pair_lease import ScratchRecoveryPairView, close_original_action_pairs
        rt, h = self.runtime, self.human
        actor = next((a for a in rt.actors if str(a["id"]) == self.actor), {})
        policy = getattr(mujoco.get_mjcb_contactfilter(), "__self__", None)
        if actor.get("kind") != "human" or actor.get("human") is not h or policy is None:
            return False
        bounded = exact_pair is not None
        from .recovery_geometry import HUMAN_MINOR_OVERLAP_M
        overlap = float(self.config.get("minor_overlap_m", HUMAN_MINOR_OVERLAP_M))
        time_limit = float(self.config.get("minor_duration_s", 2.))
        max_pairs = int(self.config.get("minor_max_pairs", 4))
        if bounded:
            from .recovery_geometry import loose_human_material_pair
            if (not 0. < overlap <= .006 or not 0. < time_limit <= 2. or not 0 < max_pairs <= 8
                    or predicted_gap is None or not np.isfinite(predicted_gap)
                    or predicted_gap < -overlap
                    or loose_human_material_pair(self, self.item, exact_pair) is None):
                return False
        protected, _ = self.intended()
        own = set(self.payload(self.item))
        selected = set()
        prior = getattr(h, "original_action_pair_scope", None)
        if prior and prior["item"] == self.item and not bounded:
            blockers = set(blockers) | prior["blockers"]
        for name in blockers:
            if name not in self._geom_owners.values() or name in protected or name in own:
                return False
            members = set(self.payload(name))
            for key, rod in rt.items.items():
                if (name == rod["marshmallow"]
                        and rt.facts(key, rt.attached())["mounted"]):
                    members.update(self.payload(rod["skewer"]))
            if (members & (set(rt.attached()) | own)
                    or partner_conflict(rt, self.actor, members)):
                return False
            for member in members:
                body = rt.body(member)
                joint = int(rt.model.body_jntadr[body])
                if joint < 0 or rt.model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
                    return False
            selected.update(members)
        pairs = {tuple(sorted((a, b))) for member in own for a in self.geoms(member)
                 for other in selected for b in self.geoms(other)}
        if bounded:
            pairs &= {tuple(sorted(map(int, exact_pair)))}
        if not pairs or len(pairs) > 32:
            return False
        try:
            ScratchRecoveryPairView(policy, pairs, pairs)
        except ValueError:
            return False
        def guard():
            if set(rt.attached()) & selected:
                return "selected minor blocker acquired an owner"
            conflict = partner_conflict(rt, self.actor, own | selected)
            if conflict or not bounded:
                return conflict
            scope = getattr(h, "original_action_pair_scope", None)
            for pair in scope["pairs"] if scope else pairs:
                own_geom = next(geom for geom in pair if geom in self.geoms(self.item))
                other_geom = next(geom for geom in pair if geom != own_geom)
                if loose_human_material_pair(self, self.item, (own_geom, other_geom)) is None:
                    return "bounded minor pair changed identity or ownership"
                gap = float(mujoco.mj_geomDistance(rt.model, rt.data, *pair, .05, None))
                if not np.isfinite(gap) or gap < -overlap:
                    return "bounded minor pair exceeds shallow native overlap"
                if scope and scope.get("lease") is not None and scope["lease"].active:
                    trend = scope.setdefault("separation", {}).setdefault(pair,
                        dict(minimum=gap, previous=gap, rising=False))
                    if trend["rising"] and gap < trend["previous"]-.0002:
                        return "bounded minor pair lost its measured separating trend"
                    trend["minimum"] = min(trend["minimum"], gap)
                    trend["rising"] |= gap > trend["minimum"]+.0002
                    trend["previous"] = gap
            return None
        def emit(kind, **detail):
            scope = getattr(h, "original_action_pair_scope", None)
            actual_pairs = scope["pairs"] if scope else pairs
            rt.events.append(dict(kind=kind, t=float(rt.data.time), original_task=self.task,
                original_item=self.item, original_held=self.item in h.attached,
                selected_blockers=sorted(selected),
                selected_pairs_excluded=[list(pair) for pair in sorted(actual_pairs & policy._excluded)], **detail))
        close_original_action_pairs(h, "fresh original-action obstacle selection")
        h.original_action_pair_scope = dict(item=self.item, actor=self.actor, pairs=pairs,
            blockers=selected, policy=policy, guard=guard, emit=emit, serial=0, lease=None, adapter=self,
            bounded_minor=bounded, overlap_m=overlap, time_limit_s=time_limit, max_pairs=max_pairs)
        self.binding["direct_original_pairs"] = dict(item=self.item, blockers=sorted(selected),
            exact_pairs=[list(pair) for pair in sorted(pairs)], strategy="same_original_action",
            bounded_minor=bounded, overlap_m=overlap if bounded else None,
            duration_s=time_limit if bounded else None, max_pairs=max_pairs if bounded else None)
        return True

    def covering(self, name):
        """Physically overlying candidates, even absent from recognized roles."""
        own = self.boxes(name)
        out = []
        for other in sorted(self.runtime.materials):
            if other == name:
                continue
            for left in own:
                low, high = left.bounds
                for right in self.boxes(other):
                    a, b = right.bounds
                    if (right.center[2] > left.center[2]+.001 and a[2] < high[2]+.004
                            and b[2] > high[2] and np.all(np.minimum(high[:2], b[:2])-np.maximum(low[:2], a[:2]) > .001)):
                        out.append(other)
                        break
        return sorted(set(out))

    def exposed_candidates(self, blockers, depth):
        pending, visited, exposed = [(name, 0, ()) for name in blockers], set(), []
        while pending:
            name, level, ancestors = pending.pop(0)
            if name in ancestors:
                raise SkillError("physical obstruction: cyclic_covering")
            if name in visited:
                continue
            visited.add(name)
            if len(visited) > self.config["max_blockers"]:
                raise SkillError("physical obstruction: blocker_count_budget")
            covers = self.covering(name) if name in self.runtime.materials else []
            if covers:
                if level >= depth:
                    raise SkillError("physical obstruction: covering_depth_budget")
                pending.extend((other, level+1, (*ancestors, name)) for other in covers)
            else:
                exposed.append(name)
        return sorted(set(exposed), key=lambda n: (
            -max((box.bounds[1][2] for box in self.boxes(n)), default=0.) if not n.startswith("@geom:") else 0., n))

    def exposed(self, blockers, depth):
        candidates = self.exposed_candidates(blockers, depth)
        if not candidates:
            raise SkillError("physical obstruction: no_exposed_blocker")
        return candidates[0]

    @staticmethod
    def is_partner_reason(reason):
        return any(word in reason.lower() for word in ("robot", "another", "reserved", "moving"))

    def unavailable(self, name):
        rt = self.runtime
        if name.startswith("@geom:"):
            return "fixed_or_actor_geometry"
        intended, _ = self.intended()
        if name in intended:
            return "intended_support_protected"
        if name not in rt.materials:
            return "blocker_requires_other_manipulation_capability"
        if rt.material_recovery_state(name)[0] == "waste":
            measure = rt.material_measure(name)
            observations = self.binding.setdefault("obstruction_observations", [])
            if len(observations) < self.config["max_blockers"]:
                own = set(self.geoms(name))
                observations.append(dict(item=name, t=float(rt.data.time), position=rt.pos(name).tolist(),
                    speed_m_s=rt.speed(name), classification="waste", native_measure=dict(vars(measure)),
                    contacts=[dict(geoms=[int(c.geom1), int(c.geom2)], distance_m=float(c.dist),
                                   normal=np.asarray(c.frame[:3]).tolist())
                              for c in rt.data.contact[:rt.data.ncon]
                              if float(c.dist) <= .004 and own & {int(c.geom1), int(c.geom2)}],
                    clearance_only=True, goal_credit=False))
            if measure.hot or measure.in_discard:
                return "blocker_no_longer_recoverable"
        reason = partner_conflict(rt, self.actor, self.payload(name))
        if reason:
            return reason
        if rt.speed(name) >= .05:
            return "blocker_is_moving"
        if rt.pos(name)[2] < rt.surface-.04:
            return "blocker_below_reachable_worktop"
        for slot, entry in rt.sandwiches.items():
            if name not in entry.values():
                continue
            facts = rt.sandwich_facts(slot)
            role = next((r for r in ("bottom", "chocolate", "top") if entry.get(r) == name), None)
            from .recovery_motion import defective_materials
            invalid_exposed = name in defective_materials(rt, rt.attached()) and not self.covering(name)
            if facts["satisfied"] or (role and facts["checks"].get(role) and not invalid_exposed):
                return "valid_existing_layer_protected"
        return None

    def reserve(self, name, support, cell):
        """Expand this one atomic's existing lease, released by normal abort/end."""
        rt, owner = self.runtime, "actor:" + self.actor
        keys = {"material/"+name, "parking/"+support+"/"+str(cell)}
        conflicts = rt.claims.conflicts(owner, keys)
        if conflicts:
            raise SkillError("physical obstruction: temporary_support_reserved")
        lease_id = rt.leases.get((owner, "atomic"))
        if lease_id is None or lease_id not in rt.claims.leases:
            raise SkillError("physical obstruction: missing_original_atomic_lease")
        lease = rt.claims.leases[lease_id]
        lease.keys = tuple(sorted(set(lease.keys) | keys))
        rt.claims.history.append(dict(event="expanded", lease=lease_id, owner=owner,
                                      keys=sorted(keys), t=float(rt.data.time), note="obstruction recovery segment"))

    def receiving_floor(self, geom):
        """Actual convex box/mesh horizontal top polygon, never its enclosing rim AABB."""
        rt = self.runtime
        kind = rt.model.geom_type[geom]
        if kind == mujoco.mjtGeom.mjGEOM_BOX:
            local = np.asarray(list(product((-1., 1.), repeat=3))) * rt.model.geom_size[geom]
        elif kind == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = int(rt.model.geom_dataid[geom])
            start, count = int(rt.model.mesh_vertadr[mesh]), int(rt.model.mesh_vertnum[mesh])
            local = rt.model.mesh_vert[start:start+count]
        elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            r, h = (float(v) for v in rt.model.geom_size[geom, :2])
            t = np.linspace(0., 2*np.pi, 32, endpoint=False)
            local = np.array([[r*np.cos(a), r*np.sin(a), s*h] for s in (-1., 1.) for a in t])
        else:
            return None
        points = rt.data.geom_xpos[geom]+local@rt.data.geom_xmat[geom].reshape(3, 3).T
        top = float(points[:, 2].max())
        face = points[np.abs(points[:, 2]-top) <= 1e-6, :2]
        if len(face) < 3 or not np.all(np.isfinite(face)):
            return None
        try:
            hull = ConvexHull(face)
        except QhullError:
            return None
        return face[hull.vertices], hull.equations, top

    @staticmethod
    def floor_contains(boxes, floor, margin):
        """All conservative payload corners lie inside the real convex top."""
        _, edges, _ = floor
        signs = np.asarray(list(product((-1., 1.), repeat=3)))
        return all(np.all(((box.center+(signs*box.half)@box.rotation.T)[:, :2]
                           @ edges[:, :2].T)+edges[:, 2] <= -margin+1e-9) for box in boxes)

    def parking_bindings(self, name, supports=None):
        """Bounded measured candidates; public callers declare their own dishes."""
        rt = self.runtime
        actor = next(a for a in rt.actors if str(a["id"]) == self.actor)
        rotation = self.skills.level_of(self.skills.rotation(name))
        footprint = self.transformed(name, np.zeros(3), rotation)
        shape_low = np.min([box.bounds[0] for box in footprint], axis=0)
        candidates = []
        public = supports is not None
        supports = supports if public else [rt.support.bottom_support(int(self.binding["plate"]))]
        for support, geom in ((support, geom) for support in supports
                              for geom in sorted(rt.support.support_geoms(rt, support))):
            if public:
                floor = self.receiving_floor(geom)
                if floor is None:
                    continue
                polygon, _, top = floor
                lo, hi = polygon.min(0), polygon.max(0)
                axes = [np.linspace(lo[k], hi[k], 4) for k in (0, 1)]
                xy_candidates = [polygon.mean(0), *product(*axes)]
                for cell, xy in enumerate(xy_candidates):
                    target = np.r_[xy, top-shape_low[2]]
                    if self.floor_contains(self.transformed(name, target, rotation), floor,
                                           self.config["parking_margin_m"]):
                        candidates.append((support, geom, cell, target))
                continue
            box = self.geom_box(geom)
            low, high = box.bounds
            if abs(box.rotation[2, 2]) < .999:
                continue
            local = [CollisionBox(box.rotation.T @ b.center, b.half,
                                  box.rotation.T @ b.rotation, b.geom, b.owner) for b in footprint]
            local_low = np.min([b.bounds[0] for b in local], axis=0)
            local_high = np.max([b.bounds[1] for b in local], axis=0)
            half = np.maximum(-local_low[:2], local_high[:2])+self.config["parking_margin_m"]
            if np.any(box.half[:2] < half):
                continue
            axes = [np.linspace(-box.half[k]+half[k], box.half[k]-half[k], 4) for k in (0, 1)]
            for cell, xy in enumerate(product(*axes)):
                point = box.center+box.rotation @ np.r_[xy, 0.]
                candidates.append((support, geom, cell, np.r_[point[:2], high[2]-shape_low[2]]))
        world = self.world_boxes([name])
        original_goal = [] if public else self.original_goal_boxes()
        if public:
            candidates.sort(key=lambda candidate: (candidate[2], candidate[0], candidate[1]))
        for support, geom, cell, target in candidates[:self.config["max_support_candidates"]]:
            if partner_conflict(rt, self.actor, [name],
                                ([support] if public else [])+["parking/"+support+"/"+str(cell)]):
                continue
            support_geoms = {geom} if public else rt.support.support_geoms(rt, support)
            boxes = self.transformed(name, target, rotation)
            if any(b.intersects(goal, self.config["parking_margin_m"]) for b in boxes for goal in original_goal):
                continue
            if any(b.intersects(obstacle, self.config["clearance_m"] if public else self.config["parking_margin_m"])
                   for b in boxes for obstacle in world if obstacle.geom not in support_geoms):
                continue
            yield dict(actor=self.actor, side=actor["side"], task="ParkHeldMaterial", item=name, material=name,
                        park_support=support, park_cell=cell, park_target=target.tolist(),
                        park_floor_geom=int(geom), **(dict(public_material_parking=True) if public else {}),
                        park_rotation_world=rotation.tolist(), parking_geometry="measured_level_receiving_floor",
                        initial_position=rt.pos(name).tolist(),
                        intended_effect="retain this released ingredient on a free stable temporary support")

    def outside_partner_bands(self, name, target, rotation, margin=0.):
        """Payload footprint stays out of every other side's authored work band (Robot area)."""
        rt = self.runtime
        side = next(a["side"] for a in rt.actors if str(a["id"]) == self.actor)
        bands = (getattr(rt, "resolved", None) or {}).get("bands") or {}
        boxes = self.transformed(name, target, rotation)
        low = min(float(box.bounds[0][0]) for box in boxes)-margin
        high = max(float(box.bounds[1][0]) for box in boxes)+margin
        return not any(key not in (side, "shared") and low < float(band[1]) and high > float(band[0])
                       for key, band in bands.items())

    def worktop_parking_bindings(self, name):
        """Free level worktop area inside this actor's own work band.

        Last-resort temporary support when no measured dish cell is free. The
        floor is the real collidable counter top at the worktop height. Each
        candidate keeps the configured clearance from every other collidable
        geom near the payload level (dishes, boards, rods, food), a larger one
        from the heater fixture and from Robot geometry, and stays outside the
        authored rod put-down/discard regions and every partner work band. The
        payload AABB is used, so the test is conservative. No pose writes; the
        ordinary measured release gate and native support dwell still apply.
        """
        rt = self.runtime
        wcfg = dict(WORKTOP_PARKING_DEFAULTS, **(self.config.get("worktop_parking") or {}))
        if not wcfg["enabled"]:
            return
        actor = next(a for a in rt.actors if str(a["id"]) == self.actor)
        resolved = getattr(rt, "resolved", None) or {}
        band = (resolved.get("bands") or {}).get(actor["side"])
        table = resolved.get("table")
        if band is None or table is None:
            return
        model, data = rt.model, rt.data
        rotation = self.skills.level_of(self.skills.rotation(name))
        footprint = self.transformed(name, np.zeros(3), rotation)
        low = np.min([box.bounds[0] for box in footprint], axis=0)
        high = np.max([box.bounds[1] for box in footprint], axis=0)
        collidable = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        static = worktop_geom_classes(model, rt.prefix)
        floors = []
        for geom in static["counters"]:
            if not collidable[geom]:
                continue
            geom_name = model.geom(int(geom)).name or ""
            floor = self.receiving_floor(int(geom))
            if floor is not None and abs(floor[2]-float(rt.surface)) <= wcfg["surface_tolerance_m"]:
                floors.append((int(geom), geom_name, floor))
        if not floors:
            return
        top = max(floor[2] for _, _, floor in floors)
        margin, pitch = float(self.config["parking_margin_m"]), float(wcfg["grid_m"])
        xs = np.arange(float(band[0])-low[0]+margin, float(band[1])-high[0]-margin+1e-9, pitch)
        table_c, table_s = np.asarray(table["center_xy_m"], float), np.asarray(table["size_xy_m"], float)
        ys = np.arange(table_c[1]-table_s[1]/2-low[1]+margin, table_c[1]+table_s[1]/2-high[1]-margin+1e-9, pitch)
        if not len(xs) or not len(ys):
            return
        grid = np.array([(x, y) for x in xs for y in ys])
        excluded = {g for g, _, _ in floors} | set(self.geoms(name))
        for geoms in getattr(self.human, "hand_geoms", {}).values():
            excluded.update(int(g) for g in geoms)
        ids = np.array([g for g in np.flatnonzero(collidable) if int(g) not in excluded], int)
        rot = data.geom_xmat[ids].reshape(-1, 3, 3)
        centre = data.geom_xpos[ids]+np.einsum("nij,nj->ni", rot, model.geom_aabb[ids, :3])
        extent = np.einsum("nij,nj->ni", np.abs(rot), model.geom_aabb[ids, 3:])
        lo, hi = centre-extent, centre+extent
        near = (hi[:, 2] > top+1e-3) & (lo[:, 2] < top+(high[2]-low[2])+wcfg["vertical_clearance_m"])
        lo, hi, ids = lo[near], hi[near], ids[near]
        clearance = np.full(len(ids), float(wcfg["clearance_m"]))
        clearance[static["heater"][ids]] = max(float(wcfg["clearance_m"]), float(wcfg["heater_clearance_m"]))
        robot = static["robot"][ids]
        clearance[robot] = np.maximum(clearance[robot], float(wcfg["robot_clearance_m"]))
        p_lo, p_hi = grid[:, None, :]+low[:2], grid[:, None, :]+high[:2]
        blocked = np.any(np.all((p_hi+clearance[:, None] > lo[None, :, :2])
                                & (hi[None, :, :2]+clearance[:, None] > p_lo), axis=2), axis=1)
        regions = [z for z in (getattr(rt, "putdown", None) or {}).values()]
        discard = getattr(rt, "discard", None)
        if discard and "center_xy_m" in discard:
            regions.append(discard)
        for region in regions:
            c = np.asarray(region["center_xy_m"], float)
            half = np.asarray(region.get("size_xyz_m", region.get("size_xy_m"))[:2], float)/2+wcfg["region_clearance_m"]
            blocked |= np.all((grid+high[:2] > c-half) & (grid+low[:2] < c+half), axis=1)
        here = rt.pos(name)[:2]
        order = sorted(np.flatnonzero(~blocked), key=lambda i: (round(float(np.linalg.norm(grid[i]-here)), 6),
                                                                  float(grid[i][0]), float(grid[i][1])))
        found = 0
        for index in order:
            if found >= self.config["max_support_candidates"]:
                return
            xy = grid[index]
            for geom, geom_name, floor in floors:
                target = np.r_[xy, floor[2]-low[2]]
                boxes = self.transformed(name, target, rotation)
                if not self.floor_contains(boxes, floor, margin):
                    continue
                if partner_conflict(rt, self.actor, [name], [geom_name, "parking/"+geom_name+"/"+str(int(index))]):
                    break
                found += 1
                yield dict(actor=self.actor, side=actor["side"], task="ParkHeldMaterial", item=name, material=name,
                           park_support=geom_name, park_cell=int(index), park_target=target.tolist(),
                           park_floor_geom=int(geom), public_material_parking=True,
                           park_rotation_world=rotation.tolist(), parking_geometry="measured_level_receiving_floor",
                           parking_tier="worktop", park_description="free worktop area in the own work band",
                           release_gap_max_m=float(wcfg["release_gap_max_m"]),
                           initial_position=rt.pos(name).tolist(),
                           intended_effect="retain this released ingredient on a free stable temporary support")
                break

    def parking_binding(self, name):
        binding = next(self.parking_bindings(name), None)
        if binding is None:
            raise SkillError("physical obstruction: no_free_temporary_support")
        return binding

    def parking_release_reason(self, name, binding):
        """Measure the actual held pose before opening; never certify settling."""
        from .pose_contract import material_face_status
        rt, support = self.runtime, binding["park_support"]
        conflict = partner_conflict(rt, self.actor, [name], [support,
            "parking/"+support+"/"+str(binding["park_cell"])])
        if conflict:
            return conflict
        geom = binding["park_floor_geom"]
        if geom not in rt.support.support_geoms(rt, support):
            return "material parking receiving floor changed"
        floor = self.receiving_floor(geom)
        if floor is None:
            return "material parking requires a measured level receiving floor"
        if name not in self.human.attached:
            return "material parking lost its actual grasp before release"
        if not material_face_status(rt, name, support)["satisfied"]:
            return "material parking actual broad face is not flat"
        if np.linalg.norm(rt.pos(name)[:2]-np.asarray(binding["park_target"])[:2]) >= .025:
            return "material parking actual pose missed selected target"
        boxes = self.boxes(name)
        if not boxes:
            return "material parking payload geometry unknown"
        if not self.floor_contains(boxes, floor, self.config["parking_margin_m"]):
            return "material parking actual footprint crosses receiving floor"
        for box in boxes:
            if any(box.intersects(other, self.config["clearance_m"])
                   for other in self.world_boxes([name]) if other.geom != geom):
                return "material parking actual payload has an obstruction"
        gap = min(box.bounds[0][2] for box in boxes)-floor[2]
        if not -.001 <= gap <= float(binding.get("release_gap_max_m", .01)):
            return "material parking actual release height is uncertified"
        return None

    def original_goal_boxes(self):
        return self.transformed(self.item, self.target(),
                                self.skills.material_rotation(self.task, int(self.binding["plate"])))

    def parking_phases(self, name):
        binding = self.parking_binding(name)
        self.reserve(name, binding["park_support"], binding["park_cell"])
        from .repair import RepairSkills
        started = float(self.runtime.data.time)

        def reason():
            rt = self.runtime
            conflict = partner_conflict(rt, self.actor, [name], [
                "parking/"+binding["park_support"]+"/"+str(binding["park_cell"])])
            if conflict:
                return "physical obstruction: " + conflict
            support = rt.support.support_geoms(rt, binding["park_support"])
            rotation = self.skills.level_of(self.skills.rotation(name))
            boxes = self.transformed(name, binding["park_target"], rotation)
            for box in boxes:
                for other in self.world_boxes([name]):
                    if other.geom not in support and box.intersects(other, self.config["parking_margin_m"]):
                        return "physical obstruction: temporary_support_became_occupied"
            return None

        def guard(h):
            failure = reason()
            if failure:
                raise SkillError(failure)

        def begin(h):
            h.release_checks[name] = reason
            self.runtime.events.append(dict(kind="human_recovery_segment_progress",
                action="plan measured material parking", original_task=self.task, item=name,
                t=float(self.runtime.data.time), scope="current_segment", final_effect_pending=True,
                future_segments_verified=False, goal_credit=False,
                parking_binding={key: binding[key] for key in ("park_support", "park_cell", "park_target",
                    "park_rotation_world", "parking_geometry")},
                actual_position=self.runtime.pos(name).tolist(),
                actual_rotation=self.skills.rotation(name).tolist(), actual_held=sorted(h.attached),
                verification=dict(motion_ok=False, task_satisfied=False, support_valid=False)))

        def witnessed(h):
            ok, evidence = self.runtime.satisfied("ParkHeldMaterial", name, set(h.attached), binding)
            if not ok:
                raise SkillError("physical obstruction: temporary_support_native_failure")
            h.release_checks.pop(name, None)
            state, reason = self.runtime.material_recovery_state(name)
            self.runtime.events.append(dict(kind="obstruction_native_segment", action="ParkHeldMaterial",
                item=name, begin=started, end=float(self.runtime.data.time), native=evidence,
                original_task=self.task, goal_credit=False,
                after_park_classification=dict(state=state, reason=reason), recipe_reuse_credit=False))

        phases = self.skills.continuation(RepairSkills._plan(self.skills, "ParkHeldMaterial", name, binding))
        return [dict(kind="call", fn=begin), *[p for phase in phases
                for p in (dict(kind="call", fn=guard), phase)], dict(kind="call", fn=witnessed)]

    def clearance_phases(self, name):
        """Ordinary capture/lift and parking, one actual attachment at a time."""
        from .repair import RepairSkills
        binding = dict(actor=self.actor, item=name, material=name, task="TakeOffSmoresLayer",
                       original_task=self.task,
                       initial_position=self.runtime.pos(name).tolist(),
                       intended_effect="lift one exposed physical obstruction", recovery_context=[name])
        parking = self.parking_binding(name)
        self.reserve(name, parking["park_support"], parking["park_cell"])

        def guard(h):
            reason = self.unavailable(name) if name not in h.attached else partner_conflict(self.runtime, self.actor, [name])
            if reason:
                raise SkillError("physical obstruction: " + reason)

        take = self.skills.continuation(RepairSkills._plan(self.skills, "TakeOffSmoresLayer", name, binding))

        def park(h):
            h.queue[:0] = self.parking_phases(name)

        return [p for phase in take for p in (dict(kind="call", fn=guard), phase)] + [dict(kind="call", fn=park)]

    def moved_bookkeeping(self, name):
        """Native parking already witnessed; do not complete a nested atomic."""
        rt = self.runtime
        for entry in rt.sandwiches.values():
            for role in ("bottom", "chocolate", "top"):
                if entry.get(role) == name:
                    entry[role] = None
        rt.material_used.discard(name)

    def material_extraction(self, name):
        if name not in self.runtime.materials:
            return None
        from .material_extraction import MaterialExtraction
        try:
            return MaterialExtraction(self, name)
        except SkillError:
            return None


def misplaced_exposed_materials(runtime, aid, config):
    """Geometry-based public repair offers, independent of recognized slot roles."""
    from types import SimpleNamespace

    actor = next(a for a in runtime.actors if str(a["id"]) == str(aid))
    names = sorted(runtime.materials)
    if len(names) > config["max_blockers"]:
        return []
    if not names or not runtime.sandwiches:
        return []
    adapter = SmoresObstructionAdapter(SimpleNamespace(runtime=runtime, human=actor["human"]),
        "PlaceBottomCracker", dict(actor=str(aid), material=names[0], item=names[0],
                                   plate=min(runtime.sandwiches)), config)
    out = []
    for name in names:
        source = runtime.materials[name]
        if source.get("source_container") and runtime.material_in_supply(name):
            continue
        if adapter.unavailable(name) or adapter.covering(name):
            continue
        out.append(name)
    return out
