"""Short measured separation of a Human material from released movable clutter.

Try native motion first. Optional fallback leases only the observed geom pairs,
uses the shared lifecycle, and certifies a short separating displacement. This
does not manipulate the blocking rod or change its mount or thermal history.
"""

from copy import deepcopy
from contextlib import nullcontext
import mujoco
import numpy as np

from cooke.human.human_recovery_pair_lease import HumanRecoveryPairLease
from cooke.human.human_skills import SkillError
from .repair import partner_conflict

DISTURBED_FOOD_SPEED_M_S = .05
DISTURBED_FOOD_RADIUS_M = .01
DISTURBED_FOOD_SETTLE_S = 1.5


def disturbed_food(adapter, name):
    """Released, unowned food near the held payload that is still moving.

    Derived from native geom distance, speed, grasp state and partner
    ownership only; never from identifiers. Actors, fixtures and food held or
    touched by another actor never count. Returns {food name: speed}.
    """
    rt = adapter.runtime
    speed = getattr(rt, "speed", None)
    if speed is None:
        return {}
    members = list(adapter.payload(name))
    own = {geom for member in members for geom in adapter.geoms(member)}
    rods = {part: [rod["skewer"], rod["marshmallow"]] for rod in (getattr(rt, "items", None) or {}).values()
            for part in (rod["skewer"], rod["marshmallow"])}
    held = set(rt.attached()) | set(getattr(rt, "external_held", ()) or ())
    out, seen = {}, set()
    for other, label in sorted(adapter._geom_owners.items()):
        if other in own or label in members:
            continue
        names = rods.get(label, [label] if label in rt.materials else None)
        if names is None or held & set(names):
            continue
        moving = max(float(speed(n)) for n in names)
        if not np.isfinite(moving) or moving < DISTURBED_FOOD_SPEED_M_S:
            continue
        near = min(float(mujoco.mj_geomDistance(rt.model, rt.data, geom, int(other),
                                                DISTURBED_FOOD_RADIUS_M+.001, None)) for geom in own)
        if not np.isfinite(near) or near > DISTURBED_FOOD_RADIUS_M:
            continue
        key = tuple(names)
        if key in seen:
            continue
        seen.add(key)
        if partner_conflict(rt, adapter.actor, names):
            continue
        out[label] = moving
    return out


def settle_disturbed_food_then(adapter, name, expectation, readmit, *, segment=None):
    """Phases for one bounded still hold while jostled food settles, then ``readmit``.

    Returns None (the caller refuses as before) when nothing nearby moves or
    the single retry was used. Nothing is leased or written here; the
    readmitted segment is checked again from the actual settled world.
    """
    if expectation.get("disturbed_food_settled"):
        return None
    moving = disturbed_food(adapter, name)
    if not moving:
        return None
    expectation["disturbed_food_settled"] = True
    rt = adapter.runtime
    rt.events.append(dict(kind="human_disturbed_food_settle_wait", t=float(rt.data.time), actor=adapter.actor,
        item=name, segment=segment, moving_food=dict(moving), speed_bound_m_s=DISTURBED_FOOD_SPEED_M_S,
        radius_m=DISTURBED_FOOD_RADIUS_M, timeout_s=DISTURBED_FOOD_SETTLE_S, retries=1, goal_credit=False))
    names = sorted(moving)

    def settled(h):
        return all(float(rt.speed(n)) < DISTURBED_FOOD_SPEED_M_S for n in names)
    return [dict(kind="hold", name="hold still while jostled food settles", activity="wait",
                 until=settled, timeout=DISTURBED_FOOD_SETTLE_S, required=False),
            dict(kind="call", fn=readmit)]


class MaterialExtractionLease(HumanRecoveryPairLease):
    """Caller-specific physical bounds on the shared lease; no callback owner."""

    def __init__(self, extraction, policy):
        self.extraction = extraction
        super().__init__(policy, "material/"+extraction.name, extraction.pairs,
            actor=extraction.adapter.actor, phase="short_material_separation", duration_s=1.,
            emit=self.emit_event, max_displacement_m=.03, max_rotation_deg=15.)

    def emit_event(self, kind, **event):
        rt = self.extraction.adapter.runtime
        rt.events.append(dict(kind=kind, t=float(rt.data.time),
            elapsed_s=max(0., float(rt.data.time)-(self.started if self.started is not None else float(rt.data.time))), **event))

    def tick(self, now, *, active=True, separated=True):
        if self.active:
            reason = self.extraction.violation()
            if reason:
                self.close(reason)
                raise SkillError("physical obstruction: " + reason)
            separated = self.extraction.separated()
            if separated:
                self.close("identified material pairs separated")
        return super().tick(now, active=active, separated=separated)


class MaterialExtraction:
    """Capability-limited material extraction; runtime names are data, not rules."""

    shallow_overlap_m = .006

    def __init__(self, adapter, name):
        self.adapter, self.name = adapter, name
        self.pairs, self.normals, self.initial = set(), [], {}
        self.blockers = set()
        self.blocker_payloads = []
        self.origin = adapter.runtime.pos(name)
        self.initial_rotation = adapter.runtime.data.xmat[adapter.runtime.body(name)].reshape(3, 3).copy()
        self.direction = None
        self.normal_attempted, self.fallback_used = False, False
        self.finished = None
        rt = adapter.runtime
        actor = next((row for row in rt.actors if str(row["id"]) == str(adapter.actor)), {})
        if actor.get("kind", "human") != "human" or actor.get("human") is not adapter.human:
            raise SkillError("material extraction assistance requires the actual Human actor")
        own = set(adapter.geoms(name))
        protected, _ = adapter.intended()
        rods = {n for rod in rt.items.values() for n in (rod["skewer"], rod["marshmallow"])}
        for contact in rt.data.contact[:rt.data.ncon]:
            first, second = int(contact.geom1), int(contact.geom2)
            if (first in own) == (second in own) or float(contact.dist) > .0002:
                continue
            other = second if first in own else first
            label = adapter._geom_owners.get(other)
            if label in protected:
                continue
            if label in rods:
                rod = next(rod for rod in rt.items.values() if label in (rod["skewer"], rod["marshmallow"]))
                names = [rod["skewer"], rod["marshmallow"]]
                if any(rod["skewer"] == rt.items[e["skewer"]]["skewer"] and rt.sandwich_facts(slot)["satisfied"]
                       for slot, e in rt.sandwiches.items() if e.get("skewer") is not None):
                    continue
            elif label in rt.materials and adapter.unavailable(label) is None:
                measure = rt.material_measure(label)
                if measure.hot or measure.in_discard:
                    continue
                names = [label]
            else:
                continue
            if partner_conflict(rt, adapter.actor, names):
                continue
            if any(n in rt.attached() for n in names):
                continue
            pair = tuple(sorted((first, second)))
            self.pairs.add(pair)
            self.blockers.add(label)
            self.blocker_payloads.append(names)
            self.initial[pair] = min(self.initial.get(pair, 0.), float(contact.dist))
            self.normals.append(np.array(contact.frame[:3], float) * (-1. if first in own else 1.))
        if not self.pairs or len(self.pairs) > 2 or min(self.initial.values()) < -self.shallow_overlap_m:
            raise SkillError("physical obstruction: no_authorized_shallow_material_rod_pairs")

    def payload_followers(self):
        """(qpos address, live position) of other free members of the held payload.

        Only a mounted rod has one (its marshmallow); a single material has none.
        """
        rt = self.adapter.runtime
        rows = []
        for member in self.adapter.payload(self.name):
            joint = int(rt.model.body_jntadr[rt.body(member)])
            if member == self.name or joint < 0 or rt.model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
                continue
            rows.append((int(rt.model.jnt_qposadr[joint]), rt.pos(member).copy()))
        return rows

    def place_followers(self, scratch, position, rotation):
        """Carry other payload members rigidly with the held body in a private scratch only."""
        rt = self.adapter.runtime
        origin = rt.pos(self.name)
        delta = np.asarray(rotation)@rt.data.xmat[rt.body(self.name)].reshape(3, 3).T
        for member in self.adapter.payload(self.name):
            body = rt.body(member)
            joint = int(rt.model.body_jntadr[body])
            if member == self.name or joint < 0 or rt.model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
                continue
            address = int(rt.model.jnt_qposadr[joint])
            scratch.qpos[address:address+3] = np.asarray(position)+delta@(rt.pos(member)-origin)
            quaternion = np.empty(4)
            mujoco.mju_mat2Quat(quaternion, (delta@rt.data.xmat[body].reshape(3, 3)).reshape(9))
            scratch.qpos[address+3:address+7] = quaternion

    def distances(self):
        rt = self.adapter.runtime
        return {pair: float(mujoco.mj_geomDistance(rt.model, rt.data, *pair, .05, None)) for pair in self.pairs}

    def minimum_allowed_gap(self, pair):
        from cooke.human.human_recovery_pair_lease import recovery_pair_excluded
        if pair in self.pairs and recovery_pair_excluded(self.adapter.human, *pair):
            return -self.shallow_overlap_m
        return self.initial[pair]-.001

    def separated(self):
        return all(distance >= self.adapter.config["clearance_m"] for distance in self.distances().values())

    def violation(self):
        rt, human = self.adapter.runtime, self.adapter.human
        if self.name not in human.attached:
            return "extraction_grasp_lost"
        if np.linalg.norm(rt.pos(self.name)-self.origin) > .030001:
            return "extraction_displacement_exceeds_30mm"
        rotation = rt.data.xmat[rt.body(self.name)].reshape(3, 3)
        angle = np.degrees(np.arccos(np.clip((np.trace(rotation@self.initial_rotation.T)-1)/2, -1., 1.)))
        if angle > 15.:
            return "extraction_rotation_exceeds_15deg"
        if self.direction is not None and float((rt.pos(self.name)-self.origin)@self.direction) < -.001:
            return "extraction_progress_not_separating"
        if any(distance < self.minimum_allowed_gap(pair) for pair, distance in self.distances().items()):
            return "extraction_penetration_worsened"
        if partner_conflict(rt, self.adapter.actor, [self.name]):
            return "extraction_material_became_owned"
        for names in self.blocker_payloads:
            if partner_conflict(rt, self.adapter.actor, names):
                return "extraction_blocker_became_owned"
        return None

    def target(self):
        direction = np.sum(self.normals, axis=0)
        direction[2] = max(0., direction[2])
        length = np.linalg.norm(direction)
        if length < 1e-8:
            raise SkillError("physical obstruction: incompatible_tangle_normals")
        direction /= length
        self.direction = direction.copy()
        alignments = [float(direction @ normal) for normal in self.normals]
        if min(alignments) < .25:
            raise SkillError("physical obstruction: no_short_separating_direction")
        distance = max(-min(self.initial.values())+.002, .004)/min(alignments)
        if distance > .03:
            raise SkillError("physical obstruction: separating_route_exceeds_30mm")
        goal = self.origin+direction*distance
        rt = self.adapter.runtime
        rotation = rt.data.xmat[rt.body(self.name)].reshape(3, 3).copy()
        world = self.adapter.world_boxes([self.name])
        source_low = min(b.bounds[0][2] for b in self.adapter.boxes(self.name))
        for t in np.linspace(0., 1., 9):
            for carried in self.adapter.transformed(self.name, self.origin+(goal-self.origin)*t, rotation):
                low, _ = carried.bounds
                for other in world:
                    if tuple(sorted((carried.geom, other.geom))) in self.pairs:
                        continue
                    if other.bounds[1][2] <= source_low+.001 and low[2] >= source_low-.001:
                        continue
                    if carried.intersects(other, self.adapter.config["clearance_m"]):
                        raise SkillError("physical obstruction: extraction_hits_unrelated_geometry")
        return goal, rotation

    def phases(self, finished, *, fallback=False):
        self.finished = finished
        adapter, human, skills = self.adapter, self.adapter.human, self.adapter.skills
        name = self.name
        phases = []
        if name not in human.attached:
            hand = skills.band.food_hand
            human.grab_points[name] = lambda: skills.position(name)+[0., 0., .004]
            phases += skills.home_first(hand, lambda h: h.frame.point(skills.position(name)))
            phases += skills.walk_to_work(lambda h: h.frame.point(skills.position(name)), hand=hand, grasp=True)
            phases += skills.safe_pick(name, hand)

        def prepare(h):
            if fallback and not getattr(h, "recovery_pair_lifecycle", False):
                raise SkillError("physical obstruction: recovery_pair_lifecycle_unavailable")
            self.origin = adapter.runtime.pos(name)
            if self.separated():
                finished(h)
                return
            self.motion_service = MaterialExtractionMotion(self, finished)
            self.motion_service.begin(h)

        return skills.continuation([*phases, skills.call(prepare)])

    def retry(self, human, reason, now):
        return False


class SourceMaterialExtraction(MaterialExtraction):
    """Explicit Human assistance after a refused initial material lift.

    The existing normal/assisted controller can correct the Human attachment
    upward by at most30mm. Both that correction and the subsequent ordinary
    lift must be checked together. The measured grasp is rejoined after the
    lift; neither recipe targets nor native product predicates are changed.
    """

    separating_prefix = True
    shallow_pass_m = .01

    def __init__(self, adapter, name, source_pairs, obstruction, *, initial_support=False):
        rt, human = adapter.runtime, adapter.human
        actor = next((row for row in rt.actors if str(row["id"]) == str(adapter.actor)), {})
        in_supply = name in rt.materials and rt.material_in_supply(name)
        current_supports = set()
        current_bodies = set()
        stack = {}
        members = list(adapter.payload(name))
        rod = (name not in rt.materials and len(members) > 1
               and any(row["skewer"] == name for row in (getattr(rt, "items", None) or {}).values()))
        if initial_support and (name in rt.materials or rod):
            from .recovery_geometry import observed_support_geoms
            current_supports = observed_support_geoms(adapter, name)
            current_bodies = {int(rt.model.geom_bodyid[g]) for g in current_supports}
            if name in rt.materials:
                measure = rt.material_measure(name)
                if measure.hot or measure.in_discard:
                    raise SkillError("initial support assistance requires a cold non-discarded material")
            if not in_supply:
                stack = self.stack_support_pairs(adapter, name)
        self.stack_pairs = dict(stack)
        if (actor.get("kind", "human") != "human" or actor.get("human") is not human
                or name not in human.attached or (members != [name] and not rod)
                or (name not in rt.materials and not rod) or not (in_supply or current_supports or stack)
                or (rod and not stack)
                or (not initial_support and (name in rt.material_used or rt.in_assembly(name)))
                or partner_conflict(rt, adapter.actor, members)):
            raise SkillError("source assistance requires an owned Human source-material grasp")
        self.adapter, self.name = adapter, name
        self.origin = rt.pos(name).copy()
        self.initial_rotation = adapter.skills.rotation(name).copy()
        self.hand = human.attached[name][0]
        self.measured_grasp = deepcopy(human.attached[name])
        self.pairs = {tuple(sorted(map(int, pair))) for pair in source_pairs}
        self.container_pair = False
        own = {geom for member in members for geom in adapter.geoms(member)}
        if not in_supply:
            from .recovery_geometry import fixed_geometry
            if any(not fixed_geometry(adapter, other) or int(rt.model.geom_bodyid[other]) not in current_bodies
                   for pair in self.pairs for other in set(pair)-own):
                raise SkillError("initial support assistance refuses geometry outside observed fixed support")
        stack_geoms = {g for pair in stack for g in pair} - own
        if obstruction and int(obstruction["obstacle"]["geom_id"]) in stack_geoms:
            gap, upper = obstruction.get("native_gap_m"), .0002
            if gap is None and rod:
                upper = .001
                gap = float(mujoco.mj_geomDistance(rt.model, rt.data, int(obstruction["payload"]["geom_id"]),
                                                   int(obstruction["obstacle"]["geom_id"]), .05, None))
            if gap is None or not np.isfinite(gap) or not -self.shallow_pass_m <= gap <= upper:
                raise SkillError("stacked support assistance refuses a deep or unknown overlap")
            self.pairs.add(tuple(sorted((int(obstruction["payload"]["geom_id"]),
                                         int(obstruction["obstacle"]["geom_id"])))))
        elif obstruction:
            geom = int(obstruction["obstacle"]["geom_id"])
            body = int(rt.model.geom_bodyid[geom])
            while body and not rt.model.body_jntnum[body]:
                body = int(rt.model.body_parentid[body])
            box = adapter.geom_box(geom)
            low, high = box.bounds
            gap = obstruction.get("native_gap_m")
            if not in_supply and int(rt.model.geom_bodyid[geom]) not in current_bodies:
                raise SkillError("initial support assistance refuses an unrelated fixture")
            horizontal_support = (rt.model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX
                and abs(float(box.rotation[2, 2])) >= .95 and self.source_overlaps_support(box)
                and high[2] <= self.origin[2]+.01)
            container = False
            source = rt.materials.get(name, {}).get("source_container") if in_supply else None
            if source and not body and geom not in adapter._geom_owners:
                try:
                    container_bodies = {int(rt.model.geom_bodyid[g]) for g in rt.support.support_geoms(rt, source)}
                except Exception:
                    container_bodies = set()
                container = (int(rt.model.geom_bodyid[geom]) in container_bodies - {0}
                             and high[2] <= self.origin[2]+.03)
            self.container_pair = bool(container and not horizontal_support)
            if (body or geom in adapter._geom_owners or not (horizontal_support or container)
                    or gap is None or not -.01 <= gap <= .0002):
                raise SkillError("source assistance refuses unrelated or non-support geometry")
            self.pairs.add(tuple(sorted((int(obstruction["payload"]["geom_id"]), geom))))
        self.pairs.update(stack)
        if not self.pairs or len(self.pairs) > 6 or any(len(set(pair) & own) != 1 for pair in self.pairs):
            raise SkillError("source assistance exact-pair budget or payload mismatch")
        from cooke.human.contact_rules import _geometry_roles
        _, actor_geoms = _geometry_roles(rt.model)
        if any(actor_geoms[g] for pair in self.pairs for g in pair):
            raise SkillError("source assistance cannot mask Robot or Human geometry")
        from .recovery_geometry import heat_apparatus_geometry
        if any(heat_apparatus_geometry(adapter, g) for pair in self.pairs for g in set(pair)-own):
            raise SkillError("source assistance cannot mask heating apparatus geometry")
        self.blockers = {adapter._geom_owners[g] for pair in self.pairs for g in pair
                         if g not in own and g in adapter._geom_owners}
        rods = {part: [rod["skewer"], rod["marshmallow"]] for rod in (getattr(rt, "items", None) or {}).values()
                for part in (rod["skewer"], rod["marshmallow"])}
        self.blocker_payloads = [rods.get(other, [other]) for other in sorted(self.blockers)]
        if any(partner_conflict(rt, adapter.actor, names) for names in self.blocker_payloads):
            raise SkillError("source assistance cannot mask another actor's material")
        self.initial = self.distances()
        if any(not np.isfinite(gap) or gap < -.01 for gap in self.initial.values()):
            raise SkillError("source assistance initial overlap exceeds10mm")
        self.direction = np.array([0., 0., 1.])
        self.minimum_height = self.origin[2]-.01
        self.normal_attempted, self.fallback_used, self.finished = False, False, None

    def source_overlaps_support(self, box):
        low, high = box.bounds
        return not (np.any(self.origin[:2] < low[:2]-.01) or np.any(self.origin[:2] > high[:2]+.01))

    def stack_support_pairs(self, adapter, name):
        """Measured released food currently holding this piece up from below.

        A pair qualifies only from an actual native contact: penetration at
        most shallow_pass_m, the contact normal lifting the held piece
        (z >= .5, the same rule as observed fixed supports), and the other
        geom centred below the held geom. The other geom must belong to a
        released ingredient or rod (skewer/marshmallow) that no actor holds,
        claims or touches with the Robot. Actor and heating geometry never
        qualify. No identifier or coordinate is special-cased.
        Returns {(geom, geom): owner}.
        """
        rt = adapter.runtime
        members = list(adapter.payload(name))
        own = {geom for member in members for geom in adapter.geoms(member)}
        from cooke.human.contact_rules import _geometry_roles
        from .recovery_geometry import heat_apparatus_geometry
        _, actor_geoms = _geometry_roles(rt.model)
        rods = {part: [rod["skewer"], rod["marshmallow"]] for rod in (getattr(rt, "items", None) or {}).values()
                for part in (rod["skewer"], rod["marshmallow"])}
        held = set(rt.attached())
        result = {}
        for contact in rt.data.contact[:rt.data.ncon]:
            first, second = int(contact.geom1), int(contact.geom2)
            if (first in own) == (second in own) or not -self.shallow_pass_m <= float(contact.dist) <= .001:
                continue
            payload, other = (first, second) if first in own else (second, first)
            label = adapter._geom_owners.get(other)
            if label is None or label == name or label in members or actor_geoms[other]:
                continue
            names = rods.get(label, [label] if label in rt.materials else None)
            if names is None or held & set(names):
                continue
            lift = np.asarray(contact.frame[:3], float)*(-1. if first in own else 1.)
            below = min(float(rt.data.geom_xpos[other][2]), float(contact.pos[2]))
            if not np.all(np.isfinite(lift)) or lift[2] < .5 or below >= float(rt.data.geom_xpos[payload][2]):
                continue
            if heat_apparatus_geometry(adapter, other) or partner_conflict(rt, adapter.actor, names):
                continue
            result[tuple(sorted((payload, other)))] = label
        return result

    wide_radius_m, max_wide_pairs = .005, 8

    def widen_pairs(self):
        """Last resort: also lease released food/rod geoms touching or within wide_radius_m.

        Used only after the ordinary and support-only assisted candidates are
        refused. Each added pair is released, settled, unclaimed food without
        Robot contact and outside the heater (released_food_clearance_pair);
        overlaps deeper than shallow_pass_m are never added. Actors, fixtures
        and heating apparatus remain strictly checked by check_translation.
        """
        from .recovery_geometry import released_food_clearance_pair
        adapter, rt = self.adapter, self.adapter.runtime
        members = list(adapter.payload(self.name))
        own = {geom for member in members for geom in adapter.geoms(member)}
        added = {}
        for other, label in sorted(adapter._geom_owners.items()):
            if other in own or label in members or not released_food_clearance_pair(adapter, None, other):
                continue
            for geom in sorted(own):
                pair = tuple(sorted((geom, int(other))))
                if pair in self.pairs:
                    continue
                gap = float(mujoco.mj_geomDistance(rt.model, rt.data, geom, int(other), self.wide_radius_m+.001, None))
                if np.isfinite(gap) and -self.shallow_pass_m <= gap <= self.wide_radius_m:
                    added[pair] = label
        if not added or len(added) > self.max_wide_pairs:
            return {}
        self.pairs.update(added)
        rods = {part: [rod["skewer"], rod["marshmallow"]] for rod in (getattr(rt, "items", None) or {}).values()
                for part in (rod["skewer"], rod["marshmallow"])}
        self.blockers |= set(added.values())
        self.blocker_payloads = [rods.get(other, [other]) for other in sorted(self.blockers)]
        self.initial = self.distances()
        self.wide_pairs = dict(added)
        return added

    def minimum_allowed_gap(self, pair):
        return -.01

    def target(self):
        return self.origin+np.array([0., 0., .08]), self.initial_rotation.copy()

    def separated(self):
        return (self.adapter.runtime.pos(self.name)[2]-self.origin[2] >= .01
                and super().separated())

    def violation(self):
        rt, human = self.adapter.runtime, self.adapter.human
        if self.name not in human.attached or human.attached[self.name][0] != self.hand:
            return "extraction_grasp_lost"
        delta = rt.pos(self.name)-self.origin
        rotation = self.adapter.skills.rotation(self.name)
        angle = np.degrees(np.arccos(np.clip((np.trace(rotation@self.initial_rotation.T)-1)/2, -1., 1.)))
        if (not np.all(np.isfinite(delta)) or not np.isfinite(angle)
                or np.linalg.norm(delta) > .030001 or delta[2] < -.01 or angle > 15.):
            return "source_assistance_excursion_or_rotation_bound"
        if any(not np.isfinite(gap) or gap < -.01 for gap in self.distances().values()):
            return "source_assistance_overlap_exceeds10mm"
        if any(partner_conflict(rt, self.adapter.actor, names)
               for names in [list(self.adapter.payload(self.name)), *([n] for n in self.blockers),
                             *self.blocker_payloads]):
            return "source_assistance_material_became_owned"
        return None

    def correction_phases(self, relative, *, rejoin=False):
        """Smooth, source-only Human coupling correction through existing carry."""
        h, skills, rt = self.adapter.human, self.adapter.skills, self.adapter.runtime
        hand, start, rotation = deepcopy(h.attached[self.name])
        relative = np.asarray(relative, float)
        if (hand != self.hand or not np.all(np.isfinite(relative))
                or np.linalg.norm(relative-start) > .030001
                or np.linalg.norm(relative-self.measured_grasp[1]) > .030001):
            raise SkillError("source attachment correction exceeds30mm or changes hand")
        phases = []
        increments = max(4, int(np.ceil(np.linalg.norm(relative-start)/.001)))
        for fraction in np.linspace(0., 1., increments+1)[1:]:
            def apply(driver, fraction=fraction):
                from cooke.human.human_eef import GRAB_RADIUS_M
                driver.validate_attachment_access(hand, self.name)
                if self.name not in driver.attached or driver.attached[self.name][0] != hand:
                    raise SkillError("source attachment correction lost its actual grasp")
                if partner_conflict(rt, self.adapter.actor, [self.name, *self.blockers]):
                    raise SkillError("source attachment correction ownership changed")
                current = driver.attached[self.name]
                if not np.allclose(current[2], rotation, atol=1e-8):
                    raise SkillError("source attachment correction rotation changed")
                target = start+(relative-start)*fraction
                delta = driver._hand_pose(hand)[1]@(target-current[1])
                if not rejoin and (delta[2] < -1e-6 or np.linalg.norm(delta[:2]) > .0001):
                    raise SkillError("source attachment correction is no longer WORLD-UP")
                grab = driver.frame.world_point(driver.objects_h()[self.name])+delta
                pinch_gap = float(np.linalg.norm(driver.measured_pinch(hand)-grab))
                if not np.isfinite(pinch_gap) or pinch_gap >= GRAB_RADIUS_M:
                    raise SkillError("source attachment correction exceeds actual grab radius")
                self.check_translation(delta, assisted=not rejoin, require_separated=fraction == 1.)
                if not rejoin and self.violation():
                    raise SkillError("source attachment correction lost bounded source state")
                before = rt.pos(self.name).copy()
                driver.attached[self.name] = (hand, target.copy(), rotation.copy())
                driver._carry()
                mujoco.mj_kinematics(rt.model, rt.data)
                self.check_translation(np.zeros(3), assisted=not rejoin, require_separated=fraction == 1.)
                if not rejoin and self.violation():
                    raise SkillError("source attachment correction exceeded actual source bounds")
                rt.events.append(dict(kind="human_source_attachment_correction", item=self.name,
                    actor=self.adapter.actor, t=float(rt.data.time), rejoin=rejoin, fraction=fraction,
                    actual_world_delta_m=(rt.pos(self.name)-before).tolist(),
                    relative_position_m=driver.attached[self.name][1].tolist(),
                    measured_relative_position_m=self.measured_grasp[1].tolist(),
                    object_hand_delta_m=float(np.linalg.norm(driver.attached[self.name][1]-self.measured_grasp[1])),
                    actual_pinch_gap_m=pinch_gap,
                    native_selected_gap_m={":".join(map(str, p)): d for p, d in self.distances().items()},
                    goal_credit=False, thermal_state_writes=False))
            phases.extend([skills.call(apply), dict(skills.pause(.01), source_attachment_correction=True)])
        return phases

    def rejoin(self, human, finished):
        """Restore measured coupling only after a fresh native-clear lift."""
        hand, relative, _ = human.attached[self.name]
        delta = human._hand_pose(hand)[1]@(self.measured_grasp[1]-relative)
        self.check_translation(delta, assisted=False)
        def restored(driver):
            actual = driver.attached.get(self.name)
            if (actual is None or actual[0] != self.hand
                    or not np.allclose(actual[1], self.measured_grasp[1], atol=1e-8)
                    or not np.allclose(actual[2], self.measured_grasp[2], atol=1e-8)):
                raise SkillError("source attachment correction did not rejoin measured grasp")
            driver.sync_pose()
            driver.wrist_rotation[self.hand] = driver.frame.rotation(driver._hand_pose(self.hand)[1])
            rt = self.adapter.runtime
            rt.events.append(dict(kind="human_source_attachment_rejoined", item=self.name,
                actor=self.adapter.actor, t=float(rt.data.time), relative_position_m=actual[1].tolist(),
                measured_relative_position_m=self.measured_grasp[1].tolist(),
                native_selected_gap_m={":".join(map(str, p)): d for p, d in self.distances().items()},
                goal_credit=False, thermal_state_writes=False))
            finished(driver)
        human.queue[:0] = [*self.correction_phases(self.measured_grasp[1], rejoin=True),
                          self.adapter.skills.call(restored)]

    def check_translation(self, delta, *, assisted, require_separated=True):
        """Private continuous OBB and native-gap check for a fixed held shift."""
        rt = self.adapter.runtime
        delta = np.asarray(delta, float)
        if not np.all(np.isfinite(delta)) or np.linalg.norm(delta) > .030001:
            raise SkillError("source attachment correction exceeds30mm")
        scratch = mujoco.MjData(rt.model)
        scratch.qpos[:] = rt.data.qpos
        scratch.mocap_pos[:] = rt.data.mocap_pos
        scratch.mocap_quat[:] = rt.data.mocap_quat
        from .recovery_geometry import NativeClearance
        narrow = NativeClearance(self.adapter, scratch, allow_loose=True)
        members = list(self.adapter.payload(self.name))
        world = self.adapter.world_boxes(members)
        for carried in [box for member in members for box in self.adapter.boxes(member)]:
            for other in world:
                from cooke.human.human_recovery_pair_lease import recovery_pair_excluded
                if recovery_pair_excluded(self.adapter.human, carried.geom, other.geom):
                    continue
                if assisted and tuple(sorted((carried.geom, other.geom))) in self.pairs:
                    continue
                if carried.sweeps_into(delta, other, .0002):
                    start = rt.pos(self.name), self.adapter.skills.rotation(self.name)
                    radius = np.linalg.norm(carried.center-start[0])+np.linalg.norm(carried.half)
                    if narrow.certify(self.name, carried.geom, other.geom, start, (start[0]+delta, start[1]), radius):
                        continue
                    raise SkillError("source attachment correction hits unrelated geometry: "+other.owner)
        joint = int(rt.model.body_jntadr[rt.body(self.name)])
        address = int(rt.model.jnt_qposadr[joint])
        followers = self.payload_followers()
        gaps = {}
        for fraction in np.linspace(0., 1., 9):
            scratch.qpos[address:address+3] = rt.pos(self.name)+delta*fraction
            for member_address, member_position in followers:
                scratch.qpos[member_address:member_address+3] = member_position+delta*fraction
            mujoco.mj_kinematics(rt.model, scratch)
            for pair in self.pairs:
                gap = float(mujoco.mj_geomDistance(rt.model, scratch, *pair, .05, None))
                lower = -self.shallow_pass_m if assisted else self.adapter.config["clearance_m"]
                if not np.isfinite(gap) or gap < lower:
                    raise SkillError("source attachment translation lacks native clearance")
                gaps[":".join(map(str, pair))] = gap
        if require_separated and not all(gap >= self.adapter.config["clearance_m"] for gap in gaps.values()):
            raise SkillError("source attachment translation does not separate exact pairs")
        return gaps


class SourceLiftReanchor(SourceMaterialExtraction):
    """Tiny Human source departure with every protected collision still checked.

    Unlike the older assisted extraction, this uses the normal controller
    branch and never creates a pair lease. A measured-pose coupling reanchor
    preserves the actual object pose; the only visible correction is WORLD-UP.
    """

    strict_source_lift = True
    maximum_reanchor_m = .006
    clearance_m = .0002

    def source_overlaps_support(self, support):
        for carried in self.adapter.boxes(self.name):
            edges = [*support.rotation[:2].T, *carried.rotation[:2].T]
            for edge in edges:
                axis = np.array([-edge[1], edge[0]])
                if axis@axis < 1e-18:
                    continue
                radius = (np.abs(axis@support.rotation[:2])@support.half
                          + np.abs(axis@carried.rotation[:2])@carried.half)
                if abs(axis@(carried.center-support.center)[:2]) > radius:
                    break
            else:
                return True
        return False

    def __init__(self, adapter, name, obstruction, commands):
        from .recovery_geometry import fixed_geometry
        rt, h = adapter.runtime, adapter.human
        if (name not in rt.materials or name not in h.attached
                or obstruction.get("frame_index") != 0 or obstruction.get("estimated_elapsed_s") != 0.
                or obstruction.get("material") != name or len(h.attached) != 1
                or not commands or not rt.material_in_supply(name)):
            raise SkillError("tiny source reanchor requires a first-frame held supply lift")
        geom = int(obstruction["obstacle"]["geom_id"])
        predicted = np.asarray(obstruction.get("native_joint_frame_endpoint_position"), float)
        predicted_rotation = np.asarray(obstruction.get("native_joint_frame_endpoint_rotation"), float)
        gap = obstruction.get("native_gap_m")
        origin = rt.pos(name).copy()
        if (not np.all(np.isfinite(origin))
                or predicted.shape != (3,) or predicted_rotation.shape != (3, 3)
                or not np.all(np.isfinite(predicted)) or not np.all(np.isfinite(predicted_rotation))
                or not np.allclose(predicted_rotation.T@predicted_rotation, np.eye(3), atol=1e-6)
                or np.linalg.det(predicted_rotation) < .999999
                or gap is None or not np.isfinite(gap) or not -.002 <= gap < 0.
                or not 0. < origin[2]-predicted[2] <= self.maximum_reanchor_m
                or np.linalg.norm(predicted-origin) > self.maximum_reanchor_m
                or not fixed_geometry(adapter, geom)):
            raise SkillError("source reanchor refuses unknown, deep or large initial mismatch")
        super().__init__(adapter, name, (), obstruction)
        from .recovery_geometry import NativeClearance
        scratch = mujoco.MjData(rt.model)
        scratch.qpos[:] = rt.data.qpos
        scratch.mocap_pos[:] = rt.data.mocap_pos
        scratch.mocap_quat[:] = rt.data.mocap_quat
        pair = (int(obstruction["payload"]["geom_id"]), geom)
        fresh_gap = NativeClearance(adapter, scratch).gap(name, pair, (predicted, predicted_rotation))
        if fresh_gap is None or not np.isfinite(fresh_gap) or abs(fresh_gap-gap) > 1e-6:
            raise SkillError("source reanchor first-frame geometry witness changed")
        self.source_commands = tuple(commands)
        self.original_grasp = deepcopy(h.attached[name])
        hand, old_relative, old_rotation = self.original_grasp
        wrist, rotation = h._hand_pose(hand)
        self.measured_grasp = (hand, rotation.T@(origin-wrist), rotation.T@self.initial_rotation)
        self.rise_m = max(origin[2]-predicted[2], -float(gap))+self.clearance_m
        if self.rise_m > self.maximum_reanchor_m:
            raise SkillError("source reanchor initial correction exceeds6mm")
        from .recovery_segments import _SourceContactEscape
        scratch.qpos[:] = rt.data.qpos
        mujoco.mj_kinematics(rt.model, scratch)
        source = _SourceContactEscape(adapter, name, scratch, initial_support=True)
        required = {pair: self.clearance_m for pair in self.pairs}
        required.update({pair: source.clear_m+self.clearance_m for pair in source.rows})
        native = NativeClearance(adapter, scratch)
        predicted_gaps = {pair: native.gap(name, pair, (predicted, predicted_rotation)) for pair in required}
        initial_rise = self.rise_m
        candidates = [initial_rise, *np.arange(initial_rise+.00025, self.maximum_reanchor_m, .00025),
                      self.maximum_reanchor_m]
        for rise in candidates:
            raised_gaps = {pair: native.gap(name, pair,
                (predicted+np.array([0., 0., rise]), predicted_rotation)) for pair in required}
            if all(value is not None and np.isfinite(value) and value >= required[pair]
                   for pair, value in raised_gaps.items()):
                self.rise_m = float(rise)
                break
        else:
            raise SkillError("source reanchor cannot keep qualified source clear within6mm")
        corrected = self.measured_grasp[1]+rotation.T@np.array([0., 0., self.rise_m])
        relative_angle = np.degrees(np.arccos(np.clip((np.trace(
            self.measured_grasp[2]@old_rotation.T)-1.)/2., -1., 1.)))
        if (self.rise_m > self.maximum_reanchor_m
                or np.linalg.norm(corrected-old_relative) > self.maximum_reanchor_m
                or not np.isfinite(relative_angle) or relative_angle > 5.
                or any(not np.isfinite(v) or v < self.clearance_m for v in self.distances().values())):
            raise SkillError("source reanchor lacks bounded measured grasp or current native clearance")
        self.measurement = dict(maximum_reanchor_m=self.maximum_reanchor_m, rise_m=self.rise_m,
            initial_rise_m=initial_rise,
            source_fk_gaps_m={":".join(map(str, pair)): value for pair, value in predicted_gaps.items()},
            raised_source_fk_gaps_m={":".join(map(str, pair)): value for pair, value in raised_gaps.items()},
            required_source_gaps_m={":".join(map(str, pair)): value for pair, value in required.items()},
            actual_object_position_m=origin.tolist(), actual_object_rotation=self.initial_rotation.tolist(),
            actual_wrist_position_m=wrist.tolist(), actual_wrist_rotation=rotation.tolist(),
            original_grasp=deepcopy(self.original_grasp), measured_grasp=deepcopy(self.measured_grasp),
            original_coupling_position_m=(wrist+rotation@old_relative).tolist(),
            first_predicted_position_m=predicted.tolist(), first_predicted_rotation=predicted_rotation.tolist(),
            first_predicted_wrist_position_m=obstruction.get("native_joint_frame_wrist_position"),
            first_predicted_wrist_rotation=obstruction.get("native_joint_frame_wrist_rotation"),
            predicted_native_gap_m=float(gap),
            current_native_gaps_m={":".join(map(str, p)): g for p, g in self.distances().items()},
            cause="initial FK/coupling mismatch; stale attachment versus solver drift not assumed",
            pair_lease=False, goal_credit=False)
        self.reanchored = False

    def strict_sweep(self, start, end, scratch, *, finish=True):
        from cooke.human.human_obstruction_recovery import CollisionBox
        from .discard_motion import swept_poses
        from .recovery_geometry import NativeClearance
        from .recovery_segments import _SourceContactEscape
        rt = self.adapter.runtime
        self.last_strict_source_failure = None
        escape = _SourceContactEscape(self.adapter, self.name, scratch, initial_support=True)
        narrow = NativeClearance(self.adapter, scratch, allow_loose=True)
        world = self.adapter.world_boxes([self.name])
        radius = max(np.linalg.norm(b.center-start[0])+np.linalg.norm(b.half)
                     for b in self.adapter.transformed(self.name, *start))
        address = int(rt.model.jnt_qposadr[rt.model.body_jntadr[rt.body(self.name)]])
        minimum = {pair: float("inf") for pair in self.pairs}
        for position, rotation in swept_poses(start, end, radius, spacing=.0005):
            scratch.qpos[address:address+3] = position
            quaternion = np.empty(4)
            mujoco.mju_mat2Quat(quaternion, rotation.reshape(9))
            scratch.qpos[address+3:address+7] = quaternion
            mujoco.mj_kinematics(rt.model, scratch)
            for pair in self.pairs:
                gap = float(mujoco.mj_geomDistance(rt.model, scratch, *pair, .05, None))
                if not np.isfinite(gap) or gap < self.clearance_m:
                    raise SkillError("tiny source reanchor intersects protected geometry")
                minimum[pair] = min(minimum[pair], gap)
            for box in self.adapter.transformed(self.name, position, rotation):
                for other in world:
                    r = scratch.geom_xmat[other.geom].reshape(3, 3)
                    native = CollisionBox(scratch.geom_xpos[other.geom]+r@rt.model.geom_aabb[other.geom, :3],
                                          other.half, r, other.geom, other.owner)
                    if tuple(sorted((box.geom, other.geom))) not in self.pairs:
                        try:
                            departing = escape.check(box, native, (position, rotation), 0.)
                        except SkillError:
                            self.last_strict_source_failure = dict(sweep_start=start, sweep_end=end,
                                source_departures=escape.summary())
                            raise
                        if departing:
                            continue
                    if box.intersects(native, self.clearance_m) and not narrow.certify(
                            self.name, box.geom, other.geom, start, end, radius):
                        raise SkillError("tiny source reanchor hits geometry: "+other.owner)
        if finish:
            escape.finish()
        return {":".join(map(str, pair)): value for pair, value in minimum.items()}

    def check_translation(self, delta, *, assisted=False, require_separated=True):
        delta = np.asarray(delta, float)
        if not np.all(np.isfinite(delta)) or np.linalg.norm(delta) > self.maximum_reanchor_m+1e-9:
            raise SkillError("source reanchor translation exceeds6mm")
        rt = self.adapter.runtime
        scratch = mujoco.MjData(rt.model)
        scratch.qpos[:] = rt.data.qpos
        scratch.mocap_pos[:] = rt.data.mocap_pos
        scratch.mocap_quat[:] = rt.data.mocap_quat
        start = rt.pos(self.name).copy(), self.adapter.skills.rotation(self.name).copy()
        return self.strict_sweep(start, (start[0]+delta, start[1]), scratch, finish=require_separated)

    def correction_phases(self, relative, *, rejoin=False):
        if rejoin:
            return super().correction_phases(relative, rejoin=True)
        def measured_reanchor(h):
            actual = h.attached.get(self.name)
            if (actual is None or actual[0] != self.hand
                    or not np.allclose(actual[1], self.original_grasp[1], atol=1e-9)
                    or not np.allclose(actual[2], self.original_grasp[2], atol=1e-9)
                    or self.violation()):
                raise SkillError("source reanchor original ownership/grasp changed")
            wrist, rotation = h._hand_pose(self.hand)
            position = self.adapter.runtime.pos(self.name)
            if (not np.allclose(wrist+rotation@self.measured_grasp[1], position, atol=1e-6)
                    or not np.allclose(rotation@self.measured_grasp[2], self.initial_rotation, atol=1e-6)):
                raise SkillError("source reanchor measured pose changed before correction")
            h.attached[self.name] = deepcopy(self.measured_grasp)
            self.reanchored = True
            self.fallback_used = True
            self.adapter.runtime.events.append(dict(kind="human_source_lift_reanchor", item=self.name,
                actor=self.adapter.actor, t=float(self.adapter.runtime.data.time), **self.measurement))
            h.queue[:0] = super(SourceLiftReanchor, self).correction_phases(relative)
        return [self.adapter.skills.call(measured_reanchor)]

    def separated(self):
        return (self.adapter.runtime.pos(self.name)[2]-self.origin[2] >= self.rise_m-.0002
                and all(v >= self.clearance_m for v in self.distances().values()))

    def violation(self):
        rt, h = self.adapter.runtime, self.adapter.human
        grasp = h.attached.get(self.name)
        expected = self.measured_grasp if self.reanchored else self.original_grasp
        if (grasp is None or grasp[0] != self.hand
                or not np.allclose(grasp[2], expected[2], atol=1e-8)
                or np.linalg.norm(grasp[1]-expected[1]) > self.maximum_reanchor_m+1e-9
                or partner_conflict(rt, self.adapter.actor, [self.name])):
            return "tiny_source_reanchor_grasp_or_ownership_changed"
        delta = rt.pos(self.name)-self.origin
        if (not np.all(np.isfinite(delta)) or delta[2] < -1e-6
                or np.linalg.norm(delta[:2]) > .0002 or np.linalg.norm(delta) > self.maximum_reanchor_m+1e-6
                or not np.allclose(self.adapter.skills.rotation(self.name), self.initial_rotation, atol=1e-4)
                or any(not np.isfinite(v) or v < self.clearance_m for v in self.distances().values())):
            return "tiny_source_reanchor_pose_or_native_clearance_changed"
        return None


class MaterialExtractionMotion:
    """Held shallow rigid-material separation with exact-pair scratch checking.

    Capture remains the existing exposed-material skill. The assisted domain
    begins only once the measured attachment exists; no grasp is fabricated.
    """
    def __init__(self, extraction, finished, blocked=None):
        from cooke.human.human_recovery_motion import HumanRecoveryMotion
        self.extraction, self.finished = extraction, finished
        self.adapter, self.human = extraction.adapter, extraction.adapter.human
        self.runtime, self.skills = self.adapter.runtime, self.adapter.skills
        self.blocked = blocked
        self.controller = HumanRecoveryMotion(self)
        self.goal, self.rotation = extraction.target()
        self.duration = None
        self.history = {key: deepcopy(self.runtime.sessions.state[key]) for key, row in self.runtime.items.items()
                        if any(row["skewer"] in members or row["marshmallow"] in members
                               for members in extraction.blocker_payloads)}

    def begin(self, human):
        from cooke.human.human_recovery_motion import RecoveryIntent, PlanningBudget
        binding = self.adapter.binding
        intent = RecoveryIntent(self.adapter.task, self.extraction.name, str(self.adapter.actor), "clear_route",
            dict(issue_code="shallow_material_tangle", exact_pairs=sorted(self.extraction.pairs)),
            binding.get("attempt_id", binding.get("decision_id")))
        self.human.recovery_motion_service = self.controller
        source = isinstance(self.extraction, SourceMaterialExtraction)
        strict = isinstance(self.extraction, SourceLiftReanchor)
        if strict:
            budget = PlanningBudget(normal_previews=1, assisted_previews=0, candidates=2, execution_s=2.)
        else:
            budget = PlanningBudget(normal_previews=1, assisted_previews=4 if source else 1,
                                    candidates=5 if source else 2, execution_s=2.)
        self.controller.begin(intent, budget=budget)
        human.queue[:0] = [self.skills.call(self.poll)]

    def capture_observation(self):
        from .recovery_motion import digest
        h, rt = self.human, self.runtime
        fingerprint = dict(scene=digest((np.round(rt.data.qpos, 4), rt.data.eq_active)),
                           grasp=digest(h.attached), support=None,
                           claims=digest([(str(k), str(v.owner), tuple(v.keys)) for k, v in rt.claims.leases.items()]),
                           own_stance=digest(h.data.qpos[h.base_adr]),
                           controller=digest((h.body.save(), h.body.T, h.wrist_rotation, h.extra_rot,
                                              h.natural.kind, h.natural.item, h.natural.width)))
        token = digest(fingerprint)
        result = dict(scene_token=token, snapshot_id=token, fingerprint=fingerprint)
        if isinstance(self.extraction, SourceLiftReanchor):
            result.update(certificate_scope="current_segment", segment_kind="measured_source_normalization")
        return result

    def normal_candidates(self, obs):
        if isinstance(self.extraction, SourceLiftReanchor):
            yield dict(attachment_up_m=self.extraction.rise_m)
            return
        yield "normal"

    def assisted_candidates(self, obs, failures):
        if isinstance(self.extraction, SourceLiftReanchor):
            return
        if getattr(self.human, "recovery_pair_lifecycle", False):
            if isinstance(self.extraction, SourceMaterialExtraction):
                audit = self.adapter.binding.get("material_extraction_previews", [])
                dip = -min((row.get("minimum_vertical_displacement_m", 0.) for row in audit
                            if row.get("item") == self.extraction.name and row.get("mode") == "normal"), default=0.)
                minimum = max(.012, dip+max(.002, self.adapter.config["clearance_m"]))
                for rise in dict.fromkeys((minimum, .03)):
                    if rise <= .03:
                        yield dict(attachment_up_m=rise)
                yield dict(attachment_up_m=.03, widen=True)
                yield dict(attachment_up_m=min(.03, minimum), widen=True, forced=True)
            else:
                yield "exact_pair"

    def preview(self, candidate, mode):
        if isinstance(candidate, dict) and "attachment_up_m" in candidate:
            if candidate.get("widen"):
                added = self.extraction.widen_pairs() or dict(getattr(self.extraction, "wide_pairs", {}))
                if not added and not candidate.get("forced"):
                    return dict(ok=False, full_route=False, scratch_restored=True, route={},
                                reason="no nearby released food to lease", estimated_remaining_s=None,
                                estimate_basis="widened lease not applicable")
                self.history.update({key: deepcopy(self.runtime.sessions.state[key])
                    for key, row in self.runtime.items.items() if key not in self.history
                    and any(row["skewer"] in names or row["marshmallow"] in names
                            for names in self.extraction.blocker_payloads)})
                self.adapter.binding.setdefault("material_extraction_widened", []).append(
                    {":".join(map(str, pair)): owner for pair, owner in sorted(added.items())})
            return self.preview_attachment(candidate)
        from cooke.human.human_recovery_pair_lease import ScratchRecoveryPairView, scoped_recovery_pairs
        from .recovery_motion import digest
        x, h, rt = self.extraction, self.human, self.runtime
        hand, relative, rel_rotation = h.attached[x.name]
        policy = getattr(mujoco.get_mjcb_contactfilter(), "__self__", None)
        if mode == "assisted" and policy is None:
            return dict(ok=False, reason="shared_pair_policy_unavailable")
        view = ScratchRecoveryPairView(policy, x.pairs, x.pairs) if mode == "assisted" else None
        def invariant():
            return digest((h.data.qpos, h.data.qvel, h.data.eq_active, h.attached,
                rt.sessions.state, rt.heat.snapshot(), h.model.geom_contype, h.model.geom_conaffinity,
                h.body.save(), h.body.T, h.body.ik.rest, rt.claims.snapshot(),
                tuple(map(id, h.queue)), tuple(map(id, h.frames)),
                getattr(policy, "exclusions", {}), getattr(policy, "permissions", {}),
                id(mujoco.get_mjcb_contactfilter()), len(h.log), len(h.natural.steps), float(h.data.time)))
        before = invariant()
        scratch = mujoco.MjData(h.model)
        scratch.qpos[:] = h.data.qpos
        scratch.mocap_pos[:] = h.data.mocap_pos
        scratch.mocap_quat[:] = h.data.mocap_quat
        addresses = [int(h.model.joint(n).qposadr[0]) for n in h.body.names]
        joint = int(h.model.body_jntadr[rt.body(x.name)])
        qadr = int(h.model.jnt_qposadr[joint])
        if h.model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
            return dict(ok=False, reason="unsupported_nonrigid_material")
        reason = []
        separating_prefix = bool(getattr(x, "separating_prefix", False))
        prefix_route = {}
        audit = dict(mode=mode, candidate=str(candidate), item=x.name, samples=0,
            duration_s=None, maximum_displacement_m=0., maximum_rotation_deg=0.,
            minimum_vertical_displacement_m=0., minimum_selected_gap_m={}, first_obstruction=None)
        extra_names = ("last_smores_preview", "placement_tolerance_m", "soft_wrist_turns", "_forced_goal", "_forced_armed")
        extra = {n: deepcopy(getattr(h, n)) for n in extra_names if hasattr(h, n)}
        natural_names = ("release_deltas", "_skip_step")
        natural_extra = {n: deepcopy(getattr(h.natural, n)) for n in natural_names if hasattr(h.natural, n)}
        members = list(self.adapter.payload(x.name))
        world = self.adapter.world_boxes(members)
        source_low = min(b.bounds[0][2] for member in members for b in self.adapter.boxes(member))
        def checked(driver):
            frames, events, text = h._move(self.skills.object_to(x.name, lambda _: self.goal,
                                                      object_rotation=self.rotation)(h), h.objects_h())
            if frames is None or events:
                raise SkillError(str(text) or "separation scratch changed grasp")
            duration = len(frames)*h.frame_interval("moving")
            audit["duration_s"] = duration
            audit["original_authored_goal_world_m"] = self.goal.tolist()
            if duration > 1. and not separating_prefix:
                raise SkillError("exact-pair route cannot separate before 1s lease expiry")
            for k, frame in enumerate(frames):
                if (k+1)*h.frame_interval("moving") > 1.:
                    raise SkillError("exact-pair prefix cannot separate before 1s lease expiry")
                scratch.qpos[addresses] = frame
                pending = h.natural.pending
                if pending is not None:
                    scratch.qpos[h.base_adr] = pending[0][k]
                    if pending[1] is not None:
                        scratch.qpos[h.leg_adr] = pending[1][k]
                mujoco.mj_kinematics(h.model, scratch)
                wrist = h.hand_body[hand]
                wr = scratch.xmat[wrist].reshape(3, 3)
                pos, rot = scratch.xpos[wrist]+wr@relative, wr@rel_rotation
                audit["samples"] += 1
                audit["maximum_displacement_m"] = max(audit["maximum_displacement_m"], float(np.linalg.norm(pos-x.origin)))
                audit["minimum_vertical_displacement_m"] = min(audit["minimum_vertical_displacement_m"], float(pos[2]-x.origin[2]))
                angle = np.degrees(np.arccos(np.clip((np.trace(rot@x.initial_rotation.T)-1)/2, -1., 1.)))
                audit["maximum_rotation_deg"] = max(audit["maximum_rotation_deg"], float(angle))
                audit.update(last_position_world_m=pos.tolist(), last_rotation_world=rot.tolist())
                if (not np.all(np.isfinite(pos)) or np.linalg.norm(pos-x.origin) > .030001
                        or pos[2] < getattr(x, "minimum_height", -np.inf)):
                    raise SkillError("scratch extraction exceeds 30mm")
                if angle > 15.:
                    raise SkillError("scratch extraction exceeds 15deg")
                for carried in self.adapter.transformed(x.name, pos, rot):
                    for other in world:
                        if view and tuple(sorted((carried.geom, other.geom))) in view.pairs:
                            continue
                        if other.bounds[1][2] <= source_low+.001 and carried.bounds[0][2] >= source_low-.001:
                            continue
                        if carried.intersects(other, 0.):
                            scratch.qpos[qadr:qadr+3] = pos
                            from scipy.spatial.transform import Rotation
                            scratch.qpos[qadr+3:qadr+7] = Rotation.from_matrix(rot).as_quat()[[3, 0, 1, 2]]
                            x.place_followers(scratch, pos, rot)
                            mujoco.mj_kinematics(h.model, scratch)
                            gap = float(mujoco.mj_geomDistance(h.model, scratch, carried.geom, other.geom, .05, None))
                            from .recovery_geometry import released_food_clearance_pair
                            if (np.isfinite(gap) and gap >= self.adapter.config["clearance_m"]
                                    and released_food_clearance_pair(self.adapter, carried.geom, other.geom)):
                                continue
                            audit["first_obstruction"] = dict(payload_geom=carried.geom, geom=other.geom,
                                owner=other.owner, geom_name=h.model.geom(other.geom).name,
                                native_gap_m=gap if np.isfinite(gap) else None, frame=k,
                                position_world_m=pos.tolist(), rotation_world=rot.tolist(),
                                scope="actual FK private native distance; OBB refusal unchanged")
                            raise SkillError("scratch material path hits unrelated geometry")
                scratch.qpos[qadr:qadr+3] = pos
                from scipy.spatial.transform import Rotation
                scratch.qpos[qadr+3:qadr+7] = Rotation.from_matrix(rot).as_quat()[[3, 0, 1, 2]]
                x.place_followers(scratch, pos, rot)
                mujoco.mj_kinematics(h.model, scratch)
                for pair in x.pairs:
                    distance = float(mujoco.mj_geomDistance(h.model, scratch, *pair, .05, None))
                    key = ":".join(map(str, pair))
                    if np.isfinite(distance):
                        audit["minimum_selected_gap_m"][key] = min(audit["minimum_selected_gap_m"].get(key, distance), distance)
                    if not np.isfinite(distance) or distance < x.minimum_allowed_gap(pair):
                        raise SkillError("scratch penetration worsens")
                    if distance < 0. and not (view and view.excludes(*pair)):
                        raise SkillError("normal scratch still intersects observed material pair")
                gaps = {":".join(map(str, pair)): float(mujoco.mj_geomDistance(h.model, scratch, *pair, .05, None))
                        for pair in x.pairs}
                if (separating_prefix and pos[2]-x.origin[2] >= .01
                        and all(gap >= self.adapter.config["clearance_m"] for gap in gaps.values())):
                    prefix_route.update(frames=[np.asarray(row).tolist() for row in frames[:k+1]],
                        pending=None if pending is None else [
                            np.asarray(pending[0][:k+1]).tolist(),
                            None if pending[1] is None else np.asarray(pending[1][:k+1]).tolist()],
                        endpoint_world_m=pos.tolist(), endpoint_rotation_world=rot.tolist())
                    self.duration = (k+1)*h.frame_interval("moving")
                    audit.update(prefix_frames=k+1, prefix_duration_s=self.duration, final_selected_gap_m=gaps)
                    return {}
            final_gaps = {":".join(map(str, pair)): float(mujoco.mj_geomDistance(h.model, scratch, *pair, .05, None))
                          for pair in x.pairs}
            audit["final_selected_gap_m"] = final_gaps
            if not all(gap >= self.adapter.config["clearance_m"] for gap in final_gaps.values()):
                raise SkillError("scratch tangle not separated")
            self.duration = duration
            return {}
        ok = False
        try:
            def guard(driver):
                try:
                    return checked(driver)
                except SkillError as exc:
                    reason.append(str(exc))
                    raise
            from .recovery_segments import preview_authored_segment
            with scoped_recovery_pairs(h, view) if view is not None else nullcontext():
                ok = preview_authored_segment(h, guard)
        finally:
            for n in extra_names:
                if n in extra:
                    setattr(h, n, extra[n])
                else:
                    h.__dict__.pop(n, None)
            for n in natural_names:
                if n in natural_extra:
                    setattr(h.natural, n, natural_extra[n])
                else:
                    h.natural.__dict__.pop(n, None)
            after = invariant()
            if before != after:
                raise RuntimeError("material scratch preview changed live state")
            audit.update(ok=bool(ok), reason=reason[-1] if reason else None,
                         scope="current short material extraction preview; not actual execution")
            self.adapter.binding.setdefault("material_extraction_previews", []).append(audit)
        x.normal_attempted = True
        return dict(ok=ok, full_route=ok, scratch_restored=True, reason=reason[-1] if reason else None,
                    route=dict(mode=mode, **prefix_route), estimated_remaining_s=self.duration,
                    estimate_basis="native full separating segment frame intervals")

    def preview_attachment(self, candidate):
        """Check the current normalization or a complete assisted source lift.

        The temporary grasp is used only by the private solver and restored in
        finally. No native world pose, masks, lease, heat or goals are written.
        After the correction all pairs must remain clear without a lease.
        """
        from .discard_motion import swept_poses
        from cooke.human.human_obstruction_recovery import CollisionBox
        from .recovery_segments import preview_authored_segment
        from .recovery_motion import digest
        from cooke.human.human_eef import GRAB_RADIUS_M
        x, h, rt = self.extraction, self.human, self.runtime
        policy = getattr(mujoco.get_mjcb_contactfilter(), "__self__", None)
        if policy is None:
            return dict(ok=False, reason="shared_pair_policy_unavailable")
        def invariant():
            return digest((h.data.qpos, h.data.qvel, h.data.eq_active, h.data.mocap_pos, h.data.mocap_quat,
                h.attached, rt.sessions.state, rt.heat.snapshot(), rt.claims.snapshot(),
                h.model.geom_contype, h.model.geom_conaffinity, h.body.save(), h.body.T, h.body.ik.rest,
                h.wrist_rotation, h.extra_rot, h.natural.kind, h.natural.item, h.natural.width,
                h.natural.carried_grasps, h.natural.pending,
                tuple(map(id, h.queue)), tuple(map(id, h.frames)),
                getattr(policy, "exclusions", {}), getattr(policy, "permissions", {}),
                id(mujoco.get_mjcb_contactfilter()), len(h.log), len(h.natural.steps), float(h.data.time)))
        before = invariant()
        live_grasp = deepcopy(h.attached[x.name])
        strict = isinstance(x, SourceLiftReanchor)
        old = deepcopy(x.measured_grasp if strict else live_grasp)
        delta = np.array([0., 0., float(candidate["attachment_up_m"])])
        corrected = old[1]+h._hand_pose(old[0])[1].T@delta
        audit = dict(mode="normal_strict_source" if strict else "assisted", candidate=candidate, item=x.name, ok=False,
                     object_hand_delta_m=float(np.linalg.norm(corrected-old[1])),
                     minimum_selected_gap_m={}, scope="correction plus full regenerated lift; scratch only")
        if strict:
            audit["measured_initial_mismatch"] = deepcopy(x.measurement)
        reason = []
        extra_names = ("last_smores_preview", "placement_tolerance_m", "soft_wrist_turns", "_forced_goal", "_forced_armed")
        extra = {n: deepcopy(getattr(h, n)) for n in extra_names if hasattr(h, n)}
        natural_names = ("release_deltas", "_skip_step")
        natural_extra = {n: deepcopy(getattr(h.natural, n)) for n in natural_names if hasattr(h.natural, n)}
        scratch = mujoco.MjData(h.model)
        scratch.qpos[:] = h.data.qpos
        scratch.mocap_pos[:] = h.data.mocap_pos
        scratch.mocap_quat[:] = h.data.mocap_quat
        addresses = [int(h.model.joint(n).qposadr[0]) for n in h.body.names]
        qadr = int(h.model.jnt_qposadr[h.model.body_jntadr[rt.body(x.name)]])
        world = self.adapter.world_boxes(list(self.adapter.payload(x.name)))
        from .recovery_geometry import NativeClearance
        narrow = NativeClearance(self.adapter, scratch, allow_loose=True)
        def check_sweep(start, end, stage, frame):
            radius = max(np.linalg.norm(b.center-start[0])+np.linalg.norm(b.half)
                         for b in self.adapter.transformed(x.name, *start))
            for pos, rotation in swept_poses(start, end, radius):
                scratch.qpos[qadr:qadr+3] = pos
                quaternion = np.empty(4)
                mujoco.mju_mat2Quat(quaternion, rotation.reshape(9))
                scratch.qpos[qadr+3:qadr+7] = quaternion
                x.place_followers(scratch, pos, rotation)
                mujoco.mj_kinematics(h.model, scratch)
                for box in self.adapter.transformed(x.name, pos, rotation):
                    for other in world:
                        if tuple(sorted((box.geom, other.geom))) in x.pairs:
                            continue
                        r = scratch.geom_xmat[other.geom].reshape(3, 3)
                        native = CollisionBox(scratch.geom_xpos[other.geom]+r@h.model.geom_aabb[other.geom, :3],
                                              other.half, r, other.geom, other.owner)
                        if box.intersects(native, .0002):
                            if narrow.certify(x.name, box.geom, other.geom, start, end, radius):
                                continue
                            audit["first_obstruction"] = dict(stage=stage, frame=frame,
                                payload_geom=box.geom, geom=other.geom, owner=other.owner,
                                sweep_sample_position=pos.tolist(), native_joint_frame_endpoint_position=end[0].tolist())
                            raise SkillError("corrected ordinary lift hits geometry: "+other.owner)
                for pair in x.pairs:
                    gap = float(mujoco.mj_geomDistance(h.model, scratch, *pair, .05, None))
                    key = ":".join(map(str, pair))
                    if np.isfinite(gap):
                        audit["minimum_selected_gap_m"][key] = min(audit["minimum_selected_gap_m"].get(key, gap), gap)
                    if not np.isfinite(gap) or gap < self.adapter.config["clearance_m"]:
                        audit["first_obstruction"] = dict(stage=stage, frame=frame,
                            geoms=pair, native_gap_m=gap if np.isfinite(gap) else None,
                            sweep_sample_position=pos.tolist(), native_joint_frame_endpoint_position=end[0].tolist())
                        raise SkillError("corrected ordinary lift re-enters source geometry")
        def check(driver):
            try:
                audit["correction_final_gap_m"] = x.check_translation(delta, assisted=not strict)
                grab = h.frame.world_point(h.objects_h()[x.name])+delta
                pinch_gap = float(np.linalg.norm(h.measured_pinch(old[0])-grab))
                audit["corrected_pinch_gap_m"] = pinch_gap
                if not np.isfinite(pinch_gap) or pinch_gap >= GRAB_RADIUS_M:
                    raise SkillError("source attachment correction exceeds actual grab radius")
                if strict:
                    audit.update(scope="current measured source normalization; later lift remains unverified")
                    return {}
                if candidate.get("forced"):
                    audit.update(mode="assisted_forced",
                                 scope="forced in-hand WORLD-UP correction; ordinary lift re-admitted live")
                    return {}
                h.attached[x.name] = (old[0], corrected, old[2])
                def clips():
                    frames, events, text = h._move(self.skills.object_to(x.name, lambda _: self.goal+delta,
                        object_rotation=self.rotation)(h), h.objects_h())
                    if frames is None:
                        raise SkillError(str(text) or "corrected lift has no native frames")
                    yield None, frames, events
                last = (x.origin+delta, x.initial_rotation)
                total_frames, total_duration = 0, 0.
                for _, frames, events in clips():
                    if not len(frames) or events:
                        raise SkillError("corrected source lift changed actual grasp")
                    pending = h.natural.pending
                    for k, frame in enumerate(frames):
                        scratch.qpos[addresses] = frame
                        if pending is not None:
                            scratch.qpos[h.base_adr] = pending[0][k]
                            if pending[1] is not None:
                                scratch.qpos[h.leg_adr] = pending[1][k]
                        mujoco.mj_kinematics(h.model, scratch)
                        wrist = h.hand_body[old[0]]
                        wr = scratch.xmat[wrist].reshape(3, 3)
                        pose = scratch.xpos[wrist]+wr@corrected, wr@old[2]
                        check_sweep(last, pose, "ordinary_lift", total_frames+k)
                        last = pose
                    total_frames += len(frames)
                    total_duration += len(frames)*h.frame_interval("moving")
                if not total_frames:
                    raise SkillError("corrected source lift lacks an actual native clip")
                rejoined = scratch.xpos[wrist]+wr@old[1], wr@old[2]
                check_sweep(last, rejoined, "measured_grasp_rejoin", total_frames)
                audit.update(lift_frames=total_frames, lift_duration_s=total_duration,
                             lift_endpoint_world_m=pose[0].tolist(), rejoined_endpoint_world_m=rejoined[0].tolist())
                return {}
            except SkillError as exc:
                if strict and x.last_strict_source_failure and "first_obstruction" not in audit:
                    audit["first_obstruction"] = dict(stage="attachment_correction", frame=None,
                        **x.last_strict_source_failure)
                reason.append(str(exc))
                raise
            finally:
                h.attached[x.name] = deepcopy(live_grasp)
        try:
            ok = False
            ok = preview_authored_segment(h, check)
        finally:
            h.attached[x.name] = live_grasp
            for owner, names, saved in ((h, extra_names, extra), (h.natural, natural_names, natural_extra)):
                for n in names:
                    if n in saved:
                        setattr(owner, n, saved[n])
                    else:
                        owner.__dict__.pop(n, None)
            if before != invariant():
                raise RuntimeError("source attachment scratch preview changed live state")
        audit.update(ok=bool(ok), reason=reason[-1] if reason else None)
        self.adapter.binding.setdefault("material_extraction_previews", []).append(audit)
        return dict(ok=ok, full_route=ok, scratch_restored=True, reason=audit["reason"],
                    route=dict(attachment_relative_m=corrected.tolist(), endpoint_world_m=(x.origin+delta).tolist(),
                               forced=bool(candidate.get("forced")),
                               endpoint_rotation_world=x.initial_rotation.tolist()), estimated_remaining_s=.30,
                    estimate_basis=("bounded measured source normalization only; lift and rejoin remain pending" if strict else
                        "at most30 one-millimetre Human attachment increments; complete ordinary lift and measured rejoin checked together"))

    def poll(self, human):
        handle = self.controller.advance(self.controller.handle)
        if handle.status == "pending":
            human.queue[:0] = [self.skills.call(self.poll)]
        elif handle.certificate is None or not self.controller.start(handle.certificate):
            if self.blocked is not None and isinstance(self.extraction, SourceLiftReanchor):
                human.recovery_motion_service = None
                human.queue[:0] = [self.skills.call(self.blocked)]
                return
            settle = getattr(self, "settle_retry", None)
            phases = settle(human) if settle is not None else None
            if phases:
                human.recovery_motion_service = None
                human.queue[:0] = phases
                return
            raise SkillError("physical obstruction: no certified material separating route")

    def start(self, certificate):
        x, h = self.extraction, self.human
        if certificate.mode == "assisted":
            policy = getattr(mujoco.get_mjcb_contactfilter(), "__self__", None)
            h.recovery_pair_lease = MaterialExtractionLease(x, policy).begin(self.world_time(),
                "normal scratch refused; complete bounded exact-pair route certified")
            x.fallback_used = True
        x.forced_used = bool(certificate.route.get("forced"))
        if certificate.route.get("attachment_relative_m"):
            phases = x.correction_phases(certificate.route["attachment_relative_m"])
            h.queue[:0] = [*phases, self.skills.call(self.complete)]
            return
        if certificate.route.get("frames"):
            def planned_prefix(driver):
                pending = certificate.route["pending"]
                driver.natural.pending = None if pending is None else (
                    np.asarray(pending[0]), None if pending[1] is None else np.asarray(pending[1]))
                return [np.asarray(row) for row in certificate.route["frames"]]
            phase = dict(kind="frames", name="certified original material lift prefix", plan=planned_prefix)
        else:
            phase = self.skills.steps("certified short material separation", [
                self.skills.object_to(x.name, lambda _: self.goal, object_rotation=self.rotation)], item=x.name)
        h.queue[:0] = [phase, self.skills.call(self.complete)]

    def complete(self, human):
        if getattr(self.extraction, "separating_prefix", False):
            human.sync_pose()
            hand = self.extraction.hand
            human.wrist_rotation[hand] = human.frame.rotation(human._hand_pose(hand)[1])
        if self.controller.verify()["status"] != "done":
            raise SkillError("physical obstruction: native material separation failed")
        self.finished(human)

    def native_effect(self):
        ok = self.extraction.separated() and self.extraction.violation() is None
        evidence = dict(motion_ok=ok, task_satisfied=ok, support_valid=self.extraction.name in self.human.attached,
                        history_preserved=all(self.runtime.sessions.state[key] == old for key, old in self.history.items()))
        if isinstance(self.extraction, SourceLiftReanchor):
            evidence.update(task_satisfied=False, segment_satisfied=ok,
                            scope="source normalization only; original native task effect pending")
        certificate = self.controller.handle.certificate
        if certificate is not None and certificate.route.get("endpoint_world_m"):
            from .pose_contract import object_tracking
            evidence["actual_prefix_tracking"] = object_tracking(self.runtime.pos(self.extraction.name),
                self.skills.rotation(self.extraction.name), np.asarray(certificate.route["endpoint_world_m"]),
                np.asarray(certificate.route["endpoint_rotation_world"]))
        return evidence

    def world_time(self):
        return float(self.runtime.data.time)

    def execution_guard(self, measured=None):
        if any(self.runtime.sessions.state[key] != old for key, old in self.history.items()):
            return "target_heat_history_changed"
        return self.extraction.violation()

    def restore(self, reason):
        if isinstance(self.extraction, SourceLiftReanchor):
            return
        from cooke.human.human_recovery_pair_lease import release_human_recovery_pair_lease
        release_human_recovery_pair_lease(self.human, reason)

    def cancel(self, reason):
        if isinstance(self.extraction, SourceMaterialExtraction):
            x = self.extraction
            actual = self.human.attached.get(x.name)
            self.runtime.events.append(dict(kind="human_source_attachment_cancelled", item=x.name,
                actor=self.adapter.actor, t=self.world_time(), reason=str(reason),
                actual_relative_position_m=None if actual is None else actual[1].tolist(),
                measured_relative_position_m=x.measured_grasp[1].tolist(),
                correction_retained=bool(actual is not None and not np.allclose(actual[1], x.measured_grasp[1])),
                scope="actual held state retained; no unchecked snap back on cancellation", goal_credit=False))
        self.human.queue.clear()
        self.human.frames, self.human.events = [], []

    def emit(self, event):
        binding = self.adapter.binding
        event = dict(event, t=self.world_time(), route_scene_token=event["scene_token"],
                     decision_scene_token=binding.get("decision_scene_token"))
        if binding.get("decision_scene_token"):
            event["scene_token"] = binding["decision_scene_token"]
        self.runtime.events.append(event)
