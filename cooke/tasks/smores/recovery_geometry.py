"""Exact native distance witnesses for conservative Human recovery envelopes.

Only private scratch freejoint poses are changed. No mask, lease, grasp,
thermal state or native effect is granted by a scratch clearance/contact witness.
"""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


HUMAN_MINOR_OVERLAP_M = .001


def loose_human_material_pair(adapter, name, pair):
    """One held Human ingredient and one released, unclaimed cold ingredient."""
    rt, h = adapter.runtime, adapter.human
    actor = next((row for row in getattr(rt, "actors", ()) if str(row["id"]) == str(adapter.actor)), {})
    own, other = map(int, pair)
    neighbor = adapter._geom_owners.get(other)
    if (actor.get("kind", "human") != "human" or actor.get("human") is not h
            or name not in h.attached or name not in rt.materials or adapter.payload(name) != [name]
            or own not in adapter.geoms(name) or neighbor == name or neighbor not in rt.materials
            or neighbor in rt.attached() or adapter.unavailable(neighbor) is not None
            or rt.claims.owners(neighbor) or rt.claims.owners("material/"+neighbor)):
        return None
    measure = rt.material_measure(neighbor)
    joint = int(rt.model.body_jntadr[rt.body(neighbor)])
    if (joint < 0 or rt.model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE
            or measure.hot or measure.in_discard or not 0. <= rt.speed(neighbor) < .05
            or any(rt.model.geom_type[geom] not in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER)
                   for geom in pair)):
        return None
    return neighbor


def measure_minor_interval(adapter, narrow, name, start, end, radius, elapsed_s, interval_s, audit, pairs=None):
    """Keep the authorized minor pair quantitative in every redundant checker."""
    scope = getattr(adapter.human, "original_action_pair_scope", None)
    if not scope or not scope.get("bounded_minor") or scope["item"] != name:
        return set()
    from cooke.human.human_skills import SkillError
    checked = set()
    for pair in scope["pairs"] if pairs is None else pairs:
        own = next((geom for geom in pair if geom in adapter.geoms(name)), None)
        other = next((geom for geom in pair if geom != own), None)
        if own is None or loose_human_material_pair(adapter, name, (own, other)) is None:
            raise SkillError("minor relief ownership or geometry changed")
        if not narrow.certify(name, own, other, start, end, radius, allowed_overlap_m=scope["overlap_m"]):
            raise SkillError("minor relief exceeds shallow native bound or lacks a witness")
        measured = narrow.records[-1]
        final_gap = narrow.gap(name, (own, other), end)
        if final_gap is None:
            raise SkillError("minor relief endpoint has no native distance witness")
        proof = audit.setdefault("minor_pair_witness", dict(maximum_overlap_m=0., last_close_s=0.,
                                                           pairs={}, complete=False))
        key = ":".join(map(str, sorted(pair)))
        if key not in proof["pairs"] and len(proof["pairs"]) >= scope["max_pairs"]:
            raise SkillError("minor relief exceeds the explicit pair-count bound")
        pair_proof = proof["pairs"].setdefault(key, dict(geoms=list(sorted(pair)), final_gap_m=None, needed=False))
        proof["maximum_overlap_m"] = max(proof["maximum_overlap_m"], -measured["minimum_sampled_gap_m"], 0.)
        pair_proof["final_gap_m"] = final_gap
        if measured["minimum_sampled_gap_m"] < .0002:
            pair_proof["needed"] = True
            proof["last_close_s"] = elapsed_s+interval_s
        checked.add((own, other))
    return checked


def finish_minor_preview(adapter, audit):
    from cooke.human.human_skills import SkillError
    proof = audit.get("minor_pair_witness")
    if proof is None:
        return
    scope = adapter.human.original_action_pair_scope
    if (any(row["final_gap_m"] is None or row["final_gap_m"] < .0002 for row in proof["pairs"].values())
            or proof["last_close_s"] > scope["time_limit_s"]):
        raise SkillError("minor relief lacks bounded final native separation")
    proof["complete"] = True
    scope["native_preview"] = proof.copy()
    scope["duration_s"] = min(scope["time_limit_s"], max(.01, proof["last_close_s"]+.01))


STACK_LIFT = dict(max_depth_m=.01, max_worsen_m=.003, clear_m=.001, handback_m=.005,
                  max_elapsed_s=1.5, lease_s=2., max_pairs=4)


def stack_lift_pairs(adapter, name):
    """Exact measured (held geom, released food support) pairs; {} unless every guard holds."""
    rt, h = adapter.runtime, adapter.human
    actor = next((row for row in getattr(rt, "actors", ()) if str(row["id"]) == str(adapter.actor)), {})
    if (actor.get("kind", "human") != "human" or actor.get("human") is not h or len(h.attached) != 1
            or name not in h.attached or name not in rt.materials or list(adapter.payload(name)) != [name]):
        return {}
    from cooke.human.contact_rules import _geometry_roles
    from .repair import partner_conflict
    _, actor_geoms = _geometry_roles(rt.model)
    own = set(adapter.geoms(name))
    held = set(rt.attached()) | set(getattr(rt, "external_held", ()) or ())
    result = {}
    for contact in rt.data.contact[:rt.data.ncon]:
        first, second = int(contact.geom1), int(contact.geom2)
        if (first in own) == (second in own) or not -STACK_LIFT["max_depth_m"] <= float(contact.dist) <= .001:
            continue
        payload, other = (first, second) if first in own else (second, first)
        label = getattr(adapter, "_geom_owners", {}).get(other)
        if label is None or label == name or label not in rt.materials or actor_geoms[other] or label in held:
            continue
        lift = np.asarray(contact.frame[:3], float)*(-1. if first in own else 1.)
        below = min(float(rt.data.geom_xpos[other][2]), float(contact.pos[2]))
        if not np.all(np.isfinite(lift)) or lift[2] < .5 or below >= float(rt.data.geom_xpos[payload][2]):
            continue
        owners = {o for key in (label, "material/"+label) for o in rt.claims.owners(key)
                  if not str(o).startswith("item:")}
        if (owners or rt.material_measure(label).in_discard or not 0. <= rt.speed(label) < .05
                or heat_apparatus_geometry(adapter, other) or partner_conflict(rt, adapter.actor, [label])):
            continue
        result[(payload, other)] = label
    return result if 0 < len(result) <= STACK_LIFT["max_pairs"] else {}


class StackSupportLift:
    """Native-distance witness for the stacked-support pairs of one held clip."""

    def __init__(self, adapter, name, scratch):
        self.adapter, self.name = adapter, name
        self.narrow = NativeClearance(adapter, scratch, max_queries=8192)
        self.rows = {}
        pose = adapter.runtime.pos(name).copy(), adapter.skills.rotation(name).copy()
        for (payload, other), label in stack_lift_pairs(adapter, name).items():
            gap = self.narrow.gap(name, (payload, other), pose)
            if gap is None or not -STACK_LIFT["max_depth_m"] <= gap <= .001:
                continue
            self.rows[(payload, other)] = dict(geoms=[payload, other], support=label, initial_gap_m=gap,
                minimum_gap_m=gap, final_gap_m=gap, separated=False, separated_s=None, handed_back=False,
                used=False, samples=0)

    def check(self, payload, other, sample, elapsed):
        """True when this exact pair is judged here; False hands it to the ordinary checks."""
        from cooke.human.human_skills import SkillError
        row = self.rows.get((int(payload), int(other)))
        if row is None or row["handed_back"]:
            return False
        gap = self.narrow.gap(self.name, (int(payload), int(other)), sample)
        if gap is None or not np.isfinite(gap):
            raise SkillError("stacked support lift has no native distance witness")
        row.update(used=True, samples=row["samples"]+1, final_gap_m=gap,
                   minimum_gap_m=min(row["minimum_gap_m"], gap))
        if row["separated"]:
            if gap < STACK_LIFT["clear_m"]-1e-6:
                raise SkillError("stacked support lift re-entered its released support")
        elif gap < max(-STACK_LIFT["max_depth_m"], row["initial_gap_m"]-STACK_LIFT["max_worsen_m"]):
            raise SkillError("stacked support lift exceeds its shallow native bound")
        elif gap >= STACK_LIFT["clear_m"]:
            if elapsed > STACK_LIFT["max_elapsed_s"]:
                raise SkillError("stacked support lift separates too late for its lease")
            row.update(separated=True, separated_s=float(elapsed))
        if row["separated"] and gap >= STACK_LIFT["handback_m"]:
            row["handed_back"] = True
        return True

    def finish(self, require_departure):
        from cooke.human.human_skills import SkillError
        if require_departure and any(row["used"] and not row["separated"] for row in self.rows.values()):
            raise SkillError("stacked support lift did not separate within the clip")

    def used(self):
        return {pair: row for pair, row in self.rows.items() if row["used"]}

    def summary(self):
        return [dict(row) for row in self.rows.values()]


def begin_stack_lift_lease(human, pending, now):
    """Lease only the certified stacked pairs for the played clip; close on separation."""
    from cooke.human.human_recovery_pair_lease import OriginalActionPairLease
    adapter, name = pending["adapter"], pending["item"]
    rt = adapter.runtime

    def emit(kind, **event):
        rt.events.append(dict(kind=kind, t=float(rt.data.time), goal_credit=False, **event))
    current = stack_lift_pairs(adapter, name)
    pairs = {tuple(sorted(pair)) for pair in pending["pairs"] if tuple(pair) in current}
    reason = None
    policy = getattr(mujoco.get_mjcb_contactfilter(), "__self__", None)
    if policy is None:
        reason = "no world contact policy"
    elif not pairs:
        reason = "stacked pair no longer measured"
    else:
        lease = getattr(human, "recovery_pair_lease", None)
        scope_lease = (getattr(human, "original_action_pair_scope", None) or {}).get("lease")
        if (lease is not None and lease.active) or (scope_lease is not None and scope_lease.active):
            reason = "another Human pair lease is active"
    if reason is None:
        serial = getattr(human, "_smores_stack_lift_serial", 0)+1
        human._smores_stack_lift_serial = serial
        try:
            lease = OriginalActionPairLease(policy, ("stack_support_lift", name, serial), pairs, actor=adapter.actor,
                                            phase="stack_support_lift", duration_s=STACK_LIFT["lease_s"], emit=emit)
            human.recovery_pair_lease = lease.begin(float(now), "held material leaves its stacked food support")
        except (ValueError, RuntimeError) as exc:
            reason = "lease refused: "+str(exc)
    row = dict(kind="human_stack_support_lift" if reason is None else "human_stack_support_lift_unleased",
               t=float(rt.data.time), actor=adapter.actor, item=name, phase=getattr(human, "phase_name", None),
               exact_pairs=[dict(geoms=list(p), names=[rt.model.geom(g).name for g in p]) for p in sorted(pairs)],
               witness=pending.get("rows"), lease_s=STACK_LIFT["lease_s"], max_depth_m=STACK_LIFT["max_depth_m"],
               goal_credit=False, reason=reason,
               scope="exact held/stacked-food pairs for one played lift; release, support and goal checks unchanged")
    rt.events.append(row)
    adapter.binding.setdefault("stack_support_lift", []).append({k: v for k, v in row.items() if k != "kind"})


def check_held_clip(adapter, frames, pending, events=(), *, require_departure=True):
    """Certify the actual native clip before playback, including base motion.

    This is the live counterpart to current-segment scratch admission. The
    normal body/actor planner still runs; no collision policy is edited here.
    Native opening ends attachment at its actual scheduled release frame.
    """
    from cooke.human.human_skills import SkillError
    from cooke.human.human_obstruction_recovery import CollisionBox
    from .recovery_segments import _SourceContactEscape
    from .discard_motion import swept_poses
    from cooke.human.human_recovery_pair_lease import recovery_pair_excluded
    rt, h = adapter.runtime, adapter.human
    if not h.attached or not len(frames):
        return
    scratch = mujoco.MjData(rt.model)
    scratch.qpos[:] = rt.data.qpos
    scratch.mocap_pos[:] = rt.data.mocap_pos
    scratch.mocap_quat[:] = rt.data.mocap_quat
    addresses = [int(h.model.joint(name).qposadr[0]) for name in h.body.names]
    held = h.attached.copy()
    world = adapter.world_boxes([member for name in held for member in adapter.payload(name)])
    last = {name: (rt.pos(name).copy(), adapter.skills.rotation(name).copy()) for name in held}
    escapes = {name: _SourceContactEscape(adapter, name, scratch,
               initial_support=bool(observed_support_geoms(adapter, name))) for name in held}
    narrow = NativeClearance(adapter, scratch, allow_loose=True)
    releases = {name: int(frame) for frame, kind, hand, name in (events or ())
                if kind == "release" and name in held and hand == held[name][0]}
    audit = dict(ok=False, frames=len(frames), source_departures=[], native_clearance_witnesses=[],
                 scope="actual planned native clip before playback; no goal credit")
    h.__dict__.pop("_smores_stack_lift_pending", None)
    stacks = {name: StackSupportLift(adapter, name, scratch) for name in held
              if len(held) == 1 and name not in releases}
    try:
        for index, frame in enumerate(frames):
            scratch.qpos[addresses] = frame
            if pending is not None:
                scratch.qpos[h.base_adr] = pending[0][index]
                if pending[1] is not None:
                    scratch.qpos[h.leg_adr] = pending[1][index]
            mujoco.mj_kinematics(rt.model, scratch)
            for name, (hand, relative, relative_rotation) in held.items():
                if name in releases and index >= releases[name]:
                    continue
                wrist = h.hand_body[hand]
                rotation = scratch.xmat[wrist].reshape(3, 3)
                pose = scratch.xpos[wrist]+rotation@relative, rotation@relative_rotation
                radius = max(np.linalg.norm(box.center-last[name][0])+np.linalg.norm(box.half)
                             for box in adapter.transformed(name, *last[name]))
                interval = h.frame_interval("moving", events)
                minor = measure_minor_interval(adapter, narrow, name, last[name], pose, radius,
                                               index*interval, interval, audit)
                previous = last[name]
                for sample in swept_poses(last[name], pose, radius):
                    for box in adapter.transformed(name, *sample):
                        for other in world:
                            if (box.geom, other.geom) in minor:
                                continue
                            if recovery_pair_excluded(h, box.geom, other.geom):
                                continue
                            if name in stacks and stacks[name].check(box.geom, other.geom, sample, index*interval):
                                continue
                            rotation = scratch.geom_xmat[other.geom].reshape(3, 3)
                            native = CollisionBox(scratch.geom_xpos[other.geom]+rotation@rt.model.geom_aabb[other.geom, :3],
                                                  other.half, rotation, other.geom, other.owner)
                            if escapes[name].check(box, native, sample, index*h.frame_interval("moving", events)):
                                continue
                            if box.intersects(native, .0002) and not narrow.certify(
                                    name, box.geom, other.geom, previous, sample, radius,
                                    receiving_phase=getattr(h, "phase_name", None)):
                                audit["first_obstruction"] = dict(item=name, pair=[box.geom, other.geom],
                                    obstacle=other.owner, geom_name=rt.model.geom(other.geom).name,
                                    native_gap_m=narrow.gap(name, (box.geom, other.geom), sample),
                                    position=np.asarray(sample[0]).tolist(), rotation=np.asarray(sample[1]).tolist())
                                raise SkillError("native held clip intersects "+other.owner)
                    previous = sample
                last[name] = pose
        if require_departure:
            for name, escape in escapes.items():
                if name not in releases:
                    escape.finish()
        for stack in stacks.values():
            stack.finish(require_departure)
        finish_minor_preview(adapter, audit)
        audit["ok"] = True
        used = {name: stack.used() for name, stack in stacks.items() if stack.used()}
        if used:
            name, rows = next(iter(used.items()))
            h._smores_stack_lift_pending = dict(adapter=adapter, item=name, frames=frames, pairs=sorted(rows),
                                                rows=[dict(row) for row in rows.values()])
    except (SkillError, ValueError, RuntimeError) as exc:
        audit["reason"] = str(exc)
        raise
    finally:
        audit["stack_support_lift"] = [row for stack in stacks.values() for row in stack.summary()]
        audit["source_departures"] = [row for escape in escapes.values() for row in escape.summary()]
        audit["native_clearance_witnesses"] = narrow.records
        adapter.binding.setdefault("live_held_clip_previews", []).append(audit)
        if not audit["ok"] and "first_obstruction" in audit and callable(getattr(h, "_emit", None)):
            h._emit("smores_material_clip_refusal", phase=getattr(h, "phase_name", None), **audit["first_obstruction"])


def released_food_clearance_pair(adapter, payload_geom, obstacle_geom):
    """True when an enclosing-box overlap with released food may be cleared by positive native distance.

    Rods (skewer shafts) and round food are much smaller than their oriented
    boxes, so neighbouring rods overlap as boxes while staying physically apart.
    Only a released, settled, unclaimed food item or rod part (no Robot contact)
    outside the heater qualifies, and only for positive clearance: this never
    grants an overlap, masks a contact or applies to actors or fixtures.
    """
    rt = adapter.runtime
    owner = getattr(adapter, "_geom_owners", {}).get(int(obstacle_geom))
    if owner is None:
        return False
    rods = {part: [rod["skewer"], rod["marshmallow"]] for rod in (getattr(rt, "items", None) or {}).values()
            for part in (rod["skewer"], rod["marshmallow"])}
    names = rods.get(owner, [owner] if owner in rt.materials else None)
    if names is None or set(names) & set(rt.attached()):
        return False
    speed = getattr(rt, "speed", None)
    if speed is not None and not all(0. <= speed(n) < .05 for n in names):
        return False
    from .repair import partner_conflict
    return not (heat_apparatus_geometry(adapter, int(obstacle_geom))
                or partner_conflict(rt, getattr(adapter, "actor", "0"), names))


def fixed_geometry(adapter, geom):
    """A static fixture is distinct from actors and movable semantic items."""
    model = adapter.runtime.model
    if geom in getattr(adapter, "_geom_owners", {}):
        return False
    body = int(model.geom_bodyid[geom])
    while body:
        name = model.body(body).name or ""
        if (model.body_jntnum[body] or name in ("base", "other__base")
                or name.startswith(("yam_", "panda_", "other__"))):
            return False
        body = int(model.body_parentid[body])
    return True


def heat_apparatus_geometry(adapter, geom):
    """Hot geometry of the heating device: rack supports and the parts at the heated volume.

    Derived from the runtime's own heat zone and rack contract, never from an
    item identifier. A part of the heat-zone owner counts only where its box
    reaches the heated volume grown by HEAT_APPARATUS_MARGIN (plate floor,
    walls and lip, racks, lamp head, knob housing). Its stand (feet, legs, the
    housing under the plate floor) lies entirely below or beside that volume
    and stays ordinary fixed geometry. Any other geom counts when its box
    overlaps the heated volume itself. A failed lookup counts as heat
    apparatus so that a Human assistance path refuses instead of guessing.
    """
    rt = adapter.runtime
    model = rt.model
    geom = int(geom)
    if any(geom in group for group in getattr(rt, "rack_geoms", ()) or ()):
        return True
    zone = getattr(getattr(rt, "heat_marsh", None), "zone", None)
    if zone is None:
        return False
    try:
        rotation = np.asarray(zone.rot, float).reshape(3, 3)
        center, half = np.asarray(zone.center, float), np.asarray(zone.half, float)
        extent = np.abs(rotation) @ half
        low, high = adapter.geom_box(geom).bounds
        def reaches(grow):
            return bool(np.all(high > center-extent-grow) and np.all(low < center+extent+grow))
        if heat_zone_owner_geometry(model, zone, geom):
            margin = dict(HEAT_APPARATUS_MARGIN, **dict(
                (getattr(adapter, "config", None) or {}).get("heat_apparatus_margin") or {}))
            return reaches(np.array([float(margin["xy_m"]), float(margin["xy_m"]), float(margin["z_m"])]))
        return reaches(np.zeros(3))
    except Exception:
        return True


HEAT_APPARATUS_MARGIN = dict(xy_m=.02, z_m=.002)


def heat_zone_owner_geometry(model, zone, geom):
    """True for any geom of the body tree that owns the heat-zone source."""
    kind, _, name = str(getattr(zone, "source", "")).partition(":")
    root = 0
    if kind in ("site", "anchor") and name:
        for object_type, lookup in ((mujoco.mjtObj.mjOBJ_SITE, model.site_bodyid),
                                    (mujoco.mjtObj.mjOBJ_BODY, None),
                                    (mujoco.mjtObj.mjOBJ_GEOM, model.geom_bodyid)):
            index = mujoco.mj_name2id(model, object_type, name)
            if index >= 0:
                root = int(index if lookup is None else lookup[index])
                break
    while root and int(model.body_parentid[root]):
        root = int(model.body_parentid[root])
    body = int(model.geom_bodyid[int(geom)])
    while root and body:
        if body == root:
            return True
        body = int(model.body_parentid[body])
    return False


BLOCKER_ROLES = ("robot", "human", "heat_apparatus", "fixture", "material", "movable")


def blocker_descriptor(adapter, geoms):
    """Structured role of the geometry that blocked a Human segment.

    ``blocker_role`` is one of BLOCKER_ROLES (or ``unknown``). Failure reason
    strings are unchanged; callers attach this dict beside them.
    """
    rt = adapter.runtime
    model = rt.model
    from cooke.human.contact_rules import _geometry_roles
    _, actor_geoms = _geometry_roles(model)
    owners = getattr(adapter, "_geom_owners", {})
    rows = []
    for value in geoms:
        try:
            geom = int(str(value).removeprefix("@geom:"))
        except ValueError:
            owner = str(value)
            rows.append(dict(role="material" if owner in getattr(rt, "materials", {}) else "movable",
                             geom=None, owner=owner))
            continue
        if not 0 <= geom < model.ngeom:
            continue
        body = int(model.geom_bodyid[geom])
        chain, cursor = [], body
        while cursor:
            chain.append(model.body(cursor).name or "")
            cursor = int(model.body_parentid[cursor])
        owner = owners.get(geom)
        if actor_geoms[geom]:
            role = "human" if any(name in ("base", "other__base") for name in chain) else "robot"
        elif owner is not None:
            role = "material" if owner in getattr(rt, "materials", {}) else "movable"
        elif heat_apparatus_geometry(adapter, geom):
            role = "heat_apparatus"
        elif fixed_geometry(adapter, geom):
            role = "fixture"
        else:
            role = "movable"
        row = dict(role=role, geom=geom, geom_name=model.geom(geom).name or None,
                   body_name=model.body(body).name or None, owner=owner or "@geom:"+str(geom))
        if role in ("robot", "human"):
            words = " ".join(chain+[model.geom(geom).name or ""]).lower()
            side = "left" if "left" in words else "right" if "right" in words else None
            part = ("gripper" if any(w in words for w in ("grip", "finger", "jaw", "hand")) else
                    "arm" if any(w in words for w in ("link", "arm", "wrist", "elbow", "shoulder")) else "body")
            row.update(part=part, side=side)
        rows.append(row)
    if not rows:
        return dict(blocker_role="unknown", blocker_geom=None, blockers=[])
    first = min(rows, key=lambda row: BLOCKER_ROLES.index(row["role"]))
    result = dict(blocker_role=first["role"], blocker_geom=first.get("geom"),
                  blocker_geom_name=first.get("geom_name"), blocker_body=first.get("body_name"),
                  blocker_owner=first.get("owner"), blockers=rows)
    if first["role"] in ("robot", "human"):
        result.update(blocker_part=first["part"], blocker_side=first["side"])
    return result


def observed_support_geoms(adapter, name):
    """Actual shallow upward static contacts of this held rigid material."""
    rt = adapter.runtime
    own = {geom for member in adapter.payload(name) for geom in adapter.geoms(member)}
    result = set()
    for row in rt.data.contact[:rt.data.ncon]:
        first, second = int(row.geom1), int(row.geom2)
        if (first in own) == (second in own) or not -.001 <= float(row.dist) <= .001:
            continue
        other = second if first in own else first
        away = np.asarray(row.frame[:3])*(-1. if first in own else 1.)
        if np.all(np.isfinite(away)) and away[2] >= .5 and fixed_geometry(adapter, other):
            result.add(other)
    return result


class NativeClearance:
    """Bounded static-fixture narrow phase, including the interpolated sweep.

    Signed distance is 1-Lipschitz in payload point travel. Endpoint gaps
    larger than half the interval's travel bound plus clearance certify its
    interior; otherwise bisect. AABB overlap alone is never a contact witness.
    Actors keep the existing conservative rejection. An explicit Human-only
    loose-material mode uses the same signed sweep and bounded minor scope.
    Declared base lowering alone may use the existing native floor-contact
    tolerance, with its native face bounds and full receiving footprint.
    """
    def __init__(self, adapter, scratch, *, clearance_m=.0002, max_queries=4096, allow_loose=False):
        self.adapter, self.runtime, self.scratch = adapter, adapter.runtime, scratch
        self.margin, self.max_queries = clearance_m, max_queries
        self.allow_loose = allow_loose
        self.cache, self.records = {}, []

    def gap(self, name, pair, pose):
        key = name, tuple(pair), tuple(np.r_[pose[0], np.asarray(pose[1]).reshape(9)])
        if key in self.cache:
            return self.cache[key]
        if len(self.cache) >= self.max_queries:
            return None
        rt, model = self.runtime, self.runtime.model
        initial_rotation = rt.data.xmat[rt.body(name)].reshape(3, 3)
        delta = np.asarray(pose[1])@initial_rotation.T
        for member in self.adapter.payload(name):
            body = rt.body(member)
            joint = int(model.body_jntadr[body])
            if joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
                return None
            address = int(model.jnt_qposadr[joint])
            self.scratch.qpos[address:address+3] = np.asarray(pose[0])+delta@(rt.pos(member)-rt.pos(name))
            rotation = delta@rt.data.xmat[body].reshape(3, 3)
            quaternion = np.empty(4)
            mujoco.mju_mat2Quat(quaternion, rotation.reshape(9))
            self.scratch.qpos[address+3:address+7] = quaternion
        mujoco.mj_kinematics(model, self.scratch)
        gap = float(mujoco.mj_geomDistance(model, self.scratch, *pair, .05, None))
        self.cache[key] = gap if np.isfinite(gap) else None
        return self.cache[key]

    def receiving_floor(self, name, geom, phase):
        """Only the declared static receiving floor of an ordinary base descent."""
        if (phase != "lower ingredient onto measured receiving support"
                or getattr(self.adapter, "task", None) != "PlaceBottomCracker"
                or self.adapter.binding.get("material") != name
                or geom not in self.adapter.intended()[1]):
            return None
        from .pose_contract import face_policy
        cfg = face_policy(self.runtime)
        floor = self.adapter.receiving_floor(geom)
        return (floor, cfg) if floor is not None and cfg.get("enabled") else None

    def receiving_pose(self, name, geom, pose, receiving):
        from .pose_contract import broad_face
        floor, cfg = receiving
        own = broad_face(pose[1], self.runtime.materials[name]["size_xyz_m"])
        support = broad_face(self.runtime.data.geom_xmat[geom].reshape(3, 3), self.runtime.model.geom_size[geom])
        relative = float(np.degrees(np.arccos(np.clip(abs(np.dot(own["normal_world"], support["normal_world"])), 0., 1.))))
        return (own["tilt_from_horizontal_deg"] <= cfg["max_tilt_deg"]
                and support["tilt_from_horizontal_deg"] <= cfg["max_tilt_deg"]
                and relative <= cfg["max_relative_tilt_deg"]
                and self.adapter.floor_contains(self.adapter.transformed(name, *pose), floor, 0.))

    def certify(self, name, payload_geom, obstacle_geom, start, end, radius, *,
                receiving_phase=None, allowed_overlap_m=0.):
        fixed = fixed_geometry(self.adapter, obstacle_geom)
        loose = (self.allow_loose and not fixed and loose_human_material_pair(
            self.adapter, name, (payload_geom, obstacle_geom)) is not None)
        food = (not fixed and not loose and not allowed_overlap_m
                and released_food_clearance_pair(self.adapter, payload_geom, obstacle_geom))
        if (not fixed and not loose and not food
                or allowed_overlap_m and (not loose or not 0. < allowed_overlap_m <= .006)):
            return False
        pair = int(payload_geom), int(obstacle_geom)
        minimum, queries_before = [float("inf")], len(self.cache)
        reason = ["unknown_native_gap_or_sweep_budget"]
        margin, receiving = -allowed_overlap_m if allowed_overlap_m else self.margin, None
        def check(first, last, depth=0):
            a, b = self.gap(name, pair, first), self.gap(name, pair, last)
            if a is None or b is None:
                return False
            minimum[0] = min(minimum[0], a, b)
            if min(a, b) <= margin:
                reason[0] = "native_clearance_below_margin"
                return False
            if receiving is not None:
                from cooke.evaluation.placement import POLICY
                if any(gap <= POLICY.max_gap_m and not self.receiving_pose(name, obstacle_geom, pose, receiving)
                       for gap, pose in ((a, first), (b, last))):
                    reason[0] = "outside_native_receiving_footprint_or_face"
                    return False
            angle = float((Rotation.from_matrix(last[1])*Rotation.from_matrix(first[1]).inv()).magnitude())
            travel = float(np.linalg.norm(last[0]-first[0])+radius*angle)
            if min(a, b) > margin+travel/2:
                return True
            if depth >= 16:
                return False
            middle = ((np.asarray(first[0])+last[0])/2,
                      Slerp([0., 1.], Rotation.from_matrix([first[1], last[1]]))(.5).as_matrix())
            return check(first, middle, depth+1) and check(middle, last, depth+1)
        ok = check(start, end)
        if not ok:
            receiving = self.receiving_floor(name, obstacle_geom, receiving_phase)
            if receiving is not None:
                from cooke.evaluation.placement import POLICY
                margin = -POLICY.max_penetration_m
                ok = check(start, end)
        self.records.append(dict(item=name, pair=list(pair), clear=ok,
            minimum_sampled_gap_m=None if not np.isfinite(minimum[0]) else minimum[0],
            queries=len(self.cache)-queries_before,
            reason=("native_intended_receiving_contact" if receiving is not None else
                    "native_bounded_minor_sweep" if allowed_overlap_m else "native_positive_sweep_clearance") if ok else reason[0],
            minimum_allowed_gap_m=margin,
            scope="private interpolated payload FK sweep; no collision masks"))
        return ok
