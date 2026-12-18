"""Small scratch admission seam for existing authored recovery step phases.

Only the current concrete command list is solved. Callbacks/claims/native
bookkeeping are never run in scratch; a future grasp is never certified.
"""
from copy import deepcopy
from contextlib import contextmanager
from itertools import count
from time import monotonic

import mujoco
import numpy as np

from cooke.human.human_skills import SkillError


_SEGMENT_TOKENS = count()


def _segment_entry(queue, token, key):
    """Index of the queue entry that carries this segment's marker.

    ``HumanController.begin`` shallow-copies every phase dict, so queue
    entries are never the objects ``checked_steps`` built. The marker value
    (a unique string, so a deepcopied queue still matches) survives that copy;
    identity of the dict does not.
    """
    return next((i for i, entry in enumerate(queue) if entry.get(key) == token), None)


def held_route_continuation(driver, expectation, *, adapter=None, label=None):
    """Remove the original segment (and its witness) that a held route replaces.

    Returns the leading guard calls to run before the route. The route ends
    at the original segment endpoint and ``complete`` calls the same witness,
    so the remaining authored phases (descent, release, ...) continue from the
    actual post-route state, each re-admitted by its own checked segment. If
    the original entry can no longer be located, the route still runs and the
    queue continues with what follows; that is recorded, never silently.
    """
    token = expectation["token"]
    queue = driver.queue
    index = _segment_entry(queue, token, "_smores_segment_token")
    witness = _segment_entry(queue, token, "_smores_segment_witness")
    if (index is not None and witness is not None and witness > index
            and all(entry.get("kind") == "call" for entry in queue[:index])):
        guards = queue[:index]
        del queue[:index+1]
        del queue[witness-index-1]
        return guards
    for key in ("_smores_segment_witness", "_smores_segment_token"):
        found = _segment_entry(queue, token, key)
        if found is not None:
            del queue[found]
    if adapter is not None:
        rt = adapter.runtime
        rt.events.append(dict(kind="human_held_route_continuation_fallback", t=float(rt.data.time),
            actor=getattr(adapter, "actor", None), segment=label, original_index=index, witness_index=witness,
            remaining_phases=[entry.get("name", entry.get("kind")) for entry in queue], goal_credit=False))
    return []


def record_blocker(adapter, branch, geoms, *, recovery_log=True, **detail):
    """Attach the structured blocker role beside an unchanged failure reason.

    Written to the atomic binding (``obstruction_blocker``), optionally to its
    ``recovery_events`` list that the executor copies into the atomic result,
    and to the runtime event log. Never changes any admission decision.
    """
    try:
        from .recovery_geometry import blocker_descriptor
        descriptor = blocker_descriptor(adapter, geoms)
    except Exception as exc:
        descriptor = dict(blocker_role="unknown", blocker_geom=None, blockers=[],
                          descriptor_error=type(exc).__name__+": "+str(exc))
    rt = adapter.runtime
    row = dict(descriptor, branch=branch, t=float(rt.data.time), actor=getattr(adapter, "actor", None),
               original_task=getattr(adapter, "task", None), material=getattr(adapter, "item", None), **detail)
    binding = getattr(adapter, "binding", None)
    if isinstance(binding, dict):
        binding["obstruction_blocker"] = deepcopy(row)
        if recovery_log:
            binding.setdefault("recovery_events", []).append(deepcopy(row))
    events = getattr(rt, "events", None)
    if isinstance(events, list):
        events.append(dict(row, kind="human_obstruction_blocker"))
    return row


def _record_segment_blocker(adapter, h, label, obstruction, failure):
    obstacle = obstruction.get("obstacle") or {}
    geoms = [obstacle["geom_id"]] if obstacle.get("geom_id") is not None else []
    binding = getattr(adapter, "binding", {}) or {}
    record_blocker(adapter, "segment_blocked", geoms, segment=label, reason=[str(f) for f in failure],
                   predicted_gap_m=obstruction.get("native_gap_m"), held=sorted(getattr(h, "attached", {})),
                   source_assistance_declined=list(binding.get("source_assistance_declined", []))[-1:],
                   held_route_declined=list(binding.get("held_route_declined", []))[-1:])


ADJACENT_FIXED = "adjacent static fixture"


def adjacent_fixed_geoms(adapter, own, band_m):
    """Static collidable fixtures within band_m (native distance) of a held payload's geoms now."""
    from .recovery_geometry import fixed_geometry
    rt = adapter.runtime
    model, data = rt.model, rt.data
    own = [int(g) for g in own]
    if not own:
        return set()
    xmat = data.geom_xmat.reshape(-1, 3, 3)
    centre = data.geom_xpos+np.einsum("nij,nj->ni", xmat, model.geom_aabb[:, :3])
    extent = np.einsum("nij,nj->ni", np.abs(xmat), model.geom_aabb[:, 3:])
    lo, hi = (centre-extent)[own].min(axis=0)-band_m, (centre+extent)[own].max(axis=0)+band_m
    collidable = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    near = np.flatnonzero(collidable & np.all(centre+extent > lo, axis=1) & np.all(centre-extent < hi, axis=1))
    top = float((centre+extent)[own, 2].max())
    found = set()
    for other in near:
        other = int(other)
        if other in own or other in getattr(adapter, "_geom_owners", {}) or not fixed_geometry(adapter, other):
            continue
        if float((centre-extent)[other, 2]) >= top:
            continue
        if any(float(mujoco.mj_geomDistance(model, data, geom, other, band_m, None)) < band_m for geom in own):
            found.add(other)
        if len(found) >= 4:
            break
    return found


class _SourceContactEscape:
    """Scratch-only departure from declared supply contacts and near pairs.

    Exact native distance replaces an enclosing-box false positive for these
    pairs only. It never changes contact policy or certifies a future grasp.
    """
    shallow_m, clear_m, epsilon_m, sample_m = .001, .001, .000001, .0005
    near_m = .0002
    max_distance_m, max_angle_deg, max_seconds = .03, 15., 2.
    near_fixed_m = .001
    adjacent_overlap_m = .001
    adjacent_resting_m, adjacent_resting_overlap_m = .0002, .003

    def __init__(self, adapter, name, scratch, *, initial_support=False):
        rt = adapter.runtime
        self.model, self.scratch, self.rows = rt.model, scratch, {}
        self.classifications, self.sibling_exclusions = [], []
        self.position = rt.pos(name).copy()
        self.rotation = rt.data.xmat[rt.body(name)].reshape(3, 3).copy()
        self.adapter, self.name = adapter, name
        from .recovery_geometry import NativeClearance
        self.narrow = NativeClearance(adapter, scratch)
        source = rt.materials.get(name, {}).get("source_container")
        in_supply = bool(source and rt.material_in_supply(name))
        if (adapter.payload(name) != [name] and not initial_support) or not (in_supply or initial_support):
            return
        body = rt.body(name)
        joint = int(self.model.body_jntadr[body])
        if joint < 0 or self.model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
            return
        self.address = int(self.model.jnt_qposadr[joint])
        own = {geom for member in adapter.payload(name) for geom in adapter.geoms(member)}
        supports = set(rt.support.support_geoms(rt, source)) if in_supply else set()
        if initial_support:
            from .recovery_geometry import observed_support_geoms
            observed = observed_support_geoms(adapter, name)
            supports.update(observed)
        for geom in tuple(supports):
            ancestor = int(self.model.geom_bodyid[geom])
            while ancestor and not self.model.body_jntnum[ancestor]:
                ancestor = int(self.model.body_parentid[ancestor])
            if ancestor or geom in adapter._geom_owners:
                supports.remove(geom)
        candidates = {geom: "static source" if in_supply else "observed current support" for geom in supports}
        if initial_support:
            candidates.update((geom, ADJACENT_FIXED) for geom in adjacent_fixed_geoms(adapter, own, self.near_fixed_m)
                              if geom not in candidates)
        from .repair import partner_conflict
        original = rt.materials.get(name, {})
        if len(rt.materials) > 64:
            self.classifications.append(dict(reason="material_count_budget", qualified=False))
            return
        for other, material in sorted(rt.materials.items()):
            if not in_supply or other == name or material.get("source_container") != source:
                continue
            if (material.get("source_side") != original.get("source_side")
                    or material.get("kind") != original.get("kind")
                    or other in rt.attached() or other in rt.material_used or rt.in_assembly(other)
                    or not rt.material_in_supply(other) or not 0. <= rt.speed(other) < .05
                    or rt.claims.owners(other) or rt.claims.owners("material/"+other)
                    or partner_conflict(rt, adapter.actor, [other])):
                self.sibling_exclusions.append(dict(material=other,
                    reason="source side/kind, release, ownership, usage, supply or motion guard"))
                continue
            candidates.update((geom, "loose same-source sibling") for geom in adapter.geoms(other))
        mujoco.mj_kinematics(self.model, scratch)
        far = {geom for geom in candidates
               if not any(float(mujoco.mj_geomDistance(self.model, scratch, mine, geom, .05, None)) < .05
                          for mine in own)}
        if far:
            self.classifications.append(dict(reason="beyond_native_distance_cap", qualified=False,
                                             dropped_geoms=len(far), cap_m=.05))
            candidates = {geom: kind for geom, kind in candidates.items() if geom not in far}
        if len(own)*len(candidates) > 32:
            self.classifications.append(dict(reason="native_pair_count_budget", qualified=False,
                candidate_pairs=len(own)*len(candidates)))
            return
        contacts = {}
        for contact in rt.data.contact[:rt.data.ncon]:
            first, second = int(contact.geom1), int(contact.geom2)
            if first in own and second in candidates:
                pair, sign = (first, second), -1.
            elif second in own and first in candidates:
                pair, sign = (second, first), 1.
            else:
                continue
            contacts.setdefault(pair, []).append((float(contact.dist),
                sign*np.array(contact.frame[:3]), np.array(contact.pos)))
        mujoco.mj_kinematics(self.model, scratch)
        def record(pair, gap, observed):
            row = dict(payload_geom=pair[0], source_geom=pair[1], source_name=self.model.geom(pair[1]).name,
                source_kind=candidates[pair[1]], observed_contact=observed,
                native_gap_m=gap if np.isfinite(gap) else None, native_distance_cap_m=.05,
                qualified=False, reason="outside_measured_contact_or_positive_near_band")
            self.classifications.append(row)
            return row
        for pair, witnesses in contacts.items():
            gap = float(mujoco.mj_geomDistance(self.model, scratch, *pair, .05, None))
            audit = record(pair, gap, True)
            sibling = candidates[pair[1]] in ("loose same-source sibling", ADJACENT_FIXED)
            if len(contacts) > 4:
                audit["reason"] = "observed_contact_pair_count_budget"
                continue
            if (len(witnesses) > 8 or any(not -self.shallow_m <= distance <= self.shallow_m
                    or not np.all(np.isfinite(normal)) or not np.all(np.isfinite(point))
                    or (not sibling and normal[2] < .5) for distance, normal, point in witnesses)):
                audit["reason"] = "contact_depth_count_or_native_normal_guard"
                continue
            if not np.isfinite(gap) or not -self.shallow_m <= gap <= self.shallow_m:
                audit["reason"] = "unknown_or_deep_native_contact"
                continue
            audit.update(qualified=True, reason="bounded_observed_sibling_contact" if sibling
                         else "bounded_observed_upward_source_contact",
                         contact_normals=[normal.tolist() for _, normal, _ in witnesses])
            self.rows[pair] = dict(initial_gap=gap, gap=gap, best_gap=gap, cleared=False, used=False, shallow=candidates[pair[1]] == ADJACENT_FIXED,
                qualification="observed native loose same-source sibling contact" if sibling
                    else "observed upward native source contact", require_point_progress=not sibling,
                normals=np.array([normal for _, normal, _ in witnesses]),
                points=np.array([self.rotation.T@(point-self.position) for _, _, point in witnesses]),
                best_outward=np.zeros(len(witnesses)), samples=0,
                last_pose=(self.position.copy(), self.rotation.copy()))
        def nearest_first(pair):
            gap = float(mujoco.mj_geomDistance(self.model, scratch, *pair, .05, None))
            return (gap if np.isfinite(gap) else float("inf"), pair)
        for pair in sorted(((first, second) for first in own for second in candidates), key=nearest_first):
            if pair in contacts:
                continue
            closest = np.zeros(6)
            gap = float(mujoco.mj_geomDistance(self.model, scratch, *pair, .05, closest))
            audit = record(pair, gap, False)
            if not np.isfinite(gap) or not np.all(np.isfinite(closest)):
                audit["reason"] = "unknown_native_gap_or_closest_points"
                continue
            if not 1e-9 < gap <= (self.near_fixed_m if candidates[pair[1]] == ADJACENT_FIXED else self.near_m):
                audit["reason"] = "unobserved_nonpositive_gap" if gap <= 1e-9 else "outside_positive_near_band"
                continue
            outward = closest[:3]-closest[3:]
            length = np.linalg.norm(outward)
            if not np.isfinite(length) or length <= 1e-9:
                continue
            normal = outward/length
            sibling = candidates[pair[1]] in ("loose same-source sibling", ADJACENT_FIXED)
            if not sibling and normal[2] < .5:
                audit["reason"] = "static_source_normal_not_upward"
                continue
            if len(contacts) > 4 or len(self.rows) >= 4:
                audit["reason"] = "qualified_pair_count_budget"
                continue
            audit.update(qualified=True, reason="bounded_positive_near_pair", native_normal=normal.tolist())
            self.rows[pair] = dict(initial_gap=gap, gap=gap, best_gap=gap, cleared=False, used=False, shallow=candidates[pair[1]] == ADJACENT_FIXED,
                qualification="measured positive near "+candidates[pair[1]]+"; not an observed contact",
                require_point_progress=not sibling,
                normals=normal[None, :], points=(self.rotation.T@(closest[:3]-self.position))[None, :],
                best_outward=np.zeros(1), samples=0,
                last_pose=(self.position.copy(), self.rotation.copy()))
        self._resting_graze_limits(adapter)

    def _resting_graze_limits(self, adapter):
        """Wider graze for a static fixture the piece already lies against (seen in an H+R run).

        A rod parked on the worktop with its shaft end butted against the
        supply board's side face (native gap 0.5 um) is lifted straight up;
        the first IK frame drifts the end 1.1 mm into that face before it
        rises past the board top. Leaving a pose the piece already has may
        graze such a fixture up to adjacent_resting_overlap_m (not visible at
        the rendered scale; the exact pair is leased while it plays). It must
        still end 1 mm clear within the same 3 cm/15 deg/2 s. Heating
        apparatus keeps the 1 mm bound; actors and movables never qualify.
        """
        from .recovery_geometry import heat_apparatus_geometry
        for (_, geom), row in self.rows.items():
            row["graze_limit"] = self.adjacent_overlap_m
            if not row.get("shallow") or row["initial_gap"] > self.adjacent_resting_m:
                continue
            try:
                hot = heat_apparatus_geometry(adapter, int(geom))
            except Exception:
                hot = True
            if not hot:
                row["graze_limit"] = self.adjacent_resting_overlap_m
                row["resting_against"] = True

    def graze_pairs(self):
        """Exact (payload, fixture) pairs whose admitted departure grazes deeper than the 1 mm default."""
        return {tuple(sorted(pair)): float(row["deepest_gap"]) for pair, row in self.rows.items()
                if row.get("resting_against") and row.get("deepest_gap", 0.) < -self.adjacent_overlap_m}

    def check(self, carried, source, pose, elapsed):
        """Return False for every unqualified pair; refusal remains fail-closed."""
        row = self.rows.get((carried.geom, source.geom))
        if row is None:
            return False
        from .discard_motion import swept_poses
        if not all(np.all(np.isfinite(value)) for value in pose):
            raise SkillError("source escape has unknown actual FK pose")
        radius = np.linalg.norm(carried.center-pose[0])+np.linalg.norm(carried.half)
        for sample in swept_poses(row["last_pose"], pose, radius, spacing=self.sample_m):
            self._sample(row, carried.geom, source.geom, sample, elapsed)
        row["last_pose"] = (np.asarray(pose[0]).copy(), np.asarray(pose[1]).copy())
        return True

    def _sample(self, row, carried_geom, source_geom, pose, elapsed):
        position, rotation = pose
        gap = self.narrow.gap(self.name, (carried_geom, source_geom), pose)
        gap = float("nan") if gap is None else gap
        row.update(gap=gap, used=True, samples=row["samples"]+1)
        row["last_sample"] = dict(position_world_m=np.asarray(position).tolist(),
            rotation_world=np.asarray(rotation).tolist(), elapsed_s=float(elapsed),
            native_gap_m=gap if np.isfinite(gap) else None, best_gap_before_m=row["best_gap"],
            initial_gap_m=row["initial_gap"], displacement_world_m=(position-self.position).tolist())
        if np.isfinite(gap):
            row["minimum_gap"] = min(row.get("minimum_gap", row["initial_gap"]), gap)
        if not np.isfinite(gap):
            raise SkillError("source escape has unknown native gap @geom:"+str(source_geom))
        if row["cleared"]:
            if gap < self.clear_m-self.epsilon_m:
                raise SkillError("source escape reentered cleared contact @geom:"+str(source_geom))
            return
        angle = np.degrees(np.arccos(np.clip((np.trace(rotation@self.rotation.T)-1)/2, -1., 1.)))
        if (np.linalg.norm(position-self.position) > self.max_distance_m
                or angle > self.max_angle_deg or elapsed > self.max_seconds):
            raise SkillError("source escape exceeded its displacement/rotation/time bound")
        points = np.asarray(position)+(rotation@row["points"].T).T
        original = self.position+(self.rotation@row["points"].T).T
        outward = np.einsum("ij,ij->i", points-original, row["normals"])
        row["last_sample"].update(rotation_change_deg=float(angle), outward_m=outward.tolist(),
                                  best_outward_before_m=row["best_outward"].tolist())
        if row.get("shallow"):
            row["deepest_gap"] = min(row.get("deepest_gap", gap), gap)
            if gap < -row.get("graze_limit", self.adjacent_overlap_m):
                raise SkillError("source escape exceeded the shallow adjacent bound @geom:"+str(source_geom))
        elif gap < row["best_gap"]-self.epsilon_m or np.any(outward < row["best_outward"]-self.epsilon_m):
            raise SkillError("source escape worsened measured contact @geom:"+str(source_geom))
        row["best_gap"] = max(row["best_gap"], gap)
        row["best_outward"] = np.maximum(row["best_outward"], outward)
        row["cleared"] = gap >= self.clear_m

    def finish(self):
        for pair, row in self.rows.items():
            if row["used"] and (not row["cleared"] or
                    (row["require_point_progress"] and np.any(row["best_outward"] < self.epsilon_m))):
                raise SkillError("source escape did not actually separate @geom:"+str(pair[1]))

    def summary(self):
        return [dict(payload_geom=pair[0], source_geom=pair[1],
            source_name=self.model.geom(pair[1]).name, initial_gap_m=row["initial_gap"],
            final_gap_m=row["gap"] if np.isfinite(row["gap"]) else None,
            minimum_gap_m=row.get("minimum_gap", row["initial_gap"]),
            cleared=row["cleared"], used=row["used"], samples=row["samples"],
            qualification=row["qualification"],
            last_sample=deepcopy(row.get("last_sample")),
            graze_limit_m=row.get("graze_limit"), resting_against=bool(row.get("resting_against")),
            scope="scratch current segment only; native policy unchanged") for pair, row in self.rows.items()]


def command_sequence(human, commands):
    """Native solver endpoints are the start of the next concrete command."""
    previous_end = None
    for index, command in enumerate(commands):
        start = human.body.joints().copy()
        if previous_end is not None and not np.allclose(start, previous_end, atol=1e-10):
            raise SkillError("current recovery preview lost sequential solver endpoint")
        frames, events, text = human._move(command(human), human.objects_h())
        if frames is None:
            raise SkillError(str(text) or "current recovery segment has no native route")
        previous_end = np.asarray(frames[-1]).copy()
        if not np.allclose(human.body.joints(), previous_end, atol=1e-8):
            raise SkillError("accepted recovery frames do not retain private solver endpoint")
        if events and index != len(commands)-1:
            raise SkillError("split recovery segment at actual capture/release before future planning")
        yield start, frames, events


@contextmanager
def owned_payload_preview(human):
    """Delegate only payload admission to the caller's complete scratch sweep.

    Native trunk, gait, feet and joint checks still run. This scope never
    admits playback: endpoint discovery is followed by full candidate checks.
    """
    missing = object()
    previous = getattr(human, "_smores_payload_scratch_owner", missing)
    previous_adapter = getattr(human, "_smores_payload_adapter", missing)
    human._smores_payload_scratch_owner = True
    try:
        yield
    finally:
        if previous is missing:
            human.__dict__.pop("_smores_payload_scratch_owner", None)
        else:
            human._smores_payload_scratch_owner = previous
        if previous_adapter is missing:
            human.__dict__.pop("_smores_payload_adapter", None)
        else:
            human._smores_payload_adapter = previous_adapter


def preview_authored_segment(human, preview):
    """Retain the authored hand when the generic preview resets constraints.

    Pickup commands cache their first selected hand in a closure. Letting a
    scratch-only reset choose another hand changes the later live command too.
    Other generic preview resets and its complete rollback remain unchanged.
    """
    forced_side = getattr(human, "force_side", None)
    with owned_payload_preview(human):
        return human.preview_reach(preview, prepare=lambda driver: setattr(driver, "force_side", forced_side))


FIXTURE_PASS_DEFAULTS = dict(enabled=True, max_depth_m=.012, max_elapsed_s=1.8, lease_s=2.)


def _fixture_pass_config(adapter):
    cfg = dict(FIXTURE_PASS_DEFAULTS, **dict((getattr(adapter, "config", None) or {}).get("held_fixture_pass") or {}))
    cfg["max_depth_m"] = min(float(cfg["max_depth_m"]), .015)
    cfg["lease_s"] = min(float(cfg["lease_s"]), 2.)
    cfg["max_elapsed_s"] = min(float(cfg["max_elapsed_s"]), cfg["lease_s"]-.1)
    return cfg


def _fixture_pass_obstacle(adapter, name, geom):
    """A single cold Human-held material against a static non-heater fixture."""
    from .recovery_geometry import fixed_geometry, heat_apparatus_geometry
    from .repair import partner_conflict
    rt, h = adapter.runtime, adapter.human
    if name not in rt.materials or name not in h.attached or len(h.attached) != 1 or adapter.payload(name) != [name]:
        return False
    measure = rt.material_measure(name)
    if measure.hot or measure.in_discard or partner_conflict(rt, adapter.actor, [name]):
        return False
    if heat_apparatus_geometry(adapter, int(geom)):
        return False
    if fixed_geometry(adapter, int(geom)):
        return True
    other = getattr(adapter, "_geom_owners", {}).get(int(geom))
    if other is None or other == name or other not in rt.materials or other in rt.attached():
        return False
    other_measure = rt.material_measure(other)
    return not (other_measure.hot or other_measure.in_discard or rt.in_assembly(other)
                or partner_conflict(rt, adapter.actor, [other]))


def _fixture_pass_gap(adapter, h, scratch, name, box, geom, sample):
    """Native signed distance of the exact pair at one sampled held pose (scratch only)."""
    try:
        body = adapter.runtime.body(name)
        joint = int(h.model.body_jntadr[body])
        if joint < 0 or h.model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
            return None
        address = int(h.model.jnt_qposadr[joint])
        saved = scratch.qpos[address:address+7].copy()
        quaternion = np.empty(4)
        mujoco.mju_mat2Quat(quaternion, np.asarray(sample[1]).reshape(9))
        scratch.qpos[address:address+3] = sample[0]
        scratch.qpos[address+3:address+7] = quaternion
        mujoco.mj_kinematics(h.model, scratch)
        gap = float(mujoco.mj_geomDistance(h.model, scratch, int(box.geom), int(geom), .05, None))
        scratch.qpos[address:address+7] = saved
        mujoco.mj_kinematics(h.model, scratch)
        return gap if np.isfinite(gap) else None
    except Exception:
        return None


def _begin_fixture_pass_lease(adapter, h, label, name, pairs):
    from cooke.human.human_recovery_pair_lease import OriginalActionPairLease
    rt = adapter.runtime
    cfg = _fixture_pass_config(adapter)
    policy = getattr(mujoco.get_mjcb_contactfilter(), "__self__", None)
    if policy is None:
        raise SkillError("held fixture pass requires the world contact policy")
    serial = getattr(h, "_smores_fixture_pass_serial", 0)+1
    h._smores_fixture_pass_serial = serial
    def emit(kind, **event):
        rt.events.append(dict(kind=kind, t=float(rt.data.time), goal_credit=False, **event))
    try:
        lease = OriginalActionPairLease(policy, ("held_fixture_pass", name, serial), set(pairs), actor=adapter.actor,
                                        phase="held_fixture_shallow_pass", duration_s=cfg["lease_s"], emit=emit)
        h.recovery_pair_lease = lease.begin(float(rt.data.time), "held payload passes a static fixture shallowly")
    except ValueError as exc:
        raise SkillError("held fixture pass lease refused: "+str(exc))
    row = dict(kind="human_fixture_shallow_pass", t=float(rt.data.time), actor=adapter.actor, item=name,
               segment=label, exact_pairs=[dict(geoms=list(p), names=[h.model.geom(g).name for g in p],
                                               min_predicted_gap_m=gap) for p, gap in sorted(pairs.items())],
               max_depth_m=cfg["max_depth_m"], lease_s=cfg["lease_s"], goal_credit=False,
               scope="exact held-payload/static-fixture pairs for one played segment; release, support and goal checks unchanged")
    rt.events.append(row)
    adapter.binding.setdefault("fixture_pass", []).append({k: v for k, v in row.items() if k != "kind"})


def checked_steps(adapter, phases, *, original_task, original_item, history=None, guard=None, allow_fallback=True):
    """Wrap authored step phases with scratch admission and measured progress.

    Stance, callbacks and native dwells retain their existing implementation.
    Down/close and later held lift/carry are separate current-state segments.
    This seam grants no new collision assistance or final effect credit.
    """
    skills, rt, human = adapter.skills, adapter.runtime, adapter.human
    adapter.binding["held_segment_gateway"] = True
    out = []
    for phase in phases:
        if phase.get("_smores_checked_segment"):
            def inherited_guard(h):
                if guard:
                    guard()
                if history is not None and any(rt.sessions.state[key] != value for key, value in history.items()):
                    raise SkillError("current recovery segment changed original heat history")
            out.extend([skills.call(inherited_guard), phase, skills.call(inherited_guard)])
            continue
        if phase.get("kind") != "steps":
            out.append(phase)
            continue
        commands = tuple(phase["steps"])
        label = phase.get("name", "authored recovery steps")
        expectation = {}
        def admit(h, commands=commands, label=label, expectation=expectation,
                  source_lift=bool(phase.get("source_material_lift")),
                  initial_support=bool(phase.get("initial_support_lift")), authored_phase=phase):
            from cooke.human.human_obstruction_recovery import CollisionBox
            from .recovery_motion import digest
            from .discard_motion import swept_poses
            from cooke.human.human_recovery_pair_lease import recovery_pair_excluded, scoped_recovery_pairs, ScratchRecoveryPairView
            h._smores_payload_adapter = adapter
            if expectation.get("up_route"):
                commands = tuple(expectation["phase"]["steps"])
            if guard:
                guard()
            before = dict(qpos=digest(h.data.qpos), qvel=digest(h.data.qvel), eq=digest(h.data.eq_active),
                          grasp=digest(h.attached), claims=digest(rt.claims.history),
                          heat=digest(rt.heat.snapshot()), sessions=digest(rt.sessions.state),
                          masks=digest((h.model.geom_contype, h.model.geom_conaffinity)),
                          callback=id(mujoco.get_mjcb_contactfilter()))
            saved = {name: deepcopy(getattr(h, name)) for name in
                     ("last_smores_preview", "placement_tolerance_m", "soft_wrist_turns", "phase_name") if hasattr(h, name)}
            saved_natural = {name: deepcopy(getattr(h.natural, name)) for name in
                             ("release_deltas", "_skip_step") if hasattr(h.natural, name)}
            scratch = mujoco.MjData(h.model)
            scratch.qpos[:] = h.data.qpos
            scratch.mocap_pos[:] = h.data.mocap_pos
            scratch.mocap_quat[:] = h.data.mocap_quat
            addresses = [int(h.model.joint(name).qposadr[0]) for name in h.body.names]
            held = deepcopy(h.attached)
            obstacles = adapter.world_boxes([member for name in held for member in adapter.payload(name)])
            last = {name: (rt.pos(name).copy(), skills.rotation(name).copy()) for name in held}
            source_low = {name: min(b.bounds[0][2] for member in adapter.payload(name)
                                   for b in adapter.boxes(member)) for name in held}
            source_contacts = {}
            for name in held:
                own = {g for member in adapter.payload(name) for g in adapter.geoms(member)}
                source_contacts[name] = {int(other) for contact in rt.data.contact[:rt.data.ncon]
                    if float(contact.dist) <= .001
                    for first, other in ((contact.geom1, contact.geom2), (contact.geom2, contact.geom1))
                    if int(first) in own and int(other) not in own}
            from .recovery_geometry import observed_support_geoms
            current_support = initial_support or any(observed_support_geoms(adapter, name) for name in held)
            source_escapes = {name: _SourceContactEscape(adapter, name, scratch, initial_support=current_support)
                              for name in held}
            from .recovery_geometry import NativeClearance, measure_minor_interval, finish_minor_preview
            narrow = NativeClearance(adapter, scratch, allow_loose=True)
            scope = getattr(h, "original_action_pair_scope", None)
            scope = scope if scope and scope["item"] in held else None
            view = ScratchRecoveryPairView(scope["policy"], scope["pairs"], scope["pairs"]) if scope else None
            candidate_pairs = set(scope["pairs"]) if scope and scope.get("bounded_minor") else set()
            fixture_pass = _fixture_pass_config(adapter) if expectation.get("fixture_pass_enabled") else None
            fixture_pairs = {}
            minor_audit = {}
            obstruction = {}
            def record_obstruction(name, pose, box, obstacle, elapsed, frame_index, native_frame_pose):
                if obstruction:
                    return
                pair = tuple(sorted((box.geom, obstacle.geom)))
                policy = getattr(mujoco.get_mjcb_contactfilter(), "__self__", None)
                def geometry(value):
                    body = int(h.model.geom_bodyid[value.geom])
                    return dict(geom_id=value.geom, geom_name=h.model.geom(value.geom).name,
                        body_id=body, body_name=h.model.body(body).name, owner=value.owner,
                        center=value.center.tolist(), half=value.half.tolist(), rotation=value.rotation.tolist(),
                        geom_type=int(h.model.geom_type[value.geom]))
                row = dict(segment=label, frame_index=frame_index, estimated_elapsed_s=elapsed,
                    sim_time_s=float(rt.data.time), material=name, held_transform=deepcopy(held[name]),
                    sweep_sample_position=pose[0].tolist(), sweep_sample_rotation=pose[1].tolist(),
                    native_joint_frame_endpoint_position=native_frame_pose[0].tolist(),
                    native_joint_frame_endpoint_rotation=native_frame_pose[1].tolist(),
                    payload=geometry(box), obstacle=geometry(obstacle),
                    observed_source_contact=obstacle.geom in source_contacts[name],
                    qualified_declared_source_pair=(box.geom, obstacle.geom) in source_escapes[name].rows,
                    other_material=obstacle.owner in rt.materials,
                    permitted_now=pair in getattr(policy, "_permitted", ()),
                    excluded_now=pair in getattr(policy, "_excluded", ()),
                    scope="first interpolated payload-sweep OBB refusal; native joint-frame endpoint recorded separately; no actual contact/effect inferred")
                hand = held[name][0]
                wrist = h.hand_body[hand]
                row["native_joint_frame_wrist_position"] = scratch.xpos[wrist].tolist()
                row["native_joint_frame_wrist_rotation"] = scratch.xmat[wrist].reshape(3, 3).tolist()
                requested_rotation = getattr(h, "wrist_rotation", {}).get(hand)
                row["requested_wrist_rotation_world"] = (None if requested_rotation is None else
                    h.frame.world_rotation(requested_rotation).tolist())
                try:
                    body = rt.body(name)
                    joint = int(h.model.body_jntadr[body])
                    if (name not in rt.materials or adapter.payload(name) != [name] or joint < 0
                            or h.model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE):
                        raise ValueError("native distance witness supports a single free material only")
                    address = int(h.model.jnt_qposadr[joint])
                    quaternion = np.empty(4)
                    mujoco.mju_mat2Quat(quaternion, np.asarray(pose[1]).reshape(9))
                    scratch.qpos[address:address+3] = pose[0]
                    scratch.qpos[address+3:address+7] = quaternion
                    mujoco.mj_kinematics(h.model, scratch)
                    closest = np.zeros(6)
                    row["native_gap_m"] = float(mujoco.mj_geomDistance(
                        h.model, scratch, box.geom, obstacle.geom, .05, closest))
                    row["native_closest_points"] = closest.tolist()
                    row["native_distance_basis"] = "interpolated payload-sweep freejoint pose in private scratch only"
                except Exception as exc:
                    row["native_distance_error"] = dict(type=type(exc).__name__, message=str(exc))
                obstruction.update(row)
                adapter.binding.setdefault("first_segment_obstruction", row)
            failure, duration, transitions, expected_events = [], [0.], [], []
            started = monotonic()
            def solve(driver):
                for start_joints, frames, events in command_sequence(h, commands):
                    transitions.append(dict(start=start_joints.tolist(), end=np.asarray(frames[-1]).tolist(),
                                            native_events=deepcopy(events or [])))
                    expected_events.extend(deepcopy(events or []))
                    if any(kind == "release" and (not isinstance(frame, (int, np.integer))
                            or not 0 <= frame <= len(frames) or name not in held or hand != held[name][0])
                           for frame, kind, hand, name in (events or [])):
                        raise SkillError("current segment has invalid native release schedule")
                    release_at = {name: int(frame) for frame, kind, hand, name in (events or [])
                                  if kind == "release" and name in held and hand == held[name][0]}
                    pending = h.natural.pending
                    for index, frame in enumerate(frames):
                        scratch.qpos[addresses] = frame
                        if pending is not None:
                            scratch.qpos[h.base_adr] = pending[0][index]
                            if pending[1] is not None:
                                scratch.qpos[h.leg_adr] = pending[1][index]
                        mujoco.mj_kinematics(h.model, scratch)
                        for name, (hand, relative, relative_rotation) in held.items():
                            if name in release_at and index >= release_at[name]:
                                continue
                            wrist = h.hand_body[hand]
                            rotation = scratch.xmat[wrist].reshape(3, 3)
                            pose = scratch.xpos[wrist]+rotation@relative, rotation@relative_rotation
                            radius = max(np.linalg.norm(b.center-last[name][0])+np.linalg.norm(b.half)
                                         for b in adapter.transformed(name, *last[name]))
                            interval = h.frame_interval("moving", events)
                            minor = measure_minor_interval(adapter, narrow, name, last[name], pose, radius,
                                duration[0]+index*interval, interval, minor_audit, pairs=candidate_pairs)
                            previous_sample = last[name]
                            for sample in swept_poses(last[name], pose, radius):
                                for box in adapter.transformed(name, *sample):
                                    for obstacle in obstacles:
                                        geom = obstacle.geom
                                        if (box.geom, geom) in minor:
                                            continue
                                        if recovery_pair_excluded(h, box.geom, geom):
                                            continue
                                        r = scratch.geom_xmat[geom].reshape(3, 3)
                                        native = CollisionBox(scratch.geom_xpos[geom]+r@h.model.geom_aabb[geom, :3],
                                                              obstacle.half, r, geom, obstacle.owner)
                                        elapsed = duration[0]+index*h.frame_interval("moving", events)
                                        if source_escapes[name].check(box, native, sample, elapsed):
                                            continue
                                        if (geom in source_contacts[name]
                                                and native.bounds[1][2] <= source_low[name]+.001
                                                and box.bounds[0][2] >= source_low[name]-.001):
                                            continue
                                        if box.intersects(native, .0002):
                                            if narrow.certify(name, box.geom, geom, previous_sample, sample, radius,
                                                              receiving_phase=label):
                                                continue
                                            if fixture_pass is not None and elapsed <= fixture_pass["max_elapsed_s"]:
                                                depth = _fixture_pass_gap(adapter, h, scratch, name, box, geom, sample)
                                                if (depth is not None and depth >= -fixture_pass["max_depth_m"]
                                                        and _fixture_pass_obstacle(adapter, name, geom)):
                                                    key = tuple(sorted((box.geom, geom)))
                                                    fixture_pairs[key] = min(depth, fixture_pairs.get(key, depth))
                                                    continue
                                            pair = tuple(sorted((box.geom, geom)))
                                            if candidate_pairs and len(candidate_pairs) < scope["max_pairs"]:
                                                from .recovery_geometry import loose_human_material_pair
                                                if loose_human_material_pair(adapter, name, (box.geom, geom)) is not None:
                                                    additional = measure_minor_interval(adapter, narrow, name,
                                                        last[name], pose, radius, duration[0]+index*interval,
                                                        interval, minor_audit, pairs=[pair])
                                                    candidate_pairs.add(pair)
                                                    minor.update(additional)
                                                    continue
                                            record_obstruction(name, sample, box, native, elapsed, index, pose)
                                            raise SkillError("current recovery payload sweep intersects "+native.owner)
                                previous_sample = sample
                            last[name] = pose
                    duration[0] += len(frames)*h.frame_interval("moving", events)
                    if monotonic()-started >= 20.:
                        raise SkillError("current recovery segment preview exceeded20s admission limit")
                for escape in source_escapes.values():
                    escape.finish()
                finish_minor_preview(adapter, minor_audit)
                return {}
            def preview(driver):
                try:
                    return solve(driver)
                except (SkillError, ValueError, RuntimeError) as exc:
                    failure.append(str(exc))
                    raise SkillError(str(exc))
            try:
                h.phase_name = label
                from contextlib import nullcontext
                with scoped_recovery_pairs(h, view) if view is not None else nullcontext():
                    ok = preview_authored_segment(h, preview)
            finally:
                for name in ("last_smores_preview", "placement_tolerance_m", "soft_wrist_turns", "phase_name"):
                    if name in saved:
                        setattr(h, name, saved[name])
                    else:
                        h.__dict__.pop(name, None)
                for name in ("release_deltas", "_skip_step"):
                    if name in saved_natural:
                        setattr(h.natural, name, saved_natural[name])
                    else:
                        h.natural.__dict__.pop(name, None)
                after = dict(qpos=digest(h.data.qpos), qvel=digest(h.data.qvel), eq=digest(h.data.eq_active),
                             grasp=digest(h.attached), claims=digest(rt.claims.history),
                             heat=digest(rt.heat.snapshot()), sessions=digest(rt.sessions.state),
                             masks=digest((h.model.geom_contype, h.model.geom_conaffinity)),
                             callback=id(mujoco.get_mjcb_contactfilter()))
                if before != after:
                    raise RuntimeError("current authored recovery preview changed live world")
            if obstruction and callable(getattr(h, "_emit", None)):
                h._emit("smores_material_segment_refusal", **obstruction)
            adapter.binding.setdefault("segment_previews", []).append(dict(name=label, ok=bool(ok),
                wall_s=monotonic()-started, estimated_s=duration[0], scope="current_segment",
                final_effect_pending=True, future_segments_verified=False, failure=failure,
                command_transitions=transitions,
                observed_source_departures=[row for escape in source_escapes.values() for row in escape.summary()],
                native_clearance_witnesses=narrow.records,
                source_pair_classifications=[row for escape in source_escapes.values() for row in escape.classifications],
                source_sibling_exclusions=[row for escape in source_escapes.values() for row in escape.sibling_exclusions]))
            if minor_audit:
                adapter.binding["segment_previews"][-1].update(minor_audit)
            if guard:
                guard()
            if not ok:
                from .recovery_geometry import fixed_geometry
                gap = obstruction.get("native_gap_m")
                source_name = next(iter(held)) if len(held) == 1 else None
                if (allow_fallback and source_lift and len(held) == 1
                        and source_name in rt.materials and rt.material_in_supply(source_name)
                        and obstruction.get("frame_index") == 0
                        and not obstruction.get("observed_source_contact")
                        and not obstruction.get("qualified_declared_source_pair")
                        and gap is not None and np.isfinite(gap) and -.002 <= gap < 0.
                        and fixed_geometry(adapter, int(obstruction["obstacle"]["geom_id"]))
                        and not expectation.get("strict_source_attempted")):
                    from .material_extraction import SourceLiftReanchor, MaterialExtractionMotion
                    expectation["strict_source_attempted"] = True
                    name = next(iter(held))
                    try:
                        reanchor = SourceLiftReanchor(adapter, name, obstruction, commands)
                    except SkillError as exc:
                        adapter.binding.setdefault("source_reanchor_declined", []).append(str(exc))
                    else:
                        expectation["source_extraction"] = reanchor
                        def regenerated(driver, expectation=expectation):
                            driver.queue[:0] = [skills.call(expectation["readmit"])]
                        def unnormalized(driver, expectation=expectation):
                            expectation.pop("source_extraction", None)
                            driver.queue[:0] = [skills.call(expectation["readmit"])]
                        MaterialExtractionMotion(reanchor, regenerated, blocked=unnormalized).begin(h)
                        return
                from .held_route import HeldSegmentRoute
                def skip(driver):
                    return held_route_continuation(driver, expectation, adapter=adapter, label=label)
                if allow_fallback and len(held) == 1 and not expectation.get("route_attempted"):
                    expectation["route_attempted"] = True
                    try:
                        route = HeldSegmentRoute(adapter, commands, authored_phase, failure, expectation["readmit"],
                                                 expectation["witnessed"], skip, original_task=original_task)
                        if route.begin(h):
                            return
                    except (SkillError, ValueError, RuntimeError, AttributeError, KeyError) as exc:
                        adapter.binding.setdefault("held_route_declined", []).append(str(exc))
                owner = obstruction.get("obstacle", {}).get("owner")
                attempted = expectation.setdefault("direct_pairs_attempted", set())
                if allow_fallback and owner and owner not in attempted:
                    attempted.add(owner)
                    prepare = getattr(adapter, "prepare_original_action_pairs", None)
                    pair = (obstruction["payload"]["geom_id"], obstruction["obstacle"]["geom_id"])
                    if prepare is not None and prepare([owner], exact_pair=pair,
                                                       predicted_gap=obstruction.get("native_gap_m")):
                        route = HeldSegmentRoute(adapter, commands, authored_phase, failure, expectation["readmit"],
                            expectation["witnessed"], skip, original_task=original_task, minor=True)
                        if route.begin(h):
                            return
                        from cooke.human.human_recovery_pair_lease import close_original_action_pairs
                        close_original_action_pairs(h, "minor route has no native endpoint")
                rod_payload = (len(held) == 1 and next(iter(held)) not in rt.materials
                               and len(adapter.payload(next(iter(held)))) > 1)
                if (allow_fallback and (source_lift or current_support or rod_payload) and len(held) == 1
                        and not expectation.get("source_assisted")):
                    from .material_extraction import SourceMaterialExtraction, MaterialExtractionMotion
                    name = next(iter(held))
                    pairs = source_escapes[name].rows
                    try:
                        extraction = SourceMaterialExtraction(adapter, name, pairs, obstruction,
                                                              initial_support=current_support or rod_payload)
                    except SkillError as exc:
                        adapter.binding.setdefault("source_assistance_declined", []).append(str(exc))
                    else:
                        expectation["source_assisted"] = True
                        expectation["source_extraction"] = extraction
                        rt.events.append(dict(kind="human_source_extraction_assistance", item=name,
                            actor=adapter.actor, t=float(rt.data.time), normal_failure=failure,
                            segment=label, exact_pairs=sorted(extraction.pairs), goal_credit=False,
                            maximum_overlap_m=.01, maximum_displacement_m=.03,
                            maximum_rotation_deg=15., lease_seconds=1., original_lift_target_m=.08,
                            predicted_gap_m=obstruction.get("native_gap_m"),
                            blocker_geom=obstruction.get("obstacle", {}).get("geom_id"),
                            supply_container_rim=bool(getattr(extraction, "container_pair", False)),
                            stacked_food_support={":".join(map(str, pair)): owner for pair, owner
                                                  in sorted(getattr(extraction, "stack_pairs", {}).items())},
                            assistance_scope="bounded WORLD-UP attachment correction and regenerated ordinary lift",
                            correction_limit_m=.03, minimum_clear_rise_m=.01,
                            certificate_pending=True, measured_grasp_rejoin_required=True))
                        def separated(driver, expectation=expectation):
                            driver.queue[:0] = [skills.call(expectation["readmit"])]

                        def reassist(driver, expectation=expectation, name=name, pairs=pairs,
                                     obstruction=dict(obstruction), support=current_support or rod_payload):
                            try:
                                again = SourceMaterialExtraction(adapter, name, pairs, obstruction,
                                                                 initial_support=support)
                            except SkillError as exc:
                                adapter.binding.setdefault("source_assistance_declined", []).append(str(exc))
                                raise SkillError("physical obstruction: no certified material separating route")
                            expectation["source_extraction"] = again
                            rt.events.append(dict(kind="human_source_extraction_assistance_after_settle",
                                item=name, actor=adapter.actor, t=float(rt.data.time), segment=label,
                                exact_pairs=sorted(again.pairs), goal_credit=False))
                            MaterialExtractionMotion(again, separated).begin(driver)

                        def settle_retry(driver, expectation=expectation, name=name, label=label):
                            from .material_extraction import settle_disturbed_food_then
                            phases = settle_disturbed_food_then(adapter, name, expectation, reassist,
                                                                segment=label)
                            if phases:
                                expectation.pop("source_extraction", None)
                            return phases
                        motion = MaterialExtractionMotion(extraction, separated)
                        motion.settle_retry = settle_retry
                        motion.begin(h)
                        return
                extraction = expectation.get("source_extraction")
                if (allow_fallback and len(held) == 1 and getattr(extraction, "forced_used", False)
                        and not expectation.get("up_route")):
                    from cooke.human.human_skills import up
                    hand = next(iter(held.values()))[0]
                    expectation["up_route"] = True
                    expectation["phase"]["steps"] = [up(lambda driver, hand=hand: hand, .08)]
                    live = _segment_entry(h.queue, expectation["token"], "_smores_segment_token")
                    if live is not None:
                        h.queue[live]["steps"] = list(expectation["phase"]["steps"])
                    rt.events.append(dict(kind="human_source_forced_up_route", item=next(iter(held)),
                        actor=adapter.actor, t=float(rt.data.time), segment=label, refused=list(failure),
                        lift_m=.08, goal_credit=False))
                    h.queue[:0] = [skills.call(expectation["readmit"])]
                    return
                cfg = _fixture_pass_config(adapter)
                obstacle_geom = (obstruction.get("obstacle") or {}).get("geom_id")
                gap = obstruction.get("native_gap_m")
                if (allow_fallback and cfg["enabled"] and not expectation.get("fixture_pass_enabled")
                        and len(held) == 1 and obstacle_geom is not None
                        and gap is not None and np.isfinite(gap) and gap >= -cfg["max_depth_m"]
                        and obstruction.get("estimated_elapsed_s", 0.) <= cfg["max_elapsed_s"]
                        and _fixture_pass_obstacle(adapter, next(iter(held)), int(obstacle_geom))
                        and getattr(h, "recovery_pair_lease", None) is None
                        and not (getattr(h, "original_action_pair_scope", None) or {}).get("lease")):
                    expectation["fixture_pass_enabled"] = True
                    rt.events.append(dict(kind="human_fixture_pass_considered", t=float(rt.data.time),
                        actor=adapter.actor, item=next(iter(held)), segment=label, refused=list(failure),
                        obstacle_geom=int(obstacle_geom), obstacle_name=h.model.geom(int(obstacle_geom)).name,
                        predicted_gap_m=gap, max_depth_m=cfg["max_depth_m"], goal_credit=False))
                    h.queue[:0] = [skills.call(expectation["readmit"])]
                    return
                if (allow_fallback and authored_phase.get("far_base_pull")
                        and not expectation.get("far_base_pull_attempted")):
                    from .far_base import distance_refusal, far_base_pull_phases
                    if distance_refusal(failure):
                        expectation["far_base_pull_attempted"] = True
                        pull = far_base_pull_phases(adapter, h, authored_phase["far_base_pull"], failure,
                            lambda phases: checked_steps(adapter, phases, original_task=original_task,
                                                         original_item=original_item, allow_fallback=False))
                        if pull:
                            h.queue[:0] = [*pull, skills.call(expectation["readmit"])]
                            return
                _record_segment_blocker(adapter, h, label, obstruction, failure)
                raise SkillError("current recovery segment refused: "+str(failure))
            for escape in source_escapes.values():
                for key, depth in escape.graze_pairs().items():
                    fixture_pairs[key] = min(depth, fixture_pairs.get(key, depth))
            if fixture_pairs:
                _begin_fixture_pass_lease(adapter, h, label, next(iter(held)), fixture_pairs)
            expectation["events"] = expected_events
            expectation["planned_events"] = [row["native_events"] for row in transitions]
            expectation["plan_index"] = 0
        def witnessed(h, label=label, expectation=expectation):
            if guard:
                guard()
            if history is not None and any(rt.sessions.state[key] != value for key, value in history.items()):
                raise SkillError("current recovery segment changed original heat history")
            extraction = expectation.pop("source_extraction", None)
            if extraction is not None and extraction.fallback_used:
                extraction.rejoin(h, expectation["witnessed"])
                return
            actual = []
            for _, kind, hand, name in expectation.get("events", []):
                if kind == "attach":
                    grasp = h.attached.get(name)
                    if grasp is None or grasp[0] != hand:
                        raise SkillError("current recovery segment lacks actual native capture: "+name)
                    position, rotation = h._hand_pose(hand)
                    if (not np.allclose(grasp[1], rotation.T@(rt.pos(name)-position), atol=.002)
                            or not np.allclose(grasp[2], rotation.T@skills.rotation(name), atol=.035)):
                        raise SkillError("current recovery native grasp transform does not track physical object")
                    actual.append(dict(kind=kind, item=name, hand=hand, native_grasp=True))
                elif kind == "release":
                    if name in h.attached or name in h.body.held.values():
                        raise SkillError("current recovery segment lacks actual native release: "+name)
                    actual.append(dict(kind=kind, item=name, hand=hand, released=True))
            rt.events.append(dict(kind="human_recovery_segment_progress", action=label,
                original_task=original_task, item=original_item, t=float(rt.data.time),
                scope="current_segment", final_effect_pending=True, future_segments_verified=False,
                actual_held=sorted(h.attached), native_grasp_events=actual,
                verification=dict(motion_ok=True, task_satisfied=False, support_valid=None), goal_credit=False))
            from cooke.human.human_recovery_pair_lease import close_original_action_pairs
            close_original_action_pairs(h, "original authored segment completed", clear=False)
        expectation["readmit"] = admit
        expectation["witnessed"] = witnessed
        def planned(driver, frames, events, expectation=expectation, previous=phase.get("on_planned_events")):
            if previous is not None:
                previous(driver, frames, events)
            index = expectation["plan_index"]
            plans = expectation["planned_events"]
            expected = [tuple(event) for event in plans[index]] if index < len(plans) else None
            actual = [tuple(event) for event in (events or [])]
            release = any(event[1] == "release" for event in (expected or [])+actual)
            if expected is None or (release and expected != actual):
                raise SkillError("current segment native release schedule changed before playback")
            expectation["plan_index"] += 1
        token = f"smores-segment-{next(_SEGMENT_TOKENS)}:{label}"
        executable = dict(phase, on_planned_events=planned, _smores_checked_segment=True,
                          _smores_segment_token=token)
        witnessed_phase = dict(skills.call(witnessed), _smores_segment_witness=token)
        expectation.update(phase=executable, witnessed_phase=witnessed_phase, token=token)
        out.extend([skills.call(admit), executable, witnessed_phase])
    return out
