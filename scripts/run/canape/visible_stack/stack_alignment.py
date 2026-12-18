"""Human release candidate with a common base reference and bounded repair.

Unlike predecessor-centred V54 placement, every layer is checked against the
actual base's collision-footprint centre. Existing layers may be repaired only
when the caller explicitly records that this human controller placed them.
No object name (including _h_/_r_) implies ownership. The planner works on a
copy; a rejected candidate cannot change live food or State Engine facts.
The explicit visible-stack human scope installs this helper; robot paths do not.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from scripts.run.canape.native_initial_stack import native_initial_stack
from scripts.run.canape.collision_geometry import collision_cloud


class AlignmentRejected(ValueError):
    """No safe bounded human correction was found."""


def release_vertical_limit(item):
    """Human near-hand landing bounds, separate from contact/SE tolerances."""
    if item.startswith(('cheese_', 'herb_cheese_', 'feta_', 'salmon_', 'ham_')):
        return .100
    if item.startswith('cherry_tomato_'):
        return .070
    if item.startswith('olive_'):
        return .080
    return .055 if item.startswith('lemon_') else .045


def validate_reference_offsets(offsets):
    """Keep the 12mm recipe bound invariant under floating-point rotations."""
    for value in offsets.values():
        vector = np.asarray(value, dtype=float)
        if vector.shape != (2,) or not np.isfinite(vector).all() or np.linalg.norm(vector) > .012 + 1e-12:
            raise AlignmentRejected('recipe offset must be finite and bounded to 12mm')


@dataclass
class AlignmentPlan:
    before: dict[str, np.ndarray]
    after: dict[str, np.ndarray]
    audit: dict


def _body(model, name):
    return model.body("prop_" + name).id


def _address(model, name):
    body = _body(model, name)
    joint = int(model.body_jntadr[body])
    if joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
        raise AlignmentRejected(f"not a free food body: {name}")
    return int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint])


def centre(model, data, name):
    points = collision_cloud(model, data, _body(model, name))
    return (points.min(0) + points.max(0)) / 2


def support(model, data, upper, lower):
    roots = [int(model.body_rootid[_body(model, name)]) for name in (upper, lower)]
    hits = []
    for contact in data.contact[:data.ncon]:
        a, b = [int(model.body_rootid[model.geom_bodyid[g]])
                for g in (contact.geom1, contact.geom2)]
        if {a, b} == set(roots):
            up = -float(contact.frame[2]) if a == roots[0] else float(contact.frame[2])
            hits.append((float(contact.dist), up))
    return dict(upward_contacts=sum(-.002 <= gap <= .002 and up >= .5 for gap, up in hits),
                min_gap_mm=min((1000 * gap for gap, _ in hits), default=None))


def plan(model, live, *, actor, plate, chain, item, human_placed=(),
         reference_quaternions=None, root_radius_m=.004, avoid_neighbor_contacts=False,
         preserve_supported_foreign=False, reference_offsets=None):
    """Plan a near-hand release; ``chain`` is base through direct predecessor.

    A caller must establish the recipe chain and human provenance independently.
    Corrections are <=15 mm XY / 25 mm Z for previous human layers and <=45 mm
    XY for the released item (ingredient-specific Z via release_vertical_limit). Unowned layers and the base
    are immutable. Root-centre error is bounded to 4 mm, rather than allowing
    a fresh 4 mm relative error to accumulate at each successive layer.
    """
    if not actor.startswith("person"):
        raise AlignmentRejected("only a human actor may request alignment")
    if not np.isfinite(root_radius_m) or not .003 <= root_radius_m <= .007:
        raise AlignmentRejected("root radius must be within the tested 3–7 mm range")
    if not chain or len(set([*chain, item])) != len(chain) + 1:
        raise AlignmentRejected("a unique ordered base/predecessor chain is required")
    human_placed = set(human_placed)
    chain_roots = {int(model.body_rootid[_body(model, name)]) for name in [*chain, item]}
    reference_quaternions = reference_quaternions or {}
    data = mujoco.MjData(model)
    mujoco.mj_copyData(data, model, live)
    mujoco.mj_forward(model, data)
    target_xy = centre(model, data, chain[0])[:2].copy()
    base_xy = target_xy.copy()
    reference_offsets = reference_offsets or {}
    validate_reference_offsets(reference_offsets)
    if not support(model, data, chain[0], plate)["upward_contacts"]:
        raise AlignmentRejected("base has no native upward plate support")
    originals = {name: data.qpos[_address(model, name)[0]:_address(model, name)[0] + 7].copy()
                 for name in [*chain, item]}
    before_centres = {name: centre(model, data, name) for name in [*chain, item]}
    if np.linalg.norm(before_centres[item][:2] - target_xy) > .045:
        raise AlignmentRejected("released item is outside the 45 mm root-centred hand window")
    moved, traces = [], []
    rejected_neighbors = []
    immutable_foreign = set()
    lower = chain[0]
    for name in [*chain[1:], item]:
        target_xy = base_xy + np.asarray(reference_offsets.get(name,(0.,0.)))
        offset = float(np.linalg.norm(centre(model, data, name)[:2] - target_xy))
        contact = support(model, data, name, lower)
        pose_mismatch = False
        if name in reference_quaternions:
            qa, _ = _address(model, name)
            requested = np.asarray(reference_quaternions[name], float)
            current = data.qpos[qa + 3:qa + 7]
            pose_mismatch = bool(abs(float(np.dot(requested, current))) < np.cos(np.deg2rad(3.) / 2))
        needs_repair = name == item or pose_mismatch or offset > root_radius_m or not contact["upward_contacts"]
        if needs_repair and name != item and name not in human_placed:
            if preserve_supported_foreign and contact["upward_contacts"]:
                needs_repair = False
                immutable_foreign.add(name)
            else:
                raise AlignmentRejected(
                    f"predecessor needs repair but was not placed by this human: {name}; "
                    f"root_offset={1000 * offset:.3f}mm, upward_contacts={contact['upward_contacts']}")
        if needs_repair:
            adr, dof = _address(model, name)
            if name in reference_quaternions:
                quat = np.asarray(reference_quaternions[name], float)
                if quat.shape != (4,) or not np.isfinite(quat).all() or abs(np.linalg.norm(quat) - 1) > 1e-5:
                    raise AlignmentRejected("reference quaternion must be finite and normalized")
                data.qpos[adr + 3:adr + 7] = quat
                mujoco.mj_forward(model, data)
            start = data.qpos[adr:adr + 7].copy()
            accepted = False
            failures = []
            offsets = [(0., 0.)]
            for radius in (.003, .006):
                if radius <= root_radius_m:
                    offsets.extend(((radius, 0.), (-radius, 0.), (0., radius), (0., -radius)))
            if avoid_neighbor_contacts:
                for radius in (.003, .0045):
                    if np.sqrt(2) * radius <= root_radius_m:
                        offsets.extend((x, y) for x in (-radius, radius) for y in (-radius, radius))
                offsets.sort(key=lambda xy: float(np.hypot(*xy)))
            if name.startswith(('shrimp_','lemon_')):
                offsets=[(0.,0.)]
            for dx, dy in offsets:
                data.qpos[adr:adr + 7] = start
                data.qvel[dof:dof + 6] = 0
                mujoco.mj_forward(model, data)
                try:
                    native_initial_stack(model, data, "prop_" + lower,
                                         ["prop_" + name], target_xy + (dx, dy))
                except ValueError as exc:
                    failures.append(f"native query: {exc}")
                    continue
                for _ in range(25):
                    mujoco.mj_forward(model,data)
                    hit=support(model,data,name,lower)
                    if hit['min_gap_mm'] is None:
                        data.qpos[adr+2]-=.00005
                        continue
                    data.qpos[adr+2]-=hit['min_gap_mm']/1000+.00002
                    mujoco.mj_forward(model,data)
                    if support(model,data,name,lower)['upward_contacts']:break
                contact = support(model, data, name, lower)
                delta = centre(model, data, name) - before_centres[name]
                xy_limit, z_limit = (.045, release_vertical_limit(item)) if name == item else (.015, .025)
                if (contact["upward_contacts"] and contact["min_gap_mm"] >= -2
                        and np.linalg.norm(delta[:2]) <= xy_limit and abs(delta[2]) <= z_limit):
                    if avoid_neighbor_contacts:
                        root = int(model.body_rootid[_body(model, name)])
                        blocked = []
                        for hit in data.contact[:data.ncon]:
                            a, b = [int(model.body_rootid[model.geom_bodyid[g]])
                                    for g in (hit.geom1, hit.geom2)]
                            if root not in (a, b):
                                continue
                            other = b if a == root else a
                            if other not in chain_roots and float(hit.dist) < -.0002:
                                blocked.append(dict(other=model.body(other).name,
                                                    gap_mm=1000 * float(hit.dist)))
                        if blocked:
                            rejected_neighbors.append(dict(item=name, offset_mm=[dx * 1000, dy * 1000],
                                                           contacts=blocked))
                            failures.append("neighbor contacts: " + ", ".join(
                                f"{row['other']} ({row['gap_mm']:.3f}mm)" for row in blocked[:3]))
                            continue
                    accepted = True
                    break
                failures.append(
                    f"contacts={contact['upward_contacts']}, gap_mm={contact['min_gap_mm']}, "
                    f"xy_move_mm={1000*np.linalg.norm(delta[:2]):.3f}, "
                    f"z_move_mm={1000*delta[2]:.3f}")
            if not accepted:
                details = "; ".join(dict.fromkeys(failures))
                raise AlignmentRejected(f"no bounded root-centred native support for {name}: {details}")
            moved.append(name)
        traces.append(dict(item=name, lower=lower, repaired=needs_repair,
                           recipe_offset_mm=(1000*np.asarray(reference_offsets.get(name,(0.,0.)))).tolist(),
                           immutable_supported_foreign=name in immutable_foreign,
                           root_offset_mm=1000 * float(np.linalg.norm(centre(model, data, name)[:2] - target_xy)),
                           correction_mm=(1000 * (centre(model, data, name) - before_centres[name])).tolist(),
                           support=contact))
        lower = name

    all_names = [plate, *chain, item]
    permitted_pairs = {frozenset((int(model.body_rootid[_body(model, a)]),
                                 int(model.body_rootid[_body(model, b)])))
                       for a, b in zip(all_names, all_names[1:])}
    moved_roots = {int(model.body_rootid[_body(model, n)]) for n in moved}
    for contact in data.contact[:data.ncon]:
        a, b = [int(model.body_rootid[model.geom_bodyid[g]])
                for g in (contact.geom1, contact.geom2)]
        if a not in moved_roots and b not in moved_roots:
            continue
        allowed = frozenset((a, b)) in permitted_pairs
        if float(contact.dist) < (-.002 if allowed else -.0002):
            raise AlignmentRejected(
                "candidate penetrates another body or a nonadjacent layer: "
                f"{model.body(a).name} / {model.body(b).name}, "
                f"gap={1000 * float(contact.dist):.3f}mm, adjacent={allowed}")
    for lower, upper in zip(all_names, all_names[1:]):
        if not support(model, data, upper, lower)["upward_contacts"]:
            raise AlignmentRejected(f"final chain lost support: {upper} on {lower}")
    from .flat_interface import check_interface
    interface_checks=[check_interface(model,data,lower,upper) for lower,upper in zip(chain,[*chain[1:],item])]
    if any(row["root_offset_mm"] > root_radius_m * 1000 and not row["immutable_supported_foreign"]
           for row in traces):
        raise AlignmentRejected("root alignment bound exceeded")
    return AlignmentPlan(
        before=originals,
        after={name: data.qpos[_address(model, name)[0]:_address(model, name)[0] + 7].copy() for name in moved},
        audit=dict(actor=actor, base=chain[0], plate=plate, root_xy_m=base_xy.tolist(),interface_checks=interface_checks,
                   layers=traces, moved=moved, physics_steps=0, root_radius_mm=root_radius_m * 1000,
                   neighbor_aware_search=avoid_neighbor_contacts, rejected_neighbor_candidates=rejected_neighbors,
                   immutable_supported_foreign=sorted(immutable_foreign),
                   evidence_scope="geometric candidate, not a dynamic success result"))


def apply(model, data, candidate, *, actor):
    """Commit only a still-current candidate from an explicitly human caller."""
    if not actor.startswith("person") or actor != candidate.audit["actor"]:
        raise AlignmentRejected("candidate actor mismatch")
    for name, before in candidate.before.items():
        adr, _ = _address(model, name)
        if not np.array_equal(data.qpos[adr:adr + 7], before):
            raise AlignmentRejected("candidate became stale before release")
    for name, after in candidate.after.items():
        adr, dof = _address(model, name)
        data.qpos[adr:adr + 7] = after
        data.qvel[dof:dof + 6] = 0
    mujoco.mj_forward(model, data)
