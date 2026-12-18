"""One support definition for PnP release and recipe progress.

Geometric support and settled placement are separate facts. Recipe identity,
toast level and the planner's preferred pose are not physical predicates.
"""

from dataclasses import dataclass
import math
from weakref import WeakKeyDictionary
import numpy as np
from .physical_state import body_speed, read_contacts


@dataclass(frozen=True)
class PlacementPolicy:
    stability_measure: str = "translation_plus_rotation_surface_displacement"
    max_penetration_m: float = 0.003
    max_gap_m: float = 0.008
    min_upward_normal: float = 0.5
    min_load_n: float = 1e-6
    min_weight_fraction: float = 0.5
    settle_window_s: float = 0.5
    max_translation_m: float = 0.0025
    max_rotation_rad: float = 0.05


POLICY = PlacementPolicy()
POLICY_VERSION = "placement-v3"

_FIXTURE_GEOMS = WeakKeyDictionary()


def _load_required(model, body):
    weight = float(model.body_subtreemass[body]) * abs(float(model.opt.gravity[2]))
    return max(POLICY.min_load_n, POLICY.min_weight_fraction * weight)


def _support(model, target, contacts, supports, required_geoms=None, *, require_weight=True, details=True):
    load = 0.0
    invalid = []
    evidence = []
    selected = None
    for c in contacts:
        if target not in (c.body_a, c.body_b):
            continue
        first = c.body_a == target
        other = c.body_b if first else c.body_a
        geom = c.geom_b if first else c.geom_a
        if other not in supports or (required_geoms is not None and geom not in required_geoms):
            continue
        up = -c.normal_z if first else c.normal_z
        force = -c.force_z if first else c.force_z
        bad = not math.isfinite(c.gap) or c.gap < -POLICY.max_penetration_m
        if bad:
            invalid.append(dict(geom_pair=[c.geom_a, c.geom_b], native_gap_m=c.gap))
        valid = not bad and c.gap <= POLICY.max_gap_m and up >= POLICY.min_upward_normal and force > POLICY.min_load_n
        if valid:
            load += force
            selected = selected or (other, geom)
        if details:
            evidence.append(
                dict(
                    support_body=model.body(other).name,
                    support_geom=model.geom(geom).name,
                    native_gap_m=c.gap,
                    upward_normal_z=up,
                    vertical_load_n=force,
                    valid_local_support=bool(valid),
                )
            )
    required = _load_required(model, target) if require_weight else POLICY.min_load_n
    ok = not invalid and load >= required
    if not details:
        return dict(supported=bool(ok))
    return dict(
        policy_version=POLICY_VERSION,
        supported=bool(ok),
        reason=(
            "true_native_support_penetration"
            if invalid
            else "contact_local_supported" if ok else "insufficient_upward_load"
        ),
        support_body=model.body(selected[0]).name if selected else None,
        support_geom=model.geom(selected[1]).name if selected else None,
        contact_local_vertical_load_n=load,
        required_vertical_load_n=required,
        contact_local_true_penetrations=invalid,
        contact_local_contacts=evidence,
        contact_local_native_gap_bounds_m=[-POLICY.max_penetration_m, POLICY.max_gap_m],
        upward_contact=selected is not None,
        geometry_basis="actual_contact_pair",
    )


def support_status(model, data, info, *, required_support_geom=None, required_support_geoms=None, contacts=None):
    target = int(model.body_rootid[info.body_id])
    geoms = required_support_geoms
    if geoms is None and required_support_geom is not None:
        geoms = {required_support_geom}
    if geoms is None:
        from cooke.human.gr1_pick_place.base_planner import SUPPORT_FREE_TOKENS, SUPPORT_FIXED_TOKENS

        geoms = set()
        for g in range(model.ngeom):
            b = int(model.geom_bodyid[g])
            root = int(model.body_rootid[b])
            name = (model.body(root if model.body_dofnum[root] else b).name or "").lower()
            tokens = SUPPORT_FREE_TOKENS if model.body_dofnum[root] else SUPPORT_FIXED_TOKENS
            if "floor" not in name and any(t in name for t in tokens):
                geoms.add(g)
    supports = {int(model.body_rootid[model.geom_bodyid[g]]) for g in geoms} - {target}
    contacts = read_contacts(model, data, supports | {target}) if contacts is None else contacts
    return _support(model, target, contacts, supports, set(geoms))


def placement_status(model, data, info, *, released, required_support_geoms=None, history=None, contacts=None):
    support = support_status(model, data, info, required_support_geoms=required_support_geoms, contacts=contacts)
    linear, angular = body_speed(model, data, info.body_id)
    stable = history is not None and history.stable(data, info.body_id)
    ok = bool(released and support["supported"] and stable)
    return dict(
        satisfied=ok,
        status="stable" if ok else "settling" if released and support["supported"] else "not_placed",
        reason=(
            "stable"
            if ok
            else "still_held" if not released else support["reason"] if not support["supported"] else "still_moving"
        ),
        linear_speed_m_s=linear,
        angular_speed_rad_s=angular,
        stability_basis="pose_window",
        support=support,
    )


def support_contact_index(contacts):
    """Index one immutable observation's contacts; never reuse across observations."""
    by_body = {}
    neighbours = {}
    for contact in contacts:
        by_body.setdefault(contact.body_a, []).append(contact)
        neighbours.setdefault(contact.body_a, set()).add(contact.body_b)
        if contact.body_b != contact.body_a:
            by_body.setdefault(contact.body_b, []).append(contact)
            neighbours.setdefault(contact.body_b, set()).add(contact.body_a)
    return by_body, neighbours


class IndexedSupportContacts(tuple):
    """Immutable contact sequence scoped to one State Engine observation."""

    def __new__(cls, contacts):
        instance = super().__new__(cls, contacts)
        instance.support_index = support_contact_index(instance)
        return instance


def supported_bodies(model, data, base, centres, *, held=(), contacts=None, require_settled=True, history=None):
    """Current upward, loaded contact chain, optionally requiring settled support.

    Recipe contents use support alone: a supported layer does not disappear
    when it rocks or the plate moves. Placement and serving still require the
    pose-window stability and static-weight gates. Holding, lost/zero-load contact and
    penetration always reject.
    """
    bodies = set(centres) | {base}
    contacts = read_contacts(model, data, bodies) if contacts is None else contacts
    invalid = set(held)
    if require_settled:
        for body in bodies:
            if history is None or not history.stable(data, body):
                invalid.add(body)
    if base in invalid:
        return set()
    index = contacts.support_index if isinstance(contacts, IndexedSupportContacts) else support_contact_index(contacts)
    by_body, neighbours = index
    found = {base}
    pending = bodies - invalid - found
    while pending:
        additions = {
            body
            for body in pending
            if (POLICY.min_load_n <= 0 or neighbours.get(body, set()) & found)
            if _support(model, body, by_body.get(body, ()), found,
                        require_weight=require_settled, details=False)["supported"]
        }
        if not additions:
            break
        found.update(additions)
        pending -= additions
    return found - {base}


def contacting_food(model, data, plate, food):
    allowed = set(food) | {plate}
    edges = {}
    roots = model.body_rootid[model.geom_bodyid]
    contacts = data.contact[: data.ncon]
    first, second = roots[contacts.geom1], roots[contacts.geom2]
    members = np.zeros(model.nbody, dtype=bool)
    members[list(allowed)] = True
    selected = (contacts.dist <= 0) & (first != second) & members[first] & members[second]
    for a, b in zip(first[selected], second[selected]):
        a, b = int(a), int(b)
        edges.setdefault(a, set()).add(b)
        edges.setdefault(b, set()).add(a)
    found, pending = {plate}, [plate]
    while pending:
        for body in edges.get(pending.pop(), set()) - found:
            found.add(body)
            pending.append(body)
    return found - {plate}


def plate_on_fixture(model, data, plate, *, history=None):
    from types import SimpleNamespace

    if model.body_weldid[plate] == 0:
        return True
    geoms = _FIXTURE_GEOMS.get(model)
    if geoms is None:
        geoms = frozenset(
            g
            for g in range(model.ngeom)
            if model.body_weldid[model.geom_bodyid[g]] == 0
            and "floor" not in (model.body(int(model.geom_bodyid[g])).name or "").lower()
        )
        _FIXTURE_GEOMS[model] = geoms
    return placement_status(
        model, data, SimpleNamespace(body_id=plate), released=True, required_support_geoms=geoms, history=history
    )["satisfied"]
