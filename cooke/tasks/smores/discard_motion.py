"""Procedural Human-only putdown motion; metres, world XYZ, matrix rotations.

The native task predicates are deliberately not defined here. Geometry is
conservative: a rejected procedure means it was not certified in this scene.
"""

from copy import deepcopy
from contextlib import nullcontext
from dataclasses import dataclass, field
import itertools
import json

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


SIGNS = np.array(list(itertools.product((-1., 1.), repeat=3)))
MAX_CANDIDATES = 108
MAX_PREVIEWS = 12
SWEEP_M = .01
CONTACT_M = .001
DEFAULT_WRIST_ERROR_DEG = 8.
RETRACT_CARRY_M = .40
RETRACT_MAX_M = .30
CANDIDATE_GENERATION = 3


class MotionRejection(str):
    """Keep readable failure text and machine-readable observed evidence."""

    def __new__(cls, reason, **evidence):
        result = super().__new__(cls, reason)
        result.evidence = evidence
        return result


def route_priority(orientation, destination, path, destination_count):
    """Cover headings/routes early, retaining authored direct lanes in budget.

    Only order changes: no new route, pose, tolerance or preview allowance.
    The first round samples every orientation with a varying lane and path;
    the second includes every original-heading direct destination.
    """
    if orientation == 0 and path == 2 and destination == min(2, destination_count-1):
        return (0, 1, 0, 0)
    if destination == orientation % destination_count and path == orientation % 3:
        return (0, 0 if orientation == 0 else orientation+1, 0, 0)
    if orientation == 0 and path == 0:
        return (1, destination, 0, 0)
    return (2, orientation + destination + path, orientation, path, destination)


@dataclass
class Box:
    name: str
    center: np.ndarray
    rotation: np.ndarray
    half: np.ndarray
    role: str = "obstacle"
    geom: object = None

    def points(self):
        return self.center + (SIGNS * self.half) @ self.rotation.T

    def at(self, center, rotation):
        return Box(self.name, center + rotation @ self.center, rotation @ self.rotation, self.half, self.role, self.geom)


def signed_separation(a, b):
    """Conservative SAT gap of occupied OBBs; positive is separated."""
    delta = b.center-a.center
    axes = [*a.rotation.T, *b.rotation.T]
    axes += [np.cross(x, y) for x in a.rotation.T for y in b.rotation.T]
    return max(abs(float((axis/np.linalg.norm(axis))@delta))
               -float(np.abs((axis/np.linalg.norm(axis))@a.rotation)@a.half
                      +np.abs((axis/np.linalg.norm(axis))@b.rotation)@b.half)
               for axis in axes if np.linalg.norm(axis) > 1e-9)


def overlaps(a, b, tolerance=CONTACT_M):
    """OBB separating-axis test; touching support is not penetration."""
    delta = b.center - a.center
    if np.any(np.abs(delta) >= np.abs(a.rotation) @ a.half + np.abs(b.rotation) @ b.half - tolerance):
        return False
    axes = [*a.rotation.T, *b.rotation.T]
    axes += [np.cross(x, y) for x in a.rotation.T for y in b.rotation.T]
    for axis in axes:
        norm = np.linalg.norm(axis)
        if norm < 1e-9:
            continue
        axis = axis / norm
        extent = np.abs(axis @ a.rotation) @ a.half + np.abs(axis @ b.rotation) @ b.half
        if abs(axis @ delta) >= extent - tolerance:
            return False
    return True


def swept_poses(start, end, radius, spacing=SWEEP_M):
    """Bound translational plus rotational travel of every payload point."""
    p0, r0 = start
    p1, r1 = end
    angle = (Rotation.from_matrix(r1) * Rotation.from_matrix(r0).inv()).magnitude()
    count = max(1, int(np.ceil((np.linalg.norm(p1-p0) + radius * angle) / spacing)))
    rotations = Slerp([0., 1.], Rotation.from_matrix([r0, r1]))
    for u in np.linspace(0., 1., count+1):
        yield p0 + (p1-p0)*u, rotations(u).as_matrix()


def box_samples(box, spacing=.01):
    """Grid of points through an occupied box (corners included), at most ``spacing`` apart per axis."""
    axes = [np.linspace(-h, h, max(2, int(np.ceil(2*h/spacing))+1)) for h in np.asarray(box.half, float)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return box.center + grid @ np.asarray(box.rotation, float).T


def destinations(zone):
    """Authored lanes first; a finite set inside the unchanged center region."""
    center = np.asarray(zone["center_xy_m"], float)
    half = np.asarray(zone["size_xyz_m"][:2], float)/2
    points = list(zone.get("lanes_xy_m", ()))
    if not points:
        if zone.get("lanes_x_m"):
            points = [[x, zone["lay_y_m"]] for x in zone.get("lane_order_x_m", zone["lanes_x_m"])]
        elif zone.get("lanes_y_m"):
            points = [[zone["lay_x_m"], y] for y in zone.get("lane_order_y_m", zone["lanes_y_m"])]
    points += [center+[0., .02], *[np.asarray(p, float)+[0., .02] for p in points],
               center, center+[.02, 0.], center+[-.02, 0.]]
    result = []
    for point in points:
        point = np.clip(np.asarray(point, float), center-half+.003, center+half-.003)
        if not any(np.linalg.norm(point-old) < .002 for old in result):
            result.append(point)
    return result[:6]


def orientations(current, authored):
    axis = current[:, 0].copy()
    axis[2] = 0.
    if np.linalg.norm(axis) < 1e-6:
        axis = current[:, 1].copy()
    yaw = np.arctan2(axis[1], axis[0])
    level = Rotation.from_euler("z", yaw).as_matrix()
    reverse = authored @ np.diag([-1., -1., 1.])
    choices = [reverse,
               Rotation.from_euler("z", np.deg2rad(-30.0)).as_matrix() @ reverse,
               Rotation.from_euler("z", np.deg2rad(30.0)).as_matrix() @ reverse, authored, current, level]
    result = []
    for rotation in choices:
        if not any(np.allclose(rotation, old, atol=1e-6) for old in result):
            result.append(np.asarray(rotation, float).copy())
    return result


def supported(payload, pose, worktops, overhang, max_tilt_deg=20.):
    """Mounted food stays on the worktop; only the authored -Y shaft overhang."""
    center, rotation = pose
    if abs(rotation[2, 0]) > np.sin(np.deg2rad(max_tilt_deg)):
        return False, "actual rod is too steep for a low supported putdown"
    rectangles = [(box.points()[:, :2].min(0), box.points()[:, :2].max(0)) for box in worktops]
    if not rectangles:
        return False, "no measured worktop support"

    def inside(point):
        return any(np.all(point >= lo+1e-4) and np.all(point <= hi-1e-4) for lo, hi in rectangles)

    if not inside(center[:2]):
        return False, "rod center of mass outside support"
    for local in payload:
        for point in local.at(center, rotation).points()[:, :2]:
            if inside(point):
                continue
            if local.role == "rod" and any(lo[0] <= point[0] <= hi[0]
                    and lo[1]-overhang-1e-6 <= point[1] < lo[1] for lo, hi in rectangles):
                continue
            return False, "unsupported " + local.role + " footprint at " + str(point.round(5).tolist())
    return True, None


def supported_center(payload, rotation, worktops, zone, preferred, margin):
    """Fit the achieved payload frame inside one measured support rectangle.

    This constructs a target, not a support certificate. The unchanged union
    footprint check, actual native sweep, release and settling still decide.
    Insetting the feasible interval absorbs ordinary positional IK residuals;
    a narrow interval uses its midpoint rather than expanding any predicate.
    """
    center = np.asarray(zone["center_xy_m"], float)
    half = np.asarray(zone["size_xyz_m"][:2], float)/2
    preferred = np.asarray(preferred, float)
    overhang = float(zone.get("rod_end_past_table_y_m", 0.))
    candidates = []
    for top in worktops:
        points = top.points()[:, :2]
        low, high = points.min(0)+1e-4, points.max(0)-1e-4
        lower, upper = np.maximum(center-half+1e-4, low), np.minimum(center+half-1e-4, high)
        for local in payload:
            offsets = local.at(np.zeros(3), rotation).points()[:, :2]
            allowance = np.array([0., overhang if local.role == "rod" else 0.])
            lower = np.maximum(lower, low-allowance-offsets.min(0))
            upper = np.minimum(upper, high-offsets.max(0))
        if np.any(lower > upper):
            continue
        inset = np.minimum(float(margin), (upper-lower)/2)
        target = np.clip(preferred, lower+inset, upper-inset)
        candidates.append(target)
    return min(candidates, key=lambda p: float(np.linalg.norm(p-preferred))) if candidates else None


@dataclass
class Budget:
    candidates: int = 0
    previews: int = 0
    replans: int = 0
    rejected: list = field(default_factory=list)

    def reject(self, candidate, reason, **detail):
        evidence = getattr(reason, "evidence", {})
        self.rejected.append(dict(candidate=candidate, reason=str(reason), **evidence, **detail))


def select_route(candidates, geometry, preview, budget):
    """Production finite search. Rejection never selects an occupied fallback."""
    for identifier, route in candidates:
        if budget.candidates >= MAX_CANDIDATES or budget.previews >= MAX_PREVIEWS:
            break
        budget.candidates += 1
        reason = geometry(route)
        if reason:
            budget.reject(identifier, reason, stage="geometry")
            continue
        budget.previews += 1
        ok, reason = preview(route)
        if not ok:
            budget.reject(identifier, reason, stage="native_preview")
            continue
        return identifier, route
    return None, None


class Scene:
    """Measured collision bounds. No writes to the live model or data."""

    def __init__(self, skills, item, hand, support_geoms=()):
        self.skills, self.rt, self.hand = skills, skills.runtime, hand
        self.model, self.data = skills.model, skills.data
        self.last_blocker = None
        self.ignored_pairs = frozenset()
        self.support_geoms = set(support_geoms)
        self.rod = self.rt.items[item]["skewer"]
        self.food = self.rt.items[item]["marshmallow"]
        rod_body, food_body = self.rt.body(self.rod), self.rt.body(self.food)
        active = any(self.data.eq_active[e] and int(self.model.eq_type[e]) == 1
                     and {int(self.model.eq_obj1id[e]), int(self.model.eq_obj2id[e])} == {rod_body, food_body}
                     for e in range(self.model.neq))
        self.carried = {self.rod} | ({self.food} if active else set())
        self.payload_ids = {int(g) for name in self.carried for g in skills.human.item_geoms[name]}
        self.allowed_hand = set(map(int, skills.human.hand_geoms[hand]))
        self.own_bodies = set()
        root = self.model.body("base").id
        for body in range(self.model.nbody):
            parent = body
            while parent and parent != root:
                parent = int(self.model.body_parentid[parent])
            if parent == root:
                self.own_bodies.add(body)
        self.ids = [g for g in range(self.model.ngeom)
                    if (self.model.geom_contype[g] or self.model.geom_conaffinity[g])
                    and g not in self.payload_ids and g not in self.allowed_hand]
        self.external = [g for g in self.ids if int(self.model.geom_bodyid[g]) not in self.own_bodies]
        self.worktops = [self.box(g, self.data) for g in self.ids
                         if "preparation_counter" in (self.model.geom(g).name or "")
                         and "_top_" in (self.model.geom(g).name or "")]
        self.worktops += [self.box(g, self.data) for g in sorted(self.support_geoms)]
        origin, rotation = skills.position(self.rod), skills.rotation(self.rod)
        self.payload = []
        for g in sorted(self.payload_ids):
            world = self.box(g, self.data)
            role = "rod" if int(self.model.geom_bodyid[g]) == rod_body else "food"
            self.payload.append(Box(world.name, rotation.T @ (world.center-origin),
                                    rotation.T @ world.rotation, world.half, role, int(g)))
        self.radius = max(np.linalg.norm(box.points(), axis=1).max() for box in self.payload)

    def box(self, g, data):
        rotation = data.geom_xmat[g].reshape(3, 3)
        return Box(self.model.geom(g).name or str(g),
                   data.geom_xpos[g] + rotation @ self.model.geom_aabb[g, :3],
                   rotation.copy(), self.model.geom_aabb[g, 3:].copy())

    def blocker(self, geom, payload_role):
        """Identify the actual geom, its scene item and observed owners.

        A movable identity is not permission/capability to clear it. The
        ordinary recovery adapter must still check heat, support and claims.
        """
        model, rt = self.model, self.rt
        body = int(model.geom_bodyid[geom])
        ancestors = []
        parent = body
        while parent:
            ancestors.append(parent)
            parent = int(model.body_parentid[parent])
        item = None
        kind = "fixed"
        for key, entry in rt.items.items():
            for role in ("skewer", "marshmallow"):
                if rt.body(entry[role]) in ancestors:
                    item = entry[role]
                    kind = "skewer" if role == "skewer" else "food"
        for name in getattr(rt, "materials", {}):
            if rt.body(name) in ancestors:
                item, kind = name, "material"
                break
        name = model.geom(geom).name or ""
        actor_names = [model.body(b).name or "" for b in ancestors]
        if body in self.own_bodies or any(n.startswith("yam_") or n == "base" or n.endswith("_base") for n in actor_names):
            kind = "actor"
        elif any(box.name == name for box in self.worktops):
            kind = "support"
        elif item is None and any(int(model.body_jntnum[b]) for b in ancestors):
            kind = "unregistered_movable"
        owners = set()
        if item:
            for actor in getattr(rt, "actors", ()):
                if item in actor["human"].attached:
                    owners.add("actor:" + str(actor["id"]))
            if item in getattr(rt, "external_held", ()):
                owners.add("robot")
            claims = getattr(rt, "claims", None)
            if claims is not None:
                owners.update(claims.owners(item))
                owners.update(claims.owners("material/" + item))
        self.last_blocker = dict(geom_id=int(geom), geom_name=name or None,
            body_id=body, body_name=model.body(body).name or None, item=item,
            type=kind, owners=sorted(owners), payload_role=payload_role,
            clearance_requires_capability=True)
        return self.last_blocker

    def obstacle(self, pose, data=None, include_self=False, allow_support_contact=False):
        from cooke.human.human_recovery_pair_lease import recovery_pair_excluded
        data = self.data if data is None else data
        ids = np.asarray(self.ids if include_self else self.external, dtype=int)
        if not len(ids):
            return None
        rotations = data.geom_xmat[ids].reshape(-1, 3, 3)
        bounds = self.model.geom_aabb[ids]
        centers = data.geom_xpos[ids] + np.einsum("nij,nj->ni", rotations, bounds[:, :3])
        extents = np.einsum("nij,nj->ni", np.abs(rotations), bounds[:, 3:])
        scale = np.abs(data.geom_xpos[ids]) + np.einsum("nij,nj->ni", np.abs(rotations), np.abs(bounds[:, :3]))
        for local in self.payload:
            payload = local.at(*pose)
            half = np.abs(payload.rotation) @ payload.half
            epsilon = 32*np.finfo(float).eps*(1+scale+np.abs(payload.center)+extents+half)
            possible = np.all(np.abs(centers-payload.center) <= extents+half+epsilon, axis=1)
            possible |= ~np.all(np.isfinite(centers) & np.isfinite(extents), axis=1)
            if not np.all(np.isfinite(payload.center)) or not np.all(np.isfinite(half)):
                possible[:] = True
            nearby = np.flatnonzero(possible)
            for index in nearby:
                g = int(ids[index])
                if local.geom is not None and tuple(sorted((local.geom, g))) in self.ignored_pairs:
                    continue
                if local.geom is not None and recovery_pair_excluded(self.skills.human, local.geom, g):
                    continue
                obstacle = self.box(g, data)
                if allow_support_contact and g in self.support_geoms and (
                        payload.points()[:, 2].min() >= obstacle.points()[:, 2].max()-.003):
                    continue
                if overlaps(payload, obstacle):
                    blocker = self.blocker(g, local.role)
                    blocker["payload_geom_id"] = local.geom
                    return MotionRejection(f"{local.role} intersects {obstacle.name}",
                        failure_type="collision", blocker=blocker)
        return None

    def sweep(self, start, end):
        for pose in swept_poses(start, end, self.radius):
            reason = self.obstacle(pose)
            if reason:
                return reason
        return None

    def landing(self, pose):
        """Food needs a clear landing footprint; worktop contact is intended.

        A shaft may settle normally onto another thin shaft after release.
        Carried rod/world penetration is still checked along the actual FK
        trajectory; no physical contact is disabled here.
        """
        support_names = {box.name for box in self.worktops}
        for local in self.payload:
            if local.role != "food":
                continue
            points = local.at(*pose).points()
            low, high = points.min(0), points.max(0)
            for g in self.external:
                obstacle = self.box(g, self.data)
                if obstacle.name in support_names:
                    continue
                other = obstacle.points()
                lo, hi = other.min(0), other.max(0)
                if hi[2] <= self.skills.surface+.002 or lo[2] > high[2]+.001:
                    continue
                if np.all(low[:2] < hi[:2]-.001) and np.all(high[:2] > lo[:2]+.001):
                    return MotionRejection("food landing footprint occupied by " + obstacle.name,
                        failure_type="landing_obstruction", blocker=self.blocker(g, local.role))
        return None

    def release_support_height(self, pose):
        """Current support beneath the rod COM and mounted food centers.

        A distant worktop or a top under only the allowed shaft overhang
        cannot stand in for support beneath the actual released payload.
        The footprint, collision and native support checks remain separate.
        """
        probes = [np.asarray(pose[0])[:2]]
        probes += [local.at(*pose).center[:2] for local in self.payload if local.role != "rod"]
        heights = []
        for xy in probes:
            if not np.all(np.isfinite(xy)):
                return None
            below = []
            for top in self.worktops:
                points = top.points()
                if not np.all(np.isfinite(points)):
                    continue
                if np.all(xy >= points[:, :2].min(0)+1e-4) and np.all(xy <= points[:, :2].max(0)-1e-4):
                    below.append(float(points[:, 2].max()))
            if not below:
                return None
            heights.append(max(below))
        return min(heights)


class DiscardMotion:
    """Finite route admission and live segment guards for one putdown atomic."""

    def __init__(self, skills, item, binding, *, temporary=None):
        self.s, self.item, self.binding = skills, item, binding
        self.rod = skills.runtime.items[item]["skewer"]
        self.budget = Budget()
        self.used = set()
        self.route, self.index = [], 0
        self.hand = None
        self.grasp = None
        self.task = "ParkHeldSkewer" if binding.get("task") == "ParkHeldSkewer" else "DiscardSkewer"
        self.temporary = temporary
        if temporary is not None:
            self.task = "TemporaryParkSkewer"
        self.recovery = None
        cfg = skills.runtime.package["runtime"].get("skills") or {}
        self.wrist_error_deg = float(binding.get("human_recovery_wrist_error_deg",
            cfg.get("human_recovery_wrist_error_deg", DEFAULT_WRIST_ERROR_DEG)))
        if not 0 < self.wrist_error_deg <= 8.:
            raise ValueError("Human recovery wrist residual cap must be in (0, 8] degrees")
        self.lower_tolerance_m = float(cfg.get("human_recovery_lower_tolerance_m", .035))
        self.drop_clearance_m = float(cfg.get("human_recovery_drop_clearance_m", .012))
        if not 0 < self.lower_tolerance_m <= .035 or not 0 < self.drop_clearance_m <= .015:
            raise ValueError("Human recovery lowering must stay within 35mm position and 15mm drop bounds")
        self.soft_wrist_goal = bool(cfg.get("human_recovery_soft_wrist", True))
        self.preview_residuals, self.executed_residuals = [], []

    def phases(self):
        return [self.s.call(self.begin)]

    def zone(self):
        return self.temporary["zone"] if self.temporary else self.s.resolved["putdown_zones"][self.s.band.side]

    def measured_scene(self):
        return Scene(self.s, self.item, self.hand,
                     self.temporary.get("support_geoms", ()) if self.temporary else ())

    def snapshot(self):
        return (self.s.position(self.rod).copy(), self.s.rotation(self.rod).copy())

    def begin(self, h):
        from cooke.human.human_skills import SkillError
        prepared = getattr(h, "prepared_recovery_motion", None)
        if prepared is not None and prepared is not self and prepared.task == self.task and prepared.item == self.item:
            controller = prepared.service.controller
            if controller.state == "ready":
                prepared.binding = self.binding
                from dataclasses import replace
                controller.handle.intent = replace(controller.handle.intent,
                    attempt_id=self.binding.get("attempt_id", self.binding.get("decision_id")))
                h.prepared_recovery_motion = None
                h.putdown_motion_context = prepared
                if controller.start(controller.handle.certificate):
                    h.queue[:0] = [prepared.s.call(prepared.advance)]
                    return
                prepared.blocked(h, "prepared recovery certificate invalidated before actual task start")
        self.hand = h.holding(self.rod)
        if self.hand is None:
            raise SkillError("Human discard blocked: requested rod is not actually held")
        self.grasp = deepcopy(h.attached[self.rod])
        self.saved_tol = getattr(h, "placement_tolerance_m", None)
        self.saved_retract = h.retract
        self.saved_hold_stance = h.hold_stance
        self.saved_soft_wrist = getattr(h, "soft_wrist_turns", None)
        h.putdown_motion_context = self
        self.scene = self.measured_scene()
        previous = getattr(h, "human_putdown_blockages", {}).get((self.task, self.rod))
        if previous and previous[0] == self.signature():
            self.budget = deepcopy(previous[1])
            self.blocked(h, "unchanged measured scene/grasp already exhausted its bounded search")
        from .recovery_motion import SmoresRecoveryMotion
        self.service = SmoresRecoveryMotion(self, h)
        self.service.begin()
        h.queue[:0] = [self.s.call(self.poll_plan)]

    def poll_plan(self, h):
        """Yield between native candidates so C owns world-clock progression."""
        handle = self.service.controller.advance(self.service.controller.handle)
        if handle.status == "pending":
            h.queue[:0] = [self.s.call(self.poll_plan)]
            return
        if handle.certificate is None:
            from .rod_obstruction import posture_regrasp_candidate
            if (not getattr(self, "compliance_attempted", False)
                    and posture_regrasp_candidate(self.budget.rejected, self.scene.own_bodies)):
                from .grasp_compliance import HumanGraspCompliance
                self.compliance_attempted = True
                self.service.controller.defer_continuation("body_then_flexible_human_grasp")
                h.recovery_motion_service = None
                h.queue[:0] = HumanGraspCompliance(self).phases()
                return
            if not getattr(self, "direct_pairs_attempted", False):
                from .rod_obstruction import RodPutdownAdapter
                from .recovery_motion import SmoresRecoveryMotion
                self.direct_pairs_attempted = True
                config = self.s.runtime.package["runtime"].get("human_obstruction_recovery", {})
                adapter = RodPutdownAdapter(self, config)
                if adapter.prepare_original_action_pairs(list(adapter.observed)):
                    self.service.controller.defer_continuation("same_original_action_selected_minor_pairs")
                    self.service = SmoresRecoveryMotion(self, h)
                    self.service.begin()
                    h.queue[:0] = [self.s.call(self.poll_plan)]
                    return
            cache = getattr(h, "human_putdown_blockages", {})
            cache[(self.task, self.rod)] = (self.signature(), deepcopy(self.budget))
            h.human_putdown_blockages = cache
            self.blocked(h, handle.retry_after_change or "no certified route")
        if not self.service.controller.start(handle.certificate):
            self.blocked(h, "stale route certificate")
        h.queue[:0] = [self.s.call(self.advance)]

    def grasp_unchanged(self, h):
        live = h.attached.get(self.rod)
        return live is not None and live[0] == self.grasp[0] and all(
            np.array_equal(a, b) for a, b in zip(live[1:], self.grasp[1:]))

    def signature(self):
        position, rotation = self.snapshot()
        values = [self.task, self.hand, self.soft_wrist_goal, ("candidates", CANDIDATE_GENERATION),
                  tuple(np.round(position/.005).astype(int)),
                  tuple(np.round(rotation.ravel()/.03).astype(int)),
                  tuple(np.round(self.grasp[1]/.002).astype(int)),
                  tuple(np.round(self.grasp[2].ravel()/.02).astype(int))]
        values += [(g, *np.round(self.s.data.geom_xpos[g]/.005).astype(int),
                    *np.round(self.s.data.geom_xmat[g]/.03).astype(int)) for g in self.scene.external]
        values += [("own_qpos", *np.round(self.s.data.qpos/.002).astype(int))]
        claims = getattr(self.s.runtime, "claims", None)
        if claims is not None:
            values += [("claims", repr(sorted((str(k), tuple(v.keys), str(v.owner))
                        for k, v in claims.leases.items()
                        if v.owner != "actor:"+str(self.binding["actor"]) or v.kind == "occupancy")))]
        return tuple(values)

    def authored_rotation(self):
        zone = self.zone()
        axis = zone.get("rod_axis_xy", [0., 1.])
        rotation = Rotation.from_euler("z", np.arctan2(axis[1], axis[0])).as_matrix()
        held_local = -self.grasp[2].T @ self.grasp[1]
        target_sign = -self.s.band.forward if abs(axis[0]) > abs(axis[1]) else (
            -self.s.band.forward if self.hand == "r" else self.s.band.forward)
        axis_index = 0 if abs(axis[0]) > abs(axis[1]) else 1
        if rotation[axis_index, 0] * held_local[0] * target_sign < 0:
            rotation = rotation @ np.diag([-1., -1., 1.])
        return rotation

    def command_pose(self, h, point, rotation, *, lower=False, withdraw=False):
        h.soft_wrist_turns = self.soft_wrist_goal
        targets = self.s.object_to(self.rod, lambda _: point, object_rotation=rotation)(h)
        if targets is not None:
            if self.soft_wrist_goal and self.grasp is not None:
                actual = h.body.hand_rotation(self.hand)
                offset = h.body.grasp_offset(self.hand)
                pinch = h.frame.point(point) + actual @ (offset-self.grasp[1])
                targets[self.hand].update(zip(("x", "y", "z"), map(float, pinch)))
            targets[self.hand]["accuracy"] = dict(rotation_rad=np.deg2rad(self.wrist_error_deg))
            if getattr(self, "scene", None) is not None and self.grasp is not None:
                vertices = np.vstack([self.grasp[1] + box.points()@self.grasp[2].T for box in self.scene.payload])
                floor = self.s.surface + (.001 if lower or withdraw else .03)
                targets[self.hand]["payload_clearance"] = dict(
                    vertices=vertices.tolist(), floor=float(h.frame.point([0., 0., floor])[2]))
        return targets

    def candidates(self, families=("procedure", "heater_exit", "retract", "retract_wide"), lane_limit=2):
        """Finite requested routes, in order; native previews decide.

        ``procedure``: the two authored options. ``heater_exit``: leave the
        heater footprint by its shortest horizontal way out first (only when
        that is not the own-side direction). ``retract``: retract-first
        options at the withdrawal derived from the measured payload reach.
        ``retract_wide``: the same at the other bounded withdrawals.
        """
        from .recovery_procedure import own_side_direction, heater_withdrawal, heater_exit

        zone = self.zone()
        start, current = self.snapshot()
        base = self.s.data.xpos[self.s.model.body("base").id]
        toward = own_side_direction(start, base)
        vertices = np.vstack([box.at(start, current).points() for box in self.scene.payload])
        heater_distance = heater_withdrawal(self.s.heat_zone(), vertices, toward)
        points = destinations(zone)
        authored = self.authored_rotation()
        if "procedure" in families:
            options = [(points[0], current, 0.)]
            alternate = points[1] if len(points) > 1 else points[0]
            options.append((alternate, authored, .12))
            for attempt, (xy, rotation, withdraw_m) in enumerate(options):
                identifier = "procedure/"+str(attempt)
                if identifier in self.used:
                    continue
                route = self.lane_route(xy, rotation, withdraw_m, start, current, toward, heater_distance)
                if route is not None:
                    yield identifier, route
        reverse = authored @ np.diag([-1., -1., 1.])
        lanes = points[:max(1, int(lane_limit))]
        exit_ = (heater_exit(self.s.heat_zone(), np.vstack([box_samples(box.at(start, current)) for box in self.scene.payload]))
                 if "heater_exit" in families else None)
        if exit_ is not None and exit_[0] <= RETRACT_MAX_M and float(exit_[1][:2] @ toward[:2]) < .9:
            distance, direction = exit_
            headings = [("current", current)]
            if not np.allclose(authored, current, atol=1e-6):
                headings.append(("authored", authored))
            for lane, xy in enumerate(lanes):
                for heading, rotation in headings:
                    identifier = f"heater_exit/{lane}/{heading}"
                    if identifier in self.used or not self.lay_unoccupied(xy, rotation):
                        continue
                    route = self.lane_route(xy, rotation, distance, start, current, direction, distance)
                    if route is not None:
                        yield identifier, route
        reach = float((np.asarray(start, float)-np.asarray(base, float))[:2] @ -toward[:2])
        withdrawals = []
        for value in (reach-RETRACT_CARRY_M, RETRACT_MAX_M, RETRACT_MAX_M-.08):
            value = round(float(np.clip(value, .12, RETRACT_MAX_M)), 3)
            if value not in withdrawals:
                withdrawals.append(value)
        chosen = ([withdrawals[0]] if "retract" in families else []) + (
            withdrawals[1:] if "retract_wide" in families else [])
        free = {}
        for withdraw_m in chosen:
            for lane, xy in enumerate(lanes):
                for heading, rotation in (("authored", authored), ("reverse", reverse)):
                    identifier = f"retract/{lane}/{withdraw_m:.3f}/{heading}"
                    if identifier in self.used:
                        continue
                    key = (lane, heading)
                    if key not in free:
                        free[key] = self.lay_unoccupied(xy, rotation)
                    if not free[key]:
                        continue
                    route = self.lane_route(xy, rotation, withdraw_m, start, current, toward, heater_distance,
                                            turn_first=True)
                    if route is not None:
                        yield identifier, route

    def lay_pose(self, xy, rotation):
        bottom = min(box.at(np.zeros(3), rotation).points()[:, 2].min() for box in self.scene.payload)
        height = self.temporary.get("release_center_z_m") if self.temporary else None
        return np.array([*xy, self.s.surface-bottom+self.drop_clearance_m if height is None else height]), rotation

    def lay_unoccupied(self, xy, rotation):
        """Cheap occupancy screen of the requested lay pose (no certificate)."""
        pose = self.lay_pose(xy, rotation)
        blocker = self.scene.last_blocker
        try:
            return not (self.scene.obstacle(pose, allow_support_contact=bool(self.temporary))
                        or self.scene.landing(pose))
        finally:
            self.scene.last_blocker = blocker

    def lane_route(self, xy, rotation, withdraw_m, start, current, toward, heater_distance, *, turn_first=False):
        """Lift/withdraw prefix, side step, lane approach and lowering (requested poses only)."""
        from cooke.human.natural_human import SHOULDER_X
        from .recovery_procedure import departure

        lay, _ = self.lay_pose(xy, rotation)
        withdrawal = max(withdraw_m, heater_distance)
        if withdrawal > .30:
            return None
        prefix, above = departure(start, lay, toward, withdraw_m=withdrawal,
                                  withdraw_first=heater_distance > 0.)
        wrist = above-(rotation@self.grasp[2].T)@self.grasp[1]
        sign = 1. if self.hand == "l" else -1.
        lateral = self.s.lateral(self.s.human, self.s.human.frame.point(wrist))-sign*SHOULDER_X
        goal = self.s.stance_beside_home(self.s.human, lateral)
        now = np.asarray(self.s.human.natural.stance(), float)
        pieces = max(1, int(np.ceil(np.linalg.norm(goal[:2]-now[:2])/.24)))
        route = [dict(pose=(point, current), withdraw=withdraw) for point, withdraw in prefix]
        heading = current
        if turn_first and not np.allclose(rotation, current, atol=1e-6):
            route += [dict(pose=(prefix[-1][0], rotation))]
            heading = rotation
        route += [dict(stance_goal=now+(goal-now)*(k+1)/pieces) for k in range(pieces)]
        route += [dict(pose=(above, heading))]
        if not np.allclose(rotation, heading, atol=1e-6):
            route += [dict(pose=(above, rotation))]
        route += [dict(pose=(lay, rotation), lower=True)]
        return route

    def geometry(self, route, *, live=False):
        if live:
            before = self.snapshot()
            final = None
            for action in route:
                path = action.get("fk_path", ())
                for after in path:
                    for pose in swept_poses(before, after, self.scene.radius):
                        reason = self.scene.obstacle(pose, allow_support_contact=bool(self.temporary and action.get("lower")))
                        if reason:
                            return "live obstacle on admitted FK path: " + reason
                    if self.task in ("ParkHeldSkewer", "TemporaryParkSkewer") and self.heat_crossing(before, after):
                        return "live admitted FK path enters heat while parking"
                    before = final = after
            if final is None:
                return "missing remaining native FK route"
            zone = self.zone()
            ok, reason = supported(self.scene.payload, final, self.scene.worktops,
                                   float(zone.get("rod_end_past_table_y_m", 0.)))
            if not ok:
                return "live release support: " + reason
            if np.any(np.abs(final[0][:2]-np.asarray(zone["center_xy_m"])) > np.asarray(zone["size_xyz_m"][:2])/2):
                return "live release center outside requested region"
            low = min(box.at(*final).points()[:, 2].min() for box in self.scene.payload)
            support_height = self.scene.release_support_height(final)
            if support_height is None:
                return "live release has no measured support beneath payload centers"
            if final[0][2]-support_height > .075 or low-support_height > .025:
                return "live release is too high for a gentle native putdown"
            return self.scene.landing(final)
        return None

    def heat_crossing(self, start, end):
        if self.scene.food not in self.scene.carried:
            return False
        origin, rotation = self.snapshot()
        food_local = rotation.T @ (self.s.position(self.scene.food)-origin)
        return any(self.s.heat_zone().contains(p + r @ food_local)
                   for p, r in swept_poses(start, end, self.scene.radius))

    def preview(self, h, route):
        """Ordered native solves in a transaction; validate actual FK payload sweeps.

        preview_reach restores the existing body/controller fields. The extra
        task adapter fields below are also restored; live MjData is read-only.
        """
        import mujoco
        from cooke.human.human_skills import SkillError, grip, to_point
        body, natural = h.body, h.natural
        self.scene.last_blocker = None
        scratch = mujoco.MjData(h.model)
        scratch.qpos[:] = h.data.qpos
        scratch.mocap_pos[:] = h.data.mocap_pos
        scratch.mocap_quat[:] = h.data.mocap_quat
        saved_extra = {owner: {name: deepcopy(getattr(owner, name)) for name in names if hasattr(owner, name)}
                       for owner, names in ((h, ("last_smores_preview", "placement_tolerance_m", "_forced_goal",
                                                "_forced_armed", "soft_wrist_turns", "attached")), (natural, ("release_deltas", "_skip_step")))}
        names_extra = {h: ("last_smores_preview", "placement_tolerance_m", "_forced_goal", "_forced_armed", "soft_wrist_turns", "attached"),
                       natural: ("release_deltas", "_skip_step")}
        arm_adr = [int(h.model.joint(name).qposadr[0]) for name in body.names]
        last = [self.snapshot()]
        reason = [None]
        residuals = []
        expanded = []
        duration = [0.]
        self.preview_withdrawal = None
        self.preview_duration_s = None
        assistance = getattr(self, "assisted_pairs", {})
        active_pairs = set(assistance.get("pairs", ()))
        from cooke.human.human_recovery_pair_lease import ScratchRecoveryPairView, scoped_recovery_pairs
        policy = getattr(mujoco.get_mjcb_contactfilter(), "__self__", None)
        pair_view = ScratchRecoveryPairView(policy, active_pairs, active_pairs) if active_pairs else None
        assistance_origin, assistance_rotation = self.snapshot()
        separation_s = [None]

        action_number = [None]

        def check_frames(frames):
            path = [last[0]]
            pending = natural.pending
            for k, frame in enumerate(frames):
                scratch.qpos[arm_adr] = frame
                if pending is not None:
                    scratch.qpos[h.base_adr] = pending[0][k]
                    if pending[1] is not None:
                        scratch.qpos[h.leg_adr] = pending[1][k]
                mujoco.mj_kinematics(h.model, scratch)
                wrist = h.hand_body[self.hand]
                wrist_rotation = scratch.xmat[wrist].reshape(3, 3)
                pose = (scratch.xpos[wrist]+wrist_rotation @ self.grasp[1], wrist_rotation @ self.grasp[2])
                for sample in swept_poses(last[0], pose, self.scene.radius):
                    if active_pairs:
                        actual = {box.geom: box.at(*sample) for box in self.scene.payload}
                        for pair in tuple(active_pairs):
                            payload_g = next(g for g in pair if g in actual)
                            other = next(g for g in pair if g != payload_g)
                            gap = signed_separation(actual[payload_g], self.scene.box(other, scratch))
                            if gap >= .001:
                                active_pairs.remove(pair)
                            elif gap < assistance["initial_gaps"][pair]-.001:
                                raise SkillError("assisted scratch overlap worsens")
                        if active_pairs:
                            angle = Rotation.from_matrix(sample[1]@assistance_rotation.T).magnitude()
                            if (np.linalg.norm(sample[0]-assistance_origin) > .03 or angle > np.deg2rad(15.)
                                    or duration[0]+k*h.frame_interval("moving") > 2.):
                                raise SkillError("assisted scratch fails 30mm/15deg/2s separation bound")
                        elif separation_s[0] is None:
                            separation_s[0] = duration[0]+k*h.frame_interval("moving")
                    self.scene.ignored_pairs = frozenset(active_pairs)
                    collision = self.scene.obstacle(sample, scratch, include_self=True)
                    if collision:
                        raise SkillError("native payload sweep: " + collision + "; " + json.dumps(dict(
                            action=action_number[0], frame=k, position=sample[0].round(5).tolist())))
                if self.task in ("ParkHeldSkewer", "TemporaryParkSkewer") and self.heat_crossing(last[0], pose):
                    raise SkillError("native payload sweep enters heat while parking")
                last[0] = pose
                path.append(pose)
            return path

        def solve_sequence(driver):
            pending = list(enumerate(route))
            while pending:
                action_index, action = pending.pop(0)
                action_number[0] = action_index
                if action.get("lower") and self.soft_wrist_goal and not self.temporary and not action.get("support_aligned"):
                    point = np.asarray(action["pose"][0], float).copy()
                    rotation = last[0][1].copy()
                    target = supported_center(self.scene.payload, rotation, self.scene.worktops,
                                              self.zone(), point[:2], self.lower_tolerance_m)
                    self.binding.setdefault("support_alignment_previews", []).append(dict(
                        action=action_index, requested_center_xy_m=point[:2].tolist(),
                        achieved_center_m=last[0][0].tolist(), achieved_rotation=rotation.tolist(),
                        aligned_center_xy_m=target.tolist() if target is not None else None,
                        support_certificate=False, predicates_unchanged=True))
                    if target is not None:
                        point[:2] = target
                        lower = dict(action, pose=(point, rotation), support_aligned=True)
                        above = np.r_[target, max(float(last[0][0][2]), float(point[2])+.08)]
                        pending[:0] = [(action_index, dict(pose=(above, rotation), support_alignment=True)),
                                       (action_index, lower)]
                        continue
                h.hold_stance = True
                if "stance_goal" in action:
                    frames = h.forced_stance_frames(action["stance_goal"])
                    path = check_frames(frames)
                    duration[0] += len(frames)*h.frame_interval("moving")
                    expanded.append(dict(action, fk_path=path))
                else:
                    point, rotation = action["pose"]
                    if action.get("lower") and self.soft_wrist_goal:
                        rotation = last[0][1].copy()
                    h.placement_tolerance_m = min(self.lower_tolerance_m, self.saved_tol or .035) if action.get("lower") else self.saved_tol
                    start = last[0]
                    angle = Rotation.from_matrix(rotation@start[1].T).magnitude()
                    legs = 4 if action.get("lower") else 6 if angle > np.deg2rad(20.) else (
                        3 if not action.get("withdraw") and np.linalg.norm(point-start[0]) > .04 else 1)
                    blend = Slerp([0., 1.], Rotation.from_matrix([start[1], rotation]))
                    for leg in range(1, legs+1):
                        fraction = leg/legs
                        p, r = start[0]+(point-start[0])*fraction, blend(fraction).as_matrix()
                        frames, events, text = h._move(self.command_pose(
                            h, p, r, lower=action.get("lower", False), withdraw=action.get("withdraw", False)), h.objects_h())
                        if frames is None:
                            raise SkillError(text)
                        if events:
                            raise SkillError("putdown preview unexpectedly changes grasp")
                        measured = getattr(h, "last_smores_preview", {})
                        miss = measured.get("accepted_fk_residual_m", {}).get(self.hand, 0.)
                        bound = h.placement_tolerance_m or .035
                        if miss > bound+1e-6:
                            raise SkillError(f"native payload-clearance compensation exceeds original hand target bound: {miss:.5f}>{bound:.5f}m")
                        residuals.append(dict(action=action_index, leg=leg, **{key: deepcopy(measured[key]) for key in (
                            "accepted_fk_residual_m", "accepted_orientation_error_deg", "accepted_lean_deg",
                            "accepted_native_joint_excess_rad") if key in measured}))
                        path = check_frames(frames)
                        duration[0] += len(frames)*h.frame_interval("moving", events)
                        expanded.append(dict(action, pose=(p, r), fk_path=path))
            zone = self.zone()
            if active_pairs:
                raise SkillError("assisted scratch pairs never separated")
            ok, why = supported(self.scene.payload, last[0], self.scene.worktops,
                                 float(zone.get("rod_end_past_table_y_m", 0.)))
            if not ok:
                raise SkillError("actual preview release support: " + why)
            if np.any(np.abs(last[0][0][:2]-np.asarray(zone["center_xy_m"])) > np.asarray(zone["size_xyz_m"][:2])/2):
                raise SkillError("actual preview release center outside own region")
            low = min(box.at(*last[0]).points()[:, 2].min() for box in self.scene.payload)
            support_height = self.scene.release_support_height(last[0])
            if support_height is None:
                raise SkillError("actual preview release has no measured support beneath payload centers")
            if last[0][0][2]-support_height > .075 or low-support_height > .025:
                raise SkillError("actual preview is too high for a gentle native putdown")
            landing = self.scene.landing(last[0])
            if landing:
                raise SkillError("actual preview occupied landing: " + landing)
            frames, events, text = h._move(grip(lambda _: self.hand, 1.)(h), h.objects_h())
            if frames is None or not any(e[1] == "release" and e[3] == self.rod for e in events):
                raise SkillError("putdown scratch hand opening has no matching release: "+str(text))
            duration[0] += len(frames)*h.frame_interval("gripping", events)
            h.attached.pop(self.rod, None)
            pinch = h.frame.world_point(h.body.pinch(self.hand))
            toward = np.sign(h.data.xpos[h.model.body("base").id, 0]-pinch[0])
            target = pinch+np.array([0., 0., .08])
            step = to_point(lambda _: target, lambda _: self.hand)
            frames, events, text = h._move(step(h), h.objects_h())
            if frames is None or events:
                raise SkillError("putdown scratch withdrawal rejected: "+str(text))
            duration[0] += len(frames)*h.frame_interval("moving")
            self.preview_withdrawal = (target-pinch).copy()
            self.preview_duration_s = duration[0]+3.
            self.preview_pair_separation_s = separation_s[0]
            return {}

        def checked(driver):
            try:
                return solve_sequence(driver)
            except (SkillError, ValueError, RuntimeError) as exc:
                number = action_number[0]
                action = route[number] if number is not None else {}
                target = action.get("pose")
                detail = dict(action=number, kind="pose" if target is not None else "forced_stance",
                              private_stance=np.asarray(h.natural.stance()).round(5).tolist())
                if target is not None:
                    detail.update(target_position=target[0].round(5).tolist(),
                                  target_euler_deg=Rotation.from_matrix(target[1]).as_euler("xyz", degrees=True).round(3).tolist())
                reason[0] = str(exc) + "; " + json.dumps(detail)
                raise SkillError(reason[0])

        try:
            from .recovery_segments import preview_authored_segment
            with scoped_recovery_pairs(h, pair_view) if pair_view is not None else nullcontext():
                ok = preview_authored_segment(h, checked)
            if ok:
                self.preview_residuals = residuals
                self.expanded_route = expanded
            if ok:
                return True, None
            text = reason[0] or "native route preview rejected"
            if self.scene.last_blocker is not None:
                detail = dict(failure_type="collision", blocker=deepcopy(self.scene.last_blocker))
            elif "actual preview release support:" in text:
                detail = dict(failure_type="unsupported_footprint")
            elif "forced_stance" in text:
                detail = dict(failure_type="stance")
            else:
                detail = dict(failure_type="native_motion_or_release_constraint")
            return False, MotionRejection(text, **detail)
        finally:
            self.scene.ignored_pairs = frozenset()
            for owner, names in names_extra.items():
                for name in names:
                    if name in saved_extra[owner]:
                        setattr(owner, name, saved_extra[owner][name])
                    else:
                        owner.__dict__.pop(name, None)

    def audit(self, h, status, **detail):
        evidence = dict(status=status, actual_hand=self.hand, candidates=self.budget.candidates,
                        previews=self.budget.previews, replans=self.budget.replans,
                        wrist_error_cap_deg=self.wrist_error_deg,
                        wrist_goal_is_soft=self.soft_wrist_goal, release_orientation="actual native FK",
                        lower_position_cap_m=self.lower_tolerance_m, drop_clearance_m=self.drop_clearance_m,
                        preview_residuals=deepcopy(self.preview_residuals),
                        execution_residuals=deepcopy(self.executed_residuals),
                        rejected=deepcopy(self.budget.rejected), **detail)
        self.binding["discard_motion"] = evidence
        h._emit("human_putdown_motion", **evidence)

    def blocked(self, h, reason):
        from cooke.human.human_skills import SkillError
        service = getattr(self, "service", None)
        if service is not None:
            service.controller.cancel(reason)
        self.cleanup(h)
        self.audit(h, "blocked", reason=reason, grasp_retained=self.grasp_unchanged(h))
        raise SkillError("Human putdown motion blocked: " + reason + "; " + json.dumps(
            dict(candidates=self.budget.candidates, previews=self.budget.previews,
                 replans=self.budget.replans, grasp_retained=self.grasp_unchanged(h))))

    def cleanup(self, h):
        h.placement_tolerance_m, h.retract = self.saved_tol, self.saved_retract
        h.hold_stance = self.saved_hold_stance
        if self.saved_soft_wrist is None:
            h.__dict__.pop("soft_wrist_turns", None)
        else:
            h.soft_wrist_turns = self.saved_soft_wrist
        if getattr(h, "putdown_motion_context", None) is self:
            h.putdown_motion_context = None

    def complete(self, h):
        service = getattr(self, "service", None)
        if service is not None:
            result = service.controller.verify()
            if result["status"] != "done":
                return self.blocked(h, "native effect rejected after release")
        self.cleanup(h)
        self.audit(h, "native_dwell_complete", native_predicate=self.task)
        if self.recovery is not None:
            self.recovery.guard()
            self.recovery.completed = True
            self.recovery.log("original_effect_verified", original_task=self.task,
                              original_item=self.item, final_effect_pending=False,
                              native_predicate=self.task, goal_credit=False)

    def admit(self, h):
        from .recovery_motion import SmoresRecoveryMotion
        self.scene = self.measured_scene()
        self.service = SmoresRecoveryMotion(self, h)
        self.service.begin()
        h.queue[:0] = [self.s.call(self.poll_plan)]
        return False

    def advance(self, h):
        from cooke.human.human_recovery_pair_lease import close_original_action_pairs, activate_original_action_pairs
        close_original_action_pairs(h, "previous authored rod segment completed", clear=False)
        activate_original_action_pairs(h)
        from .repair import partner_conflict
        service = getattr(self, "service", None)
        if service is not None and service.controller.tick() is not None:
            return self.blocked(h, "recovery execution guard cancelled the route")
        if not self.grasp_unchanged(h):
            self.blocked(h, "actual grasp changed before release")
        conflict = partner_conflict(self.s.runtime, self.binding["actor"], self.scene.carried,
                                    self.binding.get("resources", ()))
        if conflict:
            self.blocked(h, conflict)
        if self.index >= len(self.route):
            return self.finish(h)
        self.scene = self.measured_scene()
        action = self.route[self.index]
        if self.index and "pose" in self.route[self.index-1]:
            measured = getattr(h, "last_smores_preview", {})
            self.executed_residuals.append(dict(action=self.index-1, **{key: deepcopy(measured[key]) for key in (
                "accepted_fk_residual_m", "accepted_orientation_error_deg", "accepted_lean_deg",
                "accepted_native_joint_excess_rad") if key in measured}))
        reason = self.geometry(self.route[self.index:], live=True)
        if reason:
            self.budget.reject("live_segment", reason, stage="execution_guard")
            return self.blocked(h, "live route invalidated: " + reason)
        self.index += 1
        h.hold_stance = True
        if "stance_goal" in action:
            phase = dict(kind="stance", point=lambda driver: driver.force_next_stance(action["stance_goal"]),
                         side=lambda _: self.hand, max_step=.55)
        else:
            point, rotation = action["pose"]
            h.placement_tolerance_m = min(self.lower_tolerance_m, self.saved_tol or .035) if action.get("lower") else self.saved_tol
            phase = self.s.steps("checked Human putdown transport", [
                lambda driver: self.command_pose(driver, point, rotation,
                    lower=action.get("lower", False), withdraw=action.get("withdraw", False))], item=self.rod)
        h.queue[:0] = [phase, self.s.call(self.advance)]

    def finish(self, h):
        from cooke.human.human_recovery_pair_lease import close_original_action_pairs
        close_original_action_pairs(h, "before native rod release footprint/support checks")
        from cooke.human.human_skills import grip
        measured = getattr(h, "last_smores_preview", {})
        self.executed_residuals.append(dict(action=self.index-1, **{key: deepcopy(measured[key]) for key in (
            "accepted_fk_residual_m", "accepted_orientation_error_deg", "accepted_lean_deg",
            "accepted_native_joint_excess_rad") if key in measured}))
        self.scene = self.measured_scene()
        pose = self.snapshot()
        zone = self.zone()
        supported_now, reason = supported(self.scene.payload, pose, self.scene.worktops,
                                          float(zone.get("rod_end_past_table_y_m", 0.)))
        center = np.asarray(zone["center_xy_m"])
        if not supported_now or np.any(np.abs(pose[0][:2]-center) > np.asarray(zone["size_xyz_m"][:2])/2):
            return self.blocked(h, reason or "actual release center outside own region")
        reason = self.scene.obstacle(pose, allow_support_contact=bool(self.temporary))
        reason = reason or self.scene.landing(pose)
        if reason:
            return self.blocked(h, "release footprint invalidated: " + reason)
        h.placement_tolerance_m, h.retract = self.saved_tol, False
        h.hold_stance = self.saved_hold_stance
        self.audit(h, "release_ready", pose=pose[0].tolist())
        getattr(h, "human_putdown_blockages", {}).pop((self.task, self.rod), None)
        from .finalization import HumanFinalization
        self.finalization = HumanFinalization(self.s, self.rod,
            target=lambda: self.route[-1]["pose"], payload=tuple(self.scene.carried))
        h.queue[:0] = self.finalization.phases(
            self.s.steps("release rod with its actual holding hand", [grip(lambda _: self.hand, 1.)], item=self.rod),
            self.s.call(self.withdraw))

    def withdraw(self, h):
        from cooke.human.human_skills import SkillError, to_point
        if self.rod in h.attached or self.rod in h.body.held.values():
            return self.blocked(h, "native hand opening retained the rod")
        self.s.no_contact(h)
        pinch = h.measured_pinch(self.hand)
        toward = np.sign(h.data.xpos[h.model.body("base").id, 0]-pinch[0])
        planned = getattr(self, "preview_withdrawal", None)
        choices = [planned] if planned is not None else ([0., 0., .08], [toward*.08, 0., .04], [0., -.08, .04])
        for delta in choices:
            step = to_point(lambda _, delta=delta: pinch+delta, lambda _: self.hand)
            if h.preview_reach(step):
                withdrawal = self.s.steps("withdraw actual empty holding hand", [step])
                finalization = getattr(self, "finalization", None)
                finish_assistance = []
                if finalization is not None:
                    withdrawal = finalization.tag(withdrawal)
                    finish_assistance = [self.s.call(lambda driver: finalization.close("before native support dwell"))]
                h.queue[:0] = [withdrawal, *finish_assistance,
                              self.s.call(lambda driver: setattr(driver, "retract", self.saved_retract)),
                              self.s.dwell("putdown satisfies unchanged native predicate",
                                           (self.temporary["satisfied"] if self.temporary else
                                            self.s.satisfied(self.task, self.item, self.binding)), .5, 3.),
                              self.s.call(self.complete)]
                self.audit(h, "released", native_predicate=self.task)
                return
        h.retract = self.saved_retract
        self.audit(h, "released_withdrawal_blocked", grasp_retained=False)
        raise SkillError("Human putdown released; empty-hand withdrawal has no certified route")
