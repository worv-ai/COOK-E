"""Bounded, measured-state recovery for human skills.

The branches select ordinary skill motions. This module never edits live object
poses, contact masks, recipe facts, or success thresholds. The task contract owns
eligibility and budgets; every supported motion uses its declared recovery.
"""

import numpy as np
from .skill_contract import RecoveryProgress
from cooke.tasks.state_rules import family, skill_contract

CLEARABLE_KINDS = ("bread", "cheese", "filling", "sauce", "whole")


def overlying_items(scene, item, candidates, exact=None):
    """Overlying-object broad phase shared by source selection and recovery.

    ``exact(item, name)`` (canape): thin food sits level in overlapping boxes, so a true blocker also clears the top by
    0.1 mm and overlaps in its mesh footprint.
    """
    lo, hi = scene.box(item)
    result = []
    for name in candidates:
        if name == item or not scene.in_play(name):
            continue
        a, b = scene.box(name)
        overlap = np.minimum(hi[:2], b[:2]) - np.maximum(lo[:2], a[:2])
        top = hi[2] + (0.0001 if exact else 0.0)
        if np.all(overlap > 0.005) and a[2] >= (lo[2] + hi[2]) / 2 - 0.003 and b[2] > top:
            if exact is None or exact(item, name):
                result.append(name)
    return sorted(result, key=scene.top, reverse=True)
def _projected_polygons_overlap(left, right):
    """Conservative convex XY footprints; touching edges still count as overlap."""
    from scipy.spatial import ConvexHull, QhullError

    try:
        polygons = [points[ConvexHull(points).vertices] for points in (left, right)]
    except QhullError:
        return True
    for polygon in polygons:
        edges = np.roll(polygon, -1, axis=0) - polygon
        axes = np.column_stack((-edges[:, 1], edges[:, 0]))
        norms = np.linalg.norm(axes, axis=1)
        axes = axes[norms > 1e-12] / norms[norms > 1e-12, None]
        a, b = left @ axes.T, right @ axes.T
        if np.any(a.max(axis=0) < b.min(axis=0) - 1e-9) or np.any(b.max(axis=0) < a.min(axis=0) - 1e-9):
            return False
    return True


class SkillRecovery:
    def __init__(self, scene, human, task, info, make_phases, make_held_phases=None, *, handover=None):
        self.scene, self.human, self.task, self.info = scene, human, task, info
        self.make_phases = make_phases
        self.make_held_phases = make_held_phases
        self.item = info.get("grasp") or info.get("knife") or info.get("item")
        self.handover = handover
        self.policy = skill_contract(task).recovery
        if self.policy and self.policy.strategy not in ("pick_place", "motion"):
            raise ValueError(f"unsupported recovery strategy: {self.policy.strategy}")
        self.progress = RecoveryProgress(self.policy) if self.policy else None
        self.cleared = []
        self.moving_blocker = None
        self._clear_parent = None
        self._clear_tail = []
        self._clear_xy = None
        self._clear_support = None
        self._clear_rotation = None
        self.events = info.setdefault("recovery_events", [])

    def wrap(self, phases):
        """Install before preparation moves, then check access to the bound item."""
        return [
            dict(kind="call", recovery_start=True, fn=lambda h: setattr(h, "skill_recovery", self)),
            self.guard(),
        ] + phases

    def log(self, branch, **details):
        if branch == "pick_fallen_bread" and self.progress:
            self.progress.begin(branch, "bread is lying down at its source")
        self.info["recovery"] = True
        self.events.append(dict(t=float(self.scene.data.time), branch=branch, **details))

    def can_retry_effect(self, evaluation):
        """A wrong ingredient/toast/quantity needs a new task, not re-placement."""
        return bool(self.policy and self.policy.permits_effect(evaluation))

    def available(self, item):
        s = self.scene
        if item is None:
            return None
        if not s.in_play(item):
            return "object is no longer in play"
        peers = getattr(s, "schedule_peers", None)
        reserved = set(getattr(s, "reserved_items", ())) if peers is None else set()
        if peers is not None:
            from cooke.tasks.state_rules import manipulated_items, resources

            for peer in peers:
                current = peer.current
                if current is not None:
                    info = current.get("recipe_info", current["info"])
                    reserved.update(resources(current["task"], info))
                elif getattr(peer, "pending_pnp_fallback", None):
                    reserved.update(manipulated_items(peer.pending_pnp_fallback[1]))
        if item in reserved:
            return "object is reserved by another actor"
        transfer = item == self.item and self.handover is not None and self.handover()
        if (s.engine.state.get("holders") or {}).get(item) and item not in self.human.attached and not transfer:
            return "object is held by another actor"
        if s.finger_touch(item) and not transfer:
            return "robot fingers still touch the object"
        from cooke.human.human_skills import source_supported

        if not source_supported(s, self.human, item):
            return "this actor has no pickup motion for the object's current support height"
        return None

    def mesh_footprints_overlap(self, item, other):
        """Reject only proven-disjoint mesh projections after the cheap AABB test.

        Unknown primitives retain the existing conservative recovery behavior.
        This affects human access inspection, never physics or task success.
        """
        s = self.scene
        if not all(hasattr(s, attr) for attr in ("model", "data", "geoms")):
            return True
        import mujoco

        groups = []
        for name in (item, other):
            polygons = []
            for g in s.geoms(name):
                rot = s.data.geom_xmat[g].reshape(3, 3)
                if s.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER and abs(rot[2, 2]) > 0.99:
                    ring = np.linspace(0.0, 2 * np.pi, 24, endpoint=False)
                    r = float(s.model.geom_size[g][0])
                    polygons.append(s.data.geom_xpos[g][:2] + r * np.c_[np.cos(ring), np.sin(ring)])
                    continue
                if s.model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                    centre, half = s.model.geom_aabb[g][:3], s.model.geom_aabb[g][3:]
                    if not np.all(np.isfinite(half)) or np.any(half <= 0):
                        return True
                    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
                    polygons.append(((centre + signs * half) @ rot.T + s.data.geom_xpos[g])[:, :2])
                    continue
                mesh = int(s.model.geom_dataid[g])
                start, count = int(s.model.mesh_vertadr[mesh]), int(s.model.mesh_vertnum[mesh])
                local = s.model.mesh_vert[start:start + count]
                world = local @ rot.T + s.data.geom_xpos[g]
                polygons.append(world[:, :2])
            if not polygons:
                return True
            groups.append(polygons)
        return any(_projected_polygons_overlap(a, b) for a in groups[0] for b in groups[1])

    def above(self, item, *, destination=False):
        s = self.scene
        candidates = set(s.items) | set(self.info.get("all_bystanders", {}))
        candidates = [
            n
            for n in candidates
            if n != self.item
            and not (
                destination and (n in self.assembly_items() or s.items.get(n, {}).get("kind") in ("cheese", "filling"))
            )
        ]
        exact = self.mesh_footprints_overlap if family() == "canape" else None
        return overlying_items(s, item, candidates, exact)

    def assembly_items(self):
        sw = self.scene.engine.state.get("sandwich") or {}
        assembled = (set(sw.get("stack", [])) | {sw.get("bottom"), sw.get("top")}) - {None}
        for row in (self.scene.engine.state.get("canape") or {}).get("slots", {}).values():
            if row.get("base"):
                assembled.add(row["base"])
            assembled.update(row.get("members", ()))
            for members in row.get("toppings", {}).values():
                assembled.update(members)
        return assembled

    def parking(self, item, *, footprint=None, support=None, accept=None, near=None):
        """An unoccupied footprint on the selected physical support (``accept``: the board-spot rule's extra test of
        a free board spot, None everywhere else)."""
        s = self.scene
        support = support or s.board
        surface = getattr(s.engine, "work_surface", None)
        lo, hi = (surface["low"], surface["high"]) if surface and support == surface["name"] else s.box(support)
        lo, hi = np.asarray(lo), np.asarray(hi)
        a, b = s.box(item)
        margin = 0.015 if s.items[item]["kind"] == "sauce" and s.items[self.item]["kind"] == "bread" else 0.025
        half = ((b[:2] - a[:2]) if footprint is None else np.asarray(footprint)) / 2 + margin
        if surface and support == surface["name"] and (near is not None or s.items[item]["kind"] == "support"):
            from cooke.kitchen.props import geom_points

            inner_low, inner_high = lo[:2] + half, hi[:2] - half
            if np.any(inner_low > inner_high):
                return None
            m, d = s.model, s.data
            roots = m.body_rootid[m.geom_bodyid]
            own_root = m.body_rootid[s.body(item)]
            geoms = np.flatnonzero(((m.geom_contype != 0) | (m.geom_conaffinity != 0)) & (roots != own_root))
            geoms = geoms[~np.isin(geoms, surface["geoms"])]
            corners = geom_points(m, d, geoms).reshape(-1, 8, 3)
            low, high = corners.min(axis=1), corners.max(axis=1)
            above = (high[:, 2] > hi[2]) & (low[:, 2] < hi[2] + b[2] - a[2] + margin)
            low, high = low[above, :2] - half, high[above, :2] + half
            if surface.get("gaps"):
                low = np.vstack((low, [gap["low"] - half for gap in surface["gaps"]]))
                high = np.vstack((high, [gap["high"] + half for gap in surface["gaps"]]))
            intersects = np.all(high > inner_low, axis=1) & np.all(low < inner_high, axis=1)
            low, high = low[intersects], high[intersects]
            near = s.centre(item)[:2] if near is None else np.asarray(near)
            origin = np.clip(near, inner_low, inner_high)
            axes = [
                np.unique(
                    np.clip(
                        np.r_[inner_low[k], inner_high[k], origin[k], low[:, k], high[:, k]],
                        inner_low[k],
                        inner_high[k],
                    )
                )
                for k in range(2)
            ]
            xs, ys = np.meshgrid(*axes, indexing="ij")
            candidates = np.column_stack((xs.ravel(), ys.ravel()))
            order = np.argsort(np.sum((candidates - near) ** 2, axis=1), kind="stable")
            for xy in candidates[order]:
                if np.any(np.all(xy > low, axis=1) & np.all(xy < high, axis=1)):
                    continue
                if accept is None or accept(xy):
                    return xy
            return None
        xs = np.linspace(lo[0] + half[0], hi[0] - half[0], 4)
        ys = np.linspace(lo[1] + half[1], hi[1] - half[1], 4)
        if np.any(hi[:2] - lo[:2] < 2 * half):
            return None
        xs = sorted(xs, key=lambda x: abs(x - s.centre(item)[0]))
        ys = sorted(ys, key=lambda y: abs(y - s.centre(item)[1]))
        if s.items[item]["kind"] == "sauce":
            forward = self.human.frame.world_rotation(self.human.body.T[:3, :3])[:, 0]
            if abs(forward[0]) >= abs(forward[1]):
                xs = sorted(xs, key=lambda x: -forward[0] * x)
            else:
                ys = sorted(ys, key=lambda y: -forward[1] * y)
            if s.items[self.item]["kind"] == "bread":
                side = self.human.natural.side_for(self.item, self.human.objects_h())
                lateral = self.human.frame.world_rotation(self.human.body.T[:3, :3])[:, 1]
                lateral *= 1 if side == "r" else -1
                if abs(forward[0]) >= abs(forward[1]):
                    ys = sorted(ys, key=lambda y: -lateral[1] * y)
                else:
                    xs = sorted(xs, key=lambda x: -lateral[0] * x)
        for x in xs:
            for y in ys:
                xy = np.array([x, y])
                occupied = False
                for n in set(s.items) | set(self.info.get("all_bystanders", {})):
                    if n in (item, support) or not s.in_play(n):
                        continue
                    low, high = s.box(n)
                    if high[2] < hi[2] - 0.01:
                        continue
                    if np.all(xy + half > low[:2]) and np.all(xy - half < high[:2]):
                        occupied = True
                        break
                if not occupied and (accept is None or accept(xy)):
                    return xy
        return None

    def board_spot(self):
        """Where on its board this job puts the piece down (info["board_spot_xy"]), or None: the rule is off."""
        xy = self.info.get("board_spot_xy")
        return None if xy is None else np.asarray(xy, float)

    def _spot_half(self):
        """Half the piece's footprint with the parking margin, as ``parking`` reserves it."""
        low, high = self.scene.box(self.item)
        return (np.asarray(high)[:2] - np.asarray(low)[:2]) / 2 + 0.025

    def on_spot(self, low, high, spot=None):
        """A box that reaches into the piece's footprint at the board spot."""
        spot = self.board_spot() if spot is None else spot
        half = self._spot_half()
        return bool(np.all(spot + half > np.asarray(low)[:2]) and np.all(spot - half < np.asarray(high)[:2]))

    def _segments(self, h, spot=None):
        """The straight hand paths a tall bottle may not stand in: to the piece, then to where it is put down."""
        s = self.scene
        side = h.natural.side_for(self.item, h.objects_h())
        approach = h.frame.world_point(h.body.pinch(side))[:2]
        source = s.centre(self.item)[:2]
        segments = [(approach, source)]
        destination = self.info.get("on")
        if destination:
            spot = self.board_spot() if spot is None else spot
            segments.append((source, s.centre(destination)[:2] if spot is None else spot))
        return segments

    def free_board_spot(self, h):
        """A free spot of the board for the piece this job takes off the plate, nearest the piece; first one no tall
        bottle stands on the way to, else any free one, else None (the board's centre, as before)."""
        from .adaptive_placement import segment_hits_box

        s = self.scene
        source = s.centre(self.item)[:2]
        bottles = [
            s.box(n) for n, spec in s.items.items()
            if n != self.item and spec["kind"] == "sauce" and s.in_play(n) and s.box(n)[1][2] > s.top(self.item) + 0.05
        ]

        def clear(xy):
            return not any(segment_hits_box(source, xy, low[:2] - 0.025, high[:2] + 0.025) for low, high in bottles)

        xy = self.parking(self.item, accept=clear)
        return self.parking(self.item) if xy is None else xy

    def _parked_clear(self, h, blocker):
        """``parking``'s extra test for a blocker moved under the board-spot rule: put there, it is off the piece's
        spot and (a tall bottle) off the hand paths, so the clearing ends the obstruction."""
        from .adaptive_placement import segment_hits_box

        s = self.scene
        low, high = s.box(blocker)
        half = (np.asarray(high)[:2] - np.asarray(low)[:2]) / 2
        tall = s.items[blocker]["kind"] == "sauce" and high[2] > s.top(self.item) + 0.05
        segments = self._segments(h) if tall else []

        def accept(xy):
            if self.on_spot(xy - half, xy + half):
                return False
            return not any(segment_hits_box(a, b, xy - half - 0.025, xy + half + 0.025) for a, b in segments)

        return accept

    def guard(self):
        return dict(kind="call", name="inspect skill recovery", fn=self.inspect)

    def wait_for_partner(self, h, item, reason):
        """Retain this execution and its continuation while shared access is owned."""
        shared = {
            "object is reserved by another actor",
            "object is held by another actor",
            "robot fingers still touch the object",
        }
        if reason not in shared:
            return False

        def released(h):
            self.scene.engine.observe()
            return self.available(item) not in shared

        self.events.append(dict(t=float(self.scene.data.time), branch="wait_for_partner", item=item, reason=reason))
        h.queue[:0] = [
            dict(
                kind="hold",
                name="wait for partner to release the bound object",
                activity="wait",
                wait_reason="partner_release",
                until=released,
                timeout=float("inf"),
            ),
            self.guard(),
        ]
        return True

    def no_longer_needed(self, h):
        """Use the existing start admission to retire obsolete empty-hand work."""
        if h.attached:
            return False
        engine = self.scene.engine
        admission = getattr(engine, "start_evaluation", None)
        if admission is None:
            return False
        engine.observe()
        if self.item in self.assembly_items():
            return False
        evaluation = admission(self.task, self.info)
        if ("quantity_available", self.task) not in evaluation.missing:
            return False
        self.info["superseded"] = "State Engine reports no remaining quantity for this task"
        self.log("superseded", reason=self.info["superseded"], snapshot_id=evaluation.snapshot_id)
        self.moving_blocker = None
        self.info.pop("recovery_item", None)
        h.queue = []
        self.progress.finish("resolved", self.info["superseded"])
        return True

    def obstructions(self, h):
        s = self.scene
        blockers = self.above(self.item)
        destination = self.info.get("on")
        spot = self.board_spot()
        if destination:
            over = self.above(destination, destination=True)
            if spot is not None:
                over = [n for n in over if self.on_spot(*s.box(n), spot)]
            blockers += over
        from .adaptive_placement import segment_hits_box

        side = h.natural.side_for(self.item, h.objects_h())
        approach = h.frame.world_point(h.body.pinch(side))[:2]
        source = s.centre(self.item)[:2]
        segments = [(approach, source)]
        if destination:
            segments.append((source, s.centre(destination)[:2] if spot is None else spot))
        for n, spec in s.items.items():
            if n == self.item or n in self.cleared or spec["kind"] != "sauce" or not s.in_play(n):
                continue
            low, high = s.box(n)
            if high[2] > s.top(self.item) + 0.05 and any(
                segment_hits_box(a, b, low[:2] - 0.025, high[:2] + 0.025) for a, b in segments
            ):
                blockers.append(n)
        holders = s.engine.state.get("holders") or {}
        return [n for n in blockers if not holders.get(n) or n in h.attached]

    def clear_of_footprint(self, name):
        """Whether ``name`` is a prop the clearing has no motion for (no food kind, no movable board: a dish) whose
        collision footprint lies clear of the bound item and its destination. ``above`` is a box broad phase; on a
        round plate the box corners are empty table. Such a prop always ended in the "needs a different manipulation
        skill" refusal below; it is no obstruction, so only that stuck case changes.

        A paid Sandwich run: the robot pushed the cheddar dish (sauce_bowl) to the plate's side, slightly
        tilted. Its box overlapped the plate's box corner by 14 x 8 mm, its rim 3 cm outside the plate's disc, and
        TakeToastOut was refused 79 times in 52 s. Canape compares exact footprints for every candidate already."""
        spec = self.scene.items.get(name) or {}
        if spec.get("kind") in CLEARABLE_KINDS or (spec.get("kind") == "support" and spec.get("movable", False)):
            return False
        if family() == "canape":
            return False
        body = getattr(self.scene, "body", None)
        try:
            targets = [t for t in (self.item, self.info.get("on")) if t and body is not None and body(t) >= 0]
            return bool(targets) and not any(self.mesh_footprints_overlap(t, name) for t in targets)
        except (KeyError, ValueError, IndexError):
            return False

    def inspect(self, h):
        from cooke.human import human_skills as sk

        s = self.scene
        if self.no_longer_needed(h):
            return
        reason = self.available(self.item)
        if reason:
            if self.wait_for_partner(h, self.item, reason):
                return
            self.log("needs_help", item=self.item, reason=reason)
            raise sk.SkillError(reason)
        if self.progress is None or self.progress.status == "exhausted":
            raise sk.SkillError("recovery time budget exhausted")
        h.allowed = {self.item} if self.item else set()
        if self.item is None or self.item in h.attached:
            return
        blockers = [b for b in self.obstructions(h) if not self.clear_of_footprint(b)]
        if not blockers:
            h.allowed = {self.item}
            if self.progress.action == "clear_obstruction":
                if self._clear_parent is not None:
                    if not self.progress.begin(*self._clear_parent):
                        raise sk.SkillError(self.progress.reason)
                else:
                    self.progress.finish("resolved")
                self._clear_parent = None
            return
        blocker = max(set(blockers), key=s.top)
        if blocker in self.assembly_items():
            raise sk.SkillError(f"obstruction {blocker} belongs to the current assembly; a separate task is required")
        if len(self.cleared) >= self.policy.max_clearances or blocker in self.cleared:
            lo, hi = s.box(blocker)
            self.log("needs_help", item=blocker, reason="clearing bound", low=lo.tolist(), high=hi.tolist())
            raise sk.SkillError(f"obstruction {blocker} persisted after bounded clearing")
        reason = self.available(blocker)
        if reason:
            if self.wait_for_partner(h, blocker, reason):
                return
            self.log("needs_help", item=blocker, reason=reason)
            raise sk.SkillError(reason)
        spec = s.items.get(blocker, {})
        movable_support = spec.get("kind") == "support" and spec.get("movable", False)
        if spec.get("kind") not in CLEARABLE_KINDS and not movable_support:
            self.log("needs_help", item=blocker, reason="obstruction needs a different manipulation skill")
            raise sk.SkillError(f"obstruction {blocker} needs a different manipulation skill")
        surface = getattr(s.engine, "work_surface", None)
        if movable_support and not surface:
            raise sk.SkillError("no measured work surface for parking the movable support")
        self._clear_support = surface["name"] if movable_support else s.board
        xy = None
        if self.board_spot() is not None and not movable_support:
            xy = self.parking(blocker, support=self._clear_support, accept=self._parked_clear(h, blocker))
        if xy is None:
            xy = self.parking(blocker, support=self._clear_support)
        if xy is None:
            raise sk.SkillError("no free temporary placement area")
        if self.progress.action != "clear_obstruction":
            self._clear_parent = (
                (self.progress.action, self.progress.reason)
                if self.progress.status in ("recovering", "waiting")
                else None
            )
        if not self.progress.begin("clear_obstruction", f"{blocker} obstructs access to {self.item}"):
            raise sk.SkillError(self.progress.reason)
        self.moving_blocker = blocker
        self.info["recovery_item"] = blocker
        self.log(
            "clear_obstruction", item=blocker, target=self.item, parking_xy=xy.tolist(), support=self._clear_support
        )
        h.allowed = {blocker}
        self.info.get("all_bystanders", {}).pop(blocker, None)
        self.info.setdefault("recovery_moved_items", []).append(blocker)
        self._clear_tail = list(h.queue)
        self._clear_xy = xy.copy()
        self._clear_rotation = s.data.xmat[s.body(blocker)].reshape(3, 3).copy() if movable_support else None
        h.queue[:0] = self.clear_phases(h, blocker, xy)

    def clearance_guard(self, h, blocker):
        """Revalidate queued clearing after another actor changes the scene."""

        if self.no_longer_needed(h):
            return
        if blocker in h.attached:
            return
        self.scene.engine.observe()
        if blocker in self.assembly_items() or blocker not in self.obstructions(h):
            self.moving_blocker = None
            self.info.pop("recovery_item", None)
            h.queue = [self.guard()] + self._clear_tail

    def clear_phases(self, h, blocker, xy):
        """Rebuild clearance from measured state; retain the parent continuation."""
        from cooke.human import human_skills as sk
        from .bowl_skill_motion import bowl_pick, bowl_place

        s = self.scene
        support = self._clear_support
        surface = getattr(s.engine, "work_surface", None)

        def surface_top():
            return float(surface["high"][2]) if surface and support == surface["name"] else s.top(support)

        if blocker in h.attached:
            take = []
        elif s.items[blocker]["kind"] == "sauce":
            side = h.natural.side_for(blocker, h.objects_h())
            h.natural.bowl_grasps.pop(side, None)
            h.grab_points[blocker] = lambda: s.centre(blocker)

            def raise_hand(h):
                h.natural.classify(side, blocker)
                point = h.frame.point(s.centre(blocker))
                labels = h.natural._rise(
                    "left" if side == "l" else "right", h.body.pinch(side), point, h.table[0] + 0.20
                )
                return sk.by_hand_from_labels(labels)

            take = [dict(kind="steps", name="raise before bottle recovery", steps=[raise_hand])]
            take += sk.pick_steps(blocker, h.grab_points[blocker], "take blocking bottle")
            take += [dict(kind="steps", name="lift blocking bottle", steps=[sk.up(sk.holder(blocker), 0.20)])]
        else:
            destination = (
                (lambda: np.r_[xy, surface_top() + (s.box(blocker)[1][2] - s.box(blocker)[0][2]) / 2])
                if s.items[blocker]["kind"] == "support"
                else None
            )
            take = bowl_pick(s, h, blocker, {}, destination=destination)

        def drop():
            half_height = (s.box(blocker)[1][2] - s.box(blocker)[0][2]) / 2
            return np.r_[xy, surface_top() + half_height + 0.012]

        def placement():
            s.engine.observe()
            contract = "ParkObject" if s.items[blocker]["kind"] == "support" else "PutDownHeld"
            return s.engine.task_evaluation(contract, dict(item=blocker, on=support))

        def parked(h):
            result = placement()
            if result.satisfied is not True:
                raise sk.SkillError("cleared object did not reach its temporary place: " + result.reason)
            self.cleared.append(blocker)
            self.moving_blocker = None
            self.info.pop("recovery_item", None)
            h.allowed = {self.item}
            self.log("obstruction_parked", item=blocker, position=s.centre(blocker).tolist())
            if "all_bystanders" in self.info:
                self.info["all_bystanders"][blocker] = (s.data.xpos[s.body(blocker)].copy(), sk._z_axis(s, blocker))

        guarded_take = [
            entry
            for phase in take
            for entry in (dict(kind="call", fn=lambda h: self.clearance_guard(h, blocker)), phase)
        ]
        return (
            ([] if blocker in h.attached else guarded_take)
            + bowl_place(
                s,
                blocker,
                drop,
                support_z=surface_top if s.items[blocker]["kind"] in ("sauce", "support") else None,
                orientation=self._clear_rotation,
            )
            + [
                dict(
                    kind="hold",
                    name="settle cleared object",
                    activity="wait",
                    wait_reason="released_object_settling",
                    until=lambda h: placement().satisfied is True,
                    timeout=3.0,
                    required=True,
                    timeout_error="cleared object did not reach its supported temporary place",
                ),
                dict(kind="call", fn=parked),
                self.guard(),
            ]
        )

    def retry(self, h, reason, now):
        """Retry only local grasp/arrival failures; shared ownership stays gated."""
        from cooke.human.human_skills import SkillError

        if self.progress is None or self.progress.status == "exhausted":
            return False
        local = any(
            text in reason
            for text in (
                "unreachable",
                "did not hold",
                "actual hand",
                "arrival timeout",
                "did not reach",
                "no progress",
                "is not held",
                "is not resting on its support",
            )
        )
        if not local:
            return False
        if self.no_longer_needed(h):
            h.failed = h.blocked_reason = None
            h.state, h.next_ask = "idle", now
            h._execution_paused = False
            return True
        if self.moving_blocker:
            if self.available(self.moving_blocker) or (h.attached and self.moving_blocker not in h.attached):
                return False
            if self.moving_blocker not in h.attached:
                if not self.progress.begin("clear_obstruction", reason, retry=True):
                    return False
                self.log("recheck_obstruction", item=self.moving_blocker, reason=reason)
                self.moving_blocker = None
                self.info.pop("recovery_item", None)
                h.sync_pose()
                h.queue = [self.guard()] + self._clear_tail
                h.failed = h.blocked_reason = None
                h.state, h.next_ask = "idle", now
                h._execution_paused = False
                return True
            action = "clear_obstruction"
        else:
            evaluate = getattr(self.scene.engine, "task_evaluation", None)
            evaluation = evaluate(self.task, self.info) if evaluate else None
            completed = bool(evaluation and evaluation.satisfied is True)
            if completed and not h.attached:
                action = "return_empty_hands"
            elif (
                not h.attached
                and self.item in self.assembly_items()
                and evaluation is not None
                and skill_contract(self.task).settling_applies(evaluation)
            ):
                action = "await_settling"
            elif self.available(self.item):
                return False
            elif self.item in h.attached:
                if self.make_held_phases is None:
                    return False
                action = "realign_held_item"
            elif not h.attached:
                action = "reobserve_and_regrasp" if self.item else "retry_interaction"
            else:
                return False
        if not self.progress.begin(action, reason, retry=True):
            return False
        self.log(action, reason=reason, attempt=self.progress.attempts)
        h.sync_pose()
        h.precise_motion = True
        try:
            if action == "clear_obstruction":
                blocker = self.moving_blocker
                if blocker not in h.attached:
                    h.grab_points.pop(blocker, None)
                    h.natural.bowl_grasps.clear()
                phases = self.clear_phases(h, blocker, self._clear_xy) + self._clear_tail
            elif action == "return_empty_hands":
                phases = []
            elif action == "await_settling":
                phases = [
                    dict(
                        kind="hold",
                        name="wait for released object stability",
                        activity="wait",
                        until=lambda h: self.scene.engine.task_evaluation(self.task, self.info).satisfied is True,
                        timeout=skill_contract(self.task).settle_s,
                    )
                ]
            elif action == "realign_held_item":
                from .floor_motion import floor_upright_phases

                phases = floor_upright_phases(h, self.item) + self.make_held_phases()
            else:
                h.grab_points.pop(self.item, None)
                h.natural.bowl_grasps.clear()
                h.wrist_rotation = {"l": None, "r": None}
                h.extra_rot = {"l": None, "r": None}
                phases = [self.guard()] + self.make_phases()
                if self.info.get("defer_destination"):
                    self.info.update(placing=False, stage="pick")
                    self.info.pop("phase_evaluation", None)
                    self.info.pop("placement_wait_reason", None)
        except SkillError as exc:
            self.progress.finish("failed", str(exc))
            self.log("needs_help", reason=str(exc))
            return False
        h.queue = phases
        h.failed = h.blocked_reason = None
        h.tries, h.state, h.next_ask = 0, "idle", now
        h._execution_paused = False
        target = self.moving_blocker or self.item
        h.allowed = {target} if target else set()
        return True
