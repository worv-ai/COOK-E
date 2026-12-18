"""Flat-board goal revision 2: physical bases, never hidden XY anchors.

Slot numbers remain bounded trace/claim handles. Their association is by actual
bottom-cracker identity, not a numerical nearest-anchor acceptance rule. Authored
positions remain Human choices for starting an empty assembly.
"""


import numpy as np
from scipy.spatial import ConvexHull

GOAL_VERSION = "smores-free-board"
ROLES = ("bottom", "chocolate", "skewer", "top")
START_FOOTPRINT_MARGIN_M = .004
START_FOOTPRINT_HEIGHT_M = .06
LAYER_PARTNER_BELOW_M = .02
LAYER_PARTNER_HAND_MARGIN_M = .03
LAYER_PARTNER_HAND_HEIGHT_M = .12
RECOVERY_SETTLED_SPEED_M_S = .05


def polygon_overlap(a, b):
    """Positive material footprint intersection; mere boundary touch is allowed."""
    for poly in (a, b):
        for edge in np.roll(poly, -1, axis=0) - poly:
            normal = np.array([-edge[1], edge[0]])
            normal /= np.linalg.norm(normal)
            pa, pb = a @ normal, b @ normal
            if min(pa.max(), pb.max()) - max(pa.min(), pb.min()) <= 1e-6:
                return False
    return True


def polygon_near(a, b, margin):
    """Convex footprints closer than ``margin`` (separating-axis gap below margin)."""
    for poly in (a, b):
        for edge in np.roll(poly, -1, axis=0) - poly:
            normal = np.array([-edge[1], edge[0]])
            normal /= np.linalg.norm(normal)
            pa, pb = a @ normal, b @ normal
            if min(pa.max(), pb.max()) - max(pa.min(), pb.min()) <= -margin:
                return False
    return True


class FreeBoardRuntime:
    goal_version = GOAL_VERSION

    def food_polygon(self, name):
        size = (self.materials[name]["size_xyz_m"] if name in self.materials
                else self.resolved["marshmallow"]["size_m"])
        from .material_shape import footprint_points
        points = footprint_points(self.model, self.data, self.body(name), size, self.pos(name))
        xy = points[:, :2]
        return xy[ConvexHull(xy).vertices]

    def on_board(self, name):
        """Food footprint inside the real board; no rod containment requirement."""
        geom = self.model.geom(self.prefix + self.support.floor_name).id
        rotation = self.data.geom_xmat[geom].reshape(3, 3)
        points = self.food_polygon(name)
        local = (points - self.data.geom_xpos[geom, :2]) @ rotation[:2, :2]
        return bool(np.all(np.abs(local) <= self.model.geom_size[geom, :2] + 1e-6))

    def slot_location_valid(self, slot, name):
        return self.on_board(name)

    def _physical_stacks(self, held):
        key = (float(self.data.time), self.data.qpos.tobytes(), self.data.eq_active.tobytes(),
               tuple(sorted(held)), tuple(self.item_outcome(k) for k in self.items))
        if self._cache.get("free_board_key") == key:
            return self._cache["free_board_stacks"]
        floor = self.support.bottom_support(1)
        crackers = sorted(n for n, src in self.materials.items() if src["kind"] == "cracker")
        chocolates = sorted(n for n, src in self.materials.items() if src["kind"] == "chocolate")
        neighbours = set()
        for contact in self.data.contact[:self.data.ncon]:
            if contact.dist <= .008:
                pair = tuple(sorted((int(self.model.geom_bodyid[contact.geom1]), int(self.model.geom_bodyid[contact.geom2]))))
                neighbours.add(pair)

        def placed_on(name, support):
            bodies = {int(self.model.geom_bodyid[g]) for g in self.support.support_geoms(self, support)}
            body = self.body(name)
            return any(tuple(sorted((body, other))) in neighbours for other in bodies) and self.placed(name, support, held)["satisfied"]
        bottoms = [n for n in crackers if self.on_board(n) and placed_on(n, floor)]
        out = {}
        for bottom in bottoms:
            layers = ([n for n in chocolates if placed_on(n, bottom)]
                      if self.chocolate_enabled else [None])
            choices = []
            for chocolate in layers or [None]:
                base = chocolate if self.chocolate_enabled else bottom
                rods = [k for k, it in sorted(self.items.items()) if base
                        and placed_on(it["marshmallow"], base)]
                for rod in rods or [None]:
                    tops = [n for n in crackers if n != bottom and rod and getattr(self, "top_cracker_enabled", True)
                            and placed_on(n, self.items[rod]["marshmallow"])]
                    for top in tops or [None]:
                        choices.append(dict(bottom=bottom, chocolate=chocolate, skewer=rod, top=top))
            out[bottom] = max(choices, key=lambda entry: (
                self.sandwich_facts(1, held, entry)["satisfied"],
                sum(v is not None for v in entry.values()),
                tuple(str(entry[k] or "") for k in ROLES)))
        self._cache.update(free_board_key=key, free_board_stacks=out)
        return out

    def _observed_slots(self, held):
        stacks = self._physical_stacks(held)
        previous = getattr(self, "_base_slots", {})
        assigned, used = {}, set()
        for actor in self.actors:
            current = actor.get("current") or {}
            binding = current.get("binding") or {}
            bottom = binding.get("material") if current.get("task") == "PlaceBottomCracker" else None
            if bottom in stacks and bottom not in used:
                assigned[int(binding["plate"])] = stacks[bottom]
                used.add(bottom)
        for slot in self.sandwiches:
            bottom = self.sandwiches[slot].get("bottom")
            if bottom in stacks and bottom not in used and slot not in assigned:
                assigned[slot] = stacks[bottom]
                used.add(bottom)
        for bottom, slot in sorted(previous.items()):
            if bottom in stacks and bottom not in used and slot not in assigned:
                assigned[slot] = stacks[bottom]
                used.add(bottom)
        free = [slot for slot in self.sandwiches if slot not in assigned
                and not self.claims.owners(f"assembly/{slot}")]
        for bottom in sorted(set(stacks) - used):
            slot = free.pop(0) if free else max([*self.sandwiches, *assigned]) + 1
            assigned[slot] = stacks[bottom]
        self._base_slots = {entry["bottom"]: slot for slot, entry in assigned.items()}
        return {slot: assigned.get(slot, dict.fromkeys(ROLES)) for slot in sorted(set(self.sandwiches) | set(assigned))}

    def discover_slot(self, slot, attached):
        return dict(self._observed_slots(attached)[slot])

    def sandwich_facts(self, slot, attached=None, entry=None):
        held = self.attached() if attached is None else attached
        entry = self.sandwiches[slot] if entry is None else entry
        out = super().sandwich_facts(slot, held, entry)
        food = [entry[k] for k in ("bottom", "chocolate", "top") if entry[k]]
        if entry["skewer"]:
            food.append(self.items[entry["skewer"]]["marshmallow"])
        checks = out["checks"]
        checks["food_on_board"] = bool(food) and all(self.on_board(n) for n in food)
        checks["distinct_layers"] = len(food) == len(set(food))
        bodies = {self.body(n) for n in food}
        checks["no_food_penetration"] = not any(
            c.dist < -.003 and self.model.geom_bodyid[c.geom1] != self.model.geom_bodyid[c.geom2]
            and int(self.model.geom_bodyid[c.geom1]) in bodies and int(self.model.geom_bodyid[c.geom2]) in bodies
            for c in self.data.contact[:self.data.ncon])
        out["satisfied"] = all(checks.values())
        out["goal_version"] = self.goal_version
        return out

    def goal(self, attached=None):
        held = self.attached() if attached is None else attached
        entries = self._observed_slots(held)
        slots = {slot: self.sandwich_facts(slot, held, entry) for slot, entry in entries.items()}
        valid = [slot for slot, facts in slots.items() if facts["satisfied"]]
        conflict = set()
        for i, a in enumerate(valid):
            ea = entries[a]
            fa = [ea[k] for k in ("bottom", "chocolate", "top") if ea[k]]
            fa.append(self.items[ea["skewer"]]["marshmallow"])
            for b in valid[i+1:]:
                eb = entries[b]
                fb = [eb[k] for k in ("bottom", "chocolate", "top") if eb[k]]
                fb.append(self.items[eb["skewer"]]["marshmallow"])
                if set(fa) & set(fb) or ea["skewer"] == eb["skewer"] or any(
                        polygon_overlap(self.food_polygon(x), self.food_polygon(y)) for x in fa for y in fb):
                    conflict.update((a, b))
        for slot, facts in slots.items():
            facts["checks"]["no_stack_overlap"] = slot not in conflict
            facts["satisfied"] = bool(facts["satisfied"] and slot not in conflict)
        completed = sum(f["satisfied"] for f in slots.values())
        return dict(satisfied=completed >= self.N, completed=completed, N=self.N, slots=slots,
                    distinct_objects=not conflict, goal_version=self.goal_version,
                    binding_source="native board support chains; base identity slots; no XY anchors or atomic success")

    def reconcile_slots(self, now, attached=None):
        held = self.attached() if attached is None else attached
        observed = self._observed_slots(held)
        for slot, actual in observed.items():
            if slot not in self.sandwiches:
                continue
            if self.claims.owners(f"assembly/{slot}"):
                continue
            self.sandwiches[slot].update(actual)
        self.material_used = {entry[role] for entry in [*self.sandwiches.values(), *observed.values()]
                              for role in ("bottom", "chocolate", "top") if entry[role]}
        for slot, entry in self.sandwiches.items():
            if entry["skewer"]:
                self.items[entry["skewer"]].update(phase="assembled", plate=slot)

    def materials_feasible(self):
        if self.goal()["satisfied"]:
            return True, dict(reason="native target already present; preserve success hold")
        return super().materials_feasible()

    def start_blockers(self, position, ignore=()):
        """Released food whose footprint overlaps the authored bottom-cracker footprint at ``position``."""
        s = self.assembly_slots[int(position)]
        centre = np.asarray(self.world(s["bottom_cracker_xyz_m"]), float)
        size = np.asarray(self.resolved["food"]["cracker_size_xyz_m"], float)
        half = size[:2] / 2 + START_FOOTPRINT_MARGIN_M
        square = centre[:2] + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half
        held = set(self.attached()) | set(getattr(self, "external_held", ()) or ()) | set(ignore)
        food = [(n, n) for n in self.materials] + [(it["marshmallow"], it["skewer"]) for it in self.items.values()]
        out = []
        for name, holder in food:
            if {name, holder} & held or float(self.pos(name)[2]) > centre[2] + START_FOOTPRINT_HEIGHT_M:
                continue
            if polygon_overlap(square, self.food_polygon(name)):
                out.append(name)
        return sorted(out)

    def empty_start_positions(self):
        """{empty handle: authored position index}; deterministic from physical state and in-flight bindings."""
        inflight = {}
        for actor in getattr(self, "actors", ()) or ():
            current = actor.get("current") or {}
            binding = current.get("binding") or current.get("info") or {}
            if current.get("task") == "PlaceBottomCracker" and binding.get("plate") is not None:
                inflight[int(binding["plate"])] = binding.get("material")
        empty = [s for s in sorted(self.sandwiches)
                 if not self.sandwiches[s].get("bottom") and not self.sandwiches[s].get("skewer")]
        key = (float(self.data.time), self.data.qpos.tobytes(), tuple(sorted(self.attached())),
               tuple(sorted(getattr(self, "external_held", ()) or ())), tuple(sorted(inflight.items())), tuple(empty))
        cache = getattr(self, "_cache", None)
        if cache is not None and cache.get("empty_start_key") == key:
            return cache["empty_start"]
        mapping, used = {}, set()
        for slot in empty:
            if not self.start_blockers(slot, {inflight.get(slot)} - {None}):
                mapping[slot] = slot
                used.add(slot)
        for slot in empty:
            if slot in mapping:
                continue
            for position in sorted(self.assembly_slots):
                if position in used or position not in self.sandwiches:
                    continue
                if not self.start_blockers(position, {inflight.get(slot)} - {None}):
                    mapping[slot] = position
                    used.add(position)
                    break
            else:
                mapping[slot] = slot
        if cache is not None:
            cache.update(empty_start_key=key, empty_start=mapping)
        return mapping

    def empty_start_blockers(self, slot, ignore=()):
        """Food occupying the start an empty handle would use; [] when it can start."""
        position = self.empty_start_positions().get(int(slot), int(slot))
        return self.start_blockers(position, ignore)

    def layer_partner_blockers(self, slot, side):
        """Partner food / partner-held food / Robot geometry at the started base of ``slot``; [] when free."""
        entry = self.sandwiches[int(slot)]
        bottom = entry.get("bottom")
        if not bottom:
            return []
        chain = [entry[r] for r in ("bottom", "chocolate", "top") if entry.get(r)]
        rod = entry.get("skewer")
        if rod:
            chain += [self.items[rod]["marshmallow"], self.items[rod]["skewer"]]
        receiving = self.items[rod]["marshmallow"] if rod else (entry.get("chocolate") or bottom)
        footprint = self.food_polygon(bottom)
        low = float(self.pos(bottom)[2]) - LAYER_PARTNER_BELOW_M
        high = float(self.pos(receiving)[2]) + START_FOOTPRINT_HEIGHT_M
        partner_held = set(getattr(self, "external_held", ()) or ())
        own_held = set(self.attached()) - partner_held
        food = [(n, n, self.materials[n].get("source_side")) for n in self.materials]
        food += [(it["marshmallow"], it["skewer"], it.get("side")) for it in self.items.values()]
        out = []
        for name, holder, owner in food:
            if name in chain or {name, holder} & own_held:
                continue
            carried = bool({name, holder} & partner_held)
            if not carried and (owner is None or owner == side):
                continue
            z = float(self.pos(name)[2])
            if not low <= z <= high + (LAYER_PARTNER_HAND_HEIGHT_M if carried else 0.):
                continue
            shape = self.food_polygon(name)
            if (polygon_near(footprint, shape, START_FOOTPRINT_MARGIN_M) if carried
                    else polygon_overlap(footprint, shape)):
                out.append(("partner-held " if carried else "partner ") + name)
        if self.robot_hand_at_base(int(slot)):
            out.append("Robot hand")
        return sorted(out)

    def _layer_window(self, slot):
        """(footprint, low, high) in which Robot geometry is at the started base of ``slot``; None if not started."""
        entry = self.sandwiches[int(slot)]
        bottom = entry.get("bottom")
        if not bottom:
            return None
        rod = entry.get("skewer")
        receiving = self.items[rod]["marshmallow"] if rod else (entry.get("chocolate") or bottom)
        return (self.food_polygon(bottom), float(self.pos(bottom)[2]) - LAYER_PARTNER_BELOW_M,
                float(self.pos(receiving)[2]) + START_FOOTPRINT_HEIGHT_M + LAYER_PARTNER_HAND_HEIGHT_M)

    def robot_hand_at_base(self, slot):
        """Is a Robot arm working at this started base?

        An arm whose geometry is near several started bases (bases 6-10 cm
        apart on one board: the open fingers or the forearm reach over the
        neighbour) counts only at the one nearest to its hand, the centre of
        its most distal collidable geoms. The arm-to-base test itself is
        ``robot_geometry_at``'s margin box, unchanged.
        """
        window = self._layer_window(slot)
        if window is None:
            return False
        arms = self.robot_arms_near(*window)
        if not arms:
            return False
        windows = {int(s): self._layer_window(s) for s in sorted(self.sandwiches)}
        windows = {s: w for s, w in windows.items() if w is not None}
        for arm in sorted(arms):
            hand = self.robot_hand_point(arm)
            near = [s for s, w in windows.items() if arm in self.robot_arms_near(*w)]
            best = min(near, key=lambda s: (float(np.linalg.norm(np.asarray(windows[s][0], float).mean(0)
                                                                 - hand[:2])), s))
            if best == int(slot):
                return True
        return False

    def robot_geometry_at(self, footprint, low, high):
        """Collidable Robot geometry (``yam_*`` body tree) within LAYER_PARTNER_HAND_MARGIN_M of the
        footprint's xy box and between ``low`` and ``high`` in z (a Robot hand placing, holding or picking there)."""
        return bool(self.robot_arms_near(footprint, low, high))

    def _robot_arm_geoms(self):
        """Collidable Robot geoms, their arm (topmost ``yam_*`` body) and depth below it; per model, cached."""
        from .obstruction_adapter import worktop_geom_classes
        model = self.model
        key = (id(model), int(model.ngeom), int(model.nbody), self.prefix)
        cached = getattr(self, "_robot_arm_geom_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        robot = worktop_geom_classes(model, self.prefix)["robot"]
        collidable = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        ids = np.flatnonzero(robot & collidable)
        arm, depth = np.zeros(len(ids), int), np.zeros(len(ids), int)
        for k, g in enumerate(ids):
            body, steps = int(model.geom_bodyid[g]), 0
            while True:
                parent = int(model.body_parentid[body])
                if not parent or not (model.body(parent).name or "").startswith("yam_"):
                    break
                body, steps = parent, steps + 1
            arm[k], depth[k] = body, steps
        value = (ids, arm, depth)
        self._robot_arm_geom_cache = (key, value)
        return value

    def robot_arms_near(self, footprint, low, high):
        """Robot arms with collidable geometry in the margin box (see ``robot_geometry_at``). None when the Robot's
        nearness does not refuse a Human job (smores.repair.robot_nearness_refuses: the H-R model person; the shared
        motion guard pauses him near the Robot's body instead): every "Robot hand is at / over / along" wait and
        the started-base withholding read this."""
        if not getattr(self, "robot_nearness_refusals", True):
            return set()
        ids, arm, _ = self._robot_arm_geoms()
        if not len(ids):
            return set()
        rot = self.data.geom_xmat[ids].reshape(-1, 3, 3)
        centre = self.data.geom_xpos[ids] + np.einsum("nij,nj->ni", rot, self.model.geom_aabb[ids, :3])
        extent = np.einsum("nij,nj->ni", np.abs(rot), self.model.geom_aabb[ids, 3:])
        lo, hi = centre - extent, centre + extent
        f_lo = np.asarray(footprint).min(0) - LAYER_PARTNER_HAND_MARGIN_M
        f_hi = np.asarray(footprint).max(0) + LAYER_PARTNER_HAND_MARGIN_M
        near = (np.all((hi[:, :2] >= f_lo) & (lo[:, :2] <= f_hi), axis=1) & (hi[:, 2] >= low) & (lo[:, 2] <= high))
        return {int(a) for a in arm[near]}

    def robot_hand_point(self, arm):
        """Centre of the arm's most distal collidable geoms (YAM: both finger tips)."""
        ids, arms, depth = self._robot_arm_geoms()
        mine = arms == int(arm)
        tips = ids[mine & (depth == depth[mine].max())]
        rot = self.data.geom_xmat[tips].reshape(-1, 3, 3)
        centre = self.data.geom_xpos[tips] + np.einsum("nij,nj->ni", rot, self.model.geom_aabb[tips, :3])
        return centre.mean(0)

    def recovery_wait_reason(self, name):
        """Why a released food piece is not offered for recovery yet; None when it may be taken."""
        if name not in self.materials:
            return None
        z = float(self.pos(name)[2])
        if self.robot_geometry_at(self.food_polygon(name), z - LAYER_PARTNER_BELOW_M, z + LAYER_PARTNER_HAND_HEIGHT_M):
            return "Robot hand is at this food: wait until the Robot has moved away"
        speed = getattr(self, "speed", None)
        if speed is not None and float(speed(name)) >= RECOVERY_SETTLED_SPEED_M_S:
            return "food is still moving: wait until it has settled"
        return None

