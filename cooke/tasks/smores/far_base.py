"""Human assists for a base the partner left out of the Human's reach on the shared plating board.

An H+R run (171.6-178.1 s, old dish layout; ingredient-mat keeps the same board and lanes): a Robot base
(robot_cracker_bottom_03) rested 7.6 cm toward the Robot from the slot line. The Human's PlaceChocolate there was
refused before motion: "left hand pose unreachable (the body ends 6.0 cm from the target)". This applies only when the normal reach fails and only for a layer placed on a base on the shared board:

1. Extended reach (``board_reach`` command tag, read by SmoresMotionController.far_board_reach): an in-air carry via
   point is planned again with a looser arrival (``reach_via_tolerance_m``) and its level wrist turn a soft
   preference, then shortened toward the hand by the reported miss (a lower lift), both at the ordinary lean, then
   with the deeper ``reach_lean_deg``; the final placement keeps its tolerance and hard wrist turn and is planned
   again with the deeper lean only.
   Native trunk, foot, fixture and payload checks are unchanged, so no body-table interpenetration is admitted.
2. Base pull (``far_base_pull`` phase key, read by checked_steps): still refused for distance, the Human's free hand
   reaches the near edge of the base and pulls the whole stack (bottom, chocolate and an assembled rod/marshmallow)
   along the board toward itself: to the slot line, else the nearest free authored position, else the shortest
   free move that covers the reported shortfall. The stack is one rigid unit (exact relative poses, constant
   height) that follows the hand's measured progress along the pull; nothing else is moved. Then the refused
   segment is admitted again from the actual world.

Strict throughout: no pull while the Robot is at any stack piece or along the pull (Robot geometry, Robot contact,
Robot-held, claims; ``recovery_wait_reason``/``robot_geometry_at``/``partner_conflict``), while a piece moves, or for a
base off the board; the moved footprint stays on the board and clear of every other food piece and of any start
footprint an in-flight PlaceBottomCracker uses. A Robot arriving during the pull stops it (the stack is released to
physics) and the task fails for an ordinary later retry. Goal predicates are unchanged; no goal credit.
"""
import re
from itertools import count

import mujoco
import numpy as np

from cooke.human.human_skills import SkillError, to_point

DEFAULTS = dict(
    reach_enabled=True,
    reach_lean_deg=34.0,
    reach_via_tolerance_m=0.08,
    reach_max_extra_m=0.10,
    pull_enabled=True,
    pull_max_m=0.15,
    pull_cover_margin_m=0.015,
    pull_clear_margin_m=0.006,
    pull_board_margin_m=0.004,
    pull_touch_inset_m=0.012,
    pull_touch_above_m=0.006,
    pull_approach_above_m=0.06,
    pull_speed_m_s=0.15,
    pull_settle_s=1.0,
    overhang_pull_enabled=True,
    overhang_margin_m=0.005,
    inhand_level_enabled=True,
    inhand_level_min_deg=2.0,
    inhand_level_max_deg=30.0,
    inhand_level_speed_deg_s=60.0,
    inhand_level_clearance_m=0.004,
)
_TOKENS = count()


def far_base_config(runtime):
    cfg = dict(DEFAULTS)
    cfg.update((runtime.package["runtime"].get("human_far_base") or {}))
    return cfg


def tag_material_phases(skills, task, binding, phases):
    """Tag the carry/lowering of a layer placed on a base on the shared board (PlaceChocolate, PlaceTopCracker)."""
    if task not in ("PlaceChocolate", "PlaceTopCracker"):
        return phases
    rt = skills.runtime
    cfg = far_base_config(rt)
    kinds = {"carry ingredient above shared assembly": True, "lower ingredient onto measured receiving support": False}
    info = dict(plate=int(binding["plate"]), task=task, material=binding.get("material"),
                actor=str(binding.get("actor", "0")))
    out = []
    overhang_check, level_check = task == "PlaceChocolate", True
    for phase in phases:
        via = kinds.get(phase.get("name"))
        if via is None or phase.get("kind") != "steps":
            out.append(phase)
            continue
        if level_check and via:
            out.append(inhand_level(skills, task, binding))
            level_check = False
        if overhang_check and via:
            out.append(pre_layer_pull(skills, task, binding.get("item"), binding))
            overhang_check = False
        phase = dict(phase)
        if cfg["reach_enabled"]:
            tag = dict(via=via, lean_deg=float(cfg["reach_lean_deg"]),
                       via_tolerance_m=float(cfg["reach_via_tolerance_m"]),
                       max_extra_m=float(cfg["reach_max_extra_m"]))
            phase["steps"] = [board_reach_step(step, tag) for step in phase["steps"]]
        if cfg["pull_enabled"]:
            phase["far_base_pull"] = info
        out.append(phase)
    return out


def inhand_level(skills, task, binding):
    """Call phase: settle a tilted held flat piece level in the fingers before it is carried to a base.

    Far-base fixture (from that run at 171.6 s): after TakeOffSmoresLayer the Robot chocolate was held
    11.2 deg off level (it was grasped where it lay tilted on its base). PlaceChocolate keeps the held
    heading but asks for a level piece, so the wrist had to turn by that tilt as well, and the lowering was
    refused ("body ends 12.3 cm from the target") even after the base pull. Policy: a
    subtle regrasp/orientation correction. The piece pivots about the pinch point in the fingers to the
    level pose with the same heading, at most inhand_level_max_deg, at inhand_level_speed_deg_s (a person
    re-seating a cracker in the fingers), only in free air: no geometry other than the Human's own body
    within the pivot sweep + inhand_level_clearance_m (Robot, fixtures, food and heater all count). Only the
    attachment transform changes; the native release, support and goal checks are unchanged; no credit.
    """
    rt = skills.runtime

    def call(h):
        cfg = far_base_config(rt)
        name = binding.get("material")
        if not cfg.get("inhand_level_enabled", True) or name not in h.attached or name not in rt.materials:
            return
        hand, rel_p, rel_R = h.attached[name]
        start_R = skills.rotation(name).copy()
        target_R = getattr(skills, "level_keep_face", skills.level_of)(start_R)
        delta = target_R @ start_R.T
        angle = float(np.degrees(np.arccos(np.clip((np.trace(delta) - 1.) / 2., -1., 1.))))
        row = dict(kind="human_inhand_level", actor=str(binding.get("actor", "0")), t=float(rt.data.time), task=task,
                   item=name, hand=hand, tilt_deg=angle, goal_credit=False,
                   scope="attachment transform only; release/support/goal checks unchanged")
        if angle < float(cfg.get("inhand_level_min_deg", 2.)):
            return
        if angle > float(cfg.get("inhand_level_max_deg", 30.)):
            rt.events.append(dict(row, kind="human_inhand_level_declined", reason="tilt beyond inhand_level_max_deg"))
            return
        wrist_p, wrist_R = h._hand_pose(hand)
        pivot = np.asarray(h.measured_pinch(hand), float)
        model, data = rt.model, rt.data
        body = rt.body(name)
        own = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == body
               and (model.geom_contype[g] or model.geom_conaffinity[g])]
        reach = max(float(np.linalg.norm(data.geom_xpos[g] - pivot)) + float(np.linalg.norm(model.geom_aabb[g, 3:]))
                    for g in own)
        need = reach * np.radians(angle) + float(cfg.get("inhand_level_clearance_m", .004))
        human = set()
        for g in range(model.ngeom):
            b = int(model.geom_bodyid[g])
            while b and (model.body(b).name or "") != "base":
                b = int(model.body_parentid[b])
            if b:
                human.add(g)
        held = {g for other in h.attached for g in range(model.ngeom) if int(model.geom_bodyid[g]) == rt.body(other)}
        collidable = np.flatnonzero((model.geom_contype != 0) | (model.geom_conaffinity != 0))
        for g in collidable:
            g = int(g)
            if g in human or g in held:
                continue
            gap = min(float(mujoco.mj_geomDistance(model, data, mine, g, need + .01, None)) for mine in own)
            if gap < need:
                rt.events.append(dict(row, kind="human_inhand_level_declined", reason="not in free air",
                                      nearest_geom=model.geom(g).name or str(g), gap_m=gap, needed_m=need))
                return
        w_delta = wrist_R.T @ delta @ wrist_R
        pivot_rel = wrist_R.T @ (pivot - wrist_p)
        duration = max(.25, angle / float(cfg.get("inhand_level_speed_deg_s", 60.)))
        from scipy.spatial.transform import Rotation, Slerp
        slerp = Slerp([0., 1.], Rotation.from_matrix([np.eye(3), w_delta]))
        state = dict(t0=None)

        def settle(driver):
            now = float(data.time)
            if state["t0"] is None:
                state["t0"] = now
            if name not in driver.attached or driver.attached[name][0] != hand:
                raise SkillError("in-hand levelling lost the grasp of " + name)
            f = float(np.clip((now - state["t0"]) / duration, 0., 1.))
            turn = slerp([f]).as_matrix()[0]
            driver.attached[name] = (hand, pivot_rel + turn @ (np.asarray(rel_p) - pivot_rel), turn @ np.asarray(rel_R))
            if f >= 1.:
                rt.events.append(dict(row, duration_s=now - state["t0"], pivot_world=pivot.tolist(),
                                      final_tilt_deg=float(np.degrees(np.arccos(np.clip(
                                          max(abs(skills.rotation(name)[2, k]) for k in range(3)), -1., 1.))))))
                return True
            return False

        h.queue[:0] = [dict(kind="hold", name="settle the held piece level in the fingers", activity="place",
                            until=settle, timeout=duration + .5)]

    return skills.call(call)


def board_reach_step(step, tag):
    def tagged(h):
        out = step(h)
        if out:
            for axes in out.values():
                if any(k in axes for k in ("x", "y", "z")):
                    axes["board_reach"] = dict(tag)
        return out
    return tagged


def strip_board_reach(by_hand):
    """(commands without the tag, {side: tag})."""
    tags = {side: axes["board_reach"] for side, axes in by_hand.items() if isinstance(axes, dict) and "board_reach" in axes}
    if not tags:
        return by_hand, {}
    return {side: {k: v for k, v in axes.items() if k != "board_reach"} for side, axes in by_hand.items()}, tags


def relaxed_commands(by_hand, tags):
    out = {side: dict(axes) for side, axes in by_hand.items()}
    for side, tag in tags.items():
        if tag.get("via") and side in out and "clearance" not in out[side]:
            accuracy = dict(out[side].get("accuracy") or {})
            accuracy["position_m"] = max(float(accuracy.get("position_m", 0.)), float(tag["via_tolerance_m"]))
            out[side]["accuracy"] = accuracy
    return out


def shortened_via(by_hand, tags, pinch, miss, extra=0.01):
    """Via points moved back toward the hand's current pinch (same frame) by the reported miss + ``extra``."""
    out = {side: dict(axes) for side, axes in by_hand.items()}
    for side, tag in tags.items():
        axes = out.get(side)
        if not tag.get("via") or axes is None or not all(k in axes for k in ("x", "y", "z")):
            continue
        target = np.array([axes["x"], axes["y"], axes["z"]], float)
        delta = target - np.asarray(pinch[side], float)
        length = float(np.linalg.norm(delta))
        if length < 1e-6:
            continue
        target = target - delta / length * min(float(miss) + extra, length)
        axes.update(x=float(target[0]), y=float(target[1]), z=float(target[2]))
    return out


def reach_miss_m(texts):
    """Largest 'ends X cm from the target' distance in refusal texts (metres), None when not a distance refusal."""
    found = [float(m) / 100. for text in texts for m in re.findall(r"ends ([0-9.]+) cm from the target", str(text))]
    return max(found) if found else None


def distance_refusal(texts):
    joined = " ".join(map(str, texts))
    return "unreachable" in joined and ("cm from the target" in joined or "trunk bent" in joined)


def _polygon_overlap(a, b, margin):
    from .free_board import polygon_near
    return polygon_near(a, b, margin) if margin > 0 else _strict(a, b)


def _strict(a, b):
    from .free_board import polygon_overlap
    return polygon_overlap(a, b)


def hull(points):
    from scipy.spatial import ConvexHull
    pts = np.asarray(points, float)[:, :2]
    return pts[ConvexHull(pts).vertices]


def slot_line(rt):
    """(point, unit direction) of the authored bottom-cracker positions (the plating slot line); None for one slot."""
    pts = np.array([rt.world(s["bottom_cracker_xyz_m"])[:2] for _, s in sorted(rt.assembly_slots.items())], float)
    if len(pts) < 2:
        return None
    centre = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - centre)
    return centre, vt[0] / np.linalg.norm(vt[0])


def board_local_excess(rt, centre_xy, radius, margin):
    """World-xy move that brings a square of half-size ``radius`` at ``centre_xy`` ``margin`` inside the board.

    Zero when it already fits; None when the centre itself is off the board. The board is static
    (no joint); its compiled pose is only read, never changed.
    """
    geom = rt.model.geom(rt.prefix + rt.support.floor_name).id
    rotation = rt.data.geom_xmat[geom].reshape(3, 3)[:2, :2]
    half = np.asarray(rt.model.geom_size[geom, :2], float)
    local = (np.asarray(centre_xy, float)[:2] - rt.data.geom_xpos[geom, :2]) @ rotation
    if np.any(np.abs(local) > half + 1e-9):
        return None
    excess = np.abs(local) - (half - float(margin) - float(radius))
    need = np.where(excess > 0., -np.sign(local) * excess, 0.)
    return rotation @ need


def product_radius(rt):
    """Half-size of the finished s'more's footprint: the largest food extent (marshmallow along the rod)."""
    sizes = [rt.resolved["marshmallow"]["size_m"], rt.resolved["food"]["cracker_size_xyz_m"]]
    chocolate = (rt.resolved.get("food") or {}).get("chocolate_size_xyz_m")
    if chocolate is not None:
        sizes.append(chocolate)
    return max(max(float(s[0]), float(s[1])) for s in sizes) / 2.


def product_centre(rt, plate):
    """Where the marshmallow will be mounted: the chocolate centre, else the bottom cracker centre."""
    entry = rt.sandwiches[int(plate)]
    name = entry.get("chocolate") or entry.get("bottom")
    return np.asarray(rt.pos(name), float)[:2]


def product_overhang(rt, plate, margin, item=None):
    """Shortfall (world xy) of the finished s'more's predicted footprint over the board edge, or None."""
    entry = rt.sandwiches[int(plate)]
    if not entry.get("bottom") or entry.get("skewer") not in (None, item):
        return None
    need = board_local_excess(rt, product_centre(rt, plate), product_radius(rt), margin)
    if need is None or float(np.linalg.norm(need)) < 1e-6:
        return None
    return need


def pre_layer_pull(skills, task, item, binding):
    """Call phase: before AssembleSkewer / PlaceChocolate, pull a base whose finished s'more would overhang.

    In an H+R run, Robot bases rest ~6-7 cm toward the Robot from the slot line (base 1 at
    x 0.670, base 3 at 0.661; board x 0.50-0.70). The marshmallow is mounted at the chocolate centre, 55 mm
    along the rod, so the finished s'more fails food_on_board / slot_xy at the edge. When the predicted
    footprint (half product_radius, plus overhang_margin_m for placement error) leaves the board, the free hand
    pulls the base stack inward first (FarBasePull, overhang mode): onto the slot line, else the nearest free
    authored position, else the shortest inward move. Same guards as the reach pull (Robot at / holding /
    contacting / claiming a piece or along the path, moving food, other food, board-only); the board is static
    and never moved. Declined or refused once for a base pose, the layer is placed as before (no loop). The goal
    predicates are unchanged; no goal credit.
    """
    rt = skills.runtime

    def call(h):
        cfg = far_base_config(rt)
        if not (cfg["pull_enabled"] and cfg.get("overhang_pull_enabled", True)):
            return
        plate = int(binding["plate"])
        entry = rt.sandwiches.get(plate) or {}
        if not entry.get("bottom"):
            return
        margin = float(cfg.get("overhang_margin_m", .005))
        need = product_overhang(rt, plate, margin, item)
        key = (plate, entry["bottom"], tuple(np.round(rt.pos(entry["bottom"])[:2], 3)))
        tried = rt.__dict__.setdefault("_far_base_overhang_tried", set())
        rt.events.append(dict(kind="human_far_base_overhang_check", t=float(rt.data.time), actor=str(binding.get("actor", "0")),
                              task=task, plate=plate, product_centre=product_centre(rt, plate).tolist(),
                              product_radius_m=product_radius(rt), margin_m=margin,
                              shortfall_m=None if need is None else need.tolist(), tried=key in tried, goal_credit=False))
        if need is None or key in tried:
            return
        tried.add(key)
        from .obstruction_adapter import SmoresObstructionAdapter
        from .recovery_segments import checked_steps
        ocfg = rt.package["runtime"].get("human_obstruction_recovery", {})
        adapter = SmoresObstructionAdapter(skills, task, binding, ocfg)
        info = dict(plate=plate, task=task, material=binding.get("material"), actor=str(binding.get("actor", "0")))
        try:
            pull = FarBasePull(skills, h, adapter, info, [], overhang=(need, margin))
        except SkillError as exc:
            binding.setdefault("far_base_pull_declined", []).append(str(exc))
            return
        h.queue[:0] = pull.phases(lambda phases: checked_steps(
            adapter, phases, original_task=task, original_item=item, allow_fallback=False))

    return skills.call(call)


class FarBasePull:
    """One bounded pull of one base stack; ``phases()`` are inserted before the refused segment is admitted again."""

    def __init__(self, skills, h, adapter, info, failure, *, overhang=None):
        self.skills, self.h, self.adapter, self.info = skills, h, adapter, info
        rt = self.rt = skills.runtime
        self.cfg = far_base_config(rt)
        self.actor = str(info.get("actor", adapter.actor))
        self.failure = list(failure)
        self.overhang = None if overhang is None else (np.asarray(overhang[0], float)[:2], float(overhang[1]))
        self.row = dict(kind="human_far_base_pull", actor=self.actor, t=float(rt.data.time),
                        plate=int(info["plate"]), task=info["task"], trigger=self.failure, goal_credit=False,
                        mode="overhang" if overhang is not None else "reach")
        if self.overhang is not None:
            self.row.update(overhang_shortfall_m=self.overhang[0].tolist(), overhang_margin_m=self.overhang[1])
        if not self.cfg["pull_enabled"]:
            self.decline("disabled")
        if self.overhang is None and not distance_refusal(self.failure):
            self.decline("not a reach-distance refusal")
        entry = rt.sandwiches[int(info["plate"])]
        bottom = entry.get("bottom")
        if not bottom or bottom not in rt.materials:
            self.decline("no physical base for this slot")
        self.food = [entry[r] for r in ("bottom", "chocolate", "top") if entry.get(r)]
        rod = entry.get("skewer")
        if rod and self.overhang is not None and rt.items[rod]["skewer"] in h.attached:
            rod = None
        self.bodies_names = list(self.food)
        if rod:
            self.food.append(rt.items[rod]["marshmallow"])
            self.bodies_names += [rt.items[rod]["marshmallow"], rt.items[rod]["skewer"]]
        self.bottom = bottom
        self.row.update(stack=list(self.bodies_names))
        if self.overhang is not None:
            if board_local_excess(rt, rt.pos(bottom)[:2], 0., 0.) is None:
                self.decline("base centre is not on the shared plating board")
        elif not all(rt.on_board(n) for n in self.food):
            self.decline("base is not on the shared plating board")
        held = set(h.attached) | set(getattr(rt, "external_held", ()) or ())
        if held & set(self.bodies_names):
            self.decline("a stack piece is held")
        self.wait = self.wait_reason()
        if self.wait:
            self.decline("wait: " + self.wait)
        free = [s for s in "lr" if s not in {g[0] for g in h.attached.values()} and h.body.held.get(s) is None]
        if not free:
            self.decline("no free hand")
        centre = rt.pos(bottom)
        self.hand = min(free, key=lambda s: float(np.linalg.norm(h.measured_pinch(s)[:2] - centre[:2])))
        self.miss = (reach_miss_m(self.failure) if self.overhang is None
                     else float(np.linalg.norm(self.overhang[0])))
        self.vector, self.choice = self.destination() if self.overhang is None else self.inward_destination()
        if self.vector is None:
            self.decline("no free destination on the board toward the Human")
        self.row.update(hand=self.hand, reported_shortfall_m=self.miss, vector_m=self.vector.tolist(),
                        distance_m=float(np.linalg.norm(self.vector)), destination=self.choice,
                        start_positions={n: rt.pos(n).tolist() for n in self.bodies_names})

    def decline(self, reason):
        self.rt.events.append(dict(self.row, kind="human_far_base_pull_declined", reason=reason))
        raise SkillError("far base pull declined: " + reason)

    def wait_reason(self, vector=None):
        """Robot/partner at a stack piece or along the pull, or a moving piece; None when clear."""
        rt = self.rt
        from .repair import partner_conflict
        conflict = partner_conflict(rt, self.actor, self.bodies_names)
        if conflict:
            return conflict
        for name in self.food:
            reason = rt.recovery_wait_reason(name)
            if reason:
                return reason
        for name in self.bodies_names:
            if float(rt.speed(name)) >= .05:
                return "food is still moving: wait until it has settled"
        if vector is not None:
            from .free_board import LAYER_PARTNER_BELOW_M, LAYER_PARTNER_HAND_HEIGHT_M
            footprint = self.stack_hull()
            swept = np.vstack([footprint, footprint + np.asarray(vector)[:2]])
            low = float(rt.pos(self.bottom)[2]) - LAYER_PARTNER_BELOW_M
            high = max(float(rt.pos(n)[2]) for n in self.food) + LAYER_PARTNER_HAND_HEIGHT_M
            if rt.robot_geometry_at(swept, low, high):
                return "Robot hand is along the pull: wait until the Robot has moved away"
        return None

    def stack_hull(self):
        return hull(np.vstack([self.rt.food_polygon(n) for n in self.food]))

    def obstacles(self):
        """Footprints the moved stack must stay clear of: other released food at stack height, in-flight starts."""
        rt = self.rt
        low = float(rt.pos(self.bottom)[2]) - .02
        high = max(float(rt.pos(n)[2]) for n in self.food) + .06
        held = set(self.h.attached) | set(getattr(rt, "external_held", ()) or ())
        out = []
        food = [(n, n) for n in rt.materials] + [(it["marshmallow"], it["skewer"]) for it in rt.items.values()]
        for name, holder in food:
            if name in self.bodies_names or {name, holder} & held:
                continue
            if not low <= float(rt.pos(name)[2]) <= high:
                continue
            out.append((name, rt.food_polygon(name)))
        size = np.asarray(rt.resolved["food"]["cracker_size_xyz_m"], float)
        starts = rt.empty_start_positions() if hasattr(rt, "empty_start_positions") else {}
        for actor in rt.actors:
            current = actor.get("current") or {}
            binding = current.get("binding") or current.get("info") or {}
            if current.get("task") != "PlaceBottomCracker" or binding.get("plate") is None:
                continue
            position = starts.get(int(binding["plate"]), int(binding["plate"]))
            centre = np.asarray(rt.world(rt.assembly_slots[int(position)]["bottom_cracker_xyz_m"]), float)
            square = centre[:2] + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * size[:2] / 2
            out.append((f"start of in-flight PlaceBottomCracker s{int(binding['plate']):02d}", square))
        return out

    def free_move(self, vector, obstacles):
        rt = self.rt
        footprint = self.stack_hull()
        geom = rt.model.geom(rt.prefix + rt.support.floor_name).id
        rotation = rt.data.geom_xmat[geom].reshape(3, 3)
        half = rt.model.geom_size[geom, :2] - float(self.cfg["pull_board_margin_m"])
        moved = footprint + vector[:2]
        local = (moved - rt.data.geom_xpos[geom, :2]) @ rotation[:2, :2]
        if not np.all(np.abs(local) <= half):
            return "off the board"
        margin = float(self.cfg["pull_clear_margin_m"])
        for fraction in (.25, .5, .75, 1.):
            shape = footprint + fraction * vector[:2]
            for name, polygon in obstacles:
                if _polygon_overlap(shape, polygon, margin if fraction == 1. else 0.):
                    return "meets " + name
        return None

    def destination(self):
        rt, h = self.rt, self.h
        centre = rt.pos(self.bottom)[:2]
        person = np.asarray(h.frame.world_point(np.r_[np.asarray(h.natural.stance(), float)[:2], 0.]), float)[:2]
        toward = person - centre
        toward /= max(float(np.linalg.norm(toward)), 1e-9)
        cap = float(self.cfg["pull_max_m"])
        need = (self.miss or 0.) + float(self.cfg["pull_cover_margin_m"])
        obstacles = self.obstacles()
        candidates = []
        line = slot_line(rt)
        direction = toward
        if line is not None:
            point, u = line
            projected = point + float((centre - point) @ u) * u
            v = projected - centre
            if float(np.linalg.norm(v)) >= .01 and float(v @ toward) > 0:
                candidates.append(("slot line", v))
                direction = v / float(np.linalg.norm(v))
        authored = [np.asarray(rt.world(s["bottom_cracker_xyz_m"]), float)[:2] for _, s in sorted(rt.assembly_slots.items())]
        for position in sorted(authored, key=lambda p: float(np.linalg.norm(p - centre))):
            v = position - centre
            if float(v @ toward) > .01:
                candidates.append(("free authored position", v))
        for length in np.arange(max(need, .02), cap + 1e-9, .01):
            for angle in (0., 15., -15., 30., -30.):
                a = np.radians(angle)
                d = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ direction
                candidates.append(("shortest free move", float(length) * d))
        refused = []
        for kind, v in candidates:
            if float(np.linalg.norm(v)) > cap + 1e-9:
                refused.append(dict(kind=kind, vector_m=v.tolist(), reason="longer than pull_max_m"))
                continue
            reason = self.free_move(v, obstacles) or self.wait_reason(v)
            if reason is None:
                self.row["refused_destinations"] = refused[:12]
                return np.r_[v, 0.], kind
            refused.append(dict(kind=kind, vector_m=v.tolist(), reason=reason))
        self.row["refused_destinations"] = refused[:12]
        return None, None

    def inward_destination(self):
        """Overhang trigger: a move after which the finished s'more's predicted footprint is on the board.

        Candidates, in order: onto the authored slot line (its perpendicular projection), the nearest free
        authored positions, then the shortest inward moves covering the shortfall (+ pull_cover_margin_m).
        Each must also pass the ordinary free-move (board, other food, in-flight starts) and Robot/motion guards.
        """
        rt = self.rt
        shortfall, margin = self.overhang
        centre = product_centre(rt, int(self.info["plate"]))
        base = rt.pos(self.bottom)[:2]
        cap = float(self.cfg["pull_max_m"])
        obstacles = self.obstacles()
        candidates = []
        line = slot_line(rt)
        if line is not None:
            point, u = line
            v = point + float((base - point) @ u) * u - base
            if float(np.linalg.norm(v)) >= .005:
                candidates.append(("slot line", v))
        authored = [np.asarray(rt.world(s["bottom_cracker_xyz_m"]), float)[:2] for _, s in sorted(rt.assembly_slots.items())]
        for position in sorted(authored, key=lambda p: float(np.linalg.norm(p - base))):
            candidates.append(("free authored position", position - base))
        need = float(np.linalg.norm(shortfall))
        direction = shortfall / max(need, 1e-9)
        for length in np.arange(need + float(self.cfg["pull_cover_margin_m"]), cap + 1e-9, .005):
            for angle in (0., 15., -15., 30., -30.):
                a = np.radians(angle)
                d = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ direction
                candidates.append(("shortest inward move", float(length) * d))
        refused = []
        for kind, v in candidates:
            if float(np.linalg.norm(v)) > cap + 1e-9:
                refused.append(dict(kind=kind, vector_m=v.tolist(), reason="longer than pull_max_m"))
                continue
            after = board_local_excess(rt, centre + v, product_radius(rt), margin)
            if after is None or float(np.linalg.norm(after)) > 1e-6:
                refused.append(dict(kind=kind, vector_m=v.tolist(), reason="product would still overhang the board"))
                continue
            reason = self.free_move(v, obstacles) or self.wait_reason(v)
            if reason is None:
                self.row["refused_destinations"] = refused[:12]
                return np.r_[v, 0.], kind
            refused.append(dict(kind=kind, vector_m=v.tolist(), reason=reason))
        self.row["refused_destinations"] = refused[:12]
        return None, None

    def touch_point(self):
        rt = self.rt
        u = self.vector[:2] / float(np.linalg.norm(self.vector[:2]))
        centre = rt.pos(self.bottom)
        polygon = rt.food_polygon(self.bottom)
        near = float(min((polygon - centre[:2]) @ u))
        xy = centre[:2] + (near + float(self.cfg["pull_touch_inset_m"])) * u
        top = None
        for name in self.food:
            from .free_board import polygon_overlap
            dot = xy + np.array([[-.002, -.002], [.002, -.002], [.002, .002], [-.002, .002]])
            if name == self.bottom or polygon_overlap(dot, rt.food_polygon(name)):
                size = (rt.materials[name]["size_xyz_m"] if name in rt.materials else rt.resolved["marshmallow"]["size_m"])
                z = float(rt.pos(name)[2]) + float(min(size)) / 2
                top = z if top is None else max(top, z)
        return np.r_[xy, top + float(self.cfg["pull_touch_above_m"])]

    def phases(self, checked):
        """[guard, approach, arm, pull, finish hold, release, lift, settle hold]; ``checked`` wraps step phases."""
        skills, rt, h = self.skills, self.rt, self.h
        cfg, hand = self.cfg, self.hand
        token = f"far-base-pull-{next(_TOKENS)}"
        touch = self.touch_point()
        above = touch + [0., 0., float(cfg["pull_approach_above_m"])]
        model, data = rt.model, rt.data
        joints = []
        for name in self.bodies_names:
            joint = int(model.body_jntadr[rt.body(name)])
            if joint >= 0 and int(model.jnt_type[joint]) == int(mujoco.mjtJoint.mjJNT_FREE):
                joints.append((name, int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint])))
        state = dict(progress=0., mode=None, last_t=None, robot_check_t=-1.)
        distance = float(np.linalg.norm(self.vector))
        u = self.vector / distance
        tag = dict(via=False, lean_deg=float(cfg["reach_lean_deg"]), via_tolerance_m=float(cfg["reach_via_tolerance_m"]),
                   max_extra_m=float(cfg["reach_max_extra_m"]))
        self.row.update(touch_world=touch.tolist())

        def pose_now():
            return {name: (data.qpos[a:a + 3].copy(), data.qpos[a + 3:a + 7].copy()) for name, a, _ in joints}

        def apply():
            for name, a, d in joints:
                p, q = state["start"][name]
                data.qpos[a:a + 3] = p + state["progress"] * self.vector
                data.qpos[a + 3:a + 7] = q
                data.qvel[d:d + 6] = 0.

        def live(driver):
            return any(entry.get("_far_base_token") == token for entry in driver.queue)

        def install(driver):
            had_own, owned = "_carry" in driver.__dict__, driver.__dict__.get("_carry")
            original = driver._carry

            def remove():
                if driver.__dict__.get("_carry") is wrapper:
                    if had_own:
                        driver._carry = owned
                    else:
                        del driver.__dict__["_carry"]
                for _, _, d in joints:
                    data.qvel[d:d + 6] = 0.

            def wrapper(*args, **kwargs):
                result = original(*args, **kwargs)
                if state["mode"] in (None, "done") or not live(driver):
                    state["mode"] = "done"
                    remove()
                    return result
                now = float(data.time)
                if now - state["robot_check_t"] >= .01:
                    state["robot_check_t"] = now
                    reason = self.wait_reason(self.vector * (1. - state["progress"]))
                    if reason and "moving" not in reason:
                        state.update(mode="done", stopped=reason)
                        remove()
                        return result
                dt = 0. if state["last_t"] is None else max(0., now - state["last_t"])
                state["last_t"] = now
                limit = state["progress"] + float(cfg["pull_speed_m_s"]) * dt / distance
                if state["mode"] == "follow":
                    measured = float((driver.measured_pinch(hand) - state["hand0"]) @ u) / distance
                    state["progress"] = float(np.clip(measured, state["progress"], min(1., limit)))
                elif state["mode"] == "finish":
                    state["progress"] = float(min(1., limit))
                apply()
                return result

            state["remove"] = remove
            driver._carry = wrapper

        def guard(driver):
            if state.get("stopped"):
                raise SkillError("far base pull stopped: " + state["stopped"])
            reason = self.wait_reason(self.vector * (1. - state["progress"]))
            if reason:
                state["stopped"] = reason
                if state.get("remove"):
                    state["mode"] = "done"
                    state["remove"]()
                raise SkillError("far base pull stopped: " + reason)

        def begin(driver):
            guard(driver)
            state.update(start=pose_now(), mode="hold", t0=float(data.time))
            install(driver)

        def arm(driver):
            guard(driver)
            state.update(mode="follow", hand0=driver.measured_pinch(hand).copy(),
                         hand_gap_m=float(np.linalg.norm(driver.measured_pinch(hand) - touch)))

        def finish(driver):
            guard(driver)
            state["mode"] = "finish"

        def finished(driver):
            if state.get("stopped"):
                raise SkillError("far base pull stopped: " + state["stopped"])
            return state["progress"] >= 1. - 1e-9

        def release(driver):
            state["mode"] = "done"
            if state.get("remove"):
                state["remove"]()
            moved = {name: (rt.pos(name) - np.asarray(self.row["start_positions"][name])).tolist() for name in self.bodies_names}
            self.row.update(t_end=float(data.time), duration_s=float(data.time) - state["t0"],
                            progress=state["progress"], hand_gap_at_touch_m=state.get("hand_gap_m"),
                            moved_m=moved, final_positions={n: rt.pos(n).tolist() for n in self.bodies_names},
                            stack_contacts=self.contact_audit(), on_board_after=all(rt.on_board(n) for n in self.food))
            rt.events.append(dict(self.row))
            h._emit("smores_far_base_pull", **{k: v for k, v in self.row.items() if k != "kind"})
            if state.get("stopped"):
                raise SkillError("far base pull stopped: " + state["stopped"])

        def rested(driver):
            return all(float(rt.speed(n)) < .02 for n in self.bodies_names)

        side = lambda driver: hand  # noqa: E731
        reach = [skills.steps("reach the near edge of the far base", [
            board_reach_step(to_point(lambda driver: above, side), dict(tag, via=True)),
            board_reach_step(to_point(lambda driver: touch, side), tag)])]
        pull = [skills.steps("pull the base along the board toward the Human", [
            board_reach_step(to_point(lambda driver: touch + self.vector, side), tag)])]
        lift = [skills.steps("lift the hand off the pulled base", [
            to_point(lambda driver: driver.measured_pinch(hand) + [0., 0., float(cfg["pull_approach_above_m"])], side)])]
        return [
            skills.call(begin),
            *checked(reach),
            skills.call(arm),
            *checked(pull),
            skills.call(finish),
            dict(kind="hold", name="bring the pulled base to rest at its new place", activity="place",
                 until=finished, timeout=distance / float(cfg["pull_speed_m_s"]) + .5, _far_base_token=token),
            dict(skills.call(release), _far_base_token=token),
            *checked(lift),
            dict(kind="hold", name="pulled base rests on the board", activity="place", until=rested,
                 timeout=float(cfg["pull_settle_s"])),
        ]

    def contact_audit(self):
        """Deepest contact of a stack piece with anything outside the stack, and Robot contacts (diagnostic)."""
        rt = self.rt
        model, data = rt.model, rt.data
        bodies = {rt.body(n) for n in self.bodies_names}
        deepest, robot = {}, []
        for contact in data.contact[:data.ncon]:
            b1, b2 = int(model.geom_bodyid[contact.geom1]), int(model.geom_bodyid[contact.geom2])
            if (b1 in bodies) == (b2 in bodies):
                continue
            other = b2 if b1 in bodies else b1
            name = model.body(other).name or str(other)
            deepest[name] = min(deepest.get(name, 1.), float(contact.dist))
            root = other
            while root:
                if (model.body(root).name or "").startswith("yam_"):
                    robot.append(name)
                    break
                root = int(model.body_parentid[root])
        return dict(deepest_m=deepest, robot=sorted(set(robot)))


def far_base_pull_phases(adapter, h, info, failure, checked):
    """Pull phases for a refused board segment, or [] (declined; the reason is in runtime events)."""
    try:
        pull = FarBasePull(adapter.skills, h, adapter, info, failure)
    except SkillError as exc:
        adapter.binding.setdefault("far_base_pull_declined", []).append(str(exc))
        return []
    return pull.phases(checked)
