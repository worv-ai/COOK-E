"""``smores_flat``: task 1 rules on the FLAT4 flat-board scene.

Same StateEngine/HumanAgent path, deadline policy (urgent-or-idle retrieval, near actor) and native goal as
``smores_base``. What changes is geometry and motion:

* rack rods lie along X with the grip toward the robot. A Human turns the loaded rod a quarter turn (yaw)
  while carrying it from the supply board (rod along +Y) to the rack, and back while carrying the roasted rod to the
  flat board (rod along +Y, grip toward -Y). Turns happen with the marshmallow outside the heat (single entry/exit);
* retrieval lifts the rod and slides it toward the plating side (-Y) under the lamp head until the marshmallow is out;
* plating is one row on a flat board (``flat_board_floor`` is the bottom support); the top cracker follows the live
  marshmallow (the rod settles ~4 deg grip-end down on the board edge);
* the chocolate layer is a process flag (runtime.yaml ``process.chocolate``);
* failed skewers are put down in the open space between the supply boards (no bin; an invisible region,
  first free lane from the actor's own side).

Rules, skills and judgement values not listed here are inherited unchanged.

The paddle skewer is replaced by a 40 cm round skewer with the marshmallow at
its centre. Rack rods lie along X with the placer's blunt end toward the placer (``rack.slots[].by_placer``). A person
holds the blunt end to take and place its own rods and, when removing, the end toward itself (the pointed end of a rod
the other party placed); both ends sit outside the lamp head, so nobody reaches under it. The rod is turned to the
rack axis right after the supply pick (clear of the Grill), carried straight in, and on the plating board it lies
along the slot's authored world axis (X). The paddle-only steps (mid-air regrasp, low horizontal
rack grasp, paddle-corner pinch) stay in the code but are off in runtime.yaml for this skewer.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from cooke.human.human_skills import SkillError, grip, holder, to_point, up
from .roast_skills import both
from .common import PlateFloorSupport, TaskSpec, register_task
from .rules import GrillTaskRules, thermal_window
from .runtime import ATOMICS, GrillRuntime, load_package
from .free_board import FreeBoardRuntime
from .repair import RepairRuntime, RepairRules, RepairSkills
from .skills import GrillSkills
from .skills_base import PREFIX

TASK_ID = "smores_flat"
TASK_DIR = "configs/tasks/smores/engine"
ROOT = Path(__file__).resolve().parents[3]

SKEWER_ENDS = ("grasp", "grasp_tip")


def yaw_matrix(axis_xy):
    """Level rotation whose local +x points along ``axis_xy`` (local +z up)."""
    return Rotation.from_euler("z", float(np.arctan2(float(axis_xy[1]), float(axis_xy[0])))).as_matrix()


def rack_rotation(resolved, placer):
    """Rack rod rotation for a rod placed by ``placer`` ('human' | 'robot' band side)."""
    slot = resolved["rack"]["slots"][0]
    pose = (slot.get("by_placer") or {}).get(placer, slot)
    return yaw_matrix(pose["axis_xyz"][:2])


def nearest_end(ends, point):
    """The grasp site name in ``ends`` ({name: world point}) nearest ``point`` in the horizontal plane: the end that lies
    toward the acting person (own rods show the blunt end, the other party's rods the pointed end)."""
    p = np.asarray(point, float)[:2]
    return min(ends, key=lambda n: float(np.linalg.norm(np.asarray(ends[n], float)[:2] - p)))


def bodyward_rod_pull(axis, grip, base, limit_m):
    """Level axial retreat, bounded by the configured stroke and half the live grip-to-body projection.

    Reversing the rod frame or exchanging people cannot change the world-space result. Stopping halfway to the
    projected body plane avoids commanding the held grip through the person's body; native motion checks still
    govern the complete arm, rod and mounted food sweep.
    """
    direction = np.asarray(axis, float).copy()
    direction[2] = 0.0
    length = float(np.linalg.norm(direction))
    if length < 1e-8:
        return np.zeros(3)
    direction /= length
    projection = float((np.asarray(base, float) - np.asarray(grip, float)) @ direction)
    return direction * np.sign(projection) * min(max(0.0, float(limit_m)), abs(projection) * 0.5)


def rod_hand_side_y(hand, forward):
    """World y sign of the rod hand's side for a person facing world x ``forward`` (+1 human band, -1 robot band)."""
    return -float(forward) if hand == "r" else float(forward)


def held_end_frame(R, held_x, side_y):
    """``R`` (rod frame, local +x = blunt -> tip) turned 180 deg about its up axis if needed so the held end (local x
    ``held_x``) lies on world y side ``side_y``: the rod lies across the person's front, held end at the rod hand."""
    R = np.asarray(R, float)
    if float(R[1, 0]) * float(held_x) * float(side_y) < 0:
        R = R @ np.diag([-1.0, -1.0, 1.0])
    return R


def layer_realign_pose(start_p, start_R, target_p, target_R, fraction):
    """Pure blend of a released layer from its measured pose to its corrected pose (linear XYZ, slerp rotation)."""
    f = float(np.clip(fraction, 0.0, 1.0))
    p = np.asarray(start_p, float) + (np.asarray(target_p, float) - np.asarray(start_p, float)) * f
    rotations = Rotation.from_matrix(np.stack([np.asarray(start_R, float), np.asarray(target_R, float)]))
    return p, Slerp([0.0, 1.0], rotations)([f]).as_matrix()[0]


def level_rotation(R, up=(0.0, 0.0, 1.0)):
    """Smallest rotation of ``R`` whose broad-face normal (local axis nearest ``up``) becomes ``up``; yaw kept."""
    R = np.asarray(R, float)
    up = np.asarray(up, float) / np.linalg.norm(up)
    axis = int(np.argmax(np.abs(R.T @ up)))
    normal = R[:, axis] * np.sign(R[:, axis] @ up)
    cross = np.cross(normal, up)
    sin, cos = float(np.linalg.norm(cross)), float(np.clip(normal @ up, -1.0, 1.0))
    if sin < 1e-12:
        return R.copy()
    return Rotation.from_rotvec(cross / sin * np.arctan2(sin, cos)).as_matrix() @ R


def choose_putdown_lane(lanes_x, occupied_xy, band_y, half_width_m):
    """The put-down lane (x of a rod laid along Y) for one actor. ``lanes_x`` in that actor's order (human side:
    low x first, robot side: high x first); ``occupied_xy`` = horizontal centres of the other rods and marshmallows
    lying on the worktop. A lane is free when no occupant within ``band_y`` lies within ``half_width_m`` of it in x.
    Returns the first free lane, or, if all are taken, the lane farthest (in x) from every occupant (ties: the
    actor's order). Pure and deterministic."""
    occ = [(float(x), float(y)) for x, y in occupied_xy if band_y[0] <= float(y) <= band_y[1]]

    def clearance(lx):
        return min((abs(lx - x) for x, _ in occ), default=float("inf"))

    for lx in lanes_x:
        if clearance(float(lx)) >= half_width_m:
            return float(lx)
    return float(max(lanes_x, key=lambda lx: (clearance(float(lx)), -list(lanes_x).index(lx))))


def flat_params():
    from . import heat as zh

    return zh.load_grill_params(ROOT / TASK_DIR / "thermal.yaml")


class FlatSupport(PlateFloorSupport):
    """Bottom cracker on the flat board's top face; the top cracker follows the live marshmallow of the slot."""

    name = "flat_board"

    def slot_targets(self, runtime, slot):
        out = super().slot_targets(runtime, slot)
        entry = runtime.sandwiches[int(slot)]
        if entry["bottom"]:
            bottom = entry["bottom"]
            center = runtime.pos(bottom)
            authored = out["bottom"].copy()
            for key in out:
                out[key] = out[key] + center - authored
            if entry["chocolate"]:
                chocolate = entry["chocolate"]
                out["mount"][:2] = runtime.pos(chocolate)[:2]
        elif entry["skewer"] is None and hasattr(runtime, "empty_start_positions"):
            position = runtime.empty_start_positions().get(int(slot), int(slot))
            if position != int(slot):
                start = super().slot_targets(runtime, position)
                shift = start["bottom"] - out["bottom"]
                for key in out:
                    out[key] = out[key] + shift
        rod = runtime.sandwiches[int(slot)]["skewer"]
        if rod is not None:
            s = runtime.assembly_slots[int(slot)]
            marsh = runtime.items[rod]["marshmallow"]
            M = runtime.resolved["marshmallow"]["size_m"]
            cr = runtime.resolved["food"]["cracker_size_xyz_m"]
            zup = np.asarray(runtime.data.xmat[runtime.body(marsh)].reshape(3, 3)[:, 2], float)
            zup = zup if zup[2] > 0 else -zup
            out["top"] = runtime.pos(marsh) + zup * (float(M[2]) / 2 + float(cr[2]) / 2)
            out["top_authored"] = runtime.world(s["top_cracker_xyz_m"])
        return out

    def describe(self):
        return dict(provider=self.name, floor=self.floor_name, top="live marshmallow + half layers along its up axis")


class FlatRuntime(RepairRuntime, FreeBoardRuntime, GrillRuntime):
    task_id = TASK_ID
    atomics = ATOMICS

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("params", flat_params())
        super().__init__(*args, **kwargs)
        flat = self.resolved.get("flat") or {}
        if not flat:
            raise ValueError("smores_flat needs the flat scene variant (resolved['flat'])")
        if bool(flat.get("chocolate_enabled", True)) != self.chocolate_enabled:
            raise ValueError("runtime.yaml process.chocolate disagrees with layout.flat_layout.chocolate_enabled")
        self.putdown = self.resolved["putdown_zones"]

    def in_putdown(self, rel_xyz, side=None):
        zones = [self.putdown[side]] if side else list(self.putdown.values())
        return any(self.inside(rel_xyz[:2], z["center_xy_m"], z["size_xyz_m"]) and rel_xyz[2] < 0.03 for z in zones)

    def facts(self, key, attached):
        f = super().facts(key, attached)
        f["in_discard"] = bool(self.in_putdown(np.asarray(f["skewer_rel"], float)))
        return f


class FlatRules(RepairRules, GrillTaskRules):
    def bind_assembly(self, aid, base, attached, held):
        candidates = super().bind_assembly(aid, base, attached, held)
        rt = self.runtime
        if base["task"] == "PlaceBottomCracker" and hasattr(rt, "empty_start_blockers"):
            diagnostic = self.binding_diagnostics.setdefault((str(aid), base["task"]), dict(excluded=[]))
            kept = []
            for info in candidates:
                blockers = rt.empty_start_blockers(int(info["plate"]), {info.get("material")} - {None})
                if blockers:
                    diagnostic.setdefault("excluded", []).append(dict(slot=int(info["plate"]), reason=(
                        "no free start position on the board: occupied by " + ", ".join(blockers))))
                    continue
                kept.append(info)
            candidates = kept
        actor = self.actor(aid)
        if (base["task"] in ("PlaceChocolate", "AssembleSkewer", "PlaceTopCracker")
                and actor.get("kind", "human") == "human" and hasattr(rt, "layer_partner_blockers")):
            diagnostic = self.binding_diagnostics.setdefault((str(aid), base["task"]), dict(excluded=[]))
            kept = []
            for info in candidates:
                blockers = rt.layer_partner_blockers(int(info["plate"]), actor.get("side", "human"))
                if blockers:
                    diagnostic.setdefault("excluded", []).append(dict(slot=int(info["plate"]), reason=(
                        "partner is working at this base: " + ", ".join(blockers))))
                    continue
                kept.append(info)
            candidates = kept
        cfg = self.policy_cfg.get("near_slot", {})
        if len(self.actors) >= 2 and cfg.get("enabled", False) and base["task"] in cfg.get("tasks", ()):
            candidates.sort(key=lambda info: self.target_distance(aid, info)[2])
        return candidates

    def observe(self):
        observed, facts = super().observe()
        facts = set(facts)
        rt = self.runtime
        if rt.chocolate_enabled:
            facts.add(("chocolate_layer",))
        roles = self.base_roles()
        for slot, f in observed["slot_facts"].items():
            entry = rt.sandwiches[slot]
            if entry["skewer"] is None and all(entry[r] is not None and f["checks"].get(r) for r in roles):
                facts.add(("base_ready", str(slot)))
            if entry["skewer"] and f["checks"].get("marsh"):
                facts.add(("marsh_on_base", self.items[entry["skewer"]]["marshmallow"], str(slot)))
        for a in self.actors:
            cur = a["current"]
            if cur is None or cur["task"] != "AssembleSkewer":
                continue
            info = self.binding_for_current(a)
            if rt.satisfied("AssembleSkewer", cur["item"], rt.attached(), info)[0]:
                facts.add(("marsh_on_base", self.items[cur["item"]]["marshmallow"], str(info["plate"])))
        observed["facts"] = frozenset(facts)
        return observed, facts

    def motion_corridors(self, aid, coord):
        """FLAT4: every rack grip is on the robot side. The human-side actor's arm reaches across the Grill into the
        robot-side work area (dishes x 0.98, grips x 0.82), so its rack work needs both actors' motion corridors;
        the robot-side actor reaches the grips from its own side."""
        side = self.actor(aid).get("side", "human")
        resolved = getattr(self.runtime, "resolved", None) or {}
        slots = (resolved.get("rack") or {}).get("slots") or [{}]
        if slots[0].get("by_placer") is not None:
            return set()
        return {"human-motion-side/0", "human-motion-side/1"} if side == "human" else set()


class FlatSkills(RepairSkills, GrillSkills):
    """FLAT4 motions; ingredient placements and recovery are the inherited ones."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.human.check_empty_hand_withdrawal = True
        self.human.neutral_empty_walk = True
        self.human.empty_return_at_worktop = bool(
            (self.runtime.package["runtime"].get("skills") or {}).get("empty_return_at_worktop", False))
        forced = ((self.runtime.package["runtime"].get("skills") or {}).get("rod_hand_by_side") or {}).get(
            self.band.side)
        if forced is not None:
            if forced not in ("l", "r"):
                raise ValueError(f"skills.rod_hand_by_side.{self.band.side} must be 'l' or 'r', not {forced!r}")
            self.band = dataclasses.replace(self.band, rod_hand=forced)
        shift = float((self.runtime.package["runtime"].get("skills") or {}).get("human_paddle_pinch_toward_tip_m", 0.0))
        self.paddle_shift = shift
        cfg = self.runtime.package["runtime"].get("skills") or {}
        self.material_raise_m = float(cfg.get("material_raise_m", 0.08))
        self.material_carry_clear_m = float(cfg.get("material_carry_clear_m", 0.12))
        self.grip_site = {}
        for item in self.human.items:
            if "_skewer_" in item:
                self.human.grab_points[item] = (
                    lambda item=item: self.site(item + "_" + self.grip_site.get(item, "grasp"))
                    + self.rotation(item)[:, 0] * self.paddle_shift)

    def material_phases(self, task, binding):
        """Inherited ingredient placement; its empty-hand pick stance aligns the food hand's shoulder with the piece
        (runtime.yaml skills.grasp_align_lateral_m) so the lift does not start at the side-bend limit."""
        self._align_grasp = True
        self._material_names = getattr(self, "_material_names", {})
        self._material_names[(task, int(binding["plate"]))] = binding["material"]
        try:
            phases = super().material_phases(task, binding)
        finally:
            self._align_grasp = False
        name = binding["material"]
        for index, phase in enumerate(phases):
            if phase.get("name") == "raise ingredient clear of supply":
                phases[index] = self.steps(phase["name"], [self.material_lift(name)], item=name,
                                           source_material_lift=True, initial_support_lift=True)
                break
        if (task != "PlaceChocolate" or self.band.side != "robot"
                or not getattr(self.human, "_continuous_pair_return", lambda: False)()):
            return self.checked_material_phases(task, binding, phases)
        guide = dict(item=binding["material"], plate=int(binding["plate"]))
        for index, phase in enumerate(phases):
            if phase.get("name") != "carry ingredient above shared assembly":
                continue
            phase["hh_material_fallback"] = True
            phase["on_unreachable"] = lambda h, remaining: self.hh_material_fallback_steps(binding, guide, h)
            phases[index+1:index+1] = [
                dict(kind="hold", name="bounded Human chocolate placement blend", activity="place",
                     until=lambda h: not guide.get("proxy_used") or guide.get("finished", False),
                     timeout=.8, required=True, timeout_error="Human material placement blend did not finish",
                     hh_material_placement_guide=guide),
                self.call(lambda h: h._finish_hh_material_guide(guide)),
            ]
            break
        return self.checked_material_phases(task, binding, phases)

    def checked_material_phases(self, task, binding, phases):
        from .obstruction_adapter import SmoresObstructionAdapter
        from .recovery_segments import checked_steps
        from .far_base import tag_material_phases
        phases = tag_material_phases(self, task, binding, phases)
        name, watched = binding["material"], []
        for phase in phases:
            label = phase.get("name")
            if label == "raise ingredient clear of supply":
                watched.append(self.material_phase_witness(name, "capture_before_object_lift"))
            elif label == "carry ingredient above shared assembly":
                watched.append(self.material_phase_witness(name, "after_stance_before_carry"))
            watched.append(phase)
            if label == "raise ingredient clear of supply":
                watched.append(self.material_phase_witness(name, "after_object_lift_before_stance"))
        cfg = self.runtime.package["runtime"].get("human_obstruction_recovery", {})
        if not cfg.get("enabled"):
            return watched
        adapter = SmoresObstructionAdapter(self, task, binding, cfg)
        return checked_steps(adapter, watched, original_task=task, original_item=binding["item"])

    def hh_material_fallback_steps(self, binding, guide, h):
        """One geometry-derived HH transfer; final 45 mm proxy remains separately guarded.

        All mutable blend state is in the existing phase queue/shared closure,
        not new controller fields. No task/layout/Robot/thermal criteria change.
        """
        name, plate = binding["material"], int(binding["plate"])
        if not h._hh_material_scope(name):
            return []
        m, d = self.model, self.data
        target = np.asarray(self.slot_targets(plate)["chocolate"], float)+[0., 0., .001]
        start, rotation = self.position(name).copy(), self.rotation(name).copy()
        half = np.max([np.abs(d.geom_xmat[g].reshape(3, 3))@m.geom_aabb[g, 3:]
                       for g in h.item_geoms[name]], axis=0)
        low, high = np.minimum(start[:2], target[:2])-half[:2], np.maximum(start[:2], target[:2])+half[:2]
        tops = []
        import mujoco
        for g in range(m.ngeom):
            if (g in h.item_geoms[name] or not (m.geom_contype[g] or m.geom_conaffinity[g])
                    or int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE)):
                continue
            root = int(m.geom_bodyid[g])
            while root and int(m.body_parentid[root]): root = int(m.body_parentid[root])
            if (m.body(root).name or "") in ("base", "other__base"):
                continue
            centre = d.geom_xpos[g]+d.geom_xmat[g].reshape(3, 3)@m.geom_aabb[g, :3]
            extent = np.abs(d.geom_xmat[g].reshape(3, 3))@m.geom_aabb[g, 3:]
            if np.all(centre[:2]-extent[:2] <= high) and np.all(centre[:2]+extent[:2] >= low):
                tops.append(float(centre[2]+extent[2]))
        clear = float(self.material_carry_clear_m)
        plane = max(float(target[2])+clear, max(tops, default=self.surface)+float(half[2])+clear)
        bottom = (binding.get("support_expectation") or {}).get("bottom")
        if bottom not in self.runtime.materials:
            raise SkillError("Human chocolate fallback requires its actual bound bottom cracker")
        support_top = max(float(d.geom_xpos[g, 2]+(np.abs(d.geom_xmat[g].reshape(3, 3))@m.geom_aabb[g, 3:])[2])
                          for g in h.item_geoms[bottom])
        h._emit("hh_human_material_transit_fallback", item=name, authored_target=target.tolist(),
                carry_clear_m=clear, plane_world_z_m=plane, support=bottom, support_top_world_z_m=support_top,
                original_failure=(getattr(h, "last_smores_preview", None) or {}).get("native_failure"))

        def move(h, j):
            point = target.copy()
            if j == 0: point[:2] = start[:2]
            if j < 2: point[2] = plane
            orientation = rotation if j < 2 else self.level_of(rotation)
            floor = plane-float(half[2]) if j < 2 else support_top
            step = self.clear_of(self.object_to(name, lambda hh: point, object_rotation=orientation), name, floor)
            result = step(h); side = h.holding(name)
            result[side]["hh_material_path"] = name
            if j == 2:
                guide.update(target_position=point.tolist(), target_rotation=np.asarray(orientation).tolist(), support=bottom)
                result[side]["hh_material_final"] = guide
            return result

        return [lambda h, j=j: move(h, j) for j in range(3)]

    def walk_to_work(self, work, item=None, hand=None, also=None, side_reach=True, grasp=False):
        phases = self.split_long_walk(
            self._walk_to_work_once(work, item=item, hand=hand, also=also, side_reach=side_reach, grasp=grasp))
        if item is None and grasp and hand is not None:
            return [*self.approach_from_empty_rest(hand), *phases]
        return phases

    def approach_from_empty_rest(self, hand):
        """Return from the empty-arm retreat before a new grasp, preserving the current sideways position.

        The inherited grasp rule only checks sideways reach. Picking from a far-back lean left the next loaded
        neutral carry behind the table (s41,47.73s). Four short ordinary steps restore the authored work depth.
        """
        plan = {}

        def decide(h):
            start = np.asarray(h.natural.stance(), float).copy()
            home = np.asarray(h.natural.home, float)
            forward = np.array([np.cos(home[2]), np.sin(home[2])])
            depth = float(np.dot(start[:2] - home[:2], forward))
            goal = start.copy()
            goal[:2] -= depth * forward
            empty = not h.attached and all(value is None for value in h.body.held.values())
            plan.update(start=start, goal=goal, move=empty and depth < -.02)
            if plan["move"]:
                h._emit("flat_empty_rest_approach", depth_m=-depth, hand=hand,
                        scope="empty-hand grasp only; native work-depth approach before ordinary sideways planning")

        def point(j):
            return lambda h: h.force_next_stance(
                plan["start"] + (plan["goal"] - plan["start"]) * (j / 4) if plan["move"] else None)

        return [self.call(decide), *[dict(kind="stance", side=lambda h: hand, max_step=.55, point=point(j))
                                     for j in range(1, 5)]]

    def split_long_walk(self, phases):
        """Walk a long sideways move in two halves (runtime.yaml skills.long_walk_split_m). One forced walk of 0.96 m
        (the robot-side person from the far supply end to rack 4) missed the native gait foot target by 3.1 cm
        (p06, 43.8 s; limit 2.5 cm): the min-jerk pelvis path peaks faster on a long walk and the leading
        foot lands farther ahead. Walks up to 0.46 m solved at 2.2 cm or less. The first stance phase walks to the
        midpoint; the original phase then plans the rest from there, with the same foot solve and path checks."""
        split = float((self.runtime.package["runtime"].get("skills") or {}).get("long_walk_split_m", 0.0))
        if split <= 0 or not phases or phases[-1].get("kind") != "stance":
            return phases
        last = phases[-1]
        original = last["point"]

        def midpoint(h):
            original(h)
            goal = getattr(h, "_forced_goal", None)
            if goal is None:
                return h.force_next_stance(None)
            now = self.lateral(h, h.natural.stance())
            to = self.lateral(h, goal)
            if abs(to - now) <= split:
                return h.force_next_stance(None)
            h._emit("flat_long_walk_split", stance_lateral_m=now, goal_lateral_m=to, mid_lateral_m=0.5 * (now + to),
                    split_m=split)
            return h.force_next_stance(self.stance_beside_home(h, 0.5 * (now + to)))

        return phases[:-1] + [dict(last, point=midpoint), last]

    NEUTRAL_PHASE = "bring held rod to a neutral front pose"

    def keep_heading_neutral(self, phases, work, item, side_reach=True):
        """The inherited walk first brings a held rod to the neutral front pose with the rod along +Y (R_AXIS,
        held at the blunt end). The round rod is turned to the rack axis before the walk (flat_rack_plan) or to the
        put-down direction, so the neutral pose here keeps the rod's current level heading and the held end; same
        hand point in plan (in front of the shoulder, 30 cm ahead) and the same walk rule as the base."""
        if item is None or "grasp_tip" not in self.resolved["skewer"]["local_sites_x_m"]:
            return phases
        from cooke.human.natural_human import SHOULDER_X

        def neutral(h):
            side = h.holding(item)
            if side is None:
                return None
            now, to = self.lateral(h, h.natural.stance()), self.lateral(h, work(h))
            sign = 1.0 if side == "l" else -1.0
            if not (sign * (to - now) < 0.0 or (side_reach and sign * (to - now) - SHOULDER_X > 2 * SHOULDER_X)):
                return None
            R = self.level_of(self.rotation(item))
            hand_point = self.neutral_point(h, side) + self.axis() * self.end_x("grasp")
            hand_point[2] = self.surface + float(self.resolved["rack"]["rod_axis_z_m"]) + self.rack_heights()[0]
            centre = hand_point - R[:, 0] * self.grasp_x(item)
            return self.object_to(item, lambda hh: centre, object_rotation=R)(h)

        return [dict(p, steps=[neutral]) if p.get("name") == self.NEUTRAL_PHASE else p for p in phases]

    def _walk_to_work_once(self, work, item=None, hand=None, also=None, side_reach=True, grasp=False):
        align = float((self.runtime.package["runtime"].get("skills") or {}).get("grasp_align_lateral_m", 0.0))
        if not (getattr(self, "_align_grasp", False) and grasp and hand is not None and item is None and align > 0):
            return self.keep_heading_neutral(
                super().walk_to_work(work, item=item, hand=hand, also=also, side_reach=side_reach, grasp=grasp),
                work, item, side_reach)
        from cooke.human.natural_human import SHOULDER_X

        plan = {}

        def decide(h):
            sign = 1.0 if hand == "l" else -1.0
            now = self.lateral(h, h.natural.stance())
            to = self.lateral(h, work(h))
            stand = to - sign * SHOULDER_X
            walk = abs(stand - now) > align
            plan.update(walk=walk, stance=self.stance_beside_home(h, stand))
            h._emit("flat_grasp_align_stance", hand=hand, walk=walk, stance_lateral_m=now, work_lateral_m=to,
                    target_lateral_m=stand, threshold_m=align)

        return [self.call(decide),
                dict(kind="stance", side=lambda h: hand, max_step=0.55,
                     point=lambda h: h.force_next_stance(plan["stance"] if plan["walk"] else None))]

    def rack_lean_phase(self):
        """Conditional: runtime.yaml skills.rack_lean_limit_deg, when set, raises the Human lean
        limit for this rack atomic only (PlaceOnRack / RemoveFromRack); every other atomic keeps 26 deg (the motion
        controller resets the per-atomic limit at each new atomic)."""
        limit = (self.runtime.package["runtime"].get("skills") or {}).get("rack_lean_limit_deg")
        if limit is None:
            return []
        return [self.call(lambda h: setattr(h, "placement_lean_limit_deg", float(limit)))]

    def rack_slot(self, rack):
        return self.resolved["rack"]["slots"][int(rack) - 1]

    def rack_pose(self, rack, placer=None):
        """Authored rack pose of a rod placed by ``placer`` (default: this band). Slots carry per-placer poses."""
        slot = self.rack_slot(rack)
        return (slot.get("by_placer") or {}).get(placer or self.band.side, slot)

    def rack_R(self, placer=None):
        """Rack rod rotation for rods this band (or ``placer``) places: blunt end toward the placer."""
        return rack_rotation(self.resolved, placer or self.band.side)

    def rack_grip(self, rack):
        """Where this band's rod hand holds a rod it places at ``rack`` (own blunt end, outside the lamp head)."""
        return self.w(self.rack_pose(rack)["grasp_xyz_m"])

    def held_rack_pose(self, rack, skewer):
        """(placer, R, centre, grip goal) for placing ``skewer`` at ``rack`` with the end this person holds.

        An own rod is placed blunt end toward the placer. A rod held at its pointed end (a recovered rod picked at
        the end nearer the person, or the partner's rod) cannot be turned about that grip into the blunt-toward-me
        pose: the hand would have to swing to the far side of the lamp (an H+R run, 24.69 s: 10 stance plans, 4.2 cm
        short). It goes on in the authored pose whose held-end site lies at this band's rack grip, i.e. the held end
        toward this person; the rack predicate (both supports, rack coordinate) does not depend on rod direction.
        Derived from the held end and the authored per-placer poses only; an own blunt grip is unchanged."""
        end = self.grip_site.get(skewer, "grasp")
        key = end + "_xyz_m"
        own = self.rack_grip(rack)
        poses = self.rack_slot(rack).get("by_placer") or {}
        placers = [p for p in poses if key in poses[p]]
        placer = min(placers, key=lambda p: (float(np.linalg.norm(self.w(poses[p][key]) - own)), p != self.band.side),
                     default=self.band.side)
        pose = self.rack_pose(rack, placer)
        grip = self.w(pose[key]) if key in pose else own
        return placer, self.rack_R(placer), self.w(pose["skewer_center_xyz_m"]), grip

    def end_x(self, name="grasp"):
        """Local x of a grasp site ('grasp' blunt end, 'grasp_tip' pointed end)."""
        return float(self.resolved["skewer"]["local_sites_x_m"][name])

    def grasp_x(self, skewer=None):
        """Local x of the end this person holds (or holds by default) on ``skewer``."""
        return self.end_x(self.grip_site.get(skewer, "grasp") if skewer else "grasp")

    def rod_ends(self, skewer):
        """{site name: world point} of the grasp ends this skewer has (paddle skewer: 'grasp' only)."""
        sites = self.resolved["skewer"]["local_sites_x_m"]
        return {n: self.site(skewer + "_" + n) for n in SKEWER_ENDS if n in sites}

    def held_frame(self, R, skewer):
        """Keep the authored axis; the held end points toward the actor for X rods, or toward the rod hand
        for Y rods. Select the dominant axis explicitly: sin(pi) roundoff must not decide an X rod's orientation."""
        R = np.asarray(R, float)
        if abs(R[0, 0]) > abs(R[1, 0]):
            if R[0, 0] * self.grasp_x(skewer) * -self.band.forward < 0:
                R = R @ np.diag([-1.0, -1.0, 1.0])
            return R
        return held_end_frame(R, self.grasp_x(skewer), rod_hand_side_y(self.band.rod_hand, self.band.forward))

    def centre_for_grip(self, grip_point, R, skewer=None):
        return np.asarray(grip_point, float) - np.asarray(R)[:, 0] * self.grasp_x(skewer)

    def centre_for_food(self, food_point, R):
        return np.asarray(food_point, float) - np.asarray(R)[:, 0] * self.mount_x

    def food_point(self, skewer):
        return self.position(skewer) + self.rotation(skewer)[:, 0] * self.mount_x

    def pose_step(self, skewer, fn, *, trunk_weight=0.0, trust_rad=0.0):
        """One object waypoint whose position and rotation come from the same ``fn(h) -> (centre, R)`` call.
        ``trust_rad``: bound each native IK waypoint fit to this joint step (continuous_waypoint_solve)."""
        def move(h):
            centre, R = fn(h)
            targets = self.object_to(skewer, lambda _: centre, object_rotation=R)(h)
            if trunk_weight and targets is not None:
                for axes in targets.values():
                    axes["rest_trunk_weight"] = float(trunk_weight)
            if trust_rad and targets is not None:
                for axes in targets.values():
                    axes["waypoint_trust_rad"] = float(trust_rad)
            return targets

        return move

    def slot_frame(self, plate):
        """Plating rod frame from the slot's authored rod axis and up vector. The marshmallow sits at the rod
        centre, so mount - centre (the inherited rule) is zero and gives no direction."""
        slot = self.runtime.assembly_slots[int(plate)]
        axis = slot.get("skewer_axis_xyz")
        if axis is None:
            return super().slot_frame(plate)
        x = np.asarray(axis, float) / float(np.linalg.norm(axis))
        side = np.cross(np.asarray(slot.get("skewer_up_xyz", [0.0, 0.0, 1.0]), float), x)
        side /= float(np.linalg.norm(side))
        return np.column_stack((x, side, np.cross(x, side)))

    def heat_zone(self):
        return self.runtime.heat_marsh.zone

    def outside_heat(self, point):
        return not self.heat_zone().contains(point)

    def _plan(self, task, item, binding):
        from .repair import RECOVERY_TASKS
        if task in RECOVERY_TASKS:
            return RepairSkills._plan(self, task, item, binding)
        if task == "TakeLoadedSkewer":
            return self.flat_take_plan(item, binding)
        if task == "PlaceOnRack":
            return self.flat_rack_plan(item, binding)
        if task == "RemoveFromRack":
            return self.flat_remove_plan(item, binding)
        if task == "AssembleSkewer":
            return self.flat_assemble_plan(item, binding)
        if task == "DiscardSkewer":
            return self.flat_putdown_plan(item, binding)
        return super()._plan(task, item, binding)

    @staticmethod
    def level_of(R):
        """The level rotation with the same heading as ``R`` (tilt removed, yaw kept)."""
        R = np.asarray(R, float)
        x = R[:, 0] - R[2, 0] * np.array([0.0, 0.0, 1.0])
        if np.linalg.norm(x) < 1e-6:
            x = R[:, 1] - R[2, 1] * np.array([0.0, 0.0, 1.0])
        return Rotation.from_euler("z", float(np.arctan2(x[1], x[0]))).as_matrix()

    def material_rotation(self, task, plate):
        """Carried ingredient orientation (live): level, keeping the held piece's own heading, so the wrist only
        removes the tilt (rim crackers lean ~25 deg; pinwheel chocolates lie at 0/90/180/270 deg and any heading
        fits the 45 mm cracker). Top cracker: the live marshmallow frame (rod settles ~4 deg) at the quarter turn
        nearest the held piece (square cracker)."""
        name = getattr(self, "_material_names", {}).get((task, int(plate)))
        R_now = self.rotation(name) if name and name in self.human.attached else None
        if task == "PlaceTopCracker":
            rod = self.runtime.sandwiches[int(plate)]["skewer"]
            if rod is not None:
                R = self.rotation(self.runtime.items[rod]["marshmallow"])
                R = R if R[2, 2] > 0 else R @ np.diag([1.0, -1.0, -1.0])
                if R_now is None:
                    return R
                options = [R @ Rotation.from_euler("z", 90.0 * k, degrees=True).as_matrix() for k in range(4)]
                return min(options, key=lambda Q: float(np.arccos(np.clip((np.trace(Q.T @ R_now) - 1) / 2, -1, 1))))
        return np.eye(3) if R_now is None else self.level_keep_face(R_now)

    @classmethod
    def level_keep_face(cls, R):
        """``level_of`` that keeps which face is up: a flat piece held upside down (taken off a stack, far-base
        fixture: 174 deg from the z-up level pose) is placed level as it is, not flipped over in the hand.
        Flat food is symmetric through its thickness; the native tilt predicates use |normal z|."""
        L = cls.level_of(R)
        return L if float(np.asarray(R, float)[2, 2]) >= 0. else L @ np.diag([1.0, -1.0, -1.0])

    def rack_ready_wrist(self, h, side):
        """World wrist rotation of the hand's natural top grasp at a representative rack grip (the paddle stands on
        edge, fingers toward the grip end). FLAT4 dbg3: fingers +X at the rack for the human-side right hand."""
        grips = [self.rack_grip(s["index"]) for s in self.resolved["rack"]["slots"]]
        point = np.mean(grips, axis=0)
        saved = (h.wrist_rotation.get(side), h.extra_rot.get(side))
        h.wrist_rotation[side], h.extra_rot[side] = None, None
        try:
            R_h, _ = h.body.grasp_frame(side, h.frame.point(point))
        finally:
            h.wrist_rotation[side], h.extra_rot[side] = saved
        return h.frame.world_rotation(np.asarray(R_h, float))

    SUPPLY_WRIST_AT = ("start", "after_clearance_raise", "open_hover")

    def supply_pick_order(self, skewer, hand, orient):
        """Where the supply wrist (``orient``) is set along safe_pick's empty-hand path (runtime.yaml
        skills.supply_wrist_at): ``start`` before the clearance raise, ``after_clearance_raise`` between that raise
        and the move 0.20 m above the grip, ``open_hover`` at the open hover just before down/close. The legacy
        ``orient_supply_wrist_after_approach: true`` means ``open_hover``."""
        cfg = self.runtime.package["runtime"].get("skills") or {}
        at = cfg.get("supply_wrist_at") or ("open_hover" if cfg.get("orient_supply_wrist_after_approach") else "start")
        if at not in self.SUPPLY_WRIST_AT:
            raise ValueError(f"skills.supply_wrist_at must be one of {self.SUPPLY_WRIST_AT}, not {at!r}")
        if at == "open_hover":
            return self.safe_pick(skewer, hand, before_capture=orient)
        phases = self.safe_pick(skewer, hand)
        if at == "start":
            return [self.call(orient), *phases]
        raise_phase = phases[0]
        return [dict(raise_phase, steps=raise_phase["steps"][:1]), self.call(orient),
                dict(raise_phase, steps=raise_phase["steps"][1:]), *phases[1:]]

    def flat_take_plan(self, item, binding):
        """Pick the outer blunt end, using the measured supply axis to preserve the rack-ready wrist.
        Both turned supply boards now hold X rods; older layouts with Y rods use the same relative rotation."""
        skewer = self.runtime.items[item]["skewer"]
        self.grip_site[skewer] = "grasp"
        hand = self.band.rod_hand
        natural_sides = (self.runtime.package["runtime"].get("skills") or {}).get("supply_natural_wrist_sides") or ()

        def orient(h):
            if self.band.side in natural_sides or self.resolved.get("real_layout_contract"):
                h.wrist_rotation[hand] = None
                h._emit("flat_supply_pick_wrist", hand=hand, natural=True)
                return
            rod0 = self.rotation(skewer)
            W_rack = self.rack_ready_wrist(h, hand)
            W_pick = rod0 @ self.rack_R().T @ W_rack
            h.wrist_rotation[hand] = h.frame.rotation(W_pick)
            h._emit("flat_supply_pick_wrist", hand=hand, rack_wrist=W_rack.tolist(), pick_wrist=W_pick.tolist())

        picking = self.supply_pick_order(skewer, hand, orient)
        picking = self.closed_pinch_supply_pick(picking, skewer, hand)
        return [
            *self.walk_to_work(lambda h: h.frame.point(self.site(skewer + "_grasp")), hand=hand, grasp=True),
            *picking,
            self.steps("lift preloaded skewer clear of the supply board", [up(holder(skewer), 0.10)], item=skewer),
        ]

    def closed_pinch_supply_pick(self, phases, skewer, hand):
        """Keep the real grasp point through calibrated finger closure with ordinary XYZ+gripper IK.

        A grip-only step holds the wrist posture and moves the pinch by ~48 mm on this X supply grasp. An explicit
        position command makes the existing native solver compensate that motion; selection and admission still
        use the same unmodified physical grasp site and 45 mm guard.
        """
        phases = list(phases)
        for i in range(len(phases) - 1, -1, -1):
            phase = phases[i]
            if phase.get("kind") == "steps" and phase.get("item") == skewer and phase["steps"]:
                phase = dict(phase)
                phase.pop("retry_pick", None)
                phase["steps"] = [*phase["steps"][:-1],
                    to_point(lambda h: self.human.grab_points[skewer](), lambda h: hand, gripper=0.0)]
                phases[i] = phase
                break
        return phases

    def rack_payload_clearance_height(self, skewer, food, rotation, authored_height):
        """Lowest level carry with the whole live payload 3 mm above every native rack-support bound.

        Preserve the ordinary 30 mm-high waypoint route; bounded grip compliance only prevents its intermediate
        dip through the supports. It need not force the full route margin when that would exceed 35 mm.
        """
        m, d = self.model, self.data
        delta = np.asarray(rotation) @ self.rotation(skewer).T
        origin = self.position(skewer)
        top, low = -np.inf, np.inf
        for g in range(m.ngeom):
            name = m.geom(g).name or ""
            R = d.geom_xmat[g].reshape(3, 3)
            center = d.geom_xpos[g] + R @ m.geom_aabb[g, :3]
            half = m.geom_aabb[g, 3:]
            if name.startswith(PREFIX + "grill_rack_"):
                top = max(top, float(center[2] + np.abs(R[2]) @ half))
            if name.startswith((PREFIX + skewer + "_", PREFIX + food + "_")):
                low = min(low, float((delta @ (center - origin))[2] - np.abs((delta @ R)[2]) @ half))
        if not np.all(np.isfinite([top, low])):
            raise SkillError("rack carry clearance requires native supports and complete held payload bounds")
        return min(float(authored_height), top - low + .003)

    def flat_rack_approach(self, work, item):
        """Align the H+H second Human's held-rod shoulder before the precision rack carry (pair flow).

        The broad two-shoulder-width reach rule can skip the step after material preparation (one run: 195 mm
        shoulder offset). Use the same neutral held-rod pose and native gait as an ordinary walking approach;
        no grip/goal change. Solo and the H+R Human keep walk_to_work unchanged.
        """
        cfg = self.runtime.package["runtime"].get("skills") or {}
        threshold = float(cfg.get("pair_rack_align_lateral_m", 0.))
        if not getattr(self.human, "integrated_pair_grasp_compliance", False) or threshold <= 0:
            return self.walk_to_work(work, item=item)
        from cooke.human.natural_human import SHOULDER_X
        plan = {}

        def decide(h):
            side = h.holding(item)
            if side is None:
                raise SkillError("rack approach requires the actually retained rod")
            sign = 1. if side == "l" else -1.
            now, to = self.lateral(h, h.natural.stance()), self.lateral(h, work(h))
            stand = to - sign * SHOULDER_X
            plan.update(side=side, walk=abs(stand-now) > threshold, stance=self.stance_beside_home(h, stand))
            h._emit("flat_pair_rack_approach", hand=side, walk=plan["walk"], stance_lateral_m=now,
                    work_lateral_m=to, target_lateral_m=stand, threshold_m=threshold)

        def neutral(h):
            if not plan["walk"]:
                return None
            R = self.level_of(self.rotation(item))
            hand_point = self.neutral_point(h, plan["side"]) + self.axis() * self.end_x("grasp")
            hand_point[2] = self.surface + float(self.resolved["rack"]["rod_axis_z_m"]) + self.rack_heights()[0]
            centre = hand_point - R[:, 0] * self.grasp_x(item)
            return self.object_to(item, lambda _: centre, object_rotation=R)(h)

        return self.split_long_walk([
            self.call(decide), self.steps(self.NEUTRAL_PHASE, [neutral], item=item),
            dict(kind="stance", side=lambda h: plan["side"], max_step=.55,
                 point=lambda h: h.force_next_stance(plan["stance"] if plan["walk"] else None))])

    def flat_rack_plan(self, item, binding):
        """Turn the held rod a quarter turn about the grip right where it was taken (rod +Y -> the placer's rack
        axis, blunt end toward the person), clear of the Grill; walk to the rack with the rod pointing at the rack;
        carry it straight in at the fixed carry height under the lamp head; then the inherited hover / lower / measured
        correction / witness / release / dwell. Turned during the carry (the paddle plan), the 40 cm rod's tip would
        sweep the quadrant beside the lamp neck at the carry height."""
        skewer = self.runtime.items[item]["skewer"]
        rack = int(binding["rack"])
        hand = self.band.rod_hand
        placer, R_rack, target, grip_goal = self.held_rack_pose(rack, skewer)
        if placer != self.band.side and hasattr(self.human, "_emit"):
            self.human._emit("flat_rack_held_end_pose", item=skewer, rack=rack, held_end=self.grip_site.get(skewer),
                             authored_placer=placer, axis=R_rack[:, 0].tolist())
        approach, hover = self.rack_heights()
        z_carry = float(target[2] + min(approach, 0.03))
        legs, turn_legs = 4, 4
        state = {}
        trust_rad = float(((self.runtime.package["runtime"].get("skills") or {}).get(
            "rack_carry_waypoint_trust_rad_by_side") or {}).get(self.band.side, 0.0))

        def turn(j):
            def fn(h):
                if "turn" not in state:
                    R0 = self.rotation(skewer)
                    state["turn"] = dict(g=self.position(skewer) + R0[:, 0] * self.grasp_x(skewer),
                                         slerp=Slerp([0, 1], Rotation.from_matrix([R0, R_rack])))
                R = state["turn"]["slerp"](j / turn_legs).as_matrix()
                return self.centre_for_grip(state["turn"]["g"], R, skewer), R

            return fn

        def carry(j):
            def fn(h):
                if "g0" not in state:
                    state["g0"] = self.position(skewer) + self.rotation(skewer)[:, 0] * self.grasp_x(skewer)
                g0 = state["g0"]
                p = g0 + (grip_goal - g0) * (j / legs)
                grip_pt = np.array([p[0], p[1], z_carry if j > 0 else max(g0[2], z_carry)])
                return self.centre_for_grip(grip_pt, R_rack, skewer), R_rack

            return fn

        corr = dict(bias=np.zeros(3), n=0)
        above = target + [0, 0, 0.006]

        def correct(h):
            error = target - self.position(skewer)
            corr["n"] += 1
            if np.linalg.norm(error) > 0.025:
                raise SkillError(f"rack pose error {np.linalg.norm(error):.4f} m exceeds the 25 mm correction bound")
            corr["bias"] = corr["bias"] + error
            if np.linalg.norm(corr["bias"]) > 0.03:
                raise SkillError("rack pose correction bias exceeds 30 mm")
            h._emit("marsh_rack_pose_correction", attempt=corr["n"], error_m=error.tolist(), bias_m=corr["bias"].tolist())

        axis = R_rack[:, 0]

        real_layout = self.resolved.get("real_layout_contract")
        floor = (self.rack_payload_clearance_height(skewer, self.runtime.items[item]["marshmallow"], R_rack, z_carry)
                 if real_layout else z_carry)
        guide = dict(item=skewer, height_m=floor, authored_height_m=z_carry,
                     rotation=R_rack.tolist(), grasp_x_m=self.grasp_x(skewer))

        def end_carry_alignment(h):
            if not guide.get("application_logged"):
                return
            import mujoco
            mujoco.mj_kinematics(h.model, h.data)
            side = h.holding(skewer)
            wrist_position, wrist_rotation = h._hand_pose(side)
            position, rotation = self.position(skewer), self.rotation(skewer)
            h.attached[skewer] = (side, wrist_rotation.T @ (position - wrist_position),
                                  wrist_rotation.T @ rotation)
            h._emit("flat_human_carry_alignment_end", item=skewer, new_attachment=False,
                    **{key: value for key, value in guide.items() if key.startswith("maximum_")})

        def witness(h):
            p, rod_axis = self.position(skewer), self.rotation(skewer)[:, 0]
            lateral, along = float(p[1] - target[1]), float(np.dot(p - target, axis))
            height = float(p[2] - target[2])
            h._emit("marsh_rack_release_witness", rack=rack, lateral_m=lateral, along_m=along,
                    height_above_tangent_m=height, axis_dot=float(np.dot(rod_axis, axis)),
                    position=p.tolist(), target=target.tolist(), food_in_heat=not self.outside_heat(self.food_point(skewer)))
            if abs(lateral) > 0.007 or abs(along) > 0.02 or not -0.004 <= height <= 0.012 or float(
                    np.dot(rod_axis, axis)) < 0.98:
                raise SkillError("rack release requires the rod over both apex lines, blunt end toward the placer")
            h.retract = False

        return [
            *self.rack_lean_phase(),
            self.steps("turn loaded skewer to the rack axis at the supply, blunt end toward the person",
                       [self.pose_step(skewer, turn(j)) for j in range(1, turn_legs + 1)], item=skewer),
            *self.flat_rack_approach(lambda h: h.frame.point(grip_goal), skewer),
            self.tolerance((self.runtime.package["runtime"].get("skills") or {}).get("rack_carry_tolerance_m")),
            dict(self.steps("carry loaded skewer straight in to the rack",
                            [self.pose_step(skewer, carry(j), trust_rad=trust_rad) for j in range(legs + 1)],
                            item=skewer),
                 **({"flat_carry_alignment": guide} if real_layout else {})),
            self.call(end_carry_alignment),
            self.tolerance(float(((self.runtime.package["runtime"].get("skills") or {}).get(
                "rack_place_tolerance_by_side") or {}).get(self.band.side, 0.005))),
            self.steps("hover skewer over the rack position",
                       [self.object_to(skewer, lambda h: target + [0, 0, hover], object_rotation=R_rack)], item=skewer),
            self.steps("lower skewer onto both apex lines",
                       [self.object_to(skewer, lambda h: above, object_rotation=R_rack)], item=skewer),
            self.pause(0.15),
            *[phase for _ in range(2) for phase in (
                self.call(correct),
                self.steps("correct measured rack pose",
                           [self.object_to(skewer, lambda h: above + corr["bias"], object_rotation=R_rack)],
                           item=skewer))],
            self.tolerance(None),
            self.pause(0.15),
            self.call(witness),
            self.steps("release skewer on the rack", [grip(holder(skewer), 1.0)], item=skewer),
            self.steps("withdraw open hand vertically", [up(lambda h: hand, 0.06)]),
            self.call(lambda h: setattr(h, "retract", True)),
            self.dwell("skewer supported by both racks", self.satisfied("PlaceOnRack", item, binding), 0.8, 2.5),
        ]

    def exit_food_y(self):
        zone = self.heat_zone()
        R = np.asarray(zone.rot, float)
        half = np.asarray(zone.half, float)
        y_min = float(zone.center[1] - np.abs(R[1]) @ half)
        return y_min - float(self.runtime.rack_cfg.get("exit_margin_y_m", 0.045))

    HAND_FOOTPRINT_BACK_M = 0.32
    HAND_FOOTPRINT_HALF_WIDTH_M = 0.07

    def overhead_bottom_z(self, h, rack):
        """Lowest bottom (world z) of the Grill lamp head and knob collision geoms above this actor's hand footprint at
        rack ``rack`` (None when nothing hangs over it: the robot-side person's hand stays on the robot side)."""
        rt = self.runtime
        m, d = rt.model, rt.data
        if not hasattr(self, "_overhead_geoms"):
            tags = tuple(rt.prefix + t for t in ("grill_head", "grill_knob"))
            self._overhead_geoms = [g for g in range(m.ngeom) if (m.geom(g).name or "").startswith(tags)
                                    and (int(m.geom_contype[g]) or int(m.geom_conaffinity[g]))]
        grip = self.rack_grip(rack)
        base_x = float(h.data.xpos[h.model.body("base").id][0])
        back = np.sign(base_x - grip[0]) * self.HAND_FOOTPRINT_BACK_M
        x_lo, x_hi = sorted((float(grip[0]), float(grip[0] + back)))
        y = float(self.w(self.rack_slot(rack)["skewer_center_xyz_m"])[1])
        y_lo, y_hi = y - self.HAND_FOOTPRINT_HALF_WIDTH_M, y + self.HAND_FOOTPRINT_HALF_WIDTH_M
        bottoms = []
        for g in self._overhead_geoms:
            size, kind = np.asarray(m.geom_size[g], float), int(m.geom_type[g])
            local = {6: size, 5: np.array([size[0], size[0], size[1]]), 4: size, 2: np.full(3, size[0]),
                     3: np.array([size[0], size[0], size[1] + size[0]])}.get(kind)
            if local is None:
                continue
            half = np.abs(d.geom_xmat[g].reshape(3, 3)) @ local
            c = d.geom_xpos[g]
            if c[0] + half[0] < x_lo or c[0] - half[0] > x_hi or c[1] + half[1] < y_lo or c[1] - half[1] > y_hi:
                continue
            bottoms.append(float(c[2] - half[2]))
        return min(bottoms) if bottoms else None

    def rack_hand_lifts(self, h, rack):
        """(empty-hand hover above the pinch point, loaded lift of the rod above its rack axis) for rack removal.

        Defaults: hover 0.08 m (cross above racked rods) and lift = rack.approach_height_m. When the lamp
        head or knob hangs over this actor's hand, both are capped so the top of the hand stays under that bottom
        (rack.hand_top_above_rod_m), but never below the floors that clear racked rods and neighbouring marshmallows
        (rack.under_head_hover_floor_m, rack.under_head_lift_floor_m). In a solo run at rack 2 the hand sat 12-20 mm in the
        head band while pinching; the +0.05 m slide pressed it 26-36 mm into the head and knob box, it sprang over the
        knob and threw the rod 8 cm up into the head (5.49 mm, 119.6 s)."""
        cfg = self.runtime.rack_cfg
        approach, _ = self.rack_heights()
        floor = float(cfg.get("under_head_lift_floor_m", approach))
        hover = 0.08
        hover_floor = float(cfg.get("under_head_hover_floor_m", hover))
        bottom = self.overhead_bottom_z(h, rack)
        if bottom is None:
            row = dict(hover_m=hover, lift_m=approach)
        else:
            rod_z = float(self.w(self.rack_slot(rack)["skewer_center_xyz_m"])[2])
            room = bottom - float(cfg.get("hand_top_above_rod_m", 0.0)) - rod_z
            row = dict(hover_m=float(np.clip(room, hover_floor, hover)), lift_m=float(np.clip(room, floor, approach)),
                       overhead_bottom_z=bottom, room_m=room)
        h._emit("flat_rack_hand_lifts", rack=int(rack), **row)
        return row["hover_m"], row["lift_m"]

    def flat_remove_plan(self, item, binding):
        """Grip the rod at its end toward this person (the blunt end of an own rod, the pointed end of a rod the
        other party placed; both outside the lamp head), lift straight off both racks, slide the rod toward -Y
        (plating side) at the carry height until the marshmallow is outside the heat, then draw the whole rod toward
        the body for a carried waiting pose. The rod keeps its rack axis, measured grip and mounted-food weld."""
        it = self.runtime.items[item]
        skewer, hand = it["skewer"], self.band.rod_hand
        rack = int(binding["rack"])
        state = {}
        rod_z = float(self.w(self.rack_slot(rack)["skewer_center_xyz_m"])[2])
        base_xy = np.asarray(self.human.data.xpos[self.human.model.body("base").id][:2], float).copy()
        end = nearest_end(self.rod_ends(skewer), base_xy)
        self.grip_site[skewer] = end
        if hasattr(self.human, "_emit"):
            self.human._emit("flat_rack_removal_end", item=skewer, end=end, rack=rack)

        def decide_lifts(h):
            state["hover"], state["lift"] = self.rack_hand_lifts(h, rack)

        def lift_rod(fraction):
            def step(h):
                rise = max(0.0, rod_z + fraction * state["lift"] - float(self.position(skewer)[2]))
                return up(holder(skewer), rise)(h)

            return step

        def exit_leg(j, legs=3):
            def fn(h):
                if "c0" not in state:
                    state["c0"], state["R0"] = self.position(skewer), self.level_of(self.rotation(skewer))
                c0, R0 = state["c0"], state["R0"]
                food0 = c0 + R0[:, 0] * self.mount_x
                dy = min(0.0, self.exit_food_y() - float(food0[1]))
                return c0 + np.array([0.0, dy * j / legs, float(rod_z + state["lift"] - c0[2])]), R0

            return fn

        cfg = self.runtime.package["runtime"].get("skills") or {}
        corner = [float(v) for v in cfg.get("rack_removal_pinch_m", [self.paddle_shift, 0.0])]
        low_grasp = cfg.get("human_rack_removal_low_grasp") if self.band.side == "human" else None
        low_grasp = low_grasp if low_grasp and low_grasp.get("enabled", False) else None
        default_grab = self.human.grab_points.get(skewer)
        pair_flow = self.human._continuous_pair_return()

        travel = np.asarray(cfg.get("rack_removal_closure_travel_m", [0.0, 0.0, 0.0]), float)

        def body_sign():
            return 1.0 if float(self.rotation(skewer)[:2, 0] @ (base_xy - self.site(skewer + "_" + end)[:2])) > 0 else -1.0

        def measured():
            return (self.site(skewer + "_" + end) + self.rotation(skewer)[:, 0] * body_sign() * corner[0]
                    + np.array([0.0, 0.0, corner[1]]))

        def closure_travel():
            return self.rotation(skewer)[:, 0] * body_sign() * travel[0] + np.array([0.0, travel[1], travel[2]])

        self.human.grab_points[skewer] = lambda: measured() - 0.5 * closure_travel()
        picking = self.pick(skewer, hand)
        index = next(i for i, phase in enumerate(picking) if phase.get("kind") == "steps")
        phase = dict(picking[index])
        phase.pop("retry_pick", None)
        hover_step = to_point(lambda h: self.human.grab_points[skewer]() + [0.0, 0.0, state["hover"]],
                              lambda h: hand, gripper=1.0)
        approach_steps = [phase["steps"][1]] if pair_flow else [hover_step, phase["steps"][1]]
        picking[index:index + 1] = [dict(phase, steps=approach_steps),
                                    self.call(lambda h: h.grab_points.__setitem__(skewer, measured)),
                                    dict(phase, steps=phase["steps"][2:])]

        def rack_wrist(h):
            if low_grasp:
                from cooke.human.natural_human import top_frame

                direction_h = h.frame.rotation(np.eye(3)) @ np.array([1.0, 0.0, 0.0])
                h.wrist_rotation[hand] = top_frame(hand, direction_h, float(low_grasp["tilt_deg"]),
                                                 float(low_grasp["roll_deg"]))
                state["hover"] = float(low_grasp["approach_above_pinch_m"])
                h._emit("flat_rack_removal_low_grasp", rack=rack, hand=hand, **low_grasp)
            else:
                h.wrist_rotation[hand] = h.frame.rotation(self.rack_ready_wrist(h, hand))

        def low_pregrasp(h):
            return (self.human.grab_points[skewer]() + np.array([-float(low_grasp["pregrasp_back_m"]), 0.0,
                                                                state["hover"]]))

        def default_pinch(h):
            if default_grab is not None:
                h.grab_points[skewer] = default_grab

        def rest_leg(j, legs=3):
            def fn(h):
                if "rest_c" not in state:
                    if not self.outside_heat(self.food_point(skewer)):
                        raise SkillError("bodyward retrieval rest requires native lateral heat exit first")
                    state["rest_c"] = self.position(skewer).copy()
                    state["rest_R"] = self.level_of(self.rotation(skewer))
                    grip_point = self.site(skewer + "_" + end)
                    base = h.data.xpos[h.model.body("base").id]
                    state["rest_pull"] = bodyward_rod_pull(
                        state["rest_R"][:, 0], grip_point, base,
                        min(float(cfg.get("turn_pull_toward_person_m", 0.0)),
                            float(cfg.get("retrieval_rest_max_pull_m", 0.12))))
                    h._emit("flat_retrieval_rest", skewer=skewer, held_end=end,
                            grip_world=grip_point.tolist(), base_world=base.tolist(),
                            start_center_world=state["rest_c"].tolist(),
                            pull_world_m=state["rest_pull"].tolist(),
                            order="lift clear, lateral heat exit, axial bodyward rest")
                return state["rest_c"] + state["rest_pull"] * j / legs, state["rest_R"]

            return fn

        return [
            *self.rack_lean_phase(),
            *self.walk_to_work(lambda h: h.frame.point(self.rack_grip(rack)), hand=hand, grasp=True),
            self.call(decide_lifts),
            self.call(rack_wrist),
            self.steps("lower empty hand then approach horizontally under the head" if low_grasp
                       else "raise empty hand to the rack hover height",
                       [to_point(lambda h: np.array([*h.frame.world_point(h.body.pinch(hand))[:2],
                                                     float(self.human.grab_points[skewer]()[2] + state["hover"])]),
                                 lambda h: hand, gripper=1.0),
                        *([to_point(low_pregrasp, lambda h: hand, gripper=1.0)] if low_grasp else []),
                        to_point(lambda h: self.human.grab_points[skewer]() + [0.0, 0.0, state["hover"]],
                                 lambda h: hand, gripper=None if pair_flow else 1.0)]),
            *picking,
            self.steps("lift skewer straight off both racks", [lift_rod(0.5), lift_rod(1.0)], item=skewer),
            self.call(default_pinch),
            self.steps("slide the marshmallow out of the heat toward the plating side",
                       [self.pose_step(skewer, exit_leg(j)) for j in range(1, 4)], item=skewer),
            self.dwell("skewer off the rack and marshmallow outside the heat",
                       self.satisfied("RemoveFromRack", item, binding), 0.1, 1.0),
            self.steps("draw the cleared rod axially toward the body for a carried rest",
                       [self.pose_step(skewer, rest_leg(j), trunk_weight=float(cfg.get(
                           "retrieval_rest_trunk_weight", 2.0))) for j in range(1, 4)], item=skewer),
        ]

    def remaining_rack_pull(self, h, skewer):
        """Remaining original assembly pull after observed axial retreat, with no extra persistent/checkpoint state.

        Compare the live food with the rack's authored food plane along the current bodyward rod axis. A stance
        move before the turn can carry the rod too, so measure this at turn entry rather than cache a nominal credit.
        """
        requested = float((self.runtime.package["runtime"].get("skills") or {}).get(
            "turn_pull_toward_person_m", 0.0))
        axis = self.level_of(self.rotation(skewer))[:, 0]
        base = h.data.xpos[h.model.body("base").id]
        grip_point = self.position(skewer) + axis * self.grasp_x(skewer)
        toward = bodyward_rod_pull(axis, grip_point, base, 1.0)
        length = float(np.linalg.norm(toward))
        if length < 1e-8:
            return 0.0
        toward /= length
        food = self.food_point(skewer)
        references = [self.w(slot["skewer_center_xyz_m"]) + axis * self.mount_x
                      for slot in self.resolved["rack"]["slots"]]
        reference = min(references, key=lambda p: float(np.linalg.norm((food - p) - toward * ((food - p) @ toward))))
        achieved = max(0.0, float((food - reference) @ toward))
        return max(0.0, requested - achieved)

    def turn_about_food(self, skewer, R_goal, name, legs=6, pull_m=0.0):
        """Turn the held rod about its marshmallow (outside the heat) to ``R_goal`` (callable). ``pull_m``: the
        marshmallow also moves this far along world x toward the person over the turn (runtime.yaml
        skills.turn_pull_toward_person_m). Turned in place over the plate edge, the plating-direction grip ended about
        0.6 m in front of the pelvis at the 26 deg lean and the 60 deg trunk-rotation limit; the replanned path swept
        the marshmallow into the plate wall (solo runs at 71.9 s and 72.9 s). Pulled toward the person it ends
        where the same grip is taken at the supply board. The marshmallow keeps its y, so it stays outside the heat."""
        state = {}

        def leg(j):
            def fn(h):
                if "food" not in state:
                    state["food"] = self.food_point(skewer)
                    if not self.outside_heat(state["food"]):
                        raise SkillError("turn requires the marshmallow outside the heat")
                    state["slerp"] = Slerp([0, 1], Rotation.from_matrix([self.rotation(skewer), R_goal()]))
                    base = h.data.xpos[h.model.body("base").id]
                    distance = float(pull_m(h) if callable(pull_m) else pull_m)
                    state["pull"] = np.array([np.sign(base[0] - state["food"][0]) * distance, 0.0, 0.0])
                R = state["slerp"](j / legs).as_matrix()
                return self.centre_for_food(state["food"] + state["pull"] * j / legs, R), R

            return fn

        return self.steps(name, [self.pose_step(skewer, leg(j)) for j in range(1, legs + 1)], item=skewer)

    def pre_turn_stance(self, skewer, R_goal, hand):
        """Stand for the turn about the marshmallow before making it. The turn moves the rod hand about 0.22 m along -X and
        0.22 m sideways relative to the body; from the removal stance (shoulder in line with the rack paddle) the end
        of the turn lay 0.33 m outside the right shoulder: the trunk twisted 60 deg, the replanned path swept the
        marshmallow 5.8 mm into the plate wall (a solo run, 71.9 s). Walk so the rod-hand shoulder sits midway
        between the grip before and after the turn (the walk carries the rod), then put the rod back over its exit
        point (the marshmallow stays outside the heat throughout), so the same turn starts medial and ends lateral."""
        from cooke.human.natural_human import SHOULDER_X

        state = {}

        def decide(h):
            c0, R0 = self.position(skewer).copy(), self.rotation(skewer).copy()
            Rg = np.asarray(R_goal(), float)
            grip0 = c0 + R0[:, 0] * self.grasp_x(skewer)
            grip1 = self.centre_for_food(self.food_point(skewer), Rg) + Rg[:, 0] * self.grasp_x(skewer)
            sign = 1.0 if hand == "l" else -1.0
            lat0, lat1 = self.lateral(h, h.frame.point(grip0)), self.lateral(h, h.frame.point(grip1))
            stand = 0.5 * (lat0 + lat1) - sign * SHOULDER_X
            now = self.lateral(h, h.natural.stance())
            walk = abs(stand - now) > 0.05
            piece = float((self.runtime.package["runtime"].get("skills") or {}).get("pre_turn_walk_piece_m", 1.0))
            n = min(self.PRE_TURN_PIECES, max(1, int(np.ceil(abs(stand - now) / piece)))) if walk else 0
            stances = [self.stance_beside_home(h, now + (stand - now) * (k + 1) / n) for k in range(n)]
            state.update(c0=c0, R0=R0, walk=walk, stances=stances)
            h._emit("flat_pre_turn_stance", walk=walk, stance_lateral_m=now, target_lateral_m=stand,
                    grip_lateral_before_m=lat0, grip_lateral_after_m=lat1, pieces=n)

        def piece_stance(k):
            return lambda h: h.force_next_stance(state["stances"][k] if k < len(state["stances"]) else None)

        def put_back(k):
            move = self.pose_step(skewer, lambda h: (state["c0"], state["R0"]))
            return lambda h: move(h) if k == 0 or k < len(state["stances"]) else None

        slow = float((self.runtime.package["runtime"].get("skills") or {}).get("put_back_slowdown", 1.0))

        def set_slowdown(h):
            state["slowdown"] = h.slowdown
            h.slowdown = state["slowdown"] * slow

        phases = [self.call(decide), self.call(set_slowdown)]
        for k in range(self.PRE_TURN_PIECES):
            phases += [dict(kind="stance", side=lambda h: hand, max_step=0.55, point=piece_stance(k)),
                       self.steps("return the rod over its exit point", [put_back(k)], item=skewer)]
        return phases + [self.call(lambda h: setattr(h, "slowdown", state["slowdown"]))]

    PRE_TURN_PIECES = 3

    def low_rod_lift(self, skewer):
        """Raise a rod held down among the board food straight up before any walk or turn carries it sideways.

        The pre-turn walk carries the held rod with the body and the turn sweeps it about the marshmallow; both assume
        the rod starts at carry height (off the rack or after a recovery lift). A rod still at board height after a
        partial recovery (an H+R run, 133.8 s: grasped on the board, its certified lift declined) was dragged 9 cm
        sideways at 15 mm above the worktop through the neighbouring finished s'more and undid it. Lift vertically,
        keeping the held orientation, to skills.assembly_low_rod_lift_rel_z_m above the worktop, or higher when a
        fixture or food top under the rod's footprint needs it (the heater plate lip under a 0.4 m rod, in a
        fixture), capped at assembly_low_rod_lift_max_rel_z_m. Rods already above that height minus 15 mm take no
        step, so the ordinary rack-to-plate flow is unchanged."""
        cfg = self.runtime.package["runtime"].get("skills") or {}
        lift = float(cfg.get("assembly_low_rod_lift_rel_z_m", 0.10))
        cap = float(cfg.get("assembly_low_rod_lift_max_rel_z_m", 0.16))
        clear = float(cfg.get("assembly_low_rod_lift_clearance_m", 0.02))
        state = {}

        def footprint_top(h, c0, R0):
            """Highest collidable top (world z) whose AABB lies under the level rod strip, Human/Robot/payload aside."""
            import mujoco
            m, d = h.model, h.data
            marsh = next(it["marshmallow"] for it in self.runtime.items.values() if it["skewer"] == skewer)
            own = set(h.item_geoms.get(skewer, ())) | set(h.item_geoms.get(marsh, ()))
            skip_roots = {int(m.body_rootid[m.body("base").id])}
            skip_roots |= {int(m.body_rootid[b]) for b in range(m.nbody) if (m.body(b).name or "").startswith("yam_")}
            axis = np.array([R0[0, 0], R0[1, 0], 0.])
            axis /= max(float(np.linalg.norm(axis)), 1e-9)
            side = np.array([-axis[1], axis[0], 0.])
            half_len = float(self.resolved["skewer"]["length_m"]) / 2
            ends = np.array([c0 + axis * half_len, c0 - axis * half_len])
            lo, hi = ends[:, :2].min(axis=0) - clear, ends[:, :2].max(axis=0) + clear
            ceiling = self.surface + cap
            top = self.surface
            for g in range(m.ngeom):
                if (g in own or not (m.geom_contype[g] or m.geom_conaffinity[g])
                        or int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE)
                        or int(m.body_rootid[m.geom_bodyid[g]]) in skip_roots):
                    continue
                R = d.geom_xmat[g].reshape(3, 3)
                centre = d.geom_xpos[g] + R @ m.geom_aabb[g, :3]
                half = np.abs(R) @ m.geom_aabb[g, 3:]
                g_top, g_bottom = float(centre[2] + half[2]), float(centre[2] - half[2])
                if g_top > ceiling + .05 or g_bottom > ceiling or g_top <= c0[2] - .05:
                    continue
                if np.all(centre[:2] + half[:2] >= lo) and np.all(centre[:2] - half[:2] <= hi):
                    top = max(top, g_top)
            return top

        def low(h):
            if "start" not in state:
                c0, R0 = self.position(skewer).copy(), self.rotation(skewer).copy()
                top = footprint_top(h, c0, R0)
                target = float(np.clip(max(lift, top - self.surface + clear), lift, cap))
                state.update(start=(c0, R0), target=target, low=bool(c0[2] - self.surface < target - 0.015))
                row = dict(item=skewer, t=float(self.data.time), start_rel_z_m=float(c0[2] - self.surface),
                           target_rel_z_m=target, footprint_top_rel_z_m=top - self.surface, applied=state["low"],
                           scope="vertical lift of the held rod before sideways motion; no goal credit")
                h._emit("flat_assembly_low_rod_lift", **row)
                if state["low"]:
                    self.runtime.events.append(dict(kind="flat_assembly_low_rod_lift", **row))
            return state["low"]

        def leg(j, legs=2):
            def fn(h):
                c0, R0 = state["start"]
                z = c0[2] + (self.surface + state["target"] - c0[2]) * j / legs
                return np.array([c0[0], c0[1], z]), R0
            return fn

        moves = [self.pose_step(skewer, leg(j)) for j in (1, 2)]
        return [self.call(low),
                self.steps("lift the low held rod straight up clear of the board food",
                           [lambda h, m=m: m(h) if state.get("low") else None for m in moves], item=skewer)]

    def midair_regrasp(self, skewer, carry_grasp=None):
        """A rod taken off the rack with the low horizontal grasp is re-gripped in mid-air
        before the assembly carry. With the rod already turned across the body outside the heat, the free hand pinches
        the shaft (runtime.yaml skills.human_midair_regrasp.free_hand_from_tip_m from the tip, between the marshmallow
        and the rod hand), the rod passes to it (kinematic re-bind at the measured pinch, grab radius unchanged), the
        rod hand opens, rises and closes again on the paddle with the standard top grasp (the rack-ready wrist relative
        to the rod, as PlaceOnRack / the supply pick hold it), the rod passes back and the free hand opens and rises.
        Nothing is set down (a roasted marshmallow would stick). Rods held in any other grasp skip every step."""
        from cooke.human import human_eef as he

        cfg = (self.runtime.package["runtime"].get("skills") or {}).get("human_midair_regrasp") or {}
        rod = self.band.rod_hand
        free = "l" if rod == "r" else "r"
        min_dev = float(cfg.get("min_relation_deviation_deg", 180.0))
        u = float(cfg.get("free_hand_from_tip_m", 0.09))
        hover = float(cfg.get("approach_above_m", 0.04))
        free_dz = float(cfg.get("free_hand_approach_dz_m", hover))
        free_roll = cfg.get("free_hand_roll_deg")
        rise = float(cfg.get("rod_hand_rise_m", 0.04))
        free_rise = float(cfg.get("free_hand_rise_m", 0.06))
        back = float(cfg.get("rod_hand_away_m", 0.0))
        state = dict(on=False)

        def shaft_point():
            return self.site(skewer + "_tip") - self.rotation(skewer)[:, 0] * u

        def paddle_point():
            return self.human.grab_points[skewer]()

        def away():
            v = paddle_point() - shaft_point()
            v[2] = 0.0
            return v / max(float(np.linalg.norm(v)), 1e-9)

        def pose():
            return self.position(skewer).copy(), self.rotation(skewer).copy()

        def drift(start):
            p, R = pose()
            turn = float(np.degrees(np.arccos(np.clip((np.trace(start[1].T @ R) - 1) / 2, -1, 1))))
            return dict(rod_shift_m=float(np.linalg.norm(p - start[0])), rod_turn_deg=turn)

        def setup(h):
            if not cfg.get("enabled", False) or h.held_side(skewer) != rod:
                return
            state["W"] = self.carry_top_wrist(h, skewer, rod, carry_grasp)
            W_now = h._hand_pose(rod)[1]
            deviation = float(np.degrees(np.arccos(np.clip((np.trace(W_now.T @ state["W"]) - 1) / 2, -1, 1))))
            state["on"] = deviation > min_dev
            h._emit("flat_midair_regrasp_decision", item=skewer, rod_hand=rod, relation_deviation_deg=deviation,
                    threshold_deg=min_dev, regrasp=state["on"])
            if not state["on"]:
                return
            h.allowed, h.force_side = [], None
            h.wrist_rotation[rod] = h.frame.rotation(h._hand_pose(rod)[1])
            h.natural.classify(free, skewer)
            h.wrist_rotation[free] = None
            if free_roll is not None:
                from cooke.human.natural_human import top_frame

                p_h = h.frame.point(shaft_point())
                h.wrist_rotation[free] = top_frame(free, h.natural.reach_dir(free, p_h), h.natural.finger_tilt(free, p_h),
                                                   float(free_roll))
            h._disable_contacts(free, skewer)
            state.update(hold={rod: h.measured_pinch(rod).copy()}, start=pose())
            h._emit("flat_midair_regrasp", stage="start", item=skewer, rod_hand=rod, free_hand=free, shaft_from_tip_m=u,
                    shaft_point=shaft_point().tolist(), paddle_point=paddle_point().tolist(),
                    free_point_outside_heat=bool(self.outside_heat(shaft_point())))

        def hold(side):
            return to_point(lambda h: state["hold"][side], lambda h: side)

        def on(step):
            return lambda h: step(h) if state["on"] else None

        def transfer(frm, to, point, stage):
            def fn(h):
                if not state["on"]:
                    return
                target = np.asarray(point(), float).copy()
                gap = float(np.linalg.norm(h.measured_pinch(to) - target))
                if not np.isfinite(gap) or gap > he.GRAB_RADIUS_M:
                    raise SkillError(f"mid-air regrasp: {to} hand is {gap * 100:.1f} cm from its {stage} point")
                saved = h.grab_points.get(skewer)
                h.grab_points[skewer] = lambda: target
                h._detach(skewer)
                h.body.held[frm] = None
                h.natural.carried_grasps.pop(frm, None)
                try:
                    h._attach(to, skewer)
                finally:
                    if saved is not None:
                        h.grab_points[skewer] = saved
                h.natural.adopt_grasp(to, skewer)
                h.wrist_rotation[to] = h.frame.rotation(h._hand_pose(to)[1])
                state["hold"] = {to: h.measured_pinch(to).copy()}
                h._emit("flat_midair_regrasp", stage=stage, item=skewer, from_hand=frm, to_hand=to, gap_m=gap,
                        clearance=self.hand_clearance(h, skewer.replace("_skewer_", "_marshmallow_"), free),
                        **drift(state["start"]),
                        approximation="kinematic re-bind at the measured pinch")
            return fn

        def standard_wrist(h):
            if not state["on"]:
                return
            h.natural.classify(rod, skewer)
            W = self.rotation(skewer) @ state["start"][1].T @ state["W"]
            h.wrist_rotation[rod] = h.frame.rotation(W)
            h._emit("flat_midair_regrasp", stage="standard_wrist", item=skewer, wrist=W.tolist(), **drift(state["start"]))

        def log(stage):
            def fn(h):
                if state["on"]:
                    h._emit("flat_midair_regrasp", stage=stage, item=skewer, **drift(state["start"]))
            return fn

        def finish(h):
            if not state["on"]:
                return
            h.wrist_rotation[free] = None
            h.body.engaged[free] = None
            h._emit("flat_midair_regrasp", stage="done", item=skewer, **drift(state["start"]))

        return [
            self.call(setup),
            self.steps("free hand pinches the shaft beside the rod hand",
                       [on(both(hold(rod), to_point(lambda h: shaft_point() + [0, 0, free_dz], lambda h: free,
                                                    gripper=1.0))),
                        on(both(hold(rod), to_point(lambda h: shaft_point(), lambda h: free, gripper=1.0))),
                        on(both(hold(rod), grip(lambda h: free, 0.0)))]),
            self.call(log("free_hand_closed")),
            self.call(transfer(rod, free, shaft_point, "to_free_hand")),
            self.steps("rod hand opens and rises off the paddle",
                       [on(both(hold(free), grip(lambda h: rod, 1.0))),
                        on(both(hold(free), to_point(lambda h: h.measured_pinch(rod) + [0, 0, rise] + away() * back,
                                                     lambda h: rod)))]),
            self.call(log("rod_hand_released")),
            self.call(standard_wrist),
            self.steps("rod hand re-grips the paddle with the standard top grasp",
                       [on(both(hold(free), to_point(lambda h: paddle_point() + [0, 0, hover], lambda h: rod,
                                                     gripper=1.0))),
                        on(both(hold(free), to_point(lambda h: paddle_point(), lambda h: rod, gripper=1.0))),
                        on(both(hold(free), grip(lambda h: rod, 0.0)))]),
            self.call(log("rod_hand_regripped")),
            self.call(transfer(free, rod, paddle_point, "to_rod_hand")),
            self.steps("free hand lets go of the shaft",
                       [on(both(hold(rod), grip(lambda h: free, 1.0))),
                        on(both(hold(rod), to_point(lambda h: h.measured_pinch(free) + [0, 0, free_rise],
                                                    lambda h: free)))]),
            self.call(log("free_hand_released")),
            self.call(finish),
        ]

    def carry_top_wrist(self, h, skewer, rod, carry_grasp=None):
        """Reference grasp: the rack-ready top pinch (fingers along the rod onto the upright paddle) relative to the
        rod's current pose, as PlaceOnRack / the supply pick hold it, seen from the carry stance (walk_to_work puts the
        rod-hand shoulder in line with ``carry_grasp()``). From the turn stance the same rule gave a wrist 31 deg off and
        the rack-1 carry failed at 9.9 deg (s18); from the carry stance it solved (relation probe)."""
        saved_T = h.body.T.copy()
        if carry_grasp is not None:
            from cooke.human.natural_human import SHOULDER_X

            sign = 1.0 if rod == "l" else -1.0
            lateral = self.lateral(h, h.frame.point(np.asarray(carry_grasp(), float))) - sign * SHOULDER_X
            h.natural.set_stance(self.stance_beside_home(h, lateral))
        carried = h.natural.carried_grasps.pop(rod, None)
        kind = (h.natural.kind.get(rod), h.natural.item.get(rod))
        try:
            h.natural.classify(rod, skewer)
            return self.rotation(skewer) @ self.rack_R().T @ self.rack_ready_wrist(h, rod)
        finally:
            h.body.T = saved_T
            h.body.ik.set_base(saved_T)
            if carried is not None:
                h.natural.carried_grasps[rod] = carried
            h.natural.kind[rod], h.natural.item[rod] = kind

    def hand_clearance(self, h, marsh=None, free=None):
        """Diagnostic only (m, capped at 0.2): smallest distance between the two hands' collision geoms and, with
        ``marsh``, between the ``free`` hand and that marshmallow."""
        import mujoco

        m, d = h.model, h.data
        if not hasattr(self, "_hand_geoms"):
            out = {}
            for side in "lr":
                root = h.hand_body[side]
                geoms = []
                for g in range(m.ngeom):
                    b = int(m.geom_bodyid[g])
                    while b > 0 and b != root:
                        b = int(m.body_parentid[b])
                    if b == root and (m.geom_contype[g] or m.geom_conaffinity[g]):
                        geoms.append(g)
                out[side] = geoms
            self._hand_geoms = out
        def gap(A, B):
            return min([0.2] + [float(mujoco.mj_geomDistance(m, d, a, b, 0.2, None)) for a in A for b in B])

        out = dict(hands_m=gap(self._hand_geoms["l"], self._hand_geoms["r"]))
        if marsh is not None:
            body = m.body("prop_" + marsh).id
            food = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == body]
            out["free_hand_marshmallow_m"] = gap(self._hand_geoms[free], food)
        return out

    def end_stance(self, skewer, hand, end_pose, grip_h):
        """Walk (rod carried with the body) to the stance the native planner picks for the carry's END pose, so the
        carry legs need no step. ``end_pose() -> (rod centre, R)``. The planner is asked once with a preview (no motion);
        if it finds no pose, the previous rule applies: rod-hand shoulder in line with the end grip ``grip_h(h)``.
        s20: from the shoulder-aligned stance the last leg needed a natural step back to lateral 0.55 (where the
        person already stood before the walk) and that step dropped the hand 15 cm."""
        from cooke.human.natural_human import SHOULDER_X

        plan = {}

        def decide(h):
            centre, R = end_pose()
            step = self.object_to(skewer, lambda _: np.asarray(centre, float), object_rotation=R)
            saved_wrist = h.wrist_rotation.get(hand)
            cap = {}
            original = type(h)._move

            def capture(by_hand, objects):
                result = original(h, by_hand, objects)
                if result[0] is not None:
                    cap["stance"] = np.asarray(h.natural.stance(), float).copy()
                return result

            h._move = capture
            saved_tol = getattr(h, "placement_tolerance_m", None)
            h.placement_tolerance_m = 0.005
            try:
                ok = bool(h.preview_reach(step))
            finally:
                del h._move
                h.wrist_rotation[hand] = saved_wrist
                h.placement_tolerance_m = saved_tol
            now = np.asarray(h.natural.stance(), float)
            if ok and "stance" in cap:
                goal = cap["stance"]
                moved = float(np.linalg.norm(goal[:2] - now[:2])) > 0.02 or abs(float(goal[2] - now[2])) > 0.02
                plan.update(goal=goal if moved else None, rule="native plan of the carry end pose")
            else:
                sign = 1.0 if hand == "l" else -1.0
                plan.update(goal=self.stance_beside_home(h, self.lateral(h, grip_h(h)) - sign * SHOULDER_X),
                            rule="rod-hand shoulder in line with the end grip (end pose not previewable)")
            h._emit("flat_assembly_end_stance", previewed=ok, stance_now=now.tolist(),
                    goal=None if plan["goal"] is None else np.asarray(plan["goal"]).tolist(), rule=plan["rule"])

        return self.split_long_walk([
            self.call(decide),
            dict(kind="stance", side=lambda h: hand, max_step=0.55, point=lambda h: h.force_next_stance(plan["goal"])),
        ])

    def lower_layer_realign(self, plate, binding):
        """Seat an almost-placed released chocolate on its bottom cracker before the rod is lowered (Human assistance).

        Runs while the Human holds the rod above the plate. Only a released,
        unclaimed chocolate without Robot contact or grasp, outside the heater,
        on a natively placed bottom qualifies. Corrected: horizontal offset to
        the bottom-relative target (lower_layer_realign_min_m..max_m), tilt of
        its broad face against the bottom's (<= lower_layer_realign_max_tilt_deg)
        and seat height (<= lower_layer_realign_max_seat_m). The pose blends
        continuously at the physics cadence (step_m/step_s = 33 mm/s, 30 deg/s),
        so <= 25 mm takes < 1 s and every sub-step is < 1 mm (no teleport).

        A moved layer restarts the native 0.5 s stability window. Without a
        wait the next support check saw ``still_moving`` and failed the admitted
        base (one run, sim 81.5 / 86.0 s). That wait is now the shared bounded
        support settle hold at the next phase boundary
        (``smores.hr_recovery.support_settle_phases``, event
        ``human_support_settle_wait``), which also covers an unmoved but
        still-settling layer; this skill only waits for its own blend to end.
        No goal credit: native checks judge the result.
        """
        rt = self.runtime
        cfg = rt.package["runtime"].get("skills") or {}
        if "lower_layer_realign_max_m" not in cfg:
            return []
        low, high = float(cfg["lower_layer_realign_min_m"]), float(cfg["lower_layer_realign_max_m"])
        step, pause = float(cfg["lower_layer_realign_step_m"]), float(cfg["lower_layer_realign_step_s"])
        speed = step / max(pause, 1e-3)
        tilt_min = float(cfg.get("lower_layer_realign_min_tilt_deg", 2.0))
        tilt_max = float(cfg.get("lower_layer_realign_max_tilt_deg", 20.0))
        seat_min = float(cfg.get("lower_layer_realign_min_seat_m", 0.0015))
        seat_max = float(cfg.get("lower_layer_realign_max_seat_m", 0.010))
        turn_speed = float(cfg.get("lower_layer_realign_turn_deg_s", 30.0))
        actor = str(binding.get("actor", "0"))

        def blocked(name):
            from .repair import partner_conflict
            reach = min(float(np.linalg.norm(self.data.geom_xpos[g][:2]-self.position(name)[:2]))
                        for geoms in self.human.hand_geoms.values() for g in geoms) if self.human.hand_geoms else 0.
            return (name in rt.attached() or partner_conflict(rt, actor, [name])
                    or rt.speed(name) >= .05 or reach > .35)

        def up_normal(R):
            R = np.asarray(R, float)
            axis = int(np.argmax(np.abs(R[2])))
            return R[:, axis] * np.sign(R[2, axis])

        def plan(h):
            entry = rt.sandwiches[int(plate)]
            name, bottom = entry.get("chocolate"), entry.get("bottom")
            if not name or not bottom:
                return
            placed = rt.placed(name, bottom)
            target = np.array(self.slot_targets(plate)["chocolate"], float)
            start, start_R = self.position(name).copy(), np.asarray(self.rotation(name), float).copy()
            offset = target[:2]-start[:2]
            distance = float(np.linalg.norm(offset))
            normal = up_normal(self.rotation(bottom))
            goal_R = level_rotation(start_R, normal)
            tilt = float(np.degrees(Rotation.from_matrix(goal_R @ start_R.T).magnitude()))
            rest = (self.position(bottom) + normal * (min(rt.materials[bottom]["size_xyz_m"])
                                                      + min(rt.materials[name]["size_xyz_m"])) / 2)
            target[2] = float(rest[2])
            seat = float(target[2]-start[2])
            row = dict(kind="human_lower_layer_realign", item=name, plate=int(plate), actor=actor,
                       t=float(self.data.time), offset_m=distance, tilt_deg=tilt, seat_error_m=seat,
                       placement_before=dict(satisfied=bool(placed["satisfied"]), reason=placed.get("reason")),
                       goal_credit=False)
            needed = distance > low or tilt > tilt_min or abs(seat) > seat_min
            bottom_ok = rt.placed(bottom, rt.support.bottom_support(int(plate)))["satisfied"]
            eligible = (needed and bottom_ok and distance <= high and tilt <= tilt_max and abs(seat) <= seat_max
                        and not blocked(name))
            state = dict(done=not eligible)
            settle = dict(kind="hold", name="realign the receiving layer", activity="place")

            def settled(driver):
                if not state["done"]:
                    if blocked(name):
                        state["done"] = True
                        raise SkillError("lower-layer realignment lost its released unowned layer")
                    return False
                return True

            settle["until"] = settled

            def finish(driver):
                after = rt.placed(name, bottom)
                rt.events.append(dict(row, applied=eligible, motion_done=bool(settle.get("met")),
                                      settle="support_settle_wait at the next phase boundary",
                                      final_offset_m=float(np.linalg.norm(target[:2]-self.position(name)[:2])),
                                      placement_after=dict(satisfied=bool(after["satisfied"]),
                                                           reason=after.get("reason")),
                                      t_end=float(self.data.time)))

            if not eligible:
                still = not placed["satisfied"] and placed.get("reason") == "still_moving" and not blocked(name)
                rt.events.append(dict(row, applied=False,
                                      reason="still settling: shared support settle wait at the next phase boundary"
                                      if still else "no correction needed" if not needed else
                                      "outside band or not a released unowned layer on a placed bottom"))
                return
            if not abs(seat) > seat_min:
                target[2] = start[2]
            duration = max(max(distance, abs(seat))/speed, tilt/max(turn_speed, 1e-3), .05)
            settle["timeout"] = duration + .2
            row["duration_s"] = duration
            body = rt.body(name)
            joint = int(self.model.body_jntadr[body])
            address, dof = int(self.model.jnt_qposadr[joint]), int(self.model.jnt_dofadr[joint])

            def install(driver):
                had_own, owned = "_carry" in driver.__dict__, driver.__dict__.get("_carry")
                original = driver._carry
                began = float(self.data.time)

                def remove():
                    if driver.__dict__.get("_carry") is wrapper:
                        if had_own:
                            driver._carry = owned
                        else:
                            del driver.__dict__["_carry"]

                def wrapper(*args, **kwargs):
                    result = original(*args, **kwargs)
                    if state["done"] or not driver.queue or driver.queue[0] is not settle:
                        state["done"] = True
                        remove()
                        return result
                    fraction = (float(self.data.time)-began)/duration
                    p, R = layer_realign_pose(start, start_R, target, goal_R, fraction)
                    q = Rotation.from_matrix(R).as_quat()
                    self.data.qpos[address:address+3] = p
                    self.data.qpos[address+3:address+7] = q[[3, 0, 1, 2]]
                    self.data.qvel[dof:dof+6] = 0.
                    if fraction >= 1.:
                        state["done"] = True
                        remove()
                    return result

                driver._carry = wrapper

            h.queue[:0] = [self.call(install), settle, self.call(finish)]

        return [self.call(plan)]

    def flat_assemble_plan(self, item, binding):
        """Carry along the authored plating axis (X, slots in a Y row), with the held end toward the person.
        Any turn happens outside the heat; the retained rod is released only after lowering onto the base."""
        skewer = self.runtime.items[item]["skewer"]
        plate = int(binding["plate"])
        hand = self.band.rod_hand
        targets = lambda: self.slot_targets(plate)  # noqa: E731
        frame = lambda: self.held_frame(self.slot_frame(plate), skewer)  # noqa: E731
        held_point = lambda: np.asarray(targets()["skewer_center"]) + frame()[:, 0] * self.grasp_x(skewer)  # noqa: E731
        state = {}
        from .finalization import HumanFinalization
        from .far_base import pre_layer_pull
        finalization = HumanFinalization(
            self, skewer, lambda: (np.asarray(targets()["skewer_center"]) + [0, 0, .003], frame()),
            payload=(skewer, self.runtime.items[item]["marshmallow"]),
            restore=dict(hold_stance=False, retract=True, placement_tolerance_m=None))
        skills_cfg = self.runtime.package["runtime"].get("skills") or {}
        if "assembly_final_alignment_max_translation_m" in skills_cfg:
            finalization.translation_m = float(skills_cfg["assembly_final_alignment_max_translation_m"])
            finalization.rotation_deg = float(skills_cfg["assembly_final_alignment_max_rotation_deg"])
            finalization.speed_m_s = float(skills_cfg["assembly_final_alignment_speed_m_s"])

        def witness(stage):
            def observe(h):
                from .pose_contract import object_tracking

                position = np.asarray(targets()["skewer_center"]) + [0, 0, 0.003]
                row = object_tracking(self.position(skewer), self.rotation(skewer), position, frame())
                row.update(item=skewer, stage=stage, captured_sim_time_s=float(self.data.time),
                           actor=str(binding.get("actor", "0")), plate=plate,
                           frame_world_to_person=h.frame.R.tolist(),
                           authored_world_rotation=self.slot_frame(plate).tolist(),
                           held_end_world_rotation=frame().tolist())
                cfg = self.runtime.package["runtime"].get("skills") or {}
                row.update(tracking_is_diagnostic=True,
                           within_authored_tracking=(
                               row["position_error_m"] <= float(cfg.get("assembly_tracking_max_position_m", .01))
                               and row["rotation_error_deg"] <= float(cfg.get("assembly_tracking_max_rotation_deg", 10.))))
                if skewer in h.attached:
                    side, relative_position, relative_rotation = h.attached[skewer]
                    wrist_position, wrist_rotation = h._hand_pose(side)
                    requested_wrist = frame() @ relative_rotation.T
                    row.update(hand=side, measured_wrist_world_rotation=wrist_rotation.tolist(),
                               requested_wrist_world_rotation=requested_wrist.tolist(),
                               requested_wrist_person_rotation=h.frame.rotation(requested_wrist).tolist(),
                               reconstructed_from_grasp=object_tracking(
                                   wrist_position + wrist_rotation @ relative_position,
                                   wrist_rotation @ relative_rotation, position, frame()))
                h._emit("flat_assembly_pose_tracking", **row)
                self.runtime.events.append(dict(kind="flat_assembly_pose_tracking", **row))

            return self.call(observe)

        def lower_speed(h):
            state["lower_slowdown"] = h.slowdown
            factor = float((self.runtime.package["runtime"].get("skills") or {}).get("assembly_lower_slowdown", 1.0))
            h.slowdown = state["lower_slowdown"] * factor
            h._emit("flat_assembly_lower_slowdown", factor=factor, effective=h.slowdown,
                    scope="final lowering only; original speed restored before release")

        def carry(j, legs=4):
            def fn(h):
                if "c0" not in state:
                    state["c0"] = self.position(skewer).copy()
                c0 = state["c0"]
                goal = np.asarray(targets()["skewer_center"]) + [0, 0, 0.10]
                z = max(c0[2], goal[2])
                p = c0 + (goal - c0) * j / legs
                return np.array([p[0], p[1], z if j < legs else goal[2]]), frame()

            return fn

        return [
            witness("before_turn"),
            *self.low_rod_lift(skewer),
            *self.pre_turn_stance(skewer, frame, hand),
            self.turn_about_food(skewer, frame, "turn roasted skewer to the plating direction outside the heat",
                                 pull_m=lambda h: self.remaining_rack_pull(h, skewer)),
            witness("after_turn"),
            *self.midair_regrasp(skewer, carry_grasp=held_point),
            pre_layer_pull(self, "AssembleSkewer", item, binding),
            *self.end_stance(skewer, hand, lambda: (np.asarray(targets()["skewer_center"]) + [0, 0, 0.003], frame()),
                             lambda h: h.frame.point(held_point())),
            self.steps("carry oriented loaded skewer above the flat board",
                       [self.pose_step(skewer, carry(j)) for j in range(1, 4)], item=skewer),
            self.call(lambda h: setattr(h, "hold_stance", True)),
            self.steps("carry oriented loaded skewer above the flat board",
                       [self.pose_step(skewer, carry(4))], item=skewer),
            witness("after_carry"),
            *self.lower_layer_realign(plate, binding),
            self.tolerance(0.005),
            self.call(lower_speed),
            self.steps("lower marshmallow onto the base with the rod retained",
                       [self.object_to(skewer, lambda h: targets()["skewer_center"] + [0, 0, 0.003],
                                       object_rotation=frame)], item=skewer),
            self.call(lambda h: setattr(h, "slowdown", state["lower_slowdown"])),
            witness("before_final_alignment"),
            self.tolerance(None),
            self.call(lambda h: setattr(h, "retract", False)),
            *finalization.phases(
                self.steps("release loaded skewer on shared base", [grip(holder(skewer), 1.0)], item=skewer),
                self.steps("withdraw open hand clear of retained rod", [up(lambda h: hand, 0.03)])),
            witness("after_unassisted_release"),
            self.call(lambda h: setattr(h, "hold_stance", False)),
            self.steps("withdraw empty hand from retained rod", [up(lambda h: hand, 0.07)]),
            self.call(lambda h: setattr(h, "retract", True)),
            self.dwell("roasted marshmallow stably supported by its base",
                       self.satisfied("AssembleSkewer", item, binding), 0.5, 4.0),
            witness("settled"),
        ]

    def flat_putdown_plan(self, item, binding):
        """Admit a bounded, measured-grasp Human route, then use native release/dwell.

        Orientation is a candidate choice. There is no mandatory food-pivot
        turn before a reachable stance, and no occupied-lane fallback.
        """
        from .discard_motion import DiscardMotion

        return DiscardMotion(self, item, binding).phases()

    def putdown_lane_x(self, zone, skewer):
        """Compatibility name for the original Y-rod lanes; new callers use the transverse lane coordinate."""
        return self.putdown_lane(zone, skewer)

    def putdown_lane(self, zone, skewer):
        """First free transverse coordinate: x for Y rods, y for X rods. Same clearance and deterministic
        fallback in either frame; ignore held objects and occupants >= 6 cm above the worktop."""
        transverse = 1 if zone.get("lanes_y_m") else 0
        key = "y" if transverse else "x"
        lanes = zone.get(f"lane_order_{key}_m") or zone[f"lanes_{key}_m"]
        held = set(self.human.attached) if getattr(self, "human", None) is not None else set()
        occ = []
        for it in self.runtime.items.values():
            for name in (it.get("skewer"), it.get("marshmallow")):
                if not name or name == skewer or name in held:
                    continue
                if it.get("skewer") == skewer:
                    continue
                p = self.position(name)
                if p[2] - self.surface < 0.06:
                    occ.append((float(p[0]), float(p[1])))
        along = 1 - transverse
        cy, sy = float(zone["center_xy_m"][along]), float(zone["size_xyz_m"][along])
        half = 0.75 * float(zone.get("lane_pitch_m", 0.06))
        projected = [(p[transverse], p[along]) for p in occ]
        lane = choose_putdown_lane(lanes, projected, (cy - sy / 2 - 0.05, cy + sy / 2 + 0.05), half)
        if hasattr(self.human, "_emit"):
            self.human._emit("flat_putdown_lane", side=self.band.side, lane_axis=key,
                             **{f"lane_{key}_m": lane, f"lanes_{key}_m": list(lanes)}, occupied_xy=occ)
        return lane


RECIPE_PROCESS_OPTIONS = ("top_cracker",)


def _runtime_factory(*, model, data, resolved, surface, spec, N, K, sides, extensions=(), process=None):
    package = load_package(ROOT / spec.task_dir)
    if process:
        unknown = set(process) - set(RECIPE_PROCESS_OPTIONS)
        if unknown:
            raise ValueError(f"unknown smores recipe options {sorted(unknown)}")
        package["runtime"]["process"] = {**(package["runtime"].get("process") or {}),
                                         **{key: bool(value) for key, value in process.items()}}
    return FlatRuntime(model, data, resolved, surface, package=package, N=N, K=K,
                       sides=sides, support=spec.support_factory(resolved=resolved, spec=spec), extensions=extensions,
                       supply_need_per_side=spec.supply_need_per_side)


def _skills_factory(**kwargs):
    kwargs.pop("spec", None)
    return FlatSkills(**kwargs)


def _support_factory(*, resolved, spec):
    return FlatSupport(resolved["plating"].get("support_geom", "flat_board_floor"))


def product_layers(chocolate=True, top_cracker=True):
    """Bottom-to-top layers of one finished s'more under the selected process flags."""
    return (["cracker"] + (["chocolate"] if chocolate else []) + ["marshmallow on its rod"]
            + (["cracker"] if top_cracker else []))


def presentation(episode):
    w = thermal_window(episode.get("thermal") or {})
    people = 2 if episode.get("condition") == "HH" else 1
    choco = (episode.get("process") or {}).get("chocolate", True)
    top = {**(episode.get("process") or {}), **(episode.get("recipe_options") or {})}.get("top_cracker", True)
    layers = " / ".join(product_layers(choco, top))
    return dict(
        title="Grill s'mores (flat board) · " + ("Human + Human" if people == 2 else "Human solo"),
        goal=(f"smores_flat, N={episode['N']}, K={episode['K']}: roast each preloaded marshmallow under the "
              f"top lamp (rack grip toward the robot), take it out with {w['success']:g} <= dose < {w['fall']:g} s at "
              f"a valid heat exit (intact underdone rods may reheat with cumulative dose), then stack {layers} "
              f"in one row on the flat board. Stages: browning "
              f"from {w['browning']:g} s, brown at {w['success']:g} s, deep brown {w['deep']:g} s (still a success), "
              f"wings droop from {w['droop']:g} s (visual), falls at {w['fall']:g} s."),
        evidence=("Rule proxy (StateEngine/HumanAgent), no model or stub calls. Success only from native goal "
                  "predicates; a fall fails that roast (no spares); dropped ingredients are re-picked or replaced; "
                  "failed skewers are put down between the supply boards. Official AUC/S/B unavailable."))


SPEC = register_task(TaskSpec(
    task_id=TASK_ID, task_dir=TASK_DIR, scene_variant="flat", runtime_factory=_runtime_factory,
    rules_factory=lambda *, runtime, actors, spec: FlatRules(runtime, actors, spec),
    skills_factory=_skills_factory, support_factory=_support_factory,
    capabilities=dict(human=dict(allow=["*"]), robot=dict(allow=[], flags=dict(uses_skills=False))),
    base_task_id="smores_base",
    notes="FLAT4 flat board, rack grip toward the robot, chocolate flag, put-down zones",
    presentation=presentation,
    supply_need_per_side=lambda N, spares: N + spares))
