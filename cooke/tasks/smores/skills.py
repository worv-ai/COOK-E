"""Human motion bindings for ``smores_base``.

Reuses the verified preloaded s'more stack (measured grasp, natural standing/walking, payload transfer, contact
policy, native release + dwell) and changes only what the Grill scene changes:

* the rack is two continuous apex lines: PlaceOnRack/RemoveFromRack target the authored coordinate of the bound
  rack position (``binding["rack"]``), the witness/dwell check the native two-rack support;
* assembly layer targets come from the task's :class:`SupportProvider` (task 2: the turner blade);
* no handle support: the plated loaded skewer is released on the stack and must settle by itself.

Food stays dynamic after release; there is no success snap or hidden weld.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from cooke.human.skill_contract import RecoveryPolicy, RecoveryProgress
from cooke.human.human_recovery import SkillRecovery
from cooke.human.human_skills import SkillError, grip, holder, up
from .roast_skills import R_AXIS
from .preloaded_skills import PreloadedSkills
from .common import WASTE

TARGET_KEY = dict(PlaceBottomCracker="bottom", PlaceChocolate="chocolate", PlaceTopCracker="top")
WORKTOP = "__worktop__"


def slot_assembly_frame(targets, up=None):
    """Upward rod frame from live support offsets, including a small settle tilt."""
    axis = np.asarray(targets["mount"]) - np.asarray(targets["skewer_center"])
    length = float(np.linalg.norm(axis))
    if length < 1e-6:
        raise ValueError("assembly mount must be offset from the rod centre")
    axis = axis / length
    side = np.cross([0.0, 0.0, 1.0] if up is None else up, axis)
    side_length = float(np.linalg.norm(side))
    if side_length < 1e-6:
        raise ValueError("assembly rod axis cannot be vertical")
    side /= side_length
    return np.column_stack((axis, side, np.cross(axis, side)))


class GrillRecoveryScene:
    """The few scene queries ``SkillRecovery`` makes, answered from the Grill runtime.

    Only ingredients are recovery objects here. Geometry comes from native body poses; nothing is written.
    """

    plate, board = WORKTOP, None
    schedule_peers = None
    reserved_items = ()

    def __init__(self, runtime, engine, skills=None):
        self.runtime, self.engine, self.data = runtime, engine, runtime.data
        self.skills = skills
        self.items = {n: dict(kind=v["kind"]) for n, v in runtime.materials.items()}

    def in_play(self, name):
        return name in self.runtime.materials and self.runtime.material_recovery_state(name)[0] != WASTE

    def centre(self, name):
        return self.runtime.pos(name)

    def box(self, name):
        rt = self.runtime
        R = rt.data.xmat[rt.body(name)].reshape(3, 3)
        half = np.abs(R) @ (np.asarray(rt.materials[name]["size_xyz_m"], float) / 2)
        p = rt.pos(name)
        return p - half, p + half

    def top(self, name):
        if name == WORKTOP:
            return self.runtime.surface
        return float(self.box(name)[1][2])

    @staticmethod
    def finger_touch(name):
        return False


class GrillSkillRecovery(SkillRecovery):
    """``SkillRecovery`` unchanged in behaviour; the policy comes from this task's atomics.yaml profile and the
    availability/assembly queries from the Grill runtime. Task 2 subclasses this for turner pieces."""

    def __init__(self, scene, human, task, info, make_phases, make_held_phases, *, policy, actor):
        super().__init__(scene, human, task, info, make_phases, make_held_phases)
        self.policy, self.progress, self.actor = policy, RecoveryProgress(policy), str(actor)
        self.runtime = scene.runtime
        self.obstruction = None
        cfg = self.runtime.package["runtime"].get("human_obstruction_recovery", {})
        if cfg.get("enabled") and scene.skills is not None:
            from cooke.human.human_obstruction_recovery import HumanObstructionRecovery
            from .obstruction_adapter import SmoresObstructionAdapter
            adapter = SmoresObstructionAdapter(scene.skills, task, info, cfg)
            self.obstruction = HumanObstructionRecovery(adapter, self, cfg)

    def inspect(self, h):
        if self.obstruction is not None:
            return self.obstruction.inspect(h)
        return super().inspect(h)

    def retry(self, h, reason, now):
        if self.obstruction is not None:
            retry = self.obstruction.retry(h, reason, now)
            if retry is not None:
                return retry
        return super().retry(h, reason, now)

    def available(self, item):
        rt = self.runtime
        if item is None:
            return None
        if item not in rt.materials:
            return "object is no longer in play"
        for a in rt.actors:
            if str(a["id"]) != self.actor and item in a["human"].attached:
                return "object is held by another actor"
        owners = rt.claims.owners(f"material/{item}") - {f"actor:{self.actor}"}
        if owners:
            return "object is reserved by another actor"
        state, reason = rt.material_recovery_state(item)
        if state == WASTE:
            return f"object is no longer recoverable: {reason}"
        if rt.pos(item)[2] < rt.surface - 0.10:
            return "object fell below the reachable worktop"
        return None

    def assembly_items(self):
        return {n for entry in self.runtime.sandwiches.values() for n in entry.values() if n in self.runtime.materials}

    def obstructions(self, h):
        return self.above(self.item)


class GrillSkills(PreloadedSkills):
    recovery_scene_cls, recovery_cls = GrillRecoveryScene, GrillSkillRecovery

    def recovery_policy(self, task):
        doc = self.runtime.package["atomics"]
        spec = doc["atomics"][task].get("recovery")
        if isinstance(spec, str):
            spec = doc.get("recovery_profiles", {})[spec]
        return RecoveryPolicy.from_spec(spec)

    def continuation(self, phases):
        """Same hand-contact discipline as ``MarshSkills.plan`` for phases queued by recovery."""
        out = [self.call(self.no_contact)]
        for phase in phases:
            out.append(phase)
            if phase.get("kind") == "steps" and phase.get("name", "").startswith(("release", "drop")):
                out.append(self.call(self.no_contact))
        return out

    def slot_targets(self, plate):
        return self.runtime.support.slot_targets(self.runtime, int(plate))

    def slot_frame(self, plate):
        slot=self.runtime.assembly_slots[int(plate)]
        up=np.asarray(slot.get("skewer_up_xyz",[0.,0.,1.]))
        if "turner" in slot:
            live=self.data.xmat[self.runtime.body(slot["turner"])].reshape(3,3)
            up=live@self.runtime.turner_rot_initial[int(plate)].T@up
        return slot_assembly_frame(self.slot_targets(plate),up)

    def _plan(self, task, item, binding):
        if task in ("PlaceOnRack", "RemoveFromRack"):
            binding = dict(binding, groove=int(binding["rack"]))
        if task == "PlaceOnRack":
            return self.rack_plan(item, binding)
        if task == "RemoveFromRack":
            return self.remove_plan(item, binding)
        if task == "AssembleSkewer":
            return self.assemble_plan(item, binding)
        return super()._plan(task, item, binding)

    def rack_heights(self):
        """Authored Grill rack clearances (runtime.yaml rack.*): the lamp head rim is only ~0.115 m above the rod
        axis, so the v3 +0.10 m carry left ~10 mm under the rim (HH trial touched the head dome)."""
        cfg = self.runtime.rack_cfg
        return float(cfg.get("approach_height_m", 0.05)), float(cfg.get("hover_height_m", 0.02))

    def fixed_lane(self, name, skewer, goal, z, legs=3):
        """Move the held rod to height ``z`` above where it is, then laterally in short legs at ``z`` to above
        ``goal`` (never higher than ``z``: the lamp head is overhead)."""
        state = {}

        def leg(j):
            def target(h):
                if "start" not in state:
                    state["start"] = self.position(skewer)
                s, e = state["start"], np.asarray(goal, float)
                p = s + (e - s) * min(j, legs) / legs
                return np.array([p[0], p[1], z])

            return self.object_to(skewer, target, object_rotation=R_AXIS)

        return self.steps(name, [leg(j) for j in range(legs + 1)], item=skewer)

    def rack_plan(self, item, binding):
        """MarshSkills PlaceOnRack from 'lift loaded skewer' (held payload), with the Grill approach height."""
        skewer = self.runtime.items[item]["skewer"]
        R = self.band.rod_hand
        target = self.rack_target(binding["groove"])
        approach, hover = self.rack_heights()
        corr = dict(bias=np.zeros(3), n=0)
        u = np.asarray(self.resolved["heater"]["long_axis_xy"] + [0.0], float)

        def correct(h):
            error = target - self.position(skewer)
            corr["n"] += 1
            if np.linalg.norm(error) > 0.025:
                raise SkillError(f"rack pose error {np.linalg.norm(error):.4f} m exceeds the 25 mm correction bound")
            corr["bias"] = corr["bias"] + error
            if np.linalg.norm(corr["bias"]) > 0.03:
                raise SkillError("rack pose correction bias exceeds 30 mm")
            h._emit("marsh_rack_pose_correction", attempt=corr["n"], error_m=error.tolist(), bias_m=corr["bias"].tolist())

        def witness(h):
            p, axis = self.position(skewer), self.rotation(skewer)[:, 0]
            lateral, along = float(np.dot(p - target, u)), float(np.dot(p - target, self.axis()))
            height = float(p[2] - target[2])
            h._emit("marsh_rack_release_witness", rack=binding["rack"], lateral_m=lateral, along_m=along,
                    height_above_tangent_m=height, axis_dot=float(abs(np.dot(axis, self.axis()))),
                    position=p.tolist(), target=target.tolist())
            if abs(lateral) > 0.007 or abs(along) > 0.02 or not -0.004 <= height <= 0.012 or abs(
                    np.dot(axis, self.axis())) < 0.98:
                raise SkillError("rack release requires the rod over both apex lines with a short drop")
            h.retract = False

        above = target + [0, 0, 0.006]
        return [
            *self.walk_to_work(lambda h: h.frame.point(self.grasp_point(target)), item=skewer),
            self.fixed_lane("carry skewer over the rack position", skewer, target, float(target[2] + approach)),
            self.tolerance(0.005),
            self.steps("hover skewer over the rack position",
                       [self.object_to(skewer, lambda h: target + [0, 0, hover], object_rotation=R_AXIS)], item=skewer),
            self.steps("lower skewer onto both apex lines",
                       [self.object_to(skewer, lambda h: above, object_rotation=R_AXIS)], item=skewer),
            self.pause(0.15),
            *[phase for _ in range(2) for phase in (
                self.call(correct),
                self.steps("correct measured rack pose",
                           [self.object_to(skewer, lambda h: above + corr["bias"], object_rotation=R_AXIS)],
                           item=skewer))],
            self.tolerance(None),
            self.pause(0.15),
            self.call(witness),
            self.steps("release skewer on the rack", [grip(holder(skewer), 1.0)], item=skewer),
            self.steps("withdraw open hand vertically", [up(lambda h: R, 0.06)]),
            self.call(lambda h: setattr(h, "retract", True)),
            self.dwell("skewer supported by both racks", self.satisfied("PlaceOnRack", item, binding), 0.8, 2.5),
        ]

    def remove_plan(self, item, binding):
        it = self.runtime.items[item]
        skewer, R = it["skewer"], self.band.rod_hand
        start = {}

        def mark(h):
            start["p"] = self.position(skewer)

        grasp = self.grasp_point(self.rack_target(binding["groove"]))
        exit_dy = float(self.runtime.package["runtime"].get("remove_exit_dy_m", -0.20))
        approach, _ = self.rack_heights()
        return [
            self.call(mark),
            *self.walk_to_work(lambda h: h.frame.point(grasp), hand=R, grasp=True),
            *self.safe_pick(skewer, R),
            self.steps("lift skewer straight off both racks", [up(holder(skewer), 0.02), up(holder(skewer), 0.02)],
                       item=skewer),
            self.steps("take marshmallow out of the heat under the lamp head",
                       [self.object_to(skewer, lambda h: start["p"] + [0.0, exit_dy, approach],
                                       object_rotation=R_AXIS)],
                       item=skewer),
            self.dwell("skewer off the rack and marshmallow outside the heat",
                       self.satisfied("RemoveFromRack", item, binding), 0.1, 1.0),
        ]

    def assemble_plan(self, item, binding):
        if self.runtime.resolved.get("real_layout_contract"):
            return self.oriented_assemble_plan(item, binding)
        skewer = self.runtime.items[item]["skewer"]
        target = self.slot_targets(binding["plate"])["skewer_center"]
        R = self.band.rod_hand
        return [
            *self.walk_to_work(lambda h: h.frame.point(self.grasp_point(target)), item=skewer),
            self.lane("carry whole loaded skewer above shared base", skewer, lambda h: target + [0, 0, 0.10]),
            self.tolerance(0.005),
            self.steps("lower marshmallow onto chocolate with rod retained",
                       [self.object_to(skewer, lambda h: target + [0, 0, 0.003], object_rotation=R_AXIS)],
                       item=skewer),
            self.tolerance(None),
            self.call(lambda h: setattr(h, "retract", False)),
            self.steps("release loaded skewer on shared base", [grip(holder(skewer), 1.0)], item=skewer),
            self.steps("withdraw empty hand from retained rod", [up(lambda h: R, 0.10)]),
            self.call(lambda h: setattr(h, "retract", True)),
            self.dwell("roasted marshmallow stably supported by chocolate",
                       self.satisfied("AssembleSkewer", item, binding), 0.5, 4.0),
        ]

    def oriented_assemble_plan(self, item, binding):
        """Measured-layout opt-in only; no change to legacy +Y or common v3.

        Rotating outside the heat footprint is necessary but not a collision proof:
        native swept payload/hand paths and actor ROM remain validation gates.
        """
        skewer = self.runtime.items[item]["skewer"]
        marshmallow = self.runtime.items[item]["marshmallow"]
        plate = binding["plate"]
        targets = lambda: self.slot_targets(plate)
        frame = lambda: self.slot_frame(plate)
        hand = self.band.rod_hand
        state = {}

        def assert_outside():
            zone = self.runtime.heat_marsh.zone
            if zone.contains(self.position(skewer)) or zone.contains(self.position(marshmallow)):
                raise SkillError("assembly rotation requires rod and marshmallow outside heat")

        def rotate_leg(index):
            def point(h):
                assert_outside()
                if "rotation_start" not in state:
                    state["rotation_start"] = self.position(skewer).copy()
                    state["slerp"] = Slerp([0, 1], Rotation.from_matrix([self.rotation(skewer), frame()]))
                state["rotation"] = state["slerp"](index/6).as_matrix()
                return state["rotation_start"]
            def move(h):
                position = point(h)
                return self.object_to(skewer, lambda _: position, object_rotation=state["rotation"])(h)
            return move

        def carry_leg(index):
            def point(h):
                if "carry_start" not in state:
                    state["carry_start"] = self.position(skewer).copy()
                start = state["carry_start"]
                goal = np.asarray(targets()["skewer_center"]) + [0,0,.10]
                z = max(start[2], goal[2]) + .05
                if index == 0:
                    return np.array([start[0], start[1], z])
                if index <= 3:
                    p = start + (goal-start)*index/3
                    return np.array([p[0],p[1],z])
                return goal
            return self.object_to(skewer, point, object_rotation=frame)

        return [
            *self.walk_to_work(lambda h: h.frame.point(targets()["grasp"]), item=skewer),
            self.steps("rotate loaded skewer outside heat toward authored slot", [rotate_leg(j) for j in range(1,7)],
                       item=skewer),
            self.steps("carry oriented loaded skewer above shared base", [carry_leg(j) for j in range(5)], item=skewer),
            self.tolerance(.005),
            self.steps("lower marshmallow onto chocolate with authored rod direction",
                       [self.object_to(skewer, lambda h: targets()["skewer_center"]+[0,0,.003],
                                       object_rotation=frame)], item=skewer),
            self.tolerance(None),
            self.call(lambda h: setattr(h,"retract",False)),
            self.steps("release loaded skewer on shared base", [grip(holder(skewer),1.0)], item=skewer),
            self.steps("withdraw empty hand from retained rod", [up(lambda h: hand,.10)]),
            self.call(lambda h: setattr(h,"retract",True)),
            self.dwell("roasted marshmallow stably supported by chocolate",
                       self.satisfied("AssembleSkewer",item,binding), .5,4.0),
        ]

    def material_plan(self, task, binding):
        """Ingredient placement wrapped in the shared ``SkillRecovery``: a drop while carrying or an
        unsupported release re-grasps the same bound piece where it lies and continues this atomic."""
        binding["grasp"] = binding["material"]
        policy = self.recovery_policy(task)
        phases = self.material_phases(task, binding)
        if policy is None:
            return phases
        scene = self.recovery_scene_cls(self.runtime, self.engine)
        scene.skills = self

        def settle_then_place():
            name = binding["material"]
            wait = dict(kind="hold", name="wait for the dropped ingredient to come to rest", activity="wait",
                        until=lambda h: self.runtime.speed(name) < 0.05, timeout=3.0, required=False)
            return self.continuation([wait, *self.material_phases(task, binding)])

        recovery = self.recovery_cls(scene, self.human, task, binding, settle_then_place,
                                     lambda: self.continuation(self.material_phases(task, binding)),
                                     policy=policy, actor=binding.get("actor", "0"))
        return recovery.wrap(phases)

    @property
    def engine(self):
        return getattr(self, "_engine", None)

    @engine.setter
    def engine(self, value):
        self._engine = value

    def material_phases(self, task, binding):
        name, plate = binding["material"], int(binding["plate"])
        target = np.asarray(self.slot_targets(plate)[TARGET_KEY[task]], float)
        measured=bool(self.runtime.resolved.get("real_layout_contract"))
        live_target=lambda: np.asarray(self.slot_targets(plate)[TARGET_KEY[task]],float) if measured else target
        rotation=(lambda: self.material_rotation(task,plate)) if measured else np.eye(3)
        hand = self.human.attached[name][0] if name in self.human.attached else self.band.food_hand
        self.human.grab_points[name] = lambda: self.position(name) + [0, 0, 0.004]
        state = {}

        def inspect(h, stage):
            recovery = getattr(h, "skill_recovery", None)
            controller = getattr(recovery, "obstruction", None)
            if controller is None:
                return
            from .hr_recovery import support_settle_only, support_settle_phases

            invalid = controller.adapter.support_failure()
            if invalid and support_settle_only(self.runtime, invalid):
                h.queue[:0] = support_settle_phases(
                    self, task, controller.adapter.binding["item"], controller.adapter.binding, invalid,
                    lambda h, final: controller.inspect(h, stage), "obstruction_inspect:" + stage)
                return
            controller.inspect(h, stage)

        def install_release_guard(h):
            recovery = getattr(h, "skill_recovery", None)
            controller = getattr(recovery, "obstruction", None)
            if controller is None:
                return

            def reason():
                invalid = controller.adapter.support_failure()
                if invalid:
                    return "support_invalidated: " + str(invalid)
                blockers = controller.adapter.blockers("release")
                return "physical obstruction: late_release_blocker " + str(blockers) if blockers else None

            h.release_checks[name] = reason

        def destination(j):
            def at(h):
                if "start" not in state:
                    state["start"] = self.position(name)
                    state["height"] = max(state["start"][2], live_target()[2]) + float(getattr(self, "material_carry_clear_m", 0.12))
                start, z = state["start"], state["height"]
                if j == 0:
                    return np.array([start[0], start[1], z])
                if j < 4:
                    point = start + (live_target() - start) * j / 3
                    return np.array([point[0], point[1], z])
                return live_target() + [0, 0, 0.001]

            return at

        if name not in self.human.attached and name not in self.runtime.materials:
            raise SkillError(f"unknown material {name}")
        acquisition = [] if name in self.human.attached else [
            *self.home_first(hand, lambda h: h.frame.point(self.position(name))),
            *self.walk_to_work(lambda h: h.frame.point(self.position(name)), hand=hand, grasp=True),
            *self.safe_pick(name, hand),
        ]
        return [
            self.call(install_release_guard),
            *acquisition,
            self.steps("raise ingredient clear of supply", [up(holder(name), float(getattr(self, "material_raise_m", 0.08)))],
                       item=name),
            dict(kind="stance", point=lambda h: live_target(), side=lambda h: hand, max_step=0.55),
            self.call(lambda h: inspect(h, "carry")),
            self.steps("carry ingredient above shared assembly",
                       [self.object_to(name, destination(j), object_rotation=rotation) for j in range(4)], item=name),
            self.call(lambda h: inspect(h, "descent")),
            self.steps("lower ingredient onto measured receiving support",
                       [self.object_to(name, destination(4), object_rotation=rotation)], item=name),
            self.call(lambda h: inspect(h, "release")),
            self.call(lambda h: setattr(h, "retract", False)),
            self.steps("release ingredient", [grip(holder(name), 1.0)], item=name),
            self.steps("withdraw empty hand above assembly", [up(lambda h: hand, 0.10)]),
            self.call(lambda h: setattr(h, "retract", True)),
            dict(self.dwell("ingredient released and physically supported",
                            self.satisfied(task, f"s{plate:02d}", binding), 0.5, 4.0),
                 timeout_error=f"{name} is not resting on its support (slot {plate})"),
        ]

    def material_rotation(self, task, plate):
        """Measured opt-in: keep the actual support face orientation through release."""
        if not self.runtime.resolved.get("real_layout_contract"):
            return np.eye(3)
        if task=="PlaceTopCracker":
            return self.slot_frame(plate)
        slot=self.runtime.assembly_slots[int(plate)]
        if "turner" in slot:
            return self.data.xmat[self.runtime.body(slot["turner"])].reshape(3,3).copy()
        return np.eye(3)

    def home_first(self, hand, work):
        """Opt-in (runtime.yaml skills.walk_home_first_m, default off): when the pick lies farther than this
        laterally from the current stance, first walk back to the home stance, so one long sideways walk becomes
        two ordinary ones (task 2 H+H: a 0.80 m sideways walk missed its native foot target). Same gait,
        foot and collision checks; only the walk is split."""
        limit = (self.runtime.package["runtime"].get("skills") or {}).get("walk_home_first_m")
        if not limit:
            return []
        plan = {}

        def decide(h):
            now = self.lateral(h, h.natural.stance())
            home = self.lateral(h, h.natural.home)
            far = abs(self.lateral(h, work(h)) - now) > float(limit)
            plan["walk"] = bool(far and abs(home - now) > 0.05)
            h._emit("grill_walk_home_first", walk=plan["walk"], stance_lateral_m=now, home_lateral_m=home,
                    work_lateral_m=self.lateral(h, work(h)), limit_m=float(limit))

        return [self.call(decide),
                dict(kind="stance", side=lambda h: hand, max_step=0.55,
                     point=lambda h: h.force_next_stance(np.asarray(h.natural.home, float) if plan["walk"] else None))]
