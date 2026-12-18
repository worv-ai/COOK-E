"""The person's predefined skill library on cooke_sandwich_v7 (the GR1 human proxy).

The rule: in the A/B/C experiments the person (the state engine or Qwen) only *chooses* among
predefined skills; the skills do the motion. A skill is one atomic task of the sandwich, e.g. ``PlaceCheese_swiss``:
pick one Swiss piece from its bowl and lay it on the bottom bread on the serving plate.

The body is the scripted GR1 human (human/scripted_human.py, RoboDojo's stand-in body) in the natural style
(human/natural_human.py: small stance steps, the hand on the item's side, a top pinch or a side power grasp, never
thumb-down). A skill is a queue of phases played by :class:`HumanMotionController`:

- ``standin``: the stand-in's own pick-and-place decisions for one item (approach, grasp, carry, release at a drop
  point: the path RoboDojo's human uses); with ``until="attached"`` it stops once the item is held;
- ``steps``: fixed hand moves through the same body solver (lift, go over a point, tilt the wrist, saw, press, open),
  each a ``move_eef``-like target in the human frame H; a refused move is asked again 1.5 cm higher, three times
  (then the skill fails, or with ``optional`` the phase is left out and its ``on_skip`` undoes what it set up);
- ``hold``: stay still until a condition holds or a timeout (a hand-over waits for the robot's fingers);
- ``call``: a side effect between moves.

Grasps are the stand-in's: closing the hand takes the nearest item within 4.5 cm of the pinch point and attaches it
kinematically (a weld). A wrist tilt (squeezing a bottle, laying a slice down, turning a slice to the toaster slot) is an
extra rotation of the hand frame the solver aims for; the solver's orientation term is soft, so the tilt reached is
measured (:func:`check`), not assumed. A whole sandwich is carried as a group: the top slice is grasped and every item
of the stack is attached with it.

:class:`HumanTaskExecutor` is the executor the episode runner uses: the catalogue (task ids and what each does), which tasks
can start now (preconditions read from the scene), ``start`` / ``update`` / ``running`` and a physical result check per
skill. It never teleports props and never reports a success it did not measure.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import math
import os
import uuid
from typing import Callable
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from cooke.human import scripted_human as sh
from cooke.tasks.state_rules import skill_contract
from cooke.runtime.run_spec import human_setting as _human_setting

from cooke.human import skill_geometry
from cooke.human.skill_geometry import (
    BYSTANDER_MOVE_M, BYSTANDER_TILT_DEG, HANDOVER_GRIP_S, LEVER_HOME_SIDE_M, PREFIX,
    RACK_SIDE_DEPTH_M, RACK_SIDE_REACH_M, SkillScene, _z_axis, all_bystanders, bottle_bystanders,
    by_hand_from_labels, bystanders, heater_key, in_rack, in_toaster, lever_side_goal,
    rack_side_goal, robot_offers, rotation_about, stack_top, tilt_deg, toaster_popping,
    toaster_slots, top_plate_item, track_bystanders, update_offers,
)
from cooke.tasks.sandwich import skills as sandwich_skills
from cooke.tasks.sandwich.skills import (
    BOWL_APPROACH_LIFT_M, MOTION_BUILDERS, ON_BREAD_DROP, SandwichAdapter, _admit_placement,
    _lay_slice, _plan_ingredient, _plan_sauce, canape_scene, catalogue, pickle_placement_targets,
    plan, plan_details, recover_phases, slice_hover, supports_recovery, take_off_pick,
)
from cooke.human import skill_phases
from cooke.human.skill_phases import (
    SkillError, TILT_STEPS, TaskSuperseded, away_from_bottles, bottle_axis_steps, clear_hover, grip,
    holder, lift_clear, over_the_bottles, pick_from, pick_steps, sauce_spout, source_supported,
    tilt_steps, to_point, untilt, up,
)

SKILL_MAX_LEAN_DEG = 26.0
SKILL_MAX_STEP = 0.20
TOWARD_STEP_M, TOWARD_COMFORT_M, TOWARD_LATERAL_M = 0.15, 0.30, 0.02
SKILL_MISS_M = (
    0.035
)
TILT_ORIENTATION = 1.5
GRAB_RADIUS_M = 0.045

CARRY_LIFT_M = 0.10

KEEP_OUT_MARGIN_M = 0.0
WORKTOP_BLOCK_M = 0.60

SOLID_WORKTOP = bool(_human_setting("solid_worktop"))
MAX_PHASE_DECISIONS = 16
MAX_TRIES = 3


class HumanMotionController(sh.ScriptedPickPlaceHuman):
    """Execute motion phases through GR1 IK; report motion failures to task recovery."""

    style = "natural"
    reach_profile = None
    retract_motion = None
    rack_side_stance = False
    board_spot = False
    lever_stance = False
    sauce_approach = False
    bowl_approach_lift = 0.0
    lowered_placement = False

    def __init__(self, model, data, items, container, *, engine, specs=None, slowdown: float = 1.0, controller=None):
        offsets = sh.object_offsets({n: (specs or {}).get(n) for n in [*items, container]})
        super().__init__(
            model, data, list(items), container, offsets=offsets, slowdown=slowdown, require_recording=False,
            controller=controller, retract=True,
        )  # fmt: skip
        bodies = sh._subtree(model, model.body("base").id)
        model.body_gravcomp[bodies] = 1.0
        self._emit("human_actuation", gravity_compensation=1.0, bodies=len(bodies), compiled_bodies=int(model.ngravcomp))
        self.specs = {n: (specs or {}).get(n) or {} for n in [*items, container]}
        self.queue: list[dict] = []
        self.grab_points: dict[str, Callable[[], np.ndarray]] = {}
        self.engine = engine
        self.group: dict[str, list[str]] = {}
        self.extra_rot = {"l": None, "r": None}
        self.wrist_rotation = {"l": None, "r": None}
        self.failed: str | None = None
        self.recovery_error: str | None = None
        self.skill_recovery = None
        self.phase_name = ""
        self.motion_contacts = None
        self.reach_failure = None
        self.step_retries = 0
        self.tries = 0
        self.last_released_side = "r"
        self.placement_path_guard = None
        self.reach_profile = None
        self.reach_rotation = {}
        self.carried_turn = {}
        self.carried_path = None
        self.reach_progress = 1.0
        self.slice_descent_guard = None

    def _scene_obstacles(self):
        """Only the worktop slab: the stand-in's container walls (a basket's) do not fit a plate or a toaster."""
        table, boxes = super()._scene_obstacles()
        self.worktop_slabs = boxes[: len(boxes) - 5]
        return table, self.worktop_obstacles()

    @property
    def solid_worktop(self) -> bool:
        """The worktop is a counter down to the floor: the solver keeps the hands out from under it (worktop_obstacles)
        and a hand below its top is cleared only behind its edge (withdraw_targets). On for every task with the shared
        switch (SOLID_WORKTOP, settings.yaml human.solid_worktop); a reach profile (Canapé) always has it."""
        return SOLID_WORKTOP or self.reach_profile is not None

    @property
    def solid_withdraw(self) -> bool:
        """withdraw_targets' low-hand rule of the solid worktop (an empty hand below the top is cleared only
        LOW_HAND_BEHIND_M behind the edge): with a reach profile (Canapé) only. Canapé's person stands farther
        back (its skin budget), so his low hand has that room; with the shared switch on every task, Fruit's person,
        standing close to the edge, never cleared his empty hand there and stayed in his first SkewerPiece for the
        whole 1800 s cap (two reference runs, sim 12.3 s on; the same run goes on with only this rule off).
        The solver's counter, the free-arm keep-out and the rise rules still keep his hands out of it."""
        return self.solid_worktop and self.reach_profile is not None

    @property
    def measured_clearance_tolerance_m(self) -> float:
        """How far short of the empty-hand clearance region a measured hand may end (withdraw_targets(measured=True)).

        With a reach profile (Canapé) it is the skill's arrival tolerance SKILL_MISS_M: the retreat's solve reaches
        within 5 mm of the region, but the measured hand beside the shoulder ended 2.5-3.3 cm short of it (11.7-12.3
        cm behind the edge, 32 cm over the top; Solo 1.5, all 8 blocks), and the 5 mm check stopped the
        person with "empty-hand withdrawal did not clear the workspace" 1-10 times a run. A stopped skill is reported
        failed without its effect checked: RealignLayer_canape_4 so, 7 times from 105 to 290 s (an H+R run, seed 2).
        Other tasks keep 5 mm."""
        return SKILL_MISS_M if self.reach_profile is not None else sh.CLEARANCE_TOLERANCE_M

    def trunk_keep_out(self) -> bool:
        """Whether this move's one-hand solve keeps the free arm out of the worktop through the trunk (Gr1Ik.trunk_keep_out,
        set by _move). With a solid worktop: on every move with a reach profile (Canapé, whose carries are not held
        level, bowl_place), otherwise on an empty-hand move only. On every move, Sandwich's pair reference stopped: the
        second person's tomato carry, its trunk kept from turning, ended 11.6 deg from its reserved orientation (one run
        at 53.5 s; the same run passes with it off)."""
        if not self.solid_worktop:
            return False
        held = getattr(getattr(self, "body", None), "held", None) or {}
        return self.reach_profile is not None or all(v is None for v in held.values())

    def worktop_obstacles(self) -> list:
        """The solver's worktop keep-out boxes. With a reach profile (Canapé) each slab box reaches WORKTOP_BLOCK_M
        below the top. The 5 cm slab alone left the space under it free to the hand and forearm spheres, so the idle
        hand hung there 10-25 cm inside the edge with its forearm through the slab, carried in by a trunk twist or a
        stance step toward the worktop and rising straight up through it for the next reach (recorded Solo, Pair and
        H+R runs: 25-45% of each run, almost all of it the idle arm). The solver's keep-out terms (the working arms
        and Gr1Ik._keep_idle_clear) now bring it out behind the edge instead. The worktop's top pieces make one
        counter (Canapé's island top is three boxes side by side), and a hand under its slab is pushed out sideways
        only (human_retarget.Counter), never up through the slab: as separate boxes, the nearest face of a hand under
        a seam was the seam, and the push went along it into the next box (solo seed 0, 6.0-6.4 s: the idle hand
        from 9 to 25 cm in under the worktop)."""
        slabs = list(getattr(self, "worktop_slabs", []))
        if not self.solid_worktop or not slabs:
            return slabs
        from cooke.human.human_retarget import Counter

        reach = [np.abs(b.R) @ b.half for b in slabs]
        lo = np.min([b.centre - r for b, r in zip(slabs, reach)], axis=0)
        hi = np.max([b.centre + r for b, r in zip(slabs, reach)], axis=0)
        slab = float(hi[2] - lo[2])
        lo[2] = hi[2] - slab - WORKTOP_BLOCK_M
        return [Counter((lo + hi) / 2, np.eye(3), (hi - lo) / 2, slab=slab)]

    def fixture_box(self, name: str):
        """A keep-out box (H frame) around a fixture's collision geoms (world AABB), for the arm's solver."""
        from cooke.human.human_retarget import Box
        from cooke.kitchen.props import geom_points

        root = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_XBODY, PREFIX + name)
        if root < 0:
            return None
        tree = set(sh._subtree(self.model, root).tolist())
        geoms = [g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] in tree
                 and (self.model.geom_contype[g] or self.model.geom_conaffinity[g])]  # fmt: skip
        p = geom_points(self.model, self.data, geoms)
        lo, hi = p.min(0), p.max(0)
        return Box(self.frame.point((lo + hi) / 2), self.frame.rotation(np.eye(3)), (hi - lo) / 2 + KEEP_OUT_MARGIN_M)

    def set_keep_out(self, names) -> None:
        """The solver's obstacles: the worktop plus a box around each fixture in ``names`` (the hand caught on the
        v10 toaster's housing reaching the far bowls, and the plan ran on without it)."""
        if self.body is None:
            return
        if not hasattr(self, "base_obstacles"):
            self.base_obstacles = list(self.body.ik.obstacles)
        extra = [b for b in (self.fixture_box(n) for n in names) if b is not None]
        base = self.base_obstacles
        if self.solid_worktop:
            from cooke.human.human_retarget import Counter

            slabs = {id(b) for b in getattr(self, "worktop_slabs", [])}
            base = self.worktop_obstacles() + [b for b in base if id(b) not in slabs and not isinstance(b, Counter)]
        self.body.ik.obstacles = base + extra
        self.body.ik.idle_keep_out = self.solid_worktop

    def _start(self, now: float) -> None:
        super()._start(now)
        if getattr(self.body, "ik", None) is not None:
            self.body.ik.idle_keep_out = self.solid_worktop
            counters = [b for b in self.body.ik.obstacles if type(b).__name__ == "Counter"]
            self._emit("solid_worktop", on=bool(self.solid_worktop), switch=SOLID_WORKTOP,
                       counter=[(c.centre - c.half).round(3).tolist() + (c.centre + c.half).round(3).tolist()
                                for c in counters])
        base = self.body.grasp_frame

        def grasp_frame(side, point):
            R, offset = base(side, point)
            fixed = self.wrist_rotation[side]
            if fixed is not None:
                R = fixed
            else:
                extra = self.extra_rot.get(side)
                R = R if extra is None else extra @ R
            carried = getattr(self, "carried_turn", {}).get(side)
            if carried is not None:
                from cooke.tasks.canape.reaching import rotation_between

                R = rotation_between(carried["start"], carried["target"],
                                     self.reach_progress / carried.get("end_progress", 1.0))
            elif side in getattr(self, "reach_rotation", {}) and self.body.held[side] is None:
                from cooke.tasks.canape.reaching import rotation_between

                R = rotation_between(self.reach_rotation[side], R, self.reach_progress)
            return R, offset

        self.body.grasp_frame = grasp_frame
        if not self.queue:
            self.state, self.next_ask = "done", math.inf

    def objects_h(self) -> dict:
        out = {}
        for n in self.body_id:
            point = self.grab_points[n]() if n in self.grab_points else self.origin(n)
            out[n] = self.frame.point(point)
        return out

    def _write(self, hold: dict, target) -> None:
        super()._write(hold, target)
        if (os.environ.get("CANAPE_HUMAN_GRAVITY_FF") == "1"
                and getattr(self, "gravity_feedforward_active", False)
                and self.body is not None and self.reach_profile is not None):
            from cooke.tasks.canape.gravity_ff import offsets, position_axes

            if not hasattr(self, "_gravity_axes"):
                self._gravity_axes = position_axes(self.model, self.body.names)
                self._emit("gravity_feedforward_enabled", joints=[axis[0] for axis in self._gravity_axes],
                           max_position_offset_rad=.05, physics_coefficients_changed=False)
            for name, offset in offsets(self.data, self._gravity_axes).items():
                if name in hold:
                    hold[name] += offset

    def _nearest(self, side: str, objects: dict) -> str | None:
        """The stand-in's grasp, limited to the skill's own item (the rack's slices stand 2.5 cm apart: the nearest
        origin within 4.5 cm took the white slice beside the brown one)."""
        allowed = getattr(self, "allowed", None)
        if allowed is None:
            return super()._nearest(side, objects)
        point = self.body.pinch(side)
        best = None
        for label in allowed:
            if label in self.attached or label not in objects:
                continue
            d = float(np.linalg.norm(np.asarray(objects[label], float) - point))
            if d < GRAB_RADIUS_M and (best is None or d < best[0]):
                best = (d, label)
        return None if best is None else best[1]

    def _attach(self, side: str, label: str, *, manage_contacts: bool = True) -> None:
        members = self.group.get(label, ())
        if members:
            supported = set(self.engine.supported_items(members[0], grasp=label))
            if not {label, *members}.issubset(supported):
                raise sh.InteractionBlocked("grasp rejected: the carried stack has separated or is held")
            for other in members:
                self.validate_attachment_access(side, other)
        super()._attach(side, label, manage_contacts=manage_contacts)
        for other in members:
            if other not in self.attached:
                self._bind_attachment(side, other, manage_contacts=manage_contacts)

    def _detach(self, label: str) -> None:
        if label in self.attached:
            self.last_released_side = self.attached[label][0]
        super()._detach(label)
        for other in self.group.get(label, ()):
            if other in self.attached:
                super()._detach(other)
        getattr(self, "_carry_last", {}).pop(label, None)

    def adopt_prop(self, label: str, *, carry_velocity: bool = False) -> None:
        """Make a free prop outside the food list (an ingredient dish, ReturnDish) graspable by the person's pinch.

        ``carry_velocity``: while held, the prop also gets the hand's measured velocity, so that contact friction
        carries what lies in it (the plain carry writes the pose with zero velocity: food on a moved dish slid)."""
        if label not in self.body_id:
            joint = self.model.joint(f"{PREFIX}{label}_free")
            self.items.append(label)
            self.body_id[label] = self.model.body(PREFIX + label).id
            self.offset[label] = np.zeros(3)
            self.free[label] = (int(joint.qposadr[0]), int(joint.dofadr[0]))
            self.item_geoms[label] = sh.collision_geoms(self.model, self.body_id[label])
        if carry_velocity:
            self.carry_velocity = getattr(self, "carry_velocity", set()) | {label}

    def _carry(self) -> None:
        super()._carry()
        last = self.__dict__.setdefault("_carry_last", {})
        for label in getattr(self, "carry_velocity", ()):
            if label not in self.attached:
                continue
            adr, dof = self.free[label]
            now, q = float(self.data.time), self.data.qpos[adr:adr + 7].copy()
            before = last.get(label)
            last[label] = (now, q)
            if before is None or now - before[0] <= 1e-6:
                continue
            v = np.zeros(6)
            v[:3] = (q[:3] - before[1][:3]) / (now - before[0])
            mujoco.mju_subQuat(v[3:], q[3:], before[1][3:])
            v[3:] /= now - before[0]
            if np.linalg.norm(v[:3]) <= 1.0 and np.linalg.norm(v[3:]) <= 6.0:
                self.data.qvel[dof:dof + 6] = v

    def _move(self, by_hand: dict, objects: dict):
        """The body's move with the skill library's limits: a lean of SKILL_MAX_LEAN_DEG (a person reaching over the
        middle of a table), SKILL_MISS_M arrival tolerance (inside the 4.5 cm grasp radius), and a firmer wrist
        orientation while a tilt is asked (the solver's soft orientation otherwise stops a bottle short of pouring)."""
        from cooke.human import human_eef as he
        from cooke.human import human_retarget as hr

        from cooke.human import natural_human as nh

        old_position = hr.IK_POSITION
        saved = (he.MAX_LEAN_DEG, he.UNREACHABLE_M, hr.IK_ORIENTATION, nh.MAX_STEP, nh.COMFORT_REACH, nh.LATERAL_OK)
        lean_limit = getattr(self, "motion_lean_deg", SKILL_MAX_LEAN_DEG)
        he.MAX_LEAN_DEG, he.UNREACHABLE_M, nh.MAX_STEP = lean_limit, SKILL_MISS_M, SKILL_MAX_STEP
        self.body.ik.skill_lean_limit = lean_limit
        self.body.ik.trunk_keep_out = self.trunk_keep_out()
        if getattr(self, "step_toward", False):
            nh.MAX_STEP, nh.COMFORT_REACH, nh.LATERAL_OK = TOWARD_STEP_M, TOWARD_COMFORT_M, TOWARD_LATERAL_M
        tilting = any(r is not None for r in (*self.extra_rot.values(), *self.wrist_rotation.values()))
        if tilting or self.natural.bowl_grasps:
            hr.IK_ORIENTATION = TILT_ORIENTATION if tilting else 1.0
        if tilting or self.natural.bowl_grasps or getattr(self, "precise_motion", False):
            hr.IK_POSITION = 10.0
        self.body.ik.wrist_free = tilting or getattr(
            self, "motion_wrist_free", False
        )
        saved_body = self.body.save() if self.reach_profile else None
        saved_T = self.body.T.copy() if self.reach_profile else None
        saved_pending = self.natural.pending if self.reach_profile else None
        saved_steps = len(self.natural.steps) if self.reach_profile else 0

        def rollback():
            import copy

            self.body.restore(copy.deepcopy(saved_body))
            self.body.T = saved_T.copy()
            self.body.ik.set_base(saved_T)
            self.natural.pending = saved_pending
            del self.natural.steps[saved_steps:]

        try:
            self._record_ik_profile()
            for axes in (by_hand or {}).values():
                if any(isinstance(v, float) and not np.isfinite(v) for v in (axes or {}).values()):
                    return None, None, "the target has no position (the item is not on the table right now)"
            result = super()._move(by_hand, objects)
            if result[0] is None and self.natural.reach_failure:
                self._emit(
                    "reach_context",
                    phase=self.phase_name,
                    held=dict(self.body.held),
                    closure=dict(self.body.closure),
                    engaged={s: None if p is None else p.tolist() for s, p in self.body.engaged.items()},
                    grasp={k: dict(getattr(self.natural, k)) for k in ("kind", "item", "upright", "width")},
                    extra_rot={s: None if r is None else r.tolist() for s, r in self.extra_rot.items()},
                    wrist_rotation={s: None if r is None else r.tolist() for s, r in self.wrist_rotation.items()},
                    ik_qpos=self.body.ik.d.qpos.tolist(),
                    ik_rest=self.body.ik.rest.tolist(),
                    transform=self.body.T.tolist(),
                    frame_rotation=self.frame.R.tolist() if hasattr(self.frame, "R") else None,
                    precise_motion=getattr(self, "precise_motion", False),
                    step_toward=getattr(self, "step_toward", False),
                    hold_stance=self.hold_stance,
                )
            descent_guard = getattr(self, "slice_descent_guard", None)
            if descent_guard is not None and result[0] is not None:
                if getattr(self, "carried_path", None) is not None:
                    error = descent_guard(result[0])
                    if error:
                        rollback()
                        return None, None, error
                original = {s: dict(axes) for s, axes in by_hand.items()}
                starts = {s: saved_body[3][s] for s in by_hand}
                for attempt in range(6):
                    error = descent_guard(result[0])
                    if error is None:
                        break
                    rollback()
                    self._emit("slice_path_replan", reason=error, fraction=0.5 ** (attempt + 1))
                    if attempt == 5:
                        return None, None, error
                    reduced = {s: dict(axes) for s, axes in original.items()}
                    for side, axes in reduced.items():
                        if starts[side] is None:
                            return None, None, error
                        for k, axis in enumerate(("x", "y", "z")):
                            if axis in axes:
                                axes[axis] = starts[side][k] + (original[side][axis] - starts[side][k]) * 0.5 ** (attempt + 1)
                    result = super()._move(reduced, objects)
                    if result[0] is None:
                        rollback()
                        return result
            if self.reach_profile and result[0] is not None:
                from cooke.tasks.canape.reaching import posture_error

                error = posture_error(self.reach_profile, self.body.names, result[0])
                if error:
                    rollback()
                    return None, None, error
            elif self.reach_profile:
                rollback()
            return result
        except (ValueError, RuntimeError) as exc:
            if not self.reach_profile:
                raise
            rollback()
            return None, None, f"reaching plan rejected: {exc}"
        finally:
            self.reach_rotation = {}
            self.carried_turn = {}
            self.carried_path = None
            self.reach_progress = 1.0
            he.MAX_LEAN_DEG, he.UNREACHABLE_M, hr.IK_ORIENTATION, nh.MAX_STEP, nh.COMFORT_REACH, nh.LATERAL_OK = saved
            hr.IK_POSITION = old_position

    def _record_ik_profile(self):
        """Record effective motion parameters when they change, without changing IK."""
        from cooke.human import human_eef as he
        from cooke.human import human_retarget as hr
        from cooke.human import natural_human as nh

        profile = dict(
            position_weight=hr.IK_POSITION,
            orientation_weight=hr.IK_ORIENTATION,
            lean_limit_deg=getattr(self.body.ik, "skill_lean_limit", he.MAX_LEAN_DEG),
            arrival_tolerance_m=he.UNREACHABLE_M,
            stance_step_m=nh.MAX_STEP,
            comfort_reach_m=nh.COMFORT_REACH,
            lateral_limit_m=nh.LATERAL_OK,
            solver_step_rad=getattr(self.body.ik, "max_step", None),
            wrist_free=getattr(self.body.ik, "wrist_free", False),
        )
        if profile != getattr(self, "_last_ik_profile", None):
            self._emit("ik_profile", phase=getattr(self, "phase_name", None), **profile)
            self._last_ik_profile = profile

    def _retract_frames(self) -> list | None:
        """Keep the skill's position precision through its empty-hand retreat."""
        from cooke.human import human_retarget as hr

        old_position = hr.IK_POSITION
        if (self.natural is not None and self.natural.bowl_grasps) or getattr(self, "precise_motion", False):
            hr.IK_POSITION = 10.0
        saved_body = self.body.save() if self.reach_profile else None
        saved_T = self.body.T.copy() if self.reach_profile else None
        saved_pending = self.natural.pending if self.reach_profile else None
        saved_steps = len(self.natural.steps) if self.reach_profile else 0
        try:
            self._record_ik_profile()
            frames = self.retract_motion(self) if self.retract_motion is not None else super()._retract_frames()
            if self.reach_profile and frames is not None:
                from cooke.tasks.canape.reaching import posture_error

                error = posture_error(self.reach_profile, self.body.names, frames)
                if error:
                    raise SkillError(error)
            return frames
        except (ValueError, RuntimeError) as exc:
            if self.reach_profile:
                self.body.restore(saved_body)
                self.body.T = saved_T
                self.body.ik.set_base(saved_T)
                self.natural.pending = saved_pending
                del self.natural.steps[saved_steps:]
                raise SkillError(f"return motion rejected: {exc}") from exc
            raise
        finally:
            hr.IK_POSITION = old_position

    def reset_motion_constraints(self) -> None:
        """Start a new motion route while retaining the measured carrying grasp."""
        self.motion_contacts = None
        self.motion_lean_deg = SKILL_MAX_LEAN_DEG
        self.motion_wrist_free = False
        self.hover_floor = None
        self.force_side, self.hold_stance, self.stance_goal = None, False, None
        self.straight_reach = False
        self.reach_failure = None
        if self.natural is not None:
            self.natural.reach_failure = None
            self.natural.pending = None
            self.natural.pending_support = None

    def _goal_stance_frames(self, ph: dict) -> list:
        """A stance phase with its own goals (``ph["goal"](self)`` -> stances in order of preference, or None; the
        H+R model person's rack_side_goal). He walks the whole way to the first goal whose gait passes the path check
        (never part of the way: a quarter step left him between the toaster and the rack). Refused where he stands
        (after a lever press the lifted thigh passes 3-4 mm from the worktop, margin 5 mm), he first steps straight
        back to the home depth and the phase runs once more from there. No goal, or no walk possible: the planned
        step, as without a goal."""
        nat = self.natural
        target, side = self.frame.point(ph["point"](self)), ph["side"](self)
        max_step = ph.get("max_step", SKILL_MAX_STEP)
        goals = ph["goal"](self)
        event = ph.get("event", "rack_side_stance")
        if not goals and ph.get("goal_only"):
            return []
        if goals:
            start = nat.stance()
            if np.linalg.norm(goals[0][:2] - start[:2]) < 0.03 and abs(goals[0][2] - start[2]) < math.radians(2):
                self._emit(event, result="there", stance=start.tolist())
                return []
            home = np.asarray(nat.home, float)
            left = np.array([-math.sin(home[2]), math.cos(home[2])])
            back = np.r_[home[:2] + float((start[:2] - home[:2]) @ left) * left, home[2], start[3]]
            tries = [("step", goal, (1.0,)) for goal in goals]
            if not ph.get("retreated") and np.linalg.norm(back[:2] - start[:2]) >= 0.03:
                tries.insert(1, ("back", back, (1.0, 0.5)))
            for result, goal, fractions in tries:
                try:
                    frames = nat.stance_frames(target, side, max_step, goal=goal, fractions=fractions)
                except (ValueError, RuntimeError):
                    continue
                if frames:
                    self._emit(event, result=result, start=start.tolist(), to=nat.stance().tolist())
                    if result == "back":
                        self.queue.insert(0, dict(ph, retreated=True))
                    return frames
            self._emit(event, result="refused", stance=start.tolist(), goal=goals[0].tolist())
        return nat.stance_frames(target, side, max_step, purpose=ph.get("purpose", "reach"))

    def preview_reach(self, step, *, prepare=None) -> bool:
        """Check a replacement route's approach with the execution planner, without advancing it."""
        body, natural = self.body, self.natural
        saved, transform = body.save(), body.T.copy()
        fields = {
            self: (
                "motion_contacts",
                "motion_lean_deg",
                "motion_wrist_free",
                "hover_floor",
                "force_side",
                "hold_stance",
                "stance_goal",
                "straight_reach",
                "reach_failure",
                "hold_base",
                "hold_legs",
                "target",
                "step_toward",
                "precise_motion",
                "_last_ik_profile",
                "grab_points",
                "extra_rot",
                "wrist_rotation",
            ),
            natural: (
                "kind",
                "width",
                "item",
                "upright",
                "last_side",
                "loose",
                "withdrawing",
                "withdraw_side",
                "pending",
                "support_pose",
                "support_origin",
                "pending_support",
                "reach_failure",
                "refused",
                "carried_grasps",
                "bowl_grasps",
            ),
            body.ik: ("skill_lean_limit", "wrist_free"),
        }
        log_size, steps_size = len(self.log), len(natural.steps)
        snapshots = {
            owner: {key: deepcopy(getattr(owner, key)) for key in keys if hasattr(owner, key)}
            for owner, keys in fields.items()
        }
        try:
            self.sync_pose()
            self.reset_motion_constraints()
            self.step_toward, self.precise_motion = False, True
            if prepare is not None:
                prepare(self)
            frames, _, _ = self._move(step(self), self.objects_h())
            return frames is not None
        except SkillError:
            return False
        finally:
            for owner, keys in fields.items():
                for key in keys:
                    if key in snapshots[owner]:
                        setattr(owner, key, snapshots[owner][key])
                    else:
                        owner.__dict__.pop(key, None)
            body.T = transform
            body.ik.set_base(transform)
            body.restore(saved)
            del self.log[log_size:]
            del natural.steps[steps_size:]

    def begin(self, phases: list[dict], now: float) -> None:
        """Queue a skill's phases and start deciding at once (the body starts on the first call if needed)."""
        if self.blocked_reason and self.attached:
            raise SkillError("blocked while holding an item; recovery is required before a new task")
        self.queue = [dict(p) for p in phases]
        self.standing_clear = False
        self.reset_motion_constraints()
        self.failed, self.gave_up, self.refusals = None, False, 0
        self.reach_failure = None
        self.tries = 0
        self.recovery_error = None
        self.skill_recovery = None
        self.blocked_reason = None
        self.release_checks.clear()
        self.placement_path_guard = None
        self.slice_descent_guard = None
        self.carried_path = None
        self.wrist_rotation = {"l": None, "r": None}
        if self.t0 is None:
            self._start(now)
        self.reach_rotation = {}
        self.carried_turn = {}
        self.reach_progress = 1.0
        profile = getattr(self, "reach_profile", None)
        ik = getattr(self.body, "ik", None)
        if ik is not None:
            ik.extra_joint_limits = profile.joint_limits() if profile else {}
        self.natural.bowl_grasps.clear()
        self.natural.carried_grasps.clear()
        for side in ("l", "r"):
            if self.body.held[side] is None:
                self.natural.classify(side, None)
        self.state, self.next_ask = "idle", now

    def _disable_contacts(self, side, label):
        self.contacts_off.add((side, label))

    def _enable_contacts(self, side, label):
        self.contacts_off.discard((side, label))
        self.pending_restore.pop((side, label), None)

    def busy(self) -> bool:
        return self.t0 is not None and self.state not in ("done", "waiting")

    def held_side(self, label: str) -> str | None:
        return next((s for s in "lr" if self.body.held[s] == label), None)

    def holding(self, label: str) -> str:
        side = self.held_side(label)
        if side is None:
            raise SkillError(f"{label} is not held")
        return side

    def _finish(self, now: float) -> None:
        self.queue = []
        self.motion_contacts = None
        for side in ("l", "r"):
            if self.body.held[side] is None:
                self.extra_rot[side] = self.wrist_rotation[side] = None
        if self.natural is not None and self.natural.bowl_grasps:
            for side in list(self.natural.bowl_grasps):
                if self.body.held[side] is not None:
                    continue
                del self.natural.bowl_grasps[side]
                self.natural.kind[side], self.natural.item[side] = "top", None
                self.natural.upright[side] = False
                self.body.closure[side] = 0.0
            self.precise_motion = True
        if self.retract:
            self.sync_pose()
            try:
                self._play(now, self._retract_frames(), [], "returning")
            except SkillError as exc:
                self.block(str(exc), now)
        else:
            self.state = "done"

    def _fail(self, now: float, reason: str) -> None:
        ph = self.queue[0] if self.queue else None
        if ph is not None and ph.get("on_failure") and self.attached:
            self.queue = ph["on_failure"](self)
            self.recovery_error = reason
            self._result(now - self.t0, "recover held item", reason)
            self.tries, self.state, self.next_ask = 0, "idle", now
            return
        self.block(reason, now)

    def block(self, reason: str, now: float | None = None) -> None:
        stopped_at = float(self.data.time) if now is None else now
        recovery = getattr(self, "skill_recovery", None)
        if recovery is not None:
            super().block(reason, stopped_at)
            if recovery.retry(self, reason, stopped_at):
                self._result(stopped_at - self.t0, "recover skill", reason)
                return
        if not self.attached and getattr(self, "reach_failure", None):
            self.failed = reason
            self.blocked_reason = None
            self.queue = []
            self.sync_pose()
            self.phase_name = "return empty hands after failed reach"
            try:
                self._finish(stopped_at)
            except (ValueError, RuntimeError) as exc:
                reason = f"{reason}; empty-hand retreat could not be planned: {exc}"
            else:
                return
        self.failed = reason
        self.queue = []
        if self.blocked_reason != reason and self.t0 is not None:
            self._result((float(self.data.time) if now is None else now) - self.t0, "skill blocked", reason)
        super().block(reason, now)

    def sync_pose(self):
        """Start replanning from measured joints, stance and hand positions."""
        self.hold_base = self.data.qpos[self.base_adr].copy()
        self.hold_legs = self.data.qpos[self.leg_adr].copy()
        self.target = np.array([self.data.qpos[self.model.joint(n).qposadr[0]] for n in self.body.names])
        self.body.ik.d.qpos[self.body.qadr] = self.target
        leg_adr = [self.body.ik._qadr(n) for n in self.leg_names]
        self.body.ik.d.qpos[leg_adr] = self.hold_legs
        base = self.model.body("base").id
        point = self.frame.point(self.data.xpos[base])
        rot = self.frame.rotation(self.data.xmat[base].reshape(3, 3))
        self.natural.set_stance(
            [point[0], point[1], math.atan2(rot[1, 0], rot[0, 0]), point[2]],
            pitch=math.atan2(-rot[2, 0], math.hypot(rot[0, 0], rot[1, 0])),
        )
        mujoco.mj_kinematics(self.body.ik.m, self.body.ik.d)
        for side in "lr":
            if self.body.engaged[side] is not None or self.body.held[side] is not None:
                self.body.engaged[side] = self.frame.point(self.measured_pinch(side))

    def _decide(self, now: float) -> None:
        t = round(now - self.t0, 3)
        self.motion_contacts = None
        if self.failed is not None:
            return
        while self.queue:
            ph = self.queue[0]
            if ph["kind"] == "frames":
                self.phase_name = ph["name"]
                if ph.get("motion_started"):
                    arrived, error = ph["arrival"](self)
                    if arrived:
                        self._emit("motion_arrived", phase=self.phase_name, **error)
                        self.queue.pop(0)
                        continue
                    deadline = ph.setdefault("arrival_deadline", now + 0.6)
                    if now >= deadline:
                        self._fail(now, f"{self.phase_name}: actual arrival failed: {error}")
                    else:
                        self.state, self.next_ask = "idle", now + 0.01
                    return
                try:
                    if ph.get("sync", True):
                        self.sync_pose()
                    frames = ph["plan"](self)
                except (ValueError, RuntimeError) as exc:
                    self._fail(now, f"{self.phase_name}: {exc}")
                    return
                if ph.get("arrival") is not None:
                    ph["motion_started"] = True
                else:
                    self.queue.pop(0)
                if frames:
                    self._play(now, frames, [], "moving")
                    return
                continue
            if ph["kind"] == "posture":
                self.phase_name = ph.get("name", "change supported posture")
                if ph.get("support_started"):
                    arrived, error = self.natural.complete_support()
                    if arrived:
                        self._emit("posture_arrived", **error)
                        self.queue.pop(0)
                        continue
                    deadline = ph.setdefault("arrival_deadline", now + 0.6)
                    if now >= deadline:
                        self._fail(now, f"supported posture arrival failed: {error}")
                    else:
                        self.state, self.next_ask = "idle", now + 0.01
                    return
                try:
                    self.sync_pose()
                    height = ph["height"](self) if callable(ph["height"]) else ph["height"]
                    pitch = math.radians(ph.get("pitch_deg", 0.0))
                    frames = self.natural.crouch_frames(height, pitch=pitch)
                    ph["support_started"] = True
                except (ValueError, RuntimeError) as exc:
                    self._fail(now, f"supported posture failed: {exc}")
                    return
                if self.natural.support_origin is None:
                    self.natural.support_origin = dict(
                        ph.get("origin")
                        or dict(yaw=self.natural.stance()[2], lean=self.motion_lean_deg, wrist=self.motion_wrist_free)
                    )
                self.motion_lean_deg = ph.get("lean_deg", SKILL_MAX_LEAN_DEG)
                self.motion_wrist_free = ph.get("wrist_free", False)
                self.hold_stance = True
                self._play(now, frames, [], "moving")
                return
            if ph["kind"] == "stance":
                self.queue.pop(0)
                self.phase_name = "step before reaching"
                try:
                    if ph.get("fixed", False):
                        ph["side"](self)
                        self.natural._check_path([self.natural.stance()], [self.body.joints()], None, payload=True)
                        frames = []
                    elif ph.get("goal") is not None:
                        frames = self._goal_stance_frames(ph)
                    else:
                        frames = self.natural.stance_frames(
                            self.frame.point(ph["point"](self)), ph["side"](self), ph.get("max_step", SKILL_MAX_STEP),
                            purpose=ph.get("purpose", "reach"), **(dict(required=True) if ph.get("required") else {}),
                        )
                except (ValueError, RuntimeError) as exc:
                    self._fail(now, f"footstep failed: {exc}")
                    return
                self.hold_stance = ph.get("fixed", False) or getattr(self, "stance_holds", False)
                if frames:
                    self._play(now, frames, [], "moving")
                    return
                continue
            if ph["kind"] == "standin":
                mark = ph.setdefault("mark", len(self.released))
                if ph.get("until") == "attached":
                    done = ph["item"] in self.attached
                else:
                    done = ph["item"] in self.released[mark:]
                if done:
                    self.queue.pop(0)
                    continue
            elif ph["kind"] == "steps":
                try:
                    met = ph.get("until") is not None and bool(ph["until"](self))
                except SkillError as exc:
                    self._fail(now, str(exc))
                    return
                if not met and not ph["steps"] and ph.get("required"):
                    self._fail(now, f"arrival correction budget exhausted: {ph.get('name', 'steps')}")
                    return
                if met or not ph["steps"]:
                    self.queue.pop(0)
                    if met:
                        self._result(t, ph.get("name", "steps"), "condition met")
                    continue
            elif ph["kind"] == "call":
                self.queue.pop(0)
                try:
                    ph["fn"](self)
                except SkillError as exc:
                    self._fail(now, str(exc))
                    return
                continue
            elif ph["kind"] == "hold":
                start = ph.setdefault("t_start", now)
                try:
                    met = bool(ph["until"](self))
                except TaskSuperseded as exc:
                    self.queue = []
                    sh.ScriptedPickPlaceHuman.block(self, str(exc), now)
                    return
                except SkillError as exc:
                    self._fail(now, str(exc))
                    return
                if met or now - start >= ph["timeout"]:
                    if not met and ph.get("required"):
                        self.block(
                            ph.get("timeout_error") or f"arrival timeout: {ph.get('name', 'required hold')}", now
                        )
                        return
                    self.queue.pop(0)
                    ph["met"] = met
                    self._result(t, ph.get("name", "hold"), "condition met" if met else "timed out")
                    if not met and ph.get("on_timeout") is not None:
                        self.queue[:0] = ph["on_timeout"]
                    continue
                self.phase_name, self.state = ph.get("name", "hold"), "idle"
                self.next_ask = now + 0.1
                return
            break
        if not self.queue:
            self._finish(now)
            return
        ph = self.queue[0]
        self.phase_name = ph.get("name", ph["kind"])
        ph["decisions"] = ph.get("decisions", 0) + 1
        cap = ph.setdefault("cap", MAX_PHASE_DECISIONS + 4 * len(ph.get("steps") or ()))
        if ph["decisions"] > cap:
            self._fail(now, f"{self.phase_name}: no progress after {cap} moves")
            return
        objects = self.objects_h()
        try:
            if ph["kind"] == "standin":
                if ph.get("until") == "attached" and ph["item"] not in self.attached:
                    drops = [objects[ph["item"]] + np.array([0.0, 0.0, 0.15])]
                else:
                    drops = [self.frame.point(np.asarray(ph["drop"](), float))]
                targets = self.natural.standin_targets(objects, [ph["item"]], drops)
                if not targets:
                    raise SkillError(f"no stand-in target for {ph['item']}")
                by_hand = by_hand_from_labels(targets)
            else:
                by_hand = ph["steps"][0](self)
                if by_hand is None:
                    ph["steps"].pop(0)
                    self.next_ask = now
                    return
        except SkillError as exc:
            self._fail(now, str(exc))
            return
        tries = getattr(self, "tries", 0)
        if tries:
            by_hand = {s: dict(a, **({"z": a["z"] + 0.015 * tries} if "z" in a else {})) for s, a in by_hand.items()}
        frames, events, result = self._move(by_hand, objects)
        if (
            frames is None
            and getattr(self.natural, "reach_failure", None)
            and ((ph["kind"] == "standin" and ph.get("until") == "attached") or ph.get("retry_pick"))
            and not self.attached
            and len(by_hand) == 1
        ):
            old_side = next(iter(by_hand))
            other = "r" if old_side == "l" else "l"
            tried = ph.setdefault("tried_hands", {old_side})
            if other not in tried:
                tried.add(other)
                previous_force = self.force_side
                self.force_side = other
                self.natural.side_last = {}
                if ph.get("retry_pick"):
                    retry_steps = ph["retry_pick"](other)
                    retry_hand = retry_steps[0](self)
                else:
                    targets = self.natural.standin_targets(objects, [ph["item"]], drops)
                    retry_hand = by_hand_from_labels(targets)
                self._emit("grasp_hand_retry", item=ph["item"], from_hand=old_side, hand=other, reason=result)
                frames, events, result = self._move(retry_hand, objects)
                by_hand = retry_hand
                if frames is None:
                    self.force_side = previous_force
                    if ph.get("retry_pick"):
                        ph["retry_pick"](old_side)
                else:
                    if ph.get("retry_pick"):
                        ph["steps"] = retry_steps
                    self._emit("grasp_hand_changed", item=ph["item"], hand=other)
        self.decisions.append(dict(kind="decision", k=len(self.decisions), t_issue=t, what=self.phase_name,
                                   args=dict(tool="move_eef", move_eef=dict(targets=by_hand))))  # fmt: skip
        self._result(t, self.phase_name, result)
        if frames is None:
            if getattr(self, "tries", 0) < getattr(self, "step_retries", 0):
                self.tries += 1
                self.next_ask = now
                return
            self.tries = 0
            if ph.get("optional") and ph["kind"] == "steps":
                self.queue.pop(0)
                if ph.get("on_skip") is not None:
                    ph["on_skip"](self)
                self._result(t, self.phase_name, f"left out: {result}")
                self.next_ask = now
                return
            self.reach_failure = getattr(self.natural, "reach_failure", None)
            if self.reach_failure:
                self.reach_failure["phase"] = self.phase_name
            self._fail(now, f"{self.phase_name}: {result}")
            return
        self.tries = 0
        if ph["kind"] == "steps":
            ph["steps"].pop(0)
        state = "gripping" if any("gripper" in a for a in by_hand.values()) else "moving"
        self.motion_contacts = ph.get("contact_targets")
        if ph.get("on_planned") is not None:
            ph["on_planned"](self, frames)
        if ph.get("on_planned_events") is not None:
            try:
                ph["on_planned_events"](self, frames, events)
            except SkillError as exc:
                self._fail(now, str(exc))
                return
        self._play(now, frames, events, state)


def check(task: str, scene: SkillScene, info: dict, human: HumanMotionController, track: dict):
    """Recipe success comes only from the engine; motion diagnostics stay separate."""
    engine = scene.engine
    if engine is None:
        raise RuntimeError("HumanTaskExecutor outcome requires its State Engine")
    if "all_bystanders" in info:
        track_bystanders(scene, info["all_bystanders"], track)
    engine.observe()
    return engine.task_evaluation(task, info, scope="live")


def free_wrist_commands(h) -> None:
    """Release the commanded wrist rotations a failed move left (the own-stall exit only)."""
    h.wrist_rotation = {"l": None, "r": None}
    h.extra_rot = {"l": None, "r": None}


class HumanTaskExecutor:
    """Own one task execution, backend selection, measured outcome, and recovery accounting."""

    adapter = SandwichAdapter()

    def __init__(
        self,
        model,
        data,
        engine,
        specs: dict,
        fixtures=None,
        controller=None,
        slowdown: float = 1.0,
        *,
        contact_policy,
        actor_id="human",
        adapter=None,
    ):
        self.model, self.data, self.engine = model, data, engine
        if adapter is not None:
            self.adapter = adapter
        cream = getattr(getattr(fixtures, "spread", None), "cream", None)
        if cream is not None and cream.model is not model:
            from cooke.kitchen.effects.cream_extrusion import CreamExtrusion

            CreamExtrusion(model, data)
        self.scene = self.adapter.build_scene(model, data, engine, fixtures)
        items = [
            n for n in self.scene.items if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{PREFIX}{n}_free") >= 0
        ]
        human_controller = getattr(self.adapter, "human_controller", HumanMotionController)
        self.human = human_controller(
            model, data, items, self.scene.plate, engine=engine, specs=specs, slowdown=slowdown, controller=controller
        )
        self.adapter.configure_human(self.human)
        self.tasks = self.adapter.catalogue(self.scene)
        self.current: dict | None = None
        self.results: list[dict] = []
        self.pnp_replay = None
        self.pending_pnp_fallback = None
        self.shared_contact_policy = contact_policy
        self.actor_id = actor_id
        contact_policy.bind(actor_id, self.human)
        self.execution_time = float(data.time)
        self._pnp_done = False
        self._pnp_error = None

    def prepare(self, execution_time):
        self.execution_time = float(execution_time)
        h, cur = self.human, self.current
        if cur and self.pnp_replay is None and not h.frames and not h.blocked_reason:
            info = cur["info"]
            if info.get("defer_destination") and not info.get("placing") and info.get("item") in h.attached:
                status = self.engine.phase_status(cur["task"], info, "place")
                if status["status"] == "obsolete":
                    info.update(
                        phase_status=status,
                        phase_evaluation=status["evaluation"],
                        stage="replan_required",
                        superseded=status["reason"],
                        placement_wait_reason=status["reason"],
                    )
                    h.queue = []
                    sh.ScriptedPickPlaceHuman.block(h, status["reason"], self.execution_time)
        if self.pnp_replay is None and not self.pending_pnp_fallback:
            self.human.prepare(self.execution_time)
        self.shared_contact_policy.refresh()

    def recovery_status(self):
        recovery = getattr(self.human, "skill_recovery", None)
        return recovery.progress.observation() if recovery and recovery.progress else None

    def destination(self, support, xy=None):
        """Describe a bound support from this actor's perspective."""
        if support is None:
            return None
        boards = {b["name"] for b in self.engine.containers.get("board", [])}
        role = "your board" if support == self.scene.board else "partner board" if support in boards else support
        result = dict(on=support, role=role)
        if xy is not None:
            result["xy"] = list(xy)
        return result

    def execution_observation(self):
        """One informational view for every human policy; no recovery commands."""
        cur = self.current
        if cur is None:
            return None
        info = cur.get("recipe_info", cur["info"])
        contract = skill_contract(cur["task"])
        return dict(
            task_id=cur["task"],
            description=contract.description,
            contract_version=contract.version,
            completion=contract.completion,
            stage=info.get("stage", "execute"),
            motion_phase=self.human.phase_name,
            motion_connection=deepcopy(getattr(self.human, "motion_connection_status", None)),
            interrupted_task=info.get("interrupted_task"),
            destination=self.destination(info.get("on"), info.get("placement_xy")),
            bindings={
                key: info[key]
                for key in ("item", "on", "knife", "role", "half", "recovery_item", "place", "target", "bowl", "tool")
                if key in info
            },
            holding=list(self.human.attached),
            execution_id=cur.get("execution_id"),
            attempt_id=cur.get("attempt_id"),
            recovery=self.recovery_status(),
            phase_evaluation=info.get("phase_evaluation"),
            phase_status=info.get("phase_status"),
            task_evaluation=asdict(
                self.engine.task_evaluation(
                    cur["task"], {**info, "execution_id": cur.get("execution_id"), "attempt_id": cur.get("attempt_id")}
                )
            ),
        )

    def activity(self):
        """Read executor evidence only; no motion, task admission, or future-work inference."""
        h = self.human
        cur = self.current or {}
        pending = self.pending_pnp_fallback
        info = cur.get("recipe_info", cur.get("info", {}))
        recovery = bool(info.get("recovery") or pending or (cur and getattr(h, "recovery_error", None)))
        phase, category, reason = h.phase_name, "unknown", "unclassified_executor_state"
        if h.blocked_reason:
            category, reason = "wait", h.blocked_reason
        elif "settle_started" in cur:
            phase, category, reason = "wait for placement to settle", "wait", "released_object_settling"
        elif pending and not cur:
            category, reason = "wait", "pending_recovery"
        elif self.pnp_replay is not None:
            replay = self.pnp_replay
            if getattr(replay, "external_physics", False):
                phase = str(replay.phases[min(replay.index, len(replay.phases) - 1)])
            else:
                t = max(0.0, self.execution_time - replay.started)
                index = max(0, min(len(replay.phase) - 1, int(np.searchsorted(replay.time, t, side="right") - 1)))
                phase = str(replay.phase[index])
            if getattr(replay, "paused", False):
                category, reason = "wait", "pnp_paused"
            elif phase in (
                "step",
                "raise",
                "clearance",
                "approach",
                "preshape",
                "preshape_terminal",
                "grasp",
                "capture_approach",
                "palm_align",
                "capture",
                "close",
                "lift",
                "transport",
                "lower",
                "hold",
                "release",
                "release_retreat",
                "release_open",
            ):
                category, reason = "active_work", None
            elif phase == "release_free":
                category, reason = "wait", "released_object_settling"
            elif phase == "initial":
                category, reason = "wait", "replay_initial_state"
        elif not cur and getattr(h, "standing_clear", False) and h.frames:
            category, reason = "wait", "no_running_task"
        elif h.state in ("moving", "gripping", "returning") and h.frames:
            category, reason = "active_work", None
        elif h.state == "idle" and h.queue and h.queue[0].get("kind") == "hold":
            ph = h.queue[0]
            category = ph.get("activity", "unknown")
            reason = info.get("placement_wait_reason") or ph.get("wait_reason")
            if category == "unknown":
                reason = "unlabelled_executor_hold"
        elif not cur:
            category, reason = "wait", "no_running_task"
        elif h.state == "idle":
            category, reason = "wait", "executor_between_moves"
        return dict(
            category=category,
            recovery=recovery,
            task=cur.get("task") or (pending[0] if pending else None),
            execution_id=cur.get("execution_id"),
            attempt_id=cur.get("attempt_id"),
            phase=phase,
            wait_reason=reason,
            held=list(h.attached),
        )

    def preview(self, execution_time):
        if self.pnp_replay is not None:
            if getattr(self.pnp_replay, "external_physics", False):
                raise RuntimeError("Whole-world PnP transitions cannot submit concurrent actor actions")
            return self.pnp_replay.preview(execution_time)
        return self.human.preview(execution_time)

    def resume_target(self, execution_time):
        """Return the measured interrupted pose when drift requires a checked connection.

        The runner keeps the task clock frozen while the shared-space controller
        follows this connection. The original frames and physical events remain
        owned by the executor and are not consumed or reconstructed here.
        """
        replay, h = self.pnp_replay, self.human
        if h.blocked_reason:
            return None
        if replay is not None:
            if getattr(replay, "external_physics", False) or not replay.paused:
                return None
            target = replay.preview(execution_time)
            difference = np.abs(h.data.qpos[replay.adr] - np.array([target[n] for n in replay.names]))
            tolerance = np.where(replay.slide_joints, 0.02, 0.1)
            return target if np.any(difference > tolerance) else None
        if not h._execution_paused or h.target is None:
            return None
        actual = np.array([h.data.qpos[h.model.joint(n).qposadr[0]] for n in h.body.names])
        baseline = getattr(h, "_pause_tracking_error", np.zeros_like(actual))
        arm = sh.arm_mask(h.body.names)
        if np.max((np.abs(actual - h.target) - baseline)[arm], initial=0.0) <= 0.08:
            return None
        target = dict(zip(h.body.names, map(float, h.target)))
        target.update(zip(sh.BASE_JOINTS, map(float, h.hold_base)))
        target.update(zip(h.leg_names, map(float, h.hold_legs)))
        if np.array_equal(getattr(h, "_pause_target", None), h.target):
            target.update({n: v for n, v in h._pause_pose.items() if not n.startswith(("lh_", "rh_"))})
        return target

    def before_physics(self, hold, execution_time, *, paused=False, pause_target=None):
        """PnP assistance runs at physics cadence; task accounting does not."""
        self.shared_contact_policy.refresh()
        replay = self.pnp_replay
        if replay is None or getattr(replay, "external_physics", False) or self._pnp_done:
            return
        try:
            if pause_target is not None:
                if not paused:
                    raise ValueError("A withdrawal target requires a paused task clock")
                replay.hold(hold, pause_target={n: pause_target[n] for n in replay.names if n in pause_target})
                return
            self._pnp_done = replay.update(
                hold, execution_time=execution_time, paused=paused or bool(self.human.blocked_reason)
            )
        except RuntimeError as exc:
            self._pnp_error = str(exc)
            replay.abort(self._pnp_error)

    def reservation_preview(self, execution_time, dt):
        """Reserve the prepared movement before entering a shared approach.

        Sample the whole prepared segment, not merely the next control tick.
        This is conservative admission; actual occupancy is still checked.
        """
        times = [execution_time, execution_time + dt, execution_time + 0.25]
        if self.pnp_replay is None and self.human.frames:
            end = self.human.play_t0 + len(self.human.frames) * self.human.play_dt
            if end > execution_time:
                times.extend(np.linspace(execution_time, end, 9))
        return [self.preview(float(t)) for t in sorted(set(times))]

    def after_physics(self):
        replay = self.pnp_replay
        if replay is not None and not getattr(replay, "external_physics", False) and not self._pnp_done:
            replay.after_physics()

    def _fallback(self, cur, row):
        eligible = "pnp" in skill_contract(cur["task"]).backends
        shared_wait = str(row.get("result", "")).startswith("shared space:")
        if (
            not row["ok"]
            and row.get("status") != "superseded"
            and not shared_wait
            and eligible
            and not self.human.attached
            and os.environ.get("COOKE_PNP_ROUTE") == "fallback"
            and os.environ.get("COOKE_ORIGINAL_PNP_OUTPUT")
            and cur.get("executor") != "canapeteam_original_pnp"
        ):
            info = dict(cur["info"])
            info.pop("recovery_item", None)
            self.pending_pnp_fallback = (cur["task"], info)
            row["fallback_pending"] = "canapeteam_original_pnp"
            return True
        return False

    def _blocked_result(self):
        cur = self.current
        if cur is None or cur.get("blocked_reported"):
            return None
        cur["blocked_reported"] = True
        recovery = getattr(self.human, "skill_recovery", None)
        reason = self.human.blocked_reason or self.human.failed
        if recovery and recovery.progress and recovery.progress.status != "exhausted":
            recovery.progress.finish("failed", reason)
        row = dict(
            task=cur["task"],
            ok=False,
            motion_ok=False,
            result=reason,
            motion_error=reason,
            needs_recovery=True,
            recovery_status=self.recovery_status(),
            holding=list(self.human.attached),
            t_start=cur["t_start"],
            t_end=float(self.data.time),
            execution_id=cur.get("execution_id"),
            attempt_id=cur.get("attempt_id"),
            executor=cur.get("executor", "dedicated_recipe_skill"),
            contract_version=skill_contract(cur["task"]).version,
            recovery_events=list(cur["info"].get("recovery_events", [])),
        )
        evaluation = self.engine.task_evaluation(
            cur["task"],
            {
                **cur.get("recipe_info", cur["info"]),
                "execution_id": cur.get("execution_id"),
                "attempt_id": cur.get("attempt_id"),
            },
            scope="live",
        )
        row["task_evaluation"] = asdict(evaluation)
        row["task_satisfied"] = evaluation.satisfied
        row["ok"] = evaluation.satisfied is True
        row["outcome_source"] = "state_engine"
        if cur["info"].get("superseded"):
            row.update(
                status="superseded", motion_ok=None, motion_error=None, needs_recovery=False, replan_required=True
            )
            if recovery and recovery.progress:
                recovery.progress.finish("interrupted", row["result"])
                row["recovery_status"] = self.recovery_status()
        else:
            self._reach_assistance(cur, row)
        self.results.append(row)
        fallback = self._fallback(cur, row)
        replan = (
            bool(self.human.failed or (self.pnp_replay is not None and self._pnp_error))
            and not self.human.attached
            and not str(row["result"]).startswith("shared space:")
        )
        if fallback or replan:
            if self.pnp_replay is not None:
                self.pnp_replay.restore()
                self.human.release_checks.pop(self.pnp_replay.item, None)
                self.human.grab_points.clear()
                self.human.group.clear()
                self.pnp_replay = None
                self._pnp_done = False
                self._pnp_error = None
            self.human.motion_contacts = None
            self.human.allowed = None
            self.human.blocked_reason = None
            self.human.state = "done"
            self.current = None
            row["needs_recovery"] = False
            row["replan_required"] = not fallback
        return row

    def _reach_assistance(self, cur, row):
        failure = getattr(self.human, "reach_failure", None)
        if failure is None:
            return
        if not isinstance(failure, dict):
            row["reach_diagnostic"] = dict(stopped=str(failure))
            return
        row["reach_diagnostic"] = failure
        if row.get("task_satisfied") is True or (isinstance(failure, dict) and failure.get("kind") == "given_up"):
            return
        holding = bool(self.human.attached)
        target = cur["info"].get("on" if holding else "item")
        spec = self.scene.items.get(target, {})
        describe = getattr(self.adapter, "describe_item", None)
        label = (describe(cur["info"], target) if describe is not None else None) or " ".join(
            str(spec[k]).replace("_", " ") for k in ("ingredient", "colour", "kind") if spec.get(k)
        ) or str(target)
        row["assistance"] = dict(
            reason="approach_plan_failed",
            target_description=label,
            target=target,
            failed_phase=failure.get("phase"),
            explanation="The attempted hand approach could not be planned. The object may be reachable through another approach.",
            holding=list(self.human.attached),
            need=(
                "Where the item you hold goes is out of your reach."
                if holding
                else f"The {label} is out of your reach from your side of the table."
            ),
            retry_when="The target position or available access changes.",
        )

    def pending_plan(self):
        """Rebind a deferred recovery for both candidate display and execution."""
        if self.pending_pnp_fallback is None:
            return None, "no pending PnP fallback"
        task, info = self.pending_pnp_fallback
        if self.human.attached or self.current is not None:
            return None, "PnP fallback needs an idle empty hand; held-object recovery remains blocked"
        from cooke.tasks.state_rules import slot_resource, manipulated_items

        h, scene = self.human, self.scene
        saved = (dict(h.grab_points), dict(h.group))
        prior = {key: getattr(scene, key, None) for key in ("reserved_items", "reserved_slots", "last_slot_xy")}
        try:
            peers = []
            if hasattr(scene, "schedule_peers"):
                pending_items = set()
                for peer in scene.schedule_peers:
                    if peer.current is not None:
                        peers.append(peer.current.get("recipe_info", peer.current["info"]))
                    elif getattr(peer, "pending_pnp_fallback", None):
                        pending_items.update(manipulated_items(peer.pending_pnp_fallback[1]))
                scene.reserved_items = pending_items | set().union(*(manipulated_items(row) for row in peers))
                scene.reserved_slots = {slot_resource(row["slot"]) for row in peers if row.get("slot") is not None}
            item = info.get("item")
            if task == "TakeToastOut" and item in scene.items and not skill_geometry.in_toaster(scene, item):
                if not scene.in_play(item):
                    raise SkillError("the original fallback item is no longer available")
                if item in getattr(scene, "reserved_items", ()) or scene.engine.state["holders"].get(item):
                    return None, "PnP fallback item is held or reserved by another actor"
                fresh_info = dict(info)
                bottom = scene.engine.state["sandwich"].get("bottom")
                if info["role"] == "top":
                    if bottom is None or bottom == item:
                        return None, "PnP fallback is waiting for a current bottom bread support"
                    fresh_info["on"] = bottom
                else:
                    fresh_info["on"] = scene.plate
            else:
                _, fresh_info = self.adapter.plan(task, scene, h, item)
            if "role" in info:
                fresh_info["role"] = info["role"]
            if fresh_info.get("defer_destination"):
                fresh_info["placing"] = True
            if fresh_info.get("item") != info.get("item"):
                raise SkillError("the original fallback item is no longer available")
            if fresh_info.get("defer_destination") and fresh_info.get("on") is None:
                return None, "PnP fallback needs a current assembly support"
            for key in ("execution_id", "decision_snapshot_id"):
                if key in info:
                    fresh_info[key] = info[key]
            return fresh_info, None
        finally:
            h.grab_points, h.group = saved
            for key, value in prior.items():
                if value is None:
                    scene.__dict__.pop(key, None)
                else:
                    setattr(scene, key, value)

    def start_pending_pnp_fallback(self, *, start_check=None):
        """Retry the same failed transfer from its current, unreset physical state."""
        if self.pending_pnp_fallback is None:
            return "no pending PnP fallback"
        task, _ = self.pending_pnp_fallback
        try:
            fresh_info, reason = self.pending_plan()
            if reason:
                return reason
            if start_check is None:
                from .human_schedule import reservations

                occupied, _, _ = reservations(getattr(self.scene, "schedule_peers", ()))
                if fresh_info.get("on") in occupied:
                    return "PnP fallback destination is reserved by another actor"
            if start_check is not None:
                reason = start_check(task, fresh_info)
                if reason:
                    return reason
            self.pending_pnp_fallback = None
            fresh_info["recovery"] = True
            return self._start_original_recipe(task, fresh_info)
        except (ValueError, RuntimeError, KeyError) as exc:
            self.pending_pnp_fallback = None
            return f"original PnP fallback rejected {task}: {exc}"

    def start_pick_place(
        self,
        item,
        goal_pose,
        *,
        scenario,
        output_root,
        support_geom=None,
        support_body=None,
        support_bodies=None,
        allow_goal_yaw=False,
        match_rotation=True,
        candidate_check=None,
    ):
        """Explicit original PnP entry point (single human, freeze mode).

        goal_pose is world [x,y,z,qw,qx,qy,qz]. No old-grasp fallback on error.
        This primitive does not set any recipe completion flags.
        """
        if self.current is not None:
            return f"{self.current['task']} is still running"
        from cooke.human.gr1_inside_grasp.live_skill import (
            plan_live,
            Replay,
            ExecutedTransition,
            accepted_goal,
        )
        from cooke.kitchen.fixture_functions import motion_environment_state

        try:
            direct = os.environ.get("COOKE_ORIGINAL_PNP_DIRECT") == "1"
            if direct and self.shared_contact_policy is not None:
                return "Whole-world PnP transitions are disabled in a shared simulator"
            if self.human.attached or self.human.group.get(item):
                return "Shared PnP supports an empty hand and one target; group/held recovery is blocked"
            result_dir, result = plan_live(
                self.model,
                self.data,
                item,
                goal_pose,
                scenario,
                output_root,
                support_geom=support_geom,
                support_body=support_body,
                support_bodies=support_bodies,
                environment_state=motion_environment_state(self.scene.fixtures),
                execute_after_validation=direct,
                shared_world=self.shared_contact_policy is not None,
                contact_policy=self.shared_contact_policy,
                actor_id=self.actor_id,
                allow_goal_yaw=allow_goal_yaw,
                match_rotation=match_rotation,
                candidate_check=candidate_check,
                selection_success_limit=1,
                collateral_limits=dict(
                    collateral_translation_m=BYSTANDER_MOVE_M, collateral_tilt_deg=BYSTANDER_TILT_DEG
                ),
            )
            requested_goal = list(goal_pose)
            goal_pose = accepted_goal(goal_pose, result, allow_yaw=allow_goal_yaw)
            if self.human.t0 is None:
                self.human._start(self.execution_time)
            self.human.blocked_reason = None
            self.human.failed = None
            self._pnp_done, self._pnp_error = False, None
            replay_supports = list(support_bodies or ([support_body] if support_body else ()))
            if support_geom is not None:
                support_id = int(self.model.geom_bodyid[self.model.geom(support_geom).id])
                support_name = self.model.body(support_id).name
                if support_name not in replay_supports:
                    replay_supports.append(support_name)
            self.pnp_replay = (
                ExecutedTransition(self.human, item, result_dir, result, self.scene.fixtures)
                if direct
                else Replay(
                    self.human,
                    item,
                    result_dir,
                    result,
                    contact_policy=self.shared_contact_policy,
                    actor_id=self.actor_id,
                    execution_time=self.execution_time,
                    support_bodies=replay_supports,
                )
            )
        except (ValueError, RuntimeError) as exc:
            return str(exc)
        from cooke.human.gr1_pick_place.robot_model import SupportRelativePose

        self.pnp_support_relative = (
            SupportRelativePose(
                self.model, self.data, support_geom, goal_pose, body_name=support_body, support_bodies=support_bodies
            )
            if support_geom or support_body
            else None
        )
        self.current = dict(
            task=f"PickPlace_{item}",
            t_start=float(self.data.time),
            execution_id=uuid.uuid4().hex,
            attempt_id=uuid.uuid4().hex,
            info=dict(
                item=item,
                goal_pose=list(goal_pose),
                requested_goal_pose=requested_goal,
                allow_goal_yaw=allow_goal_yaw,
                match_rotation=match_rotation,
                result_dir=str(result_dir),
            ),
        )

        def release_reason():
            expected = (
                self.pnp_support_relative.pose(self.data)
                if self.pnp_support_relative is not None
                else np.asarray(goal_pose)
            )
            body = self.model.body(PREFIX + item).id
            distance = float(np.linalg.norm(self.data.xpos[body] - expected[:3]))
            angle = Replay._angle(self.data.xquat[body], expected[3:])
            return (
                f"PnP release rejected: target error {distance:.3f}m/{angle:.1f}deg"
                if distance > 0.025 or angle > 15
                else None
            )

        self.human.release_checks[item] = release_reason
        return None

    def running(self) -> bool:
        return self.current is not None

    def clearing(self) -> bool:
        """stand_clear's step back is still playing (the person is idle, not asked again until he stands)."""
        return bool(getattr(self.human, "standing_clear", False) and self.human.frames)

    def stand_clear(self) -> bool:
        """An idle Canapé person left pressed into the worktop steps straight back until he stands where the planner
        lets a stance be (natural_human.stance_ok, the reach profile's skin budget).

        A reach no allowed stance can make ends pressed to the worktop (reach_pressed_to_worktop); in Solo
        and Pair the next skill's first step leaves from there. A person who decides to wait instead stayed in it: H+R
        Argon latency-aware talk seed 0 stood with his torso 2-6.5 cm inside the worktop from
        85.6 to 99.6 s, the whole wait after PlaceCheese_canape_8. Only an idle person (no task, nothing held) with a
        reach profile moves; his decisions, the task and the scene are untouched. Returns whether he steps."""
        h = self.human
        natural = getattr(h, "natural", None)
        if (self.current is not None or self.pnp_replay is not None or self.pending_pnp_fallback is not None
                or h.attached or h.frames or h.blocked_reason or getattr(h, "t0", None) is None
                or getattr(h, "reach_profile", None) is None or natural is None
                or not getattr(natural, "fixtures", None)):
            return False
        h.sync_pose()
        start = natural.stance()
        if natural.stance_ok(start):
            return False
        back = -np.array([math.cos(start[2]), math.sin(start[2])])
        goal = next((c for c in (np.r_[start[:2] + d * back, start[2:]] for d in np.arange(1, 26) * 0.01)
                     if natural.stance_ok(c)), None)
        detail = dict(stance=start.tolist(), skin_gap_m=natural.skin_gap(start))
        if goal is None:
            h._emit("stand_clear_refused", reason="no allowed stance within 25 cm behind", **detail)
            return False
        try:
            with natural.margin_kept():
                frames = natural.stance_frames(None, "l", goal=goal)
        except (ValueError, RuntimeError) as exc:
            h._emit("stand_clear_refused", reason=str(exc), **detail)
            return False
        if not frames:
            h._emit("stand_clear_refused", reason="footsteps refused", **detail)
            return False
        h.queue = []
        h.phase_name = "step back from the worktop"
        h.standing_clear = True
        h._play(self.execution_time, frames, [], "returning")
        h._emit("stand_clear", to=natural.stance().tolist(), frames=len(frames), **detail)
        return True

    def dependency_wait(self):
        """A resumable phase waiting for its measured placement prerequisites."""
        h = self.human
        if self.current and self.current["info"].get("superseded"):
            return dict(
                reason=self.current["info"]["superseded"],
                status="obsolete",
                resumable=False,
                assembly_status=self.engine.assembly_status(),
                elapsed_s=0.0,
                holding=list(h.attached),
            )
        if not self.current or h.frames or h.failed or not h.queue:
            return None
        phase = h.queue[0]
        if phase.get("wait_reason") != "placement_admission" or "t_start" not in phase:
            return None
        info = self.current["info"]
        return dict(
            reason=info.get("placement_wait_reason"),
            assembly_status=self.engine.assembly_status(),
            elapsed_s=max(0.0, self.execution_time - phase["t_start"]),
            holding=list(h.attached),
            resumable=info.get("phase_status", {}).get("resumable", True),
            status=info.get("phase_status", {}).get("status", "waiting"),
        )

    def put_down_offer(self, walk=False):
        """Offer a supported temporary destination without changing execution. ``walk`` (opt-in, the H+R own-stall
        exit, evaluation/own_stall.py; False everywhere else): a destination out of reach where he stands, even with
        the small stance step, is also offered with a walk back to his home stance (a person stuck holding a slice at
        the toaster in an earlier run had none)."""
        if getattr(getattr(self, "engine", None), "canape_cfg", None) is not None:
            from cooke.tasks.canape.skills import held_offer

            return held_offer(self)
        h = self.human
        if not self.current or len(h.attached) != 1:
            return None
        if self.pnp_replay is not None and getattr(self.pnp_replay, "external_physics", False):
            return None
        item = next(iter(h.attached))
        if self.scene.items[item]["kind"] not in ("bread", "cheese", "filling", "sauce", "whole"):
            return None
        from cooke.human.human_recovery import SkillRecovery

        recovery = SkillRecovery(
            self.scene,
            h,
            self.current["task"],
            dict(item=item, all_bystanders=skill_geometry.all_bystanders(self.scene, item)),
            lambda: [],
        )
        footprint = None
        if self.scene.items[item]["kind"] == "bread":
            from cooke.kitchen.props import geom_points

            points = geom_points(self.model, self.data, self.scene.geoms(item))
            radius = np.linalg.norm(points - self.scene.centre(item), axis=1).max()
            footprint = np.full(2, 2 * radius)
        destinations = []
        supports = {b["name"] for b in self.engine.containers.get("board", [])} | {self.scene.board}
        avoided = self.blocked_parking_spots()
        surface = getattr(getattr(self, "engine", None), "work_surface", None)
        bottle_home = self.parking_bottle_home(item)
        if bottle_home is not None:
            supports = {surface["name"]} if surface else set()
        elif avoided and surface:
            supports.add(surface["name"])
        order = sorted(supports)
        if avoided:
            order.sort(key=lambda name: (name in avoided, name != self.scene.board))
        for support in order:
            if any(
                peer.current and peer.current.get("recipe_info", peer.current["info"]).get("on") == support
                for peer in getattr(self.scene, "schedule_peers", ())
            ):
                continue
            if not avoided and bottle_home is None:
                xy = recovery.parking(item, footprint=footprint, support=support)
                if xy is not None:
                    offer = self.parking_offer_at(item, support, xy, walk)
                    if offer:
                        destinations.append(offer)
                continue

            if (not h.failed and self.current["info"].get("on") == support
                    and self.current["info"].get("placement_xy") is not None):
                xy = self.current["info"]["placement_xy"]
                destinations.append(dict(self.destination(support, xy), command_destination=support))
                continue

            tried = []
            separation = 0.05 if bottle_home is not None else 0.12

            def reachable(xy):
                if bottle_home is not None and np.linalg.norm(xy - bottle_home) > 0.09:
                    return False
                if any(np.linalg.norm(xy - old) < separation for old in avoided.get(support, ())):
                    return False
                if len(tried) >= 8 or any(np.linalg.norm(xy - old) < 0.05 for old in tried):
                    return False
                tried.append(xy.copy())
                offer = self.parking_offer_at(item, support, xy, walk=True)
                if offer:
                    destinations.append(offer)
                return bool(offer)

            recovery.parking(item, footprint=footprint, support=support, accept=reachable,
                             near=self.scene.centre(self.scene.board)[:2] if bottle_home is None else bottle_home)
        if not destinations:
            return None
        result = dict(item=item, destinations=destinations)
        if avoided and h.failed:
            result["guidance"] = "The previous parking spot was blocked. Choose a newly offered free spot to put it down."
        return result

    def parking_bottle_home(self, item):
        info = self.current["info"]
        if not getattr(self.human, "sauce_approach", False) or info.get("item") != item:
            return None
        home = info.get("home") if self.current["task"].startswith("SqueezeSauce_") else info.get("bottle_home_xy")
        return None if home is None else np.asarray(home[:2], dtype=float)

    def blocked_parking_spots(self):
        cur = self.current
        if not getattr(self.human, "board_spot", False) or not cur or cur["task"] not in ("PutDownHeld", "ParkObject"):
            return {}
        info = cur["info"]
        avoided = dict(info.get("blocked_parking_spots", {}))
        if getattr(self.human, "failed", None) and info.get("placement_xy") is not None:
            support = info["on"]
            avoided[support] = [*avoided.get(support, ()), info["placement_xy"]]
        return avoided

    def parking_offer_at(self, item, support, xy, walk):
        dest = dict(self.destination(support, xy.tolist()), command_destination=support)
        if self.parking_reachable(item, support, xy):
            return dest
        if self.parking_reachable(item, support, xy, step=True):
            return dict(dest, stance_step=True)
        if walk:
            for mode in ("stand", "step", "walk"):
                if self.parking_reachable(item, support, xy, step=mode == "step", walk=mode == "walk", free_wrist=True):
                    return dict(dest, free_wrist=True, stance_step=mode == "step", walk_home=mode == "walk")
        return None

    def parking_height(self, support):
        surface = getattr(getattr(self, "engine", None), "work_surface", None)
        if surface and support == surface["name"]:
            return float(surface["high"][2])
        return self.scene.top(support)

    def walk_home_goal(self):
        """The stance a walk back to his place ends at: his home position and heading, at the current height."""
        nat = self.human.natural
        home = np.asarray(nat.home, float)
        return np.r_[home[:3], nat.stance()[3]]

    def parking_reachable(self, item, support, xy, step=False, walk=False, free_wrist=False):
        """Reject free board footprints whose carrying approach cannot be planned (``step``: with a small stance step
        toward the target allowed, as the toaster reach takes one; ``walk``: from his home stance, reached by a walk
        there; ``free_wrist``: without a failed move's leftover wrist commands; both the own-stall exit only)."""
        from cooke.human.bowl_skill_motion import carry_target

        scene = self.scene

        def point(h):
            kind = scene.items[item]["kind"]
            if kind == "bread":
                return slice_hover(scene, h, item, xy, self.parking_height(support))
            height = scene.centre(item)[2] - scene.box(item)[0][2] if kind in ("sauce", "whole") else ON_BREAD_DROP
            return carry_target(scene, h, item, np.r_[xy, self.parking_height(support) + height])

        prepare = (lambda hh: setattr(hh, "step_toward", True)) if step else None
        if walk or free_wrist:
            goal = self.walk_home_goal() if walk else None
            if goal is not None and not self.human.natural.stance_ok(goal):
                return False

            def prepare(hh):
                hh.step_toward = bool(step)
                if goal is not None:
                    hh.stance_goal = goal.copy()
                if free_wrist:
                    free_wrist_commands(hh)

        return self.human.preview_reach(skill_phases.to_point(point, holder(item)), prepare=prepare)

    def put_down(self, destination, walk=False, force=None):
        """Stage the held item on the explicitly chosen, currently free support (``walk``: put_down_offer's).
        ``force`` (the H+R hold ladder's retry rung only): offer flags to apply, e.g. free_wrist and walk_home."""
        if getattr(getattr(self, "engine", None), "canape_cfg", None) is not None:
            from cooke.tasks.canape.skills import held_put_down

            return held_put_down(self, destination)
        recovery = getattr(self.human, "skill_recovery", None)
        if (
            recovery is not None
            and recovery.moving_blocker in self.human.attached
            and destination == self.scene.board
            and not self.human.failed
        ):
            return None
        previous = self.current
        if (
            previous
            and previous["task"] in ("PutDownHeld", "ParkObject")
            and previous["info"].get("on") == destination
            and not self.human.failed
        ):
            return None
        offered = self.put_down_offer(walk=True) if walk else self.put_down_offer()
        offer = next((p for p in (offered or {}).get("destinations", []) if p["on"] == destination), None)
        if offer is None:
            return "selected temporary destination is unavailable; keep holding and choose a current destination"
        offer = dict(offer, item=offered["item"], **(force or {}))
        from cooke.human.bowl_skill_motion import bowl_pick, bowl_place

        h, scene, previous = self.human, self.scene, self.current
        item, support = offer["item"], offer["on"]
        previous_info = previous.get("recipe_info", previous["info"])
        info = dict(
            item=item,
            on=support,
            placement_xy=offer["xy"],
            recovery=True,
            all_bystanders=skill_geometry.all_bystanders(scene, item),
            interrupted_task=previous_info.get("interrupted_task", previous["task"]),
            interrupted_execution_id=previous_info.get("interrupted_execution_id", previous.get("execution_id")),
            interrupted_executor=previous_info.get(
                "interrupted_executor", previous.get("executor", "dedicated_recipe_skill")
            ),
        )
        avoided = self.blocked_parking_spots()
        if avoided:
            info["blocked_parking_spots"] = avoided
        bottle_home = self.parking_bottle_home(item)
        if bottle_home is not None:
            info["bottle_home_xy"] = bottle_home.tolist()
        surface = getattr(getattr(self, "engine", None), "work_surface", None)
        table = bool(surface and support == surface["name"])
        task = "ParkObject" if table else "PutDownHeld"
        if getattr(h, "board_spot", False):
            info["board_spot_xy"] = [float(v) for v in offer["xy"]]

        def drop():
            return np.r_[offer["xy"], self.parking_height(support) + ON_BREAD_DROP]

        def settled(h):
            self.engine.observe()
            return self.engine.task_evaluation(task, info).satisfied is True

        def place():
            kind = scene.items[item]["kind"]
            if kind == "bread":
                phases = sandwich_skills._lay_slice(scene, item, lambda: offer["xy"], lambda: self.parking_height(support))
            elif kind in ("sauce", "whole"):

                def supported_drop():
                    return np.r_[offer["xy"], self.parking_height(support) + scene.centre(item)[2] - scene.box(item)[0][2]]

                phases = bowl_place(scene, item, supported_drop, support_z=lambda: self.parking_height(support))
            else:
                phases = bowl_place(scene, item, drop)
            return phases + [
                dict(kind="hold", name="settle temporary placement", activity="wait", until=settled, timeout=3.0),
            ]

        def retake():
            return bowl_pick(scene, h, item, {}) + place()

        phases = place() if table else sandwich_skills.recover_phases(scene, h, task, info, place(), retake, place)
        if self.pnp_replay is not None:
            from cooke.human.gr1_inside_grasp.live_skill import sync_human_after_motion

            replay = self.pnp_replay
            replay.restore()
            h.block("temporary placement selected", self.execution_time)
            sync_human_after_motion(h, state="blocked_holding", reason="temporary placement selected")
            h.natural.pending = None
            side = h.attached[item][0]
            h.natural.adopt_grasp(side, item)
            h.wrist_rotation[side] = h.frame.rotation(h._hand_pose(side)[1])
            h._disable_contacts(side, item)
            if replay.contact_policy is not None:
                replay.contact_policy.refresh()
                replay.contact_policy.release_item(replay.actor_id, item)
            self.pnp_replay = None
            self._pnp_done, self._pnp_error = False, None
            self.pnp_support_relative = None
            h.grab_points.clear()
            h.group.clear()
        h.sync_pose()
        h.reset_motion_constraints()
        h.step_toward, h.precise_motion = bool(offer.get("stance_step")), True
        if offer.get("free_wrist"):
            free_wrist_commands(h)
        if offer.get("walk_home"):
            h.stance_goal = self.walk_home_goal()
        self.results.append(
            dict(
                task=previous["task"],
                ok=False,
                status="interrupted",
                task_satisfied=False,
                result="Temporary placement selected; remaining work will be replanned from the new scene",
                execution_id=previous.get("execution_id"),
                attempt_id=previous.get("attempt_id"),
                item=previous_info.get("item"),
                t_start=previous["t_start"],
                t_end=float(self.data.time),
                replacement_task=task,
                replacement_destination=support,
            )
        )
        h.queue, h.frames, h.events = phases, [], []
        h.failed = h.blocked_reason = h.recovery_error = h.skill_recovery = None
        h.release_checks.clear()
        h.tries, h.state, h.next_ask = 0, "idle", self.execution_time
        h._execution_paused = False
        h.allowed = {item}
        self.current = dict(
            task=task,
            info=info,
            t_start=float(self.data.time),
            execution_id=uuid.uuid4().hex,
            attempt_id=uuid.uuid4().hex,
            track=dict(max_tilt_deg=0.0),
        )
        info.update(execution_id=self.current["execution_id"], attempt_id=self.current["attempt_id"])
        return None

    def release_held(self, reason):
        """The H+R hold ladder's last step (evaluation/own_stall.HoldLadder; seen in Sandwich runs with Argon and
        Opus): open the hand where it is, with no reach to plan, and let the held item drop on what is below. The
        failed job is closed as interrupted, the release runs as PutDownHeld (``forced_release``) and the empty hand
        then withdraws as after any placement. The model person's H+R only; None or why it cannot release now."""
        h = self.human
        if not h.attached:
            return "the hands are empty"
        if self.pnp_replay is not None:
            return "an original pick-and-place replay owns the hand"
        items = sorted(h.attached)
        previous = self.current
        side = h.attached[items[0]][0]

        def let_go(item):
            def step(hh):
                hh.release_checks.pop(item, None)
                return skill_phases.grip(lambda _hh: hh.attached[item][0] if item in hh.attached else side, 1.0)(hh)

            return step

        def detach_rest(hh):
            for item in list(hh.attached):
                held_side = hh.attached[item][0]
                hh._detach(item)
                if hh.body.held.get(held_side) == item:
                    hh.body.held[held_side] = None
                hh._enable_contacts(held_side, item)

        def replan(hh):
            if self.current is not None and self.current.get("info") is info:
                info["superseded"] = "hold ended: the hand opened where it was (own stall); replan from the new scene"

        phases = [
            dict(kind="steps", name="let go where the hand is", steps=[let_go(i) for i in items]),
            dict(kind="call", name="nothing left in the hand", fn=detach_rest),
            dict(kind="hold", name="let it settle", activity="wait", until=lambda hh: False, timeout=1.0),
            dict(kind="call", name="replan from the new scene", fn=replan),
        ]
        h.sync_pose()
        h.reset_motion_constraints()
        free_wrist_commands(h)
        if previous is not None:
            previous_info = previous.get("recipe_info", previous["info"])
            self.results.append(
                dict(task=previous["task"], ok=False, status="interrupted", task_satisfied=False,
                     result="Hold ended: the hand opened where it was (own stall); remaining work is replanned",
                     execution_id=previous.get("execution_id"), attempt_id=previous.get("attempt_id"),
                     item=previous_info.get("item"), t_start=previous["t_start"], t_end=float(self.data.time),
                     replacement_task="PutDownHeld", forced_release=True)  # fmt: skip
            )
        for item in items:
            h.release_checks.pop(item, None)
        h.queue, h.frames, h.events = phases, [], []
        h.failed = h.blocked_reason = h.recovery_error = h.skill_recovery = None
        h.release_checks.clear()
        h.tries, h.state, h.next_ask = 0, "idle", self.execution_time
        h._execution_paused = False
        h.allowed = set(items)
        info = dict(item=items[0], items=items, on=self.scene.board,
                    placement_xy=[float(v) for v in self.scene.centre(items[0])[:2]], recovery=True,
                    forced_release=True, reason=str(reason),
                    interrupted_task=(previous or {}).get("task"),
                    interrupted_execution_id=(previous or {}).get("execution_id"))  # fmt: skip
        self.current = dict(task="PutDownHeld", info=info, t_start=float(self.data.time),
                            execution_id=uuid.uuid4().hex, attempt_id=uuid.uuid4().hex,
                            track=dict(max_tilt_deg=0.0))  # fmt: skip
        info.update(execution_id=self.current["execution_id"], attempt_id=self.current["attempt_id"])
        return None

    def available(self) -> dict[str, str]:
        """task -> '' (can start now) or why not, from a dry plan on the current scene."""
        out = {}
        self.available_details = {}
        for task in self.tasks:
            saved = (dict(self.human.grab_points), dict(self.human.group))
            slot_present = hasattr(self.scene, "last_slot_xy")
            last_slot = getattr(self.scene, "last_slot_xy", None)
            try:
                phases, info = self.adapter.plan(task, self.scene, self.human)
                self.available_details[task] = self.adapter.details(self.scene, info, task, phases)
                out[task] = ""
            except SkillError as exc:
                out[task] = str(exc)
            finally:
                self.human.grab_points, self.human.group = saved
                if slot_present:
                    self.scene.last_slot_xy = last_slot
                else:
                    self.scene.__dict__.pop("last_slot_xy", None)
        return out

    def _start_original_recipe(self, task, info):
        """Use original PnP for recipe transfers; recipe check remains independent."""
        from scipy.spatial.transform import Rotation
        from cooke.human.gr1_pick_place.geometry import (
            collect_objects,
            _stack_height,
            spread_footprint_centres,
        )
        from cooke.kitchen.kitchen_scene import load_config

        info = dict(info, execution_id=info.get("execution_id") or uuid.uuid4().hex, attempt_id=uuid.uuid4().hex)
        if info.get("defer_destination"):
            info["placing"] = True
        item = info["item"]
        kind = task.partition("_")[0]
        objects = collect_objects(self.model, self.data, load_config("sandwich"))
        obj = objects[item]
        rotation = np.eye(3)
        if kind == "ToastBread":
            slot = info["slot"]
            axis = np.r_[slot["axis"], 0.0]
            axis /= np.linalg.norm(axis)
            normal = np.array([-axis[1], axis[0], 0.0])
            source_rotation = self.data.xmat[self.scene.body(item)].reshape(3, 3)
            choices = [np.column_stack([sign * axis, [0.0, 0.0, 1.0], -sign * normal]) for sign in (1.0, -1.0)]
            rotation = min(choices, key=lambda R: Rotation.from_matrix(R @ source_rotation.T).magnitude())
            xy = np.asarray(slot["centre"][:2])
            floor = float(slot.get("floor", self.scene.top(self.scene.toaster) - 0.10))
        else:
            on = info.get("on", self.scene.board)
            xy = self.scene.centre(on)[:2]
            if self.scene.items.get(on, {}).get("kind") == "bread":
                floor = stack_top(self.scene, on)
                if kind == "PlaceFilling":
                    ingredient = task.partition("_")[2]
                    count = int(self.scene.engine.profile.get("fillings", {}).get(ingredient, 1))
                    if count > 1:
                        bread_lo, bread_hi = self.scene.box(on)
                        slots = spread_footprint_centres(
                            bread_lo[:2], bread_hi[:2], obj.local_bounds[0, :2], obj.local_bounds[1, :2], count
                        )
                        placed = [n for n in skill_geometry.stack(self.scene, on) if n in self.scene.of(ingredient)]
                        if len(slots) and len(placed) < len(slots):
                            available = list(range(len(slots)))
                            for n in placed:
                                occupied = min(
                                    available, key=lambda i: np.linalg.norm(slots[i] - self.scene.centre(n)[:2])
                                )
                                available.remove(occupied)
                            xy = slots[available[0]]
                            low = xy + obj.local_bounds[0, :2]
                            high = xy + obj.local_bounds[1, :2]
                            floor = self.scene.top(on)
                            for n in skill_geometry.stack(self.scene, on):
                                nlo, nhi = self.scene.box(n)
                                if np.all(high > nlo[:2]) and np.all(low < nhi[:2]):
                                    floor = max(floor, float(nhi[2]))
            else:
                pose = np.r_[xy, self.scene.top(on) + 0.1, 1.0, 0.0, 0.0, 0.0]
                floor = _stack_height(self.model, self.data, obj, pose, [PREFIX + on], check_pose_height=False)
                if floor is None:
                    return f"no physical support for {task} on {on}"
        corners = obj.local_corners @ rotation.T
        xyz = np.r_[xy, floor - corners[:, 2].min() + 0.002]
        quat = np.roll(Rotation.from_matrix(rotation).as_quat(), 1)
        started = float(self.data.time)
        bystanders = skill_geometry.all_bystanders(self.scene, item)
        supports = None
        if kind != "ToastBread":
            supports = [PREFIX + on]
            if self.scene.items.get(on, {}).get("kind") == "bread":
                supports.extend(PREFIX + n for n in skill_geometry.stack(self.scene, on) if n != item)
        goal_pose = np.r_[xyz, quat].tolist()
        placement_search = None
        if (
            False
            and kind == "PlaceFilling"
            and self.scene.items.get(on, {}).get("kind") == "bread"
        ):
            layers = set(skill_geometry.stack(self.scene, on)) | {item}
            profile = self.scene.engine.profile
            filled = all(
                len(layers.intersection(self.scene.of(ingredient))) >= int(count)
                for ingredient, count in profile.get("fillings", {}).items()
            )
            toasted_covers = [
                n
                for n in self.scene.breads(profile["bread"])
                if n not in layers and skill_geometry.in_toaster(self.scene, n, skill_geometry.person_half(self.scene))
            ]
            rack_covers = [n for n in self.scene.breads(profile["bread"]) if n not in layers and skill_geometry.in_rack(self.scene, n)]
            covers = toasted_covers or rack_covers
            if filled and covers:
                import json
                from pathlib import Path
                from cooke.human.gr1_pick_place.rest_pose import (
                    placement_candidates,
                    select_supported_goal,
                )

                cover_name = toasted_covers[0] if toasted_covers else skill_phases.away_from_bottles(self.scene, covers)
                cover = objects[cover_name]
                support_objects = [objects[n.removeprefix(PREFIX)] for n in supports if n != PREFIX + item]
                candidates = placement_candidates(self.model, self.data, obj, objects[on], support_objects)
                cover_pose = np.r_[self.scene.centre(on), 1.0, 0.0, 0.0, 0.0]
                placement_search = select_supported_goal(
                    self.model,
                    self.data,
                    obj,
                    candidates,
                    supports=support_objects,
                    cover=cover,
                    cover_pose=cover_pose,
                    max_move=BYSTANDER_MOVE_M,
                    max_tilt=BYSTANDER_TILT_DEG,
                )
                output = Path(os.environ["COOKE_ORIGINAL_PNP_OUTPUT"])
                output.mkdir(parents=True, exist_ok=True)
                (output / ("placement-" + uuid.uuid4().hex[:12] + ".json")).write_text(
                    json.dumps(
                        dict(
                            task=task,
                            item=item,
                            cover=cover_name,
                            simulation_time=float(self.data.time),
                            **placement_search,
                        ),
                        indent=2,
                    )
                )
                if placement_search["goal_pose"] is None:
                    return "no supported placement preserves the next cover; no motion executed"
                goal_pose = placement_search["goal_pose"]
        from cooke.human.gr1_inside_grasp.live_skill import candidate_outcome

        err = self.start_pick_place(
            item,
            goal_pose,
            scenario=self.engine.script["layout"],
            output_root=os.environ["COOKE_ORIGINAL_PNP_OUTPUT"],
            support_geom=info["slot"].get("support_geom") if kind == "ToastBread" else None,
            support_body=PREFIX + on if kind != "ToastBread" else None,
            support_bodies=supports,
            allow_goal_yaw=kind != "ToastBread" and placement_search is None,
            match_rotation=kind == "ToastBread",
            candidate_check=lambda folder, result, **evidence: candidate_outcome(
                self.engine, task, info, folder, result, **evidence
            ),
        )
        if err:
            return err
        self.current.update(
            task=task,
            recipe_info={**info, "all_bystanders": bystanders},
            execution_id=info["execution_id"],
            attempt_id=info["attempt_id"],
            track={},
            t_start=started,
            executor="canapeteam_original_pnp",
        )
        self.human.phase_name = "original PnP replay"
        return None

    def start(self, task: str, arg: str | None = None, *, start_check=None) -> str | None:
        """Start ``task``; returns None, or why it cannot start (nothing moves then)."""
        if self.current is not None:
            return f"{self.current['task']} is still running"
        if task not in self.tasks:
            return f"unknown task {task}"
        profile_name = os.environ.get("CANAPE_REACHING", "legacy")
        self.human.reach_profile = None
        if profile_name != "legacy" and canape_scene(getattr(self, "scene", None)):
            if profile_name != "canape":
                return f"unknown canape reaching profile: {profile_name}"
            from cooke.tasks.canape.reaching import ReachProfile

            self.human.reach_profile = ReachProfile(
                garnish_clearance_m=float(os.environ.get("CANAPE_GARNISH_TARGET_GAP_M", ".003")),
                garnish_max_gap_m=float(os.environ.get("CANAPE_GARNISH_MAX_GAP_M", ".005")),
            )
        h = self.human
        if getattr(h, "body", None) is not None:
            h.sync_pose()
        if start_check is not None:
            saved = dict(self.human.grab_points), dict(self.human.group)
            slot_present = hasattr(self.scene, "last_slot_xy")
            last_slot = getattr(self.scene, "last_slot_xy", None)
        try:
            phases, info = self.adapter.plan(task, self.scene, self.human, arg)
        except SkillError as exc:
            if start_check is not None:
                self.human.grab_points, self.human.group = saved
                if slot_present:
                    self.scene.last_slot_xy = last_slot
                else:
                    self.scene.__dict__.pop("last_slot_xy", None)
            return str(exc)
        if start_check is not None:
            reason = start_check(task, info)
            if reason:
                self.human.grab_points, self.human.group = saved
                if slot_present:
                    self.scene.last_slot_xy = last_slot
                else:
                    self.scene.__dict__.pop("last_slot_xy", None)
                return reason
        if (
            os.environ.get("COOKE_ORIGINAL_PNP_OUTPUT")
            and os.environ.get("COOKE_PNP_ROUTE", "direct") != "fallback"
            and "pnp" in skill_contract(task).backends
        ):
            try:
                return self._start_original_recipe(task, info)
            except (ValueError, RuntimeError, KeyError) as exc:
                return f"original PnP rejected {task}: {exc}"
        options = skill_contract(task).motion_options
        now = float(self.data.time)
        if options.get("track_bottles"):
            info.setdefault("bystanders", bottle_bystanders(self.scene))
        if options.get("track_bystanders") or sandwich_skills.supports_recovery(task):
            from cooke.tasks.state_rules import manipulated_items

            info["all_bystanders"] = skill_geometry.all_bystanders(self.scene, info.get("item"))
            controlled = manipulated_items(info)
            for item in tuple(controlled):
                controlled.update(h.group.get(item, ()))
            for item in controlled:
                info["all_bystanders"].pop(item, None)
        self.human.precise_motion = False
        self.human.step_toward = options.get("step_toward", False)
        toaster_task = options.get("toaster_access", False)
        self.last_task = task
        from cooke.tasks.canape.gravity_ff import task_enabled

        self.human.gravity_feedforward_active = task_enabled(
            task, getattr(self.human.reach_profile, "name", None),
            os.environ.get("CANAPE_HUMAN_GRAVITY_FF") == "1")
        if self.human.reach_profile:
            self.human.precise_motion |= (
                task.partition("_")[0] == "PipeCheese"
                and self.human.reach_profile.precise_piping
            )
        self.human.set_keep_out([] if toaster_task or self.scene.toaster is None else [self.scene.toaster])
        grasp = info.get("grasp") or info.get("knife") or info.get("item")
        self.human.allowed = {grasp} if grasp else set()
        self.human.begin(phases, self.execution_time)
        self.shared_contact_policy.refresh()
        self.current = dict(task=task, info=info, t_start=now, track=dict(max_tilt_deg=0.0, nozzle_over_bread_s=0.0,
                            blade_contact_s=0.0, lever_mm=0.0, toasting=False, robot_touched=False, cut=False))  # fmt: skip
        self.current.update(execution_id=uuid.uuid4().hex, attempt_id=uuid.uuid4().hex)
        info.update(execution_id=self.current["execution_id"], attempt_id=self.current["attempt_id"])
        if task == "PressToasterLever":
            j = info["joint"]
            self.current["lever0"] = float(self.data.qpos[self.model.jnt_qposadr[j]])
        return None

    def update(self, hold_joint_targets: dict, dt: float, *, execution_time=None, paused=False) -> dict | None:
        """Advance one control tick and publish its contact intent before physics."""
        try:
            return self._update(hold_joint_targets, dt, execution_time=execution_time, paused=paused)
        finally:
            self.shared_contact_policy.refresh()

    def _update(self, hold_joint_targets, dt, *, execution_time=None, paused=False):
        """One control tick: the body writes its joint targets; returns the result row when a skill just ended."""
        self.execution_time = float(self.data.time if execution_time is None else execution_time)
        spread = getattr(getattr(getattr(self, "scene", None), "fixtures", None), "spread", None)
        cream = getattr(spread, "cream", None)
        if cream is not None and cream.model is not self.model:
            ids = [g for b in cream.targets for g in b["geoms"]]
            for field in ("geom_size", "geom_pos", "geom_contype", "geom_conaffinity"):
                getattr(self.model, field)[ids] = getattr(cream.model, field)[ids]
        if cream is not None and self.current is not None:
            item = self.current["info"].get("item", "")
            if any(t["name"] == PREFIX + item for t in cream.tools):
                active = (self.current["task"].startswith("PipeCheese_")
                          and self.human.phase_name == "pipe cream cheese"
                          and not paused and not self.human.blocked_reason
                          and not self.human.failed and self.human.busy())
                if getattr(self.human.reach_profile, "name", "") == "canape":
                    phase = self.human.queue[0] if self.human.queue else {}
                    gate = phase.get("squeeze_gate")
                    active = bool(gate(self.human, active and phase.get("name") == "pipe cream cheese")) if gate else False
                    force = float(phase.get('squeeze_force_n', 30.0))
                    cream.set_squeeze_force(PREFIX + item, force if active else 0.0)
                else:
                    cream.set_squeeze(PREFIX + item, 1.0 if active else 0.0)
        if self.human.blocked_reason:
            if self.pnp_replay is not None and not getattr(self.pnp_replay, "external_physics", False):
                self.pnp_replay.hold(hold_joint_targets)
            else:
                self.human.update(hold_joint_targets, execution_time=self.execution_time, paused=True)
            return self._blocked_result()
        if self.pnp_replay is not None:
            replay, cur = self.pnp_replay, self.current
            error = None
            try:
                done = (
                    replay.update(hold_joint_targets, dt)
                    if getattr(replay, "external_physics", False)
                    else self._pnp_done
                    or replay.update(hold_joint_targets, execution_time=self.execution_time, paused=paused)
                )
                if "recipe_info" in cur:
                    track_bystanders(self.scene, cur["recipe_info"]["all_bystanders"], cur["track"])
                if not done:
                    return None
                if getattr(replay, "external_physics", False) and not replay.final["success"]:
                    error = "original execution failed: " + str(replay.result.get("reason"))
            except RuntimeError as exc:
                error = str(exc)
                if not getattr(replay, "external_physics", False):
                    self._pnp_error = error
                    replay.abort(error)
                    return self._blocked_result()
                replay.restore()
            item = cur["info"]["item"]
            body = self.model.body(PREFIX + item).id
            goal = np.asarray(cur["info"]["goal_pose"], float)
            if getattr(self, "pnp_support_relative", None) is not None:
                goal = self.pnp_support_relative.pose(self.data)
            distance = float(np.linalg.norm(self.data.xpos[body] - goal[:3]))
            dot = float(np.clip(abs(np.dot(self.data.xquat[body], goal[3:])), 0, 1))
            angle = float(np.degrees(2 * np.arccos(dot)))
            ok = error is None and distance <= 0.025 and (not cur["info"].get("match_rotation", True) or angle <= 15)
            row = dict(
                task=cur["task"],
                ok=ok,
                result=error or "live goal pose checked",
                item=item,
                t_start=cur["t_start"],
                t_end=float(self.data.time),
                execution_id=cur.get("execution_id"),
                attempt_id=cur.get("attempt_id"),
                position_error_m=distance,
                rotation_error_deg=angle,
                source_result=cur["info"]["result_dir"],
                recipe_success_claimed=False,
                task_satisfied=None,
                raw_tracking=dict(getattr(replay, "raw_tracking", {})),
            )
            if "recipe_info" in cur:
                evaluation = check(cur["task"], self.scene, cur["recipe_info"], self.human, cur["track"])
                row.update(
                    ok=evaluation.satisfied is True,
                    result=evaluation.reason,
                    task_evaluation=asdict(evaluation),
                    task_satisfied=evaluation.satisfied,
                    motion_ok=bool(ok),
                    motion_error=error,
                    outcome_source="state_engine",
                    executor="canapeteam_original_pnp",
                    track=cur["track"],
                )
            self.human.grab_points.clear()
            self.human.group.clear()
            self.human.release_checks.pop(item, None)
            self.results.append(row)
            self.pnp_replay = self.current = None
            return row
        recovery = getattr(self.human, "skill_recovery", None)
        if self.current and recovery and getattr(recovery, "progress", None):
            h = self.human
            waiting = bool(not h.frames and h.queue and h.queue[0].get("activity") == "wait")
            recovery.progress.advance(dt, paused=paused, waiting=waiting)
            if recovery.progress.status == "exhausted":
                h.block(recovery.progress.reason, self.execution_time)
                return self._blocked_result()
        skill_geometry.update_offers(self.scene)
        self.human.update(hold_joint_targets, execution_time=self.execution_time, paused=paused)
        cur = self.current
        if cur is None:
            return None
        if self.human.blocked_reason:
            return self._blocked_result()
        self._track(cur, dt)
        if self.human.busy():
            cur.pop("settle_started", None)
            return None
        evaluation = check(cur["task"], self.scene, cur["info"], self.human, cur["track"])
        motion_error = self.human.failed or self.human.recovery_error
        if "settle_started" in cur:
            cur["track"]["settle_wait_s"] = float(self.data.time) - cur["settle_started"]
        contract = skill_contract(cur["task"])
        if (
            not cur["info"].get("superseded")
            and not motion_error
            and not self.human.attached
            and contract.settling_applies(evaluation)
        ):
            started = cur.setdefault("settle_started", float(self.data.time))
            cur["track"]["settle_wait_s"] = float(self.data.time) - started
            if cur["track"]["settle_wait_s"] < contract.settle_s - 1e-9:
                return None
        recovery = getattr(self.human, "skill_recovery", None)
        if (
            recovery is not None
            and not cur["info"].get("superseded")
            and evaluation.satisfied is False
            and not self.human.failed
            and recovery.can_retry_effect(evaluation)
        ):
            self.human.block("execution did not reach the task goal: " + evaluation.reason, self.execution_time)
            if not self.human.blocked_reason:
                return None
            return self._blocked_result()
        row = dict(task=cur["task"], ok=evaluation.satisfied is True, result=evaluation.reason,
                   task_evaluation=asdict(evaluation), task_satisfied=evaluation.satisfied, outcome_source="state_engine",
                   execution_id=cur.get("execution_id"), attempt_id=cur.get("attempt_id"),
                   motion_ok=not bool(motion_error), motion_error=motion_error, t_start=round(cur["t_start"], 2),
                   t_end=round(float(self.data.time), 2), item=cur["info"].get("item"),
                   track={k: (round(v, 3) if isinstance(v, float) else v) for k, v in cur["track"].items()})  # fmt: skip
        if cur["info"].get("superseded"):
            row.update(status="superseded", result=cur["info"]["superseded"], replan_required=True)
        self._reach_assistance(cur, row)
        self.results.append(row)
        self.human.motion_contacts = None
        self.human.allowed = None
        self.current = None
        self.human.grab_points.clear()
        self.human.group.clear()
        row["executor"] = "dedicated_recipe_skill"
        if cur["info"].get("interrupted_execution_id"):
            row["interrupted_execution_id"] = cur["info"]["interrupted_execution_id"]
            row["interrupted_task"] = cur["info"]["interrupted_task"]
            row["interrupted_executor"] = cur["info"].get("interrupted_executor")
        if recovery and getattr(recovery, "progress", None) and recovery.progress.action is not None:
            superseded = cur["info"].get("superseded")
            recovery.progress.finish(
                "resolved" if evaluation.satisfied is True or superseded else "failed", superseded or evaluation.reason
            )
        row["recovery_status"] = self.recovery_status()
        row["contract_version"] = contract.version
        row["recovery_events"] = list(cur["info"].get("recovery_events", []))
        self._fallback(cur, row)
        return row

    def _track(self, cur: dict, dt: float) -> None:
        task, info, tr, scene = cur["task"], cur["info"], cur["track"], self.scene
        kind = task.partition("_")[0]
        item = info.get("item")
        if kind == "PipeCheese":
            st = (getattr(self.engine, "state", None) or {}).get("canape") or {}
            tr["cream_volume_ml"] = float(st.get("cream_volume_ml", {}).get(info.get("target"), 0.0))
            cream = getattr(getattr(getattr(scene, "fixtures", None), "spread", None), "cream", None)
            if cream is not None:
                tool = next((t for t in cream.tools if t["name"] == PREFIX + str(item)), None)
                if tool is not None:
                    tr["squeeze_pressure_peak_pa"] = max(tr.get("squeeze_pressure_peak_pa", 0.0),
                                                        tool["pressure"] * 60000)
                    tr["bag_remaining_ml"] = tool["remaining"]
        if "all_bystanders" in info:
            previous_hits = set(tr.get("knocked", []))
            track_bystanders(scene, info["all_bystanders"], tr)
            for name in set(tr.get("knocked", [])) - previous_hits:
                tr.setdefault("knocked_at", {})[name] = dict(
                    t=round(float(self.data.time) - cur["t_start"], 3),
                    phase=f"{self.human.state}: {self.human.phase_name}",
                )
        if "grasp_selection_s" in info:
            tr["grasp_selection_s"] = info["grasp_selection_s"]
            tr["grasp_total_s"] = info["grasp_total_s"]
            tr["grasp_clearance_m"] = info["grasp_clearance_m"]
            tr["hand"] = info["hand"]
            side = info["hand"]
            hand_body = self.human.hand_body[side]
            point = self.data.xpos[hand_body] + self.data.xmat[hand_body].reshape(
                3, 3
            ) @ self.human.natural.grasp_offset(side)
            phase = self.human.phase_name
            if phase.startswith("straight"):
                key = (phase, id(self.human.queue[0]) if self.human.queue else 0)
                if cur.get("vertical_key") != key:
                    cur["vertical_key"], cur["vertical_origin"] = key, point.copy()
                drift = float(np.linalg.norm(point[:2] - cur["vertical_origin"][:2]))
                tr["vertical_xy_drift_m"] = max(tr.get("vertical_xy_drift_m", 0.0), drift)
            if phase == "thumb and index pinch" and item in self.human.grab_points:
                tr["pinch_target_error_m"] = float(np.linalg.norm(point - self.human.grab_points[item]()))
                grasp = self.human.natural.bowl_grasps.get(side)
                if grasp is not None:
                    desired = self.human.frame.world_rotation(grasp[0])
                    actual = self.data.xmat[hand_body].reshape(3, 3)
                    tr["pinch_orientation_error_deg"] = float(
                        np.degrees(Rotation.from_matrix(desired.T @ actual).magnitude())
                    )
        if kind == "SqueezeSauce":
            beads = ((getattr(self.engine, "state", None) or {}).get("sauce_beads") or {}).get(info["on"]) or {}
            tr["beads"] = int(beads.get(task.partition("_")[2], 0))
        if kind == "SqueezeSauce" and item in self.human.attached:
            tilt = tilt_deg(scene, item)
            tr["max_tilt_deg"] = max(tr["max_tilt_deg"], tilt)
            if tilt > 100.0:
                nozzle = sauce_spout(scene, item)
                blo, bhi = scene.box(info["on"])
                if blo[0] - 0.01 < nozzle[0] < bhi[0] + 0.01 and blo[1] - 0.01 < nozzle[1] < bhi[1] + 0.01:
                    tr["nozzle_over_bread_s"] += dt
        if kind == "PressToasterLever":
            j = info["joint"]
            q = float(self.data.qpos[self.model.jnt_qposadr[j]])
            tr["lever_mm"] = max(tr["lever_mm"], abs(q - cur["lever0"]) * 1000)
            tr["toasting"] = tr["toasting"] or skill_geometry.toasting(scene, info.get("half"))
        if kind == "CutTomato":
            ff = scene.fixtures
            cut = getattr(ff, "cut", None) if ff is not None else None
            if cut is not None:
                st = cut.state().get(PREFIX + item) or {}
                tr["cut"] = bool(st.get("cut"))
                tr["blade_contact_s"] = float(st.get("contact_s") or 0.0)

    def phase(self) -> str:
        h = self.human
        if self.current is None:
            return "IDLE"
        if self.pnp_replay is not None:
            if h.blocked_reason:
                return f"BLOCKED: {h.blocked_reason}"
            activity = self.activity()
            status = "WAITING" if activity["category"] == "wait" else "MOVING"
            if self._pnp_done:
                status = "FINISHING"
            return f"{status}: {activity['phase']}"
        waiting = self.dependency_wait()
        if waiting is not None:
            return f"WAITING: {waiting['reason'] or 'placement prerequisites'}"
        return f"{h.state.upper()}: {h.phase_name}"
