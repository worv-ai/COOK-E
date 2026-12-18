"""Free scripted feasibility probe: can the kitchen's dual arm (I2RT YAM / ARX X5) pick and place each prop of a scene?

Run this before paying for a model run (``--robot-control model --robot-model astra``): every motion goes through the
same path a model's ``move_eef`` calls take (model_robot_exec.EefExecutor: straight Cartesian plan, refused when
unreachable or colliding, played with the penetration guard, settled, then the jaw; RoboProbe's 10 s cap), with the
targets written as the model writes them (model_robot_eef task-frame values, top-down reference). The phases are the
scripted stand-in's (model_robot_eef.StandIn): open above the item, down, close, lift, carry, lower, release, retreat;
a refused call is sent again 2 cm higher, at most three times. Each task starts from the scene's ``home`` keyframe; the
GR1 holds its home pose; the fixture engine (toasters, the spread effect) steps every tick.

Grasp: the jaw closes across the item's thinnest horizontal side (yaw chosen from the item's collision points); the
grasp height is taken from the item's top (collision box), not its centre of mass: a flat item 1/2 of its height down,
a tall one 2 cm below its top. The nearer arm goes first; if it cannot get above the item, the other arm tries.

Per task: the refused calls and why, grasped (a finger touches the item and it rose >= 3 cm with the hand), placed
(it ended at the destination), sim and wall time, MuJoCo warnings; a video (the rig's ``cam_head`` beside a fixed
overview) per task, ``summary.json`` and ``summary.md`` in ``--out`` (default ``logs/<scenario file stem>/
yam_pick_probe/<time>/``).

    PYTHONPATH=. MUJOCO_GL=egl python scripts/run/yam_pick_probe.py \
        --scenario configs/tasks/sandwich/scene.yaml [--tasks bread_2 pickle] [--workers 4]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from cooke.runtime.physics_guard import PhysicsGuard  # noqa: E402

PREFIX = "prop_"
FPS = 12.0
W, H = 640, 480
GRASPED_RISE = 0.03
HOVER, LIFT, CARRY_CLEAR = 0.10, 0.12, 0.10
RETRIES = 3
PITCHES = (0.0, 30.0, -30.0, 45.0, -45.0, 60.0, -60.0)


@dataclass
class Task:
    name: str
    item: str
    kind: str
    to: str | None = None


def tasks_for(model) -> list[Task]:
    """Every pickable prop of the v2 sandwich scene that exists in ``model``."""
    have = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, PREFIX + n) >= 0  # noqa: E731
    out = [Task(f"{b}_to_plate", b, "place", "plate") for b in ("bread_2", "bread_3", "bread_4", "bread_5")]
    out.append(Task("bread_2_to_toaster", "bread_2", "place", "toaster_4"))
    out.append(Task("bread_5_to_toaster", "bread_5", "place", "toaster_4"))
    out.append(Task("toaster_4_press_lever", "toaster_4", "press"))
    for item in ("pickle_5", "cheese_bowl2_6", "lettuce_bowl3_8", "jalapeno_bowl4_7", "turkey_bowl5_4"):
        out.append(Task(f"{item}_to_plate", item, "place", "plate"))
    out += [Task("teaspoon_dip_peanut_butter", "teaspoon", "dip", "sauce_bowl_7")]
    out += [Task("butter_knife_dip_peanut_butter", "butter_knife", "dip", "sauce_bowl_7")]
    for item in ("strawberry_jam_jar", "blueberry_jam_jar", "peanut_butter_jar", "strawberry_jam_lid", "blueberry_jam_lid",
                 "peanut_butter_lid", "ketchup_3", "mustard_2", "mayonnaise_2", "tomato_4", "knife", "sauce_bowl_3"):  # fmt: skip
        out.append(Task(f"{item}_lift", item, "lift"))
    for item in ("fork", "spoon", "spreader"):
        out.append(Task(f"{item}_lift_by_handle", item, "handle"))
    return [t for t in out if have(t.item) and (t.to is None or have(t.to))]


def subtree(model, root: int) -> list[int]:
    out = [root]
    for b in range(root + 1, model.nbody):
        if int(model.body_parentid[b]) in out:
            out.append(b)
    return out


def collision_points(model, data, body: int) -> np.ndarray:
    from cooke.kitchen.props import geom_points as _geom_points

    bodies = subtree(model, body)
    geoms = [
        g
        for g in range(model.ngeom)
        if model.geom_bodyid[g] in bodies and (model.geom_contype[g] or model.geom_conaffinity[g])
    ]
    return _geom_points(model, data, geoms)


def thin_axis(points: np.ndarray) -> tuple[np.ndarray, float, float]:
    """(unit horizontal direction of the item's thinnest side, its width, the width across)."""
    xy = points[:, :2] - points[:, :2].mean(axis=0)
    best = None
    for a in np.radians(np.arange(0, 180, 5)):
        d = np.array([math.cos(a), math.sin(a)])
        width = float(np.ptp(xy @ d))
        if best is None or width < best[1]:
            best = (d, width)
    d, width = best
    across = float(np.ptp(xy @ np.array([-d[1], d[0]])))
    return np.r_[d, 0.0], width, across


def toaster_slots(model, data, body: int) -> list[np.ndarray]:
    """World centres (at the top) of a toaster's slots from its VISUAL shape (ray map; slots deeper than 6 cm)."""
    from scipy import ndimage as ndi

    bodies = subtree(model, body)
    vis = [g for g in range(model.ngeom) if model.geom_bodyid[g] in bodies and model.geom_group[g] == 1]
    from cooke.kitchen.props import geom_points as _geom_points

    pts = _geom_points(model, data, vis)
    lo, hi = pts.min(0), pts.max(0)
    groups = np.zeros(6, np.uint8)
    groups[1] = 1
    xs, ys = np.arange(lo[0], hi[0], 0.004), np.arange(lo[1], hi[1], 0.004)
    depth = np.zeros((len(ys), len(xs)))
    gid = np.zeros(1, np.int32)
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            dist = mujoco.mj_ray(
                model, data, np.array([x, y, hi[2] + 0.05]), np.array([0, 0, -1.0]), groups, 1, -1, gid
            )
            depth[i, j] = (dist - 0.05) if dist >= 0 and gid[0] in vis else 0.0
    labels, n = ndi.label(depth > 0.06)
    out = []
    for s in range(1, n + 1):
        iy, ix = np.nonzero(labels == s)
        if len(iy) > 10:
            cells = np.c_[xs[ix], ys[iy]]
            centre = cells.mean(axis=0)
            _, _, vt = np.linalg.svd(cells - centre, full_matrices=False)
            long = vt[0]
            along, across = (cells - centre) @ long, (cells - centre) @ np.array([-long[1], long[0]])
            out.append(dict(centre=np.r_[centre, hi[2]], long=np.r_[long, 0.0], length=float(np.ptp(along)) + 0.004,
                            width=float(np.ptp(across)) + 0.004))  # fmt: skip
    return out


class Probe:
    def __init__(self, scenario: Path, robot: str = "yam", avatar: bool = True):
        """``avatar`` (default on): the videos show the person as the textured human (avatar_video)."""
        from scripts.tools.scene_model import build_scene_model, scene_avatar_view
        from cooke.robot.kitchen_dual_arm import CONTROL_DT
        from cooke.robot.kitchen_robots import arm_drive, finger_drive, robot_spec
        from cooke.kitchen.scene_layout import read_layout, scenario_kitchen_layout
        from cooke.kitchen.scene_layout import LAYOUT_DIR

        self.robot, self.spec = robot, robot_spec(robot)
        self.arm_drive, self.finger_drive = arm_drive(robot, "real"), finger_drive(robot, "real")
        self.model = build_scene_model(scenario, robot=robot, robot_arm=self.arm_drive, robot_finger=self.finger_drive)
        from cooke.runtime import shared_physics

        shared_physics.apply(self.model)
        self.layout = LAYOUT_DIR / scenario_kitchen_layout(read_layout(Path(scenario)))
        self.dt = CONTROL_DT
        self.substeps = max(1, round(CONTROL_DT / self.model.opt.timestep))
        self.data = mujoco.MjData(self.model)
        self.view = (
            scene_avatar_view(scenario, robot=robot, robot_arm=self.arm_drive, robot_finger=self.finger_drive)
            if avatar
            else None
        )
        self.renderer = mujoco.Renderer(self.view.model if self.view else self.model, H, W)
        self.scene_opt = mujoco.MjvOption()
        self.scene_opt.geomgroup[:] = [0, 1, 1, 0, 0, 0]
        self.joint_actuators = {}
        for u in range(self.model.nu):
            if self.model.actuator_trntype[u] == mujoco.mjtTrn.mjTRN_JOINT:
                name = self.model.joint(int(self.model.actuator_trnid[u, 0])).name
                self.joint_actuators.setdefault(name, []).append(u)

    def reset(self):
        from cooke.robot import model_robot_eef as me
        from cooke.kitchen.fixture_functions import FixtureFunctions
        from cooke.robot.model_robot import robodojo_table_z
        from cooke.robot.model_robot_exec import EefExecutor

        m, d = self.model, self.data
        mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
        d.ctrl[:] = m.key("home").ctrl
        mujoco.mj_forward(m, d)
        self._physics_guard = None
        graspable = tuple(
            m.body(b).name
            for b in range(m.nbody)
            if m.body_parentid[b] == 0 and (m.body(b).name or "").startswith(PREFIX) and m.body_jntnum[b] == 1
        )
        self.executor = EefExecutor(
            m, d, self.robot, finger=self.finger_drive, arm=self.arm_drive, graspable_bodies=graspable
        )
        table_z = robodojo_table_z(self.layout, m)
        self.frame = me.TaskFrame.from_data(m, d, table_z=me.TABLE_Z if table_z is None else table_z)
        self.mounts = me.mount_poses(self.frame, m, d, self.robot)
        self.fixtures = FixtureFunctions.from_model(m, d)
        self.frames, self.next_frame, self.warnings0 = [], 0.0, int(d.warning.number.sum())
        self.calls = []
        self.wait(0.5)

    def physics_guard(self) -> PhysicsGuard:
        """The guard every physics step of this world goes through (physics_guard): the first bad-state warning or
        clock rewind restores the last valid state and raises PhysicsFailure (the run's stop infra_error_physics)."""
        guard = self.__dict__.get("_physics_guard")
        if guard is None or guard.data is not self.data or guard.model is not self.model:
            guard = self._physics_guard = PhysicsGuard(self.model, self.data)
        return guard

    def tick(self):
        _m, d = self.model, self.data
        targets = {}
        self.executor.update(targets, float(d.time))
        for joint, q in targets.items():
            for actuator in self.joint_actuators.get(joint, ()):
                d.ctrl[actuator] = q
        self.physics_guard().step(self.substeps)
        if self.fixtures is not None:
            self.fixtures.step(self.dt)
        if d.time >= self.next_frame:
            self.next_frame += 1.0 / FPS
            self.frames.append(self.render())

    def wait(self, seconds: float):
        for _ in range(int(round(seconds / self.dt))):
            self.tick()

    def render(self) -> np.ndarray:
        r, d = self.renderer, self.data
        if self.view is not None:
            d = self.view.sync(d)
        r.update_scene(d, camera=self.model.camera("cam_head").id, scene_option=self.scene_opt)
        head = r.render().copy()
        cam = mujoco.MjvCamera()
        cam.lookat[:] = self.look
        cam.distance, cam.azimuth, cam.elevation = 0.95, 200.0, -35.0
        r.update_scene(d, camera=cam, scene_option=self.scene_opt)
        return np.concatenate([head, r.render()], axis=1)

    def move(self, side: str, xyz=None, yaw=None, gripper=None, note="", pitch=0.0):
        from cooke.robot import eef_interface as ex
        from cooke.robot import model_robot_eef as me

        targets, jaws = {}, {}
        if xyz is not None:
            values = dict(x=xyz[0], y=xyz[1], z=xyz[2], pitch_deg=float(pitch), roll_deg=0.0, yaw_deg=float(yaw or 0.0))
            targets[side] = me.tcp_from_values(self.frame, self.robot, values)
        if gripper is not None:
            jaws[side] = float(gripper)
        motion, refused_side, status = self.executor.plan(targets, jaws)
        if motion is None:
            self.calls.append(dict(note=note, refused=me.refusal_text(refused_side, status)[:200], status=status))
            return False, status
        if motion.steps > int(np.ceil(ex.MAX_DURATION_S * ex.CONTROL_HZ)):
            self.calls.append(dict(note=note, refused="over the 10 s playout cap", status="too_long"))
            return False, "too_long"
        self.executor.start(motion, float(self.data.time))
        outcome = None
        for _ in range(int(20 / self.dt)):
            self.tick()
            if not self.executor.busy:
                outcome = self.executor.last_outcome
                break
        status = (outcome or {}).get(side, ("done", ""))
        self.calls.append(dict(note=note, outcome=list(status) if outcome else "jaw only"))
        return True, status

    def reachable_pose(self, side, xyz, thin=None):
        """(pitch, yaw) of the first tool tilt (PITCHES, the current one first) whose pose the executor's IK reaches,
        the yaw closing the jaw across ``thin`` (world); None when none is (the stand-in's ``reachable`` probe)."""
        from cooke.robot import model_robot_eef as me

        probe = self.executor.probe()
        order = (self.pitch, *[p for p in PITCHES if p != self.pitch])
        for pitch in order:
            yaw = self.best_yaw(side, thin, xyz, pitch) if thin is not None else self.yaw
            values = dict(x=xyz[0], y=xyz[1], z=xyz[2], pitch_deg=pitch, roll_deg=0.0, yaw_deg=yaw)
            if probe(side, *me.tcp_from_values(self.frame, self.robot, values)):
                return pitch, yaw
        return None

    def move_retry(self, side, xyz, yaw=None, gripper=None, note="", thin=None):
        """One call as a model would make it: a tilt the IK reaches (when straight down is not), and a refused call
        sent again 2 cm higher, at most three times (the stand-in's rule)."""
        status = "unreachable at every tilt"
        for k in range(RETRIES + 1):
            point = np.asarray(xyz, float) + [0, 0, 0.02 * k]
            found = self.reachable_pose(side, point, thin)
            if found is None:
                continue
            self.pitch, self.yaw = found
            ok, status = self.move(side, point, self.yaw, gripper, note=f"{note} (try {k + 1}, pitch {self.pitch:g})",
                                   pitch=self.pitch)  # fmt: skip
            if ok:
                return True, status
        if status == "unreachable at every tilt":
            self.calls.append(dict(note=note, refused="no tilt reaches it (IK probe)", status=status))
        return False, status

    def task_point(self, p_world) -> np.ndarray:
        return np.asarray(self.frame.point(p_world), float)

    def tcp_task(self, side):
        pos, _ = self.executor.measured_tcp(side)
        return self.task_point(pos)

    def best_yaw(self, side, thin_world: np.ndarray, at_task: np.ndarray, pitch: float = 0.0) -> float:
        """Task-frame yaw (deg, -90..90) whose jaw closes along ``thin_world``."""
        from cooke.robot import model_robot_eef as me

        arm = self.spec.arms[[a.side for a in self.spec.arms].index(side)]
        site = self.model.site(arm.tcp_site).id
        jaw_world = self.data.xaxis[self.model.joint(arm.finger_joints[0]).id].copy()
        jaw_local = self.data.site_xmat[site].reshape(3, 3).T @ jaw_world
        jaw_local /= max(np.linalg.norm(jaw_local), 1e-9)
        best = (0.0, -1.0)
        for yaw in np.arange(-90, 91, 5):
            values = dict(x=at_task[0], y=at_task[1], z=at_task[2], pitch_deg=pitch, roll_deg=0.0, yaw_deg=float(yaw))
            _, rot = me.tcp_from_values(self.frame, self.robot, values)
            score = abs(float((rot @ jaw_local) @ thin_world)) - 0.001 * abs(yaw)
            if score > best[1]:
                best = (float(yaw), score)
        return best[0]

    def arm_order(self, item_task):
        return sorted(self.mounts, key=lambda s: float(np.linalg.norm(np.asarray(self.mounts[s])[:2] - item_task[:2])))

    def finger_touches(self, side, body) -> bool:
        m, d = self.model, self.data
        arm = self.spec.arms[[a.side for a in self.spec.arms].index(side)]
        fingers = set()
        for j in arm.finger_joints:
            fingers |= set(subtree(m, m.joint(j).bodyid[0]))
        items = set(subtree(m, body))
        for i in range(int(d.ncon)):
            b1, b2 = (int(m.geom_bodyid[int(g)]) for g in d.contact.geom[i])
            if (b1 in fingers and b2 in items) or (b2 in fingers and b1 in items):
                return True
        return False

    def run(self, task: Task) -> dict:
        started = time.time()
        self.look = np.zeros(3)
        self.reset()
        m, d = self.model, self.data
        body = m.body(PREFIX + task.item).id
        pts = collision_points(m, d, body)
        top, bottom = float(pts[:, 2].max()), float(pts[:, 2].min())
        height = top - bottom
        thin, width, across = thin_axis(pts)
        centre = np.r_[(pts[:, :2].max(0) + pts[:, :2].min(0)) / 2, top]
        if task.kind == "press":
            return self.press(task, started)
        if task.kind == "dip":
            tip = d.site_xpos[m.site(f"{PREFIX}{task.item}_spread_tip").id]
            com = d.subtree_com[body]
            handle = com - 0.45 * (tip - com)
            centre = np.r_[handle[:2], top]
        if task.kind == "handle":
            across_dir = thin[:2]
            along = np.array([-across_dir[1], across_dir[0]])
            xy = pts[:, :2] - pts[:, :2].mean(axis=0)
            u, v = xy @ along, xy @ across_dir
            ends = []
            for sign in (1.0, -1.0):
                near = sign * u > sign * (u.max() if sign > 0 else u.min()) - 0.02
                ends.append((float(np.ptp(v[near])), sign))
            sign = min(ends)[1]
            end = u.max() if sign > 0 else u.min()
            at = pts[:, :2].mean(axis=0) + along * (end - sign * 0.035)
            near = np.linalg.norm(pts[:, :2] - at, axis=1) < 0.012
            centre = np.r_[at, float(pts[near, 2].max()) if near.any() else top]
            height = 0.004
        self.look = (centre + [0, 0, -0.02]).copy()
        grasp_world = centre - [0, 0, height / 2 if height < 0.03 else 0.02]
        grasp = self.task_point(grasp_world)
        z0 = float(d.xpos[body][2])
        bases = {a.side: d.xpos[m.body(a.base_body).id].copy() for a in self.spec.arms}
        result = dict(task=task.name, item=task.item, kind=task.kind, to=task.to,
                      base_dist_m={s: round(float(np.linalg.norm(b[:2] - centre[:2])), 3) for s, b in bases.items()},
                      grasp_above_base_m=round(float(grasp_world[2] - min(b[2] for b in bases.values())), 3),
                      width_mm=round(width * 1000, 1),
                      across_mm=round(across * 1000, 1), height_mm=round(height * 1000, 1))  # fmt: skip
        reached = grasped = placed = False
        arm_used, reason = None, ""
        for side in self.arm_order(grasp):
            self.pitch, self.yaw = 0.0, 0.0
            for hover in (HOVER, 0.06, 0.03):
                ok, status = self.move_retry(
                    side, grasp + [0, 0, hover], gripper=1.0, note=f"{side}: open {hover * 100:.0f} cm above", thin=thin
                )
                if ok:
                    break
            if not ok:
                reason = f"{side}: above refused ({status})"
                continue
            arm_used = side
            ok, status = self.move_retry(side, grasp, note="down", thin=thin)
            if not ok:
                reason = f"down refused ({status})"
                break
            reached = True
            self.move(side, gripper=0.0, note="close")
            touching = self.finger_touches(side, body)
            here = self.tcp_task(side)
            for lift in (LIFT, 0.08, 0.05):
                ok, status = self.move_retry(side, here + [0, 0, lift], note=f"lift {lift * 100:.0f} cm")
                if ok:
                    break
            rise = float(d.xpos[body][2]) - z0
            grasped = touching and rise >= GRASPED_RISE and self.finger_touches(side, body)
            result.update(touching_after_close=bool(touching), rise_mm=round(rise * 1000, 1))
            if not ok:
                reason = f"lift refused ({status})"
                break
            if not grasped:
                reason = "not held (no finger contact)" if not touching else f"slipped (rose {rise * 1000:.0f} mm)"
                break
            if task.kind in ("lift", "handle"):
                self.move_retry(side, grasp + [0, 0, 0.01], note="back down")
                self.move(side, gripper=1.0, note="release")
                placed = abs(float(d.xpos[body][2]) - z0) < 0.02
                reason = "lifted and set back" if placed else "lifted; not set back level"
                break
            if task.kind == "dip":
                placed, reason = self.dip(side, body, None, task)
                break
            placed, reason = self.place(side, body, None, task, height)
            break
        result.update(arm=arm_used, reached=reached, grasped=bool(grasped), placed=bool(placed), reason=reason,
                      calls=self.calls, refused=sum(1 for c in self.calls if "refused" in c and "probe" not in c["refused"]),
                      sim_s=round(float(d.time), 1), wall_s=round(time.time() - started, 1),
                      warnings=int(d.warning.number.sum()) - self.warnings0)  # fmt: skip
        return result

    def place(self, side, body, yaw, task, height):
        m, d = self.model, self.data
        if task.to == "plate":
            dest_pts = collision_points(m, d, m.body(PREFIX + "plate").id)
            dest = np.r_[(dest_pts[:, :2].max(0) + dest_pts[:, :2].min(0)) / 2, dest_pts[:, 2].max()]
        else:
            slots = toaster_slots(m, d, m.body(PREFIX + task.to).id)
            if not slots:
                return False, "toaster: no slot found"
            slot = min(slots, key=lambda sl: float(np.linalg.norm(sl["centre"][:2] - d.xpos[body][:2])))
            dest, self.slot = slot["centre"], slot
            thin_now, _, _ = thin_axis(collision_points(m, d, body))
            want = np.array([-slot["long"][1], slot["long"][0]])
            delta = math.degrees(math.atan2(want[1], want[0]) - math.atan2(thin_now[1], thin_now[0]))
            delta = (delta + 90.0) % 180.0 - 90.0
            self.yaw = (self.yaw + delta + 180.0) % 360.0 - 180.0
        self.look = dest.copy()
        hand_to_item = self.task_point(d.xpos[body]) - self.tcp_task(side)
        dest_task = self.task_point(dest)
        for clear in (CARRY_CLEAR, 0.06, 0.03):
            carry = np.r_[
                dest_task[:2] - hand_to_item[:2], max(self.tcp_task(side)[2] - 0.03, dest_task[2] + clear + height)
            ]
            ok, status = self.move_retry(side, carry, note=f"carry ({clear * 100:.0f} cm clear)")
            if ok:
                break
        if not ok:
            here = self.tcp_task(side)
            for u in np.linspace(0.9, 0.1, 9):
                ok, status = self.move_retry(side, here + u * (carry - here), note=f"carry {u:.1f} of the way")
                if ok:
                    break
            if not ok:
                return False, f"carry refused ({status})"
        bottom = float(collision_points(m, d, body)[:, 2].min())
        drop = bottom - (dest[2] + (0.01 if task.to == "plate" else -0.05))
        lower = self.tcp_task(side) - [0, 0, max(drop, 0.0)]
        ok, status = self.move_retry(side, lower, note="lower")
        self.move(side, gripper=1.0, note="release")
        self.move_retry(side, self.tcp_task(side) + [0, 0, HOVER], note="retreat")
        self.wait(0.5)
        p = d.xpos[body]
        if task.to == "plate":
            dest_pts = collision_points(m, d, m.body(PREFIX + "plate").id)
            lo, hi = dest_pts.min(0), dest_pts.max(0)
            inside = bool(lo[0] < p[0] < hi[0] and lo[1] < p[1] < hi[1] and p[2] < hi[2] + 0.06)
            off = float(np.linalg.norm(p[:2] - dest[:2]))
            return inside, (
                f"on the plate, {off * 1000:.0f} mm off centre"
                if inside
                else f"missed the plate by {off * 1000:.0f} mm"
            )
        top = dest[2]
        inside = float(np.linalg.norm(p[:2] - dest[:2])) < 0.03 and p[2] < top - 0.02
        slot = f"slot {self.slot['length'] * 1000:.0f} x {self.slot['width'] * 1000:.0f} mm"
        text = "in the slot" if inside else f"not in the slot ({slot}; centre {1000 * (p[2] - top):+.0f} mm vs the top)"
        return inside, text

    def press(self, task, started) -> dict:
        """Push a RoboDojo toaster's lever down with the closed jaw (the fixture rule latches it past 85 %)."""
        from cooke.kitchen.props import geom_points as _geom_points

        m, d = self.model, self.data
        fixture = self.fixtures.by_name.get(task.item) if self.fixtures is not None else None
        result = dict(task=task.name, item=task.item, kind="press", to=None, width_mm=0.0, across_mm=0.0, height_mm=0.0)
        if fixture is None or getattr(fixture, "lever", None) is None:
            return dict(result, arm=None, reached=False, grasped=None, placed=False, reason="no lever rule", calls=[],
                        refused=0, sim_s=0.0, wall_s=0.0, warnings=0)  # fmt: skip
        bases_xy = [d.xpos[m.body(a.base_body).id][:2] for a in self.spec.arms]
        lever = min(
            (int(m.jnt_bodyid[j]) for j, _ in getattr(fixture, "levers", [fixture.lever])),
            key=lambda b: min(float(np.linalg.norm(d.xipos[b][:2] - p)) for p in bases_xy),
        )
        geoms = [
            g for g in range(m.ngeom) if m.geom_bodyid[g] == lever and (m.geom_contype[g] or m.geom_conaffinity[g])
        ]
        pts = _geom_points(m, d, geoms)
        root = int(m.body_rootid[lever])
        out = pts[:, :2].mean(0) - d.xpos[root][:2]
        out = out / max(float(np.linalg.norm(out)), 1e-9)
        reach = pts[:, :2] @ out
        handle = pts[reach >= reach.max() - 0.012]
        top = np.r_[(handle[:, :2].max(0) + handle[:, :2].min(0)) / 2, pts[:, 2].max()]
        travel = float(fixture.hi - fixture.lo)
        self.look = top.copy()
        bases = {a.side: d.xpos[m.body(a.base_body).id].copy() for a in self.spec.arms}
        result["base_dist_m"] = {s: round(float(np.linalg.norm(b[:2] - top[:2])), 3) for s, b in bases.items()}
        reached = pressed = False
        arm_used, reason = None, ""
        for side in self.arm_order(self.task_point(top)):
            self.pitch, self.yaw = 0.0, 0.0
            self.move(side, gripper=0.0, note=f"{side}: close the jaw")
            above = self.task_point(top) + [0, 0, 0.05]
            ok, status = self.move_retry(side, above, note="above the lever")
            if not ok:
                reason = f"{side}: above the lever refused ({status})"
                continue
            arm_used, reached = side, True
            ok, status = self.move_retry(side, above - [0, 0, 0.04 + travel], note="push down")
            self.wait(0.5)
            pressed = bool(fixture.toasting)
            self.move_retry(side, self.tcp_task(side) + [0, 0, 0.08], note="up")
            self.wait(1.0)
            reason = (f"latched: toasting (lever {fixture.ratio():.0%} after letting go)" if pressed
                      else f"not latched (lever reached {fixture.ratio():.0%}; push: {status})")  # fmt: skip
            break
        refused = sum(1 for c in self.calls if "refused" in c and "probe" not in c["refused"])
        return dict(result, arm=arm_used, reached=reached, grasped=None, placed=pressed, reason=reason, calls=self.calls,
                    refused=refused, sim_s=round(float(d.time), 1), wall_s=round(time.time() - started, 1),
                    warnings=int(d.warning.number.sum()) - self.warnings0)  # fmt: skip

    def dip(self, side, body, yaw, task):
        m, d = self.model, self.data
        spread = self.fixtures.spread if self.fixtures is not None else None
        if spread is None:
            return False, "no spread effect in the scene"
        container = next(c for c in spread.containers if c["name"] == PREFIX + task.to)
        tool = next(t for t in spread.tools if t["name"] == PREFIX + task.item)
        cb = m.body(PREFIX + task.to).id
        floor_z, top_z = container["interior"][:2]
        surface = floor_z + container["level"] * (top_z - floor_z)
        target = d.xpos[cb] + d.xmat[cb].reshape(3, 3) @ np.array([0.0, 0.0, surface - 0.004])
        self.look = target.copy()
        tip_offset = self.task_point(d.site_xpos[tool["site"]]) - self.tcp_task(side)
        goal = self.task_point(target) - tip_offset
        ok, status = self.move_retry(side, goal + [0, 0, 0.06], note="over the bowl")
        if not ok:
            return False, f"over the bowl refused ({status})"
        ok, status = self.move_retry(side, goal, note="dip")
        self.wait(0.6)
        load = float(tool["load"])
        self.move_retry(side, self.tcp_task(side) + [0, 0, 0.06], note="up")
        if not ok:
            return False, f"dip refused ({status}); load {load:.0%}"
        return load > 0.2, f"tool loaded {load:.0%} with {task.to}'s spread"


def _write_video(frames, path: Path):
    if not frames:
        return
    h, w = frames[0].shape[:2]
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r",
           f"{FPS:g}", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(path)]  # fmt: skip
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(np.ascontiguousarray(f).tobytes())
    proc.stdin.close()
    proc.wait()


def _worker(args):
    scenario, names, out, avatar = args
    probe = Probe(Path(scenario), avatar=avatar)
    results = []
    for task in [t for t in tasks_for(probe.model) if t.name in names]:
        try:
            result = probe.run(task)
        except Exception as exc:  # noqa: BLE001 - one task's crash is that task's result
            result = dict(task=task.name, item=task.item, error=f"{type(exc).__name__}: {exc}"[:300])
        _write_video(getattr(probe, "frames", []), Path(out) / f"{task.name}.mp4")
        result["video"] = f"{task.name}.mp4"
        print(f"  {task.name}: reached={result.get('reached')} grasped={result.get('grasped')} placed={result.get('placed')} "
              f"- {result.get('reason') or result.get('error')}", flush=True)  # fmt: skip
        results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", default="configs/tasks/sandwich/scene.yaml")
    parser.add_argument("--out", default=None, help="default logs/<scenario stem>/yam_pick_probe/<time>")
    parser.add_argument("--tasks", nargs="*", default=None, help="task names or items (default: all)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-avatar", dest="avatar", action="store_false", help="show the bare GR1 in the videos")
    args = parser.parse_args()
    scenario = Path(args.scenario)
    out = Path(args.out or ROOT / "logs" / scenario.stem / "yam_pick_probe" / time.strftime("%Y-%m-%d_%H-%M-%S"))
    out.mkdir(parents=True, exist_ok=True)
    from scripts.tools.scene_model import build_scene_model
    from cooke.robot.kitchen_robots import arm_drive, finger_drive

    model = build_scene_model(
        scenario, robot="yam", robot_arm=arm_drive("yam", "real"), robot_finger=finger_drive("yam", "real")
    )
    names = [t.name for t in tasks_for(model) if not args.tasks or t.name in args.tasks or t.item in args.tasks]
    chunks = [names[k :: args.workers] for k in range(args.workers) if names[k :: args.workers]]
    print(f"{len(names)} tasks on {len(chunks)} workers -> {out}", flush=True)
    started = time.time()
    with ProcessPoolExecutor(len(chunks)) as pool:
        results = [
            r for part in pool.map(_worker, [(str(scenario), c, str(out), args.avatar) for c in chunks]) for r in part
        ]
    order = {n: k for k, n in enumerate(names)}
    results.sort(key=lambda r: order.get(r["task"], 0))
    (out / "summary.json").write_text(json.dumps(dict(scenario=str(scenario), robot="yam", arm_model="real",
                                                      finger_model="real", wall_s=round(time.time() - started), results=results),
                                                 indent=1, default=float))  # fmt: skip
    yes = lambda v: "yes" if v else ("-" if v is None else "no")  # noqa: E731
    lines = [
        "| task | arm | reached | grasped | placed | refused calls | item w x across x h (mm) | result |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        if "error" in r:
            lines.append(f"| {r['task']} | - | - | - | - | - | - | error: {r['error']} |")
            continue
        size = f"{r['width_mm']:.0f} x {r['across_mm']:.0f} x {r['height_mm']:.0f}"
        lines.append(f"| {r['task']} | {r['arm'] or '-'} | {yes(r['reached'])} | {yes(r['grasped'])} | {yes(r['placed'])} | "
                     f"{r['refused']} | {size} | {r['reason']} |")  # fmt: skip
    (out / "summary.md").write_text(f"# YAM pick probe: {scenario.name}\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
