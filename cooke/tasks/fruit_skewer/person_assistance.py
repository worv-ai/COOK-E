"""Opt-in human-only support; never changes piercing state or collision masks."""

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation


def axial_support_force(error, relative_speed, mass, gravity_along_axis):
    """A bounded, critically damped axial spring with gravity compensation."""
    acceleration = 100.0 * error - 20.0 * relative_speed - gravity_along_axis
    return float(np.clip(mass * acceleration, -0.15, 0.15))


class HumanAxialSupport:
    """Support released, fully inserted fruit only while a human owns the stick.

    An anchor is measured on release, never assigned a desired recipe slot.
    Robot contact, human release, regrasp or unpiercing removes the anchor.
    Forces act only along the shaft; lateral contact and rotation stay physical.
    """

    def __init__(self):
        self.anchors = {}
        self.applied = {}
        self.stats = dict(mode="human_axial_support_v1", activations=0,
                          force_samples=0, max_force_n=0., max_error_mm=0.)

    def robot_contacts(self, scene):
        """Include robot links as well as the existing gripper-touch query."""
        model = scene.model
        if not hasattr(self, "robot_geoms"):
            rig = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot_rig")
            bodies = {rig} if rig >= 0 else set()
            for body in range(max(1, rig + 1), model.nbody):
                if int(model.body_parentid[body]) in bodies:
                    bodies.add(body)
            self.robot_geoms = {g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in bodies}
            self.item_roots = {scene.body(name): name for name in scene.items}
        touched = set()
        for contact in scene.data.contact:
            a, b = map(int, contact.geom)
            for robot, prop in ((a, b), (b, a)):
                if robot in self.robot_geoms:
                    root = int(model.body_rootid[model.geom_bodyid[prop]])
                    if root in self.item_roots:
                        touched.add(self.item_roots[root])
        return touched

    def clear_forces(self, data):
        for body, force in self.applied.items():
            data.xfrc_applied[body, :3] -= force
        self.applied.clear()

    def update(self, scene, human):
        self.clear_forces(scene.data)
        touched = set(human.robot_touched() if human.robot_touched else ())
        touched.update(self.robot_contacts(scene))
        active = set()
        for stick in scene.skewers:
            loaded = scene.on(stick)
            if stick not in human.attached or touched.intersection([stick, *loaded]):
                continue
            centre, axis, tip, back = scene.stick(stick)
            stick_body = scene.body(stick)
            stick_velocity = np.zeros(6)
            mujoco.mj_objectVelocity(scene.model, scene.data, mujoco.mjtObj.mjOBJ_BODY,
                                    stick_body, stick_velocity, 0)
            for piece in loaded:
                if piece in human.attached or piece in touched or scene.pierced_by(piece) != stick:
                    continue
                point, _ = scene.plug_pose(piece)
                axial = float((point - centre) @ axis)
                if axial + scene.half_len(piece) > tip or axial - scene.half_len(piece) < back:
                    continue
                key = (stick, piece)
                active.add(key)
                if key not in self.anchors:
                    self.anchors[key] = axial
                    self.stats["activations"] += 1
                root = scene.body(piece)
                bodies = np.flatnonzero(scene.model.body_rootid == root)
                mass = float(np.sum(scene.model.body_mass[bodies]))
                body = int(bodies[np.argmax(scene.model.body_mass[bodies])])
                velocity = np.zeros(6)
                mujoco.mj_objectVelocity(scene.model, scene.data, mujoco.mjtObj.mjOBJ_BODY,
                                        root, velocity, 0)
                stick_at_piece = (stick_velocity[3:] + np.cross(
                    stick_velocity[:3], point - scene.data.xpos[stick_body]))
                relative = float((velocity[3:] - stick_at_piece) @ axis)
                error = self.anchors[key] - axial
                force_n = axial_support_force(error, relative, mass,
                                               float(scene.model.opt.gravity @ axis))
                force = force_n * axis
                scene.data.xfrc_applied[body, :3] += force
                self.applied[body] = force
                self.stats["force_samples"] += 1
                self.stats["max_force_n"] = max(self.stats["max_force_n"], abs(force_n))
                self.stats["max_error_mm"] = max(self.stats["max_error_mm"], abs(error) * 1000)
        self.anchors = {key: value for key, value in self.anchors.items() if key in active}

    def report(self):
        return {**self.stats, "active_pieces": [piece for _, piece in self.anchors]}


class HumanTipGuide:
    """Bounded in-grasp lateral correction during a human insertion approach.

    Uses the existing assisted attachment, at most 0.5 mm per 10 ms and 10 mm
    total per grasp. Optional angular assistance rotates about the plug centre
    at most 0.5 degrees/tick and 35 degrees per grasp. Neither mode supplies
    axial insertion or a piercing event.
    The adjusted grasp remains after piercing, avoiding a snap back on release.
    """

    def __init__(self, *, lateral=True, orientation=False):
        self.lateral = lateral
        self.orientation = orientation
        self.origins = {}
        self.rotation_origins = {}
        self.contact_query = HumanAxialSupport()
        self.stats = dict(mode="human_tip_guide_v1", correction_samples=0,
                          max_grasp_shift_mm=0., max_step_mm=0.,
                          lateral_enabled=lateral, orientation_enabled=orientation,
                          angular_samples=0, max_grasp_rotation_deg=0., max_angular_step_deg=0.)

    def update(self, scene, human, dt):
        self.origins = {p:o for p,o in self.origins.items() if p in human.attached}
        self.rotation_origins = {p:o for p,o in self.rotation_origins.items() if p in human.attached}
        if getattr(human, "_execution_paused", False):
            return
        phase = getattr(human, "phase_name", "")
        if not (phase.startswith("sight along the stick") or phase in
                ("align both hands at the tip", "push it onto the tip", "fine alignment at the tip")):
            return
        touched = self.contact_query.robot_contacts(scene)
        touched.update(human.robot_touched() if human.robot_touched else ())
        held_sticks = [s for s in scene.skewers if s in human.attached]
        if len(held_sticks) != 1:
            return
        stick = held_sticks[0]
        if touched.intersection([stick, *scene.on(stick)]):
            return
        centre, axis, tip, _ = scene.stick(stick)
        for piece in scene.pieces:
            if piece not in human.attached or piece in touched or scene.pierced_by(piece) is not None:
                continue
            side, rel_p, rel_r = human.attached[piece]
            if side == human.attached[stick][0]:
                continue
            point, channel = scene.plug_pose(piece)
            rel = point-centre
            axial = float(rel @ axis)
            gap = axial-tip-scene.half_len(piece)
            lateral = rel-axial*axis
            distance = float(np.linalg.norm(lateral))
            if not (-.004 <= gap <= .04 and distance <= .015):
                continue
            _, hand_rotation = human._hand_pose(side)
            origin = self.origins.setdefault(piece, np.asarray(rel_p).copy())
            if self.orientation:
                desired = axis if float(channel @ axis) >= 0. else -axis
                angle = float(np.arccos(np.clip(float(channel @ desired), -1., 1.)))
                if np.deg2rad(.1) < angle <= np.deg2rad(35.):
                    turn_axis = np.cross(channel, desired)
                    turn_axis /= max(float(np.linalg.norm(turn_axis)), 1e-9)
                    step_angle = min(angle, np.deg2rad(.5) * min(max(dt, 0.), .01) / .01)
                    correction = Rotation.from_rotvec(step_angle * turn_axis).as_matrix()
                    old_world = hand_rotation @ rel_r
                    new_world = correction @ old_world
                    adjusted_r = hand_rotation.T @ new_world
                    initial_r = self.rotation_origins.setdefault(piece, np.asarray(rel_r).copy())
                    total_angle = float(Rotation.from_matrix(adjusted_r @ initial_r.T).magnitude())
                    plug_offset = old_world.T @ (point - scene.data.xpos[scene.body(piece)])
                    adjusted_p = np.asarray(rel_p) + hand_rotation.T @ ((old_world-new_world) @ plug_offset)
                    shift = float(np.linalg.norm(adjusted_p-origin))
                    if total_angle <= np.deg2rad(35.) + 1e-12 and shift <= .01:
                        rel_p, rel_r = adjusted_p, adjusted_r
                        human.attached[piece] = (side, rel_p, rel_r)
                        self.stats['angular_samples'] += 1
                        self.stats['max_grasp_rotation_deg'] = max(
                            self.stats['max_grasp_rotation_deg'], float(np.rad2deg(total_angle)))
                        self.stats['max_angular_step_deg'] = max(
                            self.stats['max_angular_step_deg'], float(np.rad2deg(step_angle)))
                        self.stats['max_grasp_shift_mm'] = max(self.stats['max_grasp_shift_mm'], shift*1000)
            if (not self.lateral or distance <= .0002
                    or abs(float(channel @ axis)) < np.cos(np.deg2rad(6.))):
                continue
            step = -lateral * min(1., .05*min(max(dt,0.),.01)/distance)
            adjusted = np.asarray(rel_p) + hand_rotation.T @ step
            shift = float(np.linalg.norm(adjusted-origin))
            if shift > .01:
                continue
            human.attached[piece] = (side, adjusted, rel_r)
            self.stats["correction_samples"] += 1
            self.stats["max_grasp_shift_mm"] = max(self.stats["max_grasp_shift_mm"], shift*1000)
            self.stats["max_step_mm"] = max(self.stats["max_step_mm"], float(np.linalg.norm(step))*1000)

    def report(self):
        return dict(self.stats)
