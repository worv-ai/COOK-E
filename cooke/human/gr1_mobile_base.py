"""Planar GR1 repositioning with XR controller sticks; a supported pelvis, not a walking policy."""

import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from cooke.robot.panda_handover import body_descendants

MOBILE_JOINTS = tuple(f"gr1_mobile_{axis}" for axis in ("x", "y", "yaw"))
HEIGHT_JOINT = "gr1_mobile_z"
PITCH_JOINT = "gr1_mobile_pitch"
PITCH_LOCK = "gr1_pitch_lock"
BASE_JOINTS = (*MOBILE_JOINTS, HEIGHT_JOINT, PITCH_JOINT)
MAX_CROUCH_M = 0.45
MAX_PELVIS_PITCH = np.deg2rad(35.0)


def pelvis_lock(model):
    """Resolve this model view's pelvis constraint without touching another actor."""
    eq = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, PITCH_LOCK)
    if eq < 0:
        return None
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, PITCH_JOINT)
    if (
        base < 0
        or joint < 0
        or model.eq_type[eq] != mujoco.mjtEq.mjEQ_JOINT
        or model.eq_obj1id[eq] != joint
        or model.eq_obj2id[eq] != -1
        or model.jnt_bodyid[joint] != base
    ):
        raise ValueError("Pelvis lock does not belong to the active actor")
    return eq


LEAN_JOINT = "torso_waist_pitch"
LEAN_RANGE = (-0.3, 0.9)
WAIST_JOINTS = ("torso_waist_yaw", "torso_waist_pitch", "torso_waist_roll")
ARM_BODIES = {
    side: tuple(f"{side[0]}_{name}" for name in ("upper_arm_roll", "lower_arm_pitch", "hand_pitch"))
    for side in ("left", "right")
}


def add_mobile_base(scene: ET.Element) -> None:
    """Add world-aligned XY slides and pelvis yaw, preserving the spawn and home pose."""
    base = scene.find('.//body[@name="base"]')
    if base is None or base.findall("joint") or base.find("freejoint") is not None:
        raise ValueError("Mobile GR1 requires the bundled fixed-base GR1 model")
    for name, kind, axis in zip(MOBILE_JOINTS, ("slide", "slide", "hinge"), ("1 0 0", "0 1 0", "0 0 1")):
        ET.SubElement(base, "joint", name=name, type=kind, axis=axis, limited="false", damping="20")
        ET.SubElement(
            scene.find("actuator"),
            "position",
            name=name,
            joint=name,
            kp="5000",
            kv="500",
            ctrllimited="false",
            forcelimited="true",
            forcerange="-600 600",
        )


def add_pelvis_control(scene: ET.Element) -> None:
    """Supported height and hip hinge; both drives are zero when standing."""
    base = scene.find('.//body[@name="base"]')
    if base is None or base.find("freejoint") is not None:
        raise ValueError("Height control requires the supported GR1 pelvis")
    for name, kind, axis, limits in (
        (HEIGHT_JOINT, "slide", "0 0 1", f"{-MAX_CROUCH_M} 0"),
        (PITCH_JOINT, "hinge", "0 1 0", f"0 {MAX_PELVIS_PITCH}"),
    ):
        if base.find(f'joint[@name="{name}"]') is not None:
            continue
        ET.SubElement(base, "joint", name=name, type=kind, axis=axis, limited="true", range=limits, damping="20")
        ET.SubElement(
            scene.find("actuator"),
            "position",
            name=name,
            joint=name,
            kp="5000",
            kv="500",
            ctrllimited="true",
            ctrlrange=limits,
            forcelimited="true",
            forcerange="-600 600",
        )

    equality = scene.find("equality")
    if equality is None:
        equality = ET.SubElement(scene, "equality")
    if equality.find(f'joint[@name="{PITCH_LOCK}"]') is None:
        ET.SubElement(
            equality,
            "joint",
            name=PITCH_LOCK,
            joint1=PITCH_JOINT,
            polycoef="0 0 0 0 0",
            active="true",
            solref="0.004 1",
        )


def stiffen_waist(model: mujoco.MjModel, stiffness: float) -> None:
    """Scale the waist position drives: kp by ``stiffness`` and kv by its square root, which keeps the damping ratio.

    The stock drives (kp 2000) let a leaned torso sag about a degree under its own weight and sway a few degrees
    when the arms move fast, which shows up as centimetres at the hands. Done on the compiled model so the GR1
    asset stays as shipped.
    """
    if not np.isfinite(stiffness) or not 0.25 <= stiffness <= 16:
        raise ValueError("GR1 waist stiffness must be between 0.25 and 16 (times the stock gain)")
    for name in WAIST_JOINTS:
        actuator = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if actuator < 0:
            continue
        model.actuator_gainprm[actuator, 0] *= stiffness
        model.actuator_biasprm[actuator, 1] *= stiffness
        model.actuator_biasprm[actuator, 2] *= np.sqrt(stiffness)


def _axis_rotation(axis, angle):
    """Rodrigues rotation matrix."""
    x, y, z = axis / np.linalg.norm(axis)
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * skew @ skew


class Gr1MobileBase:
    """Integrate body-relative stick velocities through collision-checked position drives.

    Left stick up/right -> forward/right; right stick right -> clockwise yaw; right stick up/down -> lean the
    torso forward/back at the waist (whichever right-stick axis dominates wins, so turning never leans).
    Leaning reports a pelvis-frame transform through ``pop_arm_carry`` so arm targets ride with the torso.
    X or the Viser checkbox toggles movement. Neutral sticks arm/re-arm input.
    Freshness uses changing SDK packet timestamps measured against a monotonic clock.

    Pushing a stick tilts the controller in the hand, which a held grip would turn into arm motion. With
    ``hold_arms`` the arms ignore controller motion while a stick is deflected and for ``arm_release_delay``
    seconds after it centers (``arms_frozen``); the controller re-latches the grip references afterwards.
    ``hold_arms`` may be a callable returning that flag, for inputs that only sometimes move the operator's hands.

    With ``auto_lean`` the torso also leans forward by itself when an arm target (``reach_targets``: a callable
    returning ``{"left" | "right": xyz in the pelvis frame}``, including held arms with released grips) is further
    from the shoulder than ``auto_lean_reach`` of the arm's length: just enough to bring the shoulder back within
    that reach, at no more than ``lean_speed``. Unlike a manual lean it does not carry the arm targets, so the lean is a function of where
    the operator reaches (leaning closes the distance instead of pushing the hand further) and it straightens up
    again when the hand comes back. It leans back only once the arm is ``auto_lean_slack`` of its length inside that
    reach, so the torso holds still while the hand works in place. It adds to the manual lean and respects the same contact check.
    """

    def __init__(
        self,
        model,
        data,
        xr_client,
        speed=0.25,
        turn_speed=0.8,
        deadzone=0.15,
        xr_name="PICO",
        hold_arms=True,
        arm_release_delay=0.25,
        lean_speed=0.3,
        auto_lean=False,
        auto_lean_reach=0.85,
        reach_targets=None,
        auto_lean_slack=0.1,
    ):
        if not all(np.isfinite(v) and v > 0 for v in (speed, turn_speed)):
            raise ValueError("GR1 base speeds must be finite and positive")
        if not np.isfinite(lean_speed) or lean_speed < 0:
            raise ValueError("GR1 lean speed must be finite and non-negative")
        if not np.isfinite(auto_lean_reach) or not 0.3 <= auto_lean_reach <= 1:
            raise ValueError("GR1 auto-lean reach must be between 0.3 and 1 (fraction of the arm length)")
        if not np.isfinite(deadzone) or not 0 <= deadzone < 1:
            raise ValueError("GR1 stick deadzone must be in [0, 1)")
        self.model, self.data, self.xr = model, data, xr_client
        self.speed, self.turn_speed, self.deadzone = speed, turn_speed, deadzone
        self.lead = np.maximum([0.02, 0.02, 0.04], 0.15 * np.array([speed, speed, turn_speed]))
        self.qadr = np.array([model.joint(name).qposadr[0] for name in MOBILE_JOINTS])
        self.q = data.qpos[self.qadr].copy()
        self.base = model.body("base").id
        self.lean_speed = lean_speed
        self.lean_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, LEAN_JOINT) if lean_speed > 0 else -1
        self.arm_carry = np.eye(4)
        if self.lean_joint >= 0:
            self.lean_qadr = model.jnt_qposadr[self.lean_joint]
            self.lean = float(data.qpos[self.lean_qadr])
            self.lean_lead = max(0.04, 0.15 * lean_speed)
            rotation = data.xmat[self.base].reshape(3, 3)
            self.lean_axis = rotation.T @ data.xaxis[self.lean_joint]
            self.lean_anchor = rotation.T @ (data.xanchor[self.lean_joint] - data.xpos[self.base])
        self.auto_lean = bool(auto_lean) and self.lean_joint >= 0
        self.auto_lean_reach, self.reach_targets = auto_lean_reach, reach_targets
        self.auto_lean_slack = float(np.clip(auto_lean_slack, 0.0, auto_lean_reach - 0.2))
        self.auto = 0.0
        self.auto_goal = 0.0
        if self.auto_lean:
            rotation, origin = data.xmat[self.base].reshape(3, 3), data.xpos[self.base]
            upright = _axis_rotation(self.lean_axis, -self.lean)
            self.shoulders, self.arm_length = {}, {}
            for side, (shoulder, elbow, wrist) in ARM_BODIES.items():
                points = [data.xpos[model.body(name).id] for name in (shoulder, elbow, wrist)]
                self.arm_length[side] = float(
                    np.linalg.norm(points[1] - points[0]) + np.linalg.norm(points[2] - points[1])
                )
                local = rotation.T @ (points[0] - origin)
                self.shoulders[side] = upright @ (local - self.lean_anchor) + self.lean_anchor
        self.bodies = body_descendants(model, self.base)
        self.loose = {
            body
            for body in range(model.nbody)
            if any(
                model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
                for j in range(
                    model.body_jntadr[model.body_rootid[body]],
                    model.body_jntadr[model.body_rootid[body]] + model.body_jntnum[model.body_rootid[body]],
                )
            )
        }
        self.probe = mujoco.MjData(model)
        self.spawn_rotation = data.xmat[self.base].reshape(3, 3).copy()
        self.last_time = data.time
        self.last_stamp = None
        self.last_packet = -np.inf
        self.enabled = True
        self.armed = False
        self.command = np.zeros(4)
        self.x_down = False
        self.xr_name = xr_name
        self.hold_arms = hold_arms
        self.arm_release_delay = arm_release_delay
        self.arm_hold_until = -np.inf
        self.status = f"GR1 base: waiting for {xr_name}; center sticks to enable movement"
        self.status_gui = self.enabled_gui = None

    def attach_viewer(self, viewer):
        with viewer.server.gui.add_folder("GR1 mobile base", expand_by_default=False):
            viewer.server.gui.add_markdown(
                "Left stick: forward/back and sidestep. Right stick: left/right turn, up/down lean. "
                "**X**: enable/pause base. "
                "Center sticks to resume. Grips/triggers still control arms/hands. "
                "Planar repositioning; legs do not walk."
            )
            self.enabled_gui = viewer.server.gui.add_checkbox("Enable GR1 base", initial_value=self.enabled)
            self.status_gui = viewer.server.gui.add_markdown(self.status)

            @self.enabled_gui.on_update
            def enabled_changed(_):
                self.enabled = self.enabled_gui.value
                self.armed = False

    def _status(self, message):
        if message != self.status:
            self.status = message
            if self.status_gui is not None:
                self.status_gui.content = message

    def _penetrations(self):
        result = {}
        for contact in self.probe.contact:
            geoms = list(map(int, contact.geom))
            a, b = (int(self.model.geom_bodyid[g]) for g in geoms)
            if (a in self.bodies) == (b in self.bodies) or a in self.loose or b in self.loose:
                continue
            if any(self.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE for g in geoms):
                continue
            if contact.dist < -0.002:
                result[tuple(sorted(geoms))] = -float(contact.dist)
        return result

    def update(self, targets: dict[str, float], now=None):
        now = time.monotonic() if now is None else now
        dt = float(np.clip(self.data.time - self.last_time, 0, 0.05))
        self.last_time = self.data.time
        actual = self.data.qpos[self.qadr]
        self.q = np.clip(self.q, actual - self.lead, actual + self.lead)
        self.command = np.zeros(4)
        try:
            stamp = self.xr.get_timestamp_ns()
            sticks = np.array([self.xr.get_joystick_state(side) for side in ("left", "right")], dtype=float)
            x_down = bool(self.xr.get_button_state_by_name("X"))
            valid = sticks.shape == (2, 2) and np.all(np.isfinite(sticks)) and stamp > 0
            if valid and stamp != self.last_stamp:
                self.last_stamp, self.last_packet = stamp, now
            valid = valid and now - self.last_packet < 0.3
        except (ValueError, TypeError, RuntimeError, AttributeError):
            valid, x_down = False, False
        if not valid:
            self.armed = False
            self.x_down = False
            self.q = actual.copy()
            self._status(f"GR1 base stopped: {self.xr_name} unavailable/stale; center sticks to resume")
        else:
            if x_down and not self.x_down:
                self.enabled = not self.enabled
                self.armed = False
                if self.enabled_gui is not None:
                    self.enabled_gui.value = self.enabled
            self.x_down = x_down
            raw = np.array([sticks[0, 1], -sticks[0, 0], -sticks[1, 0], sticks[1, 1]])
            if self.lean_joint < 0:
                raw[3] = 0
            raw[2 if abs(raw[2]) < abs(raw[3]) else 3] = 0
            action = np.sign(raw) * np.clip((np.abs(raw) - self.deadzone) / (1 - self.deadzone), 0, 1)
            if self.enabled and np.any(action):
                self.arm_hold_until = now + self.arm_release_delay
            if not self.enabled:
                self.armed = False
                self.q = actual.copy()
                self._status("GR1 base paused (X to enable)")
            elif not self.armed:
                self.q = actual.copy()
                self.armed = not np.any(action)
                self._status("GR1 base ready" if self.armed else f"Center {self.xr_name} sticks to enable GR1 movement")
            elif not np.any(action):
                self._status("GR1 base ready")
            else:
                self.command = action.copy()
                self._move(action, dt)
        if self.auto_lean:
            self._update_auto_lean(dt)
        targets.update(zip(MOBILE_JOINTS, self.q.tolist()))
        if self.lean_joint >= 0:
            targets[LEAN_JOINT] = self.lean + self.auto

    def _lean_for(self, side, target, reach=None) -> float:
        """Smallest forward lean angle that brings this shoulder within ``reach`` arm lengths of ``target``."""
        if target[0] - self.shoulders[side][0] < 0.2 * self.arm_length[side]:
            return 0.0
        reach = self.auto_lean_reach if reach is None else reach
        angles = np.linspace(0.0, LEAN_RANGE[1], 91)
        distance = np.array(
            [
                np.linalg.norm(
                    target
                    - (_axis_rotation(self.lean_axis, a) @ (self.shoulders[side] - self.lean_anchor) + self.lean_anchor)
                )
                for a in angles
            ]
        )
        within = np.flatnonzero(distance <= reach * self.arm_length[side])
        return float(angles[within[0] if len(within) else distance.argmin()])

    def _update_auto_lean(self, dt):
        try:
            reach = self.reach_targets() if self.reach_targets is not None else {}
            targets = {side: np.asarray(xyz, dtype=float) for side, xyz in reach.items()}
            needed = max((self._lean_for(side, xyz) for side, xyz in targets.items()), default=0.0)
            relaxed = max(
                (
                    self._lean_for(side, xyz, self.auto_lean_reach - self.auto_lean_slack)
                    for side, xyz in targets.items()
                ),
                default=0.0,
            )
        except (KeyError, ValueError, TypeError):
            needed = relaxed = 0.0
        limit = LEAN_RANGE[1] - self.lean
        needed, relaxed = (float(np.clip(angle - self.lean, 0.0, limit)) for angle in (needed, relaxed))
        self.auto_goal = float(np.clip(self.auto_goal, needed, max(needed, relaxed)))
        if self.auto == self.auto_goal:
            return
        step = self.lean_speed * dt
        auto = self.auto + float(np.clip(self.auto_goal - self.auto, -step, step))
        if auto > self.auto:
            mujoco.mj_copyData(self.probe, self.model, self.data)
            self.probe.qpos[self.lean_qadr] = self.lean + self.auto
            mujoco.mj_forward(self.model, self.probe)
            baseline = self._penetrations()
            self.probe.qpos[self.lean_qadr] = self.lean + auto
            mujoco.mj_forward(self.model, self.probe)
            if any(depth > baseline.get(pair, 0.002) + 0.0001 for pair, depth in self._penetrations().items()):
                return
        self.auto = auto

    def pop_arm_carry(self):
        """Pelvis-frame transform the torso has been commanded through since the last call (identity if none)."""
        carry, self.arm_carry = self.arm_carry, np.eye(4)
        return carry

    def arms_frozen(self, now=None) -> bool:
        """True while stick input is driving (or has just stopped driving) the base."""
        now = time.monotonic() if now is None else now
        hold = self.hold_arms() if callable(self.hold_arms) else self.hold_arms
        return bool(hold) and now < self.arm_hold_until

    def reset(self):
        self.q = self.data.qpos[self.qadr].copy()
        if self.lean_joint >= 0:
            self.lean = float(self.data.qpos[self.lean_qadr])
            self.auto = self.auto_goal = 0.0
        self.last_time = self.data.time
        self.armed = False
        self.last_stamp = None
        self.last_packet = -np.inf
        self.arm_hold_until = -np.inf
        self._status(f"Center {self.xr_name} sticks to enable GR1 movement")

    def _move(self, action, dt):
        mujoco.mj_copyData(self.probe, self.model, self.data)
        self.probe.qpos[self.qadr] = self.q
        if self.lean_joint >= 0:
            self.probe.qpos[self.lean_qadr] = self.lean + self.auto
        mujoco.mj_forward(self.model, self.probe)
        baseline = self._penetrations()
        direction = action[:2] / max(1.0, float(np.linalg.norm(action[:2])))
        rotation = self.probe.xmat[self.base].reshape(3, 3)
        planar = self.spawn_rotation.T @ rotation @ np.r_[direction, 0.0]
        delta = np.r_[planar[:2] * self.speed, action[2] * self.turn_speed] * dt
        lean = self.lean
        if action[3]:
            actual = float(self.data.qpos[self.lean_qadr]) - self.auto
            lean = np.clip(lean + action[3] * self.lean_speed * dt, actual - self.lean_lead, actual + self.lean_lead)
            lean = float(np.clip(lean, LEAN_RANGE[0], LEAN_RANGE[1] - self.auto))
        count = max(1, int(np.ceil(max(np.linalg.norm(delta[:2]) / 0.005, abs(delta[2]) / 0.01))))
        for fraction in np.linspace(1 / count, 1, count):
            self.probe.qpos[self.qadr] = self.q + fraction * delta
            if self.lean_joint >= 0:
                self.probe.qpos[self.lean_qadr] = self.auto + self.lean + fraction * (lean - self.lean)
            mujoco.mj_forward(self.model, self.probe)
            if any(depth > baseline.get(pair, 0.002) + 0.0001 for pair, depth in self._penetrations().items()):
                self._status("GR1 base blocked by contact; move away from the obstacle")
                return
        self.q += delta
        if lean != self.lean:
            step = np.eye(4)
            step[:3, :3] = _axis_rotation(self.lean_axis, lean - self.lean)
            step[:3, 3] = self.lean_anchor - step[:3, :3] @ self.lean_anchor
            self.arm_carry = step @ self.arm_carry
            self.lean = lean
        self._status("GR1 torso leaning" if action[3] else "GR1 base moving")
