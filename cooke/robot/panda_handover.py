"""cuRobo planning and physical Panda pick-and-present in the GR1 kitchen."""

from pathlib import Path
import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CUROBO_ROOT = ROOT / "third_party/curobo"
DEFAULT_CUROBO_PYTHON = next(
    (p for p in (DEFAULT_CUROBO_ROOT / ".venv/bin/python", ROOT.parent / "curobo/.venv/bin/python") if p.is_file()),
    DEFAULT_CUROBO_ROOT / ".venv/bin/python",
)
ARM_JOINTS = [f"panda_joint{i}" for i in range(1, 8)]
FINGER_JOINTS = ["panda_finger_joint1", "panda_finger_joint2"]
MAX_PLANNED_ROTATION = np.deg2rad(5)
MAX_BOTTLE_TILT = np.deg2rad(15)
MAX_GRASP_ROTATION = np.deg2rad(15)


def rotation_angle(rotation: np.ndarray) -> float:
    """Magnitude in radians of a relative rotation matrix."""
    return float(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))


def body_descendants(model: mujoco.MjModel, body_id: int) -> set[int]:
    result = {body_id}
    for index in range(body_id + 1, model.nbody):
        if int(model.body_parentid[index]) in result:
            result.add(index)
    return result


def geom_box(model: mujoco.MjModel, data: mujoco.MjData, geom_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Conservative oriented bounding box: simulation-frame centre, rotation, full size."""
    kind = model.geom_type[geom_id]
    rotation = data.geom_xmat[geom_id].reshape(3, 3)
    center = data.geom_xpos[geom_id].copy()
    size = model.geom_size[geom_id].copy()
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[geom_id]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        vertices = model.mesh_vert[start : start + count]
        low, high = vertices.min(0), vertices.max(0)
        center += rotation @ ((high + low) / 2)
        size = (high - low) / 2
    elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        size[:] = size[0]
    elif kind in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
        size = np.array([size[0], size[0], size[1] + (size[0] if kind == mujoco.mjtGeom.mjGEOM_CAPSULE else 0)])
    elif kind == mujoco.mjtGeom.mjGEOM_PLANE:
        size = np.array([4.0, 4.0, 0.05])
        center -= rotation[:, 2] * 0.05
    return center, rotation, np.maximum(2 * size, 0.001)


def object_bounds(model: mujoco.MjModel, data: mujoco.MjData, body_id: int) -> tuple[np.ndarray, np.ndarray]:
    bodies = body_descendants(model, body_id)
    corners = []
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] in bodies and (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            center, rotation, dims = geom_box(model, data, geom)
            corners.extend(center + (signs * dims / 2) @ rotation.T)
    corners = np.asarray(corners)
    return corners.min(0), corners.max(0)


def stage_object(model: mujoco.MjModel, data: mujoco.MjData, object_index: int) -> int:
    """Place the chosen prop on Panda's half of the island; preserve its height/orientation."""
    body_id = model.body(f"obj{object_index}").id
    low, high = object_bounds(model, data, body_id)
    center = (low + high) / 2
    base = data.body("panda_base")
    target = base.xpos + base.xmat.reshape(3, 3) @ np.array([0.65, 0.15, 0])
    address = model.joint(f"obj{object_index}_free").qposadr[0]
    data.qpos[address : address + 2] += target[:2] - center[:2]
    mujoco.mj_forward(model, data)
    return body_id


def planning_request(model: mujoco.MjModel, data: mujoco.MjData, object_id: int) -> dict:
    """Snapshot collision boxes and target poses in Panda base coordinates (wxyz)."""
    base = data.body("panda_base")
    rotation = base.xmat.reshape(3, 3).T
    panda_bodies = body_descendants(model, model.body("panda_base").id)
    target_bodies = body_descendants(model, object_id)
    obstacles = {}
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] in panda_bodies | target_bodies:
            continue
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        center, axes, dims = geom_box(model, data, geom)
        position = rotation @ (center - base.xpos)
        if np.linalg.norm(position) - np.linalg.norm(dims) / 2 > 1.3:
            continue
        quaternion = np.empty(4)
        mujoco.mju_mat2Quat(quaternion, (rotation @ axes).reshape(-1))
        obstacles[f"geom_{geom}"] = dict(dims=dims.tolist(), pose=[*position, *quaternion])
    low, high = object_bounds(model, data, object_id)
    center = (low + high) / 2
    object_quaternion = np.empty(4)
    mujoco.mju_mat2Quat(object_quaternion, rotation.reshape(-1))
    obstacles["handover_object"] = dict(
        dims=(high - low).tolist(), pose=[*(rotation @ (center - base.xpos)), *object_quaternion]
    )
    grasp = center + [0.10, 0, 0.01]
    pregrasp = grasp + [0.14, 0, 0]
    lift = grasp + [0, 0, 0.20]
    present = np.array([0.67, -0.20, low[2] + 0.30])
    quaternion = np.empty(4)
    tool_rotation = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    mujoco.mju_mat2Quat(quaternion, (rotation @ tool_rotation).reshape(-1))
    goals = {
        name: [*(rotation @ (point - base.xpos)), *quaternion]
        for name, point in (("approach", pregrasp), ("grasp", grasp), ("lift", lift), ("present", present))
    }
    return dict(
        q=[float(data.joint(n).qpos[0]) for n in ARM_JOINTS],
        scene={"cuboid": obstacles},
        goals=goals,
        object_hand_offset=[-0.01, 0.0, 0.10],
        object_size=(high - low).tolist(),
        source=str(DEFAULT_CUROBO_ROOT),
    )


class PandaHandover:
    """Plan off-thread; execute joint targets in the simulation thread without welding the prop."""

    def __init__(self, model, data, object_index, curobo_root=DEFAULT_CUROBO_ROOT, python=DEFAULT_CUROBO_PYTHON):
        from concurrent.futures import ThreadPoolExecutor
        from queue import SimpleQueue
        import threading

        self.model, self.data = model, data
        self.source, self.python = Path(curobo_root).resolve(), Path(python).expanduser().absolute()
        if not (self.source / "curobo/motion_planner.py").is_file() or not self.python.is_file():
            raise ValueError("Panda handover needs cuRobo 2 and its CUDA Python: set --curobo-root and --curobo-python")
        model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        model.opt.impratio = 100
        model.opt.noslip_iterations = 0
        mount = model.body("panda_base")
        mount_rotation = np.empty(9)
        mujoco.mju_quat2Mat(mount_rotation, mount.quat)
        mount.pos[:] += mount_rotation.reshape(3, 3)[:, 0] * 0.10
        mujoco.mj_forward(model, data)
        self.object_id = stage_object(model, data, object_index)
        self.object_up = data.xmat[self.object_id].reshape(3, 3).T @ np.array([0.0, 0.0, 1.0])
        self.object_bodies = body_descendants(model, self.object_id)
        self.object_qpos = model.jnt_qposadr[model.body_jntadr[self.object_id]]
        self.panda_bodies = body_descendants(model, model.body("panda_base").id)
        self.finger_bodies = {model.body(f"panda_{side}_finger").id for side in ("left", "right")}
        pad_bodies = self.finger_bodies.copy()
        for side in ("left", "right"):
            for finger in ("a", "b"):
                body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_gripper_finger_{finger}")
                if body >= 0:
                    pad_bodies.add(body)
        for geom in range(model.ngeom):
            if model.geom_bodyid[geom] in pad_bodies and model.geom_contype[geom]:
                model.geom_condim[geom] = 6
                model.geom_friction[geom] = [1.5, 0.01, 0.001]
        self.arm_addresses = np.array([model.joint(n).qposadr[0] for n in ARM_JOINTS])
        self.probe = mujoco.MjData(model)
        for name in FINGER_JOINTS:
            aid = model.actuator(name).id
            model.actuator_gainprm[aid, 0] = 600
            model.actuator_biasprm[aid, 1:3] = [-600, -20]
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="panda-planner")
        self.events = SimpleQueue()
        self.lock = threading.Lock()
        self.process = None
        self.closed = False
        self.future = None
        self.state = "idle"
        self.status = "Ready: bottle staged on Panda's side. Click Pick and present."
        self.gui_status = None
        self.buttons = {}
        self.held_offset = None
        self.held_rotation = None
        self.last_probe_time = -1.0

    def attach_viewer(self, viewer):
        with viewer.server.gui.add_folder("Panda handover"):
            self.gui_status = viewer.server.gui.add_markdown(self.status)
            for name, label in (("pick", "Pick and present"), ("release", "Release object"), ("stop", "Stop Panda")):
                button = viewer.server.gui.add_button(label)
                button.on_click(lambda event, name=name: self.events.put(name))
                self.buttons[name] = button
        self._status(self.status)

    def _status(self, text):
        self.status = text
        print(f"Panda: {text}", flush=True)
        if self.gui_status is not None:
            self.gui_status.content = text
            self.buttons["pick"].disabled = self.state != "idle"
            self.buttons["release"].disabled = (
                self.state not in ("presented", "stopped", "failed") or self.held_offset is None
            )
            self.buttons["stop"].disabled = self.state in ("idle", "stopped", "released", "failed")

    def _plan(self, request):
        import json
        import subprocess
        from tempfile import TemporaryDirectory

        log_path = ROOT / "logs/panda_handover.log"
        log_path.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(prefix="panda_plan_") as temp, log_path.open("w") as log:
            input_path, output_path = Path(temp) / "request.json", Path(temp) / "response.json"
            input_path.write_text(json.dumps(request))
            with self.lock:
                if self.closed:
                    raise RuntimeError("Planning cancelled")
                self.process = subprocess.Popen(
                    [
                        str(self.python),
                        str(ROOT / "scripts/run/plan_panda_curobo.py"),
                        str(input_path),
                        str(output_path),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            try:
                self.process.wait(timeout=180)
                if not output_path.exists():
                    raise RuntimeError(f"cuRobo worker exited; see {log_path}")
                result = json.loads(output_path.read_text())
                if "error" in result:
                    raise RuntimeError(result["error"])
                if result.get("joint_names") != ARM_JOINTS or not np.isfinite(result.get("dt", 0)) or result["dt"] <= 0:
                    raise RuntimeError("cuRobo returned an incompatible trajectory")
                for name in ("approach", "grasp", "lift", "present"):
                    path = np.asarray(result["trajectories"][name])
                    if path.ndim != 2 or path.shape[1] != 7 or len(path) < 2 or not np.isfinite(path).all():
                        raise RuntimeError(f"Invalid {name} trajectory")
                return result
            finally:
                with self.lock:
                    if self.process.poll() is None:
                        self.process.kill()
                    self.process.wait()
                    self.process = None

    def _stop(self, targets, message, state="failed"):
        targets.update(zip(ARM_JOINTS, self.data.qpos[self.arm_addresses].tolist()))
        self.state = state
        self._status(message)
        with self.lock:
            if self.process is not None:
                self.process.terminate()

    def _start_phase(self, name):
        self.state = name
        self.phase_start = self.data.time
        self._status(
            {
                "approach": "Approaching bottle",
                "grasp": "Moving fingers around bottle",
                "closing": "Closing gripper",
                "lift": "Lifting bottle",
                "present": "Presenting to GR1",
            }[name]
        )

    def _bottle_tilt(self, data):
        up = data.xmat[self.object_id].reshape(3, 3) @ self.object_up
        return float(np.arccos(np.clip(up[2], -1, 1)))

    def _validate_carry_orientation(self, plan, request):
        """Check planner output using simulator FK, including between waypoints.

        cuRobo orientation costs are soft constraints. Reject an unsafe result
        before approaching the bottle, even when the planner reports success.
        """
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, np.asarray(request["goals"]["grasp"][3:]))
        expected = self.data.body("panda_base").xmat.reshape(3, 3) @ rotation.reshape(3, 3)
        mujoco.mj_copyData(self.probe, self.model, self.data)
        previous = np.asarray(plan["trajectories"]["approach"][-1])
        for name in ("grasp", "lift", "present"):
            for waypoint in np.asarray(plan["trajectories"][name]):
                count = max(1, int(np.ceil(np.max(np.abs(waypoint - previous)) / 0.02)))
                for q in np.linspace(previous, waypoint, count + 1):
                    self.probe.qpos[self.arm_addresses] = q
                    mujoco.mj_kinematics(self.model, self.probe)
                    actual = self.probe.body("panda_hand").xmat.reshape(3, 3)
                    if rotation_angle(actual @ expected.T) > MAX_PLANNED_ROTATION:
                        raise RuntimeError(
                            f"Unsafe {name} plan: wrist rotates more than 5 degrees; no pickup attempted"
                        )
                previous = waypoint

    def _unsafe_grasp(self):
        if self._bottle_tilt(self.data) > MAX_BOTTLE_TILT:
            return "bottle tilted more than 15 degrees"
        hand = self.data.body("panda_hand")
        rotation = hand.xmat.reshape(3, 3).T @ self.data.xmat[self.object_id].reshape(3, 3)
        if rotation_angle(rotation @ self.held_rotation.T) > MAX_GRASP_ROTATION:
            return "bottle rotated inside the gripper"
        offset = hand.xmat.reshape(3, 3).T @ (self.data.xpos[self.object_id] - hand.xpos)
        if np.linalg.norm(offset - self.held_offset) > 0.035:
            return "object slipped from the Panda gripper"
        return None

    def _unsafe_contact(self, q):
        """Reject predicted penetration into live GR1/fixtures; permit finger-object contact."""
        mujoco.mj_copyData(self.probe, self.model, self.data)
        self.probe.qpos[self.arm_addresses] = q
        mujoco.mj_forward(self.model, self.probe)
        carrying = self.state in ("lift", "present") and self.held_offset is not None
        if carrying:
            actual, predicted = self.data.body("panda_hand"), self.probe.body("panda_hand")
            delta = predicted.xmat.reshape(3, 3) @ actual.xmat.reshape(3, 3).T
            address = self.object_qpos
            self.probe.qpos[address : address + 3] = predicted.xpos + delta @ (
                self.data.qpos[address : address + 3] - actual.xpos
            )
            mujoco.mju_mat2Quat(
                self.probe.qpos[address + 3 : address + 7],
                (delta @ self.data.xmat[self.object_id].reshape(3, 3)).reshape(-1),
            )
            mujoco.mj_forward(self.model, self.probe)
        for contact in self.probe.contact:
            bodies = [int(self.model.geom_bodyid[g]) for g in contact.geom]
            if carrying and any(b in self.object_bodies for b in bodies):
                if any(b not in self.panda_bodies | self.object_bodies for b in bodies) and contact.dist < -0.003:
                    return f"carried bottle / {self.model.body(bodies[0]).name} / {self.model.body(bodies[1]).name}"
            panda = [b in self.panda_bodies for b in bodies]
            if sum(panda) != 1 or contact.dist >= -0.003:
                continue
            p, other = bodies if panda[0] else bodies[::-1]
            if p in self.finger_bodies and other in self.object_bodies:
                continue
            return f"{self.model.body(p).name} / {self.model.body(other).name}"
        return None

    def update(self, targets: dict[str, float]) -> None:
        """Called on the simulation thread before its usual actuator command mapping."""
        while not self.events.empty():
            event = self.events.get()
            if event == "pick" and self.state == "idle":
                if self._bottle_tilt(self.data) > MAX_BOTTLE_TILT:
                    self._stop(targets, "Bottle is not upright; restart to stage it again.")
                    continue
                request = planning_request(self.model, self.data, self.object_id)
                request["source"] = str(self.source)
                self.request = request
                self.initial_object = self.data.xpos[self.object_id].copy()
                self.initial_rotation = self.data.xmat[self.object_id].reshape(3, 3).copy()
                self.initial_q = self.data.qpos[self.arm_addresses].copy()
                self.future = self.executor.submit(self._plan, request)
                self.state = "planning"
                self._status("Planning with cuRobo; GR1 remains available")
            elif (
                event == "release" and self.state in ("presented", "stopped", "failed") and self.held_offset is not None
            ):
                targets.update({name: 0.04 for name in FINGER_JOINTS})
                self.state = "released"
                self._status("Released. Restart the demo to stage another handover.")
            elif event == "stop" and self.state not in ("idle", "stopped", "failed", "released"):
                self._stop(targets, "Stopped; gripper retains its last command. Restart to try again.", "stopped")
        if self.state in ("idle", "planning", "approach", "grasp"):
            targets.update({name: 0.04 for name in FINGER_JOINTS})
        if self.state == "planning" and self.future.done():
            try:
                self.plan = self.future.result()
                if np.linalg.norm(self.data.xpos[self.object_id] - self.initial_object) > 0.015:
                    raise RuntimeError("Object moved while planning; restart to stage it again")
                rotation = self.data.xmat[self.object_id].reshape(3, 3)
                if rotation_angle(rotation @ self.initial_rotation.T) > MAX_PLANNED_ROTATION:
                    raise RuntimeError("Object rotated while planning; restart to stage it again")
                if np.max(np.abs(self.data.qpos[self.arm_addresses] - self.initial_q)) > 0.05:
                    raise RuntimeError("Panda moved while planning")
                self._validate_carry_orientation(self.plan, self.request)
                self._start_phase("approach")
            except Exception as exc:
                self._stop(targets, str(exc))
        if self.state in ("lift", "present", "presented"):
            reason = self._unsafe_grasp()
            if reason:
                self._stop(targets, f"Stopped: {reason}; gripper stays closed.")
                return
        if self.state in ("approach", "grasp", "lift", "present"):
            path = np.asarray(self.plan["trajectories"][self.state])
            dt = self.plan["dt"] * 2
            elapsed = self.data.time - self.phase_start
            index = min(int(elapsed / dt), len(path) - 1)
            next_index = min(index + 1, len(path) - 1)
            fraction = min(elapsed / dt - index, 1.0)
            q = path[index] * (1 - fraction) + path[next_index] * fraction
            if self.data.time - self.last_probe_time >= 0.04:
                self.last_probe_time = self.data.time
                obstacle = self._unsafe_contact(path[min(index + 4, len(path) - 1)])
                if obstacle:
                    self._stop(targets, f"Stopped: the planned path is obstructed ({obstacle}).")
                    return
            targets.update(zip(ARM_JOINTS, q.tolist()))
            if elapsed >= (len(path) - 1) * dt + 0.5:
                if np.max(np.abs(self.data.qpos[self.arm_addresses] - path[-1])) > 0.08:
                    self._stop(targets, "Stopped: Panda could not follow the trajectory.")
                elif self.state == "approach":
                    self._start_phase("grasp")
                elif self.state == "grasp":
                    self._start_phase("closing")
                elif self.state == "lift":
                    if self.data.xpos[self.object_id, 2] < self.initial_object[2] + 0.12:
                        self._stop(targets, "Grasp failed: object did not lift; no handover attempted.")
                    else:
                        self._start_phase("present")
                else:
                    self.state = "presented"
                    self._status("Ready for GR1: grasp the bottle, then click Release object.")
        elif self.state == "closing":
            targets.update({name: 0.0 for name in FINGER_JOINTS})
            if self.data.time - self.phase_start > 1.5:
                contacts = set()
                for contact in self.data.contact:
                    a, b = [int(self.model.geom_bodyid[g]) for g in contact.geom]
                    if a in self.object_bodies and b in self.finger_bodies:
                        contacts.add(b)
                    if b in self.object_bodies and a in self.finger_bodies:
                        contacts.add(a)
                if contacts != self.finger_bodies:
                    self._stop(targets, "Grasp failed: both fingers must contact the object.")
                else:
                    hand = self.data.body("panda_hand")
                    self.held_offset = hand.xmat.reshape(3, 3).T @ (self.data.xpos[self.object_id] - hand.xpos)
                    self.held_rotation = hand.xmat.reshape(3, 3).T @ self.data.xmat[self.object_id].reshape(3, 3)
                    if self._bottle_tilt(self.data) > MAX_BOTTLE_TILT:
                        self._stop(targets, "Grasp tilted the bottle; no lift attempted. Gripper stays closed.")
                    else:
                        self._start_phase("lift")

    def close(self) -> None:
        with self.lock:
            self.closed = True
            if self.process is not None:
                self.process.terminate()
        self.executor.shutdown(wait=True, cancel_futures=True)
