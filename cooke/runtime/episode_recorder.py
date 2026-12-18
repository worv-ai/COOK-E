"""Bounded asynchronous episode storage: numeric NPZ chunks, JSONL events and PNG RGB."""

from datetime import datetime, timezone
import copy
from functools import partial
import json
import logging
from pathlib import Path
from queue import Empty, Full, Queue
import re
import shutil
import threading
import time
from uuid import uuid4

import mujoco
import numpy as np

from cooke.runtime.episode_cameras import (
    Gr1WristCameras,
    HumanObliqueCamera,
    PandaCameras,
    TopDownCamera,
    calibrations,
    camera_definitions,
    camera_poses,
)
from cooke.runtime.episode_render import (
    BUDGET_SHARE,
    LIVE_MODES,
    RENDER_MODES,
    RenderQuality,
    headlight_dict,
    render_sample,
    set_headlight,
    with_supersample,
    write_frame,
)
from cooke.runtime.episode_visuals import load_recorded_state

CAMERA_RENDERER_TEXT = {
    "mujoco": "MuJoCo EGL; fixed third-person, GR1 head/wrists, RoboCasa-style Panda agentview left/right and "
    "eye-in-hand; no Viser UI",
    "mujoco-hq": "MuJoCo EGL, high quality (supersampled, 8x MSAA, 8192 shadow maps, 2048 avatar atlases); same "
    "cameras as mujoco; no Viser UI",
    "states": "none while recording: frames.jsonl holds the frame schedule and calibration with empty paths; render "
    "with scripts/tools/render_episode.py",
    "isaac": "none while recording: states only, rendered in Isaac Sim RTX after the session",
}


def snapshot(data):
    """Copy state on the simulation thread; no live MuJoCo arrays escape to the writer."""
    return {name: getattr(data, name).copy() for name in ("qpos", "qvel", "act", "ctrl", "mocap_pos", "mocap_quat")}


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def notes_folder_suffix(notes: str) -> str:
    """Keep readable words/hyphens, replace separators, and bound the UTF-8 filename length."""
    suffix = re.sub(r"[^\w-]+", "_", notes).strip("_-")
    return suffix.encode("utf-8")[:120].decode("utf-8", errors="ignore").rstrip("_-")


class EpisodeRecorder:
    """One writer thread per episode. Overflow/errors keep a partial, explicitly failed episode.

    ``render_mode`` (``--record-render``): "mujoco"/"mujoco-hq" render RGB live on the writer thread; "states" and
    "isaac" write only the frame schedule and calibration (frames.jsonl ``paths`` {}) for an offline renderer.
    ``cameras=False`` is the older spelling of "states". ``quality`` overrides the live preset.
    """

    def __init__(
        self,
        model,
        data,
        directory,
        metadata,
        camera_fps=5.0,
        width=320,
        height=240,
        cameras=True,
        queue_size=2048,
        renderer_factory=None,
        render_model=None,
        panda_cameras=None,
        gr1_wrist_cameras=None,
        top_down_camera=None,
        human_oblique_camera=None,
        human_oblique_left_camera=None,
        render_mode=None,
        quality=None,
        robot_cameras=None,
        fixed_cameras=None,
        gr1_head_camera=None,
        third_person_camera=None,
    ):
        if not np.isfinite(camera_fps) or not 0 < camera_fps <= 60:
            raise ValueError("Recording camera FPS must be in (0, 60]")
        if not 16 <= width <= 1920 or not 16 <= height <= 1080:
            raise ValueError("Recording dimensions must be 16–1920 by 16–1080")
        if render_mode is None:
            render_mode = "mujoco" if cameras else "states"
        if render_mode not in RENDER_MODES:
            raise ValueError(f"render_mode must be one of {RENDER_MODES}")
        self.render_mode = render_mode
        self.render_live = render_mode in LIVE_MODES
        self.quality = (quality or RenderQuality.preset(render_mode)) if self.render_live else None
        created = datetime.now(timezone.utc)
        self.directory = Path(directory).expanduser() / (
            created.astimezone().strftime("%Y%m%d_%H%M") + "_" + uuid4().hex[:8]
        )
        self.directory.mkdir(parents=True, exist_ok=False)
        self.initial = snapshot(data)
        for key in ("hotdog_state", "sandwich_state"):
            if f"initial_{key}" in metadata:
                self.initial[key] = np.asarray(metadata[f"initial_{key}"], dtype=float).copy()
        self.pour_visual = metadata.get("pour_visual")
        initial_pour = (self.pour_visual or {}).get("initial")
        if initial_pour:
            bottles = len(self.pour_visual["bottles"])
            self.initial["pour_stream"] = np.asarray(initial_pour["pour_stream"], dtype=np.float32).reshape(bottles, 3)
            self.initial["pour_beads"] = np.asarray(initial_pour["pour_beads"], dtype=np.float32).reshape(
                bottles, -1, 5
            )
        self.start_sim = float(data.time)
        self.start_wall = time.monotonic()
        initial_state = np.empty(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(model, data, initial_state, mujoco.mjtState.mjSTATE_INTEGRATION)
        np.savez_compressed(self.directory / "initial_state.npz", integration_state=initial_state, **self.initial)
        mujoco.mj_saveModel(model, str(self.directory / "model.mjb"), None)
        if render_model is not None:
            set_headlight(render_model, headlight_dict(model))
            mujoco.mj_saveModel(render_model, str(self.directory / "render_model.mjb"), None)
        settings = dict(
            panda=panda_cameras,
            gr1_wrist=gr1_wrist_cameras,
            top_down=top_down_camera,
            human_oblique=human_oblique_camera,
            human_oblique_left=human_oblique_left_camera,
        )
        if robot_cameras:
            settings["robot"] = robot_cameras
        if fixed_cameras:
            settings["fixed"] = fixed_cameras
        if gr1_head_camera is False:
            settings["gr1_head"] = False
        if third_person_camera is False:
            settings["third_person"] = False
        self.poses = partial(camera_poses, **settings)
        camera_names = list(self.poses(model, data))
        self.metadata = {
            "schema_version": 2,
            "status": "preparing",
            "created_utc": created.isoformat(),
            "mujoco_version": mujoco.__version__,
            "rgb_render_model": "render_model.mjb" if render_model is not None else "model.mjb",
            "start_sim_time": self.start_sim,
            "joint_names": [model.joint(i).name for i in range(model.njnt)],
            "joint_qposadr": model.jnt_qposadr.tolist(),
            "joint_dofadr": model.jnt_dofadr.tolist(),
            "joint_types": model.jnt_type.tolist(),
            "actuator_names": [model.actuator(i).name for i in range(model.nu)],
            "actuator_joint_ids": model.actuator_trnid[:, 0].tolist(),
            "body_names": [model.body(i).name for i in range(model.nbody)],
            "initial_state_spec": "mjSTATE_INTEGRATION",
            "quaternion_order": "wxyz",
            "pose_frame": "MuJoCo world (GR1 spawn frame)",
            "units": {"length": "metres", "angle": "radians", "time": "seconds"},
            "command_semantics": "MuJoCo actuator ctrl applied over [sim_time_before, sim_time]",
            "operator_commands": {
                "panda_axes": "normalized SpaceMouse/keyboard HID axes [x, y, z, rx, ry, rz] in [-1, 1] as read",
                "panda_command": "profile-mapped Panda action [dx, dy, dz, drx, dry, drz] in [-1, 1] acted on this "
                "tick; arm mode: rates in the configured frame; base mode: [forward, left, lift, -, -, turn]; "
                "zeros while disarmed, paused or disconnected",
                "panda_mode": "0 arm, 1 base",
                "panda_gripper_goal": "finger opening target in metres (0.04 open, 0 closed); NaN without Panda teleop",
                "panda_armed": "operator input accepted this tick",
                "panda_blocked": "contact guard rejected the command this tick",
                "gr1_base_command": "GR1 base [forward, left, turn, lean] in [-1, 1] acted on this tick",
                "robocasa_units": "spacemouse_action(panda_axes, 'robocasa', 0) gives RoboCasa's OSC action scale",
                "robot_xr_active": "bool[2] (left, right arm): latched to its controller (grip > 0.9) this tick",
                "robot_xr_trigger": "float32[2]: trigger as read, 0 = open .. 1 = closed (0 while the headset is stale)",
                "robot_xr_blocked": "bool[2]: the penetration guard held that arm's IK step this tick",
                "robot_tcp_target": "float64[2, 7]: world TCP target [x, y, z, qw, qx, qy, qz] of each latched arm "
                "(the latched TCP plus the scaled controller motion); NaN while not latched. The commanded joints are "
                "the arm entries of ctrl",
            },
            "camera_frame": "OpenCV: x right, y down, z forward; T_world_camera maps camera to world",
            "camera_fps": camera_fps,
            "image_size": [width, height],
            "camera_renderer": CAMERA_RENDERER_TEXT[render_mode],
            "render_mode": render_mode,
            "cameras_recorded": self.render_live,
            "render_status": "done" if self.render_live else "pending",
            "render_settings": (
                dict(self.quality.to_dict(), renderer=self.quality.name, width=width, height=height)
                if self.render_live
                else None
            ),
            "render_history": [],
            "render_headlight": headlight_dict(model),
            "camera_names": camera_names,
            "camera_definitions": camera_definitions(**settings),
            "panda_cameras": (panda_cameras or PandaCameras()).to_dict(),
            "gr1_wrist_cameras": (gr1_wrist_cameras or Gr1WristCameras()).to_dict(),
            "top_down_camera": None if top_down_camera is False else (top_down_camera or TopDownCamera()).to_dict(),
            "human_oblique_camera": (
                None if human_oblique_camera is False else (human_oblique_camera or HumanObliqueCamera()).to_dict()
            ),
            "human_oblique_left_camera": (
                None
                if human_oblique_left_camera is False
                else (human_oblique_left_camera or HumanObliqueCamera.left()).to_dict()
            ),
            "automatic_success_checked": bool(metadata.get("automatic_success_checked", False)),
            "actor_order": ["human", "robot"],
            "actor_robots": {"human": "GR1", "robot": metadata.get("robot_label") or "Panda"},
            "configuration": metadata,
        }
        if robot_cameras:
            intrinsics = robot_cameras.intrinsics(width, height)
            for name in intrinsics:
                camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
                intrinsics[name]["model_fovy_deg"] = float(model.cam_fovy[camera]) if camera >= 0 else None
            self.metadata["robot_cameras"] = intrinsics
        write_json(self.directory / "manifest.json", self.metadata)
        self.queue = Queue(maxsize=queue_size)
        self.ready, self.done, self.closing = threading.Event(), threading.Event(), threading.Event()
        self.discard_requested = threading.Event()
        self.error = None
        self.result = {"status": "interrupted", "outcome": "unrated", "reason": "process closed"}
        self.camera_count = 0
        self.camera_fps, self.width, self.height, self.cameras = camera_fps, width, height, self.render_live
        self.renderer_factory = renderer_factory
        self.render_model = render_model
        self._visual_cache = {}
        self._render_seconds, self._render_frames = 0.0, 0
        self.thread = threading.Thread(target=self._run, name="episode-writer", daemon=True)
        self.thread.start()

    def submit(self, kind, payload):
        if self.closing.is_set() or self.error or self.done.is_set():
            return False
        try:
            self.queue.put_nowait((kind, payload))
            return True
        except Full:
            self.error = "Recorder queue full; partial episode retained. Reduce camera FPS/resolution."
            self.finish("error", "unrated", self.error)
            return False

    def finish(self, status="saved", outcome="unrated", reason="", notes="", task_result=None):
        if self.done.is_set() or self.discard_requested.is_set():
            return
        self.result = {"status": status, "outcome": outcome, "reason": reason, "notes": notes}
        if task_result is not None:
            self.result.update(task_result)
        if status == "aborted":
            self.discard_requested.set()
        self.closing.set()

    def _run(self):
        renderer = None
        rows = []
        chunks = 0
        written = 0
        events = frames = None
        try:
            if self.render_model is not None:
                model = copy.copy(self.render_model)
            else:
                model = mujoco.MjModel.from_binary_path(str(self.directory / "model.mjb"))
            data = mujoco.MjData(model)
            if self.render_live:
                self.quality.apply(model)
                renderer = self._renderer(model, self.quality)
                renderer = self._check_budget(model, data, renderer)
            events = (self.directory / "events.jsonl").open("w", buffering=1)
            frames = (self.directory / "frames.jsonl").open("w", buffering=1)
            self._images(model, data, renderer, self.initial, -1, self.start_sim, 0.0, frames)
            self.metadata["status"] = "recording"
            write_json(self.directory / "manifest.json", self.metadata)
            self.ready.set()
            while not self.closing.is_set() or not self.queue.empty():
                if self.discard_requested.is_set():
                    break
                try:
                    kind, payload = self.queue.get(timeout=0.05)
                except Empty:
                    continue
                if kind == "event":
                    events.write(json.dumps(payload, allow_nan=False) + "\n")
                else:
                    row, capture = payload
                    rows.append(row)
                    if capture:
                        self._images(
                            model,
                            data,
                            renderer,
                            row,
                            int(row["sample_index"]),
                            float(row["sim_time"]),
                            float(row["wall_elapsed"]),
                            frames,
                        )
                    if len(rows) >= 200:
                        self._chunk(rows, chunks)
                        written += len(rows)
                        chunks += 1
                        rows.clear()
            if rows and not self.discard_requested.is_set():
                self._chunk(rows, chunks)
                written += len(rows)
                chunks += 1
                rows.clear()
        except BaseException as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            if rows and not self.discard_requested.is_set():
                try:
                    self._chunk(rows, chunks)
                    written += len(rows)
                    chunks += 1
                except Exception:
                    pass
        finally:
            for handle in (events, frames):
                if handle is not None:
                    handle.close()
            if renderer is not None:
                try:
                    renderer.close()
                except Exception as exc:
                    self.error = self.error or str(exc)
            self.metadata.update(self.result)
            self.metadata.update(samples=written, chunks=chunks, camera_frames=self.camera_count, error=self.error)
            if self._render_frames:
                self.metadata["render_ms_per_frame"] = round(1000 * self._render_seconds / self._render_frames, 2)
            if self.error:
                self.metadata["status"] = "error"
            try:
                if self.discard_requested.is_set():
                    shutil.rmtree(self.directory)
                    self.error = None
                    self.metadata.update(status="aborted", error=None)
                    while not self.queue.empty():
                        self.queue.get_nowait()
                else:
                    write_json(self.directory / "manifest.json", self.metadata)
                    suffix = notes_folder_suffix(self.metadata.get("notes", ""))
                    if self.metadata["status"] == "saved" and suffix:
                        timestamp, episode_id = self.directory.name.rsplit("_", 1)
                        destination = self.directory.with_name(f"{timestamp}_{suffix}_{episode_id}")
                        if destination.exists():
                            raise FileExistsError(f"Episode destination already exists: {destination}")
                        self.directory.rename(destination)
                        self.directory = destination
                    if self.metadata["status"] == "saved" and "hri_task" in self.metadata["configuration"]:
                        self._save_timeline()
            except Exception as exc:
                operation = "discard aborted episode" if self.discard_requested.is_set() else "finalize manifest"
                self.error = f"Could not {operation}: {exc}"
                self.metadata["status"] = "error"
                self.metadata["error"] = self.error
                if self.directory.is_dir():
                    try:
                        write_json(self.directory / "manifest.json", self.metadata)
                    except Exception:
                        pass
            finally:
                self.done.set()

    def _save_timeline(self):
        """Create the JPEG timeline after saving; a chart failure must not invalidate recorded data."""
        try:
            from cooke.runtime.episode_timeline import visualize

            visualize(self.directory, self.directory / "visualizations", jpg_only=True)
            self.metadata["timeline_jpg"] = "visualizations/timeline.jpg"
        except Exception as exc:
            self.metadata["timeline_error"] = f"{type(exc).__name__}: {exc}"
            logging.getLogger(__name__).warning("Episode saved, but timeline generation failed: %s", exc)
        try:
            write_json(self.directory / "manifest.json", self.metadata)
        except OSError as exc:
            logging.getLogger(__name__).warning("Could not record timeline result in manifest: %s", exc)

    def _chunk(self, rows, index):
        folder = self.directory / "states"
        folder.mkdir(exist_ok=True)
        path = folder / f"{index:06d}.npz"
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **{key: np.stack([row[key] for row in rows]) for key in rows[0]})
        temporary.replace(path)

    def _renderer(self, model, quality):
        if self.renderer_factory is not None:
            return self.renderer_factory(model, self.width, self.height)
        from cooke.runtime.episode_cameras import EpisodeCameras

        return EpisodeCameras(model, self.width, self.height, poses=self.poses, supersample=quality.supersample)

    def _frame_seconds(self, model, data, renderer):
        """Median wall time of one camera frame (every camera, PNG encoding included) on the initial state."""
        import cv2

        config = self.metadata["configuration"]
        render_sample(model, data, renderer, self.initial, config, self._visual_cache, self.start_sim)
        times = []
        for _ in range(3):
            begin = time.perf_counter()
            images, _ = render_sample(model, data, renderer, self.initial, config, self._visual_cache, self.start_sim)
            times.append(time.perf_counter() - begin)
        begin = time.perf_counter()
        for rgb in images.values():
            cv2.imencode(".png", rgb[:, :, ::-1])
        return float(np.median(times)) + time.perf_counter() - begin

    def _check_budget(self, model, data, renderer):
        """Start-time frame budget: a camera frame must take under BUDGET_SHARE of the camera period, or the queue
        fills during recording. Over it, HQ drops its supersampling (recorded in render_settings["degraded"]); still
        over, the manifest keeps a render_warning (a full queue remains the hard stop)."""
        if self.renderer_factory is not None:
            return renderer
        budget = 1.0 / self.camera_fps
        settings = self.metadata["render_settings"]
        settings["budget_ms"] = round(1000 * budget, 2)
        seconds = self._frame_seconds(model, data, renderer)
        settings["start_ms_per_frame"] = round(1000 * seconds, 2)
        if seconds > BUDGET_SHARE * budget and self.quality.supersample > 1:
            renderer.close()
            degraded = with_supersample(self.quality, 1)
            renderer = self._renderer(model, degraded)
            settings["degraded"] = {
                "supersample": self.quality.supersample,
                "ms_per_frame": round(1000 * seconds, 2),
                "reason": f"over {BUDGET_SHARE:.0%} of the {1000 * budget:.0f} ms camera period",
            }
            logging.getLogger(__name__).warning(
                "%s: %.0f ms per camera frame is over %.0f%% of the %.0f ms period at %g fps; recording without "
                "supersampling. Record with --record-render states and render with render_episode.py for full HQ.",
                self.quality.name,
                1000 * seconds,
                100 * BUDGET_SHARE,
                1000 * budget,
                self.camera_fps,
            )
            self.quality = degraded
            settings["supersample"] = 1
            seconds = self._frame_seconds(model, data, renderer)
            settings["start_ms_per_frame"] = round(1000 * seconds, 2)
        if seconds > BUDGET_SHARE * budget:
            self.metadata["render_warning"] = (
                f"{1000 * seconds:.0f} ms per camera frame at start, over {BUDGET_SHARE:.0%} of the "
                f"{1000 * budget:.0f} ms period; lower --record-camera-fps or record with --record-render states"
            )
        return renderer

    def _images(self, model, data, renderer, state, sample_index, sim_time, wall_elapsed, frames):
        """One scheduled camera frame: rendered live, or (states/isaac) its calibration only, without EGL."""
        begin = time.perf_counter()
        if renderer is not None:
            images, calibration = render_sample(
                model, data, renderer, state, self.metadata["configuration"], self._visual_cache, sim_time
            )
        else:
            load_recorded_state(model, data, state, sim_time)
            images, calibration = {}, calibrations(self.poses(model, data), self.width, self.height)
        write_frame(
            self.directory, frames, self.camera_count, sample_index, sim_time, wall_elapsed, images, calibration
        )
        if renderer is not None:
            self._render_seconds += time.perf_counter() - begin
            self._render_frames += 1
        self.camera_count += 1
