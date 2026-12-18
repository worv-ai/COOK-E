"""A foundation model drives the kitchen's fixed dual ARX X5 / I2RT YAM (``--robot-control model``).

A model through OpenRouter (model_robot_providers: GPT-6 Astra with explicit prompt caching, Gemini, Claude) or a
free scripted stand-in uses the ``move_eef`` interface (model_robot_eef.py: absolute grasp-point targets per arm in RoboDojo's
world placed on the rig). robot_contract.py generates runtime instructions and model_robot_exec.py executes each
call with the IK planner and shared motion timing/guards. The human (GR1)
runs on its own (director / clips, the Qwen human, or a person in the headset).

Plug-in: ``controller.panda_teleop`` (the robot slot; the RobotXrTeleop surface: ``update(targets)``,
``attach_viewer``, ``reset``, ``close``, ``record``, ``mode`` / ``enabled`` / ``axes`` / ``command`` / ``armed`` /
``blocked`` / ``gripper_goal``). One decision cycle, as RoboDojo's model_policy_x5.ModelX5:

    arms idle -> observation on the control thread (state block of the measured arms, the previous target's arrival
    check, how the motion ended if not normally) + a state snapshot
    -> worker thread (one, daemon; its own EGL context and render-model copy): render cam_head, cam_left_wrist,
       cam_right_wrist (+ cam_corner_left with ``human_camera``) at 640 x 480, JPEG 85; append the turn to the
       append-only Conversation; render a CachedPrompt; provider.decide -> act
    -> when due (``timing``), on the control thread: parse, plan, refuse (asked again at once on the same observation)
       or play; the episode's call/time limits end the run. The scripted stand-in also has an internal stop signal.

Timing (RoboDojo model_policy.TIMING_MODES, the same ``due`` rule): ``free`` (the world waits while the model thinks:
the control loop blocks on the answer; the RoboDojo X5 runs and the headless runner's default), ``charged`` (the
world keeps moving; the answer takes effect at sim time t_issue + the model's latency, never earlier; the live
default, as the Qwen human), ``fixed`` (at t_issue + a fixed latency; the world waits for a later answer).

Inputs (``--robot-model-render``): ``mujoco`` (the only renderer) renders the views as above.

Runs: each recording is one run (a new conversation) when the launch records episodes (``require_recording``),
written to ``<results root>/<run id>/`` (RoboDojo's layout, docs/kitchen_model_robot.md):
``model_policy/layout_<n>/`` {trace.jsonl, prompts.jsonl, summary.json, instructions.txt, tool_schema.json, frames/,
inputs/, requests/} and ``layout_<n>_episode.json``. The results root defaults to
``logs/kitchen_models/<robot>/<scenario>/<provider>_<tag>`` (:func:`results_root`); the run id is
``$ROBOT_MODEL_RUN_ID`` (the headless runner sets it) or the recording's start time.
"""

from __future__ import annotations

from concurrent.futures import Future
import copy
from datetime import datetime
import io
import json
import math
from cooke.runtime.run_schedule import next_periodic
import os
from pathlib import Path
import threading
import time
import traceback

import numpy as np

from cooke.robot import eef_interface as ex
from cooke.robot import model_robot_eef as me
from cooke.runtime import talk_channel
from cooke.runtime import replay_source
from cooke.robot.kitchen_robots import robot_spec
from cooke.robot.model_robot_exec import EefExecutor
from cooke.robot.model_robot_providers import (
    CACHE_GUARD_AFTER_MOVE,
    CACHE_GUARD_CALLS,
    CACHE_GUARD_GAP_S,
    CACHE_GUARD_MIN_INPUT,
    CACHE_GUARD_SHARE,
    CACHE_GUARD_STREAK,
    CACHE_GUARDED,
    DEFAULT_MAX_COST_USD,
    PAID_OPENROUTER,
    PROVIDERS,
    TOKEN_KEYS,
    check_provider,
    make_provider,
)

TIMING_MODES = ("charged", "free", "fixed")
RETRY_SECONDS = 2.0
MAX_ERROR_STREAK = 3
ROBOT_LIMITS = ("provider_error", "spend_cap", "plan_limit", "policy_output_error")
IMAGE_SIZE = (640, 480)
JPEG_QUALITY = 85
RESULTS_ROOT = Path("logs/kitchen_models")
RUN_ID_ENV = "ROBOT_MODEL_RUN_ID"
PANEL_TITLE = "Robot model"


class ActionServiceError(RuntimeError):
    """An unavailable action service aborts the episode before another policy call."""


def _jpeg(rgb, max_bytes=0) -> bytes:
    from PIL import Image

    image = Image.fromarray(np.asarray(rgb, np.uint8))
    if image.size != IMAGE_SIZE:
        image = image.resize(IMAGE_SIZE)

    def encode(quality):
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=quality)
        return buffer.getvalue()

    encoded = encode(JPEG_QUALITY)
    if not max_bytes or len(encoded) <= max_bytes:
        return encoded
    smallest = encode(1)
    if len(smallest) > max_bytes:
        raise ValueError(f"Camera JPEG cannot fit {max_bytes} bytes at {IMAGE_SIZE}; increase image_max_bytes")
    low, high, best = 2, JPEG_QUALITY - 1, smallest
    while low <= high:
        quality = (low + high) // 2
        encoded = encode(quality)
        if len(encoded) <= max_bytes:
            best, low = encoded, quality + 1
        else:
            high = quality - 1
    return best


def due(pending: dict, t: float, timing) -> bool:
    """Whether a pending decision takes effect at sim time ``t`` (RoboDojo model_policy.due; joins the worker when the
    world must wait)."""
    mode, latency = timing
    job = pending["thread"]
    if mode == "free":
        job.join()
        return True
    if mode == "fixed":
        if t < pending["t_issue"] + latency:
            return False
        job.join()
        return True
    if job.is_alive():
        ahead = (t - pending["t_issue"]) - (time.time() - pending["wall_issue"])
        if ahead < 0:
            return False
        job.join()
    return t >= pending["t_issue"] + pending["latency"] + pending.get("charge_s", 0.0)


class _Job:
    """A worker Future seen as the thread ``due`` expects."""

    def __init__(self, future):
        self.future = future

    def is_alive(self) -> bool:
        return not self.future.done()

    def join(self) -> None:
        self.future.exception()


class SyncWorker:
    """The robot's calls run in the control loop: ``submit`` runs the job at once and returns a finished Future.
    Everything the job raises, BaseException included (Cleanup's StopRun from a signal), is kept by the Future, so the
    runner sees it where it reads the answer. Shared by the Canape and Cleanup H-R runners (one copy for
    both). hybrid_run.SyncWorker is a different class: it keeps only Exception."""

    def submit(self, fn, *args, **kwargs):
        future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except BaseException as exc:  # noqa: BLE001
            future.set_exception(exc)
        return future


def results_tag(
    provider, timing="free", human="director", human_camera=False, arm="real", finger="real", effort=None,
    render="mujoco", render_look="classic", render_light_seed=None,
) -> str:  # fmt: skip
    """``<provider>_<tag>`` folder name: who (with its effort), interface, timing, the human, then the non-default
    options."""
    tag = f"{provider}_{me.who(provider, effort)}_eef_abs_{timing}_human-{human}"
    if human_camera:
        tag += "_humancam"
    if arm != "real":
        tag += f"_arm-{arm}"
    if finger != "real":
        tag += f"_finger-{finger}"
    if render != "mujoco":
        raise ValueError(f"--robot-model-render must be mujoco, not {render!r}")
    return tag


def scenario_name(scenario) -> str:
    text = str(scenario or "none")
    return Path(text).stem if text.endswith((".yaml", ".yml")) else text


def results_root(robot, scenario, provider, **tag) -> Path:
    """logs/kitchen_models/<robot>/<scenario>/<provider>_<tag> (robot first, as RoboDojo's eval_result)."""
    return RESULTS_ROOT / robot / scenario_name(scenario) / results_tag(provider, **tag)


def layout_id(kitchen_layout) -> int:
    """The kitchen file's ``hri`` ``id`` (RoboDojo's ``layout_<n>`` folders: 68 for configs/kitchens/table.yaml), 0 when
    there is none."""
    if not kitchen_layout:
        return 0
    from cooke.kitchen.hri_kitchen import kitchen_metadata
    from cooke.kitchen.scene_layout import kitchen_file

    path = kitchen_file(kitchen_layout)
    if not path.is_file():
        return 0
    return int(kitchen_metadata(path).get("id", 0))


def robodojo_table_z(kitchen_layout, model=None) -> float | None:
    """The task frame's table height on a layout that reproduces a RoboDojo table: one whose rig stands at RoboDojo's
    own dual-arm base line, (0, -0.45) facing +y in the kitchen frame (the table kitchen: the kitchen frame is RoboDojo's world),
    is placed in RoboDojo's world as it is (``robot_rig_pose`` z: 0.95, RoboDojo's raised collab table), not at the
    benchmark's 0.765. None for any other layout (the kitchen rigs keep 0.765). With the built ``model``: the rig's
    height above the kitchen floor in it (the same 0.95 unless the scenario rebuilt the table with another top,
    ``kitchen.counter_tops`` ``top``, hri_kitchen.apply_counter_sizes)."""
    import yaml

    path = Path(str(kitchen_layout or ""))
    if not path.is_file() or path.suffix != ".yaml":
        return None
    try:
        document = yaml.safe_load(path.read_text())
        pose = document["hri"].get("robot_rig_pose")
    except (OSError, ValueError, yaml.YAMLError, KeyError, TypeError, AttributeError):
        return None
    if not pose or len(pose) < 4:
        return None
    if (
        np.allclose(pose[:2], [0.0, -0.45], atol=1e-6)
        and abs(math.remainder(pose[3] - math.pi / 2, 2 * math.pi)) < 1e-6
    ):
        import mujoco

        rig = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot_rig") if model is not None else -1
        kitchen = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hri_kitchen") if model is not None else -1
        if rig >= 0 and kitchen >= 0:
            return round(float(model.body_pos[rig, 2] - model.body_pos[kitchen, 2]), 6)
        return float(pose[2])
    return None


def model_robot_options(robot, robot_control, *, provider, timing, latency=None, max_calls=ex.MAX_LLM_CALLS,
                        max_cost_usd=DEFAULT_MAX_COST_USD, render="mujoco", render_look="classic",
                        render_light_seed=None) -> None:  # fmt: skip
    """Check a --robot-control model launch before any service starts (ValueError for a conflict)."""
    if robot_control != "model":
        return
    me.check_robot(robot)
    if timing not in TIMING_MODES:
        raise ValueError(f"--robot-model-timing must be one of {', '.join(TIMING_MODES)}, not {timing!r}")
    if timing == "fixed" and not (latency is not None and math.isfinite(latency) and latency >= 0):
        raise ValueError("--robot-model-timing fixed needs --robot-model-latency S (seconds, >= 0)")
    if not (isinstance(max_calls, int) and max_calls > 0):
        raise ValueError("--robot-model-max-calls must be a positive integer")
    if not (math.isfinite(max_cost_usd) and max_cost_usd >= 0):
        raise ValueError("--robot-model-max-cost-usd must be finite and nonnegative (0 disables the cap)")
    check_provider(provider)
    if render != "mujoco":
        raise ValueError(f"--robot-model-render must be mujoco, not {render!r}")


class RobotCameras:
    """The robot's views, rendered on the worker thread from a state snapshot (as qwen_bridge.HumanCameras): its own
    EGL context, its own copy of the render model. ``human_camera`` adds cam_corner_left (robot.eef_interface.HUMAN_CAMERA_VIEW
    in the task frame, z above the worktop)."""

    def __init__(self, controller, render_model, robot, frame: me.TaskFrame, human_camera=False):
        from cooke.runtime.episode_cameras import ModelCameras

        self.controller, self.model, self.robot = controller, render_model, robot
        self.names = tuple(me.CAMERAS) + ((me.HUMAN_CAMERA,) if human_camera else ())
        self.model_cameras = ModelCameras.for_robot(robot)
        self.fixed = {}
        if human_camera:
            view = ex.HUMAN_CAMERA_VIEW
            eye = frame.world_point(np.add(view["eye"], [0, 0, frame.table_z]))
            target = frame.world_point(np.add(view["target"], [0, 0, frame.table_z]))
            forward = (target - eye) / np.linalg.norm(target - eye)
            right = np.cross(forward, [0.0, 0.0, 1.0])
            up = np.cross(right / np.linalg.norm(right), forward)
            w, h = IMAGE_SIZE
            fovy = math.degrees(2 * math.atan(math.tan(math.radians(view["fov"]) / 2) * h / w))
            self.fixed[me.HUMAN_CAMERA] = (eye, forward, up, fovy)
        pouring, fixtures = getattr(controller, "pouring", None), getattr(controller, "fixtures", None)
        self.metadata = {}
        visual = getattr(pouring, "visual_metadata", lambda: None)() if pouring is not None else None
        if visual is not None:
            self.metadata["pour_visual"] = visual
        if fixtures is not None:
            self.metadata["fixture_visual"] = fixtures.visual_metadata()
        self.renderer = self.data = None
        self.cache: dict = {}

    def poses(self, model, data) -> dict:
        poses = self.model_cameras.poses(model, data)
        poses.update(self.fixed)
        return {name: poses[name] for name in self.names if name in poses}

    def snapshot(self) -> dict:
        from cooke.runtime.episode_recorder import snapshot

        data = self.controller.mj_data
        row = snapshot(data)
        row["sim_time"] = float(data.time)
        pouring = getattr(self.controller, "pouring", None)
        if pouring is not None and hasattr(pouring, "record_visual"):
            row.update(pouring.record_visual())
        fixtures = getattr(self.controller, "fixtures", None)
        if fixtures is not None:
            row["fixtures"] = fixtures.record()
        return row

    def render(self, row) -> dict:
        import mujoco

        from cooke.runtime.episode_cameras import EpisodeCameras
        from cooke.runtime.episode_render import render_sample

        if self.renderer is None:
            self.data = mujoco.MjData(self.model)
            self.renderer = EpisodeCameras(self.model, *IMAGE_SIZE, poses=self.poses, names=set(self.names))
        self.renderer.gl.make_current()
        images, _ = render_sample(self.model, self.data, self.renderer, row, self.metadata, self.cache)
        if any(float(np.asarray(images[name]).mean()) <= 2.0 for name in images):
            images, _ = render_sample(self.model, self.data, self.renderer, row, self.metadata, self.cache)
        return images

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


class _Run:
    """One episode's conversation, logs and budgets."""

    def __init__(self, folder: Path, layout: int, goal: str, t0: float):
        self.dir = folder
        self.log_dir = folder / "model_policy" / f"layout_{layout}"
        for sub in ("frames", "inputs", "requests"):
            (self.log_dir / sub).mkdir(parents=True, exist_ok=True)
        self.trace = (self.log_dir / "trace.jsonl").open("w")
        self.prompts = (self.log_dir / "prompts.jsonl").open("w")
        self.goal, self.t0 = goal, float(t0)
        self.conversation = ex.Conversation(goal)
        self.calls, self.gave_up, self.reask, self.stopped = 0, False, False, None
        self.error_streak = 0
        self.pending = None
        self.retry_at = float(t0)
        self.history, self.decisions = [], []
        self.cache_breakpoint = None
        self.blocks_sent = 0
        self.last_targets: dict = {}
        self.generation = 0
        self.wall0 = time.time()
        self.human_label, self.human_tasks = None, []
        self.freeze_s = 0.0
        self.plan_s = 0.0
        self.heard = 0
        self.cache_low, self.last_answer_wall, self.cache_checks = 0, None, []
        self.window_hidden, self.window_moved_at = 0, None

    @property
    def finished(self) -> bool:
        return self.gave_up or self.stopped is not None

    def write(self, handle, row: dict) -> None:
        handle.write(json.dumps(row, default=_json_default) + "\n")
        handle.flush()


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return str(value)


def robot_graspable_bodies(model, prefix: str) -> tuple:
    """The robot's ``graspable_bodies``: every free top-level body (one joint) whose name starts with ``prefix`` (the
    scene's object prefix), in body order. One copy for the four H-R runners."""
    return tuple(model.body(b).name for b in range(model.nbody) if model.body_parentid[b] == 0
                 and (model.body(b).name or "").startswith(prefix) and model.body_jntnum[b] == 1)  # fmt: skip


def history_settings(source) -> dict:
    """The provider's history rule (model_robot_providers.HISTORY_KEYS) from a run's settings, an argparse namespace
    or a dict with the experiment's keys robot_image_window, robot_text_window, robot_text_trim, robot_reasoning_trim
    (configs/benchmark/settings.yaml robot.*; a key the experiment does not set: no window, no trim)."""
    get = source.get if isinstance(source, dict) else (lambda key: getattr(source, key, None))
    return dict(image_window=get("robot_image_window"), text_window=get("robot_text_window"),
                text_trim=bool(get("robot_text_trim")), reasoning_trim=bool(get("robot_reasoning_trim")))


def robot_limit(run, max_calls: int) -> str | None:
    """Why the robot stops for good while the human carries on: its call limit, a spending limit or a model failure."""
    if run is None:
        return None
    if run.calls >= max_calls:
        return "call_cap"
    return run.stopped if run.stopped in ROBOT_LIMITS else None


class ModelRobotControl:
    """The model-driven dual-arm robot (module docstring)."""

    input_name = "model"

    def __init__(
        self,
        controller,
        robot: str,
        provider_name: str,
        *,
        finger=None,
        arm=None,
        graspable_bodies=(),
        render_model=None,
        root: Path | None = None,
        scenario=None,
        kitchen_layout=None,
        timing=("charged", None),
        max_calls: int = ex.MAX_LLM_CALLS,
        max_cost_usd: float = DEFAULT_MAX_COST_USD,
        infra_retries: int = 0,
        human_camera: bool = False,
        goal: str | None = None,
        require_recording: bool = True,
        settings: dict | None = None,
        provider=None,
        worker=None,
        cameras=None,
        standin=None,
        replan_s: float = 0.0,
        image_max_bytes: int = 0,
        effort: str | None = None,
        render: str = "mujoco",
        render_look: str = "classic",
        render_light_seed: int | None = None,
        turn_instruction: str | None = None,
        history: tuple[int, int] | None = None,
        image_turns: int = ex.IMAGE_HORIZON,
        idle_hold_s: float = 0.0,
        cache_guard: bool = False,
        cache_guard_enabled: bool = True,
        provider_history: dict | None = None,
        api_model: str | None = None,
    ):
        """``turn_instruction``: the ``Instruction:`` line of every observation's state block (None: the goal itself,
        as before), so a long goal (the Kitchen Cleanup's household rules with the language channel off) is read once,
        in the conversation's cached goal block, not repeated each turn. ``history``: (window, step) of the
        conversation's turns sent each call (ex.history_window; None: all of them, as before). ``image_turns``: the
        latest observation turns whose camera images are sent (ex.IMAGE_HORIZON, as before).

        Opt-ins of the Kitchen Cleanup H-R runner (defaults keep the shared behaviour): ``idle_hold_s`` > 0 makes an
        all-null turn while idle, and a no-op move, hold the arms that long before the next call (0: asked again at
        once, the run schedule sets the cadence). ``cache_guard``: stop a paid run whose calls stop reading from cache
        (``_cache_guard``; cache_guard_enabled=False keeps it recorded only). The shared runners never stop on cache reads."""
        import mujoco

        me.check_robot(robot)
        self.controller, self.robot, self.provider_name = controller, robot, provider_name
        self.model, self.data = controller.mj_model, controller.mj_data
        self.spec = robot_spec(robot)
        mujoco.mj_forward(self.model, self.data)
        self.executor = EefExecutor(
            self.model,
            self.data,
            robot,
            finger=finger,
            arm=arm,
            graspable_bodies=graspable_bodies,
        )
        self.robot_bodies = frozenset(
            self.model.body(i).name for i in np.flatnonzero(self.executor.tracker.body_arm >= 0)
        )
        table_z = robodojo_table_z(kitchen_layout, self.model)
        self.frame = me.TaskFrame.from_data(self.model, self.data, table_z=me.TABLE_Z if table_z is None else table_z)
        self.mounts = me.mount_poses(self.frame, self.model, self.data, robot)
        self.limits = me.bounds(self.mounts, self.frame.table_z)
        self.human_camera = bool(human_camera)
        if type(image_max_bytes) is not int or image_max_bytes < 0 or 0 < image_max_bytes < 1024:
            raise ValueError("image_max_bytes must be zero or an integer of at least 1024 bytes")
        self.image_max_bytes = image_max_bytes
        self.replan_s = max(0.0, float(replan_s))
        self.max_calls = int(max_calls)
        self.stated_calls = self.max_calls
        self.talk = talk_channel.enabled()
        self.policy_instructions = (
            "Work with the person to complete the task efficiently while reducing their hands-on work. "
            "Check measured arrival before assuming a motion succeeded. After a refusal, revise the failed arm target. "
            "Separate translation from orientation changes when a combined movement fails."
        )
        self.schema = me.act_schema(self.limits)
        if self.talk:
            self.schema = talk_channel.extend_schema(self.schema)
        self.cameras = tuple(me.CAMERAS) + ((me.HUMAN_CAMERA,) if self.human_camera else ())
        self.request_enabled = True
        self.defer_application = False
        self.wake_reason = None
        self.usage_log = None
        self.on_applied = None
        self.timing = tuple(timing)
        self.max_cost_usd = float(max_cost_usd)
        self.infra_retries = int(infra_retries)
        self.goal_override, self.require_recording = goal, bool(require_recording)
        self.turn_instruction = turn_instruction
        self.history = None if history is None else (int(history[0]), int(history[1]))
        self.image_turns = int(image_turns)
        self.idle_hold_s = max(0.0, float(idle_hold_s))
        self.cache_guard = bool(cache_guard)
        self.cache_guard_enabled = bool(cache_guard_enabled)
        self.provider_history, self.api_model = dict(provider_history or {}), api_model
        self.scenario, self.kitchen_layout = scenario, kitchen_layout
        self.layout = layout_id(kitchen_layout)
        self.root = Path(root) if root is not None else results_root(robot, scenario, provider_name)
        self.settings = dict(settings or {})
        self._provider, self.standin_spec = provider, standin
        self.effort = effort if provider_name in me.DEFAULT_EFFORT else None
        self.provider = None
        if worker is None:
            from cooke.robot.daemon_worker import DaemonWorker

            worker = DaemonWorker("robot-model")
        self.worker = worker
        if render != "mujoco":
            raise ValueError(f"--robot-model-render must be mujoco, not {render!r}")
        if cameras is None:
            cameras = RobotCameras(
                controller, copy.deepcopy(render_model or self.model), robot, self.frame, human_camera
            )
        self.render = cameras
        from .robot_contract import geometry

        self.interface_geometry = geometry(self)
        self.charge_render = bool(getattr(cameras, "charge_render", False))
        self.run: _Run | None = None
        self.runs: list[dict] = []
        self.paused = False
        self.lock = threading.Lock()
        self.status, self.status_gui = "Waiting for a recording to start.", None
        self.events: list[str] = []
        self.mode, self.enabled = "arm", True
        self.axes, self.command = np.zeros(6), np.zeros(6)
        self.armed = self.blocked = False
        self.gripper_goal = math.nan
        print(
            f"{self.spec.label} model control: --robot-model {provider_name} (timing {self.timing[0]}, at most "
            f"{self.max_calls} calls"
            + (f", spend cap ${self.max_cost_usd:g}" if provider_name in PAID_OPENROUTER else "")
            + f"); results under {self.root}/<run>/.",
            flush=True,
        )  # fmt: skip

    @property
    def instructions(self):
        """The runtime contract always accompanies the selected policy instructions."""
        from .robot_contract import instructions

        return instructions(self) + "\n\nPOLICY INSTRUCTIONS\n" + self.policy_instructions

    def warm_up(self):
        """Create the renderer (EGL context, textures) on the worker now, not at the first decision."""
        return self.worker.submit(self.render.render, self.render.snapshot())

    @property
    def finished(self) -> bool:
        """The current run ended on the model's side (give_up, call budget, spend cap, cache guard, plan limit)."""
        run = self.run
        return run is not None and run.pending is None and not self.executor.busy and (
            run.finished or run.calls >= self.max_calls
        )  # fmt: skip

    def _recording(self) -> bool:
        episodes = getattr(self.controller, "episodes", None)
        if not self.require_recording or episodes is None:
            return True
        return bool(getattr(episodes, "recording", False))

    def _timeline(self):
        episodes = getattr(self.controller, "episodes", None)
        return getattr(episodes, "timeline", None) if episodes is not None else None

    def _start_run(self, now: float) -> None:
        run_id = os.environ.get(RUN_ID_ENV) or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        folder = self.root / run_id
        if self.runs and os.environ.get(RUN_ID_ENV):
            folder = self.root / f"{run_id}_{len(self.runs) + 1}"
        goal = self.goal_override or me.kitchen_goal(self._timeline())
        self.provider = self._provider or make_provider(
            self.provider_name,
            folder / "model_policy" / f"layout_{self.layout}" / "inputs",
            max_cost_usd=self.max_cost_usd,
            **(self.standin_spec or {}),
            **({"effort": self.effort} if self.effort else {}),
            **self.provider_history,
            api_model=self.api_model,
        )
        if self._provider is not None and hasattr(self._provider, "inputs_dir"):
            self._provider.inputs_dir = folder / "model_policy" / f"layout_{self.layout}" / "inputs"
        self.provider.tool_description = me.ACT_DESCRIPTION + (talk_channel.ACT_SUFFIX if self.talk else "")
        self.executor.resync()
        self.run = _Run(folder, self.layout, goal, now)
        if self.talk and self.runs:
            self.run.heard = len(talk_channel.channel().lines)
        if hasattr(self.render, "start_run"):
            self.render.start_run(self.run.log_dir)
        if hasattr(self.provider, "requests_dir"):
            self.provider.requests_dir = self.run.log_dir / "requests"
        (self.run.log_dir / "instructions.txt").write_text(self.instructions)
        (self.run.log_dir / "policy.txt").write_text(self.policy_instructions)
        (self.run.log_dir / "interface.json").write_text(json.dumps(self.interface_geometry, indent=2))
        (self.run.log_dir / "tool_schema.json").write_text(json.dumps(self.schema, indent=1))
        episode = dict(
            run_id=folder.name,
            started=datetime.now().isoformat(timespec="seconds"),
            robot=self.robot,
            robot_label=self.spec.label,
            scenario=str(self.scenario),
            kitchen_layout=str(self.kitchen_layout),
            layout=self.layout,
            provider=self.provider_name,
            provider_metadata=getattr(self.provider, "metadata", {}),
            mode="eef_abs",
            planner=self.executor.planner_name,
            timing=list(self.timing),
            max_llm_calls=self.max_calls,
            stated_llm_calls=self.stated_calls,
            max_cost_usd=(self.max_cost_usd if self.provider_name in PAID_OPENROUTER else None),
            goal=goal,
            **({"turn_instruction": self.turn_instruction} if self.turn_instruction else {}),
            cameras=list(self.cameras),
            image_size=list(IMAGE_SIZE),
            image_encoding=dict(format="JPEG", max_quality=JPEG_QUALITY, max_bytes=self.image_max_bytes),
            frame=dict(
                description="RoboDojo world placed on the rig: p = Rz(90 deg) p_rig + (0, -0.45, "
                f"{self.frame.table_z:.3f})",
                rig_world_pos=self.frame.rig_pos.tolist(),
                rig_world_rot=self.frame.rig_rot.tolist(),
                table_z=self.frame.table_z,
            ),
            mounts={side: np.asarray(pose).tolist() for side, pose in self.mounts.items()},
            limits={k: list(v) for k, v in self.limits.items()},
            deviations=me.deviations(self.robot, self.human_camera, self.frame.table_z),
            source=me.SOURCE,
            settings=self.settings,
        )
        (folder / f"layout_{self.layout}_episode.json").write_text(json.dumps(episode, indent=1, default=_json_default))
        self._set_status(f"Run {folder.name} started: asking {self.provider_name}.")
        print(f"  Robot model: run {folder} ({self.provider_name}, timing {self.timing[0]})", flush=True)

    def _end_run(self, success=None, reason: str = "recording stopped") -> dict | None:
        run = self.run
        if run is None:
            return None
        run.generation += 1
        summary = self.summary(success)
        summary["ended"] = reason
        (run.log_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=_json_default))
        if hasattr(self.render, "end_run"):
            self.render.end_run()
        run.trace.close()
        run.prompts.close()
        self.runs.append(dict(dir=str(run.dir), **{k: summary[k] for k in ("decisions", "llm_calls", "cost")}))
        self.run = None
        self.executor.resync()
        self._set_status(f"Run ended ({reason}); waiting for a recording to start.")
        return summary

    def finish(self, success=None, reason: str = "harness") -> dict | None:
        """End the current run now (the headless runner, before saving the episode; no new run starts until the
        recording stops); returns its summary."""
        with self.lock:
            self._idle_until_stop = True
            return self._end_run(success, reason)

    def update(self, targets: dict) -> None:
        now = float(self.data.time)
        with self.lock:
            try:
                recording = self._recording()
                if not recording:
                    self._idle_until_stop = False
                if recording and self.run is None and not getattr(self, "_idle_until_stop", False):
                    self._start_run(now)
                elif not recording and self.run is not None:
                    self._end_run(None, "recording stopped")
                self._step(targets, now)
            except ActionServiceError as exc:
                if self.run is not None:
                    self.run.stopped = "vla_service_error"
                    (self.run.log_dir / "vla_service_error.json").write_text(json.dumps({"error": str(exc)}))
                raise
            except Exception as exc:
                self.fatal_error = f"{type(exc).__name__}: {exc}"[:300]
                if self.run is not None:
                    self.run.stopped = "harness_error"
                    self._result(now, "harness_error", self.fatal_error)
                self.executor.resync()
                self.executor.update(targets, now)
                if not getattr(self, "_traced", False):
                    self._traced = True
                    traceback.print_exc()
        self.blocked = bool(self.executor.tracker.blocked)
        self.armed = self.run is not None and not self.paused

    def _step(self, targets: dict, now: float) -> None:
        outcome = self.executor.update(targets, now)
        run = self.run
        if run is None:
            return
        timeline = self._timeline()
        label = (getattr(timeline, "current", None) or {}).get("human") if timeline is not None else None
        if label != run.human_label:
            run.human_label = label
            if label in (getattr(timeline, "annotation_ids", None) or ()):
                source = (getattr(timeline, "label_source", None) or {}).get("human")
                run.human_tasks.append(dict(t=round(now - run.t0, 2), task=label, source=source))
        if outcome is not None:
            row = dict(kind="execution", t=round(now - run.t0, 3), outcome={k: list(v) for k, v in outcome.items()})
            run.write(run.trace, row)
        if self.paused or (self.executor.busy and not self.replan_s and not self.wake_reason and run.pending is None):
            return
        if run.pending is None and self.request_enabled:
            if run.calls >= self.max_calls and not run.finished:
                run.stopped = "call_cap"
            if run.finished or run.calls >= self.max_calls:
                self._set_status(self._final_status())
                return
            deadline = getattr(run, "next_replan_at", run.t0) if self.replan_s else run.retry_at
            if self.wake_reason or now + 1e-9 >= deadline:
                if self.wake_reason:
                    run.reask = False
                self.call_reason = "initial" if not run.decisions else self.wake_reason or "scheduled"
                self.wake_reason = None
                if self.replan_s:
                    run.reask = False
                    run.next_replan_at = next_periodic(now, run.t0, self.replan_s)
                self._ask(now)
        self.apply_pending(now)

    def request_decision(self, reason):
        self.wake_reason = reason

    def apply_pending(self, now):
        run = self.run
        if run is None or run.pending is None or self.defer_application:
            return
        started = time.perf_counter()
        ready = due(run.pending, now, self.timing)
        run.freeze_s += time.perf_counter() - started
        if ready:
            started = time.perf_counter()
            self._collect(now)
            run.plan_s += time.perf_counter() - started

    def _observation(self, now: float) -> str:
        run, values, grippers, joints, arrival = self.run, {}, {}, {}, []
        for arm in self.spec.arms:
            side = arm.side
            pos, rot = self.executor.measured_tcp(side)
            values[side] = me.values_from_tcp(self.frame, self.robot, pos, rot)
            grippers[side] = me.gripper_value(arm, self.executor.finger_q(side))
            joints[side] = self.executor.joints(side)
            if side in run.last_targets:
                goal_pos, goal_rot = run.last_targets[side]
                arrival.append((side, float(np.linalg.norm(pos - goal_pos)), me.angle_between(rot, goal_rot)))
        run.last_targets = {}
        text = ex.state_block(self.turn_instruction or run.goal, values, grippers, joints)
        from .robot_contract import camera_state

        text += "\nCamera calibration: " + json.dumps(camera_state(self, now), separators=(",", ":"))
        state, events = text, []
        if arrival:
            events.append(ex.arrival_text(arrival))
            text += "\n" + events[-1]
        outcome = [(side, status, detail) for side, (status, detail) in self.executor.last_outcome.items()]
        if outcome:
            run.write(run.trace, dict(kind="execution_detail", sim_t=round(now, 3), outcomes=outcome))
        line = me.outcome_text(outcome, robot_bodies=self.robot_bodies)
        if line:
            events.append(line)
            text += "\n" + line
        self.executor.last_outcome = {}
        if self.talk:
            lines, run.heard = talk_channel.channel().since(run.heard, "person")
            if lines:
                events.append(talk_channel.observation_lines(lines, run.t0))
                text += "\n" + events[-1]
        return ex.Observation(text, state, "\n".join(events))

    def _speak(self, now: float, args: dict) -> bool:
        """Deliver the call's ``say`` to the person (talk on); True when something was said."""
        said = " ".join(str(args.get("say") or "").split()) if self.talk else ""
        if said:
            talk_channel.channel().say("robot", said, now)
            self._result(now, "say", said[:300])
        return bool(said)

    def _privileged(self, last: str) -> dict:
        """The scripted stand-in's view (control thread): every prop in the task frame, the arms, an IK probe."""
        items = {}
        for b in range(self.model.nbody):
            name = self.model.body(b).name
            if name.startswith("prop_"):
                items[name[len("prop_") :]] = self.frame.point(self.data.subtree_com[b]).tolist()
        values, grippers = {}, {}
        for arm in self.spec.arms:
            pos, rot = self.executor.measured_tcp(arm.side)
            values[arm.side] = me.values_from_tcp(self.frame, self.robot, pos, rot)
            grippers[arm.side] = me.gripper_value(arm, self.executor.finger_q(arm.side))
        probe = self.executor.probe()

        def reachable(side, xyz, pitch=0.0):
            values = dict(x=xyz[0], y=xyz[1], z=xyz[2], pitch_deg=pitch, roll_deg=0.0, yaw_deg=0.0)
            return probe(side, *me.tcp_from_values(self.frame, self.robot, values))

        mounts = {side: np.asarray(pose).tolist() for side, pose in self.mounts.items()}
        return dict(items=items, values=values, grippers=grippers, mounts=mounts, last=last, reachable=reachable)

    def _prompt(self, run: _Run):
        from cooke.agents.openrouter_provider import CachedPrompt

        back = getattr(self.provider, "frame_turns_back", None)
        if back:
            blocks, index, jpegs = run.conversation.render_frames(back, me.STEP_S)
        elif getattr(self.provider, "history_compact", None):
            blocks, index, jpegs = run.conversation.render(None, 1, 1)
        else:
            window, step = self.history or (None, 1)
            turns = max(self.image_turns, int(getattr(self.provider, "image_turns_needed", None) or 0))
            blocks, index, jpegs = run.conversation.render(window, step, turns)
        last = len(blocks) - 1
        points = sorted({p for p in (run.cache_breakpoint, last) if p is not None and p <= last})
        run.cache_breakpoint = last
        return CachedPrompt(blocks, index, points), jpegs

    def _ask(self, now: float) -> None:
        run = self.run
        k = len(run.decisions)
        observed, row = None, None
        heard_before = run.heard
        if run.reask:
            run.reask = False
        else:
            observed = self._observation(now)
            row = self.render.snapshot()
        if hasattr(self.provider, "privileged"):
            self.provider.privileged = self._privileged(run.history[-1]["result"] if run.history else "")
        issue = getattr(run, "issued", 0)
        run.issued = issue + 1
        pending = dict(t_issue=now, wall_issue=time.time(), observed=observed, result=None, latency=0.0, k=k)
        pending["issue"] = issue
        if self.usage_log is not None:
            ids = [i for i in range(heard_before, run.heard) if talk_channel.channel().lines[i].who == "person"]
            self.usage_log.write(
                "request",
                "robot",
                k,
                sim_s=now - run.t0,
                reason=getattr(self, "call_reason", "scheduled"),
                message_ids=ids,
                input_file=str(run.log_dir / "prompts.jsonl"),
            )
        generation, step = run.generation, int(round((now - run.t0) / me.STEP_S))

        def job():
            started = time.time()
            try:
                if row is not None:
                    images = self.render.render(row)
                    named = {c: _jpeg(images[c], self.image_max_bytes) for c in self.cameras if c in images}
                    for c, jpeg in named.items():
                        (run.log_dir / "frames" / f"{k:03d}_{c}.jpg").write_bytes(jpeg)
                    run.conversation.observe(observed, step, named)
                pending["render_s"] = round(time.time() - started, 3)
                if self.charge_render and row is not None:
                    pending["charge_s"] = pending["render_s"]
                prompt, jpegs = self._prompt(run)
                pending["hidden"] = ex.history_window(len(run.conversation.turns), *(self.history or (None, 1)))
                blocks = prompt.blocks
                run.write(
                    run.prompts,
                    dict(
                        k=k,
                        blocks=len(blocks),
                        new_blocks=list(blocks[run.blocks_sent :]),
                        breakpoints=list(prompt.breakpoints),
                        index=prompt.index,
                        images=len(jpegs),
                    ),
                )
                run.blocks_sent = len(blocks)
                call, replay, replayed = time.time(), replay_source.source(), None
                try:
                    if replay is not None:
                        pending["result"], replayed = replay.decision(run.log_dir, issue)
                    else:
                        pending["result"] = self.provider.decide(self.instructions, prompt, jpegs, self.schema)
                finally:
                    pending["wall_answer"] = time.time()
                    pending["latency"] = pending["wall_answer"] - call if replayed is None else replayed
            except Exception as exc:
                pending["result"] = (
                    None,
                    dict(
                        error=f"{type(exc).__name__}: {exc}"[:1000],
                        failure_kind="policy_output" if isinstance(exc, ValueError) else "infrastructure",
                        transient_retries=getattr(exc, "transient_retries", []),
                        **(getattr(exc, "meta", None) or {}),
                    ),
                )
                if getattr(exc, "render_failed", False):
                    pending["result"][1]["render_failed"] = True
            if self.usage_log is not None:
                meta = (pending["result"] or (None, {}))[1] or {}
                self.usage_log.response(
                    "robot", k, meta, sim_issue_s=now - run.t0, latency_s=pending["latency"], error=meta.get("error")
                )
            pending["generation"] = generation

        pending["thread"] = _Job(self.worker.submit(job))
        run.pending = pending
        self._set_status(f"Decision {k + 1}: thinking (asked at t = {now:.1f} s) ...")

    def _decision_record(self, now, pending, args, meta):
        run = self.run
        return dict(
            kind="decision",
            k=len(run.decisions),
            t_issue=round(pending["t_issue"] - run.t0, 3),
            t_apply=round(now - run.t0, 3),
            sim_issue=round(pending["t_issue"], 3),
            latency_s=round(pending["latency"], 3),
            latency_exact=pending["latency"],
            issue=pending.get("issue"),
            wall_issue=round(pending.get("wall_issue") or 0.0, 3),
            render_s=pending.get("render_s"),
            timing=list(self.timing),
            args=args,
            meta=meta,
            input=dict(observation=pending["observed"]) if pending["observed"] is not None else dict(reask=True),
        )

    def _collect(self, now: float) -> None:
        run = self.run
        pending, run.pending = run.pending, None
        if pending.get("generation") != run.generation:
            return
        args, meta = pending["result"] or (None, dict(error="no result"))
        meta = meta or {}
        record = self._decision_record(now, pending, args, meta)
        if self.on_applied is not None:
            self.on_applied(now, record)
        run.decisions.append(record)
        run.write(run.trace, record)
        if args is None:
            error = str(meta.get("error", ""))
            if error:
                run.retry_at = now + RETRY_SECONDS
                self._result(now, "error", error[:200])
                if "SpendCapReached" in error or "credits exhausted" in error:
                    run.stopped = "spend_cap"
                elif "CostUnknown" in error:
                    run.stopped = "cost_unknown"
                elif meta.get("render_failed"):
                    run.stopped = "render_failed"
                    self._set_status(f"Stopped: the render failed ({error[:200]}).")
                elif meta.get("failure_kind") == "infrastructure":
                    run.infra_errors = getattr(run, "infra_errors", 0) + 1
                    if run.infra_errors > getattr(self, "infra_retries", 0):
                        run.stopped = "provider_error"
            else:
                self._result(now, "no action", "the reply called no tool")
            run.error_streak += 1
            if run.error_streak >= MAX_ERROR_STREAK and run.stopped is None:
                run.stopped = "policy_output_error"
            return
        run.error_streak = 0
        run.calls += 1
        if getattr(self, "cache_guard", False) and self._cache_guard(now, run, pending, meta.get("tokens") or {}):
            return
        call = dict(args)
        spoke = self._speak(now, args)
        if args.get("tool") == "give_up":
            if self.provider_name != "scripted":
                self._refuse(
                    now, call, "Only move_eef is available. Leave targets null to continue your current action."
                )
                return
            run.gave_up = True
            run.conversation.answer(call, "Acknowledged give_up.")
            self._result(now, "give_up", str((args.get("give_up") or {}).get("reason", ""))[:300])
            return
        targets_in = (
            ((args.get("move_eef") or {}).get("targets") or {}) if isinstance(args.get("move_eef"), dict) else {}
        )
        if not any(v is not None for v in targets_in.values()):
            hold = getattr(self, "idle_hold_s", 0.0)
            run.retry_at = now
            result = "Current motion continues." if self.executor.busy else "Holding current pose."
            if hold > 0 and not self.executor.busy:
                run.retry_at = now + hold
                result = f"Holding position for {hold:g} simulation seconds."
            if spoke:
                result = "Message delivered. " + result
            run.conversation.answer(call, result)
            self._result(now, "say-only turn", result)
            return
        by_arm, error = ex.parse_targets(args.get("move_eef"), self.limits)
        if error is not None:
            self._refuse(now, call, error)
            return
        targets, jaws = {}, {}
        for side, axes in by_arm.items():
            pose_axes = {a: v for a, v in axes.items() if a != "gripper"}
            if pose_axes:
                pos, rot = self.executor.measured_tcp(side)
                values = {**me.values_from_tcp(self.frame, self.robot, pos, rot), **pose_axes}
                targets[side] = me.tcp_from_values(self.frame, self.robot, values)
            if "gripper" in axes:
                jaws[side] = axes["gripper"]
        motion, side, status = self.executor.plan(targets, jaws)
        if motion is None:
            run.write(run.trace, dict(kind="planner_detail", sim_t=round(now, 3), arm=side, status=status))
            self._refuse(now, call, me.refusal_text(side, status, robot_bodies=self.robot_bodies))
            return
        if motion.steps > int(np.ceil(ex.MAX_DURATION_S * ex.CONTROL_HZ)):
            self._refuse(now, call, ex.too_long_text(motion.steps))
            return
        self.executor.start(motion, now)
        if getattr(self, "idle_hold_s", 0.0) > 0 and motion.steps <= 3:
            run.retry_at = now + self.idle_hold_s
        run.last_targets = {m.side: (m.goal_pos, m.goal_rot) for m in motion.arms}
        result = ex.accepted_text(motion.steps, motion.steps_jaw, bool(motion.arms))
        run.conversation.answer(call, result)
        named = {f"{s}_{a}": v for s, axes in by_arm.items() for a, v in axes.items()}
        self._result(now, f"move_eef({json.dumps(named)})", result)
        note = str((args.get("move_eef") or {}).get("note", ""))
        self._set_status(f"Decision {len(run.decisions)}: playing {motion.steps} waypoints. {note[:160]}")

    def _cache_guard(self, now: float, run: _Run, pending: dict, used: dict) -> bool:
        """Opt-in (``cache_guard=True``): True when this paid call stops the run (cache_guard_enabled=False switches it
        off). From call CACHE_GUARD_CALLS on, a call reading under CACHE_GUARD_SHARE of its input from cache is low;
        CACHE_GUARD_STREAK low calls in a row stop (one for the OpenAI models; three for Gemini, best-effort caching).
        A call asked more than CACHE_GUARD_GAP_S of wall time after the previous answer came is not judged (a cache may
        expire over a long person decision; charged timing applies an answer only once the sim has caught up with its
        latency, so the gap runs from its arrival, not its application): it neither counts nor breaks the streak; nor
        is one with fewer input tokens than CACHE_GUARD_MIN_INPUT (Gemini caches only longer prompts), nor are the
        CACHE_GUARD_AFTER_MOVE calls from one whose history window moved (``history``: its new prefix is not cached
        yet; the first move's two calls, 0 and 7 % cached, stopped the robot at call 67)."""
        previous, run.last_answer_wall = run.last_answer_wall, pending.get("wall_answer") or time.time()
        hidden = pending.get("hidden")
        if hidden is not None and hidden != run.window_hidden:
            run.window_hidden, run.window_moved_at = hidden, run.calls
        if not self.cache_guard_enabled or self.provider_name not in CACHE_GUARDED:
            return False
        if getattr(self.provider, "cache_mode", None) == "none":
            return False
        if run.calls < CACHE_GUARD_CALLS or not used.get("input"):
            return False
        if used["input"] < CACHE_GUARD_MIN_INPUT.get(self.provider_name, 0):
            return False
        share = (used.get("cached_input") or 0) / used["input"]
        gap = None if previous is None else pending["wall_issue"] - previous
        check = dict(call=run.calls, share=round(share, 4), gap_s=None if gap is None else round(gap, 1))
        run.cache_checks.append(check)
        if gap is not None and gap > CACHE_GUARD_GAP_S:
            check["skipped"] = f"asked {gap:.0f} s after the previous answer"
            return False
        if run.window_moved_at is not None and run.calls - run.window_moved_at < CACHE_GUARD_AFTER_MOVE:
            check["skipped"] = f"the history window moved at call {run.window_moved_at} (its new prefix not cached yet)"
            return False
        run.cache_low = run.cache_low + 1 if share < CACHE_GUARD_SHARE else 0
        if run.cache_low < CACHE_GUARD_STREAK.get(self.provider_name, 1):
            return False
        run.stopped = "cache_guard"
        streak = f" ({run.cache_low} low calls in a row)" if run.cache_low > 1 else ""
        self._result(now, "stopped", f"cache guard: call {run.calls} read {share:.0%} of its input from cache{streak}")
        return True

    def _refuse(self, now: float, call: dict, message: str) -> None:
        """No motion; the next call comes at once on the same observation."""
        self.run.conversation.answer(call, message)
        self.run.reask = True
        self._result(now, "move_eef", message)

    def _result(self, now: float, action: str, result: str) -> None:
        run = self.run
        entry = dict(t=round(now - run.t0, 2), action=action, result=result)
        run.history.append(entry)
        run.write(run.trace, dict(kind="result", sim_t=round(now, 3), **entry))

    def _final_status(self) -> str:
        run = self.run
        why = run.stopped or ("gave up" if run.gave_up else f"used its {self.max_calls} calls")
        return f"Finished: {why} after {run.calls} calls."

    def summary(self, success=None) -> dict:
        run = self.run
        latencies = [d["latency_s"] for d in run.decisions if d["args"] is not None]
        tokens = {key: 0 for key in TOKEN_KEYS}
        cost = 0.0
        for d in run.decisions:
            used = (d["meta"] or {}).get("tokens") or {}
            for key in TOKEN_KEYS:
                tokens[key] += int(used.get(key) or 0)
            cost += float(used.get("cost_usd") or 0.0)
        spend = getattr(self.provider, "spend_summary", lambda: None)()
        summary = dict(
            task=scenario_name(self.scenario),
            mode="eef_abs",
            robot=f"dual_{self.robot}",
            provider=getattr(self.provider, "metadata", {}),
            goal=run.goal,
            run=str(run.dir),
            decisions=len(run.decisions),
            llm_calls=run.calls,
            gave_up=run.gave_up,
            stopped_by_harness=run.stopped,
            calls_exhausted=run.calls >= self.max_calls,
            no_tool_calls=sum(1 for d in run.decisions if d["args"] is None and "error" not in d["meta"]),
            errors=sum(1 for d in run.decisions if "error" in (d["meta"] or {})),
            refusals=sum(1 for h in run.history if h["action"] == "move_eef"),
            latency_s=dict(
                mean=float(np.mean(latencies)) if latencies else None,
                max=float(np.max(latencies)) if latencies else None,
            ),
            tokens=tokens,
            cached_share=round(tokens["cached_input"] / tokens["input"], 4) if tokens["input"] else None,
            cost=dict(usd=round(cost, 6), per_call_usd=round(cost / max(run.calls, 1), 6)),
            spend=spend,
            timing=list(self.timing),
            sim_s=round(float(self.data.time) - run.t0, 2),
            wall_s=round(time.time() - run.wall0, 1),
            deviations=me.deviations(self.robot, self.human_camera, self.frame.table_z),
            cameras=list(self.cameras),
            source=me.SOURCE,
            results=run.history,
            success=success,
            freeze_s=round(run.freeze_s, 3),
            plan_s=round(run.plan_s, 3),
        )
        if self.cache_guard and self.provider_name in CACHE_GUARDED:
            summary["cache_guard"] = dict(
                enabled=self.cache_guard_enabled, from_call=CACHE_GUARD_CALLS,
                min_share=CACHE_GUARD_SHARE, low_calls_to_stop=CACHE_GUARD_STREAK.get(self.provider_name, 1),
                skip_after_gap_s=CACHE_GUARD_GAP_S, skip_after_window_move=CACHE_GUARD_AFTER_MOVE,
                min_input=CACHE_GUARD_MIN_INPUT.get(self.provider_name, 0), checks=list(run.cache_checks),
                stopped=run.stopped == "cache_guard",
            )  # fmt: skip
        usage = getattr(self.render, "usage", None)
        if callable(usage):
            summary["render"] = usage(run.decisions)
        summary["agent_usage"] = self.agent_usage(summary)
        return summary

    def agent_usage(self, summary: dict) -> dict | None:
        """The agent_usage block in its short form (utils/agent_usage.py compact(run_usage(...))):
        the robot and the human, the run's clocks, the measured freeze (the world waiting for the robot's answers; the
        Qwen human never pauses it)."""
        try:
            from cooke.utils.agent_usage import agent_entry, compact, run_usage
        except ImportError:  # pragma: no cover
            return None
        run = self.run
        robot = agent_entry(summary, run.decisions)
        agents = {"robot": robot}
        human = human_agent_entry(self.controller, run.human_tasks if self._timeline() is not None else None)
        if human is not None:
            agents["human"] = human
        dt = float(getattr(self.controller, "dt", None) or 0.01)
        usage = compact(
            run_usage(
                agents,
                summary.get("sim_s"),
                summary.get("wall_s"),
                freeze_s=run.freeze_s,
                control_hz=1.0 / dt,
                physics_hz=1.0 / float(self.model.opt.timestep),
            )
        )
        return usage

    def record(self) -> dict:
        rows = self.executor.record()
        run = self.run
        rows["robot_model_thinking"] = bool(run is not None and run.pending is not None)
        rows["robot_model_decisions"] = np.int32(len(run.decisions) if run is not None else -1)
        return rows

    def metadata(self) -> dict:
        return dict(
            provider=self.provider_name,
            timing=list(self.timing),
            max_calls=self.max_calls,
            max_cost_usd=self.max_cost_usd,
            human_camera=self.human_camera,
            root=str(self.root),
            runs=list(self.runs),
        )

    def _set_status(self, text: str) -> None:
        if text != self.status:
            self.status = text
            if self.status_gui is not None:
                self.status_gui.content = text

    def attach_viewer(self, viewer) -> None:
        gui = viewer.server.gui
        with gui.add_folder(f"{PANEL_TITLE} ({self.provider_name})"):
            self.status_gui = gui.add_markdown(self.status)
            button = gui.add_button("Pause / resume the robot model", hint="Holds the arms; asks nothing while paused.")

            @button.on_click
            def _(_):
                self.paused = not self.paused
                self._set_status("Paused." if self.paused else "Resumed.")

    def reset(self) -> None:
        """The scene was restored (episode retry): drop the playing motion and any in-flight answer, hold."""
        with self.lock:
            self.executor.resync()
            if self.run is not None:
                self.run.generation += 1
                self.run.pending = None
                self.run.last_targets = {}
                self.run.retry_at = float(self.data.time)

    def close(self) -> None:
        self.executor.close()
        with self.lock:
            if self.run is not None:
                self._end_run(None, "closed")
        if getattr(self.render, "close_anywhere", False):
            self.render.close()
        else:
            self.worker.submit(self.render.close)
        shutdown = getattr(self.worker, "shutdown", None)
        if shutdown is not None:
            shutdown(wait=False)


def human_agent_entry(controller, tasks: list | None = None) -> dict | None:
    """agent_usage entry of the human: the Qwen human (its decisions, tokens, billed cost, latency), the scripted
    pick-and-place human (--gr1-control scripted: its move_eef decisions) or the director (a scripted agent; ``tasks``:
    the task labels the GR1 got during the run), None without any."""
    from cooke.utils.agent_usage import agent_entry

    scripted = getattr(getattr(controller, "gr1_autopilot", None), "agent_entry", None)
    if callable(scripted):
        return scripted()

    bridge = getattr(controller, "qwen_bridge", None)
    if bridge is not None:
        out = bridge.summary()
        chat = getattr(getattr(bridge, "policy", None), "chat", None)
        meta = chat.metadata() if callable(getattr(chat, "metadata", None)) else {}
        scripted = type(chat).__name__ == "ScriptedChat"
        provider = dict(
            provider="scripted" if scripted else meta.get("provider", "openrouter"),
            model="scripted" if scripted else meta.get("model"),
            effort=meta.get("reasoning"),
        )
        rows = [dict(latency_s=d.get("latency_s"), meta=dict(cost_usd=d.get("cost_usd"))) for d in out["decisions"]]
        tokens = dict(
            input=sum(int(d.get("input_tokens") or 0) for d in out["decisions"]),
            cached_input=sum(int(d.get("cached_tokens") or 0) for d in out["decisions"]),
            output=sum(int(d.get("output_tokens") or 0) for d in out["decisions"]),
            reasoning=sum(int(d.get("reasoning_tokens") or 0) for d in out["decisions"]),
        )
        summary = dict(provider=provider, tokens=tokens, decisions=len(rows), llm_calls=len(rows), spend=out["spend"])
        return agent_entry(summary, rows)
    if tasks is None:
        return None
    provider = dict(provider="scripted", model="director (state engine) + GR1 clip autopilot")
    entry = agent_entry(dict(provider=provider, decisions=len(tasks)), [])
    entry["tasks"] = list(tasks)
    return entry


def build_model_robot(
    controller,
    robot: str,
    provider: str,
    *,
    finger,
    arm,
    graspable_bodies,
    render_model,
    scenario,
    kitchen_layout,
    timing: str = "charged",
    latency: float | None = None,
    max_calls: int = ex.MAX_LLM_CALLS,
    max_cost_usd: float = DEFAULT_MAX_COST_USD,
    human_camera: bool = False,
    results_dir: Path | None = None,
    goal: str | None = None,
    human: str = "director",
    arm_model: str = "real",
    finger_model: str = "real",
    effort: str | None = None,
    render: str = "mujoco",
    render_look: str = "classic",
    render_light_seed: int | None = None,
) -> ModelRobotControl:
    """--robot-control model: the plug-in for ``controller.panda_teleop`` (teleop_gr1_mujoco.py)."""
    isaac = (
        dict(render=render, render_look=render_look, render_light_seed=render_light_seed) if render != "mujoco" else {}
    )
    root = results_dir or results_root(
        robot, scenario, provider, timing=timing, human=human, human_camera=human_camera, arm=arm_model,
        finger=finger_model, effort=effort, **isaac,
    )  # fmt: skip
    control = ModelRobotControl(
        controller,
        robot,
        provider,
        finger=finger,
        arm=arm,
        graspable_bodies=graspable_bodies,
        render_model=render_model,
        root=root,
        scenario=scenario,
        kitchen_layout=kitchen_layout,
        timing=(timing, latency),
        max_calls=max_calls,
        max_cost_usd=max_cost_usd,
        human_camera=human_camera,
        goal=goal,
        settings=dict(
            human=human,
            arm_model=arm_model,
            finger_model=finger_model,
            effort=effort,
            **{k: v for k, v in isaac.items() if v is not None},
        ),
        effort=effort,
        **isaac,
    )
    warm = control.warm_up()
    warm.add_done_callback(
        lambda done: done.exception() is not None
        and print(f"  Robot model: renderer warm-up failed ({done.exception()}); retried at the first decision")
    )
    return control


__all__ = ["ModelRobotControl", "build_model_robot", "model_robot_options", "results_root", "PROVIDERS"]
