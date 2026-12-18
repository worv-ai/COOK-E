"""The two VLA robot modes of the H+R evaluation, as drop-in robot controls (the ``ModelRobotControl`` surface).

``molmoact2`` (:class:`VlaRobotControl`, mode a): MolmoAct2-BimanualYAM is the robot policy for the whole episode.
Its instruction is the task's short VLA goal (``configs/benchmark/vla.yaml`` ``instructions``). It cannot talk: in the
silent modes it reads nothing else; in the talk modes (``listen``) the person's latest line is appended to the
instruction ("<goal>. The person said: <line>") until a newer one comes, and the robot never answers. Each call sends
the three robot cameras and the joint state and plays the returned 30 actions (1 s at 30 Hz) through
``vla_molmoact2.JointStreamExecutor``; the next call is asked when the chunk has played or an arm was held by the
guard.

``molmoact2+astra`` and ``molmoact2+planner`` (:class:`VlaAgentControl`, mode b): a planner plans, either the agent
Astra (the evaluation's provider, unchanged: its conversation, history rule, cameras, state block, talk channel and
caps) or the person's Qwen with the State Engine's task-state summary (``vla_robot_seat``); its one tool call is
``instruct_vla{text, duration_s}`` (plus ``say`` with communication on) instead of ``move_eef``. The VLA executes
``text`` chunk after chunk until ``duration_s`` (1-10 s of simulation) has passed or an arm is held by the guard;
then the agent is asked again with the outcome ("The VLA ran 'text' for 4.0 s; it ended: time up"). A null
instruction holds the arms for ``hold_s``.

Timing (``timing`` as every agent; ``due``): latency-free (``free``): the world waits for the agent and for every VLA
call. Latency-aware (``charged``): the world keeps running while either model thinks; the agent's answer applies at
t_issue + its latency (the existing rule), and each VLA chunk starts at t_issue + the VLA call's latency (below; the
camera render is not charged, as for the agents); in between, the arms hold their
last commanded joints (the robot is idle while it thinks, as the agents' robot is between calls). The VLA charge is the
server's inference time (``infer_s``, measured inside the server's lock, so queueing behind another episode's call
is not charged). It still grows with the load on the server's GPU and CPU (0.37 s alone vs 0.64-0.83 s with three
episodes sharing one server and node, in smoke tests), so a latency-aware evaluation needs one server per
episode with reserved cores, or the ``fixed`` timing at a calibrated latency; the round trip is recorded as ``wall_s``.
Both latencies are recorded per call (``trace.jsonl`` kinds ``vla_call`` and ``decision``).

Backends (``vla_molmoact2.BACKENDS``, exp/vla-pi05): the agent name's prefix picks the VLA, ``molmoact2`` or ``pi05``
(π0.5 fine-tuned on the same MolmoAct2-BimanualYAM data), so ``pi05``, ``pi05+planner`` and ``pi05+astra`` are the
same modes with the other model behind the same wire (its own server per job, its own
latency-aware charge in vla.yaml ``backends``). MolmoAct2's prompts and records are unchanged.

Records: the base run folder (``trace.jsonl``, ``summary.json`` with ``llm_calls`` = agent calls, ``vla`` block with
the VLA's calls, latency, guard statistics), ``record()`` rows as the EefExecutor's. Costs: the VLA is free (local
GPU); mode b bills only the agent, under the agent's cap.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

from cooke.robot import eef_interface as ex
from cooke.robot import model_robot as mr
from cooke.runtime import replay_source
from cooke.runtime import talk_channel
from cooke.robot import vla_molmoact2 as vm

VLA_AGENTS = tuple(vm.BACKENDS)
PLANNERS = ("planner", "astra")
VLA_MODES = tuple(f"{b}{p}" for b in VLA_AGENTS for p in ("", *(f"+{x}" for x in PLANNERS)))
MIN_DURATION_S, MAX_DURATION_S = 1.0, 10.0
VLA_CALLS_PER_SIM_S, VLA_CALLS_ALLOWANCE = 4.0, 10
FRAME_QUALITY = 85


def backend_of(name: str | None) -> str | None:
    """The VLA backend of a VLA mode ("pi05+astra" -> "pi05"); None for every other agent."""
    return str(name).split("+", 1)[0] if name in VLA_MODES else None


def is_vla(name: str | None) -> bool:
    return backend_of(name) is not None


def is_free_vla(name: str | None) -> bool:
    """A VLA mode without an agent provider (the VLA alone, or the planner that bills its own calls)."""
    return is_vla(name) and agent_route(name) is None


def label(backend: str = "molmoact2", long: bool = False) -> str:
    """The backend's name in the robot's prompts ("MolmoAct2" / "MolmoAct2-BimanualYAM" as before)."""
    info = vm.backend_info(backend)
    return info["long_label"] if long else info["label"]


def agent_route(name: str | None) -> str | None:
    """The paid agent route of a VLA mode ("molmoact2+astra" -> "astra"); None for the VLA alone and for
    <backend>+planner (no agent provider: its cost is in its own decision records and cap)."""
    return "astra" if is_vla(name) and str(name).endswith("+astra") else None


def seat_planner(name: str | None) -> bool:
    """<backend>+planner: the planner needs the runner's State Engine summary (attach_seat)."""
    return is_vla(name) and str(name).endswith("+planner")


def control_factory(name: str | None, task: str):
    """What a runner calls instead of ``ModelRobotControl``: the class itself for every existing agent (unchanged),
    :func:`robot_control` with the task's VLA spec for the VLA modes."""
    if not is_vla(name):
        return mr.ModelRobotControl
    spec = runner_spec(task, backend_of(name))
    return lambda *args, **kwargs: robot_control(*args, vla=spec, **kwargs)


def check_route(name: str) -> None:
    """model_robot_providers.check_provider for a launch: the agent's route in mode b, nothing for the free modes."""
    from cooke.robot.model_robot_providers import check_provider

    if not is_vla(name):
        check_provider(name)
    elif agent_route(name) is not None:
        check_provider(agent_route(name))


class _FreeProvider:
    """The VLA robot's provider slot (no model behind it: ModelRobotControl's run records read its metadata)."""

    tool_description = ""

    def __init__(self, url: str, backend: str = "molmoact2"):
        self.metadata = dict(provider=backend, route="local-gpu", **vm.vla_metadata(backend), url=url)

    def spend_summary(self):
        return dict(cost_usd=0.0, calls=0, note="local GPU inference, no API charge")


class _VlaStream:
    """The VLA call / chunk cycle shared by both modes: ask -> (timing) -> play 30 actions -> ask again."""

    def __init__(self, control, url: str, camera_profile: str, exec_steps: int, charge_s: float | None = None,
                 record_frames: bool = True, backend: str = "molmoact2"):  # fmt: skip
        if camera_profile != "native":
            raise ValueError("the VLA robot modes use the native cameras (camera_profile: native)")
        self.control, self.backend = control, vm.backend_info(backend) and backend
        self.client = vm.VlaClient(url, timeout=float(os.environ.get("HRC_VLA_TIMEOUT_S", 120)))
        render_model = getattr(control.render, "model", None)
        bases = tuple(arm.spec.base_body for arm in control.executor.tracker.arms)
        self.cameras = vm.VlaCameras(
            robot_cameras=control.render, render_model=render_model, profile=camera_profile, base_bodies=bases
        )
        self.stream = vm.JointStreamExecutor(control.executor)
        self.exec_steps = int(exec_steps)
        self.chunk, self.chunk_t0, self.k = None, 0.0, 0
        self.pending = None
        self.calls, self.latency, self.infer, self.errors, self.interrupts = 0, [], [], 0, []
        self.error_streak, self.retry_at = 0, -1.0
        self.instruction = ""
        self.charge_s = None if charge_s is None else float(charge_s)
        self.on_call = None
        self.record_frames = bool(record_frames)
        self.t0, self.rate_held = 0.0, 0
        self.issued = 0

    def check_server(self) -> None:
        """Refuse a server that serves another backend than this run's agent name says (one server per job)."""
        if replay_source.source() is not None:
            return
        try:
            health = self.client.health()
            if health.get('status', 'ok') != 'ok':
                raise ValueError(f"server status {health.get('status')!r}")
            served = vm.served_backend(health)
        except Exception as exc:
            raise mr.ActionServiceError(f"VLA health check failed at {self.client.url}: {exc}") from exc
        if served != self.backend:
            raise mr.ActionServiceError(f"the VLA server at {self.client.url} serves {served}, this run needs {self.backend}")

    def start(self, now: float = 0.0) -> None:
        self.check_server()
        self.stream.start()
        self.chunk, self.pending, self.t0 = None, None, float(now)

    def allowed(self, now: float) -> bool:
        """The VLA rate bound (VLA_CALLS_PER_SIM_S): never the agent's call cap."""
        return self.calls < VLA_CALLS_PER_SIM_S * max(0.0, now - self.t0) + VLA_CALLS_ALLOWANCE

    def drop(self, why: str | None = None, now: float = 0.0) -> None:
        if why:
            self.interrupts.append(dict(t=round(now, 2), reason=why))
        self.chunk = None
        self.pending = None
        self.control.executor.vla_moving = False
        self.stream.hold()

    def tick(self, targets: dict, now: float, wanted: bool) -> str | None:
        """One control tick: interrupts, the chunk's due actions, the guarded step, a new call when ``wanted`` and
        no chunk plays. Returns the interrupt reason of this tick (an arm held by the guard), else None."""
        reason = self.stream.take_interrupt()
        if reason:
            self.drop(reason, now)
        if self.chunk is not None:
            n = min(self.exec_steps, len(self.chunk))
            while self.k < n and now + 1e-9 >= self.chunk_t0 + self.k / vm.ACTION_HZ:
                self.stream.command(self.chunk[self.k])
                self.k += 1
            if self.k >= n:
                self.chunk = None
        self.control.executor.vla_moving = self.chunk is not None
        self.stream.update(targets, now)
        if wanted and self.chunk is None and self.pending is None and self.instruction and now >= self.retry_at:
            if self.allowed(now):
                self._ask(now)
            else:
                self.rate_held += 1
        if self.pending is not None and mr.due(self.pending, now, self.control.timing):
            self._collect(now)
        return reason

    def _ask(self, now: float) -> None:
        control = self.control
        row = control.render.snapshot()
        state = vm.yam_state(control.executor)
        instruction = self.instruction
        issue = self.issued
        self.issued += 1
        seed = int.from_bytes(os.urandom(4), "little") % vm.SEED_LIMIT
        pending = dict(t_issue=now, wall_issue=time.time(), latency=0.0, result=None, issue=issue, seed=seed,
                       instruction=instruction)
        k, folder = self.calls + self.errors, control.run.log_dir / "vla_frames"
        log_dir = control.run.log_dir

        def job():
            try:
                images = self._render(row)
                if self.record_frames:
                    from PIL import Image

                    folder.mkdir(parents=True, exist_ok=True)
                    for name, image in zip(("top", "left", "right"), images):
                        Image.fromarray(image).save(folder / f"{k:04d}_{name}.jpg", quality=FRAME_QUALITY)
                replay = replay_source.source()
                if replay is not None:
                    recorded_seed = replay.vla_seed(log_dir, issue)
                    pending["seed"] = seed_used = recorded_seed if recorded_seed is not None else seed
                else:
                    seed_used = seed
                arrays = vm.request_arrays(images, state, instruction, seed_used)
                fingerprint = dict(
                    request_sha256=vm.request_digest(arrays),
                    image_sha256={c: vm.request_digest({c: arrays[c]}) for c in ("top", "left", "right")},
                    seed=seed_used,
                    state=[float(x) for x in np.asarray(state, np.float32)],
                )
                if replay is not None:
                    actions, meta, latency = replay.vla_call(log_dir, issue, arrays)
                    if actions is None:
                        raise RuntimeError(meta.get("error", "replay: no recorded answer"))
                    infer_s, wall_s = meta.get("infer_s"), meta.get("wall_s")
                    pending["latency"] = latency
                else:
                    actions, infer_s, wall_s = self.client.act_request(arrays)
                    pending["latency"] = infer_s if self.charge_s is None else self.charge_s
                pending["result"] = (actions, dict(infer_s=infer_s, wall_s=wall_s, **fingerprint))
            except Exception as exc:
                pending["result"] = (None, dict(error=f"{type(exc).__name__}: {exc}"[:500], seed=seed))

        pending["thread"] = mr._Job(control.worker.submit(job))
        self.pending = pending

    def _render(self, row) -> list:
        """The agents' RobotCameras render of ``row``, centre-cropped (``native``), or the reference-FOV ablation."""
        images = self.control.render.render(row)
        return [vm.VlaCameras.crop(np.asarray(images[name], np.uint8)) for name in vm.CAMERA_ORDER]

    def _collect(self, now: float) -> None:
        pending, self.pending = self.pending, None
        actions, meta = pending["result"] or (None, dict(error="no result"))
        run = self.control.run
        row = dict(kind="vla_call", k=self.calls, t_issue=round(pending["t_issue"] - run.t0, 3),
                   t_apply=round(now - run.t0, 3), latency_s=round(pending["latency"], 4),
                   latency_exact=pending["latency"], issue=pending.get("issue"), wall_issue=round(pending.get("wall_issue") or 0.0, 3),
                   instruction=pending["instruction"], timing=list(self.control.timing), **meta)
        if actions is not None:
            row["actions"] = np.asarray(actions, np.float32).tolist()
        run.write(run.trace, row)
        if actions is None:
            self.errors += 1
            self.error_streak += 1
            if self.error_streak >= mr.MAX_ERROR_STREAK:
                run.stopped = "vla_service_error"
                raise mr.ActionServiceError(f"VLA failed {self.error_streak} consecutive calls after "
                                            f"{self.calls} successful chunks: {meta.get('error')}")
            self.retry_at = now + mr.RETRY_SECONDS
            return
        self.error_streak = 0
        self.calls += 1
        self.latency.append(pending["latency"])
        self.infer.append(meta["infer_s"])
        self.chunk, self.chunk_t0, self.k = np.asarray(actions), now, 0
        if self.on_call is not None:
            self.on_call(now, pending, meta)

    def summary(self) -> dict:
        lat = np.asarray(self.latency or [np.nan])
        return dict(
            calls=self.calls,
            errors=self.errors,
            latency_s=dict(mean=float(np.nanmean(lat)), max=float(np.nanmax(lat))),
            infer_s=float(np.mean(self.infer)) if self.infer else None,
            charge_s=self.charge_s,
            rate_rule=dict(
                calls_per_sim_s=VLA_CALLS_PER_SIM_S, allowance=VLA_CALLS_ALLOWANCE, held_ticks=self.rate_held
            ),
            frames="vla_frames/<call>_<top|left|right>.jpg" if self.record_frames else None,
            interrupts=len(self.interrupts),
            guard=self.stream.stats.to_dict(),
            camera_profile=self.cameras.profile,
            exec_steps=self.exec_steps,
            metadata=vm.vla_metadata(self.backend),
        )


class VlaRobotControl(mr.ModelRobotControl):
    """Mode a, ``molmoact2`` (module docstring). Keyword arguments as ModelRobotControl, plus ``vla_url``,
    ``instruction`` (the VLA goal), ``camera_profile``, ``exec_steps`` and ``listen`` (talk modes)."""

    def __init__(self, controller, robot, provider_name="molmoact2", *, vla_url, instruction, camera_profile="native",
                 exec_steps=vm.HORIZON, listen=None, charge_s=None, **kwargs):  # fmt: skip
        self.backend = backend_of(provider_name) or "molmoact2"
        kwargs["provider"] = _FreeProvider(vla_url, self.backend)
        kwargs.setdefault("max_cost_usd", 0.0)
        super().__init__(controller, robot, provider_name, **kwargs)
        self.vla = _VlaStream(self, vla_url, camera_profile, exec_steps, charge_s=charge_s, backend=self.backend)
        self.vla_goal = " ".join(str(instruction).split())
        self.vla.on_call = self._vla_decision
        self.listen = self.talk if listen is None else bool(listen)
        self.schema = {}
        self.policy_instructions = f"{label(self.backend, True)} zero-shot: instruction = the task's VLA goal."
        self.last_line = None

    @property
    def instructions(self):
        return (
            f"{label(self.backend, True)}: joint actions from the cameras, the joint state and one instruction sentence"
            + (" (+ the person's latest line)" if self.listen else "")
        )

    def _vla_decision(self, now: float, pending: dict, meta: dict) -> None:
        """Mode a: each answered VLA call is the run's decision (no agent): the record every runner reads (schedule
        marks, counts, latency), cost 0, without the actions (those are in the vla_call trace row)."""
        run = self.run
        record = dict(kind="decision", k=len(run.decisions), t_issue=round(pending["t_issue"] - run.t0, 3),
                      t_apply=round(now - run.t0, 3), sim_issue=round(pending["t_issue"], 3),
                      latency_s=round(pending["latency"], 3), timing=list(self.timing),
                      args=dict(tool="vla_chunk", instruction=pending["instruction"]),
                      meta=dict(tokens=dict(input=0, cached_input=0, output=0, reasoning=0, cost_usd=0.0),
                                infer_s=meta.get("infer_s"), wall_s=meta.get("wall_s")),
                      input=dict(observation="cameras + joint state"))  # fmt: skip
        run.decisions.append(record)
        if self.on_applied is not None:
            self.on_applied(now, record)

    def _start_run(self, now: float) -> None:
        super()._start_run(now)
        self.vla.start(now)
        self.vla.instruction = self.vla_goal

    def _step(self, targets: dict, now: float) -> None:
        run = self.run
        if run is None:
            self.executor.update(targets, now)
            return
        if self.listen:
            lines, run.heard = talk_channel.channel().since(run.heard, "person")
            if lines:
                self.last_line = " ".join(lines[-1].text.split())
                self.vla.instruction = f"{self.vla_goal.rstrip(' .')}. The person said: {self.last_line}"
        wanted = not self.paused and self.request_enabled and not run.finished
        self.vla.tick(targets, now, wanted and run.stopped is None)
        run.pending = self.vla.pending

    def summary(self, success=None) -> dict:
        summary = super().summary(success)
        summary["mode"] = "vla_joint_stream"
        summary["vla"] = self.vla.summary()
        summary["listen"] = self.listen
        return summary

    def record(self) -> dict:
        rows = self.executor.record()
        rows["robot_model_thinking"] = bool(self.vla.pending is not None)
        rows["robot_model_decisions"] = np.int32(self.vla.calls)
        return rows


INSTRUCT_DESCRIPTION = (
    "Your one tool call for this turn: set `tool` to instruct_vla. The robot's arms are driven by a vision-language-"
    "action model (MolmoAct2) that executes one short manipulation instruction at a time from the same cameras, e.g. "
    "'pick up the object in front of the left gripper'. `duration_s` (1 to 10 s of simulation) bounds how long it "
    "runs before you are asked again; it also stops early when an arm is blocked. A null `text` holds the arms."
)


def instruct_description(backend: str = "molmoact2") -> str:
    """INSTRUCT_DESCRIPTION with the backend's name (MolmoAct2's text unchanged)."""
    return INSTRUCT_DESCRIPTION.replace("(MolmoAct2)", f"({label(backend)})", 1)


def instruct_schema() -> dict:
    return dict(
        type="object",
        additionalProperties=False,
        properties=dict(
            tool=dict(type="string", enum=["instruct_vla"]),
            instruct_vla=dict(
                type="object",
                additionalProperties=False,
                properties=dict(
                    text=dict(type=["string", "null"], description="one short imperative manipulation instruction"),
                    duration_s=dict(
                        type="number", description="seconds of simulation the VLA runs it, 1 to 10 (clipped)"
                    ),
                    note=dict(type="string", description="your reasoning in a few words (not sent to the VLA)"),
                ),
                required=["text", "duration_s", "note"],
            ),
        ),
        required=["tool", "instruct_vla"],
    )


class VlaAgentControl(mr.ModelRobotControl):
    """Mode b, ``molmoact2+astra`` / ``molmoact2+planner`` (module docstring): the agent's provider and conversation as ModelRobotControl;
    ``instruct_vla`` instead of ``move_eef``."""

    def __init__(self, controller, robot, provider_name, *, vla_url, camera_profile="native", exec_steps=vm.HORIZON,
                 hold_s=2.0, charge_s=None, backend="molmoact2", **kwargs):  # fmt: skip
        super().__init__(controller, robot, provider_name, **kwargs)
        self.backend = vm.backend_info(backend) and backend
        self.vla = _VlaStream(self, vla_url, camera_profile, exec_steps, charge_s=charge_s, backend=backend)
        self.schema = instruct_schema()
        if self.talk:
            self.schema = talk_channel.extend_schema(self.schema)
        self.hold_s = float(hold_s)
        self.deadline, self.vla_outcome = None, None
        self.subtask_t0 = None

    @property
    def instructions(self):
        return (
            "ROBOT INTERFACE\nYou plan for a fixed bimanual I2RT YAM whose arms a VLA "
            f"({label(self.backend, True)}) drives. "
            "You see its head and two wrist cameras and its state each turn. Give the VLA one short manipulation "
            "instruction at a time with instruct_vla; you are asked again when it has run for duration_s or stopped."
            "\n\nPOLICY INSTRUCTIONS\n" + self.policy_instructions
        )

    def _start_run(self, now: float) -> None:
        super()._start_run(now)
        self.provider.tool_description = instruct_description(self.backend) + (
            talk_channel.ACT_SUFFIX if self.talk else ""
        )
        self.vla.start(now)

    @property
    def vla_busy(self) -> bool:
        return self.deadline is not None

    def _observation(self, now: float):
        base = super()._observation(now)
        if self.vla_outcome:
            line, self.vla_outcome = self.vla_outcome, None
            events = "\n".join(e for e in (line, base.events) if e)
            return ex.Observation(str(base) + "\n" + line, base.state, events)
        return base

    def _step(self, targets: dict, now: float) -> None:
        run = self.run
        if run is None:
            self.executor.update(targets, now)
            return
        expired = self.vla_busy and now >= self.deadline
        first_chunk_late = expired and self.vla.calls == self.subtask_start_calls
        retry = first_chunk_late and self.vla.error_streak > 0
        reason = self.vla.tick(targets, now, wanted=self.vla_busy and not self.paused and (not expired or retry))
        if first_chunk_late and not reason and (self.vla.pending is not None or self.vla.error_streak):
            return
        if self.vla_busy and (reason or expired):
            ran = now - self.subtask_t0
            ended = f"stopped, {reason}" if reason else "time up"
            if first_chunk_late:
                self.vla_outcome = f"The time for {self.vla.instruction!r} expired before any action chunk played."
            else:
                self.vla_outcome = f"The VLA ran {self.vla.instruction!r} for {ran:.1f} s; it ended: {ended}."
            self._result(now, "instruct_vla", self.vla_outcome)
            self.deadline, self.vla.instruction = None, ""
            self.vla.drop()
            self.wake_reason = "vla_done"
        if self.paused or self.vla_busy:
            self.apply_pending(now)
            return
        if run.pending is None and self.request_enabled:
            if run.calls >= self.max_calls and not run.finished:
                run.stopped = "call_cap"
            if run.finished or run.calls >= self.max_calls:
                self._set_status(self._final_status())
                return
            if self.wake_reason or now + 1e-9 >= run.retry_at:
                self.call_reason = "initial" if not run.decisions else self.wake_reason or "scheduled"
                self.wake_reason = None
                self._ask(now)
        self.apply_pending(now)

    def _collect(self, now: float) -> None:
        """The agent's answer: errors and records as ModelRobotControl; an instruct_vla call starts the VLA."""
        run = self.run
        pending = run.pending
        args = (pending.get("result") or (None, {}))[0] if pending else None
        if not isinstance(args, dict):
            return super()._collect(now)
        if args.get("tool") != "instruct_vla":
            args = dict(args, tool="instruct_vla", instruct_vla=dict(text=None, duration_s=MIN_DURATION_S,
                                                                     note=f"unknown tool {args.get('tool')!r}"))  # fmt: skip
        run.pending = None
        if pending.get("generation") != run.generation:
            return
        meta = pending["result"][1] or {}
        record = self._decision_record(now, pending, args, meta)
        if self.on_applied is not None:
            self.on_applied(now, record)
        run.decisions.append(record)
        run.write(run.trace, record)
        run.error_streak = 0
        run.calls += 1
        if getattr(self, "cache_guard", False) and self._cache_guard(now, run, pending, meta.get("tokens") or {}):
            return
        spoke = self._speak(now, args)
        call = dict(args)
        order = args.get("instruct_vla") or {}
        text = " ".join(str(order.get("text") or "").split())
        if not text:
            run.retry_at = now + self.hold_s
            result = ("Message delivered. " if spoke else "") + f"Holding for {self.hold_s:g} s."
            run.conversation.answer(call, result)
            self._result(now, "hold", result)
            return
        duration = float(np.clip(float(order.get("duration_s") or MAX_DURATION_S), MIN_DURATION_S, MAX_DURATION_S))
        self.subtask_start_calls = self.vla.calls
        self.vla.instruction, self.deadline, self.subtask_t0 = text, now + duration, now
        result = ("Message delivered. " if spoke else "") + f"The VLA runs {text!r} for up to {duration:g} s."
        run.conversation.answer(call, result)
        self._result(now, f"instruct_vla({json.dumps(text)}, {duration:g})", result)

    def summary(self, success=None) -> dict:
        summary = super().summary(success)
        summary["mode"] = "agent_instructs_vla"
        summary["vla"] = self.vla.summary()
        return summary

    def record(self) -> dict:
        rows = self.executor.record()
        run = self.run
        rows["robot_model_thinking"] = bool(run is not None and (run.pending is not None or self.vla.pending))
        rows["robot_model_decisions"] = np.int32(len(run.decisions) if run is not None else -1)
        return rows


def seat_cap(name: str) -> float:
    """The robot planner's own spend cap (settings.yaml agents.<name>.cost_usd)."""
    from cooke.runtime.run_spec import shared_settings

    value = (shared_settings()["agents"].get(name) or {}).get("cost_usd")
    if value is None:
        raise ValueError(f"{name}: settings.yaml agents.{name}.cost_usd (its spend cap) is not set")
    return float(value)


def attach_seat(control, seat) -> None:
    """Give a <backend>+planner robot its task's State Engine summary (vla_robot_seat.TaskSummary) once the engine
    exists."""
    provider = getattr(control, "_provider", None) or getattr(control, "provider", None)
    attach = getattr(provider, "attach", None)
    if not callable(attach):
        raise ValueError("attach_seat: the robot's provider is not the <backend>+planner planner")
    attach(seat)


def settings(path=None) -> dict:
    """configs/benchmark/vla.yaml: the VLA modes' model, camera profile, chunk use, URL variable and instructions."""
    import os
    from pathlib import Path

    import yaml

    path = Path(path or Path(__file__).resolve().parents[2] / "configs/benchmark/vla.yaml")
    data = yaml.safe_load(path.read_text())
    data["url"] = os.environ.get(data.get("url_env", "HRC_VLA_URL"), "")
    return data


def backend_settings(data: dict, backend: str | None = None) -> dict:
    """vla.yaml for one backend: the top-level keys are MolmoAct2's; ``backends.<name>`` overrides them (pi05)."""
    backend = backend or "molmoact2"
    vm.backend_info(backend)
    merged = {k: v for k, v in data.items() if k != "backends"}
    merged.update((data.get("backends") or {}).get(backend) or {})
    merged["backend"] = backend
    return merged


def runner_spec(task: str, backend: str | None = None) -> dict:
    """The ``vla`` argument of :func:`robot_control` for a task and backend (vla.yaml; the URL from its environment
    variable)."""
    data = backend_settings(settings(), backend)
    if not data["url"]:
        raise ValueError(f"the VLA robot needs its server: set {data.get('url_env', 'HRC_VLA_URL')}")
    return dict(url=data["url"], instruction=data["instructions"][task], camera_profile=data["camera_profile"],
                exec_steps=int(data["exec_steps"]), charge_s=data.get("latency_aware_charge_s"), task=task,
                backend=data["backend"])  # fmt: skip


def note_compaction(provider, text: str, history_format: str) -> None:
    """Record a runner's own history compaction on the provider, as the runners' make_robot paths do: the transport
    deviation sentence and the history format in its metadata."""
    policy = getattr(provider, "policy", None)
    if policy is None:
        return
    getattr(policy, "transport_deviations", []).append(text)
    metadata = getattr(policy, "metadata", None)
    if isinstance(metadata, dict):
        metadata["history_format"] = history_format


def robot_control(controller, robot, provider_name, **kwargs):
    """The robot control for an agent name: the VLA modes here, every other agent ModelRobotControl unchanged.
    ``vla`` (dict: url, instruction, camera_profile, exec_steps) is required for the VLA modes and ignored otherwise."""
    vla = kwargs.pop("vla", None) or {}
    backend = backend_of(provider_name)
    if backend is not None and vla.get("backend", backend) != backend:
        raise ValueError(
            f"VLA spec of {vla.get('backend')!r} for agent {provider_name!r}: use runner_spec(task, {backend!r})"
        )
    if provider_name in VLA_AGENTS:
        return VlaRobotControl(controller, robot, provider_name, vla_url=vla["url"], instruction=vla["instruction"],
                               camera_profile=vla.get("camera_profile", "native"), charge_s=vla.get("charge_s"),
                               exec_steps=vla.get("exec_steps", vm.HORIZON), **kwargs)  # fmt: skip
    if backend is not None:
        agent = str(provider_name).split("+", 1)[1]
        planner = None
        if agent == "planner":
            from cooke.robot import vla_robot_seat as seat

            cap = seat_cap(provider_name)
            planner = kwargs["provider"] = seat.SeatBrainPlanner(cap_usd=cap,
                                                                 timing=(kwargs.get("timing") or ("free",))[0])  # fmt: skip
        control = VlaAgentControl(controller, robot, agent, vla_url=vla["url"],
                                  camera_profile=vla.get("camera_profile", "native"), charge_s=vla.get("charge_s"),
                                  exec_steps=vla.get("exec_steps", vm.HORIZON), backend=backend, **kwargs)  # fmt: skip
        if planner is not None:
            planner.bind(control)
        return control
    return mr.ModelRobotControl(controller, robot, provider_name, **kwargs)
