"""Episode event and applied-control recording at the simulation boundary."""

from __future__ import annotations

import gzip
import json
import threading
import time
from pathlib import Path

import numpy as np

DATA_FIELDS = ("qpos", "qvel", "ctrl", "act", "mocap_pos", "mocap_quat", "eq_active")
MODEL_FIELDS = (
    "geom_rgba",
    "geom_matid",
    "geom_pos",
    "geom_quat",
    "geom_size",
    "geom_sameframe",
    "geom_dataid",
    "geom_type",
    "geom_group",
    "mat_rgba",
    "mat_texid",
    "site_rgba",
    "site_size",
)


def _publish_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


class Recorder:
    """Record physics ticks and exact applied controls without changing control cadence.

    A control row covers consecutive simulation intervals with identical values. Joint order,
    actuator gear and transmission types are recorded once in ``interfaces.json``.
    Native MuJoCo ctrl values are retained; they are not assumed to be EE poses.
    """

    def __init__(self, out, model, episode_id=None, *, state_hz=10, chunk_frames=50, flush_seconds=5,
                 extra_model_indices=None, numeric_providers=None, evaluation=None):
        self.episode_id = str(episode_id or Path(out).name)
        self.out, self.model = Path(out), model
        if evaluation is not None:
            _publish_json(self.out / "evaluation.json", evaluation)
        self.dt = float(model.opt.timestep)
        self.file = gzip.open(Path(out) / "interfaces.jsonl.gz", "wt", compresslevel=1)
        self.event_lock = threading.Lock()
        self.pending = {}
        self.activities, self.activity_totals = {}, {}
        self.closed = False
        self.state_hz = float(state_hz)
        self.chunk_frames, self.flush_seconds = int(chunk_frames), float(flush_seconds)
        if self.state_hz <= 0 or self.chunk_frames <= 0 or self.flush_seconds <= 0:
            raise ValueError("State frequency, chunk size and flush period must be positive")
        self.state_dir = self.out / "states"
        self.state_rows, self.visual_rows, self.visual_previous = [], {}, {}
        self.state_lock = threading.RLock()
        self.model_indices = {}
        for name, indices in (extra_model_indices or {}).items():
            ids = np.asarray(indices, dtype=np.int64)
            if name in MODEL_FIELDS or ids.ndim != 1 or len(np.unique(ids)) != len(ids):
                raise ValueError("Extra model fields need unique flat indices and cannot replace default fields")
            if np.any((ids < 0) | (ids >= getattr(model, name).size)):
                raise ValueError("Extra model field index out of range")
            self.model_indices[name] = ids.copy()
        self.model_fields = (*MODEL_FIELDS, *self.model_indices)
        self.numeric_providers = dict(numeric_providers or {})
        if set(self.numeric_providers) & {*DATA_FIELDS, "time", "visuals"}:
            raise ValueError("Numeric provider names cannot replace native recording fields")
        self.stop_writer = threading.Event()
        self.writer = None
        self.writer_error = None
        self.next_state = self.last_state = None
        self.last_flush = time.monotonic()
        self.state_meta = dict(
            format=1,
            state_hz=self.state_hz,
            time_origin_s=None,
            data_fields=[*DATA_FIELDS, *self.numeric_providers],
            visual_fields=list(self.model_fields),
            chunks=[],
            frames=0,
            purpose="Sampled render replay; not a complete physics-resumption checkpoint",
        )
        if self.numeric_providers:
            self.state_meta["numeric_keys"] = {name: list(keys) for name, (keys, _) in self.numeric_providers.items()}
        actuators = []
        for index in range(model.nu):
            joint_id = int(model.actuator_trnid[index, 0])
            actuators.append(
                dict(
                    index=index,
                    name=model.actuator(index).name,
                    transmission=int(model.actuator_trntype[index]),
                    joint_id=joint_id,
                    gear=model.actuator_gear[index].tolist(),
                )
            )
        (Path(out) / "interfaces.json").write_text(
            json.dumps(
                dict(
                    episode_id=self.episode_id,
                    physics_dt_s=self.dt,
                    tick_origin="MuJoCo data.time / physics_dt_s",
                    control_time_basis="time_s and end_time_s are exact simulation seconds; ticks may be fractional",
                    control_modes=["actuator_targets"],
                    frame="MuJoCo actuator transmission",
                    targets="Native ctrl values in indexed actuator order; no quantization",
                    units="MuJoCo compiled actuator units; joint angles rad, joint translations m",
                    actuators=actuators,
                ),
                indent=2,
            )
        )

    def tick(self, time_s):
        return round(float(time_s) / self.dt)

    def save_model(self, render_model=None):
        """Save the actual compiled scene, including meshes/textures, once per run."""
        import mujoco

        with self.state_lock:
            if "physics_model" in self.state_meta:
                raise ValueError("The episode models have already been saved")
            self.state_dir.mkdir(exist_ok=True)
            models = {"physics.mjb": self.model}
            if render_model is not None and render_model is not self.model:
                models["render.mjb"] = render_model
            model_bytes = {name: int(mujoco.mj_sizeModel(model)) for name, model in models.items()}
            print(json.dumps(dict(recording_models=str(self.state_dir), model_bytes=model_bytes)), flush=True)
            for name, model in models.items():
                temporary = self.state_dir / (name + ".tmp")
                mujoco.mj_saveModel(model, str(temporary), None)
                temporary.replace(self.state_dir / name)
            self.state_meta.update(
                physics_model="physics.mjb",
                render_model="render.mjb" if "render.mjb" in models else "physics.mjb",
                mujoco_version=mujoco.mj_versionString(),
                model_bytes={name: (self.state_dir / name).stat().st_size for name in models},
                assets="Mesh/texture data embedded in compiled MJB; no source asset tree copied",
            )
            _publish_json(self.state_dir / "manifest.json", self.state_meta)
        self.writer = threading.Thread(target=self._state_writer, name="episode-states", daemon=True)
        self.writer.start()

    def _state_writer(self):
        while not self.stop_writer.wait(self.flush_seconds):
            try:
                self.flush_states()
                with self.event_lock:
                    self.file.flush()
            except BaseException as error:
                self.writer_error = error
                return

    def state(self, data, *, force=False):
        """Copy one measured render state at 10 Hz; never step or modify physics."""
        with self.state_lock:
            if self.writer_error is not None:
                raise RuntimeError("Episode state writer failed") from self.writer_error
            now = float(data.time)
            if self.last_state is not None and (
                now <= self.last_state + 1e-9 or (not force and now < self.next_state - 1e-9)
            ):
                if time.monotonic() - self.last_flush >= self.flush_seconds:
                    self.flush_states()
                return False
            if self.state_meta["time_origin_s"] is None:
                self.state_meta["time_origin_s"] = now
            row = dict(time=now, **{name: getattr(data, name).copy() for name in DATA_FIELDS})
            for name, (keys, provider) in self.numeric_providers.items():
                values = np.asarray(provider(), dtype=float)
                if values.shape != (len(keys),) or not np.isfinite(values).all():
                    raise ValueError("Numeric provider returned invalid measured values")
                row[name] = values.copy()
            index = len(self.state_rows)
            self.state_rows.append(row)
            for name in self.model_fields:
                value = getattr(self.model, name).reshape(-1)
                selection = self.model_indices.get(name)
                if selection is not None:
                    value = value[selection]
                previous = self.visual_previous.get(name)
                changed = np.arange(len(value)) if index == 0 else np.flatnonzero(value != previous)
                if len(changed):
                    self.visual_rows.setdefault(name, []).append(
                        (np.full(len(changed), index, np.int32),
                         (changed if selection is None else selection[changed]).astype(np.int32), value[changed].copy())
                    )
                self.visual_previous[name] = value.copy()
            self.last_state, self.next_state = now, now + 1.0 / self.state_hz
            if len(self.state_rows) >= self.chunk_frames or time.monotonic() - self.last_flush >= self.flush_seconds:
                self.flush_states()
            return True

    def flush_states(self):
        """Atomically publish a bounded chunk, then its manifest, also before close."""
        with self.state_lock:
            if not self.state_rows:
                return
            self.state_dir.mkdir(exist_ok=True)
            arrays = {name: np.array([row[name] for row in self.state_rows])
                      for name in ("time", *DATA_FIELDS, *self.numeric_providers)}
            for name, changes in self.visual_rows.items():
                for part, suffix in enumerate(("frame", "index", "value")):
                    arrays[f"{name}_{suffix}"] = np.concatenate([change[part] for change in changes])
            name = f"chunk-{len(self.state_meta['chunks']):05d}.npz"
            temporary = self.state_dir / (name + ".tmp")
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, **arrays)
            temporary.replace(self.state_dir / name)
            self.state_meta["chunks"].append(name)
            self.state_meta["frames"] += len(self.state_rows)
            self.state_meta["last_time_s"] = self.state_rows[-1]["time"]
            _publish_json(self.state_dir / "manifest.json", self.state_meta)
            self.state_rows.clear()
            self.visual_rows.clear()
            self.last_flush = time.monotonic()

    @staticmethod
    def _json(value):
        if hasattr(value, "tolist"):
            return value.tolist()
        if hasattr(value, "to_dict"):
            return value.to_dict()
        raise TypeError(f"Cannot record {type(value).__name__}")

    def _write(self, row):
        encoded = json.dumps(row, default=self._json, separators=(",", ":")) + "\n"
        with self.event_lock:
            self.file.write(encoded)

    def event(self, event_type, time_s, *, actor_id=None, execution_id=None, **payload):
        self._write(
            dict(
                interface="I8",
                episode_id=self.episode_id,
                actor_id=actor_id,
                execution_id=execution_id,
                tick=self.tick(time_s),
                event_type=event_type,
                payload=payload,
            )
        )

    def activity(self, actor_id, time_s, category, *, recovery=False, **context):
        """Start/extend one non-overlapping executor activity interval in simulation time."""
        if category not in ("active_work", "wait", "unknown"):
            raise ValueError(f"Unknown activity category: {category}")
        actor_id, now = str(actor_id), float(time_s)
        if recovery and category == "active_work":
            category = "recovery"
        payload = dict(category=category, recovery=bool(recovery), **context)
        previous = self.activities.get(actor_id)
        if previous is not None:
            if now < previous["last_s"] - 1e-9:
                raise ValueError("Activity time moved backwards")
            previous["last_s"] = now
            if previous["context"] == payload:
                return
            self._finish_activity(actor_id, now)
        self.activity_totals.setdefault(
            actor_id,
            dict(active_work_s=0.0, recovery_s=0.0, wait_s=0.0, unknown_s=0.0, started_s=now, end_s=now, phases={}),
        )
        self.activities[actor_id] = dict(started_s=now, last_s=now, context=payload)

    def _finish_activity(self, actor_id, now):
        row = self.activities.pop(actor_id)
        duration = max(0.0, float(now) - row["started_s"])
        totals = self.activity_totals[actor_id]
        totals[row["context"]["category"] + "_s"] += duration
        phase = row["context"].get("phase") or "unlabelled"
        categories = totals["phases"].setdefault(phase, {})
        key = row["context"]["category"] + "_s"
        categories[key] = categories.get(key, 0.0) + duration
        totals["end_s"] = float(now)
        if duration:
            self.event(
                "human_activity",
                now,
                actor_id=actor_id,
                started_s=row["started_s"],
                ended_s=float(now),
                duration_s=duration,
                **row["context"],
            )

    def activity_summary(self):
        """Closed, measured intervals only; active excludes waits and unknown spans."""
        actors = {}
        for actor, totals in self.activity_totals.items():
            row = dict(totals)
            row["active_s"] = row["active_work_s"] + row["recovery_s"]
            for name, phase in (
                ("withdrawal_s", "shared_space_retreat"),
                ("return_s", "shared_space_return"),
                ("connection_s", "motion_connection"),
            ):
                categories = row["phases"].get(phase, {})
                row[name] = categories.get("active_work_s", 0.0) + categories.get("recovery_s", 0.0)
            row["completion_elapsed_s"] = row["end_s"] - row["started_s"]
            row["activity_verified"] = row["unknown_s"] <= 1e-9
            actors[actor] = row
        return dict(
            time_basis="absolute simulation seconds; model-call wall latency is separate",
            definition="executed motion and explicitly labelled task holds; recovery work counted once",
            actors=actors,
        )

    def control(self, actor_id, time_s, indices, values, *, execution_id=None, attempt_id=None):
        """Record the ctrl vector immediately before its physics step."""
        start = float(time_s)
        end = start + float(self.model.opt.timestep)
        tick = round(start / self.dt, 12)
        indices = [int(index) for index in indices]
        values = [float(value) for value in values]
        row = self.pending.get(actor_id)
        contiguous = row is not None and abs(row["end_time_s"] - start) <= 1e-12
        if row is not None and start < row["end_time_s"] - 1e-12:
            raise ValueError(f"Overlapping applied-control intervals for actor {actor_id}")
        if (
            contiguous
            and row["actuator_indices"] == indices
            and row["targets"] == values
            and row["execution_id"] == execution_id
            and row["attempt_id"] == attempt_id
        ):
            row["end_time_s"] = end
            row["duration_s"] = end - row["time_s"]
            row["duration_ticks"] = round(row["duration_s"] / self.dt, 12)
            return
        if row is not None:
            self._write(row)
        self.pending[actor_id] = dict(
            interface="I4",
            episode_id=self.episode_id,
            actor_id=actor_id,
            execution_id=execution_id,
            attempt_id=attempt_id,
            tick=tick,
            time_s=start,
            end_time_s=end,
            duration_s=end - start,
            control_mode="actuator_targets",
            frame="MuJoCo actuator transmission",
            actuator_indices=indices,
            targets=values,
            duration_ticks=round((end - start) / self.dt, 12),
        )

    def close(self, time_s=None):
        if self.closed:
            return
        self.stop_writer.set()
        if self.writer is not None:
            self.writer.join()
        self.flush_states()
        for actor, row in list(self.activities.items()):
            end = float(time_s) if time_s is not None else max(row["last_s"], self.last_state or row["last_s"])
            self._finish_activity(actor, end)
        if self.activity_totals:
            _publish_json(self.out / "activity.json", self.activity_summary())
        for row in self.pending.values():
            self._write(row)
        self.pending.clear()
        self.file.close()
        self.closed = True
        if self.writer_error is not None:
            raise RuntimeError("Episode state writer failed") from self.writer_error


def load_recording(folder):
    """Load this episode's compiled models, never a reconstructed scenario default."""
    import mujoco
    from cooke.runtime.recorded_model import load_recorded_model

    directory = Path(folder) / "states"
    metadata = json.loads((directory / "manifest.json").read_text())
    model = load_recorded_model(directory / metadata["physics_model"])
    render = (
        model
        if metadata["render_model"] == metadata["physics_model"]
        else load_recorded_model(directory / metadata["render_model"])
    )
    if (model.nq, model.nmocap) != (render.nq, render.nmocap):
        raise ValueError("Recorded physics and render model states do not match")
    return model, mujoco.MjData(model), render, metadata


def iter_states(folder):
    """Read only chunks atomically published in the manifest, even during a run."""
    import io
    import tarfile
    from contextlib import ExitStack

    directory = Path(folder) / "states"
    metadata = json.loads((directory / "manifest.json").read_text())
    with ExitStack() as resources:
        packed = (
            resources.enter_context(tarfile.open(directory / "chunks.tar", "r"))
            if (directory / "chunks.tar").is_file() else None
        )
        for name in metadata["chunks"]:
            source = directory / name
            if not source.is_file():
                if packed is None:
                    raise FileNotFoundError(source)
                member = packed.extractfile(name)
                if member is None:
                    raise ValueError(f"Missing archived state chunk: {name}")
                with member:
                    source = io.BytesIO(member.read())
            with np.load(source, allow_pickle=False) as archive:
                chunk = {field: archive[field] for field in archive.files}
                for index, timestamp in enumerate(chunk["time"]):
                    visuals = {}
                    for field in metadata["visual_fields"]:
                        if f"{field}_frame" in chunk:
                            take = chunk[f"{field}_frame"] == index
                            if np.any(take):
                                visuals[field] = (chunk[f"{field}_index"][take], chunk[f"{field}_value"][take])
                    yield dict(
                        time=float(timestamp),
                        visuals=visuals,
                        **{field: chunk[field][index] for field in metadata["data_fields"]},
                    )


def apply_state(model, data, row):
    """Apply sampled pose, mocap/equality and visual changes for render-only FK."""
    import mujoco

    for field in DATA_FIELDS:
        getattr(data, field)[:] = row[field]
    for field, (indices, values) in row["visuals"].items():
        getattr(model, field).reshape(-1)[indices] = values
    data.time = row["time"]
    mujoco.mj_kinematics(model, data)
    mujoco.mj_camlight(model, data)
