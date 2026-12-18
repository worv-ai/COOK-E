"""Episode RGB rendering shared by the live recorder and the offline renderer (scripts/tools/render_episode.py).

One rule for every renderer: a frame shows the POST-step state of its row (``qpos``, ``hotdog_state_after``, the
pour rows), drawn by :func:`render_sample` through the ``episode_visuals`` seam, on the episode's render model
(``render_model.mjb`` when an avatar was worn, else ``model.mjb``) with the cameras stored in the manifest. Frames
and their calibration are listed in ``frames.jsonl``; an episode recorded with ``--record-render states`` has the
schedule and calibration there with empty ``paths`` until :func:`render_frames` fills them in.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import mujoco
import numpy as np

from cooke.runtime.episode_cameras import (
    EpisodeCameras,
    calibrations,
    camera_poses_from_manifest,
    camera_settings_from_manifest,
    hide_teleop_markers,
)
from cooke.runtime.episode_visuals import apply_recorded_visuals, load_recorded_state

RENDER_MODES = ("mujoco", "mujoco-hq", "states", "isaac")
LIVE_MODES = ("mujoco", "mujoco-hq")
BUDGET_SHARE = 0.7


def headlight_dict(model) -> dict:
    light = model.vis.headlight
    return {
        "ambient": [round(float(v), 6) for v in light.ambient],
        "diffuse": [round(float(v), 6) for v in light.diffuse],
        "specular": [round(float(v), 6) for v in light.specular],
        "active": int(light.active),
    }


def set_headlight(model, headlight: dict) -> None:
    light = model.vis.headlight
    light.ambient[:] = headlight["ambient"]
    light.diffuse[:] = headlight["diffuse"]
    light.specular[:] = headlight["specular"]
    light.active = int(headlight.get("active", 1))


@dataclass(frozen=True)
class RenderQuality:
    """MuJoCo render settings of one ``--record-render`` / ``--renderer`` preset.

    ``supersample`` s renders at s x the image size and area-averages down; ``offsamples`` is the MSAA sample count;
    ``shadowsize`` the shadow-map edge; ``avatar_texture_size`` the avatar atlas edge baked into render_model.mjb
    (only when recording: an existing render_model.mjb keeps its atlases); ``headlight`` "model" keeps the render
    model's headlight, "physics" uses the physics model's (the Viser/teleop look).
    """

    name: str = "mujoco"
    supersample: int = 1
    offsamples: int = 4
    shadowsize: int = 4096
    avatar_texture_size: int = 1024
    headlight: str = "model"

    @classmethod
    def preset(cls, name: str) -> "RenderQuality":
        if name not in PRESETS:
            raise ValueError(f"Unknown MuJoCo render preset {name!r}; use one of {sorted(PRESETS)}")
        return PRESETS[name]

    def apply(self, model, source_headlight: dict | None = None) -> None:
        """Set MSAA and shadow resolution on ``model`` (a render copy), and the headlight when asked."""
        model.vis.quality.offsamples = self.offsamples
        model.vis.quality.shadowsize = self.shadowsize
        if self.headlight == "physics" and source_headlight is not None:
            set_headlight(model, source_headlight)

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS = {
    "mujoco": RenderQuality(),
    "mujoco-hq": RenderQuality(
        "mujoco-hq", supersample=2, offsamples=8, shadowsize=8192, avatar_texture_size=2048, headlight="physics"
    ),
}


def read_manifest(episode_dir) -> dict:
    return json.loads((Path(episode_dir) / "manifest.json").read_text())


def write_manifest(episode_dir, manifest: dict) -> None:
    path = Path(episode_dir) / "manifest.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def open_render_model(episode_dir, quality: RenderQuality, manifest: dict | None = None, model=None):
    """(MjModel, MjData) the episode's RGB is drawn from, with ``quality`` applied and teleop markers hidden.

    ``render_model.mjb`` when present (the avatar), else ``model`` if given (the already loaded physics model), else
    ``model.mjb``. A "physics" headlight comes from the manifest's ``render_headlight``, or from model.mjb for older
    episodes whose render model kept MuJoCo's default headlight.
    """
    directory = Path(episode_dir)
    manifest = read_manifest(directory) if manifest is None else manifest
    render_file = directory / "render_model.mjb"
    if render_file.exists():
        render = mujoco.MjModel.from_binary_path(str(render_file))
    elif model is not None:
        render = model
    else:
        render = mujoco.MjModel.from_binary_path(str(directory / "model.mjb"))
    source = None
    if quality.headlight == "physics":
        source = manifest.get("render_headlight")
        if source is None and render_file.exists():
            physics = model if model is not None else mujoco.MjModel.from_binary_path(str(directory / "model.mjb"))
            source = headlight_dict(physics)
    hide_teleop_markers(render)
    quality.apply(render, source)
    return render, mujoco.MjData(render)


def camera_renderer(model, manifest: dict, width: int, height: int, quality: RenderQuality, cameras=None):
    """EGL renderer of the episode's cameras (placements from the manifest), ``cameras`` names only if given."""
    settings = camera_settings_from_manifest(manifest)
    return EpisodeCameras(
        model,
        width,
        height,
        poses=camera_poses_from_manifest(manifest),
        supersample=quality.supersample,
        head=settings["gr1_head"] or None,
        names=cameras,
    )


def render_sample(model, data, renderer, row: dict, metadata: dict, cache: dict | None, sim_time=None):
    """(images, calibration) of one recorded row: its state, its scene-rule visuals, every camera."""
    load_recorded_state(model, data, row, sim_time)
    apply_recorded_visuals(model, data, row, metadata, cache)
    return renderer.render(data)


_PNG_POOL = None


def _png_pool():
    """Worker threads for the per-camera PNG writes of one frame. cv2 encodes without the GIL, but every write has to
    win the GIL back afterwards; one after the other behind a busy control thread that cost ~5 ms per image (the live
    recorder's 43-49 ms per 10-camera frame against 22 ms offline). The files are the same bytes either way."""
    global _PNG_POOL
    if _PNG_POOL is None:
        from concurrent.futures import ThreadPoolExecutor

        _PNG_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="episode-png")
    return _PNG_POOL


def write_frame(
    directory,
    frames_handle,
    frame_index: int,
    sample_index: int,
    sim_time: float,
    wall_elapsed: float,
    images: dict,
    calibration: dict,
    rgb_dir="rgb",
) -> dict:
    """PNG per camera at ``<rgb_dir>/<camera>/<frame_index:06d>.png`` (relative to ``directory`` unless absolute) and
    the frames.jsonl record (written to ``frames_handle`` if given). ``images`` may be empty: ``paths`` is then {}."""
    directory = Path(directory)
    paths = {}
    if images:
        import cv2

        def write(path, rgb):
            if not cv2.imwrite(str(path), rgb[:, :, ::-1]):
                raise OSError(f"Could not write {path}")

        jobs = []
        for name, rgb in images.items():
            folder = directory / rgb_dir / name
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{frame_index:06d}.png"
            jobs.append((path, rgb))
            paths[name] = str(path.relative_to(directory)) if path.is_relative_to(directory) else str(path)
        if len(jobs) == 1:
            write(*jobs[0])
        else:
            for future in [_png_pool().submit(write, path, rgb) for path, rgb in jobs]:
                future.result()
    record = {
        "frame_index": frame_index,
        "sample_index": sample_index,
        "sim_time": sim_time,
        "wall_elapsed": wall_elapsed,
        "paths": paths,
        "calibration": calibration,
    }
    if frames_handle is not None:
        frames_handle.write(json.dumps(record) + "\n")
    return record


def frame_records(episode_dir) -> list[dict]:
    file = Path(episode_dir) / "frames.jsonl"
    return [json.loads(line) for line in file.read_text().splitlines() if line.strip()] if file.exists() else []


def rewrite_frames(episode_dir, records: list[dict], name="frames.jsonl") -> None:
    """Replace frames.jsonl atomically (a reader never sees a half-written file)."""
    path = Path(episode_dir) / name
    temporary = path.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(record) + "\n" for record in records))
    temporary.replace(path)


def schedule_frames(manifest: dict, rows: dict, camera_fps: float | None = None) -> list[dict]:
    """Frame schedule of an episode without frames.jsonl records (recorded with --no-record-cameras before the
    schedule was stored): the initial frame, then the rows marked ``camera_capture``, else every row at least
    1 / camera_fps of simulation time after the previous frame (the live recorder's rule)."""
    fps = camera_fps or manifest.get("camera_fps") or 0
    start = float(manifest["start_sim_time"])
    records = [dict(frame_index=0, sample_index=-1, sim_time=start, wall_elapsed=0.0, paths={}, calibration={})]
    if "camera_capture" in rows:
        picked = np.flatnonzero(rows["camera_capture"])
    else:
        if not fps > 0:
            raise ValueError("Episode has no frame schedule and no camera_fps; pass camera_fps")
        picked, last = [], start
        for i, t in enumerate(rows["sim_time"]):
            if t - last >= 1 / fps - 1e-9:
                picked.append(i)
                last = t
    for i in picked:
        records.append(
            dict(
                frame_index=len(records),
                sample_index=int(rows["sample_index"][i]),
                sim_time=float(rows["sim_time"][i]),
                wall_elapsed=float(rows["wall_elapsed"][i]),
                paths={},
                calibration={},
            )
        )
    return records


def _now():
    return datetime.now(timezone.utc).isoformat()


def set_render_status(episode_dir, status: str, settings: dict | None = None, error: str | None = None) -> dict:
    """Record the offline render state in the manifest: pending, running, done, partial or failed."""
    manifest = read_manifest(episode_dir)
    manifest["render_status"] = status
    if status == "running":
        manifest["render_started_utc"] = _now()
    if settings is not None:
        manifest["render_settings"] = settings
    manifest["render_error"] = error
    write_manifest(episode_dir, manifest)
    return manifest


def _episode_rows(directory: Path) -> dict:
    rows = {}
    for file in sorted((directory / "states").glob("*.npz")):
        with np.load(file, allow_pickle=False) as data:
            for key in data.files:
                rows.setdefault(key, []).append(data[key])
    if not rows:
        raise ValueError(f"No state chunks in {directory}")
    return {key: np.concatenate(value) for key, value in rows.items()}


def _initial_row(directory: Path) -> dict:
    with np.load(directory / "initial_state.npz", allow_pickle=False) as data:
        return {key: data[key] for key in data.files if key != "integration_state"}


class _RowSource:
    """Row dicts by sample index (-1 = the initial state), from the concatenated state chunks."""

    def __init__(self, directory: Path, rows: dict):
        self.rows, self.initial = rows, _initial_row(directory)
        self.index = {int(s): i for i, s in enumerate(rows["sample_index"])}

    def __call__(self, sample_index: int) -> dict:
        if sample_index < 0:
            return self.initial
        i = self.index[int(sample_index)]
        return {key: value[i] for key, value in self.rows.items()}


def render_frames(
    episode_dir,
    quality: RenderQuality,
    *,
    width: int | None = None,
    height: int | None = None,
    cameras=None,
    every: int = 1,
    frames=None,
    rgb_dir: str = "rgb",
    overwrite: bool = False,
    progress: bool = False,
    camera_fps: float | None = None,
) -> dict:
    """Render an episode's scheduled frames offline with MuJoCo; returns a summary with timing.

    ``rgb_dir="rgb"`` is the canonical image folder: frames.jsonl ``paths``/``calibration`` and the manifest
    (``render_status``, ``render_settings``, ``render_history``, ``image_size``) are updated. Any other ``rgb_dir``
    (relative to the episode or absolute) is a side render that leaves the episode's files alone and writes its own
    ``frames.jsonl`` and ``render.json`` next to its images. Frames whose PNGs all exist are skipped unless
    ``overwrite``; ``every`` renders every N-th scheduled frame, ``frames`` only those frame indices.
    """
    from tqdm import tqdm

    directory = Path(episode_dir)
    manifest = read_manifest(directory)
    canonical = rgb_dir == "rgb"
    recorded_size = manifest.get("image_size") or [320, 240]
    width, height = int(width or recorded_size[0]), int(height or recorded_size[1])
    rows = _episode_rows(directory)
    source = _RowSource(directory, rows)
    records = frame_records(directory) or schedule_frames(manifest, rows, camera_fps)
    if not canonical:
        records = [dict(record, paths={}) for record in records]
    wanted = select_frames(records, every, frames)
    if canonical:
        check_renderer_mix(directory, manifest, records, quality.name, width, height, overwrite)
    out = directory / rgb_dir
    config = manifest.get("configuration", {})
    settings = dict(quality.to_dict(), renderer=quality.name, width=width, height=height)
    started = _now()
    if canonical:
        set_render_status(directory, "running")
    model, data = open_render_model(directory, quality, manifest)
    renderer = camera_renderer(model, manifest, width, height, quality, cameras)
    cache: dict = {}
    load_recorded_state(model, data, source(-1), manifest["start_sim_time"])
    names = sorted(name for name in renderer.poses(model, data) if cameras is None or name in cameras)
    rendered = skipped = 0
    seconds = 0.0
    status, error = "failed", None
    try:
        for record in tqdm(wanted, desc=f"Render {directory.name}", unit="frame", disable=not progress):
            index = int(record["frame_index"])
            files = {name: out / name / f"{index:06d}.png" for name in names}
            if not overwrite and all(path.is_file() for path in files.values()):
                skipped += 1
                missing = [name for name in names if name not in record.get("calibration", {})]
                if missing:
                    load_recorded_state(model, data, source(record["sample_index"]), record["sim_time"])
                    record.setdefault("calibration", {}).update(
                        calibrations(renderer.poses(model, data), width, height, missing)
                    )
            else:
                begin = time.perf_counter()
                images, calibration = render_sample(
                    model, data, renderer, source(record["sample_index"]), config, cache, record["sim_time"]
                )
                seconds += time.perf_counter() - begin
                write_frame(directory, None, index, record["sample_index"], 0, 0, images, {}, rgb_dir)
                record.setdefault("calibration", {}).update(calibration)
                rendered += 1
            for name, path in files.items():
                record["paths"][name] = str(path.relative_to(directory if canonical else out))
        complete = cameras is None and all(set(names) <= set(record["paths"]) for record in records)
        status = "done" if complete else "partial"
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        renderer.close()
        summary = {
            "episode": str(directory),
            "renderer": quality.name,
            "rgb_dir": str(out),
            "status": status,
            "frames": rendered,
            "skipped": skipped,
            "scheduled": len(records),
            "cameras": names,
            "render_seconds": round(seconds, 3),
            "ms_per_frame": round(1000 * seconds / rendered, 2) if rendered else None,
            "frames_per_second": round(rendered / seconds, 2) if seconds else None,
        }
        entry = dict(summary, settings=settings, started_utc=started, finished_utc=_now(), error=error)
        record_render_result(directory, out, records, entry, settings, width, height, canonical)
    return summary


def select_frames(records: list[dict], every: int = 1, frames=None) -> list[dict]:
    """Every ``every``-th scheduled record, only those with a ``frame_index`` in ``frames`` if given."""
    wanted = records[:: max(1, int(every))]
    if frames is not None:
        chosen = {int(f) for f in frames}
        wanted = [record for record in wanted if record["frame_index"] in chosen]
    return wanted


def render_label(settings: dict | None) -> str:
    """Name of the renderer that made an episode's rgb/: mujoco, mujoco-hq, or isaac:<RTX mode>[+<look>[/s<seed>]]."""
    settings = settings or {}
    renderer = settings.get("renderer", "mujoco")
    if renderer != "isaac":
        return renderer
    from cooke.runtime.isaac_look import look_label

    suffix = look_label(settings.get("look") or "classic", settings.get("look_seed"))
    return f"isaac:{settings.get('rtx', 'RaytracedLighting')}{suffix}"


def check_renderer_mix(directory, manifest: dict, records: list[dict], label: str, width, height, overwrite) -> None:
    """Never mix renderers or sizes in rgb/: resuming the same render is fine, anything else must say so.

    With ``overwrite`` the records' ``paths`` are cleared (frames not re-rendered now no longer count as rendered).
    """
    recorded_size = manifest.get("image_size") or [320, 240]
    previous = render_label(manifest.get("render_settings"))
    if not any(record["paths"] for record in records):
        return
    if previous == label and [width, height] == list(recorded_size):
        return
    if overwrite:
        for record in records:
            record["paths"] = {}
        return
    raise ValueError(
        f"{directory}: rgb/ holds {previous} frames at {recorded_size[0]}x{recorded_size[1]}; pass overwrite "
        f"to replace them with {label} at {width}x{height}, or render beside them with another rgb_dir"
    )


def record_render_result(
    directory, out, records: list[dict], entry: dict, settings: dict, width, height, canonical: bool
) -> None:
    """Store an offline render's outcome: into the episode (frames.jsonl, manifest render_status/render_settings/
    render_history/image_size) when ``canonical`` (``out`` is its rgb/), else frames.jsonl and render.json in ``out``
    beside the side render's images."""
    directory, out = Path(directory), Path(out)
    status, error = entry["status"], entry.get("error")
    if canonical:
        rewrite_frames(directory, records)
        manifest = read_manifest(directory)
        manifest.update(render_status=status, render_error=error, camera_frames=len(records))
        if status in ("done", "partial") or any(record.get("paths") for record in records):
            manifest.update(
                render_settings=settings,
                image_size=[width, height],
                rgb_render_model=("render_model.mjb" if (directory / "render_model.mjb").exists() else "model.mjb"),
            )
        manifest.setdefault("render_history", []).append(entry)
        write_manifest(directory, manifest)
    else:
        out.mkdir(parents=True, exist_ok=True)
        rewrite_frames(out, records)
        (out / "render.json").write_text(json.dumps(entry, indent=2) + "\n")


def benchmark(episode_dir, presets=("mujoco", "mujoco-hq"), frames: int = 20, width=None, height=None) -> dict:
    """ms per frame (every camera) of each preset on ``frames`` evenly spaced scheduled frames, nothing written.

    Also times PNG encoding of one frame and says whether the recorder's start-time guard (render + PNG over
    ``BUDGET_SHARE`` of the camera period) would drop a preset's supersampling at the episode's camera FPS; if so, the
    degraded variant (``<preset>@1x``) is timed too.
    """
    directory = Path(episode_dir)
    manifest = read_manifest(directory)
    size = manifest.get("image_size") or [320, 240]
    width, height = int(width or size[0]), int(height or size[1])
    rows = _episode_rows(directory)
    source = _RowSource(directory, rows)
    records = frame_records(directory) or schedule_frames(manifest, rows)
    picks = [records[int(i)] for i in np.linspace(0, len(records) - 1, min(frames, len(records))).round()]
    fps = float(manifest.get("camera_fps") or 20.0)
    budget_ms = 1000.0 / fps
    result = {"episode": str(directory), "width": width, "height": height, "camera_fps": fps, "presets": {}}
    queue = [(name, RenderQuality.preset(name)) for name in presets]
    while queue:
        name, quality = queue.pop(0)
        timing = _time_preset(directory, manifest, quality, source, picks, width, height)
        total = timing["ms_per_frame_median"] + timing["png_ms_per_frame"]
        degrade = bool(quality.supersample > 1 and total > BUDGET_SHARE * budget_ms)
        result["presets"][name] = dict(
            timing,
            frames_per_second=round(1000 / timing["ms_per_frame_median"], 2),
            writer_ms_per_frame=round(total, 2),
            budget_ms=round(budget_ms, 2),
            guard_limit_ms=round(BUDGET_SHARE * budget_ms, 2),
            guard_would_degrade=degrade,
        )
        if degrade:
            queue.insert(0, (f"{name}@1x", with_supersample(quality, 1)))
    return result


def _time_preset(directory, manifest, quality, source, picks, width, height) -> dict:
    import cv2

    begin = time.perf_counter()
    model, data = open_render_model(directory, quality, manifest)
    load_seconds = time.perf_counter() - begin
    renderer = camera_renderer(model, manifest, width, height, quality)
    cache: dict = {}
    config = manifest.get("configuration", {})

    def draw(record):
        return render_sample(model, data, renderer, source(record["sample_index"]), config, cache, record["sim_time"])

    try:
        for record in picks[:2]:
            draw(record)
        times = []
        for record in picks:
            begin = time.perf_counter()
            images, _ = draw(record)
            times.append(time.perf_counter() - begin)
        begin = time.perf_counter()
        for rgb in images.values():
            cv2.imencode(".png", rgb[:, :, ::-1])
        png_ms = 1000 * (time.perf_counter() - begin)
    finally:
        renderer.close()
    return {
        "cameras": len(images),
        "supersample": quality.supersample,
        "model_load_s": round(load_seconds, 2),
        "ms_per_frame_median": round(1000 * float(np.median(times)), 2),
        "ms_per_frame_mean": round(1000 * float(np.mean(times)), 2),
        "png_ms_per_frame": round(png_ms, 2),
    }


def with_supersample(quality: RenderQuality, supersample: int) -> RenderQuality:
    return replace(quality, supersample=supersample)
