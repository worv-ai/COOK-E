"""Render recorded episodes in Isaac Sim RTX (optional: ``render_episode.py --renderer isaac``; default MuJoCo).

Isaac Sim bundles MuJoCo 3.8 and episodes are MuJoCo 3.13 ``.mjb`` files, so Isaac never opens an episode: all MuJoCo
work happens here, in the teleop env, and Isaac only reads plain files.

1. :func:`prepare_isaac_job` (teleop env) opens the episode's render model (``render_model.mjb`` with the avatar as
   textured geoms, else ``model.mjb``; IK markers hidden), exports it once with ``isaac_mirror_viewer.export_scene``
   (the exported-scene format; the geoms a replay changes are exported as ``dynamic``), then replays every scheduled
   frame through the ``episode_visuals`` seam and writes ``frames.npz``: moving body poses, the dynamic geoms'
   colour/offset/scale, and every camera's ``T_world_camera`` and ``K`` (the calibration frames.jsonl records), plus
   ``job.json``.
2. ``scripts/run/isaac/render_episode_isaac.py`` (Isaac Sim's Python) builds the stage with
   ``mirror_scene.Scene`` and renders each frame with Replicator, headless, writing ``<rgb_dir>/<camera>/%06d.png``.
3. :func:`finish_isaac_job` (teleop env) checks which PNGs exist and records the result exactly like the offline
   MuJoCo renderer (frames.jsonl ``paths``/``calibration``, manifest ``render_status``/``render_settings``/
   ``render_history``).

:func:`render_episodes` runs the three steps for a batch with one Isaac Sim start. Known gaps: the avatar's hair cards
are opaque in Isaac (render_model.mjb has no cutout flag), and MuJoCo's headlight has no Isaac counterpart (the
lighting is the classic look's: sunlight template and dome, plus one distant light per MuJoCo light).
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import mujoco
import numpy as np

from cooke.runtime.episode_cameras import (
    Gr1HeadCamera,
    calibrations,
    camera_poses_from_manifest,
    camera_settings_from_manifest,
)
from cooke.runtime.episode_render import (
    RenderQuality,
    _episode_rows,
    _RowSource,
    check_renderer_mix,
    frame_records,
    open_render_model,
    read_manifest,
    record_render_result,
    render_label,
    schedule_frames,
    select_frames,
    set_render_status,
)
from cooke.runtime.episode_visuals import (
    apply_recorded_visuals,
    dynamic_geom_names,
    load_recorded_state,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
ISAAC_SCRIPT = REPO_ROOT / "scripts/run/isaac/render_episode_isaac.py"
DEFAULT_JOB_ROOT = Path.home() / ".cache" / "cooke/isaac_render"
DEFAULT_LOG = Path("/tmp/cooke_isaac_render.log")
DEFAULT_PIDFILE = Path("/tmp/cooke_isaac_render.pid")
ISAAC_RENDERERS = ("RaytracedLighting", "RealTimePathTracing", "PathTracing")
JOB_VERSION = 1
MUJOCO_DEFAULT_RGBA = np.array([0.5, 0.5, 0.5, 1.0], dtype=np.float32)


def isaac_python() -> Path:
    """Isaac Sim's python.sh: ``$ISAAC_PY``, else ~/isaacsim/python.sh."""
    return Path(os.environ.get("ISAAC_PY") or Path.home() / "isaacsim" / "python.sh")


def isaac_settings(
    renderer: str, rt_subframes: int, spp: int, width: int, height: int, look: dict | None = None
) -> dict:
    """manifest ``render_settings`` of an Isaac render; ``look`` (a job's, empty for classic) adds its name, seed,
    lighting and exposure, and raises ``rt_subframes`` to the look's minimum (as render_episode_isaac.py does)."""
    rt_subframes = max(int(rt_subframes), int((look or {}).get("rt_subframes") or 0))
    settings = {"renderer": "isaac", "rtx": renderer, "rt_subframes": rt_subframes, "width": width}
    settings["height"] = height
    if renderer == "PathTracing":
        settings["spp"] = int(spp)
    if look:
        settings["look"] = look["name"]
        settings["look_seed"] = look.get("seed")
        settings["lighting"] = look.get("lighting")
        settings["exposure"] = look.get("exposure", 0.0)
    return settings


def _now():
    return datetime.now(timezone.utc).isoformat()


def job_dir_for(episode_dir, root: Path | None = None) -> Path:
    """Work folder of one episode: its name plus a digest of its absolute path (copies of an episode differ)."""
    path = Path(episode_dir).resolve()
    return Path(root or DEFAULT_JOB_ROOT) / f"{path.name}_{hashlib.sha1(str(path).encode()).hexdigest()[:8]}"


def _geom_rgba(model, ids: np.ndarray) -> np.ndarray:
    """The colour MuJoCo draws: geom_rgba, or the material's when the geom keeps MuJoCo's default rgba."""
    rgba = model.geom_rgba[ids].astype(np.float32)
    matid = model.geom_matid[ids]
    use = (matid >= 0) & np.all(np.isclose(rgba, MUJOCO_DEFAULT_RGBA), axis=1)
    if np.any(use):
        rgba[use] = model.mat_rgba[matid[use]]
    return rgba


def _geom_scale(types: np.ndarray, size: np.ndarray, authored: np.ndarray) -> np.ndarray:
    """Per-axis scale of each geom's exported mesh (meshed at ``authored`` size) to draw it at ``size``."""
    safe = np.where(np.abs(authored) > 1e-12, authored, 1.0)
    ratio = np.where(np.abs(authored) > 1e-12, size / safe, 1.0)
    scale = np.ones_like(size)
    sphere = types == mujoco.mjtGeom.mjGEOM_SPHERE
    scale[sphere] = ratio[sphere, :1]
    axes = (types == mujoco.mjtGeom.mjGEOM_ELLIPSOID) | (types == mujoco.mjtGeom.mjGEOM_BOX)
    scale[axes] = ratio[axes]
    round_ = (types == mujoco.mjtGeom.mjGEOM_CYLINDER) | (types == mujoco.mjtGeom.mjGEOM_CAPSULE)
    scale[round_] = ratio[round_][:, [0, 0, 1]]
    return scale


def _subtree(model, body: int) -> list[int]:
    bodies = {body}
    for child in range(body + 1, model.nbody):
        if int(model.body_parentid[child]) in bodies:
            bodies.add(child)
    return sorted(bodies)


def _lights(model, data) -> list[dict]:
    """MuJoCo lights in the world at the initial state (the episode renderer adds a distant light per active one)."""
    lights = []
    for i in range(model.nlight):
        if hasattr(model, "light_type"):
            directional = int(model.light_type[i]) == int(mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
        else:
            directional = bool(model.light_directional[i])
        lights.append(
            {
                "pos": data.light_xpos[i].tolist(),
                "dir": data.light_xdir[i].tolist(),
                "directional": directional,
                "diffuse": model.light_diffuse[i].tolist(),
                "active": bool(model.light_active[i]),
            }
        )
    return lights


def prepare_isaac_job(
    episode_dir,
    out_dir,
    *,
    cameras=None,
    every: int = 1,
    frames=None,
    rgb_dir: str = "rgb",
    width: int | None = None,
    height: int | None = None,
    overwrite: bool = False,
    renderer: str = "RaytracedLighting",
    pbr: bool = True,
    texture_size: int = 2048,
    subsurface: bool = False,
    camera_fps: float | None = None,
    look: str = "classic",
    hdri: str | None = None,
    hdri_intensity: float = 1000.0,
    exposure: float = 0.0,
    light_seed: int | None = None,
    hdri_background: bool = True,
    poses=None,
    records=None,
) -> Path:
    """Write ``out_dir/scene/`` (export_scene), ``out_dir/frames.npz``, ``out_dir/records.json`` and
    ``out_dir/job.json`` for one episode; returns the job.json path. Nothing in the episode changes except, for rgb/,
    ``render_status`` "running". Frames whose PNGs all exist are left out unless ``overwrite``. ``look`` and the
    HDRI/exposure/seed options fill ``job["look"]`` (isaac_look.look_spec; classic leaves it empty).

    Side renders only (``rgb_dir`` other than rgb): ``poses`` (``poses(model, data)`` -> {name: (eye, forward, up,
    fovy)}, as camera_poses) replaces the manifest's cameras, e.g. a view the recording never stored (a camera named
    gr1_head hides the head as usual); ``records`` (dicts with frame_index, sample_index, sim_time) replaces the
    episode's frame schedule, e.g. one frame per agent decision.
    """
    from cooke.runtime.isaac_look import look_label, look_spec

    started = time.perf_counter()
    directory, out_dir = Path(episode_dir).resolve(), Path(out_dir)
    manifest = read_manifest(directory)
    canonical = rgb_dir == "rgb"
    if canonical and (poses is not None or records is not None):
        raise ValueError("poses and records change what the frames show: render them beside rgb/ (rgb_dir)")
    size = manifest.get("image_size") or [320, 240]
    width, height = int(width or size[0]), int(height or size[1])
    rgb_out = (directory / rgb_dir).resolve()
    rows = _episode_rows(directory)
    source = _RowSource(directory, rows)
    if records is None:
        records = frame_records(directory) or schedule_frames(manifest, rows, camera_fps)
    if not canonical:
        records = [dict(record, paths={}) for record in records]
    else:
        label = f"isaac:{renderer}{look_label(look, light_seed)}"
        check_renderer_mix(directory, manifest, records, label, width, height, overwrite)
    wanted = select_frames(records, every, frames)

    model, data = open_render_model(directory, RenderQuality.preset("mujoco"), manifest)
    initial = source(-1)
    load_recorded_state(model, data, initial, manifest["start_sim_time"])
    poser = poses or camera_poses_from_manifest(manifest)
    names = sorted(name for name in poser(model, data) if cameras is None or name in cameras)
    if not names:
        raise ValueError(f"{directory}: none of the cameras {cameras} exist in this episode")
    head = camera_settings_from_manifest(manifest)["gr1_head"] or Gr1HeadCamera()
    head_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, head.body)
    head_bodies = _subtree(model, head_body) if head_body >= 0 and head.hide_subtree else []
    hide_head = "gr1_head" in names and bool(head_bodies)
    groups = {"visible": [n for n in names if not (hide_head and n == "gr1_head")]}
    if hide_head:
        groups["head_hidden"] = ["gr1_head"]
    groups = {key: value for key, value in groups.items() if value}

    dyn_names = dynamic_geom_names(manifest)
    dyn_ids = np.array(
        [g for g in (mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in dyn_names) if g >= 0], dtype=int
    )
    dyn_ids = dyn_ids[model.geom_group[dyn_ids] <= 2] if len(dyn_ids) else dyn_ids
    authored = model.geom_size[dyn_ids].copy()

    from cooke.runtime.isaac_mirror_viewer import export_scene, scene_hash

    extra = f"episode pbr={bool(pbr)} texture_size={int(texture_size)} subsurface={bool(subsurface)} dyn=".encode()
    digest = scene_hash(model, extra + dyn_ids.tobytes())
    scene_dir = out_dir / "scene"
    stamp = scene_dir / "hash.txt"
    export_seconds = 0.0
    if not (stamp.is_file() and stamp.read_text().strip() == digest and (scene_dir / "scene.json").is_file()):
        begin = time.perf_counter()
        staging = out_dir / f"scene.tmp{os.getpid()}"
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        try:
            export_scene(
                model,
                data,
                staging,
                pbr=pbr,
                texture_size=texture_size,
                subsurface=subsurface,
                dynamic_geom_ids=dyn_ids,
            )
            (staging / "hash.txt").write_text(digest + "\n")
            shutil.rmtree(scene_dir, ignore_errors=True)
            staging.rename(scene_dir)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        export_seconds = time.perf_counter() - begin
    scene = json.loads((scene_dir / "scene.json").read_text())
    moving = np.array(scene["moving"], dtype=int)
    exported = {g["id"] for g in scene["geoms"] if g.get("dynamic")}
    dyn_keep = np.array([g in exported for g in dyn_ids], dtype=bool)
    dyn_ids, authored = dyn_ids[dyn_keep], authored[dyn_keep]
    dyn_types = model.geom_type[dyn_ids]

    todo = []
    for record in wanted:
        index = int(record["frame_index"])
        if overwrite or not all((rgb_out / name / f"{index:06d}.png").is_file() for name in names):
            todo.append(record)
    count, n_cam, n_dyn = len(todo), len(names), len(dyn_ids)
    arrays = {
        "frame_index": np.zeros(count, dtype=np.int64),
        "sample_index": np.zeros(count, dtype=np.int64),
        "sim_time": np.zeros(count),
        "body_pos": np.zeros((count, len(moving), 3)),
        "body_quat": np.zeros((count, len(moving), 4)),
        "dyn_ids": dyn_ids.astype(np.int64),
        "dyn_rgba": np.zeros((count, n_dyn, 4), dtype=np.float32),
        "dyn_pos": np.zeros((count, n_dyn, 3)),
        "dyn_scale": np.ones((count, n_dyn, 3), dtype=np.float32),
        "T_world_camera": np.zeros((count, n_cam, 4, 4)),
        "K": np.zeros((n_cam, 3, 3)),
        "fovy": np.zeros(n_cam),
        "head_hidden_bodies": np.array(head_bodies, dtype=np.int64),
    }
    cache: dict = {}
    by_index = {int(r["frame_index"]): r for r in todo}
    for k, record in enumerate(todo):
        row = source(record["sample_index"])
        load_recorded_state(model, data, row, record["sim_time"])
        apply_recorded_visuals(model, data, row, manifest, cache)
        arrays["frame_index"][k] = record["frame_index"]
        arrays["sample_index"][k] = record["sample_index"]
        arrays["sim_time"][k] = record["sim_time"]
        arrays["body_pos"][k] = data.xpos[moving]
        arrays["body_quat"][k] = data.xquat[moving]
        if n_dyn:
            arrays["dyn_rgba"][k] = _geom_rgba(model, dyn_ids)
            arrays["dyn_pos"][k] = model.geom_pos[dyn_ids]
            arrays["dyn_scale"][k] = _geom_scale(dyn_types, model.geom_size[dyn_ids], authored)
        poses = poser(model, data)
        calibration = calibrations(poses, width, height, names)
        for c, name in enumerate(names):
            arrays["T_world_camera"][k, c] = calibration[name]["T_world_camera"]
            if k == 0:
                arrays["K"][c] = calibration[name]["K"]
                arrays["fovy"][c] = poses[name][3]
        by_index[int(record["frame_index"])].setdefault("calibration", {}).update(calibration)
    for record in wanted:
        if int(record["frame_index"]) not in by_index and not set(names) <= set(record.get("calibration", {})):
            row = source(record["sample_index"])
            load_recorded_state(model, data, row, record["sim_time"])
            record.setdefault("calibration", {}).update(calibrations(poser(model, data), width, height, names))
    out_dir.mkdir(parents=True, exist_ok=True)
    look_job = look_spec(
        look,
        model,
        scene_dir,
        out_dir,
        str(directory),
        hdri=hdri,
        hdri_intensity=hdri_intensity,
        exposure=exposure,
        seed=light_seed,
        hdri_background=hdri_background,
    )
    np.savez_compressed(out_dir / "frames.npz", **arrays)
    (out_dir / "records.json").write_text(json.dumps(records))
    job = {
        "version": JOB_VERSION,
        "episode": str(directory),
        "rgb_out": str(rgb_out),
        "canonical": canonical,
        "width": width,
        "height": height,
        "cameras": names,
        "groups": groups,
        "scene_dir": str(scene_dir.resolve()),
        "scene_hash": digest,
        "frames": "frames.npz",
        "frame_count": count,
        "wanted": [int(r["frame_index"]) for r in wanted],
        "skipped": len(wanted) - count,
        "lights": _lights(model, data),
        "look": look_job,
        "overwrite": bool(overwrite),
        "prepare_seconds": round(time.perf_counter() - started, 2),
        "export_seconds": round(export_seconds, 2),
        "started_utc": _now(),
    }
    (out_dir / "job.json").write_text(json.dumps(job, indent=1))
    if canonical and count:
        set_render_status(directory, "running")
    return out_dir / "job.json"


def finish_isaac_job(job_path, settings: dict, error: str | None = None) -> dict:
    """Record which frames Isaac rendered (every camera's PNG present) in the episode, like the MuJoCo renderer.

    ``error`` (the batch's) is recorded only when frames of this job are missing; the status is then failed and a
    rerun renders just the missing frames."""
    job_path = Path(job_path)
    job = json.loads(job_path.read_text())
    directory, out = Path(job["episode"]), Path(job["rgb_out"])
    records = json.loads((job_path.parent / "records.json").read_text())
    names = job["cameras"]
    wanted = set(job["wanted"])
    log_file = job_path.parent / "render_log.json"
    log = json.loads(log_file.read_text()) if log_file.is_file() else {}
    missing = []
    for record in records:
        index = int(record["frame_index"])
        if index not in wanted:
            continue
        files = {name: out / name / f"{index:06d}.png" for name in names}
        if all(path.is_file() for path in files.values()):
            base = directory if job["canonical"] else out
            for name, path in files.items():
                record.setdefault("paths", {})[name] = str(path.relative_to(base))
        else:
            missing.append(index)
    complete = all(set(names) <= set(record.get("paths", {})) for record in records)
    if missing:
        error = error or f"Isaac Sim left {len(missing)} frame(s) without PNGs (first {missing[:5]}); see {DEFAULT_LOG}"
    else:
        error = None
    status = "failed" if error else ("done" if complete else "partial")
    seconds = float(log.get("render_seconds") or 0.0)
    rendered = int(log.get("frames") or 0)
    summary = {
        "episode": str(directory),
        "renderer": render_label(settings),
        "rgb_dir": str(out),
        "status": status,
        "frames": rendered,
        "skipped": job["skipped"],
        "scheduled": len(records),
        "cameras": names,
        "render_seconds": round(seconds, 3),
        "ms_per_frame": round(1000 * seconds / rendered, 2) if rendered else None,
        "frames_per_second": round(rendered / seconds, 2) if seconds else None,
        "prepare_seconds": job["prepare_seconds"],
    }
    entry = dict(summary, settings=settings, started_utc=job["started_utc"], finished_utc=_now(), error=error)
    record_render_result(directory, out, records, entry, settings, job["width"], job["height"], job["canonical"])
    return summary


def _run_isaac(jobs: list[Path], renderer, rt_subframes, spp, warmup, log_path: Path, progress: bool) -> int:
    """Run the Isaac Sim batch script once over ``jobs``; its output goes to ``log_path`` (progress lines echoed)."""
    batch = DEFAULT_JOB_ROOT / "jobs.json"
    batch.parent.mkdir(parents=True, exist_ok=True)
    batch.write_text(json.dumps([str(j) for j in jobs], indent=1))
    command = [
        str(isaac_python()),
        str(ISAAC_SCRIPT),
        "--jobs",
        str(batch),
        "--renderer",
        renderer,
        "--rt-subframes",
        str(rt_subframes),
        "--spp",
        str(spp),
        "--warmup",
        str(warmup),
        "--pidfile",
        str(DEFAULT_PIDFILE),
    ]
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "CONDA_PREFIX", "MUJOCO_GL")}
    env["OMNI_KIT_ACCEPT_EULA"] = "YES"
    with open(log_path, "w") as log:
        log.write("$ " + " ".join(command) + "\n")
        log.flush()
        process = subprocess.Popen(
            command, cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        try:
            for line in process.stdout:
                log.write(line)
                if progress and line.startswith("[isaac-render]"):
                    print(line.rstrip(), flush=True)
            return process.wait()
        except BaseException:
            process.terminate()
            try:
                process.wait(30)
            except subprocess.TimeoutExpired:
                process.kill()
            raise


def render_episodes(
    episodes,
    *,
    renderer: str = "RaytracedLighting",
    rt_subframes: int = 8,
    spp: int = 64,
    warmup: int = 20,
    width: int | None = None,
    height: int | None = None,
    cameras=None,
    every: int = 1,
    frames=None,
    rgb_dir: str = "rgb",
    overwrite: bool = False,
    camera_fps: float | None = None,
    progress: bool = True,
    keep_jobs: bool = False,
    log_path: Path | None = None,
    look: str = "classic",
    hdri: str | None = None,
    hdri_intensity: float = 1000.0,
    exposure: float = 0.0,
    light_seed: int | None = None,
    hdri_background: bool = True,
) -> list[dict]:
    """Render ``episodes`` in Isaac Sim with one Isaac start; returns one summary per episode (status failed with
    ``error`` for an episode that could not be prepared or rendered). Job folders are removed after a done render
    unless ``keep_jobs``. ``look`` and its options: see :func:`prepare_isaac_job`."""
    if renderer not in ISAAC_RENDERERS:
        raise ValueError(f"Isaac renderer must be one of {ISAAC_RENDERERS}")
    python = isaac_python()
    if not os.access(python, os.X_OK):
        raise FileNotFoundError(f"Isaac Sim python not found at {python} (set ISAAC_PY)")
    log_path = Path(log_path or DEFAULT_LOG)
    results, jobs = [], []
    for episode in episodes:
        try:
            job = prepare_isaac_job(
                episode,
                job_dir_for(episode),
                cameras=cameras,
                every=every,
                frames=frames,
                rgb_dir=rgb_dir,
                width=width,
                height=height,
                overwrite=overwrite,
                renderer=renderer,
                camera_fps=camera_fps,
                look=look,
                hdri=hdri,
                hdri_intensity=hdri_intensity,
                exposure=exposure,
                light_seed=light_seed,
                hdri_background=hdri_background,
            )
        except Exception as exc:
            results.append({"episode": str(episode), "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
            continue
        spec = json.loads(job.read_text())
        if progress:
            print(
                f"[isaac-render] prepared {Path(episode).name}: {spec['frame_count']} frame(s) x "
                f"{len(spec['cameras'])} camera(s) in {spec['prepare_seconds']:.1f}s",
                flush=True,
            )
        jobs.append((episode, job, spec))
    todo = [job for _, job, spec in jobs if spec["frame_count"]]
    code, error = 0, None
    if todo:
        begin = time.perf_counter()
        code = _run_isaac(todo, renderer, rt_subframes, spp, warmup, Path(log_path), progress)
        if code != 0:
            error = f"Isaac Sim exited with code {code}; see {log_path}"
        if progress:
            print(f"[isaac-render] Isaac Sim batch finished in {time.perf_counter() - begin:.1f}s (exit {code})")
    for episode, job, spec in jobs:
        size = (spec["width"], spec["height"])
        settings = isaac_settings(renderer, rt_subframes, spp, *size, look=spec.get("look"))
        summary = finish_isaac_job(job, settings, error)
        results.append(summary)
        if summary["status"] == "done" and not keep_jobs:
            shutil.rmtree(job.parent, ignore_errors=True)
    return results
