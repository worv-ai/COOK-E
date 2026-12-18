"""Render recorded episodes offline: the RGB of --record-render states episodes, or a higher-quality pass of any.

Usage:
  PYTHONPATH=. MUJOCO_GL=egl python scripts/tools/render_episode.py logs/hri_hotdog/<episode> --renderer mujoco-hq
  PYTHONPATH=. MUJOCO_GL=egl python scripts/tools/render_episode.py --pending logs/hri_hotdog --renderer mujoco-hq
  PYTHONPATH=. MUJOCO_GL=egl python scripts/tools/render_episode.py logs/hri_hotdog/<episode> --benchmark
  PYTHONPATH=. MUJOCO_GL=egl python scripts/tools/render_episode.py --pending logs/hri_hotdog --renderer isaac

Frames follow the episode's schedule (frames.jsonl, written in every record mode) and its stored cameras; each frame
shows the post-step state of its row, exactly like the live recorder. Rendering into rgb/ (the default) fills in
frames.jsonl and the manifest's render_status/render_settings/render_history; a rerun skips finished frames and
episodes, --overwrite renders again. --rgb-dir renders beside rgb/ (or anywhere) and leaves the episode's files alone.

--renderer isaac prepares every episode here (all MuJoCo work stays in this env), then starts Isaac Sim once
(~/isaacsim/python.sh or $ISAAC_PY, scripts/run/isaac/render_episode_isaac.py; log
/tmp/cooke_isaac_render.log) and records the result the same way.
"""

import json
from pathlib import Path
from typing import Literal

import tyro


def pending_episodes(root: Path) -> list[Path]:
    """Saved episodes under ``root`` whose RGB is not rendered yet (render_status other than done)."""
    found = []
    for manifest in sorted(Path(root).glob("*/manifest.json")):
        values = json.loads(manifest.read_text())
        status = values.get("render_status", "done" if values.get("camera_fps") else "pending")
        if values.get("status") == "saved" and status != "done":
            found.append(manifest.parent)
    return found


def main(
    episodes: tuple[Path, ...] = (),
    /,
    renderer: Literal["mujoco", "mujoco-hq", "isaac"] = "mujoco",
    width: int | None = None,
    height: int | None = None,
    cameras: tuple[str, ...] | None = None,
    every: int = 1,
    frames: tuple[int, ...] | None = None,
    rgb_dir: str = "rgb",
    overwrite: bool = False,
    pending: Path | None = None,
    benchmark: bool = False,
    benchmark_frames: int = 20,
    camera_fps: float | None = None,
    isaac_renderer: Literal["RaytracedLighting", "RealTimePathTracing", "PathTracing"] = "RaytracedLighting",
    rt_subframes: int = 8,
    spp: int = 64,
    isaac_warmup: int = 20,
    keep_isaac_jobs: bool = False,
    isaac_look: Literal["classic", "studio", "robodojo"] = "classic",
    isaac_hdri: str | None = None,
    isaac_hdri_intensity: float = 1000.0,
    isaac_hdri_background: bool = True,
    isaac_exposure: float = 0.0,
    isaac_light_seed: int | None = None,
    progress: bool = True,
) -> None:
    """Render episode folders written by the Viser "Start recording" flow.

    Args:
        episodes: Episode folders (logs/<dir>/<timestamp>_..._<id>).
        renderer: mujoco (the live recorder's look), mujoco-hq (2x supersampling, 8x MSAA, 8192 shadow maps, the
            physics headlight) or isaac (Isaac Sim RTX, --isaac-renderer; one Isaac Sim start for all episodes).
        width: Image width in pixels; default the episode's image_size.
        height: Image height in pixels; default the episode's image_size.
        cameras: Render only these cameras (the status then stays partial).
        every: Render every N-th scheduled frame (the status then stays partial).
        frames: Render only these frame indices (frames.jsonl frame_index).
        rgb_dir: Image folder relative to the episode (or absolute). rgb (default) is the episode's own images; any
            other folder is a side render with its own frames.jsonl and render.json.
        overwrite: Render frames whose PNGs exist, and replace rgb/ images of another renderer or size.
        pending: Also render every saved episode under this folder whose render_status is not done.
        benchmark: Time the mujoco and mujoco-hq presets on --benchmark-frames frames per episode; writes nothing.
        benchmark_frames: Frames timed per preset with --benchmark.
        camera_fps: Frame rate for episodes recorded without a stored schedule (older --no-record-cameras episodes).
        isaac_renderer: Isaac Sim RTX mode for --renderer isaac (RaytracedLighting: real-time RTX; PathTracing:
            about 10x slower, converged).
        rt_subframes: RTX subframes per Isaac frame (more converges lighting and antialiasing).
        spp: Samples per pixel for Isaac PathTracing.
        isaac_warmup: Isaac renders before each camera group's first frame (texture streaming, shaders).
        keep_isaac_jobs: Keep the prepared Isaac job folders (~/.cache/cooke/isaac_render/) after a
            finished render.
        isaac_look: Scene look of --renderer isaac. classic: plain lighting (untextured dome, one distant
            light per MuJoCo light). studio: RoboDojo-style scene content: textured Poly Haven HDRI dome, kitchen
            surface materials (roughness/metallic per surface, normal maps derived from the colour textures),
            reflections/translucency/indirect diffuse/AO on. robodojo: RoboDojo's own Isaac stage for scenes on
            RoboDojo's table (configs/kitchens/table.yaml): its HDRI dome at 1000, its room and ground in place of the MuJoCo room, its
            mahogany table MDL, no MuJoCo key lights, its "quality" RTX preset (isaac_look.robodojo_look; the HDRI,
            intensity, background and seed options do not apply, --isaac-exposure does).
        isaac_hdri: studio: Poly Haven HDRI id (downloaded once to assets/polyhaven/hdri/) or a .hdr/.exr path;
            default brown_photostudio_02, or a pool pick with --isaac-light-seed.
        isaac_hdri_intensity: studio: dome light intensity (RoboDojo uses 1000).
        isaac_hdri_background: studio: show the HDRI through the kitchen's open sides (else it only lights).
        isaac_exposure: studio and robodojo: exposure change in EV (+1 doubles the brightness).
        isaac_light_seed: studio: per-episode lighting variant (HDRI from a pool, dome rotation and intensity, key
            light strength and colour temperature), drawn from the seed and the episode name; default fixed.
        progress: Show a progress bar per episode.
    """
    from cooke.runtime import episode_render

    selected = list(dict.fromkeys([Path(e) for e in episodes] + (pending_episodes(pending) if pending else [])))
    if not selected and pending is not None and Path(pending).is_dir():
        print(json.dumps({"pending": str(pending), "status": "nothing to render"}))
        return
    if not selected:
        raise SystemExit(
            "No episodes: pass episode folders or --pending DIR" + (f" ({pending} is not a folder)" if pending else "")
        )
    if benchmark:
        for episode in selected:
            print(
                json.dumps(
                    episode_render.benchmark(episode, frames=benchmark_frames, width=width, height=height), indent=2
                )
            )
        return
    from cooke.runtime.isaac_look import look_label

    label = f"isaac:{isaac_renderer}{look_label(isaac_look, isaac_light_seed)}" if renderer == "isaac" else renderer
    failed, todo = [], []
    for episode in selected:
        manifest = episode_render.read_manifest(episode)
        settings = manifest.get("render_settings") or {}
        if (
            rgb_dir == "rgb"
            and not overwrite
            and manifest.get("render_status") == "done"
            and episode_render.render_label(settings) == label
            and cameras is None
            and (width or settings.get("width")) == settings.get("width")
            and (height or settings.get("height")) == settings.get("height")
        ):
            print(
                json.dumps({"episode": str(episode), "status": "skipped", "reason": f"already rendered with {label}"})
            )
            continue
        todo.append(episode)
    if renderer == "isaac":
        from cooke.runtime import isaac_episode_export

        if todo:
            try:
                results = isaac_episode_export.render_episodes(
                    todo,
                    renderer=isaac_renderer,
                    rt_subframes=rt_subframes,
                    spp=spp,
                    warmup=isaac_warmup,
                    width=width,
                    height=height,
                    cameras=cameras,
                    every=every,
                    frames=frames,
                    rgb_dir=rgb_dir,
                    overwrite=overwrite,
                    camera_fps=camera_fps,
                    progress=progress,
                    keep_jobs=keep_isaac_jobs,
                    look=isaac_look,
                    hdri=isaac_hdri,
                    hdri_intensity=isaac_hdri_intensity,
                    exposure=isaac_exposure,
                    light_seed=isaac_light_seed,
                    hdri_background=isaac_hdri_background,
                )
            except FileNotFoundError as exc:
                raise SystemExit(str(exc)) from None
            for result in results:
                print(json.dumps(result))
                if result["status"] == "failed":
                    failed.append(result["episode"])
        if failed:
            raise SystemExit(f"{len(failed)} episode(s) failed: {', '.join(failed)}")
        return
    quality = episode_render.RenderQuality.preset(renderer)
    for episode in todo:
        try:
            summary = episode_render.render_frames(
                episode,
                quality,
                width=width,
                height=height,
                cameras=cameras,
                every=every,
                frames=frames,
                rgb_dir=rgb_dir,
                overwrite=overwrite,
                progress=progress,
                camera_fps=camera_fps,
            )
        except Exception as exc:
            failed.append(str(episode))
            print(json.dumps({"episode": str(episode), "status": "failed", "error": f"{type(exc).__name__}: {exc}"}))
            continue
        print(json.dumps(summary))
    if failed:
        raise SystemExit(f"{len(failed)} episode(s) failed: {', '.join(failed)}")


if __name__ == "__main__":
    tyro.cli(main)
