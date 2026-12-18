"""Render recorded episodes in Isaac Sim RTX, headless, from jobs prepared in the teleop env.

Runs under Isaac Sim's own Python (~/isaacsim/python.sh), never the teleop env, and never opens an episode's .mjb
(Isaac bundles an older MuJoCo): cooke/runtime/isaac_episode_export.py prepares each
episode (exported scene, frames.npz with body poses, dynamic geoms and camera poses, job.json). Optional (the default
renderer is plain MuJoCo); normally started by scripts/tools/render_episode.py --renderer isaac, or by hand:
    ~/isaacsim/python.sh scripts/run/isaac/render_episode_isaac.py --jobs ~/.cache/cooke/isaac_render/jobs.json

Per job: the stage is built by mirror_scene.Scene (the classic stage: sunlight template, dome light), plus one
distant light per active MuJoCo light; each camera group (all cameras with the GR1 head visible, then gr1_head with the
head hidden) gets Replicator render products, and every frame is posed and stepped with the timeline paused, so the
output is deterministic. PNGs go to <rgb_out>/<camera>/%06d.png; frames whose PNGs exist are skipped (resume).

A job's "look" (cooke/runtime/isaac_look.py; empty = classic) switches to the studio look:
the dome gets the HDRI texture, intensity and rotation, the template sun is off, the MuJoCo key lights take the
variant's scale and colour temperature, all lights scale by 2**exposure, kitchen surfaces take the job's roughness,
metallic and normal maps, and the RTX features in mirror_scene.STUDIO_RTX are switched on. The robodojo look also
replaces the MuJoCo room with RoboDojo's room and ground, binds RoboDojo's table MDL and sets RoboDojo's RTX preset
(job["look"]["stage"] and ["rtx"]). The look code is mirror_scene.load_record_stage / add_backdrop / apply_look.
"""

import argparse
import json
import os
import sys
import time

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--jobs", required=True, help="JSON list of job.json paths")
parser.add_argument(
    "--renderer", default="RaytracedLighting", choices=["RaytracedLighting", "RealTimePathTracing", "PathTracing"]
)
parser.add_argument("--rt-subframes", type=int, default=8, help="RTX subframes rendered per captured frame")
parser.add_argument("--spp", type=int, default=64, help="PathTracing samples per pixel per frame")
parser.add_argument("--warmup", type=int, default=20, help="Renders before a group's first frame (textures, shaders)")
parser.add_argument("--light-intensity", type=float, default=1400.0, help="Distant light per unit MuJoCo diffuse")
parser.add_argument("--dome-intensity", type=float, default=600.0, help="Dome light (the classic look's 600)")
parser.add_argument(
    "--sun-scale",
    type=float,
    default=0.0,
    help="Scale of the stage template's oblique sun; 0 (default) leaves only the dome and the MuJoCo lights",
)
parser.add_argument(
    "--mirror-look",
    action="store_true",
    help="Classic materials (MuJoCo colours used as linear, ior 1 translucency); default: MuJoCo "
    "colours read as sRGB and default-ior translucency, closer to the MuJoCo recordings",
)
parser.add_argument(
    "--antialiasing",
    default="dlaa",
    choices=["dlaa", "dlss", "taa", "fxaa", "none"],
    help="Real-time antialiasing: dlaa (default, native resolution) or Kit's dlss (renders below the image size)",
)
parser.add_argument(
    "--reset-history",
    action="store_true",
    help="Drop RTX's temporal history before every frame (mirror_scene.reset_temporal_history) for every job; without "
    "it only jobs with reset_history (the live server's records, sidebyside/isaac_live.write_job) do, so their "
    "re-render matches the live images. Such frames skip a look's history workarounds (rt_subframes floor, "
    "offline_rtx: robodojo's 64 subframes without the DL denoiser)",
)
parser.add_argument("--pidfile", default=None, help="Write this process's PID here at startup")
args, _unknown = parser.parse_known_args()
if args.rt_subframes < 1 or args.spp < 1 or args.warmup < 0:
    parser.error("--rt-subframes and --spp must be positive, --warmup non-negative")
if args.pidfile:
    with open(args.pidfile, "w") as f:
        f.write(str(os.getpid()))
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
with open(args.jobs) as f:
    job_paths = json.load(f)

started = time.perf_counter()
from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp(
    {
        "headless": True,
        "renderer": args.renderer,
        "width": 256,
        "height": 256,
        "extra_args": ["--/rtx/raytracing/fractionalCutoutOpacity=true", "--/isaac/startup/ros_bridge_extension="],
    }
)

import numpy as np  # noqa: E402
from isaacsim.core.utils.extensions import enable_extension  # noqa: E402

enable_extension("omni.replicator.core")
app.update()
import omni.replicator.core as rep  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mirror_scene  # noqa: E402  (the stage and the episode look)

startup_seconds = time.perf_counter() - started
print(f"[isaac-render] Isaac Sim up in {startup_seconds:.1f}s ({args.renderer})", flush=True)


def grab(annotator):
    """RGB (h, w, 3) of an annotator after a step; retried with extra steps while Replicator has no data yet."""
    for _ in range(10):
        image = annotator.get_data()
        if getattr(image, "ndim", 0) == 3 and image.size:
            return np.asarray(image)[:, :, :3]
        rep.orchestrator.step(rt_subframes=1, pause_timeline=True)
    raise RuntimeError("Replicator returned no image")


def pose_frame(scene, frames, k, cameras, index_of) -> None:
    scene.set_body_poses(frames["body_pos"][k], frames["body_quat"][k])
    if len(frames["dyn_ids"]):
        scene.set_dynamic(frames["dyn_ids"], frames["dyn_rgba"][k], frames["dyn_pos"][k], frames["dyn_scale"][k])
    for name in cameras:
        scene.set_camera_pose(name, frames["T_world_camera"][k, index_of[name]])


def render_job(job_path: str, scene) -> tuple:
    job_dir = os.path.dirname(os.path.abspath(job_path))
    with open(job_path) as f:
        job = json.load(f)
    frames = dict(np.load(os.path.join(job_dir, job["frames"])))
    look = job.get("look") or {}
    reset_history = bool(args.reset_history or job.get("reset_history"))
    subframes = args.rt_subframes if reset_history else max(args.rt_subframes, int(look.get("rt_subframes") or 0))
    offline_rtx = {} if reset_history else dict(look.get("offline_rtx") or {})
    log = {"job": job_path, "renderer": args.renderer, "rt_subframes": subframes, "groups": {}}
    log["reset_history"] = reset_history
    log["look"] = {key: look.get(key) for key in ("name", "seed", "lighting", "hdri_path", "exposure")} if look else {}
    look_key = json.dumps([look.get("name"), look.get("surfaces") or {}, look.get("stage") or {}], sort_keys=True)
    if scene is None or scene.hash != job["scene_hash"] or getattr(scene, "look_key", None) != look_key:
        scene, stage_log = mirror_scene.load_record_stage(
            job["scene_dir"],
            job["scene_hash"],
            app,
            lights=job.get("lights", []),
            look=look,
            renderer=args.renderer,
            antialiasing=args.antialiasing,
            light_intensity=args.light_intensity,
            dome_intensity=args.dome_intensity,
            sun_scale=args.sun_scale,
            mirror_look=args.mirror_look,
            spp=args.spp,
            rt_subframes=subframes,
        )
        scene.look_key = look_key
        log.update(stage_log)
        print(f"[isaac-render] lights {log['lights']}; settings {log['rtx_settings']}", flush=True)
        log["scene_load_seconds"] = round(scene.load_seconds, 2)
        print(
            f"[isaac-render] scene {len(scene.meta['geoms'])} geoms, {len(scene.meta['moving'])} moving bodies "
            f"loaded in {scene.load_seconds:.1f}s",
            flush=True,
        )
    import carb.settings

    settings = carb.settings.get_settings()
    for key, value in OFFLINE_RESTORE.items():
        if value is not None:
            settings.set(key, value)
    OFFLINE_RESTORE.clear()
    for key, value in offline_rtx.items():
        OFFLINE_RESTORE[key] = settings.get(key)
        settings.set(key, value)
    if offline_rtx:
        log["offline_rtx"] = offline_rtx
    if look:
        log["lights"] = mirror_scene.apply_look(scene, look)
        log["surfaces"] = len(look.get("surfaces") or {})
        print(f"[isaac-render] {look['name']} look {log['look']['lighting']}; lights {log['lights']}", flush=True)
    width, height, rgb_out = int(job["width"]), int(job["height"]), job["rgb_out"]
    names = job["cameras"]
    index_of = {name: i for i, name in enumerate(names)}
    count = len(frames["frame_index"])
    head = frames["head_hidden_bodies"]
    total_frames, total_seconds = 0, 0.0
    for group, cameras in job["groups"].items():
        paths = {name: scene.add_camera(name, frames["fovy"][index_of[name]], width, height) for name in cameras}
        for name in cameras:
            os.makedirs(os.path.join(rgb_out, name), exist_ok=True)
        products, annotators = {}, {}
        for name in cameras:
            products[name] = rep.create.render_product(paths[name], (width, height))
            annotators[name] = rep.AnnotatorRegistry.get_annotator("rgb")
            annotators[name].attach(products[name])
        scene.set_subtree_visible(head, group != "head_hidden")
        todo = [
            k
            for k in range(count)
            if job.get("overwrite")
            or not all(
                os.path.isfile(os.path.join(rgb_out, n, f"{int(frames['frame_index'][k]):06d}.png")) for n in cameras
            )
        ]
        begin = time.perf_counter()
        if todo:
            pose_frame(scene, frames, todo[0], cameras, index_of)
            for _ in range(args.warmup):
                rep.orchestrator.step(rt_subframes=1, pause_timeline=True)
        warmup_seconds = time.perf_counter() - begin
        begin = time.perf_counter()
        for n, k in enumerate(todo):
            pose_frame(scene, frames, k, cameras, index_of)
            if reset_history:
                mirror_scene.reset_temporal_history()
            rep.orchestrator.step(rt_subframes=subframes, pause_timeline=True)
            index = int(frames["frame_index"][k])
            for name in cameras:
                Image.fromarray(grab(annotators[name])).save(os.path.join(rgb_out, name, f"{index:06d}.png"))
            if n % 50 == 0 or n == len(todo) - 1:
                elapsed = time.perf_counter() - begin
                print(
                    f"[isaac-render] {os.path.basename(job['episode'])} {group}: frame {n + 1}/{len(todo)} "
                    f"({1000 * elapsed / (n + 1):.0f} ms/frame, {len(cameras)} camera(s))",
                    flush=True,
                )
        seconds = time.perf_counter() - begin
        for name in cameras:
            annotators[name].detach([products[name]])
            products[name].destroy()
        scene.set_subtree_visible(head, True)
        log["groups"][group] = {
            "cameras": cameras,
            "frames": len(todo),
            "seconds": round(seconds, 3),
            "warmup_seconds": round(warmup_seconds, 3),
            "ms_per_frame": round(1000 * seconds / len(todo), 2) if todo else None,
        }
        total_frames = max(total_frames, len(todo))
        total_seconds += seconds
    log.update(frames=total_frames, render_seconds=round(total_seconds, 3), startup_seconds=round(startup_seconds, 2))
    with open(os.path.join(job_dir, "render_log.json"), "w") as f:
        json.dump(log, f, indent=1)
    return scene, log


OFFLINE_RESTORE = {}
scene = None
failures = 0
for job_path in job_paths:
    try:
        scene, log = render_job(job_path, scene)
        print(f"[isaac-render] done {job_path}: {json.dumps(log['groups'])}", flush=True)
    except Exception as exc:
        import traceback

        traceback.print_exc()
        print(f"[isaac-render] FAILED {job_path}: {exc!r}", flush=True)
        failures += 1
        scene = None
try:
    rep.orchestrator.wait_until_complete()
except Exception:
    pass
app.close()
sys.exit(1 if failures else 0)
