from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess


TABLE_VIEW = os.environ.get("REPLAY_TABLE_VIEW", "overhead")
TABLE_CAM = (
    [float(v) for v in os.environ["REPLAY_TABLE_CAM"].split(",")] if os.environ.get("REPLAY_TABLE_CAM") else None
)
PARTNER_EYES = os.environ.get("REPLAY_PARTNER_EYES") == "1"
ROBOT_CAMS = os.environ.get("REPLAY_ROBOT_CAMS") == "1"
HUMAN_ROW = os.environ.get("REPLAY_HUMAN_ROW") == "1"


VIDEO_PROFILES = {
    "standard": dict(height=1080, fps=30, camera_size=640, crf=20, preset="fast"),
    "share": dict(height=720, fps=15, camera_size=384, crf=28, preset="veryfast"),
    "preview": dict(height=540, fps=10, camera_size=256, crf=30, preset="ultrafast"),
}
ENCODER_PRESETS = ("ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow")


def video_settings(profile="standard", *, mode="dialogue", **overrides):
    """Presentation/encoding only; simulation clocks, evidence and scores stay unchanged."""
    settings = dict(VIDEO_PROFILES[profile])
    if mode == "grid":
        settings["height"] = 480
        settings["fps"] = None
    settings.update({key: value for key, value in overrides.items() if value is not None})
    if settings["fps"] is not None and not 1 <= settings["fps"] <= 60:
        raise ValueError("fps must be between 1 and 60")
    if not 144 <= settings["height"] <= 2160 or settings["height"] % 2:
        raise ValueError("height must be even and between 144 and 2160")
    if not 128 <= settings["camera_size"] <= 2048:
        raise ValueError("camera-size must be between 128 and 2048")
    if not 0 <= settings["crf"] <= 51 or settings["preset"] not in ENCODER_PRESETS:
        raise ValueError("invalid H.264 CRF or encoder preset")
    return dict(profile=profile, **settings)


def output_size(width, height, target_height):
    return round(width * target_height / height / 2) * 2, target_height


def ffmpeg_path() -> str:
    """Use the installed encoder, or the existing imageio-ffmpeg package."""
    executable = shutil.which("ffmpeg")
    if executable is None:
        import imageio_ffmpeg

        executable = imageio_ffmpeg.get_ffmpeg_exe()
    return executable


def human_grid(view, data, renderer, option, skin=None):
    """Draw the existing head/left wrist/right wrist/top layout as RGB bytes. ``skin``: (view, renderer) of the
    skinned avatar (REPLAY_SKINNED) for the head and top views; the robot's wrist cameras keep ``view``."""
    import mujoco
    import numpy as np

    from cooke.human.scripted_human import human_eye_pose

    model, render_data = view.model, view.sync(data)
    free_renderer, free_data = (skin[1], skin[0].sync(data)) if skin is not None else (renderer, render_data)

    def free(lookat, distance, azimuth, elevation):
        camera = mujoco.MjvCamera()
        camera.lookat[:] = lookat
        camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
        free_renderer.update_scene(free_data, camera=camera, scene_option=option)
        return free_renderer.render().copy()

    def named(name):
        renderer.update_scene(render_data, camera=model.camera(name).id, scene_option=option)
        return renderer.render().copy()

    eye = human_eye_pose(model, render_data).get("cam_human")
    if eye is not None:
        position, forward, _, _ = eye
        head = free(
            position + forward * 0.5,
            0.5,
            math.degrees(math.atan2(forward[1], forward[0])),
            math.degrees(math.asin(float(np.clip(forward[2], -1, 1)))),
        )
    else:
        head = np.zeros((240, 320, 3), np.uint8)
    top = free(np.array([0.62, 0.0, 0.0]), 1.55, 180.0, -89.0)
    grid = np.concatenate(
        [
            np.concatenate([head, named("eye_in_left_hand")], axis=1),
            np.concatenate([named("eye_in_right_hand"), top], axis=1),
        ],
        axis=0,
    )
    return np.ascontiguousarray(grid).tobytes()


ROOM_WALL_BODY = re.compile(r"^kitchen_\w*wall\w*_room_main$")


def room_wall_groups(model, render_model):
    """(physics geom ids, render-model groups) of the room's wall geoms, matched by name. Replays draw the walls in the
    render model's own groups whatever a recording says: Canapé's pair_run moved them to the hidden group 5 in the
    physics model of older recordings, so the recorded geom_group hid the walls the robot's cameras showed live."""
    import mujoco
    import numpy as np

    ids, groups = [], []
    for g in range(model.ngeom):
        name = model.geom(g).name
        if not name or not ROOM_WALL_BODY.match(model.body(int(model.geom_bodyid[g])).name or ""):
            continue
        target = mujoco.mj_name2id(render_model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if target >= 0:
            ids.append(g)
            groups.append(render_model.geom_group[target])
    return np.asarray(ids, int), np.asarray(groups, model.geom_group.dtype)


class StateFrames:
    """Sequential Recorder frames at requested relative times; no physics steps."""

    def __init__(self, folder: Path, *, presentation=False, camera_size=640, hide_stations=False, skinned=None):
        """``skinned`` (default: REPLAY_SKINNED=1): the presentation views show the skinned avatar (skinned_replay)."""
        import mujoco

        from cooke.human.avatar_video import AvatarView
        from cooke.runtime.episode_runtime import apply_state, iter_states, load_recording

        self.model, self.data, render_model, metadata = load_recording(folder)
        self.hidden_stations = [
            i
            for i in range(self.model.ngeom)
            if hide_stations
            and (name := self.model.geom(i).name).endswith("_marker")
            and mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name[:-7] + "_region") >= 0
        ]
        self.fps = float(metadata["state_hz"])
        self.origin = float(metadata["time_origin_s"])
        self.duration = float(metadata["last_time_s"]) - self.origin
        if not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("recording state_hz must be positive")
        self.apply = apply_state
        self.view = AvatarView(self.model, render_model, preserve_wrist_volume=False)
        self.room_walls, self.room_wall_groups = room_wall_groups(self.model, render_model)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = [0, 1, 1, 0, 0, 0]
        self.option.sitegroup[:] = 0
        self.states = iter(iter_states(folder))
        self.pending = next(self.states, None)
        self.camera_size = camera_size
        self.camera_width = 640 if ROBOT_CAMS or HUMAN_ROW else round(camera_size * 4 / 3 / 2) * 2
        self.camera_height = 480 if ROBOT_CAMS or HUMAN_ROW else camera_size
        if presentation:
            render_model.vis.global_.offwidth = self.camera_width
            render_model.vis.global_.offheight = camera_size
            if ROBOT_CAMS or HUMAN_ROW:
                render_model.vis.global_.offwidth = max(camera_size, 640)
                render_model.vis.global_.offheight = max(camera_size, 480)
        self.renderer = (
            mujoco.Renderer(render_model, camera_size, camera_size)
            if presentation
            else mujoco.Renderer(render_model, 240, 320)
        )
        self.robot_renderer = (
            mujoco.Renderer(render_model, self.camera_height, self.camera_width) if presentation else None
        )
        self.skin_view = self.skin_renderer = None
        if skinned is None:
            skinned = os.environ.get("REPLAY_SKINNED") == "1"
        if skinned:
            from skinned_replay import presentation_model

            skin_source = Path(os.environ.get("COOKE_TRUSTED_SKIN_SOURCE") or folder)
            skin_model = presentation_model(skin_source, self.model, render_model)
            size, offscreen = skin_model.vis.global_, render_model.vis.global_
            size.offwidth = max(size.offwidth, offscreen.offwidth)
            size.offheight = max(size.offheight, offscreen.offheight)
            self.skin_view = AvatarView(self.model, skin_model)
            self.skin_renderer = (
                mujoco.Renderer(skin_model, camera_size, camera_size)
                if presentation
                else mujoco.Renderer(skin_model, 240, 320)
            )
        self.current = self.pixels = None
        self.requested = -math.inf

    def advance(self, relative_time: float):
        """Hold the last measured state across gaps, preserving sparse visual updates."""
        if relative_time < self.requested - 1e-9:
            raise ValueError("replay frame requests must be nondecreasing")
        self.requested = relative_time
        while self.pending is not None and self.pending["time"] <= self.origin + relative_time + 1e-9:
            row = self.pending
            if self.current is not None and row["time"] < self.current - 1e-9:
                raise ValueError("recorded state times must be nondecreasing")
            self.apply(self.model, self.data, row)
            self.current, self.pixels = row["time"], None
            self.pending = next(self.states, None)
        if self.current is None:
            raise ValueError("no recorded state covers the requested time")

        self.model.geom_rgba[self.hidden_stations, 3] = 0
        self.model.geom_group[self.room_walls] = self.room_wall_groups

    def at(self, relative_time: float) -> bytes:
        self.advance(relative_time)
        if self.pixels is None:
            skin = (self.skin_view, self.skin_renderer) if self.skin_view is not None else None
            self.pixels = human_grid(self.view, self.data, self.renderer, self.option, skin)
        return self.pixels

    def panels_at(self, relative_time: float):
        """The original three-column presentation cameras, focused on the current work area."""
        import mujoco

        self.advance(relative_time)
        if self.pixels is None:
            render_data = self.view.sync(self.data)
            if self.skin_view is not None:
                show_data, show = self.skin_view.sync(self.data), self.skin_renderer
            else:
                show_data, show = render_data, self.renderer
            panels = {}
            from cooke.human.scripted_human import human_eye_pose
            import numpy as np

            def eye_panel(eye):
                position, forward, _, _ = eye
                camera = mujoco.MjvCamera()
                camera.lookat[:] = position + forward * 0.5
                camera.distance = 0.5
                camera.azimuth = math.degrees(math.atan2(forward[1], forward[0]))
                camera.elevation = math.degrees(math.asin(float(np.clip(forward[2], -1, 1))))
                show.update_scene(show_data, camera=camera, scene_option=self.option)
                return show.render().copy()

            eye = human_eye_pose(self.view.model, render_data).get("cam_human")
            if ROBOT_CAMS:
                for name in ("cam_left_wrist", "cam_right_wrist"):
                    try:
                        self.renderer.update_scene(render_data, camera=name, scene_option=self.option)
                        panels[name] = self.renderer.render().copy()
                    except ValueError:
                        panels[name] = np.full((640, 640, 3), 235, dtype=np.uint8)
                if self.robot_renderer is not None:
                    for name in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
                        try:
                            self.robot_renderer.update_scene(render_data, camera=name, scene_option=self.option)
                            panels["rc_" + name] = self.robot_renderer.render().copy()
                        except ValueError:
                            panels["rc_" + name] = np.full((480, 640, 3), 235, dtype=np.uint8)
            if HUMAN_ROW and not PARTNER_EYES and self.robot_renderer is not None:
                try:
                    self.robot_renderer.update_scene(render_data, camera="cam_head", scene_option=self.option)
                    panels["rc_cam_head"] = self.robot_renderer.render().copy()
                except ValueError:
                    pass
            if eye is not None:
                panels["human"] = eye_panel(eye)
            else:
                panels["human"] = np.full((self.camera_size, self.camera_size, 3), 235, dtype=np.uint8)
            try:
                self.robot_renderer.update_scene(render_data, camera="cam_head", scene_option=self.option)
                panels["robot"] = self.robot_renderer.render().copy()
            except ValueError:
                panels["robot"] = np.full((self.camera_size, self.camera_size, 3), 235, dtype=np.uint8)
                head = mujoco.mj_name2id(self.view.model, mujoco.mjtObj.mjOBJ_BODY, "other__head_pitch")
                if PARTNER_EYES and head >= 0:
                    from cooke.human.scripted_human import _eye_offset_cached

                    offset, direction = (np.asarray(v) for v in _eye_offset_cached())
                    R = render_data.xmat[head].reshape(3, 3)
                    forward = R @ direction
                    panels["robot"] = eye_panel((render_data.xpos[head] + R @ offset, forward / np.linalg.norm(forward),
                                                 None, None))  # fmt: skip
            camera = mujoco.MjvCamera()
            if TABLE_VIEW in ("side", "diagonal") and TABLE_CAM is not None:
                camera.lookat[:] = TABLE_CAM[:3]
                camera.distance, camera.azimuth, camera.elevation = TABLE_CAM[3:6]
            elif TABLE_VIEW == "side":
                camera.lookat[:] = [0.55, 0.0, 0.35]
                camera.distance, camera.azimuth, camera.elevation = 2.0, 90, -25
            elif TABLE_VIEW == "diagonal":
                camera.lookat[:] = [0.55, 0.0, 0.2]
                camera.distance, camera.azimuth, camera.elevation = 2.1, 235, -30
            else:
                camera.lookat[:] = [0.62, 0.0, 0.0]
                camera.distance, camera.azimuth, camera.elevation = 1.55, 90, -89
            show.update_scene(show_data, camera=camera, scene_option=self.option)
            panels["top"] = show.render().copy()
            if HUMAN_ROW and not PARTNER_EYES and "rc_cam_head" not in panels:
                above = mujoco.MjvCamera()
                above.lookat[:] = TABLE_CAM[:3] if TABLE_CAM is not None else [0.62, 0.0, 0.0]
                above.distance, above.azimuth, above.elevation = 1.8, 90, -89
                show.update_scene(show_data, camera=above, scene_option=self.option)
                panels["above"] = show.render().copy()
            self.pixels = panels
        return self.pixels

    def named_at(self, relative_time, camera="cam_head"):
        """Render the named camera at 4:3 without presentation-panel cropping."""
        self.advance(relative_time)
        render_data = self.view.sync(self.data)
        self.robot_renderer.update_scene(render_data, camera=camera, scene_option=self.option)
        return self.robot_renderer.render().copy()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            self.renderer.close()
            if self.robot_renderer is not None:
                self.robot_renderer.close()
            if self.skin_renderer is not None:
                self.skin_renderer.close()
        finally:
            close = getattr(self.states, "close", None)
            if close is not None:
                close()


@contextmanager
def video_writer(out: Path, width: int, height: int, fps: float, *, video=None):
    """Close the encoder on every exit and report encoder failures."""
    command = [
        ffmpeg_path(),
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-preset",
        video["preset"] if video else "fast",
        "-crf",
        str(video["crf"]) if video else "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
    ]
    if video and video["height"] != height:
        target_w, target_h = output_size(width, height, video["height"])
        command += ["-vf", f"scale={target_w}:{target_h}:flags=lanczos"]
    command.append(str(out))
    out.parent.mkdir(parents=True, exist_ok=True)
    pipe = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        yield pipe.stdin
    finally:
        try:
            pipe.stdin.close()
        except BrokenPipeError:
            pass
        returncode = pipe.wait()
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)


def playback_frames(duration, speed, fps, times, update_times=()):
    """One simulation-to-video clock for dialogue and standalone camera exports."""
    segments, previous = [], 0.0
    for t in sorted(set(list(times) + list(update_times) + [min(duration, u + 3) for u in update_times] + [duration])):
        factor = 1.0 if any(u <= previous < u + 3 for u in update_times) else speed
        segments.append(("move", previous, t, (t - previous) / factor))
        if t in times:
            segments.append(("hold", t, t, 0.5))
        previous = t
    frames = []
    for kind, left, right, length in segments:
        for k in range(math.ceil(length * fps)):
            frames.append(left if kind == "hold" else min(right, left + (right - left) * k / max(length * fps, 1)))
    frames.append(duration)
    return frames


def replay(
    folder: Path, out: Path, *, start=0.0, end=None, limit=None, speed=1.0, video=None, hide_stations=False
) -> int:
    """Replay at recorded Hz; start/end are seconds from the recorded time origin."""
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError("playback speed must be positive")
    with StateFrames(folder, hide_stations=hide_stations) as scene:
        fps = (video or {}).get("fps") or scene.fps
        if start > scene.duration + 1e-9:
            raise ValueError("no recorded states cover the requested interval")
        count = 0
        with video_writer(out, 640, 480, fps, video=video) as stream:
            while limit is None or count < limit:
                time = start + count * speed / fps
                if time > scene.duration + 1e-9 or (end is not None and time >= end - 1e-9):
                    break
                stream.write(scene.at(time))
                count += 1
    if not count:
        raise ValueError("no recorded states cover the requested interval")
    return count


def camera_replay(folder, out, *, timing_json, camera="cam_head", video=None, hide_stations=False):
    """Rerender a full camera view on an existing dialogue video's exact clock."""
    timing = json.loads(timing_json.read_text())
    if Path(timing["run"]).resolve() != folder.resolve():
        raise ValueError("timing JSON belongs to a different episode")
    fps = timing["fps"]
    duration = timing["end_sim_s"]
    times = [event["t"] for event in timing["messages"]]
    updates = [
        float(event["t"])
        for event in timing.get("story", {}).get("updates", [])
        if "t" in event and 0 <= float(event["t"]) <= duration
    ]
    frames = playback_frames(duration, timing["speed"], fps, times, updates)
    expected = timing.get("camera_output_seconds")
    if expected is not None and abs((len(frames) + 3 * fps) / fps - expected) > 1 / fps:
        raise ValueError("camera timeline differs from the existing dialogue export")
    from cooke.evaluation.run_metrics import write_metrics

    write_metrics(folder, committed=True)
    with StateFrames(
        folder, presentation=True, camera_size=video["camera_size"], hide_stations=hide_stations, skinned=False
    ) as scene:
        with video_writer(
            out, scene.camera_width, scene.camera_height, fps, video=dict(video, height=scene.camera_height)
        ) as stream:
            for t in frames:
                pixels = scene.named_at(t, camera)
                stream.write(pixels.tobytes())
            for _ in range(3 * fps):
                stream.write(pixels.tobytes())
        dimensions = [scene.camera_width, scene.camera_height]
    out.with_suffix(".json").write_text(
        json.dumps(
            dict(
                run=str(folder),
                camera=camera,
                dimensions=dimensions,
                fps=fps,
                output_frames=len(frames) + 3 * fps,
                output_seconds=(len(frames) + 3 * fps) / fps,
                timing_source=str(timing_json),
                view="uncropped 4:3 named-camera state replay",
                metrics=str(folder / "metrics.json"),
            ),
            indent=2,
        )
    )
    return len(frames) + 3 * fps
