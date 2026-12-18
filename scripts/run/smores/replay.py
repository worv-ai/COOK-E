"""Adapt native Solo records to the shared formatter without editing original evidence."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]
PAIR_TABLE_CAM = ".61,0,-.1,2.6,270,-28"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def original_hashes(folder):
    return {str(path.relative_to(folder)): digest(path) for path in sorted(folder.rglob("*"))
            if path.is_file()}


def verify_render_model(physics, render):
    """Check named native state/geometry contracts under a visual-only avatar overlay."""
    import numpy as np
    from cooke.human.avatar_video import map_geom_ids
    geom_mapping = map_geom_ids(physics, render, range(physics.ngeom))
    errors = []
    checks = 0
    for kind, count, fields in (
        ("body", physics.nbody, ("pos", "quat", "mass", "inertia")),
        ("joint", physics.njnt, ("type", "qposadr", "dofadr", "range", "pos", "axis")),
        ("actuator", physics.nu, ("trnid", "gear", "gainprm", "biasprm", "ctrlrange")),
        ("geom", physics.ngeom, ("type", "size", "pos", "quat")),
    ):
        for i in range(count):
            source = getattr(physics, kind)(i)
            if kind == "geom" and not (physics.geom_contype[i] or physics.geom_conaffinity[i]):
                continue
            try:
                target = render.geom(geom_mapping[i]) if kind == "geom" else getattr(render, kind)(source.name)
                for field in fields:
                    if not np.allclose(getattr(source, field), getattr(target, field), atol=1e-10, rtol=0):
                        errors.append(f"{kind}/{source.name}/{field}")
                    checks += 1
            except KeyError:
                errors.append(f"missing {kind}/{source.name}")
    if errors:
        raise RuntimeError("textured render changed native body/joint/actuator/collision geometry: " + repr(errors[:20]))
    return dict(passed=True, named_native_field_checks=checks,
                state_layout={field: [getattr(physics, field), getattr(render, field)]
                              for field in ("nq", "nv", "nu", "nmocap", "neq")},
                texture_count=int(render.ntex), purpose="render-only avatar overlay; physics model is retained")


def show_task_geoms(render_model):
    """Task props use MuJoCo's default group0; the common video shows groups1/2.

    Promote only this task's render geoms, keeping Robot collision/debug groups
    and the original physical model/recording unchanged.
    """
    ids = [g for g in range(render_model.ngeom)
           if (render_model.geom(g).name or "").startswith("prop_") and render_model.geom_group[g] == 0]
    render_model.geom_group[ids] = 2
    return len(ids)


def prepare(original, derived):
    import mujoco
    from cooke.human.avatar_video import AvatarView
    from cooke.runtime.episode_runtime import load_recording

    if original == derived or original in derived.parents:
        raise ValueError("presentation directory must be separate from original evidence")
    before = original_hashes(original)
    derived.mkdir(parents=True, exist_ok=False)
    episode = json.loads((original / "episode.json").read_text())
    model, _, render_model, metadata = load_recording(original)
    states = derived / "states"
    states.mkdir()
    for name in [metadata["physics_model"], *metadata["chunks"]]:
        (states / name).symlink_to(original / "states" / name)
    if metadata["render_model"] != metadata["physics_model"]:
        (states / "render.mjb").symlink_to(original / "states" / metadata["render_model"])
    else:
        scene = ET.parse(original / "scene/scene.xml")
        remapped = {}
        for element in scene.iter():
            name = element.get("file")
            if name and not Path(name).exists() and "/arms/yam/" in name:
                from cooke.robot.robodojo_arms import arm_mjcf
                target = arm_mjcf("yam").parent / "meshes" / Path(name).name
                if not target.is_file():
                    raise ValueError("regenerated native arm mesh is missing: " + str(target))
                element.set("file", str(target))
                remapped[name] = dict(path=str(target), sha256=digest(target))
        scene.write(derived / "presentation-scene.xml")
        (derived / "mesh-remap.json").write_text(json.dumps(remapped, indent=2))
        render_model = AvatarView.for_scene(model, derived / "presentation-scene.xml").model
        mujoco.mj_saveModel(render_model, str(states / "render.mjb"), None)
    state_layout = {field: [getattr(model, field), getattr(render_model, field)]
                    for field in ("nq", "nv", "nu", "nmocap", "neq")}
    if any(a != b for a, b in state_layout.values()):
        raise RuntimeError("textured render model changed native state-array layout")
    render_compatibility = verify_render_model(model, render_model)
    task_group_changes = [dict(name=render_model.geom(g).name, original_group=0, render_group=2)
                          for g in range(render_model.ngeom)
                          if (render_model.geom(g).name or "").startswith("prop_")
                          and render_model.geom_group[g] == 0]
    metadata = dict(metadata, render_model="render.mjb")
    (states / "manifest.json").write_text(json.dumps(metadata, indent=2))
    people = int(episode.get("n_people") or 1)
    if people not in (1, 2):
        raise ValueError("Human baseline replay supports one or two actors")
    skills = [[] for _ in range(people)]
    for row in deepcopy(episode["atomic_results"]):
        aid = int(row.get("actor_id", "0"))
        if not 0 <= aid < people:
            raise ValueError("Atomic has no matching actual Human actor")
        skills[aid].append(row)
    actors = episode.get("actors") or [dict(actor_id="0", active_atomic=episode.get("active_atomic"))]
    for actor in actors:
        active = actor.get("active_atomic") or {}
        if active.get("task") and active.get("t_start") is not None:
            skills[int(actor["actor_id"])].append(dict(
                task=active["task"], t_start=active["t_start"], t_end=episode["sim_s"] + .001, ok=False,
                result="cut off at native episode stop; atomic not completed"))
    top = (episode.get("recipe_options") or {}).get("top_cracker", True)
    suffix = "" if top else " (no top cracker)"
    target = int((episode.get("native_goal") or {}).get("N", 4))
    count = {1: "one", 2: "two", 3: "three", 4: "four"}.get(target, str(target))
    who = "Human + Human" if people == 2 else "Human solo"
    episode.update(presentation_title=f"{who} · {count} s’mores",
                   human_model="authored State Engine policy",
                   n_people=people, people=skills,
                   profile=dict(target=target, layers=["cracker", "chocolate", "roasted marshmallow on retained rod"]
                                + (["cracker"] if top else []),
                                success="native pose/support/contact/release/stability and uninterrupted 2s hold"),
                   timing="native world time", task_information="public recipe")
    episode["presentation_progress"] = [dict(t=row["t"], label=f"Native valid s’mores{suffix}: {row['completed']}/{target}")
                                        for row in episode.get("goal_progress", [])]
    (derived / "episode.json").write_text(json.dumps(episode, indent=2))
    (derived / "benchmark.json").write_text(json.dumps(dict(task="smores")))
    (derived / "messages.json").write_text(json.dumps(episode.get("communication", [])))
    (derived / "timeline.jsonl").write_text("".join(json.dumps(dict(k=i, **row)) + "\n"
                                                      for i, row in enumerate(episode["command_results"])))
    from cooke.evaluation.run_metrics import write_metrics
    metrics = write_metrics(derived)
    progress = [dict(t=max(0., row["t"] - metadata["time_origin_s"]), progress=row["completed"] / target)
                for row in episode.get("goal_progress", [])]
    metrics.update(progress_transform=f"native valid-item count / {target}; display only",
                   progress_label=f"native valid s’mores / {target} · official AUC/S/B uncalibrated")
    metrics["runs"][0]["trace"] = progress
    (derived / "presentation-metrics.json").write_text(json.dumps(metrics, indent=2))
    manifest = dict(original=str(original), original_sha256=before,
                    derived=str(derived), adapter=str(Path(__file__).resolve()), adapter_sha256=digest(Path(__file__)),
                    renderer=str(ROOT / "scripts/run/replay_grid.py"),
                    renderer_sha256=digest(ROOT / "scripts/run/replay_grid.py"),
                    renderer_sources={name: digest(ROOT / "scripts/run" / name)
                                      for name in ("replay_grid.py", "replay_frames.py", "replay_evidence.py")},
                    physics_steps=0, model_calls=0,
                    schema="native atomic_results/command_results/goal_progress → shared people/timeline/metrics",
                    texture_count=int(render_model.ntex), native_render_state_layout=state_layout,
                    render_compatibility=render_compatibility,
                    render_group_changes=task_group_changes,
                    original_unchanged=original_hashes(original) == before)
    if not manifest["original_unchanged"]:
        raise RuntimeError("original evidence changed during presentation preparation")
    (derived / "adapter-manifest.json").write_text(json.dumps(manifest, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("derived", type=Path)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--preview-only", action="store_true")
    p.add_argument("--start", type=float, default=0)
    p.add_argument("--font", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    import mujoco
    def no_physics(*args, **kwargs):
        raise RuntimeError("physics stepping is forbidden in recorded-state replay")
    mujoco.mj_step = no_physics
    a.original, a.derived = a.original.resolve(), a.derived.resolve()
    if not a.derived.exists():
        prepare(a.original, a.derived)
    if a.prepare_only:
        return
    os.environ.update(REPLAY_HUMAN_ROW="1", REPLAY_TABLE_VIEW="diagonal")
    os.environ.pop("REPLAY_ROBOT_CAMS", None)
    pair = json.loads((a.derived / "episode.json").read_text()).get("n_people") == 2
    if pair:
        os.environ["REPLAY_PARTNER_EYES"] = "1"
    else:
        os.environ.pop("REPLAY_PARTNER_EYES", None)
    os.environ.setdefault("REPLAY_TABLE_CAM", PAIR_TABLE_CAM if pair else ".60,0,.165,2.05,235,-35")
    from scripts.run import replay_frames, replay_grid
    if not a.font.with_name("Pretendard-Bold.otf").exists():
        fonts = a.derived / "fonts"
        fonts.mkdir(exist_ok=True)
        bold = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
        bold = bold if bold.is_file() else a.font
        for filename, target in (("Pretendard-Regular.otf", a.font), ("Pretendard-Bold.otf", bold)):
            if not (fonts / filename).exists():
                (fonts / filename).symlink_to(target)
        a.font = fonts / "Pretendard-Regular.otf"
    replay_grid.FONT = a.font
    base_frames = replay_frames.StateFrames
    from cooke.tasks.smores.heat import decor_renderer
    class HeatRenderer:
        def __init__(self, renderer):
            self.renderer = renderer
        def update_scene(self, *args, **kwargs):
            result = self.renderer.update_scene(*args, **kwargs)
            decor_renderer(self.renderer)
            return result
        def __getattr__(self, name):
            return getattr(self.renderer, name)
    class TaskFrames(base_frames):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            sync = self.view.sync
            def visible_sync(data):
                result = sync(data)
                show_task_geoms(self.view.model)
                return result
            self.view.sync = visible_sync
            self.renderer = HeatRenderer(self.renderer)
            if self.robot_renderer is not None:
                self.robot_renderer = HeatRenderer(self.robot_renderer)
            self.render_requests, self.last_render_request, self.render_started = 0, None, time.monotonic()
        def panels_at(self, relative_time):
            if relative_time != self.last_render_request:
                self.render_requests += 1
                self.last_render_request = relative_time
                if self.render_requests % 100 == 0:
                    print(json.dumps(dict(render_requests=self.render_requests, sim_s=relative_time,
                                          render_wall_s=time.monotonic()-self.render_started)), flush=True)
            return super().panels_at(relative_time)
    replay_frames.StateFrames = TaskFrames
    replay_grid.dialogue(a.derived, a.out, start=a.start, speed=4, preview=a.preview_only,
                         metrics_json=a.derived / "presentation-metrics.json",
                         video=replay_grid.video_settings("standard", fps=30, height=1080))
    manifest = json.loads((a.derived / "adapter-manifest.json").read_text())
    manifest.update(original_unchanged=original_hashes(a.original) == manifest["original_sha256"],
                    video=str(a.out), fps=30, speed=4, human_row=True,
                    render_group_adapter="prop_ group0→2 after AvatarView.sync; physical groups untouched",
                    thermal_decor_adapter="existing task decor_renderer; recorded visual fields, no thermal resimulation",
                    fonts={filename: dict(path=str(a.font.with_name(filename).resolve()),
                                          sha256=digest(a.font.with_name(filename)))
                           for filename in ("Pretendard-Regular.otf", "Pretendard-Bold.otf")},
                    camera=os.environ["REPLAY_TABLE_CAM"])
    (a.derived / "adapter-manifest.json").write_text(json.dumps(manifest, indent=2))
    if not manifest["original_unchanged"]:
        raise RuntimeError("original evidence changed during replay")


if __name__ == "__main__":
    main()
