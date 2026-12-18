"""--renderer isaac without Isaac Sim: job preparation (scene export, frames.npz, calibration), result bookkeeping,
and the batch orchestration with a stand-in for Isaac's python.sh. The real renderer is covered by
tests/test_isaac_render_smoke.py (XR_ISAAC_TESTS=1)."""

import json
import os
from pathlib import Path
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from cooke.runtime.episode_recorder import EpisodeRecorder, snapshot

XML = """<mujoco><option timestep=".002"/><visual><headlight ambient=".4 .4 .4" diffuse=".8 .8 .8"/></visual>
<worldbody><light pos="0 0 3" dir="0 0 -1"/><geom type="plane" size="3 3 .1" rgba=".6 .6 .6 1"/>
<geom name="drop" type="sphere" size=".01" rgba="1 0 0 0" contype="0" conaffinity="0"/>
<geom name="bead" type="ellipsoid" size=".02 .02 .01" rgba="1 0 0 0" contype="0" conaffinity="0"/>
<body name="ball"><joint name="joint" type="slide" axis="1 0 0"/><geom type="sphere" size=".3" mass="1" rgba="1 0 0 1"/>
</body><body name="head_pitch" pos="-1 0 1"><geom type="box" size=".05 .05 .05" rgba="0 0 1 1"/>
<body name="face" pos=".05 0 0"><geom type="sphere" size=".03" rgba="1 1 0 1"/></body></body>
<body name="left_target" mocap="true" pos="0 0 .5"><geom type="box" size=".03 .03 .03" rgba="0 1 0 .3" contype="0"
conaffinity="0"/></body></worldbody><actuator><position name="drive" joint="joint" kp="10"/></actuator></mujoco>"""
POUR_VISUAL = {"drops": [["drop"]], "beads": [["bead"]], "spouts": [], "bodies": [], "colors": [[1, 0, 0]]}

FAKE_RENDERER = """
import argparse, json, os
import numpy as np
from PIL import Image
parser = argparse.ArgumentParser()
parser.add_argument("script"); parser.add_argument("--jobs"); parser.add_argument("--renderer")
parser.add_argument("--rt-subframes"); parser.add_argument("--spp"); parser.add_argument("--warmup")
parser.add_argument("--pidfile")
args = parser.parse_args()
for job_path in json.load(open(args.jobs)):
    job = json.load(open(job_path)); folder = os.path.dirname(job_path)
    frames = np.load(os.path.join(folder, job["frames"]))
    for index in frames["frame_index"]:
        for name in job["cameras"]:
            os.makedirs(os.path.join(job["rgb_out"], name), exist_ok=True)
            image = np.full((job["height"], job["width"], 3), 90, np.uint8)
            Image.fromarray(image).save(os.path.join(job["rgb_out"], name, "%06d.png" % int(index)))
    json.dump({"frames": len(frames["frame_index"]), "render_seconds": 0.5}, open(os.path.join(folder, "render_log.json"), "w"))
print("[isaac-render] fake done", flush=True)
"""


class IsaacEpisodeExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = mujoco.MjModel.from_xml_string(XML)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

    def record(self, ticks=9, every=3):
        """A saved states episode: the ball slides; every ``every``-th tick is a camera frame (4 frames)."""
        config = {"scenario": "test", "pour_visual": POUR_VISUAL}
        r = EpisodeRecorder(
            self.model, self.data, self.root / "episodes", config, camera_fps=20.0, width=64, height=48,
            render_mode="states",
        )  # fmt: skip
        self.addCleanup(lambda: (r.finish("interrupted"), r.thread.join(10)))
        self.assertTrue(r.ready.wait(20), r.error)
        for i in range(ticks):
            before = dict(qpos_before=self.data.qpos.copy(), sim_time_before=float(self.data.time))
            self.data.qpos[0] = 0.05 * (i + 1)
            self.data.time += 0.01
            mujoco.mj_forward(self.model, self.data)
            row = snapshot(self.data)
            capture = i % every == every - 1
            row.update(before, sample_index=i, sim_time=float(self.data.time), wall_elapsed=0.01 * i)
            row["camera_capture"] = capture
            self.assertTrue(r.submit("step", (row, capture)))
        r.finish("saved")
        self.assertTrue(r.done.wait(20), r.error)
        return r.directory

    @staticmethod
    def frames(directory):
        return [json.loads(line) for line in (Path(directory) / "frames.jsonl").read_text().splitlines()]

    def test_prepared_job_matches_the_episode(self):
        from cooke.runtime.isaac_episode_export import prepare_isaac_job

        episode = self.record()
        manifest_before = (episode / "manifest.json").read_text()
        job_path = prepare_isaac_job(episode, self.root / "job", rgb_dir=str(self.root / "side"))
        self.assertEqual((episode / "manifest.json").read_text(), manifest_before)
        job = json.loads(job_path.read_text())
        self.assertEqual(job["cameras"], ["gr1_head", "third_person"])
        self.assertEqual(job["groups"], {"visible": ["third_person"], "head_hidden": ["gr1_head"]})
        self.assertEqual((job["width"], job["height"], job["frame_count"], job["canonical"]), (64, 48, 4, False))
        self.assertEqual(len(job["lights"]), 1)
        scene = json.loads((Path(job["scene_dir"]) / "scene.json").read_text())
        self.assertEqual(scene["version"], 3)
        dynamic = {g["id"] for g in scene["geoms"] if g.get("dynamic")}
        self.assertEqual(dynamic, {self.model.geom("drop").id, self.model.geom("bead").id})
        marker = self.model.body("left_target").id
        self.assertNotIn(marker, {g["body"] for g in scene["geoms"]})
        frames = np.load(job_path.parent / "frames.npz")
        self.assertEqual(frames["T_world_camera"].shape, (4, 2, 4, 4))
        self.assertEqual(frames["dyn_rgba"].shape, (4, 2, 4))
        np.testing.assert_array_equal(frames["dyn_scale"], np.ones((4, 2, 3)))
        self.assertEqual(
            sorted(frames["head_hidden_bodies"]), [self.model.body("head_pitch").id, self.model.body("face").id]
        )
        np.testing.assert_allclose(frames["fovy"], [90.0, 60.0])
        ball = scene["moving"].index(self.model.body("ball").id)
        recorded = self.frames(episode)
        for k, record in enumerate(recorded):
            self.assertEqual(int(frames["frame_index"][k]), record["frame_index"])
            for c, name in enumerate(job["cameras"]):
                np.testing.assert_allclose(
                    frames["T_world_camera"][k, c], record["calibration"][name]["T_world_camera"]
                )
                np.testing.assert_allclose(frames["K"][c], record["calibration"][name]["K"])
        np.testing.assert_allclose(frames["body_pos"][1:, ball, 0], [0.15, 0.3, 0.45])

    def test_side_render_of_an_unrecorded_camera_at_chosen_samples(self):
        """poses/records: a view the manifest never stored (named gr1_head: the head is hidden), at chosen rows."""
        from cooke.runtime.isaac_episode_export import prepare_isaac_job

        episode = self.record()

        def eye(model, data):
            ball = data.xpos[model.body("ball").id]
            return {"gr1_head": (ball - [0.5, 0, 0], np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), 40.0)}

        records = [
            dict(frame_index=7, sample_index=1, sim_time=0.02),
            dict(frame_index=9, sample_index=4, sim_time=0.05),
        ]
        with self.assertRaises(ValueError):
            prepare_isaac_job(episode, self.root / "job", poses=eye)
        job_path = prepare_isaac_job(
            episode, self.root / "job", rgb_dir=str(self.root / "eye"), poses=eye, records=records
        )
        job = json.loads(job_path.read_text())
        self.assertEqual((job["cameras"], job["groups"]), (["gr1_head"], {"head_hidden": ["gr1_head"]}))
        self.assertEqual((job["frame_count"], job["wanted"]), (2, [7, 9]))
        frames = np.load(job_path.parent / "frames.npz")
        np.testing.assert_array_equal(frames["sample_index"], [1, 4])
        np.testing.assert_allclose(frames["T_world_camera"][:, 0, 0, 3], [0.1 - 0.5, 0.25 - 0.5])
        np.testing.assert_allclose(frames["fovy"], [40.0])
        self.assertEqual(records[0], dict(frame_index=7, sample_index=1, sim_time=0.02))

    def test_robodojo_look_job_names_the_backdrop_by_exported_geom_ids(self):
        """--isaac-look robodojo on a RoboDojo-table kitchen: job["look"] carries the stage the Isaac side builds
        (hidden room geoms, the table's MDL binding, RoboDojo's room and ground); the export itself is unchanged."""
        from tests.test_isaac_look import KITCHEN_XML
        from cooke.runtime import isaac_look
        from cooke.runtime.isaac_episode_export import isaac_settings, prepare_isaac_job

        if not isaac_look.ROBODOJO_HDRI.is_file():
            self.skipTest("needs third_party/RoboDojo's Assets")
        kitchen = KITCHEN_XML.replace("HALF_X", ".55")
        assets, world = kitchen.split("<worldbody>")
        xml = XML.replace("<mujoco>", assets.replace("</mujoco>", "")).replace(
            '<worldbody><light pos="0 0 3" dir="0 0 -1"/>', "<worldbody>" + world.split("</worldbody>")[0]
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        episode = self.record()
        job_path = prepare_isaac_job(episode, self.root / "job", rgb_dir=str(self.root / "side"), look="robodojo")
        job = json.loads(job_path.read_text())
        look, stage = job["look"], job["look"]["stage"]
        self.assertEqual((look["name"], look["lighting"]["key_scale"]), ("robodojo", 0.0))
        ids = {name: self.model.geom(name).id for name in ("floor", "wall", "top")}
        self.assertEqual(stage["hide_geoms"], [ids["floor"], ids["wall"]])
        self.assertEqual(list(stage["mdl_geoms"]), [str(ids["top"])])
        self.assertEqual([r["name"] for r in stage["references"]], ["robodojo_room"])
        exported = {g["id"] for g in json.loads((Path(job["scene_dir"]) / "scene.json").read_text())["geoms"]}
        self.assertLessEqual({*stage["hide_geoms"], ids["top"]}, exported)
        self.assertEqual(len(job["lights"]), 1)
        settings = isaac_settings("RaytracedLighting", 8, 64, 64, 48, look=look)
        self.assertEqual((settings["look"], settings["look_seed"]), ("robodojo", None))

    def test_scale_and_colour_rules(self):
        from cooke.runtime.isaac_episode_export import _geom_rgba, _geom_scale

        g = mujoco.mjtGeom
        types = np.array([g.mjGEOM_SPHERE, g.mjGEOM_ELLIPSOID, g.mjGEOM_CYLINDER, g.mjGEOM_MESH])
        authored = np.array([[0.01, 0, 0], [0.02, 0.02, 0.01], [0.1, 0.2, 0], [1, 1, 1]])
        size = np.array([[0.02, 0, 0], [0.01, 0.04, 0.01], [0.05, 0.4, 0], [3, 3, 3]])
        np.testing.assert_allclose(
            _geom_scale(types, size, authored), [[2, 2, 2], [0.5, 2, 1], [0.5, 0.5, 2], [1, 1, 1]]
        )
        rgba = _geom_rgba(self.model, np.array([self.model.geom("bead").id]))
        np.testing.assert_allclose(rgba, [[1, 0, 0, 0]])

    def test_finish_records_frames_and_resumes_missing_ones(self):
        from cooke.runtime.isaac_episode_export import (
            finish_isaac_job,
            isaac_settings,
            prepare_isaac_job,
        )

        episode = self.record()
        job_path = prepare_isaac_job(episode, self.root / "job")
        self.assertEqual(json.loads((episode / "manifest.json").read_text())["render_status"], "running")
        job = json.loads(job_path.read_text())
        for index in (0, 1, 2):
            for name in job["cameras"]:
                (episode / "rgb" / name).mkdir(parents=True, exist_ok=True)
                (episode / "rgb" / name / f"{index:06d}.png").write_bytes(b"png")
        settings = isaac_settings("RaytracedLighting", 8, 64, 64, 48)
        summary = finish_isaac_job(job_path, settings, error="Isaac Sim exited with code 1")
        self.assertEqual(summary["status"], "failed")
        manifest = json.loads((episode / "manifest.json").read_text())
        self.assertEqual(
            (manifest["render_status"], manifest["render_error"]), ("failed", "Isaac Sim exited with code 1")
        )
        self.assertEqual([bool(f["paths"]) for f in self.frames(episode)], [True, True, True, False])
        job_path = prepare_isaac_job(episode, self.root / "job")
        self.assertEqual(json.loads(job_path.read_text())["frame_count"], 1)
        for name in job["cameras"]:
            (episode / "rgb" / name / "000003.png").write_bytes(b"png")
        self.assertEqual(finish_isaac_job(job_path, settings)["status"], "done")
        manifest = json.loads((episode / "manifest.json").read_text())
        self.assertEqual(manifest["render_settings"]["renderer"], "isaac")
        self.assertEqual(manifest["render_settings"]["rtx"], "RaytracedLighting")
        self.assertEqual(len(manifest["render_history"]), 2)
        self.assertEqual(self.frames(episode)[3]["paths"]["gr1_head"], "rgb/gr1_head/000003.png")

    def fake_isaac(self):
        script = self.root / "fake_renderer.py"
        script.write_text(textwrap.dedent(FAKE_RENDERER))
        launcher = self.root / "python.sh"
        launcher.write_text(f'#!/bin/bash\nexec "{sys.executable}" "{script}" "$@"\n')
        launcher.chmod(0o755)
        return launcher

    def test_cli_renders_pending_episodes_through_isaac(self):
        from scripts.tools import render_episode
        from cooke.runtime import isaac_episode_export

        episode = self.record()
        with (
            patch.dict(os.environ, {"ISAAC_PY": str(self.fake_isaac())}),
            patch.object(isaac_episode_export, "DEFAULT_JOB_ROOT", self.root / "jobs"),
            patch.object(isaac_episode_export, "DEFAULT_LOG", self.root / "isaac.log"),
            patch.object(isaac_episode_export, "DEFAULT_PIDFILE", self.root / "isaac.pid"),
        ):
            render_episode.main(renderer="isaac", pending=episode.parent, progress=False)
            manifest = json.loads((episode / "manifest.json").read_text())
            self.assertEqual(
                (manifest["render_status"], manifest["render_settings"]["rtx"]), ("done", "RaytracedLighting")
            )
            self.assertTrue(all(set(f["paths"]) == {"gr1_head", "third_person"} for f in self.frames(episode)))
            self.assertEqual(list((self.root / "jobs").glob("*/job.json")), [])
            self.assertIn("fake done", (self.root / "isaac.log").read_text())
            render_episode.main(renderer="isaac", pending=episode.parent, progress=False)
            self.assertEqual(len(json.loads((episode / "manifest.json").read_text())["render_history"]), 1)

    def test_missing_isaac_fails_before_touching_the_episode(self):
        from scripts.tools import render_episode

        episode = self.record()
        with patch.dict(os.environ, {"ISAAC_PY": str(self.root / "no_isaac.sh")}):
            with self.assertRaises(SystemExit) as raised:
                render_episode.main((episode,), renderer="isaac", progress=False)
        self.assertIn("Isaac Sim python not found", str(raised.exception))
        self.assertEqual(json.loads((episode / "manifest.json").read_text())["render_status"], "pending")


if __name__ == "__main__":
    unittest.main()
