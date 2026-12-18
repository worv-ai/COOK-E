"""--record-render modes: states episodes, offline rendering (render_episode.py), render presets, the HQ guard."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from cooke.runtime.episode_recorder import EpisodeRecorder, snapshot

XML = """<mujoco><option timestep=".002"/><visual><headlight ambient=".4 .4 .4" diffuse=".8 .8 .8" specular=".6 .6 .6"/>
</visual><worldbody><light pos="0 0 3"/><geom type="plane" size="3 3 .1" rgba=".6 .6 .6 1"/>
<body><joint name="joint" type="slide" axis="1 0 0"/><geom type="sphere" size=".3" mass="1" rgba="1 0 0 1"/></body>
<body name="head_pitch" pos="-1 0 1"><geom type="box" size=".05 .05 .05" rgba="0 0 1 1"/>
<body name="face" pos=".05 0 0"><geom type="sphere" size=".03" rgba="1 1 0 1"/></body></body>
<body name="left_target" mocap="true" pos="0 0 .5"><geom type="box" size=".03 .03 .03" rgba="0 1 0 .3" contype="0"
conaffinity="0"/></body></worldbody><actuator><position name="drive" joint="joint" kp="10"/></actuator></mujoco>"""


class RenderEpisodeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = mujoco.MjModel.from_xml_string(XML)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

    def record(self, ticks=12, every=3, **kwargs):
        """A saved episode: the ball slides; every ``every``-th tick is a camera frame."""
        kwargs.setdefault("width", 64)
        kwargs.setdefault("height", 48)
        r = EpisodeRecorder(self.model, self.data, self.root, {"scenario": "test"}, camera_fps=20.0, **kwargs)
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
        self.assertIsNone(r.error)
        return r.directory

    @staticmethod
    def frames(directory, name="frames.jsonl"):
        return [json.loads(line) for line in (Path(directory) / name).read_text().splitlines()]

    def test_states_mode_keeps_schedule_calibration_and_pending_status(self):
        episode = self.record(render_mode="states")
        manifest = json.loads((episode / "manifest.json").read_text())
        self.assertEqual(manifest["render_mode"], "states")
        self.assertEqual(manifest["render_status"], "pending")
        self.assertFalse(manifest["cameras_recorded"])
        self.assertIsNone(manifest["render_settings"])
        self.assertEqual(manifest["camera_fps"], 20.0)
        self.assertEqual(manifest["camera_frames"], 5)
        self.assertEqual(manifest["camera_names"], ["third_person", "gr1_head"])
        self.assertFalse((episode / "rgb").exists())
        frames = self.frames(episode)
        self.assertEqual([f["sample_index"] for f in frames], [-1, 2, 5, 8, 11])
        self.assertTrue(all(f["paths"] == {} for f in frames))
        self.assertEqual(set(frames[1]["calibration"]), {"third_person", "gr1_head"})
        states = np.load(next((episode / "states").glob("*.npz")))
        np.testing.assert_array_equal(states["camera_capture"], [i % 3 == 2 for i in range(12)])
        legacy = self.record(cameras=False)
        self.assertEqual(json.loads((legacy / "manifest.json").read_text())["render_status"], "pending")

    def test_offline_mujoco_render_matches_live_frames(self):
        import cv2

        from cooke.runtime.episode_render import RenderQuality, render_frames

        live = self.record()
        manifest = json.loads((live / "manifest.json").read_text())
        self.assertEqual((manifest["render_status"], manifest["render_mode"]), ("done", "mujoco"))
        self.assertGreater(manifest["render_ms_per_frame"], 0)
        summary = render_frames(live, RenderQuality.preset("mujoco"), rgb_dir="rgb_offline")
        self.assertEqual((summary["frames"], summary["status"]), (5, "done"))
        self.assertEqual(json.loads((live / "manifest.json").read_text()), manifest)
        recorded, offline = self.frames(live), self.frames(live / "rgb_offline")
        for a, b in zip(recorded, offline):
            self.assertEqual(a["calibration"], b["calibration"])
            for name, path in a["paths"].items():
                first = cv2.imread(str(live / path)).astype(int)
                second = cv2.imread(str(live / "rgb_offline" / b["paths"][name])).astype(int)
                self.assertLessEqual(np.abs(first - second).max(), 2, name)
        self.assertGreater(first.max(), 0)

    def test_render_episode_cli_is_idempotent_and_resumes(self):
        from scripts.tools import render_episode

        episode = self.record(render_mode="states")
        render_episode.main((episode,), renderer="mujoco", progress=False)
        manifest = json.loads((episode / "manifest.json").read_text())
        self.assertEqual(manifest["render_status"], "done")
        self.assertEqual(manifest["render_settings"]["renderer"], "mujoco")
        self.assertEqual(len(manifest["render_history"]), 1)
        frames = self.frames(episode)
        self.assertTrue(all(set(f["paths"]) == {"third_person", "gr1_head"} for f in frames))
        self.assertTrue((episode / frames[3]["paths"]["gr1_head"]).is_file())
        render_episode.main((episode,), renderer="mujoco", progress=False)
        self.assertEqual(len(json.loads((episode / "manifest.json").read_text())["render_history"]), 1)
        (episode / frames[2]["paths"]["third_person"]).unlink()
        from cooke.runtime.episode_render import RenderQuality, render_frames

        summary = render_frames(episode, RenderQuality.preset("mujoco"))
        self.assertEqual((summary["frames"], summary["skipped"]), (1, 4))
        with self.assertRaises(ValueError):
            render_frames(episode, RenderQuality.preset("mujoco-hq"))
        summary = render_frames(episode, RenderQuality.preset("mujoco-hq"), overwrite=True)
        self.assertEqual((summary["frames"], summary["status"]), (5, "done"))
        history = json.loads((episode / "manifest.json").read_text())["render_history"]
        self.assertEqual([h["renderer"] for h in history], ["mujoco", "mujoco", "mujoco-hq"])

    def test_pending_selects_saved_unrendered_episodes(self):
        from scripts.tools.render_episode import pending_episodes

        states = self.record(render_mode="states")
        live = self.record()
        self.assertEqual(pending_episodes(self.root), [states])
        self.assertNotIn(live, pending_episodes(self.root))

    def test_render_model_gets_the_physics_headlight_and_quality_stays_on_the_copy(self):
        render_model = mujoco.MjModel.from_xml_string(XML.replace('ambient=".4 .4 .4"', 'ambient=".1 .1 .1"'))
        episode = self.record(render_model=render_model, render_mode="mujoco-hq")
        saved = mujoco.MjModel.from_binary_path(str(episode / "render_model.mjb"))
        physics = mujoco.MjModel.from_binary_path(str(episode / "model.mjb"))
        np.testing.assert_allclose(saved.vis.headlight.ambient, physics.vis.headlight.ambient)
        self.assertEqual(saved.vis.quality.offsamples, physics.vis.quality.offsamples)
        manifest = json.loads((episode / "manifest.json").read_text())
        self.assertEqual(manifest["render_settings"]["offsamples"], 8)
        self.assertEqual(manifest["render_headlight"]["ambient"], [0.4, 0.4, 0.4])
        frame = self.frames(episode)[1]
        import cv2

        self.assertEqual(cv2.imread(str(episode / frame["paths"]["third_person"])).shape, (48, 64, 3))

    def test_supersampled_output_keeps_size_and_calibration(self):
        from cooke.runtime.episode_cameras import EpisodeCameras

        results = []
        for supersample in (1, 2):
            renderer = EpisodeCameras(mujoco.MjModel.from_xml_string(XML), 64, 48, supersample=supersample)
            try:
                results.append(renderer.render(self.data))
            finally:
                renderer.close()
        (plain, calibration), (fine, fine_calibration) = results
        self.assertEqual(fine["third_person"].shape, (48, 64, 3))
        self.assertEqual(calibration, fine_calibration)
        self.assertLess(np.abs(plain["third_person"].astype(int) - fine["third_person"]).mean(), 20)

    def test_hq_guard_drops_supersampling_when_over_budget(self):
        with patch.object(EpisodeRecorder, "_frame_seconds", return_value=1.0):
            episode = self.record(render_mode="mujoco-hq")
        manifest = json.loads((episode / "manifest.json").read_text())
        self.assertEqual(manifest["render_settings"]["supersample"], 1)
        self.assertEqual(manifest["render_settings"]["degraded"]["supersample"], 2)
        self.assertIn("render_warning", manifest)
        with patch.object(EpisodeRecorder, "_frame_seconds", return_value=0.001):
            episode = self.record(render_mode="mujoco-hq")
        manifest = json.loads((episode / "manifest.json").read_text())
        self.assertEqual(manifest["render_settings"]["supersample"], 2)
        self.assertNotIn("degraded", manifest["render_settings"])

    def test_camera_definitions_round_trip_and_keep_the_fixed_placements(self):
        from cooke.runtime.episode_cameras import (
            Gr1HeadCamera,
            ThirdPersonCamera,
            camera_definitions,
            camera_poses,
            camera_settings_from_manifest,
        )

        eye, forward, up, fov = ThirdPersonCamera().pose()
        np.testing.assert_array_equal(eye, [-1.8, -2.2, 1.5])
        np.testing.assert_array_equal(forward, [3.1, 2.2, -1.5])
        self.assertEqual((fov, list(up)), (60.0, [0.0, 0.0, 1.0]))
        head = self.data.body("head_pitch")
        eye, forward, _, fov = camera_poses(self.model, self.data)["gr1_head"]
        np.testing.assert_allclose(eye, head.xpos + [0.14, 0.0, 0.10])
        np.testing.assert_allclose(forward, [1.0, 0.0, -1.0])
        self.assertEqual(fov, 90.0)
        custom = ThirdPersonCamera(eye=(1.0, 2.0, 3.0), target=(0.0, 0.0, 0.5), fov=45.0)
        definitions = json.loads(json.dumps(camera_definitions(third_person=custom, top_down=False)))
        settings = camera_settings_from_manifest({"camera_definitions": definitions})
        self.assertEqual(settings["third_person"], custom)
        self.assertEqual(settings["gr1_head"], Gr1HeadCamera())
        self.assertIs(settings["top_down"], False)
        legacy = camera_settings_from_manifest({"top_down_camera": {"offset": [0, 0, 2], "yaw": 5, "fov": 60}})
        self.assertEqual(legacy["top_down"].yaw, 5)
        self.assertIs(legacy["human_oblique"], False)
        self.assertEqual(legacy["third_person"], ThirdPersonCamera())

    def test_benchmark_times_both_presets_without_writing(self):
        from cooke.runtime.episode_render import benchmark

        episode = self.record(render_mode="states")
        result = benchmark(episode, frames=3)
        self.assertEqual(set(result["presets"]) >= {"mujoco", "mujoco-hq"}, True)
        self.assertGreater(result["presets"]["mujoco"]["ms_per_frame_median"], 0)
        self.assertFalse((episode / "rgb").exists())


if __name__ == "__main__":
    unittest.main()
