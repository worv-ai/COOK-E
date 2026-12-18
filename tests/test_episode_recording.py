"""Lossless state transitions, RGB alignment, failure labeling and reset lifecycle."""

import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from cooke.runtime.episode_recorder import EpisodeRecorder, snapshot

XML = '<mujoco><option timestep=".002"/><worldbody><light pos="0 0 3"/><body><joint name="joint" type="slide" axis="1 0 0"/><geom type="sphere" size=".1" mass="1" rgba="1 0 0 1"/></body><body name="left_target" mocap="true" pos="0 0 .5"><geom type="box" size=".03 .03 .03" rgba="0 1 0 .3" contype="0" conaffinity="0"/></body></worldbody><actuator><position name="drive" joint="joint" kp="10"/></actuator></mujoco>'


class EpisodeRecorderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.model = mujoco.MjModel.from_xml_string(XML)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

    def recorder(self, metadata=None, **kwargs):
        r = EpisodeRecorder(self.model, self.data, self.temp.name, metadata or {"scenario": "test"}, **kwargs)

        def cleanup():
            r.finish("interrupted")
            r.thread.join(10)

        self.addCleanup(cleanup)
        return r

    def hri_recorder(self):
        return self.recorder(
            cameras=False,
            metadata={
                "scenario": "toy-hri",
                "hri_task": {
                    "goal": "Fetch together",
                    "subgoals": [{"id": "A2", "object": "salad1"}],
                },
            },
        )

    def test_saved_hri_timeline_is_ready_in_renamed_folder(self):
        import cv2

        r = self.hri_recorder()
        self.assertTrue(r.ready.wait(10), r.error)
        original = r.directory
        events = [
            {"type": "episode_start", "episode_time": 0.0},
            {"type": "subgoal_start", "actor": "robot", "activity": "A2", "episode_time": 0.1},
            {"type": "subgoal_completed", "actor": "robot", "subgoal": "A2", "episode_time": 1.5},
            {"type": "subgoal_end", "actor": "robot", "activity": "A2", "reason": "completed", "episode_time": 1.5},
            {"type": "episode_end", "episode_time": 2.0},
        ]
        for event in events:
            self.assertTrue(r.submit("event", event))
        r.finish(notes="timeline", task_result={"task_success": True, "completed_subgoals": ["A2"]})
        self.assertTrue(r.done.wait(15), r.error)
        self.assertIsNone(r.error)
        self.assertFalse(original.exists())
        manifest = json.loads((r.directory / "manifest.json").read_text())
        self.assertEqual(manifest["status"], "saved")
        self.assertNotIn("timeline_error", manifest)
        self.assertNotIn("timeline_png", manifest)
        image = cv2.imread(str(r.directory / manifest["timeline_jpg"]))
        self.assertIsNotNone(image)
        self.assertGreater(image.std(), 1)
        self.assertEqual([path.name for path in (r.directory / "visualizations").iterdir()], ["timeline.jpg"])
        self.assertEqual([json.loads(line) for line in (r.directory / "events.jsonl").read_text().splitlines()], events)

    def test_saved_hri_without_annotations_still_has_timeline(self):
        r = self.hri_recorder()
        self.assertTrue(r.ready.wait(10))
        r.submit("event", {"type": "episode_start", "episode_time": 0.0})
        r.submit("event", {"type": "episode_end", "episode_time": 0.0})
        r.finish(task_result={"task_success": False, "completed_subgoals": []})
        self.assertTrue(r.done.wait(15), r.error)
        self.assertIsNone(r.error)
        self.assertNotIn("timeline_error", r.metadata)
        self.assertTrue((r.directory / "visualizations/timeline.jpg").is_file())

    def test_timeline_failure_preserves_saved_recording(self):
        r = self.hri_recorder()
        self.assertTrue(r.ready.wait(10))
        event = {"type": "episode_end", "episode_time": 1.0}
        r.submit("event", event)
        with (
            patch(
                "cooke.runtime.episode_timeline.visualize",
                side_effect=RuntimeError("plot unavailable"),
            ),
            self.assertLogs("cooke.runtime.episode_recorder", level="WARNING"),
        ):
            r.finish()
            self.assertTrue(r.done.wait(15))
        manifest = json.loads((r.directory / "manifest.json").read_text())
        self.assertEqual(manifest["status"], "saved")
        self.assertIsNone(r.error)
        self.assertIn("plot unavailable", manifest["timeline_error"])
        self.assertNotIn("timeline_jpg", manifest)
        self.assertEqual(json.loads((r.directory / "events.jsonl").read_text()), event)

    def test_unsaved_hri_does_not_generate_timeline(self):
        for status in ("aborted", "interrupted", "error"):
            with self.subTest(status=status):
                r = self.hri_recorder()
                self.assertTrue(r.ready.wait(10))
                with patch("cooke.runtime.episode_timeline.visualize") as render:
                    r.finish(status)
                    self.assertTrue(r.done.wait(10))
                    render.assert_not_called()
                self.assertFalse((r.directory / "visualizations/timeline.jpg").exists())


    def test_real_egl_rgb_has_calibration_and_exact_sample_reference(self):
        import cv2

        r = self.recorder(width=96, height=64)
        self.assertTrue(r.ready.wait(15), r.error)
        self.data.qpos[0] = 0.2
        self.data.time = 0.2
        row = snapshot(self.data)
        row.update(sample_index=0, sim_time=0.2, wall_elapsed=0.3)
        r.submit("step", (row, True))
        r.finish(notes="panda-arm-v2")
        self.assertTrue(r.done.wait(15), r.error)
        self.assertIsNone(r.error)
        self.assertRegex(r.directory.name, r"_panda-arm-v2_[0-9a-f]{8}$")
        frames = [json.loads(line) for line in (r.directory / "frames.jsonl").read_text().splitlines()]
        self.assertEqual([frame["sample_index"] for frame in frames], [-1, 0])
        self.assertEqual(frames[1]["sim_time"], 0.2)
        image = cv2.imread(str(r.directory / frames[1]["paths"]["third_person"]))
        self.assertEqual(image.shape, (64, 96, 3))
        self.assertGreater(image.max(), 0)
        pose = np.array(frames[1]["calibration"]["third_person"]["T_world_camera"])
        np.testing.assert_allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-10)

    def test_saved_notes_cannot_escape_folder_and_empty_notes_omit_note(self):
        for notes, suffix in (("../trial / arm:v2", "trial_arm_v2"), ("   ", ""), ("한" * 200, "한" * 40)):
            with self.subTest(notes=notes):
                r = self.recorder(cameras=False)
                original = r.directory
                self.assertTrue(r.ready.wait(10))
                r.finish(notes=notes)
                self.assertTrue(r.done.wait(10), r.error)
                self.assertIsNone(r.error)
                self.assertEqual(r.directory.parent, Path(self.temp.name))
                timestamp, episode_id = original.name.rsplit("_", 1)
                expected = f"{timestamp}_{suffix}_{episode_id}" if suffix else original.name
                self.assertEqual(r.directory.name, expected)
                self.assertEqual(json.loads((r.directory / "manifest.json").read_text())["notes"], notes)

    def test_save_does_not_replace_existing_destination(self):
        r = self.recorder(cameras=False)
        self.assertTrue(r.ready.wait(10))
        timestamp, episode_id = r.directory.name.rsplit("_", 1)
        destination = r.directory.with_name(f"{timestamp}_trial_{episode_id}")
        destination.mkdir()
        (destination / "keep.txt").write_text("keep")
        r.finish(notes="trial")
        self.assertTrue(r.done.wait(10))
        self.assertIn("already exists", r.error)
        self.assertEqual((destination / "keep.txt").read_text(), "keep")
        self.assertEqual(json.loads((r.directory / "manifest.json").read_text())["status"], "error")

    def test_teleop_target_markers_are_not_rendered(self):
        from cooke.runtime.episode_cameras import EpisodeCameras

        model = mujoco.MjModel.from_xml_string(XML)
        marker = model.body("left_target").id
        self.assertAlmostEqual(
            float(model.geom_rgba[int(np.flatnonzero(model.geom_bodyid == marker)[0]), 3]), 0.3, places=6
        )
        renderer = EpisodeCameras(model, 64, 48)
        try:
            self.assertEqual([int(model.geom_bodyid[g]) for g in renderer.hidden_geoms], [marker])
            self.assertEqual(float(model.geom_rgba[renderer.hidden_geoms[0], 3]), 0.0)
            self.assertFalse(
                renderer.option.sitegroup.any()
            )
        finally:
            renderer.close()

    def test_gr1_wrist_cameras_follow_the_viser_placement(self):
        from cooke.human.gr1_grasp import GR1_DEFAULT_GRASP_POINT
        from cooke.runtime.episode_cameras import Gr1WristCameras, camera_poses

        xml = (
            '<mujoco><worldbody><body name="left_eef" pos="0.2 0.3 1.0" quat="0.7071 0 0.7071 0"/>'
            '<body name="right_eef" pos="0.2 -0.3 1.0"/></worldbody></mujoco>'
        )
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        settings = Gr1WristCameras((-0.075, 0.075, -0.035), 85.0)
        poses = camera_poses(model, data, gr1_wrist=settings)
        for name, side, up_sign in (("gr1_left_wrist", "left", -1.0), ("gr1_right_wrist", "right", 1.0)):
            body = model.body(f"{side}_eef").id
            rotation = data.xmat[body].reshape(3, 3)
            local_eye = np.array([-0.075, up_sign * 0.075, -0.035])
            eye, forward, up, fov = poses[name]
            np.testing.assert_allclose(eye, data.xpos[body] + rotation @ local_eye)
            np.testing.assert_allclose(forward, rotation @ (np.array(GR1_DEFAULT_GRASP_POINT) - local_eye))
            np.testing.assert_allclose(up, rotation @ [0.0, up_sign, 0.0])
            self.assertEqual(fov, 85.0)
        self.assertEqual(Gr1WristCameras.from_dict(settings.to_dict()), settings)
        with self.assertRaises(ValueError):
            Gr1WristCameras(fov=5)
        self.assertNotIn("top_down", poses)

    def test_top_down_camera_looks_straight_down_in_the_kitchen_frame(self):
        from cooke.runtime.episode_cameras import TopDownCamera, camera_poses

        xml = '<mujoco><worldbody><body name="hri_kitchen" pos="1 2 -0.9" quat="0.7071 0 0 -0.7071"/></worldbody></mujoco>'
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        kitchen = data.xmat[0 + model.body("hri_kitchen").id].reshape(3, 3)
        eye, forward, up, fov = camera_poses(model, data)["top_down"]
        np.testing.assert_allclose(eye, data.xpos[model.body("hri_kitchen").id] + kitchen @ [-0.3, 0.05, 2.4])
        np.testing.assert_allclose(forward / np.linalg.norm(forward), [0, 0, -1], atol=1e-6)
        np.testing.assert_allclose(up, kitchen @ [0, 1, 0], atol=1e-6)
        self.assertEqual(fov, 70.0)
        turned = camera_poses(model, data, top_down=TopDownCamera(yaw=90))["top_down"][2]
        np.testing.assert_allclose(turned, kitchen @ [-1, 0, 0], atol=1e-6)
        self.assertNotIn("top_down", camera_poses(model, data, top_down=False))
        self.assertEqual(TopDownCamera.from_dict(TopDownCamera(fov=50).to_dict()), TopDownCamera(fov=50))

    def test_human_oblique_pose_is_fixed_and_looks_at_kitchen_target(self):
        from cooke.runtime.episode_cameras import HumanObliqueCamera, camera_poses

        model = mujoco.MjModel.from_xml_string(
            XML.replace("<worldbody>", '<worldbody><body name="hri_kitchen" pos="1 2 -0.9" quat="0.7071 0 0 -0.7071"/>')
        )
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        camera = HumanObliqueCamera(offset=(1, 0.2, 1.8), target=(-0.2, -0.3, 1), fov=55)
        eye, forward, up, fov = camera_poses(model, data, human_oblique=camera)["human_right"]
        kitchen = model.body("hri_kitchen").id
        rotation = data.xmat[kitchen].reshape(3, 3)
        np.testing.assert_allclose(eye, data.xpos[kitchen] + rotation @ camera.offset)
        target = data.xpos[kitchen] + rotation @ camera.target
        np.testing.assert_allclose(forward, (target - eye) / np.linalg.norm(target - eye))
        self.assertAlmostEqual(float(np.dot(forward, up)), 0)
        self.assertEqual(fov, 55)
        data.qpos[0] = 2
        mujoco.mj_forward(model, data)
        new = camera_poses(model, data, human_oblique=camera)["human_right"]
        for before, after in zip((eye, forward, up, fov), new):
            np.testing.assert_allclose(before, after)
        self.assertEqual(HumanObliqueCamera.from_dict(camera.to_dict()), camera)
        self.assertNotIn("human_right", camera_poses(model, data, human_oblique=False))
        self.assertNotIn("human_right", camera_poses(self.model, self.data))
        left = HumanObliqueCamera.left()
        left_before = camera_poses(model, data)["human_left"]
        np.testing.assert_allclose(left_before[0], data.xpos[kitchen] + rotation @ left.offset)
        left_target = data.xpos[kitchen] + rotation @ left.target
        np.testing.assert_allclose(
            left_before[1], (left_target - left_before[0]) / np.linalg.norm(left_target - left_before[0])
        )
        self.assertAlmostEqual(left.offset[0] + HumanObliqueCamera().offset[0], 2 * left.target[0])
        data.qpos[0] = -3
        mujoco.mj_forward(model, data)
        for before, after in zip(left_before, camera_poses(model, data)["human_left"]):
            np.testing.assert_allclose(before, after)
        self.assertNotIn("human_left", camera_poses(model, data, human_oblique_left=False))
        self.assertIn("human_right", camera_poses(model, data, human_oblique_left=False))
        self.assertIn("human_left", camera_poses(model, data, human_oblique=False))
        for settings in ({"fov": 0}, {"offset": (float("nan"), 0, 1)}, {"offset": (0, 0, 2), "target": (0, 0, 1)}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                HumanObliqueCamera(**settings)

    def test_human_oblique_recording_has_image_and_calibration(self):
        import cv2
        from cooke.runtime.episode_cameras import HumanObliqueCamera

        self.model = mujoco.MjModel.from_xml_string(XML.replace("<worldbody>", '<worldbody><body name="hri_kitchen"/>'))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        settings = HumanObliqueCamera(fov=55)
        r = self.recorder(width=96, height=64, human_oblique_camera=settings)
        self.assertTrue(r.ready.wait(15), r.error)
        r.finish()
        self.assertTrue(r.done.wait(15), r.error)
        self.assertIsNone(r.error)
        manifest = json.loads((r.directory / "manifest.json").read_text())
        self.assertEqual(manifest["human_oblique_camera"], settings.to_dict())
        self.assertEqual(manifest["human_oblique_left_camera"], HumanObliqueCamera.left().to_dict())
        frame = json.loads((r.directory / "frames.jsonl").read_text().splitlines()[0])
        self.assertEqual(frame["paths"]["human_right"], "rgb/human_right/000000.png")
        self.assertEqual(frame["paths"]["human_left"], "rgb/human_left/000000.png")
        self.assertEqual(cv2.imread(str(r.directory / frame["paths"]["human_right"])).shape, (64, 96, 3))
        self.assertEqual(cv2.imread(str(r.directory / frame["paths"]["human_left"])).shape, (64, 96, 3))
        np.testing.assert_allclose(
            np.array(frame["calibration"]["human_left"]["T_world_camera"])[:3, 3],
            HumanObliqueCamera.left().offset,
        )
        np.testing.assert_allclose(
            np.array(frame["calibration"]["human_right"]["T_world_camera"])[:3, 3], settings.offset
        )
        disabled = self.recorder(width=96, height=64, human_oblique_camera=False, human_oblique_left_camera=False)
        self.assertTrue(disabled.ready.wait(15), disabled.error)
        disabled.finish()
        self.assertTrue(disabled.done.wait(15), disabled.error)
        self.assertIsNone(disabled.metadata["human_oblique_camera"])
        self.assertIsNone(disabled.metadata["human_oblique_left_camera"])
        self.assertNotIn(
            "human_left", json.loads((disabled.directory / "frames.jsonl").read_text().splitlines()[0])["paths"]
        )
        self.assertNotIn(
            "human_right", json.loads((disabled.directory / "frames.jsonl").read_text().splitlines()[0])["paths"]
        )

    def test_renderer_failure_is_retained_as_error(self):
        def fail(*args):
            raise RuntimeError("simulated EGL failure")

        r = self.recorder(renderer_factory=fail)
        self.assertTrue(r.done.wait(10))
        manifest = json.loads((r.directory / "manifest.json").read_text())
        self.assertEqual(manifest["status"], "error")
        self.assertIn("EGL failure", manifest["error"])
        self.assertFalse(r.ready.is_set())

    def test_abort_during_camera_preparation_discards_only_current_episode(self):
        entered, release, closed = threading.Event(), threading.Event(), threading.Event()

        class SlowCamera:
            def __init__(self, *args):
                entered.set()
                release.wait(5)

            def render(self, data):
                return {"test": np.zeros((16, 16, 3), dtype=np.uint8)}, {}

            def close(self):
                closed.set()

        saved = Path(self.temp.name) / "previous_saved_episode"
        saved.mkdir()
        (saved / "keep.txt").write_text("keep this recording")
        r = self.recorder(renderer_factory=SlowCamera)
        self.addCleanup(release.set)
        self.assertTrue(entered.wait(5))
        r.submit("event", {"type": "queued"})
        r.finish("aborted")
        r.finish("interrupted")
        release.set()
        self.assertTrue(r.done.wait(10), r.error)
        self.assertTrue(closed.is_set())
        self.assertIsNone(r.error)
        self.assertFalse(r.directory.exists())
        self.assertTrue(r.queue.empty())
        self.assertEqual((saved / "keep.txt").read_text(), "keep this recording")

    def test_abort_reports_cleanup_failure(self):
        r = self.recorder(cameras=False)
        self.assertTrue(r.ready.wait(10))
        with patch(
            "cooke.runtime.episode_recorder.shutil.rmtree",
            side_effect=PermissionError("simulated permission failure"),
        ):
            r.finish("aborted")
            self.assertTrue(r.done.wait(10))
        self.assertTrue(r.directory.exists())
        self.assertEqual(r.metadata["status"], "error")
        self.assertIn("Could not discard aborted episode", r.error)

    def test_overflow_is_not_silently_saved(self):
        entered, release = threading.Event(), threading.Event()

        class SlowCamera:
            def __init__(self, *args):
                entered.set()
                release.wait(5)

            def render(self, data):
                return {}, {}

            def close(self):
                pass

        r = self.recorder(queue_size=1, renderer_factory=SlowCamera)
        self.assertTrue(entered.wait(5))
        self.assertTrue(r.submit("event", {"type": "one"}))
        self.assertFalse(r.submit("event", {"type": "two"}))
        release.set()
        self.assertTrue(r.done.wait(10))
        self.assertEqual(json.loads((r.directory / "manifest.json").read_text())["status"], "error")


RIG_XML = """<mujoco><option timestep=".002"/><worldbody><light pos="0 0 3"/>
  <body name="base" pos="-.5 0 0"><joint name="gr1_x" type="slide" axis="1 0 0"/><geom size=".1" mass="1"/></body>
  <body name="robot_rig" pos=".8 0 -.05" euler="0 0 180">
    <camera name="cam_head" pos=".04 0 .543" xyaxes="0 -1 0 .866 0 .5" fovy="{head}"/>
    <geom type="box" size=".05 .15 .01"/>
    <body name="arx5_left_link6" pos="0 .3 .2"><joint name="arx5_left_joint1" axis="0 0 1"/><geom size=".03" mass="1"/>
      <camera name="cam_left_wrist" pos=".085 0 .051" euler="10 -80 -90" fovy="{wrist}"/></body>
    <body name="arx5_right_link6" pos="0 -.3 .2"><joint name="arx5_right_joint1" axis="0 0 1"/><geom size=".03" mass="1"/>
      <camera name="cam_right_wrist" pos=".085 0 .051" euler="10 -80 -90" fovy="{wrist}"/></body>
  </body>
  <body name="prop" pos=".3 0 .5"><freejoint/><geom type="box" size=".02 .02 .02" mass=".1"/></body>
</worldbody>
<actuator><position joint="arx5_left_joint1" kp="100"/><position joint="arx5_right_joint1" kp="100"/></actuator>
</mujoco>"""


def rig_model():
    from cooke.robot.kitchen_robots import RIG, pinhole

    head, wrist = pinhole(RIG.head_template)["fovy_deg"], pinhole(RIG.wrist_template)["fovy_deg"]
    return mujoco.MjModel.from_xml_string(RIG_XML.format(head=head, wrist=wrist))


if __name__ == "__main__":
    unittest.main()
