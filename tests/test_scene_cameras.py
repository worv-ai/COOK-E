"""A scenario's ``cameras:`` section (kitchen/scene_cameras.py), its recording (episode_cameras.FixedCameras), the
viewer's extra fixed views and the layout editor's Cameras folder (camera_edit.py)."""

import importlib.util
import unittest

import numpy as np

HAVE_MUJOCO = importlib.util.find_spec("mujoco") is not None
HAVE_VIEWER = HAVE_MUJOCO and all(importlib.util.find_spec(n) for n in ("viser", "trimesh"))
KITCHEN = '<mujoco><worldbody><body name="hri_kitchen" pos="1 2 -1" euler="0 0 90"/></worldbody></mujoco>'


@unittest.skipUnless(HAVE_MUJOCO, "MuJoCo required")
class CameraSectionTests(unittest.TestCase):
    def test_section_overrides_the_flags_and_round_trips(self):
        from cooke.runtime.episode_cameras import HumanObliqueCamera
        from cooke.kitchen.scene_cameras import (
            CameraSetup,
            FixedView,
            camera_setup,
            to_section,
            validate,
        )

        defaults = CameraSetup(fixed={"human_right": FixedView(HumanObliqueCamera()), "human_left": FixedView(
            HumanObliqueCamera.left(), show=False, record=False)})  # fmt: skip
        section = validate(
            {
                "first_person": {"show": False},
                "gr1_wrists": {"fov": 70},
                "robot": {"show": "head"},
                "top_down": {"record": False},
                "human_left": {"show": True, "pos": [-1.2, 0.2, 1.6]},
                "shoulder": {"pos": [0.4, -1.2, 1.6], "target": [0.4, -0.3, 0.95], "fov": 55, "record": False},
            }
        )
        setup = camera_setup(section, defaults)
        self.assertFalse(setup.first_person)
        self.assertTrue(setup.record_head)
        self.assertEqual(setup.gr1_wrist.fov, 70)
        self.assertEqual(setup.robot_views, "head")
        self.assertIsNone(setup.top_down)
        self.assertEqual(setup.viewer_human("human_left").offset, (-1.2, 0.2, 1.6))
        self.assertIs(setup.record_human("human_left"), False)
        self.assertEqual(
            [(n, t) for n, t, _ in setup.viewer_extra()], [("shoulder", "Shoulder"), ("third_person", "Third person")]
        )
        self.assertIsNone(setup.record_extra())
        again = camera_setup(validate(to_section(setup)), CameraSetup())
        self.assertEqual(to_section(again), to_section(setup))

    def test_bad_sections_are_refused(self):
        from cooke.kitchen.scene_cameras import validate

        for section in (
            {"first_person": {"fov": 60}},
            {"robot": {"show": "everything"}},
            {"extra": {"pos": [0, 0, 1]}},
            {"overhead": {"pos": [0, 0, 2], "target": [0, 0, 0]}},
            {"cam_head": {"pos": [0, 0, 2], "target": [1, 0, 0]}},
            {"Bad Name": {}},
        ):
            with self.subTest(section=section), self.assertRaises(ValueError):
                validate(section)

    def test_extra_fixed_cameras_are_recorded_and_round_trip_through_the_manifest(self):
        import mujoco

        from cooke.runtime.episode_cameras import (
            FixedCameras,
            HumanObliqueCamera,
            camera_definitions,
            camera_poses,
            camera_poses_from_manifest,
        )

        model = mujoco.MjModel.from_xml_string(KITCHEN)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        fixed = FixedCameras((("shoulder", HumanObliqueCamera((0.4, -1.2, 1.6), (0.4, -0.3, 0.95), 55)),))
        poses = camera_poses(model, data, fixed=fixed, gr1_head=False, third_person=False)
        self.assertIn("shoulder", poses)
        self.assertNotIn("gr1_head", poses)
        self.assertNotIn("third_person", poses)
        manifest = {"camera_definitions": camera_definitions(fixed=fixed, gr1_head=False, third_person=False)}
        again = camera_poses_from_manifest(manifest)(model, data)
        self.assertEqual(sorted(again), sorted(poses))
        np.testing.assert_allclose(again["shoulder"][0], poses["shoulder"][0])
        np.testing.assert_allclose(poses["shoulder"][0], [1 + 1.2, 2 + 0.4, -1 + 1.6], atol=1e-9)


class LabelAndDownCameraTests(unittest.TestCase):
    """``label:`` names a camera in Viser; an extra camera with ``yaw`` (no target) looks straight down like top_down."""

    SECTION = {
        "top_down": {"record": False},
        "human_right": {"show": False, "record": False},
        "camera_0": {"label": "top_down", "record": True, "pos": [-0.3, 0.05, 2.4], "yaw": 30.0, "fov": 70.0},
        "camera_3": {"label": "human_over", "pos": [0.0, -0.54, 1.96], "target": [0.0, -0.04, 1.37], "fov": 75.0},
    }

    def test_down_camera_matches_top_down_and_round_trips(self):
        from cooke.runtime.episode_cameras import TopDownCamera
        from cooke.kitchen.scene_cameras import (
            camera_setup,
            default_setup,
            to_section,
            validate,
        )

        setup = camera_setup(validate(self.SECTION), default_setup())
        view = setup.fixed["camera_0"]
        self.assertEqual(view.title, "top_down")
        _, _, quat, _ = view.camera.definitions("camera_0")["camera_0"]
        _, _, top_quat, _ = TopDownCamera((-0.3, 0.05, 2.4), 30.0, 70.0).definitions()["top_down"]
        self.assertGreater(abs(float(np.dot(quat, top_quat))), 0.99999)
        section = to_section(setup)
        self.assertEqual(section["camera_0"]["yaw"], 30.0)
        self.assertNotIn("target", section["camera_0"])
        self.assertEqual(section["camera_0"]["label"], "top_down")
        self.assertEqual(section["camera_3"]["label"], "human_over")
        again = camera_setup(validate(section), default_setup())
        self.assertEqual(to_section(again), section)
        tabs = [title for _, title, _ in setup.viewer_extra()]
        self.assertEqual(tabs, ["top_down", "human_over", "Third person"])
        self.assertEqual([n for n, _ in setup.record_extra().cameras], ["camera_0", "camera_3"])
        with self.assertRaises(ValueError):
            validate({"camera_9": {"pos": [0, 0, 2], "target": [0, 1, 1], "yaw": 0}})
        old = camera_setup(
            validate({"cam_x": {"title": "Old", "pos": [0, 0, 2], "target": [0, 1, 1]}}), default_setup()
        )
        self.assertEqual(old.fixed["cam_x"].title, "Old")

    def test_recorded_top_down_and_third_person_get_tabs(self):
        from cooke.kitchen.scene_cameras import default_setup

        tabs = {name: title for name, title, _ in default_setup().viewer_extra()}
        self.assertEqual(tabs, {"top_down": "Top down", "third_person": "Third person"})


if __name__ == "__main__":
    unittest.main()
