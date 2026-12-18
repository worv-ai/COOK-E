"""REPLAY_SKINNED (replay_grid.StateFrames + skinned_replay): presentation-only skinned avatar for recorded episodes."""

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/run"))

HAVE_MUJOCO = importlib.util.find_spec("mujoco") is not None
BOX = """<mujoco><worldbody><light pos="0 0 3"/><camera name="cam_head" pos="0 -1 0.5" xyaxes="1 0 0 0 0.5 1"/>
<body name="box" pos="0 0 0.1"><freejoint/><geom name="box" type="box" size=".05 .05 .05"/></body>
</worldbody></mujoco>"""


@unittest.skipUnless(HAVE_MUJOCO, "needs mujoco")
class SkinnedReplayTests(unittest.TestCase):
    def test_recorded_job_checkout_is_remapped(self):
        from skinned_replay import remap_code_paths

        text = '<mesh file="/tmp/run-job/code/assets/a.obj"/><mesh file="/data/x/robocasa/b.obj"/>'
        out = remap_code_paths(text, Path("/repo"))
        self.assertIn('file="/repo/assets/a.obj"', out)
        self.assertIn('file="/data/x/robocasa/b.obj"', out)
        snapshot = remap_code_paths('"/tmp/run-job/runs/sw-pair/source/third_party/x.png"', Path("/repo"))
        self.assertEqual(snapshot, '"/repo/third_party/x.png"')

    def test_recorded_arm_cache_is_found(self):
        from skinned_replay import ARM_CACHE

        text = (
            '<mesh file="/tmp/run-job/cache/xrobotoolkit/robodojo_arms/yam/edba561a2d55fb8b/meshes/l.obj"/>'
        )
        match = ARM_CACHE.search(text)
        self.assertEqual(match.group(1), "yam")
        self.assertEqual(text[match.end() :], 'meshes/l.obj"/>')
        current = text.replace("/xrobotoolkit/", "/cooke/")
        self.assertEqual(ARM_CACHE.search(current).group(1), "yam")

    def test_structure_gate(self):
        import mujoco

        from skinned_replay import check_structure

        a = mujoco.MjModel.from_xml_string(BOX)
        check_structure(mujoco.MjModel.from_xml_string(BOX), a, "same")
        with self.assertRaises(ValueError):
            check_structure(mujoco.MjModel.from_xml_string(BOX.replace('name="box" pos', 'name="cube" pos')), a, "x")

    def _recording(self, folder: Path):
        import mujoco

        from cooke.runtime.episode_runtime import Recorder

        model = mujoco.MjModel.from_xml_string(BOX)
        data = mujoco.MjData(model)
        recorder = Recorder(folder, model, state_hz=10)
        recorder.save_model(mujoco.MjModel.from_xml_string(BOX))
        for _ in range(3):
            mujoco.mj_step(model, data)
            recorder.state(data, force=True)
        recorder.close(float(data.time))

    def test_switch_off_renders_the_recorded_model(self):
        import replay_grid as rg

        with tempfile.TemporaryDirectory() as tmp:
            self._recording(Path(tmp))
            with mock.patch.dict(os.environ, {"REPLAY_SKINNED": "0"}):
                with rg.StateFrames(Path(tmp), presentation=True, camera_size=64) as scene:
                    self.assertIsNone(scene.skin_view)
                    self.assertFalse(scene.view.preserve_wrist_volume)
                    self.assertIsNot(scene.view.model, scene.model)
                    self.assertEqual(scene.view.model.ngeom, 1)
                    scene.panels_at(0.0)

    def test_switch_on_fails_loudly_without_a_scene(self):
        import replay_grid as rg

        with tempfile.TemporaryDirectory() as tmp:
            self._recording(Path(tmp))
            with mock.patch.dict(os.environ, {"REPLAY_SKINNED": "1"}):
                with self.assertRaises(ValueError) as error:
                    rg.StateFrames(Path(tmp), presentation=True, camera_size=64)
            self.assertIn("no skinned avatar", str(error.exception))

    def test_second_person_wears_skins_too(self):
        from cooke.human.gr1_end_effectors import gr1_scene_with_tools
        from cooke.human.gr1_human_avatar import skinned_render_model
        from cooke.human.avatar_render_model import AVATAR, GR1_SCENE

        import mujoco

        with gr1_scene_with_tools(str(GR1_SCENE), "dex", gr1_base="mobile") as (xml, _):
            model = mujoco.MjModel.from_xml_path(xml)
            one = skinned_render_model(model, xml, AVATAR, texture_size=256)
            two = skinned_render_model(model, xml, AVATAR, texture_size=256, second=model)
        self.assertGreater(one.nskin, 0)
        self.assertEqual(two.nskin, 2 * one.nskin)
        self.assertEqual(two.ntex, one.ntex)
        names = [two.skin(i).name for i in range(two.nskin)]
        self.assertEqual(sum(n.startswith("avatar_b_") for n in names), one.nskin)
        self.assertEqual((two.nq, two.nbody, two.ngeom), (model.nq, model.nbody, model.ngeom))
        from cooke.human.avatar_wrist_skin import WristSkinCorrection

        self.assertEqual(len(WristSkinCorrection(two).groups), 4)


if __name__ == "__main__":
    unittest.main()
