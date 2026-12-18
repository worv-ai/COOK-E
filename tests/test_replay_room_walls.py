"""Room walls in replays and in Canapé's runner.

Canapé's runner (scripts/run/two_human/pair_run.py) moved every geom named "wall" to group 5 in the PHYSICS
model: the person's views lost the room walls, and as the recorder saves geom_group per frame, every Canapé replay
lost them too (the robot's cameras, drawn on their own copy, kept them). The runner now leaves the physics model alone
(only its pair_full preview, whose overview camera stands outside the room, leaves the walls out of its own scene),
and the replayer draws the room walls in their render-model group even for old recordings that still say group 5."""

import ast
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/run"))

HAVE_MUJOCO = importlib.util.find_spec("mujoco") is not None
SCENE = """<mujoco><worldbody><light pos="0 0 3"/>
<camera name="cam_head" pos="0 0 0.5" xyaxes="0 -1 0 0 0 1"/>
<body name="kitchen_left_wall_room_main" pos="1 0 0.5">
  <geom name="kitchen_left_wall_room_g0" type="box" size=".02 2 2" group="3" rgba="1 0 0 1"/>
  <geom name="kitchen_left_wall_room_g0_vis" type="box" size=".02 2 2" group="1" contype="0" conaffinity="0"
        rgba="1 0 0 1"/>
</body>
<body name="shelf" pos="0.5 0 2"><geom name="shelf" type="box" size=".05 .05 .05" group="1" rgba="0 0 1 1"/></body>
<body name="box" pos="0 0 -0.5"><freejoint/><geom name="box" type="box" size=".05 .05 .05"/></body>
</worldbody></mujoco>"""
WALLS = ("kitchen_left_wall_room_g0", "kitchen_left_wall_room_g0_vis")


@unittest.skipUnless(HAVE_MUJOCO, "needs mujoco")
class ReplayRoomWallTests(unittest.TestCase):
    def _recording(self, folder: Path, hidden=WALLS):
        """A recording whose physics model has ``hidden`` geoms in group 5 for every frame (as pair_run did)."""
        import mujoco

        from cooke.runtime.episode_runtime import Recorder

        model = mujoco.MjModel.from_xml_string(SCENE)
        for name in hidden:
            model.geom(name).group[:] = 5
        data = mujoco.MjData(model)
        recorder = Recorder(folder, model, state_hz=10)
        recorder.save_model(mujoco.MjModel.from_xml_string(SCENE))
        for _ in range(3):
            mujoco.mj_step(model, data)
            recorder.state(data, force=True)
        recorder.close(float(data.time))

    def test_replay_draws_a_wall_the_recording_hid(self):
        import mujoco
        import replay_grid as rg

        with tempfile.TemporaryDirectory() as tmp:
            self._recording(Path(tmp))
            with rg.StateFrames(Path(tmp), presentation=True, camera_size=64, skinned=False) as scene:
                image = scene.named_at(0.05, "cam_head")
                render = scene.view.model
                self.assertEqual(int(render.geom("kitchen_left_wall_room_g0_vis").group[0]), 1)
                self.assertEqual(int(render.geom("kitchen_left_wall_room_g0").group[0]), 3)
                ids = {
                    int(scene.robot_renderer.scene.geoms[i].objid)
                    for i in range(scene.robot_renderer.scene.ngeom)
                    if scene.robot_renderer.scene.geoms[i].objtype == mujoco.mjtObj.mjOBJ_GEOM
                }
                self.assertIn(render.geom("kitchen_left_wall_room_g0_vis").id, ids)
        red, green, blue = (int(v) for v in image[image.shape[0] // 2, image.shape[1] // 2])
        self.assertGreater(red, 100)
        self.assertLess(max(green, blue), red // 2)

    def test_only_room_walls_are_restored(self):
        import replay_grid as rg

        with tempfile.TemporaryDirectory() as tmp:
            self._recording(Path(tmp), hidden=("shelf",))
            with rg.StateFrames(Path(tmp), presentation=True, camera_size=64, skinned=False) as scene:
                scene.named_at(0.05, "cam_head")
                self.assertEqual(int(scene.view.model.geom("shelf").group[0]), 5)
                self.assertEqual(int(scene.view.model.geom("kitchen_left_wall_room_g0_vis").group[0]), 1)


class PairRunWallTests(unittest.TestCase):
    def test_runner_never_regroups_the_physics_model(self):
        """pair_run must not write geom_group of its physics model ``a``: the recorder records it per frame."""
        tree = ast.parse((ROOT / "scripts/run/two_human/pair_run.py").read_text())
        for node in ast.walk(tree):
            targets = (
                node.targets
                if isinstance(node, ast.Assign)
                else [node.target] if isinstance(node, (ast.AugAssign, ast.AnnAssign)) else []
            )
            for target in targets:
                base = target.value if isinstance(target, ast.Subscript) else target
                if isinstance(base, ast.Attribute) and base.attr == "geom_group":
                    self.assertFalse(
                        isinstance(base.value, ast.Name) and base.value.id == "a",
                        f"pair_run.py line {node.lineno} regroups physics geoms",
                    )

    def test_only_the_preview_leaves_the_walls_out(self):
        """The person's and the decision views use the plain ``opt`` scene; only the pair_full preview (camera outside
        the room) goes through preview_scene, which hides the walls in its own scene and puts the groups back."""
        source = (ROOT / "scripts/run/two_human/pair_run.py").read_text()
        tree = ast.parse(source)
        func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "preview_scene")
        body = ast.get_source_segment(source, func)
        self.assertIn("rm.geom_group[preview_walls] = 5", body)
        self.assertIn("finally:", body)
        self.assertIn("rm.geom_group[preview_walls] = groups", body)
        calls = [
            n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "preview_scene"
        ]
        self.assertEqual(len(calls), 1)
        self.assertIn("preview_scene(r, view.sync(d), cam)", source)
        self.assertIn("r.update_scene(view.sync(d), cam, opt)", source)


if __name__ == "__main__":
    unittest.main()
