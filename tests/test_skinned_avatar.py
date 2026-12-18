"""The skinned avatar render model (gr1_human_avatar.skinned_render_model) on a bare GR1 (dex hands, mobile base)."""

import importlib.util
import unittest

import numpy as np

HAVE_MUJOCO = importlib.util.find_spec("mujoco") is not None


@unittest.skipUnless(HAVE_MUJOCO, "needs mujoco")
class SkinnedAvatarTests(unittest.TestCase):
    def test_skins_follow_the_body_and_keep_the_state(self):
        import mujoco

        from cooke.human.gr1_end_effectors import gr1_scene_with_tools
        from cooke.human.gr1_human_avatar import skinned_render_model
        from cooke.human.avatar_render_model import AVATAR, GR1_SCENE

        with gr1_scene_with_tools(str(GR1_SCENE), "dex", gr1_base="mobile") as (xml, _):
            model = mujoco.MjModel.from_xml_path(xml)
            render = skinned_render_model(model, xml, AVATAR, texture_size=256)
        self.assertGreater(render.nskin, 0)
        self.assertEqual((render.nq, render.nv, render.nbody), (model.nq, model.nv, model.nbody))
        d = mujoco.MjData(render)
        mujoco.mj_kinematics(render, d)
        scene = mujoco.MjvScene(render, maxgeom=10000)
        mujoco.mjv_updateScene(render, d, mujoco.MjvOption(), None, mujoco.MjvCamera(),
                               mujoco.mjtCatBit.mjCAT_ALL, scene)  # fmt: skip
        verts = np.asarray(scene.skinvert).reshape(-1, 3)
        self.assertTrue(np.all(np.isfinite(verts)))
        base = d.xpos[render.body("base").id]
        self.assertLess(np.abs(verts[:, :2] - base[:2]).max(), 1.0)
        self.assertGreater(verts[:, 2].min(), base[2] - 1.1)
        self.assertLess(verts[:, 2].max(), base[2] + 0.8)
        gr1 = render.body("base").id
        robot = [g for g in range(render.ngeom) if render.body_rootid[render.geom_bodyid[g]] == render.body_rootid[gr1]]
        self.assertTrue(np.all(render.geom_rgba[robot, 3] == 0))


if __name__ == "__main__":
    unittest.main()
