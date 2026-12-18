"""Rigid-part avatar checks; the bundle tests need assets/fourier/gr1_human_avatar and the viser extra."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np

HAVE_MUJOCO = importlib.util.find_spec("mujoco") is not None
HAVE_VIEWER = all(importlib.util.find_spec(name) for name in ("mujoco", "viser", "trimesh", "PIL"))


def _piece(vertices, faces, bone_index, bone_weight, bone_names):
    from cooke.human.gr1_human_avatar import AvatarPiece

    vertices = np.asarray(vertices, dtype=float)
    return AvatarPiece(
        name="test",
        vertices=vertices,
        uv=np.column_stack([vertices[:, 0] / vertices[:, 0].max(), vertices[:, 1]]),
        faces=np.asarray(faces),
        bone_names=list(bone_names),
        bone_index=np.asarray(bone_index),
        bone_weight=np.asarray(bone_weight, dtype=float),
        texture=Path("unused.png"),
        double_sided=False,
    )


class RigidPartTests(unittest.TestCase):
    def strip(self):
        vertices = [[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0], [2, 0, 0], [2, 1, 0], [3, 0, 0], [3, 1, 0]]
        faces = [[0, 2, 1], [1, 2, 3], [2, 4, 3], [3, 4, 5], [4, 6, 5], [5, 6, 7]]
        weight = [[1, 0], [1, 0], [0.8, 0.2], [0.8, 0.2], [0.2, 0.8], [0.2, 0.8], [0, 1], [0, 1]]
        index = [[0, 1]] * 8
        return _piece(vertices, faces, index, weight, ["robot:a", "robot:b"])

    def test_dominant_bone_owns_each_triangle(self):
        from cooke.human.gr1_human_avatar import split_rigid_parts

        parts = split_rigid_parts(self.strip(), ["a", "b"], overlap=0)
        self.assertEqual(set(parts), {"a", "b"})
        for body, expected_x in (("a", {0.0, 1.0, 2.0}), ("b", {1.0, 2.0, 3.0})):
            vertices, uv, faces = parts[body]
            self.assertEqual(set(vertices[:, 0].tolist()), expected_x)
            self.assertEqual(len(faces), 3)
            self.assertLess(faces.max(), len(vertices))
            self.assertEqual(len(uv), len(vertices))

    def test_overlap_duplicates_boundary_ring(self):
        from cooke.human.gr1_human_avatar import split_rigid_parts

        parts = split_rigid_parts(self.strip(), ["a", "b"], overlap=1)
        self.assertEqual(len(parts["a"][2]), 5)
        self.assertEqual(len(parts["b"][2]), 5)
        self.assertIn(3.0, parts["a"][0][:, 0])
        self.assertIn(0.0, parts["b"][0][:, 0])
        total = sum(len(faces) for _, _, faces in parts.values())
        self.assertGreater(total, len(self.strip().faces))

    def test_finger_parts_do_not_overlap_and_pin_foreign_corners_to_the_joint(self):
        from cooke.human.gr1_human_avatar import joint_cap, split_rigid_parts

        pivot = np.array([1.5, 0.5, 0.0])
        pivots = {("a", "b"): pivot, ("b", "a"): pivot}
        parts = split_rigid_parts(self.strip(), ["a", "b"], overlap=1, no_overlap=["b"], pivots=pivots)
        self.assertEqual(len(parts["a"][2]), 3)
        self.assertEqual(len(parts["b"][2]), 3)
        for body, foreign_x in (("a", 2.0), ("b", 1.0)):
            vertices = parts[body][0]
            self.assertNotIn(foreign_x, vertices[:, 0])
            self.assertTrue((vertices == pivot).all(axis=1).any())
        self.assertIn(2.0, split_rigid_parts(self.strip(), ["a", "b"], overlap=0, no_overlap=["b"])["a"][0][:, 0])

        vertices, uv, faces = parts["b"]
        capped_vertices, capped_uv, capped_faces = joint_cap(vertices - pivot, uv, faces)
        ball = capped_vertices[len(vertices) :]
        self.assertGreater(len(capped_faces), len(faces))
        self.assertLess(capped_faces.max(), len(capped_vertices))
        np.testing.assert_allclose(np.linalg.norm(ball, axis=1), np.linalg.norm(ball[0]))
        self.assertLess(np.linalg.norm(ball[0]), np.linalg.norm((vertices - pivot)[vertices[:, 0] > 1.6], axis=1).min())
        self.assertEqual(len(np.unique(capped_uv[len(vertices) :], axis=0)), 1)

    def test_bones_mapping_to_one_body_merge(self):
        from cooke.human.gr1_human_avatar import split_rigid_parts

        parts = split_rigid_parts(self.strip(), ["hand", "hand"], overlap=0)
        self.assertEqual(list(parts), ["hand"])
        self.assertEqual(len(parts["hand"][2]), 6)

    def test_rejects_misaligned_bodies_and_negative_overlap(self):
        from cooke.human.gr1_human_avatar import split_rigid_parts

        with self.assertRaises(ValueError):
            split_rigid_parts(self.strip(), ["a"], overlap=0)
        with self.assertRaises(ValueError):
            split_rigid_parts(self.strip(), ["a", "b"], overlap=-1)


@unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow is required")
class BallJointTests(unittest.TestCase):
    def test_distance_to_triangles_covers_face_edge_and_corner(self):
        from cooke.human.gr1_human_avatar import distance_to_triangles

        triangle = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], dtype=float)
        for point, expected in (([0.2, 0.2, 0.5], 0.5), ([0.5, -1, 0], 1.0), ([-1, -1, 1], np.sqrt(3))):
            self.assertAlmostEqual(distance_to_triangles(np.array(point, dtype=float), triangle)[0], expected)

    def test_split_gives_each_side_its_own_cut_vertices(self):
        from cooke.human.gr1_human_avatar import split_along

        piece = _piece([[0, 0, 0], [2, 0, 0], [0, 2, 0]], [[0, 1, 2]], [[0]] * 3, [[1.0]] * 3, ["robot:a"])
        cut, positive, edges = split_along(piece, np.array([1.0, -1.0, -1.0]))
        self.assertEqual(len(cut.faces), 3)
        added = cut.vertices[3:]
        self.assertEqual(len(added), 4)
        np.testing.assert_allclose(sorted(added.tolist()), [[0, 1, 0], [0, 1, 0], [1, 0, 0], [1, 0, 0]])
        np.testing.assert_allclose(sorted(cut.uv[3:].tolist()), [[0, 1], [0, 1], [0.5, 0], [0.5, 0]])
        side = positive[cut.faces]
        self.assertTrue((side.all(axis=1) | ~side.any(axis=1)).all())
        corners = cut.vertices[cut.faces]
        self.assertTrue((np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])[:, 2] > 0).all())
        directed = {(f[i], f[(i + 1) % 3]) for f in cut.faces.tolist() for i in range(3)}
        for is_positive, opening in edges.items():
            self.assertEqual(len(opening), 1)
            u, v = opening[0]
            self.assertIn((v, u), directed)
            self.assertTrue(positive[u] == positive[v] == is_positive)

    @unittest.skipUnless(
        HAVE_MUJOCO
        and (Path(__file__).resolve().parents[1] / "assets/fourier/rocketbox/Male_Adult_01/avatar_dex.npz").is_file(),
        "needs mujoco and the Male_Adult_01 Rocketbox bundle",
    )
    def test_rocketbox_arms_split_cleanly_at_shoulders_and_elbows(self):
        import mujoco
        from cooke.human.gr1_end_effectors import gr1_scene_with_tools
        from cooke.human.gr1_human_avatar import (
            BALL_JOINTS,
            _dominant_bodies,
            cut_ball_joints,
            descendant_body_ids,
            load_avatar_bundle,
            resolve_bone,
        )
        from cooke.utils.path_utils import ASSET_PATH

        with gr1_scene_with_tools(f"{ASSET_PATH}/fourier/gr1_robosuite/scene_gr1.xml", "dex", gr1_base="mobile") as (
            path,
            _,
        ):
            model = mujoco.MjModel.from_xml_path(path)
        pieces = load_avatar_bundle(Path(ASSET_PATH) / "fourier/rocketbox/Male_Adult_01", "avatar_dex.npz")
        cut = cut_ball_joints(pieces, model)
        body = cut["body"]
        self.assertGreater(len(body.vertices), len(pieces["body"].vertices) + 2 * len(BALL_JOINTS) * 100)
        dominant = _dominant_bodies(body, [resolve_bone(t, model) for t in body.bone_names])
        fingers = [
            model.body(i).name
            for i in range(model.nbody)
            if model.body(i).name.startswith(("lh_", "rh_"))
            and model.body(model.body_parentid[i]).name[:3] in ("lh_", "rh_")
        ]
        self.assertGreater(len(fingers), 20)
        for root in BALL_JOINTS + tuple(fingers):
            moving = np.isin(dominant, [model.body(i).name for i in descendant_body_ids(model, model.body(root).id)])
            side = moving[body.faces]
            self.assertFalse((side.any(axis=1) & ~side.all(axis=1)).any(), root)


class TextureCropTests(unittest.TestCase):
    def test_crop_samples_the_same_pixels(self):
        from PIL import Image
        from cooke.human.gr1_human_avatar import crop_texture

        rng = np.random.default_rng(0)
        atlas = Image.fromarray(rng.integers(0, 255, (64, 96, 3), dtype=np.uint8))
        uv = np.array([[0.51, 0.26], [0.61, 0.31], [0.555, 0.41]])
        crop, remapped = crop_texture(atlas, uv, margin=0)
        self.assertLess(crop.size[0], atlas.size[0])
        self.assertTrue(np.all(remapped >= 0) and np.all(remapped <= 1))
        for original, mapped in zip(uv, remapped):
            x = min(int(original[0] * atlas.size[0]), atlas.size[0] - 1)
            y = min(int((1 - original[1]) * atlas.size[1]), atlas.size[1] - 1)
            cx = min(int(mapped[0] * crop.size[0]), crop.size[0] - 1)
            cy = min(int((1 - mapped[1]) * crop.size[1]), crop.size[1] - 1)
            self.assertEqual(atlas.getpixel((x, y)), crop.getpixel((cx, cy)))


@unittest.skipUnless(HAVE_MUJOCO, "MuJoCo is required")
class BoneResolutionTests(unittest.TestCase):
    def test_gripper_tokens_ride_on_wrist_bodies(self):
        import mujoco
        from cooke.human.gr1_human_avatar import resolve_bone
        from cooke.utils.path_utils import ASSET_PATH

        model = mujoco.MjModel.from_xml_path(f"{ASSET_PATH}/fourier/gr1_robosuite/scene_gr1.xml")
        self.assertEqual(resolve_bone("robot:head_pitch", model), "head_pitch")
        self.assertEqual(resolve_bone("gripper:left:L_index_proximal_link", model), "left_eef")
        self.assertEqual(resolve_bone("gripper:right:r_palm", model), "right_eef")
        with self.assertRaises(ValueError):
            resolve_bone("robot:no_such_body", model)

    def test_bind_poses_are_relative_to_gr1_root(self):
        import mujoco
        from cooke.human.gr1_human_avatar import bind_body_poses
        from cooke.utils.path_utils import ASSET_PATH

        model = mujoco.MjModel.from_xml_path(f"{ASSET_PATH}/fourier/gr1_robosuite/scene_gr1.xml")
        poses = bind_body_poses(model)
        position, rotation = poses[model.body("base").id]
        np.testing.assert_allclose(position, 0, atol=1e-9)
        np.testing.assert_allclose(rotation, np.eye(3), atol=1e-9)
        self.assertLess(poses[model.body("left_eef").id][0][2], poses[model.body("l_lower_arm_pitch").id][0][2])


def assert_render_matches_viewer(test, avatar, physics, model):
    """MuJoCo's renderer draws the same robot geoms as the Viser viewer: none on hidden bodies, all others as before.

    Returns the physics-model ids of the robot geoms MuJoCo draws.

    Checked on the drawn ``mjvScene`` rather than on ``geom_rgba`` alone, since a geom's material could override it.
    """
    import mujoco

    names = [model.geom(i).name for i in range(model.ngeom)]
    added = np.array([name.startswith("avatar_") for name in names])
    test.assertTrue(added.any())
    np.testing.assert_array_equal(model.geom_bodyid[~added], physics.geom_bodyid)
    hidden = np.isin(physics.geom_bodyid, list(avatar.hidden_body_ids))
    test.assertTrue(hidden.any())
    test.assertTrue((model.geom_rgba[~added][hidden, 3] == 0).all())
    np.testing.assert_array_equal(model.geom_rgba[~added][~hidden], physics.geom_rgba[~hidden])

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    option, scene = mujoco.MjvOption(), mujoco.MjvScene(model, maxgeom=20000)
    option.geomgroup[:] = 1
    mujoco.mjv_updateScene(model, data, option, None, mujoco.MjvCamera(), mujoco.mjtCatBit.mjCAT_ALL, scene)
    drawn = [scene.geoms[i] for i in range(scene.ngeom) if scene.geoms[i].objtype == mujoco.mjtObj.mjOBJ_GEOM]
    visible = {int(g.objid) for g in drawn if g.rgba[3] > 0}
    robot = set(np.flatnonzero(~added)[hidden].tolist())
    test.assertFalse(visible & robot, "robot geoms under the avatar are drawn by MuJoCo")
    test.assertTrue(visible & set(np.flatnonzero(added).tolist()))
    return {physics_id for physics_id, render_id in enumerate(np.flatnonzero(~added)) if render_id in visible}


BUNDLE_AVAILABLE = (
    HAVE_VIEWER
    and (Path(__file__).resolve().parents[1] / "assets" / "fourier" / "gr1_human_avatar" / "avatar.npz").is_file()
)


@unittest.skipUnless(
    BUNDLE_AVAILABLE, "Build assets/fourier/gr1_human_avatar with scripts/tools/build_gr1_human_avatar.py"
)
class BundleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mujoco
        from cooke.human.gr1_end_effectors import gr1_scene_with_tools
        from cooke.utils.path_utils import ASSET_PATH

        scene = f"{ASSET_PATH}/fourier/gr1_robosuite/scene_gr1.xml"
        with gr1_scene_with_tools(scene, "gripper", gr1_base="mobile") as (path, _):
            cls.model = mujoco.MjModel.from_xml_path(path)
        cls.data = mujoco.MjData(cls.model)
        mujoco.mj_forward(cls.model, cls.data)

    def test_parts_cover_gr1_and_hide_its_meshes(self):
        from cooke.human.gr1_human_avatar import Gr1HumanAvatar

        avatar = Gr1HumanAvatar(self.model, texture_size=512)
        names = {self.model.body(body_id).name for body_id in avatar.part_glbs}
        for expected in ("head_pitch", "torso_waist_roll", "l_lower_arm_pitch", "left_eef", "r_foot_roll"):
            self.assertIn(expected, names)
        self.assertTrue(all(glb.startswith(b"glTF") for glb in avatar.part_glbs.values()))
        self.assertIn(self.model.body("head_pitch").id, avatar.hidden_body_ids)
        self.assertIn(self.model.body("left_gripper").id, avatar.hidden_body_ids)
        self.assertNotIn(0, avatar.hidden_body_ids)

    def test_gripper_hands_keep_tools_and_drop_human_hands(self):
        from cooke.human.gr1_human_avatar import Gr1HumanAvatar

        avatar = Gr1HumanAvatar(self.model, hands="gripper", texture_size=512)
        self.assertNotIn(self.model.body("left_eef").id, avatar.part_glbs)
        self.assertNotIn(self.model.body("left_gripper").id, avatar.hidden_body_ids)
        self.assertIn(self.model.body("l_hand_pitch").id, avatar.hidden_body_ids)
        shown = Gr1HumanAvatar(self.model, show_robot=True, texture_size=512)
        self.assertEqual(shown.hidden_body_ids, frozenset())

    def test_render_model_wears_the_avatar_in_mujoco_images(self):
        import mujoco
        import numpy as np
        from cooke.human.gr1_end_effectors import gr1_scene_with_tools
        from cooke.human.gr1_human_avatar import Gr1HumanAvatar
        from cooke.utils.path_utils import ASSET_PATH

        scene = f"{ASSET_PATH}/fourier/gr1_robosuite/scene_gr1.xml"
        with gr1_scene_with_tools(scene, "gripper", gr1_base="mobile") as (path, _):
            physics = mujoco.MjModel.from_xml_path(path)
            avatar = Gr1HumanAvatar(physics, hands="gripper", texture_size=512)
            model = avatar.render_model(path, texture_size=256)
        self.assertEqual(
            (model.nq, model.nv, model.nu, model.nmocap), (physics.nq, physics.nv, physics.nu, physics.nmocap)
        )
        names = [model.geom(i).name for i in range(model.ngeom)]
        added = [i for i, name in enumerate(names) if name.startswith("avatar_")]
        self.assertEqual(model.ngeom - physics.ngeom, len(added))
        self.assertTrue(any(name.endswith("_head_pitch") for name in names))
        self.assertTrue((model.geom_contype[added] == 0).all() and (model.geom_conaffinity[added] == 0).all())
        self.assertTrue((model.geom_matid[added] >= 0).all())
        np.testing.assert_allclose(model.body_mass, physics.body_mass)
        head = [i for i in range(physics.ngeom) if physics.geom_bodyid[i] == physics.body("head_pitch").id]
        self.assertTrue(head and (model.geom_rgba[[names.index(physics.geom(i).name) for i in head], 3] == 0).all())
        tool = physics.geom_bodyid == physics.body("left_gripper").id
        self.assertTrue((physics.geom_rgba[tool, 3] == model.geom_rgba[: physics.ngeom][tool, 3]).all())
        assert_render_matches_viewer(self, avatar, physics, model)

    def test_isaac_mirror_export_includes_avatar_and_drops_hidden_geoms(self):
        import json
        import tempfile

        from cooke.human.gr1_human_avatar import Gr1HumanAvatar
        from cooke.runtime.isaac_mirror_viewer import export_scene, extra_geoms_hash, scene_hash

        avatar = Gr1HumanAvatar(self.model, texture_size=512)
        extras = avatar.mirror_geoms()
        self.assertEqual({g.body for g in extras}, set(avatar.parts))
        extra = extra_geoms_hash(extras, avatar.hidden_body_ids)
        self.assertNotEqual(scene_hash(self.model, extra), scene_hash(self.model))
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            export_scene(self.model, self.data, out, extras, avatar.hidden_body_ids)
            scene = json.loads((out / "scene.json").read_text())
            meshes = np.load(out / "meshes.npz")
            geoms = {g["id"]: g for g in scene["geoms"]}
            avatar_geoms = [g for g in scene["geoms"] if g["id"] >= self.model.ngeom]
            self.assertEqual(len(avatar_geoms), len(extras))
            hidden = set(avatar.hidden_body_ids)
            self.assertFalse(any(g["body"] in hidden for g in scene["geoms"] if g["id"] < self.model.ngeom))
            self.assertTrue(any(g["body"] in hidden for g in avatar_geoms))
            eef = self.model.body("left_eef").id
            self.assertIn(eef, scene["moving"])
            first = avatar_geoms[0]
            self.assertTrue((out / first["texture"]).is_file())
            faces = meshes[f"f{first['id']}"]
            self.assertEqual(len(meshes[f"uv{first['id']}"]), 3 * len(faces))
            self.assertEqual(len(meshes[f"n{first['id']}"]), 3 * len(faces))
            self.assertIn(first["body"], {b["id"] for b in scene["bodies"]})
            self.assertEqual(geoms[first["id"]]["pos"], [0.0, 0.0, 0.0])


ROCKETBOX_DIR = Path(__file__).resolve().parents[1] / "assets" / "fourier" / "rocketbox" / "Male_Adult_01"


@unittest.skipUnless(
    HAVE_VIEWER and (ROCKETBOX_DIR / "avatar_dex.npz").is_file(),
    "Build assets/fourier/rocketbox/Male_Adult_01 with scripts/tools/build_rocketbox_avatar.py",
)
class RocketboxRenderModelTests(unittest.TestCase):
    """The recorder's MuJoCo render model hides what the Viser viewer hides, for dex hands and for grippers."""

    def _render(self, end_effector, hands):
        import mujoco
        from cooke.human.gr1_end_effectors import gr1_scene_with_tools
        from cooke.human.gr1_human_avatar import Gr1HumanAvatar
        from cooke.utils.path_utils import ASSET_PATH

        scene = f"{ASSET_PATH}/fourier/gr1_robosuite/scene_gr1.xml"
        with gr1_scene_with_tools(scene, end_effector, gr1_base="mobile") as (path, _):
            physics = mujoco.MjModel.from_xml_path(path)
            avatar = Gr1HumanAvatar(physics, assets=ROCKETBOX_DIR, hands=hands, texture_size=256)
            model = avatar.render_model(path, texture_size=128)
        return avatar, physics, model

    def test_dex_human_hands_hide_every_shadow_hand_geom(self):
        avatar, physics, model = self._render("dex", "human")
        self.assertTrue(avatar.dex_hands)
        visible = assert_render_matches_viewer(self, avatar, physics, model)
        palm = physics.body("lh_palm").id
        self.assertIn(palm, avatar.hidden_body_ids)
        self.assertIn(palm, avatar.parts)
        shadow = [g for g in range(physics.ngeom) if physics.body(physics.geom_bodyid[g]).name[:3] in ("lh_", "rh_")]
        self.assertTrue(shadow)
        self.assertFalse(visible & set(shadow))

    def test_gripper_hands_keep_only_the_tools(self):
        avatar, physics, model = self._render("gripper", "gripper")
        visible = assert_render_matches_viewer(self, avatar, physics, model)
        tool = [g for g in range(physics.ngeom) if physics.geom_bodyid[g] == physics.body("left_gripper").id]
        self.assertTrue(set(tool) <= visible)
        arm = [g for g in range(physics.ngeom) if physics.geom_bodyid[g] == physics.body("l_hand_roll").id]
        self.assertFalse(visible & set(arm))


if __name__ == "__main__":
    unittest.main()
