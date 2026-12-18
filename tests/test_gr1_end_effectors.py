"""GR1 tool assembly and physics regression checks."""

import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCENE = str(ROOT / "assets/fourier/gr1_robosuite/scene_gr1.xml")
HAVE_MUJOCO = all(importlib.util.find_spec(name) for name in ("mujoco", "numpy"))


@unittest.skipUnless(HAVE_MUJOCO, "MuJoCo is required")
class GR1ToolTests(unittest.TestCase):
    def test_dex_wrist_tracks_a_bent_pose_without_mount_contact(self):
        import mujoco
        import numpy as np
        from cooke.human.gr1_end_effectors import gr1_scene_with_tools

        with gr1_scene_with_tools(SCENE, "dex") as (path, _):
            model = mujoco.MjModel.from_xml_path(path)
        model.body_gravcomp[:] = 1.0
        for side, sign in (("r", -1), ("l", 1)):
            with self.subTest(side=side):
                data = mujoco.MjData(model)
                mujoco.mj_resetDataKeyframe(model, data, 0)
                for joint, value in dict(
                    shoulder_pitch=-1.3,
                    shoulder_roll=sign * 0.8,
                    elbow_pitch=-1.2,
                    wrist_pitch=1.2,
                    wrist_roll=-sign * 0.45,
                ).items():
                    data.qpos[model.joint(f"{side}_{joint}").qposadr[0]] = value
                for u in range(model.nu):
                    data.ctrl[u] = data.qpos[model.jnt_qposadr[model.actuator_trnid[u, 0]]]
                for _ in range(round(0.8 / model.opt.timestep)):
                    mujoco.mj_step(model, data)
                for joint in ("wrist_pitch", "wrist_roll"):
                    name = f"{side}_{joint}"
                    self.assertLess(
                        abs(data.qpos[model.joint(name).qposadr[0]] - data.ctrl[model.actuator(name).id]), 0.02
                    )
                forbidden = {
                    frozenset((f"{side}_hand_yaw", f"{side}h_palm")),
                    frozenset((f"{side}h_thproximal", f"{side}h_thmiddle")),
                }
                for contact in data.contact:
                    bodies = frozenset(model.body(model.geom_bodyid[g]).name for g in (contact.geom1, contact.geom2))
                    self.assertNotIn(bodies, forbidden)
                self.assertTrue(np.all(np.isfinite(data.qpos)))

    def test_tools_preserve_arm_home_and_have_independent_drives(self):
        import mujoco
        import numpy as np
        from cooke.human.gr1_end_effectors import gr1_scene_with_tools

        original_bytes = Path(SCENE).read_bytes()
        original = mujoco.MjModel.from_xml_path(SCENE)
        for mode, count in (("dex", 44), ("gripper", 4)):
            with self.subTest(mode=mode), gr1_scene_with_tools(SCENE, mode) as (path, configs):
                model = mujoco.MjModel.from_xml_path(path)
                self.assertEqual(model.nq, original.nq + count)
                self.assertEqual(model.nu, original.nu + count)
                for i in range(original.njnt):
                    joint = original.joint(i)
                    self.assertAlmostEqual(
                        model.key("home").qpos[model.joint(joint.name).qposadr[0]],
                        original.key("home").qpos[joint.qposadr[0]],
                    )
                data = mujoco.MjData(model)
                mujoco.mj_resetDataKeyframe(model, data, 0)
                mujoco.mj_forward(model, data)
                if mode == "dex":
                    for prefix, sign in (("lh", -1), ("rh", 1)):
                        thumb = data.xpos[model.body(f"{prefix}_thbase").id]
                        palm = data.xpos[model.body(f"{prefix}_palm").id]
                        self.assertGreater(sign * (thumb[1] - palm[1]), 0)
                for config in configs.values():
                    for name, target in zip(config["joint_names"], config["close_pos"]):
                        joint = model.joint(name)
                        self.assertGreaterEqual(target, joint.range[0])
                        self.assertLessEqual(target, joint.range[1])
                        data.ctrl[model.actuator(name).id] = target
                for _ in range(round(1.0 / model.opt.timestep)):
                    mujoco.mj_step(model, data)
                self.assertTrue(np.all(np.isfinite(data.qpos)))
                self.assertFalse(np.any(data.warning.number))
                for side, prefix in (("left", "lh"), ("right", "rh")):
                    name = f"{prefix}_FFJ3" if mode == "dex" else f"{side}_gripper_finger_a"
                    position = data.qpos[model.joint(name).qposadr[0]]
                    if mode == "dex":
                        self.assertGreater(position, 0.8)
                    else:
                        self.assertLess(abs(position), 0.005)
            self.assertFalse(Path(path).exists())
        self.assertEqual(Path(SCENE).read_bytes(), original_bytes)

    def test_none_and_invalid_selection(self):
        from cooke.human.gr1_end_effectors import gr1_scene_with_tools

        with gr1_scene_with_tools(SCENE, "none") as result:
            self.assertEqual(result, (SCENE, {}))
        with self.assertRaises(ValueError), gr1_scene_with_tools(SCENE, "unknown"):
            pass


if __name__ == "__main__":
    unittest.main()
