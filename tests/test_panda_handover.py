"""Handover frame, failure, and physical execution checks."""

import importlib.util
import os
from pathlib import Path
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = Path(os.environ.get("COOKE_HRI_BENCHMARK") or ROOT / "no-hri-benchmark")
LAYOUT = BENCHMARK / "hri_scenes/layout/layout061.hri.json"
SCENE = ROOT / "assets/fourier/gr1_robosuite/scene_gr1.xml"
CUROBO_ROOT = ROOT / "third_party/curobo"
CUROBO_PYTHONS = (CUROBO_ROOT / ".venv/bin/python", ROOT.parent / "curobo/.venv/bin/python")
HAVE_ASSETS = (
    all(importlib.util.find_spec(name) for name in ("mujoco", "numpy"))
    and LAYOUT.exists()
    and (BENCHMARK / "support/.venv_robocasa/bin/python").exists()
    and (ROOT.parent / "mujoco_menagerie/franka_emika_panda/panda.xml").exists()
    and any(path.exists() for path in CUROBO_PYTHONS)
    and (CUROBO_ROOT / "curobo/motion_planner.py").exists()
)


@unittest.skipUnless(HAVE_ASSETS, "Local kitchen, Panda, and cuRobo assets required")
class PandaHandoverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from cooke.human.gr1_end_effectors import gr1_scene_with_tools

        cls.scene = gr1_scene_with_tools(
            str(SCENE),
            "gripper",
            object_set="grasp-variety",
            kitchen_layout=LAYOUT,
            kitchen_panda=True,
            kitchen_island_depth=0.9,
            kitchen_appliances=True,
        )
        cls.path, _ = cls.scene.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.scene.__exit__(None, None, None)

    def setUp(self):
        import mujoco
        from cooke.robot.panda_handover import PandaHandover
        from cooke.robot.kitchen_panda import PANDA_HOME

        self.model = mujoco.MjModel.from_xml_path(self.path)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        mujoco.mj_forward(self.model, self.data)
        self.task = PandaHandover(self.model, self.data, 3)
        self.targets = PANDA_HOME.copy()
        self.addCleanup(self.task.close)

    def step(self):
        import mujoco
        import numpy as np

        self.task.update(self.targets)
        for name, value in self.targets.items():
            actuator = np.flatnonzero(self.model.actuator_trnid[:, 0] == self.model.joint(name).id)[0]
            self.data.ctrl[actuator] = value
        for _ in range(5):
            mujoco.mj_step(self.model, self.data)

    def test_staging_and_planner_coordinates(self):
        import numpy as np
        from cooke.robot.panda_handover import planning_request, object_bounds

        np.testing.assert_allclose(self.data.body("panda_base").xpos[:2], [1.25, 0], atol=1e-6)
        low, high = object_bounds(self.model, self.data, self.task.object_id)
        np.testing.assert_allclose(((low + high) / 2)[:2], [0.60, -0.15], atol=1e-6)
        request = planning_request(self.model, self.data, self.task.object_id)
        self.assertIn("handover_object", request["scene"]["cuboid"])
        self.assertGreater(len(request["scene"]["cuboid"]), 50)
        base = self.data.body("panda_base")
        grasp = base.xpos + base.xmat.reshape(3, 3) @ request["goals"]["grasp"][:3]
        np.testing.assert_allclose(grasp, (low + high) / 2 + [0.1, 0, 0.01], atol=1e-6)
        self.assertEqual(len(request["q"]), 7)
        self.assertEqual(self.task.python.parent.name, "bin")
        self.assertIn(".venv", str(self.task.python))

    def test_planning_failure_and_stop_never_execute_a_trajectory(self):
        import numpy as np
        from cooke.robot.panda_handover import ARM_JOINTS

        before = self.data.qpos.copy()
        with patch.object(self.task, "_plan", side_effect=RuntimeError("No feasible plan")):
            self.task.events.put("pick")
            self.task.update(self.targets)
            deadline = time.monotonic() + 2
            while self.task.state == "planning" and time.monotonic() < deadline:
                time.sleep(0.01)
                self.task.update(self.targets)
        self.assertEqual(self.task.state, "failed")
        self.assertIn("No feasible plan", self.task.status)
        np.testing.assert_array_equal(self.data.qpos, before)
        for name in ARM_JOINTS:
            self.assertEqual(self.targets[name], self.data.joint(name).qpos[0])
        self.task.events.put("release")
        self.task.update(self.targets)
        self.assertEqual(self.task.state, "failed")

    def test_live_obstacle_check_does_not_mutate_simulation(self):
        import mujoco
        import numpy as np

        address = self.model.joint("obj2_free").qposadr[0]
        self.data.qpos[address : address + 3] = self.data.body("panda_hand").xpos
        mujoco.mj_forward(self.model, self.data)
        before = self.data.qpos.copy()
        obstacle = self.task._unsafe_contact(self.data.qpos[self.task.arm_addresses])
        self.assertIsNotNone(obstacle)
        np.testing.assert_array_equal(self.data.qpos, before)

    def test_rejects_mid_path_wrist_flip_even_with_identical_endpoints(self):
        import mujoco
        import numpy as np

        q = self.data.qpos[self.task.arm_addresses].copy()
        base = self.data.body("panda_base").xmat.reshape(3, 3)
        hand = self.data.body("panda_hand").xmat.reshape(3, 3)
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, (base.T @ hand).reshape(-1))
        request = {"goals": {"grasp": [0, 0, 0, *quat]}}
        plan = {"trajectories": {name: [q.copy(), q.copy()] for name in ("approach", "grasp", "lift", "present")}}
        before = self.data.qpos.copy()
        self.task._validate_carry_orientation(plan, request)
        rotated = q.copy()
        rotated[-1] -= np.pi / 2
        plan["trajectories"]["present"].insert(1, rotated)
        with self.assertRaisesRegex(RuntimeError, "Unsafe present plan"):
            self.task._validate_carry_orientation(plan, request)
        np.testing.assert_array_equal(self.data.qpos, before)

    def test_rotation_without_translation_stops_and_keeps_grip(self):
        import mujoco
        import numpy as np
        from cooke.robot.panda_handover import FINGER_JOINTS

        initial = self.data.qpos.copy()
        for axis, degrees, reason in (
            ([1, 0, 0], 20, "tilted"),
            ([1, 0, 0], 180, "tilted"),
            ([0, 0, 1], 30, "rotated"),
        ):
            with self.subTest(axis=axis, degrees=degrees):
                self.data.qpos[:] = initial
                mujoco.mj_forward(self.model, self.data)
                hand = self.data.body("panda_hand")
                self.task.held_offset = hand.xmat.reshape(3, 3).T @ (self.data.xpos[self.task.object_id] - hand.xpos)
                self.task.held_rotation = hand.xmat.reshape(3, 3).T @ self.data.xmat[self.task.object_id].reshape(3, 3)
                self.task.state = "presented"
                self.targets.update({name: 0.0 for name in FINGER_JOINTS})
                address = self.task.object_qpos + 3
                delta = np.empty(4)
                mujoco.mju_axisAngle2Quat(delta, np.array(axis, dtype=float), np.deg2rad(degrees))
                mujoco.mju_mulQuat(self.data.qpos[address : address + 4], delta, initial[address : address + 4])
                mujoco.mj_forward(self.model, self.data)
                self.task.update(self.targets)
                self.assertEqual(self.task.state, "failed")
                self.assertIn(reason, self.task.status)
                for name in FINGER_JOINTS:
                    self.assertEqual(self.targets[name], 0.0)
                self.task.events.put("release")
                self.task.update(self.targets)
                self.assertEqual(self.task.state, "released")
                for name in FINGER_JOINTS:
                    self.assertEqual(self.targets[name], 0.04)

    @unittest.skipUnless(os.environ.get("RUN_CUROBO_INTEGRATION") == "1", "Opt-in CUDA planning/physics integration")
    def test_real_curobo_pick_present_and_release(self):
        import numpy as np

        for _ in range(200):
            self.step()
        self.task.events.put("pick")
        maximum_tilt = 0.0
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline and self.task.state != "presented":
            self.step()
            self.assertNotIn(self.task.state, ("failed", "stopped"), self.task.status)
            maximum_tilt = max(maximum_tilt, self.task._bottle_tilt(self.data))
            if self.task.state == "planning":
                time.sleep(0.002)
        self.assertEqual(self.task.state, "presented", self.task.status)
        self.assertTrue(Path(self.task.plan["source"]).is_relative_to(CUROBO_ROOT))
        for _ in range(6000):
            self.step()
            self.assertEqual(self.task.state, "presented", self.task.status)
            maximum_tilt = max(maximum_tilt, self.task._bottle_tilt(self.data))
        self.assertLess(maximum_tilt, np.deg2rad(5))
        print(f"Maximum bottle tilt during pickup, transport and 60 s hold: {np.rad2deg(maximum_tilt):.2f} degrees")
        self.assertEqual(self.task.state, "presented", self.task.status)
        held = self.data.xpos[self.task.object_id].copy()
        self.assertGreater(held[2], self.task.initial_object[2] + 0.15)
        self.assertLess(held[0], 0.63)
        self.assertFalse(self.data.warning.number.any())
        self.task.events.put("release")
        for _ in range(200):
            self.step()
        self.assertEqual(self.task.state, "released")
        self.assertLess(self.data.xpos[self.task.object_id, 2], held[2] - 0.1)
        self.assertTrue(np.isfinite(self.data.qpos).all())


if __name__ == "__main__":
    unittest.main()
