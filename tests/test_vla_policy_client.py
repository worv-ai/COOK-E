"""The VLA glue: 14-D YAM state/action mapping, the official clients against wire-format stand-ins, the driver's rate."""

import importlib.util
from pathlib import Path
import sys
import unittest

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/run"))

from cooke.robot import vla_policy_client as vc  # noqa: E402

OPEN = -0.04695
HAVE_WIRE = all(importlib.util.find_spec(m) for m in ("json_numpy", "requests", "websockets", "msgpack"))
HAVE_VENDORED = (vc.MOLMOACT2_ROOT / "sim_eval").is_dir() and vc.OPENPI_CLIENT_SRC.is_dir()


def tiny_model():
    """Two 6-joint arms plus a prismatic finger each, named like the kitchen rig's YAM."""
    bodies = []
    for side in ("left", "right"):
        joints = "".join(
            f'<body name="yam_{side}_l{i}"><joint name="yam_{side}_joint{i}" type="hinge" range="-1 1"/>'
            '<geom size="0.01" mass="0.1"/>'
            for i in range(1, 7)
        )
        finger = (
            f'<body name="yam_{side}_f"><joint name="yam_{side}_joint7" type="slide" range="-0.047 0"/>'
            '<geom size="0.01" mass="0.1"/></body>'
        )
        bodies.append(joints + finger + "</body>" * 6)
    xml = f'<mujoco><compiler angle="radian"/><worldbody>{"".join(bodies)}</worldbody></mujoco>'
    return mujoco.MjModel.from_xml_string(xml)


def joint_map(model):
    arm = {s: tuple(f"yam_{s}_joint{i}" for i in range(1, 7)) for s in vc.SIDES}
    finger = {s: f"yam_{s}_joint7" for s in vc.SIDES}
    ranges = {}
    for s in vc.SIDES:
        for n in (*arm[s], finger[s]):
            j = model.joint(n).id
            ranges[n] = tuple(float(v) for v in model.jnt_range[j])
    return vc.YamJointMap(arm, finger, OPEN, ranges)


class MappingTest(unittest.TestCase):
    def setUp(self):
        self.model = tiny_model()
        self.data = mujoco.MjData(self.model)
        self.map = joint_map(self.model)

    def test_grip_convention_is_fraction_open(self):
        self.assertAlmostEqual(self.map.grip_fraction(OPEN), 1.0)
        self.assertAlmostEqual(self.map.grip_fraction(0.0), 0.0)
        self.assertAlmostEqual(self.map.grip_fraction(0.01), 0.0)
        self.assertAlmostEqual(self.map.finger_metres(1.0), OPEN)
        self.assertAlmostEqual(self.map.finger_metres(0.0), 0.0)
        self.assertAlmostEqual(self.map.finger_metres(1.7), OPEN)

    def test_state_layout_left_block_first(self):
        for k, s in enumerate(vc.SIDES):
            for i in range(1, 7):
                self.data.qpos[self.model.jnt_qposadr[self.model.joint(f"yam_{s}_joint{i}").id]] = 0.1 * i + k
            self.data.qpos[self.model.jnt_qposadr[self.model.joint(f"yam_{s}_joint7").id]] = OPEN / 2
        state = self.map.state(self.model, self.data)
        self.assertEqual(state.shape, (14,))
        np.testing.assert_allclose(state[:6], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], atol=1e-6)
        np.testing.assert_allclose(state[7:13], [1.1, 1.2, 1.3, 1.4, 1.5, 1.6], atol=1e-6)
        self.assertAlmostEqual(float(state[6]), 0.5, places=5)
        self.assertAlmostEqual(float(state[13]), 0.5, places=5)

    def test_targets_clip_to_joint_ranges(self):
        action = np.array([0.5, 2.0, -2.0, 0, 0, 0, 1.0, 0, 0, 0, 0, 0, 0.3, 0.0], np.float32)
        joints, fingers = self.map.targets(action)
        self.assertAlmostEqual(joints["yam_left_joint1"], 0.5, places=6)
        self.assertEqual(joints["yam_left_joint2"], 1.0)
        self.assertEqual(joints["yam_left_joint3"], -1.0)
        self.assertAlmostEqual(joints["yam_right_joint6"], 0.3, places=6)
        self.assertAlmostEqual(fingers["left"], OPEN)
        self.assertAlmostEqual(fingers["right"], 0.0)
        joints2, _ = self.map.targets(np.concatenate([action, np.zeros(18, np.float32)]))
        self.assertEqual(joints, joints2)
        with self.assertRaises(ValueError):
            self.map.targets(np.full(14, np.nan))

    def test_vertical_fov_from_horizontal(self):
        self.assertAlmostEqual(vc.vfov_from_hfov(90.0, 640, 640), 90.0, places=6)
        self.assertAlmostEqual(vc.vfov_from_hfov(87.0, 640, 360), 56.18, places=1)


class FakePolicy:
    """Chunks of 30 constant actions; counts requests (images are rendered only for a request)."""

    name, image_size = "fake", (36, 64)

    def __init__(self):
        self._queue, self.requests = [], 0

    def reset(self):
        self._queue.clear()

    @property
    def pending(self):
        return len(self._queue)

    def next_action(self, images, state, instruction):
        if not self._queue:
            assert all(im is not None for im in images)
            self.requests += 1
            self._queue = [np.full(14, 0.2, np.float32)] * 30
        return self._queue.pop(0)


class FakeCameras:
    def __init__(self):
        self.renders = 0

    def render(self, data):
        self.renders += 1
        return [np.zeros((36, 64, 3), np.uint8)] * 3


class DriverTest(unittest.TestCase):
    def test_rate_and_chunk_reuse(self):
        model = tiny_model()
        data = mujoco.MjData(model)
        policy, cams = FakePolicy(), FakeCameras()
        driver = vc.VlaArmDriver(policy, joint_map(model), cams, hz=30.0)
        driver.start("pick up the bread")
        targets = {}
        for tick in range(100):
            data.time = tick * 0.01
            targets.clear()
            driver.update(model, data, lambda: data, targets, {})
        self.assertEqual(driver.steps, 30)
        self.assertEqual(policy.requests, 1)
        self.assertEqual(cams.renders, 1)
        self.assertAlmostEqual(targets["yam_left_joint1"], 0.2, places=6)

    def test_max_joint_step_limits_jumps(self):
        model = tiny_model()
        data = mujoco.MjData(model)
        driver = vc.VlaArmDriver(FakePolicy(), joint_map(model), FakeCameras(), hz=30.0, max_joint_step=0.05)
        driver.start("x")
        targets = {}
        driver.update(model, data, data, targets, {})
        self.assertAlmostEqual(targets["yam_left_joint1"], 0.05, places=6)


@unittest.skipUnless(HAVE_WIRE and HAVE_VENDORED, "needs json_numpy/requests/websockets and the vendored repos")
class OfficialClientTest(unittest.TestCase):
    """Our observations through the official clients, against stand-ins of the official servers' wire formats."""

    def test_molmoact2_client(self):
        import vla_battery as vb

        url = vb.start_stub_molmoact2(18291)
        policy = vc.MolmoAct2Policy(url, n_action_steps=10)
        state = np.arange(14, dtype=np.float32) / 10
        images = [np.zeros((360, 640, 3), np.uint8)] * 3
        first = policy.next_action(images, state, "put the bread on the plate")
        np.testing.assert_allclose(first, state)
        self.assertEqual(policy.pending, 9)

    def test_pi05_client(self):
        import vla_battery as vb

        url = vb.start_stub_pi05(18292)
        policy = vc.make_policy("pi05-yam", url)
        self.assertEqual(policy.metadata.get("action_horizon"), 49)
        state = np.arange(14, dtype=np.float32) / 10
        action = policy.next_action([np.zeros((480, 640, 3), np.uint8)] * 3, state, "press the lever")
        self.assertEqual(action.shape, (14,))
        np.testing.assert_allclose(action, state)
        self.assertEqual(policy.pending, 48)


if __name__ == "__main__":
    unittest.main()
