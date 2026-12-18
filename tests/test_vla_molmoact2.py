"""The MolmoAct2 VLA modes (exp/vla-molmoact2): settings, adapter conventions, wire format, mode routing. No GPU."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

from cooke.robot import model_robot_vla as mrv  # noqa: E402
from cooke.robot import vla_molmoact2 as vm  # noqa: E402
from cooke.runtime.run_spec import evaluation_experiment, write_evaluation  # noqa: E402


class Settings(unittest.TestCase):
    def test_vla_agents_and_their_caps(self):
        agents = yaml.safe_load((ROOT / "configs/benchmark/settings.yaml").read_text())["agents"]
        self.assertEqual(agents["molmoact2"]["cost_usd"], 0)
        for agent in ("molmoact2+astra", "molmoact2+planner"):
            self.assertGreater(agents[agent]["cost_usd"], 0)
        self.assertEqual(agents["molmoact2+astra"]["model"], "molmoact2+" + agents["astra"]["model"])
        vla = ("molmoact2", "pi05")
        self.assertTrue(all(mrv.is_vla(agents[a]["model"]) for a in agents if a.startswith(vla)))
        self.assertFalse(any(mrv.is_vla(agents[a]["model"]) for a in agents if not a.startswith(vla)))

    def test_vla_agents_only_on_wired_tasks(self):
        wired = yaml.safe_load((ROOT / "configs/benchmark/vla.yaml").read_text())["wired_tasks"]
        self.assertEqual(set(wired), {"canape", "sandwich", "cleanup", "fruit-skewer", "smores"})
        for task in wired:
            doc = evaluation_experiment(task, "latency-free-comm-off", "molmoact2")
            self.assertEqual(doc["agents"]["robot"]["model"], "molmoact2")

    def test_existing_agents_unchanged_by_the_vla_entries(self):
        with tempfile.TemporaryDirectory() as folder:
            text = write_evaluation("canape", "latency-aware-comm-on", "astra", folder).read_text()
        self.assertNotIn("molmoact2", text)

    def test_instructions_for_every_task(self):
        data = yaml.safe_load((ROOT / "configs/benchmark/vla.yaml").read_text())
        for task in ("canape", "fruit-skewer", "sandwich", "cleanup", "smores"):
            self.assertLess(len(data["instructions"][task]), 640)


class Adapter(unittest.TestCase):
    def test_action_layout(self):
        a = np.arange(14, dtype=float) / 10.0
        a[6], a[13] = 1.4, -0.2
        joints, grips = vm.split_action(a)
        np.testing.assert_allclose(joints["left"], a[:6])
        np.testing.assert_allclose(joints["right"], a[7:13])
        self.assertEqual(grips, {"left": 1.0, "right": 0.0})

    def test_crop_keeps_the_width_and_the_centre(self):
        image = np.zeros((480, 640, 3), np.uint8)
        image[60:420] = 255
        out = vm.VlaCameras.crop(image)
        self.assertEqual(out.shape, (360, 640, 3))
        self.assertTrue((out == 255).all())

    def test_gripper_command_inverts_the_state(self):
        from types import SimpleNamespace

        spec = SimpleNamespace(gripper_open=-0.04695, gripper_closed=0.01)
        for fraction in (1.0, 0.7, 0.39, 0.1):
            q = vm.gripper_target(spec, fraction)
            self.assertAlmostEqual(float(np.clip(q / spec.gripper_open, 0, 1)), fraction, places=9)
        self.assertEqual(vm.gripper_target(spec, 0.02), 0.01)

    def test_interface_constants(self):
        self.assertEqual((vm.ACTION_HZ, vm.HORIZON, vm.STATE_DIM), (30.0, 30, 14))
        self.assertEqual(vm.CAMERA_ORDER, ("cam_head", "cam_left_wrist", "cam_right_wrist"))


class Wire(unittest.TestCase):
    def test_client_round_trip(self):
        seen = {}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                with np.load(io.BytesIO(body), allow_pickle=False) as z:
                    seen.update(task=bytes(z["task"]).decode(), state=z["state"].copy(), top=z["top"].shape)
                buffer = io.BytesIO()
                np.savez(buffer, actions=np.tile(seen["state"], (30, 1)), infer_s=np.array([0.25]))
                data = buffer.getvalue()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            client = vm.MolmoAct2Client(f"http://127.0.0.1:{server.server_port}/act", timeout=10)
            images = [np.zeros((360, 640, 3), np.uint8)] * 3
            state = np.linspace(0, 1, 14).astype(np.float32)
            actions, infer_s, wall_s = client.act(images, state, "pick up the cracker")
        finally:
            server.shutdown()
        self.assertEqual(seen["task"], "pick up the cracker")
        self.assertEqual(seen["top"], (360, 640, 3))
        self.assertEqual(actions.shape, (30, 14))
        np.testing.assert_allclose(actions[0], state, atol=1e-6)
        self.assertEqual(infer_s, 0.25)


class Routing(unittest.TestCase):
    def test_other_agents_get_the_unchanged_control(self):
        with mock.patch.object(mrv.mr, "ModelRobotControl") as base:
            mrv.robot_control("controller", "yam", "astra", vla={"url": "x"}, finger=1)
        base.assert_called_once_with("controller", "yam", "astra", finger=1)

    def test_astra_mode_b_keeps_the_agents_provider(self):
        with mock.patch.object(mrv, "VlaAgentControl") as control:
            mrv.robot_control("c", "yam", "molmoact2+astra", vla={"url": "u"})
        args, kwargs = control.call_args
        self.assertEqual(args[2], "astra")
        self.assertNotIn("provider", kwargs)

    def test_vla_rate_rule_not_the_agent_cap(self):
        stream = mrv._VlaStream.__new__(mrv._VlaStream)
        stream.calls, stream.t0 = 0, 10.0
        self.assertTrue(stream.allowed(10.0))
        stream.calls = mrv.VLA_CALLS_ALLOWANCE
        self.assertFalse(stream.allowed(10.0))
        self.assertTrue(stream.allowed(10.0 + 1.0))
        stream.calls = 450
        self.assertTrue(stream.allowed(10.0 + 200.0))

    def test_latency_aware_charge_is_the_calibrated_value(self):
        data = yaml.safe_load((ROOT / "configs/benchmark/vla.yaml").read_text())
        self.assertEqual(data["latency_aware_charge_s"], 0.16)
        self.assertEqual(data["dtype"], "bfloat16")
        with mock.patch.dict("os.environ", {"HRC_VLA_URL": "http://x/act"}):
            self.assertEqual(mrv.runner_spec("canape")["charge_s"], 0.16)

    def test_instruct_schema(self):
        self.assertEqual(set(mrv.instruct_schema()["properties"]), {"tool", "instruct_vla"})


if __name__ == "__main__":
    unittest.main()
