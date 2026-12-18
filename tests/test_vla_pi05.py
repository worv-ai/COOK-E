"""π0.5 as a second VLA backend (exp/vla-pi05): names, settings, charge, prompts, server check. No GPU."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

from cooke.robot import model_robot_vla as mrv  # noqa: E402
from cooke.robot import vla_molmoact2 as vm  # noqa: E402
from cooke.runtime.run_spec import evaluation_experiment, write_evaluation  # noqa: E402


class Names(unittest.TestCase):
    def test_backend_of_every_mode(self):
        cases = [("pi05", "pi05"), ("pi05+astra", "pi05"), ("pi05+planner", "pi05"), ("molmoact2+astra", "molmoact2"),
                 ("molmoact2+planner", "molmoact2"), ("molmoact2", "molmoact2"), ("astra", None), ("argon", None),
                 ("pi05-yam", None), (None, None)]  # fmt: skip
        for name, backend in cases:
            self.assertEqual(mrv.backend_of(name), backend, name)
            self.assertEqual(mrv.is_vla(name), backend is not None, name)

    def test_routes_and_free_modes(self):
        self.assertEqual(mrv.agent_route("pi05+astra"), "astra")
        self.assertEqual(mrv.agent_route("molmoact2+astra"), "astra")
        for name in ("pi05", "pi05+planner", "molmoact2", "molmoact2+planner"):
            self.assertIsNone(mrv.agent_route(name))
            self.assertTrue(mrv.is_free_vla(name))
        self.assertFalse(mrv.is_free_vla("pi05+astra"))
        self.assertFalse(mrv.is_free_vla("astra"))

    def test_settings_agents(self):
        agents = yaml.safe_load((ROOT / "configs/benchmark/settings.yaml").read_text())["agents"]
        for suffix in ("", "+astra", "+planner"):
            self.assertEqual(agents["pi05" + suffix]["cost_usd"], agents["molmoact2" + suffix]["cost_usd"])
        self.assertEqual(agents["pi05+astra"]["model"], "pi05+" + agents["astra"]["model"])
        for task in yaml.safe_load((ROOT / "configs/benchmark/vla.yaml").read_text())["wired_tasks"]:
            doc = evaluation_experiment(task, "latency-aware-comm-off", "pi05")
            self.assertEqual(doc["agents"]["robot"]["model"], "pi05")

    def test_existing_agents_unchanged(self):
        with tempfile.TemporaryDirectory() as folder:
            text = write_evaluation("canape", "latency-aware-comm-on", "astra", folder).read_text()
        self.assertNotIn("pi05", text)


class Planner(unittest.TestCase):
    """pi05+planner: molmoact2+planner's planner (vla_robot_seat) with pi0.5 executing."""

    def test_names_routes_caps(self):
        for name in ("pi05+planner", "molmoact2+planner"):
            self.assertIn(mrv.backend_of(name), ("pi05", "molmoact2"))
            self.assertIsNone(mrv.agent_route(name))
            self.assertTrue(mrv.seat_planner(name))
            self.assertTrue(mrv.is_free_vla(name))
        self.assertEqual(mrv.seat_cap("pi05+planner"), mrv.seat_cap("molmoact2+planner"))

    def test_settings_and_wired_tasks(self):
        agents = yaml.safe_load((ROOT / "configs/benchmark/settings.yaml").read_text())["agents"]
        self.assertEqual(agents["pi05+planner"]["api_model"], agents["molmoact2+planner"]["api_model"])
        for task in yaml.safe_load((ROOT / "configs/benchmark/vla.yaml").read_text())["wired_tasks"]:
            for name in ("pi05+planner", "molmoact2+planner"):
                doc = evaluation_experiment(task, "latency-aware-comm-on", name)
                self.assertEqual(doc["agents"]["robot"]["model"], name)

    def test_planner_robot_gets_pi05_backend_and_charge(self):
        from cooke.robot import vla_robot_seat as seat

        with mock.patch.dict("os.environ", {"HRC_VLA_URL": "http://x/act"}):
            spec = mrv.runner_spec("canape", "pi05")
        with mock.patch.object(mrv, "VlaAgentControl") as control, mock.patch.object(seat, "SeatBrainPlanner") as planner:
            mrv.robot_control("c", "yam", "pi05+planner", vla=spec, timing=("charged",))
        args, kwargs = control.call_args
        self.assertEqual((args[2], kwargs["backend"], kwargs["charge_s"]), ("planner", "pi05", 0.04))
        self.assertIs(kwargs["provider"], planner.return_value)
        planner.assert_called_once_with(cap_usd=mrv.seat_cap("pi05+planner"), timing="charged")
        planner.return_value.bind.assert_called_once_with(control.return_value)


class Spec(unittest.TestCase):
    def test_backend_charge_and_shared_settings(self):
        data = yaml.safe_load((ROOT / "configs/benchmark/vla.yaml").read_text())
        pi05 = data["backends"]["pi05"]
        self.assertEqual(pi05["model"], vm.BACKENDS["pi05"]["model"])
        self.assertEqual(pi05["revision"], vm.BACKENDS["pi05"]["revision"])
        with mock.patch.dict("os.environ", {"HRC_VLA_URL": "http://x/act"}):
            spec, base = mrv.runner_spec("canape", "pi05"), mrv.runner_spec("canape")
        self.assertIsInstance(pi05["latency_aware_charge_s"], float)
        self.assertGreater(pi05["latency_aware_charge_s"], 0.0)
        self.assertIsInstance(pi05["compile"], bool)
        self.assertEqual(spec["charge_s"], pi05["latency_aware_charge_s"])
        self.assertEqual(base["charge_s"], 0.16)
        self.assertEqual((spec["backend"], base["backend"]), ("pi05", "molmoact2"))
        for key in ("instruction", "camera_profile", "exec_steps"):
            self.assertEqual(spec[key], base[key], key)

    def test_spec_of_another_backend_is_refused(self):
        with mock.patch.dict("os.environ", {"HRC_VLA_URL": "http://x/act"}):
            spec = mrv.runner_spec("canape")
        with self.assertRaises(ValueError):
            mrv.robot_control("c", "yam", "pi05", vla=spec)

    def test_mode_b_gets_its_backend(self):
        with mock.patch.object(mrv, "VlaAgentControl") as control:
            mrv.robot_control("c", "yam", "pi05+astra", vla={"url": "u", "backend": "pi05"})
        args, kwargs = control.call_args
        self.assertEqual((args[2], kwargs["backend"]), ("astra", "pi05"))


class Prompts(unittest.TestCase):
    def test_molmoact2_text_unchanged_and_pi05_named(self):
        self.assertEqual(mrv.instruct_description("molmoact2"), mrv.INSTRUCT_DESCRIPTION)
        text = mrv.instruct_description("pi05")
        self.assertIn("action model (pi0.5) that executes", text)
        self.assertNotIn("MolmoAct2", text)
        self.assertEqual(mrv.label("molmoact2", True), "MolmoAct2-BimanualYAM")

    def test_metadata(self):
        self.assertNotIn("backend", vm.vla_metadata())
        meta = vm.vla_metadata("pi05")
        self.assertEqual((meta["backend"], meta["model"]), ("pi05", "helen9975/pi05-molmoact-yam"))
        self.assertEqual((meta["horizon"], meta["action_hz"]), (30, 30.0))


class ServerCheck(unittest.TestCase):
    def test_served_backend(self):
        self.assertEqual(vm.served_backend({"norm_tag": vm.NORM_TAG}), "molmoact2")
        self.assertEqual(vm.served_backend({"backend": "pi05"}), "pi05")

    def test_wrong_server_is_refused(self):
        stream = mrv._VlaStream.__new__(mrv._VlaStream)
        stream.backend, stream.client = "pi05", mock.Mock(url="u")
        stream.client.health.return_value = {"status": "ok", "norm_tag": vm.NORM_TAG}
        with self.assertRaises(RuntimeError):
            stream.check_server()
        stream.client.health.return_value = {"status": "ok", "backend": "pi05"}
        stream.check_server()
        stream.client.health.side_effect = OSError("not up")
        with self.assertRaisesRegex(RuntimeError, "not up"):
            stream.check_server()
        with mock.patch.object(mrv.replay_source, "source", return_value=object()):
            stream.check_server()


if __name__ == "__main__":
    unittest.main()
