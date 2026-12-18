"""Task options that start the same way on every task: Sandwich's own request queue, Cleanup's paid robot runs (no
extra step first, only the per-episode cost cap) and Cleanup's edited solo and pair files. No physics, no model call.
"""

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

import campaign_run  # noqa: E402
from cooke.tasks.cleanup import collab as ccl  # noqa: E402
from scripts.run.cleanup import benchmark as cleanup  # noqa: E402


def value(argv, flag):
    return argv[len(argv) - 1 - argv[::-1].index(flag) + 1]


class CleanupEditedFiles(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def edited(self, condition, old, new):
        text = (ROOT / "configs/tasks/cleanup" / f"{condition}.yaml").read_text()
        self.assertIn(old, text)
        path = self.folder / f"{condition}.yaml"
        path.write_text(text.replace(old, new))
        return path

    def test_the_committed_files_give_the_committed_settings(self):
        for condition in ("solo", "pair"):
            with self.subTest(condition=condition):
                args = SimpleNamespace(condition=condition, experiment=ROOT / "configs/tasks/cleanup" / f"{condition}.yaml")
                self.assertIsNone(cleanup.evaluation_spec(args))
                self.assertIsNone(cleanup.reference_spec(args))

    def test_an_edited_time_limit_is_used(self):
        for condition in ("solo", "pair"):
            with self.subTest(condition=condition):
                args = SimpleNamespace(condition=condition,
                                       experiment=self.edited(condition, "simulation_s: 900", "simulation_s: 300"))
                self.assertIsNone(cleanup.evaluation_spec(args))
                reference = cleanup.reference_spec(args)
                self.assertEqual(reference["sim_cap_s"], 300)
                self.assertEqual(cleanup.runner_config("cleanup", condition, reference)["episode"]["sim_cap_s"], 300)
                argv, _, meta = cleanup.cleanup_command(condition, self.folder / "out", seed=0, reference=reference)
                self.assertEqual(value(argv, "--sim-cap"), "300")
                self.assertEqual(meta["sim_cap_s"], 300.0)
                committed, _, _ = cleanup.cleanup_command(condition, self.folder / "out", seed=0)
                self.assertEqual(value(committed, "--sim-cap"), "900")

    def test_a_setting_cleanup_does_not_read_is_refused(self):
        args = SimpleNamespace(condition="solo", experiment=self.edited(
            "solo", "  wall_minutes: 660", "  wall_minutes: 660\n  success_hold_s: 2"))
        with self.assertRaisesRegex(ValueError, "success_hold_s"):
            cleanup.evaluation_spec(args)
        args = SimpleNamespace(condition="collab", experiment=self.edited("solo", "900", "300"))
        with self.assertRaisesRegex(ValueError, "runner_defaults"):
            cleanup.evaluation_spec(args)


class CleanupPaidRobot(unittest.TestCase):
    def test_a_paid_evaluation_episode_has_no_probe_step(self):
        with tempfile.TemporaryDirectory() as folder:
            argv, _, meta = cleanup.cleanup_command("collab", Path(folder) / "seed-0", seed=0, language="on",
                                                    robot_model="gemini-openrouter", human_policy="engine")  # fmt: skip
        self.assertFalse([part for part in argv if "probe" in str(part)])
        self.assertNotIn("require_probe", meta)
        self.assertIn("--robot-max-cost-usd", argv)
        args = SimpleNamespace(condition="collab", experiment=None, setting=None, layout=None, pnp_fallback=False,
                               robot_api_model=None, language="on", robot_model="gemini-openrouter")  # fmt: skip
        self.assertIsNone(cleanup.cleanup_errors(args))

    def test_the_runner_preflight_checks_the_cost_cap_only(self):
        gates = dict(paid=True, cap_usd=10.0, cache_guard=True, key=dict(ok=True, why=None), qwen="skipped", leak=None,
                     cache_mode="native")  # fmt: skip
        report = ccl.preflight(**gates)
        self.assertTrue(report["ok"])
        self.assertFalse([c for c in report["checks"] if "probe" in c["check"]])
        self.assertFalse(ccl.preflight(**dict(gates, cap_usd=-1.0))["ok"])


class SandwichQueue(unittest.TestCase):
    def test_a_model_person_run_starts_its_own_queue(self):
        class Stop(Exception):
            pass

        started = []

        class FakeQueue:
            def __init__(self, python, out, env):
                started.append(out)
                self.url = "http://127.0.0.1:1"

            def stop(self):
                started.append("stopped")

        health = mock.Mock(**{"json.return_value": {"mode": "standard"}})
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch("cooke.submission.evaluate.Queue", FakeQueue), \
                mock.patch.object(campaign_run.requests, "get", return_value=health) as get, \
                mock.patch("cooke.runtime.run_source.freeze_source", side_effect=Stop), \
                mock.patch("atexit.register"), \
                mock.patch.object(sys, "argv", ["campaign_run.py", "--task", "sandwich", "--condition", "pair-qwen",
                                                "--eval-mode", "latency-free-comm-off",
                                                "--seeds", "204", "--out", str(Path(folder) / "run")]):  # fmt: skip
            with self.assertRaises(Stop):
                campaign_run.main()
        self.assertEqual(started, [(Path(folder) / "run").resolve()])
        self.assertEqual(get.call_args.args[0], "http://127.0.0.1:1/health")


if __name__ == "__main__":
    unittest.main()
