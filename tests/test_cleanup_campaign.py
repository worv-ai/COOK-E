"""Kitchen Cleanup through the campaign entry point (campaign_run.py --task cleanup, cleanup_benchmark.cleanup_command):
the episode command of each condition, the paid robot's gates, the flags a cleanup campaign refuses, and the person's
seed on every Qwen request. No physics, no model call.

  PYTHONPATH=. python -m unittest tests.test_cleanup_campaign
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts/run"))

import benchmark_run  # noqa: E402, F401
import campaign_run  # noqa: E402, F401

sys.path.insert(0, str(REPO))
from scripts.run.cleanup import benchmark as cleanup_benchmark  # noqa: E402

from cooke.tasks.cleanup import rules as cr  # noqa: E402
from cooke.tasks.cleanup.agent import QwenSelector  # noqa: E402

CLEANUP_FIXTURES = Path(__file__).resolve().parent / "fixtures/state_engine/kitchen_cleanup"


def value(argv, flag):
    return argv[argv.index(flag) + 1]


class CleanupCommandTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.out = Path(self.temp.name) / "seed-3"
        self.env = patch.dict(os.environ, {"QWEN_URL": "http://127.0.0.1:1"})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.temp.cleanup()


    def test_a_free_robot_gets_no_paid_flags(self):
        argv, env, meta = cleanup_benchmark.cleanup_command("collab", self.out, language="off", robot_model="scripted",
                                                        human_policy="engine")  # fmt: skip
        self.assertEqual((value(argv, "--robot-model"), value(argv, "--human-policy")), ("scripted", "engine"))
        self.assertEqual(value(argv, "--on-robot-end"), "continue")
        for flag in ("--robot-calls", "--cache-mode"):
            self.assertNotIn(flag, argv)
        self.assertNotIn("ROBOT_OPENROUTER_PROVIDER", env)
        self.assertIsNone(meta["robot_scope"])


    def test_the_launcher_prints_and_refuses(self):
        run = [sys.executable, str(REPO / "scripts/run/benchmark_run.py")]
        done = subprocess.run(run + ["--task", "cleanup", "--condition", "pair", "--seed", "2", "--out", str(self.out),
                                     "--print-command"], capture_output=True, text=True)  # fmt: skip
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(json.loads(done.stdout)["configuration"]["people"], 2)
        refused = subprocess.run(run + ["--task", "cleanup", "--condition", "solo", "--layout", "short", "--out",
                                        str(self.out)], capture_output=True, text=True)  # fmt: skip
        self.assertEqual(refused.returncode, 2)
        sandwich = subprocess.run(run + ["--condition", "solo", "--language", "on", "--print-command"],
                                  capture_output=True, text=True)  # fmt: skip
        self.assertEqual(sandwich.returncode, 2)


class CampaignFlagsTest(unittest.TestCase):
    def args(self, **kw):
        base = dict(condition="collab", experiment=None, setting=None, layout=None, pnp_fallback=False,
                    robot_api_model=None, language="on", robot_model="gemini-openrouter")  # fmt: skip
        return SimpleNamespace(**{**base, **kw})

    def test_a_cleanup_campaign_takes_its_settings_from_the_config(self):
        self.assertIsNone(cleanup_benchmark.cleanup_errors(self.args()))
        self.assertIsNone(cleanup_benchmark.cleanup_errors(self.args(robot_model="scripted", language="off")))
        self.assertIsNone(cleanup_benchmark.cleanup_errors(self.args(condition="solo", language=None)))
        for bad in (self.args(condition="recovery"), self.args(layout="short"), self.args(experiment=Path("x.yaml")),
                    self.args(language=None), self.args(robot_model="no-such-robot"),
                    self.args(condition="pair", language="on")):  # fmt: skip
            self.assertIsNotNone(cleanup_benchmark.cleanup_errors(bad), bad)
        self.assertIn("Qwen person", cleanup_benchmark.cleanup_seed_scope("qwen"))
        self.assertTrue(cleanup_benchmark.cleanup_seed_scope("engine").startswith("none"))


class PersonSeedTest(unittest.TestCase):
    def ask(self, selector):
        with patch("urllib.request.urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value.read.return_value = json.dumps(
                {"answer_text": '{"task": "x"}'}
            ).encode()
            self.assertEqual(selector._ask("what now?"), {"task": "x"})
            return json.loads(urlopen.call_args[0][0].data)

    def test_the_seed_goes_with_every_request_and_only_when_set(self):
        spec = cr.load_spec(CLEANUP_FIXTURES)
        self.assertEqual(self.ask(QwenSelector("http://127.0.0.1:1", spec, seed=7))["seed"], 7)
        self.assertNotIn("seed", self.ask(QwenSelector("http://127.0.0.1:1", spec)))


class PairHandOverTest(unittest.TestCase):
    """cleanup_run.sweeps_handed_over: a zone's sweep goes to the other only for a stone of it out of its owner's
    reach at rest (two-person seed 401: the brush on its way home and a stone under the partner's stroke handed the
    person's zones over for a tick each, 26/28)."""

    def setUp(self):
        sys.path.insert(0, str(REPO / "scripts/run/cleanup"))
        import cleanup_run

        self.f = cleanup_run.sweeps_handed_over

    def test_a_stone_at_rest_out_of_reach_hands_its_zone_over(self):
        blocked = {"Sweep_board": "out of reach: zone board (crumb_1) is 0.88 m ahead, 0.20 m aside",
                   "Sweep_plates": "the partner is working there (6 cm away)",
                   "ReturnTool_hand_brush": "out of reach: hand_brush is 0.93 m ahead, 0.68 m aside"}  # fmt: skip
        self.assertEqual(self.f(blocked, {"PutAway_bread_0"}), ["Sweep_board"])
        self.assertEqual(self.f(blocked, set()), ["Sweep_board"])

    def test_not_while_the_other_sweeps_nor_for_the_brush_on_its_way(self):
        stone = {"Sweep_board": "out of reach: zone board (crumb_2) is 0.79 m ahead, 0.46 m aside"}
        self.assertEqual(self.f(stone, {"Sweep_board_far"}), [])
        brush = {"Sweep_plates": "out of reach: hand_brush is 0.93 m ahead, 0.68 m aside",
                 "Sweep_middle": "out of reach: hand_brush is on the floor"}  # fmt: skip
        self.assertEqual(self.f(brush, {"ReturnTool_hand_brush"}), [])
        self.assertEqual(self.f(brush, set()), [])
        self.assertEqual(self.f(None, set()), [])


if __name__ == "__main__":
    unittest.main()
