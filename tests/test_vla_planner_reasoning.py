"""settings.yaml vla_planner.reasoning: the <backend>+planner planner sends thinking off, the person's Qwen
keeps human.reasoning; free (no network: the request body is built and captured, never sent)."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

from cooke.robot import vla_robot_seat as vs  # noqa: E402
from cooke.runtime.run_spec import shared_settings  # noqa: E402


class PlannerReasoning(unittest.TestCase):
    def test_settings(self):
        s = shared_settings()
        self.assertEqual(s["vla_planner"]["reasoning"], "off")
        self.assertEqual(s["human"]["reasoning"], "off")

    def test_planner_sends_thinking_off(self):
        brain = vs._QwenBrain(1.0, key="sk-or-test-never-sent")
        self.assertEqual(brain.human["reasoning"], "off")
        sent = []

        def post(body):
            sent.append(body)
            raise RuntimeError("captured")

        brain.chat._post = post
        schema = {"type": "object", "properties": {"tool": {"type": "string"}}, "required": ["tool"],
                  "additionalProperties": False}
        with self.assertRaises(RuntimeError):
            brain("system", "user", [], schema)
        self.assertEqual(sent[0]["reasoning"], {"enabled": False})
        self.assertEqual(sent[0]["model"], shared_settings()["human"]["model"])


if __name__ == "__main__":
    unittest.main()
