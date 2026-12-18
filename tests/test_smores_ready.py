"""Task text/capability checks without network (the S'mores branch's joint-budget tests left with its transports)."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run.smores.human_prompt import interface, limit_schema, validate_command
from cooke.human import human_policy as hp
from cooke.runtime.run_spec import evaluation_experiment


class Ready(unittest.TestCase):
    def test_shared_builder_defaults_and_task_capabilities(self):
        common = hp.system_prompt("candidates", {}, "card")
        self.assertIn("sandwich", common)
        prompt = hp.system_prompt(
            "candidates", {"TakeLoadedSkewer": "take a rod"}, "public card", public_task=True, interface=interface()
        )
        for stale in ("sandwich", "guest", "toaster", "put_down", "inspect with", "human_engine.finalization", "bread"):
            self.assertNotIn(stale, prompt.lower())
        schema = limit_schema(hp.schema("candidates", ["TakeLoadedSkewer"]))
        self.assertEqual(
            schema["properties"]["command"]["properties"]["type"]["enum"], ["start_task", "continue", "wait", "stop"]
        )
        with self.assertRaises(ValueError):
            validate_command(dict(type="inspect"), {})
        for mode in ("latency-free-comm-on", "latency-free-comm-off", "latency-aware-comm-on", "latency-aware-comm-off"):
            config = evaluation_experiment("smores", mode)
            self.assertEqual(config["agents"]["human"]["prompt"], "configs/tasks/smores/prompts/human.yaml")


if __name__ == "__main__":
    unittest.main()
