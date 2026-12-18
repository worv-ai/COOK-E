"""The Cleanup H and H-H runner (scripts/run/cleanup/cleanup_run.py) ends an episode only on success, the time
limit or the wall-clock safety stop (the evaluation method): what used to stop it early
(no_executable_task, blocked, blocked_holding, recovery_failed) is logged in ``incidents``."""

import ast
import unittest
from pathlib import Path

RUNNER = Path(__file__).resolve().parents[1] / "scripts/run/cleanup/cleanup_run.py"


class CleanupRunStops(unittest.TestCase):
    def test_only_success_and_the_limits_end_an_episode(self):
        tree = ast.parse(RUNNER.read_text())
        stops = set()
        for node in ast.walk(tree):
            targets = []
            if isinstance(node, ast.Assign):
                targets = [t for t in node.targets if isinstance(t, ast.Name) and t.id == "stop"]
                values = [node.value]
            elif isinstance(node, ast.Assign) or isinstance(node, ast.AugAssign):
                continue
            if targets:
                for v in values:
                    if isinstance(v, ast.Constant) and isinstance(v.value, str):
                        stops.add(v.value)
                    elif isinstance(v, ast.Tuple):
                        stops |= {e.value for e in v.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)}
        self.assertTrue(stops <= {"sim_cap", "wall_cap", "goal_reached"}, stops)

    def test_former_stops_are_logged_as_incidents(self):
        text = RUNNER.read_text()
        for kind in ("no_executable_task", "blocked_holding", "recovery_failed"):
            self.assertIn(f'kind="{kind}"' if kind != "blocked_holding" else '"blocked_holding"', text)
        self.assertIn("incidents=incidents", text)


if __name__ == "__main__":
    unittest.main()
