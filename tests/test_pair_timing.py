"""Check the runner clock without importing or building its MuJoCo scene."""

import ast
import math
from pathlib import Path
import unittest


class PairTimingTest(unittest.TestCase):
    def test_physics_steps_preserve_control_deadlines(self):
        for runner in ("two_human/pair_run.py", "fruit_skewer/pair_run.py"):
            with self.subTest(runner=runner):
                self.check_runner(runner)

    def check_runner(self, runner):
        source = Path(__file__).resolve().parents[1] / "scripts/run" / runner
        tree = ast.parse(source.read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "physics_steps_for_tick")
        namespace = {"math": math}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
        steps = namespace["physics_steps_for_tick"]
        for physics_dt in (0.0005, 0.001, 0.002, 0.004):
            with self.subTest(physics_dt=physics_dt):
                total_steps = 0
                for tick in range(30000):
                    total_steps += steps(tick, physics_dt)
                    error = total_steps * physics_dt - (tick + 1) * 0.01
                    self.assertGreaterEqual(error, -1e-10)
                    self.assertLess(error, physics_dt + 1e-10)
                self.assertAlmostEqual(total_steps * physics_dt, 300.0)
        self.assertEqual([steps(i, 0.004) for i in range(6)], [3, 2, 3, 2, 3, 2])

    def test_one_retry_rule_after_a_give_up(self):
        """Both H-H runners retry a job given up under blocked_rule when the way is clear (blocked_rule.RetryWhenClear); the fixed RETRY_BLOCK_S is left only for pair_run's exhausted recoveries."""
        root = Path(__file__).resolve().parents[1] / "scripts/run"
        for runner in ("two_human/pair_run.py", "fruit_skewer/pair_run.py"):
            source = (root / runner).read_text()
            self.assertIn("RetryWhenClear", source, runner)
            self.assertIn("clear_of_partners", source, runner)
        self.assertNotIn("RETRY_BLOCK_S", (root / "fruit_skewer/pair_run.py").read_text())
        smores = (root / "smores" / "run.py").read_text()
        self.assertIn("RetryWhenClear", smores)
        self.assertIn("clear_of_partners", smores)
        values = [
            ast.literal_eval(node.value)
            for node in ast.parse((root / "two_human/pair_run.py").read_text()).body
            if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "RETRY_BLOCK_S" for t in node.targets)
        ]
        self.assertEqual(values, [30.0])


if __name__ == "__main__":
    unittest.main()
