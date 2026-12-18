"""Local diagnostic command generation must not launch a simulator during validation."""

import json
import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class FruitCampaignTest(unittest.TestCase):
    def run_cli(self, out, *extra):
        return subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/run/campaign_run.py"),
                "--task",
                "fruit-skewer",
                "--condition",
                "fruit-coverage",
                "--seeds",
                "1006",
                "--parallel",
                "2",
                "--fruit-kinds",
                "banana",
                "kiwi",
                "--detached-launcher",
                "/bin/false",
                "--out",
                str(out),
                "--validate-only",
                *extra,
            ],
            capture_output=True,
            text=True,
            env={**os.environ, "FRUIT_SCENARIO": "frozen-layout.yaml"},
        )

    def test_validation_writes_only_distinct_case_commands(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_cli(Path(d) / "out")
            self.assertEqual(r.returncode, 0, r.stderr)
            rows = json.loads((Path(d) / "out/campaign.json").read_text())
            self.assertEqual({r["kind"] for r in rows}, {"banana", "kiwi"})
            for row in rows:
                self.assertTrue(row["validated_only"])
                self.assertIsNone(row["simulation_success"])
                self.assertIn("--no-video", row["argv"])
                self.assertEqual(row["memory_cap_gib"], 8)
            self.assertNotEqual(rows[0]["output"], rows[1]["output"])
            repeated = self.run_cli(Path(d) / "out")
            self.assertNotEqual(repeated.returncode, 0)
            self.assertIn("fresh", repeated.stderr)

    def test_yaml_profile_replaces_ambient_behavior_and_is_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            profile=Path(d)/'profile.yaml'
            profile.write_text('fruit_flags:\n  FRUIT_SCENARIO: "new-layout.yaml"\n  FRUIT_PERSON_ASSIST_AXIAL: "1"\n')
            result=self.run_cli(Path(d)/'out','--fruit-profile',str(profile))
            self.assertEqual(result.returncode,0,result.stderr)
            rows=json.loads((Path(d)/'out/campaign.json').read_text())
            self.assertEqual(rows[0]['fruit_flags'],{'FRUIT_SCENARIO':'new-layout.yaml','FRUIT_PERSON_ASSIST_AXIAL':'1'})
            self.assertEqual(rows[0]['fruit_profile_sha256'],hashlib.sha256(profile.read_bytes()).hexdigest())
            self.assertEqual((Path(d)/'out/experiment.yaml').read_bytes(),profile.read_bytes())

    def test_profile_cannot_change_nonfruit_environment(self):
        with tempfile.TemporaryDirectory() as d:
            profile=Path(d)/'profile.yaml'
            profile.write_text('fruit_flags:\n  FRUIT_SCENARIO: "scene.yaml"\n  PATH: "bad"\n')
            result=self.run_cli(Path(d)/'out','--fruit-profile',str(profile))
            self.assertNotEqual(result.returncode,0)
            self.assertFalse((Path(d)/'out').exists())

    def test_profile_with_an_unknown_fruit_setting_fails_loudly(self):
        from scripts.run.fruit_skewer import campaign as fruit_campaign

        with tempfile.TemporaryDirectory() as d:
            profile = Path(d) / 'profile.yaml'
            profile.write_text('fruit_flags:\n  FRUIT_SCENARIO: "scene.yaml"\n  FRUIT_PERSON_RETIRED_PACE: "1"\n')
            with self.assertRaises(ValueError) as caught:
                fruit_campaign.load_fruit_profile(profile)
            self.assertIn("FRUIT_PERSON_RETIRED_PACE", str(caught.exception))
            self.assertIn("uses a setting this version does not know", str(caught.exception))
            result = self.run_cli(Path(d) / 'out', '--fruit-profile', str(profile))
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("FRUIT_PERSON_RETIRED_PACE", result.stderr)
            self.assertFalse((Path(d) / 'out').exists())

    def test_known_fruit_settings_are_the_ones_the_code_reads(self):
        """KNOWN_FRUIT_FLAGS = every FRUIT_* name read through os.environ / getenv outside tests and third_party, plus
        ${FRUIT_*} in shell scripts; a file that cannot be parsed must not mention FRUIT_ at all."""
        import ast
        import re

        from scripts.run.fruit_skewer import campaign as fruit_campaign

        name = re.compile(r"FRUIT_[A-Z0-9_]+\Z")

        def env_like(node):
            text = ast.unparse(node)
            return text.endswith("environ") or text in ("env", "environ")

        reads = set()
        sources = [p for top in ("scripts", "cooke", "cooke/state_engine", "assets")
                   for p in (ROOT / top).rglob("*.py") if "__pycache__" not in p.parts]
        for path in [*sources, *ROOT.glob("*.py")]:
            text = path.read_text(encoding="utf-8")
            try:
                tree = ast.parse(text)
            except SyntaxError:
                self.assertNotIn("FRUIT_", text, path)
                continue
            for node in ast.walk(tree):
                keys = []
                if isinstance(node, ast.Call) and node.args and isinstance(node.func, (ast.Attribute, ast.Name)):
                    fn = node.func
                    if (isinstance(fn, ast.Attribute) and fn.attr in ("get", "setdefault", "pop") and env_like(fn.value)
                            or getattr(fn, "attr", getattr(fn, "id", None)) == "getenv"):
                        keys.append(node.args[0])
                elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load) and env_like(node.value):
                    keys.append(node.slice)
                elif (isinstance(node, ast.Compare) and any(isinstance(o, (ast.In, ast.NotIn)) for o in node.ops)
                      and any(env_like(c) for c in node.comparators)):
                    keys.append(node.left)
                reads |= {k.value for k in keys
                          if isinstance(k, ast.Constant) and isinstance(k.value, str) and name.match(k.value)}
        for path in [*(ROOT / "scripts").rglob("*.sh"), *ROOT.glob("*.sh")]:
            reads |= set(re.findall(r"\$\{?(FRUIT_[A-Z0-9_]+)", path.read_text(encoding="utf-8")))
        self.assertEqual(sorted(reads - fruit_campaign.KNOWN_FRUIT_FLAGS), [], "read by the code, not known")
        self.assertEqual(sorted(fruit_campaign.KNOWN_FRUIT_FLAGS - reads), [], "known, not read by the code")

    def test_every_kept_profile_sets_only_known_fruit_settings(self):
        import yaml

        from scripts.run.fruit_skewer import campaign as fruit_campaign

        def fruit_keys(x):
            if isinstance(x, dict):
                return {k for k in x if isinstance(k, str) and k.startswith("FRUIT_")}.union(
                    *(fruit_keys(v) for v in x.values()))
            if isinstance(x, list):
                return set().union(*(fruit_keys(v) for v in x))
            return set()

        profiles = set()
        for path in sorted({*(ROOT / "configs").rglob("*.yaml"), *(ROOT / "configs").rglob("*.yml")}):
            keys = fruit_keys(yaml.safe_load(path.read_text(encoding="utf-8")))
            if keys:
                profiles.add(path.relative_to(ROOT).as_posix())
                self.assertEqual(sorted(keys - fruit_campaign.KNOWN_FRUIT_FLAGS), [], path)
        self.assertLessEqual({f"configs/tasks/fruit-skewer/{c}_profile.yaml" for c in ("solo", "pair", "collab")},
                             profiles)
        for condition in ("solo", "pair", "collab"):
            fruit_campaign.load_fruit_profile(ROOT / f"configs/tasks/fruit-skewer/{condition}_profile.yaml")

    def test_concurrency_and_deadline_validation(self):
        with tempfile.TemporaryDirectory() as d:
            for flags in [("--parallel", "4"), ("--stop-at", "2026-10-23T10:00:00")]:
                r = self.run_cli(Path(d) / "out", *flags)
                self.assertNotEqual(r.returncode, 0)
                self.assertFalse((Path(d) / "out").exists())

    def test_exact_pieces_are_partitioned_into_their_own_bowl_process(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out"
            r = self.run_cli(out, "--fruit-pieces", "banana_2", "kiwi_4")
            self.assertEqual(r.returncode, 0, r.stderr)
            for row in json.loads((out / "campaign.json").read_text()):
                argv = row["argv"]
                self.assertEqual(argv[argv.index("--pieces") + 1],
                                 {"banana": "banana_2", "kiwi": "kiwi_4"}[row["kind"]])

    def test_exact_piece_selection_rejects_missing_duplicate_and_wrong_bowl(self):
        with tempfile.TemporaryDirectory() as d:
            for pieces in (("banana_1",), ("banana_1", "kiwi_4", "kiwi_4"),
                           ("banana_1", "kiwi_5"), ("banana_1", "melon_1")):
                out = Path(d) / "out"
                r = self.run_cli(out, "--fruit-pieces", *pieces)
                self.assertNotEqual(r.returncode, 0)
                self.assertFalse(out.exists())

    def test_sandwich_overrides_cannot_change_fruit_conditions(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_cli(Path(d) / "out", "--layout", "long")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("sandwich overrides", r.stderr)

    def test_serving_halves_generate_isolated16_piece_commands(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out"
            argv = [sys.executable, str(ROOT / "scripts/run/campaign_run.py"),
                    "--task", "fruit-skewer", "--condition", "fruit-coverage", "--seeds", "1006", "1007", "--parallel", "2",
                    "--fruit-serving-halves", "a", "b", "--detached-launcher", "/bin/false",
                    "--out", str(out), "--validate-only"]
            r = subprocess.run(argv, capture_output=True, text=True,
                               env={**os.environ, "FRUIT_SCENARIO": "frozen-layout.yaml"})
            self.assertEqual(r.returncode, 0, r.stderr)
            rows = json.loads((out / "campaign.json").read_text())
            self.assertEqual(len(rows), 4)
            self.assertEqual(len({r["output"] for r in rows}), 4)
            for row in rows:
                self.assertTrue(row["validated_only"])
                self.assertIsNone(row["simulation_success"])
                self.assertNotIn("--kind", row["argv"])
                self.assertEqual(row["argv"][row["argv"].index("--serving-half") + 1],
                                 row["kind"].removeprefix("serving-"))
            invalid = subprocess.run([*argv, "--fruit-pieces", "banana_1"], capture_output=True, text=True,
                                     env={**os.environ, "FRUIT_SCENARIO": "frozen-layout.yaml"})
            self.assertNotEqual(invalid.returncode, 0)
            self.assertIn("fruit-pieces is unsupported", invalid.stderr)


if __name__ == "__main__":
    unittest.main()
