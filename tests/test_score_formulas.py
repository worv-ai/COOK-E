"""The S / B / AUC formulas across tasks, run_metrics' task dispatch and the score horizons.

No stored run, no model, no physics: synthetic traces and the committed config files only. The stored-run re-scores are
in tests/test_stored_run_scores.py (they need HRC_STORED_RUNS).

Scoring and config checks: finding 37 (c) formulas agree across tasks, (d) Fruit dispatch in
run_metrics, and finding 09 (score horizon == the evaluation time limit). Tests named test_characterization_* PIN
CURRENT BEHAVIOUR (including known differences between the tasks) and do not endorse it.
"""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

TRACE = [(0.0, 0.0), (10.0, 0.2), (30.0, 0.5), (50.0, 1.0)]
T = 100.0
AUC = (10 * 0.0 + 20 * 0.2 + 20 * 0.5 + 50 * 1.0) / T


CURRENT_REFS = "configs/references/refs-8f1f8d5b9.json"


def limit(task):
    return yaml.safe_load((ROOT / f"configs/tasks/{task}/task.yaml").read_text())["simulation_s"]


class SharedFormulaTest(unittest.TestCase):
    def test_auc_is_the_same_sample_and_hold_integral_on_every_task(self):
        """Every task's entry point (recipe_metrics.progress_auc with hold_last for Sandwich / Canape / S'mores,
        fruit_metrics.auc for Fruit, cleanup_score's auc for Cleanup) is the shared progress.auc (before,
        three integrators) and gives the same AUC on a trace that starts at 0 and stays inside the horizon."""
        from scripts.run.cleanup import cleanup_score as cs
        from cooke.evaluation import fruit_metrics as fm
        from cooke.evaluation import progress
        from cooke.evaluation.recipe_metrics import progress_auc

        samples = [dict(t=t, progress=p) for t, p in TRACE]
        shared = progress_auc(samples, T, coverage_end_s=50.0, terminal_policy="hold_last")["AUC"]
        self.assertAlmostEqual(shared, AUC, places=12)
        self.assertEqual(progress.auc(TRACE, T), shared)
        self.assertEqual(fm.auc(samples, T), shared)
        self.assertEqual(cs.auc(TRACE, T), shared)
        self.assertIs(fm.auc, progress.auc)
        self.assertIs(cs.auc, progress.auc)

    def test_s_is_the_same_normalisation_on_every_task(self):
        """S = (AUC - AUC_solo) / (AUC_pair - AUC_solo) is progress.efficiency_score on every task: Fruit's
        collab_scores (rounded to 4 places) and Cleanup's scorer call it, as run_metrics / canape_metrics /
        smores_metrics do."""
        from scripts.run.cleanup import cleanup_score as cs
        from cooke.evaluation import fruit_metrics as fm
        from cooke.evaluation import progress

        rows = [dict(run="solo", AUC=0.4), dict(run="pair", AUC=0.6), dict(run="run", AUC=0.5)]
        fm.collab_scores(rows, "solo", "pair")
        self.assertEqual([r["S"] for r in rows], [0.0, 1.0, 0.5])
        self.assertAlmostEqual(progress.efficiency_score(0.5, 0.4, 0.6), 0.5, places=12)
        self.assertAlmostEqual(progress.efficiency_score(0.4, 0.4, 0.6), 0.0, places=12)
        self.assertAlmostEqual(progress.efficiency_score(0.6, 0.4, 0.6), 1.0, places=12)
        self.assertIs(cs.efficiency_score, progress.efficiency_score)

    def test_the_formulas_agree_at_the_edges(self):
        """The edge cases are one rule on every task (this test pinned the old differences before:
        scoring-config-tests section 3 "Duplicates to consolidate", open question 1).

        - an empty trace: AUC 0 (progress 0 throughout);
        - a trace that does not start at 0: progress 0 before the first sample (Sandwich / Canape / S'mores used to
          refuse it, Cleanup back-filled the first value to t = 0);
        - S: undefined (None) unless AUC_pair > AUC_solo (Fruit and Cleanup used to flip the sign); Fruit still rounds
          S to 4 decimals, as it stores it."""
        from scripts.run.cleanup import cleanup_score as cs
        from cooke.evaluation import fruit_metrics as fm
        from cooke.evaluation import progress
        from cooke.evaluation.recipe_metrics import progress_auc

        self.assertEqual(progress_auc([], T, coverage_end_s=0.0, terminal_policy="hold_last")["AUC"], 0.0)
        self.assertEqual(fm.auc([], T), 0.0)
        self.assertEqual(cs.auc([], T), 0.0)
        late = [(10.0, 0.5), (50.0, 1.0)]
        want = (40 * 0.5 + 50 * 1.0) / T
        self.assertAlmostEqual(
            progress_auc([dict(t=t, progress=p) for t, p in late], T, coverage_end_s=50.0, terminal_policy="hold_last")[
                "AUC"
            ],
            want,
        )
        self.assertAlmostEqual(fm.auc([dict(t=t, progress=p) for t, p in late], T), want)
        self.assertAlmostEqual(cs.auc(late, T), want)
        rows = [dict(run="solo", AUC=0.0), dict(run="pair", AUC=1.0), dict(run="run", AUC=0.123456)]
        fm.collab_scores(rows, "solo", "pair")
        self.assertEqual(rows[2]["S"], 0.1235)
        self.assertEqual(progress.efficiency_score(0.123456, 0.0, 1.0), 0.123456)
        for solo, pair in ((0.5, 0.5), (0.6, 0.5)):
            rows = [dict(run="solo", AUC=solo), dict(run="pair", AUC=pair), dict(run="run", AUC=0.7)]
            fm.collab_scores(rows, "solo", "pair")
            self.assertIsNone(rows[2]["S"])
            self.assertIsNone(progress.efficiency_score(0.7, solo, pair))
        self.assertIsNotNone(progress.efficiency_score(0.7, 0.5, 0.5 + 1e-10))


class DispatchTest(unittest.TestCase):
    def test_run_metrics_sends_every_task_to_its_own_scorer(self):
        """Every task but Sandwich has its own scorer in TASK_SCORERS (Fruit went to Sandwich's
        score.json before). A Fruit run is found by its case.json (the local launcher writes no benchmark.json) and
        scored with the committed Fruit file, never Sandwich's."""
        from cooke.evaluation import fruit_metrics as fm
        from cooke.evaluation import run_metrics as rm

        self.assertEqual(rm.TASK_SCORERS, {"cleanup": "cleanup_metrics", "canape": "canape_metrics",
                                           "smores": "smores_metrics", "fruit-skewer": "fruit_metrics"})  # fmt: skip
        for record in ("benchmark.json", "case.json"):
            with tempfile.TemporaryDirectory() as name:
                folder = Path(name) / "seed-7"
                folder.mkdir()
                (folder / record).write_text(json.dumps(dict(task="fruit-skewer")))
                self.assertEqual(rm.run_task(folder), "fruit-skewer")
                report = rm.score_run(folder, committed=True)
            self.assertEqual(report["schema"], fm.SCHEMA)
            self.assertEqual(report["calibration_file"]["path"], str(fm.SCORE_FILE))
            self.assertEqual(
                report["status"], "unavailable: episode.json or engine.jsonl missing; run has not finalized"
            )
            self.assertIsNone(report["runs"][0]["S"])
        with tempfile.TemporaryDirectory() as name:
            self.assertEqual(rm.run_task(Path(name) / "seed-0"), "sandwich")

    def test_the_fruit_score_file_freezes_each_reference_seed_at_the_limit(self):
        """configs/tasks/fruit-skewer/score.json: the own-seed inputs of the five reference seeds (7-11), horizon =
        the Fruit time limit, S = 0 for H and 1 for H-H by construction, no local paths."""
        from cooke.evaluation import fruit_metrics as fm
        from cooke.evaluation.references import reference_seeds

        text = fm.SCORE_FILE.read_text()
        doc = json.loads(text)
        self.assertEqual(doc["schema"], fm.SCHEMA)
        self.assertEqual(doc["horizon_s"], limit("fruit-skewer"))
        self.assertEqual(sorted(map(int, doc["seeds"])), reference_seeds("fruit-skewer"))
        self.assertNotIn("/mnt/", text)
        for seed, ref in doc["seeds"].items():
            self.assertTrue(ref["solo"]["success"] and ref["pair"]["success"], seed)
            self.assertLess(ref["solo"]["AUC"], ref["pair"]["AUC"], seed)
            rows = [dict(run="s", AUC=ref["solo"]["AUC"]), dict(run="p", AUC=ref["pair"]["AUC"])]
            fm.collab_scores(rows, "s", "p")
            self.assertEqual([r["S"] for r in rows], [0.0, 1.0])


class HorizonTest(unittest.TestCase):
    def test_score_horizon_equals_the_time_limit_where_a_score_file_exists(self):
        """scoring-config-tests 09: the score horizon is the evaluation time limit (simulation_s of
        configs/tasks/<task>/task.yaml) for Sandwich (hybrid_run refuses a mismatch at run start) and Canapé (checked
        nowhere else)."""
        sandwich = yaml.safe_load((ROOT / "configs/tasks/sandwich/task.yaml").read_text())
        self.assertEqual(sandwich["evaluation"]["calibration"], "configs/tasks/sandwich/score.json")
        score = json.loads((ROOT / "configs/tasks/sandwich/score.json").read_text())
        self.assertAlmostEqual(score["horizon_s"], limit("sandwich"), delta=1e-6)
        canape = json.loads((ROOT / "configs/tasks/canape/score.json").read_text())
        self.assertEqual(canape["horizon_s"], limit("canape"))

    def test_cleanup_and_fruit_horizons_are_twice_their_one_human_time(self):
        """The limit is 2 x the one-human time H on every task (the old test pinned v11's 821.98 s and
        Fruit's 428.6 s). Cleanup: twice the mean H of the release references (130.53 s) gives 261.06 s;
        Fruit: the median H of the reference seeds (188.1 s) gives 376.2 s (release references)."""
        import statistics

        refs = json.loads((ROOT / CURRENT_REFS).read_text())
        solo = [r["sim_s"] for r in refs["runs"] if r["task"] == "cleanup" and r["condition"] == "solo"]
        self.assertEqual(limit("cleanup"), 261.06)
        self.assertAlmostEqual(limit("cleanup"), 2 * statistics.mean(solo), places=9)
        cleanup = json.loads((ROOT / "configs/tasks/cleanup/score.json").read_text())
        self.assertEqual(cleanup["horizon_s"], limit("cleanup"))
        self.assertAlmostEqual(limit("cleanup"), 2 * cleanup["summary"]["T_solo_s"], places=9)
        fruit = json.loads((ROOT / "configs/tasks/fruit-skewer/score.json").read_text())
        h = statistics.median(ref["solo"]["sim_s"] for ref in fruit["seeds"].values())
        self.assertEqual(limit("fruit-skewer"), 376.2)
        self.assertAlmostEqual(limit("fruit-skewer"), 2 * h, places=6)


if __name__ == "__main__":
    unittest.main()
