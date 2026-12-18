"""Episode scoring is independent of inference and includes recovery work."""

import json
from pathlib import Path
import tempfile
import unittest

from cooke.evaluation.run_metrics import CALIBRATION, score_run, write_metrics


class RunMetricsTest(unittest.TestCase):
    def test_costs_and_references_share_solo_calibration(self):
        config = json.loads(CALIBRATION.read_text())
        weights = config["weights_s"]
        measured_total = sum(
            weights[k] for k in ("bottom", config["profile"]["cheese"], "sauce", "top", "finalize")
        ) + sum(weights[k] * n for k, n in config["profile"]["fillings"].items())
        self.assertAlmostEqual(measured_total, config["initial_cost_s"])
        self.assertAlmostEqual(config["initial_cost_s"], config["references"][0]["observed_s"])
        for reference in config["references"]:
            for sample in reference["trace"]:
                self.assertAlmostEqual(sample["progress"], 1 - sample["V_s"] / config["initial_cost_s"])

    def test_completed_episode_and_replay_share_saved_scores(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            calibration = json.loads(CALIBRATION.read_text())
            episode = dict(
                sim_s=100.0,
                profile=calibration["profile"],
                report=dict(headline=dict(success=True)),
                human_activity=dict(
                    actors=dict(
                        human=dict(
                            active_work_s=60.0, recovery_s=10.0, wait_s=30.0, unknown_s=0.0, activity_verified=True
                        )
                    )
                ),
            )
            (folder / "episode.json").write_text(json.dumps(episode))
            sandwich = dict(
                bottom="bread_3",
                top="bread_5",
                closed=True,
                bread_colours=["brown", "brown"],
                toast=["light", "light"],
                inside={calibration["profile"]["cheese"]: 1, **calibration["profile"]["fillings"]},
                sauces=["ketchup"],
                layers=calibration["profile"].get("layers", []),
            )
            samples = [dict(t=0.0, sandwich=dict(bottom=None)), dict(t=100.0, final=True, sandwich=sandwich)]
            (folder / "engine.jsonl").write_text("\n".join(json.dumps(row) for row in samples))
            report = write_metrics(folder)
            row = report["runs"][0]
            expected_auc = 1 - 100 / calibration["horizon_s"]
            self.assertAlmostEqual(row["AUC"], expected_auc)
            self.assertEqual(row["H_s"], 70.0)
            self.assertAlmostEqual(row["B"], 70 / calibration["solo_active_s"])
            solo, pair = [reference["AUC"] for reference in report["references"]]
            self.assertAlmostEqual(row["S"], (expected_auc - solo) / (pair - solo))
            self.assertEqual(report, json.loads((folder / "metrics.json").read_text()))
            self.assertEqual(report, write_metrics(folder))
            episode["report"]["headline"]["success"] = False
            (folder / "episode.json").write_text(json.dumps(episode))
            incomplete = score_run(folder)["runs"][0]
            self.assertFalse(incomplete["success"])
            self.assertAlmostEqual(incomplete["R_work_estimate_s"], calibration["weights_s"]["finalize"])
            episode["stop"] = "infra_error_harness"
            (folder / "episode.json").write_text(json.dumps(episode))
            interrupted = score_run(folder)["runs"][0]
            self.assertTrue(interrupted["infrastructure_interrupted"])
            self.assertIsNotNone(interrupted["S"])
            del episode["report"]["headline"]["success"]
            (folder / "episode.json").write_text(json.dumps(episode))
            self.assertIsNone(score_run(folder)["runs"][0]["success"])
            episode["profile"]["cheese"] = "cheddar"
            (folder / "episode.json").write_text(json.dumps(episode))
            self.assertIsNone(write_metrics(folder)["runs"][0]["S"])
            self.assertIn("recipe differs", json.loads((folder / "metrics.json").read_text())["status"])
            (folder / "episode.json").write_text("not valid JSON")
            self.assertIn("JSONDecodeError", write_metrics(folder)["status"])


if __name__ == "__main__":
    unittest.main()
