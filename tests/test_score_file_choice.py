"""Every reader of a run's score uses one score file, and missing bread states are never guessed."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock


from cooke.evaluation import run_metrics

ROOT = Path(__file__).resolve().parents[1]

PROFILE = dict(bread="brown", toast="light", cheese="swiss", sauces=["ketchup"], fillings=dict(pickle=1))
WEIGHTS = dict(swiss=5.0, pickle=5.0, sauce=5.0, top=10.0, finalize=3.0, load=7.0, press=3.0, post_press_heat=7.0)


def calibration(horizon):
    solo = [dict(t=0.0, V_s=100.0, progress=0.0, reason="x"), dict(t=100.0, V_s=0.0, progress=1.0, reason="x")]
    pair = [dict(t=0.0, V_s=100.0, progress=0.0, reason="x"), dict(t=60.0, V_s=0.0, progress=1.0, reason="x")]
    return dict(
        schema="test",
        status="test",
        horizon_s=horizon,
        initial_cost_s=100.0,
        solo_active_s=90.0,
        profile=PROFILE,
        weights_s=WEIGHTS,
        limitations=[],
        references=[dict(label="solo", observed_s=100.0, trace=solo), dict(label="pair", observed_s=60.0, trace=pair)],
    )


def bottom_only(**extra):
    return dict(bottom="bread_3", bread_colours=["brown"], toast=["light"], inside={}, sauces=[], **extra)


class Episode:
    def __init__(self, folder, rows):
        self.folder = Path(folder)
        episode = dict(sim_s=150.0, profile=PROFILE, report=dict(headline=dict(success=False)))
        (self.folder / "episode.json").write_text(json.dumps(episode))
        (self.folder / "engine.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


class BreadStates(unittest.TestCase):
    rows = [
        dict(t=0.0, sandwich=dict(bottom=None)),
        dict(t=20.0, sandwich=bottom_only()),
        dict(t=150.0, final=True, sandwich=bottom_only()),
    ]

    def score(self, folder):
        return run_metrics.score_run(folder, calibration(300.0))

    def test_missing_bread_states_are_unavailable_not_guessed(self):
        with tempfile.TemporaryDirectory() as folder:
            Episode(folder, self.rows)
            report = self.score(folder)
        self.assertIsNone(report["runs"][0]["AUC"])
        self.assertIn("bread states missing", report["status"])

    def test_decision_inputs_or_row_states_give_the_same_score(self):
        bread = dict(location="table", toast=1)
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            Episode(a, self.rows)
            decision = Path(a) / "human/decision-0001"
            decision.mkdir(parents=True)
            (decision / "input.json").write_text(
                json.dumps(dict(sim_time_s=5.0, human_engine=dict(bread_states=dict(bread_5=bread))))
            )
            state = dict(where=dict(bread_3="plate", bread_5="table"), toast_levels=dict(bread_3=1, bread_5=1))
            Episode(b, [dict(r, state=state) for r in self.rows])
            from_decisions, from_rows = self.score(a)["runs"][0], self.score(b)["runs"][0]
        self.assertAlmostEqual(from_decisions["trace"][-1]["V_s"], 10 + 5 + 5 + 5 + 3)
        self.assertEqual(from_decisions["AUC"], from_rows["AUC"])
        self.assertIsNotNone(from_rows["S"])

    def test_no_bread_states_needed_before_the_bottom_or_after_the_top(self):
        closed = dict(top="bread_5", closed=True, bread_colours=["brown", "brown"], toast=["light", "light"])
        rows = [
            dict(t=0.0, sandwich=dict(bottom=None)),
            dict(t=150.0, final=True, sandwich=dict(bottom_only(), **closed)),
        ]
        with tempfile.TemporaryDirectory() as folder:
            Episode(folder, rows)
            self.assertIsNotNone(self.score(folder)["runs"][0]["AUC"])


class OneScoreFile(unittest.TestCase):
    def test_readers_use_the_committed_file_and_say_so(self):
        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as repo:
            closed = dict(top="bread_5", closed=True, bread_colours=["brown", "brown"], toast=["light", "light"])
            Episode(folder, [dict(t=150.0, final=True, sandwich=dict(bottom_only(), **closed))])
            (Path(folder) / "calibration.json").write_text(json.dumps(calibration(300.0)))
            committed = Path(repo) / "score.json"
            committed.write_text(json.dumps(calibration(200.0)))
            with mock.patch.object(run_metrics, "CALIBRATION", committed):
                in_run = run_metrics.score_run(folder)
                reader = run_metrics.score_run(folder, committed=True)
                written = run_metrics.write_metrics(folder, committed=True)
            self.assertEqual((in_run["horizon_s"], in_run["calibration_file"]["kind"]), (300.0, "recorded"))
            self.assertEqual((reader["horizon_s"], reader["calibration_file"]["kind"]), (200.0, "committed"))
            self.assertEqual(reader["calibration_file"]["sha256"], hashlib.sha256(committed.read_bytes()).hexdigest())
            self.assertEqual(written["horizon_s"], 200.0)


if __name__ == "__main__":
    unittest.main()
