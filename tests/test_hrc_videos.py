"""The board videos' labels: case.json from campaign_run, and video_label.py's reading of it for every task."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

import video_label  # noqa: E402
from cooke.runtime.run_spec import case_record, write_case, write_evaluation  # noqa: E402

MODES = {
    "latency-free-comm-on": "latency-free · public recipe · comm on",
    "latency-free-comm-off": "latency-free · public recipe · comm off",
    "latency-aware-comm-on": "latency-aware · public recipe · comm on",
    "latency-aware-comm-off": "latency-aware · public recipe · comm off",
}


class CaseRecordTests(unittest.TestCase):
    def test_every_task_and_mode_names_its_evaluation(self):
        with tempfile.TemporaryDirectory() as folder:
            for task in ("sandwich", "cleanup", "fruit-skewer", "canape"):
                for mode in MODES:
                    record = case_record(task, "collab", write_evaluation(task, mode, "argon", folder))
                    self.assertEqual(record["task"], task)
                    self.assertEqual(record["evaluation"]["mode"], mode)
                    self.assertEqual(record["evaluation"]["information"], "public-recipe")
                    self.assertEqual(record["evaluation"]["robot_inference"], "charged" if "aware" in mode else "freeze")
                    self.assertEqual(record["evaluation"]["communication"], mode.endswith("comm-on"))

    def test_write_case_is_what_video_label_reads(self):
        with tempfile.TemporaryDirectory() as folder:
            seed = Path(folder) / "seed-7"
            seed.mkdir()
            write_case(seed, "fruit-skewer", "collab", write_evaluation("fruit-skewer", "latency-aware-comm-off", "argon", folder))
            (seed / "episode.json").write_text("{}")
            self.assertEqual(video_label.label(seed)[:3], ("robot", "fruit-skewer", MODES["latency-aware-comm-off"]))

    def test_without_an_evaluation_experiment_only_task_and_condition(self):
        self.assertEqual(case_record(None, "solo"), dict(task="sandwich", condition="solo"))


class VideoLabelTests(unittest.TestCase):
    def episode(self, root, episode, case=None, depth=1):
        folder = Path(root) / "seed-1"
        if case is not None:
            folder.mkdir(parents=True)
            (folder / "case.json").write_text(json.dumps(case))
        for i in range(depth - 1):
            folder = folder / f"run-{i}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "episode.json").write_text(json.dumps(episode))
        return folder

    def test_case_json_gives_every_mode_the_team_words(self):
        with tempfile.TemporaryDirectory() as folder:
            for mode, words in MODES.items():
                path = Path(folder) / mode
                record = case_record("canape", "collab", write_evaluation("canape", mode, "argon", folder))
                ep = self.episode(path, {"timing": "free: physics frozen for model calls"}, record, depth=3)
                condition, task, label, title = video_label.label(ep)
                self.assertEqual((condition, task, label), ("robot", "canape", words))
                self.assertEqual(title, "Making canapés together")
                self.assertNotIn("freeze", label)
                self.assertNotIn("charged", label)

    def test_fruit_fields_without_case_json(self):
        with tempfile.TemporaryDirectory() as folder:
            ep = self.episode(folder, dict(condition="robot", timing="charged", task_information="public-recipe",
                                           benchmark_setting="shared", communication={"enabled": False},
                                           scenario="configs/tasks/fruit-skewer/scene.yaml"))  # fmt: skip
            self.assertEqual(video_label.label(ep)[:3], ("robot", "fruit-skewer", "latency-aware · public recipe · comm off"))

    def test_state_engine_people_give_solo_and_pair(self):
        for people, condition, words in (([[]], "solo", "one human"), ([[], []], "pair", "two humans")):
            with tempfile.TemporaryDirectory() as folder:
                scene = "/tmp/runs/fruit-human-solo-1/source/configs/tasks/sandwich/scene.yaml"
                ep = self.episode(folder, dict(people=people, scenario=scene))
                self.assertEqual(video_label.label(ep)[:3], (condition, "sandwich", words))

    def test_unknown_stays_unknown(self):
        with tempfile.TemporaryDirectory() as folder:
            ep = self.episode(folder, dict(condition="robot"))
            condition, task, label, title = video_label.label(ep)
            self.assertEqual((condition, task, title), ("robot", "unknown", "unknown task"))
            self.assertTrue(label.startswith("unknown"))


class TaskProgressTests(unittest.TestCase):
    def test_each_task_uses_its_own_time_limit(self):
        from cooke.evaluation import task_progress

        import yaml

        for task in ("sandwich", "cleanup", "fruit-skewer", "canape"):
            limit = yaml.safe_load((ROOT / f"configs/tasks/{task}/task.yaml").read_text())["simulation_s"]
            self.assertEqual(task_progress.horizon_s(task), float(limit))
        self.assertEqual(task_progress.horizon_s("fruit"), task_progress.horizon_s("fruit-skewer"))

    def test_fruit_and_cleanup_say_why_without_a_reference(self):
        from cooke.evaluation import task_progress

        with tempfile.TemporaryDirectory() as folder:
            for task in ("fruit-skewer", "cleanup"):
                with self.assertRaises(ValueError):
                    task_progress.trace(task, folder)
            with self.assertRaises(ValueError):
                task_progress.trace("unknown", folder)


class ReplayAdapterTests(unittest.TestCase):
    def test_cleanup_tasks_and_qwen_decisions(self):
        import replay_grid as rg

        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            rows = [dict(task="PutAway_fork", actor="person", t_start=0.0, t_end=7.8, task_satisfied=True, motion_ok=True),
                    dict(task="Recover_spoon", actor="person", t_end=20.2),
                    dict(task="DumpBowl_a", actor="partner", t_start=1.0, t_end=9.0, task_satisfied=False)]  # fmt: skip
            (run / "tasks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            actors = rg.task_timeline(run)
            self.assertEqual(sorted(actors), ["partner", "person"])
            self.assertEqual([s["task"] for s in actors["person"]], ["PutAway_fork"])
            self.assertFalse(actors["partner"][0]["ok"])
            decision = run / "human/decision-000"
            decision.mkdir(parents=True)
            (decision / "input.json").write_text(json.dumps(dict(sim_time_s=7.77, human_engine=dict(available_tasks=["A"]))))
            (decision / "response.json").write_text(json.dumps(dict(
                assessment="a", intent="b", partner_message="hi", command=dict(type="start_task", task_id="A"))))
            (row,) = rg.qwen_decisions(run)
            self.assertEqual((row["t"], row["k"], row["choice"], row["partner_message"]), (7.77, 0, "A", "hi"))


if __name__ == "__main__":
    unittest.main()
