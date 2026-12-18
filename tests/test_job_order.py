"""The model person's job-list order (settings human.job_order: rotate_by_seed, evaluation/job_order.py), every task.

At every decision the jobs he can start now are sorted by name (numbers by value) and start at job k mod n, k = the
run seed's index among the task's reference seeds. Over n seeds of an n-job list each job is on top exactly once.
No model call (a scripted client).
"""

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import yaml

from cooke.evaluation import job_order as jo
from cooke.human import human_policy as hp

ROOT = Path(__file__).resolve().parents[1]


class RuleTest(unittest.TestCase):
    def test_settings_choose_rotate_by_seed(self):
        self.assertEqual(jo.mode(), "rotate_by_seed")
        self.assertIsInstance(jo.for_run("sandwich", 204), jo.JobOrder)
        self.assertIsNone(jo.for_run("sandwich", None))
        with mock.patch.object(jo, "mode", return_value="as_listed"):
            self.assertIsNone(jo.for_run("sandwich", 204))

    def test_each_job_is_on_top_exactly_once_over_n_seeds(self):
        for n in range(1, 9):
            jobs = [f"Job_{i}" for i in range(n)][::-1]
            tops = [jo.rotate(jobs, k)[0] for k in range(n)]
            self.assertEqual(sorted(tops, key=jo.base_key), sorted(jobs, key=jo.base_key), n)
            self.assertEqual(len(set(tops)), n)

    def test_each_job_is_on_top_once_over_a_tasks_reference_seeds(self):
        for task, seeds in jo.REFERENCE_SEEDS.items():
            jobs = [f"PickSkewer_{i}" for i in (5, 2, 4, 3, 1)]
            tops = [jo.JobOrder(task, s).order(jobs)[0] for s in seeds]
            self.assertEqual(sorted(tops), sorted(jobs), task)

    def test_rotation_keeps_the_cyclic_order(self):
        base = ["A_1", "A_2", "A_10", "B_1"]
        self.assertEqual(jo.rotate(["B_1", "A_10", "A_1", "A_2"], 0), base)
        self.assertEqual(jo.rotate(base, 1), ["A_2", "A_10", "B_1", "A_1"])
        self.assertEqual(jo.rotate(base, 6), ["A_10", "B_1", "A_1", "A_2"])
        self.assertEqual(jo.rotate([], 3), [])

    def test_offset_is_the_seed_index_or_the_seed_itself(self):
        self.assertEqual([jo.offset("sandwich", s) for s in (204, 205, 208)], [0, 1, 4])
        self.assertEqual([jo.offset("fruit-skewer", s) for s in (7, 11)], [0, 4])
        self.assertEqual([jo.offset("cleanup", s) for s in (401, 405)], [0, 4])
        self.assertEqual(jo.offset("sandwich", 13), 13)
        self.assertEqual(jo.rotate(["a", "b", "c"], jo.offset("sandwich", 13))[0], "b")

    def test_fixed_lists_match_the_references_file(self):
        path = ROOT / "configs/benchmark/references.yaml"
        if not path.is_file():
            self.skipTest("configs/benchmark/references.yaml is not on this branch")
        tasks = yaml.safe_load(path.read_text())["tasks"]
        self.assertEqual({t: tuple(v["seeds"]) for t, v in tasks.items()}, jo.REFERENCE_SEEDS)


class ObservationTest(unittest.TestCase):
    def observation(self):
        return dict(
            sim_time_s=0.0,
            available_skill_definitions={"Wipe_stain_4": "w4", "Sweep_far_left": "s", "Wipe_stain_3": "w3"},
            human_engine=dict(
                available_tasks=["Wipe_stain_4", "Sweep_far_left", "Wipe_stain_3"],
                available_skill_definitions={"Wipe_stain_4": "w4", "Sweep_far_left": "s", "Wipe_stain_3": "w3"},
                blocked_tasks={"Zeta": "why", "Alpha": "why"},
                timing_admission=dict(physical_available_tasks=["Wipe_stain_3", "Other_1", "Sweep_far_left",
                                                                "Wipe_stain_4"]),  # fmt: skip
            ),
            command_history=[dict(task="Wipe_stain_4")],
        )

    def test_lists_and_definitions_follow_the_rotated_order(self):
        obs = self.observation()
        before = json.dumps(obs)
        got = jo.JobOrder("cleanup", 402).apply(obs)
        want = ["Wipe_stain_3", "Wipe_stain_4", "Sweep_far_left"]
        self.assertEqual(got["human_engine"]["available_tasks"], want)
        self.assertEqual(list(got["human_engine"]["available_skill_definitions"]), want)
        self.assertEqual(list(got["available_skill_definitions"]), want)
        self.assertEqual(got["human_engine"]["available_skill_definitions"]["Wipe_stain_3"], "w3")
        self.assertEqual(got["human_engine"]["timing_admission"]["physical_available_tasks"], want + ["Other_1"])
        self.assertEqual(list(got["human_engine"]["blocked_tasks"]), ["Zeta", "Alpha"])
        self.assertEqual(got["command_history"], obs["command_history"])
        self.assertEqual(json.dumps(obs), before)

    def test_fruit_sticks_by_stick_number(self):
        obs = dict(human_engine=dict(available_tasks=["PickSkewer_3", "PickSkewer_4", "PickSkewer_2", "PickSkewer_5"]))
        tops = [jo.JobOrder("fruit-skewer", s).apply(obs)["human_engine"]["available_tasks"][0] for s in (7, 8, 9, 10, 11)]
        self.assertEqual(tops, ["PickSkewer_2", "PickSkewer_3", "PickSkewer_4", "PickSkewer_5", "PickSkewer_2"])

    def test_no_job_list_no_change(self):
        obs = dict(human_engine=dict(available_tasks=[]), running_skill="Sweep_far_left")
        self.assertEqual(jo.JobOrder("cleanup", 403).apply(obs), obs)
        self.assertEqual(jo.JobOrder("cleanup", 403).apply(dict(a=1)), dict(a=1))


PROMPT = "Intro.\nYour skills (task ids):\nWipe_stain_4: w4\nSweep_far_left: s\nWipe_stain_3: w3\n\nAfter: Sweep_far_left."


class CatalogueTest(unittest.TestCase):
    def test_catalogue_lines_follow_the_rule(self):
        got = jo.JobOrder("cleanup", 402).catalogue_text(PROMPT)
        self.assertEqual(got, "Intro.\nYour skills (task ids):\nWipe_stain_3: w3\nWipe_stain_4: w4\nSweep_far_left: s"
                              "\n\nAfter: Sweep_far_left.")  # fmt: skip
        self.assertEqual(jo.JobOrder("cleanup", 402).catalogue_text(got), got)
        self.assertEqual(jo.JobOrder("cleanup", 402).catalogue_text("no catalogue"), "no catalogue")

    def test_each_line_is_on_top_once_over_n_seeds_and_families_count(self):
        fruit = ("Your skills (task ids; <k> is a skewer number):\nPickSkewer_<k>: p\nSkewerPiece_<fruit>_<k>: s\n"
                 "TakeOffTop_<k>: t\nServeSkewer_<k>: v\n")  # fmt: skip
        tops = [jo.rotate(["PickSkewer_<k>", "SkewerPiece_<fruit>_<k>", "TakeOffTop_<k>", "ServeSkewer_<k>"], k)[0]
                for k in range(4)]  # fmt: skip
        self.assertEqual(len(set(tops)), 4)
        got = jo.JobOrder("fruit-skewer", 8).catalogue_text(fruit).split("\n")[1]
        self.assertEqual(got, "ServeSkewer_<k>: v")

    def test_the_prompt_he_is_sent_and_its_record(self):
        bodies = []

        def client(body):
            bodies.append(body)
            return dict(answer_text=json.dumps(dict(goal_complete=False, assessment="a", partner_work=[], intent="i",
                                                    partner_message=None,
                                                    command=dict(type="wait", task_id=None, duration_s=1))))  # fmt: skip

        catalogue = {"Wipe_stain_4": "w4", "Sweep_far_left": "s", "Wipe_stain_3": "w3"}
        with tempfile.TemporaryDirectory() as tmp:
            q = hp.QwenHuman(Path(tmp), "candidates", catalogue, "card", "unused", "fake", client=client,
                             job_order=jo.for_run("cleanup", 402))  # fmt: skip
            recorded = (Path(tmp) / "static_prompt.txt").read_text()
            q.prompt = PROMPT
            q.prompt += "\nMore."
            q.decide(dict(human_engine=dict(available_tasks=list(catalogue))), [])
        skills = recorded.split("Your skills (task ids):\n", 1)[1].split("\n")[:3]
        self.assertEqual([x.split(":")[0] for x in skills], ["Wipe_stain_3", "Wipe_stain_4", "Sweep_far_left"])
        self.assertEqual(bodies[0]["system"], jo.JobOrder("cleanup", 402).catalogue_text(PROMPT) + "\nMore.")
        plain = hp.QwenHuman.__new__(hp.QwenHuman)
        plain.prompt = PROMPT
        self.assertEqual(plain.prompt, PROMPT)


class QwenHumanTest(unittest.TestCase):
    def test_every_decision_reads_the_rotated_list_and_the_rule_is_recorded(self):
        bodies = []

        def client(body):
            bodies.append(body)
            return dict(answer_text=json.dumps(dict(goal_complete=False, assessment="a", partner_work=[], intent="i",
                                                    partner_message=None,
                                                    command=dict(type="wait", task_id=None, duration_s=1))))  # fmt: skip

        lists = [["PlaceCheese_swiss", "LoadBrownBreadIntoToaster", "PlaceFilling_pickle"],
                 ["PlaceFilling_pickle", "PlaceCheese_swiss"]]  # fmt: skip
        catalogue = {t: t for t in lists[0]}
        with tempfile.TemporaryDirectory() as tmp:
            q = hp.QwenHuman(Path(tmp), "candidates", catalogue, "card", "unused", "fake", client=client,
                             job_order=jo.for_run("sandwich", 205))  # fmt: skip
            for jobs in lists:
                q.decide(dict(human_engine=dict(available_tasks=jobs)), [])
            record = json.loads((Path(tmp) / "job_order.json").read_text())
            sent = [json.loads((Path(tmp) / f"decision-{k:03d}" / "input.json").read_text()) for k in range(2)]
        self.assertEqual((record["rule"], record["seed"], record["offset"]), ("rotate_by_seed", 205, 1))
        self.assertEqual([s["human_engine"]["available_tasks"] for s in sent],
                         [["PlaceCheese_swiss", "PlaceFilling_pickle", "LoadBrownBreadIntoToaster"],
                          ["PlaceFilling_pickle", "PlaceCheese_swiss"]])  # fmt: skip
        self.assertIn('"available_tasks": ["PlaceCheese_swiss", "PlaceFilling_pickle", "LoadBrownBreadIntoToaster"]',
                      bodies[0]["user_text"])  # fmt: skip

    def test_the_base_order_uses_the_names_he_reads(self):
        """Candidates mode shows ToastBread_brown as LoadBrownBreadIntoToaster (skill_names): it sorts as that."""

        def client(body):
            return dict(answer_text=json.dumps(dict(goal_complete=False, assessment="a", partner_work=[], intent="i",
                                                    partner_message=None,
                                                    command=dict(type="wait", task_id=None, duration_s=1))))  # fmt: skip

        jobs = ["PlaceCheese_swiss", "PlaceFilling_pickle", "ToastBread_brown"]
        with tempfile.TemporaryDirectory() as tmp:
            q = hp.QwenHuman(Path(tmp), "candidates", {t: t for t in jobs}, "card", "unused", "fake", client=client,
                             job_order=jo.for_run("sandwich", 204))  # fmt: skip
            q.decide(dict(human_engine=dict(available_tasks=jobs)), [])
            sent = json.loads((Path(tmp) / "decision-000" / "input.json").read_text())
        self.assertEqual(sent["human_engine"]["available_tasks"],
                         ["LoadBrownBreadIntoToaster", "PlaceCheese_swiss", "PlaceFilling_pickle"])  # fmt: skip

    def test_without_a_rule_the_list_is_as_given(self):
        def client(body):
            return dict(answer_text=json.dumps(dict(goal_complete=False, assessment="a", partner_work=[], intent="i",
                                                    partner_message=None,
                                                    command=dict(type="wait", task_id=None, duration_s=1))))  # fmt: skip

        with tempfile.TemporaryDirectory() as tmp:
            q = hp.QwenHuman(Path(tmp), "candidates", {"B": "b", "A": "a"}, "card", "unused", "fake", client=client)
            q.decide(dict(human_engine=dict(available_tasks=["B", "A"])), [])
            sent = json.loads((Path(tmp) / "decision-000" / "input.json").read_text())
            self.assertFalse((Path(tmp) / "job_order.json").exists())
        self.assertEqual(sent["human_engine"]["available_tasks"], ["B", "A"])


if __name__ == "__main__":
    unittest.main()
