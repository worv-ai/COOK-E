"""Port contracts exercised without credentials or model network calls."""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run.smores import launch
from cooke.runtime.run_spec import task_module, task_paths, write_evaluation
from cooke.tasks import state_rules

MODES = ("latency-free-comm-on", "latency-free-comm-off", "latency-aware-comm-on", "latency-aware-comm-off")


class PortContracts(unittest.TestCase):
    def test_modes_and_poisoned_environment_have_the_same_launch(self):
        with tempfile.TemporaryDirectory() as folder:
            for mode in MODES:
                path = write_evaluation("smores", mode, "argon", folder)
                args = argparse.Namespace(
                    condition="collab",
                    experiment=path,
                    out=Path("/out"),
                    seed=7,
                    validate=True,
                    layout=None,
                    pnp_fallback=False,
                )
                _, clean, meta = launch.command(args)
                poison = dict(
                    COOKE_TASK="canape",
                    COOKE_TASK_DIR="/wrong",
                    PAIR_CAP="1",
                    FRUIT_ROBOT_IMAGE_WINDOW="1,1",
                    SMORES_THERMAL_YAML="/wrong",
                    CANAPE_REACHING="wrong",
                    COOKE_PNP_ROUTE="wrong",
                )
                with patch.dict(os.environ, poison):
                    argv, env, poisoned_meta = launch.command(args)
                self.assertEqual(meta, poisoned_meta)
                for key in poison:
                    self.assertEqual(env.get(key), clean.get(key), (mode, key))
                self.assertIn("--validate-only", argv)
                values = meta["resolved"]
                self.assertEqual(values["timing"], "charged" if "aware" in mode else "free")
                self.assertEqual(values["dialogue_enabled"], mode.endswith("comm-on"))
                self.assertEqual(
                    values["sim_cap_s"],
                    json.loads((ROOT / "configs/tasks/smores/horizons.json").read_text())["simulation_s"],
                )
                self.assertFalse(
                    [k for k in ("robot_image_window", "robot_text_trim", "robot_reasoning_trim") if values.get(k)]
                )
                self.assertFalse([k for k in clean if k.startswith("FRUIT_ROBOT_")])
                self.assertEqual(values["task_information"], "public-recipe")
                self.assertTrue(
                    values["robot_prompt"].endswith(
                        "robot/comm_on.yaml" if mode.endswith("comm-on") else "robot/comm_off.yaml"
                    )
                )

    def test_registry_and_skill_contracts_do_not_fall_back_to_sandwich(self):
        self.assertIs(task_module("smores"), launch)
        with patch.dict(os.environ, COOKE_TASK_DIR=launch.TASK_DIR, COOKE_TASK="smores"):
            self.assertEqual(state_rules.family(), "smores")
            self.assertEqual(task_paths()[0].as_posix().split("configs/")[-1], "tasks/smores/scene.yaml")
            _, document = state_rules.task_documents()
            from cooke.tasks.smores.runtime import ATOMICS
            from cooke.tasks.smores.repair import RECOVERY_TASKS

            self.assertEqual(set(document["atomics"]), set(ATOMICS) | set(RECOVERY_TASKS))
            for task in document["atomics"]:
                contract = state_rules.skill_contract(task)
                self.assertEqual(contract.motion, "smores_native")
                self.assertTrue(contract.completion)
            recipe = state_rules.goal_recipe()
            self.assertEqual(recipe.goal, [("goal_met",)])
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(state_rules.family(), "sandwich")
            self.assertIsNot(task_module("sandwich"), launch)

    def test_native_dependencies_import_on_the_shared_core(self):
        from cooke.tasks.smores.adapter import SmoresTaskExecutor
        from cooke.human.human_skills import HumanTaskExecutor
        from cooke.tasks.smores.task import flat_params

        self.assertTrue(issubclass(SmoresTaskExecutor, HumanTaskExecutor))
        with patch.dict(os.environ, SMORES_THERMAL_YAML="/wrong"):
            self.assertEqual(flat_params().stages.success_start_s, 40)

    def test_scorer_progress_from_the_measured_state(self):
        from cooke.evaluation import smores_metrics as sm

        cost = {task: 1.0 for task in sm.FORWARD}
        self.assertEqual(sm.remaining_work(None, cost), 28.0)
        empty = {str(s): [False] * 4 for s in range(1, 5)}
        racked = dict(slots=empty, rods={"01": ["on_rack", None, False], "02": ["on_rack", None, True]})
        self.assertEqual(sm.remaining_work(racked, cost), 26.0)
        config = dict(cost_s=cost, horizon_s=100.0, initial_cost_s=28.0, AUC_one_human=0.5, AUC_two_humans=0.7,
                      H_one_human_s=28.0, one_human_s=50.0, two_humans_s=30.0)  # fmt: skip
        done = {str(s): [True] * 4 for s in range(1, 5)}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "episode.json").write_text(json.dumps(dict(
                success=True, sim_s=52.0, native_goal=dict(completed=4, satisfied=True),
                atomic_results=[dict(task="PlaceOnRack", t_start=0.0, t_end=10.0, ok=True)],
                goal_progress=[dict(t=10.0, native_satisfied=False, shared_satisfied=False, **racked),
                               dict(t=50.0, native_satisfied=True, shared_satisfied=True, slots=done, rods={})])))  # fmt: skip
            row = sm.score_run(path, config)["runs"][0]
        self.assertAlmostEqual(row["AUC"], (40 * 2 / 28 + 50) / 100)
        self.assertTrue(row["success"])
        self.assertEqual(row["R_work_estimate_s"], 0.0)
        self.assertAlmostEqual(row["B"], 10.0 / 28.0)
        long = dict(sim_s=500.0, atomic_results=[dict(t_start=50.0, t_end=150.0), dict(t_start=200.0, t_end=210.0)],
                    active_atomic=dict(t_start=400.0))  # fmt: skip
        self.assertEqual(sm.person_time(long, horizon=100.0), 50.0)
        self.assertEqual(sm.person_time(long), 210.0)

    def test_scorer_follows_the_recipe_variant(self):
        """ingredient mats: three s'mores without the top cracker; the ingredient-mat runner's two-human rows carry actor_id."""
        from cooke.evaluation import smores_metrics as sm

        cost = {task: 1.0 for task in sm.FORWARD if task != "PlaceTopCracker"}
        self.assertEqual(
            sm.remaining_work(None, cost, 3), 18.0
        )
        based = {str(s): [True, True, False, False] for s in range(1, 4)}
        self.assertEqual(sm.remaining_work(dict(slots=based, rods={"01": ["held_removed", True, False]}), cost, 3), 9.0)
        pair = dict(sim_s=30.0, atomic_results=[dict(actor_id="0", t_start=0.0, t_end=10.0),
                                                dict(actor_id="1", t_start=0.0, t_end=25.0)])  # fmt: skip
        self.assertEqual(sm.person_time(pair), 10.0)
        config = dict(cost_s=cost, target=3, horizon_s=100.0, initial_cost_s=18.0, AUC_one_human=0.5,
                      AUC_two_humans=0.7, H_one_human_s=18.0, one_human_s=50.0, two_humans_s=30.0)  # fmt: skip
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            episode = dict(success=False, sim_s=20.0, native_goal=dict(completed=0, satisfied=False, N=3),
                           atomic_results=[], goal_progress=[dict(t=10.0, native_satisfied=False,
                                                                  shared_satisfied=False, slots=based, rods={})])  # fmt: skip
            (path / "episode.json").write_text(json.dumps(episode))
            row = sm.score_run(path, config)["runs"][0]
            self.assertEqual(row["R_work_estimate_s"], 12.0)
            episode["native_goal"]["N"] = 4
            (path / "episode.json").write_text(json.dumps(episode))
            self.assertIn("another recipe variant", sm.score_run(path, config)["status"])

    def test_committed_score_file_matches_the_time_limit(self):
        from cooke.evaluation import smores_metrics as sm

        score = json.loads(sm.SCORE_FILE.read_text())
        bench = json.loads((ROOT / "configs/tasks/smores/horizons.json").read_text())
        variant = bench["variants"]["ingredient_mats"]
        self.assertEqual(score["horizon_s"], bench["simulation_s"])
        self.assertEqual((score["target"], score["top_cracker"]), (variant["target"], False))
        self.assertAlmostEqual(score["one_human_s"], variant["horizon"]["solo_s"], places=2)
        self.assertAlmostEqual(score["horizon_s"], 2 * score["one_human_s"], places=2)
        self.assertLess(score["AUC_one_human"], score["AUC_two_humans"])
        self.assertEqual(sorted(score["cost_s"]), sorted(t for t in sm.FORWARD if t != "PlaceTopCracker"))
        self.assertAlmostEqual(
            score["initial_cost_s"], sm.remaining_work(None, score["cost_s"], score["target"]), places=3
        )

    def test_success_requires_an_unbroken_hold(self):
        from scripts.run.smores.run import GoalHold

        hold = GoalHold(2)
        self.assertFalse(hold.update(0, True))
        self.assertFalse(hold.update(1.9, True))
        self.assertFalse(hold.update(2, False))
        self.assertFalse(hold.update(2.1, True))
        self.assertFalse(hold.update(4, True))
        self.assertTrue(hold.update(4.1, True))


if __name__ == "__main__":
    unittest.main()
