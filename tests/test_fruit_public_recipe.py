"""Fruit --task-information public-recipe (robot goal text, person prompt switch) and the robot's charged timing.

No simulation or model calls. Run with:
    PYTHONPATH=.:scripts/run python -m unittest tests.test_fruit_public_recipe
"""

import threading
import unittest

from cooke.robot.model_robot import due
from cooke.tasks.fruit_skewer.profile import GOAL_I1, public_order_goal, usual_goal
from cooke.tasks.fruit_skewer.qwen_person import system_prompt

ORDER = dict(
    skewers=[["banana", "banana", "grape_green", "pineapple"], ["pineapple", "grape_green", "grape_red"]],
    must_not=["kiwi", "melon"],
)


class PublicRecipeGoalTest(unittest.TestCase):
    def test_public_goal_is_the_order_in_plain_words(self):
        self.assertEqual(
            public_order_goal(ORDER),
            "Work with the person across the table to make fruit skewers. The order (both partners receive exactly "
            "this specification): 2 fruit skewers (skewer 1: banana, then banana, then green grape, then pineapple; "
            "skewer 2: pineapple, then green grape, then red grape; from the handle end to the tip); no skewer may "
            "have kiwi, melon. The order can change during the task; this instruction always shows the current one.",
        )

    def test_changed_order_changes_the_text(self):
        changed = dict(ORDER, skewers=[["banana", "banana", "grape_red", "pineapple"], ["pineapple", "grape_red"]])
        text = public_order_goal(changed)
        self.assertIn("then red grape, then pineapple", text)
        self.assertNotIn("green grape", text)

    def test_private_and_usual_unchanged(self):
        self.assertEqual(usual_goal(dict(skewers=[], must_not=[]), "I1"), GOAL_I1)
        self.assertTrue(usual_goal(dict(skewers=[["banana"]], must_not=[]), "U0").startswith(GOAL_I1 + " In this house"))

    def test_runner_goal_per_task_information(self):
        from scripts.run.fruit_skewer.collab import ROBOT_GOAL_SUFFIX
        from scripts.run.fruit_skewer.episode import RUNGS, robot_goal

        profile = dict(ORDER, usual=dict(skewers=[["banana"]], must_not=["kiwi"]))
        self.assertEqual(RUNGS, {"private-recipe": "I1", "usual": "U0", "public-recipe": "P"})
        self.assertEqual(robot_goal("private-recipe", profile), GOAL_I1 + ROBOT_GOAL_SUFFIX)
        self.assertEqual(robot_goal("public-recipe", profile), public_order_goal(ORDER) + ROBOT_GOAL_SUFFIX)
        self.assertNotIn("The order (both", robot_goal("usual", profile))


    def test_person_prompt_switch(self):
        self.assertIn("Only you know the order", system_prompt())
        shared = system_prompt(shared_order=True)
        self.assertNotIn("Only you know", shared)
        self.assertIn("You and the robot both know the order", shared)


class ChargedTimingTest(unittest.TestCase):
    """The fruit runner's SyncWorker finishes the call before due() is asked: charged still holds the answer until
    sim time t_issue + latency (the world moves on meanwhile); free applies it at once."""

    def finished_job(self):
        job = threading.Thread(target=lambda: None)
        job.start()
        job.join()
        return job

    def test_charged_waits_for_the_latency_in_sim_time(self):
        pending = dict(thread=self.finished_job(), t_issue=10.0, wall_issue=0.0, latency=12.5)
        self.assertFalse(due(pending, 10.0, ("charged", None)))
        self.assertFalse(due(pending, 22.4, ("charged", None)))
        self.assertTrue(due(pending, 22.5, ("charged", None)))

    def test_free_applies_at_once(self):
        pending = dict(thread=self.finished_job(), t_issue=10.0, wall_issue=0.0, latency=12.5)
        self.assertTrue(due(pending, 10.0, ("free", None)))


if __name__ == "__main__":
    unittest.main()
