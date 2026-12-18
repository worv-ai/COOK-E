import unittest

from cooke.state_engine.execution.temporal_plan import PlanTask, minimum_schedule


class TemporalPlanTest(unittest.TestCase):
    def test_early_completion_advances_next_task_without_reordering(self):
        from cooke.state_engine.execution.plan_dispatch import PlanDispatch

        plan = PlanDispatch(
            dict(
                version=1,
                tasks=[
                    dict(id="first", skill="First", duration_s=10, actors=["A"]),
                    dict(id="next", skill="Next", duration_s=4, actors=["B"], after={"first": 0}),
                ],
            )
        )
        plan.start("A", 0)
        plan.finish("A", dict(task="First", ok=True), 6)
        self.assertEqual(plan.candidate("B", 6)["id"], "next")
        self.assertEqual(plan.candidate("B", 6)["planned_start_s"], 6)

    def test_crossed_phase_windows_can_start_together(self):
        from cooke.state_engine.execution.plan_dispatch import PlanDispatch

        plan = PlanDispatch(
            dict(
                version=1,
                tasks=[
                    dict(id="a", skill="A", actors=["0"], duration_s=3, resources={"x": [0, 1], "y": [2, 3]}),
                    dict(id="b", skill="B", actors=["1"], duration_s=3, resources={"x": [2, 3], "y": [0, 1]}),
                ],
            )
        )
        self.assertEqual(plan.candidate("0", 0)["id"], "a")
        self.assertEqual(plan.candidate("1", 0)["id"], "b")

    def test_dispatch_waits_for_actual_predecessor_completion(self):
        from cooke.state_engine.execution.plan_dispatch import PlanDispatch

        plan = PlanDispatch(
            dict(
                version=1,
                tasks=[
                    dict(id="load", skill="Load", actors=["0"], duration_s=2),
                    dict(id="place", skill="Place", actors=["1"], duration_s=1, after={"load": 0}),
                ],
            )
        )
        self.assertEqual(plan.candidate("0", 0)["id"], "load")
        plan.start("0", 0)
        self.assertIsNone(plan.candidate("1", 3))
        plan.finish("0", {"task": "Load", "ok": True}, 4)
        self.assertEqual(plan.candidate("1", 4)["id"], "place")

    def test_failed_motion_does_not_unlock_or_repeat(self):
        from cooke.state_engine.execution.plan_dispatch import PlanDispatch

        plan = PlanDispatch(
            dict(
                version=1,
                tasks=[
                    dict(id="first", skill="Place", actors=["0"], duration_s=2),
                    dict(id="second", skill="Place", actors=["0"], duration_s=2, after={"first": 0}),
                ],
            )
        )
        plan.start("0", 0)
        plan.finish("0", {"task": "Place", "ok": False}, 1)
        self.assertIsNone(plan.candidate("0", 5))
        self.assertNotIn("first", plan.finished)
        self.assertEqual(plan.failed["id"], "first")

    def test_autonomous_forecast_shifts_with_late_start(self):
        from cooke.state_engine.execution.plan_dispatch import PlanDispatch

        plan = PlanDispatch(
            dict(
                version=1,
                tasks=[
                    dict(id="load", skill="Load", actors=["0"], duration_s=2),
                    dict(id="heat", duration_s=3, after={"load": 0}),
                    dict(id="take", skill="Take", actors=["0"], duration_s=1, after={"heat": 0}),
                ],
            )
        )
        plan.start("0", 0)
        plan.finish("0", {"task": "Load", "ok": True}, 4)
        self.assertIsNone(plan.candidate("0", 5))
        self.assertEqual(plan.candidate("0", 7)["id"], "take")

    def test_noncritical_work_is_not_arbitrarily_delayed(self):
        tasks = [PlanTask("critical", 20, ("A",)), PlanTask("short", 2, ("B",))]
        plan = minimum_schedule(tasks)
        rows = {r["id"]: r for r in plan["tasks"]}
        self.assertTrue(plan["earliest_optimal"])
        self.assertAlmostEqual(plan["makespan_s"], 20)
        self.assertAlmostEqual(rows["short"]["start_s"], 0, places=5)

    def test_joint_plan_beats_longest_ready_choice(self):
        actors = ("A", "B")
        tasks = [
            PlanTask("prepare", 1, actors),
            PlanTask("finish", 9, actors, after={"prepare": 0}),
            PlanTask("other1", 5, actors),
            PlanTask("other2", 5, actors),
        ]
        plan = minimum_schedule(tasks)
        self.assertTrue(plan["optimal"])
        self.assertAlmostEqual(plan["makespan_s"], 10)
        self.assertAlmostEqual(plan["lower_bound_s"], 10)

    def test_phase_reservation_allows_pipeline(self):
        tasks = [PlanTask(str(i), 6, (str(i),), resources={"bowl": (0, 2), "plate": (4, 6)}) for i in range(2)]
        plan = minimum_schedule(tasks)
        self.assertTrue(plan["optimal"])
        self.assertAlmostEqual(plan["makespan_s"], 8)
        for resource in ("bowl", "plate"):
            offset = tasks[0].resources[resource]
            a, b = plan["tasks"]
            self.assertLessEqual(a["start_s"] + offset[1], b["start_s"] + offset[0] + 1e-6)

    def test_prepare_just_in_time_during_autonomous_heating(self):
        tasks = [
            PlanTask("heat", 10),
            PlanTask("ingredient", 7, ("A",), after={"heat": 5}),
            PlanTask("close", 2, ("A", "B"), after={"ingredient": 0}),
        ]
        plan = minimum_schedule(tasks)
        rows = {r["id"]: r for r in plan["tasks"]}
        self.assertTrue(plan["optimal"])
        self.assertAlmostEqual(plan["makespan_s"], 14)
        self.assertAlmostEqual(rows["ingredient"]["start_s"], 5)


if __name__ == "__main__":
    unittest.main()
