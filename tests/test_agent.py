"""Decision ownership and execution bindings without a simulator or model call."""

from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from cooke.state_engine.core.engine import EvaluationResult
from cooke.human.human_agent import HumanAgent


class HumanAgentTest(unittest.TestCase):
    def setUp(self):
        self.state = dict(sandwich=dict(inside={}, bottom=None, sauces=[], layers=[]), holders={})
        self.skills = NS(
            tasks={"PlaceFilling_pickle": "", "PlaceBottomBread_brown": ""},
            available=Mock(return_value={"PlaceFilling_pickle": "", "PlaceBottomBread_brown": ""}),
            results=[],
            data=NS(time=0.0),
            engine=NS(state=self.state),
            scene=NS(items={}),
            current=None,
            running=lambda: self.skills.current is not None,
            start=Mock(return_value=None),
        )
        self.profile = dict(bread="brown", cheese="none", fillings={"pickle": 1}, sauces=[])
        self.agent = HumanAgent(self.skills, self.profile, mode="candidates")

    def test_failures_do_not_temporarily_remove_executable_tasks(self):
        self.skills.results = [{"task": "PlaceFilling_pickle", "ok": False}] * 5
        self.assertEqual(self.agent.candidates()["PlaceFilling_pickle"], "")
        self.skills.available.return_value["PlaceFilling_pickle"] = "object held by partner"
        self.assertEqual(self.agent.candidates()["PlaceFilling_pickle"], "object held by partner")

    def test_measured_candidate_times_preserve_choice_and_unknowns(self):
        self.skills.available_details = {"PlaceBottomBread_brown": {"role": "bottom"}}
        self.agent.task_times = dict(
            source_run="solo-measured",
            durations_s={"PlaceBottomBread_brown:bottom": 8.0},
            samples={"PlaceBottomBread_brown:bottom": [{"elapsed_s": 7.0}, {"elapsed_s": 9.0}]},
        )
        self.assertEqual(self.agent.candidates(), self.skills.available())
        measured = self.agent.candidate_details["PlaceBottomBread_brown"]["human_duration"]
        self.assertEqual(measured["estimate_s"], 8.0)
        self.assertEqual(measured["observed_range_s"], [7.0, 9.0])
        self.assertEqual(measured["sample_count"], 2)
        unknown = self.agent.candidate_details["PlaceFilling_pickle"]["human_duration"]
        self.assertIsNone(unknown["estimate_s"])
        self.assertEqual(unknown["sample_count"], 0)
        self.skills.start.assert_not_called()

    def test_pending_recovery_allows_new_choice_and_is_retired_only_after_start(self):
        pending = ("PlaceFilling_pickle", dict(item="pickle", execution_id="failed-1"))
        self.skills.pending_pnp_fallback = pending
        self.assertEqual(self.agent.candidates()["PlaceBottomBread_brown"], "")
        command = dict(task_id="PlaceBottomBread_brown")
        self.skills.start.return_value = "temporarily occupied"
        self.assertEqual(self.agent.start(command), "temporarily occupied")
        self.assertEqual(self.skills.pending_pnp_fallback, pending)
        self.skills.start.return_value = None
        self.assertIsNone(self.agent.start(command))
        self.assertIsNone(self.skills.pending_pnp_fallback)
        self.assertEqual(command["replaced_pending_recovery"]["execution_id"], "failed-1")

    def test_stale_choice_cannot_silently_execute_a_different_fallback_item(self):
        self.skills.pending_pnp_fallback = ("PlaceFilling_pickle", dict(item="original_pickle"))
        self.agent.retry = Mock()
        reason = self.agent.start(dict(task_id="PlaceFilling_pickle", binding="different_pickle"))
        self.assertIn("different item", reason)
        self.agent.retry.assert_not_called()

    def test_model_uses_existing_observation_and_engine_command(self):
        self.agent.policy = Mock()
        observation, images, command = {}, ["image.jpg"], {"type": "continue"}
        self.agent.decide(observation, images, command)
        self.agent.policy.decide.assert_called_once_with(observation, images, engine_command=command)

    def test_recipe_completion_uses_current_goal_without_final_scoring(self):
        self.skills.engine.goal = Mock(return_value=NS(satisfied=True))
        command, _, blocked = self.agent.recipe_choice(self.skills.available())
        self.assertEqual(command["type"], "stop")
        self.assertIsNone(blocked)
        self.skills.engine.goal.assert_called_once_with(final=False)

    def test_model_command_keeps_the_observation_snapshot_not_current_state(self):
        self.agent.policy = Mock()
        response = {"command": {"type": "start_task", "task_id": "PlaceFilling_pickle"}}
        self.agent.policy.decide.return_value = response
        self.skills.engine.snapshot = Mock(side_effect=AssertionError("must not retag with live state"))
        returned = self.agent.decide({"decision_snapshot_id": "observed:12"}, [])
        self.assertIs(returned, response)
        self.assertEqual(returned["command"]["decision_snapshot_id"], "observed:12")
        self.skills.engine.snapshot.assert_not_called()

    def test_model_task_keeps_the_object_shown_in_the_candidate(self):
        for nested in (True, False):
            with self.subTest(nested=nested):
                self.agent.policy = Mock()
                self.agent.policy.decide.return_value = dict(
                    command=dict(type="start_task", task_id="PlaceBottomBread_brown")
                )
                details = dict(available_skill_definitions={"PlaceBottomBread_brown": dict(item="prepared_bread")})
                observation = dict(human_engine=details) if nested else details
                result = self.agent.decide(observation, [])
                self.assertEqual(result["command"]["binding"], "prepared_bread")

    def test_recipe_start_refreshes_and_checks_actual_binding_with_peer_reservations(self):
        self.agent.scheduler = "greedy"
        self.skills.scene.half = "a"
        self.skills.scene.schedule_peers = [
            NS(
                scene=NS(half="b"),
                current={
                    "task": "ToastBread_brown",
                    "info": {"item": "peer_bread"},
                    "recipe_info": {"item": "peer_bread", "slot": {"centre": [1, 2]}, "heater": "toaster/b"},
                },
            ),
            NS(
                scene=NS(half="a"),
                current=None,
                pending_pnp_fallback=("PlaceFilling_pickle", {"item": "peer_pickle", "on": "bread"}),
            ),
        ]
        snapshot = NS(snapshot_id="observed:20")
        order = []
        self.skills.engine.observe = Mock(side_effect=lambda: order.append("observe"))
        self.skills.engine.snapshot = Mock(side_effect=lambda: (order.append("snapshot"), snapshot)[1])
        result = EvaluationResult(False, "live", missing=(("current_recipe",),), snapshot_id="observed:20")
        self.skills.engine.start_evaluation = Mock(return_value=result)
        info = {"item": "actual_piece", "on": "bread"}
        self.skills.start.side_effect = lambda task, binding, *, start_check: start_check(task, info)
        command = {"task_id": "PlaceFilling_pickle", "binding": "actual_piece", "decision_snapshot_id": "observed:12"}
        with patch(
            "cooke.human.human_skills.heater_key",
            side_effect=lambda scene: "toaster/" + scene.half,
        ):
            self.assertEqual(self.agent.start(command), result.reason)
        self.assertEqual(order, ["observe", "snapshot"])
        self.assertEqual(command["decision_snapshot_id"], "observed:12")
        self.assertEqual(command["start_snapshot_id"], "observed:20")
        args, kwargs = self.skills.engine.start_evaluation.call_args
        self.assertIs(args[1], info)
        self.assertIs(args[2], snapshot)
        self.assertEqual(info["decision_snapshot_id"], "observed:12")
        self.assertEqual(info["start_snapshot_id"], "observed:20")
        self.assertEqual(kwargs["committed"], {"ToastBread_brown": 1})
        self.assertEqual(kwargs["occupied"], {"peer_bread", "peer_pickle", "toaster/slot/1.0000,2.0000"})
        self.assertIs(self.agent.start_result, result)
        self.assertFalse(command["start_evaluation"]["satisfied"])

    def test_retry_preserves_failed_decision_and_records_current_start_result(self):
        self.agent.scheduler = "greedy"
        self.skills.scene.half = "a"
        self.skills.pending_pnp_fallback = ("PlaceFilling_pickle", {"item": "pickle", "decision_snapshot_id": "old"})
        self.skills.engine.observe = Mock()
        self.skills.engine.snapshot = Mock(return_value=NS(snapshot_id="new"))
        result = EvaluationResult(False, "live", missing=(("available", "bread"),), snapshot_id="new")
        self.skills.engine.start_evaluation = Mock(return_value=result)
        fresh_info = {"item": "pickle", "on": "bread"}
        self.skills.pending_plan = Mock(return_value=(fresh_info, None))
        self.skills.start_pending_pnp_fallback = Mock(
            side_effect=lambda *, start_check: start_check("PlaceFilling_pickle", fresh_info)
        )
        with patch("cooke.human.human_skills.heater_key", return_value="toaster/a"):
            self.assertEqual(self.agent.retry(), result.reason)
        self.assertIs(self.agent.start_result, result)
        self.assertEqual(self.agent.retry_command["decision_snapshot_id"], "old")
        self.assertEqual(self.agent.retry_command["start_snapshot_id"], "new")
        self.skills.start_pending_pnp_fallback.assert_not_called()
        self.assertIsNotNone(self.skills.pending_pnp_fallback)

    def test_lever_start_waits_only_for_same_half_bread_loading(self):
        from cooke.tasks.state_base import StateBase

        engine = object.__new__(StateBase)
        engine.profile = dict(self.profile, toast="light")
        engine.items = [dict(name="bread", kind="bread", colour="brown")]
        engine.containers, engine.ever_on = {}, set()
        engine.state = dict(
            t=1.0,
            holders={},
            where={"bread": "toaster:a"},
            cut={},
            sandwich={},
            toast_levels={"bread": 0},
            toaster={"toaster/a": {"slices": ["bread"], "toasting": False}},
            steps={"served": {"now": False, "done_at": None}},
        )
        engine.observe = Mock(return_value=engine.state)
        self.skills.engine = engine
        self.agent.scheduler = "greedy"
        self.skills.scene.half = "a"
        peer = NS(
            scene=NS(half="a"),
            current={
                "task": "ToastBread_brown",
                "info": {"item": "other_bread", "slot": {"centre": [1, 2]}, "heater": "toaster/a"},
            },
        )
        self.skills.scene.schedule_peers = [peer]

        def start(task, binding, *, start_check):
            error = start_check(task, {"heater": "toaster/a", "half": "a"})
            if error is None:
                self.skills.current = dict(task=task, execution_id="execution", attempt_id="attempt")
            return error

        self.skills.start.side_effect = start
        with patch(
            "cooke.human.human_skills.heater_key",
            side_effect=lambda scene: "toaster/" + scene.half,
        ):
            self.assertIsNotNone(self.agent.start({"task_id": "PressToasterLever"}))
            self.assertIn(("available", "toaster/toaster/a"), self.agent.start_result.missing)
            peer.scene.half = "b"
            peer.current["info"]["heater"] = "toaster/b"
            command = {"task_id": "PressToasterLever"}
            self.assertIsNone(self.agent.start(command))
            self.assertTrue(self.agent.start_result.satisfied)
            self.assertEqual(command["execution_id"], "execution")
            self.assertEqual(command["attempt_id"], "attempt")


if __name__ == "__main__":
    unittest.main()
