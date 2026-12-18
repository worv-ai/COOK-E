"""Actual runner methods with explicit scene/motion/view stubs; no native proof."""

from copy import deepcopy
import unittest

from scripts.run.smores.run import Episode
from scripts.run.smores.human_coordination import HumanCoordinator
from scripts.run.smores.human_speech import HumanSpeechController
from test_smores_human_timing import fixture, episode


class GroundedRunner(unittest.TestCase):
    def runner(self, *, communication=True, dose=40.0):
        context = fixture(dose)
        seed, calls, observations = episode(context)
        runner = object.__new__(Episode)
        runner.__dict__.update(seed.__dict__)
        runner.human_coordinator, runner.human_speech = HumanCoordinator(), HumanSpeechController()
        runner.human_decision_context = None
        runner.spec["dialogue_enabled"] = communication
        runner.pose_snapshot = lambda: dict(
            scene_token="current",
            generation="qpos-hash",
            captured_sim_time=100.0,
            captured_sim_time_s=100.0,
            objects=dict(
                rod1=dict(kind="skewer", position=[0.6, 0, 0.02], visible=None, holder=None),
                cracker=dict(kind="cracker", position=[0.7, 0, 0.002], visible=None, holder=None),
            ),
            landmarks=dict(shared_board=dict(position=[0.6, 0, 0]), heater=dict(position=[0.6, 0.4, 0])),
        )
        context.runtime.attached = lambda: set(context.executor.human.attached)
        sent = []
        runner.talk.say = lambda *args: sent.append(args)
        original = context.agent.decide
        original_start = context.agent.start

        def start(command, available):
            error = original_start(command, available)
            if error is None:
                context.executor.current["info"].update(deepcopy(context.offers[command["task_id"]]))
                context.executor.current.update(execution_id="actual-execution", attempt_id="actual-attempt")
                context.executor.current["info"].update(execution_id="actual-execution", attempt_id="actual-attempt")
                command.update(execution_id="actual-execution", attempt_id="actual-attempt")
            return error

        context.agent.start = start

        def decide(observation, images):
            response = original(observation, images)
            response.update(
                speech_draft=dict(
                    act="help_request",
                    references=["rod1"],
                    claims=[],
                    depends_on_command=False,
                    requires_event_ids=[],
                    fragments=[dict(kind="text", value="Could you help?"), dict(kind="reference", value="rod1")],
                )
            )
            return response

        context.agent.decide = decide
        return runner, calls, observations, sent

    def test_communication_switch_changes_delivery_only_for_identical_physical_inputs(self):
        traces = []
        for enabled in (True, False):
            runner, calls, observations, sent = self.runner(communication=enabled)
            runner.human_control(100.0)
            traces.append(calls)
            self.assertEqual(bool(sent), enabled)
            self.assertIn("human_coordination", observations[0])
            snapshot = observations[0]["human_coordination"]
            self.assertIn("rod1", snapshot["thermal"])
            self.assertNotIn("1", snapshot["thermal"])
            receipt = runner.command_results[-1]["command_receipt"]
            self.assertTrue(receipt["accepted"])
            self.assertEqual(receipt["requested_command"], receipt["actual_command"])
            self.assertEqual(receipt["item"], "cracker")
            self.assertEqual(receipt["task"], "PlaceBottomCracker")
            self.assertEqual(len([e for e in runner.c.runtime.events if e.get("kind") == "human_speech_commit"]), 1)
            starts = [e for e in runner.c.runtime.events if e.get("phase") == "started"]
            self.assertEqual(len(starts), 1)
            self.assertEqual(starts[0]["attempt_id"], receipt["attempt_id"])
        self.assertEqual(traces[0], traces[1])

    def test_independent_help_survives_actual_rejected_choice_and_guard_fallback(self):
        runner, calls, _, sent = self.runner(dose=70.0)
        runner.human_control(100.0)
        self.assertEqual(calls[0]["task_id"], "RemoveFromRack")
        self.assertEqual(len(sent), 1)
        receipt = runner.command_results[-1]["command_receipt"]
        self.assertNotEqual(receipt["requested_command"], receipt["actual_command"])
        self.assertEqual(receipt["source"], "human_timing_guard")
        self.assertEqual(receipt["item"], "rod1")
        self.assertIn("help", sent[0][1].lower())

    def test_previous_thermal_evidence_cannot_be_erased_by_completion(self):
        runner, _, _, _ = self.runner()
        rt = runner.c.runtime
        rt.sessions.update(101.0, {"1": False}, rt.doses, 0.01)
        previous = deepcopy(rt.sessions.state["1"])
        self.assertTrue(runner.history_preserved("1", previous))
        rt.sessions.state["1"]["exit_dose"] = None
        self.assertFalse(runner.history_preserved("1", previous))

    @staticmethod
    def action_draft(kind):
        return dict(
            act="plan" if kind == "plan" else "progress",
            references=["cracker"],
            claims=[dict(id="action", kind=kind, ref="cracker", value="PlaceBottomCracker", event_id=None)],
            depends_on_command=True,
            requires_event_ids=[],
            fragments=[dict(kind="claim", value="action")],
        )

    def test_new_plan_binds_once_after_actual_annotated_start(self):
        runner, _, _, sent = self.runner()
        original = runner.c.agent.decide

        def decide(observation, images):
            return dict(original(observation, images), speech_draft=self.action_draft("plan"))

        runner.c.agent.decide = decide
        runner.human_control(100.0)
        self.assertEqual(len(sent), 1)
        self.assertIn("I plan to", sent[0][1])
        receipt = runner.command_results[-1]["command_receipt"]
        self.assertNotIn("attempt_id", receipt["actual_command"])
        self.assertEqual(receipt["raw_actual_command"]["attempt_id"], "actual-attempt")
        self.assertEqual(receipt["actual_command"], receipt["requested_command"])
        self.assertEqual(len(runner.human_speech.events[0]["event_bindings"]), 1)

    def test_later_progress_has_new_observation_without_retagging_original_start(self):
        runner, _, _, sent = self.runner()
        runner.human_control(100.0)
        starts = [deepcopy(event) for event in runner.c.runtime.events if event.get("phase") == "started"]
        original_pose = runner.pose_snapshot
        runner.pose_snapshot = lambda: dict(original_pose(), scene_token="later", generation="later-qpos")
        runner.human_decision_context = dict(
            decision_id="next",
            attempt_id="not-an-execution",
            decision_scene_token="later",
            decision_snapshot_id="next-snapshot",
        )
        command = dict(type="continue", duration_s=1.0)
        runner.commit_human_speech(dict(speech_draft=self.action_draft("progress")), command, command, None, "qwen")
        self.assertIn("I am working", sent[-1][1])
        actual = [event for event in runner.c.runtime.events if event.get("phase") == "started"]
        self.assertEqual(actual, starts)
        proof = runner.human_speech.events[-1]["recovery_evidence"][0]
        self.assertEqual(proof["scene_token"], "later")
        self.assertEqual(proof["source_event_id"], starts[0]["event_id"])


if __name__ == "__main__":
    unittest.main()
