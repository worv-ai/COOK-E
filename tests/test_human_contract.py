"""Speech and action are chosen independently and published after response admission."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

from cooke.human import human_policy as hp


class HumanContractTest(unittest.TestCase):
    task = "PlaceBottomBread_brown"

    def test_model_reservations_reject_duplicate_start_and_allow_reassigned_work(self):
        response = dict(
            goal_complete=False,
            assessment="The robot's earlier attempt failed and it asked me to finish.",
            intent="I will take over the requested bread placement.",
            command=dict(type="start_task", task_id=self.task, duration_s=None),
            partner_message="I'll place the bread while you clear the plate.",
        )
        with self.assertRaisesRegex(ValueError, "missing fields.*partner_work"):
            hp.validate(response, "candidates", [self.task], [self.task])
        response["partner_work"] = [
            dict(
                task="place bread on plate",
                status="handoff requested",
                evidence="robot asked me to finish",
                reserved_tasks=[self.task],
            )
        ]
        with self.assertRaisesRegex(ValueError, "You assigned.*to the robot"):
            hp.validate(response, "candidates", [self.task], [self.task])
        response["partner_work"][0]["reserved_tasks"] = []
        hp.validate(response, "candidates", [self.task], [self.task])
        self.assertEqual(response["command"]["task_id"], self.task)

    def test_duplicate_assignment_is_repaired_before_returning_an_action_or_speech(self):
        job = dict(task="place bread on plate", status="planned", evidence="robot agreed", reserved_tasks=[self.task])
        first = dict(
            goal_complete=False,
            assessment="Bread is still needed.",
            partner_work=[job],
            intent="I'll place it.",
            command=dict(type="start_task", task_id=self.task, duration_s=None),
            partner_message="I'll place the bread now.",
        )
        corrected = dict(
            first,
            intent="Wait for the robot to place the bread.",
            command=dict(type="wait", duration_s=3),
            partner_message=None,
        )
        replies = iter((first, corrected))
        calls = []

        def client(body):
            calls.append(body)
            return dict(answer_text=json.dumps(next(replies)))

        with tempfile.TemporaryDirectory() as tmp:
            policy = hp.QwenHuman(
                Path(tmp), "candidates", {self.task: "pick and place bread"}, "card", "unused", "fake", client=client
            )
            result = policy.decide(dict(human_engine=dict(available_tasks=[self.task])), [])
        self.assertEqual(result["command_source"], "qwen_repair")
        self.assertEqual(result["command"]["type"], "wait")
        self.assertIsNone(result["partner_message"])
        self.assertIn("You assigned", calls[1]["retry"]["error"])
        self.assertIn("simulation state has not advanced", calls[1]["retry"]["error"])
        corrected["partner_work"][0]["reserved_tasks"] = [self.task]
        hp.validate(corrected, "candidates", [self.task], [])

    def test_conversation_survives_rejected_decision_history(self):
        policy = hp.QwenHuman.__new__(hp.QwenHuman)
        policy.mode = "candidates"
        agreement = [dict(t=70, who="robot", text="Yes, set it down and help with the bread.")]
        policy.turns = [
            dict(
                observation=dict(sim_time_s=i, recent_dialogue=agreement),
                response=dict(command=None, partner_message=None),
            )
            for i in range(8)
        ]
        text = policy.user_text(dict(sim_time_s=100, recent_dialogue=agreement))
        self.assertEqual(text.count(agreement[0]["text"]), 1)
        self.assertIn('"recent_dialogue"', text)

    def test_own_speech_and_executor_keep_the_human_identity(self):
        utterance = "Please wait here while I finish placing the second pickle."
        observation = dict(
            partner_messages=[],
            recent_dialogue=[dict(who="person", text=utterance), dict(who="robot", text="I can help later.")],
            last_delivered_own_message=utterance,
            obstruction=dict(last_own_utterance=dict(text=utterance), partner_replies=[]),
            current_execution=dict(task_id="PlaceFilling_pickle"),
        )
        original = copy.deepcopy(observation)
        policy = hp.QwenHuman.__new__(hp.QwenHuman)
        policy.mode = "candidates"
        policy.turns = [dict(observation=observation, response=dict(partner_message=utterance, partner_work=[]))]
        text = policy.user_text(observation)
        current = json.loads(
            next(
                line.removeprefix("CURRENT OBSERVATION ")
                for line in text.splitlines()
                if line.startswith("CURRENT OBSERVATION ")
            )
        )
        self.assertEqual(current["partner_messages"], [])
        self.assertEqual(current["recent_dialogue"][0]["speaker"], "self (human/person)")
        self.assertEqual(current["recent_dialogue"][1]["speaker"], "partner (robot)")
        self.assertEqual(current["last_delivered_own_message"]["text"], utterance)
        self.assertEqual(current["obstruction"]["last_own_utterance"]["addressee"], "partner (robot)")
        self.assertIn('"executor_actor": "self (human/person)"', text)
        self.assertIn('"estimated_actor": "partner (robot)"', text)
        self.assertEqual(observation, original)

    def decide(self, commands, messages, *, running=None, blocked=False, put_down=None):
        calls = []
        answers = iter(zip(commands, messages))

        def client(body):
            calls.append(body)
            command, message = next(answers)
            return dict(
                answer_text=json.dumps(
                    dict(
                        goal_complete=False,
                        assessment="Observed state",
                        partner_work=[],
                        intent="Selected action",
                        command=command,
                        partner_message=message,
                    )
                )
            )

        obs = dict(
            running_skill=running,
            human_engine=dict(available_tasks=[self.task]),
            partner_messages=[dict(text="What should we make?")],
            obstruction=dict(blocked=blocked),
            put_down_available=put_down,
        )
        with tempfile.TemporaryDirectory() as tmp:
            policy = hp.QwenHuman(
                Path(tmp),
                "candidates",
                {self.task: "place bottom bread"},
                "card",
                "http://unused",
                "fake",
                client=client,
            )
            out = policy.decide(obs, [])
        return out, calls

    def test_command_repair_can_correct_speech(self):
        out, calls = self.decide(
            [
                dict(type="start_task", task_id=None, duration_s=None),
                dict(type="put_down", task_id=None, duration_s=None, destination="partner"),
            ],
            ["I'll keep it on my board.", "I'll put it on your board."],
            running="PutDownHeld",
            put_down=dict(item="bread", destinations=[dict(on="partner")]),
        )
        self.assertEqual(out["command"]["destination"], "partner")
        self.assertEqual(out["partner_message"], "I'll put it on your board.")
        self.assertIsNone(out["error"])
        self.assertEqual(len(calls), 2)

    def test_rejected_commands_keep_speech_in_audit_without_publishing_it(self):
        bad = dict(type="start_task", task_id=None, duration_s=None)
        out, _ = self.decide([bad, bad], ["Please move aside.", "Please move aside."])
        self.assertIsNone(out["command"])
        self.assertEqual(out["command_source"], "invalid_output_hold")
        self.assertIsNone(out["partner_message"])
        self.assertEqual(out["rejected_partner_message"], "Please move aside.")
        self.assertEqual(out["requested_command"], bad)
        policy = hp.QwenHuman.__new__(hp.QwenHuman)
        policy.mode = "candidates"
        policy.turns = [dict(observation={}, response=out)]
        text = policy.user_text({})
        self.assertIn(out["error"], text)
        self.assertIn('"requested_command"', text)

    def test_repair_can_withdraw_incorrect_speech(self):
        out, _ = self.decide(
            [dict(type="start_task", task_id=None, duration_s=None), dict(type="wait", task_id=None, duration_s=3)],
            ["The toast is on your board.", None],
        )
        self.assertIsNone(out["partner_message"])

    def test_continue_can_name_its_running_task(self):
        out, calls = self.decide([dict(type="continue", task_id=self.task, duration_s=None)], [None], running=self.task)
        self.assertEqual(out["command"], dict(type="continue", task_id=None, duration_s=None))
        self.assertEqual(len(calls), 1)

    def test_execution_commands_can_name_the_current_task(self):
        for kind in ("wait", "stop", "put_down"):
            with self.subTest(kind=kind):
                cmd = dict(type=kind, task_id=self.task, duration_s=3 if kind == "wait" else None)
                if kind == "put_down":
                    cmd["destination"] = "board"
                out, calls = self.decide(
                    [cmd],
                    [None],
                    running=self.task,
                    blocked=True,
                    put_down=dict(item="cheese", destinations=[dict(on="board")]),
                )
                self.assertEqual(out["command"], {**cmd, "task_id": None})
                self.assertEqual(len(calls), 1)
                invalid = {**cmd, "task_id": "wrong"}
                out, _ = self.decide([invalid, invalid], [None, None], running=self.task, blocked=True)
                self.assertIsNone(out["command"])

    def test_blocked_person_can_choose_stop_without_speaking(self):
        out, calls = self.decide(
            [dict(type="stop", task_id=None, duration_s=None)], [None], running=self.task, blocked=True
        )
        self.assertEqual(out["command"]["type"], "stop")
        self.assertEqual(len(calls), 1)

    def test_invalid_continue_target_still_rejected(self):
        cmd = dict(type="continue", task_id="wrong", duration_s=None)
        out, _ = self.decide([cmd, cmd], [None, None], running=self.task)
        self.assertIsNone(out["command"])

    def test_other_model_modes_are_not_supported(self):
        for mode in ("engine", "aplus", "bplus", "free"):
            with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
                hp.QwenHuman(Path(tmp), mode, {}, "card", "http://unused", "fake")

    def test_held_recovery_requires_an_offer(self):
        cmd = dict(type="put_down", task_id=None, duration_s=None, destination="board")
        out, _ = self.decide(
            [cmd], [None], running=self.task, put_down=dict(item="cheese", destinations=[dict(on="board")])
        )
        self.assertEqual(out["command"]["type"], "put_down")
        out, _ = self.decide([cmd, cmd], [None, None], running=self.task)
        self.assertIsNone(out["command"])

    def test_staging_destination_is_selected_not_inferred_from_speech(self):
        offer = dict(item="cheese", destinations=[dict(on="own"), dict(on="partner")])
        cmd = dict(type="put_down", task_id=None, duration_s=None, destination="partner")
        out, _ = self.decide([cmd], ["I'll place it on your board."], running=self.task, put_down=offer)
        self.assertEqual(out["command"]["destination"], "partner")
        stale = {**cmd, "destination": "plate"}
        out, _ = self.decide([stale, stale], [None, None], running=self.task, put_down=offer)
        self.assertIsNone(out["command"])

    def test_put_down_repair_names_literals_and_preserves_the_intended_action(self):
        offer = dict(
            item="cheese",
            destinations=[
                dict(on="cutting_board", command_destination="cutting_board", role="your board"),
                dict(on="cutting_board_2", command_destination="cutting_board_2", role="partner board"),
            ],
        )
        for invalid, intended in (
            ("your board", "cutting_board"),
            ("cutting_board_robot", "cutting_board_2"),
            ("on cutting_board_2", "cutting_board_2"),
            ("on: your board, role: cutting_board", "cutting_board"),
        ):
            with self.subTest(destination=invalid):
                cmd = dict(type="put_down", task_id=None, duration_s=None, destination=invalid)
                out, calls = self.decide(
                    [cmd, {**cmd, "destination": intended}], [None, None], running=self.task, put_down=offer
                )
                self.assertEqual(out["command"]["destination"], intended)
                self.assertEqual(out["command_source"], "qwen_repair")
                retry = calls[1]["retry"]
                self.assertEqual(json.loads(retry["previous"])["command"], cmd)
                self.assertIn('current literals=["cutting_board", "cutting_board_2"]', retry["error"])
                self.assertIn('"command_destination": "cutting_board", "role": "your board"', retry["error"])
                self.assertIn("retaining the intended parking action", retry["error"])
                self.assertNotIn("select feasible work or wait", retry["error"])

    def test_task_aliases_preserve_dialogue_and_assessment(self):
        response = dict(
            command=dict(type="start_task", task_id="LoadBrownBreadIntoToaster", duration_s=None),
            partner_message="LoadBrownBreadIntoToaster",
            assessment="ToastBread_brown is the old label",
        )
        converted = hp.skill_names(response, reverse=True)
        self.assertEqual(converted["command"]["task_id"], "ToastBread_brown")
        self.assertEqual(converted["partner_message"], response["partner_message"])
        self.assertEqual(converted["assessment"], response["assessment"])
        observed = hp.skill_names(
            dict(human_engine=dict(available_tasks=["ToastBread_brown"], blocked_tasks={"TakeToastOut": "waiting"}))
        )
        self.assertEqual(observed["human_engine"]["available_tasks"], ["LoadBrownBreadIntoToaster"])
        self.assertIn("RemoveToastedBreadAndPlaceOnPlate", observed["human_engine"]["blocked_tasks"])

    def test_command_shape_and_wait_contract(self):
        answer = dict(goal_complete=False, assessment="", partner_work=[], intent="", partner_message=None)
        for cmd in (
            dict(type="continue"),
            dict(type="continue", task_id=None, duration_s="nan"),
            dict(type="wait", task_id=None, duration_s=True),
            dict(type="wait", task_id=None, duration_s=float("nan")),
            dict(type="wait", task_id=None, duration_s=3, extra=1),
        ):
            with self.subTest(command=cmd), self.assertRaises(ValueError):
                hp.validate(dict(answer, command=cmd), "candidates", [self.task], [self.task])
        hp.validate(
            dict(answer, command=dict(type="wait", task_id=None, duration_s=17)), "candidates", [self.task], [self.task]
        )
        self.assertEqual(hp.wait_seconds(dict(duration_s=17)), 17)
        self.assertEqual(hp.wait_seconds(dict(duration_s=None)), hp.DEFAULT_WAIT_S)

    def test_prompt_uses_actual_timing_and_current_output_fields(self):
        prompt = hp.system_prompt("candidates", {}, "card", robot_timing="charged")
        self.assertIn("world keeps moving while the robot thinks", prompt)
        for old in ("answer/request_to_robot/announce_own", "one or two short sentences", "out of your reach"):
            self.assertNotIn(old, prompt)
