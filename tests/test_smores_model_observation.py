"""Human text projection preserves decisions, GT and exception provenance."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from scripts.run.smores.human_prompt import model_observation
from scripts.run.smores.human_speech import HumanResponseContract
from cooke.human import human_policy as hp


class ModelObservation(unittest.TestCase):
    def fixture(self):
        events = [dict(actor="human", item="rod", attempt_id="failed", phase="failed", event_id="failure",
                       reason="support not stable", binding=dict(all_bystanders=[0] * 100))]
        for index in range(100):
            for phase in ("plan_admitted", "started"):
                events.append(dict(actor="human", item="rod", attempt_id=str(index), phase=phase,
                                   event_id=f"{index}:{phase}", binding=dict(all_bystanders=[0] * 100)))
        return dict(human_engine=dict(available_tasks=["ParkHeldSkewer"], blocked_tasks={"AssembleSkewer": "base missing"}),
            available_skill_definitions=dict(ParkHeldSkewer=dict(binding="rod", timing=dict(admitted=True))),
            human_thermal=dict(items=dict(rod=dict(cooked_ready=True, unusable=False, cumulative_dose_s=31.)),
                               estimated_timing=dict(current_commitment=dict(remaining_s=2.))),
            current_execution=dict(task_id="RemoveFromRack", holding=["rod"]), own_state=dict(holding=["rod"]),
            recent_dialogue=[dict(who="robot", text="Please park it while I prepare the base.")],
            human_coordination=dict(snapshot_id="full-digest", actor_id="human", scene_token="scene", generation=1,
                aliases=dict(rod="the skewer in my hand"), thermal=dict(rod=dict(cooked_ready=True)),
                objects=dict(rod=dict(kind="skewer", position=[1, 2, 3], holder="human", held_by=["human"],
                    occupied_solids=[dict(rotation_world=[0] * 100)],
                    support=dict(satisfied=False, reason="still_held", support=dict(supported=False, reason="held")))),
                offers={}, held_chain_options=[dict(item="rod", feasibility="unknown", retry_allowed=False,
                    required_state_change="support must change", fingerprint=dict(qpos=[0] * 100))],
                recovery_events=events, facts=dict(claims=dict(rod="human"))))

    def test_projection_keeps_gt_dialogue_candidates_and_failure_during_new_attempt(self):
        original = self.fixture()
        frozen = deepcopy(original)
        view = model_observation(original)
        for key in ("human_engine", "available_skill_definitions", "human_thermal", "current_execution",
                    "own_state", "recent_dialogue"):
            self.assertEqual(view[key], original[key])
        snapshot = view["human_coordination"]
        self.assertEqual(snapshot["snapshot_id"], "full-digest")
        self.assertEqual(snapshot["aliases"], original["human_coordination"]["aliases"])
        self.assertEqual(len(snapshot["recovery_events"]), 3)
        failed = next(event for event in snapshot["recovery_events"] if event["phase"] == "failed")
        self.assertEqual(failed["reason"], "support not stable")
        self.assertFalse(snapshot["held_chain_options"][0]["retry_allowed"])
        for telemetry in ("all_bystanders", "occupied_solids", '"qpos"'):
            self.assertNotIn(telemetry, json.dumps(view))
        self.assertEqual(original, frozen)

    def test_real_text_hook_saves_full_authority_and_serializes_view_once(self):
        obs = self.fixture()
        qwen = object.__new__(hp.QwenHuman)
        qwen.turns, qwen.model_observation = [], model_observation
        text = qwen.user_text(obs)
        self.assertNotIn("CURRENT MEASURED FACTS", text)
        self.assertEqual(text.count('"snapshot_id": "full-digest"'), 1)
        contract = HumanResponseContract().prepare(obs, hp.schema("candidates", ["ParkHeldSkewer"]))
        self.assertNotIn("snapshot", contract.private_context)
        self.assertEqual(contract.private_context["snapshot_id"], "full-digest")
        self.assertIn("all_bystanders", json.dumps(obs))

    def test_other_profiles_keep_measured_facts_without_projection(self):
        qwen = object.__new__(hp.QwenHuman)
        qwen.turns = []
        self.assertIn("CURRENT MEASURED FACTS", qwen.user_text({}))

    def test_actual_decide_saves_and_validates_full_input_while_client_sees_semantics(self):
        obs, received, validated = self.fixture(), [], []
        def client(body):
            received.append(body)
            return dict(answer_text=json.dumps(dict(goal_complete=False, assessment="measured", partner_work=[],
                intent="keep the held rod", partner_message=None, command=dict(type="wait", duration_s=1.))))
        with tempfile.TemporaryDirectory() as folder:
            qwen = hp.QwenHuman(folder, "candidates", {"ParkHeldSkewer": "park"}, "card", None, "fake",
                client=client, response_contract=HumanResponseContract(),
                command_validator=lambda command, actual: validated.append(deepcopy(actual)))
            qwen.model_observation = model_observation
            qwen.decide(obs, [])
            self.assertEqual(json.loads(Path(folder, "decision-000/input.json").read_text()), obs)
        self.assertEqual(validated, [obs])
        self.assertEqual(len(received), 1)
        self.assertNotIn("all_bystanders", received[0]["user_text"])
        self.assertIn("all_bystanders", json.dumps(qwen.turns[0]["observation"]))
