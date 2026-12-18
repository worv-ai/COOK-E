"""Sanitized recorded request shape and real wire/local validation boundaries."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from scripts.run.smores.human_coordination import digest
from scripts.run.smores.human_prompt import model_observation, model_speech_repair
from scripts.run.smores.human_speech import HumanSpeechController
from scripts.run.smores.run import Episode
from test_smores_human_grounding import draft, recovery, snapshot
from cooke.human.human_policy import QwenHuman


def actual_shape(older_attempts=16):
    """The failed request had 40 objects and 18 events with raw native audits."""
    original = snapshot("browning", False)
    objects = deepcopy(original.objects)
    objects.update({f"fixture_{i}": dict(kind="cracker", position=[0.1, 0.2, 0.3],
        visible=True, released=True, holder=None, defects=["not_flat"],
        occupied_solids=[dict(native_mesh="diagnostic" * 270)],
        support=dict(satisfied=True, status="stable", support=dict(supported=True,
            support_body="fixture_board", contact_local_contacts=[dict(native_trace="contact" * 70)])))
        for i in range(39)})
    events = [dict(recovery("effect_verified" if i == 0 else "failed"),
                   event_id=f"older-{i}", attempt_id=f"old-attempt-{i}",
                   scene_token="previous", binding=dict(native_route_trace="diagnostic" * 1400))
              for i in range(older_attempts)]
    events += [dict(recovery("failed"), event_id="failed-current", binding=dict(contact_trace="diagnostic" * 1400)),
               dict(recovery(), binding=dict(native_route_trace="diagnostic" * 1400))]
    return replace(original, objects=objects, recovery_events=events,
                   facts=dict(original.facts, remaining_commitment=dict(task="ParkHeldSkewer", remaining_s=2.0)))


def repaired_draft(event_id="event"):
    value = draft("outcome", "park", event_id)
    value.update(act="outcome", depends_on_command=True)
    return value


class HumanProjection(unittest.TestCase):
    def test_production_repair_sends_projection_and_reviews_original_witness(self):
        for event_id, expected in (("event", "safely supported"), ("failed-current", None), ("older-0", None)):
            with self.subTest(event_id=event_id), TemporaryDirectory() as folder:
                snap = actual_shape()
                original = snap.to_dict()
                invalid = repaired_draft(event_id)
                invalid["fragments"] = [dict(kind="text", value="I already parked it.")]
                seen = []

                def repair(body):
                    seen.append(body)
                    return dict(text=json.dumps(dict(speech=repaired_draft(event_id))))

                command = dict(type="start_task", task_id="ParkHeldSkewer", binding="rod01")
                epoch = SimpleNamespace(
                    c=SimpleNamespace(actor=dict(id="human"), data=SimpleNamespace(time=26.01),
                        runtime=SimpleNamespace(events=[]), executor=SimpleNamespace(
                            current=dict(task="ParkHeldSkewer", info=dict(item="rod01", attempt_id="attempt")),
                            human=SimpleNamespace(failed=False, blocked_reason=None))),
                    human_decision_context=dict(decision_id="decision", attempt_id="attempt"),
                    grounded_snapshot=lambda: snap, reference=lambda item: item, human_paused=False,
                    human_speech=HumanSpeechController(), spec=dict(dialogue_enabled=True, human_max_tokens=32768),
                    qwen=SimpleNamespace(client=repair, out=Path(folder)), usage=Mock(),
                    human_decisions=10, args=SimpleNamespace(seed=0), talk=Mock())
                receipt = Episode.commit_human_speech(epoch, dict(speech_draft=invalid), command, command, None, "model")
                self.assertEqual(len(seen), 1)
                body, phase = seen[0], epoch.usage.write.call_args.kwargs["phase"]
                raw = json.loads((Path(folder) / "speech-repair-0010/request.json").read_text())
                wire = json.loads(body["user_text"])
                self.assertEqual(phase, "speech_repair")
                self.assertEqual(wire["response_schema"], raw["response_schema"])
                self.assertEqual(body["response_schema"], raw["response_schema"])
                self.assertEqual(wire["actual_command_receipt"], raw["actual_command_receipt"])
                self.assertEqual(wire["frozen_command_digest"], digest(receipt))
                self.assertEqual(receipt["actual_command"], command)
                self.assertEqual(raw["snapshot"], original)
                self.assertEqual(snap.to_dict(), original)
                self.assertEqual(wire["snapshot"]["thermal"], original["thermal"])
                self.assertEqual(wire["snapshot"]["aliases"], original["aliases"])
                self.assertEqual(set(wire["snapshot"]["objects"]), set(original["objects"]))
                self.assertIn(event_id, [row["event_id"] for row in wire["snapshot"]["recovery_events"]])
                self.assertNotIn("native_route_trace", body["user_text"])
                self.assertNotIn("contact_local_contacts", body["user_text"])
                self.assertLess(len(body["user_text"].encode()), len(json.dumps(raw).encode()) // 4)
                delivered = epoch.c.runtime.events[-1]["delivered_text"]
                if expected is None:
                    self.assertIsNone(delivered)
                    epoch.talk.say.assert_not_called()
                else:
                    self.assertIn(expected, delivered)
                    self.assertIn("native_route_trace", epoch.c.runtime.events[-1]["recovery_evidence"][0]["binding"])

    def test_old_attempts_do_not_expand_either_model_payload(self):
        command = dict(type="start_task", task_id="ParkHeldSkewer", binding="rod01")
        receipt = dict(actual_command=command, requested_command=command, item="rod01", attempt_id="attempt")
        small, large = actual_shape(), actual_shape(older_attempts=256)
        make_request = lambda snap: dict(snapshot=snap.to_dict(), actual_command_receipt=receipt, draft=repaired_draft())
        self.assertEqual(model_speech_repair(make_request(small)), model_speech_repair(make_request(large)))
        history = dict(command=command, executed=True, command_receipt=dict(receipt,
            raw_requested_command=dict(command, audit_trace="native diagnostics" * 500), raw_actual_command=command))
        def ordinary(snap):
            return dict(human_coordination=snap.to_dict(), human_thermal=dict(items=snap.thermal),
                available_skill_definitions={"ParkHeldSkewer": dict(binding="rod01", feasibility="verified")},
                current_execution=dict(task_id="ParkHeldSkewer", bindings=dict(item="rod01")),
                command_history=[history], recent_dialogue=[dict(who="robot", text="Could you use the board?")])
        before = ordinary(small)
        before["human_engine"] = dict(last_executor_result=dict(task="ParkHeldSkewer", task_satisfied=True,
            task_evaluation=dict(satisfied=True, scope="live", missing=[], unknown=[], diagnostic="audit_trace")))
        projected = model_observation(before)
        self.assertEqual(projected["human_thermal"], before["human_thermal"])
        for field in ("available_skill_definitions", "current_execution", "recent_dialogue"):
            self.assertEqual(projected[field], before[field])
        self.assertEqual(projected["human_coordination"]["facts"]["remaining_commitment"], small.facts["remaining_commitment"])
        self.assertEqual(projected["command_history"][0]["command_receipt"], receipt)
        self.assertIn("raw_requested_command", before["command_history"][0]["command_receipt"])
        self.assertEqual(projected["human_engine"]["last_executor_result"]["task_evaluation"],
                         dict(satisfied=True, scope="live", missing=[], unknown=[]))
        view = SimpleNamespace(model_observation=model_observation, turns=[])
        wire_small = QwenHuman.user_text(view, before)
        longer = dict(ordinary(large), human_engine=before["human_engine"])
        wire_large = QwenHuman.user_text(view, longer)
        self.assertEqual(wire_large, wire_small)
        self.assertNotIn("native_route_trace", wire_large)
        self.assertNotIn("audit_trace", wire_large)
