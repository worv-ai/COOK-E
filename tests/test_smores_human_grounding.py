"""Real opt-in policy + speech/timing code, injected transports only, no model/native."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np

from scripts.run.smores.human_coordination import HumanCoordinator, scene_aliases, verified_tail, digest
from scripts.run.smores.human_speech import HumanResponseContract, HumanSpeechController, PRIVATE
from cooke.human import human_policy as hp


def snapshot(stage="raw", ready=False, generation=1, holder=None):
    pose = dict(scene_token="scene", generation=generation, captured_sim_time=26.01,
                landmarks=dict(shared_board=dict(position=[0, 0, 0])),
                objects={"rod01": dict(kind="skewer", position=[1, 0, 0], visible=True, holder=holder)})
    context = dict(actor_id="human", human_thermal=dict(items={"rod01": dict(
        stage=stage, cooked_ready=ready, cumulative_dose_s=10.844 if stage == "raw" else 16.844)}))
    return HumanCoordinator().snapshot(context, ["PlaceBottomCracker", "RemoveFromRack"], pose)


def receipt(accepted=True, **kwargs):
    command = dict(type="continue", task_id=None)
    return dict(decision_id="decision", requested_command=deepcopy(command),
                actual_command=deepcopy(command) if accepted else None, accepted=accepted,
                item="rod01", attempt_id="attempt", scene_token="scene", generation=1, **kwargs)


def draft(kind="thermal", value="ready", event_id=None, **kwargs):
    return dict(act="correct", references=["rod01"],
                claims=[dict(id="fact", kind=kind, ref="rod01", value=value, event_id=event_id)],
                depends_on_command=False, requires_event_ids=[],
                fragments=[dict(kind="claim", value="fact")], **kwargs)


def recovery(phase="effect_verified", **kwargs):
    return dict(event_id="event", actor="human", item="rod01", attempt_id="attempt",
                scene_token="scene", phase=phase, actual_correction="park",
                verification=dict(motion_ok=True, task_satisfied=True, support_valid=True, history_preserved=True), **kwargs)


class ThermalSpeech(unittest.TestCase):
    def test_post_admission_numeric_evidence_has_one_typed_canonical_wire_payload(self):
        position = np.array([.125, -.25, .003], dtype=np.float64)
        native = dict(binding=dict(target=position, all_bystanders={"cracker": (position.copy(), np.eye(3))}),
                      verification=dict(satisfied=np.bool_(True), generation=np.int64(7), gap=np.float32(.002)))
        context = dict(actor_id="human", current_execution=native)
        pose = dict(scene_token="after-admission", generation=1, captured_sim_time=0., objects={})
        coordinator = HumanCoordinator()
        current = coordinator.snapshot(context, {}, pose)
        wire = current.to_dict()
        json.dumps(wire, allow_nan=False)
        self.assertEqual(wire["facts"]["current_execution"]["binding"]["target"], position.tolist())
        self.assertIs(wire["facts"]["current_execution"]["verification"]["satisfied"], True)
        self.assertEqual(digest({key: value for key, value in wire.items() if key != "snapshot_id"}), current.snapshot_id)
        self.assertEqual(digest(position), digest(position.tolist()))
        self.assertEqual(coordinator.snapshot(context, {}, pose).snapshot_id, current.snapshot_id)
        np.testing.assert_array_equal(position, [.125, -.25, .003])
        wire["facts"]["current_execution"]["binding"]["target"][0] = 99
        self.assertEqual(current.facts["current_execution"]["binding"]["target"][0], .125)
        for bad in (np.array([float("nan")]), np.float64(float("inf")), object(), {"untyped"}):
            with self.subTest(bad_type=type(bad).__name__), self.assertRaises((ValueError, TypeError)):
                coordinator.snapshot(dict(actor_id="human", current_execution=bad), {}, pose)

    def test_saved_raw_browning_ready_are_gt_corrections_not_agreement(self):
        for stage, ready, phrase in (("raw", False, "still underdone"),
                                      ("browning", False, "some colour but is still underdone"),
                                      ("browning", True, "ready to take off")):
            with self.subTest(stage=stage, ready=ready):
                v = HumanSpeechController().review(draft(), snapshot(stage, ready), receipt())
                self.assertIn(phrase, v.delivered_candidate)
                self.assertFalse(PRIVATE.search(v.delivered_candidate))
                self.assertNotIn("10.844", v.delivered_candidate)

    def test_independent_thermal_and_help_survive_rejected_command(self):
        d = draft()
        d["act"] = "help_request"
        d["fragments"].append(dict(kind="text", value="Could you help with this?"))
        v = HumanSpeechController().review(d, snapshot(), receipt(False))
        self.assertIn("still underdone", v.delivered_candidate)
        self.assertIn("Could you help", v.delivered_candidate)

    def test_help_alone_survives_rejection(self):
        d = draft()
        d.update(act="help_request", claims=[], fragments=[dict(kind="text", value="Could you help me?")])
        self.assertEqual(HumanSpeechController().review(d, snapshot(), receipt(False)).delivered_candidate,
                         "Could you help me?")

    def test_observed_should_i_question_and_public_rack_request_are_allowed(self):
        for text in ("Should I park this skewer?", "Could I use the rack?", "Please use the racks."):
            d = draft()
            d.update(act="ask", references=[], claims=[], fragments=[dict(kind="text", value=text)])
            verdict = HumanSpeechController().review(d, snapshot(), receipt())
            self.assertEqual(verdict.delivered_candidate, text)
            self.assertEqual(verdict.reasons, [])
        for text in ("Where is rackThree?", "Should I use rack_three?", "Should I use rack3?"):
            d["fragments"] = [dict(kind="text", value=text)]
            self.assertIsNone(HumanSpeechController().review(d, snapshot(), receipt()).delivered_candidate)

    def test_observed_placing_prose_repair_receives_actual_receipt_and_renders_only_matching_typed_action(self):
        command = dict(type="start_task", task_id="PlaceOnRack")
        actual = receipt(task="PlaceOnRack", currently_running=True)
        actual.update(requested_command=deepcopy(command), actual_command=deepcopy(command))
        d = draft()
        d.update(act="plan", references=[], claims=[], depends_on_command=True,
                 fragments=[dict(kind="text", value="I'm placing this skewer on the rack now; please start the near side setup.")])
        event = recovery("plan_admitted", task="PlaceOnRack")
        speech = HumanSpeechController()
        original = speech.review(d, snapshot(), actual, [event])
        self.assertIsNone(original.delivered_candidate)
        def repair(request):
            self.assertEqual(request["actual_command_receipt"], actual)
            self.assertIn("Never replace a question", request["instructions"])
            fixed = draft("plan", "PlaceOnRack")
            fixed["act"], fixed["depends_on_command"] = "plan", True
            fixed["fragments"].append(dict(kind="text", value="Please start the near side setup."))
            return dict(speech=fixed)
        result = speech.repair_speech(original, original.command_digest, repair)
        self.assertIn("I plan to place", result.delivered_candidate)
        self.assertIn("Please start the near side setup.", result.delivered_candidate)
        self.assertEqual(result.command_digest, original.command_digest)
        self.assertFalse(PRIVATE.search(result.delivered_candidate))
        mismatch = draft("plan", "ParkHeldSkewer")
        self.assertIsNone(speech.review(mismatch, snapshot(), actual, [event]).delivered_candidate)

    def test_action_promise_in_text_remains_withheld_even_with_unused_claim(self):
        d = draft("plan", "PlaceOnRack")
        d["fragments"] = [dict(kind="text", value="I will park this skewer.")]
        self.assertIsNone(HumanSpeechController().review(d, snapshot(), receipt()).delivered_candidate)

    def test_rejected_action_does_not_suppress_independent_gt(self):
        d = draft()
        d["claims"].append(dict(id="move", kind="plan", ref="rod01", value="park", event_id="event"))
        d["fragments"].append(dict(kind="claim", value="move"))
        v = HumanSpeechController().review(d, snapshot(), receipt(False), [recovery("plan_admitted")])
        self.assertIn("still underdone", v.delivered_candidate)
        self.assertNotIn("plan", v.delivered_candidate)

    def test_free_ids_numbers_private_assertions_and_unknown_placeholders_withheld(self):
        for text in ("03", "01", "rod01", "rack_three", "<object>", "cooked_ready", "I parked it.",
                     "It looks excellent.", "I will retrieve it now."):
            d = draft()
            d.update(claims=[], fragments=[dict(kind="text", value=text)])
            v = HumanSpeechController().review(d, snapshot(), receipt())
            self.assertIsNone(v.delivered_candidate, text)
            self.assertTrue(v.reasons)

    def test_typed_quantity_renders_words_only(self):
        d = draft()
        d.update(claims=[], fragments=[dict(kind="quantity", value="two")])
        self.assertEqual(HumanSpeechController().review(d, snapshot(), receipt()).delivered_candidate, "two")

    def test_thermal_fact_survives_invalid_free_prose_with_correct_provenance(self):
        d = draft()
        d["fragments"].append(dict(kind="text", value="Parked 03."))
        speech = HumanSpeechController()
        v = speech.review(d, snapshot(), receipt())
        event = speech.commit(v, True)["speech_event"]
        self.assertEqual(event["claim_ids"], ["fact"])
        self.assertIn("underdone", event["delivered_text"])

    def test_stale_scene_or_generation_withheld(self):
        for s in (replace(snapshot(), scene_token="new"), snapshot(generation=2)):
            self.assertIsNone(HumanSpeechController().review(draft(), s, receipt()).delivered_candidate)

    def test_holder_change_rerenders_fresh_alias(self):
        v = HumanSpeechController().review(draft(), snapshot(holder="human"), receipt())
        self.assertIn("in my hand", v.delivered_candidate)
        self.assertNotIn("nearest", v.delivered_candidate)

    def test_ties_and_absent_landmarks_never_invent_aliases(self):
        objs = {"a": dict(kind="skewer", visible=True, position=[1, 0, 0]),
                "b": dict(kind="skewer", visible=True, position=[-1, 0, 0])}
        self.assertEqual(scene_aliases(objs, dict(shared_board=dict(position=[0, 0, 0])), "human"), {})
        self.assertEqual(scene_aliases(objs, {}, "human"), {})
        s = replace(snapshot(), aliases={})
        verdict = HumanSpeechController().review(draft(), s, receipt())
        self.assertIsNone(verdict.delivered_candidate)
        self.assertIn("withheld unresolved own draft; no substitute question", verdict.reasons)

    def test_pose_change_changes_nearest_reference(self):
        objs = {"a": dict(kind="skewer", visible=True, position=[1, 0, 0]),
                "b": dict(kind="skewer", visible=True, position=[2, 0, 0])}
        lm = dict(shared_board=dict(position=[0, 0, 0]))
        self.assertIn("a", scene_aliases(objs, lm, "human"))
        objs["a"]["position"] = [3, 0, 0]
        aliases = scene_aliases(objs, lm, "human")
        self.assertIn("nearest", aliases["b"])
        self.assertIn("second closest", aliases["a"])

    def test_all_uniquely_ranked_objects_get_measured_ordinal_aliases(self):
        objs = {f"rod{i}": dict(kind="skewer", visible=None, position=[i, 0, 0]) for i in range(1, 5)}
        aliases = scene_aliases(objs, dict(heater=dict(position=[0, 0, 0])), "human")
        self.assertEqual(set(aliases), set(objs))
        self.assertIn("fourth closest skewer to the overhead heater", aliases["rod4"])
        self.assertTrue(all(not PRIVATE.search(value) for value in aliases.values()))

    def test_current_layout_anchor_mirror_pair_uses_live_speaker_position(self):
        board, heater = [.60, -.05, 0.], [.35, .31, 0.]
        first = [.265 + .0496 - .004, -.08, .0145]
        axis = [heater[i] - board[i] for i in range(2)]
        delta = [first[i] - board[i] for i in range(2)]
        factor = sum(delta[i] * axis[i] for i in range(2)) / sum(x * x for x in axis)
        mirrored = [board[i] + 2 * factor * axis[i] - delta[i] for i in range(2)] + [first[2]]
        objs = {"human_piece": dict(kind="cracker", visible=None, position=first),
                "mirror_piece": dict(kind="cracker", visible=None, position=mirrored)}
        landmarks = dict(shared_board=dict(position=board), heater=dict(position=heater))
        self.assertEqual(scene_aliases(objs, landmarks, "human"), {})
        landmarks["actors"] = {"human": dict(position=[first[0], first[1], first[2] + 1.])}
        aliases = scene_aliases(objs, landmarks, "human")
        self.assertEqual(aliases["human_piece"], "the cracker nearest me")
        self.assertEqual(aliases["mirror_piece"], "the second closest cracker to me")
        landmarks["actors"]["human"]["position"] = [mirrored[0], mirrored[1], mirrored[2] + 1.]
        moved = scene_aliases(objs, landmarks, "human")
        self.assertEqual(moved["mirror_piece"], "the cracker nearest me")
        self.assertEqual(moved["human_piece"], "the second closest cracker to me")
        self.assertTrue(all(not PRIVATE.search(value) for value in moved.values()))

    def test_true_tie_even_at_speaker_requires_clarification(self):
        objs = {"a": dict(kind="cracker", visible=True, position=[1., 0., 0.]),
                "b": dict(kind="cracker", visible=True, position=[-1., 0., 0.])}
        self.assertEqual(scene_aliases(objs, dict(speaker=dict(position=[0., 0., 0.])), "human"), {})


class EventClaims(unittest.TestCase):
    def test_nullable_event_binds_unique_actual_event_preserving_original_draft(self):
        for kind, phase in (("plan", "plan_admitted"), ("progress", "started"), ("outcome", "effect_verified")):
            d = draft(kind, "park")
            original = deepcopy(d)
            speech = HumanSpeechController()
            v = speech.review(d, snapshot(), receipt(), [recovery(phase)])
            self.assertTrue(v.delivered_candidate, v.reasons)
            self.assertEqual(d, original)
            self.assertIsNone(v.draft["claims"][0]["event_id"])
            event = speech.commit(v, True)["speech_event"]
            self.assertEqual(event["event_bindings"][0]["bound_event_id"], "event")
            self.assertEqual(event["recovery_event_ids"], ["event"])

    def test_nullable_event_ambiguity_wrong_attempt_or_rejection_cannot_bind(self):
        event = recovery("plan_admitted")
        duplicate = dict(event, event_id="second")
        for events, r in (([event, duplicate], receipt()), ([dict(event, attempt_id="other")], receipt()),
                          ([event], receipt(False)), ([recovery("failed")], receipt())):
            v = HumanSpeechController().review(draft("plan", "park"), snapshot(), r, events)
            self.assertIsNone(v.delivered_candidate)
            self.assertIsNone(v.event_bindings[0]["bound_event_id"])
        v = HumanSpeechController().review(draft("plan", "park", "explicit-stale"), snapshot(), receipt(), [event])
        self.assertIsNone(v.delivered_candidate)
        self.assertEqual(v.event_bindings, [])

    def test_ordinary_tasks_use_actual_receipt_and_native_event(self):
        from scripts.run.smores.human_speech import TASK_ACTIONS
        for task in TASK_ACTIONS:
            for kind, phase in (("plan", "plan_admitted"), ("progress", "started"), ("outcome", "effect_verified")):
                with self.subTest(task=task, kind=kind):
                    r = receipt()
                    r.update(task=task, currently_running=True)
                    e = recovery(phase, task=task)
                    e["actual_correction"] = None
                    v = HumanSpeechController().review(draft(kind, task, "event"), snapshot(), r, [e])
                    self.assertTrue(v.delivered_candidate, v.reasons)
                    self.assertFalse(PRIVATE.search(v.delivered_candidate))
                    e["task"] = "different"
                    self.assertIsNone(HumanSpeechController().review(draft(kind, task, "event"), snapshot(), r, [e]).delivered_candidate)

    def test_busy_and_cannot_now_are_measured_and_allow_independent_help(self):
        r = receipt()
        r.update(currently_running=True, running_item="rod01")
        v = HumanSpeechController().review(draft("availability", "busy"), snapshot(), r)
        self.assertIn("busy working", v.delivered_candidate)
        r["currently_running"] = False
        self.assertIsNone(HumanSpeechController().review(draft("availability", "busy"), snapshot(), r).delivered_candidate)
        r = receipt(False)
        r["rejection_reason"] = "observed unmet prerequisite"
        d = draft("availability", "cannot_now")
        d["fragments"].append(dict(kind="text", value="Could you help with this?"))
        v = HumanSpeechController().review(d, snapshot(), r)
        self.assertIn("cannot start", v.delivered_candidate)
        self.assertIn("Could you help", v.delivered_candidate)
        r["rejection_reason"] = None
        self.assertIsNone(HumanSpeechController().review(d, snapshot(), r).delivered_candidate)

    def test_plan_started_failed_cancelled_are_not_completion(self):
        for phase in ("detected", "plan_admitted", "started", "failed", "cancelled"):
            v = HumanSpeechController().review(draft("outcome", "park", "event"), snapshot(), receipt(), [recovery(phase)])
            self.assertIsNone(v.delivered_candidate, phase)
        v = HumanSpeechController().review(draft("outcome", "park", "event"), snapshot(), receipt(), [recovery()])
        self.assertIn("safely supported", v.delivered_candidate)

    def test_other_attempt_item_actor_scene_and_motion_only_do_not_prove_effect(self):
        for key, value in (("attempt_id", "old"), ("item", "other"), ("actor", "robot"),
                           ("scene_token", "old"), ("verification", dict(motion_ok=True))):
            event = recovery()
            event[key] = value
            v = HumanSpeechController().review(draft("outcome", "park", "event"), snapshot(), receipt(), [event])
            self.assertIsNone(v.delivered_candidate, key)

    def test_progress_and_plan_use_actual_phase(self):
        for kind, phase, phrase in (("plan", "plan_admitted", "I plan"), ("progress", "started", "I am working")):
            v = HumanSpeechController().review(draft(kind, "park", "event"), snapshot(), receipt(), [recovery(phase)])
            self.assertIn(phrase, v.delivered_candidate)

    def test_historical_native_effect_requires_separate_fresh_native_proof(self):
        event = recovery()
        event["scene_token"] = "original-scene"
        original = deepcopy(event)
        d = draft("outcome", "park", "event")
        speech = HumanSpeechController()
        self.assertIsNone(speech.review(d, snapshot(), receipt(), [event]).delivered_candidate)
        fresh = dict(current_scene_token="scene", current_generation=1, source_event_id="event",
                     actor="human", item="rod01", attempt_id="attempt", task_satisfied=True,
                     history_preserved=True, support_valid=True)
        event["fresh_verification"] = fresh
        v = speech.review(d, snapshot(), receipt(), [event])
        self.assertIn("safely supported", v.delivered_candidate)
        evidence = speech.commit(v, True)["speech_event"]["recovery_evidence"][0]
        self.assertEqual(evidence["scene_token"], original["scene_token"])
        for key, bad in (("current_scene_token", "stale"), ("current_generation", 0),
                         ("source_event_id", "other"), ("actor", "robot"), ("item", "other"),
                         ("attempt_id", "old"), ("task_satisfied", False),
                         ("history_preserved", False), ("support_valid", False)):
            candidate = deepcopy(event)
            candidate["fresh_verification"][key] = bad
            self.assertIsNone(HumanSpeechController().review(d, snapshot(), receipt(), [candidate]).delivered_candidate, key)
        for phase in ("failed", "cancelled", "plan_admitted", "started"):
            candidate = dict(event, phase=phase)
            self.assertIsNone(HumanSpeechController().review(d, snapshot(), receipt(), [candidate]).delivered_candidate)

    def test_fallback_command_is_not_original_promise(self):
        r = receipt()
        r["actual_command"] = dict(type="start_task", task_id="RemoveFromRack")
        v = HumanSpeechController().review(draft("plan", "park", "event"), snapshot(), r, [recovery("plan_admitted")])
        self.assertIsNone(v.delivered_candidate)

    def test_repair_is_bounded_speech_only_and_freezes_command(self):
        speech = HumanSpeechController()
        d = draft()
        d["fragments"] = [dict(kind="text", value="03")]
        v = speech.review(d, snapshot(), receipt())
        original = deepcopy(v.receipt)
        calls = []
        def transport(request):
            calls.append(request)
            return dict(speech=draft(), command=dict(type="stop"))
        repaired = speech.repair_speech(v, v.command_digest, transport)
        self.assertEqual(repaired.receipt, original)
        self.assertEqual(len(calls), 1)
        self.assertIn("failed", repaired.reasons[-1])
        with self.assertRaises(ValueError):
            speech.repair_speech(repaired, repaired.command_digest, transport)
        with self.assertRaises(ValueError):
            speech.repair_speech(speech.review(d, snapshot(), receipt()), "changed", transport)

    def test_repair_valid_result_and_duplicate_commit(self):
        speech = HumanSpeechController()
        v = speech.review("03", snapshot(), receipt())
        fixed = speech.repair_speech(v, v.command_digest, lambda req: dict(speech=draft()))
        self.assertEqual(fixed.repair_attempts, 1)
        self.assertIn("underdone", speech.commit(fixed, True)["delivered_text"])
        with self.assertRaises(ValueError):
            speech.commit(fixed, True)
        with self.assertRaises(ValueError):
            speech.commit(speech.review(draft(), snapshot(), receipt()), True)

    def test_repair_bound_survives_fresh_review_and_transport_failure_propagates(self):
        speech = HumanSpeechController()
        v = speech.review("bad", snapshot(), receipt())
        def failed_transport(request):
            raise RuntimeError("transport/deadline failure")
        with self.assertRaises(RuntimeError):
            speech.repair_speech(v, v.command_digest, failed_transport)
        refreshed = speech.review(draft(), snapshot(), receipt())
        self.assertEqual(refreshed.repair_attempts, 1)
        self.assertIn("error", refreshed.repair_record)
        with self.assertRaises(ValueError):
            speech.repair_speech(refreshed, refreshed.command_digest, lambda req: dict(speech=draft()))

    def test_on_off_physical_receipts_and_snapshots_identical_emission_only_differs(self):
        outputs = []
        for enabled in (True, False):
            speech = HumanSpeechController()
            v = speech.review(draft(), snapshot(), receipt())
            outputs.append(speech.commit(v, enabled))
        self.assertEqual(outputs[0]["speech_event"]["command_receipt"], outputs[1]["speech_event"]["command_receipt"])
        self.assertEqual(outputs[0]["speech_event"]["snapshot_id"], outputs[1]["speech_event"]["snapshot_id"])
        self.assertTrue(outputs[0]["delivered_text"])
        self.assertIsNone(outputs[1]["delivered_text"])


class Coordination(unittest.TestCase):
    def test_unknown_blocked_stale_and_unselected_chains_are_not_finite(self):
        good = dict(item="rod01", selected=True, feasibility="verified", scene_token="scene",
                    plan_token="plan", estimated_remaining_s=4., estimate_basis="scratch certificate")
        self.assertEqual(verified_tail([good], "scene", "rod01"), 4.)
        for updates in (dict(feasibility="unknown"), dict(feasibility="blocked"), dict(scene_token="old"),
                        dict(selected=False), dict(estimated_remaining_s=None), dict(plan_token=None)):
            self.assertEqual(verified_tail([dict(good, **updates)], "scene", "rod01"), float("inf"))
        self.assertEqual(verified_tail([good, good], "scene", "rod01"), float("inf"))

    def test_failed_fingerprint_needs_actual_change_or_new_verified_plan(self):
        c = HumanCoordinator()
        option = dict(item="rod01", fingerprint=dict(scene="s", grasp="g", support="b", claims=[], own_stance="p"),
                      plan_token="plan", feasibility="verified")
        event = recovery("failed", fingerprint=option["fingerprint"], plan_token="plan")
        s = c.snapshot(dict(actor_id="human"), ["PlaceBottomCracker"], dict(scene_token="scene", generation=1,
                       captured_sim_time=0., objects={}), [option], [event])
        self.assertFalse(s.held_chain_options[0]["retry_allowed"])
        self.assertTrue(c.retry_allowed(dict(option, plan_token="new")))
        self.assertFalse(c.retry_allowed(dict(option, plan_token="new", feasibility="unknown")))
        self.assertTrue(c.retry_allowed(dict(option, fingerprint=dict(option["fingerprint"], grasp="changed"))))
        self.assertEqual(s.offers, ["PlaceBottomCracker"])

    def test_idle_continue_is_action_validation_error_running_is_valid(self):
        contract = HumanResponseContract()
        with self.assertRaisesRegex(ValueError, "actual running"):
            contract.validate_command(dict(type="continue"), {})
        contract.validate_command(dict(type="continue"), dict(current_execution=dict(task="PlaceOnRack")))


class QwenHook(unittest.TestCase):
    def response(self, speech):
        return dict(goal_complete=False, assessment="measured", partner_work=[], intent="keep working",
                    command=dict(type="wait", duration_s=1.), partner_message=speech)

    def test_default_none_wire_unchanged(self):
        calls = []
        def client(body):
            calls.append(body)
            return dict(answer_text=json.dumps(self.response("Could you help?")))
        with tempfile.TemporaryDirectory() as tmp:
            q = hp.QwenHuman(tmp, "candidates", {}, "card", None, "fake", client=client)
            result = q.decide(dict(human_engine=dict(available_tasks=[])), [])
            self.assertEqual(result["partner_message"], "Could you help?")
            self.assertEqual(json.loads(Path(tmp, "response.schema.json").read_text()), hp.schema("candidates", []))
        self.assertNotIn("response_schema", calls[0])
        self.assertNotIn("speech_draft", result)

    def test_invalid_speech_does_not_trigger_action_repair_or_change_physical_command(self):
        calls = []
        original = self.response("Parked 03")
        def client(body):
            calls.append(deepcopy(body))
            return dict(answer_text=json.dumps(original))
        with tempfile.TemporaryDirectory() as tmp:
            q = hp.QwenHuman(tmp, "candidates", {}, "card", None, "fake", client=client,
                             response_contract=HumanResponseContract())
            result = q.decide(dict(human_engine=dict(available_tasks=[]), human_coordination=snapshot().to_dict()), [])
            self.assertEqual(result["command"]["type"], original["command"]["type"])
            self.assertEqual(result["command"]["duration_s"], original["command"]["duration_s"])
            self.assertTrue(result["speech_errors"])
            self.assertIsNone(result["partner_message"])
            self.assertEqual(len(calls), 1)
            wire = json.loads(Path(tmp, "decision-000/response.schema.json").read_text())
            self.assertEqual(wire, calls[0]["response_schema"])
            self.assertIn("object", wire["properties"]["partner_message"]["type"])

    def test_idle_continue_uses_only_existing_action_repair(self):
        calls = []
        def client(body):
            calls.append(body)
            value = self.response(draft())
            if len(calls) == 1:
                value["command"] = dict(type="continue")
            return dict(answer_text=json.dumps(value))
        with tempfile.TemporaryDirectory() as tmp:
            q = hp.QwenHuman(tmp, "candidates", {}, "card", None, "fake", client=client,
                             response_contract=HumanResponseContract())
            result = q.decide(dict(human_engine=dict(available_tasks=[]), human_coordination=snapshot().to_dict()), [])
        self.assertEqual(len(calls), 2)
        self.assertEqual(result["command_source"], "qwen_repair")
        self.assertEqual(result["action_repair_attempts"], 1)

    def test_actual_openrouter_adapter_uses_per_request_schema(self):
        calls = []
        obj = hp.OpenRouterClient.__new__(hp.OpenRouterClient)
        def complete(messages, schema, **kwargs):
            calls.append(schema)
            return "{}", {}
        obj.chat = SimpleNamespace(max_tokens=600, model="fake", complete=complete)
        obj.schema, obj.send_seed = dict(legacy=True), False
        custom = dict(typed=True)
        obj(dict(system="s", user_text="u", response_schema=custom))
        self.assertEqual(calls, [custom])


class GroundedTiming(unittest.TestCase):
    def test_real_withdrawal_continue_wait_after_heat_exit_does_not_claim_free_hands(self):
        from test_smores_human_timing import fixture
        from scripts.run.smores.human_timing import HumanTiming
        c = fixture(75.)
        c.runtime.items["1"]["phase"] = "held_removed"
        c.runtime.sessions.state["1"]["heated"] = False
        c.executor.current = dict(task="RemoveFromRack", info=dict(item="1"))
        c.executor.human.attached = {"rod1": ("r",)}
        timing = HumanTiming(c, held_chain_options=[], scene_token="scene", prospective_chain_estimates=[])
        self.assertEqual(timing.items, [])
        self.assertEqual(timing._held_tail(), float("inf"))
        self.assertTrue(timing.command_admission(dict(type="continue"), 1.).ok)
        self.assertTrue(timing.command_admission(dict(type="wait", duration_s=1.), 1.).ok)
        self.assertFalse(timing.facts()["estimated_timing"]["hand_free_tail_known"])
        self.assertFalse(timing.command_admission(dict(type="wait", duration_s=-1.), 1.).ok)
        c.executor.current = None
        idle = HumanTiming(c, held_chain_options=[], scene_token="scene", prospective_chain_estimates=[])
        self.assertFalse(idle.command_admission(dict(type="continue"), 1.).ok)

    def test_multiheated_missing_base_keeps_preparation_variety_and_tail_unknown(self):
        from test_smores_human_timing import fixture
        from scripts.run.smores.human_timing import HumanTiming
        c = fixture(30., ready=False, count=3)
        timing = HumanTiming(c, held_chain_options=[], scene_token="scene", prospective_chain_estimates=[])
        self.assertEqual(timing._after_remove_tail(), float("inf"))
        for task in ("PlaceBottomCracker", "PlaceChocolate"):
            result = timing.admit(task, c.offers[task])
            self.assertTrue(result.ok, result.reason)
            self.assertIsNone(result.full_chain_feasible)
            self.assertTrue(any(row.get("downstream_route", "").startswith("unknown") for row in result.rows))
        self.assertTrue(timing.admit("RemoveFromRack", c.offers["RemoveFromRack"]).ok)

    def test_prospective_estimates_preserve_full_projection_without_native_route_claim(self):
        from test_smores_human_timing import fixture
        from scripts.run.smores.human_timing import HumanTiming
        c = fixture(30., ready=False, count=2)
        rows = [dict(item=key, branch="park", scene_token="scene", scope="prospective_estimate",
                     measured_free_support=True, declared_supported_parking=True, estimated_remaining_s=4.,
                     estimate_basis="measured free support plus conservative authored Park budget",
                     uncertainty="prospective path unverified", route_feasibility="unknown") for key in c.runtime.items]
        timing = HumanTiming(c, held_chain_options=[], scene_token="scene", prospective_chain_estimates=rows)
        self.assertEqual(timing._after_remove_tail(), 4.)
        result = timing.admit("PlaceChocolate", c.offers["PlaceChocolate"])
        self.assertTrue(result.ok)
        self.assertFalse(hasattr(result, "full_chain_feasible"))
        self.assertTrue(all(row.get("route_feasibility") == "unknown" for row in timing.prospective_estimates))
        c.executor.current = dict(task="RemoveFromRack", info=dict(item="1"))
        held = HumanTiming(c, held_chain_options=[], scene_token="scene", prospective_chain_estimates=rows)
        self.assertEqual(held._held_tail(), float("inf"))

    def test_current_native_bases_supply_distinct_estimates_not_certificates(self):
        from test_smores_human_timing import fixture
        from scripts.run.smores.human_timing import HumanTiming
        c = fixture(30., ready=True, count=3)
        timing = HumanTiming(c, held_chain_options=[], scene_token="scene")
        self.assertEqual(len(timing.prospective_estimates), 3)
        self.assertEqual(len({row["support_ref"] for row in timing.prospective_estimates}), 3)
        self.assertTrue(all(row["route_feasibility"] == "unknown" for row in timing.prospective_estimates))
        self.assertTrue(all(row.get("feasibility") != "verified" for row in timing.prospective_estimates))

    def test_individually_timely_urgent_exit_survives_impossible_other_deadlines(self):
        from test_smores_human_timing import fixture
        from scripts.run.smores.human_timing import HumanTiming
        c = fixture(82., ready=False, count=2)
        c.runtime.doses["2"] = 89.
        timing = HumanTiming(c, held_chain_options=[], scene_token="scene", prospective_chain_estimates=[])
        result = timing.admit("RemoveFromRack", c.offers["RemoveFromRack"])
        self.assertTrue(result.ok, result.reason)
        self.assertEqual(result.projection_kind, "best_effort_urgent_exit")
        self.assertTrue(any(row["item"] == "2" and row["predicted_loss_before_recheck"] for row in result.rows))
        self.assertFalse(timing.admit("PlaceBottomCracker", c.offers["PlaceBottomCracker"]).ok)
        c.runtime.fall_s = c.runtime.sessions.fall_s = 87.
        self.assertFalse(HumanTiming(c, held_chain_options=[], scene_token="scene", prospective_chain_estimates=[])
                         .admit("RemoveFromRack", c.offers["RemoveFromRack"]).ok)

    def test_actual_removal_continue_preserves_heat_exit_without_claiming_empty_hands(self):
        from test_smores_human_timing import fixture
        from scripts.run.smores.human_timing import HumanTiming
        c = fixture(75., ready=False, count=2)
        c.executor.current = dict(task="RemoveFromRack", info=dict(item="1"))
        timing = HumanTiming(c, held_chain_options=[], scene_token="scene", prospective_chain_estimates=[])
        result = timing.command_admission(dict(type="continue"), 1.)
        self.assertTrue(result.ok, result.reason)
        self.assertIsNone(result.full_chain_feasible)
        self.assertEqual(timing._held_tail(), float("inf"))

    def test_selected_park_tail_and_commitment_once_unknown_not_assemble(self):
        from test_smores_human_timing import fixture
        from scripts.run.smores.human_timing import HumanTiming
        c = fixture(40.)
        c.executor.current = dict(task="RemoveFromRack", info=dict(item="1"))
        options = [dict(item="1", selected=True, feasibility="verified", scene_token="scene", plan_token="p",
                        estimate_basis="verified park certificate", estimated_remaining_s=4.)]
        timing = HumanTiming(c, held_chain_options=options, scene_token="scene")
        self.assertEqual(timing._held_tail(), 4.)
        self.assertEqual(timing.view().actor_plans(c.data.time)[0].free_at,
                         c.data.time + timing.remaining["remaining_s"] + 4.)
        unknown = HumanTiming(c, held_chain_options=[], scene_token="scene")
        self.assertEqual(unknown._held_tail(), float("inf"))
        self.assertFalse(unknown.command_admission(dict(type="wait"), 1.).ok)
        json.dumps(unknown.facts(), allow_nan=False)

    def test_idle_continue_rejected_and_prepare_still_available_with_slack(self):
        from test_smores_human_timing import fixture
        from scripts.run.smores.human_timing import HumanTiming
        c = fixture(30.)
        timing = HumanTiming(c, held_chain_options=[], scene_token="scene")
        self.assertFalse(timing.command_admission(dict(type="continue"), 1.).ok)
        self.assertTrue(timing.admit("PlaceBottomCracker", c.offers["PlaceBottomCracker"]).ok)
        self.assertTrue(timing.admit("RemoveFromRack", c.offers["RemoveFromRack"]).ok)


if __name__ == "__main__":
    unittest.main()
