"""S'mores Qwen H-H (pair-qwen): the launch contract and the wiring of two seats. No simulation, no model call."""

import argparse
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

from scripts.run.smores import launch  # noqa: E402
from cooke.runtime.run_spec import write_evaluation  # noqa: E402


class Launch(unittest.TestCase):
    def args(self, folder, mode):
        path = write_evaluation("smores", mode, "argon", folder)
        return argparse.Namespace(condition="pair-qwen", experiment=path, out=Path("/out"), seed=3, validate=True,
                                  layout=None, pnp_fallback=False)

    def test_the_condition_is_the_tasks_own_and_runs_through_eval_mode(self):
        self.assertIn("pair-qwen", launch.CONDITIONS)
        self.assertIn("pair-qwen", launch.EVAL_CONDITIONS)

    def test_talk_and_silent_latency_free_only(self):
        with tempfile.TemporaryDirectory() as folder:
            for mode in ("latency-free-comm-on", "latency-free-comm-off"):
                argv, env, meta = launch.command(self.args(folder, mode))
                self.assertEqual(argv[argv.index("--condition") + 1], "pair-qwen")
                self.assertEqual(meta["resolved"]["dialogue_enabled"], mode.endswith("comm-on"))
            for mode in ("latency-aware-comm-on", "latency-aware-comm-off"):
                with self.assertRaisesRegex(ValueError, "latency-free only"):
                    launch.command(self.args(folder, mode))


class Wiring(unittest.TestCase):
    def test_two_seats_with_the_other_person_as_partner_and_the_all_task_rules(self):
        source = (ROOT / "scripts/run/smores/pair_qwen.py").read_text()
        for text in ("MESSAGE_WAKE_GAP_S = 1.0", "SEAT_SEED_STEP = 1000", "host.args.seed + SEAT_SEED_STEP * index",
                     'RetractRelief(partner_kind="person")', "message_wake_gap_s=MESSAGE_WAKE_GAP_S",
                     "PersonPartner", "partner_noun=hp.OTHER_PERSON", "MutualStall(",
                     "if reason and (1 - i) in blockers[i] and not self.pair_guard.deepens(proposals[i], actor=i):",
                     "decided = [mind.human_decide(now, ended[mind.index]) for mind in minds]",
                     "mind.human_apply(now, answer)"):  # fmt: skip
            self.assertIn(text, source)

    def test_a_person_of_the_pair_decides_again_with_no_robot_turn(self):
        """The H-R order (human_first) gives the person his second turn only after the robot's first: with two
        persons that left each with one decision for the whole run (seen in a probe)."""
        from cooke.runtime.run_schedule import DecisionSchedule

        source = (ROOT / "scripts/run/smores/pair_qwen.py").read_text()
        self.assertIn('self.schedule = DecisionSchedule("simultaneous", 0)', source)
        pair, h_r = DecisionSchedule("simultaneous", 0), DecisionSchedule("human_first", 0)
        for schedule in (pair, h_r):
            self.assertTrue(schedule.allows("human", 0.0))
            schedule.mark("human", 0.0)
        self.assertTrue(pair.allows("human", 5.0))
        self.assertFalse(h_r.allows("human", 5.0))

    def test_the_other_person_is_the_partner_not_a_third_actor(self):
        from types import SimpleNamespace as NS

        from scripts.run.smores.seat import SmoresSeatHooks

        def only(kind, blockers, index=1, seats=2):
            hooks = SmoresSeatHooks(NS(space_guard=NS(blockers=blockers)))
            return hooks.partner_only(NS(index=index, seats=seats, partner=NS(kind=kind)))

        self.assertTrue(only("person", [set(), {0}]))
        self.assertFalse(only("robot", [{1}], index=0, seats=1))
        self.assertTrue(only("robot", [set()], index=0, seats=1))
        self.assertFalse(only("person", [set(), {0, 2}], seats=2))

    def test_each_person_of_the_pair_has_his_own_pause(self):
        from types import SimpleNamespace as NS

        import numpy as np

        from scripts.run.smores import native

        seen = []

        def actor(name):
            executor = NS(before_physics=lambda hold, t, paused=False: seen.append((name, paused)),
                          after_physics=lambda: None)
            return dict(id=name, executor=executor, hold={}, model=NS())

        c = NS(data=NS(ctrl=np.zeros(1), time=0.0), idle_ctrl=np.zeros(1), actors=[actor("0"), actor("1")],
               model=NS(nu=0), runtime=NS(advance_thermal=lambda t: None))
        c._physics_guard = NS(data=c.data, model=c.model, step=lambda nstep=1: None)
        native.pair_physics(c, paused=[True, False])
        native.pair_physics(c, paused=False)
        self.assertEqual(seen, [("0", True), ("1", False), ("0", False), ("1", False)])

    def test_a_person_partner_keeps_the_h_r_text_untouched(self):
        from cooke.human import human_policy as hp

        from scripts.run.smores.human_prompt import SHARED_MOVE_PERMISSION, grounded_interface, silent_actor_contract

        robot = hp.system_prompt("candidates", {"PlaceOnRack": "Place the held skewer on a rack."}, "card", "grid",
                                 public_task=True, task_family="smores", robot_timing="free",
                                 interface=grounded_interface(True, dialogue=True))
        self.assertEqual(hp.partner_wording(robot), robot)
        person = hp.partner_wording(robot, hp.OTHER_PERSON, "person_1")
        self.assertNotRegex(person, r"\b[Rr]obot\b")
        self.assertIn("the other person", person)
        self.assertIn("(dialogue actor 'person_1')", person)
        permission = hp.partner_wording(SHARED_MOVE_PERMISSION, hp.OTHER_PERSON, "person_1")
        self.assertIn(permission, hp.partner_wording(hp.ACTOR_CONTRACT, hp.OTHER_PERSON, "person_1"))
        silent = hp.partner_wording(silent_actor_contract(SHARED_MOVE_PERMISSION), hp.OTHER_PERSON, "person_1")
        self.assertIn("communication is off", silent)
        self.assertNotIn("you may ask", silent)

    def test_pr101s_robot_sentences_read_as_the_other_person(self):
        """The S'mores branch writes "Robot" as a name inside sentences: hp.partner_wording alone gave "the The other
        person" (a pair probe, seat 1's turn text)."""
        from cooke.human import human_policy as hp

        from scripts.run.smores.human_prompt import grounded_interface
        from scripts.run.smores.human_speech import HumanResponseContract
        from scripts.run.smores.seat import person_wording, worded_values

        guidance = grounded_interface(True, dialogue=True)["execution_guidance"]
        self.assertIs(person_wording(guidance, hp.PARTNER_NOUN, hp.ACTOR_LABEL), guidance)
        person = person_wording(guidance, hp.OTHER_PERSON, "person_1")
        self.assertNotRegex(person, r"\b[Rr]obot\b")
        for bad in ("the The", "The the", "A The", "a The", "future The", "estimated The"):
            self.assertNotIn(bad, person)
        self.assertIn("the other person's hand or arm blocks you", person)
        self.assertIn("robot_moving_now", person)
        contract = HumanResponseContract()
        contract.dialogue_enabled = True
        text = contract.prepare(dict(human_coordination=dict(snapshot_id="s")),
                                hp.schema("candidates", {"PlaceOnRack": "x"})).private_context["instructions"]
        spoken = person_wording(text, hp.OTHER_PERSON, "person_1")
        self.assertIn("Ask the other person to move only when failure_feedback shows the other person's hand/arm "
                      "blocked you: claim kind move_request, ref robot, value move.", spoken)
        self.assertIn("blocked_by_robot", spoken)
        word = lambda value: person_wording(value, hp.OTHER_PERSON, "person_1")  # noqa: E731
        said = [dict(who="person_0", text="I thought the Robot would take that one")]
        view = worded_values(dict(side="robot", owner="robot_cracker_bottom_01", basis="no future Robot help",
                                  robot_observed=dict(why=["the Robot's left hand is next to it"]),
                                  partner_messages=said, recent_dialogue=said), word)
        self.assertEqual(view, dict(side="robot", owner="robot_cracker_bottom_01",
                                    basis="no future help of the other person",
                                    robot_observed=dict(why=["the other person's left hand is next to it"]),
                                    partner_messages=said, recent_dialogue=said))
        from scripts.run.smores.human_prompt import SHARED_MOVE_PERMISSION

        self.assertEqual(person_wording(SHARED_MOVE_PERMISSION, hp.OTHER_PERSON, "person_1"),
                         hp.partner_wording(SHARED_MOVE_PERMISSION, hp.OTHER_PERSON, "person_1"))
        for robot, other in (
            ("the blocking Robot hand/arm has not moved off that spot",
             "the blocking hand/arm of the other person has not moved off that spot"),
            ("you are woken as soon as that Robot hand/arm moves away or the Robot's current motion ends",
             "you are woken as soon as that hand/arm of the other person moves away or the other person's current "
             "motion ends"),
            ("the Robot's motion ended but its hand/arm is still in this command's path",
             "the other person's motion ended but its hand/arm is still in this command's path"),
        ):  # fmt: skip
            self.assertEqual(word(robot), other)
        from tests.test_smores_shared_speech import person as configured_person

        with tempfile.TemporaryDirectory() as folder:
            runner, _ = configured_person(Path(folder), "human.yaml", side="robot",
                                          partner_noun=hp.OTHER_PERSON, actor_label="person_1")
            self.assertIsNone(runner.qwen.response_contract)
            observation = dict(current_execution=dict(basis="no future Robot help"))
            measured = runner.qwen.observation_context(observation)
            self.assertEqual(measured["current_execution"]["basis"], view["basis"])



class SeatLabels(unittest.TestCase):
    """Each person of the pair reads his own things under the H-R person's names and his partner's as other_person_*
    (Canapé's seat_state): the second person sits at the robot's place, where the scene names things
    robot_* and the side "robot"."""

    ENGINE = ("human_skewer_01", "human_marshmallow_02", "cracker_bottom_01", "cracker_top_01", "chocolate_03",
              "robot_skewer_01", "robot_marshmallow_03", "robot_cracker_bottom_02", "robot_cracker_top_01",
              "robot_chocolate_01", "prop_human_marshmallow_01", "prop_robot_ingredient_mat_base",
              "prop_human_supply_board", "prop_robot_skewer_01_tip", "material/robot_cracker_bottom_01")  # fmt: skip

    def facts(self):
        import json

        return json.dumps(dict(
            holding=["robot_cracker_bottom_01"], binding=dict(actor="1", side="robot", material="robot_chocolate_02"),
            aliases={"human_skewer_01": "the skewer nearest the shared board", "cracker_top_01": "the nearest cracker"},
            robot_observed=dict(robot_moving_now=False), where="prop_robot_ingredient_mat_base",
            partner_messages=[dict(who="person_0", text="I will take the nearest cracker")]))

    def test_the_second_person_reads_his_own_things_as_the_h_r_person_does(self):
        import json

        from scripts.run.smores.seat import SeatNames

        shown = SeatNames("robot").shown(self.facts())
        self.assertNotIn("robot", shown.lower())
        self.assertEqual(json.loads(shown), dict(
            holding=["cracker_bottom_01"], binding=dict(actor="1", side="human", material="chocolate_02"),
            aliases={"other_person_skewer_01": "the skewer nearest the shared board",
                     "other_person_cracker_top_01": "the nearest cracker"},
            partner_observed=dict(partner_moving_now=False), where="prop_human_ingredient_mat_base",
            partner_messages=[dict(who="person_0", text="I will take the nearest cracker")]))

    def test_the_first_person_reads_the_second_persons_things_as_the_other_persons(self):
        import json

        from scripts.run.smores.seat import SeatNames

        shown = SeatNames("human").shown(self.facts())
        self.assertNotIn("robot", shown.lower())
        self.assertEqual(json.loads(shown), dict(
            holding=["other_person_cracker_bottom_01"],
            binding=dict(actor="1", side="other person", material="other_person_chocolate_02"),
            aliases={"human_skewer_01": "the skewer nearest the shared board", "cracker_top_01": "the nearest cracker"},
            partner_observed=dict(partner_moving_now=False), where="prop_other_person_ingredient_mat_base",
            partner_messages=[dict(who="person_0", text="I will take the nearest cracker")]))

    def test_a_rods_key_is_his_own_or_the_other_persons(self):
        """Rods carry a runtime key beside their body name: "01" on the first side, "R01" on the second. Since the
        second person racks he holds rods: he read his own as R01, the robot's key in H-R."""
        import json

        from scripts.run.smores.seat import SeatNames

        facts = json.dumps(dict(human_thermal=dict(items={"01": dict(phase="on_rack"), "R01": dict(phase="supply")}),
                                requested_item="R02", occupied=["03", "actor-motion/0"], rack=3, plate="s01",
                                dose_s="40", t=10.01, note="rack 01 is free"))
        second, first = json.loads(SeatNames("robot").shown(facts)), json.loads(SeatNames("human").shown(facts))
        self.assertEqual(second["human_thermal"]["items"], {"other_person_01": dict(phase="on_rack"),
                                                            "01": dict(phase="supply")})
        self.assertEqual((second["requested_item"], second["occupied"]), ("02", ["other_person_03", "actor-motion/0"]))
        self.assertEqual(first["human_thermal"]["items"], {"01": dict(phase="on_rack"),
                                                           "other_person_01": dict(phase="supply")})
        self.assertEqual((first["requested_item"], first["occupied"]), ("other_person_02", ["03", "actor-motion/0"]))
        for seen in (first, second):
            self.assertEqual((seen["rack"], seen["plate"], seen["dose_s"], seen["t"], seen["note"]),
                             (3, "s01", "40", 10.01, "rack 01 is free"))
        for side in ("human", "robot"):
            names = SeatNames(side)
            for key in ('"01"', '"R01"', '"09"', '"R06"'):
                self.assertEqual(names.meant(names.shown(key)), key)
            self.assertNotIn("R0", names.shown(facts))
        answer = json.dumps(dict(references=["01", "other_person_02"], claims=[dict(ref="other_person_03", value="40")]))
        self.assertEqual(json.loads(SeatNames("robot").meant(answer)),
                         dict(references=["R01", "02"], claims=[dict(ref="03", value="40")]))
        self.assertEqual(json.loads(SeatNames("human").meant(answer)),
                         dict(references=["01", "R02"], claims=[dict(ref="R03", value="40")]))

    def test_an_answer_means_the_thing_he_read(self):
        import json

        from scripts.run.smores.seat import SeatClient, SeatNames

        answer = json.dumps(dict(command=dict(type="start_task", task_id="PlaceBottomCracker"), partner_message=dict(
            references=["cracker_bottom_01", "other_person_skewer_02", "human_marshmallow_01"],
            claims=[dict(kind="move_request", ref="partner", value="move"),
                    dict(kind="cannot", ref="PlaceOnRack", value="blocked_by_partner")])))
        for side, references in (("robot", ["robot_cracker_bottom_01", "human_skewer_02", "robot_marshmallow_01"]),
                                 ("human", ["cracker_bottom_01", "robot_skewer_02", "human_marshmallow_01"])):
            names = SeatNames(side)
            meant = json.loads(names.meant(answer))
            self.assertEqual(meant["partner_message"]["references"], references)
            self.assertEqual(meant["partner_message"]["claims"], [
                dict(kind="move_request", ref="robot", value="move"),
                dict(kind="cannot", ref="PlaceOnRack", value="blocked_by_robot")])
            self.assertEqual(meant["command"], dict(type="start_task", task_id="PlaceBottomCracker"))
            for name in self.ENGINE:
                self.assertNotIn("robot", names.shown(name))
                self.assertEqual(names.meant(names.shown(name)), name)
            self.assertEqual(len({names.shown(name) for name in self.ENGINE}), len(self.ENGINE))
            client = SeatClient(lambda body: dict(text=answer, answer_text=answer, new_tokens=3), names)
            raw = client(dict(user_text="x"))
            self.assertEqual(json.loads(raw["text"]), meant)
            self.assertEqual(json.loads(raw["answer_text"]), meant)
            self.assertEqual(raw["new_tokens"], 3)
        with self.assertRaises(ValueError):
            SeatNames("left")

    def test_a_second_try_and_a_speech_repair_read_in_his_names_too(self):
        """The shared core's second try sends his rejected answer and the reason inside the request; the speech
        repair sends the review's reasons ("... without a measured Robot blocker")."""
        import json

        from cooke.human import human_policy as hp

        from scripts.run.smores.seat import SeatClient, SeatNames, person_wording, worded_values

        word = lambda value: person_wording(value, hp.OTHER_PERSON, "person_1")  # noqa: E731
        names, seen = SeatNames("robot"), []

        def model(body):
            seen.append(body)
            return dict(text="{}")

        client = SeatClient(model, names, word)
        body = dict(user_text="turn", retry=dict(
            previous=json.dumps(dict(command=dict(type="start_task", task_id="PlaceBottomCracker"),
                                     references=["robot_cracker_bottom_01"])),
            error="Requested task PlaceOnRack: given up while the robot kept the way blocked; robot_skewer_01 waits."))
        client(body)
        sent = seen[-1]["retry"]
        self.assertNotIn("robot", json.dumps(sent).lower())
        self.assertIn('"cracker_bottom_01"', sent["previous"])
        self.assertEqual(sent["error"], "Requested task PlaceOnRack: given up while the other person kept the way "
                                        "blocked; human_skewer_01 waits.")
        self.assertIn("robot", body["retry"]["error"])
        client(dict(user_text="turn"))
        self.assertNotIn("retry", seen[-1])
        repair = dict(reasons=["move request without a measured Robot blocker"], draft=dict(references=["robot_chocolate_01"]),
                      snapshot=dict(facts=dict(partner_work=["human_skewer_02"])))
        text = names.shown(json.dumps(worded_values(repair, word)))
        self.assertNotIn("robot", text.lower())
        self.assertEqual(json.loads(text), dict(
            reasons=["move request without a measured blocker of the other person"], draft=dict(references=["chocolate_01"]),
            snapshot=dict(facts=dict(partner_work=["other_person_skewer_02"]))))

    def test_the_schema_the_rules_and_the_wiring(self):
        import json

        from cooke.evaluation.human_rules import with_no_assign
        from cooke.human import human_policy as hp

        from scripts.run.smores.human_speech import HumanResponseContract
        from scripts.run.smores.seat import SeatNames, person_wording, worded_values

        word = lambda value: person_wording(value, hp.OTHER_PERSON, "person_1")  # noqa: E731
        contract = HumanResponseContract()
        contract.dialogue_enabled = True
        view = contract.prepare(dict(human_coordination=dict(snapshot_id="s")), hp.schema("candidates", {"PlaceOnRack": "x"}))
        self.assertIn("robot", json.dumps(view.schema).lower())
        names = SeatNames("robot")
        schema = names.shown(json.dumps(worded_values(view.schema, word)))
        self.assertNotIn("robot", schema.lower())
        self.assertIn("other person", schema)
        context = names.shown(json.dumps(dict(view.private_context, instructions=word(view.private_context["instructions"]))))
        self.assertNotIn("robot", context.lower())
        self.assertIn("claim kind move_request, ref partner, value move", context)
        self.assertIn("blocked_by_partner", context)
        rules = names.shown(word(with_no_assign("PROMPT", True)))
        self.assertNotIn("robot", rules.lower())
        robot_rules = with_no_assign("PROMPT", True)
        closing = "This rule takes precedence over any other guidance on speech"
        self.assertEqual(robot_rules.count(closing), 1)
        self.assertEqual(rules.count(closing), 1)
        self.assertEqual(rules.count("The other person decides their own actions."),
                         robot_rules.count("The robot decides its own actions."))
        self.assertIn("Do not tell them which object to use", rules)
        self.assertEqual(rules.count("\n"), robot_rules.count("\n"))
        from tests.test_smores_shared_speech import person as configured_person

        with tempfile.TemporaryDirectory() as folder:
            runner, _ = configured_person(Path(folder), "human.yaml", side="robot",
                                          partner_noun=hp.OTHER_PERSON, actor_label="person_1")
            written = json.loads((runner.qwen.out / "response.schema.json").read_text())
            self.assertCountEqual(written["properties"]["partner_message"]["type"], ["string", "null"])
            self.assertEqual(runner.qwen.client.names.shown("robot_skewer_01"), "human_skewer_01")
        source = (ROOT / "scripts/run/smores/run.py").read_text()
        for text in ('self.seat_names = SeatNames(str(c.actor.get("side", "human")))',
                     "self.qwen.user_text = lambda observation: names.shown(named_user_text(observation))",
                     "self.qwen.client = SeatClient(self.qwen.client, names, worded)",
                     "self.qwen.prompt, static_schema = names.shown(self.qwen.prompt), names.shown(static_schema)",
                     "repair_text = names.shown(json.dumps(worded_values(model_speech_repair(request), "
                     "self.partner_wording)))"):  # fmt: skip
            self.assertIn(text, source)


if __name__ == "__main__":
    unittest.main()
