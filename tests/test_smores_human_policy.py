"""Human input memory, bounded preparation and opt-in speech transport, without APIs."""

import copy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from scripts.run.smores.human_prompt import interface
from scripts.run.smores.run import Episode
from cooke.runtime import talk_channel
from cooke.human import human_policy as hp
from cooke.tasks.smores.rules import GrillTaskRules, BindingUnavailable


def entry(bottom=None, chocolate=None, skewer=None, top=None):
    return dict(bottom=bottom, chocolate=chocolate, skewer=skewer, top=top)


def rules_fixture(bases=1, target=4):
    rt = SimpleNamespace(
        N=target,
        chocolate_enabled=True,
        sandwiches={i: entry(f"b{i}" if i <= bases else None) for i in range(1, target + 1)},
        data=SimpleNamespace(time=0.0),
        model=None,
        items={},
        material_used=set(),
        external_held=set(),
    )
    rt.materials = {f"c{i}": dict(kind="cracker") for i in range(12)}
    rt.materials["ch"] = dict(kind="chocolate")
    owners = {}
    rt.claims = SimpleNamespace(owners=lambda key: owners.get(key, set()))
    rt.material_accessible = lambda name: name not in rt.material_used and not rt.claims.owners("material/" + name)
    rt.attached = lambda: set().union(*(a["human"].attached for a in actors))
    rt.material_in_supply = lambda name: name not in rt.material_used
    rt.material_recovery_state = lambda name, held: ("waste", "")
    rt.material_name = lambda kind, **kwargs: next(
        (
            n
            for n, v in rt.materials.items()
            if v["kind"] == kind and rt.material_accessible(n) and n not in rt.external_held
        ),
        None,
    )
    physical = {
        i: dict(observed_binding=copy.deepcopy(e), checks=dict(bottom=True, chocolate=True, marsh=True, top=True))
        for i, e in rt.sandwiches.items()
    }
    rt.goal = lambda: dict(completed=0, slots=physical)
    rt.failed_or_underdone = lambda key: key == "failed"
    rt.assembly_slots = {i: dict(mount_xyz_m=[i, 0, 0]) for i in rt.sandwiches}
    actors = [
        dict(id=str(i), side="human" if i == 0 else "robot", current=None, human=SimpleNamespace(attached={}))
        for i in range(2)
    ]
    rt.package = dict(
        atomics=dict(atomics={t: {} for t in ("PlaceBottomCracker", "PlaceChocolate", "PlaceTopCracker")}),
        runtime=dict(durations={}, admission_s={}, policy={}),
    )
    rt.task_id = "fixture"
    rules = GrillTaskRules(rt, actors)
    return rules, physical, owners


class Preparation(unittest.TestCase):
    def test_one_ready_base_does_not_throttle_remaining_independent_work(self):
        rules, _, _ = rules_fixture()
        self.assertEqual(rules.pending_chains(), 0)
        result = rules.binding("0", "PlaceBottomCracker")
        self.assertEqual(result["plate"], 2)
        self.assertEqual(rules.binding_diagnostics[("0", "PlaceBottomCracker")]["preparation"]["bases_committed"], 1)

    def test_inflight_both_actors_and_physical_duplicate_count_once(self):
        rules, physical, _ = rules_fixture(bases=3)
        rules.actors[0]["current"] = dict(task="PlaceBottomCracker", binding=dict(plate=3, material="b3"))
        rules.actors[1]["current"] = dict(task="PlaceBottomCracker", binding=dict(plate=4, material="c0"))
        state = rules.preparation_state()
        self.assertEqual(state["bases_committed"], 4)
        with self.assertRaisesRegex(BindingUnavailable, "goal already covered"):
            rules.binding("0", "PlaceBottomCracker")
        rules.actors[1]["current"] = None
        self.assertEqual(rules.binding("0", "PlaceBottomCracker")["plate"], 4)

    def test_external_robot_cracker_reserves_possible_base_and_its_top(self):
        rules, _, _ = rules_fixture(bases=3)
        rules.runtime.external_held = {"c0"}
        state = rules.preparation_state()
        self.assertEqual((state["bases_committed"], state["tops_needed"]), (4, 4))
        with self.assertRaisesRegex(BindingUnavailable, "goal already covered"):
            rules.binding("0", "PlaceBottomCracker")

    def test_claimed_slot_and_material_and_disjoint_destination(self):
        rules, _, owners = rules_fixture()
        owners["assembly/2"] = {"actor:1"}
        owners["material/c0"] = {"actor:1"}
        result = rules.binding("0", "PlaceBottomCracker", occupied={"assembly/3"})
        self.assertEqual((result["plate"], result["material"]), (4, "c1"))
        excluded = rules.binding_diagnostics[("0", "PlaceBottomCracker")]["excluded"]
        self.assertTrue(any(e["reason"] == "assembly claimed by another actor" for e in excluded))
        self.assertTrue(any(e.get("conflicts") == ["assembly/3"] for e in excluded))

    def test_genuine_material_wait_reserves_required_tops(self):
        rules, _, _ = rules_fixture(bases=2)
        rules.runtime.material_used = {f"c{i}" for i in range(3, 12)}
        with self.assertRaisesRegex(BindingUnavailable, "needed for uncovered tops"):
            rules.binding("0", "PlaceBottomCracker")
        self.assertEqual(rules.binding("0", "PlaceChocolate")["plate"], 1)
        rules.runtime.material_used.add("ch")
        with self.assertRaisesRegex(BindingUnavailable, "no accessible unclaimed material"):
            rules.binding("0", "PlaceChocolate")

    def test_covered_supply_remains_future_top_stock(self):
        rules, _, _ = rules_fixture(bases=1)
        rules.runtime.material_accessible = lambda name: name in ("c0", "ch")
        result = rules.binding("0", "PlaceBottomCracker")
        self.assertEqual(result["material"], "c0")
        state = rules.preparation_state()
        self.assertEqual((state["free_crackers"], state["remaining_unclaimed_crackers"]), (1, 12))

    def test_completed_and_unusable_stacks_do_not_hide_recovery_demand(self):
        rules, physical, _ = rules_fixture(bases=3)
        physical[1]["observed_binding"].update(skewer="ok", top="done")
        physical[2]["observed_binding"]["skewer"] = "failed"
        physical[3]["checks"]["bottom"] = False
        state = rules.preparation_state()
        self.assertEqual(state["bases_committed"], 1)
        self.assertEqual(state["unusable_physical_bases"], ["b2", "b3"])
        self.assertEqual(state["tops_needed"], 0)
        self.assertEqual(rules.binding("0", "PlaceBottomCracker")["plate"], 4)

    def test_chocolate_inflight_goal_and_missing_prerequisite(self):
        rules, physical, _ = rules_fixture(bases=1, target=1)
        with self.assertRaisesRegex(BindingUnavailable, "assembled skewer prerequisite"):
            rules.binding("0", "PlaceTopCracker")
        rules.actors[1]["current"] = dict(task="PlaceChocolate", binding=dict(material="ch", plate=1))
        with self.assertRaisesRegex(BindingUnavailable, "chocolate goal already covered"):
            rules.binding("0", "PlaceChocolate")


class InputMemory(unittest.TestCase):
    def test_own_promise_survives_busy_continue_and_dialogue_window(self):
        talk = talk_channel.TalkChannel()
        talk.say("person", "After this cracker I will take another rod.", 0)
        for i in range(25):
            talk.say("robot", f"Update {i}", i + 1)
        rules, _, _ = rules_fixture()
        runtime = rules.runtime
        runtime.goal = lambda: dict(completed=0, satisfied=False)
        executor = SimpleNamespace(
            current=dict(task="PlaceBottomCracker"),
            human=SimpleNamespace(attached={}),
            execution_observation=lambda: dict(task="PlaceBottomCracker", phase="carrying"),
        )
        episode = SimpleNamespace(
            c=SimpleNamespace(
                executor=executor,
                runtime=runtime,
                rules=rules,
                data=runtime.data,
                agent=SimpleNamespace(candidate_details={}),
            ),
            goal="public card",
            atomic_results=[],
            human_paused=False,
            talk=talk,
            command_results=[dict(command=dict(type="continue"))],
        )
        observation = Episode.human_observation(episode, {}, [])
        self.assertNotIn("After this cracker", json.dumps(observation["recent_dialogue"]))
        self.assertEqual(observation["own_message_history"][0]["text"], "After this cracker I will take another rod.")
        text = hp.QwenHuman.user_text(
            SimpleNamespace(turns=[], dialogue_enabled=True, execution_context=interface()["execution_guidance"]),
            observation,
        )
        current = json.loads(text.split("CURRENT OBSERVATION ", 1)[1].split("\nCURRENT MEASURED FACTS", 1)[0])
        self.assertEqual(current["current_execution"]["task"], "PlaceBottomCracker")
        self.assertEqual(current["own_message_history"], observation["own_message_history"])

    def test_wait_and_future_speech_remain_model_choices_without_extra_calls(self):
        response = dict(
            goal_complete=False,
            assessment="Partner has the rod; I will check after yielding.",
            partner_work=[],
            intent="Wait for access.",
            partner_message="After this cracker I will take another rod.",
            command=dict(type="wait", task_id=None, duration_s=2),
        )
        calls = []

        def client(body):
            calls.append(body)
            return dict(answer_text=json.dumps(response))

        with tempfile.TemporaryDirectory() as folder:
            qwen = hp.QwenHuman(
                folder, "candidates", {"PlaceBottomCracker": "place"}, "public card", None, "fixture", client=client
            )
            qwen.execution_context = interface()["execution_guidance"]
            result = qwen.decide(
                dict(
                    human_engine=dict(available_tasks=["PlaceBottomCracker"]),
                    running_skill=None,
                    current_execution=None,
                ),
                [],
            )
            self.assertEqual(result["command"]["type"], "wait")
            self.assertEqual(result["partner_message"], response["partner_message"])
            self.assertEqual(len(calls), 1)
            self.assertIn("own_message_history", calls[0]["user_text"])
            self.assertNotIn("30 seconds", calls[0]["system"])


class Transport(unittest.TestCase):
    def test_historical_exclusion_first_current_and_later_exactly_once(self):
        from test_model_robot import Rig, Replies, control_for, HAVE_YAM

        if not HAVE_YAM:
            self.fail("Existing YAM assets required for transport regression")
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, ROBOT_TALK="on"):
            talk = talk_channel.channel()
            talk.say("person", "Historical previous episode", -10)
            talk.reset()
            rig = Rig("yam")
            provider = Replies([])
            control = control_for(rig, robot="yam", provider=provider, folder=folder)
            talk.say("person", "First current request", 0)
            control._start_run(0)
            first = control._observation(0)
            self.assertIn("First current request", str(first))
            self.assertNotIn("Historical previous episode", str(first))
            talk.say("person", "Later current request", 1)
            later = control._observation(1)
            self.assertIn("Later current request", str(later))
            self.assertNotIn("First current request", str(later))
            again = control._observation(2)
            self.assertNotIn("Later current request", str(again))
            control.close()
            talk.reset()


if __name__ == "__main__":
    unittest.main()
