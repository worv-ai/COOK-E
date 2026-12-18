import copy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
from cooke.state_engine.core.engine import StateEngine
from cooke.state_engine.core.policy import BaselineBranchPolicy, Preferences
from cooke.state_engine.execution.schedulers import assign_idle_agents
from cooke.tasks.sandwich.state import recipe_view


class PhysicalSchedulingTest(unittest.TestCase):
    def setUp(self):
        self.profile = dict(
            bread="brown", toast="light", cheese="swiss", sauces=["ketchup"], fillings={"pickle": 2, "turkey": 1}
        )
        self.items = {n: dict(kind="bread", colour="brown") for n in ["bottom", "top"]}
        self.state = dict(sandwich={}, toast_levels={"bottom": 0, "top": 0}, toaster={})

    def assign(self, plans, occupied=None):
        recipe, facts = recipe_view(self.profile, self.state, self.items, plans)
        chosen, _ = assign_idle_agents(
            StateEngine(recipe),
            BaselineBranchPolicy(recipe),
            recipe,
            facts,
            list(plans),
            set(),
            set(occupied or []),
            Preferences(),
        )
        return {a: recipe.task(t).skill for a, t in chosen.items()}

    def test_measured_duration_changes_selection_not_conditions(self):
        plans = {
            "0": {
                "ToastBread_brown": dict(item="top", heater="toaster/a"),
                "PlaceCheese_swiss": dict(item="cheese", on="bottom"),
                "TakeToastOut": dict(item="bottom", on="plate", role="bottom"),
            }
        }
        original, facts = recipe_view(self.profile, self.state, self.items, plans)
        measured, measured_facts = recipe_view(
            self.profile,
            self.state,
            self.items,
            plans,
            task_times={"ToastBread_brown": 10.19, "PlaceCheese_swiss": 15.0, "TakeToastOut:bottom": 7.18},
        )
        choices = ["0:ToastBread_brown", "0:PlaceCheese_swiss"]
        self.assertEqual(BaselineBranchPolicy(original).select("0", choices), choices[0])
        self.assertEqual(BaselineBranchPolicy(measured).select("0", choices), choices[1])
        self.assertEqual(measured.task("0:TakeToastOut").duration, 7.18)
        self.assertEqual(facts, measured_facts)
        for tid in original.tasks:
            before, after = original.task(tid), measured.task(tid)
            self.assertEqual(
                (before.pre, before.success, before.resources), (after.pre, after.success, after.resources)
            )

    def test_actual_toast_not_skill_success(self):
        plans = {"0": {"TakeToastOut": dict(item="bottom", on="plate", heater="toaster/a")}}
        self.assertEqual(self.assign(plans), {})
        self.state["toast_levels"]["bottom"] = 1
        self.assertEqual(self.assign(plans), {"0": "TakeToastOut"})

    def test_two_people_assigned_parallel_independent_work(self):
        self.state["sandwich"] = dict(
            bottom="bottom", stack=["bottom"], bread_colours=["brown"], toast=["light"], sauces=["ketchup"], inside={}
        )
        plans = {
            str(i): {
                "PlaceCheese_swiss": dict(item="cheese", on="bottom"),
                "ToastBread_brown": dict(item="top", heater="toaster/a"),
            }
            for i in (0, 1)
        }
        got = self.assign(plans)
        self.assertEqual(set(got.values()), {"ToastBread_brown", "PlaceCheese_swiss"})
        self.assertEqual(len(got), 2)

    def test_same_object_never_double_assigned(self):
        plans = {str(i): {"ToastBread_brown": dict(item="top", heater="toaster/a")} for i in (0, 1)}
        self.assertEqual(len(self.assign(plans)), 1)
        self.assertEqual(self.assign(plans, ["top"]), {})

    def test_separate_bread_and_slots_can_start_together(self):
        plans = {
            "0": {"ToastBread_brown": dict(item="bottom", slot={"centre": [0, 0]}, heater="toaster/a")},
            "1": {"ToastBread_brown": dict(item="top", slot={"centre": [0, 0.05]}, heater="toaster/a")},
        }
        self.assertEqual(len(self.assign(plans)), 2)
        plans["1"]["ToastBread_brown"]["slot"] = {"centre": [0, 0]}
        self.assertEqual(len(self.assign(plans)), 1)

    def test_pick_can_overlap_sauce_before_sauce_complete(self):
        self.state["sandwich"] = dict(bottom="bottom", bread_colours=["brown"], toast=["light"], inside={}, sauces=[])
        plans = {
            "0": {"SqueezeSauce_ketchup": dict(item="bottle", on="bottom")},
            "1": {"PlaceCheese_swiss": dict(item="cheese", on="bottom", defer_destination=True)},
        }
        self.assertEqual(len(self.assign(plans)), 2)
        plans["1"]["PlaceCheese_swiss"]["placing"] = True
        self.assertEqual(len(self.assign(plans)), 1)

    def test_prepare_ingredient_while_bread_not_ready(self):
        plans = {
            "0": {"ToastBread_brown": dict(item="bottom", slot={"centre": [0, 0]}, heater="toaster/a")},
            "1": {"PlaceCheese_swiss": dict(item="cheese", on=None, defer_destination=True, prepare_ahead=True)},
        }
        self.assertEqual(len(self.assign(plans)), 2)

    def test_raw_wrong_bottom_recovery_not_assembly(self):
        self.state["sandwich"] = dict(bottom="bottom", bread_colours=["brown"], toast=["none"])
        plans = {"0": {"TakeOff_bottom": dict(item="bottom"), "PlaceCheese_swiss": dict(item="c", on="bottom")}}
        self.assertEqual(self.assign(plans), {"0": "TakeOff_bottom"})

    def test_closing_requires_measured_contents(self):
        sw = dict(bottom="bottom", bread_colours=["brown"], toast=["light"], inside={}, sauces=["ketchup"])
        self.state["sandwich"] = sw
        self.state["toast_levels"]["top"] = 1
        plans = {"0": {"TakeToastOut": dict(item="top", on="bottom", heater="toaster/a")}}
        self.assertEqual(self.assign(plans), {})
        sw["inside"] = {"swiss": 1, "pickle": 2, "turkey": 1}
        self.assertEqual(self.assign(plans), {"0": "TakeToastOut"})

    def test_cheese_presence_matches_engine_not_extra_exact_count(self):
        self.state["sandwich"] = dict(
            bottom="bottom",
            bread_colours=["brown"],
            toast=["light"],
            inside={"swiss": 2, "pickle": 2, "turkey": 1},
            sauces=["ketchup"],
        )
        self.state["toast_levels"]["top"] = 1
        plans = {"0": {"TakeToastOut": dict(item="top", on="bottom", heater="toaster/a")}}
        self.assertEqual(self.assign(plans), {"0": "TakeToastOut"})

    def test_each_half_can_heat_one_slice(self):
        self.state["toaster"] = {"toaster/a": {"slices": ["bottom"]}}
        plans = {"0": {"PressToasterLever": dict(heater="toaster/a", half="a")}}
        self.assertEqual(self.assign(plans), {"0": "PressToasterLever"})
        self.state["toaster"]["toaster/a"]["slices"].append("top")
        self.assertEqual(self.assign(plans), {"0": "PressToasterLever"})


class AdmissionConsistencyTest(unittest.TestCase):
    """Candidate queries and live starts consume the same observations/rules."""

    def setUp(self):
        from cooke.tasks.state_base import StateBase
        from cooke.human import human_skills

        self.engine = object.__new__(StateBase)
        self.engine.profile = dict(
            bread="brown", toast="light", cheese="swiss", sauces=["ketchup"], fillings={"pickle": 2}
        )
        self.engine.items = [
            dict(name="bread", kind="bread", colour="brown"),
            dict(name="top", kind="bread", colour="brown"),
            dict(name="cheese", kind="cheese", ingredient="swiss"),
            dict(name="bottle", kind="sauce", ingredient="ketchup"),
        ]
        self.engine.containers, self.engine.ever_on = {}, set()
        self.engine.state = dict(
            t=1.0,
            holders={},
            where=dict(bread="serving_plate", top="table", cheese="table", bottle="table"),
            toast_levels=dict(bread=1, top=0),
            toaster={},
            cut={},
            sandwich=dict(
                bottom="bread",
                top=None,
                closed=False,
                stack=["bread"],
                bread_colours=["brown"],
                toast=["light"],
                inside={},
                sauces=[],
                layers=[],
            ),
            steps={"served": dict(now=False, done_at=None)},
        )
        self.engine.observe = Mock(return_value=self.engine.state)
        self.plans = {
            "SqueezeSauce_ketchup": dict(item="bottle", on="bread"),
            "PlaceCheese_swiss": dict(item="cheese", on="bread", defer_destination=True),
            "ToastBread_brown": dict(item="top", slot={"centre": [0.0, 0.05]}),
        }
        self.sk = NS(
            person_half=lambda scene: scene.half,
            heater_key=lambda scene: "toaster/" + scene.half,
            SkillError=human_skills.SkillError,
            plan=lambda task, scene, human: ([], copy.deepcopy(self.plans[task])),
        )

    def executor(self, label="person", plans=None):
        return NS(
            model=None,
            engine=self.engine,
            tasks=plans or self.plans,
            scene=NS(half="a", actor_label=label, items={x["name"]: x for x in self.engine.items}),
            human=NS(grab_points={}, group={}),
            current=None,
            pending_pnp_fallback=None,
            running=lambda: False,
        )

    def query(self, skills, peers=(), select=False):
        from cooke.human.human_schedule import schedule

        with (
            patch(
                "cooke.human.human_skills.heater_key",
                side_effect=lambda scene: "toaster/" + scene.half,
            ),
            patch(
                "cooke.human.human_skills.plan_details",
                side_effect=lambda scene, info, task, phases=(): info,
            ),
        ):
            return schedule([(None, x, {}) for x in (skills, *peers)], self.engine.profile, self.sk, select=select)

    def test_ready_work_precedes_transfer_waiting_for_partner(self):
        self.engine.state["toast_levels"]["top"] = 1
        self.engine.state["where"]["top"] = "toaster:a"
        self.plans = {
            "TakeToastOut": dict(
                item="top",
                on="bread",
                role="top",
                prepare_ahead=True,
                defer_destination=True,
                wait_for=[("contents_complete",)],
            ),
            "SqueezeSauce_ketchup": dict(item="bottle", on="bread"),
        }
        skills, peer = self.executor(), self.executor("person_b")
        peer.current = dict(task="PlaceCheese_swiss", info=dict(item="cheese", on="bread", defer_destination=True))
        peer.running = lambda: True
        commands, blocked, trace = self.query(skills, [peer], select=True)
        self.assertEqual(blocked["0"]["TakeToastOut"], "")
        self.assertEqual(commands["0"]["task_id"], "SqueezeSauce_ketchup")
        self.assertEqual(trace["display"]["0"]["waiting_for"]["0:TakeToastOut"], [("contents_complete",)])
        from cooke.human.human_schedule import pending_dependencies

        facts = set(map(tuple, trace["facts"]))
        self.assertEqual(pending_dependencies(self.plans["TakeToastOut"], facts), {("contents_complete",)})
        self.assertFalse(pending_dependencies(self.plans["SqueezeSauce_ketchup"], facts))
        self.assertFalse(pending_dependencies(self.plans["TakeToastOut"], facts | {("contents_complete",)}))
        del self.plans["SqueezeSauce_ketchup"]
        commands, _, _ = self.query(skills, [peer], select=True)
        self.assertEqual(commands["0"]["task_id"], "TakeToastOut")

    def test_busy_actors_still_report_current_dependencies(self):
        skills, peer = self.executor(), self.executor("person_b")
        for actor in (skills, peer):
            actor.current = dict(task="PlaceCheese_swiss", info=dict(item="cheese", on="bread"))
            actor.running = lambda: True
        commands, _, trace = self.query(skills, [peer], select=True)
        self.assertEqual(commands, {})
        self.assertIn(("assembly_open",), trace["facts"])

    def test_same_state_same_admission_for_all_bound_candidates(self):
        from cooke.human.human_agent import HumanAgent

        original = copy.deepcopy(self.engine.state)
        for variant in ("released", "robot_held", "own_held", "missing_holders", "complete", "peer_occupied"):
            with self.subTest(variant=variant):
                self.engine.state = copy.deepcopy(original)
                if variant in ("robot_held", "own_held"):
                    self.engine.state["holders"]["bottle"] = ["robot" if variant == "robot_held" else "person", "right"]
                if variant == "missing_holders":
                    del self.engine.state["holders"]
                if variant == "complete":
                    self.engine.state["sandwich"].update(sauces=["ketchup"], inside={"swiss": 1})
                skills = self.executor()
                peers = []
                if variant == "peer_occupied":
                    peer = self.executor("person_b")
                    peer.current = dict(task="SqueezeSauce_ketchup", info=self.plans["SqueezeSauce_ketchup"])
                    peer.running = lambda: True
                    peers.append(peer)
                _, blocked, _ = self.query(skills, peers)
                agent = HumanAgent(skills, self.engine.profile, scheduler="greedy")
                for task, info in self.plans.items():
                    with patch(
                        "cooke.human.human_skills.heater_key", return_value="toaster/a"
                    ):
                        actual = agent._start_check({}, task, copy.deepcopy(info)) or ""
                    self.assertEqual(blocked["0"][task], actual, task)
                if variant == "released":
                    self.assertEqual(blocked["0"]["SqueezeSauce_ketchup"], "")
                if variant == "robot_held":
                    self.assertIn("released", blocked["0"]["SqueezeSauce_ketchup"])

    def test_own_pending_recovery_remains_eligible_but_peer_cannot_take_it(self):
        skills, peer = self.executor(), self.executor("person_b")
        skills.pending_pnp_fallback = ("SqueezeSauce_ketchup", self.plans["SqueezeSauce_ketchup"])
        skills.pending_plan = Mock(side_effect=lambda: (copy.deepcopy(skills.pending_pnp_fallback[1]), None))
        peer.pending_plan = Mock(side_effect=lambda: (copy.deepcopy(peer.pending_pnp_fallback[1]), None))
        _, blocked, _ = self.query(skills, [peer])
        self.assertEqual(blocked["0"]["SqueezeSauce_ketchup"], "")
        self.assertIn("available", blocked["1"]["SqueezeSauce_ketchup"])
        peer.pending_pnp_fallback = skills.pending_pnp_fallback
        _, blocked, _ = self.query(skills, [peer])
        self.assertIn("available", blocked["0"]["SqueezeSauce_ketchup"])

    def test_pending_candidate_uses_the_fallback_binding_and_current_destination(self):
        skills = self.executor()
        skills.pending_pnp_fallback = ("SqueezeSauce_ketchup", dict(item="bottle", on="old_bread"))
        skills.pending_plan = Mock(return_value=(dict(item="bottle", on="bread"), None))
        self.plans["SqueezeSauce_ketchup"]["item"] = "another_bottle"
        _, blocked, trace = self.query(skills)
        self.assertEqual(blocked["0"]["SqueezeSauce_ketchup"], "")
        shown = trace["candidate_details"]["0"]["SqueezeSauce_ketchup"]
        self.assertEqual((shown["item"], shown["on"]), ("bottle", "bread"))
        skills.pending_plan.return_value = (None, "PnP fallback needs a current assembly support")
        _, blocked, _ = self.query(skills)
        self.assertIn("current assembly support", blocked["0"]["SqueezeSauce_ketchup"])

    def test_changing_holder_after_observation_is_rechecked_at_start(self):
        from cooke.human.human_agent import HumanAgent

        skills = self.executor()
        _, blocked, _ = self.query(skills)
        self.assertEqual(blocked["0"]["SqueezeSauce_ketchup"], "")
        self.engine.state["holders"]["bottle"] = ["robot", "right"]
        with patch("cooke.human.human_skills.heater_key", return_value="toaster/a"):
            reason = HumanAgent(skills, self.engine.profile)._start_check(
                {}, "SqueezeSauce_ketchup", dict(item="bottle", on="bread")
            )
        self.assertIn("released", reason)


if __name__ == "__main__":
    unittest.main()


class ExceptionTriggerTest(unittest.TestCase):
    def test_physical_pop_start_and_end_are_distinguished(self):
        from types import SimpleNamespace
        from cooke.tasks.sandwich.state import StateEngine

        engine = object.__new__(StateEngine)
        group = SimpleNamespace(toasting=False, popping=0.0, timer=0.0)
        fixture = SimpleNamespace(groups=[group], _ratio=lambda g: 0.0, TOAST_SECONDS=10.0, POP_SECONDS=0.5)
        engine._toaster_rules = [("toaster", fixture)]
        engine._toaster_popped = {}
        engine.items, engine.breads = [], []
        self.assertTrue(engine._toaster_state({})["toaster"]["popping"])
        group.popping = None
        state = engine._toaster_state({})["toaster"]
        self.assertFalse(state["popping"])
        self.assertTrue(state["popped"])

    def test_normal_work_and_heating_do_not_call_qwen(self):
        from cooke.human.human_schedule import state_exceptions

        self.assertEqual(state_exceptions({}, set(), set(), {"0": "work"}, [])[0], [])
        self.assertEqual(state_exceptions({"toaster": {"a": {"toasting": True}}}, set(), set(), {}, [])[0], [])
        self.assertEqual(state_exceptions({"toaster": {"a": {"popping": True}}}, set(), set(), {}, [])[0], [])
        self.assertTrue(
            state_exceptions({"toaster": {"a": {"popping": False, "popped": True}}}, set(), set(), {}, [])[0]
        )
        self.assertEqual(state_exceptions({}, set(), set(), {}, ["1"])[0], [])

    def test_deadlock_and_lost_completion_are_exceptions(self):
        from cooke.human.human_schedule import state_exceptions

        self.assertTrue(state_exceptions({}, set(), set(), {}, [])[0])
        self.assertTrue(state_exceptions({"steps": {"toast": {"now": False}}}, {"toast"}, set(), {"0": "work"}, [])[0])

    def test_incorrect_assembly_is_exception(self):
        from cooke.human.human_schedule import state_exceptions

        self.assertTrue(state_exceptions({}, set(), {("incorrect_assembly",)}, {"0": "repair"}, [])[0])
