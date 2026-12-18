"""Focused YAML authority, observation scope, and candidate-isolation checks."""

import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from cooke.state_engine.core.engine import StateSnapshot
from cooke.tasks.state_base import StateBase
from cooke.tasks import state_rules


class ObservedRulesTest(unittest.TestCase):
    def test_bread_preparation_survives_removal_and_staging(self):
        profile = dict(bread="brown", toast="light", cheese="swiss", fillings={"pickle": 2})
        state = dict(
            sandwich={},
            bread_states={
                "first": dict(colour="brown", toast=0, location="toaster:a", held_by=None),
                "second": dict(colour="brown", toast=0, location="toaster:b", held_by=None),
                "wrong": dict(colour="white", toast=1, location="board:human"),
            },
            toaster={"a": dict(toasting=True), "b": dict(toasting=True)},
        )
        before = state_rules.slot_steps(profile, state)
        stages = state_rules.item_progress(profile, state)["preparation"]["stages"]
        self.assertEqual(stages["loaded"]["observed"], 2)
        self.assertEqual(stages["toasted"]["observed"], 0)
        for bread in ("first", "second"):
            state["bread_states"][bread]["toast"] = 1
        self.assertEqual(state_rules.bread_progress(profile, state)["stages"]["toasted"]["observed"], 0)
        state["toaster"] = {}
        state["bread_states"]["first"].update(location="board:human")
        state["bread_states"]["second"].update(location="held:person:left", held_by=["person", "left"])
        stages = state_rules.bread_progress(profile, state)["stages"]
        self.assertEqual([stages[k]["observed"] for k in ("loaded", "toasted", "retrieved")], [2, 2, 2])
        state["bread_states"]["first"]["location"] = "table"
        self.assertEqual(state_rules.bread_progress(profile, state)["stages"], stages)
        self.assertEqual(state_rules.slot_steps(profile, state), before)
        wording = state_rules.progress_view(profile, {}, preparation=state_rules.bread_progress(profile, state))
        self.assertIn("2/2 light toasted slices ready", wording["progress"]["toast"])
        self.assertIn("assemble both prepared toasted slices in the sandwich", wording["still_needed"])
        state["bread_states"]["first"]["location"] = "fallen"
        self.assertEqual(state_rules.bread_progress(profile, state)["stages"]["toasted"]["observed"], 1)

    def test_top_transfer_exposes_contents_gate_before_start_and_while_waiting(self):
        from cooke.human.human_skills import plan_details

        engine = self.engine
        engine.profile.update(sauces=["ketchup"], fillings={"pickle": 2, "turkey": 1})
        sw = engine.state["sandwich"]
        sw["inside"] = {"swiss": 1, "turkey": 1}
        info = dict(item="top", on="bread", role="top", prepare_ahead=True)
        scene = SimpleNamespace(engine=engine)
        for pickles, sauce, complete in ((0, [], False), (1, ["ketchup"], False), (2, ["ketchup"], True)):
            with self.subTest(pickles=pickles, sauce=sauce):
                sw["inside"]["pickle"] = pickles
                sw["sauces"] = sauce
                status = engine.assembly_status()
                self.assertTrue(status["ready"])
                self.assertEqual(status["contents"]["complete"], complete)
                self.assertEqual(status["contents"]["requirements"]["fillings"]["observed"]["pickle"], pickles)
                self.assertEqual(status["contents"]["requirements"]["sauces"]["observed"], sauce)
                facts = state_rules.observed_facts(engine.profile, engine.state, engine.items)
                self.assertEqual(("contents_complete",) in facts, complete)
                phase = plan_details(scene, info, "TakeToastOut")["placement_evaluation"]
                self.assertEqual(phase["satisfied"], complete)
                self.assertEqual(("contents_complete",) in phase["missing"], not complete)

    def test_wrong_top_exposes_recovery_then_removed_bread_can_be_reloaded(self):
        state = self.engine.state
        self.engine.items += [
            dict(name="top", kind="bread", colour="brown"),
            dict(name="pickle", kind="pickle", ingredient="pickle"),
        ]
        state["where"].update(top="serving_plate", pickle="serving_plate")
        state["toast_levels"] = {"bread": 1, "top": 0}
        sw = state["sandwich"]
        sw.update(
            top="top",
            closed=True,
            bread_colours=["brown", "brown"],
            toast=["light", "none"],
            inside={"swiss": 1, "pickle": 2},
            stack=["bread", "top", "pickle"],
        )
        self.assertTrue(self.engine.start_evaluation("TakeOff_pickle", dict(item="pickle", on="board")).satisfied)
        state["where"]["pickle"] = "board:board"
        sw["stack"].remove("pickle")
        sw["inside"]["pickle"] = 1
        self.assertTrue(self.engine.start_evaluation("TakeOff_top", dict(item="top", on="board")).satisfied)
        state["where"]["top"] = "board:board"
        sw.update(top=None, closed=False, stack=["bread"], bread_colours=["brown"], toast=["light"])
        self.assertNotIn(
            ("incorrect_assembly",), state_rules.observed_facts(self.engine.profile, state, self.engine.items)
        )
        self.assertTrue(self.engine.start_evaluation("ToastBread_brown", dict(item="top", _half="a")).satisfied)

    def test_top_colour_and_toast_share_recipe_recovery_rules(self):
        sw = self.engine.state["sandwich"]
        sw.update(top="top", closed=True, inside={"swiss": 1, "pickle": 2})
        for colour, toast, incorrect in (
            ("brown", "light", False),
            ("brown", "none", True),
            ("brown", "medium", True),
            ("white", "light", True),
        ):
            with self.subTest(colour=colour, toast=toast):
                sw.update(bread_colours=["brown", colour], toast=["light", toast])
                facts = state_rules.observed_facts(self.engine.profile, self.engine.state, self.engine.items)
                self.assertEqual(("incorrect_assembly",) in facts, incorrect)

    def test_bottom_placement_uses_measured_toast_not_raw_order(self):
        self.engine.state["sandwich"] = dict(bottom=None, stack=[], inside={})
        self.engine.state["where"]["bread"] = "board:robot"
        self.engine.state["toast_levels"] = {"bread": 1}
        info = dict(item="bread", on="plate", role="bottom")
        self.assertTrue(self.engine.start_evaluation("PlaceBottomBread_brown", info).satisfied)
        self.engine.state["toast_levels"]["bread"] = 0
        self.assertFalse(self.engine.start_evaluation("PlaceBottomBread_brown", info).satisfied)
        self.engine.profile["toast"] = "none"
        self.assertTrue(self.engine.start_evaluation("PlaceBottomBread_brown", info).satisfied)

    def test_close_accepts_matching_toast_and_rejects_wrong_or_unknown_toast(self):
        self.engine.items.append(dict(name="top", kind="bread", colour="brown"))
        self.engine.state["where"]["top"] = "table"
        self.engine.state["sandwich"]["inside"] = {"swiss": 1, "pickle": 2}
        self.engine.state["toast_levels"] = {"bread": 1, "top": 1}
        info = dict(item="top", on="bread")
        self.assertTrue(self.engine.start_evaluation("CloseSandwich_brown", info).satisfied)
        for level in (0, 2, None):
            with self.subTest(level=level):
                self.engine.state["toast_levels"]["top"] = level
                result = self.engine.start_evaluation("CloseSandwich_brown", info)
                self.assertFalse(result.satisfied)
                self.assertIn(("toast", "top", "light"), result.missing)
        self.engine.profile["toast"] = "none"
        self.engine.state["sandwich"]["toast"] = ["none"]
        self.engine.state["toast_levels"] = {"bread": 0, "top": 0}
        self.assertTrue(self.engine.start_evaluation("CloseSandwich_brown", info).satisfied)

    def setUp(self):
        self.engine = object.__new__(StateBase)
        self.engine.profile = dict(bread="brown", toast="light", cheese="swiss", sauces=[], fillings={"pickle": 2})
        self.engine.items = [dict(name="bread", kind="bread", colour="brown")]
        self.engine.containers = {}
        self.engine.state = dict(
            t=1.0,
            holders={},
            where={"bread": "toaster:a"},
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
            steps={"served": {"now": False, "done_at": None}},
        )
        self.engine.ever_on = set()

    def test_temporary_placement_needs_released_settled_support(self):
        state = self.engine.state
        state["where"]["bread"] = "board:board"
        state["settled_supports"] = {}
        info = dict(item="bread", on="board")
        self.assertFalse(self.engine.task_evaluation("PutDownHeld", info).satisfied)
        state["settled_supports"]["bread"] = ["board"]
        self.assertTrue(self.engine.task_evaluation("PutDownHeld", info).satisfied)
        state["holders"]["bread"] = ["person", "left"]
        self.assertFalse(self.engine.task_evaluation("PutDownHeld", info).satisfied)

    def test_park_obstruction_requires_selected_physical_support(self):
        self.engine.items.append(dict(name="loose_board", kind="support", ingredient="board"))
        state = self.engine.state
        state["where"]["loose_board"] = "table"
        state["settled_supports"] = {"loose_board": ["other_board"]}
        info = dict(item="loose_board", on="table")
        self.assertFalse(self.engine.task_evaluation("ParkObject", info).satisfied)
        state["settled_supports"]["loose_board"] = ["table"]
        self.assertTrue(self.engine.task_evaluation("ParkObject", info).satisfied)
        state["holders"]["loose_board"] = ["person", "left"]
        self.assertFalse(self.engine.task_evaluation("ParkObject", info).satisfied)

    def test_park_on_board_uses_container_label(self):
        self.engine.containers = {"board": [dict(name="board_body", label="human_board")]}
        state = self.engine.state
        state["settled_supports"] = {"bread": ["human_board"]}
        self.assertTrue(self.engine.task_evaluation("ParkObject", dict(item="bread", on="board_body")).satisfied)
        self.assertFalse(self.engine.task_evaluation("ParkObject", dict(item="bread", on="table")).satisfied)

    def test_item_progress_tracks_quantity_loss_and_keeps_scoring_slots(self):
        profile = {**self.engine.profile, "fillings": {"pickle": 2, "turkey": 1}}
        state = self.engine.state
        state["sandwich"]["inside"] = {"swiss": 1, "pickle": 1, "turkey": 1}
        original = copy.deepcopy(state)
        detail = state_rules.item_progress(profile, state)
        self.assertTrue(detail["steps"]["pickle_1"]["done"])
        self.assertFalse(detail["steps"]["pickle_2"]["done"])
        self.assertTrue(detail["steps"]["turkey_1"]["done"])
        self.assertTrue(detail["steps"]["cheese"]["done"])
        self.assertNotIn("served", detail["steps"])
        self.assertFalse(detail["finalization"]["served"])
        self.assertFalse(state_rules.slot_steps(profile, state)["fillings"]["done"])
        self.assertEqual(state, original)
        state["sandwich"]["inside"]["pickle"] = 2
        self.assertTrue(state_rules.item_progress(profile, state)["steps"]["pickle_2"]["done"])
        self.assertTrue(state_rules.slot_steps(profile, state)["fillings"]["done"])
        state["sandwich"]["inside"]["pickle"] = 1
        self.assertFalse(state_rules.item_progress(profile, state)["steps"]["pickle_2"]["done"])
        state["sandwich"]["inside"]["pickle"] = 3
        self.assertEqual(state_rules.item_progress(profile, state)["quantities"]["pickle"]["excess"], 1)
        self.assertFalse(state_rules.slot_steps(profile, state)["fillings"]["done"])

    def test_yaml_success_edit_changes_task_result(self):
        self.assertTrue(self.engine.task_evaluation("ToastBread_brown", {"item": "bread"}).satisfied)
        documents = copy.deepcopy(state_rules.task_documents())
        documents[1]["atomics"]["ToastBread"]["success"].append("reviewed_marker")
        with patch.object(state_rules, "task_documents", return_value=documents):
            result = self.engine.task_evaluation("ToastBread_brown", {"item": "bread"})
        self.assertFalse(result.satisfied)
        self.assertIn(("reviewed_marker",), result.missing)

    def test_cached_snapshot_keeps_observation_time_after_physics_advances(self):
        self.engine.model = SimpleNamespace(opt=SimpleNamespace(timestep=0.002))
        self.engine.data = SimpleNamespace(time=9.0)
        self.engine.state.update(t=1.234567, tick=617)
        snapshot = self.engine.snapshot()
        self.assertEqual(snapshot.observed["t"], 1.234567)
        self.assertEqual(snapshot.snapshot_id, "live:617")
        self.engine.data.time = 12.0
        self.assertEqual(self.engine.snapshot(), snapshot)
        del self.engine.state["tick"]
        self.assertEqual(self.engine.snapshot().snapshot_id, "live:617")

    def test_quantity_queries_and_facts_follow_yaml_planning_counts(self):
        self.engine.items.append(dict(name="top", kind="bread", colour="brown"))
        self.engine.state["sandwich"]["stack"].append("top")
        self.engine.state["sandwich"]["inside"]["swiss"] = 1
        profile, state, items = self.engine.profile, self.engine.state, self.engine.items
        self.assertEqual(state_rules.remaining_quantity(profile, state, items, "ToastBread_brown"), 0)
        self.assertEqual(state_rules.remaining_quantity(profile, state, items, "PlaceCheese_swiss"), 0)
        documents = copy.deepcopy(state_rules.task_documents())
        documents[0]["slots"]["bread"]["goal_count"] = 3
        documents[0]["slots"]["cheese"]["planning_count"] = 2
        with patch.object(state_rules, "task_documents", return_value=documents):
            self.assertEqual(state_rules.remaining_quantity(profile, state, items, "ToastBread_brown"), 1)
            self.assertEqual(state_rules.remaining_quantity(profile, state, items, "PlaceCheese_swiss"), 1)
            facts = state_rules.observed_facts(profile, state, items)
            self.assertIn(("needs_bread_loading",), facts)
            self.assertIn(("needs", "swiss"), facts)
            self.assertTrue(state_rules.slot_rules(profile, state)["cheese"][2])

    def test_start_checks_actual_binding_reservations_and_quantity(self):
        self.engine.items.append(dict(name="cheese", kind="cheese", ingredient="swiss"))
        self.engine.state["where"]["cheese"] = "table"
        task, info = "PlaceCheese_swiss", dict(item="cheese", on="bread", execution_id="exec", attempt_id="try")
        snapshot = self.engine.snapshot()
        accepted = self.engine.start_evaluation(task, info, snapshot)
        self.assertTrue(accepted.satisfied)
        self.assertEqual(accepted.execution_id, "exec")
        self.assertEqual(accepted.attempt_id, "try")
        self.assertFalse(self.engine.start_evaluation(task, dict(info, on="old_bottom"), snapshot).satisfied)
        self.assertFalse(self.engine.start_evaluation(task, info, snapshot, occupied={"cheese"}).satisfied)
        self.assertFalse(self.engine.start_evaluation(task, info, snapshot, committed={task: 1}).satisfied)
        self.engine.state["holders"]["cheese"] = ["peer", "left"]
        self.assertFalse(self.engine.start_evaluation(task, info).satisfied)
        self.engine.state["holders"].clear()
        self.engine.state["sandwich"]["stack"].append("cheese")
        self.engine.state["sandwich"]["inside"]["swiss"] = 1
        self.assertIn(("not_satisfied", task), self.engine.start_evaluation(task, info).missing)

    def test_plate_only_ingredients_do_not_block_missing_recipe_quantity(self):
        self.engine.items += [
            dict(name="cheese", kind="cheese", ingredient="swiss"),
            dict(name="spare", kind="cheese", ingredient="swiss"),
            dict(name="pickle1", kind="filling", ingredient="pickle"),
            dict(name="pickle2", kind="filling", ingredient="pickle"),
        ]
        self.engine.state["where"].update(cheese="serving_plate", spare="bowl:swiss", pickle1="serving_plate")
        profile, state, items = self.engine.profile, self.engine.state, self.engine.items
        self.assertEqual(state["sandwich"]["inside"], {})
        self.assertEqual(state_rules.remaining_quantity(profile, state, items, "PlaceCheese_swiss"), 1)
        self.assertEqual(state_rules.remaining_quantity(profile, state, items, "PlaceFilling_pickle"), 2)
        self.assertFalse(self.engine.task_evaluation("PlaceCheese_swiss", dict(item="cheese", on="bread")).satisfied)
        self.assertFalse(state_rules.slot_rules(profile, state)["cheese"][2])
        self.assertNotIn(("contents_complete",), state_rules.observed_facts(profile, state, items))
        self.assertTrue(self.engine.start_evaluation("PlaceCheese_swiss", dict(item="spare", on="bread")).satisfied)
        state["sandwich"].update(stack=["bread", "cheese", "pickle1"], inside={"swiss": 1, "pickle": 1})
        self.assertEqual(state_rules.remaining_quantity(profile, state, items, "PlaceCheese_swiss"), 0)
        self.assertEqual(state_rules.remaining_quantity(profile, state, items, "PlaceFilling_pickle"), 1)
        state["where"]["pickle2"] = "serving_plate"
        self.assertEqual(state_rules.remaining_quantity(profile, state, items, "PlaceFilling_pickle"), 1)
        state["sandwich"].update(stack=["bread"], inside={})
        state["where"]["cheese"] = "table"
        self.assertEqual(state_rules.remaining_quantity(profile, state, items, "PlaceCheese_swiss"), 1)

    def test_start_uses_supplied_snapshot_and_missing_holder_evidence_is_unknown(self):
        self.engine.items.append(dict(name="cheese", kind="cheese", ingredient="swiss"))
        self.engine.state["where"]["cheese"] = "table"
        info = dict(item="cheese", on="bread")
        snapshot = self.engine.snapshot()
        self.engine.state["sandwich"]["bottom"] = "changed_after_snapshot"
        self.assertTrue(self.engine.start_evaluation("PlaceCheese_swiss", info, snapshot).satisfied)
        self.assertFalse(self.engine.start_evaluation("PlaceCheese_swiss", info).satisfied)
        state = copy.deepcopy(snapshot.observed)
        del state["holders"]
        unknown = StateSnapshot(state, "live")
        self.assertIsNone(self.engine.start_evaluation("PlaceCheese_swiss", info, unknown).satisfied)

    def test_loading_guard_only_blocks_same_half_lever(self):
        self.engine.state["toaster"] = {"toaster/a": {"slices": ["bread"]}}
        self.engine.state["toast_levels"] = {"bread": 0}
        task, info = "PressToasterLever", {"heater": "toaster/a", "half": "a"}
        self.assertTrue(self.engine.start_evaluation(task, info).satisfied)
        same_half = state_rules.loading_resources(task, "toaster/a", {"toaster/a"})
        self.assertEqual(same_half, {"toaster/toaster/a"})
        self.assertFalse(self.engine.start_evaluation(task, info, occupied=same_half).satisfied)
        self.assertEqual(state_rules.loading_resources(task, "toaster/b", {"toaster/a"}), set())
        self.assertEqual(state_rules.loading_resources("TakeToastOut", "a", {"a"}), set())
        self.assertEqual(state_rules.loading_resources("ToastBread_brown", "a", {"a"}), set())

    def test_separate_toasters_have_independent_ready_and_loading_resources(self):
        self.engine.state["toaster"] = {
            "left": {"slices": ["bread"]},
            "right": {"slices": ["top"]},
        }
        self.engine.state["toast_levels"] = {"bread": 0, "top": 0}
        occupied = state_rules.loading_resources("PressToasterLever", "left", {"left"})
        self.assertFalse(
            self.engine.start_evaluation("PressToasterLever", {"heater": "left"}, occupied=occupied).satisfied
        )
        self.assertTrue(
            self.engine.start_evaluation("PressToasterLever", {"heater": "right"}, occupied=occupied).satisfied
        )
        self.engine.state["toaster"]["right"]["slices"] = []
        self.assertFalse(self.engine.start_evaluation("PressToasterLever", {"heater": "right"}).satisfied)

    def test_initial_preparation_starts_and_heating_lever_is_a_noop(self):
        self.engine.items.append(dict(name="cheese", kind="cheese", ingredient="swiss"))
        self.engine.state.update(
            holders={},
            where={"bread": "table", "cheese": "table"},
            toast_levels={"bread": 0},
            toaster={},
            sandwich=dict(
                bottom=None,
                top=None,
                closed=False,
                stack=[],
                bread_colours=[],
                toast=[],
                inside={},
                sauces=[],
                layers=[],
            ),
        )
        self.assertTrue(self.engine.start_evaluation("ToastBread_brown", {"item": "bread", "_half": "a"}).satisfied)
        self.assertTrue(
            self.engine.start_evaluation(
                "PlaceCheese_swiss", {"item": "cheese", "on": None, "prepare_ahead": True}
            ).satisfied
        )
        self.engine.state["where"]["bread"] = "toaster:a"
        self.engine.state["toaster"] = {"toaster/a": {"slices": ["bread"], "toasting": False}}
        self.assertTrue(self.engine.start_evaluation("PressToasterLever", {"heater": "toaster/a"}).satisfied)
        self.engine.state["toaster"]["toaster/a"]["toasting"] = True
        result = self.engine.start_evaluation("PressToasterLever", {"heater": "toaster/a"})
        self.assertFalse(result.satisfied)
        self.assertIn(("not_satisfied", "PressToasterLever"), result.missing)

    def test_served_history_does_not_prove_current_goal_or_progress(self):
        sandwich = self.engine.state["sandwich"]
        sandwich.update(
            top="top",
            closed=True,
            bread_colours=["brown", "brown"],
            toast=["light", "light"],
            inside={"swiss": 1, "pickle": 2},
        )
        served = self.engine.state["steps"]["served"]
        served.update(now=True, done_at=0.5)
        self.assertTrue(self.engine.goal().satisfied)
        self.assertTrue(state_rules.slot_steps(self.engine.profile, self.engine.state)["served"]["done"])
        served["now"] = False
        self.assertFalse(self.engine.goal().satisfied)
        self.assertFalse(state_rules.slot_steps(self.engine.profile, self.engine.state)["served"]["done"])
        self.assertEqual(served["done_at"], 0.5)

    def test_yaml_goal_edit_changes_goal_result(self):
        sw = self.engine.state["sandwich"]
        sw.update(
            top="top",
            closed=True,
            bread_colours=["brown", "brown"],
            toast=["light", "light"],
            inside={"swiss": 2, "pickle": 2},
        )
        self.engine.state["steps"]["served"].update(now=True, done_at=0.0)
        self.assertTrue(self.engine.goal().satisfied)
        documents = copy.deepcopy(state_rules.task_documents())
        documents[0]["goal"].append("reviewed_goal")
        with patch.object(state_rules, "task_documents", return_value=documents):
            self.assertFalse(self.engine.goal().satisfied)

    def test_missing_observation_and_unbound_candidate_are_unknown(self):
        del self.engine.state["holders"]
        self.assertIsNone(self.engine.task_evaluation("ToastBread_brown", {"item": "bread"}).satisfied)
        self.assertIsNone(
            self.engine.task_evaluation("ToastBread_brown", {"item": "bread"}, scope="candidate").satisfied
        )
        self.assertIsNone(self.engine.task_evaluation("HandToRobot_bread", {"item": "bread"}).satisfied)

    def test_v8_pickled_counts_override_presence_and_explicit_pickled_is_wanted(self):
        from cooke.tasks.sandwich.state import StateEngine

        engine = object.__new__(StateEngine)
        engine.__dict__.update(copy.deepcopy(self.engine.__dict__))
        engine.items.append(dict(name="pickle", kind="filling", ingredient="pickle"))
        engine.state["sandwich"]["stack"].append("pickle")
        engine.profile["fillings_scoring"] = "presence"
        engine.state["sandwich"]["inside"]["pickle"] = 3
        self.assertFalse(engine.task_evaluation("PlaceFilling_pickle", {"item": "pickle"}).satisfied)
        engine.profile["fillings"] = {}
        engine.profile["pickled"] = "pickle"
        self.assertTrue(engine.task_evaluation("PlaceFilling_pickle", {"item": "pickle"}).satisfied)

    def test_candidate_never_falls_back_to_live_state(self):
        live = copy.deepcopy(self.engine.state)
        candidate = copy.deepcopy(live)
        candidate["where"]["bread"] = "table"
        snapshot = StateSnapshot(candidate, "candidate")
        result = self.engine.task_evaluation(
            "ToastBread_brown", {"item": "bread"}, scope="candidate", snapshot=snapshot
        )
        self.assertFalse(result.satisfied)
        self.assertEqual(result.scope, "candidate")
        self.assertEqual(self.engine.state, live)

    def test_frozen_candidate_model_keeps_known_toast_and_isolates_live_data(self):
        live_model = SimpleNamespace(opt=SimpleNamespace(timestep=0.01), toast="none")
        frozen_model = SimpleNamespace(opt=SimpleNamespace(timestep=0.01), toast="light")
        self.engine.model = live_model
        self.engine.data = SimpleNamespace(qpos=np.array([0.0]), qvel=np.array([0.0]), time=1.0)
        initial = copy.deepcopy(self.engine.state)

        def observed(candidate):
            result = copy.deepcopy(initial)
            result["t"] = float(candidate.data.time)
            result["tick"] = round(result["t"] / candidate.model.opt.timestep)
            result["sandwich"]["toast"] = [candidate.model.toast]
            result["toast_levels"] = {"bread": state_rules.TOAST_NAMES.index(candidate.model.toast)}
            return result

        def data(model):
            return SimpleNamespace(qpos=np.zeros(1), qvel=np.zeros(1), time=0.0)

        with (
            patch("mujoco.MjModel.from_binary_path", return_value=frozen_model),
            patch("mujoco.MjData", side_effect=data),
            patch("mujoco.mj_copyData"),
            patch("mujoco.mj_forward"),
            patch.object(StateBase, "observe", observed),
        ):
            snapshot = self.engine.candidate_snapshot([2.0], 2.0, model_path="scene.mjb")
        result = self.engine.task_evaluation(
            "TakeToastOut", {"item": "bread", "on": "plate"}, scope="candidate", snapshot=snapshot
        )
        self.assertTrue(result.satisfied)
        self.assertEqual(snapshot.snapshot_id, "candidate:200")
        self.assertEqual(self.engine.model.toast, "none")
        self.assertEqual(self.engine.data.qpos[0], 0.0)
        self.assertEqual(self.engine.state, initial)


class WorkSurfaceTest(unittest.TestCase):
    def surface(self, rectangles):
        import mujoco

        geoms = "".join(
            f'<geom type="box" pos="{(x0+x1)/2} {(y0+y1)/2} -.025" ' f'size="{(x1-x0)/2} {(y1-y0)/2} .025"/>'
            for x0, y0, x1, y1 in rectangles
        )
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body name="table">' + geoms + "</body>"
            '<body name="plate" pos=".5 .05 .02"><freejoint/>'
            '<geom type="box" size=".03 .03 .01"/></body></worldbody></mujoco>'
        )
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        engine = object.__new__(StateBase)
        engine.model, engine.worktop = model, 0.0
        engine.serving_plate = dict(body=model.body("plate").id)
        return engine._work_surface(data)

    def test_connected_table_sections_form_full_rectangle(self):
        surface = self.surface([(0.2, -0.7, 1.3, -0.2), (0.2, -0.2, 1.3, 0.3), (0.2, 0.3, 1.3, 0.7)])
        self.assertEqual(len(surface["geoms"]), 3)
        np.testing.assert_allclose(surface["low"][:2], [0.2, -0.7])
        np.testing.assert_allclose(surface["high"][:2], [1.3, 0.7])
        self.assertEqual(surface["gaps"], [])

    def test_concavity_is_not_invented_support_and_disconnected_part_is_excluded(self):
        surface = self.surface([(0, 0, 1, 2), (1, 0, 2, 1), (3, 0, 4, 1)])
        self.assertEqual(len(surface["geoms"]), 2)
        np.testing.assert_allclose(surface["high"][:2], [2, 2])
        self.assertEqual(len(surface["gaps"]), 1)
        np.testing.assert_allclose(surface["gaps"][0]["low"], [1, 1])
        np.testing.assert_allclose(surface["gaps"][0]["high"], [2, 2])


if __name__ == "__main__":
    unittest.main()
