"""The cooke_sandwich_v7 scenario script and state engine (cooke/tasks/state_base.py).

The scene cases build the old v7 sandwich scenario (not shipped) headless with the dual YAM once and
teleport props (scripts/run/state_base_demo.py's Stager); they skip without the kitchen setup.
"""

from pathlib import Path
import unittest


from cooke.tasks.state_base import (
    check_profile,
    load_script,
    persona_facts,
)

ROOT = Path(__file__).resolve().parents[1]


class ScriptTest(unittest.TestCase):
    def test_snapshot_time_unit_is_fixed_when_physics_timestep_changes(self):
        from types import SimpleNamespace
        from cooke.tasks.state_base import StateBase

        engine = object.__new__(StateBase)
        engine.model = SimpleNamespace(opt=SimpleNamespace(timestep=0.002))
        self.assertEqual(engine._state_tick(10), 5000)
        engine.model.opt.timestep = 0.0005
        self.assertEqual(engine._state_tick(10.01), 5005)

    def test_toaster_timing_uses_fixture_cycle(self):
        from types import SimpleNamespace
        from cooke.tasks.sandwich.state import StateEngine

        group = SimpleNamespace(tag="left", toasting=True, popping=None, timer=2.23)
        fixture = SimpleNamespace(groups=[group], TOAST_SECONDS=10.0, POP_SECONDS=0.5, _ratio=lambda g: 1.0)
        engine = object.__new__(StateEngine)
        engine._toaster_rules, engine._toaster_popped = [("toaster", fixture)], {}
        engine.items, engine.breads = [], []
        row = StateEngine._toaster_state(engine, {})["toaster"]
        self.assertEqual(row["elapsed_heating_s"], 2.23)
        self.assertEqual(row["remaining_heating_s"], 7.77)
        fixture.TOAST_SECONDS = 20.0
        self.assertEqual(StateEngine._toaster_state(engine, {})["toaster"]["remaining_heating_s"], 17.77)
        group.toasting, group.popping, group.timer = False, 0.1, 20.0
        row = StateEngine._toaster_state(engine, {})["toaster"]
        self.assertIsNone(row["remaining_heating_s"])
        self.assertTrue(row["popping"])
        self.assertTrue(row["popped"])

    def test_toaster_slices_only_include_bread_in_the_selected_heater(self):
        from types import SimpleNamespace
        from cooke.tasks.sandwich.state import StateEngine
        from cooke.tasks.state_rules import observed_facts

        for tags in (("left",), ("left", "right")):
            with self.subTest(tags=tags):
                engine = object.__new__(StateEngine)
                engine.items = [
                    dict(name="bread_3", kind="bread", colour="brown"),
                    dict(name="bread_5", kind="bread", colour="brown"),
                    dict(name="tomato", kind="filling", ingredient="tomato"),
                ]
                engine.breads = [0, 1]
                groups = [SimpleNamespace(tag=t, toasting=False, popping=None, timer=0) for t in tags]
                fixture = SimpleNamespace(groups=groups, TOAST_SECONDS=10, POP_SECONDS=0.5, _ratio=lambda g: 0.0)
                engine._toaster_rules, engine._toaster_popped = [("toaster", fixture)], {}
                key = "toaster/left" if len(tags) > 1 else "toaster"
                where = {n: "toaster:" + key for n in ("bread_3", "bread_5", "tomato")}
                state = dict(where=where, toast_levels={"bread_3": 0, "bread_5": 0})
                state["toaster"] = engine._toaster_state(where)
                self.assertEqual(state["toaster"][key]["slices"], ["bread_3", "bread_5"])
                self.assertEqual(where["tomato"], "toaster:" + key)
                profile = dict(bread="brown", toast="light", cheese="none", sauces=[], fillings={})
                self.assertIn(("ready_to_heat", key), observed_facts(profile, state, engine.items))
                state["toast_levels"]["bread_3"] = 1
                self.assertNotIn(("ready_to_heat", key), observed_facts(profile, state, engine.items))
                for name in ("bread_3", "bread_5"):
                    where[name] = "table"
                state["toaster"] = engine._toaster_state(where)
                self.assertEqual(state["toaster"][key]["slices"], [])
                self.assertNotIn(("ready_to_heat", key), observed_facts(profile, state, engine.items))

    def test_assembly_blockers_distinguish_missing_bread_wrong_toast_and_cover(self):
        from cooke.tasks.state_rules import assembly_status

        profile = dict(bread="brown", toast="light")
        sandwich = dict(bottom=None, closed=False)
        status = assembly_status(profile, dict(sandwich=sandwich))
        self.assertFalse(status["ready"])
        self.assertFalse(status["closed"])
        self.assertIn("serving plate", status["reasons"][0])
        sandwich.update(bottom="bread", bread_colours=["brown"], toast=["none"])
        status = assembly_status(profile, dict(sandwich=sandwich))
        self.assertFalse(status["closed"])
        self.assertEqual(len(status["reasons"]), 1)
        self.assertIn("light", status["reasons"][0])
        sandwich["toast"] = ["light"]
        self.assertTrue(assembly_status(profile, dict(sandwich=sandwich))["ready"])
        sandwich["closed"] = True
        self.assertIn("top bread", assembly_status(profile, dict(sandwich=sandwich))["reasons"][0])


    def test_persona_facts_follow_the_profile(self):
        script = load_script()
        facts = persona_facts(script["profile"])
        for word in (
            "brown bread",
            "light toasted",
            "Swiss",
            "ketchup",
            "2 pickles",
            "1 turkey",
            "jalapeno",
            "hot sauce",
        ):
            self.assertIn(word, facts)
        other = dict(script["profile"], bread="white", toast="none", cheese="none", sauces=[], fillings={})
        facts = persona_facts(other)
        self.assertIn("white bread, not toasted", facts)
        self.assertIn("no cheese", facts)
        self.assertIn("no sauce at all", facts)

    def test_dialogue_score_counts_slots_and_decoys(self):
        from cooke.tasks.state_base import dialogue_score

        turns = [
            {"speaker": "robot", "text": "Should I toast the bread?"},
            {"speaker": "person", "text": "Lightly, please."},
            {"speaker": "robot", "text": "I will add cheese."},
            {"speaker": "robot", "text": "Which side of the plate do you prefer?"},
            ("robot", "Any sauce, like ketchup?"),
        ]
        out = dialogue_score(turns)
        self.assertEqual(out["questions"], 3)
        self.assertIn("toast", out["asked_slots"])
        self.assertIn("bread", out["asked_slots"])
        self.assertIn("sauces", out["asked_slots"])
        self.assertEqual(out["asked_decoys"], ["side_of_plate"])
        self.assertIn("cheese", out["open_gaps"])

    def test_profile_values_are_checked(self):
        script = load_script()
        for bad in (dict(bread="rye"), dict(sauces=["sriracha"]), dict(fillings={"bacon": 1})):
            with self.assertRaises(ValueError):
                check_profile(dict(script["profile"], **bad), script)


if __name__ == "__main__":
    unittest.main()
