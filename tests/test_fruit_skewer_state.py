"""The fruit-skewer state engine on the real scene (tasks/fruit_skewer/state.py), the person-alone rule
policy's first choices (fruit_skewer.scripted_person.RulePerson) and the launcher's scene detection. The scene is loaded once
(a few seconds); no skill is played."""

import unittest

import yaml

from cooke.tasks.fruit_skewer import profile as fp

TASKS = fp.DEFAULT_SCRIPT.parent.parent
RECIPE = yaml.safe_load(fp.DEFAULT_SCRIPT.read_text())
PROFILE = fp.sample_types2x2(7, RECIPE)


def test_shipped_scenes_are_distinguishable():
    from cooke.tasks.fruit_skewer.scripted_person import is_fruit_skewer

    assert is_fruit_skewer(yaml.safe_load((TASKS / "fruit-skewer/scene.yaml").read_text()))
    assert not is_fruit_skewer(yaml.safe_load((TASKS / "sandwich/scene.yaml").read_text()))


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from scripts.run.fruit_skewer.skills_world import World
            from cooke.tasks.fruit_skewer.scripted_person import FruitSkewerPerson
        except Exception as exc:  # noqa: BLE001
            raise unittest.SkipTest(f"fruit-skewer scene not available: {exc}")
        cls.w = World(avatar=False)
        cls.w.reset()
        cls.person = FruitSkewerPerson(cls.w.model, cls.w.data, cls.w.rule, cls.w.specs, PROFILE, None, log=None)
        cls.person.update({})
        cls.state = cls.person.engine.observe()

    def test_start_scene(self):
        st = self.state
        self.assertEqual(len(st["pieces"]), 16)
        for name, p in st["pieces"].items():
            self.assertEqual(p["where"], f"bowl:{p['kind']}", name)
        for k in RECIPE["fruits"]:
            self.assertEqual(st["stock"][k], 4, k)
        self.assertEqual(st["saucer"], [])
        for name, s in st["skewers"].items():
            self.assertEqual(s["stack"], [])
            self.assertEqual((s["owner"], s["where"]), ("shared", "holder_shared"), name)
        self.assertEqual(st["person_holds"], [])

    def test_verdict_at_start(self):
        v = self.state["verdict"]
        self.assertEqual(v["headline"], 0.0)
        self.assertEqual(v["served"], 0)
        self.assertEqual(v["p"], 0.0)
        self.assertGreater(v["V"], 100.0)
        self.assertEqual(v["V"], v["V0"])
        s = self.person.engine.skewer_state()
        self.assertEqual(s.free_sticks, 8)
        self.assertIsNone(s.held)

    def test_feasible_at_start(self):
        feas = self.person.engine.feasible()
        for k in "12345678":
            self.assertIn(f"PickSkewer_{k}", feas)
            self.assertIn("do not hold", feas[f"SkewerPiece_strawberry_{k}"])
            self.assertNotIn(f"TakePieceFromSaucer_{k}", feas)
        self.assertNotIn("PutPieceOnSaucer_orange", feas)
        self.assertNotIn("TakeSkewerFromRobot", feas)
        self.assertIn("kiwi", self.person.engine.notes("SkewerPiece_kiwi_1"))

    def test_rule_policy_starts_with_a_skewer(self):
        choice = self.person.policy.next(self.state)
        self.assertTrue(choice.startswith("PickSkewer_"))
        self.assertEqual(self.person.engine.feasible()[choice], "")

    def test_record_is_json(self):
        import json

        row = self.person.engine.record()
        json.dumps(row)
        self.assertEqual(row["target"]["skewers"], PROFILE["skewers"])

    def test_launcher_detects_the_scene(self):
        test_shipped_scenes_are_distinguishable()

    def test_exact_names_not_suffixes(self):
        """'apple' is not pineapple and 'melon' is not watermelon (v2 has all four; a suffix match mixed them up)."""
        from scripts.run.fruit_skewer import robot_moves as demo
        from cooke.tasks.fruit_skewer.skills import kind_of

        self.assertEqual(kind_of("pineapple_1"), "pineapple")
        self.assertEqual(kind_of("watermelon_1"), "watermelon")
        self.assertEqual(demo.kind_of("apple_2"), "apple")
        for kind in RECIPE["fruits"]:
            self.assertEqual(demo.kind_of(demo.resolve(self.w, kind)), kind)
            self.assertEqual(self.state["pieces"][f"{kind}_1"]["where"], f"bowl:{kind}")
        self.assertEqual(sorted(self.person.engine.scene.bowl_pieces("kiwi")), [f"kiwi_{k}" for k in range(1, 5)])

    def test_bare_scenario_stem_resolves(self):
        from cooke.kitchen.scene_layout import resolve_scenario

        path = TASKS / "fruit-skewer/scene.yaml"
        self.assertEqual(resolve_scenario(str(path)), ("scene", path))
        self.assertEqual(resolve_scenario("sandwich"), ("sandwich", None))


if __name__ == "__main__":
    unittest.main()
