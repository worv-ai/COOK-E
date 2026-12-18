"""The evaluation's Fruit recipe (types2x2): two types x two skewers, any order on a skewer.

python -m pytest tests/test_fruit_types2x2.py -q
"""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/run"))

from cooke.tasks.fruit_skewer import profile as fp  # noqa: E402
from cooke.tasks.fruit_skewer import qwen_person as fq  # noqa: E402
from cooke.tasks.fruit_skewer import score as fs  # noqa: E402

RECIPE = ROOT / "configs/tasks/fruit-skewer/recipe.yaml"
SCRIPT = yaml.safe_load(RECIPE.read_text())
SEEDS = (7, 8, 9, 10, 11)
STRICT_WORDS = ("handle end first", "ordered sequence", "from the handle end to the tip", "handle to the tip",
                "dislike", "after the orange", "keep the order", "ordered skewer", "next_piece_by_order")  # fmt: skip
ORDERED_WORDS = STRICT_WORDS + ("handle_to_tip", "instead", "then ")


class SamplerTests(unittest.TestCase):
    def test_two_different_types_two_skewers_each_within_the_stock(self):
        fruits = set(SCRIPT["fruits"])
        for seed in SEEDS:
            p = fp.sample_types2x2(seed, SCRIPT)
            a, b = p["types"]
            self.assertEqual(len(set(a)), 3, seed)
            self.assertEqual(len(set(b)), 3, seed)
            self.assertNotEqual(set(a), set(b), seed)
            self.assertTrue(set(a) | set(b) <= fruits, seed)
            self.assertEqual(sorted(map(tuple, p["skewers"])), sorted([tuple(a)] * 2 + [tuple(b)] * 2), seed)
            self.assertTrue(all(n <= 4 for n in fp.needs(p).values()), seed)
            self.assertEqual(p["setup"], fp.SETUP_4X4)
            self.assertEqual(p["task_setup"], fp.SETUP_TYPES)
            self.assertTrue(p["any_order"])
            self.assertEqual(p["strict"], [[]] * 4)
            self.assertEqual((p["changes"], p["differs"], p["must_not"]), ([], [], []))
            fp.check_profile(p)

    def test_the_types_are_fixed_for_every_seed(self):
        """The recipe and task goal are fixed across seeds for all tasks."""
        fixed = [["strawberry", "pineapple", "orange"], ["strawberry", "kiwi", "orange"]]
        self.assertEqual(SCRIPT["types2x2"]["types"], fixed)
        draws = {seed: fp.sample_types2x2(seed, SCRIPT) for seed in SEEDS}
        for seed, p in draws.items():
            self.assertEqual(p["types"], fixed, seed)
            self.assertEqual(p["skewers"], [fixed[0], fixed[0], fixed[1], fixed[1]], seed)
            self.assertEqual(fp.sample_types2x2(seed, SCRIPT), p)
            self.assertEqual(fp.order_text_4x4(p), fp.order_text_4x4(draws[7]))
            self.assertEqual(fp.goal_4x4(p, "public-recipe"), fp.goal_4x4(draws[7], "public-recipe"))
        self.assertEqual(len({p["profile_id"] for p in draws.values()}), 1)
        self.assertEqual({p["profile_seed"] for p in draws.values()}, set(SEEDS))

    def test_a_drawn_types_recipe_still_draws_per_seed(self):
        drawn = dict(SCRIPT, types2x2=dict(SCRIPT["types2x2"], types=2))
        pairs = {json.dumps(sorted(map(sorted, fp.sample_types2x2(s, drawn)["types"]))) for s in SEEDS}
        self.assertEqual(len(pairs), len(SEEDS))

    def test_bad_fixed_types_are_refused(self):
        for types in ([["strawberry", "kiwi"], ["kiwi", "orange", "pineapple"]],
                      [["strawberry", "kiwi", "kiwi"], ["kiwi", "orange", "pineapple"]],
                      [["kiwi", "orange", "pineapple"], ["pineapple", "kiwi", "orange"]],
                      [["kiwi", "orange", "melon"], ["kiwi", "orange", "pineapple"]]):  # fmt: skip
            with self.assertRaises(ValueError):
                fp.sample_types2x2(7, dict(SCRIPT, types2x2=dict(SCRIPT["types2x2"], types=types)))

    def test_final_configs_use_the_new_recipe(self):
        for f in ("configs/tasks/fruit-skewer/task.yaml", "configs/tasks/fruit-skewer/solo.yaml",
                  "configs/tasks/fruit-skewer/pair.yaml"):  # fmt: skip
            task = yaml.safe_load((ROOT / f).read_text())["task"]
            self.assertEqual(task["recipe"], str(RECIPE.relative_to(ROOT)), f)
            self.assertNotIn("setup", task, f)


class ScorerTests(unittest.TestCase):
    def setUp(self):
        self.p = fp.sample_types2x2(7, SCRIPT)
        self.a, self.b = self.p["types"]

    def test_any_order_on_a_skewer_and_on_the_plate_passes(self):
        for pa, pb in itertools.product(itertools.permutations(self.a), itertools.permutations(self.b)):
            served = [list(pb), list(reversed(pa)), list(pa), list(reversed(pb))]
            self.assertTrue(fs.score_pattern4x4(served, self.p)["success"], served)
            self.assertTrue(fs.score(served, self.p)["exact_success"])

    def test_wrong_fruit_three_plus_one_and_extra_fail(self):
        other = next(k for k in SCRIPT["fruits"] if k not in self.a)
        wrong = [other if k == self.a[0] else k for k in self.a]
        self.assertFalse(fs.score_pattern4x4([wrong, self.a, self.b, self.b], self.p)["success"])
        if set(wrong) != set(self.b):
            self.assertEqual(fs.score_pattern4x4([wrong, self.a, self.b, self.b], self.p)["ok_skewers"], 3)
        self.assertFalse(fs.score_pattern4x4([self.a, self.a, self.a, self.b], self.p)["success"])
        self.assertFalse(fs.score_pattern4x4([self.a, self.a, self.b, self.b, self.b], self.p)["success"])
        self.assertFalse(fs.score_pattern4x4([self.a[:2], self.a, self.b, self.b], self.p)["success"])

    def test_the_state_engine_person_keeps_a_reordered_skewer(self):
        target = self.p["skewers"][0]
        self.assertEqual(fs.keep_4x4(list(reversed(target[1:])), target, []), 2)
        t, tasks = fs.person_alone_plan(fs.SkewerState.start(stock={k: 4 for k in SCRIPT["fruits"]}, free_sticks=4),
                                     self.p, fs.DEFAULT_TIMES)  # fmt: skip
        self.assertLess(t, float("inf"))
        self.assertEqual(tasks.count("ServeSkewer"), 4)


class HumanProgressTests(unittest.TestCase):
    def test_held_skewer_any_order_and_guard(self):
        p = fp.sample_types2x2(7, SCRIPT)
        a = p["types"][0]
        state = dict(stock={k: 4 for k in SCRIPT["fruits"]}, pieces={},
                     skewers={"skewer_2": dict(stack=[a[2]], served=False, where="held_person")})  # fmt: skip
        prog = fq.order_progress(p, state)
        held = prog["held_skewer"]
        self.assertIn(fp.combo_text(a), held["fruits_still_needed_by_type"])
        self.assertEqual(sorted(held["fruits_still_needed_by_type"][fp.combo_text(a)]), sorted(a[:2]))
        self.assertEqual(sorted(prog["currently_valid"]), sorted(p["people"]))
        self.assertEqual(prog["unit_semantics"], fq.TYPES_SEMANTICS)
        avail = [f"SkewerPiece_{k}_2" for k in SCRIPT["fruits"]] + ["ServeSkewer_2", "TakeOffTop_2"]
        blocked = fq.order_blocked("skewer_2", held, avail)
        need = {f for v in held["fruits_still_needed_by_type"].values() for f in v}
        for k in SCRIPT["fruits"]:
            self.assertEqual(f"SkewerPiece_{k}_2" in blocked, k not in need, k)
        self.assertIn("ServeSkewer_2", blocked)
        self.assertIn("TakeOffTop_2", blocked)
        full = fq.held_progress_types(fs.score_pattern4x4([], p), list(reversed(a)))
        self.assertEqual(full["complete_for_type"], [fp.combo_text(a)])
        self.assertNotIn("ServeSkewer_2", fq.order_blocked("skewer_2", full, ["ServeSkewer_2"]))

    def test_order_texts(self):
        p = fp.sample_types2x2(7, SCRIPT)
        text = fp.order_text_4x4(p)
        a, b = p["types"]
        self.assertEqual(
            text,
            f"4 fruit skewers of 2 types, 2 of each type: 2 skewers with {fp.type_text(a)}; "
            f"2 skewers with {fp.type_text(b)}; the fruits may go on a skewer in any order",
        )
        goal = fp.goal_4x4(p, "public-recipe")
        self.assertTrue(goal.startswith(fp.GOAL_COUNTED))
        view = fq.counted_order_view(p)
        self.assertEqual([g["count"] for g in view["skewer_types"]], [2, 2])
        self.assertEqual(view["fruit_order_on_a_skewer"], "any order")
        for t in (text, goal, json.dumps(view)):
            for w in ORDERED_WORDS + ("Mia", "Mum", "family"):
                self.assertNotIn(w, t)


PROMPTS = r"""
import json, sys
from pathlib import Path
from cooke.tasks.fruit_skewer import order_counted as oc
from cooke.tasks.fruit_skewer import live_person as shh
from cooke.tasks.fruit_skewer.profile import resolve_profile
from cooke.evaluation.human_rules import with_no_assign
from scripts.run.fruit_skewer import episode as h
profile, _ = resolve_profile(7)
goal = Path("configs/tasks/fruit-skewer/prompts/robot_goal.md").read_text().strip()
out = dict(profile=profile)
for shared in (True, False):
    out[f"system_{shared}"] = with_no_assign(shh.fruit_system_prompt(True, True, shared, "freeze", types=True), True)
out["system_old"] = shh.fruit_system_prompt(True, True, True, "freeze")
out["turn"] = oc.turn_text(" ".join(new for _, new in shh.TURN_SWAPS), types=True)
out["robot"] = h.profile_goal(goal, "public-recipe", profile)
out["robot_plain"] = h.robot_goal("public-recipe", profile)
print(json.dumps(out))
"""


class PromptTextTests(unittest.TestCase):
    """The person's prompt (system prompt and per-turn guide) and the robot's goal under the final Fruit flags."""

    @classmethod
    def setUpClass(cls):
        flags = yaml.safe_load((ROOT / "configs/tasks/fruit-skewer/collab_profile.yaml").read_text())["fruit_flags"]
        env = {k: v for k, v in os.environ.items() if not k.startswith("FRUIT_")}
        env = {**env, **{k: str(v) for k, v in flags.items()},
               "FRUIT_SCRIPT": str(RECIPE), "PYTHONPATH": f"{ROOT}:{ROOT / 'scripts/run'}"}  # fmt: skip
        env.setdefault("MUJOCO_GL", "osmesa")
        r = subprocess.run([sys.executable, "-c", PROMPTS], capture_output=True, text=True, cwd=ROOT, env=env,
                           timeout=600)  # fmt: skip
        if r.returncode != 0:
            raise AssertionError(r.stderr[-3000:])
        cls.out = json.loads(r.stdout.strip().splitlines()[-1])

    def test_human_system_prompt(self):
        a, b = self.out["profile"]["types"]
        for key in ("system_True", "system_False"):
            text = self.out[key]
            for w in STRICT_WORDS:
                self.assertNotIn(w, text, (key, w))
            self.assertIn("four fruit skewers, two of each of two types", text)
            self.assertIn("The fruits may go on a skewer in any order", text)
            self.assertIn("a skewer's three fruits may go on in any order", text)
            self.assertIn("The robot decides its own actions.", text)
        self.assertIn("handle end first", self.out["system_old"])

    def test_human_turn_guide(self):
        t = self.out["turn"]
        self.assertIn("one type of skewer -> its three fruits (in any order)", t)
        for w in STRICT_WORDS:
            self.assertNotIn(w, t)

    def test_robot_goal(self):
        a, b = self.out["profile"]["types"]
        for key in ("robot", "robot_plain"):
            g = self.out[key]
            self.assertIn(f"2 skewers with {fp.type_text(a)}; 2 skewers with {fp.type_text(b)}", g)
            self.assertIn("2 of each type", g)
            self.assertIn("any order", g)
            for w in STRICT_WORDS + ("handle_to_tip",):
                self.assertNotIn(w, g, (key, w))
        self.assertTrue(self.out["robot"].startswith("Work with the person across the table to make the four fruit skewers"))


if __name__ == "__main__":
    unittest.main()
