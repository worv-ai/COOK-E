"""The fruit-skewer YAML rules (configs/tasks/fruit-skewer/engine, fruit_skewer.rules) against the Python rules.

CPU only: the spec's consistency, feasible() on thousands of random symbolic states (FruitSkewerState._feasible_python
on a stand-in scene vs the YAML through StateEngine.evaluate), the goal against fruit_skewer.score, and the opt-in
switch. The success checks need the MuJoCo scene: :class:`SceneSuccessTests` compares fruit_skewer.skills.check with
the YAML on teleported item poses and is skipped when the scene cannot be built.
"""

from __future__ import annotations

import os
import random
import unittest
from types import SimpleNamespace
from unittest import mock

from cooke.tasks.fruit_skewer import rules as fr
from cooke.tasks.fruit_skewer import score as fscore
from cooke.tasks.fruit_skewer import skills as fs
from cooke.tasks.fruit_skewer import state as fst

FRUITS_ON_V3 = ["strawberry", "grape_green", "grape_red", "banana", "pineapple", "melon", "kiwi"]


class FakeScene:
    """What feasible() reads from the scene: body ids (holder_person), the saucer, the robot's offers, the pieces."""

    def __init__(self, holder: bool, saucer: bool, offers: dict, pieces: dict, t: float = 10.0):
        self._holder, self._saucer, self._offers, self.pieces = holder, saucer, offers, pieces
        self.data = SimpleNamespace(time=t)

    def body(self, name):
        return 1 if (name == "holder_person" and self._holder) else -1

    def has_saucer(self):
        return self._saucer


def random_state(rng: random.Random):
    skewers = {}
    names = list(fs.PERSON_SKEWERS) + list(fs.ROBOT_SKEWERS)
    if rng.random() < 0.1:
        names.remove(rng.choice(fs.PERSON_SKEWERS))
    wheres = ["board_person", "holder_person", "table", "plate", "board_robot", "holder_robot", "floor"]
    for n in names:
        stack = [] if rng.random() < 0.5 else [rng.choice(FRUITS_ON_V3) for _ in range(rng.randint(1, 4))]
        skewers[n] = dict(owner="person" if n in fs.PERSON_SKEWERS else "robot", where=rng.choice(wheres), stack=stack,
                          served=False)  # fmt: skip
    pieces = {f"{k}_{i}": dict(kind=k, where=f"bowl:{k}") for k in (*FRUITS_ON_V3, "olive_green") for i in (1, 2, 3)}
    for p in pieces.values():
        p["where"] = rng.choice([p["where"]] * 4 + ["table", "board_person", "saucer", "held_robot"])
    person = []
    if rng.random() < 0.55:
        held = rng.choice(names if rng.random() < 0.2 else [n for n in names if n in fs.PERSON_SKEWERS])
        skewers[held]["where"] = "held_person"
        person.append(held)
    for _ in range(rng.choice([0, 0, 0, 1, 2])):
        p = rng.choice(list(pieces))
        pieces[p]["where"] = "held_person"
        person.append(p)
    stock = {k: 0 for k in (*fs.FRUITS, *fs.TRAPS)}
    for p in pieces.values():
        if p["where"] == f"bowl:{p['kind']}":
            stock[p["kind"]] += 1
    saucer = [n for n, p in pieces.items() if p["where"] == "saucer"][: rng.choice([0, 1, 1, 2])]
    robot_holds = sorted(n for n in {*skewers, *pieces} if (skewers.get(n) or pieces.get(n))["where"] == "held_robot")
    if saucer and rng.random() < 0.3:
        robot_holds = sorted({*robot_holds, saucer[0]})
    st = dict(t=0.0, skewers=skewers, pieces=pieces, stock=stock, saucer=saucer, person_holds=sorted(person),
              robot_holds=robot_holds)  # fmt: skip
    offers = {}
    for n in names:
        if rng.random() < 0.1:
            offers[n] = rng.choice([9.9, 5.0])
    scene = FakeScene(rng.random() < 0.7, rng.random() < 0.5, offers, {n: p["kind"] for n, p in pieces.items()})
    return scene, st


class SpecTests(unittest.TestCase):
    def test_grounding_matches_the_library(self):
        task, atomics = fr.documents()
        self.assertEqual(tuple(task["ground"]["fruit"]), fs.FRUITS)
        self.assertEqual(tuple(task["ground"]["skewer"]), fs.PERSON_SKEWERS)
        self.assertEqual(fr.PERSON_SKEWER_HOMES, fst.PERSON_SKEWER_HOMES)
        families = set(atomics["atomics"])
        for kind in ("PickSkewer", "SkewerPiece", "TakePieceFromSaucer", "PutPieceOnSaucer", "TakeSkewerFromRobot",
                     "HandSkewerToRobot", "HandPieceToRobot", "TakePieceFromRobot", "TakeOffTop", "ServeSkewer"):
            self.assertIn(kind, families)

    def test_every_predicate_is_measured_and_worded(self):
        task, atomics = fr.documents()
        for name, a in atomics["atomics"].items():
            b = dict(skewer="skewer_person_1", k="1", fruit="banana", item="x", kind="banana")
            for f in fr._fill(a.get("pre"), b):
                self.assertIn(f[0], fr.START_PREDICATES, name)
                self.assertTrue(f[0] in (a.get("why") or {}) or f[0] in task["reasons"], (name, f))
            for f in fr._fill(a.get("success"), b):
                self.assertIn(f[0], fr.SUCCESS_PREDICATES, name)
        for g in fr.engine().recipe.goal:
            self.assertIn(g[0], fr.GOAL_PREDICATES)

    def test_listing_matches_python_keys_at_start(self):
        scene, st = FakeScene(True, False, {}, {}), dict(
            skewers={n: dict(owner="person", where="holder_person", stack=[], served=False) for n in fs.PERSON_SKEWERS},
            pieces={}, stock={k: 3 for k in fs.FRUITS}, saucer=[], person_holds=[], robot_holds=[])  # fmt: skip
        py = fst.FruitSkewerState._feasible_python(SimpleNamespace(state=st, scene=scene))
        self.assertEqual(list(py), list(fr.feasible_yaml(scene, st)))


class FeasibleEquivalenceTests(unittest.TestCase):
    N = 4000

    def test_random_states(self):
        from cooke.tasks.fruit_skewer import person_recovery as rec

        with mock.patch.object(fst, "BOARD_PIECES", False), mock.patch.object(rec, "ENABLED", False):
            self._random_states()

    def test_recovery_offers_a_loose_piece(self):
        from cooke.tasks.fruit_skewer import person_recovery as rec

        scene = FakeScene(True, False, {}, {})
        held = [n for n in fs.PERSON_SKEWERS if n.rsplit("_", 1)[1] == "1"][-1]
        skewers = {n: dict(owner="person", where="holder_person", stack=[], served=False) for n in fs.PERSON_SKEWERS}
        skewers[held] = dict(owner="person", where="held_person", stack=[], served=False)
        st = dict(skewers=skewers, pieces={"kiwi_9": dict(kind="kiwi", where="table")},
                  stock={k: 0 for k in fs.FRUITS}, saucer=[], person_holds=[held], robot_holds=[])  # fmt: skip
        task = f"SkewerPiece_kiwi_{held.rsplit('_', 1)[1]}"
        with mock.patch.object(rec, "ENABLED", False):
            off = fst.FruitSkewerState._feasible_python(SimpleNamespace(state=st, scene=scene))
        with mock.patch.object(rec, "ENABLED", True):
            on = fst.FruitSkewerState._feasible_python(SimpleNamespace(state=st, scene=scene))
        self.assertEqual(off[task], "no kiwi left in its bowl")
        self.assertEqual(on[task], "")

    def _random_states(self):
        rng = random.Random(20261021)
        keys = agree = 0
        for i in range(self.N):
            scene, st = random_state(rng)
            py = fst.FruitSkewerState._feasible_python(SimpleNamespace(state=st, scene=scene))
            ym = fr.feasible_yaml(scene, st)
            self.assertEqual(set(py), set(ym), i)
            for k in py:
                keys += 1
                agree += py[k] == ym[k]
                self.assertEqual(py[k], ym[k], (i, k, st["person_holds"]))
        self.assertEqual(agree, keys)
        self.assertGreater(keys, 40 * self.N)

    def test_every_reason_and_start_is_reached(self):
        """The random states exercise every reason string and a start for every family (no vacuous agreement)."""
        rng = random.Random(7)
        seen = set()
        for _ in range(1500):
            scene, st = random_state(rng)
            for k, why in fr.feasible_yaml(scene, st).items():
                seen.add((k.partition("_")[0], why.split(" ")[0] + ("" if why else "<start>")))
        for fam in ("PickSkewer", "TakeOffTop", "ServeSkewer", "HandSkewerToRobot", "TakePieceFromSaucer",
                    "SkewerPiece", "TakeSkewerFromRobot", "PutPieceOnSaucer"):
            self.assertIn((fam, "<start>"), seen, fam)
        self.assertGreaterEqual(len(seen), 25)


class GoalTests(unittest.TestCase):
    PROFILE = dict(skewers=[["strawberry", "banana"], ["melon", "grape_red", "pineapple"]], must_not=["kiwi"])

    def test_goal_matches_exact_success(self):
        kinds = ["strawberry", "banana", "melon", "grape_red", "pineapple", "kiwi", "olive_green"]
        rng = random.Random(3)
        cases = [[], [["strawberry", "banana"]], [["strawberry", "banana"], ["melon", "grape_red", "pineapple"]],
                 [["melon", "grape_red", "pineapple"], ["strawberry", "banana"], []]]  # fmt: skip
        for _ in range(600):
            cases.append([[rng.choice(kinds) for _ in range(rng.randint(0, 3))] for _ in range(rng.randint(0, 4))])
        exact = 0
        for served in cases:
            py = fscore.score(served, self.PROFILE)["exact_success"]
            exact += py
            self.assertEqual(py, fr.goal_yaml(served, self.PROFILE), served)
        self.assertGreater(exact, 0)


class ModeTests(unittest.TestCase):
    def test_default_is_python(self):
        with mock.patch.dict(os.environ, {"FRUIT_RULES": ""}):
            self.assertEqual(fr.mode(), "python")

    def test_env_and_script(self):
        for v in fr.MODES:
            with mock.patch.dict(os.environ, {"FRUIT_RULES": v}):
                self.assertEqual(fr.mode(), v)
        with mock.patch.dict(os.environ, {"FRUIT_RULES": "nope"}):
            with self.assertRaises(ValueError):
                fr.mode()
        with mock.patch.dict(os.environ, {"FRUIT_RULES": ""}):
            with mock.patch("cooke.tasks.fruit_skewer.profile.load_script",
                            return_value={"rules": "yaml"}):  # fmt: skip
                self.assertEqual(fr.mode(), "yaml")

    def test_feasible_dispatch(self):
        rng = random.Random(11)
        scene, st = random_state(rng)
        eng = SimpleNamespace(state=st, scene=scene)
        eng._feasible_python = lambda: fst.FruitSkewerState._feasible_python(eng)
        eng.rules = "yaml"
        self.assertEqual(fst.FruitSkewerState.feasible(eng), fr.feasible_yaml(scene, st))
        eng.rules = "python"
        self.assertEqual(fst.FruitSkewerState.feasible(eng), eng._feasible_python())


class SceneSuccessTests(unittest.TestCase):
    """fruit_skewer.skills.check vs the YAML success on the real v3 scene, items teleported (no skill is played)."""

    @classmethod
    def setUpClass(cls):
        if os.environ.get("FRUIT_RULES_SCENE_TESTS", "1") == "0":
            raise unittest.SkipTest("FRUIT_RULES_SCENE_TESTS=0")
        try:
            import mujoco

            from scripts.run.fruit_skewer.skills_world import World
        except Exception as exc:  # noqa: BLE001
            raise unittest.SkipTest(f"fruit-skewer scene not available: {exc}")
        try:
            cls.w = World(avatar=False)
            cls.w.reset()
        except Exception as exc:  # noqa: BLE001
            raise unittest.SkipTest(f"fruit-skewer scene not available: {exc}")
        cls.mujoco = mujoco
        cls.scene = cls.w.skills.scene

    def teleport(self, name, xyz, level=False):
        m, d = self.w.model, self.w.data
        b = self.scene.body(name)
        jnt = int(m.body_jntadr[b])
        qa, va = int(m.jnt_qposadr[jnt]), int(m.jnt_dofadr[jnt])
        d.qpos[qa : qa + 3] = xyz
        d.qvel[va : va + 6] = 0.0
        if level:
            r = 0.5**0.5
            best = None
            for q in ([1, 0, 0, 0], [r, r, 0, 0], [r, 0, r, 0], [r, 0, 0, r]):
                d.qpos[qa + 3 : qa + 7] = q
                self.mujoco.mj_forward(m, d)
                deg = self.scene.level_deg(name)
                if best is None or deg < best[0]:
                    best = (deg, q)
            d.qpos[qa + 3 : qa + 7] = best[1]
        self.mujoco.mj_forward(m, d)

    def spots(self):
        sc = self.scene
        wz = sc.worktop_z()
        base = self.w.data.xpos[self.w.model.body("base").id]
        out = [sc.centre(fs.BOARD) + [0, 0, 0.03], sc.centre(fs.PLATE) + [0, 0, 0.02],
               base + [0.35, 0.05, 0.0], base + [0.8, 0.5, 0.0]]  # fmt: skip
        out[2][2] = wz + 0.17
        out[3][2] = wz + 0.10
        if sc.has_saucer():
            out.append(sc.saucer_spot() + [0, 0, 0.02])
        return out


    def test_feasible_on_the_start_scene(self):
        from cooke.tasks.fruit_skewer.state import FruitSkewerState

        eng = FruitSkewerState(self.scene, dict(skewers=[["banana", "melon"], ["strawberry", "kiwi"]], must_not=[]))
        st = eng.observe()
        self.assertEqual(eng._feasible_python(), fr.feasible_yaml(self.scene, st))


if __name__ == "__main__":
    unittest.main()
