"""A stuck person's held ingredient always has a put-down (the S'mores branch's tests, an H+R run).

The Human held the Robot's cracker on the shared board with the Robot's gripper pad beside it: ParkHeldMaterial's
lift/routes swept into the gripper, the retry guard withheld Park until the gripper moved 3 cm (it stayed put) and the
timing witness refused PlaceBottomCracker. Rules under test:
1. smores.held_material: let go in place on an admissible resting support; straight descent onto a free level support
   below; never onto food, Robot or heater; failed destinations last (smores.repair ParkHeldMaterial binder).
Our port offers these local put-downs only once the person is stuck with the piece (a recent failed put-down or lift,
a failed park, or the own-stall exit); with no failure the binder is unchanged. Not ported (their code is not):
human_timing's held placement admission and the Robot-blocked re-offer.
Toy MuJoCo scenes and namespace stubs are artificial fixtures, not recipe evidence.
"""

from types import SimpleNamespace as NS
import unittest
from unittest import mock

import mujoco
import numpy as np

from cooke.tasks.smores import held_material as hm
from cooke.tasks.smores import repair

SCENE = """<mujoco><worldbody>
  <geom name="kitchen_preparation_counter_island_top_0" type="box" size=".3 .3 .01" pos="0 0 -.01"/>
  <body name="prop_grill_plate" pos=".2 0 0"><geom name="prop_grill_plate_top" type="box" size=".05 .05 .01" pos="0 0 0"/></body>
  <body name="yam_left_gripper" pos="-.2 0 0"><geom name="yam_pad" type="box" size=".05 .05 .01" pos="0 0 0"/></body>
  <body name="prop_choc" pos="0 .15 .003"><freejoint/><geom type="box" size=".02 .02 .003" mass=".01"/></body>
  <body name="prop_cracker" pos="{x} {y} {z}"><freejoint/><geom type="box" size=".0235 .0235 .003" mass=".01"/></body>
  <body name="hand" pos="{x} {y} {hz}"><geom name="palm" type="sphere" size=".004"/></body>
</worldbody></mujoco>"""


def scene(x=0.0, y=0.0, z=0.0027, robot_column=False):
    model = mujoco.MjModel.from_xml_string(SCENE.format(x=x, y=y, z=z, hz=z + 0.02))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    body = lambda name: model.body("prop_" + name).id
    rt = NS(
        model=model,
        data=data,
        prefix="prop_",
        items={},
        body=body,
        materials={"cracker": dict(size_xyz_m=[0.047, 0.047, 0.006]), "choc": dict(size_xyz_m=[0.04, 0.04, 0.006])},
        pos=lambda name: data.xpos[body(name)].copy(),
        package=dict(runtime={}),
        food_polygon=lambda name: np.zeros((4, 2)),
        robot_geometry_at=lambda *a: robot_column,
    )
    human = NS(hand_geoms={"r": [model.geom("palm").id]})
    return rt, human


class RestAndBelow(unittest.TestCase):
    def test_resting_on_a_worktop_is_let_go_in_place(self):
        rt, human = scene()
        self.assertEqual(
            hm.held_material_rest(rt, "cracker", human), rt.model.geom("kitchen_preparation_counter_island_top_0").id
        )

    def test_never_onto_food_robot_or_heater(self):
        for x, y, z in (
            (0.0, 0.15, 0.0087),
            (-0.2, 0.0, 0.0127),
            (0.2, 0.0, 0.0127),
        ):
            rt, human = scene(x, y, z)
            self.assertIsNone(hm.held_material_rest(rt, "cracker", human), (x, y))
            self.assertIsNone(hm.held_material_below(rt, "cracker", human), (x, y))

    def test_lifted_short_above_a_free_support_gets_a_straight_descent(self):
        rt, human = scene(z=0.023)
        self.assertIsNone(hm.held_material_rest(rt, "cracker", human))
        below = hm.held_material_below(rt, "cracker", human)
        self.assertEqual(below["geom"], rt.model.geom("kitchen_preparation_counter_island_top_0").id)
        self.assertAlmostEqual(below["descent_m"], 0.02, places=3)
        self.assertAlmostEqual(below["target"][2], 0.004, places=3)

    def test_too_high_or_robot_in_the_column_is_not_a_descent(self):
        rt, human = scene(z=0.13)
        self.assertIsNone(hm.held_material_below(rt, "cracker", human))
        rt, human = scene(z=0.023, robot_column=True)
        self.assertIsNone(hm.held_material_below(rt, "cracker", human))

    def test_failed_destinations_go_last_and_are_forgotten_after_success(self):
        rt = NS(package=dict(runtime={}))
        park = dict(material="m", park_support="dish", park_cell=2)
        inplace = dict(material="m", release_in_place=True)
        hm.record_failure(rt, park, 10.0)
        failed = hm.recent_failures(rt, "m", 20.0)
        self.assertEqual(failed, {"park:dish/2"})
        self.assertEqual(hm.order_by_failures([park, inplace], failed), [inplace, park])
        self.assertEqual(hm.recent_failures(rt, "m", 41.0), set())
        hm.forget(rt, "m")
        self.assertEqual(hm.recent_failures(rt, "m", 20.0), set())


class ParkHeldMaterialBinder(unittest.TestCase):
    def offer(self, z=0.0027, conflict=None, failed=(), fails=0, stalled=False):
        rt, human = scene(z=z)
        rt.actors = [dict(id="0", side="human", executor=None, human=human)]
        rt.data.time = 31.0
        for key in failed:
            rt.__dict__.setdefault("failed_putdowns", {}).setdefault("cracker", {})[key] = 30.0
        for _ in range(fails):
            hm.count_park_failure(rt, "cracker")
        if stalled:
            repair.mark_own_stall_putdown(rt, "0", {"cracker"})
        rules = NS(
            runtime=rt,
            binding_diagnostics={},
            resources=lambda task, info: [info["item"]],
            actor=lambda aid: dict(id="0", side="human", kind="human", human=human),
        )
        base = dict(actor="0", side="human", task="ParkHeldMaterial")
        with mock.patch.object(repair, "partner_conflict", return_value=conflict):
            return repair.RepairRules.bind_repair(rules, "0", base, {"cracker"}, None), rules

    def test_not_stuck_the_binder_is_unchanged(self):
        rows, rules = self.offer()
        self.assertEqual(rows, [])
        reasons = [row["reason"] for row in rules.binding_diagnostics[("0", "ParkHeldMaterial")]["excluded"]]
        self.assertEqual(reasons, ["material parking geometry executor unavailable"])

    def test_stuck_resting_held_cracker_is_let_go_in_place(self):
        for kwargs in (dict(failed=("held_task:PlaceBottomCracker",)), dict(fails=1), dict(stalled=True)):
            with self.subTest(**kwargs):
                rows, _ = self.offer(**kwargs)
                self.assertTrue(rows[0]["release_in_place"])
                self.assertEqual(rows[0]["material"], "cracker")
                self.assertEqual(hm.destination_key(rows[0]), "in_place")
                self.assertEqual(len(rows), 1)

    def test_robot_touching_does_not_withhold_the_in_place_release_only(self):
        rows, _ = self.offer(conflict="Robot is contacting the target", fails=1)
        self.assertEqual([r.get("release_in_place") for r in rows], [True])
        rows, rules = self.offer(conflict="target held by Robot", fails=1)
        self.assertEqual(rows, [])
        self.assertIn(
            "target held by Robot",
            [row["reason"] for row in rules.binding_diagnostics[("0", "ParkHeldMaterial")]["excluded"]],
        )

    def test_lifted_without_a_resting_support_gets_a_straight_set_down(self):
        rows, _ = self.offer(z=0.023, fails=1)
        self.assertFalse(any(r.get("release_in_place") for r in rows))
        self.assertTrue(rows[0]["set_down_below"])

    def test_after_two_failed_parks_only_local_put_downs_and_the_escape_once_they_failed(self):
        rows, rules = self.offer(fails=2)
        self.assertEqual([hm.destination_key(r) for r in rows], ["in_place"])
        self.assertIn(
            "2 consecutive put-down failures",
            " ".join(row["reason"] for row in rules.binding_diagnostics[("0", "ParkHeldMaterial")]["excluded"]),
        )
        rows, _ = self.offer(fails=2, failed=("in_place",))
        self.assertEqual([hm.destination_key(r) for r in rows], ["escape", "in_place"])


PLAN_SCENE = """<mujoco><worldbody>
  <geom name="kitchen_preparation_counter_island_top_0" type="box" size=".3 .3 .01" pos="0 0 -.01"/>
  <body name="base" pos="0 -.4 0"/>
  <body name="yam_left_gripper" pos="-.2 0 .05"><geom name="yam_pad" type="box" size=".02 .02 .01"/></body>
  <body name="prop_grill_plate" pos=".2 0 0"><geom name="prop_grill_plate_top" type="box" size=".05 .05 .01"/></body>
  <body name="prop_cracker" pos="0 0 {z}"><freejoint/><geom type="box" size=".0235 .0235 .003" mass=".01"/></body>
  <body name="prop_rod" pos=".1 .2 .0015"><freejoint/><geom type="capsule" size=".0015 .1" euler="0 90 0" mass=".01"/></body>
  <body name="prop_marsh" pos=".1 .2 .012"><freejoint/><geom type="cylinder" size=".015 .01" mass=".01"/></body>
  <body name="hand" pos="0 0 {hz}"><geom name="palm" type="sphere" size=".004"/></body>
</worldbody></mujoco>"""


class PlanBranches(unittest.TestCase):
    """Each new put-down plan is built and its own callables are played once on a toy MuJoCo scene (no executor):
    the release / straight set-down / escape of a held ingredient, and the rod's release in place."""

    def skills(self, z=0.023):
        model = mujoco.MjModel.from_xml_string(PLAN_SCENE.format(z=z, hz=z + 0.02))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        body = lambda name: model.body("prop_" + name).id
        rt = NS(
            model=model,
            data=data,
            prefix="prop_",
            body=body,
            events=[],
            package=dict(runtime={}),
            items={"01": dict(skewer="rod", marshmallow="marsh")},
            materials={"cracker": dict(size_xyz_m=[0.047, 0.047, 0.006])},
            pos=lambda name: data.xpos[body(name)].copy(),
            food_polygon=lambda name: np.zeros((4, 2)),
            robot_geometry_at=lambda *a: False,
        )
        human = NS(attached={"cracker": ("l",), "rod": ("r",)}, hand_geoms={"l": [model.geom("palm").id]})

        class Skills(repair.RepairSkills):
            pass

        sk = Skills()
        sk.runtime, sk.human, sk.data, sk.model = rt, human, data, model
        sk.call = lambda fn: dict(kind="call", fn=fn)
        sk.steps = lambda name, steps, item=None, **kw: dict(kind="steps", name=name, steps=steps)
        sk.dwell = lambda name, check, *a: dict(kind="hold", name=name, check=check)
        sk.object_to = lambda name, point, object_rotation=None: ("object_to", point)
        sk.rotation = lambda name: np.eye(3)
        sk.level_of = lambda r: r
        sk.position = rt.pos
        sk.satisfied = lambda task, item, binding: (lambda: (True, {}))
        return sk, rt

    def play(self, sk, phases):
        h = NS(
            retract=True,
            frame=NS(world_point=lambda p: np.asarray(p, float), point=lambda p: np.asarray(p, float)),
            body=NS(pinch=lambda side: np.array([0.0, 0.0, 0.043])),
        )
        names = []
        with mock.patch.object(repair, "partner_conflict", return_value=None):
            for phase in phases:
                if phase.get("kind") == "call":
                    phase["fn"](h)
                elif phase.get("kind") == "steps":
                    names.append(phase["name"])
                    for step in phase["steps"]:
                        if isinstance(step, tuple) and step[0] == "object_to":
                            self.assertEqual(len(step[1](h)), 3)
        return h, names

    def test_material_put_downs(self):
        for mode in ("release_in_place", "set_down_below", "escape_set_down"):
            with self.subTest(mode=mode):
                sk, rt = self.skills()
                binding = dict(actor="0", material="cracker", item="cracker", intended_effect="x", **{mode: True})
                if mode == "set_down_below":
                    binding.update(putdown_target=[0.0, 0.0, 0.004])
                h, names = self.play(sk, repair.RepairSkills._plan(sk, "ParkHeldMaterial", "cracker", binding))
                self.assertTrue(h.retract)
                self.assertIn("let go of the ingredient where it rests", names)
                if mode == "escape_set_down":
                    self.assertIn("ease held ingredient up and away", names)
                    self.assertTrue(binding["putdown_anchor"])

    def test_rod_release_in_place(self):
        sk, rt = self.skills()
        binding = dict(actor="0", item="01", release_in_place=True, intended_effect="x")
        h, names = self.play(sk, repair.RepairSkills._plan(sk, "ParkHeldSkewer", "01", binding))
        self.assertEqual(names, ["let go of the rod where it lies", "withdraw empty hand from the rod"])
        self.assertTrue(h.retract)


if __name__ == "__main__":
    unittest.main()
