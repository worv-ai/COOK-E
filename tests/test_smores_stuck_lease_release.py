"""S4 (an H-R run, Argon latency-free talk): the person took the robot's top cracker off its stack (it lay on the
robot's chocolate) as a bottom cracker; every PlaceBottomCracker / ParkHeldMaterial then failed at once with "Human
recovery contact lease expired before separation" (57 times, 93-222 s) and the hold ladder refused to let it go over
the shared board. Rules under test:
1. smores.runtime.material_name: a piece out of its supply that lies on other food is never a Human's source
   (material_on_food, native contacts); supply pieces and Robot callers are unchanged.
2. run.Episode.lease_release_step: after 2 such failures with the same piece in hand the hand opens where it is.
Toy MuJoCo scenes and namespace stubs are artificial fixtures, not recipe evidence.
"""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import test_smores_human_timing as base  # noqa: E402  (the AST-loaded run.Episode)
from cooke.tasks.smores.runtime import GrillRuntime  # noqa: E402

SCENE = """<mujoco><worldbody>
  <geom name="counter" type="box" size=".3 .3 .01" pos="0 0 -.01"/>
  <body name="choc" pos="0 0 .003"><freejoint/><geom type="box" size=".02 .02 .003" mass=".01"/></body>
  <body name="on_stack" pos="0 0 .0089"><freejoint/><geom type="box" size=".0235 .0235 .003" mass=".01"/></body>
  <body name="loose" pos=".15 0 .0029"><freejoint/><geom type="box" size=".0235 .0235 .003" mass=".01"/></body>
</worldbody></mujoco>"""


def runtime():
    model = mujoco.MjModel.from_xml_string(SCENE)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    rt = NS(model=model, data=data, items={}, body=lambda name: model.body(name).id,
            pos=lambda name: data.xpos[model.body(name).id].copy(),
            materials={"choc": dict(kind="chocolate", size_xyz_m=[.04, .04, .006]),
                       "on_stack": dict(kind="cracker", source_side="robot", size_xyz_m=[.047, .047, .006]),
                       "loose": dict(kind="cracker", source_side="robot", size_xyz_m=[.047, .047, .006])})
    rt.material_on_food = lambda name: GrillRuntime.material_on_food(rt, name)
    rt.material_accessible = lambda name, attached=None: True
    rt.partner_supply_withheld = lambda name, side: False
    rt.material_in_supply = lambda name: False
    return rt


class StackedSource(unittest.TestCase):
    def test_a_piece_on_food_is_detected_from_native_contacts(self):
        rt = runtime()
        self.assertTrue(rt.material_on_food("on_stack"))
        self.assertFalse(rt.material_on_food("loose"))
        self.assertFalse(rt.material_on_food("choc"))

    def test_a_human_never_takes_a_stacked_piece_out_of_its_supply(self):
        rt = runtime()
        self.assertEqual(GrillRuntime.material_name(rt, "cracker", side="human"), "on_stack")
        self.assertEqual(GrillRuntime.material_name(rt, "cracker", side="human", human_proxy=True), "loose")
        rt.material_in_supply = lambda name: True
        rt.speed = lambda name: 0.
        rt.package = dict(runtime={})
        self.assertEqual(GrillRuntime.material_name(rt, "cracker", side="human", human_proxy=True), "on_stack")


class LeaseRelease(unittest.TestCase):
    def episode(self):
        base.namespace["LEASE_FAILURES_BEFORE_RELEASE"] = 2
        e = base.Episode.__new__(base.Episode)
        released, woken = [], []
        human = NS(attached={"robot_cracker_top_01": ("l",)})
        executor = NS(current=None, human=human,
                      release_in_place=lambda text, any_support=False: released.append((text, any_support)) or None)
        e.c = NS(executor=executor, runtime=NS(events=[], materials={"robot_cracker_top_01": {}},
                                               pos=lambda name: np.array([.65, -.11, .005])))
        e.wake_person = lambda now, text: woken.append(now)
        return e, human, released, woken

    def test_two_lease_failures_with_the_same_piece_open_the_hand_where_it_is(self):
        e, human, released, woken = self.episode()
        failed = dict(result="Human recovery contact lease expired before separation: recovery pair did not separate")
        self.assertIsNone(e.lease_release_step(dict(task="PlaceBottomCracker"), failed, 93.1))
        self.assertEqual(released, [])
        e.lease_release_step(dict(task="ParkHeldMaterial"), failed, 93.2)
        self.assertEqual(len(released), 1)
        self.assertTrue(released[0][1])
        self.assertEqual(woken, [93.2])
        self.assertEqual(e.c.runtime.events[-1]["kind"], "human_lease_release")
        self.assertEqual(e.c.runtime.lift_refused_poses, {"robot_cracker_top_01": [.65, -.11, .005]})

    def test_other_failures_or_another_piece_do_not_count(self):
        e, human, released, _ = self.episode()
        failed = dict(result="Human recovery contact lease expired before separation")
        e.lease_release_step(dict(task="PlaceBottomCracker"), dict(result="carry ingredient: held clip intersects"), 60.)
        e.lease_release_step(dict(task="PlaceBottomCracker"), failed, 61.)
        human.attached = {"cracker_bottom_02": ("l",)}
        e.lease_release_step(dict(task="PlaceBottomCracker"), failed, 62.)
        self.assertEqual(released, [])


if __name__ == "__main__":
    unittest.main()
