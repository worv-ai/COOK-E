"""Native support/pose fixtures, with explicitly authored thermal-session inputs.

These small bodies test recognition, not a cooking rollout. Real heat/fall
integration is separately exercised by test_smores_thermal_native.py.
"""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cooke.evaluation.stability import PoseWindow
from cooke.tasks.smores.common import ClaimManager, HeatSessionTracker
from cooke.tasks.smores.task import FlatRuntime, FlatSupport
from cooke.tasks.smores.free_board import polygon_overlap


def fixture(positions=((.021, .027, .63),), target=1, partial=0, board=(.5, .3)):
    bodies, welds, excludes, materials, items = [], [], [], {}, {}
    sizes = dict(bottom=[.05, .05, .006], chocolate=[.04, .04, .006], marsh=[.055, .045, .010], top=[.05, .05, .006])
    for i, (x, y, yaw) in enumerate(positions):
        quat = f'{np.cos(yaw/2)} 0 0 {np.sin(yaw/2)}'
        for role, z in (("bottom", .003), ("chocolate", .009), ("marsh", .017), ("top", .025)):
            if i < partial and role != "bottom":
                continue
            name = f'{role}{i}'
            size = np.asarray(sizes[role])
            bodies.append(f'<body name="{name}" pos="{x} {y} {z}" quat="{quat}"><freejoint/>'
                          f'<geom name="{name}" type="box" size="{" ".join(map(str,size/2))}" mass=".01"/></body>')
            if role != "marsh":
                materials[name] = dict(kind="chocolate" if role == "chocolate" else "cracker", size_xyz_m=size)
        if i < partial:
            continue
        bodies.append(f'<body name="rod{i}" pos="{x} {y} .017" quat="{quat}"><freejoint/>'
                      f'<geom name="rod{i}" type="capsule" fromto="-.2 0 0 .2 0 0" size=".0015" mass=".003"/></body>')
        welds.append(f'<weld name="mount{i}" body1="rod{i}" body2="marsh{i}"/>')
        excludes.append(f'<exclude body1="rod{i}" body2="marsh{i}"/>')
        items[str(i)] = dict(marshmallow=f'marsh{i}', skewer=f'rod{i}', weld=f'mount{i}', phase="supply", plate=None)
    xml = ('<mujoco><option timestep=".002"/><worldbody><geom name="flat_board_floor" type="box" '
           f'pos="0 0 -.01" size="{board[0]} {board[1]} .01"/>')
    xml += ''.join(bodies) + '</worldbody><equality>' + ''.join(welds) + '</equality><contact>' + ''.join(excludes) + '</contact></mujoco>'
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    rt = object.__new__(FlatRuntime)
    rt.mj, rt.model, rt.data, rt.prefix, rt.surface = mujoco, model, data, "", 0.
    rt.materials, rt.items, rt.N, rt.actors, rt._cache = materials, items, target, [], {}
    rt.sandwiches = {i: dict.fromkeys(("bottom", "chocolate", "skewer", "top")) for i in range(1, target+1)}
    rt.assembly_slots = {i: dict(bottom_cracker_xyz_m=[-.20, -.1, .003], chocolate_xyz_m=[-.20, -.1, .009],
                               mount_xyz_m=[-.20, -.1, .017], top_cracker_xyz_m=[-.20, -.1, .025],
                               skewer_center_xyz_m=[-.20, -.1, .017], grasp_xyz_m=[-.20, -.25, .017])
                         for i in rt.sandwiches}
    rt.resolved = dict(skewer=dict(local_sites_x_m=dict(mount=0), length_m=.4),
                       marshmallow=dict(size_m=sizes["marsh"]), food=dict(cracker_size_xyz_m=sizes["bottom"]))
    rt.chocolate_enabled, rt.axis_tilt_max_sin = True, np.sin(np.radians(5))
    rt.support, rt.claims, rt.history = FlatSupport("flat_board_floor"), ClaimManager({}), PoseWindow(model=model)
    rt.sessions = HeatSessionTracker(list(items), 30, 90)
    rt.sessions.update(0, dict.fromkeys(items, True), dict.fromkeys(items, 0), .01)
    rt.sessions.update(35, dict.fromkeys(items, True), dict.fromkeys(items, 35), .01)
    rt.sessions.update(35.01, dict.fromkeys(items, False), dict.fromkeys(items, 35), .01)
    rt._fallen, rt._held = set(), set()
    rt.heat_marsh = SimpleNamespace(judge=lambda name: dict(fallen=name in rt._fallen), last_rates={})
    rt.attached = lambda: rt._held
    for _ in range(600):
        mujoco.mj_step(model, data)
        for name in [*materials, *(n for it in items.values() for n in (it["skewer"], it["marshmallow"]))]:
            rt.history.stable(data, rt.body(name))
    return rt


class FreeBoard(unittest.TestCase):
    def test_off_anchor_rotated_stack_and_native_layers(self):
        rt = fixture()
        result = rt.goal()
        self.assertTrue(result["satisfied"], result)
        self.assertEqual(result["completed"], 1)
        self.assertEqual(result["goal_version"], "smores-free-board")
        rt.reconcile_slots(rt.data.time)
        self.assertEqual(rt.sandwiches[1]["bottom"], "bottom0")
        targets = rt.support.slot_targets(rt, 1)
        np.testing.assert_allclose(targets["chocolate"][:2], rt.pos("bottom0")[:2])
        self.assertTrue(rt.satisfied("PlaceChocolate", None, set(), dict(plate=1, material="chocolate0"))[0])

    def test_intended_rod_protrusion_beyond_board(self):
        rt = fixture(positions=((0, .10, np.pi/2),))
        self.assertTrue(rt.goal()["satisfied"], rt.goal())
        self.assertGreater(rt.pos("rod0")[1] + .2, .3)

    def test_missing_raw_fallen_held_unsupported_unstable_fail(self):
        for problem in ("missing", "raw", "fallen", "held", "unsupported", "unstable", "unmounted"):
            with self.subTest(problem=problem):
                rt = fixture()
                if problem in ("missing", "unsupported"):
                    name = "top0" if problem == "missing" else "chocolate0"
                    q = rt.model.jnt_qposadr[rt.model.body_jntadr[rt.body(name)]]
                    rt.data.qpos[q+2] += .1
                    mujoco.mj_forward(rt.model, rt.data)
                elif problem == "raw":
                    rt.sessions = HeatSessionTracker(list(rt.items), 30, 90)
                elif problem == "fallen":
                    rt._fallen.add("marsh0")
                elif problem == "held":
                    rt._held.add("top0")
                elif problem == "unstable":
                    rt.history = PoseWindow(model=rt.model)
                else:
                    rt.data.eq_active[0] = False
                self.assertFalse(rt.goal()["satisfied"], problem)

    def test_all_candidates_beyond_authored_handle_count(self):
        positions = tuple((-.32 + i*.13, -.10, .15) for i in range(5))
        rt = fixture(positions=positions, target=1, partial=4)
        result = rt.goal()
        self.assertTrue(result["satisfied"], result)
        self.assertEqual(result["completed"], 1)
        self.assertEqual(len(result["slots"]), 5)

    def test_food_overlap_rejected_but_separate_rotated_stacks_pass(self):
        rt = fixture(positions=((-.20, -.10, .3), (.20, .10, -.6)), target=2)
        self.assertTrue(rt.goal()["satisfied"], rt.goal())
        square = np.array([[0,0], [1,0], [1,1], [0,1]], float)
        self.assertTrue(polygon_overlap(square, square + [.8, .2]))
        self.assertFalse(polygon_overlap(square, square + [1, 0]))

    def test_shared_material_cannot_count_twice(self):
        rt = fixture(target=2)
        entry = rt.discover_slot(1, set())
        rt._observed_slots = lambda held: {1: dict(entry), 2: dict(entry)}
        result = rt.goal()
        self.assertFalse(result["satisfied"])
        self.assertFalse(result["distinct_objects"])
        self.assertEqual(result["completed"], 0)

    def test_overlapping_native_food_is_not_two_valid_stacks(self):
        rt = fixture(positions=((-.02, 0, 0), (.02, 0, .3)), target=2)
        self.assertFalse(rt.goal()["satisfied"])

    def test_food_outside_board_is_rejected(self):
        rt = fixture(positions=((.49, 0, 0),))
        self.assertFalse(rt.goal()["satisfied"])

    def test_extra_observed_materials_remain_used(self):
        rt = fixture(positions=tuple((-.32+i*.13, -.1, 0) for i in range(5)), target=1, partial=4)
        rt.reconcile_slots(rt.data.time)
        self.assertTrue({f"bottom{i}" for i in range(5)} <= rt.material_used)


if __name__ == "__main__":
    unittest.main()
