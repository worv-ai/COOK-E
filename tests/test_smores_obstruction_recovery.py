"""Production obstacle adapter on native microgeometry, plus serial queue invariants.

Fixture pose writes below are declared arrangements, never recovery motions.
Actual Human IK/attachment/clearance is a separate bounded native smoke check.
"""

import os
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp

from cooke.evaluation.stability import PoseWindow
from cooke.human.human_obstruction_recovery import CollisionBox, HumanObstructionRecovery
from cooke.human.human_skills import SkillError
from cooke.tasks.smores.obstruction_adapter import SmoresObstructionAdapter, rotation_sweep_intervals
from cooke.tasks.smores.common import ClaimManager
from cooke.tasks.smores.task import FlatSupport
from cooke.tasks.smores.runtime import GrillRuntime
from cooke.human.skill_contract import RecoveryPolicy, RecoveryProgress
from cooke.human.contact_rules import ContactPolicy
from cooke.tasks.smores.material_extraction import MaterialExtraction, MaterialExtractionLease
from cooke.human.human_recovery_pair_lease import RecoveryPairLeaseExpired
from cooke.tasks.smores.adapter import SmoresTaskExecutor

_SMORES_TASK = patch.dict(os.environ, COOKE_TASK="smores", COOKE_TASK_DIR="configs/tasks/smores/engine")


def setUpModule():
    _SMORES_TASK.start()


def tearDownModule():
    _SMORES_TASK.stop()


ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "configs/tasks/smores/engine/runtime.yaml").read_text())["human_obstruction_recovery"]


def fixture(*, floor_quat="1 0 0 0"):
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><option timestep=".002"/><worldbody>
      <geom name="floor" type="box" pos="0 0 -.01" size=".30 .25 .01" quat="{floor_quat}"/>
      <body name="base" pos="0 0 .003"><freejoint/><geom type="box" size=".025 .025 .003" mass=".01"/></body>
      <body name="ingredient_a" pos="-.16 0 .003"><freejoint/><geom type="box" size=".017 .0105 .0035" mass=".004"/></body>
      <body name="ingredient_b" pos=".013 0 .010"><freejoint/><geom type="box" size=".017 .0105 .0035" mass=".004"/></body>
      <body name="ingredient_c" pos=".20 .17 .003"><freejoint/><geom type="box" size=".025 .025 .003" mass=".01"/></body>
      </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    human = NS(attached={}, hand_geoms={}, queue=[], release_checks={})
    rt = NS(model=model, data=data, prefix="", surface=0., actors=[], items={}, _held=set(),
            materials={"base": dict(kind="cracker", size_xyz_m=[.05, .05, .006]),
                       "ingredient_a": dict(kind="chocolate", size_xyz_m=[.034, .021, .007]),
                       "ingredient_b": dict(kind="chocolate", size_xyz_m=[.034, .021, .007]),
                       "ingredient_c": dict(kind="cracker", size_xyz_m=[.05, .05, .006])},
            sandwiches={1: dict(bottom="base", chocolate=None, skewer=None, top=None)},
            claims=ClaimManager(), leases={}, events=[], material_used=set(), support=FlatSupport("floor"),
            history=PoseWindow(model=model), mj=mujoco)
    rt.actors = [dict(id="0", side="human", human=human)]
    for method in ("body", "pos", "speed", "support_geoms", "placed"):
        setattr(rt, method, getattr(GrillRuntime, method).__get__(rt))
    rt.attached = lambda: set(human.attached)
    rt.manipulable_items = lambda: list(rt.materials)
    rt.world = lambda p: np.asarray(p, float).copy()
    rt.material_recovery_state = lambda n: ("held" if n in human.attached else "repick", "declared fixture")
    rt.sandwich_facts = lambda *args: dict(satisfied=False, checks={"bottom": True})
    lease = rt.claims.reserve("actor:0", ["assembly/1"], t=0., note="atomic")
    rt.leases[("actor:0", "atomic")] = lease.lease_id
    mujoco.mj_forward(model, data)
    skills = NS(runtime=rt, human=human, material_raise_m=.08, material_carry_clear_m=.12,
                slot_targets=lambda p: {"chocolate": np.array([0., 0., .0095]), "bottom": np.array([0., 0., .003])},
                material_rotation=lambda *a: np.eye(3),
                rotation=lambda n: data.xmat[rt.body(n)].reshape(3, 3).copy(),
                level_of=lambda r: np.eye(3))
    binding = dict(actor="0", material="ingredient_a", item="s01", plate=1,
                   support_expectation={"bottom": "base"})
    return rt, human, SmoresObstructionAdapter(skills, "PlaceChocolate", binding, CONFIG)


def pose(rt, name, point, degrees=0.):
    joint = int(rt.model.body_jntadr[rt.body(name)])
    q = int(rt.model.jnt_qposadr[joint])
    rt.data.qpos[q:q+3] = point
    rt.data.qpos[q+3:q+7] = Rotation.from_euler("y", degrees, degrees=True).as_quat()[[3, 0, 1, 2]]
    mujoco.mj_forward(rt.model, rt.data)


class GeometryAndOwnership(unittest.TestCase):
    def test_production_nearlevel_descent_does_not_inflate_translation_into_floor(self):
        rt, human, adapter = fixture()
        pose(rt, "ingredient_a", [0., 0., .33], degrees=.17)
        pose(rt, "ingredient_b", [-.2, .2, .01])
        self.assertEqual(adapter.blockers("descent"), [])

    def test_rotated_obb_rejects_aabb_only_near_miss(self):
        r = Rotation.from_euler("z", 45, degrees=True).as_matrix()
        a = CollisionBox(np.zeros(3), np.array([.1, .003, .003]), r, 0, "a")
        b = CollisionBox(np.array([0., .05, 0.]), np.array([.01, .003, .003]), r, 1, "b")
        self.assertFalse(a.intersects(b))
        self.assertTrue(a.intersects(CollisionBox(np.zeros(3), b.half, r, 1, "b")))

    def test_real_destination_blocker_not_intended_support(self):
        rt, human, adapter = fixture()
        blockers = adapter.blockers()
        self.assertIn("ingredient_b", blockers)
        self.assertNotIn("base", blockers)
        self.assertNotIn("@geom:0", blockers)
        pose(rt, "ingredient_b", [.20, -.20, .0035])
        self.assertEqual(adapter.blockers(), [])

    def test_late_obstruction_and_actual_release_are_checked(self):
        rt, human, adapter = fixture()
        pose(rt, "ingredient_a", [0., 0., .08])
        self.assertIn("ingredient_b", adapter.blockers("descent"))
        pose(rt, "ingredient_a", [0., 0., .0095])
        self.assertIn("ingredient_b", adapter.blockers("release"))

    def test_close_source_neighbor_outside_actual_vertical_sweep_is_unchanged(self):
        rt, human, adapter = fixture()
        pose(rt, "ingredient_b", [-.124, 0., .0035])
        self.assertEqual(adapter.blockers(), [])
        box = adapter.boxes("ingredient_a")[0]
        neighbor = adapter.boxes("ingredient_b")[0]
        self.assertFalse(box.sweeps_into(np.array([0., 0., .08]), neighbor, .0002))

    def test_own_withdrawing_hand_is_expected_but_partner_geometry_remains(self):
        rt, human, adapter = fixture()
        pose(rt, "ingredient_b", [.20, -.20, .0035])
        pose(rt, "ingredient_c", [0., 0., .013])
        hand_geom = adapter.geoms("ingredient_c")[0]
        human.hand_geoms = {"l": [hand_geom]}
        self.assertEqual(adapter.blockers(), [])
        human.hand_geoms = {}
        self.assertIn("ingredient_c", adapter.blockers())

    def test_other_material_and_renamed_identity_use_same_geometry(self):
        rt, human, adapter = fixture()
        pose(rt, "ingredient_b", [.20, -.20, .0035])
        pose(rt, "ingredient_c", [.012, 0., .009], degrees=17.)
        self.assertIn("ingredient_c", adapter.blockers())
        self.assertIsNone(adapter.unavailable("ingredient_c"))

    def test_uppermost_unrecognized_layer_is_discovered(self):
        rt, human, adapter = fixture()
        pose(rt, "ingredient_c", [.013, 0., .0165])
        self.assertEqual(adapter.exposed(["ingredient_b"], 3), "ingredient_c")
        self.assertNotIn("ingredient_b", adapter.exposed_candidates(["ingredient_b"], 3))

    def test_held_claimed_moving_and_valid_layers_are_protected(self):
        rt, human, adapter = fixture()
        rt.external_held = {"ingredient_b"}
        self.assertIn("Robot", adapter.unavailable("ingredient_b"))
        rt.external_held = set()
        lease = rt.claims.reserve("actor:peer", ["material/ingredient_b"])
        self.assertIn("reserved", adapter.unavailable("ingredient_b"))
        rt.claims.release(lease.lease_id)
        joint = int(rt.model.body_jntadr[rt.body("ingredient_b")])
        rt.data.qvel[int(rt.model.jnt_dofadr[joint])] = .1
        self.assertEqual(adapter.unavailable("ingredient_b"), "blocker_is_moving")
        rt.data.qvel[:] = 0
        rt.sandwiches[1]["chocolate"] = "ingredient_b"
        rt.sandwich_facts = lambda *a: dict(satisfied=False, checks={"bottom": True, "chocolate": True})
        self.assertEqual(adapter.unavailable("ingredient_b"), "valid_existing_layer_protected")

    def test_cold_tilted_clutter_can_be_cleared_but_hot_and_discarded_cannot(self):
        rt, human, adapter = fixture()
        rt.material_recovery_state = lambda n: ("waste", "tilted cold material")
        rt.material_measure = lambda n: NS(hot=False, in_discard=False)
        pose(rt, "ingredient_b", [.013, 0., .01], degrees=25.)
        self.assertIsNone(adapter.unavailable("ingredient_b"))
        rt.material_measure = lambda n: NS(hot=True, in_discard=False)
        self.assertEqual(adapter.unavailable("ingredient_b"), "blocker_no_longer_recoverable")
        rt.material_measure = lambda n: NS(hot=False, in_discard=True)
        self.assertEqual(adapter.unavailable("ingredient_b"), "blocker_no_longer_recoverable")

    def test_temporary_placement_is_free_on_real_support_and_claims_end_with_original(self):
        rt, human, adapter = fixture()
        binding = adapter.parking_binding("ingredient_b")
        self.assertEqual(binding["park_support"], "floor")
        self.assertLess(np.linalg.norm(binding["park_target"][:2]), .4)
        self.assertGreater(np.linalg.norm(binding["park_target"][:2]), .03)
        adapter.reserve("ingredient_b", binding["park_support"], binding["park_cell"])
        self.assertEqual(rt.claims.owners("material/ingredient_b"), {"actor:0"})
        rt.claims.release(rt.leases[("actor:0", "atomic")])
        self.assertFalse(rt.claims.owners("material/ingredient_b"))

    def test_missing_free_support_fails_instead_of_offtable_target(self):
        rt, human, adapter = fixture()
        adapter.config = dict(CONFIG, max_support_candidates=0)
        with self.assertRaisesRegex(SkillError, "no_free_temporary_support"):
            adapter.parking_binding("ingredient_b")

    def test_rim_spawn_metadata_does_not_replace_measured_flat_release_surface(self):
        rt, human, adapter = fixture()
        rt.materials["ingredient_b"].update(source_side="human", source_container="floor",
            source_cell=7, center_xyz_m=[.12, -.12, .016], stack_layer=0)
        rt.world = lambda point: np.asarray(point, float)
        binding = adapter.parking_binding("ingredient_b")
        self.assertEqual(binding["parking_geometry"], "measured_level_receiving_floor")
        self.assertAlmostEqual(binding["park_target"][2], .0035)
        self.assertNotEqual(binding["park_target"], [.12, -.12, .016])

    def test_no_level_floor_does_not_fall_back_to_an_authored_rim_spawn(self):
        rotation = Rotation.from_euler("x", 30, degrees=True)
        rt, human, adapter = fixture(floor_quat=" ".join(map(str, rotation.as_quat()[[3, 0, 1, 2]])))
        rt.materials["ingredient_b"].update(source_side="human", source_container="floor",
            source_cell=7, center_xyz_m=[.12, -.12, .016], stack_layer=0)
        rt.world = lambda point: np.asarray(point, float)
        measured = adapter.geom_box(rt.model.geom("floor").id).rotation
        np.testing.assert_allclose(measured, rotation.as_matrix(), atol=1e-12)
        self.assertLess(abs(measured[2, 2]), .999)
        with self.assertRaisesRegex(SkillError, "no_free_temporary_support"):
            adapter.parking_binding("ingredient_b")

    def test_rotated_worktop_parking_contains_the_measured_full_footprint(self):
        rotation = Rotation.from_euler("z", 45, degrees=True)
        rt, human, adapter = fixture(floor_quat=" ".join(map(str, rotation.as_quat()[[3, 0, 1, 2]])))
        floor = rt.model.geom("floor").id
        np.testing.assert_allclose(adapter.geom_box(floor).rotation, rotation.as_matrix(), atol=1e-12)
        binding = adapter.parking_binding("ingredient_b")
        board = adapter.geom_box(floor)
        target = adapter.transformed("ingredient_b", binding["park_target"], np.eye(3))[0]
        local = CollisionBox(board.rotation.T@(target.center-board.center), target.half,
                             board.rotation.T@target.rotation, target.geom, target.owner)
        low, high = local.bounds
        self.assertTrue(np.all(low[:2] >= -board.half[:2]))
        self.assertTrue(np.all(high[:2] <= board.half[:2]))

    def test_missing_native_success_is_not_arbitrary_blockage(self):
        rt, human, adapter = fixture()
        pose(rt, "ingredient_b", [.20, -.20, .0035])
        rt.sandwich_facts = lambda *a: dict(satisfied=False, checks={"bottom": True, "chocolate": False})
        self.assertEqual(adapter.blockers(), [])


class RotationSweepBounds(unittest.TestCase):
    def local(self, center=(0., 0., 0.), half=(.017, .0105, .0035)):
        return CollisionBox(np.asarray(center), np.asarray(half), np.eye(3), 1, "payload")

    def placed(self, local, point, rotation):
        return CollisionBox(np.asarray(point)+rotation@local.center, local.half,
                            rotation@local.rotation, local.geom, local.owner)

    def swept(self, local, start, end, obstacle, cap):
        radius = float(np.linalg.norm(local.center)+np.linalg.norm(local.half))
        intervals = list(rotation_sweep_intervals(start, end, radius, cap))
        self.assertLessEqual(len(intervals), cap)
        return any(self.placed(local, *pose).sweeps_into(delta, obstacle, .0002+pad)
                   for pose, delta, pad in intervals)

    def test_actual_4_99mm_floor_gap_is_clear_despite_tiny_rotation(self):
        local = self.local()
        initial = np.array([[.9968159697518717, .07968117487496977, .0029720057503458733],
                            [-.07967976132997921, .9968203379220033, -.0005912186234791522],
                            [-.0030096647708926917, .00035252745663985293, .99999540881064]])
        final = Rotation.from_euler("z", np.arctan2(initial[1, 0], initial[0, 0])).as_matrix()
        start = np.array([0., 0., .18926155396984218]), initial
        end = np.array([0., 0., .0034826639132141465]), final
        floor = CollisionBox(np.array([0., 0., -.0100075]), np.array([.3, .3, .005]), np.eye(3), 2, "floor")
        self.assertAlmostEqual(end[0][2]-local.half[2]-floor.bounds[1][2], .0049901639132141465)
        radius = float(np.linalg.norm(local.half))
        angle = (Rotation.from_matrix(final)*Rotation.from_matrix(initial).inv()).magnitude()
        travel = np.linalg.norm(end[0]-start[0])+radius*angle
        old_count = min(24, int(np.ceil(travel/.01))+1)
        self.assertTrue(self.placed(local, *end).intersects(floor, .0002+travel/(2*(old_count-1))))
        self.assertFalse(self.swept(local, start, end, floor, 24))
        rotations = Slerp([0., 1.], Rotation.from_matrix([initial, final]))
        for fraction in np.linspace(0., 1., 129):
            point = start[0]+fraction*(end[0]-start[0])
            self.assertFalse(self.placed(local, point, rotations(fraction).as_matrix()).intersects(floor, .0002))

    def test_true_translation_collision_with_clear_endpoints_is_still_detected(self):
        local = self.local(half=(.006, .005, .004))
        start = np.array([-.08, 0., .03]), np.eye(3)
        end = np.array([.08, 0., .03]), Rotation.from_euler("z", .0005).as_matrix()
        post = CollisionBox(np.array([0., 0., .03]), np.array([.001, .02, .02]), np.eye(3), 2, "post")
        self.assertFalse(self.placed(local, *start).intersects(post))
        self.assertFalse(self.placed(local, *end).intersects(post))
        for cap in (1, 2, 24):
            self.assertTrue(self.swept(local, start, end, post, cap))

    def test_rotating_offset_payload_hits_arc_obstacle_despite_clear_endpoints(self):
        local = self.local(center=(.18, 0., 0.), half=(.006, .004, .003))
        start = np.zeros(3), np.eye(3)
        end = np.zeros(3), Rotation.from_euler("z", np.pi/2).as_matrix()
        post = CollisionBox(np.array([.18/np.sqrt(2), .18/np.sqrt(2), 0.]),
                            np.array([.001, .001, .01]), np.eye(3), 2, "arc post")
        self.assertFalse(self.placed(local, *start).intersects(post))
        self.assertFalse(self.placed(local, *end).intersects(post))
        for cap in (1, 3, 24):
            self.assertTrue(self.swept(local, start, end, post, cap))

    def test_rotation_padding_bounds_every_offset_vertex_through_each_interval(self):
        local = self.local(center=(.14, -.06, .03), half=(.012, .008, .003))
        signs = np.array([[x, y, z] for x in (-1., 1.) for y in (-1., 1.) for z in (-1., 1.)])
        vertices = local.center+signs*local.half
        start = np.array([.02, -.01, .15]), Rotation.from_euler("xyz", [.31, -.43, 1.1]).as_matrix()
        end = np.array([-.02, .07, .09]), Rotation.from_euler("xyz", [-.6, .2, -1.4]).as_matrix()
        radius = float(np.linalg.norm(local.center)+np.linalg.norm(local.half))
        rotations = Slerp([0., 1.], Rotation.from_matrix([start[1], end[1]]))
        for cap in (1, 2, 7, 24):
            intervals = list(rotation_sweep_intervals(start, end, radius, cap))
            self.assertLessEqual(len(intervals), cap)
            for index, ((origin, middle), delta, pad) in enumerate(intervals):
                for fraction in np.linspace(0., 1., 9):
                    t = (index+fraction)/len(intervals)
                    actual = start[0]+t*(end[0]-start[0])+vertices@rotations(t).as_matrix().T
                    representative = origin+fraction*delta+vertices@middle.T
                    self.assertLessEqual(float(np.linalg.norm(actual-representative, axis=1).max()), pad+1e-12)

    def test_bounded_differential_has_no_missed_dense_collisions(self):
        rng = np.random.default_rng(20261109)
        for case in range(12):
            local = self.local(center=rng.uniform(-.12, .12, 3), half=(.012, .004, .003))
            start = rng.uniform(-.05, .05, 3), Rotation.from_rotvec(rng.uniform(-2., 2., 3)).as_matrix()
            end = rng.uniform(-.08, .08, 3), Rotation.from_rotvec(rng.uniform(-2., 2., 3)).as_matrix()
            rotations = Slerp([0., 1.], Rotation.from_matrix([start[1], end[1]]))
            point = start[0]+.375*(end[0]-start[0])
            center = self.placed(local, point, rotations(.375).as_matrix()).center if case % 2 == 0 else np.array([2., 2., 2.])
            obstacle = CollisionBox(center, np.array([.001, .001, .001]), np.eye(3), 2, "probe")
            dense_hit = any(self.placed(local, start[0]+t*(end[0]-start[0]), rotations(t).as_matrix()).intersects(obstacle, .0002)
                            for t in np.linspace(0., 1., 65))
            self.assertEqual(dense_hit, case % 2 == 0)
            for cap in (1, 3, 24):
                self.assertEqual(self.swept(local, start, end, obstacle, cap), dense_hit)


class SerialContinuation(unittest.TestCase):
    def setup_controller(self, held=False):
        order, clock = [], NS(time=0.)
        h = NS(attached={"original": ("l", None)} if held else {}, queue=[])
        recovery = NS(task="PlaceChocolate", item="original", info={},
                      progress=RecoveryProgress(RecoveryPolicy("pick_place", max_clearances=3)))
        recovery.log = lambda branch, **kw: order.append(branch)
        recovery.make_phases = lambda: [dict(kind="call", fn=lambda h: order.append("original_continued"))]
        blocked = {"blocker"}

        def park(name):
            def action(h):
                self.assertEqual(set(h.attached), {name})
                order.append("park_"+name)
                h.attached.clear()
            return [dict(kind="call", fn=action)]

        def clear(name):
            def action(h):
                self.assertFalse(h.attached)
                order.append("capture_"+name)
                h.attached[name] = ("l", None)
                blocked.clear()
            return [dict(kind="call", fn=action), *park(name)]

        adapter = NS(runtime=NS(data=clock, pos=lambda n: np.zeros(3)),
                     support_failure=lambda: None, blockers=lambda stage: sorted(blocked),
                     exposed=lambda b, d: b[0], exposed_candidates=lambda b, d: b,
                     unavailable=lambda n: None, is_partner_reason=lambda r: False,
                     parking_phases=park, clearance_phases=clear, moved_bookkeeping=lambda n: None)
        return h, order, HumanObstructionRecovery(adapter, recovery, CONFIG)

    def test_held_original_keeps_authored_queue_and_never_moves_blocker(self):
        h, order, controller = self.setup_controller(held=True)
        original = dict(kind="call", fn=lambda h: order.append("original_continued"))
        h.queue = [original]
        controller.adapter.prepare_original_action_pairs = lambda blockers: blockers == ["blocker"]
        controller.inspect(h)
        self.assertEqual(h.queue, [original])
        self.assertEqual(set(h.attached), {"original"})
        self.assertEqual(controller.cleared, [])
        self.assertEqual(controller.pending["state"], "same_original_action")
        self.assertEqual(order, ["original_action_collision_scope_prepared"])

    def test_source_selection_preserves_original_identity_before_grasp(self):
        h, order, controller = self.setup_controller()
        controller.adapter.prepare_original_action_pairs = lambda blockers: True
        controller.inspect(h)
        self.assertFalse(h.attached)
        self.assertFalse(h.queue)
        self.assertEqual(controller.cleared, [])
        self.assertEqual(controller.recovery.item, "original")
        self.assertEqual(controller.pending["material"], "original")

    def test_unqualified_geometry_refuses_without_clearance_or_retry(self):
        h, order, controller = self.setup_controller()
        controller.adapter.prepare_original_action_pairs = lambda blockers: False
        with self.assertRaisesRegex(SkillError, "protected_or_owned"):
            controller.inspect(h)
        self.assertFalse(h.queue)
        self.assertFalse(controller.retry(h, "physical obstruction: protected", 1.))

    def test_world_deadline_still_bounds_original_action_scope(self):
        h, order, controller = self.setup_controller()
        controller.started = 0.
        controller.adapter.runtime.data.time = CONFIG["world_time_s"]+1
        with self.assertRaisesRegex(SkillError, "world_time_budget"):
            controller.inspect(h)

    def test_native_release_failure_does_not_restart_blocker_clearance(self):
        h, order, controller = self.setup_controller(held=True)
        self.assertFalse(controller.retry(h, "physical obstruction: late_release_blocker", 2.))
        self.assertEqual(set(h.attached), {"original"})
        self.assertIsNone(controller.active)
        self.assertFalse(h.queue)

    def test_original_ownership_race_waits_without_capture_or_arbitrary_clearance(self):
        h, order, controller = self.setup_controller()
        controller.recovery.available = lambda n: "object is held by another actor"
        controller.adapter.is_partner_reason = lambda r: True
        controller.inspect(h)
        self.assertEqual(h.queue[0]["activity"], "wait")
        self.assertNotIn("clear_obstruction", order)
        with self.assertRaisesRegex(SkillError, "held by another"):
            controller.inspect(h)


class NativeMaterialRodExtraction(unittest.TestCase):
    """Actual compiled contact backend and a native mocap-hand weld fixture.

    The small hand fixture tests the production extraction caller's physics and
    exact scope. It does not stand in for the separate full Human IK smoke.
    """

    def setUp(self):
        self.model = mujoco.MjModel.from_xml_string('''<mujoco><option timestep=".002"/>
          <worldbody><geom name="floor" type="plane" size="1 1 .1"/>
          <body name="hand" mocap="true" pos="0 0 .0035"/>
          <body name="material" pos="0 0 .0035"><freejoint/>
            <geom name="material" type="box" size=".017 .0105 .0035" mass=".004"/></body>
          <body name="shaft" pos="0 .0125 .0035"><freejoint/>
            <geom name="shaft" type="capsule" fromto="-.2 0 0 .2 0 0" size=".003" mass=".01"/></body>
          <body name="mounted" pos=".15 .0125 .008"><freejoint/>
            <geom name="mounted" type="box" size=".01 .005 .005" mass=".003"/></body>
          </worldbody><equality><weld body1="hand" body2="material"/>
          <weld name="mount" body1="shaft" body2="mounted"/></equality></mujoco>''')
        self.data = mujoco.MjData(self.model)
        human = NS(attached={"material": ("l", None)}, hand_geoms={})
        rt = NS(model=self.model, data=self.data, prefix="", surface=0., mj=mujoco,
            actors=[dict(id="0", side="human", human=human)], events=[], claims=ClaimManager(),
            materials={"material": dict(kind="chocolate", size_xyz_m=[.034, .021, .007])},
            items={"rod": dict(skewer="shaft", marshmallow="mounted")},
            sandwiches={1: dict(bottom=None, chocolate=None, skewer=None, top=None)}, support=FlatSupport("floor"))
        for method in ("body", "pos", "speed", "support_geoms"):
            setattr(rt, method, getattr(GrillRuntime, method).__get__(rt))
        rt.manipulable_items = lambda: ["material", "shaft", "mounted"]
        rt.facts = lambda *a: {"mounted": True}
        rt.attached = lambda: set(human.attached)
        mujoco.mj_forward(self.model, self.data)
        self.policy = ContactPolicy(self.model, backend="native")
        self.rt, self.human = rt, human
        self.adapter = SmoresObstructionAdapter(NS(runtime=rt, human=human), "PlaceBottomCracker",
            dict(actor="0", material="material", item="s01", plate=1), CONFIG)
        self.extraction = MaterialExtraction(self.adapter, "material")
        self.masks = (self.model.geom_contype.copy(), self.model.geom_conaffinity.copy())

    def tearDown(self):
        self.policy.close()

    def contacts(self):
        mujoco.mj_forward(self.model, self.data)
        return {tuple(sorted((int(c.geom1), int(c.geom2)))) for c in self.data.contact[:self.data.ncon]}

    def test_compiled_backend_exact_pair_then_short_native_separation_preserves_mount(self):
        self.assertIsNotNone(self.policy.native)
        before, mount = self.contacts(), self.data.eq_active.copy()
        pair = next(iter(self.extraction.pairs))
        self.assertIn(pair, before)
        goal, rotation = self.extraction.target()
        self.assertLessEqual(np.linalg.norm(goal-self.extraction.origin), .03)
        lease = MaterialExtractionLease(self.extraction, self.policy).begin(0., "declared fixture native attempt refused")
        self.assertEqual(self.contacts(), before-self.extraction.pairs)
        start = self.data.mocap_pos[0].copy()
        for step in range(100):
            self.data.mocap_pos[0] = start+(goal-start)*min(1., (step+1)/40)
            mujoco.mj_step(self.model, self.data)
            mujoco.mj_forward(self.model, self.data)
            lease.tick(self.data.time)
        self.assertTrue(self.extraction.separated())
        self.assertFalse(lease.active)
        self.assertNotIn(lease.owner, self.policy.exclusions)
        np.testing.assert_array_equal(self.data.eq_active, mount)
        np.testing.assert_array_equal(self.model.geom_contype, self.masks[0])
        np.testing.assert_array_equal(self.model.geom_conaffinity, self.masks[1])
        self.assertTrue(np.isfinite(self.data.qvel).all())
        self.assertLess(np.linalg.norm(self.rt.pos("shaft")-[0., .0125, .0035]), .003)

    def test_cancel_and_violation_restore_pairs_and_preserve_other_owner(self):
        callback = mujoco.get_mjcb_contactfilter()
        other = (self.model.geom("mounted").id, self.model.geom("floor").id)
        self.policy.set_pairs("discard-peer", [other])
        lease = MaterialExtractionLease(self.extraction, self.policy).begin(0., "cancel fixture")
        lease.tick(.01, active=False)
        self.assertFalse(lease.active)
        self.assertIs(mujoco.get_mjcb_contactfilter(), callback)
        self.assertEqual(self.policy.exclusions["discard-peer"], {tuple(sorted(other))})
        second = MaterialExtractionLease(self.extraction, self.policy).begin(.02, "grasp-loss fixture")
        self.human.attached.clear()
        with self.assertRaisesRegex(SkillError, "extraction_grasp_lost"):
            second.tick(.03)
        self.assertFalse(second.active)
        self.assertNotIn(second.owner, self.policy.exclusions)
        self.assertTrue(self.extraction.pairs <= self.contacts())

    def test_caller_refuses_fallback_when_live_cleanup_hooks_are_absent(self):
        skills = self.adapter.skills
        skills.call = lambda fn: dict(kind="call", fn=fn)
        skills.continuation = lambda phases: phases
        self.human.queue = []
        phases = self.extraction.phases(lambda h: None, fallback=True)
        from unittest.mock import patch
        with patch("cooke.tasks.smores.material_extraction.MaterialExtractionMotion",
                   side_effect=AssertionError("missing cleanup must reject before constructing a planner")):
            with self.assertRaisesRegex(SkillError, "recovery_pair_lifecycle_unavailable"):
                phases[0]["fn"](self.human)
        self.assertFalse(self.policy.exclusions)

    def test_compiled_caller_ttl_and_exception_restore_exact_scope(self):
        callback = mujoco.get_mjcb_contactfilter()
        lease = MaterialExtractionLease(self.extraction, self.policy).begin(0., "TTL fixture")
        with self.assertRaises(RecoveryPairLeaseExpired):
            lease.tick(1., separated=False)
        self.assertFalse(lease.active)
        self.assertTrue(self.extraction.pairs <= self.contacts())
        other = MaterialExtractionLease(self.extraction, self.policy)
        with self.assertRaisesRegex(RuntimeError, "declared failure"):
            with other.scoped(2., "exception fixture"):
                raise RuntimeError("declared failure")
        self.assertFalse(other.active)
        self.assertIs(mujoco.get_mjcb_contactfilter(), callback)

    def test_real_executor_contact_guard_and_close_clean_compiled_caller(self):
        executor = object.__new__(SmoresTaskExecutor)
        executor.model, executor.data, executor.human = self.model, self.data, self.human
        self.human.queue, self.human.frames = [dict(kind="hold")], []
        self.human.failed = self.human.blocked_reason = None
        lease = MaterialExtractionLease(self.extraction, self.policy).begin(0., "actual executor guard fixture")
        self.human.recovery_pair_lease = lease
        executor._guard_recovery_contacts()
        self.assertTrue(lease.active)
        self.human.queue = []
        executor._guard_recovery_contacts()
        self.assertFalse(lease.active)
        self.assertIsNone(self.human.recovery_pair_lease)
        self.assertTrue(self.extraction.pairs <= self.contacts())
        second = MaterialExtractionLease(self.extraction, self.policy).begin(.02, "actual executor close fixture")
        self.human.recovery_pair_lease = second
        executor.close()
        self.assertFalse(second.active)
        self.assertIsNone(self.human.recovery_pair_lease)
        self.assertFalse(self.human.recovery_pair_lifecycle)
        self.assertTrue(self.extraction.pairs <= self.contacts())


if __name__ == "__main__":
    unittest.main(verbosity=2)
