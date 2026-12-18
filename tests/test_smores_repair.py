"""Native exposed-layer admission: geometrical repair cannot invent roast history."""

from types import SimpleNamespace
import unittest

import mujoco
import numpy as np

from test_smores_free_board import fixture
from cooke.tasks.smores.common import HeatSessionTracker
from cooke.tasks.smores.repair import RepairRules, RepairRuntime, RepairSkills
from cooke.tasks.smores.roast_skills import MarshSkills
from test_smores_obstruction_recovery import fixture as parking_fixture, pose


class ExposedLayer(unittest.TestCase):
    def test_only_uncovered_physical_layer_is_offered_and_raw_stays_invalid(self):
        rt = fixture(positions=((0.0, 0.0, 0.0), (0.3, 0.15, 0.0)), target=2)
        rt.sandwiches[1] = rt.discover_slot(1, set())
        rt.sandwiches[2] = rt.discover_slot(2, set())
        rt.sessions = HeatSessionTracker(rt.items, 30, 90)
        rules = SimpleNamespace(runtime=rt, binding_diagnostics={}, resources=lambda *args: [])
        base = dict(actor="0", side="human", task="TakeOffSmoresLayer")
        offered = RepairRules.bind_repair(rules, "0", base, set(), None)
        self.assertIn("top0", [row["item"] for row in offered])
        self.assertFalse(rt.roast_ok("0"))
        joint = int(rt.model.body_jntadr[rt.body("bottom1")])
        adr = int(rt.model.jnt_qposadr[joint])
        rt.data.qpos[adr : adr + 3] = rt.pos("top0") + [0.0, 0.0, 0.006]
        mujoco.mj_forward(rt.model, rt.data)
        self.assertTrue(rt.covered("top0"))
        offered = RepairRules.bind_repair(rules, "0", base, set(), None)
        self.assertNotIn("top0", [row["item"] for row in offered])
        self.assertFalse(rt.roast_ok("0"))
        self.assertEqual(rt.goal()["completed"], 0)


class InterruptedSupportOccupancy(unittest.TestCase):
    def test_actual_public_recapture_releases_both_support_occupancy_kinds(self):
        drops = []
        rt = SimpleNamespace(
            items={"r": dict(phase="parked", rack=None)},
            parked_payloads={"r": dict(support="measured")},
            sandwiches={},
            events=[],
            heat_started=lambda item: True,
            _drop=lambda owner, purpose, now, reason: drops.append((owner, purpose)),
        )
        RepairRuntime.complete(rt, "RecoverReleasedSkewer", "r", 4.0, {"satisfied": True}, dict(actor="0"))
        self.assertIn(("item:r", "parked_support"), drops)
        self.assertIn(("item:r", "compound_support"), drops)
        self.assertNotIn("r", rt.parked_payloads)
        self.assertEqual(rt.items["r"]["phase"], "held_removed")


class MeasuredParkingClearance(unittest.TestCase):
    def test_actual_floor_and_payload_vertices_reach_existing_ik_contract_without_moving_goal(self):
        model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
          <body pos="0 0 .27"><geom name="floor" pos=".01 .02 .03" type="box" size=".15 .1 .005"
            quat=".7071067811865476 0 0 .7071067811865476"/></body>
          <body name="prop_piece" pos=".12 .13 .4"><freejoint/>
            <geom type="box" size=".0225 .0225 .002" mass=".01"/></body>
          </worldbody></mujoco>""")
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        floor = model.geom("floor").id
        rt = SimpleNamespace(
            model=model, data=data, support=SimpleNamespace(support_geoms=lambda runtime, support: {floor})
        )
        target = np.array([0.12, 0.13, 0.308])
        skills = SimpleNamespace(model=model, data=data, runtime=rt)
        skills.object_to = lambda name, point, **kw: lambda h: {"l": dict(zip("xyz", point(h)))}
        skills.corners = lambda name: MarshSkills.corners(skills, name)
        skills.clear_of = lambda step, name, height: MarshSkills.clear_of(skills, step, name, height)
        h = SimpleNamespace(
            holding=lambda name: "l",
            _hand_pose=lambda side: (np.zeros(3), np.eye(3)),
            frame=SimpleNamespace(point=lambda point: np.asarray(point) - [0.0, 0.0, 0.1]),
        )
        before = data.qpos.copy()
        step = RepairSkills.material_parking_step(
            skills,
            "piece",
            lambda driver: target,
            np.eye(3),
            dict(parking_geometry="measured_level_receiving_floor", park_support="floor"),
        )
        axes = step(h)["l"]
        np.testing.assert_allclose([axes[key] for key in "xyz"], target)
        self.assertAlmostEqual(axes["payload_clearance"]["floor"], 0.207)
        vertices = np.asarray(axes["payload_clearance"]["vertices"])
        self.assertEqual(vertices.shape, (8, 3))
        self.assertAlmostEqual(vertices[:, 2].min(), 0.398)
        plain = RepairSkills.material_parking_step(skills, "piece", lambda driver: target, np.eye(3), {})
        self.assertNotIn("payload_clearance", plain(h)["l"])
        np.testing.assert_array_equal(data.qpos, before)


class PublicMaterialParking(unittest.TestCase):
    """Production binding and pre-release gates; no claim of native Human playback."""

    def fixture(self):
        rt, human, adapter = parking_fixture()
        name = "ingredient_a"
        rt.package = {
            "runtime": {
                "human_obstruction_recovery": adapter.config,
                "assembly": {"broad_face": {"enabled": True, "max_tilt_deg": 10.0, "max_relative_tilt_deg": 10.0}},
            }
        }
        rt.materials[name].update(
            source_side="human", source_container="floor", source_cell=1, center_xyz_m=[0.29, 0.24, 0.03], stack_layer=0
        )
        human.attached[name] = ("l", np.zeros(3), np.eye(3))
        rt.actors[0]["executor"] = SimpleNamespace(adapter=SimpleNamespace(skills=adapter.skills))
        original_body = rt.body
        rt.body = lambda n: 0 if n == "floor" else original_body(n)
        rules = SimpleNamespace(runtime=rt, binding_diagnostics={}, resources=lambda *args: [])
        base = dict(actor="0", side="human", task="ParkHeldMaterial")
        return rt, human, adapter, name, rules, base

    def test_public_binding_uses_measured_declared_dish_not_spawn_or_assembly(self):
        rt, human, adapter, name, rules, base = self.fixture()
        rt.support.bottom_support = lambda slot: "not_the_declared_dish"
        rows = RepairRules.bind_repair(rules, "0", base, set(human.attached), None)
        self.assertTrue(rows)
        self.assertLessEqual(len(rows), adapter.config["max_support_candidates"])
        for row in rows:
            self.assertTrue(row["public_material_parking"])
            self.assertEqual(row["park_support"], "floor")
            self.assertAlmostEqual(row["park_target"][2], 0.0035)
            floor = adapter.receiving_floor(row["park_floor_geom"])
            self.assertTrue(
                adapter.floor_contains(
                    adapter.transformed(name, row["park_target"], np.eye(3)), floor, adapter.config["parking_margin_m"]
                )
            )

    def test_other_partner_dish_reservation_rejects_without_changing_grasp(self):
        rt, human, adapter, name, rules, base = self.fixture()
        rt.claims.reserve("actor:peer", ["floor"])
        before = rt.data.qpos.copy()
        self.assertEqual(RepairRules.bind_repair(rules, "0", base, set(human.attached), None), [])
        self.assertIn(name, human.attached)
        np.testing.assert_array_equal(rt.data.qpos, before)

    def test_no_level_receiving_face_has_no_spawn_fallback(self):
        from scipy.spatial.transform import Rotation

        quat = Rotation.from_euler("x", 30, degrees=True).as_quat()[[3, 0, 1, 2]]
        rt, human, adapter = parking_fixture(floor_quat=" ".join(map(str, quat)))
        self.assertEqual(list(adapter.parking_bindings("ingredient_a", ["floor"])), [])

    def test_actual_tilt_overhang_height_and_late_occupancy_refuse_release(self):
        rt, human, adapter, name, rules, base = self.fixture()
        row = RepairRules.bind_repair(rules, "0", base, set(human.attached), None)[0]
        target = np.asarray(row["park_target"]) + [0.0, 0.0, 0.003]
        pose(rt, name, target)
        self.assertIsNone(adapter.parking_release_reason(name, row))
        pose(rt, name, target, degrees=20.0)
        self.assertIn("broad face", adapter.parking_release_reason(name, row))
        pose(rt, name, [0.299, target[1], target[2]])
        self.assertIsNotNone(adapter.parking_release_reason(name, row))
        pose(rt, name, target + [0.0, 0.0, 0.02])
        self.assertIn("height", adapter.parking_release_reason(name, row))
        pose(rt, name, target)
        pose(rt, "ingredient_b", target)
        self.assertIn("obstruction", adapter.parking_release_reason(name, row))
        self.assertIn(name, human.attached)
        self.assertFalse(rt.events)

    def test_public_and_nested_material_parking_share_checked_segments_and_release_gate(self):
        from unittest.mock import patch

        rt, human, adapter, name, rules, base = self.fixture()
        row = RepairRules.bind_repair(rules, "0", base, set(human.attached), None)[0]
        skills = adapter.skills
        skills.band = SimpleNamespace(food_hand="l", rod_hand="r")
        skills.position = rt.pos
        skills.call = lambda fn: dict(kind="call", fn=fn)
        skills.steps = lambda label, commands, **kw: dict(kind="steps", name=label, steps=commands, **kw)
        skills.dwell = lambda *args: dict(kind="dwell")
        skills.satisfied = lambda *args: lambda: True
        skills.material_parking_step = lambda *args: lambda h: {}
        skills.material_lift = lambda *args: lambda h: {}
        skills.material_phase_witness = lambda *args: skills.call(lambda h: None)
        with patch(
            "cooke.tasks.smores.recovery_segments.checked_steps",
            side_effect=lambda adapter, phases, **kw: phases,
        ) as checked:
            public = RepairSkills._plan(skills, "ParkHeldMaterial", name, row)
            self.assertEqual(checked.call_count, 1)
            self.assertEqual(checked.call_args.kwargs["original_task"], "ParkHeldMaterial")
            old = dict(row)
            old.pop("public_material_parking")
            RepairSkills._plan(skills, "ParkHeldMaterial", name, old)
            self.assertEqual(checked.call_count, 2)
        for phase in public:
            if phase.get("kind") == "steps":
                break
            if phase.get("kind") == "call":
                phase["fn"](human)
        self.assertIn(name, human.release_checks)
        self.assertIsNotNone(human.release_checks[name]())
        self.assertIn(name, human.attached)

    def test_convex_mesh_floor_uses_real_top_polygon_and_rejects_corner_overhang(self):
        rt, human, adapter, name, rules, base = self.fixture()
        model = mujoco.MjModel.from_xml_string("""<mujoco><asset>
          <mesh name="octagon" vertex="-.05 -.03 0 -.03 -.05 0 .03 -.05 0 .05 -.03 0
            .05 .03 0 .03 .05 0 -.03 .05 0 -.05 .03 0
            -.05 -.03 .003 -.03 -.05 .003 .03 -.05 .003 .05 -.03 .003
            .05 .03 .003 .03 .05 .003 -.03 .05 .003 -.05 .03 .003"/>
          </asset><worldbody><geom name="dish" type="mesh" mesh="octagon"/></worldbody></mujoco>""")
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        adapter.runtime = SimpleNamespace(model=model, data=data)
        floor = adapter.receiving_floor(model.geom("dish").id)
        self.assertIsNotNone(floor)
        from cooke.human.human_obstruction_recovery import CollisionBox

        good = CollisionBox(np.array([0.0, 0.0, 0.0065]), np.array([0.017, 0.0105, 0.0035]), np.eye(3), 0, "food")
        bad = CollisionBox(np.array([0.04, 0.04, 0.0065]), np.array([0.009, 0.009, 0.0035]), np.eye(3), 0, "food")
        self.assertTrue(adapter.floor_contains([good], floor, 0.002))
        self.assertFalse(adapter.floor_contains([bad], floor, 0.002))


if __name__ == "__main__":
    unittest.main(verbosity=2)
