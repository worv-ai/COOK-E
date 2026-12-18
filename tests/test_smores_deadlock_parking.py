"""An H+R deadlock (sim 151 s): held partner material with full own dishes; displaced stack.

ParkHeldMaterial falls back to the owner's dish (outside partner work bands)
and then to a measured free worktop area in the own band. A plated rod whose
marshmallow has slid off the board (slot_xy) is offered for native recovery.
Native goal checks are not changed by either rule.
"""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import mujoco
import numpy as np
import yaml

from cooke.evaluation.stability import PoseWindow
from cooke.tasks.smores.obstruction_adapter import SmoresObstructionAdapter
from cooke.tasks.smores.repair import RepairRules, RepairRuntime
from cooke.tasks.smores.common import ClaimManager
from cooke.tasks.smores.task import FlatSupport
from cooke.tasks.smores.runtime import GrillRuntime

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "configs/tasks/smores/engine/runtime.yaml").read_text())[
    "human_obstruction_recovery"]
COUNTER = "kitchen_preparation_counter_island_top_1"
HELD = "robot_cracker"


class MicroRuntime(RepairRuntime, GrillRuntime):
    """Production support/body lookups without the full scene constructor."""


def scene(*, occupant_xy=(.27, -.2), robot_band=(.7, .92), config=None):
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><option timestep=".002"/><worldbody>
      <geom name="{COUNTER}" type="box" pos=".6 0 -.025" size=".41 .5 .025"/>
      <body name="p_own_dish" pos=".27 -.2 .002"><geom type="box" size=".03 .03 .002"/></body>
      <body name="p_robot_dish" pos=".86 -.1 .002"><geom type="box" size=".04 .04 .002"/></body>
      <body name="p_grill_body" pos=".35 .3 .05"><geom type="box" size=".08 .08 .05"/></body>
      <body name="p_occupant" pos="{occupant_xy[0]} {occupant_xy[1]} .0065"><freejoint/>
        <geom type="box" size=".0225 .0225 .002" mass=".005"/></body>
      <body name="p_{HELD}" pos=".40 -.05 .15"><freejoint/><geom type="box" size=".0225 .0225 .002" mass=".005"/></body>
      </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    human = NS(attached={HELD: ("l", np.zeros(3), np.eye(3))}, hand_geoms={}, queue=[], release_checks={})
    rt = object.__new__(MicroRuntime)
    cfg = deepcopy(CONFIG if config is None else config)
    zone = dict(center_xy_m=[.28, -.45], size_xyz_m=[.15, .1, 0.])
    rt.__dict__.update(
        model=model, data=data, prefix="p_", surface=0., mj=mujoco, items={}, sandwiches={}, events=[],
        claims=ClaimManager(), leases={}, material_used=set(), external_held=set(), history=PoseWindow(model=model),
        support=FlatSupport("p_floor"), putdown={"human": zone}, discard=zone,
        resolved=dict(bands=dict(human=[.2, .47], shared=[.47, robot_band[0]], robot=list(robot_band)),
                      table=dict(center_xy_m=[.6, 0.], size_xy_m=[.82, 1.])),
        package={"runtime": {"human_obstruction_recovery": cfg,
                             "assembly": {"broad_face": {"enabled": True, "max_tilt_deg": 10.,
                                                         "max_relative_tilt_deg": 10.}}}},
        materials={
            HELD: dict(kind="cracker", size_xyz_m=[.045, .045, .004], source_side="robot",
                       source_container="robot_dish", source_cell=0, center_xyz_m=[.86, -.1, .006], stack_layer=0),
            "occupant": dict(kind="cracker", size_xyz_m=[.045, .045, .004], source_side="human",
                             source_container="own_dish", source_cell=0, center_xyz_m=[.27, -.2, .006],
                             stack_layer=0)})
    rt.manipulable_items = lambda: list(rt.materials)
    rt.world = lambda p: np.asarray(p, float).copy()
    rt.attached = lambda: set(human.attached)
    rt.material_recovery_state = lambda n: ("held" if n in human.attached else "repick", "declared fixture")
    skills = NS(runtime=rt, human=human, rotation=lambda n: data.xmat[rt.body(n)].reshape(3, 3).copy(),
                level_of=lambda r: np.eye(3))
    rt.actors = [dict(id="0", side="human", human=human, executor=NS(adapter=NS(skills=skills)))]
    rules = NS(runtime=rt, binding_diagnostics={}, resources=lambda *args: [])
    base = dict(actor="0", side="human", task="ParkHeldMaterial")
    adapter = SmoresObstructionAdapter(skills, "ParkHeldMaterial", dict(base, material=HELD), cfg)
    return rt, human, rules, base, adapter


def aabb_gap(rt, geom, low, high):
    r = rt.data.geom_xmat[geom].reshape(3, 3)
    c = rt.data.geom_xpos[geom] + r @ rt.model.geom_aabb[geom, :3]
    e = np.abs(r) @ rt.model.geom_aabb[geom, 3:]
    gaps = np.maximum(c[:2] - e[:2] - high[:2], low[:2] - c[:2] - e[:2])
    return float(np.max(gaps))


class HeldPartnerMaterialParking(unittest.TestCase):
    def bind(self, rules, base):
        return RepairRules.bind_repair(rules, "0", base, {HELD}, None)

    def test_full_own_dish_and_robot_band_owner_dish_fall_back_to_measured_free_worktop(self):
        rt, human, rules, base, adapter = scene()
        rows = self.bind(rules, base)
        self.assertTrue(rows)
        self.assertLessEqual(len(rows), CONFIG["max_support_candidates"])
        wcfg = CONFIG["worktop_parking"]
        held_xy = rt.pos(HELD)[:2]
        distances = [np.linalg.norm(np.asarray(row["park_target"][:2]) - held_xy) for row in rows]
        self.assertEqual(distances, sorted(distances))
        counter = rt.model.geom(COUNTER).id
        for row in rows:
            self.assertEqual(row["parking_tier"], "worktop")
            self.assertEqual(row["park_support"], COUNTER)
            self.assertEqual(row["park_floor_geom"], counter)
            self.assertTrue(row["public_material_parking"])
            self.assertAlmostEqual(row["park_target"][2], .002)
            boxes = adapter.transformed(HELD, row["park_target"], np.eye(3))
            low = np.min([b.bounds[0] for b in boxes], axis=0)
            high = np.max([b.bounds[1] for b in boxes], axis=0)
            self.assertGreaterEqual(low[0], .2)
            self.assertLessEqual(high[0], .47)
            self.assertGreaterEqual(aabb_gap(rt, rt.model.body("p_grill_body").geomadr[0], low, high),
                                    wcfg["heater_clearance_m"] - 1e-9)
            for name in ("p_own_dish", "p_robot_dish"):
                self.assertGreaterEqual(aabb_gap(rt, int(rt.model.body(name).geomadr[0]), low, high), wcfg["clearance_m"] - 1e-9)
            occupant = rt.model.body("p_occupant").geomadr[0]
            self.assertGreaterEqual(aabb_gap(rt, occupant, low, high), wcfg["clearance_m"] - 1e-9)
            zone = rt.putdown["human"]
            half = np.asarray(zone["size_xyz_m"][:2]) / 2 + wcfg["region_clearance_m"]
            inside = np.all((high[:2] > np.asarray(zone["center_xy_m"]) - half)
                            & (low[:2] < np.asarray(zone["center_xy_m"]) + half))
            self.assertFalse(inside)
        self.assertIn(HELD, human.attached)

    def test_counter_floor_resolves_through_runtime_and_release_gate_accepts_actual_pose(self):
        rt, human, rules, base, adapter = scene()
        self.assertEqual(rt.support_geoms(COUNTER), {rt.model.geom(COUNTER).id})
        self.assertEqual(rt.support_geoms("own_dish"), {int(rt.model.body("p_own_dish").geomadr[0])})
        with self.assertRaises(KeyError):
            rt.support_geoms("no_such_support")
        row = self.bind(rules, base)[0]
        joint = int(rt.model.body_jntadr[rt.body(HELD)])
        q = int(rt.model.jnt_qposadr[joint])
        rt.data.qpos[q:q+3] = np.asarray(row["park_target"]) + [0., 0., .001]
        rt.data.qpos[q+3:q+7] = [1., 0., 0., 0.]
        mujoco.mj_forward(rt.model, rt.data)
        self.assertIsNone(adapter.parking_release_reason(HELD, row))

    def test_own_free_dish_keeps_unchanged_first_tier(self):
        rt, human, rules, base, adapter = scene(occupant_xy=(.4, .45))
        rows = self.bind(rules, base)
        self.assertTrue(rows)
        self.assertTrue(all(row["park_support"] == "own_dish" and "parking_tier" not in row for row in rows))

    def test_owner_dish_outside_partner_band_is_second_tier(self):
        rt, human, rules, base, adapter = scene(robot_band=(.95, 1.0))
        rows = self.bind(rules, base)
        self.assertTrue(rows)
        self.assertTrue(all(row["park_support"] == "robot_dish" and row["parking_tier"] == "owner_dish"
                            for row in rows))

    def test_disabled_worktop_reports_every_tier(self):
        config = deepcopy(CONFIG)
        config["worktop_parking"] = dict(config["worktop_parking"], enabled=False)
        rt, human, rules, base, adapter = scene(config=config)
        self.assertEqual(self.bind(rules, base), [])
        reason = rules.binding_diagnostics[("0", "ParkHeldMaterial")]["excluded"][-1]["reason"]
        self.assertIn("no measured free own-side ingredient-dish footprint", reason)
        self.assertIn("owner-side", reason)
        self.assertIn("worktop", reason)

    def test_partner_reserved_worktop_is_not_offered(self):
        rt, human, rules, base, adapter = scene()
        rt.claims.reserve("actor:peer", [COUNTER])
        self.assertEqual(self.bind(rules, base), [])

    def test_code_defaults_match_published_config(self):
        from cooke.tasks.smores.obstruction_adapter import WORKTOP_PARKING_DEFAULTS
        self.assertEqual(WORKTOP_PARKING_DEFAULTS, CONFIG["worktop_parking"])


class DisplacedPlatedRod(unittest.TestCase):
    def runtime(self, slot_xy, finished=False, marsh_status="stable"):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="b"><freejoint/>'
                                               '<geom type="box" size=".01 .01 .01"/></body></worldbody></mujoco>')
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        checks = dict(marsh=True, axis_horizontal=True, mounted_geometry=True, slot_xy=slot_xy)
        rt = NS(model=model, data=data, surface=0., actors=[dict(id="0", side="human", human=NS(attached={}))],
                external_held=set(), claims=ClaimManager(), materials=dict(choc=dict(kind="chocolate")),
                items={"01": dict(skewer="rod", marshmallow="marsh", phase="assembled")},
                sandwiches={1: dict(bottom="bottom", chocolate="choc", skewer="01", top=None)},
                sessions=NS(allow_underdone_reheat=False), chocolate_enabled=True)
        rt.body = lambda name: 1
        rt.pos = lambda name: np.array([.6, -.18, .03])
        rt.attached = lambda: set()
        rt.roast_ok = lambda key: True
        rt.facts = lambda key, attached: dict(on_rack_geometry=False, skewer_held=False, mounted=True, heated=False,
                                              out_of_holder=True)
        rt.sandwich_facts = lambda slot, *args: dict(satisfied=False, checks=dict(checks))
        rt.goal = lambda held=None: dict(slots={1: dict(satisfied=finished, observed_binding=dict(skewer="01"))})
        rt.placed = lambda name, support, held=None: (
            dict(satisfied=marsh_status == "stable", status=marsh_status, support=dict(supported=True))
            if name == "marsh" else dict(satisfied=False, status="not_placed", support=dict(supported=False)))
        return rt

    def offered(self, rt):
        rules = NS(runtime=rt, binding_diagnostics={}, resources=lambda *args: [],
                   partner_skewer_withheld=lambda *args: False)
        base = dict(actor="0", side="human", task="RecoverReleasedSkewer")
        return RepairRules.bind_repair(rules, "0", base, set(), None)

    def test_marshmallow_off_board_offers_native_rod_recovery_for_reassembly(self):
        rows = self.offered(self.runtime(slot_xy=False))
        self.assertEqual([(row["item"], row["plate"]) for row in rows], [("01", 1)])

    def test_valid_plated_rod_is_not_offered(self):
        self.assertEqual(self.offered(self.runtime(slot_xy=True)), [])

    def test_rod_of_a_natively_finished_smore_is_never_offered(self):
        rt = self.runtime(slot_xy=False, finished=True)
        self.assertEqual(self.offered(rt), [])
        rules_diag = [row for row in self.diagnostics(rt) if row["item"] == "01"]
        self.assertEqual(rules_diag[0]["reason"], "part of a completed s'more")

    def test_bumped_rod_still_settling_on_its_base_waits(self):
        rt = self.runtime(slot_xy=False, marsh_status="settling")
        self.assertEqual(self.offered(rt), [])
        self.assertIn("settling", [row for row in self.diagnostics(rt) if row["item"] == "01"][0]["reason"])
        rows = self.offered(self.runtime(slot_xy=False, marsh_status="not_placed"))
        self.assertEqual([(row["item"], row["plate"]) for row in rows], [("01", 1)])

    def diagnostics(self, rt):
        rules = NS(runtime=rt, binding_diagnostics={}, resources=lambda *args: [],
                   partner_skewer_withheld=lambda *args: False)
        RepairRules.bind_repair(rules, "0", dict(actor="0", side="human", task="RecoverReleasedSkewer"), set(), None)
        return rules.binding_diagnostics[("0", "RecoverReleasedSkewer")]["excluded"]

    def knocked(self, own_slot=True, base_xy=(.6, -.18), speed=0.):
        """A roast-valid rod knocked off an intact base (bottom and chocolate still natively placed)."""
        rt = self.runtime(slot_xy=False, marsh_status="not_placed")
        if not own_slot:
            rt.sandwiches[1]["skewer"] = None
            rt.items["01"]["phase"] = "displaced"
        positions = dict(choc=np.array([*base_xy, .02]), bottom=np.array([*base_xy, .01]))
        rt.pos = lambda name: positions.get(name, np.array([.6, -.18 + .05, .02]))
        rt.sandwich_facts = lambda slot, *args: dict(satisfied=False, checks=dict(
            bottom=True, chocolate=True, marsh=False, axis_horizontal=True, mounted_geometry=True, slot_xy=False))
        rt.speed = lambda name: speed
        return rt

    def test_knocked_rod_on_its_own_intact_base_is_restored_in_place(self):
        rows = self.offered(self.knocked())
        self.assertEqual([(row["item"], row["plate"], row.get("restore_in_place")) for row in rows],
                         [("01", 1, True)])
        self.assertIn("in place", rows[0]["intended_effect"])

    def test_displaced_rod_returns_to_the_nearby_intact_empty_base_only(self):
        rows = self.offered(self.knocked(own_slot=False))
        self.assertEqual([(row["item"], row["plate"], row.get("restore_in_place")) for row in rows],
                         [("01", 1, True)])
        rows = self.offered(self.knocked(own_slot=False, base_xy=(.2, .3)))
        self.assertEqual([(row["item"], row.get("restore_in_place")) for row in rows], [("01", None)])

    def test_restore_waits_while_a_robot_hand_is_over_the_rod(self):
        rt = self.knocked()
        rt.resolved, rt.surface = dict(skewer=dict(length_m=.4)), 0.
        rt.robot_geometry_at = lambda footprint, low, high: True
        self.assertEqual(self.offered(rt), [])
        self.assertIn("Robot hand is over this rod", self.diagnostics(rt)[0]["reason"])
        rt.robot_geometry_at = lambda footprint, low, high: False
        rt.recovery_wait_reason = lambda name: None
        self.assertEqual([row.get("restore_in_place") for row in self.offered(rt)], [True])

    def test_restore_waits_while_the_rod_still_moves(self):
        rt = self.knocked(speed=.05)
        self.assertEqual(self.offered(rt), [])
        self.assertIn("still moving", self.diagnostics(rt)[0]["reason"])


if __name__ == "__main__":
    unittest.main()
