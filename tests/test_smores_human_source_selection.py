"""Native source measurements and actual pre-binding Human/Robot routing.

Pose/velocity writes arrange small fixtures only. No recovery world is edited.
"""
from types import SimpleNamespace as NS
import unittest

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from cooke.tasks.smores.common import ClaimManager, REPICK, WASTE
from cooke.tasks.smores.rules import GrillTaskRules
from cooke.tasks.smores.runtime import GrillRuntime


def fixture(*, a_dimensions=None):
    specifications = [
        ("a_flatter", "cracker", "human", .003, 0.),
        ("b_higher", "cracker", "human", .00301436, 24.17),
        ("c_robot_flat", "cracker", "robot", .003, 0.),
        ("d_chocolate", "chocolate", "human", .030, 0.),
        ("e_robot_high", "cracker", "robot", .00301436, 24.17),
    ]
    materials, bodies = {}, []
    for index, (name, kind, side, height, angle) in enumerate(specifications):
        dimensions = [.034, .021, .007] if kind == "chocolate" else [.045, .045, .004]
        if name == "a_flatter" and a_dimensions is not None:
            dimensions = a_dimensions
        quaternion = Rotation.from_euler("y", angle, degrees=True).as_quat()[[3, 0, 1, 2]]
        numbers = lambda values: " ".join(map(str, values))
        bodies.append(f'<body name="{name}" pos="{index*.15} 0 {height}" '
            f'quat="{numbers(quaternion)}"><freejoint/><geom type="box" '
            f'size="{numbers(np.asarray(dimensions)/2)}" mass=".005"/></body>')
        materials[name] = dict(kind=kind, source_side=side, size_xyz_m=dimensions)
    model = mujoco.MjModel.from_xml_string('<mujoco><option gravity="0 0 0"/>'
        '<worldbody>'+''.join(bodies)+'</worldbody></mujoco>')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    rt = GrillRuntime.__new__(GrillRuntime)
    rt.model, rt.data, rt.prefix = model, data, ""
    rt.materials, rt.claims, rt.material_used = materials, ClaimManager(), set()
    rt._held, rt._repick, rt._supply = set(), set(), set(materials)
    rt.attached = lambda: set(rt._held)
    rt.material_in_supply = lambda name: name in rt._supply
    rt.material_recovery_state = lambda name, attached=None: (REPICK if name in rt._repick else WASTE, "fixture")
    rt.package = dict(runtime=dict(human_source_selection=dict(height_tie_m=.001)))
    rt.N, rt.items = 4, {}
    rt.sandwiches = {1: dict(bottom=None, chocolate=None, skewer=None, top=None)}
    return rt


def arrange(rt, name, *, height=None, angle=None):
    joint = int(rt.model.body_jntadr[rt.body(name)])
    address = int(rt.model.jnt_qposadr[joint])
    if height is not None:
        rt.data.qpos[address+2] = height
    if angle is not None:
        rt.data.qpos[address+3:address+7] = Rotation.from_euler("y", angle, degrees=True).as_quat()[[3, 0, 1, 2]]
    mujoco.mj_forward(rt.model, rt.data)


def rules_fixture(rt, *, actor_kind="human", side="human", aid="0"):
    rules = GrillTaskRules.__new__(GrillTaskRules)
    actor = dict(id=aid, side=side, kind=actor_kind, human=NS(attached={}), current=None)
    rules.runtime, rules.actors, rules.items = rt, [actor], {}
    rules.binding_diagnostics = {}
    rules.preparation_state = lambda: dict(bases_committed=0, remaining_unclaimed_crackers=16,
        tops_needed=0, chocolates_committed=0)
    return rules, actor


class HumanSourceSelection(unittest.TestCase):
    def setUp(self):
        self.callback = mujoco.get_mjcb_contactfilter()
        mujoco.set_mjcb_contactfilter(None)

    def tearDown(self):
        mujoco.set_mjcb_contactfilter(self.callback)

    def choose(self, rt, **kwargs):
        return rt.material_name("cracker", side="human", human_proxy=True, **kwargs)

    def test_14um_height_noise_cannot_replace_settled_broad_face_in_same_height_group(self):
        rt = fixture()
        for displacement in (14.36e-6, -14.36e-6, 0.):
            with self.subTest(displacement=displacement):
                arrange(rt, "b_higher", height=.003+displacement)
                rt.materials = dict(reversed(tuple(rt.materials.items())))
                self.assertEqual(self.choose(rt), "a_flatter")
                if displacement > 0:
                    self.assertEqual(rt.material_name("cracker", side="human"), "b_higher")

    def test_recorded_source_tilts_favor_less_tilted_candidate_without_claiming_flat_goal(self):
        rt = fixture()
        arrange(rt, "a_flatter", angle=19.61157056675323, height=-.0036863985471975776)
        arrange(rt, "b_higher", angle=24.17097683546058, height=-.0029097833455005613)
        self.assertEqual(self.choose(rt), "a_flatter")
        self.assertEqual(rt.material_name("cracker", side="human"), "b_higher")

    def test_real_higher_layer_still_precedes_lower_flat_source(self):
        rt = fixture()
        arrange(rt, "b_higher", height=.0041)
        self.assertEqual(self.choose(rt), "b_higher")

    def test_settled_source_precedes_moving_peer_within_same_height_group(self):
        rt = fixture()
        joint = int(rt.model.body_jntadr[rt.body("a_flatter")])
        rt.data.qvel[int(rt.model.jnt_dofadr[joint])] = .06
        self.assertEqual(self.choose(rt), "b_higher")

    def test_actual_thin_axis_defines_broad_face(self):
        rt = fixture(a_dimensions=[.004, .045, .045])
        arrange(rt, "a_flatter", angle=90.)
        self.assertEqual(self.choose(rt), "a_flatter")

    def test_existing_claim_hold_used_kind_and_side_filters_remain_in_force(self):
        for excluded in ("claimed", "held", "used"):
            with self.subTest(excluded=excluded):
                rt = fixture()
                if excluded == "claimed":
                    rt.claims.reserve("actor:peer", ["material/a_flatter"], t=0., note="fixture peer lease")
                elif excluded == "held":
                    rt._held.add("a_flatter")
                else:
                    rt.material_used.add("a_flatter")
                self.assertEqual(self.choose(rt), "b_higher")
        rt = fixture()
        rt.material_used.update(("a_flatter", "b_higher"))
        self.assertIsNone(self.choose(rt))
        rt.package["runtime"]["human_partner_supply"] = dict(cracker=True)
        self.assertEqual(self.choose(rt), "c_robot_flat")
        rt.material_used.update(("c_robot_flat", "e_robot_high"))
        self.assertIsNone(self.choose(rt))

    def test_partner_supply_crackers_never_bind_for_the_human(self):
        rt = fixture()
        rt.material_used.update(("a_flatter", "b_higher"))
        rules, _ = rules_fixture(rt)
        try:
            rows = rules.bind_assembly("0", dict(task="PlaceBottomCracker"), set(), None)
        except Exception:
            rows = []
        self.assertEqual([row.get("material") for row in rows if row.get("material")], [])
        self.assertIsNone(rt.material_name("cracker", side="human", human_proxy=True))
        self.assertTrue(rt.partner_supply_withheld("c_robot_flat", "human"))
        rt._supply.discard("c_robot_flat")
        self.assertFalse(rt.partner_supply_withheld("c_robot_flat", "human"))
        rt._supply.add("c_robot_flat")
        self.assertFalse(rt.partner_supply_withheld("a_flatter", "human"))
        self.assertFalse(rt.partner_supply_withheld("e_robot_high", "robot"))
        self.assertEqual(rt.material_name("cracker", side="robot"), "e_robot_high")
        self.assertFalse(rt.partner_supply_withheld("d_chocolate", "human"))
        self.assertEqual(rt.material_name("chocolate", side="human", human_proxy=True), "d_chocolate")
        rt.materials["d_chocolate"]["source_side"] = "robot"
        self.assertTrue(rt.partner_supply_withheld("d_chocolate", "human"))
        self.assertIsNone(rt.material_name("chocolate", side="human", human_proxy=True))
        rt.package["runtime"]["human_partner_supply"] = dict(chocolate=True)
        self.assertFalse(rt.partner_supply_withheld("d_chocolate", "human"))

    def test_cold_repick_keeps_original_priority_over_fresh_sources(self):
        rt = fixture()
        rt._supply.remove("b_higher")
        rt._repick.add("b_higher")
        self.assertEqual(self.choose(rt), "b_higher")

    def test_opt_in_is_by_explicit_human_kind_for_both_supply_sides(self):
        for side, aid, expected in (("human", "0", "a_flatter"), ("robot", "1", "c_robot_flat")):
            with self.subTest(side=side):
                rt = fixture()
                rules, _ = rules_fixture(rt, side=side, aid=aid)
                info = rules.bind_assembly(aid, dict(task="PlaceBottomCracker"), set(), None)[0]
                self.assertEqual((info["item"], info["material"]), ("s01", expected))
        for kind in ("robot", "yam", None):
            with self.subTest(kind=kind):
                rt = fixture()
                rules, _ = rules_fixture(rt, actor_kind=kind, side="robot")
                self.assertEqual(rules.bind_assembly("0", dict(task="PlaceBottomCracker"), set(), None)[0]["material"],
                                 "e_robot_high")

    def test_bound_and_actually_held_material_identities_never_follow_a_new_source_ranking(self):
        rt = fixture()
        rules, actor = rules_fixture(rt)
        binding = rules.bind_assembly("0", dict(task="PlaceBottomCracker"), set(), None)[0]
        actor["current"] = dict(task="PlaceBottomCracker", item="s01", binding=dict(binding))
        arrange(rt, "a_flatter", angle=45.)
        arrange(rt, "b_higher", angle=0.)
        self.assertEqual(self.choose(rt), "b_higher")
        self.assertEqual(rules.binding_for_current(actor)["material"], "a_flatter")
        actor["human"].attached["a_flatter"] = ("l", np.zeros(3), np.eye(3))
        rt._held.add("a_flatter")
        resumed = rules.bind_assembly("0", dict(task="PlaceBottomCracker"), {"a_flatter"}, None)[0]
        self.assertEqual(resumed["material"], "a_flatter")
        self.assertTrue(resumed["resume_held"])

    def test_public_height_tolerance_is_bounded_and_robot_path_reads_no_new_measurements(self):
        rt = fixture()
        rt.package["runtime"]["human_source_selection"]["height_tie_m"] = 0.
        self.assertEqual(self.choose(rt), "b_higher")
        for invalid in (-.001, .002, float("nan")):
            with self.subTest(tolerance=invalid):
                rt.package["runtime"]["human_source_selection"]["height_tie_m"] = invalid
                with self.assertRaisesRegex(ValueError, "height_tie_m"):
                    self.choose(rt)
        rt.speed = lambda name: self.fail("legacy Robot/default chooser read new native measurements")
        self.assertEqual(rt.material_name("cracker", side="robot"), "e_robot_high")


if __name__ == "__main__":
    unittest.main()
