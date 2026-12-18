"""Human Park capacity and partner-at-base narrowing (an H+R run, sim 66.15 s).

ParkHeldSkewer 02 had no exit: the rod drawn off the rack stopped just in front
of the heater hood, which reaches toward the body, so every own-side departure
swept the hood; the ingredient-mat put-down region was already full (rod 01 lay across
both lanes) and the supply-board holder came only after four assisted previews.

Small fixtures below are artificial geometry, not recipe evidence. Execution
belongs to the Slurm unit allocation.
"""
from types import SimpleNamespace as NS
import unittest

import mujoco
import numpy as np

from cooke.tasks.smores.discard_motion import Box, DiscardMotion, RETRACT_MAX_M
from cooke.tasks.smores.recovery_motion import SmoresRecoveryMotion
from cooke.tasks.smores.recovery_procedure import heater_exit
from cooke.tasks.smores.task import FlatRuntime

ZONE = dict(center_xy_m=[.68, -.40], size_xyz_m=[.145, .1, 0.], rod_axis_xy=[0., 1.],
            lanes_xy_m=[[.65, -.40], [.71, -.40]], rod_end_past_table_y_m=.02)
BASE = np.array([0., .402, 0.])
START = np.array([.259, .1155, .17])


def hood(center=(.35, .30, .12), half=(.033, .17, .06)):
    center = np.asarray(center, float)
    return NS(rot=np.eye(3), half=np.asarray(half, float), local=lambda p: np.asarray(p, float)-center,
              contains=lambda p: bool(np.all(np.abs(np.asarray(p, float)-center) <= np.asarray(half))))


def motion(zone=hood(), occupied=()):
    m = DiscardMotion.__new__(DiscardMotion)
    m.used, m.temporary, m.drop_clearance_m, m.hand, m.task = set(), None, .012, "r", "ParkHeldSkewer"
    m.soft_wrist_goal = True
    m.grasp = ("r", np.array([.165, 0., 0.]), np.eye(3))
    m.binding = dict(actor="0")
    payload = [Box("rod", np.zeros(3), np.eye(3), np.array([.2, .0015, .0015]), "rod", 1),
               Box("food", np.zeros(3), np.eye(3), np.array([.0175, .0175, .0175]), "food", 2)]

    def obstacle(pose, data=None, include_self=False, allow_support_contact=False):
        hit = any(np.linalg.norm(pose[0][:2]-np.asarray(xy)) < 1e-6 for xy in occupied)
        return "rod intersects parked rod" if hit else None
    m.scene = NS(payload=payload, last_blocker=None, obstacle=obstacle, landing=lambda pose: None, external=[])
    m.snapshot = lambda: (START.copy(), np.eye(3))
    m.zone = lambda: ZONE
    m.authored_rotation = lambda: np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    human = NS(frame=NS(point=lambda p: np.asarray(p, float)),
               natural=NS(stance=lambda: np.array([0., .402, 0., 1.])))
    m.s = NS(data=NS(xpos=np.array([np.zeros(3), BASE]), qpos=np.zeros(4)),
             model=NS(body=lambda name: NS(id=1)), heat_zone=lambda: zone, surface=0., human=human,
             lateral=lambda h, point: float(point[0]),
             stance_beside_home=lambda h, lateral: np.array([lateral, .402, 0., 1.]), runtime=NS())
    return m


class HeaterExit(unittest.TestCase):
    def test_shortest_way_out_is_away_from_a_hood_that_reaches_toward_the_body(self):
        rod = np.c_[np.linspace(.059, .459, 41), np.full(41, .1155), np.full(41, .17)]
        food = np.array([[.259, .133, .17]])
        distance, direction = heater_exit(hood(), np.vstack([rod, food]))
        np.testing.assert_allclose(direction, [0., -1., 0.], atol=1e-9)
        self.assertAlmostEqual(distance, .1155-.105, places=6)
        self.assertIsNone(heater_exit(hood(), np.vstack([rod[[0, -1]], food])))
        toward = (BASE-START)[:2]/np.linalg.norm((BASE-START)[:2])
        self.assertLess(float(direction[:2] @ toward), 0.)

    def test_clear_payload_has_no_exit_and_points_beside_the_footprint_do_not_count(self):
        self.assertIsNone(heater_exit(hood(), np.array([[.259, -.2, .17]])))
        self.assertIsNone(heater_exit(hood(), np.array([[.35, .30, .30]])))
        distance, direction = heater_exit(hood(), np.array([[.35, .14, .1], [.6, .2, .1]]))
        np.testing.assert_allclose(direction, [0., -1., 0.], atol=1e-9)
        self.assertAlmostEqual(distance, .14-.105, places=6)


class HeaterExitCandidates(unittest.TestCase):
    def test_heater_exit_options_follow_the_authored_ones_and_leave_away_from_the_hood(self):
        ids = [i for i, _ in motion().candidates()]
        self.assertEqual(ids[:2], ["procedure/0", "procedure/1"])
        exits = [i for i in ids if i.startswith("heater_exit/")]
        self.assertTrue(exits)
        self.assertLess(ids.index(exits[-1]), min(ids.index(i) for i in ids if i.startswith("retract/")))
        for identifier, route in motion().candidates(families=("heater_exit",)):
            first = route[0]["pose"][0]
            self.assertTrue(route[0].get("withdraw"), identifier)
            self.assertLess(first[1], START[1])
            self.assertAlmostEqual(first[2], START[2], places=9)
            self.assertLessEqual(np.linalg.norm(first-START), RETRACT_MAX_M+1e-9)
            self.assertTrue(route[-1].get("lower"))
            self.assertTrue(any(np.allclose(route[-1]["pose"][0][:2], lane) for lane in ZONE["lanes_xy_m"]))

    def test_no_heater_exit_far_from_the_heater_or_on_an_occupied_lane(self):
        far = hood(center=(5., 5., 5.))
        self.assertFalse([i for i, _ in motion(zone=far).candidates() if i.startswith("heater_exit/")])
        ids = [i for i, _ in motion(occupied=ZONE["lanes_xy_m"]).candidates(families=("heater_exit",))]
        self.assertEqual(ids, [])


class FakeMotion:
    def __init__(self, name, families_ids, cell=None):
        self.name, self.families_ids = name, families_ids
        self.task, self.temporary = "ParkHeldSkewer", (dict(cell=cell, support="board") if cell else None)

    def candidates(self, families=("procedure", "heater_exit", "retract", "retract_wide"), lane_limit=2):
        for family in ("procedure", "heater_exit", "retract", "retract_wide"):
            if family in families:
                for identifier in self.families_ids.get(family, ()):
                    yield identifier, [dict(family=family)]


class ParkOrder(unittest.TestCase):
    def service(self, holders):
        region = FakeMotion("region", dict(procedure=["procedure/0", "procedure/1"],
                                            retract=["retract/1/0.120/authored"],
                                            retract_wide=["retract/1/0.300/authored"]))
        s = SmoresRecoveryMotion.__new__(SmoresRecoveryMotion)
        s.motion = region
        s._holders = holders
        return s

    def test_vacant_holders_are_ordinary_park_candidates_before_wide_retracts(self):
        holders = [FakeMotion("h1", dict(procedure=["procedure/0"], heater_exit=["heater_exit/0/current"]), "slot_01"),
                   FakeMotion("h3", dict(procedure=["procedure/0"], heater_exit=["heater_exit/0/current"]), "slot_03")]
        rows = [(c.name, i) for c, i, _ in self.service(holders).normal_candidates({})]
        self.assertEqual(rows, [("h1", "holder/slot_01/procedure/0"), ("h1", "holder/slot_01/heater_exit/0/current"),
                                ("h3", "holder/slot_03/procedure/0"),
                                ("region", "procedure/0"), ("region", "procedure/1"),
                                ("region", "retract/1/0.120/authored"),
                                ("h3", "holder/slot_03/heater_exit/0/current"),
                                ("region", "retract/1/0.300/authored")])
        self.assertEqual(len(rows), len(set(rows)))

    def test_assisted_stage_never_repeats_a_previewed_holder_route(self):
        holders = [FakeMotion("h1", dict(procedure=["procedure/0", "procedure/1"]), "slot_01")]
        s = self.service(holders)
        s._previewed = {"holder/slot_01/procedure/0"}
        rows = [i for _, i, _ in s._holder_candidates(("heater_exit", "procedure", "retract", "retract_wide"))]
        self.assertEqual(rows, ["holder/slot_01/procedure/1"])

    def test_discard_and_temporary_segments_keep_the_plain_search(self):
        s = self.service([])
        s.motion.task = "DiscardSkewer"
        rows = [i for _, i, _ in s.normal_candidates({})]
        self.assertEqual(rows, ["procedure/0", "procedure/1", "retract/1/0.120/authored", "retract/1/0.300/authored"])


def two_bases(tips_y=(-.02, .04), tip_x=.0, tip_z=.06):
    """Two started bases 6.7 cm apart along y and one Robot arm whose open fingers straddle base 1."""
    a, b = tips_y
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
      <geom name="flat_board_floor" type="box" pos="0 0 -.01" size=".4 .3 .01"/>
      <body name="base1" pos="0 0 .003"><freejoint/><geom type="box" size=".0235 .0235 .003" mass=".01"/></body>
      <body name="base2" pos="0 .067 .003"><freejoint/><geom type="box" size=".0235 .0235 .003" mass=".01"/></body>
      <body name="rig" pos="0 0 0">
        <body name="yam_arm_base" pos=".4 0 0"><geom type="box" size=".03 .03 .03"/>
          <body name="yam_arm_link" pos="0 0 .25"><geom type="box" size=".02 .02 .02"/>
            <body name="yam_arm_tip_a" pos="{tip_x-.4} {a} {tip_z-.25}"><geom type="box" size=".005 .005 .02"/></body>
            <body name="yam_arm_tip_b" pos="{tip_x-.4} {b} {tip_z-.25}"><geom type="box" size=".005 .005 .02"/></body>
          </body>
        </body>
      </body>
      </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    rt = object.__new__(FlatRuntime)
    rt.model, rt.data, rt.prefix, rt._cache, rt.items = model, data, "", {}, {}
    rt.materials = {n: dict(kind="cracker", size_xyz_m=[.047, .047, .006], source_side="robot")
                    for n in ("base1", "base2")}
    rt.sandwiches = {1: dict(bottom="base1", chocolate=None, skewer=None, top=None),
                     2: dict(bottom="base2", chocolate=None, skewer=None, top=None)}
    rt.external_held, rt._held = set(), set()
    rt.attached = lambda: set(rt._held) | set(rt.external_held)
    return rt


class PartnerHandAtOneBase(unittest.TestCase):
    def test_open_fingers_over_one_base_do_not_withhold_the_neighbour(self):
        rt = two_bases()
        self.assertTrue(rt.robot_geometry_at(*rt._layer_window(2)))
        self.assertEqual(rt.layer_partner_blockers(1, "human"), ["Robot hand"])
        self.assertEqual(rt.layer_partner_blockers(2, "human"), [])

    def test_hand_moved_to_the_neighbour_withholds_that_base_instead(self):
        rt = two_bases(tips_y=(.047, .087))
        self.assertEqual(rt.layer_partner_blockers(1, "human"), [])
        self.assertEqual(rt.layer_partner_blockers(2, "human"), ["Robot hand"])

    def test_hand_high_above_or_unstarted_neighbour(self):
        self.assertEqual(two_bases(tip_z=.40).layer_partner_blockers(1, "human"), [])
        rt = two_bases()
        rt.sandwiches[2]["bottom"] = None
        self.assertEqual(rt.layer_partner_blockers(1, "human"), ["Robot hand"])
        self.assertEqual(rt.layer_partner_blockers(2, "human"), [])


if __name__ == "__main__":
    unittest.main()
