"""Partner raw-supply access (narrowed) and the held-rod rack fixes (from an H+R run).

Only the partner's RAW supply is restricted: crackers/chocolate still in the partner's supply are Human candidates
only under an open explicit partner request for that kind (communication OFF: never); raw skewers come from the own
stand only. Removing, recovering or finishing a partner rod and re-picking a partner piece already out of its supply
are shared work. No physics episode, no model call.
"""
from types import SimpleNamespace as NS
import unittest

import numpy as np

from scripts.run.smores.human_requests import PartnerRequestTracker
from cooke.tasks.smores import partner_access as access
from cooke.tasks.smores.common import HeatSessionTracker
from cooke.tasks.smores.task import FlatSkills
from cooke.tasks.smores.rules import GrillTaskRules
from cooke.tasks.smores.runtime import GrillRuntime

from test_smores_human_source_selection import fixture as material_fixture, rules_fixture

REQUESTS = dict(skewer="Could you take my marshmallow off the heat?",
                cracker="Could you place a cracker on the board?",
                chocolate="Can you add the chocolate to that base?")


def human_actor(attached=None):
    return dict(id="0", side="human", kind="human", human=NS(attached=dict(attached or {})), current=None)


def say(rt, text, *, dialogue=True, t=1.0):
    tracker = PartnerRequestTracker(dialogue_enabled=dialogue, emit=rt.events.append)
    tracker.ingest([NS(t=t, text=text)], t)
    return tracker


def skewer_rules(*, phase="on_rack", attached=None, held=None):
    actor = human_actor(attached)
    rt = NS(actors=[actor], events=[], package=dict(runtime={}), rack_cfg=dict(reach_by_side={}),
            rack_line=NS(positions=[NS(index=1), NS(index=2)]), item_dose=lambda key: 0., K=4,
            rack_eligible=lambda key: True, rack_occupancy=lambda: [], rack_free=lambda index, attached: True)
    rules = GrillTaskRules.__new__(GrillTaskRules)
    rules.runtime, rules.actors, rules.binding_diagnostics = rt, [actor], {}
    rules.items = {"R01": dict(side="robot", phase=phase, rack=1, skewer="robot_skewer_01", k=1, spare=False),
                   "01": dict(side="human", phase=phase, rack=2, skewer="human_skewer_01", k=1, spare=False)}
    return rules, rt


class RobotSkewerAccess(unittest.TestCase):
    def removable(self, rules):
        return sorted(row["item"] for row in rules.bind_remove("0", dict(task="RemoveFromRack"), set(), None))

    def test_partner_rods_on_the_heater_are_shared_work(self):
        rules, rt = skewer_rules()
        self.assertEqual(self.removable(rules), ["01", "R01"])
        self.assertNotIn(("0", "RemoveFromRack"), rules.binding_diagnostics)

    def test_a_ready_rod_is_bound_before_a_fallen_one(self):
        """An H-R run: the fallen rod (highest dose) was bound first and refused as unusable; the ready rod never
        came. A usable rod comes first; an unusable one is bound only when no usable rod is in reach."""
        rules, rt = skewer_rules()
        doses = {"R01": 95., "01": 40.}
        rt.item_dose = doses.__getitem__
        state = {"R01": dict(terminal=None, violations=[]), "01": dict(terminal=None, violations=[])}
        rt.sessions = NS(state=state)
        fallen = set()
        rt.item_fallen = lambda key: key in fallen

        def bound():
            return [row["item"] for row in rules.bind_remove("0", dict(task="RemoveFromRack"), set(), None)]

        self.assertEqual(bound(), ["R01", "01"])
        fallen.add("R01")
        self.assertEqual(bound(), ["01"])
        fallen.clear()
        state["R01"]["terminal"] = "failed_roast"
        self.assertEqual(bound(), ["01"])
        state["01"]["violations"] = ["entry"]
        self.assertEqual(bound(), ["R01", "01"])

    def test_communication_off_still_shares_the_heater(self):
        rules, rt = skewer_rules()
        say(rt, REQUESTS["skewer"], dialogue=False)
        self.assertEqual(rt.events, [])
        self.assertEqual(self.removable(rules), ["01", "R01"])

    def test_raw_skewers_come_from_the_own_stand_only(self):
        rules, rt = skewer_rules(phase="supply")
        rt.N, rt.usable_material = 3, lambda key: True
        rows = rules.bind_take("0", dict(task="TakeLoadedSkewer"), set(), None)
        self.assertEqual([row["item"] for row in rows], ["01"])
        say(rt, REQUESTS["skewer"])
        rows = rules.bind_take("0", dict(task="TakeLoadedSkewer"), set(), None)
        self.assertEqual([row["item"] for row in rows], ["01"])

    def test_held_robot_rod_can_still_be_placed(self):
        rules, rt = skewer_rules(phase="held_loaded", attached={"robot_skewer_01": ("r", np.zeros(3), np.eye(3))})
        rows = rules.bind_rack("0", dict(task="PlaceOnRack"), {"robot_skewer_01"}, "R01")
        self.assertEqual({row["item"] for row in rows}, {"R01"})

    def test_place_by_side_limits_placement_not_retrieval(self):
        rules, rt = skewer_rules(phase="held_loaded", attached={"robot_skewer_01": ("r", np.zeros(3), np.eye(3))})
        rt.rack_cfg["place_by_side"] = {"human": []}
        self.assertEqual(rules.bind_rack("0", dict(task="PlaceOnRack"), {"robot_skewer_01"}, "R01"), [])
        rules2, rt2 = skewer_rules()
        rt2.rack_cfg["place_by_side"] = {"human": []}
        self.assertEqual(self.removable(rules2), ["01", "R01"])

    def test_robot_actor_is_unaffected(self):
        rules, rt = skewer_rules()
        rules.actors[0]["kind"] = "robot"
        self.assertEqual(self.removable(rules), ["01", "R01"])

    def test_human_partner_rods_are_shared_work(self):
        rules, rt = skewer_rules()
        rt.actors.append(dict(id="1", side="robot", kind="human"))
        self.assertEqual(self.removable(rules), ["01", "R01"])

    def test_human_partner_materials_follow_the_same_rule(self):
        for kind in ("cracker", "chocolate"):
            with self.subTest(kind=kind):
                rt, name = RobotMaterialAccess.runtime(None, kind)
                rt.actors.append(dict(id="1", side="robot", kind="human"))
                self.assertTrue(rt.partner_supply_withheld(name, "human"))
                self.assertFalse(rt.partner_supply_withheld(name, "robot"))
                rt._supply.discard(name)
                rt._repick.add(name)
                self.assertFalse(rt.partner_supply_withheld(name, "human"))


class RobotMaterialAccess(unittest.TestCase):
    def runtime(self, kind):
        rt = material_fixture()
        rt.actors, rt.events = [human_actor()], []
        rt.material_used.update(("a_flatter", "b_higher"))
        if kind == "chocolate":
            rt.materials["d_chocolate"]["source_side"] = "robot"
        return rt, ("c_robot_flat" if kind == "cracker" else "d_chocolate")

    def test_each_kind_blocked_in_supply_without_request_and_shared_out_of_it(self):
        for kind in ("cracker", "chocolate"):
            with self.subTest(kind=kind):
                rt, name = self.runtime(kind)
                self.assertTrue(rt.partner_supply_withheld(name, "human"))
                self.assertIsNone(rt.material_name(kind, side="human", human_proxy=True))
                rt._supply.discard(name)
                rt._repick.add(name)
                self.assertFalse(rt.partner_supply_withheld(name, "human"))

    def test_each_kind_allowed_with_request(self):
        for kind in ("cracker", "chocolate"):
            with self.subTest(kind=kind):
                rt, name = self.runtime(kind)
                say(rt, REQUESTS[kind])
                self.assertFalse(rt.partner_supply_withheld(name, "human"))
                self.assertEqual(rt.material_name(kind, side="human", human_proxy=True), name)
                other = "chocolate" if kind == "cracker" else "cracker"
                rt2, name2 = self.runtime(other)
                say(rt2, REQUESTS[kind])
                self.assertTrue(rt2.partner_supply_withheld(name2, "human"))

    def test_each_kind_blocked_with_communication_off(self):
        for kind in ("cracker", "chocolate"):
            with self.subTest(kind=kind):
                rt, name = self.runtime(kind)
                say(rt, REQUESTS[kind], dialogue=False)
                self.assertTrue(rt.partner_supply_withheld(name, "human"))

    def test_robot_selection_and_held_robot_material_unaffected(self):
        rt, name = self.runtime("cracker")
        self.assertEqual(rt.material_name("cracker", side="robot"), "e_robot_high")
        rules, actor = rules_fixture(rt)
        actor["human"].attached[name] = ("l", np.zeros(3), np.eye(3))
        rt._held.add(name)
        row = rules.bind_assembly("0", dict(task="PlaceBottomCracker"), {name}, None)[0]
        self.assertEqual((row["material"], row.get("resume_held")), (name, True))

    def test_unknown_request_grants_the_kind_it_names(self):
        events = []
        PartnerRequestTracker(dialogue_enabled=True, emit=events.append).ingest(
            [NS(t=1., text="Could you pick up my skewer from the counter?")], 1.)
        self.assertIn("skewer", access.granted_kinds(events))


class HeldRodRackFixes(unittest.TestCase):
    SLOT = dict(index=1, skewer_center_xyz_m=[.35, .205, .1125], grasp_xyz_m=[.185, .205, .1125],
                axis_xyz=[1., 0., 0.], by_placer=dict(
                    human=dict(skewer_center_xyz_m=[.35, .205, .1125], grasp_xyz_m=[.185, .205, .1125],
                               grasp_tip_xyz_m=[.515, .205, .1125], axis_xyz=[1., 0., 0.]),
                    robot=dict(skewer_center_xyz_m=[.35, .205, .1125], grasp_xyz_m=[.515, .205, .1125],
                               grasp_tip_xyz_m=[.185, .205, .1125], axis_xyz=[-1., 0., 0.])))

    def skills(self):
        s = FlatSkills.__new__(FlatSkills)
        s.resolved, s.surface, s.grip_site = dict(rack=dict(slots=[self.SLOT])), -.015, {}
        s.band = NS(side="human")
        return s

    def test_blunt_grip_keeps_own_pose(self):
        placer, R, centre, grip = self.skills().held_rack_pose(1, "robot_skewer_01")
        self.assertEqual(placer, "human")
        np.testing.assert_allclose(R[:, 0], [1., 0., 0.], atol=1e-9)
        np.testing.assert_allclose(grip, [.185, .205, .0975])

    def test_pointed_end_grip_places_that_end_toward_the_person(self):
        s = self.skills()
        s.grip_site["robot_skewer_01"] = "grasp_tip"
        placer, R, centre, grip = s.held_rack_pose(1, "robot_skewer_01")
        self.assertEqual(placer, "robot")
        np.testing.assert_allclose(R[:, 0], [-1., 0., 0.], atol=1e-9)
        np.testing.assert_allclose(grip, s.rack_grip(1))
        np.testing.assert_allclose(centre + R[:, 0] * .165, grip, atol=1e-9)

    def test_held_rod_in_admitted_open_heat_interval_stays_rack_eligible(self):
        rt = GrillRuntime.__new__(GrillRuntime)
        rt.sessions = HeatSessionTracker(["R01"], 20., 60., allow_underdone_reheat=True)
        rt.items = dict(R01=dict(skewer="robot_skewer_01", phase="held_removed"))
        rt.terminal_material = lambda key: False
        held = {"robot_skewer_01"}
        rt.attached = lambda: set(held)
        self.assertTrue(rt.rack_eligible("R01"))
        rt.sessions.update(1., dict(R01=True), dict(R01=0.), .01)
        self.assertTrue(rt.rack_eligible("R01"))
        held.clear()
        self.assertFalse(rt.rack_eligible("R01"))
        held.add("robot_skewer_01")
        rt.sessions.update(2., dict(R01=False), dict(R01=1.), .01)
        self.assertTrue(rt.rack_eligible("R01"))
        rt.sessions.state["R01"]["violations"].append(3.)
        rt.sessions.state["R01"]["heated"] = True
        rt.sessions.state["R01"]["intervals"].append(dict(entry_t=3., admitted=False, exit_t=None))
        self.assertFalse(rt.rack_eligible("R01"))


if __name__ == "__main__":
    unittest.main()
