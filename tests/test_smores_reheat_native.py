"""Compact native bodies and real runtime/rule callbacks; no model calls or episode rollout.

Pose/contact/grasp inputs in these fixtures are declared test inputs, not a
claim that a Human motion or an evaluated Robot rerack was executed.
"""

from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import mujoco

from test_smores_free_board import fixture as board_fixture
from test_smores_thermal_native import fixture as heat_fixture
from cooke.tasks.smores.common import (
    ClaimManager,
    DropLedger,
    HeatSessionTracker,
    MaterialRecovery,
    RackLine,
    RackPosition,
    ThermalComposite,
)
from cooke.tasks.smores.runtime import GrillRuntime, load_package
from cooke.tasks.smores.task import FlatRules
from cooke.tasks.smores.rules import BindingUnavailable
from cooke.tasks.smores.robot_observer import GrillHRObserver

ROOT = Path(__file__).resolve().parents[1]


def intervals(rt, doses=(10, 35)):
    rt.sessions = HeatSessionTracker(rt.items, 30, 90, allow_underdone_reheat=True)
    for i, dose in enumerate(doses):
        rt.sessions.update(i * 20, dict.fromkeys(rt.items, True), dict.fromkeys(rt.items, dose - 1), 0.01)
        rt.sessions.update(i * 20 + 1, dict.fromkeys(rt.items, False), dict.fromkeys(rt.items, dose), 0.01)


def rules_fixture():
    rt = board_fixture()
    intervals(rt, (10,))
    rt.package = load_package(ROOT / "configs/tasks/smores/engine")
    rt.rack_cfg = rt.package["runtime"]["rack"]
    rt.rack_line = RackLine([RackPosition(1, 0, 0.03)], axis=1)
    rt.rack_contacts = lambda rod: [False, False]
    rt.rack_slots = {1: {}}
    rt.K, rt.sides, rt.tick_s, rt.fail = 1, ("human",), 0.01, None
    rt.events, rt.leases = [], {}
    rt.resolved.update(sides={"human": {"holder": {"rail_height_m": 0.1}}}, rack={"rod_axis_z_m": 0.3})
    rt.discard = dict(center_xy_m=[10, 10], size_xyz_m=[1, 1, 0.1])
    rt.putdown = {"human": rt.discard}
    rt.items["0"].update(side="human", spare=False, k=0, phase="held_removed", rack=None, outcome=None)
    rt.heat_marsh.last_heated = {"marsh0": False}
    rt.material_accessible = lambda name, attached=None: False
    rt.item_dose = lambda key: rt.sessions.exit_dose(key) or 0
    actor = dict(id="0", side="human", kind="human", current=None, human=NS(attached={"rod0": ("r", None)}))
    rt.actors = [actor]
    rt._held = {"rod0"}
    return rt, FlatRules(rt, rt.actors)


class NativeReheat(unittest.TestCase):
    def test_real_thermal_callback_accumulates_outside_zero_then_valid_exit_and_fall(self):
        model, data, heat, _ = heat_fixture()
        rt = object.__new__(GrillRuntime)
        rt.model, rt.data, rt.prefix = model, data, ""
        rt.items = {
            "rod": dict(
                skewer="rod",
                marshmallow="food",
                weld="mount",
                phase="held_removed",
                failure=None,
                side="human",
                spare=False,
                plate=None,
            )
        }
        rt.actors, rt.events, rt.last_t, rt.tick_s = [], [], 0.0, 0.01
        rt.heat_marsh, rt.heat = heat, ThermalComposite(heat)
        rt._marsh_key = {"food": "rod"}
        rt.success_s, rt.fall_s, rt.params = 30, 90, heat.p
        rt.drops, rt.recovery = DropLedger(), MaterialRecovery()
        rt.sessions = HeatSessionTracker(rt.items, 30, 90, allow_underdone_reheat=True)

        def step(seconds):
            for _ in range(round(seconds / 0.01)):
                mujoco.mj_step(model, data)
                mujoco.mj_forward(model, data)
                rt.advance_thermal(data.time)

        def location(x):
            model.body_pos[model.body("rod").id, 0] = x
            data.qpos[0] = x
            mujoco.mj_forward(model, data)
            step(0.01)

        step(10)
        location(0.5)
        first = rt.item_dose("rod")
        step(2)
        self.assertAlmostEqual(rt.item_dose("rod"), first)
        self.assertTrue(rt.recoverable_underdone("rod"))
        self.assertEqual(rt.heat_report()["replacements"], 0)
        location(0)
        step(25)
        self.assertFalse(rt.roast_ok("rod"))
        location(0.5)
        self.assertTrue(rt.roast_ok("rod"))
        self.assertAlmostEqual(rt.sessions.state["rod"]["exit_dose"], first)
        self.assertGreater(rt.sessions.exit_dose("rod"), 35)
        location(0)
        step(56)
        self.assertTrue(rt.item_fallen("rod"))
        self.assertFalse(data.eq_active[model.equality("mount").id])
        self.assertFalse(rt.roast_ok("rod"))
        self.assertFalse(rt.rack_eligible("rod"))
        self.assertEqual(rt.heat_report()["replacements"], 1)
        self.assertEqual(len(rt.sessions.state["rod"]["intervals"]), 3)

    def test_actual_rules_offer_held_underdone_rack_without_fresh_fact(self):
        rt, rules = rules_fixture()
        observed, facts = rules.observe()
        self.assertIn(("rack_eligible", "marsh0"), facts)
        self.assertNotIn(("not_heat_started", "marsh0"), facts)
        info = rules.binding("0", "PlaceOnRack")
        self.assertEqual((info["item"], info["rack"]), ("0", 1))
        self.assertEqual(rules.pending_chains(), 1)
        self.assertEqual(rules.active_valid(), 1)
        self.assertEqual(rules.actor_plans(rt.data.time)[0].free_at, rt.data.time + rules.admission("0", "PlaceOnRack"))
        with self.assertRaises(BindingUnavailable):
            rules.binding("0", "PlaceOnRack", occupied={"rack/1"})
        rt._held.clear()
        rt.actors[0]["human"].attached.clear()
        with self.assertRaises(BindingUnavailable):
            rules.binding("0", "PlaceOnRack")

    def test_claimed_capacity_and_peer_holds_still_block(self):
        rt, rules = rules_fixture()
        rt.claims.reserve("actor:peer", rt.rack_line.keys(1), kind="transient", t=0)
        with self.assertRaises(BindingUnavailable):
            rules.binding("0", "PlaceOnRack")
        rt.claims = ClaimManager({})
        rt.K = 0
        with self.assertRaises(BindingUnavailable):
            rules.binding("0", "PlaceOnRack")
        rt.K = 1
        rt.actors.append(
            dict(id="1", side="human", kind="human", current=None, human=NS(attached={"rod0": ("l", None)}))
        )
        rt.actors[0]["human"].attached.clear()
        with self.assertRaises(BindingUnavailable):
            rules.binding("0", "PlaceOnRack")

    def test_recovered_underdone_supply_not_exhausted_but_terminal_losses_are(self):
        for phase in ("held_removed", "displaced"):
            rt, rules = rules_fixture()
            rt.items["0"]["phase"] = phase
            rt.check_supply(rt.data.time)
            self.assertIsNone(rt.fail)
        for cause in ("fall", "detach", "discard"):
            with self.subTest(cause=cause):
                rt, rules = rules_fixture()
                if cause == "fall":
                    rt._fallen.add("marsh0")
                elif cause == "detach":
                    rt.data.eq_active[rt.weld_id("0")] = False
                else:
                    rt.complete("DiscardSkewer", "0", rt.data.time, {}, {"actor": "0"})
                self.assertFalse(rt.rack_eligible("0"))
                self.assertTrue(rules.bind_discard("0", {"actor": "0", "task": "DiscardSkewer"}, {"rod0"}, "0"))
                rt.items["0"]["phase"] = "held_removed"
                rt.data.eq_active[rt.weld_id("0")] = True
                self.assertFalse(rt.rack_eligible("0"))
                rt.check_supply(rt.data.time)
                self.assertEqual(rt.fail["reason"], "supply_exhausted")

    def test_recovery_completion_exposes_real_followup_rack_action(self):
        rt, rules = rules_fixture()
        before = rt.sessions.snapshot()
        rt.items["0"]["phase"] = "displaced"
        rt.complete("RecoverReleasedSkewer", "0", rt.data.time, {}, {"actor": "0"})
        self.assertEqual(rt.items["0"]["phase"], "held_removed")
        self.assertEqual(rt.sessions.snapshot(), before)
        self.assertEqual(rules.binding("0", "PlaceOnRack")["item"], "0")
        self.assertFalse(rt.events[-1]["goal_credit"])

    def test_failed_valid_park_does_not_become_terminal_discard(self):
        rt, rules = rules_fixture()
        intervals(rt, (35,))
        before = rt.sessions.snapshot()
        rt.discard["center_xy_m"] = rt.pos("rod0")[:2].tolist()
        rt._held.clear()
        rt.actors[0]["human"].attached.clear()
        rt.abort("ParkHeldSkewer", "0", rt.data.time, {"actor": "0"}, "hand retreat incomplete")
        self.assertEqual(rt.items["0"]["phase"], "parked")
        self.assertTrue(rt.roast_ok("0"))
        self.assertEqual(rt.sessions.snapshot(), before)

    def test_admitted_reheat_can_overheat_without_prior_forbidden_interval(self):
        model, data, heat, _ = heat_fixture()
        sessions = HeatSessionTracker(["food"], 30, 90, allow_underdone_reheat=True)
        from test_smores_thermal_native import step, move_out

        step(model, data, heat, sessions, 10)
        move_out(model, data, heat, sessions)
        model.body_pos[model.body("rod").id, 0] = 0
        data.qpos[0] = 0
        mujoco.mj_forward(model, data)
        step(model, data, heat, sessions, 80.1)
        self.assertFalse(sessions.violated("food"))
        self.assertTrue(heat.judge("food")["fallen"])
        self.assertFalse(data.eq_active[model.equality("mount").id])
        self.assertFalse(sessions.roast_ok_at_exit("food", True))

    def test_native_goal_count_cache_and_single_cycle_equivalence(self):
        rt = board_fixture()
        self.assertEqual(rt.goal()["completed"], 1)
        intervals(rt, (10,))
        self.assertEqual(rt.goal()["completed"], 0)
        rt.sessions.update(20, {"0": True}, {"0": 11}, 0.01)
        self.assertEqual(rt.goal()["completed"], 0)
        rt.sessions.update(40, {"0": False}, {"0": 35}, 0.01)
        self.assertEqual(rt.goal()["completed"], 1)
        rt.events = []
        rt.items["0"]["phase"] = "discarded"
        self.assertEqual(rt.goal()["completed"], 0)
        rt.items["0"]["phase"] = "held_removed"
        self.assertEqual(rt.goal()["completed"], 0)

    def test_external_robot_observer_rerack_and_removal_share_latest_exit(self):
        rt, rules = rules_fixture()
        rt.actors, rt._held = [], set()
        rt.history.stable = lambda *args: True
        geometry = dict(
            mounted=True,
            out_of_holder=True,
            off_rack=True,
            heated=False,
            on_rack_geometry=True,
            skewer_held=False,
            marsh_held=False,
            rack_target_error_m=0.0,
            rack_target=1,
            in_discard=False,
        )
        rt.facts = lambda key, held: dict(geometry)
        rt.goal = lambda attached=None: dict(slots={})
        grip = NS(update=lambda now: {})
        observer = GrillHRObserver(rt, grip)
        observer.step(3)
        self.assertEqual(rt.items["0"]["phase"], "on_rack")
        rt.sessions.update(4, {"0": True}, {"0": 11}, 0.01)
        self.assertFalse(rt.sessions.violated("0"))
        rt.sessions.update(30, {"0": False}, {"0": 35}, 0.01)
        geometry.update(on_rack_geometry=False, skewer_held=True)
        grip.update = lambda now: {rt.body("rod0"): "r"}
        observer.step(31)
        self.assertEqual(rt.items["0"]["phase"], "held_removed")
        self.assertEqual(rt.items["0"]["dose_out"], 35)
        self.assertTrue(rt.roast_ok("0"))
        rt.sessions.mark_unusable("0", "discarded", 32)
        geometry.update(on_rack_geometry=True, skewer_held=False)
        grip.update = lambda now: {}
        observer.step(33)
        self.assertFalse(rt.roast_ok("0"))


if __name__ == "__main__":
    unittest.main()
