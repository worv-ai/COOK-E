"""Kitchen Cleanup task spec and predicates on synthetic observed states (CPU only, no MuJoCo scene).

Covers the spec loading (Test A), local dependencies (Test D), that success comes only from observed facts and never
from a finished motion (Test E), and that the goal and the progress count every subgoal once.

  PYTHONPATH=. python -m unittest tests.test_cleanup_rules
"""

import unittest

from cooke.state_engine.core.engine import RuntimeContext, StateEngine, StateSnapshot
from cooke.state_engine.core.schema import Recipe
from cooke.tasks.cleanup import rules as cr
from pathlib import Path

CLEANUP_FIXTURES = Path(__file__).resolve().parent / "fixtures/state_engine/kitchen_cleanup"


def clean_state(spec):
    """The finished table: everything at its destination, crumbs in the bin, stains wiped, tools home."""
    where = {n: o["dest"] for n, o in spec["objects"].items()}
    where.update({t: "table" for t in spec["tools"]})
    zones = list(spec["crumbs"]["zones"])
    crumbs = {f"crumb_{k}": "dustbin" for k in range(2 * len(zones))}
    return dict(
        holders={},
        where=where,
        bowl_contents={b: [] for b in cr.objects_of(spec, "bowl", "plate")},
        crumbs=crumbs,
        crumb_zone={c: zones[k % len(zones)] for k, c in enumerate(crumbs)},
        zone_blockers={z: [] for z in zones},
        stain_blockers={s: [] for s in spec["stains"]},
        stains={s: 1.0 for s in spec["stains"]},
        tools_home={t: True for t in spec["tools"]},
        aligned={n: True for n in spec.get("align", {})},
    )


def start_state(spec):
    """The start: nothing put away, leftovers in their bowls, crumbs loose, blockers over the zones and stains."""
    st = clean_state(spec)
    st["where"] = {n: "table" for n in st["where"]}
    leftovers = cr.objects_of(spec, "leftover")
    st["bowl_contents"] = {b: [p for p in leftovers if spec["objects"][p]["bowl"] == b] for b in st["bowl_contents"]}
    st["crumbs"] = {c: "loose" for c in st["crumbs"]}
    st["zone_blockers"] = {z: ["mustard_2"] for z in st["zone_blockers"]}
    st["stain_blockers"] = {s: ["mustard_2"] for s in st["stain_blockers"]}
    st["stains"] = {s: 0.0 for s in spec["stains"]}
    st["aligned"] = {n: False for n in spec.get("align", {})}
    return st


def snap(spec, state):
    return StateSnapshot(observed=state, facts=frozenset(cr.observed_facts(state, spec)),
                         unknown_predicates=cr.unknown_predicates(state), snapshot_id="test")  # fmt: skip


class SpecTest(unittest.TestCase):
    def setUp(self):
        self.spec = cr.load_spec(CLEANUP_FIXTURES)
        self.engine = StateEngine(Recipe("cleanup", cr.goal_facts(self.spec), {}))

    def test_a_spec_loads_every_kind_and_destination(self):
        self.assertEqual(set(self.spec["atomics"]), set(cr.KINDS))
        for name, obj in self.spec["objects"].items():
            for place in cr.members(self.spec, obj["dest"]):
                self.assertIn(place, self.spec["places"], name)
        bowls = set(cr.objects_of(self.spec, "bowl"))
        for name in cr.objects_of(self.spec, "leftover"):
            self.assertIn(self.spec["objects"][name]["bowl"], bowls)
        for stain, cfg in self.spec["stains"].items():
            if cfg.get("zone"):
                self.assertIn(cfg["zone"], self.spec["crumbs"]["zones"], stain)
        self.assertEqual(self.spec["objects"]["turner"]["dest"], "dish_tray")

    def test_goal_counts_each_subgoal_once(self):
        goal = cr.goal_facts(self.spec)
        self.assertEqual(len(goal), len(set(goal)))
        grouped = [f for fs in cr.goal_groups(self.spec).values() for f in fs]
        self.assertEqual(sorted(grouped), sorted(goal))

    def test_finished_table_reaches_the_goal(self):
        self.assertIs(
            self.engine.evaluate(cr.goal_facts(self.spec), snap(self.spec, clean_state(self.spec))).satisfied, True
        )

    def test_start_table_does_not(self):
        result = self.engine.evaluate(cr.goal_facts(self.spec), snap(self.spec, start_state(self.spec)))
        self.assertIs(result.satisfied, False)
        self.assertIn(("swept", "board"), result.missing)

    def test_d_sweep_waits_for_the_zone_to_be_cleared(self):
        st = start_state(self.spec)
        task = cr.grounded_task(
            "0", "Sweep_board", dict(item="hand_brush", tools=["hand_brush", "dustpan"], zone="board"), self.spec
        )
        ctx = RuntimeContext(["0"])
        self.assertIn(
            "missing cleared(board)", self.engine.blockers(task, "0", set(cr.observed_facts(st, self.spec)), ctx)
        )
        st["zone_blockers"]["board"] = []
        self.assertEqual(self.engine.blockers(task, "0", set(cr.observed_facts(st, self.spec)), ctx), [])

    def test_d_wipe_in_a_crumb_zone_waits_for_sweeping(self):
        st = start_state(self.spec)
        st["stain_blockers"]["stain_1"] = []
        task = cr.grounded_task("0", "Wipe_stain_1", dict(item="dish_towel", stain="stain_1", zone="bowls"), self.spec)
        ctx = RuntimeContext(["0"])
        self.assertIn(
            "missing swept(bowls)", self.engine.blockers(task, "0", set(cr.observed_facts(st, self.spec)), ctx)
        )
        for c, z in st["crumb_zone"].items():
            if z == "bowls":
                st["crumbs"][c] = "dustpan"
        self.assertEqual(self.engine.blockers(task, "0", set(cr.observed_facts(st, self.spec)), ctx), [])

    def test_d_a_stain_outside_any_zone_needs_only_a_clear_spot(self):
        task = cr.grounded_task("0", "Wipe_stain_2", dict(item="dish_towel", stain="stain_2"), self.spec)
        self.assertEqual(task.pre, [("spot_clear", "stain_2")])

    def test_d_two_actors_cannot_share_a_zone_or_a_tool(self):
        sweep = cr.grounded_task(
            "0", "Sweep_bowls", dict(item="hand_brush", tools=["hand_brush", "dustpan"], zone="bowls"), self.spec
        )
        wipe = cr.grounded_task("1", "Wipe_stain_1", dict(item="dish_towel", stain="stain_1", zone="bowls"), self.spec)
        self.assertIn("zone/bowls", set(sweep.resources) & set(wipe.resources))
        empty = cr.grounded_task("1", "EmptyDustpan_dustpan", dict(item="dustpan"), self.spec)
        self.assertIn("item/dustpan", set(sweep.resources) & set(empty.resources))

    def test_e_crumbs_swept_onto_the_floor_are_not_swept(self):
        st = clean_state(self.spec)
        zone = st["crumb_zone"][next(iter(st["crumbs"]))]
        in_zone = [c for c, z in st["crumb_zone"].items() if z == zone]
        allowed = int(self.spec["crumbs"].get("max_left", 0))
        for c in in_zone[: allowed + 1]:
            st["crumbs"][c] = "floor"
        self.assertNotIn(("swept", zone), cr.observed_facts(st, self.spec))
        st["crumbs"][in_zone[0]] = "dustpan"
        self.assertIn(("swept", zone), cr.observed_facts(st, self.spec))

    def test_d_dumping_needs_leftovers_and_stacking_an_empty_bowl(self):
        st = start_state(self.spec)
        facts = cr.observed_facts(st, self.spec)
        self.assertIn(("has_leftovers", "sauce_bowl"), facts)
        self.assertIn(("empty", "sauce_bowl_4"), facts)
        stack = cr.grounded_task("0", "StackDish_sauce_bowl", dict(item="sauce_bowl", dest="dish_tray"), self.spec)
        self.assertIn("missing empty(sauce_bowl)", self.engine.blockers(stack, "0", set(facts), RuntimeContext(["0"])))

    def test_d_a_leftover_out_of_its_bowl_and_not_in_a_bin_is_spilled(self):
        """A recorded run (seed 503): the robot's turkey bowl, dropped into the sauce basket, tipped its slices out
        there; on the table or the board, or in a place of another destination, a leftover is picked up."""
        shared = cr.load_spec(CLEANUP_FIXTURES / "task_shared5.yaml")
        st = clean_state(shared)
        piece = "turkey_bowl5_1"
        for place, spilled in (("table", True), ("board", True), ("sauce_bin", True), ("dish_tray", True),
                               ("dustbin", False), (None, False)):  # fmt: skip
            st["where"][piece] = place
            self.assertIs(("spilled", piece) in cr.observed_facts(st, shared), spilled, place)
        st["where"][piece] = "sauce_bin"
        st["bowl_contents"]["sauce_bowl_6"] = [piece]
        self.assertNotIn(("spilled", piece), cr.observed_facts(st, shared))

    def test_e_success_is_observed_not_assumed(self):
        """A finished motion with the object still in the hand, or resting elsewhere, is not a success."""
        st = start_state(self.spec)
        task = cr.grounded_task("0", "PutAway_mustard_2", dict(item="mustard_2", dest="red_bin"), self.spec)
        st["holders"]["mustard_2"] = ["person", "r"]
        self.assertIs(self.engine.evaluate(task.success, snap(self.spec, st)).satisfied, False)
        st["holders"] = {}
        st["where"]["mustard_2"] = "table"
        self.assertIs(self.engine.evaluate(task.success, snap(self.spec, st)).satisfied, False)
        st["where"]["mustard_2"] = "sauce_bin_green"
        self.assertIs(self.engine.evaluate(task.success, snap(self.spec, st)).satisfied, False)
        st["where"]["mustard_2"] = "sauce_bin_red_r"
        self.assertIs(self.engine.evaluate(task.success, snap(self.spec, st)).satisfied, True)

    def test_a_layout_with_one_shared_set_drops_the_other_sides_places(self):
        """make_cleanup_layouts.py shared: one put-away set; the robot side's places leave the spec, its own bin and
        dustpan (in the layout) stay, the goal is the same, and a place in no group is never dropped."""
        objects = {n: {} for n in self.spec["places"] if n not in ("sauce_bin_red_r", "sauce_bin_green_r",
                                                                   "dish_tray_r", "utensil_cup_r")}  # fmt: skip
        fitted = cr.fit_layout(self.spec, objects)
        self.assertEqual(cr.members(fitted, "red_bin"), ["sauce_bin_red"])
        self.assertEqual(cr.members(fitted, "dish_tray"), ["dish_tray"])
        self.assertEqual(cr.members(fitted, "dustbin"), ["dustbin", "dustbin_r"])
        self.assertIn("sauce_bin_red_r", self.spec["places"])
        self.assertEqual(cr.goal_facts(fitted), cr.goal_facts(self.spec))
        self.assertIs(cr.fit_layout(self.spec, {n: {} for n in self.spec["places"]}), self.spec)
        lacking = {n: {} for n in self.spec["places"] if n != "bread_shelf"}
        self.assertIn("bread_shelf", cr.fit_layout(self.spec, lacking)["places"])
        removed = {**{n: {} for n in self.spec["places"]}, "dish_tray_r": {"removed": True}}
        self.assertEqual(cr.members(cr.fit_layout(self.spec, removed), "dish_tray"), ["dish_tray"])

    def test_a_the_shared_resources_variant_loads_from_its_task_file(self):
        """task_shared.yaml (make_cleanup_layouts.py shared2): read with the folder's atomics, one of each put-away
        place, both sauces in the one bin with no sorting profile, both slices into a bin, one broom for two pans."""
        shared = cr.load_spec(CLEANUP_FIXTURES / "task_shared.yaml")
        self.assertEqual(shared["atomics"], self.spec["atomics"])
        self.assertIsNone(shared.get("preference"))
        self.assertEqual({o["dest"] for o in shared["objects"].values() if o["class"] == "sauce_bottle"}, {"sauce_bin"})
        self.assertEqual(shared["objects"]["bread_4"]["dest"], "dustbin")
        self.assertEqual(cr.members(shared, "dish_tray"), ["dish_tray"])
        self.assertEqual({s["broom"] for s in shared["sweep_sets"]}, {"hand_brush"})
        self.assertEqual(cr.pans(shared), ["dustpan", "dustpan_r"])
        self.assertEqual(len(cr.goal_facts(shared)), 39)
        self.assertEqual(len(cr.goal_facts(self.spec)), 42)

    def test_a_the_all_shared_variant_has_one_bin_and_no_hand_off(self):
        """task_shared3.yaml: one bin both use, one towel both use (no hand-off spot), a dustpan each:
        39 goal facts; the robot told it shares the bin and the towel."""
        s3 = cr.load_spec(CLEANUP_FIXTURES / "task_shared3.yaml")
        self.assertEqual(cr.bins(s3), ["dustbin"])
        self.assertEqual(cr.pans(s3), ["dustpan", "dustpan_r"])
        self.assertIsNone(cr.handoff_of(s3, "dish_towel"))
        self.assertEqual(len(cr.goal_facts(s3)), 39)
        self.assertIn("one bin", s3["robot_note"])
        self.assertIn("dish towel", s3["robot_note"])

    def test_a_the_real_table_wipes_and_does_not_sweep(self):
        """task_real.yaml (the YAM table is too narrow for the broom and two dustpans): v10's rules
        without the sweeping, no dustpan, 22 goal facts, reached by the finished table and not by the start."""
        real = cr.load_spec(CLEANUP_FIXTURES / "task_real.yaml")
        self.assertEqual(cr.pans(real), [])
        goal = cr.goal_facts(real)
        self.assertEqual(len(goal), 22)
        self.assertEqual(cr.goal_groups(real)["T3_sweeping"], [])
        engine = StateEngine(Recipe("cleanup_real", goal, {}))
        self.assertIs(engine.evaluate(goal, snap(real, clean_state(real))).satisfied, True)
        self.assertIs(engine.evaluate(goal, snap(real, start_state(real))).satisfied, False)
        align = cr.grounded_task("person", "AlignBoard_cutting_board", dict(item="cutting_board"), real)
        self.assertEqual(align.pre, [("clean", "board_smear")])
        v10 = cr.grounded_task("person", "AlignBoard_cutting_board", dict(item="cutting_board"), self.spec)
        self.assertIn(("swept", "board"), v10.pre)


    def test_a_v11_pair_roles_split_the_sweeping_by_side(self):
        """task_v11.yaml pair_roles: with two people the person sweeps the board's near half, the plates
        and the middle into his dustpan, the partner the board's far half into the robot side's, straight in (no lane
        through the plates, so his sweep holds no part of the person's side); each empties only his own pan; every other
        job is anyone's. No role (the person alone, the robot's runs, a task without the block): every sweep, and the
        zone's own lane."""
        v11 = cr.load_spec(CLEANUP_FIXTURES / "task_v11.yaml")
        person, partner = cr.pair_role(v11, "person"), cr.pair_role(v11, "partner")
        self.assertEqual((person["pan"], partner["pan"]), ("dustpan", "dustpan_r"))
        self.assertEqual(sorted(person["sweep"] + partner["sweep"]), sorted(v11["crumbs"]["zones"]))
        self.assertEqual(partner["sweep"], ["board_far"])
        self.assertTrue(cr.role_offers(partner, "Sweep_board_far"))
        self.assertFalse(cr.role_offers(person, "Sweep_board_far"))
        self.assertFalse(cr.role_offers(partner, "Sweep_board"))
        self.assertFalse(cr.role_offers(partner, "EmptyDustpan_dustpan"))
        self.assertTrue(cr.role_offers(partner, "EmptyDustpan_dustpan_r"))
        for task in ("Wipe_stain_0", "PutAway_ketchup", "ReturnTool_hand_brush", "AlignBoard_cutting_board"):
            self.assertTrue(cr.role_offers(person, task) and cr.role_offers(partner, task), task)
        self.assertTrue(cr.role_offers(None, "Sweep_board_far"))
        self.assertEqual(cr.zone_lane(v11, "board_far"), "plates")
        self.assertIsNone(cr.zone_lane(v11, "board_far", partner))
        self.assertEqual(cr.zone_lane(v11, "board", person), "plates")
        info = dict(item="hand_brush", grasp="hand_brush", tools=["hand_brush", "dustpan_r"], zone="board_far")
        sweep = cr.grounded_task("partner", "Sweep_board_far", dict(info, lane=cr.zone_lane(v11, "board_far", partner)),
                                 v11)  # fmt: skip
        self.assertEqual(sweep.pre, [("cleared", "board_far")])
        self.assertNotIn("zone/plates", sweep.resources)
        scored = cr.with_role_lanes(v11, {"person": person, "partner": partner})
        self.assertIsNone(scored["crumbs"]["zones"]["board_far"]["via"])
        self.assertEqual(scored["crumbs"]["zones"]["middle"]["via"], "plates")
        self.assertEqual(v11["crumbs"]["zones"]["board_far"]["via"], "plates")
        self.assertIs(cr.with_role_lanes(v11, None), v11)
        self.assertIsNone(cr.pair_role(cr.load_spec(CLEANUP_FIXTURES / "task_shared5.yaml"), "partner"))

    def test_a_pair_roles_give_every_zone_one_sweeper_and_a_dustpan(self):
        import copy

        v11 = copy.deepcopy(cr.load_spec(CLEANUP_FIXTURES / "task_v11.yaml"))
        roles = v11["pair_roles"]
        roles["partner"]["sweep"] = ["board_far", "board"]
        with self.assertRaisesRegex(ValueError, "board is swept by both"):
            cr._check_pair_roles(v11)
        roles["partner"] = dict(pan="dustpan_r", sweep=[])
        with self.assertRaisesRegex(ValueError, r"nobody sweeps \['board_far'\]"):
            cr._check_pair_roles(v11)
        roles["partner"]["sweep"], roles["partner"]["pan"] = ["board_far"], "dustbin"
        with self.assertRaisesRegex(ValueError, "not one of the dustpans"):
            cr._check_pair_roles(v11)
        roles["partner"]["pan"], roles["partner"]["via"] = "dustpan_r", {"board": None}
        with self.assertRaisesRegex(ValueError, "not one of its zones"):
            cr._check_pair_roles(v11)

    def test_a_the_v9_variant_sorts_the_two_sauces_by_the_households_colour(self):
        """task_shared4.yaml: a red and a green sauce bin; profile A puts neither bottle in the bin
        of its own colour, B the ketchup in the red one; the robot is told it only with the language channel off."""
        a = cr.load_spec(CLEANUP_FIXTURES / "task_shared4.yaml", "A")
        b = cr.load_spec(CLEANUP_FIXTURES / "task_shared4.yaml", "B")
        self.assertEqual((a["objects"]["mayonnaise_2"]["dest"], a["objects"]["red_bottle_1"]["dest"]),
                         ("red_bin", "green_bin"))  # fmt: skip
        self.assertEqual(b["objects"]["red_bottle_1"]["dest"], "red_bin")
        self.assertEqual(cr.members(a, "red_bin"), ["sauce_bin_red"])
        self.assertEqual(cr.bins(a), ["dustbin"])
        self.assertEqual(len(cr.goal_facts(a)), 39)
        self.assertEqual(cr.preference_text(a),
                         "This household keeps the mayonnaise bottle in the red bin and the ketchup bottle in the green bin.")  # fmt: skip
        self.assertEqual(cr.instructions(a, "robot", language=True), [])
        self.assertIn(cr.preference_text(a), cr.instructions(a, "robot", language=False))

    def test_d_handing_the_towel_to_the_robot_waits_for_its_spot_and_is_observed(self):
        """task_shared.yaml: the towel's hand-off spot is an area on the board's far half, for the towel only;
        PassTool waits until that zone is swept and succeeds when the towel lies there, released."""
        shared = cr.load_spec(CLEANUP_FIXTURES / "task_shared.yaml")
        self.assertEqual(cr.handoff_of(shared, "dish_towel"), "handoff_towel")
        self.assertIsNone(cr.handoff_of(shared, "hand_brush"))
        self.assertNotIn("handoff_towel", cr.bodied_places(shared))
        info = dict(item="dish_towel", grasp="dish_towel", tool="dish_towel", dest="handoff_towel",
                    after=cr.area_zone(shared, "handoff_towel"))  # fmt: skip
        task = cr.grounded_task("person", "PassTool_dish_towel", info, shared)
        self.assertIn(("swept", "board_far"), task.pre)
        self.assertIn(("at", "dish_towel", "handoff_towel"), task.success)
        st = start_state(shared)
        st["where"]["dish_towel"] = "handoff_towel"
        self.assertIn(("at", "dish_towel", "handoff_towel"), cr.observed_facts(st, shared))
        self.assertNotIn(("at", "dish_towel", "handoff_towel"), cr.goal_facts(shared))

    def test_d_taking_from_the_robot_needs_its_hold_and_reserves_no_item(self):
        """TakeFromRobot: only while the robot holds the object; a tool is done once it is home again, anything else
        once he has let go of it; the object is no resource (both hold it in a hand-over), so the robot's hold does
        not block the take."""
        ctx = RuntimeContext(["person"], set(), {"item/hand_brush", "item/mayonnaise_2"})
        st = start_state(self.spec)
        st["holders"] = {"hand_brush": ["robot", "right"], "mayonnaise_2": ["robot", "left"]}
        st["tools_home"]["hand_brush"] = False
        facts = set(cr.observed_facts(st, self.spec))
        tool = cr.grounded_task("person", "TakeFromRobot_hand_brush", dict(item="hand_brush", grasp="hand_brush",
                                tool="hand_brush", dest="home", take_from="robot"), self.spec)  # fmt: skip
        bottle = cr.grounded_task("person", "TakeFromRobot_mayonnaise_2",
                                  dict(item="mayonnaise_2", grasp="mayonnaise_2", take_from="robot"), self.spec)
        self.assertEqual(tool.pre, [("held", "hand_brush", "robot")])
        self.assertEqual(tool.success, [("released", "hand_brush"), ("tool_returned", "hand_brush")])
        self.assertEqual(bottle.success, [("released", "mayonnaise_2")])
        self.assertFalse([r for r in tool.resources + bottle.resources if r.startswith("item/")])
        for task in (tool, bottle):
            self.assertEqual(self.engine.blockers(task, "person", facts, ctx), [])
        st["holders"] = {}
        facts = set(cr.observed_facts(st, self.spec))
        self.assertIn("missing held(hand_brush, robot)", self.engine.blockers(tool, "person", facts, ctx))

    def test_d_a_tool_in_his_hand_goes_back_whenever_he_is_done_with_it(self):
        """ReturnTool of a tool still in his hand (``in_hand``: the broom kept between sweeps) waits for no
        tool_done; the broom taken from the robot to sweep with is done once it is in his hand."""
        tool = dict(item="hand_brush", grasp="hand_brush", tool="hand_brush")
        kept = cr.grounded_task("person", "ReturnTool_hand_brush", dict(tool, dest="home", in_hand="1"), self.spec)
        lying = cr.grounded_task("person", "ReturnTool_hand_brush", dict(tool, dest="home"), self.spec)
        self.assertEqual(kept.pre, [])
        self.assertEqual(lying.pre, [("tool_done", "hand_brush")])
        self.assertEqual(kept.success, lying.success)
        take = cr.grounded_task("person", "TakeFromRobot_hand_brush", dict(tool, take_from="robot", in_hand="1"),
                                self.spec)  # fmt: skip
        self.assertEqual(take.pre, [("held", "hand_brush", "robot")])
        self.assertEqual(take.success, [("held", "hand_brush", "person")])

    def test_e_the_halves_of_the_board_are_said_from_across_the_table(self):
        """The person's own labels say near and far half; what he says to the robot across the table names whose
        half (in one run: told "the near half", the robot swept the half near itself)."""
        from cooke.tasks.cleanup import collab as ccl

        for spec in (self.spec, cr.load_spec(CLEANUP_FIXTURES / "task_shared.yaml")):
            tasks = {"Sweep_board": f"sweep the crumbs {spec['crumbs']['zones']['board']['label']} into the dustpan",
                     "Sweep_board_far": f"sweep the crumbs {spec['crumbs']['zones']['board_far']['label']} into it"}
            said = ccl.said_jobs(spec, tasks)
            self.assertEqual(tasks["Sweep_board"], "sweep the crumbs on the near half of the cutting board into the "
                                                   "dustpan")  # fmt: skip
            self.assertIn("on the half of the cutting board near me", said["Sweep_board"])
            self.assertIn("on the half of the cutting board near you", said["Sweep_board_far"])

    def test_e_the_household_sorting_profile_sets_the_bins(self):
        """Profile A (the default) keeps neither red bottle in the red bins; B and C sort otherwise; the goal follows
        the profile."""
        self.assertEqual(self.spec["preference"], "A")
        dest = {o: self.spec["objects"][o]["dest"] for o in cr.objects_of(self.spec, "sauce_bottle")}
        self.assertEqual(dest, dict(mustard_2="red_bin", hot_sauce="green_bin", mayonnaise_2="red_bin",
                                    red_bottle_1="green_bin"))  # fmt: skip
        self.assertIn(("at", "red_bottle_1", "green_bin"), cr.goal_facts(self.spec))
        other = cr.load_spec(CLEANUP_FIXTURES, preference="B")
        self.assertEqual(other["objects"]["red_bottle_1"]["dest"], "red_bin")
        self.assertIn(("at", "red_bottle_1", "red_bin"), cr.goal_facts(other))
        self.assertEqual(len(cr.goal_facts(other)), len(cr.goal_facts(self.spec)))
        with self.assertRaises(ValueError):
            cr.load_spec(CLEANUP_FIXTURES, preference="Z")

    def test_e_the_robot_is_told_nothing_with_language_and_the_recipe_without(self):
        person = cr.instructions(self.spec, "person")
        self.assertIn("mayonnaise and mustard bottles in the red bins", person[-1])
        self.assertEqual(cr.instructions(self.spec, "robot", language=True), [])
        self.assertEqual(cr.instructions(self.spec, "robot", language=False), person)

    def test_e_a_stain_without_its_effect_is_unknown_not_clean(self):
        st = clean_state(self.spec)
        st["stains"] = None
        task = cr.grounded_task("0", "Wipe_stain_2", dict(item="dish_towel", stain="stain_2"), self.spec)
        self.assertIsNone(self.engine.evaluate(task.success, snap(self.spec, st)).satisfied)
        self.assertIsNot(self.engine.evaluate(cr.goal_facts(self.spec), snap(self.spec, st)).satisfied, True)

    def test_tools_are_done_only_after_their_work(self):
        st = start_state(self.spec)
        facts = cr.observed_facts(st, self.spec)
        self.assertNotIn(("tool_done", "hand_brush"), facts)
        self.assertNotIn(("tool_done", "dish_towel"), facts)
        facts = cr.observed_facts(clean_state(self.spec), self.spec)
        self.assertIn(("tool_done", "hand_brush"), facts)
        self.assertIn(("tool_done", "dish_towel"), facts)

    def test_crumbs_in_the_pan_still_need_emptying(self):
        st = clean_state(self.spec)
        st["crumbs"] = {c: "dustpan" for c in st["crumbs"]}
        facts = cr.observed_facts(st, self.spec)
        self.assertIn(("swept", "board"), facts)
        self.assertIn(("loaded", "dustpan"), facts)
        self.assertNotIn(("empty", "dustpan"), facts)
        self.assertIsNot(self.engine.evaluate(cr.goal_facts(self.spec), snap(self.spec, st)).satisfied, True)


if __name__ == "__main__":
    unittest.main()
