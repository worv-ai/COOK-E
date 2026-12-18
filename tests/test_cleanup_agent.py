"""Kitchen Cleanup decision step (CleanupAgent) on synthetic observed states (CPU only, no MuJoCo scene).

The core State Engine offers only executable tasks, in the spec's schedule order; the selector picks among them; a
task that cannot be planned or failed twice is not offered; a zone is not swept before its blockers are cleared.
Two actors (Test G, concurrent execution): a task another actor is doing, or one that needs its resources (objects,
destination) or its part of the table, is not offered; a task out of the actor's reach is not offered.

  PYTHONPATH=. python -m unittest tests.test_cleanup_agent
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from tests.test_cleanup_rules import clean_state, start_state
from cooke.tasks.cleanup import rules as cr
from cooke.tasks.cleanup.agent import (
    FACT_SETTLE_S,
    REACH_FAR_M,
    CleanupAgent,
    FactMemory,
    _hull_gap,
    hull,
    reach_check,
    space_check,
    work_area,
)
from cooke.human.human_skills import SkillError
from pathlib import Path

CLEANUP_FIXTURES = Path(__file__).resolve().parent / "fixtures/state_engine/kitchen_cleanup"


class FakeHuman:
    def __init__(self, holding=None):
        self.grab_points, self.group = {}, {}
        self.body = SimpleNamespace(held={"l": holding, "r": None}) if holding else None

    def held_side(self, label):
        return next((s for s in "lr" if self.body.held[s] == label), None)


class FakeSkills:
    """The executor's interface the agent uses: its catalogue, a dry planner, start."""

    def __init__(self, spec, unplannable=(), across=False, holding=None):
        """``across``: the actor across the table (the robot's side), who uses that side's places of a group;
        ``holding``: what the left hand holds."""
        self.spec, self.unplannable, self.across = spec, set(unplannable), across
        self.tasks = {t: t for t in self.catalogue()}
        self.human, self.scene, self.results, self.started = FakeHuman(holding), None, [], []
        self.adapter = self

    def catalogue(self):
        spec = self.spec
        out = [
            f"PutAway_{n}"
            for n, o in spec["objects"].items()
            if o["class"] in ("sauce_bottle", "utensil", "kitchen_tool", "bread")
        ]
        out += [f"StackDish_{n}" for n, o in spec["objects"].items() if o["class"] in ("bowl", "plate")]
        out += [f"DumpBowl_{b}" for b in cr.leftover_bowls(spec)]
        out += [f"PickUp_{n}" for n, o in spec["objects"].items() if o["class"] == "leftover"]
        out += [f"Sweep_{z}" for z in spec["crumbs"]["zones"]] + ["EmptyDustpan_dustpan"]
        out += [f"Wipe_{s}" for s in spec["stains"]] + [f"ReturnTool_{t}" for t in spec["tools"]]
        return out

    def plan(self, task, scene, human, arg=None):
        if task in self.unplannable:
            raise SkillError("cannot be planned now")
        kind, _, var = task.partition("_")
        spec = self.spec
        if kind == "DumpBowl":
            return [], dict(item=var, dest="dustbin")
        if kind in ("PutAway", "StackDish", "PickUp"):
            group = spec["objects"][var]["dest"]
            places = cr.members(spec, group)
            place = next((p for p in places if p.endswith("_r")), places[0]) if self.across else places[0]
            return [], dict(item=var, dest=group, place=place)
        if kind == "Sweep":
            return [], dict(item="hand_brush", grasp="hand_brush", tools=["hand_brush", "dustpan"], zone=var,
                            lane=spec["crumbs"]["zones"][var].get("via"))  # fmt: skip
        if kind == "EmptyDustpan":
            return [], dict(item="dustpan", grasp="dustpan", tools=["dustpan"], dest="dustbin")
        if kind == "Wipe":
            return [], dict(item="dish_towel", grasp="dish_towel", tools=["dish_towel"], stain=var,
                            zone=spec["stains"][var].get("zone"))  # fmt: skip
        if kind == "ReturnTool" and self.human.body is not None and self.human.held_side(var):
            return [], dict(item=var, grasp=var, tool=var, dest="home", in_hand="1")
        return [], dict(item=var, grasp=var, tool=var, dest="home")

    def start(self, task, arg=None, *, start_check=None):
        self.started.append(task)
        return None


class FakeObserver:
    """CleanupState's engine-facing part: observed facts of a fixed synthetic state."""

    def __init__(self, spec, state):
        self.spec, self.state = spec, state

    def facts(self, state=None):
        return cr.observed_facts(self.state if state is None else state, self.spec)


class AgentTest(unittest.TestCase):
    def setUp(self):
        self.spec = cr.load_spec(CLEANUP_FIXTURES)

    def agent(self, state, **kw):
        skills = FakeSkills(self.spec, **kw)
        return CleanupAgent("person", skills, FakeObserver(self.spec, state), self.spec), skills

    def test_f_start_offers_sorting_first_never_sweeping(self):
        agent, skills = self.agent(start_state(self.spec))
        record = agent.decide()
        first = next(f"StackDish_{n}" for n, o in self.spec["objects"].items() if o["class"] == "plate")
        self.assertEqual(record["chosen"], first)
        self.assertEqual(skills.started, [first])
        self.assertIn("PutAway_mustard_2", record["executable"])
        self.assertTrue(all(not t.startswith(("Sweep", "Wipe", "EmptyDustpan")) for t in record["executable"]))
        self.assertIn("cleared(bowls)", record["blocked"]["Sweep_bowls"])
        self.assertIn("loaded(dustpan)", record["blocked"]["EmptyDustpan_dustpan"])

    def test_f_unplannable_and_twice_failed_tasks_are_not_offered(self):
        agent, _ = self.agent(start_state(self.spec), unplannable=["PutAway_red_bottle_1", "StackDish_side_plate_0"])
        agent.fails["PutAway_hot_sauce"] = 2
        agent.fails["StackDish_side_plate_1"] = 2
        record = agent.decide()
        self.assertNotIn("PutAway_red_bottle_1", record["executable"])
        self.assertNotIn("PutAway_hot_sauce", record["executable"])
        self.assertEqual(record["chosen"], "PutAway_mustard_2")
        self.assertIn("failed 2 times", record["blocked"]["PutAway_hot_sauce"])

    def test_f_a_task_whose_object_moved_since_its_failure_is_tried_again_four_failures_in_all(self):
        """In a rehearsal run (seed 302) the spoon's second failure ended with the recovery laying it down elsewhere;
        a failure from a new start counts afresh (FAIL_MOVED_M), up to MAX_FAILS_TOTAL failures in all."""
        agent, _ = self.agent(start_state(self.spec))
        task = "PutAway_hot_sauce"
        agent.start_at[task] = np.array([0.56, 0.03, 0.0])
        agent.finished(dict(task=task, task_satisfied=False))
        agent.start_at[task] = np.array([0.57, 0.04, 0.0])
        agent.finished(dict(task=task, task_satisfied=False))
        self.assertEqual(agent.fails[task], 2)
        self.assertIn("failed 2 times from where its object lies", agent.decide()["blocked"][task])
        agent.start_at[task] = np.array([0.45, 0.20, 0.0])
        agent.finished(dict(task=task, task_satisfied=False))
        self.assertEqual((agent.fails[task], agent.total_fails[task]), (1, 3))
        self.assertNotIn(task, agent.decide()["blocked"])
        agent.start_at[task] = np.array([0.30, 0.40, 0.0])
        agent.finished(dict(task=task, task_satisfied=False))
        self.assertEqual((agent.fails[task], agent.total_fails[task]), (1, 4))
        self.assertIn("failed 4 times in this episode", agent.decide()["blocked"][task])
        agent.finished(dict(task="Sweep_bowls", task_satisfied=False))
        agent.finished(dict(task="Sweep_bowls", task_satisfied=False))
        self.assertIn("failed 2 times in this episode", agent.decide()["blocked"]["Sweep_bowls"])

    def test_f_finished_table_offers_nothing(self):
        agent, skills = self.agent(clean_state(self.spec))
        record = agent.decide()
        self.assertIsNone(record["chosen"])
        self.assertEqual(record["executable"], [])
        self.assertEqual(skills.started, [])

    def test_f_plates_and_emptied_bowls_are_stacked_before_sweeping(self):
        st = start_state(self.spec)
        st["where"] = {n: (o["dest"] if o["class"] not in ("bowl", "plate", "leftover") else "table")
                       for n, o in self.spec["objects"].items()}  # fmt: skip
        st["where"].update({t: "table" for t in self.spec["tools"]})
        agent, _ = self.agent(st)
        record = agent.decide()
        self.assertEqual(record["chosen"], "StackDish_side_plate_1")
        self.assertIn("DumpBowl_sauce_bowl", record["executable"])
        for task in (
            "StackDish_sauce_bowl_4",
            "StackDish_sauce_bowl_7",
            "StackDish_side_plate_0",
            "StackDish_side_plate_1",
        ):
            self.assertIn(task, record["executable"])
        self.assertIn("empty(sauce_bowl)", record["blocked"]["StackDish_sauce_bowl"])

    def test_f_a_spilled_leftover_is_picked_up(self):
        st = start_state(self.spec)
        st["bowl_contents"]["sauce_bowl"] = ["cheese_bowl1_1", "cheese_bowl1_2"]
        st["where"]["cheese_bowl1_3"] = "table"
        agent, _ = self.agent(st)
        record = agent.decide()
        self.assertIn("PickUp_cheese_bowl1_3", record["executable"])
        self.assertIn("spilled(cheese_bowl1_1)", record["blocked"]["PickUp_cheese_bowl1_1"])

    def test_f_sweep_once_its_zone_and_lane_are_clear(self):
        st = start_state(self.spec)
        st["where"] = {
            n: (o["dest"] if o["class"] != "leftover" else "dustbin") for n, o in self.spec["objects"].items()
        }
        st["where"].update({t: "table" for t in self.spec["tools"]})
        st["bowl_contents"] = {b: [] for b in st["bowl_contents"]}
        st["zone_blockers"] = {z: [] for z in st["zone_blockers"]}
        agent, _ = self.agent(st)
        record = agent.decide()
        self.assertEqual(record["chosen"], "Sweep_board")
        self.assertTrue({"Sweep_board", "Sweep_bowls", "Sweep_middle"} <= set(record["executable"]))
        self.assertIn("swept", record["blocked"]["Wipe_stain_0"])

    def test_f_the_broom_kept_in_hand_is_swept_on_with_or_put_back(self):
        """With the broom kept in his hand between sweeps (cleanup.skills.KEEP_BROOM) only the sweeps and putting it
        back are offered (its ReturnTool then waits for no tool_done), nothing else; a sweep held up only by where the
        partner works is waited for KEEP_WAIT_S with the broom in hand; with nothing left to sweep, he puts it back
        (the loaded dustpan waits for that)."""
        from cooke.tasks.cleanup import skills as cs
        from cooke.tasks.cleanup import motion_settings
        from cooke.tasks.cleanup import support_geometry
        from cooke.tasks.cleanup import tool_plans

        st = start_state(self.spec)
        st["where"] = {
            n: (o["dest"] if o["class"] != "leftover" else "dustbin") for n, o in self.spec["objects"].items()
        }
        st["where"].update({t: "table" for t in self.spec["tools"]})
        st["bowl_contents"] = {b: [] for b in st["bowl_contents"]}
        st["zone_blockers"] = {z: [] for z in st["zone_blockers"]}
        st["holders"], st["tools_home"]["hand_brush"] = {"hand_brush": ["person", "l"]}, False
        agent, skills = self.agent(st, holding="hand_brush")
        kit = dict(broom="hand_brush", pan="dustpan", towel="dish_towel", flip=False, mid_x=None)
        with mock.patch.object(motion_settings, "KEEP_BROOM", True), mock.patch.object(support_geometry, "kit_of", lambda scene: kit):
            record = agent.decide()
            self.assertEqual(record["chosen"], "Sweep_board")
            self.assertIn("ReturnTool_hand_brush", record["executable"])
            self.assertTrue(all(t.startswith("Sweep_") or t == "ReturnTool_hand_brush" for t in record["executable"]))
            self.assertIn("in hand", record["blocked"]["Wipe_stain_0"])
            busy = "the partner is working there (0 cm away)"
            agent.space = lambda task, info: busy if task.startswith("Sweep_") else None
            skills.data = SimpleNamespace(time=100.0)
            with mock.patch.object(tool_plans, "sweepable", lambda scene, zone, facts=None: True):
                record = agent.decide()
                self.assertIsNone(record["chosen"])
                self.assertIn("waiting with the hand_brush", record["blocked"]["ReturnTool_hand_brush"])
                skills.data.time += cs.KEEP_WAIT_S
                self.assertEqual(agent.decide()["chosen"], "ReturnTool_hand_brush")
            agent.space = None
            st["crumbs"] = {c: "dustpan" for c in st["crumbs"]}
            record = agent.decide()
            self.assertEqual(record["chosen"], "ReturnTool_hand_brush")
            self.assertIn("in hand", record["blocked"]["EmptyDustpan_dustpan"])

    def test_f_what_he_saw_done_a_moment_ago_is_not_undone(self):
        """A recorded run (seed 514): a robot's scene edit dropped every bin fact for 0.36 s, and in that gap
        PutAway_bread_2 was offered for the slice lying in the bin; he took it back out and flung a turkey piece 2 m.
        A task whose success held within FACT_SETTLE_S waits (FactMemory); once it has been gone that long it is a
        job again."""
        st = start_state(self.spec)
        st["where"]["bread_2"] = "dustbin"
        agent, _ = self.agent(st)
        agent.memory = FactMemory()
        agent.memory.update(415.95, agent.engine.facts())
        st["where"]["bread_2"] = "board"
        agent.memory.update(416.17, agent.engine.facts())
        record = agent.decide()
        self.assertIn("done a moment ago", record["blocked"]["PutAway_bread_2"])
        self.assertIn("PutAway_bread_4", record["executable"])
        agent.memory.update(415.95 + FACT_SETTLE_S + 0.01, agent.engine.facts())
        self.assertNotIn("PutAway_bread_2", agent.decide()["blocked"])
        agent.memory = None
        st["where"]["bread_2"] = "board"
        self.assertNotIn("PutAway_bread_2", agent.decide()["blocked"])

    def test_f_a_fact_that_flickers_back_is_no_change(self):
        """A recorded run (seed 510): "at turkey_bowl5_3 dustbin" dropped and came back within 0.3 s every few
        seconds, each time resetting the no-progress timer. FactMemory.update reports a change only once it has held
        FACT_SETTLE_S."""
        fact, other = ("at", "turkey_bowl5_3", "dustbin"), ("swept", "board")
        mem = FactMemory()
        self.assertEqual(mem.update(0.0, {fact}), set())
        t = 0.0
        for _ in range(20):
            for dt, facts in ((2.69, {fact}), (0.01, set()), (0.30, set()), (0.01, {fact})):
                t += dt
                self.assertEqual(mem.update(t, facts), set())
        t += 0.5
        self.assertEqual(mem.update(t, {fact, other}), set())
        self.assertEqual(mem.update(t + FACT_SETTLE_S, {fact, other}), {other})
        self.assertEqual(mem.update(t + FACT_SETTLE_S + 0.1, {fact, other}), set())
        self.assertTrue(mem.recent([fact, other]))
        mem.update(t + 3.0, {fact})
        self.assertTrue(mem.recent([other]) is False)


class FakeBody:
    def __init__(self, i):
        self.id = i


class FakeModel:
    def body(self, name):
        return FakeBody(0)


class FakeData:
    """One actor's base at ``xy`` facing ``yaw`` (rad)."""

    def __init__(self, xy, yaw):
        c, s = np.cos(yaw), np.sin(yaw)
        self.xpos = np.array([[xy[0], xy[1], 0.0]])
        self.xmat = np.array([[c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0]])


class FakePlaces(FakeObserver):
    """FakeObserver plus where each object and place is (CleanupState._box: lo, hi, centre)."""

    def __init__(self, spec, state, at, half=None):
        """``half``: name -> (x, y) half sizes of its box (default 2 cm)."""
        super().__init__(spec, state)
        self.at = {n: np.array([x, y, 0.0]) for n, (x, y) in at.items()}
        self.records = {n: {} for n in self.at}
        self.half = {n: np.array([x, y, 0.02]) for n, (x, y) in (half or {}).items()}

    def _box(self, name):
        c = self.at[name]
        h = self.half.get(name, 0.02)
        return c - h, c + h, c


AT = dict(mustard_2=(0.495, -0.01), hot_sauce=(0.63, -0.29), bread_4=(0.555, 0.19), bread_2=(0.665, 0.3),
          fork=(0.73, 0.03), sauce_bin_red=(0.335, -0.58), sauce_bin_green=(0.335, -0.46),
          sauce_bin_red_r=(0.88, -0.605), sauce_bin_green_r=(0.88, -0.485),
          bread_shelf=(0.66, -0.575), dustbin=(0.69, 0.615), utensil_cup=(0.34, 0.51), utensil_cup_r=(0.87, 0.12),
          dish_tray=(0.35, -0.255), dish_tray_r=(0.88, -0.06))  # fmt: skip


class PairTest(unittest.TestCase):
    def setUp(self):
        self.spec = cr.load_spec(CLEANUP_FIXTURES)

    def agent(self, state, at=AT):
        skills = FakeSkills(self.spec, across=True)
        observer = FakePlaces(self.spec, state, at)
        return CleanupAgent("partner", skills, observer, self.spec), skills, observer

    def test_g_the_other_actors_task_and_resources_are_not_offered(self):
        agent, _, _ = self.agent(start_state(self.spec))
        record = agent.decide(occupied=["item/mustard_2", "place/sauce_bin_red", "place/dish_tray_r"],
                              in_flight=["PutAway_mustard_2"])  # fmt: skip
        self.assertNotIn("PutAway_mustard_2", record["executable"])
        self.assertIn("PutAway_hot_sauce", record["executable"])
        self.assertIn("place/dish_tray_r", record["blocked"]["StackDish_side_plate_1"])
        self.assertEqual(record["chosen"], "PutAway_hot_sauce")
        record = agent.decide(occupied=["place/sauce_bin_green_r"])
        self.assertIn("place/sauce_bin_green_r", record["blocked"]["PutAway_hot_sauce"])

    def test_g_partner_across_the_table_reaches_the_bin_side_only(self):
        agent, _, observer = self.agent(start_state(self.spec))
        check = reach_check(observer, self.spec, FakeModel(), FakeData((1.243, 0.0), np.pi), dest_ahead=0.62)
        self.assertIsNone(check("PutAway_bread_2", dict(item="bread_2", dest="dustbin")))
        self.assertIsNone(check("PutAway_bread_4", dict(item="bread_4", dest="bread_shelf")))
        self.assertIn("dish_tray", check("StackDish_x", dict(item="bread_4", dest="dish_tray", place="dish_tray")))
        self.assertIn("sauce_bin_red", check("PutAway_mustard_2", dict(item="mustard_2", dest="red_bin",
                                                                       place="sauce_bin_red")))  # fmt: skip
        self.assertIsNone(check("PutAway_mustard_2", dict(item="mustard_2", dest="red_bin",
                                                          place="sauce_bin_red_r")))  # its own side's  # fmt: skip
        person = reach_check(observer, self.spec, FakeModel(), FakeData((-0.023, 0.0), 0.0))
        for item, dest, place in (("fork", "utensil_cup", "utensil_cup"), ("hot_sauce", "green_bin", "sauce_bin_green"),
                                  ("bread_4", "bread_shelf", "bread_shelf")):  # fmt: skip
            self.assertIsNone(person("t", dict(item=item, dest=dest, place=place)))

    def test_g_two_people_never_reach_into_the_same_area(self):
        _, _, observer = self.agent(start_state(self.spec))
        person, partner = FakeData((-0.023, 0.0), 0.0), FakeData((1.243, 0.0), np.pi)
        busy = [
            ("person", work_area(observer, self.spec, FakeModel(), person, dict(item="fork", dest="utensil_cup")))
        ]
        check = space_check(observer, self.spec, FakeModel(), partner, busy)
        self.assertIn("person is working there", check("PutAway_bread_4", dict(item="bread_4", dest="bread_shelf")))
        busy = [("person", work_area(observer, self.spec, FakeModel(), person, dict(item="hot_sauce", dest="green_bin",
                                                                                   place="sauce_bin_green")))]  # fmt: skip
        check = space_check(observer, self.spec, FakeModel(), partner, busy)
        self.assertIsNone(check("PutAway_bread_2", dict(item="bread_2", dest="dustbin")))

    def test_g_a_bin_is_reached_over_its_near_part(self):
        """A recorded H+R run: the robot nudged the bin to 0.81 m ahead of him by its middle, past REACH_AHEAD_M, and
        the last bread slice waited 300 s; he drops things into a bin's near part."""
        shared = cr.load_spec(CLEANUP_FIXTURES / "task_shared5.yaml")
        observer = FakePlaces(shared, start_state(shared), dict(bread_4=(0.555, 0.19), dustbin=(0.79, 0.015)),
                              half=dict(dustbin=(0.065, 0.065)))  # fmt: skip
        person = reach_check(observer, shared, FakeModel(), FakeData((-0.023, 0.0), 0.0))
        self.assertIsNone(person("PutAway_bread_4", dict(item="bread_4", dest="dustbin")))
        observer.at["dustbin"] = np.array([0.95, 0.015, 0.0])
        self.assertIn("dustbin is 0.94 m ahead", person("PutAway_bread_4", dict(item="bread_4", dest="dustbin")))

    def test_g_a_tool_is_needed_only_when_its_job_can_start(self):
        """A recorded H+R run: he asked for the broom while every crumb zone still had things on it, took it, put it
        back home and asked again, eight times. cleanup.skills.tool_needed: the broom and his dustpan when a zone is
        ready to sweep, the towel when a stain is ready to wipe, the robot side's never."""
        from cooke.tasks.cleanup import skills as cs
        from cooke.tasks.cleanup import support_geometry

        shared = cr.load_spec(CLEANUP_FIXTURES / "task_shared5.yaml")
        st = start_state(shared)
        scene = SimpleNamespace(engine=SimpleNamespace(spec=shared, state=st))
        kit = dict(broom="hand_brush", pan="dustpan", towel="dish_towel", flip=False, mid_x=None)
        with mock.patch.object(support_geometry, "kit_of", lambda s: kit):
            self.assertIn("ready to sweep", cs.tool_needed(scene, "hand_brush"))
            self.assertIn("ready to wipe", cs.tool_needed(scene, "dish_towel"))
            self.assertIn("robot side", cs.tool_needed(scene, "dustpan_r"))
            st["zone_blockers"]["bowls"] = []
            self.assertIsNone(cs.tool_needed(scene, "hand_brush"))
            self.assertIsNone(cs.tool_needed(scene, "dustpan"))
            zone = shared["stains"]["stain_2"]["zone"]
            st["stain_blockers"]["stain_2"] = []
            st["crumbs"] = {c: ("dustbin" if st["crumb_zone"][c] == zone else loc) for c, loc in st["crumbs"].items()}
            self.assertIsNone(cs.tool_needed(scene, "dish_towel"))

    def test_g_the_partner_sweeps_into_his_own_dustpan_by_his_role(self):
        """v11 pair_roles: the partner across the table sweeps with the shared brush into the robot
        side's dustpan, mirrored (flip), and wipes with the one towel; without a role (CLEANUP_PARTNER_TOOLS off) he
        has the person's set, out of his reach, as before; the person's set is his own with his role or without."""
        from cooke.tasks.cleanup import skills as cs
        from cooke.tasks.cleanup import motion_settings
        from cooke.tasks.cleanup import support_geometry

        v11 = cr.load_spec(CLEANUP_FIXTURES / "task_v11.yaml")
        at = dict(dustpan=(0.37, -0.16), dustpan_r=(0.89, 0.33), dish_towel=(0.74, -0.165))

        def scene(xy, yaw, role):
            return SimpleNamespace(model=FakeModel(), data=FakeData(xy, yaw), engine=SimpleNamespace(spec=v11),
                                   pair_role=role, centre=lambda name: np.array([*at[name], 0.0]))  # fmt: skip

        with mock.patch.object(motion_settings, "PARTNER_TOOLS", False), mock.patch.object(support_geometry, "table_middle_x", lambda s: 0.61):
            partner = cs.kit_of(scene((1.243, 0.0), np.pi, cr.pair_role(v11, "partner")))
            self.assertEqual(
                (partner["broom"], partner["pan"], partner["towel"]), ("hand_brush", "dustpan_r", "dish_towel")
            )
            self.assertEqual((partner["flip"], partner["mid_x"]), (True, 0.61))
            alone = cs.kit_of(scene((1.243, 0.0), np.pi, None))
            self.assertEqual((alone["pan"], alone["flip"]), ("dustpan", False))
            person = cs.kit_of(scene((-0.023, 0.0), 0.0, cr.pair_role(v11, "person")))
            self.assertEqual(person, cs.kit_of(scene((-0.023, 0.0), 0.0, None)))
            self.assertEqual((person["pan"], person["flip"]), ("dustpan", False))

    def test_g_a_sweep_spans_its_zone_and_squaring_turns_the_whole_board(self):
        """Broom kept in hand (pair): the person's sweep among the bowls covered only its loose crumbs, and the
        partner took the towel lying in that zone and turned the board beside it. A sweep's area is its whole zone,
        the board's squaring its whole board."""
        shared = cr.load_spec(CLEANUP_FIXTURES / "task_shared5.yaml")
        at = dict(hand_brush=(0.40, -0.05), dustpan=(0.335, -0.02), dish_towel=(0.71, -0.1075), crumb_1=(0.50, -0.05),
                  stain_0=(0.62, -0.20), cutting_board=(0.605, 0.27))  # fmt: skip
        observer = FakePlaces(shared, start_state(shared), at, half=dict(cutting_board=(0.17, 0.21)))
        observer.state["crumb_zone"], observer.state["crumbs"] = {"crumb_1": "bowls"}, {"crumb_1": "loose"}
        person, partner = FakeData((-0.023, 0.0), 0.0), FakeData((1.243, 0.0), np.pi)
        sweep = dict(item="hand_brush", grasp="hand_brush", tools=["hand_brush", "dustpan"], zone="bowls")
        busy = [("person", work_area(observer, shared, FakeModel(), person, sweep))]
        check = space_check(observer, shared, FakeModel(), partner, busy)
        wipe = dict(item="dish_towel", grasp="dish_towel", tools=["dish_towel"], stain="stain_0", zone="bowls")
        self.assertIn("person is working there", check("Wipe_stain_0", wipe))
        self.assertIn("person is working there", check("AlignBoard_cutting_board", dict(item="cutting_board")))

    def test_g_a_wipe_reaches_by_its_stain_not_its_zone(self):
        """A hand-over run: the far half swept clean, its box's far corner (0.80 m ahead) kept the person off the far
        smear 0.70 m ahead. A wipe touches its towel and its stain (its zone is only its precondition); a sweep spans
        its zone."""
        shared = cr.load_spec(CLEANUP_FIXTURES / "task_shared.yaml")
        observer = FakePlaces(shared, clean_state(shared), dict(board_smear_far=(0.68, 0.40)))
        person = reach_check(observer, shared, FakeModel(), FakeData((-0.023, 0.0), 0.0))
        wipe = dict(item="dish_towel", grasp="dish_towel", tools=["dish_towel"], stain="board_smear_far", zone="board_far")
        self.assertIsNone(person("Wipe_board_smear_far", wipe))
        sweep = dict(item="hand_brush", grasp="hand_brush", tools=["hand_brush", "dustpan"], zone="board_far")
        self.assertIn("zone board_far is 0.80 m ahead", person("Sweep_board_far", sweep))

    def test_g_reach_is_judged_from_the_home_stance_and_reaches_farther_for_what_was_moved(self):
        """A recorded run: stepped 0.2 m left for the board, the tray 0.79 m aside stayed "out of reach" (seed-501);
        the broom the robot had set 0.87 m ahead blocked every sweep for good (seed-502), though his step and lean take
        the broom 0.93 m ahead (probe reach_broom_093). The reach is measured from his home stance, and a tool away
        from its home or an object away from where it started (DISPLACED_M) is reached to REACH_FAR_M: in the H-R
        runner, which gives ``stance`` and ``far``; the pair's gate stays the standing one."""
        shared = cr.load_spec(CLEANUP_FIXTURES / "task_shared5.yaml")
        places = FakePlaces(shared, clean_state(shared), dict(sauce_bowl_7=(0.595, -0.42), dish_tray=(0.665, -0.58),
                                                              hand_brush=(0.87, 0.36), dustpan=(0.335, -0.02)),
                            half=dict(dish_tray=(0.1, 0.1)))  # fmt: skip
        places.home = {"hand_brush": np.array([0.652, 0.52, 0.0]), "dustpan": np.array([0.335, -0.02, 0.0])}
        places.items = []
        stepped = FakeData((-0.023, 0.21), 0.0)
        stance = lambda: ((0.0, 0.0, 0.0), (0.0, 0.21, 0.0))  # noqa: E731  (home, now) of his base, world xy
        at_home = reach_check(places, shared, FakeModel(), stepped, stance=stance)
        here = reach_check(places, shared, FakeModel(), stepped)
        stack = dict(item="sauce_bowl_7", dest="dish_tray", place="dish_tray")
        self.assertIn("0.79 m aside", here("StackDish_sauce_bowl_7", stack))
        self.assertIsNone(at_home("StackDish_sauce_bowl_7", stack))
        person = reach_check(places, shared, FakeModel(), FakeData((-0.023, 0.0), 0.0), far=REACH_FAR_M)
        pair = reach_check(places, shared, FakeModel(), FakeData((-0.023, 0.0), 0.0))
        sweep = dict(item="hand_brush", grasp="hand_brush", tools=["hand_brush", "dustpan"], zone="bowls")
        self.assertIsNone(person("Sweep_bowls", sweep))
        self.assertIn("hand_brush is 0.89 m ahead", pair("Sweep_bowls", sweep))
        places.home["hand_brush"] = np.array([0.87, 0.36, 0.0])
        self.assertIn("hand_brush is 0.89 m ahead", person("Sweep_bowls", sweep))

    def test_g_a_thing_on_the_floor_is_out_of_reach(self):
        """A recorded run (seed 501): his dustpan lay upside down on the floor at his feet, inside the reach by its xy,
        and nine sweeps from 232 s reached for it, each 34-40 cm short. On the floor is out of his reach."""
        shared = cr.load_spec(CLEANUP_FIXTURES / "task_shared5.yaml")
        places = FakePlaces(shared, clean_state(shared), dict(hand_brush=(0.652, 0.52), dustpan=(0.335, -0.02)))
        places.home, places.items = {}, []
        person = reach_check(places, shared, FakeModel(), FakeData((-0.023, 0.0), 0.0), far=REACH_FAR_M)
        sweep = dict(item="hand_brush", grasp="hand_brush", tools=["hand_brush", "dustpan"], zone="bowls")
        self.assertIsNone(person("Sweep_bowls", sweep))
        places.at["dustpan"] = np.array([-0.066, 0.023, -0.943])
        self.assertEqual(person("Sweep_bowls", sweep), "out of reach: dustpan is on the floor")

    def test_g_his_own_object_on_the_floor_near_him_is_picked_up_from_there(self):
        """With the merged supported floor motion (cleanup.skills.floor_plan) the task's own object lying on the floor
        within FLOOR_WALK_M of him is his to pick up (beyond FLOOR_REACH_M after a walk to it: the ketchup that rolled
        1.65 m behind him); one farther away than the room, and any other point of the task on the floor (the
        sweep's dustpan above), stay out of reach."""
        shared = cr.load_spec(CLEANUP_FIXTURES / "task_shared5.yaml")
        bottle = next(n for n, o in shared["objects"].items() if o["class"] == "sauce_bottle")
        dest = shared["objects"][bottle]["dest"]
        place = cr.members(shared, dest)[0]
        places = FakePlaces(shared, clean_state(shared), {bottle: (0.10, 0.28), place: (0.40, -0.30)})
        places.home, places.items = {}, []
        places.at[bottle] = np.array([0.10, 0.28, -0.942])
        person = reach_check(places, shared, FakeModel(), FakeData((-0.023, 0.0), 0.0), far=REACH_FAR_M)
        info = dict(item=bottle, dest=dest, place=place)
        self.assertEqual(person(f"PutAway_{bottle}", info), f"out of reach: {bottle} is on the floor")
        self.assertIsNone(person(f"PutAway_{bottle}", dict(info, from_floor=True)))
        places.at[bottle] = np.array([-1.65, 0.06, -0.942])
        self.assertIsNone(person(f"PutAway_{bottle}", dict(info, from_floor=True)))
        self.assertEqual(person(f"PutAway_{bottle}", info), f"out of reach: {bottle} is on the floor")
        places.at[bottle] = np.array([-3.0, 0.06, -0.942])
        self.assertEqual(person(f"PutAway_{bottle}", dict(info, from_floor=True)), f"out of reach: {bottle} is on the floor")

    def test_g_the_pair_reaches_from_where_he_stands_or_from_his_place(self):
        """A pair run: stood 17 cm aside and 4 cm back of his place, his last zone's far corner was 0.80 m ahead
        and the pair stopped with no executable task; with ``either`` it is in reach from his place."""
        shared = cr.load_spec(CLEANUP_FIXTURES / "task_shared5.yaml")
        bottle = next(n for n, o in shared["objects"].items() if o["class"] == "sauce_bottle")
        dest = shared["objects"][bottle]["dest"]
        place = cr.members(shared, dest)[0]
        places = FakePlaces(shared, clean_state(shared), {bottle: (0.45, 0.0), place: (0.74, -0.30)})
        places.home, places.items = {}, []
        stepped = FakeData((-0.065, -0.166), 0.0)
        stance = lambda: ((-0.023, 0.0, 0.0), (-0.065, -0.166, 0.0))  # noqa: E731  (home, now) of his base
        info = dict(item=bottle, dest=dest, place=place)
        here = reach_check(places, shared, FakeModel(), stepped)
        either = reach_check(places, shared, FakeModel(), stepped, stance=stance, either=True)
        self.assertIn(f"{place} is 0.80 m ahead", here(f"PutAway_{bottle}", info))
        self.assertIsNone(either(f"PutAway_{bottle}", info))
        places.at[place] = np.array([0.95, -0.30, 0.0])
        self.assertIn(f"{place} is 0.97 m ahead", either(f"PutAway_{bottle}", info))

    def test_g_a_moved_crumb_is_reached_farther_by_its_own_name(self):
        """A recorded run (seed 510): a crumb the robot moved 12.7 cm lay 0.80 m ahead, past REACH_AHEAD_M but within
        REACH_FAR_M, and Sweep_board_far was never offered: the zone point's label ("zone board_far (crumb_3)") was
        tested for displacement instead of the crumb. A moved crumb is reached as far as any moved thing; one where it
        started is not."""
        shared = cr.load_spec(CLEANUP_FIXTURES / "task_shared5.yaml")
        places = FakePlaces(shared, clean_state(shared), dict(crumb_3=(0.777, 0.32)))
        places.state["crumb_zone"], places.state["crumbs"] = {"crumb_3": "board_far"}, {"crumb_3": "loose"}
        places.home, places.items = {}, [dict(name="crumb_3", start=np.array([0.65, 0.32, 0.0]))]
        person = reach_check(places, shared, FakeModel(), FakeData((-0.023, 0.0), 0.0), far=REACH_FAR_M)
        sweep = dict(item="hand_brush", grasp="hand_brush", tools=["hand_brush", "dustpan"], zone="board_far")
        self.assertIsNone(person("Sweep_board_far", sweep))
        places.items[0]["start"] = np.array([0.777, 0.32, 0.0])
        person = reach_check(places, shared, FakeModel(), FakeData((-0.023, 0.0), 0.0), far=REACH_FAR_M)
        self.assertIn("zone board_far (crumb_3) is 0.80 m ahead", person("Sweep_board_far", sweep))

    def test_g_a_tool_put_back_beside_its_home_is_reached_farther(self):
        """Perturbation runs, seeds 505 and 509: the towel and the scrub brush, put back by him 2-4 cm
        beyond their homes 0.77 m ahead after the robot had moved them, lay 0.79 and 0.81 m ahead, short of
        DISPLACED_M: "out of reach" for the rest of the episode, three stains unwiped, nothing swept. What belongs
        within his standing reach is reached to REACH_FAR_M however little it moved; the pair's gate stays, and what
        belongs beyond his reach (the robot's dustpan at its home) stays out of it."""
        v11 = cr.load_spec(CLEANUP_FIXTURES / "task_v11.yaml")
        at = dict(dish_towel=(0.767, -0.15), stain_0=(0.605, -0.30), dustpan_r=(0.89, 0.33))
        places = FakePlaces(v11, clean_state(v11), at)
        places.home = {"dish_towel": np.array([0.74, -0.165, 0.0]), "dustpan_r": np.array([0.89, 0.33, 0.0])}
        places.items = []
        person = reach_check(places, v11, FakeModel(), FakeData((-0.023, 0.0), 0.0), far=REACH_FAR_M)
        pair = reach_check(places, v11, FakeModel(), FakeData((-0.023, 0.0), 0.0))
        wipe = dict(item="dish_towel", grasp="dish_towel", tools=["dish_towel"], stain="stain_0", zone="middle")
        self.assertIsNone(person("Wipe_stain_0", wipe))
        self.assertIn("dish_towel is 0.79 m ahead", pair("Wipe_stain_0", wipe))
        back = dict(item="dustpan_r", grasp="dustpan_r", tools=["dustpan_r"], tool="dustpan_r", dest="home")
        self.assertIn("dustpan_r is 0.91 m ahead", person("ReturnTool_dustpan_r", back))

    def test_g_a_dish_still_tilted_after_tipping_is_turned_level_again_or_not_set_down(self):
        """A perturbation run (seed 504): his arm against the robot's arm held over the board, the small plate
        stayed tipped 93 deg and was set down on its edge against the lying mustard, which it later flung off the
        table. Still tilted past DISH_RIGHT_OK_DEG, it is turned again (DISH_RIGHT_TRIES), then the skill stops with it
        in hand rather than setting it down on its edge; turned back as far as the arm turns (10-30 deg), it goes
        down."""
        from cooke.tasks.cleanup import skills as cs

        def tilted(deg):
            c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
            return np.array([[1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c]])

        scene = SimpleNamespace(data=SimpleNamespace(xmat=tilted(93.0)), body=lambda name: 0)
        human = SimpleNamespace(queue=[], held_side=lambda item: "r")
        check = cs.righted(scene, "small_plate_1")["fn"]
        check(human)
        self.assertEqual([p["kind"] for p in human.queue], ["steps", "call"])
        self.assertIn("(93 deg)", human.queue[0]["name"])
        human.queue = []
        scene.data.xmat = tilted(20.0)
        check(human)
        self.assertEqual(human.queue, [])
        scene.data.xmat = tilted(cs.DISH_RIGHT_OK_DEG + 5.0)
        with self.assertRaises(SkillError):
            check(human, cs.DISH_RIGHT_TRIES)

    def test_g_a_bottle_let_go_on_its_own_spot_only_with_its_base_clear(self):
        """A pair run: the mustard came down 2.1 cm short of its spot between the turner and the plates,
        brought over it again and down without being straightened, and was let go leaning, its base 1.2 cm onto the
        turner's edge: it fell over the tray's far side and rolled off the table. Onto a place's own spot it is let go
        only with its base clear of what lies there (BASE_SLACK_M), else it goes down again, straightened on the way,
        aimed past the spot by what it fell short; still not clear, it is not let go."""
        from cooke.tasks.cleanup import skills as cs
        from cooke.tasks.cleanup import support_geometry

        spot = np.array([0.605, -0.425])
        base = {"xy": np.array([0.584, -0.415])}
        scene = SimpleNamespace(centre=lambda name: np.r_[base["xy"], 0.08], inside_xy=lambda *a, **k: True)
        human = SimpleNamespace(queue=[], held_side=lambda item: "r")
        room = lambda: (lambda xy: float(xy[0]) - 0.024 - 0.572)  # noqa: E731  the base's room to the turner's edge
        down = lambda: dict(kind="steps", name="into the dish_tray: down", steps=[])  # noqa: E731
        straight = lambda: dict(kind="call", fn=None)  # noqa: E731  a call (straighten) is queued as it is
        aim = {}
        with mock.patch.object(support_geometry, "base_xy", lambda scene, item: base["xy"]):
            within_tol = cs.aimed_into(scene, "mustard", "dish_tray", down, spot=lambda: spot, tol=cs.PLATE_SPOT_TOL)
            within_tol["fn"](human)
            self.assertEqual(human.queue, [])
            check = cs.aimed_into(scene, "mustard", "dish_tray", down, straight, spot=lambda: spot,
                                  tol=cs.PLATE_SPOT_TOL, room=room, aim=aim)["fn"]  # fmt: skip
            check(human)
            self.assertEqual([p["kind"] for p in human.queue], ["steps", "call", "call"])
            self.assertEqual(human.queue[0]["name"], "into the dish_tray: down again")
            np.testing.assert_allclose(aim["bias"], spot - base["xy"])
            human.queue = []
            base["xy"] = np.array([0.603, -0.424])
            check(human)
            self.assertEqual(human.queue, [])
            base["xy"] = np.array([0.590, -0.425])
            with self.assertRaises(SkillError):
                check(human, cs.BASKET_AIM_TRIES)

    def test_g_a_bottle_standing_by_the_spot_is_passed_over_before_the_reach_leans_the_held_one(self):
        """A perturbation run (seed 507, 186.5 s): the mustard, straightened to 7 deg and brought over its
        tray spot 4 cm up, came down 2.4 cm past the spot leaning 14 deg, its lower half against the ketchup standing
        on the other spot 7 cm away, and pushed it off the tray and the table. The reach over the spot leans the
        bottle (OVER_REACH_LEAN_DEG), so a bottle standing within that lean's reach of the spot is cleared from the
        start, not only once the held one leans."""
        from cooke.tasks.cleanup import skills as cs

        height, neighbour = 0.176, 0.070
        self.assertLess(cs.lean_over_radius(height, cs.UPRIGHT_OK_DEG), neighbour)
        self.assertGreater(cs.lean_over_radius(height, cs.OVER_REACH_LEAN_DEG), neighbour)
        self.assertGreaterEqual(cs.OVER_REACH_LEAN_DEG, 14.0)
        self.assertGreater(cs.lean_over_radius(height, 26.0), cs.lean_over_radius(height, cs.OVER_REACH_LEAN_DEG))
        self.assertAlmostEqual(cs.lean_over_radius(height, 90.0), cs.OWN_SPOT_OVER_R + height * np.sin(np.radians(60)))

    def test_g_a_waiting_person_draws_his_hand_back_from_under_the_robot(self):
        """A perturbation run (seed 502): the robot parked its gripper 10 cm over the brush he swept with; his
        sweep done, he held the brush there waiting for the robot to leave, and its way home ran into his arm for the
        rest of the episode. Waiting on it, a hand of his out by where it works goes up and back to its rest point,
        keeping what it holds; not a hand already at rest, nor one far from the robot."""
        from cooke.tasks.cleanup import skills as cs

        pinch = {"l": None, "r": np.array([0.48, -0.17, 0.12])}
        begun = []
        human = SimpleNamespace(
            body=SimpleNamespace(engaged=pinch, pinch=lambda s: pinch[s]),
            frame=SimpleNamespace(world_point=lambda p: np.asarray(p, float), point=lambda p: np.asarray(p, float)),
            begin=lambda phases, now: begun.append(phases), blocked_reason=None, failed=None,
        )  # fmt: skip
        fake = SimpleNamespace(
            human=human, current=None, execution_time=0.0, model=SimpleNamespace(body=lambda name: SimpleNamespace(id=0)),
            data=SimpleNamespace(xpos=np.zeros((1, 3)), xmat=np.eye(3).reshape(1, 9), time=0.0),
            scene=SimpleNamespace(plate="plate", top=lambda name: 0.0),
        )  # fmt: skip
        self.assertFalse(cs.CleanupSkills.make_way(fake, [[0.9, 0.3]]))
        self.assertTrue(cs.CleanupSkills.make_way(fake, [[0.477, -0.17]]))
        self.assertEqual(fake.current["task"], "Recover_make_way")
        lift, back = begun[0][0]["steps"]
        np.testing.assert_allclose([lift(human)["r"][a] for a in "xyz"], [0.48, -0.17, 0.12 + cs.MAKE_WAY_LIFT_M])
        np.testing.assert_allclose([back(human)["r"][a] for a in "xyz"], [0.30, -0.16, 0.15])
        self.assertNotIn("l", back(human))
        fake.current, pinch["r"] = None, np.array([0.31, -0.16, 0.15])
        self.assertFalse(cs.CleanupSkills.make_way(fake, [[0.477, -0.17]]))

    def test_g_hull_gap(self):
        square = hull(np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]]))
        self.assertEqual(len(square), 4)
        self.assertAlmostEqual(_hull_gap(square, square + [2.0, 0.0]), 1.0)
        self.assertEqual(_hull_gap(square, square + [0.5, 0.5]), 0.0)
        self.assertEqual(_hull_gap(square, np.array([[0.2, 0.2], [0.4, 0.3], [0.3, 0.4]])), 0.0)


if __name__ == "__main__":
    unittest.main()
