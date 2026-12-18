"""Zero-paid policy/wiring tests: real shared rules, fixture physical observations.

Episode is loaded from its actual class AST to avoid unrelated launch YAML/native
imports on host stdlib Python. Its unmodified methods execute, including the real
HumanTiming import and pre-start revalidation; this is not native motion proof.
"""

import ast
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run.smores.episode_output import EpisodeOutput
from scripts.run.smores.human_timing import HumanTiming, remaining_work
from scripts.run.smores.human_prompt import measured_facts, interface
from cooke.runtime.run_schedule import DecisionSchedule
from cooke.tasks.smores.rules import GrillTaskRules
from cooke.tasks.smores.common import HeatSessionTracker

source = ROOT / "scripts/run/smores/run.py"
class_node = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.ClassDef) and n.name == "Episode")
namespace = dict(deepcopy=deepcopy, json=json, EpisodeOutput=EpisodeOutput)
exec(compile(ast.Module(body=[class_node], type_ignores=[]), str(source), "exec"), namespace)
Episode = namespace["Episode"]


def fixture(dose=40., *, ready=True, count=1, success=30., fall=90.):
    tasks = ("TakeLoadedSkewer", "PlaceOnRack", "RemoveFromRack", "PlaceBottomCracker", "PlaceChocolate",
             "AssembleSkewer", "PlaceTopCracker", "DiscardSkewer")
    durations = dict(TakeLoadedSkewer=5., PlaceOnRack=8., RemoveFromRack=5.6205, RemoveExit=5.6205,
                     PlaceBottomCracker=8., PlaceChocolate=7.2, AssembleSkewer=7., PlaceTopCracker=8., DiscardSkewer=8.)
    items = {str(i): dict(phase="on_rack", skewer=f"rod{i}", marshmallow=f"marsh{i}", rack=i, side="human")
             for i in range(1, count + 1)}
    doses = {key: dose for key in items}
    sessions = HeatSessionTracker(items, success, fall, allow_underdone_reheat=True)
    sessions.update(0., {k: True for k in items}, doses, .01)
    rt = NS(data=NS(time=100.), model=None, items=items, task_id="timing-fixture", N=4,
            sessions=sessions, success_s=success, fall_s=fall, chocolate_enabled=True,
            package=dict(atomics=dict(atomics={t: dict(pre=[], success=[]) for t in tasks}),
                         runtime=dict(durations=durations, admission_s=durations, decision_interval_s=.25, control_tick_s=.01,
                                      policy=dict(priority=["urgent_retrieval", "finish_held_chain", "ready_top", "base_preparation", "take_loaded"],
                                                  retrieval_margin_s=10., retrieve_from_dose_s=30., retrieval_decision_slack_s=2.))),
            sandwiches={i: dict(bottom=f"base{i}" if i <= count else None,
                                chocolate=f"choc{i}" if ready and i <= count else None, skewer=None, top=None)
                        for i in range(1, count + 2)},
            claims=NS(owners=lambda key: set(), leases={}), events=[], doses=doses)
    rt.item_dose = doses.__getitem__
    rt.item_rate = lambda key: 1. if sessions.state[key]["heated"] else 0.
    rt.item_fallen = lambda key: doses[key] >= rt.fall_s
    rt.item_stage = lambda key: "melt_fall" if doses[key] >= 90. else "deep_brown" if doses[key] >= 55. else "browning" if doses[key] >= 15. else "raw"
    rt.recoverable_underdone = sessions.recoverable_underdone
    rt.roast_ok = lambda key: sessions.roast_ok_at_exit(key, rt.item_fallen(key))
    rt.usable_material = lambda key: not rt.item_fallen(key) and sessions.state[key]["terminal"] is None
    rt.goal = lambda: dict(completed=0, satisfied=False)
    human = NS(attached={}, frames=[], blocked_reason=None, failed=None)
    actor = dict(id="0", side="human", current=None, observed={}, human=human, paused=False)
    rules = GrillTaskRules(rt, [actor])
    rules.rack_reach = lambda aid: set(range(1, count + 1))
    rules.ready_bases = lambda: [i for i, slot in rt.sandwiches.items() if slot["chocolate"]]
    rules.base_steps = lambda slot: [] if rules.ready_bases() else ["PlaceChocolate"]
    rules.resources = lambda task, info: []
    rules.snapshot = lambda: NS(observed=dict(t=rt.data.time, facts=frozenset()))
    rules.start_evaluation = lambda task, info: NS(satisfied=True, reason="observed native fixture admission")
    offers = {
        "RemoveFromRack": dict(item="1", rack=1, plate=None, material=None),
        "PlaceBottomCracker": dict(item="s2", rack=None, plate=2, material="cracker"),
        "PlaceChocolate": dict(item="s1", rack=None, plate=1, material="choc"),
        "TakeLoadedSkewer": dict(item="new", rack=None, plate=None, material=None)}
    def binding(aid, task, item=None):
        row = offers[task]
        if item is not None and item != row["item"]:
            raise ValueError("bound target changed")
        return dict(row, actor=aid, task=task)
    rules.binding = binding
    motion = NS(execution_now=lambda now: now)
    ex = NS(current=None, human=human, adapter=NS(motion=motion), execution_time=rt.data.time,
            running=lambda: ex.current is not None, execution_observation=lambda: ex.current)
    c = NS(runtime=rt, data=rt.data, rules=rules, actor=actor, executor=ex)
    c.offers = offers
    return c


def episode(c, choose="PlaceBottomCracker", after_decision=None):
    e = Episode.__new__(Episode)
    e.c, e.goal, e.atomic_results, e.command_results = c, "public card", [], []
    e.human_paused, e.human_decisions, e.next_human, e.heard = False, 0, 0., 0
    e.qwen = object()
    e.spec = dict(wake_skill_end=True, human_wake_message=True, human_decisions=20, idle_ask_s=5.)
    e.talk = NS(since=lambda cursor, who: ([], cursor), log=lambda: [], say=lambda *args: None)
    e.views = NS(capture=lambda n: [])
    e.schedule = NS(allows=lambda *args: True, mark=lambda *args: None)
    calls, observations = [], []
    def candidates(**kwargs):
        c.agent.candidate_details = deepcopy(c.offers) if c.executor.current is None else {}
        return {task: "" if c.executor.current is None else "execution running" for task in c.offers}
    def decide(observation, images):
        observations.append(deepcopy(observation))
        if after_decision:
            after_decision()
        row = observation["available_skill_definitions"].get(choose, {})
        return dict(command=dict(type="start_task", task_id=choose, binding=row.get("item")), partner_message=None)
    def start(command, available):
        calls.append(dict(command))
        if available[command["task_id"]]:
            raise AssertionError("blocked task reached executor")
        c.executor.current = dict(task=command["task_id"], info=dict(item=command["binding"]), t_start=c.data.time)
        return None
    c.agent = NS(candidate_details={}, candidates=candidates, decide=decide, start=start)
    return e, calls, observations


class TimingChoices(unittest.TestCase):
    def test_all_offered_action_types_receive_time_admission_without_a_whitelist(self):
        for task in ("PlaceChocolate", "PlaceTopCracker", "AssembleSkewer", "TakeLoadedSkewer", "PlaceOnRack",
                     "RecoverReleasedSkewer", "TakeOffSmoresLayer", "ParkHeldMaterial", "ParkHeldSkewer", "DiscardSkewer"):
            for dose in (40., 70.):
                with self.subTest(task=task, dose=dose):
                    c = fixture(dose, count=2 if task == "PlaceOnRack" else 1)
                    if task not in c.rules.document:
                        c.rules.document[task] = dict(pre=[], success=[])
                        c.rules.durations[task] = c.rules.admission_s[task] = 8.
                    c.rules.base_steps = lambda slot: [] if c.runtime.sandwiches[slot]["chocolate"] else ["PlaceChocolate"]
                    item = "1" if task in ("AssembleSkewer", "DiscardSkewer", "ParkHeldSkewer") else "s1"
                    if task == "PlaceOnRack":
                        item = "2"
                        c.runtime.items[item]["phase"] = "held_loaded"
                        c.runtime.items[item]["rack"] = None
                        c.runtime.sessions.state[item]["heated"] = False
                        c.runtime.doses[item] = 0.
                    c.offers[task] = dict(item=item, plate=1 if task in ("PlaceChocolate", "PlaceTopCracker", "AssembleSkewer") else None,
                                          rack=2 if task == "PlaceOnRack" else None, material=None)
                    physical = {"RemoveFromRack": "", task: ""}
                    available, details, trace = HumanTiming(c).filter(physical, c.offers)
                    self.assertIn(task, trace["task_admission"])
                    self.assertEqual(trace["physical_available_tasks"], list(physical))
                    self.assertEqual(trace["task_admission"][task]["admitted"], dose == 40.)
                    self.assertEqual(not available[task], dose == 40.)
                    self.assertEqual(task in details, dose == 40.)
                    self.assertEqual(available["RemoveFromRack"], "")
                    if task == "TakeLoadedSkewer":
                        self.assertEqual(trace["task_admission"][task]["estimated_commitment_s"], 13.)

    def test_not_ready_is_physical_but_not_normal_retrieval(self):
        c = fixture(10.)
        e, _, _ = episode(c)
        available = e.human_candidates()
        self.assertIn("below configured cook", available["RemoveFromRack"])
        self.assertEqual(available["PlaceBottomCracker"], "")
        self.assertIn("RemoveFromRack", e.human_timing_admission["physical_available_tasks"])
        self.assertFalse(e.human_timing.facts()["items"]["1"]["cooked_ready"])

    def test_cooked_with_slack_retains_both_retrieval_and_other_work(self):
        c = fixture(40.)
        e, _, _ = episode(c)
        available = e.human_candidates()
        self.assertEqual({t: available[t] for t in ("RemoveFromRack", "PlaceBottomCracker", "PlaceChocolate")},
                         dict(RemoveFromRack="", PlaceBottomCracker="", PlaceChocolate=""))
        facts = e.human_timing.facts()
        self.assertTrue(facts["items"]["1"]["cooked_ready"])
        self.assertFalse(facts["items"]["1"]["successful_heat_exit"])
        self.assertAlmostEqual(facts["estimated_timing"]["deadlines"][0]["estimated_time_to_fall_s"], 50.)
        self.assertGreater(c.agent.candidate_details["PlaceBottomCracker"]["timing"]["tightest_retrieval_slack_s"], 10.)
        json.dumps(facts, allow_nan=False)

    def test_exit_duration_and_margin_block_long_work_without_forcing_cook_ready(self):
        c = fixture(70.)
        e, _, _ = episode(c)
        available = e.human_candidates()
        self.assertEqual(available["RemoveFromRack"], "")
        self.assertIn("margin", available["PlaceBottomCracker"])
        self.assertIn("margin", available["PlaceChocolate"])

    def test_receiving_base_preparation_tail_is_reserved(self):
        c = fixture(67., ready=False)
        e, _, _ = episode(c)
        available = e.human_candidates()
        self.assertEqual(available["PlaceChocolate"], "")
        self.assertIn("deadline", available["PlaceBottomCracker"])
        self.assertEqual(available["RemoveFromRack"], "")

    def test_multiple_rods_no_hypothetical_robot_help(self):
        c = fixture(70., count=2)
        e, _, _ = episode(c)
        available = e.human_candidates()
        self.assertIn("margin", available["PlaceBottomCracker"])
        projection = e.human_timing.projection()
        self.assertEqual({row["retriever"] for row in projection.rows}, {"0"})
        self.assertEqual(len(projection.rows), 2)
        self.assertFalse(projection.ok)

    def test_existing_physical_exclusion_is_preserved(self):
        c = fixture()
        timing = HumanTiming(c)
        available, details, trace = timing.filter({"RemoveFromRack": "target held by Robot"}, c.offers)
        self.assertEqual(available["RemoveFromRack"], "target held by Robot")
        self.assertNotIn("RemoveFromRack", details)
        self.assertEqual(trace["physical_available_tasks"], [])

    def test_reheat_preserves_dose_and_outcome_is_not_successful_exit(self):
        c = fixture(12.)
        rt = c.runtime
        rt.sessions.update(1., {"1": False}, rt.doses, .01)
        self.assertTrue(HumanTiming(c).facts()["items"]["1"]["recoverable_underdone"])
        rt.items["1"]["phase"] = "held_removed"
        c.executor.human.attached = {"rod1": ("r",)}
        c.offers["PlaceOnRack"] = dict(item="1", plate=None, rack=1, material=None)
        probe = HumanTiming(c).admit("PlaceOnRack", c.rules.binding("0", "PlaceOnRack"))
        self.assertEqual(next(r["deadline_s"] for r in probe.rows if r.get("item") == "1"), 178.)
        rt.items["1"]["phase"] = "on_rack"
        rt.sessions.update(2., {"1": True}, rt.doses, .01)
        rt.doses["1"] = 31.
        facts = HumanTiming(c).facts()["items"]["1"]
        self.assertEqual(facts["cumulative_dose_s"], 31.)
        self.assertEqual(facts["heat_intervals"], 2)
        self.assertTrue(facts["cooked_ready"])
        self.assertFalse(facts["successful_heat_exit"])
        rt.sessions.update(3., {"1": False}, rt.doses, .01)
        self.assertTrue(HumanTiming(c).facts()["items"]["1"]["successful_heat_exit"])

    def test_unusable_is_distinct_from_underdone_and_normal_retrieval(self):
        c = fixture(90.)
        f = HumanTiming(c).facts()["items"]["1"]
        self.assertTrue(f["fallen"] and f["unusable"])
        self.assertFalse(f["cooked_ready"])
        self.assertIn("unusable", HumanTiming(c).admit("RemoveFromRack", c.offers["RemoveFromRack"]).reason)

    def test_shortened_live_window_keeps_choices_then_only_timely_retrieval(self):
        c = fixture(5., success=5., fall=30.)
        e, _, _ = episode(c)
        available = e.human_candidates()
        self.assertEqual(available["PlaceBottomCracker"], "")
        self.assertEqual(available["RemoveFromRack"], "")
        c.runtime.fall_s = c.runtime.sessions.fall_s = 16.
        available = e.human_candidates()
        self.assertTrue(available["PlaceBottomCracker"])
        self.assertEqual(available["RemoveFromRack"], "")
        timing = e.human_timing_admission["task_admission"]["RemoveFromRack"]
        self.assertFalse(timing["nominal_margin_met"])
        self.assertIn("urgent normal retrieval", timing["reason"])
        self.assertAlmostEqual(e.human_timing.facts()["estimated_timing"]["deadlines"][0]["estimated_time_to_fall_s"], 11.)

    def test_exit_cannot_beat_fall_and_invalid_cooking_window_are_explicit(self):
        c = fixture(2., success=2., fall=7.)
        e, _, _ = episode(c)
        available = e.human_candidates()
        self.assertIn("cannot precede fall", available["RemoveFromRack"])
        self.assertTrue(available["PlaceBottomCracker"])
        c.runtime.success_s = c.runtime.fall_s
        self.assertFalse(HumanTiming(c).facts()["configured_cooking_window_valid"])

    def test_exit_budget_is_not_misused_as_a_minimum_to_claim_underdone_ready(self):
        c = fixture(1., success=2., fall=16.)
        result = HumanTiming(c).admit("RemoveFromRack", c.offers["RemoveFromRack"])
        self.assertIn("below configured cook", result.reason)
        self.assertIn("not a minimum", HumanTiming(c).facts()["estimated_timing"]["exit_duration_basis"])


class OngoingCommitment(unittest.TestCase):
    def busy(self):
        c = fixture(60.)
        c.data.time = 110.
        c.executor.adapter.motion.execution_now = lambda now: now - 8.
        c.executor.current = dict(task="PlaceBottomCracker", info=dict(item="s2"),
                                  t_start=100., timing_start_clock_s=100.)
        c.actor["current"] = dict(task="PlaceBottomCracker", item="s2", start=100.)
        return c

    def test_active_clock_remaining_added_exactly_once_before_future_work(self):
        c = self.busy()
        timing = HumanTiming(c)
        self.assertEqual(timing.remaining["active_elapsed_s"], 2.)
        self.assertEqual(timing.remaining["remaining_s"], 6.)
        projection = timing.view(candidate=True).project(c.data.time, "0", 4.)
        self.assertAlmostEqual(projection.rows[0]["projected_exit_s"], 110. + 6. + 4. + 5.6205)
        self.assertEqual(c.actor["current"]["start"], 100.)

    def test_unknown_and_overrun_never_mean_idle(self):
        c = self.busy()
        c.executor.current.pop("timing_start_clock_s")
        self.assertTrue(remaining_work(c)["unknown"])
        self.assertEqual(remaining_work(c)["remaining_s"], 8.)
        c.executor.current["timing_start_clock_s"] = 90.
        self.assertEqual(remaining_work(c)["remaining_s"], 8.)
        c.executor.human.frames = [0] * 30
        c.executor.human.play_t0, c.executor.human.play_dt = 100., .5
        self.assertEqual(remaining_work(c)["remaining_s"], 13.)

    def test_paused_work_is_not_available_retrieval_capacity(self):
        c = self.busy()
        timing = HumanTiming(c, paused=True)
        self.assertEqual(timing.remaining["remaining_s"], 6.)
        self.assertFalse(timing.projection().ok)
        self.assertIn("no actor", timing.projection().reason)


class ActualRunnerWiring(unittest.TestCase):
    def test_qwen_can_choose_cracker_after_cooked_ready(self):
        c = fixture(40.)
        e, calls, observations = episode(c)
        e.human_control(c.data.time)
        self.assertEqual([row["task_id"] for row in calls], ["PlaceBottomCracker"])
        self.assertEqual(c.executor.current["timing_start_clock_s"], c.data.time)
        observed = observations[0]
        self.assertTrue(measured_facts(observed)["human_thermal"]["items"]["1"]["cooked_ready"])
        self.assertIn("RemoveFromRack", observed["human_engine"]["available_tasks"])
        self.assertEqual(e.command_results[-1]["reason"], None)
        self.assertIn("does not require immediate removal", interface()["execution_guidance"])

    def test_time_risk_changed_during_decision_rejected_before_start(self):
        c = fixture(40.)
        e, calls, _ = episode(c, after_decision=lambda: c.runtime.doses.update({"1": 85.}))
        e.human_control(c.data.time)
        self.assertEqual(calls, [])
        self.assertIn("margin", e.command_results[-1]["reason"])
        self.assertEqual(e.command_results[-1]["command"]["task_id"], "PlaceBottomCracker")
        self.assertEqual(c.runtime.events[-1]["kind"], "human_command_guard")

    def test_changed_material_same_slot_never_silently_rebound(self):
        c = fixture(40.)
        e, calls, _ = episode(c, after_decision=lambda: c.offers["PlaceBottomCracker"].update(material="other"))
        e.human_control(c.data.time)
        self.assertEqual(calls, [])
        self.assertIn("binding changed", e.command_results[-1]["reason"])

    def test_robot_claim_between_decision_and_start_rejected(self):
        c = fixture(40.)
        e, calls, _ = episode(c)
        original = c.rules.start_evaluation
        def change():
            c.rules.start_evaluation = lambda task, info: NS(satisfied=False, reason="observed Robot material claim")
        e.c.agent.decide = lambda obs, images: (change() or dict(command=dict(type="start_task", task_id="PlaceBottomCracker", binding="s2")))
        e.human_control(c.data.time)
        self.assertEqual(calls, [])
        self.assertIn("Robot material claim", e.command_results[-1]["reason"])
        self.assertIsNotNone(original)

    def test_solo_busy_path_does_not_construct_timing_adapter(self):
        c = fixture()
        e, _, _ = episode(c)
        e.qwen = None
        c.executor.current = dict(task="PlaceBottomCracker")
        e.human_control(c.data.time)
        self.assertFalse(hasattr(e, "human_timing"))


class CommandGuard(unittest.TestCase):
    def test_rejected_wait_never_schedules_its_unsafe_duration(self):
        c = fixture(40.)
        e, calls, _ = episode(c)
        decisions = []
        def decide(obs, images):
            decisions.append(c.data.time)
            return dict(command=dict(type="wait", duration_s=100.), partner_message=None)
        c.agent.decide = decide
        e.schedule = DecisionSchedule()
        e.schedule.mark("human", 0.)
        e.schedule.mark("robot", 0.)
        e.human_control(c.data.time)
        self.assertEqual(calls, [])
        self.assertEqual(e.command_results[-1]["source"], "human_timing_rejection")
        self.assertFalse(e.command_results[-1]["executed"])
        self.assertEqual(e.command_results[-1]["command"]["duration_s"], 100.)
        self.assertEqual(e.next_human, 100.25)
        for tick in range(1, 25):
            c.data.time = 100. + tick / 100.
            e.human_control(c.data.time)
        self.assertEqual(decisions, [100.])
        c.data.time = 100.25
        e.human_control(c.data.time)
        self.assertEqual(e.next_human, 100.5)
        for tick in range(26, 50):
            c.data.time = 100. + tick / 100.
            e.human_control(c.data.time)
        self.assertEqual(decisions, [100., 100.25])
        self.assertEqual(e.last_human_command_guard["reconsideration"]["authored_cadence_s"], .25)
        c.runtime.package["runtime"]["decision_interval_s"] = 40.
        timing = HumanTiming(c)
        delay, wake = timing.rejection_recheck(True)
        self.assertEqual(delay, wake["nominal_horizon_s"])
        self.assertLess(delay, 40.)
        self.assertEqual(timing.rejection_recheck(False)[0], 40.)
        c.runtime.doses["1"] = 74.3794
        delay, wake = HumanTiming(c).rejection_recheck(True)
        self.assertEqual(delay, 40.)
        self.assertIn("no useful", wake["status"])

    def test_wait_duration_overlaps_running_work_and_unsafe_delay_is_rejected(self):
        c = OngoingCommitment().busy()
        timing = HumanTiming(c)
        self.assertTrue(timing.command_admission(dict(type="continue"), 5.).ok)
        short = timing.command_admission(dict(type="wait", duration_s=4.), 5.)
        self.assertTrue(short.ok)
        self.assertAlmostEqual(short.rows[0]["projected_exit_s"], 110. + 6. + 5.6205)
        self.assertFalse(timing.command_admission(dict(type="wait", duration_s=25.), 5.).ok)
        self.assertFalse(timing.command_admission(dict(type="stop"), 5.).ok)

    def test_busy_continue_can_finish_real_commitment_with_lost_buffer(self):
        c = OngoingCommitment().busy()
        c.runtime.doses["1"] = 78.
        timing = HumanTiming(c)
        result = timing.command_admission(dict(type="continue"), 5.)
        self.assertTrue(result.ok)
        self.assertIn("actual commitment", result.reason)
        self.assertFalse(timing.command_admission(dict(type="wait", duration_s=7.), 5.).ok)

    def test_unsafe_wait_stop_continue_and_other_start_trigger_explicit_unique_fallback(self):
        for command in (dict(type="wait", duration_s=100.), dict(type="wait"), dict(type="stop"),
                        dict(type="continue"), dict(type="start_task", task_id="PlaceBottomCracker", binding="s2")):
            with self.subTest(command=command):
                c = fixture(5., success=5., fall=16.)
                e, calls, observations = episode(c)
                delivered, requested = [], dict(command=deepcopy(command), partner_message="I will place the cracker now.")
                model_calls = []
                def decide(obs, images):
                    model_calls.append(obs)
                    return requested
                c.agent.decide = decide
                e.talk.say = lambda *args: delivered.append(args)
                original = deepcopy(requested)
                e.human_control(c.data.time)
                self.assertEqual(requested, original)
                self.assertEqual(len(model_calls), 1)
                self.assertEqual([row["task_id"] for row in calls], ["RemoveFromRack"])
                self.assertEqual(delivered, [])
                self.assertEqual(e.command_results[-1]["source"], "human_timing_guard")
                self.assertTrue(e.command_results[-1]["executed"])
                self.assertFalse(e.command_results[-2]["executed"])
                audit = c.runtime.events[-1]
                self.assertEqual(audit["requested_response"], original)
                self.assertEqual(audit["executed_command"]["task_id"], "RemoveFromRack")
                self.assertEqual(audit["timing"]["thresholds"]["fall_dose_s"], 16.)
                self.assertEqual(audit["speech_source"], "suppressed_rejected_model_response")
                self.assertIn("last_command_guard", e.human_observation({}, [])["human_engine"])

    def test_no_fallback_for_ambiguous_choices_occupied_hand_or_infeasible_exit(self):
        for name, c in (("multiple choices", fixture(40.)), ("occupied", fixture(78.)),
                        ("exit infeasible", fixture(2., success=2., fall=7.)),
                        ("not cooked", fixture(1., success=2., fall=16.))):
            with self.subTest(name=name):
                e, calls, _ = episode(c)
                if name == "occupied":
                    c.executor.human.attached = {"cracker": ("l",)}
                c.agent.decide = lambda obs, images: dict(command=dict(type="wait", duration_s=100.),
                                                        partner_message="I am retrieving it now.")
                delivered = []
                e.talk.say = lambda *args: delivered.append(args)
                e.human_control(c.data.time)
                self.assertEqual(calls, [])
                self.assertEqual(delivered, [])
                self.assertEqual(e.command_results[-1]["source"], "human_timing_rejection")
                self.assertFalse(e.command_results[-1]["executed"])
                self.assertIsNone(c.runtime.events[-1]["executed_command"])

    def test_safe_wait_with_slack_remains_model_choice(self):
        c = fixture(40.)
        e, calls, _ = episode(c)
        c.agent.decide = lambda obs, images: dict(command=dict(type="wait", duration_s=1.), partner_message="Okay.")
        delivered = []
        e.talk.say = lambda *args: delivered.append(args)
        e.human_control(c.data.time)
        self.assertEqual(calls, [])
        self.assertEqual(e.command_results[-1]["source"], "qwen")
        self.assertTrue(e.command_results[-1]["executed"])
        self.assertEqual(delivered, [("person", "Okay.", c.data.time)])


class HeldRelease(unittest.TestCase):
    def test_putting_down_a_held_rod_is_never_blocked_by_the_future_base_witness(self):
        from cooke.tasks.smores import deadline_policy as zp
        c = fixture(70.)
        c.executor.human.attached["rod1"] = ("r", None, None)
        timing = HumanTiming(c)
        refused = zp.Projection(False, [], "no unclaimed receiving-base preparation witness")
        timing.view = lambda **kwargs: NS(receiving_projection=lambda *args, **kw: refused)
        for task in ("AssembleSkewer", "ParkHeldSkewer"):
            result = timing.admit(task, dict(item="1", plate=2))
            self.assertTrue(result.ok, task)
            self.assertIn("held-object release", result.reason)
        self.assertFalse(timing.admit("PlaceChocolate", dict(item="s1", plate=1, material="choc")).ok)


if __name__ == "__main__":
    unittest.main()
