"""Kitchen Cleanup, Human + model-driven Robot: the runner's parts that need no scene (CPU only).

Covers tasks/cleanup/collab.py and the runner's exit paths (scripts/run/cleanup/cleanup_collab.py): the
robot's texts with the language channel on carry no rule, sorting sentence, label or place name and pass runtime.talk_protocol's
priming lint; the OFF recipe is the person's card, given once; the leak audit of a run's prompts; the robot's holders
(two fingers, the grace); knock attribution; the attribution ledger; CollabQwenSelector's answers (task, wait, say,
ask_robot, retries, fallbacks, talk-only turns) against a fake local server; the talk timing; the key file
and the preflight; the robot's render copy synced to the live model; and the metrics written on an exception and on a
signal.

  PYTHONPATH=. python -m unittest tests.test_cleanup_collab
"""

import http.server
import json
import os
import signal
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from tests.test_cleanup_rules import clean_state, start_state
from cooke.runtime import talk_channel
from cooke.runtime import talk_protocol as ace_talk
from cooke.tasks.cleanup import collab as ccl
from cooke.tasks.cleanup import rules as cr
from cooke.tasks import robot_grip

CLEANUP_FIXTURES = Path(__file__).resolve().parent / "fixtures/state_engine/kitchen_cleanup"

REPO = Path(__file__).resolve().parents[1]
MOUNTS = {"left": [-0.3, -0.45, 0.95, 0.7071, 0.0, 0.0, 0.7071], "right": [0.3, -0.45, 0.95, 0.7071, 0.0, 0.0, 0.7071]}


class TextsTest(unittest.TestCase):
    def setUp(self):
        self.spec = cr.load_spec(CLEANUP_FIXTURES)

    def test_on_robot_texts_carry_no_task_information(self):
        for profile in ("A", "B", "C"):
            spec = cr.load_spec(CLEANUP_FIXTURES, preference=profile)
            texts = ccl.robot_texts(spec, True, MOUNTS, table_z=0.95, max_calls=150)
            self.assertEqual(texts["goal"], ccl.ROBOT_GOAL_ON)
            self.assertIsNone(texts["turn_instruction"])
            for name in ("goal", "notes", "system", "tool_description"):
                self.assertEqual(ccl.leak_hits(texts[name], spec), [], f"{profile} {name}")
            self.assertEqual(ccl.leak_hits(json.dumps(texts["schema"]), spec), [], profile)
            self.assertEqual(ace_talk.priming_lint(texts["goal"]), [])
            self.assertIn(talk_channel.TALK_NOTE, texts["system"])
            self.assertIn(ccl.HANDS_NOTE, texts["system"])
            self.assertIn(ccl.RELEASE_NOTE_SET_DOWN, texts["system"])
            self.assertIn(ccl.ON_ACT_NOTE_SET_DOWN, texts["system"])
            self.assertIn("say", texts["schema"]["properties"])
            audit = ccl.audit_robot_texts(spec, True, texts["goal"], texts["system"], texts["schema"], None)
            self.assertTrue(audit["ok"], audit)
        self.assertEqual(cr.instructions(self.spec, "robot", language=True), [])

    def test_the_real_tables_goal_and_recipe(self):
        """task_real.yaml: the general goal (ROBOT_GOAL_ON without the sweeping) names no rule, label or place and
        passes the priming lint; the OFF recipe is the rules alone, without the person's note on the robot."""
        real = cr.load_spec(CLEANUP_FIXTURES / "task_real.yaml")
        self.assertEqual(ccl.leak_hits(real["robot_goal_on"], real), [])
        self.assertEqual(ace_talk.priming_lint(real["robot_goal_on"]), [])
        self.assertEqual(cr.instructions(real, "robot", language=True), [])
        self.assertEqual(cr.instructions(real, "robot", language=False), real["rules_text"])

    def test_leak_strings_catch_rules_sorting_labels_places(self):
        hits = ccl.leak_hits("Put the mayonnaise bottle in sauce_bin_red_r, then the dish trays.", self.spec)
        self.assertEqual({h["category"] for h in hits}, {"label", "place"})
        sorting = cr.preference_text(self.spec)
        self.assertIn("sorting", {h["category"] for h in ccl.leak_hits(sorting, self.spec)})
        rule = cr.instructions(self.spec, "person")[0]
        self.assertIn("rule", {h["category"] for h in ccl.leak_hits(rule.upper(), self.spec)})
        self.assertEqual(ccl.leak_hits("Move the left arm 2 cm down; the table is at z = 0.95.", self.spec), [])

    def test_off_recipe_is_the_person_card_given_once(self):
        texts = ccl.robot_texts(self.spec, False, MOUNTS, table_z=0.95)
        goal = texts["goal"]
        self.assertTrue(goal.startswith(ccl.ROBOT_GOAL_OFF))
        for line in cr.instructions(self.spec, "robot", language=False):
            self.assertIn(f"\n- {line}", goal)
        self.assertIn("mayonnaise and mustard bottles in the red bins", goal)
        self.assertEqual(texts["turn_instruction"], ccl.TURN_INSTRUCTION_OFF)
        self.assertEqual(ccl.leak_hits(texts["turn_instruction"], self.spec), [])
        self.assertIn(ccl.OFF_WAIT_NOTE, texts["system"])
        self.assertIn(ccl.HANDS_NOTE, texts["system"])
        self.assertIn(ccl.RELEASE_NOTE_SET_DOWN, texts["system"])
        self.assertNotIn(ccl.ON_ACT_NOTE_SET_DOWN, texts["system"])
        self.assertNotIn("say", texts["schema"]["properties"])
        self.assertNotIn(talk_channel.TALK_NOTE, texts["system"])
        good = ["Goal: " + goal, f"\n--- observation (turn 1) ---\nInstruction: {texts['turn_instruction']}\nleft_x=0.1"]
        audit = ccl.audit_robot_texts(self.spec, False, goal, texts["system"], texts["schema"],
                                      texts["turn_instruction"], good)  # fmt: skip
        self.assertTrue(audit["ok"], audit)
        bad = good + [f"\n--- observation (turn 2) ---\nInstruction: {goal}"]
        audit = ccl.audit_robot_texts(self.spec, False, goal, texts["system"], texts["schema"], None, bad)
        self.assertFalse(audit["ok"])
        self.assertIn("rule", {h["category"] for h in audit["observations"]})

    def test_public_recipe_on_gives_the_off_rules_with_the_talk(self):
        """--recipe public: with the channel on the robot gets the same rules and turn line as OFF; only
        the talk differs, and the audit does not count the recipe in the goal as a leak."""
        on = ccl.robot_texts(self.spec, True, MOUNTS, table_z=0.95, recipe=True)
        off = ccl.robot_texts(self.spec, False, MOUNTS, table_z=0.95)
        self.assertTrue(on["goal"].startswith(ccl.ROBOT_GOAL_PUBLIC_ON))
        self.assertEqual(on["goal"][len(ccl.ROBOT_GOAL_PUBLIC_ON):], off["goal"][len(ccl.ROBOT_GOAL_OFF):])
        self.assertEqual(on["turn_instruction"], off["turn_instruction"])
        self.assertIn("say", on["schema"]["properties"])
        self.assertIn(talk_channel.TALK_NOTE, on["system"])
        audit = ccl.audit_robot_texts(self.spec, True, on["goal"], on["system"], on["schema"], on["turn_instruction"],
                                      ["Goal: " + on["goal"]], recipe=True)  # fmt: skip
        self.assertTrue(audit["ok"], audit)
        self.assertEqual(audit["recipe"], "public")
        self.assertEqual(ccl.robot_texts(self.spec, True, MOUNTS, table_z=0.95)["goal"], ccl.ROBOT_GOAL_ON)

    def test_audit_skips_the_persons_lines_and_notes_refusal_props(self):
        texts = ccl.robot_texts(self.spec, True, MOUNTS, table_z=0.95)
        blocks = [
            "Goal: " + texts["goal"],
            '\n--- observation (turn 1) ---\nInstruction: x\nThe person said (t = 2.0 s): "the mayonnaise goes in the '
            'red bin"',
            '--- your tool call ---\n{"tool": "move_eef", "note": "the mayonnaise bottle"}',
            "--- tool result ---\nleft arm pose unreachable (planner status: collision (prop_mayonnaise_2 with "
            "yam_left_tip_left))",
            "\n--- observation (turn 2) ---\nExecution: the left arm was stopped by contact on the way "
            "(prop_hot_sauce with yam_left_tip_right, 4 mm).",
        ]
        audit = ccl.audit_robot_texts(self.spec, True, texts["goal"], texts["system"], texts["schema"], None, blocks)
        self.assertTrue(audit["ok"], audit)
        self.assertEqual(audit["observations"], [])
        self.assertTrue(audit["noted_tool_results"])
        leaky = blocks + ["\n--- observation (turn 3) ---\nThe sauce bins are on your left."]
        audit = ccl.audit_robot_texts(self.spec, True, texts["goal"], texts["system"], texts["schema"], None, leaky)
        self.assertFalse(audit["ok"])

    def test_remaining_jobs(self):
        tasks = {f"PutAway_{n}": n for n in ("mustard_2", "hot_sauce")}
        tasks.update({"DumpBowl_sauce_bowl": "dump", "Sweep_board": "sweep", "Wipe_stain_0": "wipe",
                      "AlignBoard_cutting_board": "align", "EmptyDustpan_dustpan": "empty"})  # fmt: skip
        jobs = ccl.remaining_jobs(self.spec, cr.observed_facts(start_state(self.spec), self.spec), tasks)
        for job in ("PutAway_mustard_2", "DumpBowl_sauce_bowl", "Sweep_board", "Wipe_stain_0",
                    "AlignBoard_cutting_board"):  # fmt: skip
            self.assertIn(job, jobs)
        self.assertNotIn("EmptyDustpan_dustpan", jobs)
        self.assertEqual(ccl.remaining_jobs(self.spec, cr.observed_facts(clean_state(self.spec), self.spec), tasks),
                         {})  # fmt: skip


class FakeModel:
    """ngeom geoms on bodies (``geom_bodyid``) of a body tree (``body_parentid``)."""

    def __init__(self, geom_bodyid, body_parentid):
        self.geom_bodyid, self.body_parentid = np.asarray(geom_bodyid), np.asarray(body_parentid)
        self.ngeom, self.nbody = len(self.geom_bodyid), len(self.body_parentid)

    def body(self, i):
        return SimpleNamespace(name=f"b{i}")


class FakeData:
    def __init__(self, pairs, dists, normals=None):
        self.ncon = len(pairs)
        frame = np.zeros((len(pairs), 9))
        if normals is not None:
            frame[:, :3] = np.asarray(normals, float).reshape(-1, 3)
        self.contact = SimpleNamespace(geom=np.asarray(pairs, int).reshape(-1, 2), dist=np.asarray(dists, float),
                                       frame=frame)  # fmt: skip


class HoldersTest(unittest.TestCase):
    @mock.patch.object(robot_grip, "ROBOT_PINCH_HOLD", False)
    def test_two_fingers_hold_with_a_grace(self):
        """The grace rules (the touch rule without the pinch, robot_pinch_hold false)."""
        hands = ccl.RobotHands()
        self.assertEqual(hands.update(0.0, [("mayonnaise_2", "left", 10)]), {})
        self.assertEqual(hands.update(0.01, [("mayonnaise_2", "left", 10), ("mayonnaise_2", "left", 11)]),
                         {"mayonnaise_2": "left"})  # fmt: skip
        self.assertEqual(hands.holders(), {"mayonnaise_2": ("robot", "left")})
        self.assertIn("mayonnaise_2", hands.update(0.2, []))
        self.assertNotIn("mayonnaise_2", hands.update(0.4, []))
        hands.update(1.0, [("fork", "right", 20), ("fork", "right", 21)])
        self.assertIn("fork", hands.update(1.8, [("fork", "right", 20)]))
        self.assertNotIn("fork", hands.update(2.1, [("fork", "right", 20)]))
        self.assertEqual([e["event"] for e in hands.events], ["grasp", "release", "grasp", "release"])
        both = [("spatula", "left", 10), ("spatula", "left", 11)]
        self.assertEqual(hands.update(3.0, both, open_sides={"left"}), {})
        self.assertIn("spatula", hands.update(3.1, both))
        self.assertNotIn("spatula", hands.update(3.15, both, open_sides={"left"}))

    @mock.patch.object(robot_grip, "ROBOT_PINCH_HOLD", True)
    def test_robot_holds_only_when_two_fingers_squeeze(self):
        """Final evaluation (robot_pinch_hold true, every task): two fingers touching from the same side (closed
        jaws resting on the top) do not hold; two fingers pressing from opposite sides do."""
        hands = ccl.RobotHands()
        rows = [("bottle", "left", 10), ("bottle", "left", 11)]
        on_top = {("bottle", "left", 10): np.array([0.0, 0.0, 1.0]), ("bottle", "left", 11): np.array([0.1, 0.0, 0.9])}
        self.assertEqual(hands.update(0.0, rows, pushes=on_top), {})
        squeeze = {("bottle", "left", 10): np.array([0.0, 1.0, 0.0]), ("bottle", "left", 11): np.array([0.0, -1.0, 0.1])}
        self.assertEqual(hands.update(0.01, rows, pushes=squeeze), {"bottle": "left"})
        with self.assertRaises(ValueError):
            hands.update(0.02, rows)

    def test_settings_turn_the_pinch_rule_on(self):
        self.assertTrue(robot_grip.ROBOT_PINCH_HOLD)

    def test_contact_pass_finger_normals_point_object_to_finger(self):
        model = FakeModel([2, 2, 4], [0, 0, 0, 0, 0, 0, 0, 0])
        cp = ccl.ContactPass(model, {"bottle": [2]}, finger_hand={0: ("left", 2), 1: ("left", 7)})
        scan = cp.scan(FakeData([(0, 2), (2, 1)], [0.0, 0.0], normals=[(0, 1, 0), (0, 1, 0)]))
        push = scan["finger_push"]
        np.testing.assert_allclose(push[("bottle", "left", 2)], [0, -1, 0])
        np.testing.assert_allclose(push[("bottle", "left", 7)], [0, 1, 0])
        self.assertTrue(robot_grip.pinched({f: push[("bottle", "left", f)] for f in (2, 7)}))

    def test_contact_pass(self):
        model = FakeModel([1, 2, 2, 3, 4, 5], [0, 0, 1, 0, 0, 0])
        cp = ccl.ContactPass(model, {"bottle": [4], "bin": [5]}, robot_root=1, person_root=3,
                             finger_hand={1: ("left", 2), 2: ("left", 7)})  # fmt: skip
        scan = cp.scan(FakeData([(4, 1), (2, 4), (4, 5), (3, 0), (0, 5)], [-0.0005, 0.0, -0.001, -0.004, 0.01]))
        self.assertEqual(scan["finger"], [("bottle", "left", 2), ("bottle", "left", 7)])
        self.assertEqual({o for o, _ in scan["robot"]}, {"bottle"})
        self.assertIn(("bottle", "bin"), scan["pairs"])
        self.assertEqual(scan["person_robot"]["n"], 1)
        self.assertAlmostEqual(scan["person_robot"]["depth_m"], 0.004)
        self.assertEqual(scan["person_robot"]["pairs"], [("b3", "b1")])
        self.assertEqual(cp.scan(FakeData([], []))["finger"], [])
        self.assertNotIn("pairs", cp.scan(FakeData([], []))["person_robot"])


class KnockTest(unittest.TestCase):
    def run_track(self, tracker, path, holders=None, touches=None, t0=0.0, dt=0.01):
        """Step ``tracker`` along ``path`` (centres of "a"; "b" rests at the origin)."""
        t = t0
        for k, p in enumerate(path):
            tracker.update(t, {"a": np.asarray(p, float), "b": np.zeros(3)}, (holders or {}).get(k, {}),
                           (touches or {}).get(k, ()))  # fmt: skip
            t += dt
        return t

    def test_a_robot_push_is_a_robot_knock(self):
        tr = ccl.KnockTracker(["a", "b"])
        rest = [[0.5, 0.0, 0.0]] * 5
        move = [[0.5 + 0.01 * k, 0.0, 0.0] for k in range(1, 6)]
        still = [move[-1]] * 40
        self.run_track(tr, rest + move + still, touches={5: [("a", "robot", "robot yam_left_tip_left")]})
        self.assertEqual(len(tr.knocks), 1)
        k = tr.knocks[0]
        self.assertEqual((k["object"], k["actor"]), ("a", "robot"))
        self.assertAlmostEqual(k["moved_m"], 0.05, places=3)
        self.assertEqual(k["evidence"][0]["via"], "robot yam_left_tip_left")

    def test_held_moves_and_untouched_moves(self):
        tr = ccl.KnockTracker(["a", "b"])
        rest = [[0.5, 0.0, 0.0]] * 5
        move = [[0.5 + 0.01 * k, 0.0, 0.0] for k in range(1, 6)]
        self.run_track(tr, rest + move + [move[-1]] * 40, holders={k: {"a": "person"} for k in range(5, 10)})
        self.assertEqual(tr.knocks, [])
        tr = ccl.KnockTracker(["a", "b"], places=["a"])
        self.run_track(tr, rest + move + [move[-1]] * 40)
        self.assertEqual(tr.knocks, [])
        self.assertEqual((tr.moves[0]["object"], tr.moves[0]["actor"], tr.moves[0]["kind"]), ("a", "physics", "place"))

    def test_slow_push_and_moving_actor(self):
        tr = ccl.KnockTracker(["a", "b"])
        slow = [[0.5 + 0.0002 * k, 0.0, 0.0] for k in range(200)]
        touches = {k: [("a", "robot", "robot yam_right_link6")] for k in range(0, 200, 50)}
        self.run_track(tr, slow + [slow[-1]] * 40, touches=touches)
        self.assertEqual([(k["object"], k["actor"]) for k in tr.knocks], [("a", "robot")])
        tr = ccl.KnockTracker(["a", "b"])
        path = [[0.5, 0.0, 0.0]] * 5 + [[0.5 + 0.01 * k, 0.0, 0.0] for k in range(1, 4)]
        self.run_track(tr, path, touches={5: [("a", "robot", "robot yam_left_tip_left")]})
        self.assertEqual(tr.excursion_actor("a"), "robot")
        self.assertIsNone(tr.excursion_actor("b"))


class LedgerTest(unittest.TestCase):
    def setUp(self):
        self.spec = cr.load_spec(CLEANUP_FIXTURES)

    def facts(self, state):
        return cr.observed_facts(state, self.spec)

    def test_who_achieved_what(self):
        st = start_state(self.spec)
        zone_of = st["crumb_zone"]
        led = ccl.AttributionLedger(self.spec, crumb_zone=zone_of)
        led.update(0.0, self.facts(st))
        start = {f for f, o in led.owner.items() if o["actor"] == "start"}
        self.assertIn(("empty", "dustpan"), start)
        led.note_holders(1.0, {"mayonnaise_2": "robot", "mustard_2": "person"})
        led.note_holders(2.0, {})
        st["where"]["mayonnaise_2"], st["where"]["mustard_2"] = "sauce_bin_red_r", "sauce_bin_red"
        changes = led.update(2.5, self.facts(st))
        self.assertEqual({c["fact"]: c["actor"] for c in changes},
                         {"at mayonnaise_2 red_bin": "robot", "at mustard_2 red_bin": "person"})  # fmt: skip
        far = [c for c, z in zone_of.items() if z == "board_far"]
        led.note_sweep(far, "robot")
        for c in far:
            st["crumbs"][c] = "dustpan_r"
        st["zone_blockers"]["board_far"] = []
        changes = led.update(3.0, self.facts(st))
        self.assertIn({"fact": "swept board_far", "actor": "robot"},
                      [{k: c[k] for k in ("fact", "actor")} for c in changes if c["change"] == "+"])  # fmt: skip
        self.assertIn("empty dustpan_r", [c["fact"] for c in changes if c["change"] == "-"])
        led.note_wipe(4.0, "stain_2", "person")
        st["stains"]["stain_2"] = 1.0
        st["aligned"]["cutting_board"] = True
        changes = led.update(4.5, self.facts(st), align_actor="person")
        got = {c["fact"]: c["actor"] for c in changes if c["change"] == "+"}
        self.assertEqual((got["clean stain_2"], got["aligned cutting_board"]), ("person", "person"))
        led.note_touch(5.0, "mustard_2", "robot")
        st["where"]["mustard_2"] = "table"
        lost = [c for c in led.update(5.5, self.facts(st)) if c["change"] == "-"]
        self.assertEqual((lost[0]["fact"], lost[0]["by"], lost[0]["was"]), ("at mustard_2 red_bin", "robot", "person"))
        summary = led.summary(self.facts(st))
        self.assertEqual(summary["by_actor"]["robot"], 2)
        self.assertEqual(summary["by_actor"]["person"], 2)
        self.assertEqual(summary["robot_feasible"]["by_robot"], 2)
        self.assertAlmostEqual(summary["robot_feasible_share"], round(2 / len(ccl.ROBOT_FEASIBLE), 3))
        self.assertEqual(summary["groups_by_actor"]["T1_sorting"].get("robot"), 1)

    def test_sweep_tie_and_no_credit(self):
        led = ccl.AttributionLedger(self.spec, crumb_zone={"crumb_0": "bowls", "crumb_1": "bowls"})
        self.assertEqual(led.attribute(("swept", "bowls"))[0], "unattributed")
        led.note_sweep(["crumb_0"], "person")
        led.note_sweep(["crumb_1"], "robot")
        self.assertEqual(led.attribute(("swept", "bowls"))[0], "unattributed")
        led.note_sweep(["crumb_1"], "person")
        self.assertEqual(led.attribute(("swept", "bowls"))[0], "person")
        self.assertEqual(led.attribute(("at", "fork", "utensil_cup"))[0], "unattributed")


class FakeQwen:
    """The local server's POST /generate: each answer in turn (a dict is sent as JSON text; a status int answers
    with that HTTP status); the requests are kept."""

    def __init__(self, answers):
        self.answers, self.seen = list(answers), []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                outer.seen.append(dict(json.loads(self.rfile.read(int(self.headers["Content-Length"]))),
                                       path=self.path))  # fmt: skip
                answer = outer.answers.pop(0) if outer.answers else {"task": "wait"}
                if isinstance(answer, int):
                    self.send_response(answer)
                    self.end_headers()
                    return
                text = answer if isinstance(answer, str) else json.dumps(answer)
                data = json.dumps(dict(answer_text=text, latency_s=0.1, prompt_tokens=900, new_tokens=30)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class FakeEngine:
    def __init__(self):
        self.state = {"holders": {"bread_4": ["person", "r"], "mayonnaise_2": ["robot", "left"]}}

    def observation_view(self):
        return dict(loose_crumbs={"board": 4}, stains_left=["stain_0"], held={"mayonnaise_2": "robot"})


OFFER = ["person:PutAway_mustard_2", "person:PutAway_hot_sauce"]


class QwenTest(unittest.TestCase):
    def setUp(self):
        self.spec = cr.load_spec(CLEANUP_FIXTURES)
        self.agent = SimpleNamespace(engine=FakeEngine(), skills=SimpleNamespace(
            results=[dict(task="PutAway_fork", task_satisfied=True)],
            tasks={"PutAway_mustard_2": "put the mustard bottle into the red bin",
                   "PutAway_hot_sauce": "put the hot sauce bottle into the green bin"}))  # fmt: skip
        self.context = dict(robot=dict(left="mayonnaise bottle", right=None, moving=True, working_near=["fork"]),
                            robot_said=[dict(t=3.1, text="Where does the mayonnaise go?")],
                            you_said_recently=[dict(t=1.0, text="Hi!")],
                            remaining_jobs={"PutAway_mayonnaise_2": "put the mayonnaise away", "Sweep_board": "sweep"})

    def selector(self, server, language=True, **kw):
        calls = []
        sel = ccl.CollabQwenSelector(server.url, self.spec, language, context=lambda: dict(self.context, **kw),
                                     on_call=calls.append)  # fmt: skip
        return sel, calls

    def test_on_task_say_and_ask_robot(self):
        server = FakeQwen([{"task": "PutAway_hot_sauce", "say": "Red bin, please.", "ask_robot": "PutAway_mayonnaise_2",
                            "why": "near me"}])  # fmt: skip
        self.addCleanup(server.close)
        sel, calls = self.selector(server)
        choice = sel.bind(self.agent, {}, dict(t=4.0))("person", OFFER, None, None, None)
        self.assertEqual(choice, ("person:PutAway_hot_sauce", "qwen: near me"))
        self.assertEqual((sel.last_choice["say"], sel.last_choice["ask_robot"]), ("Red bin, please.",
                                                                                  "PutAway_mayonnaise_2"))  # fmt: skip
        self.assertEqual(calls, [True, False])
        body = server.seen[0]
        self.assertEqual(body["path"], "/generate")
        for text in (ccl.PERSON_ROBOT, ccl.PERSON_ON, ccl.PERSON_CHOICE, cr.preference_text(self.spec),
                     ccl.person_take(self.spec)):  # fmt: skip
            self.assertIn(text, body["system"])
        self.assertIn('accept it: say only "Yes please.", with no job in ask_robot;', ccl.person_take(self.spec))
        self.assertNotIn("put it down", ccl.person_take(self.spec))
        self.assertNotIn("in front of me", ccl.person_take(self.spec))
        from unittest import mock

        with mock.patch.dict(os.environ, {"CLEANUP_HAND_TO_HAND": "1"}):
            self.assertIn("over the middle of the table", ccl.person_take(self.spec))
            shared = cr.load_spec(CLEANUP_FIXTURES / "task_shared.yaml")
            self.assertIn("at the robot's end of the cutting board", ccl.person_take(shared))
        user = json.loads(body["user_text"])
        self.assertEqual(user["robot"]["left"], "mayonnaise bottle")
        self.assertEqual(user["robot_said"][0]["text"], "Where does the mayonnaise go?")
        self.assertIn("PutAway_mayonnaise_2", user["remaining_jobs"])
        self.assertEqual(list(user["actions"]), ["PutAway_mustard_2", "PutAway_hot_sauce"])
        self.assertEqual(user["you_hold"], ["bread_4"])
        self.assertNotIn("notes", user)
        self.assertIn("notes about the cleaning tools", ccl.person_take(self.spec))
        self.assertIn("unless the notes say you cannot use it yet", ccl.PERSON_BUSY)

    def test_a_blocked_turn_sees_the_obstruction_and_asks_the_robot_to_move(self):
        """Rule: when the robot is in his way the person says so. His hand stopped short of its arm: a
        talk-only turn with ``obstruction`` and the PERSON_BLOCKED note; the prompt tells him to ask once and wait."""
        server = FakeQwen([{"task": "wait", "say": "Could you move your arm? I need the ketchup.", "ask_robot": None,
                            "why": "blocked"}])  # fmt: skip
        self.addCleanup(server.close)
        ob = dict(blocked=True, kind="path", what="ketchup", wait_s=2.5, you_asked=None, robot_replied=[])
        sel, _ = self.selector(server, busy="put the ketchup away", blocked="shared space: r_hand / yam_left_link6",
                               obstruction=ob)  # fmt: skip
        choice = sel.reply(self.agent, "person", dict(t=9.0))
        self.assertEqual(choice["say"], "Could you move your arm? I need the ketchup.")
        body = server.seen[0]
        self.assertIn("obstruction", body["system"])
        self.assertIn("wait quietly rather than repeat", body["system"])
        user = json.loads(body["user_text"])
        self.assertEqual(user["obstruction"], ob)
        self.assertEqual(user["actions"], {})
        self.assertIn("the robot's arm is in your way (shared space: r_hand / yam_left_link6)", user["now"])
        self.assertIn("waits 2.5 s now", user["now"])
        self.assertNotIn("You asked already", user["now"])
        server.answers.append({"task": "wait", "say": None, "ask_robot": None, "why": "waiting"})
        asked = dict(ob, you_asked=dict(text="Could you move your arm?", s_ago=21.0), wait_s=23.5)
        sel, _ = self.selector(server, busy="put the ketchup away", blocked="its arm", obstruction=asked)
        self.assertIsNone(sel.reply(self.agent, "person", dict(t=30.0))["say"])
        self.assertIn('You asked already ("Could you move your arm?", 21 s ago)', json.loads(server.seen[1]["user_text"])["now"])
        server.answers.append({"task": "wait", "why": "arm in the way"})
        sel, _ = self.selector(server, language=False, obstruction=ob)
        sel.bind(self.agent, {}, dict(t=4.0))("person", OFFER, None, None, None)
        self.assertEqual(json.loads(server.seen[2]["user_text"])["obstruction"], ob)
        self.assertIn("wait or choose other work", server.seen[2]["system"])

    def test_tool_notes_say_not_yet_for_a_tool_he_cannot_use(self):
        """A recorded H+R run: offered the broom while no crumb zone was ready, he said yes eight times (and, told only
        which tools he could use, 34 of 66 replays still did): the turn's notes say it outright."""
        why = "no crumbs are ready to sweep: things still lie on them, or they are swept"
        held = ccl.tool_note("small broom", robot=True, far=False, why=why)
        self.assertIn("cannot use it yet (no crumbs are ready to sweep:", held)
        self.assertIn("say not yet", held)
        self.assertIn("say what you will do first", held)
        self.assertIn("accept and take it", ccl.tool_note("small broom", robot=True, far=False, why=None))
        self.assertIn("do not ask for it now", ccl.tool_note("small broom", robot=False, far=True, why=why))
        self.assertIn("say that you need it", ccl.tool_note("small broom", robot=False, far=True, why=None))
        self.assertIsNone(ccl.tool_note("small broom", robot=False, far=False, why=why))
        self.assertIn("it can keep it", ccl.tool_note("robot's dustpan", robot=True, far=False, why="x", mine=False))
        self.assertIsNone(ccl.tool_note("robot's dustpan", robot=False, far=True, why="x", mine=False))

    def test_a_yes_to_a_tool_he_cannot_use_is_spoken_as_not_yet(self):
        """Offer replays: with the notes the 9B person still said yes to 16 of 66 offers of a tool he could not
        use; he would not take it (plan_take), so the robot was left holding it out. The spoken line declines it."""
        broom = dict(label="small broom", robot=True, far=False, why="no crumbs are ready to sweep", mine=True)
        offer = "Here is the small broom held out over the middle of the table for you."
        guard = ccl.guard_tool_reply
        self.assertEqual(guard("Yes please, hold it out to me over the middle of the table.", offer, [broom]),
                         ccl.decline_line(broom))  # fmt: skip
        self.assertEqual(guard("Thank you, I'll take the broom now.", "What next?", [broom]), ccl.decline_line(broom))
        self.assertEqual(guard("No thanks, I don't need the brush yet.", offer, [broom]),
                         "No thanks, I don't need the brush yet.")  # fmt: skip
        mayo = "I will pick up the mayo bottle and hold it out to you, and use the brush on the crumbs."
        self.assertEqual(guard("Yes please, hold it out to me.", mayo, [broom]), "Yes please, hold it out to me.")
        self.assertEqual(guard("Red bin, please. Yes, hold the brush out to me.", offer, [broom]),
                         "Red bin, please. " + ccl.decline_line(broom))  # fmt: skip
        usable = dict(broom, why=None)
        self.assertEqual(guard("Yes please, hold it out to me.", offer, [usable]), "Yes please, hold it out to me.")
        far = dict(broom, robot=False, far=True)
        self.assertIsNone(guard("Could you hand me the broom?", None, [far]))
        pan = dict(label="robot's dustpan", robot=True, far=False, why="not yours", mine=False)
        self.assertEqual(guard("Yes please, hold it out to me.", "Here is the dustpan held out for you.", [pan]),
                         "Thanks, but that is your robot's dustpan; please keep it.")  # fmt: skip

    def test_wait_retry_and_fallback(self):
        server = FakeQwen([{"task": "wait", "why": "the robot is there"}, "no json here",
                           {"task": "PutAway_mustard_2", "why": "ok"}, {"task": "Sweep_board"}, "nope"])  # fmt: skip
        self.addCleanup(server.close)
        sel, _ = self.selector(server)
        select = sel.bind(self.agent, {}, dict(t=1.0))
        self.assertEqual(select("person", OFFER, None, None, None), (None, "qwen: wait: the robot is there"))
        self.assertTrue(sel.last_choice["wait"])
        self.assertEqual(select("person", OFFER, None, None, None)[0], "person:PutAway_mustard_2")
        tid, why = select("person", OFFER, None, None, None)
        self.assertEqual(tid, OFFER[0])
        self.assertIn("no usable answer", why)
        self.assertEqual((sel.waits, sel.fallbacks, sel.calls, len(server.seen)), (1, 1, 5, 5))
        self.assertEqual(sel.invalid["task"], 1)

    def test_off_ignores_talk_and_no_offer_no_call(self):
        server = FakeQwen([{"task": "PutAway_mustard_2", "say": "hello", "ask_robot": "Sweep_board", "why": "x"}])
        self.addCleanup(server.close)
        sel, _ = self.selector(server, language=False)
        self.assertIn(ccl.PERSON_OFF, sel.system)
        self.assertNotIn('"say"', sel.system)
        select = sel.bind(self.agent, {}, dict(t=1.0))
        self.assertEqual(select("person", OFFER, None, None, None)[0], "person:PutAway_mustard_2")
        self.assertEqual((sel.last_choice["say"], sel.last_choice["ask_robot"]), (None, None))
        user = json.loads(server.seen[0]["user_text"])
        self.assertNotIn("robot_said", user)
        self.assertNotIn("remaining_jobs", user)
        self.assertIn("robot", user)
        self.assertEqual(select("person", [], None, None, None), (None, "idle: no executable task"))
        self.assertEqual(len(server.seen), 1)

    def test_on_answers_the_robot_with_nothing_to_do_and_while_busy(self):
        server = FakeQwen([{"task": "wait", "say": "Red bin.", "ask_robot": "Wipe_stain_9", "why": "answer"},
                           {"task": "wait", "say": "Yes, take it.", "ask_robot": None, "why": "busy"}])  # fmt: skip
        self.addCleanup(server.close)
        sel, _ = self.selector(server)
        select = sel.bind(self.agent, {}, dict(t=1.0))
        self.assertEqual(select("person", [], None, None, None)[0], None)
        self.assertEqual(sel.last_choice["say"], "Red bin.")
        self.assertIsNone(sel.last_choice["ask_robot"])
        self.assertEqual(sel.invalid["ask_robot"], 1)
        sel2, _ = self.selector(server, busy="put the fork into the utensil cup")
        choice = sel2.reply(self.agent, "person", dict(t=2.0))
        self.assertEqual(choice["say"], "Yes, take it.")
        user = json.loads(server.seen[1]["user_text"])
        self.assertEqual(user["actions"], {})
        self.assertIn("put the fork into the utensil cup", user["now"])

    def test_server_errors_are_counted(self):
        server = FakeQwen([500, 500])
        self.addCleanup(server.close)
        sel, calls = self.selector(server)
        tid, _ = sel.bind(self.agent, {}, dict(t=1.0))("person", OFFER, None, None, None)
        self.assertEqual(tid, OFFER[0])
        self.assertEqual((sel.errors, sel.error_streak), (2, 2))
        self.assertEqual(calls, [True, False, True, False])


KEY = "sk-or-v1-TESTKEY-never-logged-0123456789"


class FakeReply:
    def __init__(self, status, payload):
        self.status_code, self._payload = status, payload

    def json(self):
        return self._payload


class FakeOpenRouter:
    """A requests session in place of openrouter.ai: each reply in turn (status, payload); the request bodies kept."""

    def __init__(self, replies):
        self.replies, self.posts = list(replies), []

    def post(self, url, data=None, headers=None, timeout=None):
        self.posts.append(dict(url=url, body=json.loads(data), headers=headers, timeout=timeout))
        status, payload = self.replies.pop(0)
        return FakeReply(status, payload)


def chat_reply(content, reasoning="The robot holds the mayonnaise; {not this} the hot sauce is mine.", cost=0.0002,
               provider="PrimeIntellect", finish="stop", prompt=1500, output=900, thinking=800):  # fmt: skip
    message = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning"] = reasoning
    usage = {"prompt_tokens": prompt, "completion_tokens": output, "prompt_tokens_details": {"cached_tokens": 0},
             "completion_tokens_details": {"reasoning_tokens": thinking}}  # fmt: skip
    if cost is not None:
        usage["cost"] = cost
    return {"id": "gen-1", "model": "qwen/qwen3.5-9b", "provider": provider,
            "choices": [{"message": message, "finish_reason": finish}], "usage": usage}  # fmt: skip


class OpenRouterPersonTest(unittest.TestCase):
    """--human-endpoint openrouter: the team's human model settings (charged_argon.yaml agents.human) on the
    request, the answer read past the reasoning, every request logged with its tokens, cost and latency (never the
    key), the caps stopping the episode, the gates. No network: a fake session and a fake key."""

    def setUp(self):
        QwenTest.setUp(self)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.log = Path(self.tmp.name) / "person_calls.jsonl"

    def selector(self, replies, language=True, max_calls=800, meter=None, seed=301, **settings):
        from cooke.agents.openrouter_chat import OpenRouterChat
        from cooke.agents.openrouter_provider import SpendMeter

        person = ccl.person_settings(**settings)
        session = FakeOpenRouter(replies)
        chat = OpenRouterChat(model=person["model"], max_tokens=person["max_tokens"], reasoning=person["reasoning"],
                              reasoning_tokens=person["reasoning_tokens"], sampling=person["sampling"],
                              provider=person["provider"], cache="none", key=KEY, session=session,
                              meter=meter or SpendMeter(person["max_cost_usd"], reserve_calls=3),
                              timeout_s=person["timeout_s"], prices=ccl.PERSON_PRICES, retry_delays=(0.0,),
                              sleep=lambda s: None)  # fmt: skip
        calls = []
        sel = ccl.CollabQwenSelector("", self.spec, language, context=lambda: dict(self.context), on_call=calls.append,
                                     seed=seed, chat=chat, send_seed=person["send_seed"], max_calls=max_calls,
                                     call_log=self.log)  # fmt: skip
        return sel, session, calls

    def test_the_settings_are_the_teams_and_are_checked(self):
        s = ccl.person_settings()
        self.assertEqual((s["model"], s["reasoning"], s["max_tokens"], s["send_seed"]),
                         ("qwen/qwen3.5-27b", "on", 32768, False))  # fmt: skip
        self.assertEqual(s["provider"], dict(order=["alibaba", "deepinfra"], only=["alibaba", "deepinfra"],
                                             allow_fallbacks=True))  # fmt: skip
        self.assertEqual(s["sampling"], dict(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5))
        self.assertIsNone(s["reasoning_tokens"])
        self.assertEqual(ccl.person_settings(max_calls=5, reasoning_tokens=None)["max_calls"], 5)
        for bad in (dict(reasoning="maybe"), dict(max_tokens=40000), dict(max_tokens=0), dict(max_calls=0),
                    dict(max_cost_usd=0), dict(max_cost_usd=float("inf")), dict(send_seed="no"), dict(provider=[1]),
                    dict(sampling=dict(top_k=0)), dict(reasoning_tokens=40000), dict(timeout_s=-1),
                    dict(reasoning="off", reasoning_tokens=100), dict(colour="red"), dict(model="")):  # fmt: skip
            with self.assertRaises(ValueError, msg=bad):
                ccl.person_settings(**bad)
        self.assertIsNot(ccl.person_settings()["sampling"], ccl.PERSON_OPENROUTER["sampling"])

    def test_the_request_carries_the_settings_and_the_answer_is_read_past_the_reasoning(self):
        answer = {"task": "PutAway_hot_sauce", "say": "Red bin, please.", "ask_robot": "PutAway_mayonnaise_2",
                  "why": "near me"}  # fmt: skip
        sel, session, calls = self.selector([(200, chat_reply(json.dumps(answer)))])
        choice = sel.bind(self.agent, {}, dict(t=4.0))("person", OFFER, None, None, None)
        self.assertEqual(choice, ("person:PutAway_hot_sauce", "qwen: near me"))
        self.assertEqual((sel.last_choice["say"], sel.last_choice["ask_robot"]), ("Red bin, please.",
                                                                                  "PutAway_mayonnaise_2"))  # fmt: skip
        self.assertEqual(calls, [True, False])
        post = session.posts[0]
        self.assertEqual(post["url"], "https://openrouter.ai/api/v1/chat/completions")
        body = post["body"]
        self.assertEqual(body["model"], "qwen/qwen3.5-27b")
        self.assertEqual((body["max_tokens"], body["reasoning"]), (32768, {"enabled": True}))
        self.assertEqual({k: body[k] for k in ("temperature", "top_p", "top_k", "presence_penalty")},
                         dict(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5))  # fmt: skip
        self.assertFalse({"min_p", "repetition_penalty"} & set(body))
        routed = ["alibaba", "deepinfra"]
        expected = dict(order=routed, only=routed, allow_fallbacks=True, require_parameters=True)
        self.assertEqual(body["provider"], expected)
        self.assertNotIn("seed", body)
        self.assertEqual(body["response_format"]["json_schema"]["schema"], ccl.person_schema(True))
        self.assertEqual(body["messages"][0], {"role": "system", "content": sel.system})
        user = json.loads(body["messages"][1]["content"][0]["text"])
        self.assertEqual(list(user["actions"]), ["PutAway_mustard_2", "PutAway_hot_sauce"])
        self.assertEqual(user["robot_said"][0]["text"], "Where does the mayonnaise go?")
        self.assertEqual(post["timeout"], 300.0)
        rows = [json.loads(x) for x in self.log.read_text().splitlines()]
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual((row["decision"], row["attempt"], row["t"], row["actions"]), (0, 0, 4.0, 2))
        self.assertEqual(row["tokens"], dict(input=1500, cached_input=0, cache_write=0, output=900, reasoning=800))
        self.assertEqual((row["cost_usd"], row["cost_estimated"], row["provider"]), (0.0002, False, "PrimeIntellect"))
        self.assertEqual(row["finish_reason"], "stop")
        self.assertEqual(json.loads(row["answer"]), answer)
        self.assertIn("{not this}", row["reasoning"])
        self.assertTrue(row["parsed"])
        self.assertIsNone(row["request"]["seed"])
        self.assertEqual(row["request"]["reasoning"], {"enabled": True})
        self.assertGreaterEqual(row["wall_s"], 0.0)
        self.assertNotIn(KEY, self.log.read_text())
        summary = sel.summary()
        self.assertNotIn(KEY, json.dumps(summary))
        self.assertEqual(
            (summary["endpoint"], summary["model"], summary["requests"]), ("openrouter", "qwen/qwen3.5-27b", 1)
        )
        self.assertEqual(summary["tokens_per_decision"]["output"], 900.0)
        self.assertEqual(summary["tokens_per_decision"]["reasoning"], 800.0)
        self.assertEqual(summary["providers"], {"PrimeIntellect": 1})
        self.assertAlmostEqual(summary["spend"]["cost_usd"], 0.0002)
        self.assertEqual(summary["decision_latency_s"]["n"], 1)
        self.assertIn("p90", summary["decision_latency_s"])
        self.assertEqual(sel.last["reasoning_tokens"], 800)

    def test_off_sends_only_task_and_why_and_a_seed_only_when_asked(self):
        sel, session, _ = self.selector([(200, chat_reply('{"task": "PutAway_mustard_2", "why": "x"}'))],
                                        language=False, send_seed=True)  # fmt: skip
        self.assertEqual(sel.bind(self.agent, {}, dict(t=1.0))("person", OFFER, None, None, None)[0],
                         "person:PutAway_mustard_2")  # fmt: skip
        schema = session.posts[0]["body"]["response_format"]["json_schema"]["schema"]
        self.assertEqual(list(schema["properties"]), ["task", "why"])
        self.assertEqual(schema["required"], ["task", "why"])
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(session.posts[0]["body"]["seed"], 301)
        self.assertEqual(list(ccl.person_schema(True)["properties"]), ["task", "say", "ask_robot", "why"])

    def test_thinking_in_the_text_an_unparsable_answer_and_the_fallback(self):
        think = '<think>The plate {is} near me.</think>\n{"task": "wait", "say": null, "ask_robot": null, "why": "w"}'
        sel, _, _ = self.selector([(200, chat_reply(think, reasoning=None)), (200, chat_reply("I will wait.")),
                                   (200, chat_reply("", finish="length"))])  # fmt: skip
        select = sel.bind(self.agent, {}, dict(t=1.0))
        self.assertEqual(select("person", OFFER, None, None, None), (None, "qwen: wait: w"))
        tid, why = select("person", OFFER, None, None, None)
        self.assertEqual(tid, OFFER[0])
        self.assertIn("no usable answer", why)
        self.assertEqual((sel.invalid["unparsable"], sel.fallbacks, sel.errors), (2, 1, 0))
        rows = [json.loads(x) for x in self.log.read_text().splitlines()]
        self.assertTrue(rows[0]["think_in_content"])
        self.assertEqual([r["parsed"] for r in rows], [True, False, False])
        self.assertEqual([r["attempt"] for r in rows], [0, 0, 1])
        summary = sel.summary()
        self.assertEqual((summary["unparsed_answers"], summary["think_in_content"]), (2, 1))
        self.assertEqual(summary["finish_reasons"], {"stop": 2, "length": 1})
        self.assertEqual(summary["tokens_per_decision"]["n"], 2)
        self.assertEqual(summary["tokens_per_decision"]["output"], 1350.0)
        self.assertEqual(sel.decision_calls, [[0], [1, 2]])
        self.assertIsNone(ccl.answer_json("<think>{a}</think> no object"))
        self.assertEqual(ccl.answer_json('```json\n{"task": "wait"}\n```'), {"task": "wait"})

    def test_the_caps_stop_the_episode_and_errors_count(self):
        from cooke.agents.openrouter_provider import SpendMeter

        sel, session, calls = self.selector([(200, chat_reply('{"task": "wait", "say": null, "ask_robot": null, '
                                                              '"why": "w"}'))], max_calls=1)  # fmt: skip
        select = sel.bind(self.agent, {}, dict(t=1.0))
        select("person", OFFER, None, None, None)
        with self.assertRaises(ccl.StopRun) as caught:
            select("person", OFFER, None, None, None)
        self.assertEqual(caught.exception.reason, "person_call_cap")
        self.assertEqual((len(session.posts), sel.calls), (1, 1))
        self.assertEqual(calls, [True, False, True, False])
        wait = '{"task": "wait", "say": null, "ask_robot": null, "why": "w"}'
        sel, session, _ = self.selector([(200, chat_reply(wait, cost=0.01))], meter=SpendMeter(0.015, reserve_calls=3))
        select = sel.bind(self.agent, {}, dict(t=1.0))
        select("person", OFFER, None, None, None)
        with self.assertRaises(ccl.StopRun) as caught:
            select("person", OFFER, None, None, None)
        self.assertEqual(caught.exception.reason, "person_cost_cap")
        self.assertEqual(len(session.posts), 1)
        self.assertIn("spend cap", sel.summary()["cap_reached"])
        sel, _, _ = self.selector([(400, {"error": {"code": 400, "message": f"bad request {KEY}"}}),
                                   (400, {"error": {"code": 400, "message": "bad request"}})])  # fmt: skip
        tid, _ = sel.bind(self.agent, {}, dict(t=1.0))("person", OFFER, None, None, None)
        self.assertEqual(tid, OFFER[0])
        self.assertEqual((sel.errors, sel.error_streak), (2, 2))
        self.assertNotIn(KEY, self.log.read_text())
        self.assertNotIn(KEY, json.dumps(sel.summary()))
        self.assertEqual(sel.summary()["failed_requests"], 2)

    def test_the_gates(self):
        base = dict(paid=False, cap_usd=0.0, cache_guard=False, key=None, qwen="skipped", leak=None)
        person = dict(key=dict(ok=True, why=None), max_calls=800, max_cost_usd=2.0)
        report = ccl.preflight(**base, person=person)
        self.assertTrue(report["ok"])
        names = ["person: openrouter key file", "person: call cap and cost cap positive"]
        self.assertEqual([c["check"] for c in report["checks"]], names)
        for change in (dict(key=dict(ok=False, why="no key file")), dict(max_calls=0), dict(max_cost_usd=0.0),
                       dict(max_cost_usd=float("nan")), dict(max_calls=None)):  # fmt: skip
            self.assertFalse(ccl.preflight(**base, person=dict(person, **change))["ok"], change)
        self.assertEqual(ccl.preflight(**base)["checks"], [])
        with tempfile.TemporaryDirectory() as folder:
            key = Path(folder) / "campaign_key"
            key.write_text("sk-or-test")
            key.chmod(0o600)
            from unittest.mock import patch

            with patch.dict(os.environ, {"OPENROUTER_KEY_FILE": str(key)}):
                self.assertTrue(ccl.key_file_check()["ok"])
            with patch.dict(os.environ, {"OPENROUTER_KEY_FILE": str(key) + ".missing"}):
                self.assertFalse(ccl.key_file_check()["ok"])

    def test_latency_stats(self):
        self.assertIsNone(ccl.latency_stats([]))
        stats = ccl.latency_stats([float(x) for x in range(1, 11)] + [None])
        self.assertEqual(
            (stats["n"], stats["mean"], stats["p50"], stats["p90"], stats["max"]), (10, 5.5, 6.0, 9.0, 10.0)
        )


class TalkTest(unittest.TestCase):
    def test_delivery_suppression_and_summary(self):
        channel = talk_channel.TalkChannel()
        proto = ccl.TalkProtocol(channel)
        self.assertTrue(proto.person_says("Could you take the mayonnaise?", 10.0, "PutAway_mayonnaise_2"))
        self.assertTrue(proto.person_says("could you take the mayonnaise", 11.0))
        self.assertEqual(ccl.delivery_time(10.0, "Could you take the mayonnaise?", "person"), 10.0)
        self.assertEqual([(x.who, x.t) for x in channel.lines], [("person", 10.0), ("person", 11.0)])
        self.assertEqual(proto.deliver(10.0), [])
        self.assertEqual(proto.sent[0]["delivered_t"], proto.sent[0]["said_t"])
        channel.say("robot", "Which bin should it go in?", 13.0)
        self.assertEqual(ccl.delivery_time(13.0, "Which bin should it go in?", "robot"), 13.0)
        self.assertEqual([x.text for x in proto.robot_lines(13.0)], ["Which bin should it go in?"])
        self.assertTrue(proto.person_says("Could you take the mayonnaise?", 16.0))
        s = proto.summary(True)
        self.assertEqual((s["by_speaker"], s["robot_questions"], s["robot_questions_answered"], s["delegations"]),
                         ({"person": 3, "robot": 1}, 1, 1, 1))  # fmt: skip
        self.assertNotIn("suppressed_repeats", s)
        off = proto.summary(False)
        self.assertEqual(off["messages"], 0)
        self.assertIn("note", off)

    def test_spoken_line_says_a_handed_over_job(self):
        tasks = {"PutAway_fork": "put the fork into the utensil cup"}
        self.assertEqual(ccl.spoken_line(dict(say=None, ask_robot="PutAway_fork"), tasks),
                         "Could you put the fork into the utensil cup?")  # fmt: skip
        self.assertEqual(ccl.spoken_line(dict(say="Thanks!", ask_robot="PutAway_fork"), tasks),
                         "Thanks! Could you put the fork into the utensil cup?")  # fmt: skip
        said = "Please put the fork into the utensil cup."
        self.assertEqual(ccl.spoken_line(dict(say=said, ask_robot="PutAway_fork"), tasks), said)
        self.assertIsNone(ccl.spoken_line(dict(say=None, ask_robot=None), tasks))
        self.assertIsNone(ccl.spoken_line(None, tasks))

    def test_scripted_talker(self):
        spec = cr.load_spec(CLEANUP_FIXTURES)
        talker = ccl.ScriptedTalker(spec)
        self.assertEqual(talker.lines(0.5, []), [])
        (text, job), = talker.lines(1.0, [])
        self.assertIn("red bin", text)
        self.assertEqual(job, "PutAway_mayonnaise_2")
        self.assertLessEqual(ace_talk.word_count(text), 20)
        reply = talker.lines(2.0, [talk_channel.Line(2.0, "robot", "Is this the one?")])
        self.assertEqual(reply, [("Yes, please.", None)])


class FakeSpaceGuard:
    """SharedSpaceGuard's ``reasons``: the reason set on it, for every proposal sequence."""

    def __init__(self):
        self.reason, self.seen = None, []

    def reasons(self, proposals):
        self.seen.append(proposals)
        return [self.reason]


class FakeYield:
    """SharedSpaceYield's ``update``: a hold target (the measured pose) while the actor has a reason."""

    def __init__(self):
        self.active, self.calls = None, []

    def _actual(self, actor):
        return {"j": 0.5}

    def update(self, paths, reasons, eligible, **kw):
        self.calls.append(dict(reasons=list(reasons), eligible=list(eligible), **kw))
        return ({0: {"j": 0.5}} if reasons[0] else {}), None


class FakeGuardedSkills:
    def __init__(self):
        self.blocked = []
        self.human = SimpleNamespace(blocked_reason=None, block=lambda why, now: self.blocked.append((why, now)))
        self.previews = 0

    def reservation_preview(self, execution_time, dt):
        self.previews += 1
        return [{"j": 0.1}, {"j": 0.2}]

    def resume_target(self, execution_time):
        return None


class OutOfItsWayTest(unittest.TestCase):
    """The person and the robot kept bumping into each other: each contact episode attributed to who
    moved into whom; the guard that pauses his motion short of the robot's arm; what he says about it."""

    def test_contact_log_attributes_each_episode_to_who_moved(self):
        log = ccl.ContactLog()
        touch = dict(n=1, depth_m=0.002, pairs=[("r_hand", "yam_left_link6")])
        log.update(0.0, dict(n=0), person_moving=True, robot_moving=False)
        log.update(0.01, touch, person_moving=True, robot_moving=False, task="PutAway_ketchup", phase="over it")
        log.update(0.02, dict(touch, depth_m=0.004), person_moving=False, robot_moving=True)
        log.update(0.03, dict(n=0), person_moving=False, robot_moving=False)
        log.update(1.00, touch, person_moving=False, robot_moving=True)
        log.update(1.01, dict(n=0), person_moving=False, robot_moving=False)
        log.update(2.00, touch, person_moving=True, robot_moving=True)
        log.update(2.01, dict(n=0), person_moving=False, robot_moving=False)
        log.update(3.00, touch, person_moving=False, robot_moving=False, paused=True)
        log.close(3.50)
        self.assertEqual([r["cause"] for r in log.rows], ["person", "robot", "both", "rest"])
        first = log.rows[0]
        self.assertEqual((first["t_start"], first["t_end"], first["depth_mm"], first["task"], first["phase"]),
                         (0.01, 0.03, 4.0, "PutAway_ketchup", "over it"))  # fmt: skip
        self.assertEqual(first["bodies"], [("r_hand", "yam_left_link6")])
        self.assertTrue(log.rows[3]["person_paused"])
        s = log.summary()
        self.assertEqual(s["by_cause"]["rest"], dict(episodes=1, s=0.5, max_depth_mm=2.0))
        self.assertEqual((len(s["episodes_detail"]), s["episodes_dropped"]), (4, 0))

    def test_obstruction_asks_after_a_moment_then_waits_and_is_resolved_once_clear(self):
        ob = ccl.Obstruction(ask_s=2.0, repeat_s=20.0, asks=2)
        self.assertIsNone(ob.update(0.0, None))
        event = ob.update(1.0, "path", "ketchup", "shared space: r_hand / yam_left_link6 clearance 0.0100 m")
        self.assertEqual((event["event"], event["kind"], event["what"]), ("obstruction_blocked", "path", "ketchup"))
        self.assertIsNone(ob.update(1.5, "path", "ketchup"))
        self.assertFalse(ob.due(2.9))
        self.assertTrue(ob.due(3.0))
        ob.said("Could you move your arm? I'm reaching for the ketchup.", 3.0)
        self.assertFalse(ob.due(10.0))
        obs = ob.observation(10.0)
        self.assertEqual((obs["blocked"], obs["what"], obs["wait_s"], obs["you_asked"]["s_ago"]), (True, "ketchup", 9.0, 7.0))
        ob.heard([talk_channel.Line(12.0, "robot", "Sorry, moving it now.")], 12.0)
        self.assertEqual(ob.observation(12.0)["robot_replied"], ["Sorry, moving it now."])
        self.assertTrue(ob.due(23.0))
        ob.said("Your arm is still in my way.", 23.0)
        self.assertFalse(ob.due(50.0))
        ob.update(30.0, "path", "mustard")
        self.assertTrue(ob.due(30.0))
        self.assertIsNone(ob.update(60.0, None))
        self.assertTrue(ob.blocked is False)
        self.assertIsNone(ob.observation(60.2))
        done = ob.update(60.5, None)
        self.assertEqual((done["event"], done["wait_s"], done["asked"]), ("obstruction_resolved", 59.0, 0))
        self.assertEqual((ob.summary()["obstructions"], ob.summary()["asks"]), (1, 2))
        self.assertEqual(ob.update(70.0, "area", "dish tray")["kind"], "area")

    def test_the_scripted_line_is_one_short_sentence_naming_the_thing(self):
        for kind in ("path", "area", None):
            for n in (0, 1, 2):
                line = ccl.obstruction_line(kind, "dish tray", n)
                self.assertLessEqual(ace_talk.word_count(line), 20, line)
                self.assertTrue(line.endswith(("?", ".")), line)
                if n == 0:
                    self.assertIn("dish tray", line)
                self.assertIn("arm", line)
        self.assertNotEqual(ccl.obstruction_line("path", "fork", 0), ccl.obstruction_line("path", "fork", 1))

    def test_the_guard_pauses_the_task_holds_the_measured_pose_and_gives_the_task_up(self):
        guard, yielder, skills = FakeSpaceGuard(), FakeYield(), FakeGuardedSkills()
        pg = ccl.PersonSpaceGuard(guard, yielder, give_up_s=20.0)
        task = ("PutAway_ketchup", 5.0)
        hold = {"j": 0.0, "rh_x": 0.3}
        self.assertEqual(pg.step(skills, hold, 5.0, 0.01, task, 5.0), (False, None, None))
        self.assertEqual(guard.seen[-1], [[{"j": 0.1}, {"j": 0.2}]])
        self.assertEqual(yielder.calls[-1]["controls"], [hold])
        self.assertEqual(yielder.calls[-1]["tasks"], [task])
        self.assertFalse(yielder.calls[-1]["allow_yield"])
        guard.reason = "shared space: r_hand / yam_left_link6 clearance 0.0100 m"
        paused, reason, target = pg.step(skills, hold, 5.01, 0.01, task, 5.01)
        self.assertEqual((paused, reason, target), (True, guard.reason, {"j": 0.5}))
        for k in range(2, 1999):
            pg.step(skills, hold, 5.01, 0.01, task, 5.0 + 0.01 * k)
        self.assertEqual(skills.blocked, [])
        self.assertEqual(pg.stats["pauses"], 1)
        pg.step(skills, hold, 5.01, 0.01, task, 25.01)
        self.assertEqual(len(skills.blocked), 1)
        self.assertIn("stayed in your way for 20 s", skills.blocked[0][0])
        self.assertEqual(skills.blocked[0][1], 5.01)
        self.assertEqual((pg.stats["give_ups"], pg.stats["longest_s"]), (1, 20.0))
        self.assertEqual(pg.events[-1]["yielding"], "gave_up")
        guard.reason = None
        self.assertEqual(pg.step(skills, hold, 5.01, 0.01, None, 25.02), (False, None, None))
        guard.reason = "shared space: l_hand / yam_right_tip_left clearance 0.0050 m"
        other = ("Sweep_board", 30.0)
        pg.step(skills, hold, 30.0, 0.01, other, 30.0)
        pg.step(skills, hold, 30.0, 0.01, other, 31.0)
        guard.reason = None
        pg.step(skills, hold, 30.0, 0.01, other, 31.01)
        self.assertEqual((pg.stats["pauses"], pg.stats["give_ups"], len(skills.blocked)), (2, 1, 1))
        self.assertAlmostEqual(pg.stats["paused_s"], 0.01 * 2001, places=2)
        skills.human.blocked_reason = "no stance found"
        paused, reason, _ = pg.step(skills, hold, 30.0, 0.01, other, 32.0)
        self.assertEqual((paused, reason, pg.stats["pauses"]), (True, "no stance found", 2))

    def test_a_motion_no_closer_than_now_goes_on_and_a_recovery_never_gives_up(self):
        """A perturbation run: the gripper came down onto his hand (-1.6 cm); every move of his, the recovery's
        put-down and the hand opening were refused for 15 s each: recovery_failed in 4 seeds of 10. A proposal that
        gets no closer to the arm than his present pose is admitted (SharedSpaceGuard._hit's baseline rule), and a
        Recover_ task waits the arm out instead of giving up."""

        class DeepGuard(FakeSpaceGuard):
            deeper = True

        class Glue(ccl.PersonSpaceGuard):
            def deeper(self, proposals):
                return self.guard.deeper

        guard, yielder, skills = DeepGuard(), FakeYield(), FakeGuardedSkills()
        guard.reason = "shared space: rh_palm / yam_left_tip_left_pad clearance -0.0161 m"
        pg = Glue(guard, yielder, give_up_s=15.0)
        self.assertTrue(ccl.PersonSpaceGuard(guard, yielder).deeper([{"j": 0.1}]))
        task = ("Sweep_middle", 1.0)
        self.assertTrue(pg.step(skills, {}, 1.0, 0.01, task, 1.0)[0])
        guard.deeper = False
        paused, reason, target = pg.step(skills, {}, 1.0, 0.01, task, 1.01)
        self.assertEqual((paused, reason, target), (False, None, None))
        self.assertEqual((pg.events[-1]["yielding"], pg.stats["through_s"]), ("no_deeper", 0.01))
        for k in range(2, 2000):
            pg.step(skills, {}, 1.0, 0.01, task, 1.0 + 0.01 * k)
        self.assertEqual((skills.blocked, pg.stats["give_ups"]), ([], 0))
        guard.deeper = True
        rec = ("Recover_hand_brush", 30.0)
        for k in range(0, 2900):
            pg.step(skills, {}, 30.0, 0.01, rec, 30.0 + 0.01 * k)
        self.assertEqual((skills.blocked, pg.stats["give_ups"], pg.stats["pauses"]), ([], 0, 2))
        self.assertEqual(pg.step(skills, {}, 30.0, 0.01, rec, 60.01), (False, None, None))
        self.assertEqual((pg.stats["push_throughs"], pg.events[-1]["yielding"], pg.pushing), (1, "push_through", rec))
        self.assertEqual(pg.step(skills, {}, 30.0, 0.01, rec, 60.02), (False, None, None))
        before = skills.previews
        pg.step(skills, {}, 30.0, 0.01, rec, 60.03)
        self.assertEqual(skills.previews, before)
        self.assertTrue(pg.step(skills, {}, 60.0, 0.01, ("Wipe_stain_0", 60.0), 60.0)[0])
        pg.step(skills, {}, 60.0, 0.01, ("Wipe_stain_0", 60.0), 75.01)
        self.assertEqual(pg.stats["give_ups"], 1)

    def test_a_drop_recovery_is_exempt_and_the_way_back_counts_toward_the_give_up(self):
        """Perturbed seed 501: Recover_drop_hand_brush paused 30 s at -0.7 cm from the gripper, pushed through,
        resume rejected, recovery_failed at 20/28: the hand opening where it is is exempt (the rerun: 28/28).
        510: the yielder's way back to the interrupted pose looped every 0.2 s; counted toward the give-up it ended
        at 15 s (25/28), not counted it ran 834 s to the sim cap (8/28): it counts."""
        self.assertIn("Recover_drop_", ccl.GUARD_EXEMPT)

        class ReturningYield(FakeYield):
            def update(self, paths, reasons, eligible, **kw):
                reasons[0] = "motion connection: returning to the interrupted pose"
                return super().update(paths, reasons, eligible, **kw)

        guard, yielder, skills = FakeSpaceGuard(), ReturningYield(), FakeGuardedSkills()
        pg = ccl.PersonSpaceGuard(guard, yielder, give_up_s=15.0)
        task = ("PutAway_mustard", 50.0)
        for k in range(0, 1502):
            pg.step(skills, {}, 50.0, 0.01, task, 50.0 + 0.01 * k)
        self.assertEqual((len(skills.blocked), pg.stats["give_ups"]), (1, 1))

    def test_a_finished_connection_ends_the_pause_and_connections_per_pause_are_bounded(self):
        """Perturbed seed 510: let on by the guard at 62.7 s, the yielder began a 2-waypoint connection, ended
        it ("resumed") with its reason still set for the tick, his clock stayed frozen so the skill never consumed its
        resume target, and the next tick began the same connection: 62 times in 12 s, then the give-up and the
        dropped mustard. The tick a connection ends is an unpaused one, and after RECONNECTS_PER_PAUSE connections
        in one pause the yielder gets no resume target (the skill resumes on its own)."""

        class BouncingYield(FakeYield):
            """A connection that ends the tick after it begins, as long as a resume target is offered."""

            def update(self, paths, reasons, eligible, **kw):
                self.calls.append(dict(reasons=list(reasons), eligible=list(eligible), **kw))
                if self.active is not None:
                    self.active = None
                    reasons[0] = "motion connection: returning to the interrupted pose"
                    return {0: {"j": 0.5}}, dict(actor=0, yielding="resumed")
                if not reasons[0] and kw.get("resume_targets", [None])[0] is not None:
                    self.active = object()
                    reasons[0] = "motion connection: returning to the interrupted pose"
                    return {0: {"j": 0.5}}, dict(actor=0, yielding="reconnect")
                return ({0: {"j": 0.5}} if reasons[0] else {}), None

        guard, yielder, skills = FakeSpaceGuard(), BouncingYield(), FakeGuardedSkills()
        displaced = {"on": True}
        skills.resume_target = lambda execution_time: {"j": 0.4} if displaced["on"] else None
        pg = ccl.PersonSpaceGuard(guard, yielder, give_up_s=15.0)
        task = ("PutAway_mustard", 50.0)
        self.assertTrue(pg.step(skills, {}, 50.0, 0.01, task, 50.0)[0])
        paused, reason, _ = pg.step(skills, {}, 50.0, 0.01, task, 50.01)
        self.assertEqual((paused, reason), (True, "motion connection: settling at the interrupted pose"))
        self.assertTrue(pg.step(skills, {}, 50.0, 0.01, task, 50.02)[0])
        displaced["on"] = False
        self.assertEqual(pg.step(skills, {}, 50.0, 0.01, task, 50.03), (False, None, None))
        self.assertEqual(pg.stats["reconnects"], 2)
        displaced["on"] = True
        out = [pg.step(skills, {}, 50.0, 0.01, task, 50.04 + 0.01 * k)[0] for k in range(0, 400)]
        self.assertEqual(pg.stats["reconnects"], ccl.RECONNECTS_PER_PAUSE)
        self.assertEqual((pg.stats["give_ups"], skills.blocked), (0, []))
        self.assertTrue(all(not p for p in out[4:]))
        guard.reason = "shared space: rh_ffmiddle / yam_left_tip_left clearance 0.0142 m"
        pg.step(skills, {}, 50.0, 0.01, task, 60.0)
        self.assertEqual(pg.pause_reconnects, 0)

    def test_an_exempt_task_and_the_stub_never_pause(self):
        guard, yielder, skills = FakeSpaceGuard(), FakeYield(), FakeGuardedSkills()
        guard.reason = "shared space: r_hand / yam_left_tip_left clearance 0.0000 m"
        pg = ccl.PersonSpaceGuard(guard, yielder)
        self.assertEqual(pg.step(skills, {}, 1.0, 0.01, ("TakeFromRobot_hand_brush", 1.0), 1.0, exempt=True),
                         (False, None, None))  # fmt: skip
        self.assertEqual((skills.previews, guard.seen, pg.stats["exempt_s"]), (0, [], 0.01))
        self.assertTrue(ccl.GUARD_EXEMPT[0] == "TakeFromRobot_")
        stub = ccl.PersonSpaceGuard(None, None)
        self.assertEqual(stub.step(skills, {}, 1.0, 0.01, ("PutAway_fork", 1.0), 1.0), (False, None, None))
        self.assertEqual(stub.summary()["pauses"], 0)


class GatesTest(unittest.TestCase):
    def test_key_file(self):
        with tempfile.TemporaryDirectory() as folder:
            key = Path(folder) / "api_key"
            self.assertFalse(ccl.key_file_check(key)["ok"])
            key.write_text("sk-or-test")
            key.chmod(0o644)
            self.assertIn("chmod 600", ccl.key_file_check(key)["why"])
            key.chmod(0o600)
            self.assertTrue(ccl.key_file_check(key)["ok"])

    def test_preflight(self):
        base = dict(paid=True, cap_usd=10.0, cache_guard=True, key=dict(ok=True), qwen="skipped", leak=None)
        self.assertTrue(ccl.preflight(**base)["ok"])
        for change in (dict(cap_usd=10.5), dict(cap_usd=0.0)):
            self.assertTrue(ccl.preflight(**dict(base, **change))["ok"], change)
        for change in (dict(cap_usd=-1.0), dict(cache_guard=False), dict(key=dict(ok=False)),
                       dict(qwen="ConnectionRefusedError"), dict(leak=dict(ok=False, harness={"goal": [1]}))):
            self.assertFalse(ccl.preflight(**dict(base, **change))["ok"], change)
        free = dict(base, paid=False, key=None, cap_usd=0.0, cache_guard=False)
        self.assertTrue(ccl.preflight(**free)["ok"])
        self.assertTrue(ccl.preflight(**dict(base, cache_mode="none", history=(10, 5), cache_guard=False))["ok"])
        self.assertFalse(ccl.preflight(**dict(base, cache_mode="none", history=None))["ok"])
        evaluation = dict(base, cache_mode="native", cache_guard=False, evaluation=True)
        self.assertTrue(ccl.preflight(**evaluation)["ok"])
        self.assertFalse(ccl.preflight(**dict(evaluation, cap_usd=-1.0))["ok"])


class ExitPathsTest(unittest.TestCase):
    def test_guarded_and_atomic_write(self):
        out, errors = ccl.guarded([("a", lambda: 1), ("b", lambda: 1 / 0), ("c", lambda: float("nan"))])
        self.assertEqual(out["a"], 1)
        self.assertIn("ZeroDivisionError", out["b"]["error"])
        self.assertEqual([e["block"] for e in errors], ["b"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "episode.json"
            ccl.write_json_atomic(path, dict(out, arr=np.arange(3), x=np.float32(0.5)))
            data = json.loads(path.read_text())
            self.assertEqual((data["arr"], data["x"], data["c"]), ([0, 1, 2], 0.5, None))
            self.assertEqual(sorted(p.name for p in Path(folder).iterdir()), ["episode.json"])

    def test_signal_raises_once(self):
        stop = ccl.SignalStop().install()
        try:
            with self.assertRaises(ccl.StopRun) as caught:
                os.kill(os.getpid(), signal.SIGUSR1)
                time.sleep(1.0)
            self.assertEqual(caught.exception.reason, "signal:SIGUSR1")
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(0.05)
            self.assertEqual(stop.received, ["SIGUSR1", "SIGTERM"])
        finally:
            stop.restore()


class RunnerExitTest(unittest.TestCase):
    """The runner's run(): an exception or a signal anywhere still writes episode.json (with error.txt), the robot's
    finish is called in its own guard, a signal swallowed by the robot's synchronous job is still seen."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(REPO / "scripts/run/cleanup"))
        sys.path.insert(0, str(REPO / "scripts/run"))
        import cleanup_collab as runner

        cls.runner = runner

    def args(self, folder, **kw):
        base = dict(out=Path(folder), language="off", robot_model="scripted", human_policy="engine", talker="none",
                    sim_cap=10.0, wall_cap=100.0, inject_error_at=None, on_robot_end="stop", human_decisions=400,
                    robot_max_cost_usd=10.0)  # fmt: skip
        base.update(kw)
        return SimpleNamespace(**base)

    def run_with(self, folder, loop, **kw):
        runner = self.runner
        finished = []

        class Robot:
            run, executor, lock = None, None, threading.Lock()

            def finish(self, success, reason):
                finished.append(reason)
                raise RuntimeError("the robot could not finish")

        class Fake(runner.Collab):
            def setup(self):
                self.t0, self.robot = 0.0, Robot()

            def watchdog(self):
                pass

        Fake.loop = loop
        original = runner.Collab
        runner.Collab = Fake
        try:
            code = runner.run(self.args(folder, **kw))
        finally:
            runner.Collab = original
        return code, json.loads((Path(folder) / "episode.json").read_text()), finished

    def test_exception_writes_metrics_and_error(self):
        def loop(self):
            raise RuntimeError("boom")

        with tempfile.TemporaryDirectory() as folder:
            code, episode, finished = self.run_with(folder, loop)
            self.assertEqual((code, episode["stop"]), (1, "error:RuntimeError"))
            self.assertIn("boom", episode["error"])
            self.assertIn("RuntimeError: boom", (Path(folder) / "error.txt").read_text())
            self.assertEqual(finished, ["error:RuntimeError"])
            for block in ("M2_progress", "M4_workload", "S1_safety", "robot_usage", "leak_audit"):
                self.assertIn(block, episode)
            self.assertTrue(episode["metric_errors"])

    def test_signal_writes_metrics(self):
        def loop(self):
            os.kill(os.getpid(), signal.SIGUSR1)
            time.sleep(2.0)
            return "sim_cap"

        with tempfile.TemporaryDirectory() as folder:
            code, episode, _ = self.run_with(folder, loop)
            self.assertEqual((code, episode["stop"]), (0, "signal:SIGUSR1"))

    def test_signal_inside_the_robots_job_is_still_seen(self):
        def loop(self):
            self.runner_worker.submit(lambda: (os.kill(os.getpid(), signal.SIGUSR1), time.sleep(1.0)))
            return self.stop_check(0.0) or "sim_cap"

        runner = self.runner
        with tempfile.TemporaryDirectory() as folder:
            original = runner.Collab.__init__

            def init(self, args):
                original(self, args)
                self.runner_worker = runner.SyncWorker()

            runner.Collab.__init__ = init
            try:
                _, episode, _ = self.run_with(folder, loop)
            finally:
                runner.Collab.__init__ = original
            self.assertEqual(episode["stop"], "signal:SIGUSR1")

    def test_injected_error_and_stop_checks(self):
        runner = self.runner
        with tempfile.TemporaryDirectory() as folder:
            ep = runner.Collab(self.args(folder, inject_error_at=5.0, human_decisions=3))
            ep.robot = runner.IdleRobot()
            ep.args.robot_model = "none"
            self.assertIsNone(ep.stop_check(1.0))
            self.assertEqual(ep.stop_check(10.0), "sim_cap")
            with self.assertRaises(RuntimeError):
                ep.stop_check(6.0)
            ep.args.inject_error_at = None
            ep.decisions_counted = 3
            self.assertEqual(ep.stop_check(1.0), "both_stopped")

    def test_hand_over_offer_and_release_on_pull(self):
        """What the robot holds still is offered after the seconds it has been still (TakeFromRobot); the robot's
        hand holding what the person's holds opens once (again after RELEASE_AGAIN_S), logged as a hand-over."""
        runner = self.runner
        from unittest import mock

        mock.patch.object(runner, "HANDOVER_SET_DOWN", False).start()
        self.addCleanup(mock.patch.stopall)
        opened = []

        class Executor:
            motion = None

            def open_jaw(self, side, t):
                opened.append((side, t))

        with tempfile.TemporaryDirectory() as folder:
            ep = runner.Collab(self.args(folder))
            ep.robot_end = (0.0, "robot_cost_cap")
            ep.t0, ep.data = 0.0, SimpleNamespace(time=1.0)
            ep.robot = SimpleNamespace(executor=Executor())
            ep.engine = SimpleNamespace(_speed={"mayonnaise_2": 0.0})
            ep.hands = SimpleNamespace(held={"mayonnaise_2": "left"})
            ep.track_offers(1.0)
            ep.data.time = 4.5
            ep.track_offers(4.5)
            self.assertAlmostEqual(ep.offer_s("mayonnaise_2"), 3.5)
            ep.engine._speed["mayonnaise_2"] = 0.1
            ep.data.time = 4.6
            ep.track_offers(4.6)
            self.assertAlmostEqual(ep.offer_s("mayonnaise_2"), 0.0)
            self.assertEqual(ep.offer_s("fork"), 0.0)
            ep.skills = SimpleNamespace(human=SimpleNamespace(attached={"mayonnaise_2": ("l", None)}),
                                        current=dict(task="TakeFromRobot_mayonnaise_2"))  # fmt: skip
            for t in (5.0, 5.5, 6.1):
                ep.release_on_pull(t)
            self.assertEqual([s for s, _ in opened], ["left", "left"])
            self.assertEqual([h["task"] for h in ep.handovers], ["TakeFromRobot_mayonnaise_2"] * 2)
        self.assertEqual(runner.hold_out_arg("mayonnaise_2:0.64,-0.10,0.12"), ("mayonnaise_2", [0.64, -0.1, 0.12]))
        self.assertEqual(runner.hold_out_arg("0.6,0,0.1"), (None, [0.6, 0.0, 0.1]))

    def test_timing_flags_and_texts(self):
        """--timing free (the default) / charged / fixed with --robot-latency-s; what condition.json says."""
        import contextlib
        import io

        runner = self.runner
        out = ["--out", "/nonexistent/collab"]
        args = runner.parse_args(out)
        self.assertEqual((args.timing, args.robot_latency_s), ("free", None))
        self.assertEqual(runner.Collab(args).timing, ("free", None))
        self.assertEqual(runner.Collab(runner.parse_args(out + ["--timing", "charged"])).timing, ("charged", None))
        args = runner.parse_args(out + ["--timing", "fixed", "--robot-latency-s", "10"])
        self.assertEqual(runner.Collab(args).timing, ("fixed", 10.0))
        for bad in (["--timing", "fixed"], ["--timing", "fixed", "--robot-latency-s", "-1"], ["--robot-latency-s", "3"],
                    ["--timing", "charged", "--robot-model", "none"], ["--timing", "late"]):  # fmt: skip
            with self.assertRaises(SystemExit, msg=bad), contextlib.redirect_stderr(io.StringIO()):
                runner.parse_args(out + bad)
        self.assertEqual(runner.timing_text(("free", None)), "free: physics frozen while either model decides")
        self.assertTrue(runner.timing_text(("charged", None)).startswith("charged: the world and the person keep"))
        self.assertIn("t_issue + 10 s", runner.timing_text(("fixed", 10.0)))
        self.assertEqual(runner.Collab(self.args("/nonexistent")).timing, ("free", None))

    def test_the_person_endpoint_flags(self):
        """--human-endpoint openrouter (opt-in; local stays the default): the team's settings unless a --human-* flag
        overrides one, no QWEN_URL needed; the --human-* flags are refused with the local server or the engine; what
        condition.json and the limitations say (never the key)."""
        import contextlib
        import io
        from unittest.mock import patch

        runner = self.runner
        out = ["--out", "/nonexistent/collab", "--human-policy", "qwen"]
        with patch.dict(os.environ, {"QWEN_URL": ""}):
            args = runner.parse_args(out + ["--human-endpoint", "openrouter"])
            self.assertEqual(args.person, ccl.person_settings())
            args = runner.parse_args(out + ["--human-endpoint", "openrouter", "--human-max-calls", "40",
                                            "--human-sampling", '{"temperature": 0.7, "top_p": 0.8}',
                                            "--human-send-seed", "--human-reasoning-tokens", "1024"])  # fmt: skip
            self.assertEqual((args.person["max_calls"], args.person["send_seed"], args.person["reasoning_tokens"]),
                             (40, True, 1024))  # fmt: skip
            self.assertEqual(args.person["sampling"], {"temperature": 0.7, "top_p": 0.8})
            for bad in (["--human-endpoint", "openrouter", "--human-max-calls", "0"],
                        ["--human-endpoint", "openrouter", "--human-sampling", '{"top_k": 0}'],
                        ["--human-max-calls", "40"],
                        []):  # the local server needs QWEN_URL  # fmt: skip
                with self.assertRaises(SystemExit, msg=bad), contextlib.redirect_stderr(io.StringIO()):
                    runner.parse_args(out + bad)
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                runner.parse_args(["--out", "/x", "--human-policy", "engine", "--human-endpoint", "openrouter"])
        args = runner.parse_args(["--out", "/x", "--human-policy", "qwen", "--qwen-url", "http://127.0.0.1:1"])
        self.assertEqual((args.human_endpoint, args.person), ("local", None))
        ep = runner.Collab(runner.parse_args(out + ["--human-endpoint", "openrouter", "--seed", "301"]))
        ep.preflight_report = None
        self.assertEqual(ep.person_label(), "qwen/qwen3.5-27b (openrouter)")
        block = ep.person_block()
        self.assertEqual((block["endpoint"], block["reasoning"], block["max_tokens"], block["seed_sent"]),
                         ("openrouter", "on", 32768, False))  # fmt: skip
        self.assertNotIn("sk-or", json.dumps(block))
        self.assertTrue(any("hosted" in x and "not seeded" in x for x in ep.limitations()))
        local = runner.Collab(args)
        self.assertEqual((local.person_label(), local.person_block()["endpoint"]), ("qwen3.5-9b (local)", "local"))
        self.assertFalse(any("hosted" in x for x in local.limitations()))
        self.assertIsNone(runner.Collab(self.args("/nonexistent")).person_block())

    def test_no_early_stop_after_many_recoveries_or_a_failed_put_down(self):
        """The shared rule: only success or the time limit ends a run. Before, the 16th recovery
        ended it as blocked_holding (an H+R run, 576.5 s) and a failed put-down plus hand
        opening as recovery_failed; now every recovery is tried and the episode carries on."""
        import io

        runner = self.runner
        with tempfile.TemporaryDirectory() as folder:
            ep = runner.Collab(self.args(folder))
            calls = []

            class Skills:
                current = None

                def recover(self):
                    calls.append("recover")
                    return None

                def drop(self):
                    calls.append("drop")
                    return drop_answer[0]

                def relax(self):
                    calls.append("relax")

            drop_answer = [None]
            ep.skills = Skills()
            ep.agent = SimpleNamespace(finished=lambda row: None, start_at={})
            ep.tasks, ep.progress_timeline, ep.tlog = [], [], io.StringIO()
            ep.spec = dict(crumbs=dict(prefix="crumb_"), places={})
            ep.engine = SimpleNamespace(progress=lambda: dict(done=3, work_done=0.1, total=28))
            ep.before = ep.places_before = None
            ep.handled, ep.others, ep.hands = set(), set(), SimpleNamespace(held={})
            ep.recoveries = [dict(task=f"Recover_{i}") for i in range(40)]
            row = dict(
                task="EmptyDustpan_dustpan",
                needs_recovery=True,
                holding=["dustpan"],
                motion_ok=False,
                task_satisfied=False,
                motion_error="you stopped it while the robot's arm was in your way",
            )
            self.assertIsNone(ep.finish_task(row, 576.52))
            self.assertEqual(calls, ["recover"])
            for task, answer, expected in (("Recover_dustpan", None, ["drop"]),
                                           ("Recover_dustpan", "nothing in a hand to let go of", ["drop", "recover"]),
                                           ("Recover_drop_dustpan", None, ["recover"])):  # fmt: skip
                calls.clear()
                drop_answer[0] = answer
                self.assertIsNone(ep.recovery_failed(dict(task=task, needs_recovery=True)))
                self.assertEqual(calls, expected, task)
        self.assertFalse(hasattr(runner, "MAX_RECOVERIES"))

    def test_a_running_robot_hands_over_by_setting_down(self):
        """Hand-overs by setting down: nothing in the robot's gripper is offered to the person
        (TakeFromRobot), however long it is held still, and not once the robot has stopped either (the
        person never takes from the gripper, on any task); the job is not in his catalogue."""
        runner = self.runner
        with tempfile.TemporaryDirectory() as folder:
            ep = runner.Collab(self.args(folder))
            ep.t0, ep.data = 0.0, SimpleNamespace(time=1.0)
            ep.robot = SimpleNamespace(executor=None, run=SimpleNamespace(pending=None))
            ep.engine = SimpleNamespace(_speed={"ketchup": 0.0})
            ep.hands = SimpleNamespace(held={"ketchup": "left"})
            ep.track_offers(1.0)
            ep.data.time = 9.0
            ep.track_offers(9.0)
            self.assertEqual(ep.offer_s("ketchup"), 0.0)
            ep.robot_end = (9.0, "robot_cost_cap")
            self.assertEqual(ep.offer_s("ketchup"), 0.0)
        text = (Path(runner.__file__)).read_text()
        self.assertIn('take_from_robot=a.robot_model != "none" and not HANDOVER_SET_DOWN,', text)
        self.assertIn('due = seat.next_ask if open_jobs is not False else min(seat.next_ask, getattr(self, '
                      '"next_poll", 0.0))', text)  # fmt: skip
        self.assertTrue(runner.HANDOVER_SET_DOWN)

    def test_what_the_robot_holds_still_while_it_thinks_is_not_held_out(self):
        """Charged / fixed timing: the seconds the robot holds something still while an answer is pending do not count
        toward TakeFromRobot's offer (its hold turns do, as with free timing), whatever was said (the speech-cue
        hand-over is gone: blocked_rule)."""
        runner = self.runner
        from unittest import mock

        mock.patch.object(runner, "HANDOVER_SET_DOWN", False).start()
        self.addCleanup(mock.patch.stopall)
        with tempfile.TemporaryDirectory() as folder:
            ep = runner.Collab(self.args(folder))
            ep.robot_end = (0.0, "robot_cost_cap")
            run = SimpleNamespace(pending=None)
            ep.t0, ep.data = 0.0, SimpleNamespace(time=1.0)
            ep.robot = SimpleNamespace(executor=None, run=run)
            ep.engine = SimpleNamespace(_speed={"ketchup": 0.0})
            ep.hands = SimpleNamespace(held={"ketchup": "left"})

            def ticks(n):
                for _ in range(n):
                    ep.data.time = round(ep.data.time + 0.01, 6)
                    ep.track_offers(ep.data.time - ep.t0)

            ep.track_offers(1.0)
            ticks(150)
            self.assertAlmostEqual(ep.offer_s("ketchup"), 1.5, places=6)
            run.pending = {}
            ticks(900)
            self.assertAlmostEqual(ep.offer_s("ketchup"), 1.5, places=6)
            self.assertTrue(ep.robot_thinking())
            run.pending = None
            ticks(150)
            self.assertAlmostEqual(ep.offer_s("ketchup"), 3.0, places=6)
            ep.engine._speed["ketchup"] = 0.1
            ticks(1)
            self.assertEqual(ep.offer_s("ketchup"), 0.0)
            ep.engine._speed["ketchup"] = 0.0
            ep.lang = True
            run.pending = {}
            ticks(300)
            self.assertLess(ep.offer_s("ketchup"), 1e-6)
            ep.robot = SimpleNamespace(executor=None)
            self.assertFalse(ep.robot_thinking())

    def test_an_answer_in_flight_at_the_end_is_logged_and_counted(self):
        """Charged / fixed timing: the answer still pending when the episode ends goes into the trace as an
        ``unapplied`` row (t_issue, t_due, the end; t_apply None) and into the decisions, its call counted."""
        runner = self.runner
        rows = []
        job = SimpleNamespace(is_alive=lambda: False)
        answer = (dict(tool="move_eef", move_eef={}, give_up=None), dict(tokens=dict(input=30000, cost_usd=0.04)))
        pending = dict(t_issue=21.0, wall_issue=0.0, latency=12.5, render_s=0.2, observed="obs", thread=job,
                       generation=0, result=answer)  # fmt: skip

        def robot(timing, **kw):
            run = SimpleNamespace(pending=dict(pending, **kw), generation=0, t0=1.0, decisions=[{"k": 0}], calls=1,
                                  trace=None, write=lambda handle, row: rows.append(row))  # fmt: skip
            return SimpleNamespace(run=run, timing=timing)

        with tempfile.TemporaryDirectory() as folder:
            ep = runner.Collab(self.args(folder))
            ep.data, ep.stop = SimpleNamespace(time=31.0), "sim_cap"
            ep.robot = robot(("charged", None))
            row = ep.record_unapplied()
            self.assertEqual((row["kind"], row["k"], row["t_issue"], row["t_due"], row["t_end"], row["t_apply"]),
                             ("unapplied", 1, 20.0, 32.5, 30.0, None))  # fmt: skip
            self.assertEqual((row["args"], row["meta"]), answer)
            run = ep.robot.run
            self.assertEqual((run.pending, run.calls, len(run.decisions), rows), (None, 2, 2, [row]))
            self.assertEqual(ep.unapplied, [dict(k=1, t_issue=20.0, t_due=32.5, t_end=30.0, latency_s=12.5)])
            self.assertIsNone(ep.record_unapplied())
            ep.robot = robot(("charged", None), generation=-1)
            self.assertIsNone(ep.record_unapplied())
            ep.robot = robot(("fixed", 10.0))
            self.assertEqual(ep.record_unapplied()["t_due"], 30.0)
            ep.robot = robot(("charged", None), result=(None, dict(error="HTTP 503")))
            self.assertEqual((ep.record_unapplied()["args"], ep.robot.run.calls), (None, 1))
            ep.robot = robot(("charged", None), thread=SimpleNamespace(is_alive=lambda: True))
            self.assertIsNone(ep.record_unapplied())


def _have_yam() -> bool:
    try:
        from cooke.robot.robodojo_arms import arm_sources

        arm_sources("yam")
    except (FileNotFoundError, ImportError):
        return False
    return True


@unittest.skipUnless(_have_yam(), "RoboDojo YAM sources missing")
class TalkPlumbingTest(unittest.TestCase):
    def test_person_lines_reach_the_robots_next_observation(self):
        """The runner's TalkProtocol delivers the person's line onto the talk channel at once; the model robot
        (ROBOT_TALK=on) shows it in its next observation, under 'The person said', also when it was said before the
        robot's first turn (the reader starts at the episode start, the delivery is instant)."""
        from unittest import mock

        from tests.test_model_robot import Replies, Rig, control_for, move

        line = "Hi! Could you put the mayonnaise into the red bin on your side?"
        with mock.patch.dict(os.environ, {"ROBOT_TALK": "on"}), tempfile.TemporaryDirectory() as folder:
            talk_channel.channel().reset()
            rig = Rig("yam")
            provider = Replies([(move(), {}) for _ in range(10)])
            control = control_for(rig, provider=provider, folder=folder, robot="yam",
                                  idle_hold_s=talk_channel.TALK_HOLD_S)  # fmt: skip
            self.assertTrue(control.talk)
            proto = ccl.TalkProtocol(talk_channel.channel())
            proto.person_says(line, float(rig.data.time))
            due = ccl.delivery_time(float(rig.data.time), line, "person")
            while rig.data.time < due + 2 * talk_channel.TALK_HOLD_S:
                proto.deliver(float(rig.data.time))
                rig.step(control, 0.01)
            texts = ["\n".join(p.blocks) for p, _ in provider.prompts]
            heard = [k for k, text in enumerate(texts) if f'"{line}"' in text and "The person said" in text]
            self.assertTrue(heard)
            self.assertEqual(heard[0], 0)
            control.close()
            talk_channel.channel().reset()


@unittest.skipUnless(_have_yam(), "RoboDojo YAM sources missing")
class ChargedTimingTest(unittest.TestCase):
    def test_an_answer_and_its_say_take_effect_at_t_issue_plus_the_latency(self):
        """What --timing charged / fixed relies on (the runner's SyncWorker): the call blocks the wall clock only, the
        sim moves on, and the answer (its say too) takes effect at the first tick at or after t_issue + the latency
        (charged: the call's measured one; fixed: the set one); the trace's decision row carries t_issue and t_apply."""
        from unittest import mock

        from tests.test_model_robot import Replies, Rig, control_for, move

        class Slow(Replies):
            def decide(self, *args):
                time.sleep(0.2)
                return super().decide(*args)

        for timing in (("charged", None), ("fixed", 0.5)):
            with mock.patch.dict(os.environ, {"ROBOT_TALK": "on"}), tempfile.TemporaryDirectory() as folder:
                talk_channel.channel().reset()
                rig = Rig("yam")
                provider = Slow([(dict(move(), say="I will take the ketchup."), {})])
                control = control_for(rig, provider=provider, folder=folder, robot="yam", timing=timing,
                                      idle_hold_s=talk_channel.TALK_HOLD_S)  # fmt: skip
                rig.run(control, lambda: bool(control.run and control.run.decisions), limit=5)
                d = control.run.decisions[0]
                self.assertGreaterEqual(d["latency_s"], 0.2)
                due = d["latency_s"] if timing[0] == "charged" else timing[1]
                self.assertGreaterEqual(d["t_apply"] - d["t_issue"], due - 1e-3, timing)
                self.assertLess(d["t_apply"] - d["t_issue"], due + 0.011 + 1e-3, timing)
                said = [line for line in talk_channel.channel().lines if line.who == "robot"]
                self.assertAlmostEqual(said[0].t - control.run.t0, d["t_apply"], places=2)
                trace = [json.loads(x) for x in (control.run.log_dir / "trace.jsonl").read_text().splitlines()]
                row = next(r for r in trace if r["kind"] == "decision")
                self.assertEqual((row["t_issue"], row["t_apply"], row["timing"]), (d["t_issue"], d["t_apply"],
                                                                                     list(timing)))  # fmt: skip
                control.close()
                talk_channel.channel().reset()


class SyncedCamerasTest(unittest.TestCase):
    def test_render_copy_follows_the_live_visuals(self):
        import copy

        import mujoco

        xml = """<mujoco><worldbody>
          <body name="board" pos="0.5 0 0"><geom name="board" type="box" size="0.2 0.1 0.01" rgba="1 1 1 1"/></body>
          <body name="stain" pos="0.4 0 0.02"><geom name="stain" type="cylinder" size="0.03 0.001" rgba="1 0 0 1"
            contype="0" conaffinity="0"/></body>
          <body name="cup" pos="0 0 0.1"><freejoint/><geom name="cup" type="sphere" size="0.02"/></body>
        </worldbody></mujoco>"""
        model = mujoco.MjModel.from_xml_string(xml)

        class Inner:
            def __init__(self):
                self.model, self.rendered, self.fixed = copy.deepcopy(model), [], {}

            def render(self, row):
                self.rendered.append((self.model.geom_rgba[1, 3], self.model.body_pos[1].copy()))
                if row == "fail":
                    raise RuntimeError("EGL gone")
                return {}

            def snapshot(self):
                return {"qpos": []}

        inner = Inner()
        cams = ccl.SyncedRobotCameras(inner, model)
        model.geom_rgba[1, 3] = 0.25
        model.body_pos[1] = [0.45, 0.02, 0.0]
        cams.render({})
        alpha, pos = inner.rendered[-1]
        self.assertAlmostEqual(float(alpha), 0.25)
        np.testing.assert_allclose(pos, [0.45, 0.02, 0.0])
        self.assertEqual(cams.snapshot(), {"qpos": []})
        self.assertIs(cams.fixed, inner.fixed)
        with self.assertRaises(RuntimeError) as caught:
            cams.render("fail")
        self.assertTrue(getattr(caught.exception, "render_failed", False))


if __name__ == "__main__":
    unittest.main()
