"""Human partner-request tracking: extraction, skill linking, reasons, repeats, closing, comm OFF, latency-aware."""

from types import SimpleNamespace as NS
import unittest

from scripts.run.smores.human_requests import (
    PartnerRequestTracker, decline_text, extract_requests, world_continues)


def line(t, text):
    return NS(t=t, who="robot", text=text)


def intents(text):
    return [row["intents"] for row in extract_requests(text)]


THERMAL = {"01": dict(phase="on_rack", cooked_ready=True), "02": dict(phase="supply", cooked_ready=False)}
ALIASES = {"rod01": "the skewer nearest the overhead heater", "rod02": "the second closest skewer to the shared board"}


def ref(item):
    return {"01": "rod01", "02": "rod02"}.get(item, item)


def tracker(**kwargs):
    events = []
    t = PartnerRequestTracker(dialogue_enabled=kwargs.pop("dialogue_enabled", True), emit=events.append, **kwargs)
    return t, events


class Extraction(unittest.TestCase):
    def test_real_robot_lines(self):
        self.assertEqual(intents("I can roast the marshmallows on my right and help assemble the s'mores on the board. "
                                 "Could you start placing crackers and chocolate on the board, or turn on the heater "
                                 "if needed?"), [["bottom_cracker", "chocolate"], ["heater_on"]])
        self.assertEqual(intents("I'll set up the base crackers and chocolates on the board. Could you start toasting "
                                 "the marshmallow skewers under the heater?"), [["toast"]])
        self.assertEqual(intents("The left marshmallow under the heater looks toasted brown—you can place it on one "
                                 "of the chocolates on the board whenever you're ready!"), [["transfer"]])
        self.assertEqual(intents("Got it! The marshmallow on the left side under the heater looks fully toasted brown "
                                 "now—please move it onto one of the chocolates on the board before it falls, and "
                                 "keep toasting the underdone ones."), [["transfer"]])
        self.assertEqual(intents("Could you move the third closest skewer to the shared board—the middle one under "
                                 "the heater that is toasted brown—onto one of the chocolates on the board?"),
                         [["transfer"]])
        self.assertEqual(intents("Could you place another fresh marshmallow skewer under the heater so we have four "
                                 "roasted marshmallows total?"), [["toast"]])
        self.assertEqual(intents("I mean the browned marshmallow skewer under the heater that is closer to the central "
                                 "board. Could you place it onto the cracker with chocolate on your right side of the "
                                 "board, and put a fresh marshmallow skewer under the heater?"), [["transfer"], ["toast"]])

    def test_statements_are_not_requests(self):
        for text in ("Thanks for starting the marshmallows! I'll keep setting up the crackers and chocolates on the board.",
                     "I placed a second cracker and chocolate on the board, and I'm setting up the third one now.",
                     "Moving my left arm out of your way now.",
                     "Let's make the four s'mores on the board.",
                     "Nice! I'll put the top cracker on that first s'more and add the fourth chocolate to the board.",
                     "The first s'more is finished!"):
            with self.subTest(text=text):
                self.assertEqual(extract_requests(text), [])


class Linking(unittest.TestCase):
    def evaluate(self, t, available, *, holding=(), running=None, thermal=THERMAL, now=40.):
        details = {"RemoveFromRack": dict(item="01"), "TakeLoadedSkewer": dict(item="02"),
                   "PlaceOnRack": dict(item="02"), "PlaceBottomCracker": dict(item="s2", material="cracker_b")}
        return t.evaluate(now=now, available=available, details=details, holding=list(holding),
                          running_task=running, thermal=thermal, reference=ref, aliases=ALIASES)

    def test_request_links_to_offered_task_with_grounded_binding(self):
        t, events = tracker()
        t.ingest([line(36., "The left marshmallow under the heater looks toasted brown—please move it onto "
                            "one of the chocolates on the board!")], 36.)
        view = self.evaluate(t, {"RemoveFromRack": "", "AssembleSkewer": "no held retrieved skewer"})
        (row,) = view["open"]
        (intent,) = row["intents"]
        self.assertEqual(intent["can_do_now"]["task_id"], "RemoveFromRack")
        self.assertIn("first step; then AssembleSkewer", intent["can_do_now"]["step"])
        self.assertEqual(intent["can_do_now"]["binding_reference"], ALIASES["rod01"])
        self.assertTrue(intent["can_do_now"]["target_match"].startswith("matches"))
        self.assertEqual(row["age_s"], 4.)
        self.assertEqual(events[0]["kind"], "human_partner_request")
        self.assertEqual(events[0]["phase"], "open")

    def test_named_alias_mismatch_is_reported_not_rebound(self):
        t, _ = tracker()
        t.ingest([line(70., "Could you move the second closest skewer to the shared board onto a chocolate?")], 70.)
        intent = self.evaluate(t, {"RemoveFromRack": ""}, now=71.)["open"][0]["intents"][0]
        self.assertEqual(intent["can_do_now"]["task_id"], "RemoveFromRack")
        self.assertTrue(intent["can_do_now"]["target_match"].startswith("differs"))

    def test_impossible_requests_have_measured_reasons(self):
        t, _ = tracker()
        t.ingest([line(0., "Could you turn on the heater?"), line(1., "Please place a cracker on the board.")], 1.)
        view = self.evaluate(t, {"PlaceBottomCracker": "no natively admitted target for PlaceBottomCracker"},
                             holding=["rod02"], now=2.)
        heater, cracker = view["open"]
        self.assertEqual(heater["decline_codes"], ["heater_always_on"])
        self.assertEqual(cracker["decline_codes"], ["hands_full"])
        self.assertIn("PlaceBottomCracker: no natively admitted target", cracker["intents"][0]["cannot_do_now"]["detail"])
        view = self.evaluate(t, {"PlaceBottomCracker": "no natively admitted target for PlaceBottomCracker"}, now=3.)
        self.assertEqual(view["open"][1]["decline_codes"], ["no_target"])
        speech = t.speech_view()
        self.assertEqual(decline_text(dict(ref=heater["id"], value="heater_always_on"), dict(partner_requests=speech))[0],
                         "The heater is always on, so there is nothing for me to switch on")
        self.assertIsNone(decline_text(dict(ref=heater["id"], value="hands_full"), dict(partner_requests=speech))[0])

    def test_running_request_task_is_in_progress(self):
        t, _ = tracker()
        t.ingest([line(0., "Could you start toasting the marshmallow skewers under the heater?")], 0.)
        intent = self.evaluate(t, {"PlaceOnRack": "execution running"}, running="TakeLoadedSkewer")["open"][0]["intents"][0]
        self.assertEqual(intent["in_progress"], "TakeLoadedSkewer")
        self.assertEqual(intent["next_step"], "PlaceOnRack")


class Closing(unittest.TestCase):
    def test_start_then_final_success_closes_done(self):
        t, events = tracker()
        t.ingest([line(0., "Could you start toasting the marshmallow skewers under the heater?")], 0.)
        t.note_start("TakeLoadedSkewer", 1.)
        self.assertEqual(t.requests[0]["status"], "answered")
        t.note_result("TakeLoadedSkewer", True, 5.)
        self.assertEqual(t.requests[0]["status"], "answered")
        t.note_start("PlaceOnRack", 6.)
        t.note_result("PlaceOnRack", False, 9.)
        self.assertEqual(t.requests[0]["status"], "open")
        t.note_start("PlaceOnRack", 10.)
        t.note_result("PlaceOnRack", True, 14.)
        self.assertEqual(t.requests[0]["status"], "done")
        close = [e for e in events if e["phase"] == "close"]
        self.assertEqual(close[0]["linked_task"], "PlaceOnRack")
        self.assertEqual(close[0]["result"], "succeeded")

    def test_decline_closes_declined_and_wait_request_closes_on_wait(self):
        t, events = tracker()
        t.ingest([line(0., "Could you turn on the heater?"), line(0., "Please wait.")], 0.)
        self.assertTrue(t.decline("req-1", "heater_always_on", 1.))
        t.note_command(dict(type="wait"), 2.)
        self.assertEqual([r["status"] for r in t.requests], ["declined", "done"])
        self.assertFalse(t.decline("req-1", "heater_always_on", 3.))

    def test_repeated_same_intent_supersedes(self):
        t, _ = tracker()
        t.ingest([line(0., "Please move it onto one of the chocolates."),
                  line(4., "Could you move the toasted marshmallow onto a chocolate?")], 4.)
        self.assertEqual([r["status"] for r in t.requests], ["superseded", "open"])

    def test_repeated_question_is_suppressed_until_partner_replies(self):
        t, _ = tracker()
        t.ingest([line(36., "Please move it onto one of the chocolates.")], 36.)
        self.assertFalse(t.is_repeat_question("Which item do you mean?"))
        t.note_speech("Which item do you mean?", 36.01, act="ask")
        self.assertTrue(t.requests[0]["clarification_asked"])
        self.assertTrue(t.is_repeat_question("Which item do you mean?"))
        self.assertTrue(t.is_repeat_question("which item, do you mean?"))
        self.assertFalse(t.is_repeat_question("Should I take the skewer nearest the heater?"))
        view = t.evaluate(now=40., available={}, details={}, holding=[], running_task=None, thermal=THERMAL)
        self.assertIn("do not ask the same question again", view["open"][0]["clarification"])
        t.ingest([line(38., "I mean the browned one.")], 38.)
        self.assertFalse(t.is_repeat_question("Which item do you mean?"))


class CommunicationOff(unittest.TestCase):
    def test_tracker_is_inert(self):
        t, events = tracker(dialogue_enabled=False)
        self.assertEqual(t.ingest([line(0., "Could you turn on the heater?")], 0.), [])
        self.assertIsNone(t.evaluate(now=1., available={}, details={}, holding=[], running_task=None, thermal={}))
        t.note_start("PlaceOnRack", 1.)
        t.note_speech("Which item do you mean?", 1.)
        self.assertFalse(t.is_repeat_question("Which item do you mean?"))
        self.assertEqual(events, [])
        self.assertEqual(t.speech_view(), {})
        self.assertEqual(t.summary(), dict(enabled=False))

    def test_prompt_and_failure_options_have_no_speech(self):
        from scripts.run.smores.human_prompt import interface, grounded_interface
        from scripts.run.smores.human_coordination import failure_feedback
        for build in (interface, grounded_interface):
            off = build(False, dialogue=False)["execution_guidance"]
            on = build(True, dialogue=True)["execution_guidance"]
            self.assertNotIn("partner_requests", off)
            self.assertNotIn("ask it to move", off)
            self.assertNotIn("tell\nyour partner", off)
            self.assertIn("partner_requests", on)
            self.assertIn("ask it to move", on)
            self.assertEqual(build()["execution_guidance"], build(False, dialogue=True)["execution_guidance"])
        from scripts.run.smores.human_prompt import silent_actor_contract
        from cooke.human import human_policy as hp
        silent = silent_actor_contract(hp.ACTOR_CONTRACT)
        self.assertNotIn("ask it to move", silent)
        self.assertIn("communication is off", silent)
        policy = NS(conditional_wait_max_s=8., clear_displacement_m=.03)
        for family in ("robot", "fixed", "material"):
            record = dict(failure=dict(task="PlaceChocolate", item="c", text="stopped", cause="blocked",
                                       family=family, movable=family != "fixed"), witness=dict(t=1.), count=1)
            view = failure_feedback(record, now=2., changes=[], obstacle_shift_m=None, offered_now=False,
                                    blocked_reason=None, robot_moving_now=False, blocker_moving_recently=None,
                                    available={"PlaceBottomCracker": ""}, dialogue_enabled=False, policy=policy)
            text = " ".join(view["options_now"]) + str(view.get("conditional_wait", ""))
            for word in ("ask the robot", "tell the robot", "partner_message", "partner message"):
                self.assertNotIn(word, text, family)


class LatencyAware(unittest.TestCase):
    def test_mode_comes_from_experiment_timing_keys(self):
        self.assertTrue(world_continues(dict(timing="charged", human_timing="freeze")))
        self.assertFalse(world_continues(dict(timing="free", human_timing="freeze")))
        self.assertFalse(world_continues(dict(timing="free")))

    def test_requests_are_rechecked_at_decision_scene_and_aged(self):
        t, events = tracker(world_continues=True, evaluation_mode="latency-aware-comm-on")
        t.ingest([line(36., "The marshmallow under the heater is toasted—please move it onto a chocolate.")], 36.)
        view = t.evaluate(now=50., available={"RemoveFromRack": ""}, details={"RemoveFromRack": dict(item="01")},
                          holding=[], running_task=None, thermal=THERMAL)
        self.assertIn("latency-aware", view["world_time"])
        self.assertEqual(view["open"][0]["age_s"], 14.)
        gone = {"01": dict(phase="on_board", cooked_ready=True)}
        view = t.evaluate(now=56., available={}, details={}, holding=[], running_task=None, thermal=gone)
        self.assertEqual(view["open"], [])
        self.assertEqual(view["recently_closed"][0]["status"], "obsolete")
        self.assertEqual(events[-1]["phase"], "close")


class RunnerIntegration(unittest.TestCase):
    """Actual Episode.human_control with the timing fixture: Robot line -> observation -> start -> event."""

    def run_once(self, dialogue):
        from test_smores_human_timing import fixture, episode
        c = fixture(40.)
        e, calls, observations = episode(c, choose="RemoveFromRack")
        e.spec["dialogue_enabled"] = dialogue
        sent = []
        lines = [line(99., "The marshmallow under the heater looks toasted brown—please move it onto one "
                           "of the chocolates on the board!")] if dialogue else []
        e.talk = NS(since=lambda cursor, who: (lines if cursor == 0 else [], 1), log=lambda: [],
                    say=lambda *args: sent.append(args))
        e.partner_requests = PartnerRequestTracker(dialogue_enabled=dialogue, emit=c.runtime.events.append)
        e.human_control(100.)
        return e, calls, observations, c.runtime.events

    def test_comm_on_request_reaches_observation_and_start_answers_it(self):
        e, calls, observations, events = self.run_once(True)
        requests = observations[0]["partner_requests"]["open"]
        self.assertEqual(requests[0]["intents"][0]["can_do_now"]["task_id"], "RemoveFromRack")
        self.assertEqual(calls[0]["task_id"], "RemoveFromRack")
        self.assertEqual(e.partner_requests.requests[0]["status"], "answered")
        phases = [row["phase"] for row in events if row.get("kind") == "human_partner_request"]
        self.assertEqual(phases, ["open", "answered"])

    def test_comm_off_observation_has_no_partner_requests(self):
        e, calls, observations, events = self.run_once(False)
        self.assertNotIn("partner_requests", observations[0])
        self.assertFalse([row for row in events if row.get("kind") == "human_partner_request"])


if __name__ == "__main__":
    unittest.main()
