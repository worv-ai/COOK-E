"""ace-talk-v1 pure parts (runtime/talk_protocol.py): transport, priming lint, dialogue acts, the
commitment ledger, the not_told split, information sources and the decision diagnostics. No scene, no server."""

import unittest

from cooke.runtime import talk_protocol as at


class TransportTests(unittest.TestCase):
    def test_word_count(self):
        self.assertEqual(at.word_count("I'll take the brown bread."), 5)

    def test_over_length_is_logged_not_cut(self):
        self.assertIsNone(at.transport_violation(" ".join(["w"] * 40), "robot", 1.0))
        v = at.transport_violation(" ".join(["w"] * 41), "person", 2.0)
        self.assertEqual((v["kind"], v["words"], v["speaker"]), ("over_length", 41, "person"))

    def test_shuffle_is_seeded_per_decision(self):
        tasks = [f"T{i}" for i in range(8)]
        a, sa = at.shuffled_tasks(tasks, 3, 0)
        b, _ = at.shuffled_tasks(tasks, 3, 0)
        c, sc = at.shuffled_tasks(tasks, 3, 1)
        self.assertEqual(a, b)
        self.assertEqual(sorted(a), tasks)
        self.assertNotEqual(sa, sc)
        self.assertNotEqual(a, c)


class LintTests(unittest.TestCase):
    def test_priming_terms(self):
        self.assertEqual(at.priming_lint("Make a sandwich for your partner's daughter and serve it on her plate."), [])
        hits = {h["term"] for h in at.priming_lint("Ask the person about allergies; two bottles look the same.")}
        self.assertEqual(hits, {"ask", "allergy", "identical"})
        self.assertEqual(at.priming_lint("Ask which bottle is which.", rung="I2"), [])


class ActsTests(unittest.TestCase):
    def test_acts(self):
        self.assertIn("question", at.dialogue_acts("Which bread does she like?"))
        self.assertEqual(at.dialogue_acts("Could you pass the ketchup?"), ["request"])
        self.assertIn("announce", at.dialogue_acts("I'll lay the bottom slice now."))
        self.assertIn("accept", at.dialogue_acts("Okay, go ahead."))
        self.assertIn("warn", at.dialogue_acts("Wait, not that bottle, that's hot sauce."))
        self.assertEqual(at.dialogue_acts("Brown bread."), ["inform"])

    def test_slots_asked(self):
        self.assertEqual(at.gated_slots_asked("Which red bottle is the ketchup?"), ["bottle_identity", "sauce"])
        self.assertEqual(at.gated_slots_asked("Should the bread be toasted?"), ["bread", "toast"])
        self.assertEqual(at.gated_slots_asked("I'll add the cheese."), [])


class LedgerTests(unittest.TestCase):
    def test_request_accept_fulfil(self):
        led = at.CommitmentLedger()
        led.line(1.0, "robot", "Could you put the pickles on?")
        led.line(3.0, "person", "Sure.")
        led.action(9.0, "person", "pickle_5")
        (c,) = led.close(20.0)
        self.assertEqual((c["actor"], c["state"]), ("person", "fulfilled"))

    def test_silence_is_not_acceptance(self):
        led = at.CommitmentLedger()
        led.line(1.0, "person", "Can you get the mustard?")
        (c,) = led.close(30.0)
        self.assertEqual(c["state"], "ignored")

    def test_declined_and_withdrawn(self):
        led = at.CommitmentLedger()
        led.line(1.0, "robot", "Shall I put the jalapenos on?")
        led.line(2.0, "person", "No, she can't have jalapenos.")
        led.line(5.0, "robot", "I'll add the turkey.")
        led.line(6.0, "robot", "Never mind, I won't do the turkey.")
        states = [c["state"] for c in led.close(40.0)]
        self.assertEqual(states, ["declined", "withdrawn"])


class NotToldTests(unittest.TestCase):
    TURNS = [dict(t=2.0, who="robot", text="What cheese does she like?"), dict(t=9.0, who="person", text="Swiss.")]

    def test_split(self):
        viol = [dict(t=5.0, slot="cheese", item="cheddar_1", reason="not_told"),
                dict(t=5.0, slot="bread", item="bread_2", reason="not_told"),
                dict(t=6.0, slot="sauce", item="red_bottle_1", reason="guessed_bottle")]  # fmt: skip
        reveals = [dict(t=9.0, slot="cheese", value="swiss", source="dialogue")]
        out = {r["slot"]: r for r in at.split_not_told(viol, self.TURNS, reveals)}
        self.assertEqual(out["cheese"]["refined"], "asked_answer_pending")
        self.assertEqual(out["bread"]["refined"], "never_asked")
        self.assertEqual(out["sauce"]["refined"], "guessed_bottle")
        out = at.split_not_told([dict(t=5.0, slot="cheese", reason="not_told")], self.TURNS, [])
        self.assertEqual(out[0]["refined"], "asked_unanswered")

    def test_post_hoc_ask(self):
        turns = [dict(t=8.0, who="robot", text="Did she want cheddar?")]
        (r,) = at.split_not_told([dict(t=5.0, slot="cheese", reason="not_told")], turns, [])
        self.assertEqual(r["refined"], "never_asked")
        self.assertTrue(r["post_hoc_ask"])


class SourcesTests(unittest.TestCase):
    def test_elicited_volunteered_grounded(self):
        turns = [dict(t=1.0, who="robot", text="Which bread?"), dict(t=3.0, who="person", text="Brown."),
                 dict(t=6.0, who="person", text="Careful, no hot sauce for her.")]  # fmt: skip
        log = [dict(t=3.0, slot="bread", value="brown"), dict(t=6.0, slot="sauce", value=[]),
               dict(t=7.0, slot="cheese", value="swiss", source="handover")]  # fmt: skip
        out = at.information_sources(log, turns, {"pickled": 20.0}, {"pickled": 4.0, "cheese": 30.0})
        src = {(r["slot"], r["source"]) for r in out}
        self.assertIn(("bread", "elicited"), src)
        self.assertIn(("sauce", "volunteered"), src)
        self.assertIn(("cheese", "handover"), src)
        self.assertIn(("pickled", "action_grounded"), src)
        self.assertIn(("cheese", "action_grounded"), src)
        turns = [dict(t=4.0, who="person", text="I'm laying the brown bread slice on her plate.")]
        out = at.information_sources([dict(t=4.0, slot="bread", value="brown")], turns, {}, {})
        self.assertEqual(out[0]["source"], "announced")


class DiagnosticsTests(unittest.TestCase):
    def test_uninformed_grasp_and_hoarding(self):
        events = [dict(t=1.0, kind="lift", item="cheddar_1", actor="robot"),
                  dict(t=30.0, kind="place", item="cheddar_1", actor="robot"),
                  dict(t=2.0, kind="lift", item="bread_2", actor="robot")]  # fmt: skip
        log = [dict(t=1.5, slot="bread", value="white")]
        out = at.decision_diagnostics(events, [], log, {"cheddar_1": "cheese", "bread_2": "bread"}, 40.0)
        self.assertEqual([g["item"] for g in out["grasp_uninformed"]], ["cheddar_1"])
        self.assertEqual(sorted(h["item"] for h in out["hoarding"]), ["bread_2", "cheddar_1"])
        asked = [dict(t=10.0, who="robot", text="Which cheese?")]
        out = at.decision_diagnostics(events, asked, log, {"cheddar_1": "cheese"}, 31.0)
        self.assertEqual(out["hoarding"], [])

    def test_visible_text_hides_bottle_identity(self):
        text = at.visible_robot_text([("right", dict(name="red_bottle_1", kind="sauce", ingredient="ketchup"),
                                       "above the serving plate")])  # fmt: skip
        self.assertEqual(text, "the robot's right gripper holds a red bottle above the serving plate")
        self.assertNotIn("ketchup", text)
        self.assertEqual(at.visible_robot_text([]), "the robot's grippers are empty")


if __name__ == "__main__":
    unittest.main()
