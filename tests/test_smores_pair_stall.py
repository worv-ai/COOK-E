"""S'mores pair-qwen hang (three runs, seeds 1, 4, 1): two fixes on stubs, no simulation, no model call.

1. The timing guard rejects a wait while NO task is offered: the model is not asked again every 0.25 s while the offers
   stay the same (run.Episode.arm_unchanged_recheck / unchanged_recheck_holds).
2. A rod carried OUT of the heat (RemoveFromRack with the rod in hand, still heating) gets the retract relief instead
   of the 15 s give-up that left the person frozen in the heater corridor (seat.SmoresSeatHooks.heat_exit).
"""

from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import test_smores_human_timing as base  # noqa: E402  (the AST-loaded run.Episode and its fixture)

BLOCKED = "no natively admitted target for RemoveFromRack: occupied resources"


def idle_with_nothing_offered():
    c = base.fixture(40.0)
    e, calls, _ = base.episode(c)
    offers = {task: BLOCKED for task in c.offers}

    def candidates(**kwargs):
        c.agent.candidate_details = {}
        return dict(offers)

    c.agent.candidates = candidates
    asked = []

    def decide(obs, images):
        asked.append(round(c.data.time, 2))
        return dict(command=dict(type="wait", duration_s=100.0), partner_message=None)

    c.agent.decide = decide
    return c, e, offers, asked, calls


def run_until(c, e, end, start=None, **kwargs):
    tick = int(round((start if start is not None else c.data.time) * 100))
    while tick <= int(round(end * 100)):
        c.data.time = tick / 100.0
        e.human_control(c.data.time, **kwargs)
        tick += 1


class NothingOffered(unittest.TestCase):
    def test_rejected_wait_with_nothing_offered_is_not_asked_again_until_the_idle_bound(self):
        c, e, offers, asked, calls = idle_with_nothing_offered()
        e.human_control(c.data.time)
        self.assertEqual(e.command_results[-1]["source"], "human_timing_rejection")
        self.assertFalse(e.command_results[-1]["executed"])
        self.assertIsNotNone(e.unchanged_recheck)
        self.assertIn("model_recheck", e.last_human_command_guard["reconsideration"])
        run_until(c, e, 104.99, start=100.01)
        self.assertEqual(asked, [100.0])
        self.assertEqual(e.unchanged_recheck["skipped"], 19)
        self.assertEqual(e.human_decisions, 1)
        run_until(c, e, 105.0, start=105.0)
        self.assertEqual(asked, [100.0, 105.0])
        woken = [ev for ev in c.runtime.events if ev.get("kind") == "human_unchanged_recheck"]
        self.assertEqual(woken[-1]["reason"], "idle_ask_s passed with the offers unchanged")
        self.assertEqual(calls, [])

    def test_a_change_of_the_offers_asks_him_at_the_next_cadence_tick(self):
        c, e, offers, asked, _ = idle_with_nothing_offered()
        e.human_control(c.data.time)
        run_until(c, e, 100.99, start=100.01)
        offers["PlaceChocolate"] = "requested layer already present"
        run_until(c, e, 101.24, start=101.0)
        self.assertEqual(asked, [100.0, 101.0])
        woken = [ev for ev in c.runtime.events if ev.get("kind") == "human_unchanged_recheck"]
        self.assertEqual(woken[-1]["reason"], "the offered tasks changed")
        self.assertEqual(woken[-1]["skipped"], 3)

    def test_a_rule_wake_a_skill_end_or_held_items_ask_him_at_once(self):
        for how in ("wake", "skill_end", "held"):
            with self.subTest(how=how):
                c, e, offers, asked, _ = idle_with_nothing_offered()
                e.human_control(c.data.time)
                run_until(c, e, 101.0, start=100.01)
                c.data.time = 101.01
                if how == "wake":
                    e.wake_person(c.data.time, "your job was given up")
                    e.human_control(c.data.time)
                elif how == "skill_end":
                    e.human_control(c.data.time, skill_ended=True)
                else:
                    c.executor.human.attached["rod1"] = ("r",)
                    e.next_human = c.data.time
                    e.human_control(c.data.time)
                self.assertEqual(asked, [100.0, 101.01])

    def test_something_offered_keeps_the_authored_recheck(self):
        """The guard's own cadence is unchanged when a task is offered (test_smores_human_timing's case)."""
        c = base.fixture(40.0)
        e, calls, _ = base.episode(c)
        asked = []

        def decide(obs, images):
            asked.append(round(c.data.time, 2))
            return dict(command=dict(type="wait", duration_s=100.0), partner_message=None)

        c.agent.decide = decide
        e.human_control(c.data.time)
        self.assertIsNone(e.unchanged_recheck)
        run_until(c, e, 100.25, start=100.01)
        self.assertEqual(asked, [100.0, 100.25])

    def test_an_accepted_command_disarms_it(self):
        c, e, offers, asked, _ = idle_with_nothing_offered()
        e.human_control(c.data.time)
        self.assertIsNotNone(e.unchanged_recheck)
        c.agent.decide = lambda obs, images: dict(command=dict(type="wait", duration_s=1.0), partner_message=None)
        e.wake_person(100.5, "test")
        c.data.time = 100.5
        e.human_control(c.data.time)
        if e.command_results[-1]["executed"]:
            self.assertIsNone(e.unchanged_recheck)

    def test_h_r_paused_job_wait_rejected_is_not_asked_again_until_the_job_ends(self):
        """An H-R run (fable-5.2): his PlaceChocolate paused by the robot's arm, he answers wait, the
        guard rejects it ("no actor can retrieve") with every offer "... is still running": asked every 0.26 s."""
        c = base.fixture(60.0)
        c.data.time = 110.0
        c.executor.adapter.motion.execution_now = lambda now: now - 8.0
        c.executor.current = dict(
            task="PlaceBottomCracker", info=dict(item="s2"), t_start=100.0, timing_start_clock_s=100.0
        )
        c.actor["current"] = dict(task="PlaceBottomCracker", item="s2", start=100.0)
        e, calls, _ = base.episode(c)
        asked = []

        def decide(obs, images):
            asked.append(round(c.data.time, 2))
            return dict(command=dict(type="wait", duration_s=25.0), partner_message=None)

        c.agent.decide = decide
        e.next_human = 110.0
        e.human_control(c.data.time)
        self.assertEqual(e.command_results[-1]["source"], "human_timing_rejection")
        self.assertIsNotNone(e.unchanged_recheck)
        run_until(c, e, 112.0, start=110.01)
        self.assertEqual(asked, [110.0])
        c.executor.current, c.actor["current"] = None, None
        run_until(c, e, 112.25, start=112.01)
        self.assertEqual(asked, [110.0, 112.25])

    def test_hands_full_and_nothing_admissible_the_wait_is_accepted_and_watched(self):
        """An H-R run (fable-5.2 seed 2, 54.6-62.4 s): holding the robot's R02 after a refused recovery, only
        PlaceOnRack offered (refused by its timing witness): every wait rejected ("command delays required retrieval:
        retrieval margin violated"). With nothing he could start instead, the wait is accepted; he is asked again when
        the offers change or the wait ends, never every 0.25 s."""
        c, e, offers, asked, calls = idle_with_nothing_offered()
        c.executor.human.attached["rod1"] = ("r",)
        e.human_control(c.data.time)
        self.assertEqual(e.command_results[-1]["source"], "qwen")
        self.assertTrue(e.command_results[-1]["executed"])
        accepted = [ev for ev in c.runtime.events if ev.get("kind") == "human_wait_accepted"]
        self.assertEqual(len(accepted), 1)
        self.assertIn("retrieval", accepted[0]["rejected_by"])
        self.assertFalse([ev for ev in c.runtime.events if ev.get("kind") == "human_command_guard"])
        self.assertEqual(e.unchanged_recheck["until"], 200.0)
        run_until(c, e, 104.99, start=100.01)
        self.assertEqual(asked, [100.0])
        offers["PlaceChocolate"] = "requested layer already present"
        run_until(c, e, 105.24, start=105.0)
        self.assertEqual(asked, [100.0, 105.0])
        self.assertEqual(calls, [])

    def test_a_free_hand_or_an_admissible_task_keeps_the_rejection(self):
        c, e, offers, asked, _ = idle_with_nothing_offered()
        e.human_control(c.data.time)
        self.assertEqual(e.command_results[-1]["source"], "human_timing_rejection")
        c = base.fixture(40.0)
        e, calls, _ = base.episode(c)
        c.executor.human.attached["rod9"] = ("r",)
        c.agent.decide = lambda obs, images: dict(command=dict(type="wait", duration_s=100.0), partner_message=None)
        e.human_control(c.data.time)
        self.assertEqual(e.command_results[-1]["source"], "human_timing_rejection")
        self.assertFalse([ev for ev in c.runtime.events if ev.get("kind") == "human_wait_accepted"])

    def test_the_scripted_person_never_reaches_it(self):
        source = (ROOT / "scripts/run/smores/run.py").read_text()
        decide = source[source.index("    def human_decide(") : source.index("    def human_apply(")]
        self.assertLess(decide.index("if self.qwen is None:"), decide.index("self.unchanged_recheck_holds("))


def hooks_and_seat(task="RemoveFromRack", held=True, rate=1.0, item="R01"):
    from scripts.run.smores.seat import SmoresSeatHooks

    rt = NS(
        items={item: dict(skewer="robot_skewer_01", marshmallow="robot_marshmallow_01")},
        item_rate=lambda key: rate if key == item else 0.0,
    )
    gaps = []
    guard = NS(blockers=[set(), {0}], robot_gap_shrinks=lambda path, actor, geoms=None: gaps.append(path) or True)
    gave_up = []
    mind = NS(
        c=NS(runtime=rt, data=NS(time=52.85)),
        space_guard=guard,
        give_up_job=lambda why: gave_up.append(why) or True,
        recorder=NS(event=lambda *a, **k: None),
        actor_label="person_1",
    )
    human = NS(attached={"robot_skewer_01": ("r",)} if held else {}, failed=None, reach_failure=None)
    current = dict(task=task, t_start=47.88, execution_id="x1", info=dict(item=item))
    executor = NS(current=current, human=human)
    return SmoresSeatHooks(mind), executor, gave_up


class HeatExit(unittest.TestCase):
    def test_case(self):
        hooks, ex, _ = hooks_and_seat()
        seat = NS(executor=ex)
        self.assertEqual(hooks.retract_case(seat), "heat_exit")
        for kw in (dict(rate=0.0), dict(held=False), dict(task="PlaceOnRack")):
            other, other_ex, _ = hooks_and_seat(**kw)
            self.assertIsNone(other.retract_case(NS(executor=other_ex)), kw)
        ex.current = None
        self.assertIsNone(hooks.retract_case(seat))

    def seat(self, **kw):
        from cooke.human import person_seat as ps
        from cooke.evaluation.retract_rule import RetractRelief

        hooks, ex, gave_up = hooks_and_seat(**kw)
        partner = NS(kind="person", blocker_text=lambda: "the other person", geoms=lambda: [1, 2])
        seat = ps.PersonSeat(1, None, ex, partner, hooks, seats=2, retract=RetractRelief(partner_kind="person"))
        return seat, gave_up

    def hold(self, seat, seconds):
        held = []
        for tick in range(int(seconds * 100) + 1):
            t = 52.85 + tick / 100.0
            reason = seat.retract_step(t, "blocked by person_0's body", path=[("p", tick)])
            seat.block_step(t, reason)
            held.append(bool(reason))
        return held

    def test_the_withdrawal_out_of_the_heat_is_forced_after_5_s_not_given_up_at_15_s(self):
        seat, gave_up = self.seat()
        held = self.hold(seat, 20.0)
        self.assertEqual(gave_up, [])
        self.assertTrue(all(held[:499]))
        self.assertFalse(any(held[501:]))
        self.assertEqual(seat.retract.record()["forced"], 1)
        self.assertEqual(seat.events[-1]["event"], "forced_retract")
        self.assertEqual(seat.events[-1]["after"], "heat_exit")

    def test_out_of_the_heat_the_blocked_rule_is_unchanged(self):
        seat, gave_up = self.seat(rate=0.0)
        held = self.hold(seat, 20.0)
        self.assertTrue(all(held))
        self.assertEqual(len(gave_up), 1)
        self.assertEqual(seat.retract.record()["forced"], 0)


if __name__ == "__main__":
    unittest.main()
