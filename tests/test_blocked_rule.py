import unittest

from cooke.evaluation import blocked_rule as br


class BlockClockTests(unittest.TestCase):
    def run_ticks(self, clock, start, end, paused, job, dt=0.1):
        out, t = [], start
        while t < end - 1e-9:
            event = clock.update(round(t, 3), paused, job)
            if event:
                out.append((event, round(t, 2)))
            t += dt
        return out

    def test_decide_after_one_second_once_and_give_up_after_fifteen(self):
        clock = br.BlockClock()
        events = self.run_ticks(clock, 0.0, 16.0, True, ("PlaceCheese", 3.0))
        self.assertEqual([e for e, _ in events], ["decide", "give_up"])
        self.assertAlmostEqual(events[0][1], 1.0, delta=0.15)
        self.assertAlmostEqual(events[1][1], 15.0, delta=0.15)
        record = clock.record(16.0)
        self.assertEqual((record["pauses"], record["decisions"], record["give_ups"]), (1, 1, 1))
        self.assertAlmostEqual(record["paused_s"], 15.9, places=1)
        self.assertEqual(record["rule"], dict(decide_after_s=1.0, give_up_after_s=15.0))
        self.assertEqual(record["events"][-1], dict(t=0.0, t_end=None, job="PlaceCheese"))

    def test_paused_time_adds_up_per_job_and_resets_with_a_new_job(self):
        clock = br.BlockClock()
        self.run_ticks(clock, 0.0, 10.0, True, ("A", 0))
        self.run_ticks(clock, 10.0, 12.0, False, ("A", 0))
        events = self.run_ticks(clock, 12.0, 18.0, True, ("A", 0))
        self.assertEqual([e for e, _ in events], ["decide", "give_up"])
        self.assertAlmostEqual(events[1][1], 17.1, delta=0.15)
        self.run_ticks(clock, 18.0, 18.5, False, None)
        events = self.run_ticks(clock, 18.5, 20.0, True, ("B", 1))
        self.assertEqual([e for e, _ in events], ["decide"])
        self.assertLess(clock.job_s, 2.0)
        self.assertEqual(clock.record()["events"][0], dict(t=0.0, t_end=10.0, job="A"))

    def test_no_job_is_never_given_up(self):
        clock = br.BlockClock()
        self.assertEqual([e for e, _ in self.run_ticks(clock, 0.0, 30.0, True, None)], ["decide"])

    def test_robot_stopped_notice(self):
        self.assertEqual(br.robot_stopped({"hands": {}}, False), {"hands": {}})
        out = br.robot_stopped({"hands": {}}, True)
        self.assertIs(out["active"], False)
        self.assertEqual(out["note"], br.ROBOT_STOPPED_NOTE)


class RetryWhenClearTests(unittest.TestCase):
    """H-H: a given-up job is offered again once its held path has been clear (or the partner idle) for RETRY_CLEAR_S."""

    def test_released_after_the_way_stays_clear(self):
        rc = br.RetryWhenClear()
        rc.hold("PlaceCheese", [{"x": 0.1}], 10.0)
        clear = [False]
        out = []
        for k in range(40):
            t = round(10.0 + 0.1 * k, 2)
            clear[0] = (11.0 <= t < 11.5) or t >= 12.0
            out += [(task, t) for task in rc.update(t, lambda path: clear[0], partner_idle=False)]
        self.assertEqual(out, [("PlaceCheese", 13.0)])
        self.assertFalse(rc.waiting("PlaceCheese"))
        self.assertEqual(rc.events[-1], dict(t=13.0, released="PlaceCheese", waited_s=3.0, why="path clear"))

    def test_an_idle_partner_releases_it(self):
        rc = br.RetryWhenClear()
        rc.hold("ServeSkewer_4", [{"x": 0.1}], 0.0)
        self.assertEqual(rc.update(0.5, lambda path: False, partner_idle=True), [])
        self.assertEqual(rc.update(1.5, lambda path: False, partner_idle=True), ["ServeSkewer_4"])
        self.assertEqual(rc.events[-1]["why"], "partner idle")

    def test_the_held_path_is_what_is_checked(self):
        rc = br.RetryWhenClear()
        seen = []
        rc.hold("A", [{"q": 1.0}, {"q": 2.0}], 0.0)
        rc.update(0.0, lambda path: seen.append(path) or False, partner_idle=False)
        self.assertEqual(seen, [[{"q": 1.0}, {"q": 2.0}]])


class ClearOfPartnersTests(unittest.TestCase):
    """SharedSpaceGuard.clear_of_partners: a held path against the partner's body, at a given clearance."""

    XML = """<mujoco><worldbody>
      <body name="{a}base"><joint name="{a}x" type="slide" axis="1 0 0"/><geom type="sphere" size="0.05"/></body>
      <body name="{b}base" pos="0.3 0 0"><joint name="{b}x" type="slide" axis="1 0 0"/>
        <geom type="sphere" size="0.05"/></body>
    </worldbody></mujoco>"""

    def test_clearance_of_a_held_path(self):
        import types

        import mujoco

        from cooke.human.shared_plate_guard import SharedSpaceGuard

        real = mujoco.MjModel.from_xml_string(self.XML.format(a="", b="other__"))
        view_b = mujoco.MjModel.from_xml_string(self.XML.format(a="other__", b=""))
        humans = [types.SimpleNamespace(model=m, attached={}, item_geoms={}, state="idle") for m in (real, view_b)]
        guard = SharedSpaceGuard(real, mujoco.MjData(real), humans, margin=0.015, bind_interactions=False)
        self.assertTrue(guard.clear_of_partners(0, [{"x": 0.0}, {"x": 0.1}], 0.05))
        self.assertFalse(guard.clear_of_partners(0, [{"x": 0.0}, {"x": 0.17}], 0.05))
        self.assertTrue(guard.clear_of_partners(0, [{"x": 0.17}]))
        self.assertFalse(guard.clear_of_partners(1, [{"x": -0.17}], 0.05))
        self.assertEqual(guard.margin, 0.015)


if __name__ == "__main__":
    unittest.main()
