"""Kitchen Cleanup on the unified person (tasks/cleanup/seat.py): the seat's schedule, the blocked rule as the
runner had it inline, and Cleanup's own-stall exit and hold ladder. Stubs only: no scene, no model."""

from types import SimpleNamespace

from cooke.human import person_seat as ps
from cooke.evaluation import own_stall
from cooke.tasks.cleanup import seat as cs

TICK = 0.01


class Human:
    def __init__(self):
        self.attached, self.failed, self.blocked_reason, self.blocks = {}, None, None, []

    def block(self, why, clock):
        self.failed = why
        self.blocks.append((why, clock))


class Host:
    """The runner's person side, as the hooks read it."""

    def __init__(self, partner=None, model_person=True):
        self.robot_view, self.robot_geoms, self.clock, self.open_jobs = dict(moving=False), [3, 4], 7.5, None
        self.skills = SimpleNamespace(human=Human(), current=None)
        self.space = SimpleNamespace(stats=dict(give_ups=0), events=[])
        self.agent = SimpleNamespace(done_count=0)
        self.put_downs, self.releases, self.stall_events = 0, 0, []
        self.seat = cs.robot_seat(self) if partner is None else cs.person_seat(self, 0, partner)
        self.seat.executor = self.skills
        if partner is None:
            cs.model_person(self.seat, model_person)

    def robot_frozen(self):
        return False

    def own_put_down(self):
        self.put_downs += 1
        return None

    def own_release(self):
        self.releases += 1
        self.skills.human.attached = {}
        return None

    def stall_event(self, event):
        self.stall_events.append(event)

    def run(self, t0, t1, reason=None):
        """Ticks t0..t1 as Collab.person_step runs the rules; returns the last t."""
        t = t0
        while t < t1 - 1e-9:
            self.seat.pause_reason = reason
            self.seat.block_step(t, reason)
            if self.skills.current is not None:
                self.open_jobs = None
            self.seat.stall_step(t, reason)
            t = round(t + TICK, 2)
        return t


def test_the_h_r_seat_is_the_person_with_the_robot_as_his_partner():
    host = Host()
    seat = host.seat
    assert (seat.label, seat.partner.kind, seat.partner.label) == ("person", "robot", "robot")
    assert seat.partner.observed() is host.robot_view
    assert seat.partner.geoms() == [3, 4] and seat.partner.blocker_text() == "the robot's arm"
    assert seat.retract is None
    assert isinstance(seat.own_stall, own_stall.OwnStallClock) and isinstance(seat.ladder, own_stall.HoldLadder)
    engine_person = Host(model_person=False).seat
    assert engine_person.own_stall is None and engine_person.ladder is None


def test_the_schedule_keeps_the_idle_poll_and_the_blocked_turn_apart():
    seat = Host().seat
    ask = seat.schedule
    assert (seat.next_ask, ask.next_blocked) == (0.0, 0.0)
    ask.asked(seat, 10.0)
    assert seat.next_ask == 10.25
    ask.waited(seat, 10.0, 5.0)
    assert seat.next_ask == 15.0
    ask.heard(seat, 12.0)
    assert seat.next_ask == 12.0
    ask.heard(seat, 13.0)
    assert seat.next_ask == 12.0
    ask.blocked_asked(seat, 20.0, 0.0)
    assert ask.next_blocked == 25.0 and seat.next_ask == 12.0
    ask.blocked_asked(seat, 20.0, 8.0)
    assert ask.next_blocked == 28.0
    ask.held_until_done(seat, 30.0, "own_stall")
    assert seat.next_ask == 12.0


def test_blocked_rule_decides_after_1s_and_gives_up_after_15s_in_the_runners_words():
    host = Host()
    seat, h = host.seat, host.skills.human
    host.skills.current = dict(task="StackDish_small_plate_0", t_start=3.0)
    reason = "shared space: lh_thproximal / yam_left_tip_right_pad clearance 0.0127 m"
    seat.schedule.blocked_asked(seat, 0.0, 50.0)
    host.run(10.0, 11.0, reason)
    assert not seat.schedule.blocked_due(seat, 10.99)
    host.run(11.0, 11.02, reason)
    assert seat.schedule.next_blocked == 11.0 and seat.schedule.blocked_due(seat, 11.01)
    assert not h.blocks
    host.run(11.02, 25.02, reason)
    text = f"shared space: the robot's arm kept your way blocked for 15 s ({reason})"
    assert h.blocks == [(text, 7.5)]
    assert host.space.stats["give_ups"] == 1
    (event,) = host.space.events
    assert event["t"] in (25.0, 25.01)
    assert {k: v for k, v in event.items() if k != "t"} == dict(yielding="gave_up", task="StackDish_small_plate_0",
                                                                reason=reason)  # fmt: skip
    record = seat.record(30.0)
    assert record["human_blocked"]["by"] == "robot" and record["human_blocked"]["give_ups"] == 1
    assert "human_forced_retracts" not in record
    assert record["human_own_stall"]["attempts"] == 0 and record["human_own_stall"]["release"]["attempts"] == 0


def test_a_recovery_gives_nothing_up_and_a_failed_move_is_not_given_up():
    host = Host()
    host.skills.current = dict(task="Recover_mustard", t_start=3.0)
    host.run(0.0, 20.0, "shared space: x")
    assert not host.skills.human.blocks and host.seat.block_clock.give_ups == 0
    host = Host()
    host.skills.current, host.skills.human.failed = dict(task="PutAway_mustard", t_start=3.0), "out of reach"
    host.run(0.0, 20.0, "shared space: x")
    assert not host.skills.human.blocks and host.space.stats["give_ups"] == 0
    assert not host.seat.partner_give_up


def test_own_stall_idle_with_something_in_hand_and_no_job_then_the_hand_opens():
    host = Host()
    seat, h = host.seat, host.skills.human
    h.attached = {"dish_towel": "r"}
    host.open_jobs = None
    host.run(0.0, 20.0)
    assert host.put_downs == 0
    host.open_jobs = True
    host.run(20.0, 40.0)
    assert host.put_downs == 0
    host.open_jobs = False
    host.run(40.0, 55.0)
    assert host.put_downs == 0
    host.run(55.0, 55.02)
    assert host.put_downs == 1 and host.releases == 0
    event = host.stall_events[0]
    assert event["event"] == "own_stall_exit" and event["action"] == "put_down" and event["held"] == ["dish_towel"]
    assert event["reason"].startswith(own_stall.REASON_PREFIX) and cs.NO_JOB in event["reason"]
    host.run(55.02, 60.03)
    assert host.releases == 1 and host.stall_events[-1]["event"] == "own_stall_release"
    assert host.stall_events[-1]["rung"] == cs.RUNG_RELEASE
    record = seat.record(61.0)["human_own_stall"]
    assert (record["exits"], record["release"]["releases"]) == (1, 1)
    assert seat.block_clock.pauses == 0


def test_the_guards_hold_and_a_playing_job_are_never_an_own_stall():
    host = Host()
    host.skills.human.attached, host.open_jobs = {"mustard": "l"}, False
    host.run(0.0, 40.0, "shared space: rh_palm / yam_left_tip_left_body clearance 0.0009 m")
    assert host.put_downs == 0 and host.releases == 0
    host = Host()
    host.skills.human.attached = {"mustard": "l"}
    host.skills.current = dict(task="PutAway_mustard", t_start=1.0)
    host.open_jobs = False
    host.run(0.0, 40.0)
    assert host.put_downs == 0 and not host.skills.human.blocks
    assert host.open_jobs is None
    host = Host(model_person=False)
    host.skills.human.attached, host.open_jobs = {"mustard": "l"}, False
    host.run(0.0, 40.0)
    assert host.put_downs == 0


def test_two_model_persons_use_the_same_rules_toward_each_other():
    other = cs.BodyPartner("person_1", lambda: dict(left=None, right="mustard", moving=True, hands={}), geoms=[9],
                           stopped=lambda: True)  # fmt: skip
    host = Host(partner=other)
    seat, h = host.seat, host.skills.human
    assert (seat.label, seat.partner.label, seat.partner.kind) == ("person_0", "person_1", "person")
    assert seat.retract.partner_kind == "person" and seat.own_stall is not None and seat.ladder is not None
    seen = seat.partner.observed()
    assert seen["right"] == "mustard" and seen["active"] is False and seen["note"] == ps.PERSON_STOPPED_NOTE
    host.skills.current = dict(task="PutAway_fork", t_start=0.0)
    host.run(0.0, 15.02, "shared space: rh_palm / other__lh_palm clearance 0.004 m")
    assert h.blocks[0][0].startswith("shared space: the other person kept your way blocked for 15 s (")
    assert seat.record(16.0)["human_blocked"]["by"] == "partner"
    assert cs.in_the_way(seat.partner) == "they are in your way"
    assert cs.in_the_way(Host().seat.partner) == "its arm is in your way"
