"""simulation/person_seat: one model person with a robot partner (H-R) and two model persons (Qwen H-H), on stubs.

The seat's generic parts are taken from the runners; the differential tests below run the runner's own code beside the
seat's (hybrid_run.Protocol.ask_person / Episode.execute / robot_block, canape CollabPartner.after_human)."""

import itertools
import math
from types import SimpleNamespace

import pytest

from cooke.human import person_seat as ps
from cooke.runtime import talk_channel
from cooke.evaluation.blocked_rule import ROBOT_STOPPED_NOTE
from cooke.evaluation.own_stall import HoldLadder, OwnStallClock
from cooke.evaluation.retract_rule import FORCED_REASON, RetractRelief
from cooke.human import human_policy as hp

ROBOT_OBSERVED = dict(visible_activity="the robot's grippers are empty",
                      hands=dict(left=dict(position_xyz=[0.5, 0.1, 0.9], velocity_xyz=[0.0, 0.0, 0.0])))  # fmt: skip


class Policy:
    """A stand-in for QwenHuman.decide: the next scripted answer."""

    def __init__(self, answers=()):
        self.answers, self.seen = list(answers), []

    def decide(self, obs, images):
        self.seen.append(obs)
        return self.answers.pop(0) if self.answers else dict(command=dict(type="wait", duration_s=None), partner_message=None)


class Hooks(ps.SeatHooks):
    """A task adapter on plain attributes."""

    def __init__(self, **state):
        self.state = dict(busy=False, blocked=False, job=None, held=[], stalled=False, case=None, shrinks=True,
                          partner_only=True, refuse={}, taken=None, progress=0)  # fmt: skip
        self.state.update(state)
        self.calls = []

    def busy(self, seat):
        return self.state["busy"]

    def blocked(self, seat):
        return self.state["blocked"]

    def task_observation(self, seat, obs):
        return dict(obs, human_engine=dict(available_tasks=["A", "B"]), sim_time_s=1.0)

    def start(self, seat, command):
        taken = self.state["taken"]
        if taken is not None:
            if command["task_id"] in taken:
                return "already taken by the partner"
            taken.add(command["task_id"])
        why = self.state["refuse"].get("start_task")
        if why is None:
            self.state["busy"] = True
        return why

    def put_down(self, seat, command):
        return self.state["refuse"].get("put_down")

    def inspect(self, seat, command):
        return self.state["refuse"].get("inspect")

    def job(self, seat):
        return self.state["job"]

    def give_up(self, seat, why):
        self.calls.append(("give_up", why))

    def retract_case(self, seat):
        return self.state["case"]

    def retract_key(self, seat):
        return "execution-1"

    def partner_only(self, seat):
        return self.state["partner_only"]

    def gap_shrinks(self, seat, path):
        self.calls.append(("gap_shrinks", tuple(seat.partner.geoms())))
        return self.state["shrinks"]

    def stall_state(self, seat, pause_reason):
        stalled = self.state["stalled"] and not pause_reason
        return stalled, ("execution-1", tuple(self.state["held"])) if stalled else None, "no reach"

    def stall_exit(self, seat, text, why):
        self.calls.append(("stall_exit", text))
        return self.state.get("exit", ("put_down", dict(on="board")))

    def held(self, seat):
        return list(self.state["held"])

    def stall_task(self, seat):
        return "PlaceCheese"

    def rungs(self, seat):
        def release(reason):
            self.calls.append(("release", reason))
            self.state["held"] = []
            return None

        return [("release", release)]

    def progress(self, seat):
        return self.state["progress"]

    def event(self, seat, event):
        self.calls.append(("event", event["event"]))


def robot_seat(hooks=None, policy=None, **options):
    talk = talk_channel.TalkChannel()
    partner = ps.RobotPartner(lambda: dict(ROBOT_OBSERVED), geoms=[7, 8], stopped=lambda: False)
    return ps.PersonSeat(0, policy or Policy(), SimpleNamespace(), partner, hooks or Hooks(), talk=talk, **options)


def person_pair(hooks=None, policies=None, stopped=(False, False)):
    talk = talk_channel.TalkChannel()
    hands = [dict(left=((0.1234, 0.2, 0.9), (0.0, 0.01, 0.0)), right=((0.3, 0.2, 0.9), (0.0, 0.0, 0.0))),
             dict(left=((1.1, 0.2, 0.9), (0.0, 0.0, 0.0)), right=((1.3, 0.2, 0.9), (0.0, 0.0, 0.0)))]  # fmt: skip
    holding = [dict(cheddar_0="right"), {}]
    partners = [
        ps.PersonPartner(talk_channel.seat_label(1 - i, 2), (lambda j=1 - i: hands[j]), (lambda j=1 - i: holding[j]),
                         geoms=[10 + (1 - i)], stopped=(lambda j=1 - i: stopped[j]))  # fmt: skip
        for i in range(2)
    ]
    hooks = hooks or [Hooks(), Hooks()]
    policies = policies or [Policy(), Policy()]
    return ps.two_seats(policies, [SimpleNamespace(), SimpleNamespace()], partners, hooks, talk=talk), talk


def test_robot_partner_returns_the_runners_robot_observed_as_it_is():
    seen = dict(ROBOT_OBSERVED)
    partner = ps.RobotPartner(lambda: seen, geoms=lambda: [3, 4], stopped=lambda: True, blocker="the robot's arm")
    assert isinstance(partner, ps.PartnerView)
    assert partner.observed(1.0) is seen
    assert (partner.label, partner.kind, partner.noun) == ("robot", "robot", hp.PARTNER_NOUN)
    assert partner.geoms() == [3, 4] and partner.stopped() and partner.blocker_text() == "the robot's arm"
    noted = ps.RobotPartner(lambda: seen, stopped=lambda: True, add_stop_note=True).observed(1.0)
    assert noted["note"] == ROBOT_STOPPED_NOTE and noted["active"] is False and "note" not in seen


def test_person_partner_has_exactly_the_robot_observed_keys():
    seats, _ = person_pair()
    seen = seats[1].partner.observed(0.0)
    assert isinstance(seats[1].partner, ps.PartnerView)
    assert set(seen) == {"visible_activity", "hands", "holding"}
    assert set(seen["hands"]) == {"left", "right"}
    assert seen["hands"]["left"] == dict(position_xyz=[0.123, 0.2, 0.9], velocity_xyz=[0.0, 0.01, 0.0])
    assert seen["holding"] == dict(cheddar_0="right")
    assert seen["visible_activity"] == "the other person holds cheddar_0 in the right hand"
    assert seats[0].partner.observed(0.0)["visible_activity"] == "the other person's hands are empty"
    assert (seats[0].partner.label, seats[0].partner.kind, seats[0].partner.noun) == ("person_1", "person", hp.OTHER_PERSON)


def test_person_partner_frame_change_and_stop_notice():
    partner = ps.PersonPartner("person_1", lambda: dict(left=((1.0, 2.0, 3.0), (0.1, 0.0, 0.0))), stopped=lambda: True,
                               to_observer=lambda v, is_velocity: [-v[0], -v[1], v[2]])  # fmt: skip
    seen = partner.observed(0.0)
    assert seen["hands"]["left"] == dict(position_xyz=[-1.0, -2.0, 3.0], velocity_xyz=[-0.1, -0.0, 0.0])
    assert seen["active"] is False and seen["note"] == ps.PERSON_STOPPED_NOTE
    assert "robot" not in ps.PERSON_STOPPED_NOTE.lower()


def test_labels_h_r_unchanged_and_per_seat_with_two():
    assert talk_channel.seat_label() == "person" and robot_seat().label == "person"
    seats, _ = person_pair()
    assert [s.label for s in seats] == ["person_0", "person_1"]
    assert [s.partner.label for s in seats] == ["person_1", "person_0"]


def test_a_seat_hears_only_its_partner_never_itself():
    seats, talk = person_pair()
    assert seats[0].say("I take the bread.", 1.0)
    talk.say("robot", "A line nobody here reads.", 1.5)
    assert seats[1].say("Fine, I take the cheese.", 2.0)
    assert [x.text for x in seats[0].hear()] == ["Fine, I take the cheese."]
    assert [x.text for x in seats[1].hear()] == ["I take the bread."]
    assert seats[0].hear() == [] and seats[1].hear() == []
    assert talk.speakers() == ["person_0", "robot", "person_1"]
    assert [row["who"] for row in talk.log()] == ["person_0", "robot", "person_1"]


def test_h_r_channel_lines_are_as_before():
    seat = robot_seat()
    seat.talk.say("robot", "Hello.", 1.0)
    seat.apply(2.0, dict(command=dict(type="wait", duration_s=2), partner_message="Hi there."))
    assert seat.talk.log() == [dict(id=0, t=1.0, who="robot", text="Hello."), dict(id=1, t=2.0, who="person", text="Hi there.")]


def test_silent_channel_says_nothing():
    seat = robot_seat()
    seat.talk.active = False
    seat.apply(2.0, dict(command=dict(type="wait", duration_s=2), partner_message="Hi there."))
    assert seat.talk.lines == []


def test_due_is_hybrid_runs_ask_person():
    from scripts.run import hybrid_run as hr

    for lines, idle_due, busy, blocked, wake in itertools.product((0, 1), (False, True), (False, True), (False, True), (False, True)):
        seat = robot_seat(Hooks(busy=busy, blocked=blocked), wake_message=wake, wake_obstruction=False)
        seat.asked, seat.next_reason = 1, "idle"
        seat.next_ask = 5.0 if idle_due else 50.0
        if lines:
            seat.talk.say("robot", "A question?", 4.0)
        expected = hr.Protocol.ask_person(["x"] * lines, idle_due, busy, blocked, wake)
        reason = seat.due(10.0)
        assert (reason is not None) == expected, (lines, idle_due, busy, blocked, wake)
        if expected:
            assert reason == ("partner_message" if lines and wake else "idle")


def test_first_decision_cap_and_reviews():
    seat = robot_seat(Hooks(busy=True), max_decisions=2)
    assert seat.due(0.0) == "initial"
    seat.asked = 1
    assert seat.due(100.0) is None
    seat.next_reason = "wait_elapsed"
    assert seat.due(100.0) == "wait_elapsed"
    seat.asked = 2
    assert seat.due(100.0) is None


def test_a_partner_line_wakes_at_most_once_per_gap():
    """message_wake_gap_s (two model persons: 1.0): a line wakes him at once, the next ones not before the gap is
    over; a line he was not woken by is read at his next decision. 0 (the default, H-R): every line wakes him."""
    seat = robot_seat(Hooks(busy=True), message_wake_gap_s=1.0)
    seat.asked, seat.next_ask = 1, math.inf
    seat.talk.say("robot", "one", 5.0)
    assert seat.due(5.0) == "partner_message"
    seat.human_reason = "partner_message"
    assert [m["text"] for m in seat.observe(5.0)[0]["partner_messages"]] == ["one"]
    seat.decide({}, [])
    seat.talk.say("robot", "two", 5.01)
    assert seat.due(5.01) is None and seat.due(5.99) is None
    seat.next_ask = 5.5
    seat.hooks.state["busy"] = False
    assert seat.due(5.5) == "idle"
    seat.human_reason = "idle"
    assert [m["text"] for m in seat.observe(5.5)[0]["partner_messages"]] == ["two"]
    seat.decide({}, [])
    seat.hooks.state["busy"], seat.next_ask = True, math.inf
    seat.talk.say("robot", "three", 5.6)
    assert seat.due(5.99) is None
    assert seat.due(6.0) == "partner_message"
    plain = robot_seat(Hooks(busy=True))
    plain.asked, plain.next_ask = 1, math.inf
    for k in range(3):
        plain.talk.say("robot", f"line {k}", 5.0 + 0.01 * k)
        assert plain.due(5.0 + 0.01 * k) == "partner_message"
        plain.human_reason = "partner_message"
        plain.decide(*plain.observe(5.0 + 0.01 * k))


def test_obstruction_wake_while_busy_is_canapes():
    seat = robot_seat(Hooks(busy=True), schedule=ps.IdleDelayAsk(4.0))
    seat.asked, seat.next_ask = 1, 3.0
    assert seat.due(5.0, paused_s=0.5) is None
    assert seat.due(5.0, paused_s=1.0) == "obstruction"
    seat.next_ask = 9.0
    assert seat.due(5.0, paused_s=3.0) is None


def test_periodic_schedule_is_hybrid_runs_execute():
    from scripts.run import hybrid_run as hr

    commands = [dict(type="inspect", task_id="A"), dict(type="put_down", destination="board"),
                dict(type="start_task", task_id="A"), dict(type="stop"), dict(type="wait", duration_s=None),
                dict(type="wait", duration_s=7.5), dict(type="continue")]  # fmt: skip
    for cmd, refused, busy, blocked in itertools.product(commands, (None, "no"), (False, True), (False, True)):
        from tests.sandwich_seat_stub import apply_command, reference_execute, stub_episode

        now, t0 = 13.2, 2.0

        def skills_stub():
            return SimpleNamespace(dependency_wait=lambda: None, human=SimpleNamespace(blocked_reason=None),
                                   put_down=lambda dest: refused, running=lambda: busy)  # fmt: skip

        ep = SimpleNamespace(
            human_agent=SimpleNamespace(request_inspection=lambda task: refused, start=lambda c: refused),
            protocol=SimpleNamespace(clearance_blocked=blocked), skills=skills_stub(),
            args=SimpleNamespace(idle_ask_s=5.0), t0=t0, hp=hp, metrics=dict(rejected=0),
            in_call=False, progress_wall=0.0, stopped=True, next_ask=-1.0, next_reason="x", last_result=None,
        )  # fmt: skip
        result, accepted = reference_execute(ep, dict(cmd), now)

        host, person = stub_episode(hr, skills_stub(), t0=t0, idle_s=5.0, hp=hp)
        person.agent = SimpleNamespace(request_inspection=lambda task: refused, start=lambda c: refused)
        person.protocol = SimpleNamespace(clearance_blocked=blocked)
        host.seat.own_stop, host.seat.next_ask, host.seat.next_reason = True, -1.0, "x"
        assert apply_command(host, dict(cmd), now) == (result, accepted), (cmd, refused, busy, blocked)
        assert (host.seat.next_ask, host.seat.next_reason, host.seat.own_stop) == (ep.next_ask, ep.next_reason, ep.stopped)
        assert (person.metrics["rejected"], person.last_result) == (ep.metrics["rejected"], ep.last_result)

        hooks = Hooks(busy=busy, blocked=blocked, refuse={cmd["type"]: refused} if refused else {})
        seat = robot_seat(hooks, t0=t0, schedule=ps.PeriodicAsk(5.0))
        seat.own_stop, seat.next_ask, seat.next_reason = True, -1.0, "x"
        why = seat.apply(now, dict(command=dict(cmd), partner_message=None))
        can_refuse = cmd["type"] in ("inspect", "put_down", "start_task")
        assert (why is None) == accepted == (not (refused and can_refuse)), cmd
        assert (seat.next_ask, seat.next_reason, seat.own_stop) == (ep.next_ask, ep.next_reason, ep.stopped), (cmd, refused, busy, blocked)


def test_periodic_schedule_asked_and_skill_end():
    from cooke.runtime.run_schedule import next_periodic

    seat = robot_seat(t0=2.0, schedule=ps.PeriodicAsk(5.0))
    seat.observe(13.2)
    assert (seat.next_ask, seat.next_reason) == (next_periodic(13.2, 2.0, 5.0), "idle") == (17.0, "idle")
    seat.asked = 1
    assert seat.due(14.0, skill_ended=True) == "skill_end" and seat.next_ask == 14.0
    late = robot_seat(t0=2.0, schedule=ps.PeriodicAsk(5.0, wake_skill_end=False))
    late.asked = 1
    assert late.due(14.0, skill_ended=True) is None and (late.next_ask, late.next_reason) == (17.0, "idle")


def test_the_shared_rule_asks_an_idle_person_the_interval_after_his_answer():
    """The shared re-ask rule: idle_s after his answer, not on the fixed boundaries from the start
    (PeriodicAsk, which the rule person of hybrid_run keeps); a wait ends on time; a skill end wakes him at once."""
    seat = robot_seat(t0=2.0, schedule=ps.SinceDecisionAsk(5.0))
    seat.observe(13.2)
    assert (seat.next_ask, seat.next_reason) == (18.2, "idle")
    seat.asked = 1
    seat.apply(13.4, dict(command=dict(type="continue"), partner_message=None))
    assert (seat.next_ask, seat.next_reason) == (18.4, "idle")
    seat.apply(13.4, dict(command=dict(type="wait", duration_s=2.0), partner_message=None))
    assert (seat.next_ask, seat.next_reason) == (15.4, "wait_elapsed")
    assert seat.due(14.0, skill_ended=True) == "skill_end" and seat.next_ask == 14.0
    assert ps.AFTER_SKILL_S == 0.0 and ps.JOB_POLL_S == 0.25


def test_the_job_watch_wakes_an_idle_person_once_a_job_appears():
    watch = ps.JobWatch(0.25)
    watch.arm(10.0, offered=True, running=False)
    assert not watch.armed and not watch.check(11.0, lambda: True)
    watch.arm(10.0, offered=False, running=True)
    assert not watch.armed
    watch.arm(10.0, offered=False, running=False)
    seen = []
    assert not watch.check(10.1, lambda: seen.append(1) or True) and not seen
    assert not watch.check(10.25, lambda: False)
    assert watch.check(10.5, lambda: True) and not watch.armed and watch.wakes == 1
    assert not watch.check(11.0, lambda: True)


def test_sandwich_runs_the_shared_rule_for_the_model_person_only():
    """hybrid_run: the model person gets SinceDecisionAsk and a JobWatch; the rule person keeps PeriodicAsk and none."""
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "scripts/run/hybrid_run.py").read_text()
    assert 'schedule=(PeriodicAsk if getattr(args, "human_recipe_engine", False) else SinceDecisionAsk)(' in text
    assert "p.job_watch = None if self.args.human_recipe_engine else JobWatch()" in text
    assert 'p.seat.next_ask, p.seat.next_reason = now, "job_available"' in text


def test_smores_and_cleanup_run_the_shared_job_wake_for_the_model_person():
    """S'mores (smores/run.py) arms a JobWatch after each answer of the model person and asks him at once when a job
    he can start appears; Cleanup's poll goes on through a wait chosen with nothing to start."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    smores = (root / "scripts/run/smores/run.py").read_text()
    assert "watch.check(now, self.job_startable)" in smores and 'setdefault("job_watch", JobWatch())' in smores
    cleanup = (root / "scripts/run/cleanup/cleanup_collab.py").read_text()
    assert "self.next_poll = t + cs_poll_s()" in cleanup


def canape_ask_before_the_seat(t, idle_s, kind, duration, guard_paused, blocked, started):
    """The ask time canape/collab_partner.CollabPartner.after_human set before the Canapé port, written
    out: the reference of IdleDelayAsk. The port (canape/collab_person.CanapeAsk) applies IdleDelayAsk through the seat."""
    wait = float(duration or 0) if kind == "wait" else 0.0
    if guard_paused and kind in (None, "wait", "continue"):
        return t + max(idle_s, wait)
    if blocked:
        return t + max(idle_s, wait)
    if kind == "wait":
        return t
    if started:
        return t
    return t + idle_s


def test_idle_delay_schedule_is_canapes_after_human():
    cases = itertools.product(("wait", "continue", "start_task", "put_down", "stop", None), (None, 2.0, 9.0),
                              (False, True), (False, True), (False, True))  # fmt: skip
    for kind, duration, guard_paused, blocked, started in cases:
        if started != (kind == "start_task"):
            continue
        t = 20.0
        error = "refused" if kind == "put_down" else None
        seat = robot_seat(schedule=ps.IdleDelayAsk(4.0))
        seat.schedule.after_command(seat, t, kind, error is None, wait_s=duration or 0.0, guard_paused=guard_paused,
                                    blocked=blocked, started=started)  # fmt: skip
        expected = canape_ask_before_the_seat(t, 4.0, kind, duration, guard_paused, blocked, started)
        assert seat.next_ask == expected, (kind, duration, guard_paused, blocked)


def test_observation_common_keys_and_the_policy_call():
    policy = Policy([dict(command=dict(type="start_task", task_id="A"), partner_message="I start A.")])
    seat = robot_seat(policy=policy, t0=2.0)
    seat.talk.say("robot", "What are you doing?", 3.26)
    assert seat.due(4.0) == "initial"
    obs, images = seat.observe(4.0)
    assert obs["partner_messages"] == [dict(t=1.3, text="What are you doing?")]
    assert obs["recent_dialogue"] == [dict(id=0, t=1.26, who="robot", text="What are you doing?")]
    assert obs[ps.OBSERVED_KEY] == ROBOT_OBSERVED and ps.OBSERVED_KEY == "robot_observed"
    assert obs["human_engine"] == dict(available_tasks=["A", "B"]) and images == []
    answer = seat.decide(obs, images)
    assert policy.seen == [obs] and seat.asked == 1
    assert seat.apply(4.0, answer) is None
    assert seat.next_ask == math.inf
    assert [(x.who, x.text) for x in seat.talk.lines][-1] == ("person", "I start A.")
    assert seat.observe(5.0)[0]["partner_messages"] == []


def test_an_invalid_answer_executes_nothing():
    seat = robot_seat()
    seat.next_ask = 7.0
    why = seat.apply(4.0, dict(command=None, error="bad JSON", partner_message=None))
    assert why == "Command rejected: bad JSON" and seat.next_ask == 7.0


def test_two_persons_decide_on_the_same_state_and_apply_in_seat_order():
    taken = set()
    hooks = [Hooks(taken=taken), Hooks(taken=taken)]
    start = dict(command=dict(type="start_task", task_id="A"), partner_message=None)
    policies = [Policy([dict(start)]), Policy([dict(start)])]
    seats, _ = person_pair(hooks, policies)
    done = ps.decide_together(reversed(seats), 0.0)
    assert [seat.index for seat, _, _ in done] == [0, 1]
    assert [why for _, _, why in done] == [None, "already taken by the partner"]
    assert policies[0].seen[0]["human_engine"] == policies[1].seen[0]["human_engine"]
    assert seats[0].next_ask == math.inf and seats[1].next_ask == 5.0


def tick(seat, seconds, reason, start=0.0, dt=0.5, path=None):
    events, t = [], start
    while t <= start + seconds + 1e-9:
        events += seat.rules_step(t, reason, path)
        t += dt
    return events, t - dt


def test_blocked_rule_with_the_robot_decide_then_give_up_in_sandwich_words():
    from scripts.run import hybrid_run as hr

    hooks = Hooks(job=("PlaceCheese", 3.0), busy=True)
    seat = robot_seat(hooks)
    seat.asked, seat.next_ask = 1, math.inf
    reason = "shared space: the robot's left arm is within 15 mm of your right hand"
    for own_stop in (False, True):
        seat.own_stop = own_stop
        assert hooks.held_by_partner(seat, reason) == hr.robot_block(reason, own_stop)
        assert hooks.held_by_partner(seat, None) == hr.robot_block(None, own_stop)
    seat.own_stop = False
    events, _ = tick(seat, 1.0, reason)
    assert [e["event"] for e in events] == ["blocked_decide"]
    assert (seat.next_ask, seat.next_reason) == (1.0, "obstruction")
    events, t = tick(seat, 14.5, reason, start=1.5)
    assert [e["event"] for e in events] == ["blocked_give_up"]
    assert hooks.calls[-2] == ("give_up", "gave up after 15 s: the robot kept your way blocked")
    assert seat.partner_give_up
    rec = seat.record(20.0)
    assert set(rec) == {"human_blocked"}
    assert rec["human_blocked"]["by"] == "robot" and rec["human_blocked"]["give_ups"] == 1
    assert rec["human_blocked"]["decisions"] == 1 and rec["human_blocked"]["pauses"] == 1
    assert set(rec["human_blocked"]) == {"by", "paused_s", "pauses", "longest_s", "decisions", "give_ups", "rule", "events"}
    assert "seat" not in events[0]


def test_blocked_rule_between_two_persons_is_the_same_rule():
    hooks = [Hooks(job=("PlaceCheese", 3.0)), Hooks()]
    seats, _ = person_pair(hooks)
    events, _ = tick(seats[0], 16.0, "shared space: the other person's arm is in the way")
    assert [e["event"] for e in events] == ["blocked_decide", "blocked_give_up"]
    assert ("give_up", "gave up after 15 s: the other person kept your way blocked") in hooks[0].calls
    assert all(e["seat"] == 0 for e in events)
    assert seats[0].record(20.0)["human_blocked"]["by"] == "partner"
    assert seats[1].record(20.0)["human_blocked"]["pauses"] == 0


def test_retract_relief_treats_the_other_person_as_the_robot():
    reason = "shared space: the other person's arm is in the way"
    hooks = [Hooks(case="give_up", shrinks=False, partner_only=False), Hooks()]
    seats, _ = person_pair(hooks)
    assert seats[0].retract.partner_kind == "person"
    assert seats[0].retract_step(0.0, reason, ["q0", "q1"]) is None
    assert ("gap_shrinks", (11,)) in hooks[0].calls
    hooks[0].state["shrinks"] = True
    held = [seats[0].retract_step(0.5 * k, reason, ["q0", "q1"]) for k in range(1, 11)]
    assert held == [reason] * 9 + [None]
    forced = [e for e in seats[0].events if e["event"] == "forced_retract"]
    assert len(forced) == 1 and forced[0]["reason"] == FORCED_REASON and forced[0]["after"] == "give_up"
    rec = seats[0].record(10.0)["human_forced_retracts"]
    assert rec["forced"] == 1 and rec["rule"]["partner_kind"] == "person"


def test_retract_relief_default_is_unchanged_strict_for_another_person():
    reason = "shared space: a person is in the way"
    relief = RetractRelief()
    assert relief.partner_kind == "robot" and "partner_kind" not in relief.record()["rule"]
    for k in range(40):
        assert relief.step(0.5 * k, "e", reason, False, lambda: False) == (reason, None)
    assert relief.step(30.0, "e", reason, True, lambda: False) == (None, None)
    person = RetractRelief(partner_kind="person")
    assert person.step(0.0, "e", reason, False, lambda: False) == (None, None)
    with pytest.raises(ValueError):
        RetractRelief(partner_kind="dog")
    seat = robot_seat(Hooks(case="give_up", partner_only=False, shrinks=False), retract=RetractRelief())
    assert seat.retract_step(0.0, reason) == reason and seat.pause_reason == reason
    plain = robot_seat(Hooks(case=None, shrinks=False), retract=RetractRelief())
    assert plain.retract_step(0.0, reason) == reason


def test_own_stall_exit_then_the_ladder_release():
    hooks = Hooks(stalled=True, held=["cheddar_0"], exit=("none", "no reachable free spot"))
    seat = robot_seat(hooks, own_stall=OwnStallClock(), ladder=HoldLadder())
    events, t = tick(seat, 15.0, None)
    assert [e["event"] for e in events] == ["own_stall_exit"]
    assert events[0]["action"] == "none" and events[0]["held"] == ["cheddar_0"] and events[0]["task"] == "PlaceCheese"
    assert events[0]["reason"].startswith("own stall: held cheddar_0 for 15 s")
    assert (seat.next_ask, seat.next_reason) == (15.0, "own_stall")
    events, t = tick(seat, 6.0, None, start=t + 0.5)
    assert [e["event"] for e in events] == ["own_stall_release"]
    assert events[0]["action"] == "release" and events[0]["why"] == "failed_exit"
    assert seat.next_ask == math.inf and hooks.state["held"] == []
    rec = seat.record(30.0)
    assert set(rec) == {"human_blocked", "human_own_stall"}
    assert rec["human_own_stall"]["attempts"] == 1 and rec["human_own_stall"]["release"]["releases"] == 1
    assert rec["human_blocked"]["pauses"] == 0


def test_a_started_exit_plays_even_after_his_own_stop():
    hooks = Hooks(stalled=True, held=["cheddar_0"])
    seat = robot_seat(hooks, own_stall=OwnStallClock())
    seat.own_stop = True
    events, _ = tick(seat, 15.0, None)
    assert events[0]["action"] == "put_down" and seat.own_stop is False
    assert (seat.next_ask, seat.next_reason) == (math.inf, "own_stall")


def test_a_give_up_the_partner_caused_is_never_an_own_stall():
    for seats_hooks in ("robot", "person"):
        hooks = Hooks(job=("PlaceCheese", 3.0), held=["cheddar_0"])
        if seats_hooks == "robot":
            seat = robot_seat(hooks, ladder=HoldLadder())
        else:
            (seat, _), _ = person_pair([hooks, Hooks()])
        tick(seat, 16.0, "shared space: in the way")
        assert seat.partner_give_up
        hooks.state["stalled"] = True
        events, t = tick(seat, 60.0, None, start=16.5)
        assert [e for e in events if e["event"] == "own_stall_release"] == [], seats_hooks
        hooks.state["held"] = []
        seat.rules_step(t + 0.5, None)
        assert seat.partner_give_up is False


def test_the_shared_space_guard_can_measure_against_given_geoms():
    import inspect

    from cooke.human.shared_plate_guard import SharedSpaceGuard

    signature = inspect.signature(SharedSpaceGuard.robot_gap_shrinks)
    assert signature.parameters["geoms"].default is None


def test_a_give_up_the_hook_declines_is_not_marked_as_the_partners():
    class Declines(Hooks):
        def give_up(self, seat, why):
            return False

    seat = robot_seat(Declines(job=("PlaceCheese", 3.0), held=["cheddar_0"]))
    events, _ = tick(seat, 16.0, "shared space: in the way")
    assert [e["event"] for e in events] == ["blocked_decide", "blocked_give_up"] and seat.partner_give_up is False


def test_a_new_job_ends_the_partner_give_up():
    hooks = Hooks(job=("PlaceCheese", 3.0), held=["cheddar_0"])
    seat = robot_seat(hooks)
    tick(seat, 16.0, "shared space: in the way")
    assert seat.partner_give_up
    hooks.state["job"] = ("PlaceCheese", 40.0)
    seat.rules_step(17.0, None)
    assert seat.partner_give_up is False


def test_the_retract_relief_is_called_only_on_held_ticks_as_the_runners_call_it():
    reason = "shared space: in the way"
    seat = robot_seat(Hooks(case="give_up"), retract=RetractRelief())
    for k in range(5):
        assert seat.retract_step(0.5 * k, reason) == reason
    for k in range(5, 13):
        assert seat.retract_step(0.5 * k, None) is None
    assert seat.retract.last == 2.0 and seat.retract.held_s == 2.0
    assert seat.retract_step(6.5, reason) is None
    assert seat.retract.held_s == 6.5 and seat.retract.forced


def test_each_of_two_seats_owns_its_clocks():
    seats, _ = person_pair()
    for name in ("block_clock", "retract", "own_stall", "ladder"):
        assert getattr(seats[0], name) is not None and getattr(seats[0], name) is not getattr(seats[1], name), name
    with pytest.raises(TypeError):
        ps.two_seats([Policy(), Policy()], [None, None], [seats[0].partner, seats[1].partner], Hooks(), retract=RetractRelief())
    bare = ps.two_seats([Policy(), Policy()], [None, None], [seats[0].partner, seats[1].partner], Hooks(), own_stall=False,
                        ladder=False, talk=talk_channel.TalkChannel())  # fmt: skip
    assert bare[0].own_stall is None and bare[1].ladder is None
