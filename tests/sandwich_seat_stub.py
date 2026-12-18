"""A Person with his PersonSeat on a stub hybrid_run.Episode, as Episode.make_seats builds them (test helper)."""

from types import SimpleNamespace

from cooke.evaluation.blocked_rule import BlockClock
from cooke.runtime.talk_channel import TalkChannel


def stub_episode(hr, skills, *, t0=0.0, idle_s=5.0, wake_skill_end=True, own_stall=None, ladder=None, retract=None,
                 block_clock=None, **attributes):  # fmt: skip
    """``hr``: the hybrid_run module. Returns (episode, person): an Episode made without its scene (``__new__``) with
    one person on ``skills`` and a robot partner. ``attributes`` are set on the episode."""
    ep = hr.Episode.__new__(hr.Episode)
    ep.args = SimpleNamespace(human_only=False, human_recipe_engine=False, idle_ask_s=idle_s,
                              wake_skill_end=wake_skill_end, person_views="head", human_decisions=99,
                              human_wake_message=True, human_wake_obstruction=True, human_wake_dependency=True,
                              robot_wake_message=False, seed=0)  # fmt: skip
    ep.t0, ep.skills, ep.data = t0, skills, SimpleNamespace(time=t0)
    ep.in_call, ep.progress_wall = False, 0.0
    ep.recorder = SimpleNamespace(event=lambda *a, **k: None, tick=lambda t: 0)
    if not hasattr(skills, "execution_observation"):
        skills.execution_observation = lambda: None
    if not hasattr(skills, "human"):
        skills.human = SimpleNamespace(blocked_reason=None)
    ep.talk = TalkChannel()
    for key, value in attributes.items():
        setattr(ep, key, value)
    p = hr.Person(0, None, skills, {})
    ep.people, ep.person = [p], p
    ep.hooks = hr.SandwichHooks(ep)
    p.seat = hr.PersonSeat(
        0, hr.SeatPolicy(ep, p), skills, hr.RobotPartner(lambda: {}, [], lambda: False), ep.hooks, talk=ep.talk, t0=t0,
        schedule=hr.PeriodicAsk(idle_s, wake_skill_end), block_clock=block_clock or BlockClock(), own_stall=own_stall,
        ladder=ladder, retract=retract, max_decisions=ep.args.human_decisions,
    )  # fmt: skip
    p.seat.host = p
    ep.seat = p.seat
    return ep, p


def apply_command(ep, command, now):
    """One command of the person, applied as hybrid_run does once his model answered: ask_model's copy of the command
    with the observation's snapshot id, then PersonSeat.apply with the host's hooks. Returns (result text, accepted),
    as the host's records hold them."""
    p = ep.person
    p.pending = dict(cmd=dict(command, decision_snapshot_id="test"), now=now, result=None)
    why = ep.seat.apply(now, dict(command=command))
    return p.pending["result"], why is None


def reference_execute(self, cmd, now):
    """hybrid_run.Episode.execute as it was before the seat, word for word on a plain stub with
    the old flat attributes: the reference the ported command dispatch is compared with
    (tests/test_person_seat.py::test_periodic_schedule_is_hybrid_runs_execute). Not used by any runner."""
    import math
    import time

    from cooke.runtime.run_schedule import next_periodic

    kind = cmd.get("type")
    if kind == "inspect":
        reason = self.human_agent.request_inspection(cmd.get("task_id"))
        self.next_reason = "target_inspection"
        self.next_ask = now
        return (f"rejected: {reason}", False) if reason else ("numbered observation requested", True)
    self.stopped = False
    blocked = (
        self.protocol.clearance_blocked
        or self.skills.dependency_wait() is not None
        or bool(getattr(getattr(self.skills, "human", None), "blocked_reason", None))
    )
    self.next_reason = "idle"
    if kind == "put_down":
        why = self.skills.put_down(cmd.get("destination"))
        self.next_ask = math.inf if why is None else next_periodic(now, self.t0, self.args.idle_ask_s)
        return (
            (f"placing held ingredient temporarily on {cmd.get('destination')}", True)
            if why is None
            else (f"rejected: {why}", False)
        )
    if kind == "start_task":
        task = cmd["task_id"]
        in_call = self.in_call
        self.in_call = True
        try:
            why = self.human_agent.start(cmd)
        finally:
            self.progress_wall = time.time()
            self.in_call = in_call
        if why is None:
            self.next_ask = math.inf
            return f"started {task}", True
        self.metrics["rejected"] += 1
        self.last_result = dict(task=task, ok=False, result=f"rejected: {why}")
        self.next_ask = next_periodic(now, self.t0, self.args.idle_ask_s)
        return f"rejected: {why}", False
    if kind == "stop":
        self.stopped = True
        self.next_reason = "paused_review"
        self.next_ask = next_periodic(now, self.t0, self.args.idle_ask_s)
        return "Motion paused with grasp preserved; next decision scheduled", True
    if kind == "wait":
        wait = self.hp.wait_seconds(cmd)
        self.next_reason = "wait_elapsed"
        self.next_ask = now + max(0.0, wait)
        return f"wait {wait:g} s", True
    self.next_ask = (
        next_periodic(now, self.t0, self.args.idle_ask_s) if blocked or not self.skills.running() else math.inf
    )
    return "continue", True
