"""A Canapé model person on stubs, for the tests of canape/collab_person.py: a real CollabPerson with a real PersonSeat
(human/person_seat.py), a host and a runner on plain attributes; no MuJoCo, no model call."""

from __future__ import annotations

import io
from types import SimpleNamespace

from scripts.run.canape import collab_person as cps
from cooke.human import person_seat as ps
from cooke.runtime import talk_channel


class Runner:
    """What pair_run does for the person (pair_run.SeatRunner), recorded. ``refuse``: {command type: why}."""

    def __init__(self, refuse=None):
        self.refuse, self.calls = dict(refuse or {}), []

    def _command(self, kind, *args):
        self.calls.append((kind, *args))
        return self.refuse.get(kind)

    def observation(self):
        return dict(
            sim_time_s=0.0,
            running_skill=None,
            partner_messages=["pair_run's own"],
            human_engine=dict(available_tasks=[]),
        )

    def images(self):
        return []

    def decided(self, answer):
        self.calls.append(("decided", answer))

    def start(self, cmd):
        return self._command("start_task", cmd.get("task_id"))

    def put_down(self, cmd):
        return self._command("put_down", cmd.get("destination"))

    def stop(self, cmd, answer):
        return self._command("stop", answer.get("intent"))

    def wait(self, cmd):
        return self._command("wait", cmd.get("duration_s"))

    def inspect(self, cmd):
        return self._command("inspect", cmd.get("task_id"))

    def give_up(self, task, held_s, held, why):
        self.calls.append(("give_up", task, held_s, held, why))

    def event(self, **kw):
        self.calls.append(("event", kw))

    def record(self, name, **row):
        self.calls.append(("record", name, row))

    def partner_only(self):
        return True

    def gap_shrinks(self, path, geoms=None):
        self.calls.append(("gap_shrinks", geoms))
        return True


def host(*, dialogue=False, idle_s=5.0, decisions=200, t0=0.0, time=None, seats=1, partner_noun="robot", talk=None,
         timeline=None, **settings):  # fmt: skip
    """What a CollabPerson reads of its CollabPartner."""
    if talk is None:
        talk = talk_channel.TalkChannel(active=dialogue)
    return SimpleNamespace(
        settings=dict(human_decisions=decisions, human_idle_s=idle_s, **settings),
        resolved=dict(dialogue_enabled=dialogue, benchmark_setting="shared"), talk=talk, usage=None, out=None,
        model=None, data=SimpleNamespace(time=t0 if time is None else time), script={}, seed=0, t0=t0,
        timeline=io.StringIO() if timeline is None else timeline, task_doc=None, recipe_text="two canapes.",
        human_meters=[SimpleNamespace(refused=0) for _ in range(seats)], human_ready=False, partner_noun=partner_noun,
    )  # fmt: skip


def executor(attached=(), current=None, label="person"):
    runner = SimpleNamespace(attached={name: ("r", None, None) for name in attached}, blocked_reason=None,
                             failed=None, frames=[], phase_name="")  # fmt: skip
    return SimpleNamespace(human=runner, current=current, results=[], pnp_replay=None, pending_pnp_fallback=None,
                           engine=SimpleNamespace(state={}), scene=SimpleNamespace(actor_label=label),
                           put_down_offer=lambda walk=False: None)  # fmt: skip


def person(owner=None, index=0, seats=1, *, attached=(), refuse=None, partner=None, asked=1, **options):
    """A person with his seat. ``asked``: decisions already made (0: the first one is still due)."""
    owner = owner if owner is not None else host(seats=seats, **options)
    p = cps.CollabPerson(owner, index, seats)
    p.qwen = SimpleNamespace(turns=[])
    partner = partner or ps.RobotPartner(lambda: dict(hands={}, holding={}), blocker="the robot's arm")
    p.make_seat(None, executor(attached), partner, Runner(refuse))
    p.seat.asked = asked
    return p


def answer(p, t, command, message=None, obs=None, **fields):
    """One decision at episode time ``t``, as pair_run and decide_together carry it out: the seat applies the answer at
    the world time, then the person's own bookkeeping. Returns why the command was refused (None: accepted)."""
    p.obs = dict(obs or {})
    p.answer = dict(command=command, partner_message=message, **fields)
    p.data.time = t + p.t0
    why = p.seat.apply(t + p.t0, p.answer)
    p.applied(t, why)
    return why
