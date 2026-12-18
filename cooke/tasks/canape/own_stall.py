"""Canapé's adapter of the H+R own-stall exit and hold ladder (evaluation/own_stall.py): the model person only.

Turned on for the Canapé collaboration (CANAPE_COLLAB=1: the model person of canape/collab_person.py, with the robot or,
in the Qwen H-H condition, with the other model person) and nowhere else: it is the stall hook of his seat
(human/person_seat.py). The one- and two-human references (the State Engine person) never import this module, so
they run exactly as before. A separate clock: it never feeds pair_run's block_clocks nor episode.json ``human_blocked``.

Stalled (the same test as Sandwich's hybrid_run.own_stall_state): he holds a piece, his job plays no motion (blocked or
failed by his own executor, or stopped by his own stop command), and the robot's body is not what pauses him. Not
stalled: the shared-space guard holds him (``pause_reason``), his block or failure text is a shared-space one, a
pick-and-place replay owns the hand, or a move is playing. Canapé's timed holds last at most 3 s, far below STALL_S.

The exit (OwnStallClock, STALL_S): Canapé's OWN held-piece options and no generic free spot: the first destination
of ``put_down_offer`` (canape_skills.held_offer: a canape that admits the piece now, else its source bowl or dish as
PutDownHeld, else a free table spot on his side as PutAside), started with ``put_down`` (canape_skills.held_put_down),
the same route as the person's own put_down command. The Canapé person works from one stance; ``walk=True`` is passed
for the shared interface and changes nothing here.

The hold ladder (HoldLadder), when the exit did not free the hand:
1. ``put_down_next``: the next offered destination not yet started while he holds these pieces;
2. ``release``: the hand opens where it is (:func:`held_release`), with no reach to plan.
A robot give-up (pair_run's "... kept the shared space occupied") never takes a ladder rung: that is the robot's
blocking. Holding with no job at all counts for the ladder, as on Sandwich.

Per control tick only attributes are read; the offer (plans, State Engine checks) is computed on a tick a clock fires.
"""

from __future__ import annotations

import uuid

from cooke.evaluation.own_stall import HoldLadder, OwnStallClock, ladder_step
from cooke.evaluation.own_stall import reason as stall_reason

SHARED_SPACE = "shared space:"
ROBOT_GIVE_UP = "kept the shared space occupied"
RELEASE_TASK = "PutAside"
RUNG_NEXT, RUNG_RELEASE = "put_down_next", "release"
NO_OFFER = "no put-down destination is offered for the held piece"
RELEASE_NOTE = "hold ended: the hand opened where it was (own stall); replan from the new scene"


def robot_caused(runner, pause_reason) -> bool:
    """The robot's body is what holds him: the guard's pause, or a block / failure with the guard's reason."""
    if pause_reason:
        return True
    return any(str(text or "").startswith(SHARED_SPACE) for text in (runner.blocked_reason, runner.failed))


def stalled_state(skills, pause_reason):
    """(stalled, key, why) for the own-stall clock; attribute reads only (called every control tick)."""
    runner, cur = skills.human, skills.current
    if cur is None or not runner.attached or robot_caused(runner, pause_reason):
        return False, None, None
    if skills.pnp_replay is not None or skills.pending_pnp_fallback is not None:
        return False, None, None
    if runner.frames and not runner.blocked_reason:
        return False, None, None
    why = runner.blocked_reason or runner.failed or f"no motion in {getattr(runner, 'phase_name', '') or 'your job'}"
    return True, (cur.get("execution_id"), tuple(sorted(runner.attached))), str(why)


def ladder_stalled(skills, pause_reason) -> bool:
    """The hold ladder's stalled test: the clock's, plus holding with no job at all; never after a robot give-up."""
    runner = skills.human
    if ROBOT_GIVE_UP in str(runner.failed or ""):
        return False
    if stalled_state(skills, pause_reason)[0]:
        return True
    return bool(
        runner.attached
        and skills.current is None
        and not runner.frames
        and not robot_caused(runner, pause_reason)
        and skills.pnp_replay is None
        and skills.pending_pnp_fallback is None
    )


def clear_motion_guards(h) -> None:
    """What HumanMotionController.begin() clears for a new skill and reset_motion_constraints() does not. A queue set
    directly (held_put_down, held_release) keeps them: a stale HeldSlicePath descent guard of the failed placement
    would judge the release and the empty hand's withdrawal."""
    h.placement_path_guard = None
    h.slice_descent_guard = None
    h.carried_path = None
    h.wrist_rotation = {"l": None, "r": None}
    h.extra_rot = {"l": None, "r": None}
    h.reach_rotation = {}
    h.carried_turn = {}
    h.reach_progress = 1.0


def held_release(executor, reason):
    """The hold ladder's last rung for Canapé: open the hand where it is, with no reach to plan, and let the held
    piece drop on what is below. As HumanTaskExecutor.release_held (Sandwich) with Canapé's needs: the job becomes
    Canapé's own PutAside BEFORE anything is detached (pair_run's release assist reads the active task and must not
    snap a dropped piece onto the failed job's canape), the placement guards are cleared, and a final call detaches
    whatever a grip-open frame left in the hand, even when that frame was refused. None, or why it cannot release."""
    from cooke.human import human_skills as sk

    h = executor.human
    if not h.attached:
        return "the hands are empty"
    if executor.pnp_replay is not None:
        return "an original pick-and-place replay owns the hand"
    items = sorted(h.attached)
    previous = executor.current
    side = h.attached[items[0]][0]

    def let_go(item):
        def step(hh):
            hh.release_checks.pop(item, None)
            return sk.grip(lambda _hh: hh.attached[item][0] if item in hh.attached else side, 1.0)(hh)

        return step

    def detach_rest(hh):
        for item in list(hh.attached):
            held_side = hh.attached[item][0]
            hh.release_checks.pop(item, None)
            hh._detach(item)
            if hh.body.held.get(held_side) == item:
                hh.body.held[held_side] = None
            hh._enable_contacts(held_side, item)

    def replan(hh):
        if executor.current is not None and executor.current.get("info") is info:
            info["superseded"] = RELEASE_NOTE

    phases = [
        dict(kind="steps", name="let go where the hand is", steps=[let_go(i) for i in items], optional=True),
        dict(kind="call", name="nothing left in the hand", fn=detach_rest),
        dict(kind="hold", name="let it settle", activity="wait", until=lambda hh: False, timeout=1.0),
        dict(kind="call", name="replan from the new scene", fn=replan),
    ]
    h.sync_pose()
    h.reset_motion_constraints()
    clear_motion_guards(h)
    h.step_toward, h.precise_motion = False, True
    now = float(executor.data.time)
    interrupted = {}
    if previous is not None:
        previous_info = previous.get("recipe_info", previous["info"])
        interrupted = dict(
            interrupted_task=previous_info.get("interrupted_task", previous["task"]),
            interrupted_execution_id=previous_info.get("interrupted_execution_id", previous.get("execution_id")),
            interrupted_executor=previous_info.get(
                "interrupted_executor", previous.get("executor", "dedicated_recipe_skill")
            ),
        )
        executor.results.append(
            dict(task=previous["task"], ok=False, status="interrupted", task_satisfied=False,
                 result="Hold ended: the hand opened where it was (own stall); remaining work is replanned",
                 execution_id=previous.get("execution_id"), attempt_id=previous.get("attempt_id"),
                 item=previous_info.get("item"), t_start=previous["t_start"], t_end=now,
                 replacement_task=RELEASE_TASK, forced_release=True)  # fmt: skip
        )
    h.queue, h.frames, h.events = phases, [], []
    h.failed = h.blocked_reason = h.recovery_error = h.skill_recovery = None
    h.release_checks.clear()
    h.tries, h.state, h.next_ask = 0, "idle", executor.execution_time
    h._execution_paused = False
    h.allowed = set(items)
    info = dict(item=items[0], items=items, on="table",
                placement_xy=[float(v) for v in executor.scene.centre(items[0])[:2]], recovery=True,
                forced_release=True, reason=str(reason), **interrupted)  # fmt: skip
    executor.current = dict(task=RELEASE_TASK, info=info, t_start=now, execution_id=uuid.uuid4().hex,
                            attempt_id=uuid.uuid4().hex, track=dict(max_tilt_deg=0.0))  # fmt: skip
    info.update(execution_id=executor.current["execution_id"], attempt_id=executor.current["attempt_id"])
    return None


class CanapeHoldExit:
    """One model person's own-stall exit and hold ladder in the Canapé collaboration: the stall hook of his seat
    (human/person_seat.py; canape/collab_person.CanapeSeatHooks calls :meth:`state`, :meth:`text`, :meth:`exit`,
    :meth:`rungs`, :meth:`progress` and :meth:`ladder_event` from PersonSeat.stall_step). ``clock`` and ``ladder`` are
    the seat's own (``seat.own_stall``, ``seat.ladder``). :meth:`step` is the same tick without a seat.
    ``record`` is episode.json ``human_own_stall`` (the same shape as Sandwich's and Fruit's)."""

    def __init__(self, clock: OwnStallClock | None = None, ladder: HoldLadder | None = None):
        self.clock = clock if clock is not None else OwnStallClock()
        self.ladder = ladder if ladder is not None else HoldLadder()
        self.hold = None
        self.tried: list[str] = []
        self.longest_s = 0.0
        self._since = None
        self._started: dict = {}

    def _put_down(self, skills, repeat: bool):
        """Start the next offered destination. ``repeat``: when every offered one was already started in this hold,
        the first is taken again (the exit); otherwise that is a refusal (the ladder's rung). (action, detail)."""
        offer = skills.put_down_offer(walk=True)
        offered = list((offer or {}).get("destinations") or [])
        if not offered:
            return "none", NO_OFFER
        offered.sort(key=lambda p: p["on"] not in ("source", "table"))
        fresh = [p for p in offered if p["on"] not in self.tried]
        if not fresh and not repeat:
            return "none", "every offered destination was already started in this hold: " + ", ".join(
                str(p["on"]) for p in offered
            )
        refusals = []
        for dest in fresh or offered[:1]:
            try:
                refused = skills.put_down(dest["on"], walk=True)
            except (ValueError, KeyError, RuntimeError) as exc:
                refused = f"{type(exc).__name__}: {exc}"
            if refused is None:
                self.tried.append(dest["on"])
                detail = dict(on=dest["on"], task=(skills.current or {}).get("task"), role=dest.get("role"),
                              xy=dest.get("xy"))  # fmt: skip
                if refusals:
                    detail["refused"] = refusals
                return "put_down", detail
            refusals.append(dict(on=dest["on"], refused=str(refused)))
        return "none", dict(refused=refusals)

    def held(self, skills) -> list[str]:
        return sorted(skills.human.attached)

    def progress(self, skills):
        """His count of finished jobs while he holds something (restarts the ladder and ``tried``)."""
        return sum(1 for r in skills.results if r.get("ok")) if skills.human.attached else None

    def state(self, t: float, skills, pause_reason):
        """(stalled, key, why) of this control tick for the own-stall clock; first call of the tick: a new hold
        forgets the destinations tried, and the longest stalled stretch is kept."""
        t = float(t)
        hold = (tuple(self.held(skills)), self.progress(skills))
        if hold != self.hold:
            self.hold, self.tried = hold, []
        stalled, key, why = stalled_state(skills, pause_reason)
        if stalled:
            self._since = t if self._since is None else self._since
            self.longest_s = max(self.longest_s, t - self._since)
        else:
            self._since = None
        return stalled, key, why

    def text(self, skills, why) -> str:
        held = ", ".join(self.held(skills))
        return f"held {held} for {self.clock.stall_s:g} s in {skills.current['task']} with no executable job ({why})"

    def exit(self, skills):
        """The exit after STALL_S: (action, detail)."""
        return self._put_down(skills, repeat=True)

    def rungs(self, skills):
        """The hold ladder's rungs for this tick: the next offered destination, then the release."""
        self._started = {}

        def put_down_next(_text):
            action, detail = self._put_down(skills, repeat=False)
            if action == "none":
                return detail
            self._started.update(detail)
            return None

        return [(RUNG_NEXT, put_down_next), (RUNG_RELEASE, lambda text: held_release(skills, text))]

    def ladder_event(self, event: dict) -> dict:
        """A ladder event of this tick with what its put_down_next rung started as its detail."""
        if self._started and event.get("action") == RUNG_NEXT:
            event["detail"] = dict(self._started)
        return event

    def step(self, t: float, skills, pause_reason) -> list[tuple[str, dict]]:
        """One control tick. Returns the events to record: ("own_stall_exit" | "own_stall_release", row)."""
        t = float(t)
        held, progress = self.held(skills), self.progress(skills)
        stalled, key, why = self.state(t, skills, pause_reason)
        out = []
        if self.clock.update(t, stalled, key):
            task = skills.current["task"]
            text = stall_reason(self.text(skills, why))
            action, detail = self.exit(skills)
            out.append(("own_stall_exit", self.clock.note(t, task=task, held=held, reason=text, action=action,
                                                          detail=detail)))  # fmt: skip
            self.ladder.exited(t)
        event = ladder_step(self.ladder, t, held, ladder_stalled(skills, pause_reason), self.rungs(skills), progress)
        if event is not None:
            out.append(("own_stall_release", self.ladder_event(event)))
        return out

    def record(self) -> dict:
        """episode.json ``human_own_stall``: recording only, never a score and never part of ``human_blocked``."""
        out = self.clock.record()
        out["longest_stalled_s"] = round(self.longest_s, 2)
        out["release"] = self.ladder.record()
        return out
