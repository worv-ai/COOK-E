"""The own-stall exit of the H+R person (Qwen human): a way out when his own job stalls with an item in his hand.

In paid H+R runs of Sandwich and Fruit Skewer the person
held an item, its job failed or waited for the person's own reason (an unreachable hand pose at the toaster slot, no
clear serving lane, an unreachable fruit piece), nothing else could start while he held it, and nothing ended that:
he waited until the episode's time limit (70-310 s). The one- and two-human references (scripted human) never reach
this state.

The rule: when the person has held an item for :data:`STALL_S` simulation seconds with no motion progress, no
executable job and no pause the robot's body causes, the runner takes the task's exit once: a put-down of the item at
a reachable free spot (a walk back to his place is allowed), or a retry of the job from a fresh stance or plan. Normal
decisions then resume. The clock restarts after an exit, so a scene that changes nothing gets another try after
another :data:`STALL_S`.

Why 15 s: it is the patience the shared blocked rule gives a pause the robot causes (blocked_rule.GIVE_UP_AFTER_S), so
an own stall and a robot stall are given the same time; at the 5 s idle-ask interval the person's model has had two or
three decisions of its own to choose a put-down first; the executor's automatic recoveries (two standing-pose plans,
the recovery budget's realignments) finish within a few seconds; and it is short against the stalls it exits.

Kept apart from the blocked rule on purpose: this clock never feeds blocked_rule.BlockClock nor episode.json
``human_blocked`` (the blocked-by-robot metric). It is recorded under its own key (``human_own_stall``), its events
are named ``own_stall_exit`` and its reasons start with :data:`REASON_PREFIX`.

Off unless a runner turns it on: only the H+R runners with the model person enable it (hybrid_run.Episode for
Sandwich, fruit_skewer.episode.run for Fruit Skewer, two_human/pair_run with the Canape collaboration through
tasks/canape/own_stall). The one-/two-human references never use it.

The hold ladder (:class:`HoldLadder`, Sandwich): the exit above can fail for good. Argon r3 seed
206: its put-down spot passed the reach preview but the lay-flat move failed ("the wrist ends 6.1 degrees from the
commanded orientation") and each exit chose the same spot again, 4 times, 75 s stuck. Opus r4 seed 209: no spot
was reachable at all (exit "none" 8 times), 123 s stuck. The ladder is keyed on the held items only (a new job or a
retried move does not restart it) and counts only the seconds the person is stalled holding them. It ends the hold
when the exit has failed (stalled again :data:`FAILED_EXIT_S` after an exit) or at the latest after
:data:`RELEASE_AFTER_S` stalled seconds: the runner's adapter opens the hand where it is and lets the item drop on
what is below, with no reach to plan (``release_held``), so the hands are free for the next job. A run whose exit
works is unchanged. Recorded as ``human_own_stall.release`` and timeline events ``own_stall_release``.

A runner (task) adapts the ladder with three things: the held items, whether he is stalled for his own reason (the
same test as the clock above), and a release that opens the hand where it is. A count of finished jobs restarts the
ladder after real progress. See :func:`ladder_step`.
"""

from __future__ import annotations

STALL_S = 15.0
REASON_PREFIX = "own stall: "
FAILED_EXIT_S = 5.0
RELEASE_AFTER_S = 40.0


def reason(text: str) -> str:
    """The distinct reason string of an own-stall exit."""
    return text if text.startswith(REASON_PREFIX) else REASON_PREFIX + text


class OwnStallClock:
    """``update(t, stalled, key)`` returns True on the tick ``stalled`` has held for ``stall_s`` simulation seconds
    without a break and with the same ``key`` (the held items and the job), then restarts. Separate from BlockClock."""

    hold_fire = False

    def __init__(self, stall_s: float = STALL_S):
        self.stall_s = float(stall_s)
        self.since: float | None = None
        self.key = None
        self.stalled_s = 0.0
        self.last: float | None = None
        self.events: list[dict] = []

    def update(self, t: float, stalled: bool, key=None) -> bool:
        t = float(t)
        if stalled and self.since is not None and self.last is not None:
            self.stalled_s += max(0.0, t - self.last)
        self.last = t
        if not stalled:
            self.since, self.key = None, None
            return False
        if self.since is None or key != self.key:
            self.since, self.key = t, key
            return False
        if t - self.since >= self.stall_s - 1e-9:
            if self.hold_fire:
                return False
            self.since = t
            return True
        return False

    def note(self, t: float, **event) -> dict:
        row = dict(t=round(float(t), 2), **event)
        self.events.append(row)
        return row

    def record(self) -> dict:
        """episode.json ``human_own_stall``: recording only, never a score and never part of ``human_blocked``."""
        exits = [e for e in self.events if e.get("action") not in (None, "none")]
        return dict(
            rule=dict(stall_s=self.stall_s, reason_prefix=REASON_PREFIX),
            stalled_s=round(self.stalled_s, 2),
            exits=len(exits),
            attempts=len(self.events),
            events=list(self.events),
        )


class HoldLadder:
    """When to end a stalled hold: ``update(t, held, stalled, progress)`` returns ``"failed_exit"`` or ``"deadline"`` on
    the tick the next rung must act, else None. ``exited(t)`` tells it an exit (or a rung) just acted, including one
    that did nothing; every action is followed by a FAILED_EXIT_S cooldown. ``held``: the held item names; a change
    (or an empty hand) restarts it, and so does a change of ``progress`` (the runner's count of finished jobs). Only
    stalled seconds count. ``exits_before_release``: own-stall exits needed before a failed exit counts (Fruit: 2, its
    first exit may be a serve retry). Separate from BlockClock and from OwnStallClock: it feeds neither."""

    def __init__(self, release_after_s: float = RELEASE_AFTER_S, failed_exit_s: float = FAILED_EXIT_S,
                 exits_before_release: int = 1):  # fmt: skip
        self.release_after_s = float(release_after_s)
        self.failed_exit_s = float(failed_exit_s)
        self.exits_before_release = int(exits_before_release)
        self.held: tuple = ()
        self.progress = None
        self.last: float | None = None
        self.events: list[dict] = []
        self._restart((), None)

    def _restart(self, held, progress):
        self.held, self.progress = held, progress
        self.stuck_s, self.run_since, self.exit_t, self.exits, self.rung = 0.0, None, None, 0, 0

    def exited(self, t: float) -> None:
        self.exit_t = float(t)
        self.exits += 1

    def acted(self, t: float) -> None:
        """A ladder rung acted (not an own-stall exit): only the cooldown restarts."""
        self.exit_t = float(t)

    def update(self, t: float, held, stalled: bool, progress=None) -> str | None:
        t = float(t)
        held = tuple(sorted(held or ()))
        if held != self.held or progress != self.progress:
            self._restart(held, progress)
            self.last = t
        if not held:
            self.last = t
            return None
        if stalled:
            if self.run_since is None:
                self.run_since = t
            elif self.last is not None:
                self.stuck_s += max(0.0, t - self.last)
        else:
            self.run_since = None
        self.last = t
        if not stalled:
            return None
        if self.exit_t is not None and t - max(self.run_since, self.exit_t) < self.failed_exit_s - 1e-9:
            return None
        if self.stuck_s >= self.release_after_s - 1e-9:
            return "deadline"
        if self.exit_t is not None and self.exits >= self.exits_before_release:
            return "failed_exit"
        return None

    def note(self, t: float, **event) -> dict:
        row = dict(t=round(float(t), 2), stuck_s=round(self.stuck_s, 2), **event)
        self.events.append(row)
        return row

    def record(self) -> dict:
        """episode.json ``human_own_stall.release``: recording only, never a score and never part of human_blocked."""
        done = [e for e in self.events if e.get("action") == "release"]
        return dict(
            rule=dict(release_after_s=self.release_after_s, failed_exit_s=self.failed_exit_s,
                      exits_before_release=self.exits_before_release),  # fmt: skip
            releases=len(done),
            attempts=len(self.events),
            events=list(self.events),
        )


def ladder_step(ladder: HoldLadder, t: float, held, stalled: bool, rungs, progress=None) -> dict | None:
    """One tick of the hold ladder for a runner. ``rungs``: the task adapter's ordered ``[(name, fn)]``, each
    ``fn(reason) -> None | refusal``; the LAST must be the release (open the hand where it is, no reach to plan). A
    plain callable is a release alone. A failed exit takes the next rung; the deadline goes straight to the release; a
    refused rung moves on (the release is retried after the cooldown). Returns the recorded event when a rung acted
    this tick, else None."""
    if callable(rungs):
        rungs = [("release", rungs)]
    why = ladder.update(t, held, stalled, progress)
    if why is None:
        return None
    k = len(rungs) - 1 if why == "deadline" else min(ladder.rung, len(rungs) - 1)
    items, skipped = list(ladder.held), []
    while True:
        name, fn = rungs[k]
        last = k == len(rungs) - 1
        text = reason(
            f"held {', '.join(items)} stalled for {ladder.stuck_s:.0f} s"
            + (" after an exit that did not free the hand" if why == "failed_exit" else "")
            + (": the hand opens where it is" if last else f": {name}")
        )
        refused = fn(text)
        ladder.rung = k + 1
        if refused is None or last:
            break
        skipped.append(dict(rung=name, refused=refused))
        k += 1
    event = ladder.note(t, held=items, why=why, rung=name, reason=text, action=name if refused is None else "none",
                        detail=refused, skipped=skipped)  # fmt: skip
    ladder.acted(t)
    return event
