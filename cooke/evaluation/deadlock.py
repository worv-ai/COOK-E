"""Mutual stall: both actors stand still while work remains (recording only, never a score).

With two model persons (the Qwen H-H condition, human/person_seat.py) each one may wait for the other: both idle,
paused or waiting, no motion progress, and the engine not done. The same can happen in H-R when the robot has no
command and no motion while the person waits for it. Per control tick the runner reports whether each actor is
stalled and whether work remains; a stretch in which BOTH are stalled with work remaining is a mutual stall.

episode.json ``mutual_stall``: ``longest_s`` and the ``stretches`` (start, end, seconds, what each was doing). The
run-health tool flags MUTUAL_STALL when a stretch is longer than
:data:`FLAG_AFTER_S`. Nothing here changes what anyone does: no wake-up, no give-up, no score.
"""

from __future__ import annotations

FLAG_AFTER_S = 30.0
LIST_FROM_S = 1.0
FLAG = "MUTUAL_STALL"


def actor_stalled(*, moving: bool, running: bool = False, paused: bool = False, waiting: bool = False,
                  finished: bool = False) -> bool:  # fmt: skip
    """Whether one actor makes no motion progress this tick: not moving, and idle (no running job), paused (the shared
    motion guard or his own stop holds him) or waiting (a wait he chose, a dependency). An actor that finished for good
    counts as stalled too: with work remaining and the other one waiting, nothing will move again."""
    if finished:
        return True
    if paused or waiting:
        return True
    return not moving and not running


def robot_stalled(*, has_command: bool, moving: bool, stopped: bool = False) -> bool:
    """H-R: the robot counts as the partner. Stalled: stopped for good, or no command in hand and no motion playing."""
    return bool(stopped) or (not has_command and not moving)


class MutualStall:
    """``update(t, stalled, work_remains, why)`` once per control tick; ``stalled`` is one bool per actor (two seats, or
    the seat and the robot). ``record(end_t)`` is episode.json ``mutual_stall``. Times are simulation seconds."""

    def __init__(self, flag_after_s: float = FLAG_AFTER_S, list_from_s: float = LIST_FROM_S, actors=("person", "robot")):
        self.flag_after_s, self.list_from_s = float(flag_after_s), float(list_from_s)
        self.actors = tuple(actors)
        self.since: float | None = None
        self.why = None
        self.last: float | None = None
        self.stalled_s = 0.0
        self.count = 0
        self.longest_s = 0.0
        self.stretches: list[dict] = []

    @property
    def stalled_for(self) -> float:
        return 0.0 if self.since is None or self.last is None else self.last - self.since

    def _close(self, t: float) -> None:
        length = t - self.since
        self.longest_s = max(self.longest_s, length)
        if length >= self.list_from_s - 1e-9:
            self.stretches.append(dict(t=round(self.since, 2), t_end=round(t, 2), s=round(length, 2), why=self.why))
        self.since, self.why = None, None

    def update(self, t: float, stalled, work_remains: bool, why=None) -> bool:
        """True while a mutual stall is going on. ``why``: what each actor was doing when the stretch began (kept with
        the stretch; any JSON value)."""
        t = float(t)
        both = bool(work_remains) and len(stalled) >= 2 and all(bool(x) for x in stalled)
        if self.since is not None and self.last is not None:
            self.stalled_s += max(0.0, t - self.last)
        if both and self.since is None:
            self.since, self.why = t, why
            self.count += 1
        elif not both and self.since is not None:
            self._close(t)
        self.last = t
        return both

    def record(self, end_t: float | None = None) -> dict:
        """episode.json ``mutual_stall``; a stretch still going at the end lasted to the end (``t_end`` None)."""
        longest, stretches, stalled_s = self.longest_s, list(self.stretches), self.stalled_s
        if self.since is not None:
            end = self.last if end_t is None else float(end_t)
            length = end - self.since
            longest = max(longest, length)
            stalled_s += max(0.0, end - self.last)
            if length >= self.list_from_s - 1e-9:
                stretches.append(dict(t=round(self.since, 2), t_end=None, s=round(length, 2), why=self.why))
        return dict(
            rule=dict(flag_after_s=self.flag_after_s, list_from_s=self.list_from_s, flag=FLAG),
            actors=list(self.actors),
            longest_s=round(longest, 2),
            stalled_s=round(stalled_s, 2),
            count=self.count,
            flag=longest > self.flag_after_s,
            stretches=stretches[-200:],
        )
