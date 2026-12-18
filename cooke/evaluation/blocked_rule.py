"""One rule for a person whose motion a partner blocks, the same on every task.

- The shared motion guard pauses the person where he is, with his task and grasp kept. No automatic back-away and
  no ready-made lines: what he does next is his own decision.
- After DECIDE_AFTER_S of a pause the person's model is asked (wait, ask the partner if communication is on, or
  switch jobs). While the pause lasts it is asked again at the runner's idle-ask interval, or after the wait it chose
  when that is longer (hybrid_run, collab_partner, fruit_skewer.episode, cleanup_collab); with communication on a
  partner's line can wake him as at any other time.
- A job whose pauses add up to GIVE_UP_AFTER_S is given up: the person puts down what he holds (his own choice of
  place in H+R, the first offered place for the State Engine person) and picks another job. With two people he may
  take the given-up job up again once the way is clear (RetryWhenClear), not after a fixed wait.
- Only objects a partner holds block a job; nearness is the motion guard's business.
- Every run records how long the person was paused, in episode.json ``human_blocked``. Recording only: it never
  changes a score.

The person's own thinking time stays free (``run_spec`` human_inference=freeze); a slow robot answer is a real cost.
"""
from __future__ import annotations

DECIDE_AFTER_S = 1.0
GIVE_UP_AFTER_S = 15.0
ROBOT_STOPPED_NOTE = (
    "The robot has stopped for the rest of the episode: it no longer moves, picks up or answers. "
    "Do not wait for it; finish the task yourself, clearing anything it left."
)


def robot_stopped(observed: dict | None, stopped: bool) -> dict:
    """``robot_observed`` with the stop notice added once the robot has stopped for good (unchanged before)."""
    out = dict(observed or {})
    if stopped:
        out.update(active=False, note=ROBOT_STOPPED_NOTE)
    return out


class BlockClock:
    """One person's pauses by a partner (the robot in H+R, the other person in H-H), per control tick.

    ``update(t, paused, job)`` returns ``"decide"`` on the tick a pause reaches DECIDE_AFTER_S (once per pause),
    ``"give_up"`` on the tick the job's paused time reaches GIVE_UP_AFTER_S (once per job), else None. ``job`` is any
    hashable key of the running job (None: no job; nothing is given up then). Pauses are timed in simulation seconds.
    """

    def __init__(self, decide_after_s: float = DECIDE_AFTER_S, give_up_after_s: float = GIVE_UP_AFTER_S):
        self.decide_after_s, self.give_up_after_s = float(decide_after_s), float(give_up_after_s)
        self.since = None
        self.since_job = None
        self.last = None
        self.decided = False
        self.job, self.job_s, self.job_given_up = None, 0.0, False
        self.paused_s, self.pauses, self.longest_s = 0.0, 0, 0.0
        self.decisions, self.give_ups = 0, 0
        self.events: list[dict] = []

    @property
    def paused_for(self) -> float:
        return 0.0 if self.since is None or self.last is None else self.last - self.since

    def update(self, t: float, paused: bool, job=None, reason: str | None = None) -> str | None:
        t = float(t)
        dt = 0.0 if self.last is None else max(0.0, t - self.last)
        was_paused = self.since is not None
        self.last = t
        if job != self.job:
            self.job, self.job_s, self.job_given_up = job, 0.0, False
        if not paused:
            if was_paused:
                self.longest_s = max(self.longest_s, t - self.since)
                self.events.append(dict(t=round(self.since, 2), t_end=round(t, 2), job=_name(self.since_job)))
            self.since, self.decided = None, False
            return None
        if not was_paused:
            self.since, self.since_job, self.decided = t, job, False
            self.pauses += 1
        else:
            self.paused_s += dt
            if job is not None:
                self.job_s += dt
        if job is not None and not self.job_given_up and self.job_s >= self.give_up_after_s:
            self.job_given_up = True
            self.give_ups += 1
            self.events.append(dict(t=round(t, 2), give_up=_name(job), held_s=round(self.job_s, 2), reason=reason))
            return "give_up"
        if not self.decided and t - self.since >= self.decide_after_s:
            self.decided = True
            self.decisions += 1
            return "decide"
        return None

    def record(self, end_t: float | None = None, by: str = "robot") -> dict:
        """episode.json ``human_blocked``: total paused seconds, pauses, the longest, decisions asked, jobs given up."""
        paused_s, longest = self.paused_s, self.longest_s
        events = list(self.events)
        if self.since is not None and end_t is not None:
            longest = max(longest, float(end_t) - self.since)
            events.append(dict(t=round(self.since, 2), t_end=None, job=_name(self.since_job)))
        return dict(
            by=by,
            paused_s=round(paused_s, 2),
            pauses=self.pauses,
            longest_s=round(longest, 2),
            decisions=self.decisions,
            give_ups=self.give_ups,
            rule=dict(decide_after_s=self.decide_after_s, give_up_after_s=self.give_up_after_s),
            events=events[-200:],
        )


RETRY_CLEAR_M = 0.05
RETRY_CLEAR_S = 1.0


class RetryWhenClear:
    """One person's given-up jobs that wait for the way to clear (H-H). ``hold(task, path, t)`` at the give-up;
    ``update(t, clear, partner_idle)`` every tick, ``clear(path) -> bool`` the guard's test of a held path, returns the
    tasks released this tick; ``waiting(task)`` while held. Every hold and release is in ``events``."""

    def __init__(self, clear_s: float = RETRY_CLEAR_S):
        self.clear_s = float(clear_s)
        self.held: dict = {}
        self.events: list[dict] = []

    def hold(self, task: str, path, t: float) -> None:
        self.held[task] = dict(path=list(path or []), t=float(t), since=None)
        self.events.append(dict(t=round(float(t), 2), held=task))

    def waiting(self, task: str) -> bool:
        return task in self.held

    def update(self, t: float, clear, partner_idle: bool) -> list[str]:
        out = []
        for task, h in list(self.held.items()):
            ok = bool(partner_idle) or not h["path"] or bool(clear(h["path"]))
            if not ok:
                h["since"] = None
                continue
            h["since"] = float(t) if h["since"] is None else h["since"]
            if float(t) - h["since"] >= self.clear_s - 1e-9:
                del self.held[task]
                out.append(task)
                self.events.append(dict(t=round(float(t), 2), released=task, waited_s=round(float(t) - h["t"], 2),
                                        why="partner idle" if partner_idle else "path clear"))  # fmt: skip
        return out


def _name(job):
    if job is None:
        return None
    return job[0] if isinstance(job, tuple) and job else str(job)
