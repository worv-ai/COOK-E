"""The repeat mask of a model person (Sandwich's hybrid_run, and pair_qwen_run through it): a job that failed at once
REPEAT_FAILS times in a row with the same result is not offered for REPEAT_MASK_S of simulation time.

In one run (Sandwich, latency-free, silent, Argon), TakeToastOut was refused 79 times in 35.7-87.5 s, each
in 0.01 s, with "obstruction sauce_bowl needs a different manipulation skill" (human_recovery.SkillRecovery.inspect).
Each refusal woke the person at once and each wake was a Qwen call of about 60 s, so the episode crawled and was
stopped. One run with SqueezeSauce_ketchup refused 15 times at once and one with PlaceCheese_swiss refused twice
are the two other final Sandwich runs where it happened. Fruit has the same guard (fruit_skewer.qwen_person FAIL_GUARD,
30 s), Canape its own (collab_partner REPEATED_FAILURES 2, 20 s) and Cleanup its own (cleanup.agent MAX_FAILS 2).

Only stuck situations change: a mask needs REPEAT_FAILS identical failures that each ended within REPEAT_INSTANT_S of
their start. A success, a failure that moved (slower), or another result ends the streak. Rejected starts, waits and
talk are no executor results and leave it as it is. A job the partner ended (the blocked rule's give-up) counts neither
way. The person sees the job under blocked_tasks with the reason while it is masked.

The shared floor (each task keeps its own rule; docs/runbooks/hr-evaluation.md "A job that keeps
failing"): every task's anti-loop rule fires no later than this mask would, i.e. 2 identical failures that each ended
at once; the tasks differ in whether slow failures count and how long the job stays hidden."""

from __future__ import annotations

REPEAT_FAILS = 2
REPEAT_INSTANT_S = 0.5
REPEAT_MASK_S = 30.0
PARTNER_CAUSED = ("kept your way blocked", "shared space:")


class RepeatMask:
    """One person's streak and masked jobs."""

    def __init__(self, fails: int = REPEAT_FAILS, instant_s: float = REPEAT_INSTANT_S, mask_s: float = REPEAT_MASK_S):
        self.fails, self.instant_s, self.mask_s = fails, instant_s, mask_s
        self.streak: tuple[tuple[str, str], int] | None = None
        self.masked: dict[str, tuple[float, str]] = {}

    def note(self, row: dict, talk: bool = False) -> dict | None:
        """One executor result (a skill row: task, ok, result, t_start, t_end in simulation seconds). Returns the mask
        event when this row masks its job, else None."""
        result = str(row.get("result") or "")
        if any(mark in result for mark in PARTNER_CAUSED):
            return None
        task = row.get("task")
        start, end = row.get("t_start"), row.get("t_end")
        instant = (not row.get("ok") and task is not None and start is not None and end is not None
                   and float(end) - float(start) < self.instant_s)  # fmt: skip
        if not instant:
            self.streak = None
            return None
        key = (str(task), result)
        n = self.streak[1] + 1 if self.streak and self.streak[0] == key else 1
        self.streak = (key, n)
        if n < self.fails:
            return None
        self.streak = None
        until = float(end) + self.mask_s
        help_ = "ask the robot to change what is in the way, " if talk else ""
        reason = (f"this job failed {n} times in a row without moving ({result[:120]}); trying it again the same way "
                  f"will not work, so it is not offered for {self.mask_s:.0f} s. Choose another step, {help_}or wait")
        self.masked[str(task)] = (until, reason)
        return dict(event="repeat_mask", task=str(task), failures=n, result=result[:200], until_s=until)

    def apply(self, available: dict, now: float) -> dict:
        """``available`` (task -> "" when it can start, else why not) with each masked job's reason. Expired masks are
        dropped; a job that is not startable anyway keeps its own reason."""
        self.masked = {t: m for t, m in self.masked.items() if m[0] > now}
        if not self.masked:
            return available
        out = dict(available)
        for task, (until, reason) in self.masked.items():
            if task in out and not out[task]:
                out[task] = f"{reason} (offered again in {max(until - now, 0.0):.0f} s)"
        return out
