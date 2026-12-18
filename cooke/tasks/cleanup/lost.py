"""Lost objects and dead ends of a Kitchen Cleanup episode (recording only, never a score or a rule,
and never instead of another record: mutual_stall and the health flags stay as they are).

Paid Qwen H-H run (silent r1): a plate set on the dish tray sent the mustard bottle 1.06 m onto the
floor beside the table's end, where neither person's floor pick-up finds a place to stand; its job failed four times
each and was withheld, and both persons stood idle with empty hands for 235 s until the time limit. The health tool
read that as a mutual stall of two waiting persons. Nobody waited for anybody: an object was lost.

Two records make that visible, in the H-R runner and in the two-person runner alike:

- :class:`LostObjects`, episode.json ``lost_objects``: every object that left the table and worktop surfaces: its
  centre below :data:`BELOW_M` under the worktop for :data:`AFTER_S` without a hand on it (an object in a hand that
  hangs at rest, or carried during a floor pick-up, is not lost). Per object: when it went under the table height,
  where it lies, who held it last, what each actor was doing at that moment and whose touch set it moving when the
  runner knows (H-R's knock tracker); ``recovered_t`` if it came back up later. ``lost`` counts those still down at
  the end.
- :class:`DeadEnd`, episode.json ``dead_end`` (per person): stretches with empty hands, no job he can start (his last
  idle decision offered none) and work remaining. ``longest_s`` and its start ``t``.

Nothing here changes what anyone does. No MuJoCo import: the runner passes positions and names.
"""

from __future__ import annotations

BELOW_M = 0.10
AFTER_S = 2.0
ROWS = 50


class LostObjects:
    """``update(t, centres, holders, doing, mover)`` once per check (every control tick or less often):
    ``centres`` {object: xyz}, ``holders`` {object: actor} of what is in a hand now, ``doing`` {actor: what he is
    doing} or a callable returning it (any JSON value, read at the moment an object goes under), ``mover(object) ->
    actor | None`` (optional: whose touch set it moving). ``record(end_t)`` is episode.json ``lost_objects``."""

    def __init__(self, worktop_z: float, below_m: float = BELOW_M, after_s: float = AFTER_S):
        self.limit_z, self.after_s = float(worktop_z) - float(below_m), float(after_s)
        self.worktop_z = float(worktop_z)
        self.held: dict[str, tuple] = {}
        self.under: dict[str, dict] = {}
        self.rows: list[dict] = []

    def update(self, t: float, centres: dict, holders: dict | None = None, doing: dict | None = None,
               mover=None) -> list[dict]:  # fmt: skip
        """Returns the rows confirmed at this check."""
        t, holders, out = float(t), holders or {}, []
        for name, actor in holders.items():
            self.held[name] = (actor, t)
        for name, centre in centres.items():
            row = self.under.get(name)
            down = float(centre[2]) < self.limit_z and name not in holders
            if not down:
                if row is not None:
                    del self.under[name]
                    if row.get("confirmed"):
                        row["recovered_t"] = round(t, 2)
                continue
            if row is None:
                last = self.held.get(name)
                row = self.under[name] = dict(
                    object=name, t=round(t, 2), last_holder=None if last is None else last[0],
                    last_held_t=None if last is None else round(last[1], 2),
                    doing=dict((doing() if callable(doing) else doing) or {}),
                    moved_by=mover(name) if mover is not None else None)  # fmt: skip
            if not row.get("confirmed") and t - row["t"] >= self.after_s - 1e-9:
                row.update(confirmed=True, position_xyz=[round(float(x), 3) for x in centre],
                           below_worktop_m=round(self.worktop_z - float(centre[2]), 3))  # fmt: skip
                self.rows.append(row)
                out.append(row)
        return out

    def record(self, end_t: float | None = None) -> dict:
        rows = [{k: v for k, v in row.items() if k != "confirmed"} for row in self.rows]
        pending = [dict(object=row["object"], t=row["t"]) for row in self.under.values() if not row.get("confirmed")]
        return dict(
            rule=dict(below_worktop_m=round(self.worktop_z - self.limit_z, 3), after_s=self.after_s),
            lost=sum(1 for row in rows if "recovered_t" not in row),
            recovered=sum(1 for row in rows if "recovered_t" in row),
            objects=rows[:ROWS],
            under_at_end=pending,
        )


class DeadEnd:
    """One person's stretches with empty hands, no job he can start and work remaining. ``update(t, dead, why)`` per
    control tick; ``record(end_t)`` is his episode.json ``dead_end``."""

    def __init__(self):
        self.since: float | None = None
        self.why = None
        self.last: float | None = None
        self.total_s, self.count, self.longest_s, self.longest_t = 0.0, 0, 0.0, None

    def _close(self, t: float) -> None:
        if t - self.since > self.longest_s:
            self.longest_s, self.longest_t = t - self.since, self.since
        self.since = None

    def update(self, t: float, dead: bool, why=None) -> bool:
        t = float(t)
        if self.since is not None and self.last is not None:
            self.total_s += max(0.0, t - self.last)
        if dead and self.since is None:
            self.since, self.why = t, why
            self.count += 1
        elif not dead and self.since is not None:
            self._close(t)
        self.last = t
        return bool(dead)

    def record(self, end_t: float | None = None) -> dict:
        longest, at, total, open_now = self.longest_s, self.longest_t, self.total_s, self.since is not None
        if open_now:
            end = self.last if end_t is None else float(end_t)
            total += max(0.0, end - self.last)
            if end - self.since > longest:
                longest, at = end - self.since, self.since
        return dict(longest_s=round(longest, 2), t=None if at is None else round(at, 2), total_s=round(total, 2),
                    count=self.count, open_at_end=open_now, why=self.why if open_now else None)  # fmt: skip


def dead_now(executor, open_jobs, work_remains: bool) -> bool:
    """A person's dead-end test for this tick: no job running, nothing in his hands, his last idle decision offered
    no job he could start (``open_jobs`` False; None: not decided since he became idle), and work remains."""
    human = getattr(executor, "human", None)
    return bool(work_remains and getattr(executor, "current", None) is None and open_jobs is False
                and not getattr(human, "attached", None))  # fmt: skip


__all__ = ["AFTER_S", "BELOW_M", "DeadEnd", "LostObjects", "dead_now"]
