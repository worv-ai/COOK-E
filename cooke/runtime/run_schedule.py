"""Decision ordering in simulation time; speech itself consumes no time."""

import math


def next_periodic(now, origin, interval):
    """Next fixed simulation-time boundary, including after an event call."""
    return origin + (math.floor((now - origin + 1e-9) / interval) + 1) * interval


class DecisionSchedule:
    def __init__(self, order="human_first", gap_s=0.0):
        if order not in ("human_first", "robot_first", "simultaneous"):
            raise ValueError(f"unknown initial order: {order}")
        if not math.isfinite(gap_s) or gap_s < 0 or (order == "simultaneous" and gap_s != 0):
            raise ValueError("gap must be nonnegative and zero for simultaneous inputs")
        self.order, self.gap_s = order, gap_s
        self.applied = {}
        self.issued = {}

    def allows(self, actor, now):
        if self.order == "simultaneous" or len(self.applied) == 2:
            return True
        first = "human" if self.order == "human_first" else "robot"
        if actor == first:
            second = "robot" if first == "human" else "human"
            return actor not in self.applied or second in self.issued
        return first in self.applied and now + 1e-9 >= self.applied[first] + self.gap_s

    def issue(self, actor, now):
        """The actor's first request was sent; its response may apply later (charged robot timing)."""
        self.issued.setdefault(actor, now)

    def mark(self, actor, now):
        self.applied.setdefault(actor, now)
        self.issued.setdefault(actor, now)

    @property
    def simultaneous(self):
        return self.order == "simultaneous" and not self.applied


def require_human_first() -> str:
    """The evaluation's initial order (configs/benchmark/settings.yaml initial_order) for the runners that implement
    only human_first with a flag (Canape's human_ready, Fruit's HybridPerson.human_ready, Cleanup's Collab.human_ready)."""
    from cooke.runtime.run_spec import shared_settings

    order = shared_settings()["initial_order"]
    if order != "human_first":
        raise ValueError(f"initial_order {order!r}: only human_first is implemented for this task")
    return order
