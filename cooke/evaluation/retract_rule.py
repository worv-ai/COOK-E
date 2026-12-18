"""The retract after a block give-up, with a robot partner (Sandwich and Fruit H+R only).

Final runs (Canape 2/80 lost ~100 s; Sandwich and Fruit cases too): the robot's arm within the shared-space clearance
froze the person, the blocked rule gave the job up after 15 s, but the empty-hand withdrawal after it was judged by the
same guard and its no-deeper exception (SharedSpaceGuard.deepens: hold if ANY close part pair comes 1 mm closer) on one
fixed path, so he stayed frozen until the time limit.

The waiting protocol is unchanged (freeze within the clearance, decide after 1 s, give up after 15 s, every held second
in the robot BlockClock / ``human_blocked``). Only the retract changes: the empty-hand withdrawal after a give-up, or a
retract whose task is already satisfied.

- A step is allowed when the overall minimum human-robot distance along it does not decrease
  (SharedSpaceGuard.robot_gap_shrinks), instead of "any pair 1 mm closer". A block by another person keeps the strict
  rule; the planned path's own table clearance is unchanged.
- Still held after :data:`FORCE_RETRACT_S` more, the retract is forced along its path, ignoring the robot guard for the
  rest of that retract, with the event reason :data:`FORCED_REASON`; then he goes on normally.

Off unless a runner turns it on: hybrid_run.Episode (Sandwich, model person, robot partner), fruit_skewer.episode.run
(Fruit, model person) and pair_run with the Canape collaboration partner (Canape H+R). The one- and
two-human references never import it. It is the robot's blocking, so it is apart from the own-stall exit
(evaluation/own_stall.py, the person's own reasons, a held item).
"""

from __future__ import annotations

FORCE_RETRACT_S = 5.0
FORCED_REASON = "forced retract after block give-up"
ROBOT_HOLD_CAP_S = 19.0
MAX_TICK_GAP_S = 0.5


def in_retract(runner, current, engine=None) -> str | None:
    """Which retract the person is in with empty hands: "give_up" (the blocked rule gave the job up: pair_run's
    abandon_task / hybrid_run's give_up_job mark the reach failure ``given_up``), "task_satisfied" (the job's task is
    already done), else None (an ordinary motion: the waiting protocol alone)."""
    if current is None or getattr(runner, "attached", None):
        return None
    failure = getattr(runner, "reach_failure", None)
    if getattr(runner, "failed", None) is not None and isinstance(failure, dict) and failure.get("kind") == "given_up":
        return "give_up"
    evaluate = getattr(engine, "task_evaluation", None)
    if evaluate is None:
        return None
    try:
        info = current.get("recipe_info", current["info"])
        return "task_satisfied" if evaluate(current["task"], info, scope="live").satisfied is True else None
    except Exception:  # noqa: BLE001 - an evaluation error keeps the ordinary hold
        return None


class RetractRelief:
    """Per tick, for a person in a retract (``key``: that retract's execution). ``step(t, key, reason, robot_only,
    shrinks)`` returns (the hold reason to apply, an event dict when the retract is forced this tick).
    ``shrinks()`` is evaluated only when needed: True if the retract path brings the person closer to the robot.

    ``partner_kind`` (human/person_seat.py): "robot" (the default; every H+R runner, unchanged) keeps the strict
    rule whenever another person is among the blockers (``robot_only`` False). "person" is the Qwen H-H condition,
    where the partner IS the other person and is treated as the robot is: the block relaxes and is
    forced the same way, so ``robot_only`` is not consulted and ``shrinks`` must measure the gap to that person's body
    (SharedSpaceGuard.robot_gap_shrinks(..., geoms=partner.geoms()); its default tests ``other_geoms``, empty with no
    robot, and would relax every step)."""

    def __init__(self, force_after_s: float = FORCE_RETRACT_S, partner_kind: str = "robot",
                 hold_cap_s: float | None = None, held_time_only: bool = False):  # fmt: skip
        if partner_kind not in ("robot", "person"):
            raise ValueError(f"partner_kind must be robot or person, not {partner_kind!r}")
        self.force_after_s = float(force_after_s)
        self.partner_kind = partner_kind
        self.hold_cap_s = None if hold_cap_s is None else float(hold_cap_s)
        self.held_time_only = bool(held_time_only)
        self.key = None
        self.held_s = 0.0
        self.last: float | None = None
        self.forced = False
        self.relaxed_ticks = 0
        self.events: list[dict] = []

    def step(self, t: float, key, reason: str | None, robot_only: bool, shrinks,
             hold_s: float | None = None) -> tuple[str | None, dict | None]:  # fmt: skip
        t = float(t)
        dt = 0.0 if self.last is None else max(0.0, t - self.last)
        self.last = t
        if key != self.key:
            self.key, self.held_s, self.forced = key, 0.0, False
            if self.held_time_only:
                dt = 0.0
        if self.held_time_only and dt > MAX_TICK_GAP_S:
            dt = 0.0
        if not reason:
            return reason, None
        if not robot_only and self.partner_kind != "person":
            return reason, None
        if self.forced:
            return None, None
        if not shrinks():
            self.relaxed_ticks += 1
            return None, None
        self.held_s += dt
        capped = self.hold_cap_s is not None and hold_s is not None and hold_s >= self.hold_cap_s - 1e-9
        if self.held_s >= self.force_after_s - 1e-9 or capped:
            self.forced = True
            event = dict(t=round(t, 2), event="forced_retract", reason=FORCED_REASON, held_s=round(self.held_s, 2),
                         guard=reason[:200])  # fmt: skip
            if capped and self.held_s < self.force_after_s - 1e-9:
                event["hold_cap_s"], event["hold_s"] = self.hold_cap_s, round(float(hold_s), 2)
            self.events.append(event)
            return None, event
        return reason, None

    def record(self) -> dict:
        """episode.json ``human_forced_retracts`` (recording only; the held seconds stay in ``human_blocked``)."""
        out = dict(rule=dict(force_after_s=self.force_after_s, reason=FORCED_REASON), forced=len(self.events),
                   relaxed_ticks=self.relaxed_ticks, events=list(self.events))  # fmt: skip
        if self.partner_kind != "robot":
            out["rule"]["partner_kind"] = self.partner_kind
        if self.hold_cap_s is not None:
            out["rule"]["hold_cap_s"] = self.hold_cap_s
        if self.held_time_only:
            out["rule"]["held_time_only"] = True
        return out
