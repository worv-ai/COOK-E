"""Opt-in shared-space guard for the fruit person (``FRUIT_PERSON_SPACE_GUARD=1``; off by default), the pause-and-ask.

On person + Argon comm off s7 (13 hand-robot touches, 125 s): the
human performed his skills while colliding with the robot; he should ask the robot to move its hands when a hand
blocks his way, as the reference person does. The reference hybrid_run checks the person's prepared motion
against the robot's collision geometry every tick (human/shared_plate_guard.SharedSpaceGuard, 15 mm margin, held
items at their hand-relative pose); a motion that would hit pauses the person's execution clock where he is, task and
held items kept (scripted_human.update(paused=True)); the obstruction wakes his policy (schedule.human.on_obstruction)
with an ``obstruction`` block in the observation and a prompt sentence, so he may ask for space or wait; the motion
resumes by itself once the space is clear (0.5 s clear: resolved). With a robot partner he never backs away
(allow_yield=False). Here the same, on the fruit person:

- :class:`Guard` wraps his SharedSpaceGuard (used unchanged, no interaction binding) with the robot's geometry and the
  person's prepared frames (the HumanSkills.reservation_preview: now, +dt, +0.25 s and 9 samples to the end of the
  prepared segment). FruitSkills.update passes ``paused`` to the person's update.
- The automatic Yield (fruit_skewer.person_yield) is exempt: it starts in contact and moves away (his retreat drops the margin).
- :meth:`Guard.observation` is his clearance_observation (blocked, since_s, wait_s, last own line, robot replies);
  fruit_skewer.episode follows the shared blocked_rule: the Qwen person is asked in a turn after 1 s of a block (comm on or
  off), again at the idle interval or after the wait he chose, and a job paused 15 s in all is given up. The robot-still
  cue (FRUIT_PERSON_SPACE_STILL_S) is removed: no ready-made lines.
"""

from __future__ import annotations

import os

import numpy as np

ENABLED = os.environ.get("FRUIT_PERSON_SPACE_GUARD") == "1"
RESOLVE_S = 0.5
MARGIN_M = float(os.environ.get("FRUIT_PERSON_SPACE_MARGIN_M", "0.015") or 0.015)
PROMPT = ("When obstruction.blocked is true, your current task and held objects are preserved while its movement "
          "waits for physical space. Choose wait with duration_s (seconds until your next check), continue, or stop to "
          "give the blocked task up and choose other work; you may request space in your normal speech field. Use the images, elapsed wait_s, last_own_utterance and delivered "
          "partner_replies to decide whether to wait quietly or ask. If the robot is already clearing the way or your "
          "request is awaiting a reply, allow time before repeating it. A reply alone does not clear the obstruction: "
          "movement resumes when the actual space is clear, even before the next check.")  # fmt: skip
PROMPT_OBSERVED = PROMPT.replace("Use the images, elapsed wait_s,", "Use robot_observed, the images, elapsed wait_s,")
assert PROMPT_OBSERVED != PROMPT


class Guard:
    def __init__(self, skills):
        from cooke.human.shared_plate_guard import SharedSpaceGuard

        m = skills.model
        robot = [g for g in range(m.ngeom) if (m.body(int(m.geom_bodyid[g])).name or "").startswith("yam")
                 and int(m.geom_group[g]) in (0, 3)]  # fmt: skip
        self.pair_reason = None
        self.skills = skills
        self.guard = SharedSpaceGuard(m, skills.data, [skills.human], other_geoms=robot, margin=MARGIN_M,
                                      bind_interactions=False)  # fmt: skip
        self.reason: str | None = None
        self.since: float | None = None
        self.free_since: float | None = None
        self.holds: list[dict] = []
        self.my_line: dict | None = None
        self.replies: list[dict] = []
        self.robot_geoms = np.array(robot, dtype=int)
        self.retract_relief = None
        self.gap_shrinks = None
        self.given_up_cur = None
        self.forced: list[dict] = []

    def proposals(self) -> list[dict]:
        """the reservation_preview on the person's prepared frames, in his execution clock."""
        from cooke.human import scripted_human as sh

        h = self.skills.human
        t = h._clock_time if getattr(h, "_clock_time", None) is not None else float(self.skills.data.time)
        dt = float(self.skills.model.opt.timestep)
        times = [t, t + dt, t + 0.25]
        if h.frames:
            end = h.play_t0 + len(h.frames) * getattr(h, "play_dt", sh.IK_DT)
            if end > t:
                times.extend(np.linspace(t, end, 9))
        return [h.preview(float(x)) for x in sorted(set(times))]

    def check(self, now: float) -> bool:
        """True: hold the person's motion this tick. Only a running skill's moving frames are checked (not the Yield)."""
        cur = self.skills.current
        h = self.skills.human
        reason = None
        moving = cur is not None and cur["task"] != "Yield" and h.frames and not h.blocked_reason
        pair_reason = getattr(self, "pair_reason", None)
        if moving and pair_reason is not None:
            reason = pair_reason()
        elif moving:
            try:
                path = self.proposals()
                reason = self.guard.reasons([path])[0]
                if reason and hasattr(self.guard, "deepens") and not self.guard.deepens(path):
                    reason = None
                if reason and getattr(self, "retract_relief", None) is not None:
                    reason = self.retract_step(now, reason, path)
            except ValueError as exc:
                reason = None
                self.holds.append(dict(t=round(now, 2), error=str(exc)[:200]))
        if reason:
            if self.since is None:
                self.since, self.my_line, self.replies = now, None, []
                self.holds.append(dict(t=round(now, 2), reason=reason[:200], task=cur["task"]))
            self.free_since = None
        elif self.since is not None:
            self.free_since = now if self.free_since is None else self.free_since
            if now - self.free_since >= RESOLVE_S:
                self.holds[-1]["t_end"] = round(now, 2)
                self.since = self.free_since = None
        self.reason = reason
        return reason is not None

    def retract_step(self, now: float, reason: str, path) -> str | None:
        """retract_rule: the retract of a skill given up for the robot's block, or of a skill already done, with no
        fruit piece in hand (the skewer may stay held), goes on while his distance to the robot does not shrink and is
        forced after FORCE_RETRACT_S more."""
        cur, h = self.skills.current, self.skills.human
        if cur is None or any(not n.startswith("skewer_") for n in h.attached):
            return reason
        given_up = self.given_up_cur is cur
        if not given_up:
            memo = getattr(self, "retract_memo", None)
            if memo is not None and memo[0] is cur and now - memo[1] < 0.25:
                done = memo[2]
            else:
                try:
                    from cooke.tasks.fruit_skewer import skills as fs

                    done = bool(fs.check(cur["task"], self.skills.scene, cur["info"], h, dict(cur["track"]))[0])
                except Exception:  # noqa: BLE001 - an evaluation error keeps the ordinary hold
                    done = False
                self.retract_memo = (cur, now, done)
            if not done:
                return reason
        shrinks = getattr(self, "gap_shrinks", None) or self.guard.robot_gap_shrinks
        out, event = self.retract_relief.step(now, id(cur), reason, True, lambda: shrinks(path))
        if event is not None:
            self.forced.append(dict(event, task=cur["task"], after="give_up" if given_up else "task_done"))
            log = getattr(self.skills, "log", None) or print
            log(f"GR1 person: {event['reason']} ({cur['task']}): {reason[:120]}")
        return out

    def blocked_since(self) -> float | None:
        return self.since

    def observation(self, now: float, t0: float) -> dict | None:
        """His clearance_observation (None when no block is open)."""
        if self.since is None:
            return None
        return dict(blocked=self.reason is not None, since_s=round(self.since - t0, 2), wait_s=round(now - self.since, 2),
                    last_own_utterance=None if self.my_line is None else dict(text=self.my_line["text"],
                                                                             said_s=round(self.my_line["t"] - t0, 2)),
                    partner_replies=[dict(text=r["text"], t=round(r["t"], 2)) for r in self.replies[-4:]])  # fmt: skip
