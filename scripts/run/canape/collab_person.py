"""The model person of the Canapé collaboration, on the person seat (cooke/human/person_seat.py).

Before the seat, collab_partner.CollabPartner held the person and the robot together. The person half is here: one
:class:`CollabPerson` per model person, each with ONE :class:`~cooke.human.person_seat.PersonSeat`
that owns what were singletons (the talk cursor, the ask time, the block clock, the retract relief, the own-stall
clock and the hold ladder). The host (CollabPartner) keeps what the persons share (settings, the talk channel, usage,
the State Engine feeds of the human recovery tasks) and, in H-R, the robot.

- H-R (CANAPE_COLLAB=1, one person, the YAM robot): one seat with a RobotPartner. Behaviour is what it was before the
  seat (the free rehearsal episode is identical).
- Qwen H-H (``pair-qwen``: CANAPE_COLLAB_PARTNER=person, two persons, no robot): two seats, each the same person with a
  PersonPartner of the other; the same rules toward each other as toward the robot.

pair_run stays the runner: it asks :meth:`CollabPerson.due`, lets ``person_seat.decide_together`` observe, decide and
apply, and calls the seat's rule steps where its loop had them (retract_step, then block_step and stall_step).
"""

from __future__ import annotations

import json
import math
import os
import re
from types import SimpleNamespace

from cooke.human import person_seat as ps
from cooke.evaluation.blocked_rule import DECIDE_AFTER_S as OBSTRUCTION_WAKE_S  # noqa: F401
from cooke.tasks.canape import own_stall as cos

SHARED_SPACE = cos.SHARED_SPACE
SEAT_SEED_STEP = 1000
MESSAGE_WAKE_GAP_S = 1.0


PROBE_START_ENV = "HRC_CHECK_PAIR_START"
PROBE_START_NOTE = (
    "HRC_CHECK_PAIR_START=same: both stand-in persons are offered their tasks lowest canape number first, so both "
    "want the same plate from the start"
)


def probe_same_start() -> bool:
    """A free check of the rules between two persons (HRC_CHECK_*: never set in a scored run, episode.sbatch clears
    it; stand-ins only): both persons' offers are listed lowest canape number first. The stand-in takes the first
    offer, so both go for the same plate from the start instead of each starting on his own side."""
    from scripts.run.canape import collab_partner as cp

    return cp.REHEARSAL and os.environ.get(PROBE_START_ENV) == "same"


def _canape_number(task: str) -> int:
    found = re.search(r"canape_(\d+)", str(task))
    return int(found.group(1)) if found else 10**6


def seat_state(state: dict, own_label: str, partner_label: str) -> dict:
    """The State Engine's state as one person of the pair reads it. The engine names the two bodies "person" and
    "person:other" whoever reads; each person sees what he holds himself under "person" (his label with the robot) and
    what the other one holds under the partner's name of his turn text (as "robot" is with the robot). Only the
    holders and the "held:<who>:<hand>" places carry a body's name. A copy: the engine's own state is not touched."""

    def name(label):
        return "person" if label == own_label else partner_label

    out = dict(state)
    holders = state.get("holders")
    if isinstance(holders, dict):
        out["holders"] = {item: [name(who[0]), *who[1:]] if isinstance(who, (list, tuple)) and who else who
                          for item, who in holders.items()}  # fmt: skip
    where = state.get("where")
    if isinstance(where, dict):

        def place(text):
            if isinstance(text, str) and text.startswith("held:") and text.count(":") >= 2:
                label, _, hand = text[len("held:") :].rpartition(":")
                return f"held:{name(label)}:{hand}"
            return text

        out["where"] = {item: place(text) for item, text in where.items()}
    return out


def seat_seed(seed: int, index: int) -> int:
    """The sampling seed of the model person in seat ``index``. Not seed + seat: the grid's seeds are consecutive, so
    the second person of one run would sample on the first person's seed of the next."""
    return int(seed) + SEAT_SEED_STEP * int(index)


HAND_NAMES = {"l": "left", "r": "right"}

HH_WORDING = (
    ("do not ask it to do task work; you may ask it to move out of your way. Track the jobs it announces in",
     "do not ask them to do task work; you may ask them to move out of your way. Track the jobs they announce in"),
    ("Distinguish the partner describing its own work", "Distinguish the partner describing their own work"),
    ("so never assign work to it.", "so never assign work to them."),
    ("or empty gripper does not establish clearance.", "or empty hand does not establish clearance."),
    ("from its delivered messages and images, with robot_observed describing its current visible motion.",
     "from their delivered messages and images, with robot_observed describing their current visible motion."),
    ("through evidence of its involvement.", "through evidence of their involvement."),
    ("A robot with empty\ngrippers", "A robot with empty\nhands"),
    ("shows the robot changed its work,", "shows the robot changed their work,"),
    ("is not its job;", "is not their job;"),
    ("through repeated robot\n  recovery attempts.", "through the robot's repeated\n  recovery attempts."),
    ('"Could you move your grippers away', '"Could you move your hands away'),
    ("or assigned robot tasks.", "or tasks assigned to the robot."),
    ("Do not force or assume robot compliance.", "Do not force or assume the robot's compliance."),
    ("even when no robot arm physically blocks you.", "even when no arm of the robot physically blocks you."),
    ("claim a task finished from its reply.", "claim a task finished from their reply."),
    ("Do not tell it which object to use", "Do not tell them which object to use"),
    ("do not choose between options it offers for its own actions", "do not choose between options they offer for their own actions"),
    ("unless it asks.", "unless they ask."),
    ("only the fact it asked for;", "only the fact they asked for;"),
    ("ask it only to move out of your way,", "ask them only to move out of your way,"),
)  # fmt: skip
HH_TALK_ONLY = frozenset(range(len(HH_WORDING) - 5, len(HH_WORDING)))
HH_TURN_WORDING = (
    HH_WORDING[0],
    ("temporary yielding or empty grippers.", "temporary yielding or empty hands."),
    (
        "the robot has not announced or started is not its job.",
        "the robot has not announced or started is not their job.",
    ),
)


HH_CARD_SIDES = (
    "Seen from the robot, plate 1 is on the robot's left (the person's right), plate 2 is in the middle and plate 3 is "
    "on the robot's right (the person's left).",
    (
        "Seen from the robot, plate 1 is on the robot's left (your right), plate 2 is in the middle and plate 3 is "
        "on the robot's right (your left).",
        "Plate 1 is on your left (the robot's right), plate 2 is in the middle and plate 3 is on your right (the "
        "robot's left).",
    ),
)


def hh_wording(prompt: str, partner_noun: str, actor_label: str, dialogue: bool = True, seat: int = 0) -> str:
    """The finished H-R prompt for a person whose partner is the other person. Every pair must be found: a prompt
    edit that moves one of these sentences fails here instead of leaving "ask it" in the H-H text. ``seat``: where he
    stands (0: the H-R person's side; 1: across the table), for the card's sentence on the plates' sides."""
    from cooke.human.human_policy import partner_wording

    for k, (robot_text, person_text) in enumerate(HH_WORDING):
        if robot_text not in prompt:
            if k in HH_TALK_ONLY and not dialogue:
                continue
            raise ValueError(f"H-H wording: the H-R prompt no longer has {robot_text!r}")
        prompt = prompt.replace(robot_text, person_text)
    robot_side, by_seat = HH_CARD_SIDES
    if robot_side in prompt:
        prompt = prompt.replace(robot_side, by_seat[seat])
    elif "Seen from the robot" in prompt or "the robot's left" in prompt:
        raise ValueError("H-H wording: the recipe card names the robot's side in a sentence this port does not know")
    return partner_wording(prompt, partner_noun, actor_label)


def hh_turn_wording(text: str, partner_noun: str, actor_label: str) -> str:
    """One turn's text (QwenHuman.user_text, noun already reworded) with the partner's pronouns and body words turned.
    Only these whole static sentences are matched; the JSON records and quoted speech of the turn stay as they are."""
    from cooke.human.human_policy import partner_wording

    for robot_text, person_text in HH_TURN_WORDING:
        text = text.replace(partner_wording(robot_text, partner_noun, actor_label),
                            partner_wording(person_text, partner_noun, actor_label))  # fmt: skip
    return text


class RehearsalHumanClient:
    """HRC_REHEARSAL: human_policy.RehearsalClient (the first available task, a line now and then) with the chat
    fields this runner sets on its client; no model call."""

    def __init__(self, language: bool):
        from cooke.human import human_policy as hp

        self.client = hp.RehearsalClient(language)
        self.chat = SimpleNamespace(meter=None, cache=None, model="stand-in (rehearsal)", max_tokens=600)

    def __call__(self, body):
        return dict(self.client(body), model="stand-in (rehearsal)")


SPEECH_OBJECT_EXAMPLES = (
    "For example, say 'the salmon canape on plate 1' instead of 'salmon_canape_1', and 'the cracker I am holding' "
    "instead of 'your_cracker_3' when those descriptions are supported. "
)


def canape_human_class():
    """QwenHuman that reads the Canapé engine's names as plain names (observation.CanapeNames): its observation,
    skill catalogue and task ids in the model's names, its command mapped back to the engine's before it runs. The
    record of each decision (input.json, user_text.txt, response.json) is in the model's names; the timeline and the
    episode keep the engine's."""
    from cooke.human import human_policy as hp
    from cooke.tasks.canape.observation import CanapeNames

    class CanapeQwenHuman(hp.QwenHuman):
        names = CanapeNames()

        def decide(self, observation, images, engine_command=None):
            out = super().decide(self.names.model(observation), images, engine_command)
            for key in ("command", "requested_command"):
                if isinstance(out.get(key), dict):
                    out[key] = self.names.engine(out[key])
            return out

    return CanapeQwenHuman


def held_transfer_rule():
    """Canapé's own command check, inside QwenHuman's one-repair loop (the wait limit is QwenHuman's, every task)."""

    def check(command, observation):
        blocked = observation.get("blocked_skill")
        offers = (observation.get("put_down_available") or {}).get("destinations") or []
        if blocked and offers and command["type"] in ("continue", "wait"):
            raise ValueError(
                f"{blocked.get('task')} failed ({blocked.get('reason')}) and you still hold the piece; continue or "
                f"wait cannot change that. Use put_down with one of {[o['on'] for o in offers]}, or stop"
            )

    return check


def recovery_diagnosis(canape, task_doc=None):
    """Human-only bottom-up diagnosis; remove covers top-down before repairing the root."""
    from cooke.tasks.canape.rules import recovery_members, surplus_layer_root

    out = {}
    for place, row in canape.get("slots", {}).items():
        base, members = row.get("base"), recovery_members(canape, place, row)
        if not base:
            continue
        base_clutter = base in canape.get("plate_clutter", {}).get(row.get("plate"), [])
        base_bad = base_clutter or base in canape.get("plate_crowding", {}).get(row.get("plate"), [])
        access_blockers = set(canape.get("recovery_blocking_layers", {}).get(place, [])) & set(members)
        surplus = surplus_layer_root(task_doc, place, row, members) if task_doc else None
        stack = [base, *members]
        bad = {base} if base_bad else set(canape.get("layer_misaligned", {}).get(place, [])) | access_blockers
        if surplus and not base_bad:
            bad.add(surplus)
        root = next((n for n in stack if n in bad), None)
        if root is None:
            continue
        covers = list(reversed(stack[stack.index(root) + 1 :]))
        out[place] = dict(
            root_item=root,
            root_layer=stack.index(root),
            reason=(
                "base_crowding_or_overlap"
                if base_bad
                else (
                    "excess_recipe_layers"
                    if root == surplus
                    else "blocks_other_recovery" if root in access_blockers else "layer_misaligned"
                )
            ),
            remove_above_top_first=covers,
            remove_root_too=root in access_blockers or root == surplus or base_clutter,
            next_task=(
                f"TakeOffLayer_{place}"
                if covers or root in access_blockers or root == surplus
                else (
                    f"ClearPlate_{row.get('plate')}"
                    if base_clutter
                    else f"ShiftBase_{place}" if base_bad else f"RealignLayer_{place}"
                )
            ),
            note="Re-observe after each removal. Use only currently available tasks; "
            "do not realign upper layers before the root is repaired.",
        )
    owners = {
        n: place
        for place, row in canape.get("slots", {}).items()
        for n in [row.get("base"), *row.get("members", [])]
        if n
    }
    for place, diagnosis in out.items():
        obstacles = canape.get("clutter_on_canape", {}).get(place, [])
        if not obstacles or not diagnosis["next_task"].startswith("RealignLayer_"):
            continue
        dependencies = sorted({owners[n] for n in obstacles if owners.get(n) not in (None, place)})
        diagnosis.update(
            blocked_by_items=list(obstacles),
            repair_other_canapes_first=dependencies,
            deferred_task=diagnosis["next_task"],
            next_task=None,
            note="Do not realign this top while another piece obstructs its stack. "
            "Repair the obstructing stack top-down first; choose only an available task.",
        )
    return out


class CanapeAsk(ps.IdleDelayAsk):
    """Canapé's ask schedule on the seat: person_seat.IdleDelayAsk's rule, read the way pair_run's loop applies it.

    - ``seat.next_ask`` counts from the episode start (pair_run's ``t``; CollabPartner.next_ask before the seat). The
      seat passes world time (``data.time``, the clock of the talk channel and the rule steps); every method here
      stores ``t - seat.t0`` and :meth:`CollabPerson.due` asks with the episode time, so every comparison is the one
      pair_run made (same floats).
    - The guard hold and the blocked held transfer are the person's state once the answer was applied (an accepted
      put_down has already replaced the blocked transfer); the wait is the command's own ``duration_s``.
    - A rule never moves the ask time by itself: under the guard he is asked through PersonSeat.due after
      DECIDE_AFTER_S once his own ask time has come, and an own-stall exit that started nothing changes nothing.
    """

    def after_command(self, seat, t, kind, ok, *, wait_s=0.0, busy=False, blocked=False, **_):
        person = seat.hooks.person
        super().after_command(seat, t - seat.t0, kind, ok, wait_s=wait_s,
                              guard_paused=person.human_paused_since is not None, blocked=person.blocked is not None)  # fmt: skip

    def skill_ended(self, seat, t):
        seat.next_ask = t - seat.t0

    def held_until_done(self, seat, t, reason):
        seat.next_ask = t - seat.t0

    def woken(self, seat, t, reason):
        return None


def held_put_down(runner, cur) -> bool:
    """Canapé H+R: the put-down of a held piece to the person's own side takes the retract's rule too. The blocked rule
    never gives a held put-down up, so with the robot's arm parked in its way the person stood holding the piece (Argon
    latency-aware silent seed 0: a cracker, 88-128 s, held up to 19.9 s at a time between his own
    redirects). It goes on while it comes no closer to the robot and is forced after FORCE_RETRACT_S more; its clock
    is keyed by the held piece (relief_clock), because his put_down redirects replan it every few seconds.

    Only a put-down to the person's own side: back to the piece's own source (PutDownHeld on
    "source": the bowl or dish it came from), or onto a free table spot on the person's half (PutAside on "table",
    :func:`person_side`; a robot piece taken off a canape has no source there: Astra latency-free silent seed 1
    held cheese_r_2 for 54 s). A put-down onto a serving plate, a canape or the robot's side keeps the strict
    shared-space rule and is never forced into the robot's space."""
    if cur is None or not runner.attached:
        return False
    info = cur.get("recipe_info") or cur.get("info") or {}
    if cur.get("task") == "PutDownHeld":
        return info.get("on") == "source"
    if cur.get("task") == "PutAside":
        return info.get("on") == "table" and person_side(info.get("placement_xy"))
    return False


def person_side(xy) -> bool:
    """A table spot on the person's half: inside canape_skills' ClearPlate spot band (CLEAR_X, |y| <= CLEAR_Y), between
    the person's edge and his own dish rows, short of the serving plates in the middle."""
    from cooke.tasks.canape.skills import CLEAR_X, CLEAR_Y

    if xy is None or len(xy) < 2:
        return False
    x, y = float(xy[0]), float(xy[1])
    return CLEAR_X[0] - 1e-6 <= x <= CLEAR_X[1] + 1e-6 and abs(y) <= CLEAR_Y + 1e-6


def after_task_withdraw(runner, cur) -> bool:
    """Canapé H+R: an empty-hand motion still playing after its task ended (no current task) takes the retract's rule
    too. Argon latency-free silent seed 1: RealignLayer_canape_8 ended at 149.72 s and its withdrawal was
    held by the robot's right gripper from 150.22 s to the cap (76.8 s); with no task there was no give-up and
    in_retract needs a current task, so nothing ended the hold. Any empty-hand motion with no task counts (the
    withdrawal, a relaxation, stand_clear's step back)."""
    return cur is None and not runner.attached and bool(getattr(runner, "frames", None))


def relief_clock(case, runner, key):
    """The RetractRelief key of one retract: the held piece for a held put-down (redirects keep it), the motion's start
    for an after-task withdrawal, else the task's execution."""
    if case == "held_put_down":
        return ("held", tuple(sorted(runner.attached)))
    if case == "after_task":
        return ("withdraw", round(float(getattr(runner, "play_t0", 0.0)), 4))
    return key


class CanapeSeatHooks(ps.SeatHooks):
    """Canapé's task adapter of one seat. ``person``: the CollabPerson; ``runner``: what pair_run does for this person
    (its observation, the start / put_down / stop / wait / inspect of a command, the give-up, its event log and
    recorder, the guard's gap test). Everything here is what pair_run's loop and CollabPartner did before the seat."""

    def __init__(self, person, runner=None):
        self.person, self.runner = person, runner
        self._held = None
        self._retract_memo = None
        self._retract_key = None

    def busy(self, seat) -> bool:
        return not self.person.in_idle

    def blocked(self, seat) -> bool:
        """A failed transfer that still holds its piece (he is asked although busy). pair_run looked at it only when
        the idle person was not already due; there a block whose piece is gone (parked or released) ends."""
        person = self.person
        t = person.asking
        if t is not None and not (person.in_idle and (seat.message_wakes(t) or t >= seat.next_ask)):
            if person.blocked is not None and not person.executor.human.attached:
                person.blocked = None
        return person.blocked is not None

    def task_observation(self, seat, obs: dict) -> dict:
        return self.person.observation(self.runner.observation(), obs)

    def images(self, seat) -> list:
        return self.runner.images()

    def put_down_offer(self, seat):
        return self.person.executor.put_down_offer()

    def start(self, seat, command):
        return self.runner.start(command)

    def put_down(self, seat, command):
        error = self.runner.put_down(command)
        if not error:
            self.person.blocked = None
        return error

    def stop(self, seat, command):
        self.runner.stop(command, self.person.answer)
        return None

    def wait_seconds(self, seat, command) -> float:
        return float(command.get("duration_s") or 0)

    def wait(self, seat, seconds):
        self.runner.wait(self.person.answer["command"])
        return None

    def inspect(self, seat, command):
        self.runner.inspect(command)
        return None

    def speech(self, seat, answer, accepted):
        return self.person.speech(answer)

    def job(self, seat):
        skills = self.person.executor
        key = (skills.current["task"], skills.current["t_start"]) if skills.current else None
        h = skills.human
        frozen = (getattr(h, "state", None) == "blocked" and not getattr(h, "frames", None)
                  and str(h.failed).startswith("shared space:"))
        if (h.failed is not None and not h.attached and not frozen) or (key and key[0] == "PutDownHeld"):
            key = None
        return key

    def held_by_partner(self, seat, pause_reason):
        self._held = pause_reason or self.person.executor.human.blocked_reason
        return bool(self._held), self._held

    def give_up_text(self, seat, reason) -> str:
        who = seat.partner.blocker_text()
        return f"gave up after {seat.block_clock.job_s:.0f} s held: {who} kept the shared space occupied"

    def give_up(self, seat, why):
        self.runner.give_up(self.job(seat)[0], round(seat.block_clock.job_s, 1), self._held, why)

    def retract_case(self, seat):
        from cooke.evaluation.retract_rule import in_retract

        if not str(seat.pause_reason).startswith(SHARED_SPACE):
            return None
        person = self.person
        skills, now = person.executor, float(person.data.time)
        current = skills.current
        key = (current.get("execution_id") or id(current)) if current is not None else None
        memo = self._retract_memo
        if memo is not None and memo[0] == key and now - memo[1] < 0.25:
            case = memo[2]
        else:
            case = in_retract(skills.human, current, skills.engine) if current is not None else None
            if case is None and seat.partner.kind == "robot":
                if held_put_down(skills.human, current):
                    case = "held_put_down"
                elif after_task_withdraw(skills.human, current):
                    case = "after_task"
            self._retract_memo = (key, now, case)
        self._retract_key = relief_clock(case, skills.human, key)
        return case if skills.pnp_replay is None else None

    def held_clock_reset(self, seat) -> None:
        """Per control tick (CollabPartner.guard_state): once the held piece is down, a later held put-down of the
        same piece starts its own clock."""
        relief = seat.retract
        if relief is not None and str(relief.key).startswith("('held'") and not self.person.executor.human.attached:
            relief.key = None

    def retract_key(self, seat):
        return self._retract_key

    def partner_only(self, seat) -> bool:
        return self.runner.partner_only()

    def gap_shrinks(self, seat, path) -> bool:
        return self.runner.gap_shrinks(path, seat.partner.geoms() if seat.partner.kind == "person" else None)

    def stall_state(self, seat, pause_reason):
        person = self.person
        return person.hold_exit.state(float(person.data.time) - seat.t0, person.executor, pause_reason)

    def stall_text(self, seat, why) -> str:
        return self.person.hold_exit.text(self.person.executor, why)

    def stall_exit(self, seat, text, why):
        return self.person.hold_exit.exit(self.person.executor)

    def held(self, seat):
        return self.person.hold_exit.held(self.person.executor)

    def stall_task(self, seat):
        return (self.person.executor.current or {}).get("task")

    def ladder_stalled(self, seat, pause_reason) -> bool:
        return cos.ladder_stalled(self.person.executor, pause_reason)

    def rungs(self, seat):
        return self.person.hold_exit.rungs(self.person.executor)

    def progress(self, seat):
        return self.person.hold_exit.progress(self.person.executor)

    def event(self, seat, event: dict) -> None:
        name = event.get("event")
        if name == "forced_retract":
            cap = {k: event[k] for k in ("hold_cap_s", "hold_s") if k in event}
            self.runner.event(forced_retract=event["task"] or "withdraw", after=event["after"], reason=event["reason"],
                              held_s=event["held_s"], guard=event["guard"], **cap)  # fmt: skip
        elif name in ("own_stall_exit", "own_stall_release"):
            if name == "own_stall_release":
                self.person.hold_exit.ladder_event(event)
                if seat.ladder is not None and seat.ladder.events:
                    self.person.hold_exit.ladder_event(seat.ladder.events[-1])
            row = {k: v for k, v in event.items() if k not in ("event", "seat")}
            self.runner.event(
                **{name: row["action"]}, held=row.get("held"), reason=row["reason"], detail=row.get("detail")
            )
            self.runner.record(name, **row)
            self.person.own_stall(name, row)


class SeatPolicy:
    """The seat's policy: the task's HumanAgent (QwenHuman behind it, unchanged), with the person's budget stop, and
    the answer and its observation kept for the hooks and the timeline row."""

    def __init__(self, person, agent, runner):
        self.person, self.agent, self.runner = person, agent, runner

    def decide(self, obs, images):
        person = self.person
        person.obs = obs
        try:
            answer = self.agent.decide(obs, images)
        except Exception as exc:  # noqa: BLE001
            if not person.budget_exception(exc):
                raise
            answer = dict(command=dict(type="wait", duration_s=5), error="episode budget reached")
        person.answer = answer
        self.runner.decided(answer)
        return answer


class CollabPerson:
    """One model person of the Canapé collaboration (module docstring). ``host``: the CollabPartner he belongs to."""

    def __init__(self, host, index: int = 0, seats: int = 1):
        self.host, self.index, self.seats = host, int(index), int(seats)
        self.settings, self.resolved, self.talk, self.usage = host.settings, host.resolved, host.talk, host.usage
        self.out, self.model, self.data, self.script = host.out, host.model, host.data, host.script
        self.seed = seat_seed(host.seed, self.index)
        self.run_seed = int(host.seed)
        self.t0, self.timeline, self.task_doc = host.t0, host.timeline, host.task_doc
        self.meter = host.human_meters[self.index]
        from cooke.runtime import talk_channel

        self.label = talk_channel.seat_label(self.index, self.seats)
        self.folder = "human" if self.seats == 1 else f"human_{self.index}"
        self.qwen = None
        self.seat = None
        self.executor = None
        self.hold_exit = None
        self.human_k = 0
        self.last_grid = None
        self.blocked = None
        self.blocked_events = []
        self.job_watch = ps.JobWatch()
        self.human_idle_wait_since = None
        self.human_paused_since = None
        self.human_pause_reason = None
        self.human_busy = False
        self.in_idle = False
        self.asking = None
        self.obs, self.answer, self.rejection = None, None, None
        self.reason = None

    @property
    def partner_noun(self) -> str:
        return self.host.partner_noun

    def human_card(self) -> str:
        """The recipe card, in the H-R words; with another person as the partner the finished prompt is reworded
        (hh_wording: "the other person received exactly the same recipe", "You can talk with the other person.")."""
        if self.resolved["benchmark_setting"] == "shared":
            return (
                "Shared recipe (both partners receive exactly this specification):\n"
                + self.host.recipe_text
                + (
                    "\nYou can talk with the robot."
                    if self.resolved["dialogue_enabled"]
                    else "\nCommunication is disabled."
                )
            )
        return (
            "Recipe (known to you; the robot was told only the three menu names and counts):\n"
            + self.host.recipe_text
            + "\nYou can talk with the robot."
        )

    def model_names(self):
        """The plain names this person reads (observation.CanapeNames): his own set "your", the other set by his
        partner ("robot", or "other_person" for a second person). No task doc (stand-ins): the engine's names."""
        from cooke.human.human_policy import partner_bare
        from cooke.tasks.canape.observation import CanapeNames

        if not self.task_doc:
            return CanapeNames()
        sets = self.task_doc.get("actor_sets") or {"person": "h", "robot": "r"}
        own = sets.get("person", "h") if self.index == 0 else sets.get("person:other", "r")
        other = next((letter for letter in sorted(set(sets.values())) if letter != own), "r")
        dishes = []
        if self.model is not None:
            from cooke.tasks.canape.skills import dishes as scene_dishes

            dishes = scene_dishes(self.model)
        partner = partner_bare(self.partner_noun).replace(" ", "_")
        return CanapeNames(self.task_doc, dishes, {own: "your", other: partner})

    def make_human(self, catalogue: dict):
        from scripts.run.canape import collab_partner as cp
        from cooke.evaluation import job_order
        from cooke.runtime.run_spec import prompt_profile
        from cooke.human import human_policy as hp

        with_person = self.partner_noun != hp.PARTNER_NOUN
        (self.out / f"human_{self.index}").mkdir(exist_ok=True)
        client = (
            RehearsalHumanClient(self.settings["setting"] != "shared")
            if cp.REHEARSAL or cp.HUMAN_STANDIN
            else hp.OpenRouterClient(
                self.settings["human_model"],
                "candidates",
                list(catalogue),
                0,
                reasoning=self.settings["human_reasoning"],
                sampling=self.settings["human_sampling"],
                provider=self.settings["human_provider"],
                send_seed=self.settings["human_send_seed"],
            )
        )
        client.chat.meter = self.meter
        client.chat.cache = "cache_control"
        workspace = (self.script.get("person") or {}).get("workspace")
        wording = dict(partner_noun=self.partner_noun, actor_label=self.label) if with_person else {}
        names = self.model_names()
        q = canape_human_class()(
            self.out / self.folder,
            "candidates",
            catalogue,
            self.human_card(),
            None,
            self.settings["human_model"],
            client=client,
            views="grid",
            seed=self.seed,
            max_new_tokens=self.settings["human_max_tokens"],
            sampling=self.settings["human_sampling"],
            workspace=workspace,
            robot_timing=self.settings["robot_timing"],
            job_order=job_order.for_run("canape", self.run_seed),
            **wording,
        )
        q.command_validator = held_transfer_rule()
        q.names = names
        q.tasks = list(names.model(q.tasks))
        q.prompt = hp.system_prompt(
            "candidates",
            names.model(catalogue),
            self.human_card(),
            "grid",
            workspace,
            public_task=True,
            task_family="canape",
            robot_timing=self.settings["robot_timing"],
            interface=dict(speech_object_examples=SPEECH_OBJECT_EXAMPLES),
        )
        prompt, goal, sources = prompt_profile(cp.PROMPTS / "human.yaml", q.prompt)
        if goal is not None:
            raise ValueError("The human recipe comes from recipe.md")
        from cooke.evaluation.human_rules import with_no_assign

        prompt = with_no_assign(prompt, self.resolved["dialogue_enabled"], sources)
        if not self.resolved["dialogue_enabled"]:
            prompt += (
                "\nCommunication is disabled. Both partners know the full recipe. Choose physical actions "
                "from the current execution state: available_tasks is for new start_task commands; "
                "continue/wait/stop control your existing motion and put_down uses offered destinations. "
                "Set partner_message to null. Coordinate using visible partner activity."
            )
        if with_person:
            prompt = hh_wording(prompt, self.partner_noun, self.label, self.resolved["dialogue_enabled"], self.index)
            turn_text, noun, label = q.user_text, self.partner_noun, self.label
            q.user_text = lambda observation: hh_turn_wording(turn_text(observation), noun, label)
        q.prompt = prompt
        q.dialogue_enabled = self.resolved["dialogue_enabled"]
        q.usage_log = self.usage
        (q.out / "static_prompt.txt").write_text(prompt)
        self.qwen, self.human_sources = q, sources
        return q

    def budget_exception(self, exc) -> bool:
        """A human request refused by the human budget ends the run as a budget stop, not an error."""
        from cooke.agents.openrouter_provider import SpendCapReached

        return isinstance(exc, SpendCapReached) and bool(self.meter.refused)

    def make_seat(self, agent, executor, partner, runner, *, block_clock=None, t0=None):
        """His seat: the task's HumanAgent as the policy, pair_run's executor, the partner he sees, Canapé's hooks and
        ask schedule, and his own clocks (``block_clock``: pair_run's, so episode.json ``human_blocked`` is its)."""
        from cooke.evaluation.own_stall import HoldLadder, OwnStallClock
        from cooke.evaluation.retract_rule import RetractRelief

        self.executor = executor
        hooks = CanapeSeatHooks(self, runner)
        self.seat = ps.PersonSeat(
            self.index, SeatPolicy(self, agent, runner), executor, partner, hooks, seats=self.seats, talk=self.talk,
            t0=self.t0 if t0 is None else t0, schedule=CanapeAsk(self.settings["human_idle_s"]),
            block_clock=block_clock,
            retract=RetractRelief(partner_kind=partner.kind, held_time_only=partner.kind == "robot"),
            own_stall=OwnStallClock(),
            ladder=HoldLadder(), wake_message=True, wake_obstruction=True, time_digits=2,
            message_wake_gap_s=MESSAGE_WAKE_GAP_S if partner.kind == "person" else 0.0,
        )  # fmt: skip
        self.seat.next_ask = -math.inf
        self.hold_exit = cos.CanapeHoldExit(self.seat.own_stall, self.seat.ladder)
        return self.seat

    def capped(self) -> bool:
        return self.qwen is None or len(self.qwen.turns) >= self.settings["human_decisions"]

    def finished(self) -> bool:
        """He will not act again: his decisions are used up and no task of his runs, or his budget refused a call."""
        return bool(self.meter.refused) or (self.qwen is not None and self.capped() and not self.human_busy)

    def due(self, t: float, in_idle: bool, offered: bool | None = None):
        """Why he is asked at episode time ``t`` (pair_run's decision tick), or None. ``in_idle``: he is in pair_run's
        idle list. As before the seat: an idle person when a partner line is new or his ask time has come; a busy one
        on a partner line, with a blocked held transfer, or held by the guard for DECIDE_AFTER_S, once his ask time
        has come."""
        self.reason = None
        if self.capped():
            return None
        seat, paused = self.seat, self.human_paused_since
        paused_s = float(self.data.time) - float(paused) if paused is not None else 0.0
        if seat.asked == 0 and not in_idle:
            seat.hear()
            if paused is not None and paused_s >= seat.block_clock.decide_after_s:
                self.reason = "obstruction"
            else:
                self.reason = "partner_message" if seat.message_wakes(t) else None
            return self.reason
        self.in_idle, self.asking = bool(in_idle), float(t)
        if (in_idle and offered is not None and seat.asked and t < seat.next_ask
                and self.job_watch.check(t, lambda: offered)):  # fmt: skip
            seat.next_ask, seat.next_reason = t, "job_available"
        try:
            self.reason = seat.due(t, paused_s=paused_s)
        finally:
            self.asking = None
        return self.reason

    def human_result(self, t: float, result: dict):
        """The person's skill ended and the person is idle: ask at once. A continue/wait under the guard (or a put_down
        while blocked) set next_ask = t + human_idle_s while the skill still ran; a run left the person idle with
        offers for up to 4 s after such skills. A result arrives once per skill, so a running skill is not re-asked."""
        if not result.get("fallback_pending"):
            self.seat.next_ask = t

    def human_blocked(self, t: float, result: dict):
        """A skill that needs recovery keeps its grasp; the person is asked at once (hybrid_run behaviour)."""
        self.blocked = dict(
            t=round(t, 2),
            task=result.get("task"),
            holding=result.get("holding"),
            reason=str(result.get("result") or result.get("motion_error") or "")[:300],
        )
        self.blocked_events = self.blocked_events + [self.blocked]
        self.seat.next_ask = t

    def own_stall(self, name: str, event: dict):
        """The seat's own-stall exit or hold ladder acted (tasks/canape/own_stall.py): the timeline row. A started
        put-down or release replaced the blocked transfer, as an accepted put_down command does: it is no longer
        blocked, and the person is asked again when that motion ends (the seat's schedule, then human_result)."""
        row = dict(event=name, **event)
        if self.seats > 1:
            row["seat"] = self.index
        self.timeline.write(json.dumps(row, default=float, ensure_ascii=False) + "\n")
        if event.get("action") not in (None, "none"):
            self.blocked = None
            self.human_idle_wait_since = None

    def observation(self, obs: dict, common: dict) -> dict:
        """pair_run's observation with Canapé's keys. ``common``: the seat's (partner_messages, recent_dialogue,
        robot_observed: the partner's observed state under its H-R key)."""
        skills = self.executor
        engine_state = skills.engine.state
        obs = dict(obs)
        if self.seats > 1:
            obs["partner_activity"] = []
            from cooke.human.human_policy import partner_bare

            if isinstance(obs.get("human_engine"), dict):
                engine = dict(obs["human_engine"])
                if isinstance(engine.get("state"), dict):
                    engine["state"] = seat_state(
                        engine["state"], skills.scene.actor_label, partner_bare(self.partner_noun)
                    )
                if probe_same_start() and engine.get("available_tasks"):
                    engine["available_tasks"] = sorted(engine["available_tasks"], key=_canape_number)
                obs["human_engine"] = engine
        obs["partner_messages"] = common["partner_messages"]
        obs["recent_dialogue"] = common["recent_dialogue"]
        waiting_since = self.human_idle_wait_since
        if waiting_since is not None and not obs.get("running_skill"):
            elapsed = max(0.0, float(self.data.time) - self.t0 - waiting_since)
            obs["idle_wait"] = dict(
                since_s=round(waiting_since, 2),
                elapsed_s=round(elapsed, 2),
                prolonged=elapsed >= 10.0,
                available_tasks=list((obs.get("human_engine") or {}).get("available_tasks") or []),
                note="Elapsed idle waiting, not proof that the partner failed. Recheck visible progress and "
                "currently available human work; an unanswered request is not a reason to wait indefinitely.",
            )
        obs["robot_observed"] = common[ps.OBSERVED_KEY]
        obs["put_down_available"] = skills.put_down_offer()
        obs["blocked_skill"] = self.blocked
        obs.update(self.obstruction_observation())
        canape = engine_state.get("canape") or {}
        obs["misaligned_layers"] = canape.get("layer_misaligned", {})
        obs["recovery_diagnosis"] = recovery_diagnosis(canape, self.task_doc)
        obs["camera_calibration"] = (
            "grid: head eye camera, left/right wrist cameras on the hands, " "top view from 1.55 m above the table"
        )
        return obs

    def obstruction_observation(self) -> dict:
        """hybrid_run's human_paused / safety_hold / obstruction keys: the guard hold, since when, what the person last
        said and the partner's replies since then."""
        paused = self.human_paused_since
        if paused is None:
            return dict(human_paused=False, safety_hold=None, obstruction=None)
        since = float(paused) - self.t0
        lines = [x for x in self.talk.log(self.t0) if x["t"] >= since - 1e-6]
        own = [x for x in lines if x["who"] == self.label]
        partner = self.seat.partner.label
        wait_s = float(self.data.time) - float(paused)
        return dict(
            human_paused=True,
            safety_hold=self.human_pause_reason,
            obstruction=dict(
                blocked=True,
                since_s=round(since, 2),
                wait_s=round(float(self.data.time) - float(paused), 2),
                prolonged=wait_s >= 10.0,
                last_own_utterance=dict(text=own[-1]["text"], said_s=own[-1]["t"]) if own else None,
                partner_replies=[dict(t=x["t"], text=x["text"]) for x in lines if x["who"] == partner][-4:],
            ),
        )

    def human_images(self, renderer, view) -> list[str]:
        folder = self.out / self.folder / "frames"
        folder.mkdir(parents=True, exist_ok=True)
        grid = self.host.human_grid(renderer, view, self)
        path = folder / f"{self.human_k:03d}.jpg"
        from PIL import Image

        Image.fromarray(grid).save(path, quality=88)
        images = ([str(self.last_grid)] if self.last_grid else []) + [str(path)]
        self.last_grid = path
        return images

    def speech(self, answer: dict):
        """Deliver the person's own words when dialogue is enabled and record a muted line in silent mode."""
        msg = answer.get("partner_message")
        muted = msg and (not self.resolved["dialogue_enabled"] or not self.talk.active)
        self.rejection = "dialogue_disabled" if muted else None
        return msg or None, self.rejection

    def applied(self, t: float, why):
        """After PersonSeat.apply (``why``: None when the command was accepted): the idle-wait clock, an invalid
        answer's ask delay, the first-decision mark and the timeline row. ``t``: the episode time of the decision."""
        answer, obs, seat = self.answer, self.obs or {}, self.seat
        if self.reason == "partner_message":
            seat.message_wake_t = float(t)
        self.reason = None
        if seat.next_reason == "job_available":
            seat.next_reason = "idle"
        cmd = answer.get("command") or {}
        kind = cmd.get("type")
        error = why if kind in ("start_task", "put_down") else None
        started_task = kind == "start_task" and not error
        self.job_watch.arm(t, bool((obs.get("human_engine") or {}).get("available_tasks")),
                           started_task or bool(obs.get("running_skill")))  # fmt: skip
        if started_task or obs.get("running_skill") or (kind == "put_down" and not error):
            self.human_idle_wait_since = None
        elif kind == "wait" and not error and self.human_idle_wait_since is None:
            self.human_idle_wait_since = float(t)
        if answer.get("command") is None:
            ps.IdleDelayAsk.after_command(seat.schedule, seat, t, None, False,
                                          guard_paused=self.human_paused_since is not None,
                                          blocked=self.blocked is not None)  # fmt: skip
        seat.own_stop = False
        skills = self.executor
        if getattr(skills, "stand_clear", None) is not None and not skills.running():
            skills.stand_clear()
        self.host.human_ready = True
        msg, rejection = answer.get("partner_message"), self.rejection
        row = dict(
            k=self.human_k,
            t=round(t, 2),
            available=(obs.get("human_engine") or {}).get("available_tasks"),
            running_skill=obs.get("running_skill"),
            assessment=answer.get("assessment"),
            intent=answer.get("intent"),
            command=cmd,
            partner_message=msg if rejection is None else None,
            rejected_partner_message=msg if rejection else None,
            rejected_partner_message_reason=rejection,
            robot_lines=obs.get("partner_messages"),
            error=error or answer.get("error"),
            image=f"{self.folder}/frames/{self.human_k:03d}.jpg",
            latency_s=answer.get("latency_s"),
        )
        if self.seats > 1:
            row["seat"] = self.index
        self.timeline.write(json.dumps(row, default=float, ensure_ascii=False) + "\n")
        self.human_k += 1
        self.rejection = None


def person_partner(other: CollabPerson, guard):
    """What a person sees of the other model person, in the keys of robot_observed (PersonPartner): his hands in the
    world frame (as the robot's grippers are reported), what he holds, his body for the guard and the gap test."""
    import mujoco
    import numpy as np

    runner = other.executor.human
    model, data = other.model, other.data

    def hands():
        out = {}
        for side, name in HAND_NAMES.items():
            body = runner.hand_body[side]
            velocity = np.zeros(6)
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, int(body), velocity, 0)
            out[name] = (np.asarray(data.xpos[body], float).tolist(), velocity[3:].tolist())
        return out

    def holding():
        return {item: HAND_NAMES.get(str(side[0])[:1], str(side[0])) for item, side in runner.attached.items()}

    return ps.PersonPartner(other.label, hands, holding, geoms=lambda: guard._actor_geoms(other.index),
                            stopped=other.finished)  # fmt: skip
