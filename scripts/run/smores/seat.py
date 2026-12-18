"""S'mores' adapter of the unified model-person interface (cooke/human/person_seat.py).

One PersonSeat per model person: one seat with the robot as its partner in H-R (run.py), two seats with each other as
partners in the Qwen H-H condition (pair_qwen.py). The seat owns what one person owns in every task: his talk label and
cursor, his own stop, the block clock, the retract relief, the own-stall clock and the hold ladder, and their
episode.json records. This adapter gives the seat S'mores' side of the shared rules: what a job is, how a job is given
up, when a held piece is an own stall, S'mores' park as the exit, and the ladder's rungs (the park again, then the
hand opens where it is: SmoresTaskExecutor.release_in_place).

The decision itself (when the person is asked, his observation, the timing admission, the retry guard, the typed
speech) stays the S'mores branch's logic in run.py (Episode.human_control): the seat's rule steps wake the person
through :class:`SmoresAsk`, which hands the wake to the runner's own next-decision time.

``mind`` below is the object that holds one person's S'mores decision state: run.Episode in H-R, one pair_qwen.Mind
per seat with two persons.
"""

from __future__ import annotations

from cooke.human.person_seat import SeatHooks

import re

HEAT_EXIT_TASKS = ("RemoveFromRack",)
GIVE_UP_WAKE ="your job was given up: {partner} kept your way blocked"
BLOCKED_WAKE = "{partner} is in the way of your motion (obstruction.blocked)"


ROBOT_PROSE = (
    ("A Robot message that", "A message of the robot that"),
    ("No future Robot rescue", "No future rescue by the robot"),
    ("no future Robot help", "no future help of the robot"),
    ("estimated Robot work", "estimated work of the robot"),
    ("a Robot hand/arm blocked you", "a hand/arm of the robot blocked you"),
)
SPEECH_REF = "ref robot"


def robot_prose(text: str) -> str:
    for old, new in ROBOT_PROSE:
        text = text.replace(old, new)
    text = re.sub(r"(?<=[a-z] )Robot (hand/arm|hand or arm|hand|arm|blocker|geom|pose)\b", r"\1 of the robot", text)
    text = re.sub(r"\b([Tt]he|[Aa]) Robot\b", r"\1 robot", text)
    return re.sub(r"(?<=[a-z,;] )Robot\b", "the robot", text)


def person_wording(text, partner_noun, actor_label):
    """``text`` for this person's partner and talk label: hp.partner_wording, after S'mores' own "Robot" sentences
    are brought to its form when the partner is a person. H-R (the default noun): hp.partner_wording alone, so the
    text stays byte-identical."""
    from cooke.human import human_policy as hp

    if text is None or partner_noun == hp.PARTNER_NOUN:
        return hp.partner_wording(text, partner_noun, actor_label)
    keep = "\x00speech-ref\x00"
    worded = hp.partner_wording(robot_prose(text.replace(SPEECH_REF, keep)), partner_noun, actor_label)
    return worded.replace(keep, SPEECH_REF)


QUOTED = frozenset({"partner_messages", "recent_dialogue", "own_message_history", "last_delivered_own_message",
                    "partner_replies", "last_own_utterance", "clearance_replies", "text", "delivered_text", "quote"})


def worded_values(value, word):
    """The sentences the S'mores branch writes into the person's facts (timing bases, failure feedback: "the Robot's
    hand ...") through ``word``. Keys are identifiers and stay; so does a value without a space (an id, a side, a
    code such as blocked_by_robot) and everything under a :data:`QUOTED` key (dialogue). The other tasks' records
    carry no such sentences, which is why hp.partner_wording leaves a turn's records alone."""
    if isinstance(value, str):
        return word(value) if " " in value else value
    if isinstance(value, list):
        return [worded_values(v, word) for v in value]
    if isinstance(value, tuple):
        return tuple(worded_values(v, word) for v in value)
    if isinstance(value, dict):
        return {k: v if k in QUOTED else worded_values(v, word) for k, v in value.items()}
    return value


OTHER_PREFIX = "other_person_"
OTHER_SIDE = "other person"
_NAMED = "skewer|marshmallow"
_BARE = "cracker_bottom|cracker_top|chocolate"
_PLACES = "ingredient_mat|supply_board"
_ENGINE_NAME = re.compile(
    rf"(?<![A-Za-z0-9_])(?P<scene>prop_)?(?:(?P<p1>human_|robot_)(?P<k1>{_NAMED})(?=_\d)"
    rf"|(?P<p2>robot_)?(?P<k2>{_BARE})(?=_\d)|(?P<p3>human_|robot_)(?P<k3>{_PLACES}))")
_READ_NAME = re.compile(
    rf"(?<![A-Za-z0-9_])(?P<scene>prop_)?(?:(?P<p1>human_|{OTHER_PREFIX})(?P<k1>{_NAMED})(?=_\d)"
    rf"|(?P<p2>{OTHER_PREFIX})?(?P<k2>{_BARE})(?=_\d)|(?P<p3>human_|{OTHER_PREFIX})(?P<k3>{_PLACES}))")
_SIDE = re.compile(r'("side": ")([a-z ]+)(")')
_ENGINE_ROD = re.compile(r'"(R?)(0[1-9])"')
_READ_ROD = re.compile(rf'"({OTHER_PREFIX})?(0[1-9])"')
_PREFIXED = ("skewer", "marshmallow", "ingredient_mat", "supply_board")


def _parts(match):
    return (match.group("scene") or "", match.group("p1") or match.group("p2") or match.group("p3") or "",
            match.group("k1") or match.group("k2") or match.group("k3"))


def _side_name(side: str, kind: str) -> str:
    """The scene's name of a thing of ``kind`` on table side ``side``."""
    if side == "robot":
        return "robot_" + kind
    return ("human_" if kind in _PREFIXED else "") + kind


class SeatNames:
    """The names one person of the pair reads (``shown``) and what his answer means in the scene's names
    (``meant``): one-to-one on every item, mat and supply board, so a reference he gives is the thing he read.
    ``own_side``: the table side of this person ("human": the first person, "robot": the second)."""

    def __init__(self, own_side: str):
        if own_side not in ("human", "robot"):
            raise ValueError(f"unknown table side {own_side!r}")
        self.own = own_side
        self.other = "robot" if own_side == "human" else "human"

    def shown(self, text: str) -> str:
        def name(match):
            scene, prefix, kind = _parts(match)
            side = "robot" if prefix == "robot_" else "human"
            return scene + (_side_name("human", kind) if side == self.own else OTHER_PREFIX + kind)

        text = _ENGINE_NAME.sub(name, text)
        text = _ENGINE_ROD.sub(lambda m: '"' + ("" if ("robot" if m.group(1) else "human") == self.own
                                                else OTHER_PREFIX) + m.group(2) + '"', text)
        text = _SIDE.sub(lambda m: m.group(1) + ("human" if m.group(2) == self.own else OTHER_SIDE
                                                 if m.group(2) == self.other else m.group(2)) + m.group(3), text)
        text = text.replace("blocked_by_robot", "blocked_by_partner").replace("ref robot", "ref partner")
        return re.sub(r"(?<![A-Za-z0-9_])robot_(?=[a-z])", "partner_", text)

    def meant(self, text: str) -> str:
        def name(match):
            scene, prefix, kind = _parts(match)
            return scene + _side_name(self.other if prefix == OTHER_PREFIX else self.own, kind)

        text = _READ_NAME.sub(name, text)
        text = _READ_ROD.sub(lambda m: '"' + ("R" if (self.other if m.group(1) else self.own) == "robot" else "")
                             + m.group(2) + '"', text)
        text = _SIDE.sub(lambda m: m.group(1) + (self.other if m.group(2) == OTHER_SIDE else self.own
                                                 if m.group(2) == "human" else m.group(2)) + m.group(3), text)
        text = text.replace("blocked_by_partner", "blocked_by_robot")
        return re.sub(r'("ref"\s*:\s*")partner(")', r"\1robot\2", text)


class SeatClient:
    """The person's model client with his answer read back into the scene's names (SeatNames.meant). What he is
    sent is renamed where it is built and recorded (run.Episode.configure_person), never here, with one exception:
    the shared core's second try after a rejected answer adds that answer and the reason to the request itself
    (``retry``), so those two get his partner's wording (``word``) and his names here."""

    def __init__(self, client, names: SeatNames, word=None):
        self.client, self.names, self.word = client, names, word

    def __call__(self, body):
        retry = body.get("retry") if isinstance(body, dict) else None
        if isinstance(retry, dict):
            shown = dict(retry)
            if isinstance(retry.get("previous"), str):
                shown["previous"] = self.names.shown(retry["previous"])
            if isinstance(retry.get("error"), str):
                shown["error"] = self.names.shown(self.word(retry["error"]) if self.word else retry["error"])
            body = dict(body, retry=shown)
        raw = self.client(body)
        if isinstance(raw, dict):
            raw = dict(raw, **{key: self.names.meant(raw[key]) for key in ("text", "answer_text")
                               if isinstance(raw.get(key), str)})
        return raw

    def __getattr__(self, name):
        return getattr(self.client, name)

    def __setattr__(self, name, value):
        if name in ("client", "names", "word"):
            object.__setattr__(self, name, value)
        else:
            setattr(self.client, name, value)


class SmoresAsk:
    """The seat's ask schedule on S'mores: the runner keeps its own next-decision time (the idle interval, conditional
    waits and the timing guard's re-checks are the S'mores branch's), so the seat's own times are not used; a rule that
    asks the person now (the 1 s decision of a block, an own stall with no exit) wakes him through the runner."""

    def __init__(self, mind):
        self.mind = mind

    def periodic(self, seat, t):
        return t

    def asked(self, seat, t):
        pass

    def after_command(self, seat, t, kind, ok, **options):
        pass

    def skill_ended(self, seat, t):
        pass

    def woken(self, seat, t, reason):
        mind = self.mind
        if reason == "obstruction":
            text = BLOCKED_WAKE.format(partner=seat.partner.blocker_text())
        else:
            text = getattr(mind, "stall_text", None) or str(reason)
        mind.wake_person(t, text)

    def held_until_done(self, seat, t, reason):
        pass


class SmoresSeatHooks(SeatHooks):
    """What the shared rules need from S'mores (one per seat)."""

    def __init__(self, mind):
        self.mind = mind

    def busy(self, seat) -> bool:
        return seat.executor.current is not None

    def blocked(self, seat) -> bool:
        return bool(seat.executor.human.blocked_reason)

    def apply(self, seat, t, answer):
        raise RuntimeError("S'mores applies the person's answer in run.Episode.human_control")

    def job(self, seat):
        current = seat.executor.current
        return (current["task"], current["t_start"]) if current else None

    def give_up(self, seat, why):
        return self.mind.give_up_job(why)

    def retract_case(self, seat):
        from cooke.evaluation.retract_rule import in_retract

        if in_retract(seat.executor.human, seat.executor.current) == "give_up":
            return "give_up"
        return "heat_exit" if self.heat_exit(seat) else None

    def heat_exit(self, seat) -> bool:
        """He is carrying his rod OUT of the heat (RemoveFromRack, the rod already in his hand and still heating).
        The blocked rule's 15 s give-up there leaves no way out: the job cannot start again with the rod in hand, the
        hand never opens in the heat (release_in_place), park and discard are not offered, and the rod burns while he
        stands in the heater corridor blocking the partner's own retrieval (three pair-qwen runs: both
        persons stuck until the 8 h wall cap). So this withdrawal gets the retract relief of an empty-hand retract
        after a give-up (retract_rule.RetractRelief: goes on while the gap to the partner does not shrink, forced
        after FORCE_RETRACT_S), only while the rod is in the heat."""
        current = seat.executor.current
        if not current or current.get("task") not in HEAT_EXIT_TASKS:
            return False
        rt = self.mind.c.runtime
        key = (current.get("info") or {}).get("item")
        item = rt.items.get(key)
        return bool(item and item["skewer"] in seat.executor.human.attached and rt.item_rate(key) > 0)

    def retract_key(self, seat):
        return (seat.executor.current or {}).get("execution_id")

    def partner_only(self, seat) -> bool:
        blockers = getattr(self.mind.space_guard, "blockers", None) or []
        others = set(blockers[seat.index]) if seat.index < len(blockers) else set()
        if seat.partner.kind == "person":
            others -= set(range(seat.seats)) - {seat.index}
        return not others

    def gap_shrinks(self, seat, path) -> bool:
        guard = self.mind.space_guard
        if seat.partner.kind == "robot":
            return guard.robot_gap_shrinks(path, actor=seat.index)
        return guard.robot_gap_shrinks(path, actor=seat.index, geoms=seat.partner.geoms())

    def stall_state(self, seat, pause_reason):
        return self.mind.own_stall_state(pause_reason)

    def stall_text(self, seat, why):
        text = super().stall_text(seat, why)
        self.mind.stall_text = text
        return text

    def stall_exit(self, seat, text, why):
        return self.mind.own_stall_exit(text)

    def rungs(self, seat):
        mind = self.mind

        def park_again(text):
            mind.stall_text = text
            return mind.park_held("own_stall_ladder")

        def release(text):
            mind.stall_text = text
            refused = seat.executor.release_in_place(text)
            if refused is None:
                mind.wake_person(float(mind.c.data.time), text)
            return refused

        return [("park_retry", park_again), ("release", release)]

    def progress(self, seat):
        mine = str(self.mind.c.actor["id"])
        return sum(1 for r in self.mind.atomic_results if r.get("ok") and str(r.get("actor_id", mine)) == mine)

    def event(self, seat, event):
        mind = self.mind
        payload = {k: v for k, v in event.items() if k not in ("event", "t")}
        mind.recorder.event(event.get("event", "seat_event"), float(mind.c.data.time), actor_id=mind.actor_label,
                            **payload)
