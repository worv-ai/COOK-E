"""Speech between the model-driven robot and the scripted person (the ask / tell / act toy experiments).

Off by default: the robot's tool, texts and observations are exactly RoboDojo's eef_abs ones. With ``ROBOT_TALK=on``
(scene_episode.py ``--robot-talk on``) the robot's one tool call gets a ``say`` field (null or one or two short
sentences the person hears at once), its system message gets :data:`TALK_NOTE`, and each observation lists what the
person said since the robot's last turn. The scripted person (scenarios/hri_probes.py, a probe's ``talk:`` section)
reads the robot's lines from the same channel and answers there.

Times are sim seconds (``data.time``). Speech is delivered at the applied response tick.

:data:`TALK_HOLD_S` is used only by a controller that opts into an idle hold (model_robot ``idle_hold_s``; the Kitchen
Cleanup H-R runner): there an all-null turn, with or without ``say``, holds the arms still for that long before the
next call (1.5 s).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
import threading

ENV = "ROBOT_TALK"
TALK_HOLD_S = 1.5
PERSON_REPLY_S = 0.8
ROBOT_NO_DIALOGUE = (
    "Communication is disabled. You and the person both receive the full recipe. Use the supplied action schema and visual "
    "observations to coordinate."
)
SAY_DESCRIPTION = (
    "Optional speech to the person at the table: one or two short plain sentences, or null to say nothing this turn. "
    "The person hears it at once; they cannot see your note."
)
TALK_NOTE = (
    "Talking: use `say` to send a short message to the person. Speech is delivered immediately when your "
    "action is applied, and appears in the person's next observation. Their messages appear under 'The person said'. "
    "Set all targets null to continue an active motion, or remain still when idle, with or without speech. "
    "To stop an active motion, command the currently measured arm pose. "
    "Do not repeatedly ask an unanswered question on each turn. A proposed division of work is agreed when "
    "the person responds. Ask whether they can stage items before assuming they can place them at arbitrary locations."
)
ACT_SUFFIX = " Optionally speak to the person with `say` (null to stay silent)."


ROBOT, PERSON = "robot", "person"


def seat_label(index: int = 0, seats: int = 1) -> str:
    """The talk label of model person ``index``: "person" when he is the only one (H-R, as before), else
    "person_<index>"."""
    return PERSON if int(seats) <= 1 else f"{PERSON}_{int(index)}"


def enabled() -> bool:
    return os.environ.get(ENV, "off").strip().lower() == "on"


@dataclass
class Line:
    t: float
    who: str
    text: str


@dataclass
class TalkChannel:
    active: bool = True
    lines: list = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def say(self, who: str, text: str, t: float) -> None:
        if not self.active:
            return
        text = " ".join(str(text or "").split())
        if text:
            with self.lock:
                self.lines.append(Line(float(t), who, text))

    def since(self, index: int, who: str) -> tuple[list, int]:
        """Lines by ``who`` from position ``index`` on, and the new position (the channel's length). A listener passes
        its partner's label, so with per-seat labels it reads the partner only, never its own lines."""
        with self.lock:
            new = [line for line in self.lines[index:] if line.who == who]
            return new, len(self.lines)

    def speakers(self) -> list[str]:
        """The labels that have spoken, in order of their first line."""
        with self.lock:
            return list(dict.fromkeys(line.who for line in self.lines))

    def log(self, t0: float = 0.0) -> list[dict]:
        with self.lock:
            return [dict(id=i, t=round(line.t - t0, 2), who=line.who, text=line.text) for i, line in enumerate(self.lines)]

    def reset(self) -> None:
        with self.lock:
            self.lines.clear()


_CHANNEL = TalkChannel()


def channel() -> TalkChannel:
    """The process's one channel (the robot and the scripted person run in the same process)."""
    return _CHANNEL


def extend_schema(schema: dict) -> dict:
    """The act schema with a required, nullable ``say`` (strict schemas list every property as required)."""
    out = dict(schema)
    out["properties"] = {**schema["properties"], "say": {"type": ["string", "null"], "description": SAY_DESCRIPTION}}
    out["required"] = [*schema["required"], "say"]
    return out


def observation_lines(lines: list, t0: float) -> str:
    """'The person said (t = 12.4 s): "..."' per line."""
    return "\n".join(f'The person said (t = {line.t - t0:.1f} s): "{line.text}"' for line in lines)
