"""Raw simulator names in plain words, for the text a model person reads.

Contact and clearance messages name MuJoCo bodies and geoms (``lh_ffdistal``, ``yam_left_tip_left_body``,
``prop_sauce_bowl_h_5_collision``). The person's turn text shows them as plain words ("left hand", "the robot's left
gripper", "sauce bowl h 5"); the run records keep the raw names, so scoring and replay read what they always read.
Dialogue text (``text`` fields) is left as it was said. Bookkeeping fields the person never acts on (version tags,
execution and attempt hashes, the executor's internal name) are left out of the view (HIDDEN_KEYS).
"""

from __future__ import annotations

import re

_ROBOT = re.compile(r"\byam_(left|right)((?:_[A-Za-z0-9]+)*)\b")
_HAND = re.compile(r"\b([lr])h_[a-z]+[a-z0-9_]*\b")
_PROP = re.compile(r"\bprop_([A-Za-z0-9_]+)\b")
_PROP_TAIL = re.compile(r"(?:_(?:collision|visual|food_floor|felt_real|g\d+|col\d*|geom\d*))+$")
_GRIPPER = ("tip", "finger", "jaw", "pad", "gripper", "tcp", "grip")
_SKIP = frozenset({"text"})
HIDDEN_KEYS = frozenset({"contract_version", "policy_version", "model_view_version", "execution_id", "attempt_id",
                         "interrupted_execution_id", "executor", "interrupted_executor", "source_run"})


def _robot(match: re.Match) -> str:
    side, rest = match.group(1), match.group(2).lower()
    part = "gripper" if any(word in rest for word in _GRIPPER) else "arm"
    if match.string[:match.start()].endswith("robot:"):
        return f"{side}_{part}"
    return f"the robot's {side} {part}"


def _prop(match: re.Match) -> str:
    return _PROP_TAIL.sub("", match.group(1)).strip("_").replace("_", " ")


def plain_text(text: str) -> str:
    """``text`` with the robot's link names, the person's hand geoms and scene prop names in plain words."""
    if not isinstance(text, str) or ("yam_" not in text and "h_" not in text and "prop_" not in text):
        return text
    text = _ROBOT.sub(_robot, text)
    text = _HAND.sub(lambda m: ("left" if m.group(1) == "l" else "right") + " hand", text)
    if any(ch.isspace() for ch in text):
        text = _PROP.sub(_prop, text)
    return text


def plain_names(value, key=None):
    """Every string value of ``value`` (nested dicts and lists) through :func:`plain_text`, without the
    HIDDEN_KEYS fields; dict keys and spoken ``text`` fields stay as they are."""
    if isinstance(value, str):
        return value if key in _SKIP else plain_text(value)
    if isinstance(value, list):
        return [plain_names(v, key) for v in value]
    if isinstance(value, dict):
        return {k: plain_names(v, k) for k, v in value.items() if k not in HIDDEN_KEYS}
    return value
