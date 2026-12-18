"""Who answers the kitchen robot's ``act`` calls (``--robot-model astra|gemini-openrouter|opus-openrouter|
fable-openrouter|sol-openrouter|scripted``, model_robot.py).

Every provider has ``decide(instructions, prompt, jpegs, schema) -> (args | None, meta)`` (RoboDojo model_policy's
interface), ``metadata`` and ``spend_summary()``; ``meta["tokens"]`` is always
``{input, cached_input, cache_write, output, reasoning, cost_usd}`` (input counts every input token, cached or not).

- ``astra``: GPT-6 Astra (``openai/gpt-6-astra``, reasoning effort medium) through OpenRouter's Responses API
  (cooke/agents/openrouter_provider.OpenRouterPolicy: the ``embodied`` namespace wrapper, forced
  tool, ``store: false``), with explicit prompt caching: the prompt is an ``openrouter_provider.CachedPrompt`` (one text
  part per history block, ``prompt_cache_breakpoint`` on the previous call's last block and this call's last block,
  ``prompt_cache_options.mode = explicit``), ``prompt_cache_key`` / ``session_id`` sticky per run. A per-run
  ``SpendMeter`` with the run's cap (``--robot-model-max-cost-usd``): the call past it raises ``SpendCapReached``
  before sending. The key (``~/.config/openrouter/api_key``) is only ever sent to openrouter.ai.
- ``sol-openrouter`` / ``gemini-openrouter``: the same provider class on ``openai/gpt-6.1-sol`` / ``google/
  gemini-4-argon`` (Gemini through ``/chat/completions``, plain function tool). ``cache_mode`` (CACHE_MODES, in the
  metadata): Gemini gets native assistant/tool messages by default (``native``). A caller may instead ask
  explicitly for the flat request the Kitchen Cleanup H-R runner was validated with: the history as one stable text
  part (``implicit``), with one ``cache_control`` breakpoint on the static goal (``explicit-fixed``), or as
  ``implicit`` with no cache expected (``none``); never OpenAI's breakpoint markers. A caller may pass its own
  ``meter`` (openrouter_provider.SpendMeter with a reserve and the cost-unknown rule: the Kitchen Cleanup H-R runner).
- ``opus-openrouter`` / ``fable-openrouter``: the same provider class on Claude Opus 5.5 (``anthropic/claude-opus-5.5``) /
  Claude Fable 5.2 (``anthropic/claude-fable-5.2``) through ``/chat/completions`` (plain function tool, reasoning effort
  medium as Argon), billed per token with the spend cap: the H+R evaluation's Claude agents (every
  final robot run goes through OpenRouter). The flat CachedPrompt history as Astra's, its breakpoints as ``cache_control``
  (``explicit``, CACHE_MODES), never the native assistant/tool history (no thinking blocks are sent back). Both refuse
  a forced tool choice, so the one ``act`` function is offered with ``tool_choice: auto`` (openrouter_provider).
- ``scripted``: model_robot_eef.StandIn, free and instant (tests, plumbing).
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import re
import time
from pathlib import Path

from cooke.robot import eef_interface as ex

PROVIDERS = (
    "astra", "sol-openrouter", "gemini-openrouter", "opus-openrouter", "fable-openrouter", "scripted",
)  # fmt: skip
TOKEN_KEYS = ("input", "cached_input", "cache_write", "output", "reasoning")
DEFAULT_MAX_COST_USD = 1.0
PAID_OPENROUTER = ("astra", "sol-openrouter", "gemini-openrouter", "opus-openrouter", "fable-openrouter")
OPENROUTER_MODELS = {
    "astra": "openai/gpt-6-astra",
    "sol-openrouter": "openai/gpt-6.1-sol",
    "gemini-openrouter": "google/gemini-4-argon",
    "opus-openrouter": "anthropic/claude-opus-5.5",
    "fable-openrouter": "anthropic/claude-fable-5.2",
}
CACHE_GUARD_CALLS = 5
CACHE_GUARD_SHARE = 0.3
CACHE_GUARDED = PAID_OPENROUTER
CACHE_GUARD_STREAK = {"gemini-openrouter": 3}
CACHE_GUARD_GAP_S = 240.0
CACHE_GUARD_MIN_INPUT = {"gemini-openrouter": 26000}
CACHE_GUARD_AFTER_MOVE = 3
CACHE_MODES = {
    "openai": ("explicit",), "anthropic": ("explicit",), "google": ("native", "implicit", "explicit-fixed", "none"),
}  # fmt: skip


def _write_images(folder: Path, prefix: str, start: int, jpegs) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, jpeg in enumerate(jpegs):
        path = folder / f"{prefix}_{start + k + 1:05d}.jpg"
        path.write_bytes(jpeg)
        paths.append(path)
    return paths


def _redacted(request: dict) -> dict:
    """A request body with image data replaced by its length (the run folder keeps the JPEGs)."""
    body = copy.deepcopy(request)

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if isinstance(value, str) and value.startswith("data:image/"):
                    node[key] = f"<{len(value)} chars of base64 JPEG>"
                elif key == "data" and isinstance(value, str) and len(value) > 200:
                    node[key] = f"<{len(value)} chars of base64>"
                else:
                    walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(body)
    return body


def _digested(request: dict) -> dict:
    """A request body with each image data URL replaced by ``"sha256:<hex>"`` of its decoded bytes (the JPEGs are kept
    in the run's inputs/ folder under their own names)."""
    body = copy.deepcopy(request)

    def digest(url: str) -> str:
        data = url.split(",", 1)[1] if "," in url else url
        try:
            raw = base64.b64decode(data, validate=False)
        except (ValueError, TypeError):
            raw = url.encode()
        return "sha256:" + hashlib.sha256(raw).hexdigest()

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if isinstance(value, str) and value.startswith("data:image/"):
                    node[key] = digest(value)
                elif key == "data" and isinstance(value, str) and len(value) > 200:
                    node[key] = digest(value)
                else:
                    walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(body)
    return body


IMAGE_OMITTED = ex.OMITTED


HISTORY_KEYS = ("image_window", "text_window", "text_trim", "reasoning_trim", "history")
FRAME_HISTORY = "frames-v1"
WINDOW_HISTORY = "window-v1"
FRAME_TURNS_BACK = (2, 1)
EVICT_AT_TOKENS = 600_000
EVICT_TO_TOKENS = 300_000
REASONING_KEYS = ("reasoning", "reasoning_details")


def reasoning_records(message) -> bool:
    """A stored history entry that carries a reasoning record frames-v1 may evict (a chat reply's reasoning fields, a
    Responses reasoning item)."""
    if message.get("type") == "reasoning":
        return True
    return message.get("role") == "assistant" and any(message.get(k) for k in REASONING_KEYS)


def evict_reasoning(messages: list, tokens_now: int, target: int) -> tuple[list, dict]:
    """frames-v1's one-batch eviction: the oldest reasoning records go until the prompt, estimated from ``tokens_now``
    (the last call's input) at the history's bytes per token, is under ``target``. Returns the new history and what
    was dropped (records, bytes, the estimate after)."""
    size = len(json.dumps(messages))
    per_byte = tokens_now / max(1, size)
    out, dropped, freed = [], 0, 0
    estimate = tokens_now
    for m in messages:
        if estimate >= target and reasoning_records(m):
            before = len(json.dumps(m))
            if m.get("type") == "reasoning":
                kept = None
            else:
                kept = {k: v for k, v in m.items() if k not in REASONING_KEYS}
            freed += before - (len(json.dumps(kept)) if kept is not None else 0)
            estimate = tokens_now - freed * per_byte
            dropped += 1
            if kept is not None:
                out.append(kept)
            continue
        out.append(m)
    return out, dict(records=dropped, bytes=freed, estimated_tokens_after=int(round(estimate)))


def frames_wire(messages: list, index: str, image_paths, policy) -> list:
    """frames-v1: a wire copy whose newest (text-only) user message also carries the index (the robot state, the image
    list) and the images; the stored history keeps every user message text-only, so nothing earlier is rewritten. The
    cache points (Claude: cache_control; OpenAI: prompt_cache_breakpoint) go on the text of the newest and the
    previous user message, the last history block of this call and of the previous one, before the newest content."""
    wire = list(messages)
    users = [i for i, m in enumerate(wire) if m.get("role") == "user"]
    marker = ({"cache_control": {"type": "ephemeral"}} if policy.model.startswith("anthropic/")
              else {"prompt_cache_breakpoint": {"mode": "explicit"}} if policy.explicit_cache else {})  # fmt: skip
    for i in users[-2:] if marker else ():
        wire[i] = dict(wire[i], content=[dict(wire[i]["content"][0], **marker), *wire[i]["content"][1:]])
    last = wire[-1]
    wire[-1] = dict(last, content=list(last["content"]) + policy._content(index, image_paths, policy.api))
    return wire


def reply_items(output: list) -> list:
    """frames-v1, Astra (Responses): a reply's reasoning and function_call items as they are sent back (store false:
    the reasoning item with its encrypted_content, the call without its temporary id; checked on OpenRouter)."""
    out = []
    for item in output:
        if item.get("type") == "reasoning":
            out.append({k: v for k, v in item.items() if k != "status"})
        elif item.get("type") == "function_call":
            out.append({k: item[k] for k in ("type", "call_id", "name", "arguments", "namespace") if k in item})
    return out


COMPACT_HISTORY = "native-compact"
HISTORY_RULES = (COMPACT_HISTORY, FRAME_HISTORY, WINDOW_HISTORY)
COMPACT_KEYS = ("max_turns", "keep_turns", "keep_images")
COMPACT_NOTE = "[{n} earlier turns omitted to bound the conversation length]"
COMPACT_REASK = "(no new observation: asked again on the same one)"
OLD_TURN_LINES = ("Instruction: ", "Arm joint angles, radians", "left_joint", "right_joint", "Camera calibration: ")
_IMAGE_TYPES = ("image_url", "input_image")
_TEXT_TYPES = ("text", "input_text")


def history_setting() -> dict:
    """The robot's history rule from configs/benchmark/settings.yaml robot.history, the one place it is read: a
    mapping {rule, max_turns, keep_turns, keep_images} (native-compact) or a rule name alone (frames-v1, window-v1)."""
    from cooke.runtime.run_spec import shared_settings

    value = shared_settings()["robot"]["history"]
    out = dict(rule=value) if isinstance(value, str) else dict(value)
    if out.get("rule") not in HISTORY_RULES:
        raise ValueError(f"settings.yaml robot.history: rule must be one of {', '.join(HISTORY_RULES)}, not {out!r}")
    if out["rule"] == COMPACT_HISTORY:
        values = [out.get(k) for k in COMPACT_KEYS]
        if not all(isinstance(v, int) and v > 0 for v in values) or not values[2] <= values[1] <= values[0]:
            raise ValueError(f"settings.yaml robot.history: {COMPACT_HISTORY} needs positive {', '.join(COMPACT_KEYS)} "
                             f"with keep_images <= keep_turns <= max_turns, not {out!r}")  # fmt: skip
    return out


def _is_user(message) -> bool:
    return message.get("role") == "user"


def _text_kind(messages) -> str:
    """The text part type of these messages (chat "text", Responses "input_text")."""
    for m in messages:
        for p in m.get("content") if isinstance(m.get("content"), list) else ():
            if p.get("type") in _TEXT_TYPES:
                return p["type"]
    return "text"


REFUSAL_FINISH = ("content_filter",)


def is_refusal(meta) -> bool:
    """A provider refusal (the safety filter), not another unusable answer: finish_reason content_filter."""
    return isinstance(meta, dict) and meta.get("finish_reason") in REFUSAL_FINISH


def refusal_keep(keep_turns: int, keep_images: int, refusals: int) -> int:
    """Turns a compaction keeps after ``refusals`` refused attempts in a row of the call that compacts."""
    return max(keep_images, 1, keep_turns >> refusals)


def compact_history(messages, max_turns, keep_turns, keep_images, goal=None, omitted_before=0):
    """the Canape compaction (collab_partner.compact_history), for the chat and the
    Responses histories. The history is left byte-identical between compactions, so the provider's prefix cache keeps
    hitting. Only when it holds more than ``max_turns`` observation (user) messages is it compacted once: the system
    message (chat), then the last ``keep_turns`` turns (each starting at an observation message, so tool-call/result
    pairs stay intact), with a note on the first kept observation and camera images kept only in the last
    ``keep_images`` observations; old turns are trimmed (trim_old_turns). ``goal`` (native-compact: the conversation's
    goal block, which sat in the dropped first observation) opens the note; ``omitted_before``: turns earlier
    compactions left out (the note counts all). With goal None and omitted_before 0 the result for chat messages is
    exactly his. Returns (messages, compacted?)."""
    users = [i for i, m in enumerate(messages) if _is_user(m)]
    if len(users) <= max_turns:
        return messages, False
    start = users[-keep_turns]
    dropped = len(users) - keep_turns + omitted_before
    head = 1 if messages and messages[0].get("role") == "system" else 0
    kept = messages[:head] + [dict(m) for m in messages[start:]]
    first = kept[head]
    kind = _text_kind([first])
    lead = [{"type": kind, "text": goal}] if goal else []
    note = {"type": kind, "text": COMPACT_NOTE.format(n=dropped)}
    first["content"] = lead + [note] + (list(first["content"]) if isinstance(first["content"], list)
                                        else [{"type": kind, "text": str(first["content"])}])  # fmt: skip
    return trim_old_turns(window_images(kept, keep_images)), True


def trim_old_turns(messages):
    """At compaction only (the cache prefix breaks there anyway), drop what an old turn no longer needs (the
    collab_partner.trim_old_turns; also for the Responses items).

    Assistant replies before the latest lose their reasoning text and encrypted reasoning_details (Responses: the
    reasoning items before the latest reply's): the next call re-billed every earlier reasoning token as input
    (once, input grew 1.02 tokens per previous reasoning token, about a third of the input), and their plan stays in
    the tool call and its note. Older observations lose the goal instruction line, arm joint angles and the camera
    calibration JSON, which the current observation always repeats (the FRUIT_ROBOT_TEXT_TRIM). The latest reply
    and observation are untouched."""
    replies = [i for i, m in enumerate(messages) if m.get("role") == "assistant" or m.get("type") == "function_call"]
    last_reply = replies[-1] if replies else -1
    last_user = max((i for i, m in enumerate(messages) if _is_user(m)), default=-1)
    reply_start = max((i for i, m in enumerate(messages) if _is_user(m) and i < last_reply), default=-1)
    out = []
    for i, message in enumerate(messages):
        if message.get("role") == "assistant" and i != last_reply:
            message = {k: v for k, v in message.items() if k not in ("reasoning", "reasoning_details")}
        elif message.get("type") == "reasoning" and i < reply_start:
            continue
        elif _is_user(message) and i != last_user and isinstance(message.get("content"), list):
            parts = []
            for p in message["content"]:
                if p.get("type") in _TEXT_TYPES:
                    lines = [s for s in p["text"].split("\n") if not s.startswith(OLD_TURN_LINES)]
                    p = dict(p, text="\n".join(lines))
                parts.append(p)
            message = dict(message, content=parts)
        out.append(message)
    return out


def window_images(messages, keep):
    """Keep camera images only in the last ``keep`` user messages; older images become a short text note (the
    collab_partner.window_images; also for the Responses items).

    the native Gemini history keeps every view; canape episodes are long enough that the request grew past
    the provider's 20 MB body limit (HTTP 413) and returned empty answers. Text history (tool calls, results,
    person lines) is unchanged, and the earlier prefix stays byte-stable for prompt caching."""
    seen = 0
    out = list(messages)
    for i in range(len(out) - 1, -1, -1):
        message = out[i]
        if not _is_user(message) or not isinstance(message.get("content"), list):
            continue
        seen += 1
        if seen <= keep:
            continue
        parts = message["content"]
        if not any(p.get("type") in _IMAGE_TYPES for p in parts):
            continue
        dropped = sum(p.get("type") in _IMAGE_TYPES for p in parts)
        kept = [p for p in parts if p.get("type") not in _IMAGE_TYPES]
        kind = "input_text" if any(p.get("type") == "input_image" for p in parts) else "text"
        kept.append({"type": kind, "text": f"[{dropped} camera views of this earlier observation omitted]"})
        out[i] = dict(message, content=kept)
    return out


def cache_marker(policy) -> dict:
    """The explicit cache point of this model (Claude: cache_control; OpenAI: prompt_cache_breakpoint; Gemini: none,
    its cache is implicit and OpenRouter ignores cache_control for it, as measured)."""
    if policy.model.startswith("anthropic/"):
        return {"cache_control": {"type": "ephemeral"}}
    return {"prompt_cache_breakpoint": {"mode": "explicit"}} if policy.explicit_cache else {}


def compact_wire(messages: list, policy) -> list:
    """native-compact: a wire copy with the cache points on the LAST part (a text part) of the newest and of the
    previous user message: the end of this request's history and the end of the previous request, so the prefix up to
    the previous request's end is read and this one's written. The stored history has no marker."""
    marker = cache_marker(policy)
    if not marker:
        return messages
    wire = list(messages)
    for i in [i for i, m in enumerate(wire) if _is_user(m)][-2:]:
        content = wire[i]["content"]
        wire[i] = dict(wire[i], content=[*content[:-1], dict(content[-1], **marker)])
    return wire


def window_pair(value, name: str = "image_window") -> tuple[int, int] | None:
    """A "keep,step" window (an experiment's agents.robot.image_window / text_window) as (keep, step); None: no window.
    The image window: Argon's native history keeps all three camera views of every turn (~1,350
    tokens each), so a 300-call fruit run overflows its 1,048,576-token context near call 170-200 (OpenRouter HTTP
    400)."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    keep, step = (int(x) for x in (value.split(",") if isinstance(value, str) else value))
    if keep < 1 or step < 1:
        raise ValueError(f"{name} needs keep,step >= 1")
    return keep, step


def windowed_images(messages: list, keep: int, step: int) -> list:
    """A wire copy of native chat messages: images of the oldest user turns become IMAGE_OMITTED text, so the newest
    keep .. keep + step - 1 user turns keep their views. Turns are dropped step at a time (the cut only moves every
    step calls), so consecutive requests still share a cached prefix. The provider's own history is not changed."""
    users = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    cut = _cut(len(users), keep, step)
    if not cut:
        return messages
    out = list(messages)
    for i in users[:cut]:
        content = out[i].get("content")
        if isinstance(content, list) and any(p.get("type") == "image_url" for p in content):
            out[i] = dict(out[i], content=[p if p.get("type") != "image_url" else {"type": "text", "text": IMAGE_OMITTED}
                                          for p in content])  # fmt: skip
    return out


TEXT_OMITTED = "[the {n} oldest turns of this episode (observations, your calls and their results) are omitted to bound the context]"


def windowed_text(messages: list, keep: int, step: int, goal: str) -> list:
    """A wire copy of native chat messages without the oldest whole user turns (each with its assistant call and tool
    result): the newest keep .. keep + step - 1 user turns stay, dropped ``step`` at a time (_cut). The system
    message stays; the goal block (part of the first user message, now dropped) and a note on the omitted turns are
    prepended to the first kept user message. The provider's own history is not changed."""
    users = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    cut = _cut(len(users), keep, step)
    if not cut:
        return messages
    first = users[cut]
    lead = {"type": "text", "text": f"{goal}\n{TEXT_OMITTED.format(n=cut)}\n"}
    content = messages[first].get("content")
    content = [lead, *content] if isinstance(content, list) else [lead, {"type": "text", "text": str(content)}]
    return [messages[0], dict(messages[first], content=content), *messages[first + 1 :]]


def reasoning_trimmed(messages: list, keep: int | None = None, step: int | None = None) -> list:
    """FRUIT_ROBOT_REASONING_TRIM=1 (opt-in, after the canape trim_old_turns): every assistant
    reply but the latest loses its ``reasoning`` text and encrypted ``reasoning_details``. Gemini's native history
    re-bills each earlier reply's reasoning (~2.5k tokens per Argon call on Cleanup) as input on every later call; the
    plan stays in the tool call and its note. Only the reply before the newest result changes between calls, so the
    prefix before it stays cached. Wire copy only.

    With the image window (``keep``, ``step``; the evaluation) only the replies before the window's
    cut lose it, the turns the text trim cleans, so the trimmed prefix changes only when the cut moves (the turns
    after it are sent as before). Our records show Gemini's implicit cache does not reuse a shorter unchanged prefix:
    at a window move Argon read ~5k of 150-500k (in a Cleanup run), so trimming the previous reply on every call would
    rebuild the whole prompt on every call."""
    if keep is not None:
        users = [i for i, m in enumerate(messages) if m.get("role") == "user"]
        cut = _cut(len(users), keep, step)
        last = users[cut] if cut else -1
        return [{k: v for k, v in m.items() if k not in ("reasoning", "reasoning_details")}
                if m.get("role") == "assistant" and i < last else m for i, m in enumerate(messages)]  # fmt: skip
    last = max((i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=-1)
    return [{k: v for k, v in m.items() if k not in ("reasoning", "reasoning_details")}
            if m.get("role") == "assistant" and i != last else m for i, m in enumerate(messages)]  # fmt: skip


def _cut(n_users: int, keep: int, step: int) -> int:
    """How many of the oldest user turns lose their bulk: the newest keep .. keep + step - 1 turns stay whole."""
    return (max(0, n_users - keep) // step) * step


JOINTS_HEADER = "Arm joint angles, radians, for context; not commandable:"
JOINT_LINE = re.compile(r"^(left|right)_joint\d+=")
CALIBRATION_PREFIX = "Camera calibration: {"
TEXT_TRIMMED = "[earlier joint angles and camera calibration omitted to save context]"


def _trim_observation(text: str) -> str:
    """Drop the per-turn joint-angle block and camera-calibration line; every other line (state, arrival, results,
    partner messages) is kept as it is."""
    lines, out, trimmed, in_joints = text.split("\n"), [], False, False
    for line in lines:
        if line == JOINTS_HEADER:
            in_joints, trimmed = True, True
            continue
        if in_joints and JOINT_LINE.match(line):
            continue
        in_joints = False
        if line.startswith(CALIBRATION_PREFIX):
            trimmed = True
            continue
        out.append(line)
    if trimmed:
        out.append(TEXT_TRIMMED)
    return "\n".join(out)


def trimmed_text(messages: list, keep: int, step: int) -> list:
    """FRUIT_ROBOT_TEXT_TRIM (opt-in, with the image window's cut): in the oldest user turns the
    joint angles and camera calibration are removed (_trim_observation), and the assistant replies before the first
    kept turn lose their plain ``reasoning`` copy (``reasoning_details`` and tool calls stay). Wire copy only."""
    users = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    cut = _cut(len(users), keep, step)
    if not cut:
        return messages
    first_kept = users[cut]
    out = list(messages)
    for i in users[:cut]:
        content = out[i].get("content")
        if isinstance(content, list):
            out[i] = dict(out[i], content=[dict(p, text=_trim_observation(p["text"])) if p.get("type") == "text" else p
                                          for p in content])  # fmt: skip
        elif isinstance(content, str):
            out[i] = dict(out[i], content=_trim_observation(content))
    for i in range(first_kept):
        if out[i].get("role") == "assistant" and "reasoning" in out[i] and out[i].get("reasoning_details"):
            out[i] = {k: v for k, v in out[i].items() if k != "reasoning"}
    return out


OBSERVATION_HEADER = re.compile(r"^\n--- observation \(turn (\d+)\) ---\n")
IMAGE_INDEX_LINE = re.compile(r"^image \d+: (\[image turn (\d+) [^\]]*\])$")


def windowed_flat(prompt, paths: list, keep: int, step: int, trim: bool):
    """The flat history (a CachedPrompt of model_robot) under the native image window's rule (every
    agent the same history as Argon): the full text history; the camera images of the newest keep .. keep + step - 1
    turns, each sent right after its own turn's observation block (so it stays in the cached prefix until the cut
    moves, ``step`` turns at a time, _cut); with ``trim`` the joint angles and camera calibration of the older turns are
    removed (_trim_observation). ``paths``: the attached images in the index's order (model_robot renders at least
    keep + step - 1 turns of them, ``image_turns_needed``). Returns (CachedPrompt, []): no image follows the index."""
    from cooke.agents.openrouter_provider import CachedPrompt

    blocks = list(prompt.blocks)
    turn_block = {}
    for i, block in enumerate(blocks):
        match = OBSERVATION_HEADER.match(block)
        if match:
            turn_block[int(match.group(1))] = i
    if not turn_block:
        return prompt, paths
    cut = _cut(max(turn_block), keep, step)
    lines = prompt.index.split("\n")
    named = [m for m in (IMAGE_INDEX_LINE.match(line) for line in lines) if m]
    if len(named) != len(paths):
        raise ValueError("Camera index does not match the attached images")
    inline, index = {}, [lines[0]]
    for match, path in zip(named, paths):
        turn = int(match.group(2))
        if turn > cut and turn in turn_block:
            inline.setdefault(turn_block[turn], []).append(path)
            index.append(f"image {len(index)}: {match.group(1)}")
    if len(index) == 1:
        index.append("none")
    index.append(lines[-1])
    if trim:
        for turn, i in turn_block.items():
            if turn <= cut:
                header = OBSERVATION_HEADER.match(blocks[i]).group(0)
                blocks[i] = header + _trim_observation(blocks[i][len(header) :])
    points = set(prompt.breakpoints)
    for old in (cut, cut - step):
        if old > 0 and old + 1 in turn_block and turn_block[old + 1] > 0:
            points.add(turn_block[old + 1] - 1)
    return CachedPrompt(blocks, "\n".join(index), sorted(points), inline), []


class AstraProvider:
    """GPT-6 Astra (medium) via OpenRouter with explicit caching and a per-run spend cap (module docstring)."""

    name = "astra"

    def __init__(self, inputs_dir, max_cost_usd=DEFAULT_MAX_COST_USD, effort=None, model=None, cache_mode=None,
                 timeout_s=180.0, image_window=None, text_window=None, text_trim=False, reasoning_trim=False,
                 history=None, **policy_kw):  # fmt: skip
        """``cache_mode``: CACHE_MODES (None: ``explicit`` for OpenAI models, ``native`` history for Gemini);
        ``meter`` (in ``policy_kw``): a ready SpendMeter (its own cap, reserve and cost rule) instead of a plain one;
        ``image_window`` / ``text_window`` ("keep,step" or None), ``text_trim``, ``reasoning_trim``: the history rule
        (HISTORY_KEYS, from the run's experiment); ``history``: one of HISTORY_RULES (None: settings.yaml
        robot.history, the evaluation's native-compact; a window or trim then is refused, it belongs to window-v1).
        native-compact's numbers always come from settings.yaml (history_setting)."""
        from cooke.agents import openrouter_provider as orp
        from cooke.runtime.run_spec import robot_effort

        setting = history_setting()
        history = history or setting["rule"]
        if history not in HISTORY_RULES:
            raise ValueError(f"robot history must be one of {', '.join(HISTORY_RULES)}, not {history!r}")
        if history != WINDOW_HISTORY and (image_window or text_window or text_trim or reasoning_trim):
            raise ValueError(f"{history} sends the whole history: no image_window, text_window, text_trim or "
                             f"reasoning_trim (those are {WINDOW_HISTORY}'s)")  # fmt: skip

        effort = effort or robot_effort()
        self.meter = policy_kw.pop("meter", None) or orp.SpendMeter(float(max_cost_usd))
        self.policy = orp.OpenRouterPolicy(
            model=model or orp.MODEL, reasoning_effort=effort, timeout_s=timeout_s, meter=self.meter, **policy_kw
        )
        family = next((f for f in ("google", "anthropic") if self.policy.model.startswith(f + "/")), "openai")
        self.cache_mode = cache_mode or CACHE_MODES[family][0]
        if self.cache_mode not in CACHE_MODES[family]:
            modes = ", ".join(CACHE_MODES[family])
            raise ValueError(f"cache mode {self.cache_mode!r} for {self.policy.model}: one of {modes}")
        own = self.cache_mode == "native" or family != "google"
        frames = history == FRAME_HISTORY and own
        compact = history == COMPACT_HISTORY and own
        self.native_history = self.cache_mode == "native" or frames or compact
        self.policy.metadata["request_timeout_s"] = self.policy.timeout_s
        if self.native_history and not (frames or compact) and (self.policy.api != "chat" or family != "google"):
            raise ValueError("Native robot history currently supports Google chat models only")
        self._messages, self._blocks, self._labels = [], (), set()
        self._pending_reply, self._call_id = None, None
        self._last_input_tokens, self._calls = 0, 0
        self.evictions: list[dict] = []
        self.frame_history = frames
        self.frame_turns_back = FRAME_TURNS_BACK if frames else None
        self.history_compact = tuple(setting[k] for k in COMPACT_KEYS) if compact else None
        self.compactions: list[dict] = []
        self._omitted = 0
        self._refused = 0
        if compact:
            max_turns, keep_turns, keep_images = self.history_compact
            numbers = f"{max_turns}-{keep_turns}-{keep_images}"
            self.policy.metadata["history_format"] = f"native-{self.policy.api}-compact-{numbers}"
            self.policy.metadata["history_rule"] = COMPACT_HISTORY
            self.policy.metadata["history_compact"] = dict(zip(COMPACT_KEYS, self.history_compact))
            self.policy.transport_deviations.append(
                f"History {COMPACT_HISTORY} (settings.yaml robot.history): the model's own native conversation, "
                "append-only: per decision turn one user message with that turn's camera images (current frame of "
                "each camera) and its observation text (robot state and events), then the reply as returned (tool "
                "call, reasoning records) and its tool result. When the history holds more than "
                f"{max_turns} observation messages it is compacted once to the system message, the goal and a note, "
                f"and the last {keep_turns} turns, camera images only in the last {keep_images} observations, older "
                "replies without reasoning and older observations without the instruction line, joint angles and "
                "camera calibration (the Canape rule); then append-only again. Cache points (Claude, Astra): "
                "the last part of the newest and the previous observation message; Argon: implicit. "
                f"{self.policy.max_output_tokens} output tokens per call."
            )
        if frames:
            self.policy.metadata["history_format"] = f"native-{self.policy.api}-{FRAME_HISTORY}"
            self.policy.transport_deviations.append(
                f"History {FRAME_HISTORY} (settings.yaml robot.history): the model's own native conversation, "
                "append-only (its replies with their reasoning records, tool calls and results; per turn its sim time "
                "and events), no image and no robot state in a history turn; the newest user message ends with the "
                "latest robot state and the camera images of the latest observation and of the observations "
                f"{FRAME_TURNS_BACK[1]} and {FRAME_TURNS_BACK[0]} turns before it, named with their sim time; "
                f"{self.policy.max_output_tokens} output tokens per call."
            )
        elif self.native_history and not compact:
            self.policy.metadata["history_format"] = "native-tools-all-views-v1"
            self.policy.transport_deviations.append(
                "Native assistant/tool messages preserve reasoning details; camera views remain in their original "
                "messages and are attached once per observation instead of the rolling two-turn image window."
            )
        elif family == "google" and not compact:
            self.policy.metadata["history_format"] = f"flat-{self.cache_mode}"
        self.image_window = window_pair(image_window) if self.native_history or family != "google" else None
        self.flat_window = bool(self.image_window) and not self.native_history
        self.image_turns_needed = sum(self.image_window) - 1 if self.flat_window else None
        if self.flat_window:
            self.policy.metadata["history_format"] = "flat-window-v1"
            self.policy.transport_deviations.append(
                "Flat history with the native history's image window: each kept turn's camera images follow that "
                "turn's observation block (inside the cached prefix) instead of the last two turns' images after the "
                "image index."
            )
        if self.image_window:
            keep, step = self.image_window
            self.policy.metadata["image_window"] = dict(keep_turns=keep, step_turns=step)
            self.policy.transport_deviations.append(
                f"Opt-in image window (FRUIT_ROBOT_IMAGE_WINDOW={keep},{step}): the full text history is sent, but camera "
                f"images of user turns older than the newest {keep}-{keep + step - 1} are replaced by a short text note, "
                f"dropped {step} turns at a time so the cached prefix changes only every {step} calls."
            )
        self.text_trim = bool(self.image_window) and bool(text_trim)
        self.text_window = window_pair(text_window, "text_window") if self.native_history else None
        self.reasoning_trim = self.native_history and bool(reasoning_trim)
        if self.reasoning_trim:
            self.policy.metadata["reasoning_trim"] = True
            self.policy.transport_deviations.append(
                "Opt-in reasoning trim (FRUIT_ROBOT_REASONING_TRIM=1): every assistant reply but the latest is sent "
                "without its reasoning text and reasoning_details (tool calls, notes, results and observations are kept)."
            )
        if self.text_window:
            keep, step = self.text_window
            self.policy.metadata["text_window"] = [keep, step]
            self.policy.transport_deviations.append(
                f"Opt-in text window (FRUIT_ROBOT_TEXT_WINDOW={keep},{step}): user turns older than the newest "
                f"{keep}-{keep + step - 1} are left out with their calls and results, {step} at a time; the goal and a "
                "note on the omitted turns open the first kept turn."
            )
        windowed = self.native_history or family != "google"
        if windowed and text_trim and not self.image_window:
            raise ValueError("text_trim uses the image window's cut: set image_window too")
        if self.text_trim:
            self.policy.metadata["text_trim"] = True
            self.policy.transport_deviations.append(
                "Opt-in text trim (FRUIT_ROBOT_TEXT_TRIM=1): in the same old turns the joint angles and camera "
                "calibration are removed"
                + (
                    " and assistant replies drop their plain reasoning copy (reasoning_details, tool calls, results, "
                    "state, arrival checks and partner messages are kept)."
                    if self.native_history
                    else " (calls, results, state, arrival checks and partner messages are kept)."
                )
            )
        self.inputs_dir = Path(inputs_dir)
        self.tool_description = ex.ACT_DESCRIPTION
        self.images = 0
        self.requests_dir = None
        self.policy.request_observer = self._observe
        self.policy.response_observer = self._observe_response
        self._logged = 0
        self.metadata = dict(
            self.policy.metadata, effort=effort, max_cost_usd=float(self.meter.cap_usd), route="openrouter",
            cache_mode=self.cache_mode,
        )  # fmt: skip

    def _observe(self, request, image_paths):
        if self.requests_dir is None:
            return
        self.requests_dir.mkdir(parents=True, exist_ok=True)
        body = json.dumps(_redacted(request), indent=1)
        first = self.requests_dir / "first_request.json"
        if not first.exists():
            first.write_text(body)
        (self.requests_dir / "last_request.json").write_text(body)
        images = [dict(file=Path(p).name, sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest()) for p in image_paths]
        self._call_log(dict(call=self._logged, utc=time.time(), request=_digested(request), images=images))

    def _observe_response(self, payload, latency, error):
        """requests/calls.jsonl: after each request line, its reply (the payload, or the error) and its latency."""
        if self.requests_dir is None:
            return
        row = dict(call=self._logged, utc=time.time(), latency_s=latency)
        if error is not None:
            row["error"] = dict(type=type(error).__name__, message=str(error)[:2000])
        else:
            row["response"] = payload
        self._call_log(row)
        self._logged += 1

    def _call_log(self, row: dict) -> None:
        with open(self.requests_dir / "calls.jsonl", "a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, default=str) + "\n")

    def decide(self, instructions, prompt, jpegs, schema):
        from cooke.agents.openrouter_provider import CachedPrompt, FixedCachePrompt

        paths = _write_images(self.inputs_dir, "astra_input", self.images, jpegs)
        self.images += len(paths)
        tool = dict(type="function", name="act", description=self.tool_description, parameters=schema, strict=True)
        eviction = None
        if self.native_history:
            bounded = self.frame_history or self.history_compact
            if bounded and self._last_input_tokens >= EVICT_AT_TOKENS and self._messages:
                self._messages, eviction = evict_reasoning(self._messages, self._last_input_tokens, EVICT_TO_TOKENS)
                eviction = dict(call=self._calls, tokens_before=self._last_input_tokens, **eviction)
                self.evictions.append(eviction)
                self.policy.metadata["reasoning_evictions"] = list(self.evictions)
            messages, labels = self._native_messages(instructions, prompt, paths)
            compaction = None
            if self.history_compact:
                users = sum(map(_is_user, messages))
                max_turns, keep, keep_images = self.history_compact
                keep = refusal_keep(keep, keep_images, self._refused)
                cut_above = keep if self._refused else max_turns
                messages, done = compact_history(messages, cut_above, keep, keep_images, goal=prompt.blocks[0],
                                                 omitted_before=self._omitted)  # fmt: skip
                if done:
                    compaction = dict(call=self._calls, observations_before=users, observations_after=keep,
                                      omitted_now=users - keep, omitted_total=self._omitted + users - keep,
                                      tokens_before=self._last_input_tokens)  # fmt: skip
                    if self._refused:
                        compaction["refused_before"] = self._refused
                        compaction["forced"] = users <= max_turns
            wire = windowed_images(messages, *self.image_window) if self.image_window else messages
            if self.frame_history:
                wire = frames_wire(messages, prompt.index, paths, self.policy)
            if self.history_compact:
                wire = compact_wire(messages, self.policy)
            if self.image_window and self.text_trim:
                wire = trimmed_text(wire, *self.image_window)
            if self.text_window:
                wire = windowed_text(wire, *self.text_window, goal=prompt.blocks[0])
            if self.reasoning_trim:
                wire = reasoning_trimmed(wire, *self.image_window) if self.image_window else reasoning_trimmed(wire)
            self._calls += 1
            try:
                args, meta = self.policy.decide_tool(prompt, tool, instructions, image_paths=paths, messages=wire)
            except ValueError as exc:
                tokens = (getattr(exc, "meta", None) or {}).get("tokens") or {}
                self._last_input_tokens = int(tokens.get("input") or self._last_input_tokens)
                if eviction is not None and hasattr(exc, "meta"):
                    exc.meta["history_eviction"] = eviction
                if compaction is not None and hasattr(exc, "meta"):
                    exc.meta["history_compaction"] = dict(compaction, committed=False)
                if self.history_compact and is_refusal(getattr(exc, "meta", None)):
                    self._refused += 1
                raise
            self._last_input_tokens = int((meta.get("tokens") or {}).get("input") or 0)
            if eviction is not None:
                meta = dict(meta, history_eviction=eviction)
            if self.policy.api == "chat":
                reply = [meta["assistant_message"]]
                ids = [c.get("id") for c in reply[0].get("tool_calls") or []]
            else:
                reply = reply_items(meta["output_items"])
                ids = [i.get("call_id") for i in reply if i["type"] == "function_call"]
            if len(ids) != 1 or not ids[0]:
                raise ValueError("Native continuation requires one original tool call ID; no action executed")
            self._messages, self._call_id = messages + copy.deepcopy(reply), ids[0]
            self._blocks, self._labels = tuple(prompt.blocks), labels
            self._pending_reply = copy.deepcopy(args)
            self._refused = 0
            if compaction is not None:
                compaction["tokens_after"] = self._last_input_tokens
                self._omitted = compaction["omitted_total"]
                self.compactions.append(compaction)
                self.policy.metadata["history_compactions"] = list(self.compactions)
                meta = dict(meta, history_compaction=compaction)
        else:
            if self.flat_window and isinstance(prompt, CachedPrompt):
                prompt, paths = windowed_flat(prompt, paths, *self.image_window, self.text_trim)
            if self.policy.model.startswith("google/"):
                blocks = getattr(prompt, "blocks", None)
                if self.cache_mode == "explicit-fixed" and blocks:
                    prompt = FixedCachePrompt(blocks[0], "\n".join([*blocks[1:], prompt.index]))
                else:
                    prompt = str(prompt)
            args, meta = self.policy.decide_tool(prompt, tool, instructions, image_paths=paths)
        meta = dict(meta or {})
        meta["metadata"] = dict(self.policy.metadata, transport_deviations=list(self.policy.transport_deviations))
        return args, meta

    def _native_messages(self, instructions, prompt, paths):
        if not hasattr(prompt, "blocks"):
            raise ValueError("Native robot history requires recorded conversation blocks")
        blocks = tuple(prompt.blocks)
        if blocks[: len(self._blocks)] != self._blocks:
            raise ValueError("Robot conversation changed; start a fresh provider for a new episode")
        chat = self.policy.api == "chat"
        messages = list(self._messages) if self._messages else [{"role": "system", "content": instructions}] * chat
        if chat and messages[0]["content"] != instructions:
            raise ValueError("System instructions changed within a native conversation")
        fresh = list(blocks[len(self._blocks) :])
        if self._pending_reply is not None:
            if (
                len(fresh) < 2
                or not fresh[0].startswith("--- your tool call ---\n")
                or not fresh[1].startswith("--- tool result ---\n")
            ):
                raise ValueError("Previous action has no recorded execution result yet")
            actual = json.loads(fresh[0].split("\n", 1)[1])
            if actual != self._pending_reply:
                raise ValueError("Execution result does not match the pending model action")
            result = fresh[1].split("\n", 1)[1]
            messages.append(
                {"role": "tool", "tool_call_id": self._call_id, "content": result}
                if chat
                else {"type": "function_call_output", "call_id": self._call_id, "output": result}
            )
            fresh = fresh[2:]
        if any(b.startswith(("--- your tool call ---", "--- tool result ---")) for b in fresh):
            raise ValueError("Unpaired execution record in native conversation")
        labels = re.findall(r"^image \d+: (.+)$", prompt.index, re.MULTILINE)
        if len(labels) != len(paths) or len(set(labels)) != len(labels):
            raise ValueError("Camera labels do not match the recorded attachments")
        if self.frame_history:
            text = "\n".join(fresh) or "(no new observation: asked again on the same one)"
            messages.append({"role": "user", "content": [{"type": "text" if chat else "input_text", "text": text}]})
            return messages, self._labels
        unseen = [(label, path) for label, path in zip(labels, paths) if label not in self._labels]
        if self.history_compact:
            api = "chat" if chat else "responses"
            text = "\n".join(fresh)
            if unseen:
                listed = [f"image {i + 1}: {label}" for i, (label, _) in enumerate(unseen)]
                text += "\n" + "\n".join(["--- camera images in this message (this observation's current frames) ---",
                                          *listed])  # fmt: skip
            content = [self.policy._image_part(path, api) for _, path in unseen]
            content.append({"type": "text" if chat else "input_text", "text": text.strip("\n") or COMPACT_REASK})
            messages.append({"role": "user", "content": content})
            return messages, self._labels | set(labels)
        index = "\n".join(
            [
                "Camera attachments in this message:",
                *[f"image {i + 1}: {label}" for i, (label, _) in enumerate(unseen)],
                "Earlier views remain in their original messages.",
            ]
        )
        content = self.policy._content("\n".join([*fresh, index]), [path for _, path in unseen], "chat")
        messages.append({"role": "user", "content": content})
        return messages, self._labels | set(labels)

    def spend_summary(self) -> dict:
        return self.meter.summary()


class ScriptedProvider:
    """model_robot_eef.StandIn behind the provider interface (free)."""

    name = "scripted"

    def __init__(self, item="tomato", destination="cutting_board"):
        from cooke.evaluation import metric_checks

        if metric_checks.standin_plan():
            metric_checks.install_ladder()
        from cooke.robot.model_robot_eef import StandIn

        self.standin = StandIn(item, destination)
        self.metadata = dict(self.standin.metadata, route="local")
        self.calls = 0

    @property
    def privileged(self):
        return self.standin.privileged

    @privileged.setter
    def privileged(self, value):
        self.standin.privileged = value

    def decide(self, instructions, prompt, jpegs, schema):
        self.calls += 1
        args, meta = self.standin.decide(instructions, prompt, jpegs, schema)
        return args, dict(meta, tokens=dict({k: 0 for k in TOKEN_KEYS}, cost_usd=0.0))

    def spend_summary(self) -> dict:
        return dict(calls=self.calls, cost_usd=0.0)


def make_provider(name: str, inputs_dir, *, max_cost_usd=DEFAULT_MAX_COST_USD, api_model=None, **kw):
    """``api_model``: the OpenRouter model id the run's experiment names (agents.robot.api_model; the evaluation always
    names one): the chat API without the namespace wrapper. ``kw`` may hold the history rule (HISTORY_KEYS), which only
    the OpenRouter routes take."""
    history = {k: kw.pop(k) for k in HISTORY_KEYS if k in kw}
    if api_model and name in PAID_OPENROUTER:
        return AstraProvider(
            inputs_dir, max_cost_usd=max_cost_usd, model=api_model, api="chat", tool_namespace=None, **history, **kw
        )
    if name == "astra":
        return AstraProvider(inputs_dir, max_cost_usd=max_cost_usd, **history, **kw)
    if name == "sol-openrouter":
        return AstraProvider(inputs_dir, max_cost_usd=max_cost_usd, model="openai/gpt-6.1-sol", **history, **kw)
    if name in ("gemini-openrouter", "opus-openrouter", "fable-openrouter"):
        return AstraProvider(
            inputs_dir, max_cost_usd=max_cost_usd, model=OPENROUTER_MODELS[name], api="chat", tool_namespace=None,
            **history, **kw,
        )
    if name == "scripted":
        return ScriptedProvider(**kw)
    raise ValueError(f"--robot-model must be one of {', '.join(PROVIDERS)}, not {name!r}")


def check_provider(name: str) -> None:
    """Fail at launch, before any service starts: an unknown provider, no OpenRouter key (the key is read, never
    printed or sent)."""
    if name not in PROVIDERS:
        raise ValueError(f"--robot-model must be one of {', '.join(PROVIDERS)}, not {name!r}")
    if name in PAID_OPENROUTER:
        from cooke.agents.openrouter_provider import read_key

        try:
            read_key()
        except RuntimeError as exc:
            raise ValueError(f"--robot-model {name}: {exc} (or --robot-model scripted, free)") from None
