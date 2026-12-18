"""The evaluation's robot history frames-v1 (settings.yaml robot.history; model_robot_providers.FRAME_HISTORY):
request k+1 starts with request k up to the newest content, for the four OpenRouter agents' request formats (free: a
stubbed transport, no network). Ported from the cache probe, the rule chosen in
settings.yaml instead of the probe's HRC_ROBOT_HISTORY variable.

``python tests/test_frame_history.py --report out.json`` also diffs consecutive requests of the earlier window rule
(window-v1: image window 3,6 + text trim + reasoning trim) and writes where each one's prefix changes.
"""

import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from cooke.robot import eef_interface as ex
from cooke.robot import model_robot as mr
from cooke.robot import model_robot_eef as me
from cooke.robot import model_robot_providers as mp
from cooke.runtime.run_spec import robot_max_output_tokens

KEY = "sk-or-test-key-never-recorded"
AGENTS = {"argon": "gemini-openrouter", "astra": "astra", "opus-5.5": "opus-openrouter",
          "fable-5.2": "fable-openrouter", "astra-chat": "astra"}
API_MODELS = {"astra-chat": "openai/gpt-6-astra"}
OLD = dict(history=mp.WINDOW_HISTORY, image_window="3,6", text_trim=True, reasoning_trim=True)
NEW = dict(history=mp.FRAME_HISTORY)
MARKERS = ("cache_control", "prompt_cache_breakpoint")
INDEX_START = (ex.IMAGE_INDEX_HEADER, "--- current robot state")
REASK = {6}


def observation(k: int) -> ex.Observation:
    """model_robot._observation's shape: the robot state, then this turn's events."""
    joints = "\n".join(f"{s}_joint{j}={0.01 * (k + j):.4f}" for s in ("left", "right") for j in range(1, 7))
    state = (f"Instruction: make the canapes\nleft_x=0.1{k:03d}\nleft_gripper=0.{k % 10}0\n{mp.JOINTS_HEADER}\n"
             f"{joints}\nCamera calibration: {{\"cam_head\":{{\"t\":{k}}}}}\n"
             f"Env steps remaining before the episode ends: {9000 - 50 * k}")  # fmt: skip
    events = (f"Arrival check for the previous move_eef target: left {k} mm and 0.{k}0 deg away.\n"
              f'The person said (t = {2 * k}.0 s): "hello {k}"')  # fmt: skip
    return ex.Observation(f"{state}\n{events}", state, events)


BIG_INPUT: dict = {}


def reply(api: str, model: str, k: int, args: dict) -> dict:
    tokens_in = BIG_INPUT.get(k, 9000 + k)
    usage_chat = {"prompt_tokens": tokens_in, "prompt_tokens_details": {"cached_tokens": 8000},
                  "completion_tokens": 300, "completion_tokens_details": {"reasoning_tokens": 100}, "cost": 0.01}
    if api == "chat":
        message = {"role": "assistant", "content": None, "refusal": None, "reasoning": f"thinking about step {k} " * 200,
                   "reasoning_details": [{"type": "reasoning.encrypted", "data": f"sig-{k}" * 200, "format": "google"}],
                   "tool_calls": [{"id": f"call_{k}", "type": "function", "index": 0,
                                   "function": {"name": "act", "arguments": json.dumps(args)}}]}  # fmt: skip
        return {"id": f"gen-{k}", "model": model, "provider": "Fake", "usage": usage_chat,
                "choices": [{"finish_reason": "tool_calls", "message": message}]}  # fmt: skip
    return {"id": f"gen-{k}", "model": model, "status": "completed", "provider": "Fake",
            "output": [{"type": "reasoning", "id": f"rs_{k}", "encrypted_content": f"enc-{k}" * 800, "format": "openai",
                        "summary": [], "status": None},
                       {"type": "function_call", "id": f"fc_tmp_{k}", "call_id": f"call_{k}", "name": "act",
                        "namespace": "embodied", "arguments": json.dumps(args), "status": "completed"}],
            "usage": {"input_tokens": tokens_in, "input_tokens_details": {"cached_tokens": 8000},
                      "output_tokens": 300, "output_tokens_details": {"reasoning_tokens": 100}, "cost": 0.01}}  # fmt: skip


def drive(agent: str, rule: dict, folder: Path, n: int = 15, providers: list | None = None) -> list[dict]:
    """``n`` consecutive decisions through model_robot's prompt and the real provider; the request bodies as sent."""
    extra = {"api_model": API_MODELS[agent]} if agent in API_MODELS else {}
    provider = mp.make_provider(AGENTS[agent], folder / agent / "inputs", max_cost_usd=100, key=KEY,
                                base_url="http://127.0.0.1:9/api/v1", **rule, **extra)  # fmt: skip
    bodies, policy = [], provider.policy
    if providers is not None:
        providers.append(provider)
    api = policy.api

    def post(path, body):
        bodies.append(json.loads(json.dumps(body, allow_nan=False)))
        k = len(bodies) - 1
        return reply(api, policy.model, k, dict(tool="move_eef", move_eef=dict(note=f"step {k}"), give_up=None))

    policy._post = post
    control = SimpleNamespace(history=None, image_turns=ex.IMAGE_HORIZON, provider=provider)
    run = SimpleNamespace(conversation=ex.Conversation("make the canapes"), cache_breakpoint=None)
    schema = ex.act_schema(ex.bounds({"left": (-0.3, -0.45, 0.765), "right": (0.3, -0.45, 0.765)}, 0.765))
    asked_again = False
    for k in range(n):
        if not asked_again:
            step = int(round(2.0 * k / me.STEP_S))
            jpegs = {c: hashlib.sha256(f"{k}{c}".encode()).digest() * 8 for c in me.CAMERAS}
            run.conversation.observe(observation(k), step, jpegs)
        prompt, jpegs = mr.ModelRobotControl._prompt(control, run)
        args, _ = provider.decide("You are the robot.", prompt, jpegs, schema)
        asked_again = k in REASK
        run.conversation.answer(dict(args), "Refused: out of reach." if asked_again else f"Accepted: motion {k}.")
    return bodies


def strip_markers(node):
    if isinstance(node, dict):
        return {k: strip_markers(v) for k, v in node.items() if k not in MARKERS}
    if isinstance(node, list):
        return [strip_markers(v) for v in node]
    return node


def first_diff(a, b, path=""):
    """The first path (in a's order) where a and b differ, or None."""
    if type(a) is not type(b):
        return path or "/"
    if isinstance(a, dict):
        for key in a:
            if key not in b:
                return f"{path}/{key} (gone)"
            found = first_diff(a[key], b[key], f"{path}/{key}")
            if found:
                return found
        return None if list(a) == list(b) else f"{path} (keys)"
    if isinstance(a, list):
        for i, (x, y) in enumerate(zip(a, b)):
            found = first_diff(x, y, f"{path}[{i}]")
            if found:
                return found
        return None if len(a) == len(b) else f"{path} (length {len(a)} -> {len(b)})"
    return None if a == b else path


def messages_key(body):
    return "input" if "input" in body else "messages"


def newest_at(body: dict) -> int:
    """The byte offset in json.dumps(body) where its newest content starts: the image index part of the last user
    message (frames-v1 and the flat window rule) or, when the index shares the observation's text part (the native
    window rule), the last message itself; the separator before it not counted."""
    body = copy.deepcopy(body)
    msgs = body[messages_key(body)]
    parts = msgs[-1]["content"] if isinstance(msgs[-1].get("content"), list) else []
    at = next((i for i, p in enumerate(parts) if str(p.get("text", "")).startswith(INDEX_START)), None)
    if at is not None:
        parts[at:] = [SENTINEL]
    else:
        msgs[-1:] = [SENTINEL]
    s = json.dumps(body)
    return len(s[: s.find(json.dumps(SENTINEL))].rstrip(", "))


SENTINEL = "\x00newest"


def pair(prev: dict, nxt: dict) -> dict:
    """Request ``prev`` against the next one: the shared prefix in bytes (as sent, and without the cache markers),
    where prev's newest content starts (newest_at), whether nxt starts with prev up to there, the first differing
    path, and whether every other field (tools, system, model, session_id, ...) is equal."""
    key = messages_key(prev)
    out = dict(rest_same={k: v for k, v in prev.items() if k != key} == {k: v for k, v in nxt.items() if k != key})
    for name, (a, b) in dict(raw=(prev, nxt), unmarked=(strip_markers(prev), strip_markers(nxt))).items():
        sa, sb = json.dumps(a), json.dumps(b)
        lcp = next((i for i, (x, y) in enumerate(zip(sa, sb)) if x != y), min(len(sa), len(sb)))
        end = newest_at(a)
        out[name] = dict(bytes=len(sa), lcp=lcp, newest_at=end, prefix_stable=sb.startswith(sa[:end]))
    out["first_diff"] = first_diff(strip_markers(prev)[key], strip_markers(nxt)[key])
    return out


class FrameHistoryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_frames_v1_is_an_option_with_8192_tokens(self):
        """frames-v1 is no longer the evaluation's rule (settings.yaml robot.history: native-compact); a
        caller still selects it by name."""
        self.assertEqual((mp.history_setting()["rule"], robot_max_output_tokens()), (mp.COMPACT_HISTORY, 8192))
        provider = mp.make_provider("astra", Path(self.tmp.name) / "inputs", max_cost_usd=1, key=KEY, **NEW)
        self.assertTrue(provider.frame_history)
        self.assertIsNone(provider.history_compact)
        with self.assertRaises(ValueError):
            mp.make_provider("astra", Path(self.tmp.name) / "inputs", max_cost_usd=1, key=KEY, image_window="3,6",
                             **NEW)  # fmt: skip

    def test_requests_are_prefix_stable(self):
        for agent in AGENTS:
            with self.subTest(agent=agent):
                bodies = drive(agent, NEW, Path(self.tmp.name))
                self.assertEqual(len(bodies), 15)
                key = messages_key(bodies[0])
                for k, (prev, nxt) in enumerate(zip(bodies, bodies[1:])):
                    row = pair(prev, nxt)
                    self.assertTrue(row["unmarked"]["prefix_stable"], f"{agent} request {k + 1} breaks request {k}'s")
                    self.assertTrue(row["rest_same"])
                last = bodies[-1][key]
                chat = key == "messages"
                user = [m for m in last if m.get("role") == "user"]
                self.assertEqual(len(user), 15)
                images = [p for m in user for p in m["content"] if p.get("type") in ("image_url", "input_image")]
                self.assertEqual(len(images), 3 * len(me.CAMERAS))
                self.assertTrue(all(len(m["content"]) == 1 for m in user[:-1]))
                parts = user[-1]["content"]
                self.assertEqual(len(parts), 2 + len(images))
                self.assertTrue(parts[1]["text"].startswith("--- current robot state"))
                self.assertIn(mp.JOINTS_HEADER, parts[1]["text"])
                self.assertIn("(t = 26.0 s, 2.0 s before the latest)", parts[1]["text"])
                text = json.dumps(last)
                self.assertEqual(text.count("Arm joint angles"), 1)
                self.assertEqual(text.count("Camera calibration"), 1)
                self.assertEqual(text.count("Env steps remaining"), 1)
                self.assertEqual(text.count("The person said"), 14)
                self.assertEqual(text.count("Arrival check"), 14)
                self.assertNotIn(mp.IMAGE_OMITTED, text)
                if chat:
                    replies = [m for m in last if m.get("role") == "assistant"]
                    self.assertEqual(len(replies), 14)
                    self.assertTrue(all(m.get("reasoning_details") and m.get("reasoning") for m in replies))
                    self.assertEqual(bodies[-1]["max_completion_tokens"], robot_max_output_tokens())
                else:
                    kinds = [m.get("type") for m in last]
                    self.assertEqual((kinds.count("reasoning"), kinds.count("function_call"),
                                      kinds.count("function_call_output")), (14, 14, 14))  # fmt: skip
                    self.assertTrue(all("status" not in m and "id" not in m for m in last
                                        if m.get("type") == "function_call"))  # fmt: skip
                    self.assertEqual(bodies[-1]["include"], ["reasoning.encrypted_content"])
                    self.assertEqual(bodies[-1]["max_output_tokens"], robot_max_output_tokens())
                    self.assertEqual(bodies[-1]["prompt_cache_options"], {"mode": "explicit"})
                marked = [(i, j) for i, m in enumerate(last) if isinstance(m.get("content"), list)
                          for j, p in enumerate(m["content"]) if any(x in p for x in MARKERS)]  # fmt: skip
                users = [i for i, m in enumerate(last) if m.get("role") == "user"]
                self.assertEqual(marked, [] if agent == "argon" else [(users[-2], 0), (users[-1], 0)])

    def test_one_batch_eviction_drops_only_reasoning_and_the_prefix_is_stable_again(self):
        """Once a call reports EVICT_AT_TOKENS input, the next request drops the oldest reasoning records in one batch
        (estimate under EVICT_TO_TOKENS); texts, tool calls, results and events stay; later requests are append-only."""
        def strip(node):
            if isinstance(node, list):
                return [strip(v) for v in node if not (isinstance(v, dict) and v.get("type") == "reasoning")]
            if isinstance(node, dict):
                return {k: strip(v) for k, v in node.items() if k not in MARKERS + mp.REASONING_KEYS}
            return node

        for agent in AGENTS:
            with self.subTest(agent=agent), mock.patch.dict(BIG_INPUT, {7: mp.EVICT_AT_TOKENS + 100_000}):
                providers = []
                bodies = drive(agent, NEW, Path(self.tmp.name), providers=providers)
                key = messages_key(bodies[0])
                broken = [k + 1 for k, (a, b) in enumerate(zip(bodies, bodies[1:]))
                          if not pair(a, b)["unmarked"]["prefix_stable"]]  # fmt: skip
                self.assertEqual(broken, [8])
                (ev,) = providers[0].evictions
                self.assertEqual((ev["call"], ev["tokens_before"]), (8, mp.EVICT_AT_TOKENS + 100_000))
                self.assertLess(ev["estimated_tokens_after"], mp.EVICT_TO_TOKENS)
                self.assertGreater(ev["records"], 0)
                before, after = bodies[7][key], bodies[8][key]
                n = len(strip(before)) - 1
                self.assertEqual(strip(after)[:n], strip(before)[:n])
                kept = sum(mp.reasoning_records(m) for m in after)
                self.assertLess(kept, sum(mp.reasoning_records(m) for m in before) + 1)
                self.assertTrue(any(mp.reasoning_records(m) for m in after[-4:]))

    def test_failed_calls_keep_their_usage(self):
        """A billed reply that executes nothing (no tool call: here a finish at the output cap) keeps its tokens and
        finish reason (openrouter_provider.UnusableAnswer.meta, written into the robot's trace and usage rows)."""
        from cooke.agents import openrouter_provider as orp

        provider = mp.make_provider("gemini-openrouter", Path(self.tmp.name) / "f", max_cost_usd=10, key=KEY,
                                    base_url="http://127.0.0.1:9/api/v1", **NEW)  # fmt: skip

        def post(path, body):
            out = reply("chat", provider.policy.model, 0, {})
            out["choices"][0].update(finish_reason="length")
            out["choices"][0]["message"]["tool_calls"] = []
            return out

        provider.policy._post = post
        control = SimpleNamespace(history=None, image_turns=ex.IMAGE_HORIZON, provider=provider)
        run = SimpleNamespace(conversation=ex.Conversation("goal"), cache_breakpoint=None)
        run.conversation.observe(observation(0), 0, {c: b"x" * 64 for c in me.CAMERAS})
        prompt, jpegs = mr.ModelRobotControl._prompt(control, run)
        with self.assertRaises(orp.UnusableAnswer) as caught:
            provider.decide("sys", prompt, jpegs, {"type": "object", "properties": {}, "required": []})
        meta = caught.exception.meta
        self.assertEqual(meta["finish_reason"], "length")
        self.assertEqual((meta["tokens"]["input"], meta["tokens"]["output"], meta["tokens"]["reasoning"]),
                         (9000, 300, 100))  # fmt: skip
        self.assertEqual(provider._last_input_tokens, 9000)

    def test_default_rule_unchanged(self):
        """With history window-v1 the window rule is as before: its first move breaks the prefix. The flat cut
        counts observation turns, so with the re-ask at call 6 it moves at call 9 (not 8); Argon's native cut counts
        user messages (a re-ask adds one), so it moves at calls 8 and 14."""
        bodies = drive("astra", OLD, Path(self.tmp.name), n=10)
        pairs = enumerate(zip(bodies, bodies[1:]))
        moved = [k + 1 for k, (a, b) in pairs if not pair(a, b)["unmarked"]["prefix_stable"]]
        self.assertEqual(moved, [9])
        bodies = drive("argon", OLD, Path(self.tmp.name), n=15)
        pairs = enumerate(zip(bodies, bodies[1:]))
        self.assertEqual([k + 1 for k, (a, b) in pairs if not pair(a, b)["unmarked"]["prefix_stable"]], [8, 14])


def report(path: Path) -> None:
    """Every agent, both rules: one row per consecutive pair of requests."""
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for rule, env in dict(old=OLD, new=NEW).items():
            for agent in AGENTS:
                bodies = drive(agent, env, Path(tmp) / rule, n=15)
                rows = [dict(k=k + 1, **pair(prev, nxt)) for k, (prev, nxt) in enumerate(zip(bodies, bodies[1:]))]
                out[f"{rule}/{agent}"] = rows
                broken = [r["k"] for r in rows if not r["unmarked"]["prefix_stable"]]
                print(f"{rule:4s} {agent:10s} requests whose prefix breaks: {broken or 'none'}; "
                      f"other fields always equal: {all(r['rest_same'] for r in rows)}")  # fmt: skip
                for r in rows:
                    if not r["unmarked"]["prefix_stable"] or not r["raw"]["prefix_stable"]:
                        print(f"     k={r['k']:2d} raw lcp {r['raw']['lcp']} / newest at {r['raw']['newest_at']}; "
                              f"unmarked lcp {r['unmarked']['lcp']} / newest at {r['unmarked']['newest_at']}; "
                              f"first diff {r['first_diff']}")  # fmt: skip
    path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    if "--report" in sys.argv:
        report(Path(sys.argv[sys.argv.index("--report") + 1]))
    else:
        unittest.main()
