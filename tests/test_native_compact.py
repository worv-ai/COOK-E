"""The evaluation's robot history native-compact (settings.yaml robot.history; model_robot_providers.COMPACT_HISTORY),
free (a stubbed transport, no network): 40 consecutive decisions (one refused re-ask) through model_robot's prompt and
the real provider, for every OpenRouter request format (Argon chat, Astra chat = the evaluation's route, Astra
Responses, Opus 5.5, Fable 5.2). Request k+1 starts byte-for-byte with the whole request k (its images included)
except at a compaction, which happens exactly when the history holds more than max_turns observations; every
non-message field is the same on every call; each turn's message carries that turn's own three camera frames.
Also: every task's paid robot construction path resolves to native-compact.

``python tests/test_native_compact.py --report out.json`` writes one row per consecutive pair of requests.
"""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

from tests import test_frame_history as fh  # noqa: E402
from cooke.robot import model_robot as mr  # noqa: E402
from cooke.robot import model_robot_eef as me  # noqa: E402
from cooke.robot import model_robot_providers as mp  # noqa: E402
from cooke.runtime.run_spec import load_experiment, robot_max_output_tokens, write_evaluation  # noqa

N = 40
COMPACT = dict()
AGENTS = ("argon", "astra-chat", "astra", "opus-5.5", "fable-5.2")
TASKS = ("sandwich", "cleanup", "fruit-skewer", "canape", "smores")
EVAL_AGENTS = {"argon": "gemini-openrouter", "astra": "astra", "opus-5.5": "opus-openrouter",
               "fable-5.2": "fable-openrouter"}  # fmt: skip


def messages_of(body):
    return body[fh.messages_key(body)]


def rest_of(body):
    return {k: v for k, v in body.items() if k != fh.messages_key(body)}


def users_of(messages):
    return [i for i, m in enumerate(messages) if m.get("role") == "user"]


def images_of(message):
    return [p for p in message["content"] if p.get("type") in ("image_url", "input_image")]


def image_data(part) -> bytes:
    url = part["image_url"]["url"] if isinstance(part["image_url"], dict) else part["image_url"]
    return base64.b64decode(url.split(",", 1)[1])


def text_of(message) -> str:
    return "\n".join(p["text"] for p in message["content"] if "text" in p)


def frame(k: int, camera: str) -> bytes:
    """fh.drive's JPEG stand-in of decision k's camera."""
    return hashlib.sha256(f"{k}{camera}".encode()).digest() * 8


def expected_compactions(n: int, max_turns: int, keep: int) -> list[int]:
    """0-based requests that compact: every call adds one observation (user) message, the re-ask too."""
    out, users = [], 0
    for k in range(n):
        users += 1
        if users > max_turns:
            out.append(k)
            users = keep
    return out


def prefix_rows(bodies: list) -> list[dict]:
    """Per consecutive pair: whether request k+1's messages start with ALL of request k's (unmarked; raw too), and
    whether every other field is the same."""
    rows = []
    for k, (a, b) in enumerate(zip(bodies, bodies[1:])):
        row = dict(k=k + 1, rest_same=rest_of(a) == rest_of(b))
        for name, (x, y) in dict(raw=(a, b), unmarked=(fh.strip_markers(a), fh.strip_markers(b))).items():
            sa, sb = json.dumps(messages_of(x)), json.dumps(messages_of(y))
            row[name] = sb.startswith(sa[:-1])
            row[name + "_bytes"] = len(sa)
        rows.append(row)
    return rows


class NativeCompactTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_the_evaluation_uses_native_compact(self):
        setting = mp.history_setting()
        self.assertEqual(setting, dict(rule=mp.COMPACT_HISTORY, max_turns=24, keep_turns=12, keep_images=2))
        self.assertEqual(robot_max_output_tokens(), 8192)
        for agent in AGENTS:
            with self.subTest(agent=agent):
                extra = {"api_model": fh.API_MODELS[agent]} if agent in fh.API_MODELS else {}
                p = mp.make_provider(fh.AGENTS[agent], Path(self.tmp.name), max_cost_usd=1, key=fh.KEY, **extra)
                self.assertEqual(p.history_compact, (24, 12, 2))
                self.assertFalse(p.frame_history)
                self.assertTrue(p.native_history)
                self.assertEqual(p.metadata["history_format"], f"native-{p.policy.api}-compact-24-12-2")
                self.assertEqual(p.metadata["history_rule"], mp.COMPACT_HISTORY)
                self.assertEqual(p.metadata["reasoning_effort"], "medium")
                self.assertEqual(p.policy.max_output_tokens, 8192)
        with self.assertRaises(ValueError):
            mp.make_provider("astra", Path(self.tmp.name), max_cost_usd=1, key=fh.KEY, image_window="3,6")

    def test_requests_are_append_only_between_compactions(self):
        max_turns, keep, keep_images = mp.history_setting()["max_turns"], 12, 2
        at = expected_compactions(N, max_turns, keep)
        self.assertEqual(at, [24, 37])
        for agent in AGENTS:
            with self.subTest(agent=agent):
                providers = []
                bodies = fh.drive(agent, COMPACT, Path(self.tmp.name), n=N, providers=providers)
                provider = providers[0]
                self.assertEqual(len(bodies), N)
                chat = fh.messages_key(bodies[0]) == "messages"
                rows = prefix_rows(bodies)
                self.assertEqual([r["k"] for r in rows if not r["unmarked"]], at, agent)
                if agent == "argon":
                    self.assertEqual([r["k"] for r in rows if not r["raw"]], at)
                self.assertTrue(all(r["rest_same"] for r in rows))
                for k in at:
                    before, after = messages_of(bodies[k - 1]), messages_of(bodies[k])
                    if chat:
                        self.assertEqual(after[0], before[0])
                        self.assertEqual(after[0]["role"], "system")
                    first = after[users_of(after)[0]]
                    self.assertEqual(first["content"][0]["text"], "Goal: make the canapes")
                    self.assertEqual(first["content"][1]["text"], mp.COMPACT_NOTE.format(n=k + 1 - keep))
                    users = users_of(after)
                    self.assertEqual(len(users), keep)
                    with_images = [i for i in users if images_of(after[i])]
                    self.assertEqual(with_images, users[-keep_images:])
                    texts = [text_of(after[i]) for i in users]
                    for t in texts[:-1]:
                        self.assertFalse([ln for ln in t.split("\n") if ln.startswith(mp.OLD_TURN_LINES)], t[:200])
                    self.assertIn(mp.JOINTS_HEADER, texts[-1])
                    self.assertIn("Camera calibration: ", texts[-1])
                    self.assertIn("Instruction: make the canapes", texts[-1])
                    self.assertIn("left_x=0.1", texts[0])
                    self.assertIn("The person said", texts[0])
                    if chat:
                        replies = [m for m in after if m.get("role") == "assistant"]
                        self.assertEqual(len(replies), keep - 1)
                        self.assertFalse([m for m in replies[:-1] if mp.reasoning_records(m)])
                        self.assertTrue(mp.reasoning_records(replies[-1]))
                    else:
                        kinds = [m.get("type") for m in after]
                        self.assertEqual(kinds.count("function_call"), keep - 1)
                        self.assertEqual(kinds.count("reasoning"), 1)
                        self.assertEqual(kinds[-4:], ["reasoning", "function_call", "function_call_output", None])
                last = messages_of(bodies[-1])
                seen = 0
                for k, body in enumerate(bodies):
                    msgs = messages_of(body)
                    newest = msgs[users_of(msgs)[-1]]
                    if k - 1 in fh.REASK:
                        self.assertEqual(fh.strip_markers(newest["content"]), [{"type": "text" if chat else "input_text",
                                                              "text": mp.COMPACT_REASK}])  # fmt: skip
                        continue
                    decision = int(re.search(r'"hello (\d+)"', text_of(newest)).group(1))
                    self.assertEqual(decision, k)
                    self.assertEqual([image_data(p) for p in images_of(newest)], [frame(k, c) for c in me.CAMERAS])
                    self.assertEqual(newest["content"][-1]["type"], "text" if chat else "input_text")
                    self.assertIn(f"[image turn {k + 1 - (k > max(fh.REASK))} {me.CAMERAS[0]}]", text_of(newest))
                    seen += 1
                self.assertEqual(seen, N - len(fh.REASK))
                msgs = messages_of(bodies[23])
                self.assertEqual(sum(bool(images_of(msgs[i])) for i in users_of(msgs)), 24 - len(fh.REASK))
                self.assertNotIn(mp.IMAGE_OMITTED, json.dumps(msgs))
                for k, body in enumerate(bodies):
                    msgs = messages_of(body)
                    marked = [(i, j) for i, m in enumerate(msgs) if isinstance(m.get("content"), list)
                              for j, p in enumerate(m["content"]) if any(x in p for x in fh.MARKERS)]  # fmt: skip
                    if agent == "argon":
                        self.assertEqual(marked, [])
                        continue
                    users = users_of(msgs)
                    self.assertEqual(marked, [(i, len(msgs[i]["content"]) - 1) for i in users[-2:]])
                    if k and k not in at:
                        self.assertEqual(users[-2], len(messages_of(bodies[k - 1])) - 1)
                self.assertEqual([c["call"] for c in provider.compactions], at)
                self.assertTrue(all(c["observations_before"] == max_turns + 1 and c["observations_after"] == keep
                                    for c in provider.compactions))  # fmt: skip
                self.assertEqual([c["omitted_total"] for c in provider.compactions], [13, 26])
                self.assertTrue(all(c["tokens_before"] > 0 and c["tokens_after"] > 0 for c in provider.compactions))
                self.assertEqual(provider.policy.metadata["history_compactions"], provider.compactions)
                self.assertEqual(provider.evictions, [])
                if chat:
                    self.assertEqual(bodies[-1]["max_completion_tokens"], robot_max_output_tokens())
                    replies = [m for m in last if m.get("role") == "assistant"]
                    self.assertTrue(mp.reasoning_records(replies[-1]))
                    self.assertEqual(replies[-1]["reasoning_details"][0]["data"], f"sig-{N - 2}" * 200)
                else:
                    self.assertEqual(bodies[-1]["include"], ["reasoning.encrypted_content"])
                    self.assertEqual(bodies[-1]["max_output_tokens"], robot_max_output_tokens())
                    self.assertEqual(bodies[-1]["prompt_cache_options"], {"mode": "explicit"})
                    self.assertTrue(all("status" not in m and "id" not in m for m in last
                                        if m.get("type") == "function_call"))  # fmt: skip
                self.assertEqual(bodies[-1]["reasoning"], {"effort": "medium"})

    def test_a_failed_call_at_a_compaction_is_not_recorded(self):
        """A billed unusable reply executes nothing and commits nothing (its meta says so): the stored history stays
        uncompacted, so the next call compacts it the same way."""
        from cooke.agents import openrouter_provider as orp

        bad = {24}
        orig = fh.reply

        def reply(api, model, k, args):
            out = orig(api, model, k, args)
            if k in bad:
                out["choices"][0].update(finish_reason="length")
                out["choices"][0]["message"]["tool_calls"] = []
            return out

        providers = []
        with mock.patch.object(fh, "reply", reply):
            with self.assertRaises(orp.UnusableAnswer) as caught:
                fh.drive("argon", COMPACT, Path(self.tmp.name), n=N, providers=providers)
        self.assertEqual(caught.exception.meta["history_compaction"]["committed"], False)
        self.assertEqual(providers[0].compactions, [])
        self.assertEqual(sum(m.get("role") == "user" for m in providers[0]._messages), 24)

    def test_canape_canapeteam_compaction_is_unchanged(self):
        """The shared compact_history with no goal is the for chat messages (collab_partner's own copy)."""
        from scripts.run.canape import collab_partner as cp

        def obs(k):
            text = "\n".join([f"--- observation (turn {k}) ---", "Instruction: make nine canapes", "left_x=0.1",
                              "Arm joint angles, radians, for context; not commandable:", "left_joint1=0.6",
                              'Camera calibration: {"cameras": {}}'])  # fmt: skip
            return {"role": "user", "content": [{"type": "text", "text": text},
                                                {"type": "image_url", "image_url": {"url": "x"}}]}  # fmt: skip

        messages = [{"role": "system", "content": "sys"}]
        for k in range(30):
            messages += [obs(k), {"role": "assistant", "content": None, "reasoning": f"t{k}",
                                  "reasoning_details": [{"data": "s"}], "tool_calls": [{"id": f"c{k}"}]},
                         {"role": "tool", "tool_call_id": f"c{k}", "content": "ok"}]  # fmt: skip
        self.assertEqual(mp.compact_history(messages, 24, 12, 2), cp.compact_history(messages, 24, 12, 2))
        self.assertEqual(mp.compact_history(messages[:10], 24, 12, 2), (messages[:10], False))


class EveryTaskResolvesToNativeCompact(unittest.TestCase):
    """Each task's paid H-R robot construction (no simulation, no model call): the provider the runner builds from
    the evaluation experiment uses native-compact for every agent."""

    def check(self, provider, agent):
        self.assertEqual(provider.metadata["history_rule"], mp.COMPACT_HISTORY, agent)
        self.assertEqual(provider.metadata["history_format"], f"native-{provider.policy.api}-compact-24-12-2")
        self.assertEqual(provider.history_compact, (24, 12, 2))

    def test_sandwich_fruit_smores(self):
        """hybrid_run, fruit_skewer.collab and smores/run: ModelRobotControl(provider_history=history_settings(args or
        settings), api_model) -> make_provider(route, ..., **provider_history, api_model) (model_robot._start_run)."""
        for task in ("sandwich", "fruit-skewer", "smores"):
            for agent, route in EVAL_AGENTS.items():
                with self.subTest(task=task, agent=agent), tempfile.TemporaryDirectory() as folder:
                    spec = load_experiment(write_evaluation(task, "latency-aware-comm-on", agent, folder))
                    self.assertEqual(spec["robot_model"], route)
                    provider = mp.make_provider(route, Path(folder) / "inputs", max_cost_usd=60, key=fh.KEY,
                                                **mr.history_settings(spec), api_model=spec["robot_api_model"])
                    self.check(provider, agent)

    def test_cleanup(self):
        """cleanup/benchmark.py's argv -> cleanup_collab.parse_args -> its make_provider call (cache_mode, meter)."""
        from scripts.run.cleanup import benchmark as cleanup_benchmark
        from scripts.run.cleanup import cleanup_collab
        from cooke.agents import openrouter_provider as orp

        for agent in EVAL_AGENTS:
            with self.subTest(agent=agent), tempfile.TemporaryDirectory() as folder:
                path = write_evaluation("cleanup", "latency-free-comm-on", agent, folder)
                args = argparse.Namespace(
                    experiment=path, layout=None, pnp_fallback=False, setting=None, condition="collab", out=Path("/out"),
                    seed=401, language=None, robot_model=None, human_policy=None,
                    validate=False, cleanup_config=None, talker=None, timing=load_experiment(path)["timing"],
                    human_endpoint="openrouter", recipe=None, robot_max_cost_usd=None,
                )  # fmt: skip
                argv, _, _ = cleanup_benchmark.command(args)
                a = cleanup_collab.parse_args(argv[argv.index("--layout"):] if "--layout" in argv else argv[2:])
                meter = orp.SpendMeter(a.robot_max_cost_usd, reserve_calls=3, require_cost=True)
                provider = mp.make_provider(a.robot_model, Path(folder) / "robot", max_cost_usd=a.robot_max_cost_usd,
                                            cache_mode=a.cache_mode, effort=a.robot_effort, meter=meter,
                                            api_model=a.robot_api_model, key=fh.KEY, **mr.history_settings(a))
                self.check(provider, agent)

    def test_canape(self):
        """canape/campaign.py's environment -> collab_partner.requested_settings -> make_robot's make_provider; its own
        compaction hook stays off in the evaluation (CANAPE_COLLAB_ROBOT_MAX_TURNS=0): the shared rule only."""
        from scripts.run.canape import collab_partner as cp
        from scripts.run.canape import launch as canape_launch

        for agent in EVAL_AGENTS:
            with self.subTest(agent=agent), tempfile.TemporaryDirectory() as folder:
                path = write_evaluation("canape", "latency-free-comm-on", agent, folder)
                args = argparse.Namespace(experiment=path, condition="collab", layout=None, out=Path("/out"),
                                          validate=False, pnp_fallback=False, seed=0, setting=None)  # fmt: skip
                _, env, _ = canape_launch.command(args)
                with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(cp, "REHEARSAL", False), \
                        mock.patch.object(cp, "IDLE_ROBOT", False):  # fmt: skip
                    settings = cp.requested_settings()
                self.assertEqual(settings["robot_max_turns"], 0)
                provider = mp.make_provider(settings["robot_model"], Path(folder) / "inputs", key=fh.KEY,
                                            max_cost_usd=settings["episode_max_usd"],
                                            api_model=settings["robot_api_model"], **mr.history_settings(settings))
                self.check(provider, agent)


def report(path: Path) -> None:
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for agent in AGENTS:
            providers = []
            bodies = fh.drive(agent, COMPACT, Path(tmp), n=N, providers=providers)
            rows = prefix_rows(bodies)
            out[agent] = dict(rows=rows, compactions=providers[0].compactions,
                              history_format=providers[0].metadata["history_format"])  # fmt: skip
            broken = [r["k"] for r in rows if not r["unmarked"]]
            print(f"{agent:10s} requests that do not start with the whole previous request: {broken or 'none'}; "
                  f"other fields always equal: {all(r['rest_same'] for r in rows)}; compactions at "
                  f"{[c['call'] for c in providers[0].compactions]}; last request {rows[-1]['unmarked_bytes']} bytes")
    path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    if "--report" in sys.argv:
        report(Path(sys.argv[sys.argv.index("--report") + 1]))
    else:
        unittest.main()
