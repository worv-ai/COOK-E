"""openrouter transport (openrouter_provider.py) against a local fake HTTP server: request shape, key handling (never
recorded), usage/cost accounting, the per-run spend cap, transient retries, the namespace fallback. No real API call."""

import http.server
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

from cooke.agents import openrouter_provider as orp
from cooke.agents import transient_retry as tr

KEY = "sk-or-v1-TESTKEY0123456789"
TOOL = {
    "type": "function",
    "name": "act",
    "description": "d",
    "parameters": {"type": "object", "properties": {"tool": {"type": "string"}}, "required": ["tool"]},
    "strict": True,
}


def completed(arguments='{"tool": "give_up"}', cost=0.0123, namespace="embodied"):
    item = {"type": "function_call", "id": "fc_1", "call_id": "c1", "name": "act", "arguments": arguments}
    if namespace:
        item["namespace"] = namespace
    return {
        "id": "resp_1",
        "object": "response",
        "model": "openai/gpt-6-astra-20260903",
        "status": "completed",
        "output": [{"type": "reasoning", "id": "r1"}, item],
        "usage": {
            "input_tokens": 5000,
            "input_tokens_details": {"cached_tokens": 4096, "cache_write_tokens": 512},
            "output_tokens": 300,
            "output_tokens_details": {"reasoning_tokens": 200},
            "total_tokens": 5300,
            "cost": cost,
        },
    }


class FakeServer:
    """Answers each POST with the next scripted (status, body); records paths, headers and bodies. ``models``: the
    body of ``GET /models`` (None: 404); the GETs are recorded in ``gets``."""

    def __init__(self, replies, models=None):
        self.replies, self.seen, self.gets = list(replies), [], []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.seen.append(dict(path=self.path, headers=dict(self.headers), body=body))
                status, reply = outer.replies.pop(0)
                self._send(status, reply)

            def do_GET(self):
                outer.gets.append(dict(path=self.path, headers=dict(self.headers)))
                self._send(200 if models is not None else 404, models or {"error": "not found"})

            def _send(self, status, reply):
                data = json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/api/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def no_wait(request_once):
    return tr.call_with_retry(request_once, delays=(0.0, 0.0, 0.0), sleep=lambda s: None)


def chat_reply(cost=0.001):
    """A /chat/completions answer with one act call."""
    return {"id": "g", "model": "google/gemini-4-argon",
            "choices": [{"finish_reason": "tool_calls",
                         "message": {"tool_calls": [{"function": {"name": "act", "arguments": "{}"}}]}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": cost}}  # fmt: skip


class OpenRouterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.image = Path(self.tmp.name) / "001_human_left.jpg"
        self.image.write_bytes(b"\xff\xd8jpeg")
        patcher = mock.patch.object(orp, "call_with_retry", no_wait)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def policy(self, server, **kw):
        kw.setdefault("meter", orp.SpendMeter(80.0))
        return orp.OpenRouterPolicy(key=KEY, base_url=server.url, **kw)

    def test_pinned_route_preserves_session_and_prompt(self):
        policy = orp.OpenRouterPolicy(
            key=KEY, model="google/gemini-4-argon", api="chat", provider_only="google-vertex/global"
        )
        first = policy.request("history", TOOL, "fixed instructions")
        second = policy.request("history\nnext observation", TOOL, "fixed instructions")
        self.assertEqual(first["provider"], {"only": ["google-vertex/global"], "allow_fallbacks": False})
        self.assertEqual(first["session_id"], second["session_id"])
        self.assertEqual(first["messages"][0], second["messages"][0])
        self.assertEqual(second["messages"][1]["content"][0]["text"], "history\nnext observation")
        self.assertNotIn("prompt_cache_options", first)
        self.assertEqual(policy.metadata["cache_policy"], "implicit")

    def test_model_specific_cache_markers(self):
        prompt = orp.CachedPrompt(["fixed", "observation"], "index", [0, 1])
        for model, expected in [
            ("openai/gpt-6.1-sol", "prompt_cache_breakpoint"),
            ("anthropic/claude-opus-5.5", "cache_control"),
            ("google/gemini-4-argon", None),
            ("qwen/qwen3.8-27b", None),
        ]:
            with self.subTest(model=model):
                policy = orp.OpenRouterPolicy(key=KEY, model=model, api="chat")
                body = policy.request(prompt, TOOL, "system")
                part = body["messages"][1]["content"][0]
                self.assertEqual("prompt_cache_options" in body, model.startswith("openai/"))
                for marker in ("prompt_cache_breakpoint", "cache_control"):
                    self.assertEqual(marker in part, marker == expected)
                self.assertEqual(part["text"], "fixed")

    def test_claude_gets_tool_choice_auto(self):
        """Opus 5.5 and Fable 5.1 refuse a forced tool (HTTP 400): the one act function with tool_choice auto, still
        strict and one call at most; every other model keeps the forced choice."""
        prompt = orp.CachedPrompt(["fixed", "observation"], "index", [0, 1])
        for model in ("anthropic/claude-opus-5.5", "anthropic/claude-fable-5.1", "anthropic/claude-fable-5.2"):
            with self.subTest(model=model):
                policy = orp.OpenRouterPolicy(key=KEY, model=model, api="chat", tool_namespace=None)
                body = policy.request(prompt, TOOL, "system")
                self.assertEqual(body["tool_choice"], "auto")
                self.assertEqual([t["function"]["name"] for t in body["tools"]], ["act"])
                self.assertIs(body["tools"][0]["function"]["strict"], True)
                self.assertIs(body["parallel_tool_calls"], False)
                self.assertEqual(body["reasoning"], {"effort": "medium"})
                self.assertNotIn("temperature", body)
                self.assertEqual([("cache_control" in p) for p in body["messages"][1]["content"]], [True, True, False])
                self.assertEqual(policy.metadata["tool_choice"], "auto")
                self.assertEqual(policy.transport_deviations, [orp.AUTO_TOOL_DEVIATION])
        for model in ("openai/gpt-6-astra", "google/gemini-4-argon"):
            with self.subTest(model=model):
                policy = orp.OpenRouterPolicy(key=KEY, model=model, api="chat", tool_namespace=None)
                body = policy.request(prompt, TOOL, "system")
                self.assertEqual(body["tool_choice"], {"type": "function", "function": {"name": "act"}})
                self.assertEqual(policy.metadata["tool_choice"], "forced")
                self.assertEqual(policy.transport_deviations, [])

    def test_claude_text_only_reply_executes_nothing(self):
        text_only = {"id": "g", "model": "anthropic/claude-opus-5.5",
                     "choices": [{"finish_reason": "stop", "message": {"content": "I will wait."}}],
                     "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.002}}  # fmt: skip
        server = FakeServer([(200, text_only), (200, chat_reply())])
        try:
            policy = self.policy(server, model="anthropic/claude-opus-5.5", api="chat", tool_namespace=None)
            with self.assertRaisesRegex(ValueError, "without calling the requested tool"):
                policy.decide_tool("prompt", TOOL, "i")
            value, _ = policy.decide_tool("prompt", TOOL, "i")
        finally:
            server.close()
        self.assertEqual(value, {})
        self.assertEqual(policy.meter.calls, 2)
        self.assertEqual(server.seen[0]["body"]["tool_choice"], "auto")

    def test_native_robot_results_retry_and_camera_history(self):
        from cooke.robot.model_robot_providers import AstraProvider

        action = {"tool": "move_eef", "say": "hello"}

        def reply(n):
            return {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": f"call-{n}",
                                    "type": "function",
                                    "function": {"name": "act", "arguments": json.dumps(action)},
                                }
                            ],
                            "reasoning_details": [{"type": "reasoning.encrypted", "data": f"opaque-{n}"}],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.001},
            }

        with mock.patch.dict(os.environ, {"COOKE_ROBOT_NATIVE_HISTORY": "0"}):
            provider = AstraProvider(Path(self.tmp.name) / "native", model="google/gemini-4-argon", api="chat", key=KEY,
                                     history="window-v1")
        blocks = ["Goal", "observation 1"]

        def prompt(labels):
            return orp.CachedPrompt(
                list(blocks), "\n".join(f"image {i+1}: {label}" for i, label in enumerate(labels)), [len(blocks) - 1]
            )

        calls = []

        def post(path, request):
            calls.append(request)
            return reply(len(calls))

        provider.policy._post = post
        p1 = prompt(["turn1/head"])
        provider.decide("system", p1, [b"jpeg1"], TOOL["parameters"])
        blocks += [
            "--- your tool call ---\n" + json.dumps(action),
            "--- tool result ---\nRejected: unreachable target.",
        ]
        provider.decide("system", prompt(["turn1/head"]), [b"jpeg1"], TOOL["parameters"])
        second = calls[1]["messages"]
        self.assertEqual(second[2]["reasoning_details"][0]["data"], "opaque-1")
        self.assertEqual(
            second[3], {"role": "tool", "tool_call_id": "call-1", "content": "Rejected: unreachable target."}
        )
        self.assertEqual(len(second[-1]["content"]), 1)
        blocks += [
            "--- your tool call ---\n" + json.dumps(action),
            "--- tool result ---\nMotion accepted.",
            "observation 2",
        ]
        p3 = prompt(["turn1/head", "turn2/head"])
        before = list(provider._messages)
        with mock.patch.object(provider.policy, "_post", side_effect=ValueError("failed request")):
            with self.assertRaises(ValueError):
                provider.decide("system", p3, [b"jpeg1", b"jpeg2"], TOOL["parameters"])
        self.assertEqual(provider._messages, before)
        provider.decide("system", p3, [b"jpeg1", b"jpeg2"], TOOL["parameters"])
        third = calls[-1]["messages"]
        self.assertEqual(third[: len(before)], before)
        self.assertEqual(third[-2]["tool_call_id"], "call-2")
        self.assertEqual(len(third[-1]["content"]), 2)
        self.assertIn("turn2/head", third[-1]["content"][0]["text"])
        self.assertNotIn("prompt_cache_options", calls[-1])
        from cooke.robot import eef_interface as ex

        with mock.patch.dict(os.environ, {"COOKE_ROBOT_NATIVE_HISTORY": "0"}):
            live = AstraProvider(Path(self.tmp.name) / "rendered", model="google/gemini-4-argon", api="chat", key=KEY,
                                 history="window-v1")  # fmt: skip
        live.policy._post = post
        conversation = ex.Conversation("goal")
        for tick in range(2):
            conversation.observe(f"state {tick}", tick, {"cam_head": b"jpeg"})
            bs, ix, js = conversation.render()
            value, _ = live.decide("system", orp.CachedPrompt(bs, ix, [len(bs) - 1]), js, TOOL["parameters"])
            conversation.answer(value, "Motion accepted.")
        self.assertEqual(calls[-1]["messages"][-2]["content"], "Motion accepted.")
        self.assertEqual(len(calls[-1]["messages"][-1]["content"]), 2)

    def test_usage_cost_and_run_total(self):
        server = FakeServer([(200, completed(cost=0.01)), (200, completed(cost=0.02))])
        try:
            policy = self.policy(server)
            policy.decide_tool("prompt", TOOL, "i")
            _, meta = policy.decide_tool("prompt", TOOL, "i")
        finally:
            server.close()
        self.assertEqual(
            meta["tokens"],
            dict(input=5000, cached_input=4096, cache_write=512, output=300, reasoning=200, cost_usd=0.02),
        )
        self.assertAlmostEqual(meta["run_spend"]["cost_usd"], 0.03)
        self.assertEqual(meta["run_spend"]["calls"], 2)
        self.assertEqual(meta["run_spend"]["cached_input_tokens"], 8192)
        self.assertEqual(meta["transient_retries"], [])

    def test_spend_cap_stops_before_sending(self):
        server = FakeServer([(200, completed(cost=0.5))])
        try:
            policy = self.policy(server, meter=orp.SpendMeter(0.4))
            policy.decide_tool("prompt", TOOL, "i")
            with self.assertRaises(orp.SpendCapReached) as caught:
                policy.decide_tool("prompt", TOOL, "i")
        finally:
            server.close()
        self.assertEqual(len(server.seen), 1)
        self.assertEqual(caught.exception.code, "spend_cap")
        self.assertAlmostEqual(caught.exception.details["cost_usd"], 0.5)

    def test_credits_exhausted_402_ends_like_the_cap(self):
        server = FakeServer([(402, {"error": {"code": 402, "message": "Insufficient credits"}})])
        try:
            with self.assertRaises(orp.SpendCapReached):
                self.policy(server).decide_tool("prompt", TOOL, "i")
        finally:
            server.close()

    def test_transient_errors_are_retried(self):
        failed = {"status": "failed", "error": {"code": "server_error", "message": "x"}, "error_type": "provider"}
        server = FakeServer([(503, {"error": {"code": 503, "message": "down"}}), (200, failed), (200, completed())])
        try:
            value, meta = self.policy(server).decide_tool("prompt", TOOL, "i")
        finally:
            server.close()
        self.assertEqual(value, {"tool": "give_up"})
        self.assertEqual(len(meta["transient_retries"]), 2)

    def test_a_body_cut_off_mid_stream_is_retried(self):
        import requests

        server = FakeServer([(200, completed())])
        try:
            policy = self.policy(server)
            real, calls = policy.session.post, []

            def post(*args, **kwargs):
                calls.append(1)
                if len(calls) == 1:
                    raise requests.exceptions.ChunkedEncodingError("Response ended prematurely")
                return real(*args, **kwargs)

            policy.session.post = post
            value, meta = policy.decide_tool("prompt", TOOL, "i")
        finally:
            server.close()
        self.assertEqual(value, {"tool": "give_up"})
        self.assertEqual([r["error"] for r in meta["transient_retries"]], ["APIConnectionError"])

    def test_bad_request_is_not_retried_and_hides_the_key(self):
        server = FakeServer([(400, {"error": {"code": 400, "message": f"bad input {KEY}"}})])
        try:
            with self.assertRaises(orp.OpenRouterError) as caught:
                self.policy(server).decide_tool("prompt", TOOL, "i")
        finally:
            server.close()
        self.assertEqual(len(server.seen), 1)
        self.assertNotIn(KEY, str(caught.exception))

    def test_namespace_rejected_falls_back_to_the_plain_function(self):
        rejected = {"error": {"code": 400, "message": "Invalid tools[0]: unknown tool type namespace"}}
        server = FakeServer([(400, rejected), (200, completed(namespace=None)), (200, completed(namespace=None))])
        try:
            policy = self.policy(server)
            policy.decide_tool("prompt", TOOL, "i")
            policy.decide_tool("prompt", TOOL, "i")
        finally:
            server.close()
        self.assertEqual(server.seen[1]["body"]["tools"], [TOOL])
        self.assertEqual(server.seen[1]["body"]["tool_choice"], {"type": "function", "name": "act"})
        self.assertEqual(server.seen[2]["body"]["tools"], [TOOL])
        self.assertEqual(policy.transport_deviations, [orp.PLAIN_TOOL_DEVIATION])

    def test_wrong_tool_or_namespace_is_no_action(self):
        wrong = completed()
        wrong["output"][1]["name"] = "other"
        server = FakeServer([(200, wrong), (200, completed(namespace="panda"))])
        try:
            policy = self.policy(server)
            for _ in range(2):
                with self.assertRaises(ValueError):
                    policy.decide_tool("prompt", TOOL, "i")
        finally:
            server.close()
        self.assertEqual(policy.meter.calls, 2)

    def test_key_file_then_env_and_host_guard(self):
        path = Path(self.tmp.name) / "api_key"
        path.write_text(KEY + "\n")
        self.assertEqual(orp.read_key(path), KEY)
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "env-key"}):
            with self.assertRaises(RuntimeError):
                orp.read_key(Path(self.tmp.name) / "missing")
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError) as caught:
                orp.read_key(Path(self.tmp.name) / "missing")
            self.assertNotIn(KEY, str(caught.exception))
        with self.assertRaises(ValueError):
            orp.OpenRouterPolicy(key=KEY, base_url="https://example.com/api/v1", meter=orp.SpendMeter())

    def test_cost_estimate(self):
        usd = orp.estimate_cost(1_000_000, 900_000, 10_000, fee=0.0)
        self.assertAlmostEqual(usd, 0.1 * 10 + 0.9 * 1 + 0.5)

    def test_reserve_refuses_the_call_that_would_pass_the_cap(self):
        """Opt-in (the cleanup H-R runner): spend + the largest of the last three costs; the default meter is the
        spend alone (the next call is sent while below the cap)."""
        replies = [(200, completed(cost=0.2)) for _ in range(5)]
        server = FakeServer(replies)
        try:
            plain = self.policy(server, meter=orp.SpendMeter(0.5))
            for _ in range(3):
                plain.decide_tool("prompt", TOOL, "i")
            reserved = self.policy(server, meter=orp.SpendMeter(0.5, reserve_calls=3))
            reserved.decide_tool("prompt", TOOL, "i")
            with self.assertRaises(orp.SpendCapReached) as caught:
                reserved.decide_tool("prompt", TOOL, "i")
                reserved.decide_tool("prompt", TOOL, "i")
        finally:
            server.close()
        self.assertEqual(len(server.seen), 5)
        self.assertIn("held for the next call", str(caught.exception))
        self.assertAlmostEqual(caught.exception.details["reserve_usd"], 0.2)
        self.assertNotIn("reserve_usd", orp.SpendMeter(1.0).summary())

    def test_a_missing_cost_is_priced_once_or_stops(self):
        models = {"data": [{"id": "openai/gpt-6-astra", "pricing": {"prompt": "0.00001", "completion": "0.00005",
                                                                    "input_cache_read": "0.000001"}}]}  # fmt: skip
        no_cost = completed()
        del no_cost["usage"]["cost"]
        server = FakeServer([(200, no_cost), (200, no_cost)], models=models)
        try:
            meter = orp.SpendMeter(5.0, require_cost=True)
            policy = self.policy(server, meter=meter)
            _, meta = policy.decide_tool("prompt", TOOL, "i")
            policy.decide_tool("prompt", TOOL, "i")
        finally:
            server.close()
        self.assertEqual(len(server.gets), 1)
        self.assertEqual(server.gets[0]["path"], "/api/v1/models")
        self.assertNotIn("Authorization", server.gets[0]["headers"])
        expected = orp.estimate_cost(5000, 4096, 300, 512, prices=meter.prices)
        self.assertAlmostEqual(meta["tokens"]["cost_usd"], expected)
        self.assertTrue(meta["tokens"]["cost_estimated"])
        self.assertEqual(meter.prices["cache_write"], meter.prices["input"])
        self.assertEqual(meter.summary()["estimated_cost_calls"], 2)
        self.assertAlmostEqual(meter.summary()["cost_usd"], 2 * expected, places=6)
        self.assertIn("price_list", policy.metadata)
        server = FakeServer([(200, no_cost)], models=None)
        try:
            policy = self.policy(server, meter=orp.SpendMeter(5.0, require_cost=True))
            with self.assertRaises(orp.CostUnknown) as caught:
                policy.decide_tool("prompt", TOOL, "i")
        finally:
            server.close()
        self.assertIsInstance(caught.exception, orp.SpendCapReached)
        self.assertEqual(caught.exception.code, "cost_unknown")
        self.assertIn("error", policy.metadata["price_list"])
        default = orp.SpendMeter(5.0)
        default.add(dict(input=1, cost_usd=None))
        self.assertEqual(default.summary()["unknown_cost_calls"], 1)

    def test_chat_asks_for_usage_and_the_optional_provider_pin(self):
        reply = chat_reply()
        server = FakeServer([(200, reply), (200, reply)])
        try:
            policy = self.policy(server, api="chat", model="google/gemini-4-argon", tool_namespace=None)
            policy.decide_tool("prompt", TOOL, "sys")
            policy.provider_only = "google-ai-studio"
            policy.decide_tool("prompt", TOOL, "sys")
        finally:
            server.close()
        first, second = (s["body"] for s in server.seen)
        self.assertEqual(first["usage"], {"include": True})
        self.assertNotIn("provider", first)
        self.assertEqual(second["provider"], {"only": ["google-ai-studio"], "allow_fallbacks": False})
        self.assertEqual(first["prompt_cache_key"], first["session_id"])

    def test_fixed_cache_prompt_parts(self):
        prompt = orp.FixedCachePrompt("Goal: the recipe", "\n--- observation (turn 1) ---\nstate\nindex")
        self.assertEqual(str(prompt), "Goal: the recipe\n\n--- observation (turn 1) ---\nstate\nindex")
        server = FakeServer([(200, chat_reply())])
        try:
            self.policy(server, api="chat").decide_tool(prompt, TOOL, "sys", [self.image])
        finally:
            server.close()
        body = server.seen[0]["body"]
        content = body["messages"][1]["content"]
        self.assertEqual([p["type"] for p in content], ["text", "text", "image_url"])
        self.assertEqual(content[0], {"type": "text", "text": "Goal: the recipe", "cache_control": {"type": "ephemeral"}})
        self.assertNotIn("cache_control", content[1])
        self.assertNotIn("prompt_cache_breakpoint", json.dumps(body))
        self.assertNotIn("prompt_cache_options", body)


if __name__ == "__main__":
    unittest.main()


class DecodeNestedTest(unittest.TestCase):
    """Claude through OpenRouter sends an object argument as a JSON string now and then (no strict schema decoding)."""

    SCHEMA = {"type": "object", "properties": {"move_eef": {"type": "object", "properties": {
        "targets": {"type": "object"}, "note": {"type": "string"}}}}}  # fmt: skip

    def test_a_string_held_object_is_decoded_and_listed(self):
        from cooke.agents.openrouter_provider import decode_nested

        held = json.dumps({"targets": {"left_x": None}, "note": "hi"})
        for text in (held, held + "}"):
            value, decoded = decode_nested({"move_eef": text}, self.SCHEMA)
            self.assertEqual(value, {"move_eef": {"targets": {"left_x": None}, "note": "hi"}})
            self.assertEqual(decoded, ["move_eef"])

    def test_a_string_that_swallowed_its_siblings_gives_them_back(self):
        """Opus 5.5 on Cleanup: move_eef closed after its note, then the top-level say inside the same string."""
        from cooke.agents.openrouter_provider import decode_nested

        schema = {"type": "object", "properties": dict(self.SCHEMA["properties"], say={"type": ["string", "null"]})}
        text = '{"targets": {"right_x": 0.17}, "note": "tilt"}, "say": "could you help?"}'
        value, decoded = decode_nested({"tool": "move_eef", "move_eef": text}, schema)
        self.assertEqual(value["move_eef"], {"targets": {"right_x": 0.17}, "note": "tilt"})
        self.assertEqual(value["say"], "could you help?")
        self.assertEqual(decoded, ["move_eef+say"])
        unknown = '{"targets": {}, "note": "x"}, "elsewhere": 1}'
        self.assertEqual(decode_nested({"move_eef": unknown}, schema), ({"move_eef": unknown}, []))

    def test_strings_the_schema_allows_and_bad_json_stay(self):
        from cooke.agents.openrouter_provider import decode_nested

        value = {"move_eef": {"targets": {}, "note": '{"looks": "like json"}'}}
        self.assertEqual(decode_nested(value, self.SCHEMA), (value, []))
        self.assertEqual(decode_nested({"move_eef": "{not json"}, self.SCHEMA), ({"move_eef": "{not json"}, []))
        self.assertEqual(decode_nested({"move_eef": '{"a": 1} trailing'}, self.SCHEMA)[1], [])


class ProviderErrorDetailTest(unittest.TestCase):
    """An OpenRouter error names the upstream provider and its own reason (error.metadata), key scrubbed: a run (s0)
    logged only "Provider returned error" for three HTTP 400s on Google."""

    def test_metadata_is_kept_and_the_key_scrubbed(self):
        policy = orp.OpenRouterPolicy(key=KEY, model="anthropic/claude-fable-5.2", api="chat")
        payload = {"error": {"code": 400, "message": "Provider returned error",
                             "metadata": {"provider_name": "Google",
                                          "raw": '{"error":{"message":"messages.3: bad block ' + KEY + '"}}'}}}
        text = str(policy._error(400, payload))
        self.assertIn("Provider returned error [provider Google: ", text)
        self.assertIn("messages.3: bad block", text)
        self.assertNotIn(KEY, text)
        plain = str(policy._error(400, {"error": {"code": 400, "message": "Provider returned error"}}))
        self.assertIn("Provider returned error; no action executed", plain)
