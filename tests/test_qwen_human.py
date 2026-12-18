"""The OpenRouter chat adapter of the model person (cooke/agents/openrouter_chat.py).

No network and no paid call: OpenRouterChat gets a fake requests session and a fake key.
"""

import json
from pathlib import Path
import tempfile
import unittest

from cooke.agents.openrouter_chat import PRICES, OpenRouterChat, estimate_cost
from cooke.agents.openrouter_provider import SpendCapReached, SpendMeter

KEY = "sk-or-v1-TESTKEY-never-logged-0123456789"


class FakeResponse:
    def __init__(self, status, payload):
        self.status_code, self._payload = status, payload

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class FakeSession:
    def __init__(self, replies):
        self.replies, self.posts = list(replies), []

    def post(self, url, data=None, headers=None, timeout=None):
        self.posts.append(dict(url=url, body=json.loads(data), headers=headers, timeout=timeout))
        status, payload = self.replies.pop(0)
        return FakeResponse(status, payload)


def completion(content, cost=0.004, cached=0, reasoning=0, prompt=10000, output=180):
    usage = {
        "prompt_tokens": prompt,
        "completion_tokens": output,
        "prompt_tokens_details": {"cached_tokens": cached},
        "completion_tokens_details": {"reasoning_tokens": reasoning},
    }
    if cost is not None:
        usage["cost"] = cost
    return {
        "id": "gen-1",
        "model": "qwen/qwen3.8-27b",
        "provider": "FakeProvider",
        "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": usage,
    }


def chat_with(replies, **kwargs):
    session = FakeSession(replies)
    kwargs.setdefault("meter", SpendMeter(5.0))
    chat = OpenRouterChat(key=KEY, session=session, retry_delays=(0.0, 0.0), sleep=lambda s: None, **kwargs)
    return chat, session


class OpenRouterChatTest(unittest.TestCase):

    def test_explicit_reasoning_switch_without_budget_checks(self):
        for mode, enabled in (("on", True), ("off", False)):
            chat = OpenRouterChat(key=KEY, session=FakeSession([]), reasoning=mode)
            body = chat.request_body([{"role": "user", "content": "test"}], {})
            self.assertEqual(body["reasoning"], {"enabled": enabled})
        chat = OpenRouterChat(key=KEY, session=FakeSession([]), reasoning="on", reasoning_tokens=1024)
        self.assertEqual(chat.request_body([], {})["reasoning"], {"enabled": True, "max_tokens": 1024})

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.grid = Path(self.tmp.name) / "grid.jpg"
        self.grid.write_bytes(b"\xff\xd8fakejpeg")

    def tearDown(self):
        self.tmp.cleanup()

    def messages(self):
        return [
            {"role": "system", "content": "SYSTEM"},
            {"role": "user", "content": "old", "images": []},
            {"role": "assistant", "content": "{}"},
            {"role": "user", "content": "now", "images": [str(self.grid)]},
        ]

    def test_usage_and_cost_accounting(self):
        meter = SpendMeter(5.0)
        chat, _ = chat_with(
            [(200, completion("{}", cost=0.0042, cached=4096, reasoning=0)), (200, completion("{}", cost=None))],
            meter=meter,
        )
        _, meta = chat.complete(self.messages(), {})
        self.assertEqual(meta["cost_usd"], 0.0042)
        self.assertFalse(meta["cost_estimated"])
        self.assertEqual(meta["usage"]["cached_input"], 4096)
        self.assertEqual(meta["usage"]["reasoning"], 0)
        self.assertEqual(meta["usage"]["input"], 10000)
        _, meta = chat.complete(self.messages(), {})
        self.assertTrue(meta["cost_estimated"])
        expected = 10000 * PRICES["input"] + 180 * PRICES["output"]
        self.assertAlmostEqual(meta["cost_usd"], expected)
        self.assertAlmostEqual(
            estimate_cost(dict(input=10000, cached_input=4000, output=0)), 6000 * 0.425e-6 + 4000 * 0.085e-6
        )
        summary = chat.spend_summary()
        self.assertEqual(summary["calls"], 2)
        self.assertAlmostEqual(summary["cost_usd"], 0.0042 + expected, places=6)
        self.assertEqual(summary["cached_input_tokens"], 4096)

    def test_spend_cap_stops_before_sending(self):
        chat, session = chat_with([(200, completion("{}", cost=0.01))], meter=SpendMeter(0.005))
        chat.complete(self.messages(), {})
        with self.assertRaises(SpendCapReached):
            chat.complete(self.messages(), {})
        self.assertEqual(len(session.posts), 1)
        chat, _ = chat_with([(402, {"error": {"code": 402, "message": "Insufficient credits"}})])
        with self.assertRaises(SpendCapReached):
            chat.complete(self.messages(), {})

    def test_errors_are_sanitized_and_transient_ones_retried(self):
        chat, session = chat_with([(503, {"error": {"code": 503, "message": "overloaded"}}), (200, completion("{}"))])
        chat.complete(self.messages(), {})
        self.assertEqual(len(session.posts), 2)
        chat, _ = chat_with([(400, {"error": {"code": 400, "message": f"bad key {KEY}"}})])
        with self.assertRaises(Exception) as caught:
            chat.complete(self.messages(), {})
        self.assertNotIn(KEY, str(caught.exception))
        self.assertIn("<key>", str(caught.exception))

    def test_candidate_schema_and_seed_reach_request_and_retry(self):
        from unittest.mock import patch
        from cooke.human import human_policy as hp

        chat, session = chat_with([(503, {"error": {"code": 503, "message": "overloaded"}}), (200, completion("{}"))])
        tasks = ["ToastBread_brown", "PlaceBottomBread_brown"]
        with patch("cooke.agents.openrouter_chat.OpenRouterChat", return_value=chat):
            client = hp.OpenRouterClient("qwen/qwen3.5-9b", "candidates", tasks, 0)
        client(dict(system="system", user_text="user", seed=1))
        self.assertEqual(client.schema, hp.schema("candidates", hp.skill_names(tasks)))
        for post in session.posts:
            body = post["body"]
            self.assertEqual(body["seed"], 1)
            self.assertEqual(body["temperature"], 0.0)
            wire = json.dumps(body["response_format"])
            self.assertIn("LoadBrownBreadIntoToaster", wire)
            self.assertNotIn("ToastBread_brown", wire)
        self.assertEqual(len(session.posts), 2)
        self.assertEqual(chat.request_body([], {}, seed=0)["seed"], 0)
        self.assertNotIn("seed", chat.request_body([], {}))
        with patch("cooke.agents.openrouter_chat.OpenRouterChat", return_value=chat):
            free = hp.OpenRouterClient("qwen/qwen3.5-9b", "free", tasks, 0)
        self.assertEqual(free.schema, hp.schema("free", tasks))

    def test_explicit_reasoning_switch(self):
        """Reasoning on / off reach OpenRouter as an explicit reasoning.enabled, with an optional
        reasoning budget for on."""
        for mode, enabled in (("on", True), ("off", False)):
            chat = OpenRouterChat(key=KEY, session=FakeSession([]), reasoning=mode)
            body = chat.request_body([{"role": "user", "content": "test"}], {})
            self.assertEqual(body["reasoning"], {"enabled": enabled})
        chat = OpenRouterChat(key=KEY, session=FakeSession([]), reasoning="on", reasoning_tokens=1024)
        self.assertEqual(chat.request_body([], {})["reasoning"], {"enabled": True, "max_tokens": 1024})
        self.assertEqual(chat.metadata()["reasoning_tokens"], 1024)
        for bad in (0, -1, 1.5, "1024"):
            with self.assertRaises(ValueError):
                OpenRouterChat(key=KEY, session=FakeSession([]), reasoning="on", reasoning_tokens=bad)

    def test_sampling_profile_and_budget_reach_the_body(self):
        """The model card's thinking profile and a 32768-token budget go out as top-level
        fields (its temperature replacing the default), with the provider routing; bad settings are refused."""
        profile = dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0)
        routing = dict(order=["primeintellect", "together"], only=["primeintellect", "together"], allow_fallbacks=True)
        chat, session = chat_with([(200, completion("{}"))], max_tokens=32768, reasoning="on", sampling=profile,
                                  provider=routing)  # fmt: skip
        _, meta = chat.complete(self.messages(), {})
        body = session.posts[0]["body"]
        self.assertEqual({k: body[k] for k in profile}, profile)
        self.assertEqual((body["max_tokens"], body["reasoning"]), (32768, {"enabled": True}))
        self.assertEqual(body["provider"], dict(routing, require_parameters=True))
        self.assertEqual(meta["request_sampling"], profile)
        self.assertEqual(meta["request_reasoning"], {"enabled": True})
        self.assertEqual(meta["request_provider"], dict(routing, require_parameters=True))
        self.assertEqual(meta["request_max_tokens"], 32768)
        self.assertEqual(chat.metadata()["sampling"], {k: v for k, v in profile.items() if k != "temperature"})
        self.assertEqual(chat.metadata()["temperature"], 1.0)
        self.assertNotIn("top_k", OpenRouterChat(key=KEY, session=FakeSession([])).request_body([], {}))
        for bad in (dict(top_k=0), dict(top_k=2.0), dict(temperature=2.5), dict(top_p=float("nan")),
                    dict(min_p=True), dict(seed=1), "hot"):  # fmt: skip
            with self.assertRaises(ValueError, msg=bad):
                OpenRouterChat(key=KEY, session=FakeSession([]), sampling=bad)
        with self.assertRaises(ValueError):
            OpenRouterChat(key=KEY, session=FakeSession([]), max_tokens=32769)

    def test_a_reply_without_cost_is_estimated_at_the_given_prices(self):
        prices = dict(input=0.17e-6, cached_input=0.17e-6, cache_write=0.17e-6, output=0.25e-6)
        chat, _ = chat_with([(200, completion("{}", cost=None))], prices=prices)
        _, meta = chat.complete(self.messages(), {})
        self.assertTrue(meta["cost_estimated"])
        self.assertAlmostEqual(meta["cost_usd"], 10000 * 0.17e-6 + 180 * 0.25e-6)
        self.assertEqual(chat.metadata()["prices_usd_per_token"], prices)


if __name__ == "__main__":
    unittest.main()
