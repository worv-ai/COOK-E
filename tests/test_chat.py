"""Provider failures inside HTTP 200 must stay transport errors."""

import json
from types import SimpleNamespace
import unittest
from unittest import mock

from cooke.agents.openrouter_chat import OpenRouterChat


class ChatErrorTest(unittest.TestCase):
    def test_partial_provider_failure_retries_same_request_and_keeps_billing(self):
        failed = {
            "choices": [
                {
                    "finish_reason": "error",
                    "message": {"content": ""},
                    "error": {"code": 502, "message": "Service temporarily unavailable"},
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.01},
        }
        completed = {
            "choices": [{"finish_reason": "stop", "message": {"content": '{"ok": true}'}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3, "cost": 0.02},
        }
        session = mock.Mock()
        session.post.side_effect = [
            SimpleNamespace(status_code=200, json=lambda payload=p: payload, headers={}) for p in (failed, completed)
        ]
        chat = OpenRouterChat(
            key="unit-key", session=session, max_cost_usd=0, retry_delays=(0,), sleep=lambda seconds: None
        )
        text, meta = chat.complete([{"role": "user", "content": "Choose a command"}], {"type": "object"})
        self.assertEqual(json.loads(text), {"ok": True})
        self.assertEqual(chat.meter.calls, 2)
        self.assertAlmostEqual(chat.meter.cost_usd, 0.03)
        self.assertEqual(len(meta["transient_retries"]), 1)
        self.assertEqual(meta["transient_retries"][0]["error"], "OpenRouterError")
        first, second = session.post.call_args_list
        self.assertEqual(json.loads(first.kwargs["data"]), json.loads(second.kwargs["data"]))
