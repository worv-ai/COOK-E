"""The person's Qwen client retries an upstream "Provider returned error" (HTTP 400) and skips that provider once."""

import unittest

from cooke.agents import openrouter_chat as oc
from cooke.agents.transient_retry import is_transient

KEY = "sk-or-v1-" + "0" * 40


class PersonProviderRetry(unittest.TestCase):
    def client(self):
        return oc.OpenRouterChat(key=KEY, model="qwen/qwen3.5-27b",
                                 provider={"order": ["alibaba", "deepinfra"], "only": ["alibaba", "deepinfra"],
                                           "allow_fallbacks": True})

    def test_upstream_400_is_transient_and_named(self):
        c = self.client()
        err = c._error(400, {"error": {"code": 400, "message": "Provider returned error",
                                       "metadata": {"provider_name": "Alibaba", "raw": "boom " + KEY}}})
        self.assertTrue(is_transient(err))
        self.assertIn("[provider Alibaba: boom <key>]", str(err))
        self.assertNotIn(KEY, str(err))

    def test_failed_provider_skipped_on_the_next_request_only(self):
        c = self.client()
        c._error(400, {"error": {"code": 400, "message": "Provider returned error", "metadata": {"provider_name": "Alibaba"}}})
        msgs = [{"role": "user", "content": "hi"}]
        self.assertEqual(c.request_body(msgs, None)["provider"].get("ignore"), ["alibaba"])
        self.assertNotIn("ignore", c.request_body(msgs, None)["provider"])

    def test_other_400_stays_final(self):
        c = self.client()
        err = c._error(400, {"error": {"code": 400, "message": "invalid schema"}})
        self.assertFalse(is_transient(err))


if __name__ == "__main__":
    unittest.main()
