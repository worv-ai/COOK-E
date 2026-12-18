import unittest

from cooke.agents.transient_retry import call_with_retry, is_transient


class APIError(Exception):
    pass


class InternalServerError(Exception):
    pass


class TransientRetry(unittest.TestCase):
    def test_overloaded_then_success_is_retried_and_logged(self):
        calls, waits = [], []

        def once():
            calls.append(1)
            if len(calls) < 3:
                raise APIError("Our servers are currently overloaded. Please try again later.")
            return {"skill": "wait"}, {"response_id": "r"}

        action, meta = call_with_retry(once, sleep=waits.append, jitter=0)
        self.assertEqual(action, {"skill": "wait"})
        self.assertEqual(len(calls), 3)
        self.assertEqual(waits, [5.0, 15.0])
        self.assertEqual(meta["transient_wait_s"], 20.0)
        self.assertEqual([r["error"] for r in meta["transient_retries"]], ["APIError", "APIError"])

    def test_non_transient_error_is_not_retried(self):
        calls = []

        def once():
            calls.append(1)
            raise ValueError("API did not return exactly one completed requested tool call; no action executed")

        with self.assertRaises(ValueError):
            call_with_retry(once, sleep=lambda s: None)
        self.assertEqual(len(calls), 1)

    def test_gives_up_after_the_last_wait(self):
        calls = []

        def once():
            calls.append(1)
            raise InternalServerError("500")

        with self.assertRaises(InternalServerError):
            call_with_retry(once, delays=(1.0, 2.0), sleep=lambda s: None)
        self.assertEqual(len(calls), 3)

    def test_classification(self):
        e = Exception("x")
        e.status_code = 529
        self.assertTrue(is_transient(e))
        f = Exception("x")
        f.code = "invalid_request_error"
        self.assertFalse(is_transient(f))
        self.assertTrue(is_transient(InternalServerError()))

    def test_success_records_empty_retries(self):
        _, meta = call_with_retry(lambda: ({}, None), sleep=lambda s: None)
        self.assertEqual(meta["transient_retries"], [])


if __name__ == "__main__":
    unittest.main()
