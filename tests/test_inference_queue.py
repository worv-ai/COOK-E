"""No paid calls: asynchronous episode isolation and provider result mapping."""

from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sqlite3
import socket
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import requests

from cooke.agents.inference_queue import BrokerSession, Queue, serve


class FakeQueue(Queue):
    def api(self, method, path, body=None, *, timeout=None):
        if path == "batches":
            self.batch = body
            return 202, {"id": "batch-test"}, {}
        if path.startswith("batches/"):
            return (
                200,
                {
                    "status": "completed",
                    "results": [
                        {"custom_id": r["custom_id"], "response": {"status_code": 200, "body": r["body"]}}
                        for r in reversed(self.batch["requests"])
                    ],
                },
                {},
            )
        time.sleep(body["delay"])
        return (
            200,
            {
                "value": body["value"],
                "usage": {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 80}},
            },
            {},
        )


class QueueTest(unittest.TestCase):
    def test_caller_timeout_survives_queue_and_controls_real_delayed_http(self):
        class DelayedResponse(BaseHTTPRequestHandler):
            def do_POST(self):
                time.sleep(0.12)
                payload = b'{"ok":true}'
                try:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                except BrokenPipeError:
                    pass

            def log_message(self, *args):
                pass

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), DelayedResponse)
        upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        upstream_thread.start()
        real_request, forwarded = requests.request, []

        def request(method, url, **kwargs):
            forwarded.append(kwargs["timeout"])
            return real_request(method, f"http://127.0.0.1:{upstream.server_port}", **kwargs)

        with tempfile.TemporaryDirectory() as folder:
            q = Queue(Path(folder) / "queue.sqlite", key="fake")
            server = serve(q, 0)
            q.thread.start()
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with patch("cooke.agents.inference_queue.requests.request", side_effect=request):
                    with BrokerSession(f"http://127.0.0.1:{server.server_port}") as client:
                        body = {"model": "fake"}
                        failed = client.post("https://openrouter.ai/api/v1/chat/completions", json=body, timeout=0.03)
                        success = client.post(
                            "https://openrouter.ai/api/v1/chat/completions", json=body, timeout=(1, 0.5)
                        )
                self.assertEqual(failed.status_code, 503)
                self.assertEqual(failed.json()["error_type"], "queue_transport_error")
                self.assertEqual(failed.json()["error"]["code"], "timeout")
                self.assertEqual(success.status_code, 200)
                self.assertTrue(success.json()["ok"])
                self.assertEqual(forwarded, [0.03, (1.0, 0.5)])
                with q.lock:
                    saved = q.db.execute("SELECT timeout FROM requests ORDER BY rowid").fetchall()
                self.assertEqual([json.loads(r[0]) for r in saved], [0.03, [1.0, 0.5]])
            finally:
                server.shutdown()
                server.server_close()
                thread.join()
                q.close()
                upstream.shutdown()
                upstream.server_close()
                upstream_thread.join()

    def test_retry_headers_survive_storage_and_broker_without_forwarding_secrets(self):
        with tempfile.TemporaryDirectory() as folder:
            q = Queue(Path(folder) / "queue.sqlite", key="fake", poll=0.02)
            server = serve(q, 0)
            q.thread.start()
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            response = requests.Response()
            response.status_code = 429
            response._content = b'{"error":{"message":"rate limited"}}'
            response.headers.update({"Retry-After": "60", "X-Request-Id": "provider-id", "Set-Cookie": "private"})
            try:
                with patch("cooke.agents.inference_queue.requests.request", return_value=response):
                    with BrokerSession(f"http://127.0.0.1:{server.server_port}") as client:
                        result = client.post("https://openrouter.ai/api/v1/chat/completions", json={"model": "fake"})
                self.assertEqual(result.status_code, 429)
                self.assertEqual(result.headers["Retry-After"], "60")
                self.assertEqual(result.headers["X-Request-Id"], "provider-id")
                self.assertNotIn("Set-Cookie", result.headers)
                with q.lock:
                    saved = q.db.execute("SELECT headers FROM requests").fetchone()[0]
                self.assertEqual(json.loads(saved)["Retry-After"], "60")
            finally:
                server.shutdown()
                server.server_close()
                thread.join()
                q.close()

    def test_standard_ssl_failure_is_retryable_but_batch_submission_is_uncertain(self):
        for mode, expected in (("standard", 503), ("batch", 409)):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                q = FakeQueue(Path(folder) / "queue.sqlite", mode=mode, key="fake")
                q.submit(dict(id="ssl", episode="a", endpoint="responses", body=dict(model="fake")))
                with q.lock:
                    row = q.db.execute("SELECT * FROM requests WHERE id='ssl'").fetchone()
                try:
                    with patch.object(q, "api", side_effect=requests.exceptions.SSLError("lost response")):
                        q.process([row])
                    self.assertEqual(q.get("ssl")["status"], expected)
                finally:
                    q.stop.set()
                    q.thread.start()
                    q.close()

    def test_lost_local_replies_do_not_repeat_paid_submission(self):
        with tempfile.TemporaryDirectory() as folder:
            q = FakeQueue(Path(folder) / "queue.sqlite", key="fake")
            server = serve(q, 0)
            reply = server.RequestHandlerClass.reply
            lost = set()

            def lose_first_reply(handler, status, body):
                if handler.command not in lost:
                    lost.add(handler.command)
                    handler.close_connection = True
                    handler.connection.shutdown(socket.SHUT_RDWR)
                    handler.connection.close()
                    return
                reply(handler, status, body)

            server.RequestHandlerClass.reply = lose_first_reply
            q.thread.start()
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with patch.object(q, "api", wraps=q.api) as provider:
                    with BrokerSession(f"http://127.0.0.1:{server.server_port}") as client:
                        response = client.post(
                            "https://openrouter.ai/api/v1/chat/completions",
                            json={"model": "fake", "value": "retained", "delay": 0.01},
                        )
                    self.assertEqual(response.json()["value"], "retained")
                    self.assertEqual(provider.call_count, 1)
                self.assertEqual(lost, {"POST", "GET"})
                with q.lock:
                    self.assertEqual(q.db.execute("SELECT COUNT(*) FROM requests").fetchone()[0], 1)
            finally:
                server.shutdown()
                server.server_close()
                thread.join()
                q.close()

    def test_storage_failure_retains_paid_response_without_resubmission(self):
        calls = []

        class FullDiskQueue(FakeQueue):
            def api(self, method, path, body=None, *, timeout=None):
                calls.append(body["value"])
                result = super().api(method, path, body, timeout=timeout)
                with self.lock:
                    self.db.execute("PRAGMA query_only=ON")
                return result

        with tempfile.TemporaryDirectory() as folder:
            q = FullDiskQueue(Path(folder) / "queue.sqlite", concurrency=1, poll=0.02, key="fake")
            item = dict(id="paid", episode="a", endpoint="responses", body=dict(model="fake", delay=0, value=17))
            q.submit(item)
            q.thread.start()
            try:
                deadline = time.monotonic() + 3
                while q.get("paid")["state"] != "done" and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertEqual(json.loads(q.get("paid")["response"])["value"], 17)
                with q.lock:
                    self.assertEqual(len(q.completed), 1)
                    self.assertIsNotNone(q.storage_error)
                    with self.assertRaises(sqlite3.Error):
                        q.submit(dict(item, id="next"))
                    self.assertFalse(q.db.in_transaction)
                    q.db.execute("PRAGMA query_only=OFF")
                    self.assertTrue(q.flush())
                    row = q.db.execute("SELECT state,response FROM requests WHERE id='paid'").fetchone()
                    self.assertEqual(row["state"], "done")
                    self.assertEqual(json.loads(row["response"])["value"], 17)
                    self.assertIsNone(q.storage_error)
                self.assertEqual(calls, [17])
            finally:
                with q.lock:
                    q.db.execute("PRAGMA query_only=OFF")
                q.close()

    def test_dead_worker_is_reported_instead_of_polling_forever(self):
        with tempfile.TemporaryDirectory() as folder:
            q = FakeQueue(Path(folder) / "queue.sqlite", key="fake")
            with patch.object(q, "process", side_effect=RuntimeError("worker stopped")):
                q.submit(dict(id="broken", episode="a", endpoint="responses", body=dict(model="fake")))
                q.thread.start()
                try:
                    deadline = time.monotonic() + 3
                    while q.get("broken")["state"] != "failed" and time.monotonic() < deadline:
                        time.sleep(0.01)
                    self.assertEqual(q.get("broken")["status"], 409)
                    with q.lock:
                        self.assertEqual(q.active, 0)
                finally:
                    q.close()

    def test_independent_rollouts_http(self):
        with tempfile.TemporaryDirectory() as folder:
            q = FakeQueue(Path(folder) / "queue.sqlite", concurrency=3, key="fake")
            server = serve(q, 0)
            q.thread.start()
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            order = []

            def episode(name, delays):
                client = BrokerSession(f"http://127.0.0.1:{server.server_port}")
                for i, delay in enumerate(delays):
                    value = f"{name}-{i}"
                    response = client.post(
                        "https://openrouter.ai/api/v1/chat/completions",
                        data=json.dumps({"model": "fake", "value": value, "delay": delay, "session_id": name}),
                        headers={"Authorization": "must-not-forward"},
                    )
                    self.assertEqual(response.json()["value"], value)
                    order.append(value)
                client.close()

            try:
                with ThreadPoolExecutor(3) as pool:
                    futures = [
                        pool.submit(episode, "slow", [0.7]),
                        pool.submit(episode, "fast", [0.01, 0.01]),
                        pool.submit(episode, "middle", [0.15, 0.02, 0.01]),
                    ]
                    for future in futures:
                        future.result()
                self.assertLess(order.index("fast-1"), order.index("slow-0"))
                with q.lock:
                    rows = q.db.execute("SELECT * FROM requests").fetchall()
                self.assertEqual(len(rows), 6)
                self.assertTrue(all(r["state"] == "done" for r in rows))
                self.assertTrue(
                    all(
                        json.loads(r["response"])["usage"]["prompt_tokens_details"]["cached_tokens"] == 80 for r in rows
                    )
                )
            finally:
                server.shutdown()
                server.server_close()
                thread.join()
                q.close()

    def test_batch_mapping_flush_and_dedup(self):
        with tempfile.TemporaryDirectory() as folder:
            q = FakeQueue(Path(folder) / "queue.sqlite", mode="batch", batch_size=8, max_wait=0.03, key="fake")
            for i in range(3):
                item = dict(id=str(i), episode=str(i), endpoint="responses", body={"model": "fake", "input": str(i)})
                q.submit(item)
                q.submit(item)
            q.thread.start()
            try:
                deadline = time.time() + 3
                while q.get("0")["state"] != "done" and time.time() < deadline:
                    time.sleep(0.01)
                for i in range(3):
                    self.assertEqual(json.loads(q.get(str(i))["response"])["input"], str(i))
                self.assertEqual(len(q.batch["requests"]), 3)
                with self.assertRaises(ValueError):
                    q.submit(
                        dict(
                            id="image",
                            episode="a",
                            endpoint="responses",
                            body={"model": "fake", "input": "data:image/jpeg;base64,x"},
                        )
                    )
            finally:
                q.close()

    def test_budget_reserves_concurrent_calls(self):
        with tempfile.TemporaryDirectory() as folder:
            q = FakeQueue(Path(folder) / "queue.sqlite", key="fake", episode_budget=0.09, reservation=0.014)
            q.thread.start()
            try:
                for i in range(6):
                    q.submit(
                        dict(
                            id=str(i),
                            episode="same",
                            endpoint="responses",
                            body={"model": "fake", "delay": 0.5, "value": i},
                        )
                    )
                with self.assertRaises(PermissionError):
                    q.submit(dict(id="seventh", episode="same", endpoint="responses", body={"model": "fake"}))
            finally:
                q.close()

    def test_both_existing_adapters_select_queue(self):
        from cooke.agents.openrouter_chat import OpenRouterChat
        from cooke.agents.openrouter_provider import OpenRouterPolicy

        with patch.dict(os.environ, COOKE_INFERENCE_URL="http://127.0.0.1:8099"):
            self.assertIsInstance(OpenRouterChat(key="fake").session, BrokerSession)
            self.assertIsInstance(OpenRouterPolicy(key="fake").session, BrokerSession)


if __name__ == "__main__":
    unittest.main()
