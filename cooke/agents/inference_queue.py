"""Shared, durable inference queue; independent rollouts retain their own histories."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import math
import os
from pathlib import Path
import sqlite3
import threading
import time
from urllib.parse import urlparse
import uuid

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

LOG = logging.getLogger(__name__)
DEFAULT_TIMEOUT_S = 600.0


def request_timeout(value):
    """Normalize a finite upstream read timeout or (connect, read) pair."""
    if value is None:
        return DEFAULT_TIMEOUT_S
    if isinstance(value, (list, tuple)):
        if len(value) != 2 or any(not isinstance(v, (int, float)) for v in value):
            raise ValueError("Queue timeout requires positive connect/read seconds")
        return tuple(request_timeout(v) for v in value)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("Queue timeout must be finite and positive")
    return float(value)


class BrokerSession(requests.Session):
    """Drop-in POST transport; polling never repeats a provider submission."""

    def __init__(self, address):
        super().__init__()
        parsed = urlparse(address)
        if parsed.scheme != "http" or parsed.hostname not in ("localhost", "127.0.0.1"):
            raise ValueError("Inference queue must use loopback; use SSH tunnelling between nodes")
        self.address = address.rstrip("/")
        self.mount(
            self.address + "/",
            HTTPAdapter(
                max_retries=Retry(
                    total=3,
                    connect=3,
                    read=3,
                    status=0,
                    backoff_factor=0.2,
                    allowed_methods=frozenset(("GET", "POST")),
                )
            ),
        )

    def post(self, url, *, data=None, headers=None, timeout=None, **kwargs):
        try:
            body = kwargs.get("json")
            if body is None:
                body = json.loads(data)
            return self.submit_wait(url, body, timeout)
        except requests.RequestException as exc:
            raise RuntimeError("Inference queue unavailable; inspect durable request before retry") from exc

    def submit_wait(self, url, payload, timeout=None):
        request_id = uuid.uuid4().hex
        envelope = dict(
            id=request_id,
            episode=os.environ.get("COOKE_EPISODE", str(os.getpid())),
            endpoint=urlparse(url).path.removeprefix("/api/v1/"),
            body=payload,
            timeout=request_timeout(timeout),
        )
        headers = {"X-Queue-Token": os.environ.get("COOKE_INFERENCE_TOKEN", "")}
        response = super().post(self.address + "/requests", json=envelope, headers=headers, timeout=30)
        if response.status_code == 402:
            from .openrouter_provider import SpendCapReached

            raise SpendCapReached("Episode inference budget exhausted; no new request submitted", {})
        response.raise_for_status()
        while True:
            result = super().get(self.address + "/requests/" + request_id, headers=headers, timeout=30)
            result.raise_for_status()
            record = result.json()
            if record["state"] in ("done", "failed"):
                response = requests.Response()
                response.status_code = record["status"]
                response._content = record["response"].encode()
                response.headers["Content-Type"] = "application/json"
                response.headers.update(json.loads(record["headers"]))
                return response
            time.sleep(0.2)


def make_session():
    address = os.environ.get("COOKE_INFERENCE_URL")
    return BrokerSession(address) if address else requests.Session()


class Queue:
    def __init__(
        self,
        database,
        mode="standard",
        concurrency=8,
        batch_size=8,
        max_wait=0.1,
        poll=5,
        key=None,
        episode_budget=0,
        reservation=0,
    ):
        if min(concurrency, batch_size) < 1 or max_wait < 0 or poll <= 0:
            raise ValueError("Invalid queue limits")
        from .openrouter_provider import read_key

        if episode_budget and not 0 < reservation <= episode_budget:
            raise ValueError("Budget requires a conservative per-call reservation")
        self.episode_budget, self.reservation = episode_budget, reservation
        self.key = key if key is not None else read_key()
        self.mode, self.batch_size, self.max_wait, self.poll = mode, batch_size, max_wait, poll
        Path(database).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(database, check_same_thread=False, timeout=30)
        Path(database).chmod(0o600)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        self.completed = {}
        self.storage_error = None
        self.db.execute("CREATE TABLE IF NOT EXISTS settings (mode TEXT)")
        previous = self.db.execute("SELECT mode FROM settings").fetchone()
        if previous and previous[0] != mode:
            self.db.close()
            raise ValueError("Use a separate database for each inference mode")
        if not previous:
            self.db.execute("INSERT INTO settings VALUES(?)", (mode,))
        self.db.execute("""CREATE TABLE IF NOT EXISTS requests (
            id TEXT PRIMARY KEY, episode TEXT, endpoint TEXT, body TEXT, grouping TEXT,
            state TEXT, created REAL, started REAL, finished REAL, batch_id TEXT,
            status INTEGER, response TEXT)""")
        if "headers" not in {r[1] for r in self.db.execute("PRAGMA table_info(requests)")}:
            self.db.execute("ALTER TABLE requests ADD COLUMN headers TEXT NOT NULL DEFAULT '{}'")
        if "timeout" not in {r[1] for r in self.db.execute("PRAGMA table_info(requests)")}:
            self.db.execute(f"ALTER TABLE requests ADD COLUMN timeout TEXT NOT NULL DEFAULT '{DEFAULT_TIMEOUT_S}'")
        self.db.execute("CREATE INDEX IF NOT EXISTS pending_created ON requests(state,created)")
        self.db.execute("CREATE INDEX IF NOT EXISTS pending_group ON requests(state,grouping,created)")
        self.db.execute("""UPDATE requests SET state='failed', status=409,
            response='{"error":{"message":"Broker interrupted during submission; inspect provider before retry"}}'
            WHERE state='running' AND batch_id IS NULL""")
        self.db.execute("CREATE TABLE IF NOT EXISTS batches (id TEXT PRIMARY KEY, response TEXT)")
        self.db.commit()
        self.pool = ThreadPoolExecutor(max_workers=concurrency)
        self.limit, self.active = concurrency, 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.schedule, daemon=True)

    def submit(self, item):
        endpoint, body = item["endpoint"], item["body"]
        timeout = json.dumps(request_timeout(item.get("timeout")))
        if endpoint not in ("chat/completions", "responses") or not body.get("model") or body.get("stream"):
            raise ValueError("Queue accepts non-streaming Chat or Responses requests with an explicit model")
        if self.mode == "batch" and set(body.get("provider", {})) - {"only", "allow_fallbacks"}:
            raise ValueError("Batch provider preferences support only 'only' and 'allow_fallbacks'")
        encoded = json.dumps(body, ensure_ascii=False)
        if self.mode == "batch" and "data:" in encoded:
            raise ValueError("OpenRouter Batch requires URL images; inline data is unsupported. Use standard mode.")
        settings = {k: v for k, v in body.items() if k not in ("messages", "input", "session_id", "prompt_cache_key")}
        group = hashlib.sha256((endpoint + json.dumps(settings, sort_keys=True)).encode()).hexdigest()
        with self.lock:
            old = self.db.execute("SELECT * FROM requests WHERE id=?", (item["id"],)).fetchone()
            if old:
                if (
                    old["body"] != encoded
                    or old["episode"] != item["episode"]
                    or old["endpoint"] != endpoint
                    or old["timeout"] != timeout
                ):
                    raise ValueError("Request ID already belongs to a different input")
                return
            if self.episode_budget:
                records = self.db.execute(
                    "SELECT state,response FROM requests WHERE episode=?", (item["episode"],)
                ).fetchall()
                spent = 0.0
                for record in records:
                    payload = json.loads(record["response"] or "{}")
                    usage = payload.get("usage") or {}
                    cost = usage.get("cost")
                    spent += float(cost) if isinstance(cost, (int, float)) and cost >= 0 else self.reservation
                if spent + self.reservation > self.episode_budget:
                    raise PermissionError("Episode budget exhausted")
            with self.db:
                self.db.execute(
                    "INSERT INTO requests(id,episode,endpoint,body,grouping,state,created,timeout) VALUES(?,?,?,?,?,'queued',?,?)",
                    (item["id"], item["episode"], endpoint, encoded, group, time.time(), timeout),
                )

    def get(self, request_id):
        with self.lock:
            if request_id in self.completed:
                return dict(self.completed[request_id])
            row = self.db.execute(
                "SELECT state,status,response,headers FROM requests WHERE id=?", (request_id,)
            ).fetchone()
        return dict(row) if row else None

    def finish(self, request_id, status, body, headers=None):
        with self.lock:
            self.completed[request_id] = dict(
                state="done" if 200 <= status < 300 else "failed",
                status=status,
                response=json.dumps(body),
                headers=json.dumps(
                    {k: v for k, v in (headers or {}).items() if k.lower() in ("retry-after", "x-request-id")}
                ),
                finished=time.time(),
            )
            self.flush()

    def flush(self):
        """Retry persistence only; return False while storage cannot accept writes."""
        with self.lock:
            if not self.completed:
                return True
            try:
                with self.db:
                    self.db.executemany(
                        "UPDATE requests SET state=?,status=?,response=?,headers=?,finished=? WHERE id=?",
                        [
                            (r["state"], r["status"], r["response"], r["headers"], r["finished"], key)
                            for key, r in self.completed.items()
                        ],
                    )
            except sqlite3.Error as exc:
                self.storage_failed(exc)
                return False
            self.completed.clear()
            self.storage_error = None
            return True

    def storage_failed(self, exc):
        if self.storage_error is None:
            LOG.error("Inference queue storage unavailable: %s; provider submissions paused", type(exc).__name__)
        self.storage_error = type(exc).__name__

    def worker_done(self, future, rows):
        """Observe executor errors so a dead worker cannot leave an orphaned request."""
        try:
            error = future.exception()
            if error is not None:
                LOG.error("Inference worker stopped: %s", type(error).__name__)
                for row in rows:
                    self.finish(
                        row["id"],
                        409,
                        {
                            "error": {
                                "message": "Inference worker stopped; provider submission status is uncertain. Inspect before retry."
                            }
                        },
                    )
        finally:
            with self.lock:
                self.active -= 1

    def api(self, method, path, body=None, *, timeout=DEFAULT_TIMEOUT_S):
        response = requests.request(
            method,
            "https://openrouter.ai/api/v1/" + path,
            headers={"Authorization": "Bearer " + self.key},
            json=body,
            timeout=request_timeout(timeout),
        )
        headers = {name: response.headers[name] for name in ("Retry-After", "X-Request-Id") if name in response.headers}
        return response.status_code, response.json(), headers

    def process(self, rows):
        try:
            if self.mode == "standard":
                row = rows[0]
                status, body, headers = self.api(
                    "POST", row["endpoint"], json.loads(row["body"]), timeout=json.loads(row["timeout"])
                )
                self.finish(row["id"], status, body, headers)
                return
            batch_id = rows[0]["batch_id"]
            if not batch_id:
                first = json.loads(rows[0]["body"])
                payload = dict(endpoint="/v1/" + rows[0]["endpoint"], model=first["model"])
                if "provider" in first:
                    payload["provider"] = first["provider"]
                payload["requests"] = [dict(custom_id=r["id"], body=json.loads(r["body"])) for r in rows]
                status, result, headers = self.api("POST", "batches", payload)
                if status != 202:
                    for row in rows:
                        self.finish(row["id"], status if status >= 400 else 422, result, headers)
                    return
                batch_id = result["id"]
                with self.lock, self.db:
                    self.db.executemany(
                        "UPDATE requests SET batch_id=? WHERE id=?", [(batch_id, r["id"]) for r in rows]
                    )
            while not self.stop.is_set():
                status, result, headers = self.api("GET", "batches/" + batch_id)
                if status >= 400:
                    raise RuntimeError("Batch status lookup failed")
                if result["status"] in ("completed", "failed", "cancelled", "canceled", "expired"):
                    with self.lock, self.db:
                        self.db.execute("INSERT OR REPLACE INTO batches VALUES(?,?)", (batch_id, json.dumps(result)))
                    results = {r["custom_id"]: r for r in (result.get("results") or [])}
                    for row in rows:
                        entry = results.get(row["id"], {})
                        response = entry.get("response") or {}
                        self.finish(
                            row["id"],
                            response.get("status_code", 422),
                            response.get("body") or {"error": entry.get("error") or result["status"]},
                            response.get("headers"),
                        )
                    return
                self.stop.wait(self.poll)
        except Exception as exc:
            retryable = self.mode == "standard" and isinstance(exc, requests.RequestException)
            for row in rows:
                self.finish(
                    row["id"],
                    503 if retryable else 409,
                    {
                        "error_type": "queue_transport_error",
                        "error": {
                            "code": "timeout" if isinstance(exc, requests.Timeout) else "queue_transport_error",
                            "message": "Queue upstream transport interrupted: "
                            + type(exc).__name__
                            + (
                                "; no action executed; generation may have been charged; retry inference"
                                if retryable
                                else "; inspect stored batch_id/provider before retrying"
                            ),
                        },
                    },
                )

    def schedule(self):
        with self.lock:
            batches = self.db.execute(
                "SELECT DISTINCT batch_id FROM requests WHERE state='running' AND batch_id IS NOT NULL"
            ).fetchall()
        pending = [b[0] for b in batches]
        while not self.stop.is_set():
            if not self.flush():
                self.stop.wait(self.poll)
                continue
            try:
                with self.lock:
                    if self.active < self.limit:
                        rows = []
                        if pending:
                            rows = self.db.execute(
                                "SELECT * FROM requests WHERE batch_id=? AND state='running'", (pending[0],)
                            ).fetchall()
                        else:
                            first = self.db.execute(
                                "SELECT * FROM requests WHERE state='queued' ORDER BY created LIMIT 1"
                            ).fetchone()
                            if first:
                                size = self.batch_size if self.mode == "batch" else 1
                                rows = self.db.execute(
                                    "SELECT * FROM requests WHERE state='queued' AND grouping=? ORDER BY created LIMIT ?",
                                    (first["grouping"], size),
                                ).fetchall()
                                if len(rows) < size and time.time() - first["created"] < self.max_wait:
                                    rows = []
                        if rows:
                            with self.db:
                                self.db.executemany(
                                    "UPDATE requests SET state='running',started=COALESCE(started,?) WHERE id=?",
                                    [(time.time(), r["id"]) for r in rows],
                                )
                            self.storage_error = None
                            if pending:
                                pending.pop(0)
                            self.active += 1
                            future = self.pool.submit(self.process, rows)
                            future.add_done_callback(lambda done, batch=rows: self.worker_done(done, batch))
            except sqlite3.Error as exc:
                self.storage_failed(exc)
                self.stop.wait(self.poll)
            self.stop.wait(0.01)

    def close(self):
        self.stop.set()
        self.thread.join()
        self.pool.shutdown(wait=True)
        self.flush()
        self.db.close()


def serve(queue, port, token=None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, body):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def authorized(self):
            return token is None or hmac.compare_digest(self.headers.get("X-Queue-Token", ""), token)

        def do_GET(self):
            if self.path != "/health" and not self.authorized():
                return self.reply(403, {"error": "queue token required"})
            if self.path == "/health":
                alive = queue.thread.is_alive()
                return self.reply(
                    200 if alive and queue.storage_error is None else 503,
                    {
                        "mode": queue.mode,
                        "scheduler_alive": alive,
                        "active": queue.active,
                        "pending_writes": len(queue.completed),
                        "storage_error": queue.storage_error,
                    },
                )
            item = queue.get(self.path.removeprefix("/requests/"))
            self.reply(200 if item else 404, item or {"error": "unknown request"})

        def do_POST(self):
            if not self.authorized():
                return self.reply(403, {"error": "queue token required"})
            try:
                if self.path != "/requests":
                    return self.reply(404, {"error": "unknown route"})
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 64 * 1024 * 1024:
                    return self.reply(413, {"error": "request exceeds 64 MiB"})
                item = json.loads(self.rfile.read(length))
                queue.submit(item)
                self.reply(202, {"id": item["id"]})
            except PermissionError:
                self.reply(402, {"error": "Episode budget exhausted"})
            except (ValueError, KeyError, TypeError):
                self.reply(400, {"error": "Invalid request or inline images in Batch mode; use standard mode"})
            except sqlite3.Error as exc:
                queue.storage_failed(exc)
                self.reply(507, {"error": "Queue storage unavailable; request was not accepted"})

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def report(database):
    """Aggregate actual provider billing; missing cost/cache fields stay unknown."""
    db = sqlite3.connect(f"file:{Path(database).resolve()}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    episodes = {}
    rows = db.execute(
        "SELECT episode,state,response,created,started,finished FROM requests ORDER BY created"
    ).fetchall()
    db.close()
    for row in rows:
        item = episodes.setdefault(
            row["episode"],
            dict(
                requests=0,
                done=0,
                failed=0,
                cost_usd=0.0,
                missing_cost=0,
                input_tokens=0,
                cached_tokens=0,
                missing_cache=0,
                queue_s=0.0,
                provider_s=0.0,
            ),
        )
        item["requests"] += 1
        if row["state"] in ("done", "failed"):
            item[row["state"]] += 1
        usage = json.loads(row["response"] or "{}").get("usage") or {}
        cost = usage.get("cost")
        item["missing_cost"] += int(cost is None)
        item["cost_usd"] += float(cost or 0)
        item["input_tokens"] += int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
        details = usage.get("prompt_tokens_details", usage.get("input_tokens_details", {})) or {}
        cached = details.get("cached_tokens")
        item["missing_cache"] += int(cached is None)
        item["cached_tokens"] += int(cached or 0)
        if row["started"]:
            item["queue_s"] += row["started"] - row["created"]
        if row["finished"] and row["started"]:
            item["provider_s"] += row["finished"] - row["started"]
    for item in episodes.values():
        item["cache_ratio"] = (
            item["cached_tokens"] / item["input_tokens"] if item["input_tokens"] and not item["missing_cache"] else None
        )
    return episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True)
    parser.add_argument("--port", type=int, default=8099)
    parser.add_argument("--mode", choices=("standard", "batch"), default="standard")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-wait", type=float, default=0.1)
    parser.add_argument("--episode-budget", type=float, default=0)
    parser.add_argument("--reservation", type=float, default=0)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.report:
        print(json.dumps(report(args.database), indent=2))
        return
    token = os.environ.get("COOKE_INFERENCE_TOKEN")
    if not token:
        parser.error("Set COOKE_INFERENCE_TOKEN for the broker and its workers")
    queue = Queue(
        args.database,
        args.mode,
        args.concurrency,
        args.batch_size,
        args.max_wait,
        episode_budget=args.episode_budget,
        reservation=args.reservation,
    )
    server = serve(queue, args.port, token)
    queue.thread.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        queue.close()


if __name__ == "__main__":
    main()
